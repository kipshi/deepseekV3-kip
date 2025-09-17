import math
from dataclasses import dataclass
from typing import Tuple, Optional, Literal

import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from kernel import act_quant, weight_dequant, fp8_gemm

# 并行度
world_size = 1
# 当前进程在全局索引值
rank = 0
# 块大小，定义每一个进程要处理的数据量
block_size = 128
# bf16占用两个字节
gemm_impl: Literal["bf16", "fp8"] = "bf16"
# naive是原生模式，absorb是吸收模型，默认吸收模式
attn_impl: Literal["naive", "absorb"] = "absorb"

@dataclass
class ModelArgs:
    """
    Data class for defining model arguments and hyperparameters.

    Attributes:
        max_batch_size (int): Maximum batch size.
        max_seq_len (int): Maximum sequence length.
        dtype (Literal["bf16", "fp8"]): Data type for computations.
        vocab_size (int): Vocabulary size.
        dim (int): Model dimension.
        inter_dim (int): Intermediate dimension for MLP layers.
        moe_inter_dim (int): Intermediate dimension for MoE layers.
        n_layers (int): Number of transformer layers.
        n_dense_layers (int): Number of dense layers in the model.
        n_heads (int): Number of attention heads.
        n_routed_experts (int): Number of routed experts for MoE layers.
        n_shared_experts (int): Number of shared experts for MoE layers.
        n_activated_experts (int): Number of activated experts in MoE layers.
        n_expert_groups (int): Number of expert groups.
        n_limited_groups (int): Number of limited groups for MoE routing.
        score_func (Literal["softmax", "sigmoid"]): Scoring function for MoE routing.
        route_scale (float): Scaling factor for routing scores.
        q_lora_rank (int): LoRA rank for query projections.
        kv_lora_rank (int): LoRA rank for key-value projections.
        qk_nope_head_dim (int): Dimension for query-key projections without positional embeddings.
        qk_rope_head_dim (int): Dimension for query-key projections with rotary embeddings.
        v_head_dim (int): Dimension for value projections.
        original_seq_len (int): Original sequence length.
        rope_theta (float): Base for rotary positional encoding.
        rope_factor (float): Scaling factor for extended sequence lengths.
        beta_fast (int): Fast beta correction factor.
        beta_slow (int): Slow beta correction factor.
        mscale (float): Scaling factor for extended attention.
    """
    # 每个请求要处理的对话批次，默认是8
    max_batch_size: int = 8
    # 对话能生成的最大token数量，默认16384
    max_seq_len: int = 4096 * 4
    # 默认数据类型 bf16
    dtype: Literal["bf16", "fp8"] = "bf16"
    # 默认词典大小 102400的单词
    vocab_size: int = 102400
    # 输出维度 2048
    dim: int = 2048
    # 内部维度10944
    inter_dim: int = 10944
    # moe(多专家模式)内部维度1408
    moe_inter_dim: int = 1408
    # 默认27层 mha神经网络
    n_layers: int = 27
    # 在27层mha中，只有第一层mha用全连接层
    n_dense_layers: int = 1
    # mha默认用16个注意力头
    n_heads: int = 16
    # moe
    # 多专家模式默认64个局部专家网络
    n_routed_experts: int = 64
    # 两个共享专家网络
    n_shared_experts: int = 2
    # 64的局部专家中只激活6个
    n_activated_experts: int = 6
    # 64个专家网络一个专家组
    n_expert_groups: int = 1
    n_limited_groups: int = 1
    # 激活函数选择softmax,目的是把输出结果概率化
    score_func: Literal["softmax", "sigmoid"] = "softmax"
    # 路径缩放因子，默认1
    route_scale: float = 1.
    # mla
    # mla 表示对矩阵进行降秩分解，举例，3072 * 3072的矩阵可以分解为 3072 * 512 @ 512 * 3072 这两个矩阵相乘
    # 这样做会丢失一部分信息，但极大的缩小了参数的数量，2个3072*512矩阵只是原来3072*3072矩阵参数的1/3
    # query权重矩阵的降秩矩阵的中间维度，
    # 比如query原本的维度是3072*3072，现在降秩分解成 3072*n @ n*3072,这个n就是q_lora_rank
    # 如果是0，表示不对query权重矩阵进行降秩
    q_lora_rank: int = 0
    # k,v矩阵的降秩矩阵的中间维度，默认512
    kv_lora_rank: int = 512
    # nope表示与位置无关的维度 no position embedding，默认128
    qk_nope_head_dim: int = 128
    # rope表示旋转位置编码，rotary position embedding, 默认64
    qk_rope_head_dim: int = 64
    # value的输出维度，默认128
    v_head_dim: int = 128
    # yarn
    # 原始的对话长度，默认4096
    original_seq_len: int = 4096
    # 旋转位置编码需要的参数
    rope_theta: float = 10000.0
    rope_factor: float = 40
    beta_fast: int = 32
    beta_slow: int = 1
    mscale: float = 1.


# embedding模型，目的是把character转换成embedding向量
class ParallelEmbedding(nn.Module):
    """
    Embedding layer with parallelism support across distributed processes.

    Args:
        vocab_size (int): Vocabulary size.
        dim (int): Embedding dimension.
    """
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        # 词典大小，默认102400
        self.vocab_size = vocab_size
        # embedding向量大小，默认2048，所以整个embedding矩阵是 102400*2048，大约20亿个数据
        self.dim = dim
        # 词典大小可以被并行度整除
        assert vocab_size % world_size == 0, f"Vocabulary size must be divisible by world size (world_size={world_size})"
        # 当前进程负责一部分词典
        self.part_vocab_size = (vocab_size // world_size)
        # 当前进程负责的词典的起始偏移量offset
        self.vocab_start_idx = rank * self.part_vocab_size
        # 当前进程负责的词典的结束偏移量
        self.vocab_end_idx = self.vocab_start_idx + self.part_vocab_size
        # 初始化embedding, 如果world_size为8，那么每个进程负责初始化 256*2048
        self.weight = nn.Parameter(torch.empty(self.part_vocab_size, self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for parallel embedding layer.

        Args:
            x (torch.Tensor): Input tensor containing token indices.

        Returns:
            torch.Tensor: Embedded representations.

        Raises:
            ValueError: If `world_size` is not defined.
        """
        # 并行度大于1
        if world_size > 1:
            # 设置mask向量，如果不在起始偏移量和结束偏移量之间的元素，都是true, 否则false
            # 比如 x为 [50,25,71,48], vocab_start_idx=50,vocab_end_idx=100, 则mask为[false,false,true,false]
            mask = (x < self.vocab_start_idx) | (x >= self.vocab_end_idx)
            # x 从全局索引映射到局部索引，比如x 是[50,25,71,48], vocab_start_idx是50，结果就是[0,-25,21,-2]
            x = x - self.vocab_start_idx
            # 掩码为true的地方都置为0，防止x的索引越界，这样x 变成了[0,0,21,0]
            x[mask] = 0
        # 对x中不等于0的部分做embedding处理，得到y
        y = F.embedding(x, self.weight)
        if world_size > 1:
            # 对y做掩码处理,清理无效输出，把embed_0修改成0
            y[mask] = 0
            # 把y做求和归约，这样每个gpu都有完整y
            dist.all_reduce(y)
        # 返回embedding向量y
        return y

# 线性层
def linear(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Applies a linear transformation to the incoming data: y = xA^T + b.
    This function supports specialized implementations based on quantization
    and tensor formats.

    Args:
        x (torch.Tensor): The input tensor.
        weight (torch.Tensor): The weight tensor. It may be quantized and 
            requires dequantization for certain cases.
        bias (Optional[torch.Tensor]): The bias tensor to be added. Default is None.

    Returns:
        torch.Tensor: The result of the linear transformation, which may involve 
        quantization-aware computations depending on the input parameters.

    Notes:
        - If `weight` is quantized (e.g., `element_size() == 1`), a dequantized version 
          is used for computation.
        - If `gemm_impl == "bf16"`, dequantization and a `bf16` GEMM operation are applied.
        - For other cases, the function applies quantization to `x` and uses `fp8_gemm` for computation.
    """
    # 如果单个元素的字节数大于1，表示不是bf8,正常初始化
    if weight.element_size() > 1:
        return F.linear(x, weight, bias)
    # 如果元素类型是bf16，先通过weight_dequant解压缩成float32,再初始化
    elif gemm_impl == "bf16":
        weight = weight_dequant(weight, weight.scale)
        return F.linear(x, weight, bias)
    # 先通过 act_quant 压缩，再通过fp8_gemm 进行矩阵乘法运算，这是对float这种默认64位数据的优化算法
    else:
        x, scale = act_quant(x, block_size)
        y = fp8_gemm(x, scale, weight, weight.scale)
        if bias is not None:
            y += bias
        return y


class Linear(nn.Module):
    """
    Custom linear layer with support for quantized weights and optional bias.

    Args:
        in_features (int): Number of input features.
        out_features (int): Number of output features.
        bias (bool): Whether to include a bias term. Defaults to False.
        dtype (optional): Data type for the layer. Defaults to `torch.bfloat16`.
    """
    dtype = torch.bfloat16

    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype = None):
        super().__init__()
        # in_features 输入维度
        self.in_features = in_features
        # out_features 输出维度
        self.out_features = out_features
        # 初始化权重矩阵，因为惯例算法是 x @ w^T, 所以权重矩阵是 （输出维度，输入维度），转置后才是 （输入维度，输出维度）
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype or Linear.dtype))
        # 如果元素的大小只有一个字节，就要进行缩放，定义缩放因子矩阵
        if self.weight.element_size() == 1:
            scale_out_features = (out_features + block_size - 1) // block_size
            scale_in_features = (in_features + block_size - 1) // block_size
            self.weight.scale = self.scale = nn.Parameter(torch.empty(scale_out_features, scale_in_features, dtype=torch.float32))
        else:
            # 否则不需要缩放因子
            self.register_parameter("scale", None)
        if bias:
            # 如果有偏移量，则需要保存偏移量
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            # 否则不需要
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the custom linear layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Transformed tensor after linear computation.
        """
        # 计算公式 x @ w^T + bias
        return linear(x, self.weight, self.bias)


# 这个也是线性层，与ParallelLinear的区别是它可以执行在多gpu上，按输出维度进行了分割
# ColumnParallel 表示按列维度分割，列维度就是输出维度
class ColumnParallelLinear(Linear):
    """
    Linear layer with column parallelism, splitting output features across distributed processes.

    Args:
        in_features (int): Number of input features.
        out_features (int): Total number of output features.
        bias (bool): Whether to include a bias term. Defaults to False.
        dtype (optional): Data type for the layer. Defaults to `torch.bfloat16`.
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype = None):
        assert out_features % world_size == 0, f"Output features must be divisible by world size (world_size={world_size})"
        self.part_out_features = out_features // world_size
        super().__init__(in_features, self.part_out_features, bias, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for column parallel linear layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Transformed tensor with column-parallel computation.
        """
        # x 如果是[2048,2048], in_feature是2048，out_feature是3072，world_size比如是8
        # 则 [2048,2048] @ [2048, 3072/8] = [2048,384]
        y = linear(x, self.weight, self.bias)
        return y

# RowParallelLinear 和 ColumnParallelLinear组合起来用，RowParallelLinear是按照输入维度做并行度分割
# 比如 in_feature是3072，out_feature是2048，并行度是8，则初始化的权重矩阵就是 (3072/8,2048)，即（384，2048）
# 上文中从 ColumnParallelLinear 得到的输出结果正好是 [2048,384] ，在和 [384,2048] 做矩阵乘法，得出结果是 [2048,2048]
# 最后做all_reduce规约，把各个gpu上的y按元素相加后广播，得出完整的y
class RowParallelLinear(Linear):
    """
    Linear layer with row parallelism, splitting input features across distributed processes.

    Args:
        in_features (int): Total number of input features.
        out_features (int): Number of output features.
        bias (bool): Whether to include a bias term. Defaults to False.
        dtype (optional): Data type for the layer. Defaults to `torch.bfloat16`.
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype = None):
        assert in_features % world_size == 0, f"Input features must be divisible by world size (world_size={world_size})"
        self.part_in_features = in_features // world_size
        super().__init__(self.part_in_features, out_features, bias, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for row parallel linear layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Transformed tensor with row-parallel computation.
        """
        y = linear(x, self.weight)
        if world_size > 1:
            # 这里要做规约处理，就是按元素相加，然后广播到所有gpu上
            dist.all_reduce(y)
        if self.bias is not None:
            y += self.bias
        return y


# 均方根归一化，先计算张量X的均方根，然后用X每个元素除以这个均方根
# eps是个极小值 x^ = x/(rms(x)+eps)
class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm).

    Args:
        dim (int): Dimension of the input tensor.
        eps (float): Epsilon value for numerical stability. Defaults to 1e-6.
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        # 创造一个形状是dim,所有元素全是浮点数的张量
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor):
        """
        Forward pass for RMSNorm.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Normalized tensor with the same shape as input.
        """
        # x^ = x/(rms(x)+eps)，（self.dim） 是需要归一化的维度
        return F.rms_norm(x, (self.dim,), self.weight, self.eps)

#用于预先计算旋转位置编码的负数频率，cis = cos + i*sin
def precompute_freqs_cis(args: ModelArgs) -> torch.Tensor:
    """
    Precomputes frequency-based complex exponential values for rotary positional embeddings.

    Args:
        args (ModelArgs): Model arguments containing positional embedding parameters.

    Returns:
        torch.Tensor: Precomputed complex exponential values for positional embeddings.
    """
    # 旋转位置编码的维度，默认64
    dim = args.qk_rope_head_dim
    # 对话生成的token数量，默认16384
    seqlen = args.max_seq_len
    # 默认32
    beta_fast = args.beta_fast
    # 默认1
    beta_slow = args.beta_slow
    # 选择位置编码的base参数，默认10000
    base = args.rope_theta
    # 默认 40
    factor = args.rope_factor

    def find_correction_dim(num_rotations, dim, base, max_seq_len):
        """
        Computes the correction dimension for a given number of rotations in the rotary positional embedding.

        Args:
            num_rotations (float): Number of rotations to compute the correction for.
            dim (int): Dimensionality of the embedding space.
            base (float): Base value for the exponential computation.
            max_seq_len (int): Maximum sequence length.

        Returns:
            float: The correction dimension based on the input parameters.
        """
        #  对num_rotations计算编码： 64 * log(4096/(num_rotations * 2 * pi))/ (2 * log(10000))
        # 作用是让最后一个位置max_seq_len 恰好旋转 num_rotations圈
        return dim * math.log(max_seq_len / (num_rotations * 2 * math.pi)) / (2 * math.log(base))

    # 获取插值的上下界
    def find_correction_range(low_rot, high_rot, dim, base, max_seq_len):
        """
        Computes the range of correction dimensions for rotary positional embeddings.

        Args:
            low_rot (float): Lower bound for the number of rotations.
            high_rot (float): Upper bound for the number of rotations.
            dim (int): Dimensionality of the embedding space.
            base (float): Base value for the exponential computation.
            max_seq_len (int): Maximum sequence length.

        Returns:
            Tuple[int, int]: The range of correction dimensions (low, high), clamped to valid indices.
        """
        # low_rot 最低期望旋转圈数，high_rot是最高期望旋转圈数
        # 计算的low, high决定了位置编码的插值范围
        low = math.floor(find_correction_dim(low_rot, dim, base, max_seq_len))
        high = math.ceil(find_correction_dim(high_rot, dim, base, max_seq_len))
        return max(low, 0), min(high, dim-1)

    # 在插值的上下界算出 cis = cos + i*sin
    def linear_ramp_factor(min, max, dim):
        """
        Computes a linear ramp function used to smooth values between a minimum and maximum range.

        Args:
            min (float): Minimum value for the ramp function.
            max (float): Maximum value for the ramp function.
            dim (int): Dimensionality of the ramp tensor.

        Returns:
            torch.Tensor: A tensor of shape (dim,) with values linearly interpolated between 0 and 1,
                clamped to the range [0, 1].
        """
        if min == max:
            max += 0.001
        # 首先计算一个张量 (i-min)/(max-min)
        linear_func = (torch.arange(dim, dtype=torch.float32) - min) / (max - min)
        # 把这个张量限制到 0-1之间 （clamp），小于0的等于0，大于1的等于1
        ramp_func = torch.clamp(linear_func, 0, 1)
        return ramp_func
    # 这个是最关键的一步，生成频率向量
    # freqs = 1.0 / (10000 ^ 2i/dim) ,i 取 0 到 dim/2
    # 取倒数的原因，是让频率越大，旋转越慢，不取倒数的话，频率越大，旋转会越快
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    # 如果对话序列长度超过原始默认长度，比如16384>4096,则需要进行修正
    if seqlen > args.original_seq_len:
        # beta_fast 高频修正因子，表示旋转的快，low_rotate = origin_seq_length/ beta_fast
        # beta_slow 低频修正因子，表示选择的慢, high_rotate = origin_seq_length/ beta_slow
        # 最后计算出位置编码的插值上下界
        low, high = find_correction_range(beta_fast, beta_slow, dim, base, args.original_seq_len)
        # linear_ramp_factor(low, high, dim // 2) 调用自身计算出 cis= cos +i*sin
        # 1 - cis 得出一个递减平滑权重向量
        smooth = 1 - linear_ramp_factor(low, high, dim // 2)
        # 1-smooth 就是上一步计算出的linear_ramp_factor,factor默认40
        # freqs/40 * linear_ramp_factor 是缩放频率 ，freqs * (1-linear_ramp_factor)是原始频率，这是一个插值函数
        # 这里的数学是真绕啊，如果smooth 等于1 就用原始频率，等于0就用缩放频率
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    # 生成seqlen序列
    t = torch.arange(seqlen)
    # 让seqlen 序列的每个元素i与freqs[i]相乘，得出新的freqs
    freqs = torch.outer(t, freqs)
    # 把freqs转换成极坐标形式，freqs可以看成是angle,torch.ones_like(freqs)是复数的模abs
    # 最终结果就是 abs*(cos(angle)+i*sin(angle))
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """
    Applies rotary positional embeddings to the input tensor.

    Args:
        x (torch.Tensor): Input tensor with positional embeddings to be applied.
        freqs_cis (torch.Tensor): Precomputed complex exponential values for positional embeddings.

    Returns:
        torch.Tensor: Tensor with rotary embeddings applied.
    """
    # x的数据类型
    dtype = x.dtype
    # 把将最后一个维度按每 2 个实数元素组合成一个复数
    # x.float() 转成float32精度
    # view (*x.shape[:-1], -1, 2) 保持x 的前面维度不变，最后一个维度两两组合，比如（8，4096，3072）会变成（8，4096，1536，2）
    # view_as_complex 把最后一个维度的2个元素变成复数的实部和虚部，整个 x成了（8，4096，1536）每个元素是一个复数
    x = torch.view_as_complex(x.float().view(*x.shape[:-1], -1, 2))
    # freqs_cis是计算出的旋转位置编码张量，原本是（seq_len, dim/2）seq_len 和 x的第一个维度相同，即（4096，1536）
    # view 之后变成（1，4096，1，1536）
    freqs_cis = freqs_cis.view(1, x.size(1), 1, x.size(-1))
    # 逐元素复数相乘，flatten(3)是指从第三个维度开始，与后面的维度进行合并，比如 最后两个维度是（128，2），会合并成256
    y = torch.view_as_real(x * freqs_cis).flatten(3)
    return y.to(dtype)


# 多头隐藏注意力层
class MLA(nn.Module):
    """
    Multi-Head Latent Attention (MLA) Layer.

    Attributes:
        dim (int): Dimensionality of the input features.
        n_heads (int): Number of attention heads.
        n_local_heads (int): Number of local attention heads for distributed systems.
        q_lora_rank (int): Rank for low-rank query projection.
        kv_lora_rank (int): Rank for low-rank key/value projection.
        qk_nope_head_dim (int): Dimensionality of non-positional query/key projections.
        qk_rope_head_dim (int): Dimensionality of rotary-positional query/key projections.
        qk_head_dim (int): Total dimensionality of query/key projections.
        v_head_dim (int): Dimensionality of value projections.
        softmax_scale (float): Scaling factor for softmax in attention computation.
    """
    def __init__(self, args: ModelArgs):
        super().__init__()
        # embedding 的维度，默认2048
        self.dim = args.dim
        # 注意力头数量，默认16
        self.n_heads = args.n_heads
        # 按照并行度分割注意力头
        self.n_local_heads = args.n_heads // world_size
        # query 降秩的维度，即 C = A @ B 中 A的列维度和B的行维度，默认为0
        self.q_lora_rank = args.q_lora_rank
        # k,v 的降秩维度，默认512
        self.kv_lora_rank = args.kv_lora_rank
        # query和Key中与位置无关的维度数，默认128
        self.qk_nope_head_dim = args.qk_nope_head_dim
        # query和Key中需要旋转编码的维度数，默认64
        self.qk_rope_head_dim = args.qk_rope_head_dim
        # 每一个注意力头要处理的维度数，128+64 = 192
        self.qk_head_dim = args.qk_nope_head_dim + args.qk_rope_head_dim
        # value要处理的维度数，默认128
        self.v_head_dim = args.v_head_dim

        if self.q_lora_rank == 0:
            # 如果query的权重矩阵不需要降秩，只需要初始化一个矩阵，（2048，16*192）
            self.wq = ColumnParallelLinear(self.dim, self.n_heads * self.qk_head_dim)
        else:
            # 先初始化一个线性层（2048，lora_rank）
            self.wq_a = Linear(self.dim, self.q_lora_rank)
            # 初始化一个均方根归一化，输入输出均为lora_rank
            self.q_norm = RMSNorm(self.q_lora_rank)
            # 最后初始化一个列分割的线性层（lora_rank, 16*192）
            # 相当于把 （2048，16*192）矩阵转成了 （2048，lora_rank）@ （lora_rank, 16*192）
            self.wq_b = ColumnParallelLinear(self.q_lora_rank, self.n_heads * self.qk_head_dim)
        # 初始化k,v的降秩矩阵A (2048, 512+64)
        self.wkv_a = Linear(self.dim, self.kv_lora_rank + self.qk_rope_head_dim)
        # 初始化均方根归一化层, 输入输出均为512
        self.kv_norm = RMSNorm(self.kv_lora_rank)
        # 初始化k,v的降秩矩阵B (512,16*(128+128))
        self.wkv_b = ColumnParallelLinear(self.kv_lora_rank, self.n_heads * (self.qk_nope_head_dim + self.v_head_dim))
        # 输出的线性层，（16*128,2048）
        self.wo = RowParallelLinear(self.n_heads * self.v_head_dim, self.dim)
        # 缩放因子 =  1 / sqrt(self.qk_head_dim)
        self.softmax_scale = self.qk_head_dim ** -0.5
        # 如果序列长度大于原始序列长度
        if args.max_seq_len > args.original_seq_len:
            # 调整旋转角度 mscale = 0.1 * 1 * log(40) +1 ,这样当freqs = freqs / mscale时，会让旋转频率变慢
            mscale = 0.1 * args.mscale * math.log(args.rope_factor) + 1.0
            # softmax_scale变大
            self.softmax_scale = self.softmax_scale * mscale * mscale

        if attn_impl == "naive":
            # k,v 都要缓存起来，persistent=false表示保存在内存中，（batch_size, seq_len, heads, head_dim）-> (8,16384,16,192) -> 4亿个数字
            # 如果是float32,占据1.6G内存
            self.register_buffer("k_cache", torch.zeros(args.max_batch_size, args.max_seq_len, self.n_local_heads, self.qk_head_dim), persistent=False)
            # (8,16384,16,128) -> 1G内存
            self.register_buffer("v_cache", torch.zeros(args.max_batch_size, args.max_seq_len, self.n_local_heads, self.v_head_dim), persistent=False)
        else:
            # absorb模式下，（8，16384，512）->0.67亿数据 相比4亿数据，减少了85%内存
            self.register_buffer("kv_cache", torch.zeros(args.max_batch_size, args.max_seq_len, self.kv_lora_rank), persistent=False)
            # (8,16384,64)->0.08亿数据
            self.register_buffer("pe_cache", torch.zeros(args.max_batch_size, args.max_seq_len, self.qk_rope_head_dim), persistent=False)

    def forward(self, x: torch.Tensor, start_pos: int, freqs_cis: torch.Tensor, mask: Optional[torch.Tensor]):
        """
        Forward pass for the Multi-Head Latent Attention (MLA) Layer.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, dim).
            start_pos (int): Starting position in the sequence for caching.
            freqs_cis (torch.Tensor): Precomputed complex exponential values for rotary embeddings.
            mask (Optional[torch.Tensor]): Mask tensor to exclude certain positions from attention.

        Returns:
            torch.Tensor: Output tensor with the same shape as the input.
        """
        # 取出 batch,当前sequence_length
        bsz, seqlen, _ = x.size()
        # 结束位置 = 起始位置+seqlen, 在传入prompt之后，字符是一个一个输入的，所以seqlen=1
        end_pos = start_pos + seqlen
        if self.q_lora_rank == 0:
            # 如果query不进行低秩分解，直接生成query矩阵
            q = self.wq(x)
        else:
            # 否则先经过wq_a,均方根归一化后再经过wq_b
            q = self.wq_b(self.q_norm(self.wq_a(x)))
        # query 整形 （8，seqlen, 16, 192）
        q = q.view(bsz, seqlen, self.n_local_heads, self.qk_head_dim)
        # 按最后一个维度拆分成两个张量，位置无关的q_nope （8，1, 16, 128）,需要位置编码的 q_pe（8，1, 16, 64）
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        # 对q_pe进行旋转位置编码，结果还是（8，1, 16, 64）
        q_pe = apply_rotary_emb(q_pe, freqs_cis)
        # 生成kv矩阵 (8,1,512+64)
        kv = self.wkv_a(x)
        # 按最后一个维度拆分成位置无关的矩阵kv (8,1,512) 和需要旋转位置编码的矩阵 k_pe(8,1,64)
        kv, k_pe = torch.split(kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        # 对k_pe进行编码,结果还是(8,1,64)，k_pe在第三个维度要插入一个新维度，所以最后结果是(8,1,1,64)
        k_pe = apply_rotary_emb(k_pe.unsqueeze(2), freqs_cis)
        if attn_impl == "naive":
            # q_nope,q_pe 在最后一个维度做cat ,结果还是(8,1,16,128+64)
            q = torch.cat([q_nope, q_pe], dim=-1)
            # kv (8,1,512)先经过归一化kv_norm，保持（8，1，512），然后经过wkv_b(512，16*(128+128)),最后结果是 (8，1，16*(128+128))
            kv = self.wkv_b(self.kv_norm(kv))
            # kv 通过view 操作,增加一个维度，由 (8，1，16*(128+128)) ，变成(8,1,16,(128+128))
            kv = kv.view(bsz, seqlen, self.n_local_heads, self.qk_nope_head_dim + self.v_head_dim)
            # kv 通过最后一个维度，拆分成k中位置无关的部分 k_nope(8,1,16,128), v(8,1,16,128)
            k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
            # k_nope (8,1,16,128) 和 k_pe (8,1,1,64) 先广播成(8,1,16,64)，然后合并成k (8,1,16,128+64)
            k = torch.cat([k_nope, k_pe.expand(-1, -1, self.n_local_heads, -1)], dim=-1)
            # 保存k到 k_cache,根据batch_size 和start_pos 定位保存的位置 (8,1,16,128+64)
            self.k_cache[:bsz, start_pos:end_pos] = k
            # 保存v到 v_cache (8,1,16,128)
            self.v_cache[:bsz, start_pos:end_pos] = v
            # 爱因斯坦矩阵加法 q （8，1, 16, 192）,k_cache (8,n,16,128+64) -> (8,1,16,n)
            # 作为128+64作为位置无关和位置编码的embedding,被用来计算相关度
            # k_cache 取出之前计算出来的所有sequence的key, 所以是n，不是1
            # scores  (8,1,16,n) 再乘以softmax_scale
            scores = torch.einsum("bshd,bthd->bsht", q, self.k_cache[:bsz, :end_pos]) * self.softmax_scale
        else:
            # 如果wkv_b.weight不需要缩放，则直接使用 （16*(128+128),512）,否则通过weight_dequant进行分块缩放，形状不变（16*(128+128),512）
            # weight矩阵是（out_feature,in_feature），正好和初始化的传参相反
            wkv_b = self.wkv_b.weight if self.wkv_b.scale is None else weight_dequant(self.wkv_b.weight, self.wkv_b.scale, block_size)
            # 对wkv_b做view ,变成（16，128+128，512）
            wkv_b = wkv_b.view(self.n_local_heads, -1, self.kv_lora_rank)
            # 爱因斯坦矩阵加法 q_nope (8，1, 16, 128) wkv_b[:,:self.qk_nope_head_dim] 对第二个维度做了截断，所以是 (16,128,512)
            # q_nope = (8，1, 16, 128) , (16,128,512) -> (8,1,16,512) 与位置无关的embedding维度被消去了
            q_nope = torch.einsum("bshd,hdc->bshc", q_nope, wkv_b[:, :self.qk_nope_head_dim])
            # 保存kv (8,1,512) 到kv_cache对应的位置
            self.kv_cache[:bsz, start_pos:end_pos] = self.kv_norm(kv)
            # k_pe是旋转位置编码的k (8,1,1,64) 先压缩第三个维度，变成(8,1,64),然后保存到pe_cache
            self.pe_cache[:bsz, start_pos:end_pos] = k_pe.squeeze(2)
            # q_nope (8,1,16,512) 和 kv_cache (8,n,512) 做爱因斯坦加法，生成（8，1，16，n）这个是位置无关的部分
            # q_pe (8，1，16，64) 和 pe_cache （8,n,64）做爱因斯坦加法, 生成（8，1，16，n) 这个是旋转位置编码的部分
            # 两个矩阵相加，还是（8，1，16，n）然后乘缩放因子，得到(8,1,16,n)
            scores = (torch.einsum("bshc,btc->bsht", q_nope, self.kv_cache[:bsz, :end_pos]) +
                      torch.einsum("bshr,btr->bsht", q_pe, self.pe_cache[:bsz, :end_pos])) * self.softmax_scale
            # 从上面的naive 模式和absorb模式看，最终生成的相关性矩阵都是 (8,1,16,n)，n为当前的序列化长度
            # 区别是naive 模式是把k,v完全计算并保存的，absorb模式把kv降秩后保存，所以节约了gpu显存
            # 在absorb模式下，query先与wkv_b矩阵做乘法，相当于对query做了升秩，然后和做了降秩的kv相乘，效果和naive这种先对kv降秩再升秩的效果是一样的
        if mask is not None:
            # scores (8,1,16,n) 加上掩码 mask,还是 (8,1,16,n)
            scores += mask.unsqueeze(1)
        # 对scores的最后一维做softmax概率化，最后一维是 (8,1,16,n)的n,即query序列的当前token与k的每一个token的相关性分数
        scores = scores.softmax(dim=-1, dtype=torch.float32).type_as(x)
        if attn_impl == "naive":
            # score (8,1,16,n) 和 v_cache (8,n,16,128) 做爱因斯坦加法，得出 x (8,1,16,128), n作为相关性分数被消掉了
            x = torch.einsum("bsht,bthd->bshd", scores, self.v_cache[:bsz, :end_pos])
        else:
            # score (8,1,16,n) @ kv_cache (8,n,512) -> x (8,1,16,512)
            x = torch.einsum("bsht,btc->bshc", scores, self.kv_cache[:bsz, :end_pos])
            # wkv_b[:, -self.v_head_dim:] 从 （16，128+128，512）截断得到 （16，128，512）
            # x (8,1,16,512) @  wkv_b[:, -self.v_head_dim:] (16，128，512）-> (8,1,16,128)
            x = torch.einsum("bshc,hdc->bshd", x, wkv_b[:, -self.v_head_dim:])
            # naive 和 absorb 最后计算出来都是 (8,1,16,128)
        # x.flatten(2) 从第三个维度将张量展平，就是让(head,head_dim)->head*head_dim (8,1,16,128) ->(8,1,16*128)
        # wo 是 （16*128,2048）所以 x (8,1,16*128) @ （16*128,2048）->(8,1,2048)
        x = self.wo(x.flatten(2))
        # 最后得出x 是 (8,1,2048)
        return x


# multi-layer perceptron 多层感知机，其实就是线性层
class MLP(nn.Module):
    """
    Multi-Layer Perceptron (MLP) used as a feed-forward layer.

    Attributes:
        w1 (nn.Module): Linear layer for input-to-hidden transformation.
        w2 (nn.Module): Linear layer for hidden-to-output transformation.
        w3 (nn.Module): Additional linear layer for feature transformation.
    """
    def __init__(self, dim: int, inter_dim: int):
        """
        Initializes the MLP layer.

        Args:
            dim (int): Input and output dimensionality.
            inter_dim (int): Hidden layer dimensionality.
        """
        super().__init__()
        # 按输出分割到不同gpu的线性层，输入dim, 输出是中间维度 inter_dim
        self.w1 = ColumnParallelLinear(dim, inter_dim)
        # 按输入分割到不同gpu的线性层, 输入中间维度 inter_dim, 输出是dim
        self.w2 = RowParallelLinear(inter_dim, dim)
        # 按输出分割到不同gpu的线性层, 输入dim, 输出是中间维度 inter_dim
        self.w3 = ColumnParallelLinear(dim, inter_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the MLP layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after MLP computation.
        """
        # 假设中间维度是3072
        # x ->w1(x), (8,1,2048)-> (8,1,3072)
        # F.silu 是整流函数，过滤掉一部分负值，所以还是(8,1,3072)
        # x ->w3(x)，同理 (8,1,2048)-> (8,1,3072)
        # F.silu(self.w1(x)) * self.w3(x)， 两个(8,1,3072) 做点积，还是(8,1,3072)，其中F.silu(self.w1(x)) 被作为门控函数，因为silu导致一部分负值数据变成0，与0相乘后还是0
        # w2(***) (8,1,3072) ->  (8,1,2048) 维度不变
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


# 混合专家模式前的门控网络
class Gate(nn.Module):
    """
    Gating mechanism for routing inputs in a mixture-of-experts (MoE) model.

    Attributes:
        dim (int): Dimensionality of input features.
        topk (int): Number of top experts activated for each input.
        n_groups (int): Number of groups for routing.
        topk_groups (int): Number of groups to route inputs to.
        score_func (str): Scoring function ('softmax' or 'sigmoid').
        route_scale (float): Scaling factor for routing weights.
        weight (torch.nn.Parameter): Learnable weights for the gate.
        bias (Optional[torch.nn.Parameter]): Optional bias term for the gate.
    """
    def __init__(self, args: ModelArgs):
        """
        Initializes the Gate module.

        Args:
            args (ModelArgs): Model arguments containing gating parameters.
        """
        super().__init__()
        # embedding维度，默认2048
        self.dim = args.dim
        # 激活的专家网络数量，默认6
        self.topk = args.n_activated_experts
        # 专家网络组的数量，默认1
        self.n_groups = args.n_expert_groups
        # 激活的专家网络组的数量，默认1
        self.topk_groups = args.n_limited_groups
        # 激活函数，默认softmax, 可以把输出概率化
        self.score_func = args.score_func
        # 缩放因子，默认1
        self.route_scale = args.route_scale
        # 权重矩阵 （64，2048），因为一般是x.w^T, 所以输入为2048，输出是64(专家网络数)
        self.weight = nn.Parameter(torch.empty(args.n_routed_experts, args.dim))
        # 偏置量，(64) 的张量
        self.bias = nn.Parameter(torch.empty(args.n_routed_experts)) if self.dim == 7168 else None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for the gating mechanism.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Routing weights and selected expert indices.
        """
        # x 假设为(8,2048) 经过 linear层之后变为 (8,64) ，因为weight^T 是（2048，64）
        scores = linear(x, self.weight)
        if self.score_func == "softmax":
            # 对最后一个维度进行softmax, 还是 (8,64)
            scores = scores.softmax(dim=-1, dtype=torch.float32)
        else:
            # 和softmax类似，把输出压缩到（0，1）之间，所以还是 (8,64)
            scores = scores.sigmoid()
        # 先保存scores 到 original_scores
        original_scores = scores
        if self.bias is not None:
            # 如果偏移不为0，把偏移加上去 （8，64）+（64）->(8,64), 偏移张量会自动广播到其他维度
            scores = scores + self.bias
        if self.n_groups > 1:
            # 如果专家组数量大于1，要改变scores （8，64）-> (8,n,64/n)
            scores = scores.view(x.size(0), self.n_groups, -1)
            if self.bias is None:
                # amax是arrayMax,获取指定轴的最大值，所以 （8，n, 64/n）->(8,n)，amax会消除最后一个维度，保留最大值
                group_scores = scores.amax(dim=-1)
            else:
                # topk(2, dim=-1)返回最后一个维度的两个最大值和索引， topk(2, dim=-1)[0]取最大值，忽略索引，所以（8，n, 64/n）->(8,n,2)
                # sum(dim=-1) 按最后一个维度相加 (8,n,2)->(8,n)，sum会消除最后一个维度，保留求和的结果
                group_scores = scores.topk(2, dim=-1)[0].sum(dim=-1)
            # topk(k,dim=-1)会从最后一个维度中取k个最大值和索引，topk(k,dim=-1)[1]是忽略值，只取索引
            # (8,n)->(8,k)
            indices = group_scores.topk(self.topk_groups, dim=-1)[1]
            # scores.new_ones(x.size(0), self.n_groups, dtype=bool) 生成一个 (8,n)且元素都是True的矩阵
            # scatter_(1, indices, False) 是把（8，n）的矩阵按照indices(8,k)对应位置处的值改成false
            mask = scores.new_ones(x.size(0), self.n_groups, dtype=bool).scatter_(1, indices, False)
            # mask.unsqueeze(-1) mask 增加一个维度 （8，n）->(8,n,1) 这样和 scores的维度(8,n,64/n) 匹配，可以进行广播
            # masked_fill_(mask.unsqueeze(-1), float("-inf")) 如果mask对应的位置为True, 则 scores对应的位置改为 -inf(无效值)
            # flatten(1) 对scores后两个维度进行打平，(8,n,64/n)->(8,64)
            scores = scores.masked_fill_(mask.unsqueeze(-1), float("-inf")).flatten(1)
        # scores取前topk=6的索引 (8,64) -> (8,6)
        indices = torch.topk(scores, self.topk, dim=-1)[1]
        # original_scores 按照indices提取元素，输出和indices一样，所以weights:(8,64) -> (8,6)
        weights = original_scores.gather(1, indices)
        if self.score_func == "sigmoid":
            # 对 weights进行归一化 (8,6)->(8,6)
            weights /= weights.sum(dim=-1, keepdim=True)
        # weights 乘以缩放因子 (8,6)->(8,6)
        weights *= self.route_scale
        # 返回 weights 和 indices
        return weights.type_as(x), indices

# 专家网络，本身也是多层感知机，和MLP结构完全一样，但是不需要分割到多个gpu，所以不需要ColumnParallelLinear或者RowParallelLinear，只需要Linear
class Expert(nn.Module):
    """
    Expert layer for Mixture-of-Experts (MoE) models.

    Attributes:
        w1 (nn.Module): Linear layer for input-to-hidden transformation.
        w2 (nn.Module): Linear layer for hidden-to-output transformation.
        w3 (nn.Module): Additional linear layer for feature transformation.
    """
    def __init__(self, dim: int, inter_dim: int):
        """
        Initializes the Expert layer.

        Args:
            dim (int): Input and output dimensionality.
            inter_dim (int): Hidden layer dimensionality.
        """
        super().__init__()
        self.w1 = Linear(dim, inter_dim)
        self.w2 = Linear(inter_dim, dim)
        self.w3 = Linear(dim, inter_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the Expert layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after expert computation.
        """
        # 过程和 MLP 完全一致
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MoE(nn.Module):
    """
    Mixture-of-Experts (MoE) module.

    Attributes:
        dim (int): Dimensionality of input features.
        n_routed_experts (int): Total number of experts in the model.
        n_local_experts (int): Number of experts handled locally in distributed systems.
        n_activated_experts (int): Number of experts activated for each input.
        gate (nn.Module): Gating mechanism to route inputs to experts.
        experts (nn.ModuleList): List of expert modules.
        shared_experts (nn.Module): Shared experts applied to all inputs.
    """
    def __init__(self, args: ModelArgs):
        """
        Initializes the MoE module.

        Args:
            args (ModelArgs): Model arguments containing MoE parameters.
        """
        super().__init__()
        # embedding维度，默认2048
        self.dim = args.dim
        # 专家数量需要被并行度整除
        assert args.n_routed_experts % world_size == 0, f"Number of experts must be divisible by world size (world_size={world_size})"
        # 默认64个专家
        self.n_routed_experts = args.n_routed_experts
        # 本地专家数量 = 64/并行度
        self.n_local_experts = args.n_routed_experts // world_size
        # 激活的专家数量，默认6
        self.n_activated_experts = args.n_activated_experts
        # 本地专家网络的起始索引
        self.experts_start_idx = rank * self.n_local_experts
        # 本地专家网络的结束索引
        self.experts_end_idx = self.experts_start_idx + self.n_local_experts
        # 初始化门网络，判断哪些专家会被激活
        self.gate = Gate(args)
        # 初始化本地专家网络，根据索引 experts_start_idx 和 experts_end_idx
        # 每个专家网络，输入维度 2048，输出维度 2048, 中间维度1408
        self.experts = nn.ModuleList([Expert(args.dim, args.moe_inter_dim) if self.experts_start_idx <= i < self.experts_end_idx else None
                                      for i in range(self.n_routed_experts)])
        # 共享专家网络，也是一个多层感知机，输入维度 2048，输出维度 2048，中间维度 2*1408
        self.shared_experts = MLP(args.dim, args.n_shared_experts * args.moe_inter_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the MoE module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after expert routing and computation.
        """
        # 获取 x 的维度，默认(8,1,2048)
        shape = x.size()
        # x 重塑为二维张量 (8,2048)，相当于squeeze(1)
        x = x.view(-1, self.dim)
        # 通过gate(x)，得出 weights (8,6), indices (8,6)
        weights, indices = self.gate(x)
        # 初始化一个空张量y (8,2048)
        y = torch.zeros_like(x)
        # indices.flatten() 将indice展平成一维 （8，6）-> (48)
        # bincount(**) 统计这个一维张量中每个值出现的次数，tolist转化成list
        counts = torch.bincount(indices.flatten(), minlength=self.n_routed_experts).tolist()
        for i in range(self.experts_start_idx, self.experts_end_idx):
            # 如果counts[i]==0表示，这个专家网络没有被调用，直接略过
            if counts[i] == 0:
                continue
            # 选择专家网络
            expert = self.experts[i]
            # indices == i 对indices逐元素比较，生成布尔张量
            # torch.where(indices == i) 找出indices中值等于i的所有元素的索引，idx是第一个维度，top是第二个维度
            idx, top = torch.where(indices == i)
            # expert(x[idx]) 从 x (8,2048)中取出对应的张量（n，2048），通过expert后，维度不变（n，2048）
            # weights[idx, top, None] 是从idx,top中获取一个标量权重,所以weights[idx, top]获取后得到一个(n)的张量， None是扩展一个维度 （n,1）
            # y[idx] +=（n，2048）*（n, 1）-> (n,2048) 因为x的每一行有可能被不止一个专家处理过，所以要用累加到y[idx]
            y[idx] += expert(x[idx]) * weights[idx, top, None]
        # 通过共享专家 （8，2048）-> (8,2048)
        z = self.shared_experts(x)
        if world_size > 1:
            # 对所有的y做规约操作，最终结果还是y （8,2048）
            dist.all_reduce(y)
        # y和z 逐元素相加->(8,2048),view 之后变成（8，1，2048）
        return (y + z).view(shape)


class Block(nn.Module):
    """
    Transformer block combining attention and feed-forward layers.

    Attributes:
        attn (nn.Module): Attention layer (MLA).
        ffn (nn.Module): Feed-forward network (MLP or MoE).
        attn_norm (nn.Module): Layer normalization for attention.
        ffn_norm (nn.Module): Layer normalization for feed-forward network.
    """
    def __init__(self, layer_id: int, args: ModelArgs):
        """
        Initializes the Transformer block.

        Args:
            layer_id (int): Layer index in the transformer.
            args (ModelArgs): Model arguments containing block parameters.
        """
        super().__init__()
        # 先初始化多注意头网络
        self.attn = MLA(args)
        # n_dense_layers 默认为1，如果是第一层就用全连接层，如果是第一层之后的都用专家层
        self.ffn = MLP(args.dim, args.inter_dim) if layer_id < args.n_dense_layers else MoE(args)
        # 多注意力头的均方根归一化层，输入，输出都是dim=2048
        self.attn_norm = RMSNorm(args.dim)
        # 全连接/moe的均方根归一化层
        self.ffn_norm = RMSNorm(args.dim)

    def forward(self, x: torch.Tensor, start_pos: int, freqs_cis: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        """
        Forward pass for the Transformer block.

        Args:
            x (torch.Tensor): Input tensor.
            start_pos (int): Starting position in the sequence.
            freqs_cis (torch.Tensor): Precomputed complex exponential values for rotary embeddings.
            mask (Optional[torch.Tensor]): Mask tensor to exclude certain positions from attention.

        Returns:
            torch.Tensor: Output tensor after block computation.
        """
        # resnet 残差网络，x先经过归一化层，然后经过多注意力网络，再和自己相加
        x = x + self.attn(self.attn_norm(x), start_pos, freqs_cis, mask)
        # x先经过归一化，再经过ffn,再和自己相加
        x = x + self.ffn(self.ffn_norm(x))
        return x


class Transformer(nn.Module):
    """
    Transformer model with positional embeddings, multiple layers, and output projection.

    Attributes:
        max_seq_len (int): Maximum sequence length for the transformer.
        embed (nn.Module): Embedding layer for input tokens.
        layers (torch.nn.ModuleList): List of transformer blocks.
        norm (nn.Module): Layer normalization applied after all blocks.
        head (nn.Module): Output projection layer mapping to vocabulary size.
        freqs_cis (torch.Tensor): Precomputed complex exponential values for rotary embeddings.
    """
    def __init__(self, args: ModelArgs):
        """
        Initializes the Transformer model.

        Args:
            args (ModelArgs): Model arguments containing transformer parameters.
        """
        global world_size, rank
        # 并行度
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        # 当前gpu的序号
        rank = dist.get_rank() if dist.is_initialized() else 0
        # e4m3fn,表示4个数字位，3个指数位
        Linear.dtype = torch.float8_e4m3fn if args.dtype == "fp8" else torch.bfloat16
        super().__init__()
        # 最长seq_len,默认16384
        self.max_seq_len = args.max_seq_len
        # 初始化embedding (102400,2048)
        self.embed = ParallelEmbedding(args.vocab_size, args.dim)
        self.layers = torch.nn.ModuleList()
        for layer_id in range(args.n_layers):
            # 初始化27层神经网络
            self.layers.append(Block(layer_id, args))
        # 均方根归一化层
        self.norm = RMSNorm(args.dim)
        # 反embedding层，按输出维度分割在gpu上
        self.head = ColumnParallelLinear(args.dim, args.vocab_size, dtype=torch.get_default_dtype())
        # precompute_freqs_cis 预计算位置坐标，然后注册到gpu内存
        self.register_buffer("freqs_cis", precompute_freqs_cis(args), persistent=False)

    @torch.inference_mode()
    # 推理模式，不需要保存梯度
    def forward(self, tokens: torch.Tensor, start_pos: int = 0):
        """
        Forward pass for the Transformer model.

        Args:
            tokens (torch.Tensor): Input tensor of token IDs with shape (batch_size, seq_len).
            start_pos (int, optional): Starting position in the sequence for rotary embeddings. Defaults to 0.

        Returns:
            torch.Tensor: Logits tensor of shape (batch_size, vocab_size).
        """
        # 当前序列长度 token->(8,n)
        seqlen = tokens.size(1)
        # 先做embedding,h->(8,s,2048)
        h = self.embed(tokens)
        # 获取计算出来的旋转坐标序列
        freqs_cis = self.freqs_cis[start_pos:start_pos+seqlen]
        mask = None
        if seqlen > 1:
            # 如果是预加载prompt,生成上三角矩阵mask
            mask = torch.full((seqlen, seqlen), float("-inf"), device=tokens.device).triu_(1)
        for layer in self.layers:
            # 神经网逐层计算
            h = layer(h, start_pos, freqs_cis, mask)
        # 归一化后取最后一个值 (8,1,2048)
        h = self.norm(h)[:, -1]
        # 反embedding,获取token对应的vocabulary (8,1,102400)
        logits = self.head(h)
        # 如果并行度>1
        # 需要把所有gpu上的logits聚合起来
        if world_size > 1:
            # 初始化一个张量的list,每个张量都是 (8,1,102400/n)
            all_logits = [torch.empty_like(logits) for _ in range(world_size)]
            # all_gather是把所有gpu上的logits聚合到all_logits上
            dist.all_gather(all_logits, logits)
            # 把logits中的张量序列按照最后一个维度拼接 n个(8,1,102400/n) 拼接成 (8,1,102400）
            logits = torch.cat(all_logits, dim=-1)
        return logits


if __name__ == "__main__":
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda")
    torch.manual_seed(0)
    args = ModelArgs()
    x = torch.randint(0, args.vocab_size, (2, 128))
    model = Transformer(args)
    print(model(x).size())

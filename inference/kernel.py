from typing import Tuple

import torch
import triton
import triton.language as tl
from triton import Config

# triton的核心装饰器，把python代码编译成高性能gpu汇编代码
# 由openAI开发，替代cuda c++,比原生pytorch快2-3倍
@triton.jit
def act_quant_kernel(x_ptr, y_ptr, s_ptr, BLOCK_SIZE: tl.constexpr):
    """
    Quantizes the input tensor `x_ptr` and stores the result in `y_ptr` and the scaling factor in `s_ptr`.

    Args:
        x_ptr (triton.Pointer): Pointer to the input tensor.
        y_ptr (triton.Pointer): Pointer to the output tensor where quantized values will be stored.
        s_ptr (triton.Pointer): Pointer to the output tensor where scaling factors will be stored.
        BLOCK_SIZE (tl.constexpr): The size of the block to be processed by each program instance.

    Returns:
        None
    """
    # pid是当前线程id，每个pid对应gpu上一个并行执行块
    pid = tl.program_id(axis=0)
    # 当前线程处理元素的位移，举例：
    # block_size是4,pid是2，tl.arrange(0,4)是[0,1,2,3]
    # 2 * 4 + [0,1,2,4] = [8,9,10,11]
    # 第二个线程块处理 8，9，10，11
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # x_ptr是输入数组x在gpu显存中的起始指针，x_ptr+offs 获取当前线程要处理数据块
    # to(tl.float32) 转成gpu识别的float32
    x = tl.load(x_ptr + offs).to(tl.float32)
    # x数据库做绝对值之后取最大值，然后除以448，作为归一化因子scale
    # 为什么是448？是因为bfloat8的最大值是 +-240，这个值可以覆盖bfloat8
    s = tl.max(tl.abs(x)) / 448.
    # 对x数据库除以缩放因子，获取y
    y = x / s
    # 把y 转换成y_ptr对应数组的元素类型，应该是float32
    y = y.to(y_ptr.dtype.element_ty)
    # 把y 保存到y_ptr对应数组的位置
    tl.store(y_ptr + offs, y)
    # 把缩放因子保存到s_ptr+pid的位置
    tl.store(s_ptr + pid, s)

# 量化权重矩阵，目的是把x压缩保存
def act_quant(x: torch.Tensor, block_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Quantizes the input tensor `x` using block-wise quantization.

    Args:
        x (torch.Tensor): The input tensor to be quantized. Must be contiguous and its last dimension size must be divisible by `block_size`.
        block_size (int, optional): The size of the blocks to be used for quantization. Default is 128.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
            - The quantized tensor with dtype `torch.float8_e4m3fn`.
            - A tensor of scaling factors with dtype `torch.float32`.
    """
    # 先判断x 是内存连续的
    assert x.is_contiguous(), 'Input tensor must be contiguous'
    # x的最后一个维度必须可以被block_size整除
    assert x.size(-1) % block_size == 0, f'Last dimension size must be divisible by block_size (block_size={block_size})'
    # 创造一个和x 一样形状的张量y
    y = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    # *x.size()[:-1] x除了最后一个维度之外的其他维度，比如 x 的形状是（2，3，6），那么*x.size()[:-1] 是（2，3）
    # x.size(-1) // block_size x 的最后一个维度除以block_size, 如果block_size 是2， 那么s的最后一个维度就是 6/2 =3
    # s的形状是（2，3，3），元素类型是float32
    s = x.new_empty(*x.size()[:-1], x.size(-1) // block_size, dtype=torch.float32)
    # x.numel() 是x的总元素个数，block_size 是数据块的大小，cdiv(a, b) = (a + b - 1) // b
    # 最后算出来的就是要处理x的所有元素，需要多少个块
    grid = lambda meta: (triton.cdiv(x.numel(), meta['BLOCK_SIZE']), )
    # 调用act_quant_kernel，把x 分块存储到y 里面，把缩放因子存到s 里面
    act_quant_kernel[grid](x, y, s, BLOCK_SIZE=block_size)
    return y, s

# 这里又是依赖triton处理器
@triton.jit
def weight_dequant_kernel(x_ptr, s_ptr, y_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    """
    Dequantizes weights using the provided scaling factors and stores the result.

    Args:
        x_ptr (tl.pointer): Pointer to the quantized weights.
        s_ptr (tl.pointer): Pointer to the scaling factors.
        y_ptr (tl.pointer): Pointer to the output buffer for dequantized weights.
        M (int): Number of rows in the weight matrix.
        N (int): Number of columns in the weight matrix.
        BLOCK_SIZE (tl.constexpr): Size of the block for tiling.

    Returns:
        None
    """
    # 当前线程块的行索引
    pid_m = tl.program_id(axis=0)
    # 当前线程块的列索引
    pid_n = tl.program_id(axis=1)
    # 用列的数量/块大小，得出需要多少线程
    n = tl.cdiv(N, BLOCK_SIZE)
    # 当前线程要处理的行数据的位移
    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # 当前线程要处理的列数据的位移
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # offs_m[:, None] 把一维向量转换成二维张量，比如
    # [8, 9, 10, 11] → [[ 8],
    #                   [ 9],
    #                   [10],
    #                   [11]]
    #  offs_n[None, :] 把一维向量转成二维张量，比如
    # [16, 17, 18, 19] → [[16, 17, 18, 19]]
    # offs_m[:, None] 是 4*1 的张量，*N 之后还是4*1，offs_n[None, :] 是1*4的张量
    # 张量广播算法：(4,1) + (1,4) → (4,4)
    offs = offs_m[:, None] * N + offs_n[None, :]
    # offs_m[:, None] < M 检查行索引是否小于矩阵总行数M
    # offs_n[None, :] < N 检查列索引是否小于矩阵总列数N
    # 这一步是在矩阵计算中防止内存访问越界，最后根据矩阵广播算法 (4,1) + (1,4) → (4,4)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    # 把x_ptr对应offsets处的数据块加载到x
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    # 把缩放因子加载到s
    s = tl.load(s_ptr + pid_m * n + pid_n)
    # 计算得到y
    y = x * s
    # 把y数据块存储到y_ptr对应的位置处
    tl.store(y_ptr + offs, y, mask=mask)


# 权重矩阵去量化，目的是x解压缩
def weight_dequant(x: torch.Tensor, s: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """
    Dequantizes the given weight tensor using the provided scale tensor.

    Args:
        x (torch.Tensor): The quantized weight tensor of shape (M, N).
        s (torch.Tensor): The scale tensor of shape (M//block_size, N//block_size).
        block_size (int, optional): The block size to use for dequantization. Defaults to 128.

    Returns:
        torch.Tensor: The dequantized weight tensor of the same shape as `x`.

    Raises:
        AssertionError: If `x` or `s` are not contiguous or if their dimensions are not 2.
    """
    # 判断是否内存连续
    assert x.is_contiguous() and s.is_contiguous(), 'Input tensors must be contiguous'
    # x,s 必须只有两个维度，行维度和列维度
    assert x.dim() == 2 and s.dim() == 2, 'Input tensors must have 2 dimensions'
    # 取出x的两个维度
    M, N = x.size()
    # 初始化和x形状相同的y
    y = torch.empty_like(x, dtype=torch.get_default_dtype())
    # 算出y 按block_size分割之后需要的线程数
    grid = lambda meta: (triton.cdiv(M, meta['BLOCK_SIZE']), triton.cdiv(N, meta['BLOCK_SIZE']))
    # 调用weight_dequant_kernel计算出y
    weight_dequant_kernel[grid](x, s, y, M, N, BLOCK_SIZE=block_size)
    return y

# 三重循环生成 3*3*4= 36 个config配置
fp8_gemm_configs = [
    Config({'BLOCK_SIZE_M': block_m, 'BLOCK_SIZE_N': block_n, 'BLOCK_SIZE_K': 128}, num_stages=num_stages, num_warps=8)
    for block_m in [16, 32, 64] for block_n in [32, 64, 128] for num_stages in [3, 4, 5, 6]
]

# deepseek 编写的高性能矩阵乘法，从效果上相当于 pytorch的matmul
@triton.autotune(configs=fp8_gemm_configs, key=['N', 'K'])
@triton.jit
def fp8_gemm_kernel(a_ptr, b_ptr, c_ptr,
                    a_s_ptr, b_s_ptr,
                    M, N: tl.constexpr, K: tl.constexpr,
                    BLOCK_SIZE_M: tl.constexpr,
                    BLOCK_SIZE_N: tl.constexpr,
                    BLOCK_SIZE_K: tl.constexpr):
    """
    Performs a matrix multiplication operation on FP8 matrices with scaling factors.

    Args:
        a_ptr (tl.tensor): Pointer to the first input matrix A.
        b_ptr (tl.tensor): Pointer to the second input matrix B.
        c_ptr (tl.tensor): Pointer to the output matrix C.
        a_s_ptr (tl.tensor): Pointer to the scaling factors for matrix A.
        b_s_ptr (tl.tensor): Pointer to the scaling factors for matrix B.
        M (int): Number of rows in matrix A and C.
        N (tl.constexpr): Number of columns in matrix B and C.
        K (tl.constexpr): Number of columns in matrix A and rows in matrix B.
        BLOCK_SIZE_M (tl.constexpr): Block size for the M dimension.
        BLOCK_SIZE_N (tl.constexpr): Block size for the N dimension.
        BLOCK_SIZE_K (tl.constexpr): Block size for the K dimension.

    Returns:
        None
    """
    # 当前线程块的行索引
    pid_m = tl.program_id(axis=0)
    # 当前线程块的列索引
    pid_n = tl.program_id(axis=1)
    # K 是A的列维度和B的行维度，是中间维度
    # k 是K按照block_size 分割之后需要的线程数，比如K是1024，block_size_k是64，则k 为16
    k = tl.cdiv(K, BLOCK_SIZE_K)
    # 当前线程在M(行维度)上的偏移值，%M是为了让偏移量不越界
    offs_m = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    # 当前线程在N(列维度)上的偏移值
    offs_n = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    # offs_k 是从0 到 block_size的一维向量
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    # 找到当前线程要处理的矩阵A的内存偏移量（在gpu显存中）
    # 矩阵A是内存连续的，a_ptr是矩阵A的起始内存，offs_m[:, None] 是每行的偏移量，K是每一行的元素个数，offs_m[:, None] * K 就是每一行的内存基址
    # offs_k[None, :] 是列偏移，这个可以这么理解，就是每个线程只处理 block_size * block_size 这么一小块数据，所以偏移就是block_size
    # 综上，a_ptrs 是矩阵A中要处理元素的偏移量矩阵
    a_ptrs = a_ptr + offs_m[:, None] * K + offs_k[None, :]
    # 与  a_ptrs类似，这个是要处理的矩阵B的元素的偏移量矩阵
    b_ptrs = b_ptr + offs_n[None, :] * K + offs_k[:, None]
    # a_s_ptr 指向的是缩放因子的起始位置，a_s_ptr + offs_m * k是矩阵A当前数据块缩放因子的位置
    a_s_ptrs = a_s_ptr + offs_m * k
    # b_s_ptr + (offs_n // BLOCK_SIZE_K) * k 是矩阵B当前数据块缩放因子的位置
    # 矩阵B的缩放因子是按N维的列快存储的，所以offs_n // BLOCK_SIZE_K 是找到当前的列块，然后 *k是找到当前的位置
    b_s_ptrs = b_s_ptr + (offs_n // BLOCK_SIZE_K) * k
    # 初始化累加器，是一个（BLOCK_SIZE_M，BLOCK_SIZE_N）的零张量
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for i in range(k):
        # 把要处理的矩阵A的数据块加载到 a
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - i * BLOCK_SIZE_K, other=0.0)
        # 把要处理的矩阵B的数据块加载到 b
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - i * BLOCK_SIZE_K, other=0.0)
        # 加载矩阵A的缩放因子到a_s
        a_s = tl.load(a_s_ptrs)
        # 加载矩阵B的缩放因子到b_s
        b_s = tl.load(b_s_ptrs)
        # tl.dot(a, b) 是 a @ b，然后 * a_s[:, None] * b_s[None, :] 乘以各自的缩放因子，得出的结果累加到accumulator
        accumulator += tl.dot(a, b) * a_s[:, None] * b_s[None, :]
        # 换到下一个块，因为根据矩阵乘法，矩阵A的m列所有元素 @ 矩阵B的n行所有元素，才能得到矩阵c 在（m,n）处的值
        a_ptrs += BLOCK_SIZE_K
        b_ptrs += BLOCK_SIZE_K
        a_s_ptrs += 1
        b_s_ptrs += 1
    # 转换accumulator的元素类型，生成矩阵c
    c = accumulator.to(c_ptr.dtype.element_ty)
    # 把c的所有元素load 到c_ptrs的对应位置上
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, c, mask=mask)


# 计算 a和b 的矩阵乘法
def fp8_gemm(a: torch.Tensor, a_s: torch.Tensor, b: torch.Tensor, b_s: torch.Tensor):
    """
    Perform a matrix multiplication using FP8 precision.

    Args:
        a (torch.Tensor): The first input matrix, must be contiguous.
        a_s (torch.Tensor): The scaling factor for the first input matrix, must be contiguous.
        b (torch.Tensor): The second input matrix, must be contiguous.
        b_s (torch.Tensor): The scaling factor for the second input matrix, must be contiguous.

    Returns:
        torch.Tensor: The result of the matrix multiplication.
    """
    # 要求a内存连续
    assert a.is_contiguous() and b.is_contiguous(), 'Input tensors must be contiguous'
    # 要求b内存连续
    assert a_s.is_contiguous() and b_s.is_contiguous(), 'Scaling factor tensors must be contiguous'
    # K是矩阵a的列维度值
    K = a.size(-1)
    # M是矩阵a的行维度值，a.numel()是a的元素个数,除以列维度就是行维度
    M = a.numel() // K
    # N是矩阵b的行维度值
    N = b.size(0)
    # 初始化一个空矩阵C,前面的维度都和a相同，最后的列维度和b相同
    c = a.new_empty(*a.size()[:-1], N, dtype=torch.get_default_dtype())
    # 计算数据块的网格数量
    grid = lambda META: (triton.cdiv(M, META['BLOCK_SIZE_M']), triton.cdiv(N, META['BLOCK_SIZE_N']))
    # 调用fp8_gemm_kernel进行按块累加计算
    fp8_gemm_kernel[grid](a, b, c, a_s, b_s, M, N, K)
    # 最后得出 a @ b的结果c,效果和pytorch.matmul相同，只是性能会高很多
    return c

import os
import shutil
from argparse import ArgumentParser
from glob import glob
from tqdm import tqdm, trange

import torch
from safetensors.torch import safe_open, save_file


mapping = {
     # embed 层可以按gpu分割，按输出分割
    "embed_tokens": ("embed", 0),
    # input归一化层不可以按gpu分割
    "input_layernorm": ("attn_norm", None),
    # attention后的归一化层不可以分割
    "post_attention_layernorm": ("ffn_norm", None),
    # query 权重矩阵可以分割，按输出分割
    "q_proj": ("wq", 0),
    # query 权重低秩分解矩阵A,不用分割
    "q_a_proj": ("wq_a", None),
    # query 权重低秩归一化层，不用分割
    "q_a_layernorm": ("q_norm", None),
    # query 权重低秩分解矩阵B,可以分割，按输出分割
    "q_b_proj": ("wq_b", 0),
    # k,v 权重低秩分解矩阵A,不用分割
    "kv_a_proj_with_mqa": ("wkv_a", None),
    # k,v 权重低秩归一化层，不用分割
    "kv_a_layernorm": ("kv_norm", None),
    # k,v 权重低秩分解矩阵B,可以分割，按输出分割
    "kv_b_proj": ("wkv_b", 0),
    # attention完成后的线性层，可以分割，按输入分割
    "o_proj": ("wo", 1),
    # moe的门网络，不可以分割
    "gate": ("gate", None),
    # 门网络w1权重矩阵，按输出分割
    "gate_proj": ("w1", 0),
    # 门网络w2权重矩阵，按输入分割
    "down_proj": ("w2", 1),
    # 门网络w3权重矩阵，按输出分割
    "up_proj": ("w3", 0),
    # 归一化层，不可以分割
    "norm": ("norm", None),
    # 输出层，按输出分割
    "lm_head": ("head", 0),
    # scale层，不可以分割
    "scale": ("scale", None),
}


# 把专家网络按照并行度拆分到不同的文件下，方便gpu分别加载
def main(hf_ckpt_path, save_path, n_experts, mp):
    """
    Converts and saves model checkpoint files into a specified format.

    Args:
        hf_ckpt_path (str): Path to the directory containing the input checkpoint files.
        save_path (str): Path to the directory where the converted checkpoint files will be saved.
        n_experts (int): Total number of experts in the model.
        mp (int): Model parallelism factor.
        
    Returns:
        None
    """
    # 设置线程数 8
    torch.set_num_threads(8)
    # 本地专家数量 = 专家数量/并行度
    n_local_experts = n_experts // mp
    # 每个并行度设置一个状态字典
    state_dicts = [{} for _ in range(mp)]
    # glob 返回符合正则的所有文件list, tqdm 把文件转换成迭代器
    for file_path in tqdm(glob(os.path.join(hf_ckpt_path, "*.safetensors"))):
        # safe_open 把safetensors文件转成tensors张量参数
        with safe_open(file_path, framework="pt", device="cpu") as f:
            # 对每一个key重命名
            for name in f.keys():
                # 跳过 model.layers.61
                if "model.layers.61" in name:
                    continue
                # 根据name获取张量
                param: torch.Tensor = f.get_tensor(name)
                # 去掉model.前缀
                if name.startswith("model."):
                    name = name[len("model."):]
                #  自注意力self_attn替换成 attn
                name = name.replace("self_attn", "attn")
                #  全连接层mlp 替换成ffn
                name = name.replace("mlp", "ffn")
                # 权重缩放因子 weight_scale_inv 替换成 scale
                name = name.replace("weight_scale_inv", "scale")
                # 评估分数偏移 e_score_correction_bias 替换成 bias
                name = name.replace("e_score_correction_bias", "bias")
                # key 取name split之后倒数第二个字符串
                key = name.split(".")[-2]
                assert key in mapping, f"Key {key} not found in mapping"
                # 从mapping中取出 new_key和dim维度
                new_key, dim = mapping[key]
                # 用新key替换旧key
                name = name.replace(key, new_key)
                # 针对每个并行度分别处理
                for i in range(mp):
                    # 先保存param
                    new_param = param
                    # 如果不是共享专家
                    if "experts" in name and "shared_experts" not in name:
                        # 取出专家的索引
                        idx = int(name.split(".")[-3])
                        # 根据索引判断本地专家是否在这个处理器上, 不在的话过滤
                        if idx < i * n_local_experts or idx >= (i + 1) * n_local_experts:
                            continue
                    # 如果算子可拆分
                    elif dim is not None:
                        # dim是0的话表示输出维度，1表示输入维度，param.size(dim)取出了算子权重矩阵的拆分维度的大小
                        assert param.size(dim) % mp == 0, f"Dimension {dim} must be divisible by {mp}"
                        # 本地保存的数量 = 维度/并行度，比如 输出维度是3072，并行度是8， 则share_size = 384
                        shard_size = param.size(dim) // mp
                        # narrow的作用是截取，把param 的dim维度 截取 i*shared_size 到 （i+1）*shared_size 这一段，contiguous 是把截取出来的张量转成连续存储
                        new_param = param.narrow(dim, i * shard_size, shard_size).contiguous()
                    # 把截取后算子矩阵保存到state_dicts里面
                    state_dicts[i][name] = new_param
    # 新建目录
    os.makedirs(save_path, exist_ok=True)
    # trange 是tdmq+range,把并行度转成迭代器
    for i in trange(mp):
        # 按照并行度，把state_dicts保存成新的model-mp.safetensors文件
        save_file(state_dicts[i], os.path.join(save_path, f"model{i}-mp{mp}.safetensors"))
    # 获取所有的token文件
    for file_path in glob(os.path.join(hf_ckpt_path, "*token*")):
        # 根据save_path和文件名构建新的路径
        new_file_path = os.path.join(save_path, os.path.basename(file_path))
        # 把 token文件保存到新路径下
        shutil.copyfile(file_path, new_file_path)


if __name__ == "__main__":
    parser = ArgumentParser()
    #原始路径
    parser.add_argument("--hf-ckpt-path", type=str, required=True)
    #新路径
    parser.add_argument("--save-path", type=str, required=True)
    #专家数量
    parser.add_argument("--n-experts", type=int, required=True)
    #并行度
    parser.add_argument("--model-parallel", type=int, required=True)
    args = parser.parse_args()
    assert args.n_experts % args.model_parallel == 0, "Number of experts must be divisible by model parallelism"
    main(args.hf_ckpt_path, args.save_path, args.n_experts, args.model_parallel)

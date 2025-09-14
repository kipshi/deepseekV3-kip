import os
import json
from argparse import ArgumentParser
from glob import glob
from tqdm import tqdm

import torch
from safetensors.torch import load_file, save_file

from kernel import weight_dequant

# 对权重矩阵的元素进行缩放，根据模型参数中的权重因子
def main(fp8_path, bf16_path):
    """
    Converts FP8 weights to BF16 and saves the converted weights.

    This function reads FP8 weights from the specified directory, converts them to BF16,
    and saves the converted weights to another specified directory. It also updates the
    model index file to reflect the changes.

    Args:
    fp8_path (str): The path to the directory containing the FP8 weights and model index file.
    bf16_path (str): The path to the directory where the converted BF16 weights will be saved.

    Raises:
    KeyError: If a required scale_inv tensor is missing for a weight.

    Notes:
    - The function assumes that the FP8 weights are stored in safetensor files.
    - The function caches loaded safetensor files to optimize memory usage.
    - The function updates the model index file to remove references to scale_inv tensors.
    """
    # 设置torch的数据类型，bfloat16占据两个字节
    torch.set_default_dtype(torch.bfloat16)
    # 建立对应的目录
    os.makedirs(bf16_path, exist_ok=True)
    # 模型参数当前保存的目录
    model_index_file = os.path.join(fp8_path, "model.safetensors.index.json")
    with open(model_index_file, "r") as f:
        # 获取模型参数
        model_index = json.load(f)
    # 获取权重的map映射
    weight_map = model_index["weight_map"]
    
    # Cache for loaded safetensor files
    loaded_files = {}
    fp8_weight_names = []

    # Helper function to get tensor from the correct file
    def get_tensor(tensor_name):
        """
        Retrieves a tensor from the cached safetensor files or loads it from disk if not cached.

        Args:
            tensor_name (str): The name of the tensor to retrieve.

        Returns:
            torch.Tensor: The retrieved tensor.

        Raises:
            KeyError: If the tensor does not exist in the safetensor file.
        """
        # 根据张量名称获取文件名称
        file_name = weight_map[tensor_name]
        if file_name not in loaded_files:
            file_path = os.path.join(fp8_path, file_name)
            # 用gpu加载张量文件，并且把加载之后的tensor_name->tensor 保存在loaded_files里面
            loaded_files[file_name] = load_file(file_path, device="cuda")

        return loaded_files[file_name][tensor_name]
    # 获取safetensors的所有文件
    safetensor_files = list(glob(os.path.join(fp8_path, "*.safetensors")))
    # 排序
    safetensor_files.sort()
    # 遍历safetensor_files
    for safetensor_file in tqdm(safetensor_files):
        # 获取目录的路径
        file_name = os.path.basename(safetensor_file)
        # current_state_dict 为 tensor_name->tensor
        current_state_dict = load_file(safetensor_file, device="cuda")
        loaded_files[file_name] = current_state_dict
        
        new_state_dict = {}
        for weight_name, weight in current_state_dict.items():
            # 权重如果是缩放因子的倒数，忽略
            if weight_name.endswith("_scale_inv"):
                continue
            # 如果权重矩阵的元素只有一个字节，是fp8类型
            elif weight.element_size() == 1:  # FP8 weight
                # 说明是权重因子
                scale_inv_name = f"{weight_name}_scale_inv"
                try:
                    # Get scale_inv from the correct file
                    scale_inv = get_tensor(scale_inv_name)
                    # 把权重因子加入到fp8权重名
                    fp8_weight_names.append(weight_name)
                    # 把权重矩阵从fp8 扩展为bfloat16
                    new_state_dict[weight_name] = weight_dequant(weight, scale_inv)
                except KeyError:
                    print(f"Warning: Missing scale_inv tensor for {weight_name}, skipping conversion")
                    # 如果找不到权重因子，就保持原矩阵
                    new_state_dict[weight_name] = weight
            else:
                # 保持原矩阵
                new_state_dict[weight_name] = weight

        # 构造新文件的路径
        new_safetensor_file = os.path.join(bf16_path, file_name)
        # 把经过元素缩放的权重矩阵保存到新路径下
        save_file(new_state_dict, new_safetensor_file)
        
        # Memory management: keep only the 2 most recently used files
        if len(loaded_files) > 2:
            # 如果文件数大于2， 删除旧文件
            oldest_file = next(iter(loaded_files))
            del loaded_files[oldest_file]
            torch.cuda.empty_cache()
    
    # Update model index
    # 模型参数文件
    new_model_index_file = os.path.join(bf16_path, "model.safetensors.index.json")
    for weight_name in fp8_weight_names:
        scale_inv_name = f"{weight_name}_scale_inv"
        if scale_inv_name in weight_map:
            # 因为已经对权重矩阵的元素进行了缩放，所以不用再保存权重因子
            weight_map.pop(scale_inv_name)
    with open(new_model_index_file, "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f, indent=2)
        

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--input-fp8-hf-path", type=str, required=True)
    parser.add_argument("--output-bf16-hf-path", type=str, required=True)
    args = parser.parse_args()
    main(args.input_fp8_hf_path, args.output_bf16_hf_path)
    

import os
import json
from argparse import ArgumentParser
from typing import List

import torch
import torch.distributed as dist
from transformers import AutoTokenizer
from safetensors.torch import load_model

from model import Transformer, ModelArgs


def sample(logits, temperature: float = 1.0):
    """
    Samples a token from the logits using temperature scaling.

    Args:
        logits (torch.Tensor): The logits tensor for token predictions.
        temperature (float, optional): Temperature for scaling logits. Defaults to 1.0.

    Returns:
        torch.Tensor: The sampled token.
    """
    # logits是预测的tokens的概率,除以temperature之后，相当于放大了数值
    logits = logits / max(temperature, 1e-5)
    # 将logits进行归一化操作，每个元素先取指数e^zi,然后除以所有元素指数和
    probs = torch.softmax(logits, dim=-1)
    # torch.empty_like(probs) 创建和probs形状相同的空张量，
    # exponential_(1)对这个空张量填充指数分布exp(1)的随机数，
    # probs.div() 用pros的每个元素除这个指数分布的元素
    # argmax(dim=-1) 取最大的元素，其实就是通过指数分布的随机噪声改变取得的最大概率的token
    return probs.div_(torch.empty_like(probs).exponential_(1)).argmax(dim=-1)


# 真正推理的函数
@torch.inference_mode()
def generate(
    model: Transformer,
    prompt_tokens: List[List[int]],
    max_new_tokens: int,
    eos_id: int,
    temperature: float = 1.0
) -> List[List[int]]:
    """
    Generates new tokens based on the given prompt tokens using the specified model.

    Args:
        model (Transformer): The transformer model used for token generation.
        prompt_tokens (List[List[int]]): A list of lists containing the prompt tokens for each sequence.
        max_new_tokens (int): The maximum number of new tokens to generate.
        eos_id (int): The end-of-sequence token ID.
        temperature (float, optional): The temperature value for sampling. Defaults to 1.0.

    Returns:
        List[List[int]]: A list of lists containing the generated tokens for each sequence.
    """
    # prompt_tokens 是一批提示词，把他转成 batch_size * length的矩阵
    prompt_lens = [len(t) for t in prompt_tokens]
    assert max(prompt_lens) <= model.max_seq_len, f"Prompt length exceeds model maximum sequence length (max_seq_len={model.max_seq_len})"
    # 提示词的length+生成的token length不能大于模型的最大生成length
    total_len = min(model.max_seq_len, max_new_tokens + max(prompt_lens))
    # len(prompt_length)是batch_size, total_len 就是sequence_length, 把这个矩阵传给cuda
    tokens = torch.full((len(prompt_tokens), total_len), -1, dtype=torch.long, device="cuda")
    for i, t in enumerate(prompt_tokens):
        # 每个单独的行张量，初始化为提示词的向量
        tokens[i, :len(t)] = torch.tensor(t, dtype=torch.long, device="cuda")
    # 初始位置是0
    prev_pos = 0
    # 初始化结束张量, batch_size * 1 的向量，每个元素标识这个对话的token是否生成完成
    finished = torch.tensor([False] * len(prompt_tokens), device="cuda")
    # 创建一个掩码矩阵，和tokens矩阵一样的形状 batch_size * sequence, tokens中不为-1的元素都是true, 也就是说已经被提示词token填充的都是false
    prompt_mask = tokens != -1
    # 从提示词结束的地方开始生成token，直到生成最大允许生成的token为止
    for cur_pos in range(min(prompt_lens), total_len):
        # 把0到cur_pos-1的tokens传给model, 生成第cur_pos处的token
        logits = model.forward(tokens[:, prev_pos:cur_pos], prev_pos)
        if temperature > 0:
            # 如果设置了temperature,就采样
            next_token = sample(logits, temperature)
        else:
            # 否则取概率值最大的那个
            next_token = logits.argmax(dim=-1)
        # torch.where(condition, x, y) 如果condition为true, 选x, 否则选y, 如果这个token在prompt中已经存在，就取prompt，否则取生成的token
        # 因为模型是从最短的prompt结尾处开始生成的，所以对于较长的prompt,可能会被覆盖掉，为了避免这种情况要做判断
        next_token = torch.where(prompt_mask[:, cur_pos], tokens[:, cur_pos], next_token)
        # 把next_token放到cur_pos上面
        tokens[:, cur_pos] = next_token
        # logical_and（x,y）是对x,y做逻辑与操作，如果prompt_mask为false，说明是生成的token, next_token = eos_id, 说明这个生成的token是结束标志位
        # 则finished对应的位置设置为finish
        finished |= torch.logical_and(~prompt_mask[:, cur_pos], next_token == eos_id)
        # prev_pos 更新为cur_pos，所以下次只传 cur_pos+1 这一个token就可以了，因为自注意力机制已经缓存了之前所有token生成的key,value
        prev_pos = cur_pos
        # 如果全部都结束了，就中断，不用等到生成total_len
        if finished.all():
            break
    completion_tokens = []
    # 把tokens张量转成list,遍历这个tokens_list
    for i, toks in enumerate(tokens.tolist()):
        # 取出prompt提示词外新生成的token
        toks = toks[prompt_lens[i]:prompt_lens[i]+max_new_tokens]
        if eos_id in toks:
            # 如果看到eos_id这个中止token, 就取到eos_id为止
            toks = toks[:toks.index(eos_id)]
        completion_tokens.append(toks)
    # 返回新生成的token
    return completion_tokens

# 模型预测主方法
def main(
    ckpt_path: str,
    config: str,
    input_file: str = "",
    interactive: bool = True,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
) -> None:
    """
    Main function to load the model and perform interactive or batch text generation.

    Args:
        ckpt_path (str): Path to the model checkpoint directory.
        config (str): Path to the model configuration file.
        input_file (str, optional): Path to a file containing input prompts. Defaults to "".
        interactive (bool, optional): Whether to run in interactive mode. Defaults to True.
        max_new_tokens (int, optional): Maximum number of new tokens to generate. Defaults to 100.
        temperature (float, optional): Temperature for sampling. Defaults to 1.0.
    """
    # world_size 是参与当前计算的gpu数量
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    # rank 是当前进程的全局唯一序号
    rank = int(os.getenv("RANK", "0"))
    # local_rank 是当前进程在本地机器上的唯一序号
    # 比如有四台机器，8个gpu,rank 是6，在本地的编号是2
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    if world_size > 1:
        # 如果有多台机器，初始化 NVIDIA Collective Communications Library，即英伟达的多节点并行计算库
        # 这样可以进行all_reduce, all_gather等操作
        dist.init_process_group("nccl")
    global print
    if rank != 0:
        # 如果不是全局第一个进程，不打印日志
        # lambda *_, **__: None 是个空lambda函数
        print = lambda *_, **__: None
    # 分布式推理默认操作，当前进程使用gpu设备
    torch.cuda.set_device(local_rank)
    # 设置torch的默认数据类型是 bfloat16
    torch.set_default_dtype(torch.bfloat16)
    # 设置并行度为8
    torch.set_num_threads(8)
    # 设置torch的随机因子为965
    torch.manual_seed(965)
    with open(config) as f:
        # 从文件中加载模型参数
        args = ModelArgs(**json.load(f))
    # 打印模型参数
    print(args)
    with torch.device("cuda"):
        # 初始化transformer模型，即deepseek
        # 这里权重矩阵都是随机生成的
        model = Transformer(args)
    # 加载tokenizer模型，这个模型的作用是把character转化为token
    tokenizer = AutoTokenizer.from_pretrained(ckpt_path)
    # 这一步是检验模型能否正常运行。类似于网络的ping命令
    # tokenizer.encode("DeepSeek") 把deepseek转成token数组
    # generate() 生成两个字符
    # tokenizer.decode 把token 转换成charactor
    tokenizer.decode(generate(model, [tokenizer.encode("DeepSeek")], 2, -1, 1.)[0])
    # 上一步模型运行正常后，把safetensors中的权重加载到model中
    load_model(model, os.path.join(ckpt_path, f"model{rank}-mp{world_size}.safetensors"))

    # 如果是交互模式
    if interactive:
        messages = []
        # 循环不停止
        while True:
            if world_size == 1:
                # 只有一个gpu, 直接接受用户输入
                prompt = input(">>> ")
            elif rank == 0:
                # 多gpu, 且当前进程是全局第一个进程， 把用户的输入广播到其他gpu下
                prompt = input(">>> ")
                objects = [prompt]
                dist.broadcast_object_list(objects, 0)
            else:
                # 多gpu, 且当前进程不是全局第一个进程，广播一个空object, 然后获取rank=0的进程获取到的 user_prompt
                objects = [None]
                dist.broadcast_object_list(objects, 0)
                prompt = objects[0]
            if prompt == "/exit":
                # 用户输入是 /exit，结束交互
                break
            elif prompt == "/clear":
                # 用户输入是 /clear, 清空历史消息
                messages.clear()
                continue
            # 用户的输入塞到messages这个list里面
            messages.append({"role": "user", "content": prompt})
            # 把整个messages list 作为输入，进行token编码
            prompt_tokens = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
            # 编码后的token 传给大模型
            completion_tokens = generate(model, [prompt_tokens], max_new_tokens, tokenizer.eos_token_id, temperature)
            # 模型生成结果做decode解码操作
            completion = tokenizer.decode(completion_tokens[0], skip_special_tokens=True)
            # 打印模型生成的结果
            print(completion)
            # 塞到历史消息里
            messages.append({"role": "assistant", "content": completion})
    else:
        # 非交互模式，一次性生成
        with open(input_file) as f:
            # 从文件中读取 prompts
            prompts = [line.strip() for line in f.readlines()]
        assert len(prompts) <= args.max_batch_size, f"Number of prompts exceeds maximum batch size ({args.max_batch_size})"
        # 把所有的prompts 编码成list<list>, 每个list是一个prompt
        prompt_tokens = [tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True) for prompt in prompts]
        # 把 编码后的prompts 塞给大模型
        completion_tokens = generate(model, prompt_tokens, max_new_tokens, tokenizer.eos_token_id, temperature)
        # 大模型返回结果批量解码
        completions = tokenizer.batch_decode(completion_tokens, skip_special_tokens=True)
        # 打印所有结果
        for prompt, completion in zip(prompts, completions):
            print("Prompt:", prompt)
            print("Completion:", completion)
            print()

    if world_size > 1:
        # 如果是多gpu,最后要结束所有gpu上运行的进程
        dist.destroy_process_group()


if __name__ == "__main__":
    """
    Command-line interface for distributed text generation.

    Arguments:
        --ckpt-path (str): Path to the model checkpoint directory.
        --config (str): Path to the model configuration file.
        --input-file (str, optional): File containing prompts for batch processing.
        --interactive (bool, optional): Enable interactive mode for generating text.
        --max-new-tokens (int, optional): Maximum number of new tokens to generate. Defaults to 200.
        --temperature (float, optional): Temperature for sampling. Defaults to 0.2.

    Raises:
        AssertionError: If neither input-file nor interactive mode is specified.
    """
    parser = ArgumentParser()
    parser.add_argument("--ckpt-path", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--input-file", type=str, default="")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.2)
    args = parser.parse_args()
    assert args.input_file or args.interactive, "Either input-file or interactive mode must be specified"
    main(args.ckpt_path, args.config, args.input_file, args.interactive, args.max_new_tokens, args.temperature)

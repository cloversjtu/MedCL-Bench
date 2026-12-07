# utils/param_counter.py
from typing import Iterable, Tuple, Dict
import re
import torch
from torch import nn

def count_params(model: nn.Module) -> Dict[str, int]:
    """返回总参数 & 可训练参数（个数，而不是字节）。"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}

def count_params_by_name(
    model: nn.Module,
    include_patterns: Iterable[str],
    trainable_only: bool = False,
) -> int:
    """
    只统计名字里匹配某些模式的参数（比如 'lora', 'adapter', 'ia3'）。
    默认统计匹配到的全部参数；trainable_only=True 仅统计可训练的。
    """
    regexes = [re.compile(p, re.IGNORECASE) for p in include_patterns]
    n = 0
    for name, p in model.named_parameters():
        if any(r.search(name) for r in regexes):
            if (not trainable_only) or p.requires_grad:
                n += p.numel()
    return n

def human(n: int) -> str:
    """把参数个数转成人类可读（M、B）。"""
    if n >= 1_000_000_000:
        return f"{n/1_000_000_000:.2f}B"
    if n >= 1_000_000:
        return f"{n/1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n/1_000:.2f}K"
    return str(n)

def print_param_report(model: nn.Module, adapter_keywords=("lora", "adapter", "ia3", "adalora")):
    stats = count_params(model)
    adapter_all = count_params_by_name(model, adapter_keywords, trainable_only=False)
    adapter_train = count_params_by_name(model, adapter_keywords, trainable_only=True)

    print("="*60)
    print("Parameter Report")
    print(f"Total params:        {stats['total']:>12,d}  ({human(stats['total'])})")
    print(f"Trainable params:    {stats['trainable']:>12,d}  ({human(stats['trainable'])})")
    print(f"Frozen params:       {stats['total']-stats['trainable']:>12,d}  ({human(stats['total']-stats['trainable'])})")
    if adapter_all > 0:
        print("-"*60)
        print(f"Adapter* total:      {adapter_all:>12,d}  ({human(adapter_all)})")
        print(f"Adapter* trainable:  {adapter_train:>12,d}  ({human(adapter_train)})")
    print("="*60)

def iter_trainable_parameters(model: nn.Module):
    """供优化器使用——确保只交给优化器可训练参数。"""
    for p in model.parameters():
        if p.requires_grad:
            yield p

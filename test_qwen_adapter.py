#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import argparse
import torch
import json
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
)

from utils.data_unified import get_unified_dataloaders
from safetensors.torch import load_file as safe_load

import sys
import inspect

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CUR_DIR)

if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

import CPT4DST.test_multi_label as tml
print("[DEBUG import] using CPT4DST.test_multi_label from:", tml.__file__)

from CPT4DST.test_multi_label import test_model_seq2seq
from model.adapter_qwen import QwenAdapterWrapper

try:
    from peft import LoraConfig, get_peft_model, TaskType
    HAS_PEFT = True
except Exception:
    HAS_PEFT = False


def torch_load_weights(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_any_state_dict(ckpt_dir: str):
    st_path = os.path.join(ckpt_dir, "model.safetensors")
    if os.path.exists(st_path):
        return safe_load(st_path)
    bin_path = os.path.join(ckpt_dir, "pytorch_model.bin")
    if os.path.exists(bin_path):
        return torch_load_weights(bin_path)
    raise FileNotFoundError(f"No model.safetensors or pytorch_model.bin under {ckpt_dir}")


def quick_adapter_effect_check(wrapper, tokenizer):
    wrapper.eval()
    device = next(wrapper.parameters()).device

    text = "Question: What is hypertension?\nAnswer:"
    inp = tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():
        wrapper.set_active_task("BioASQ")
        out1 = wrapper(**inp).logits

        wrapper.set_active_task("GAD")
        out2 = wrapper(**inp).logits

    diff = (out1 - out2).abs().max().item()
    print(f"[SANITY] max|logits(BioASQ)-logits(GAD)| = {diff:.6e}", flush=True)


def merge_task_jsons(saving_dir: str, task_ids):
    final_root = os.path.join(saving_dir, "FINAL")
    merged = []

    for tid in task_ids:
        p = os.path.join(final_root, tid, "generated_responses.json")
        if not os.path.exists(p):
            print(f"[MERGE] missing: {p}", flush=True)
            continue
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            for x in data:
                if isinstance(x, dict) and "task_id" not in x:
                    x["task_id"] = tid
                merged.append(x)
        elif isinstance(data, dict):
            data.setdefault("task_id", tid)
            merged.append(data)
        else:
            print(f"[MERGE] unknown json type in {p}: {type(data)}", flush=True)

    outp = os.path.join(final_root, "generated_responses.json")
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    print(f"[MERGE] wrote merged file: {outp}  (#items={len(merged)})", flush=True)


def load_base_model_and_tokenizer_like_old(args):
    model_checkpoint = args.hf_ckpt_dir
    lower_ckpt = model_checkpoint.lower()
    is_qwen = "qwen" in lower_ckpt

    common_kwargs = {}
    if is_qwen:
        common_kwargs["trust_remote_code"] = True

    tokenizer = AutoTokenizer.from_pretrained(
        model_checkpoint,
        use_fast=(not is_qwen),
        **common_kwargs,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        torch_dtype = torch.bfloat16 if major >= 8 else torch.float16
    else:
        torch_dtype = torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_checkpoint,
        torch_dtype=torch_dtype,
        **common_kwargs,
    )

    with torch.no_grad():
        first_param = next(model.parameters())
        print("[DEBUG test_hf/base] ckpt =", model_checkpoint)
        print("[DEBUG test_hf/base] weight_sum =", float(first_param.sum().cpu()))

    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id

    return model, tokenizer, is_qwen


def load_adapter_or_olora_model_and_tokenizer(args, task_ids, is_qwen):
    ckpt = args.hf_ckpt_dir
    cl_mode = args.CL.upper()

    common_kwargs = {}
    if is_qwen:
        common_kwargs["trust_remote_code"] = True

    config = AutoConfig.from_pretrained(
        ckpt,
        **common_kwargs,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        ckpt,
        use_fast=(not is_qwen),
        **common_kwargs,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        torch_dtype = torch.bfloat16 if major >= 8 else torch.float16
    else:
        torch_dtype = torch.float32

    if cl_mode == "ADAPTER":
        if getattr(config, "is_encoder_decoder", False):
            raise ValueError("ADAPTER 只支持 causal。")

        def strip_known_prefixes(sd: dict):
            prefixes = ["module.", "engine.module.", "cl_model.", "model."]
            best = sd
            best_score = -1

            def score(x):
                s = 0
                s += 10 * int("base_model.model.embed_tokens.weight" in x)
                s += 10 * int("base_model.lm_head.weight" in x)
                s += 5 * int(any(k.startswith("base_model.model.layers.0.") for k in x))
                s += 5 * int(any(k.startswith("layer_adapters.") for k in x))
                s += 5 * int(any(k.startswith("base_model.") for k in x))
                return s

            candidates = [sd]
            for p in prefixes:
                if any(k.startswith(p) for k in sd.keys()):
                    candidates.append({(k[len(p):] if k.startswith(p) else k): v for k, v in sd.items()})

            for cand in candidates:
                sc = score(cand)
                if sc > best_score:
                    best_score = sc
                    best = cand

            print(f"[strip_known_prefixes] best_score={best_score}")
            return best

        raw = load_any_state_dict(ckpt)
        sd = strip_known_prefixes(raw)

        base_model = AutoModelForCausalLM.from_pretrained(
            ckpt,
            torch_dtype=torch_dtype,
            **common_kwargs,
        )

        model = QwenAdapterWrapper(
            base_model=base_model,
            tasks=task_ids,
            bottleneck_size=args.adapter_bottleneck,
        )

        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[ADAPTER LOAD] missing={len(missing)} unexpected={len(unexpected)}")
        if missing:
            print("[ADAPTER LOAD] missing sample:", missing[:50])
        if unexpected:
            print("[ADAPTER LOAD] unexpected sample:", unexpected[:50])
        model.config.use_cache = False

        def sd_has_backbone(sd_dict: dict) -> bool:
            keys = sd_dict.keys()
            return (
                any(k.startswith("base_model.model.layers.") for k in keys) or
                any(k.startswith("base_model.model.embed_tokens.") for k in keys) or
                any(k.startswith("base_model.lm_head.") for k in keys) or
                any(k.startswith("base_model.model.norm.") for k in keys)
            )

        critical_prefix = (
            "base_model.model.embed_tokens.",
            "base_model.model.layers.",
            "base_model.lm_head.",
            "base_model.model.norm.",
        )

        critical_missing = [k for k in missing if k.startswith(critical_prefix)]

        if sd_has_backbone(sd):
            if critical_missing:
                raise RuntimeError(
                    "[ADAPTER LOAD] backbone 权重在 state_dict 中存在，但没有成功 load（key 前缀不匹配）。"
                    f" critical missing sample: {critical_missing[:50]}"
                )
        else:
            if critical_missing:
                print(
                    "[ADAPTER LOAD] NOTE: state_dict 看起来不包含 backbone 权重（可能是 adapter-only ckpt），"
                    "backbone 将使用 from_pretrained 的权重，不做致命校验。"
                )

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model.to(device=device, dtype=torch_dtype).eval()

    elif cl_mode == "OLORA":
        if not HAS_PEFT:
            raise RuntimeError("CL=OLORA 但未安装 peft")

        if getattr(config, "is_encoder_decoder", False):
            base_model = AutoModelForSeq2SeqLM.from_config(config, **common_kwargs)
            task_type = TaskType.SEQ_2_SEQ_LM
        else:
            base_model = AutoModelForCausalLM.from_config(config, **common_kwargs)
            task_type = TaskType.CAUSAL_LM

        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        lcfg = LoraConfig(
            task_type=task_type,
            r=int(getattr(args, "lora_r", 8)),
            lora_alpha=int(getattr(args, "lora_alpha", 16)),
            lora_dropout=float(getattr(args, "lora_dropout", 0.1)),
            bias="none",
            target_modules=target_modules,
        )
        model = get_peft_model(base_model, lcfg)

        raw = load_any_state_dict(ckpt)

        def strip(sd):
            prefixes = ["model.", "module.", "engine.module.", "cl_model.", "wrapper."]
            for p in prefixes:
                if any(k.startswith(p) for k in sd):
                    return {(k[len(p):] if k.startswith(p) else k): v for k, v in sd.items()}
            return sd

        state_dict = strip(raw)

        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"[OLORA LOAD] missing={len(missing)} unexpected={len(unexpected)}")
        if missing:
            print("[OLORA LOAD] missing sample:", missing[:50])
        if unexpected:
            print("[OLORA LOAD] unexpected sample:", unexpected[:50])

        critical_prefix = (
            "base_model.model.embed_tokens.",
            "base_model.model.layers.",
            "base_model.lm_head.",
            "base_model.model.norm.",
        )
        critical_missing = [k for k in missing if k.startswith(critical_prefix)]
        if critical_missing:
            raise RuntimeError(
                "[OLORA LOAD] base backbone 没真正 load 上（很可能权重 key 前缀不匹配）。"
                f" critical missing sample: {critical_missing[:50]}"
            )

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model.to(device=device, dtype=torch_dtype).eval()

    else:
        raise ValueError(f"load_adapter_or_olora_model_and_tokenizer 只应该在 ADAPTER/OLORA 时被调用，现在 CL={cl_mode}")

    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id

    with torch.no_grad():
        first_param = next(model.parameters())
        print("[DEBUG test_hf/adapter_olora] ckpt =", ckpt)
        print("[DEBUG test_hf/adapter_olora] weight_sum =", float(first_param.sum().cpu()))

    return model, tokenizer


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--hf_ckpt_dir",
        type=str,
        required=True,
        help="例如 runs_NLG/Qwen3_0.6b_ord2/VANILLA_EPOCH_5/HF_CKPT",
    )
    p.add_argument(
        "--task_sequence",
        type=str,
        required=True,
        help="例如: 'BioASQ GAD Pubmed_RCT SciFact DRUGLIB LitCovid DDI PubMedQA PubHealth ChemProt'",
    )
    p.add_argument(
        "--data_root",
        type=str,
        default="data/",
        help="data_unified 用的数据根目录",
    )
    p.add_argument(
        "--saving_dir",
        type=str,
        required=True,
        help="例如 runs_NLG/Qwen3_0.6b_ord2/VANILLA_EPOCH_5",
    )
    p.add_argument("--test_batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument(
        "--CL",
        type=str,
        default="VANILLA",
        choices=["VANILLA", "MULTI", "ADAPTER", "L2", "EWC",
                 "REPLAY", "LAMOL", "GEM", "AGEM", "OLORA"],
        help="测试的 CL 模式，必须和训练时相同，ADAPTER/OLORA 会走特殊加载逻辑",
    )
    p.add_argument("--adapter_bottleneck", type=int, default=256,
                   help="Qwen Adapter 的 bottleneck_size，要和训练时一致（只在 CL=ADAPTER 时生效）")
    p.add_argument("--lora_r", type=int, default=8,
                   help="LoRA rank（CL=OLORA 时要和训练相同）")
    p.add_argument("--lora_alpha", type=int, default=16,
                   help="LoRA alpha（CL=OLORA 时要和训练相同）")
    p.add_argument("--lora_dropout", type=float, default=0.1,
                   help="LoRA dropout（CL=OLORA 时要和训练相同）")

    return p.parse_args()


def main():
    args = parse_args()

    task_ids = [t.strip() for t in args.task_sequence.split() if t.strip()]
    if len(task_ids) == 0:
        raise ValueError("task_sequence 解析后为空，请检查参数。")

    cl_mode = args.CL.upper()

    if cl_mode in ["ADAPTER", "OLORA"]:
        is_qwen = ("qwen" in args.hf_ckpt_dir.lower())
        model, tokenizer = load_adapter_or_olora_model_and_tokenizer(args, task_ids, is_qwen)
    else:
        model, tokenizer, is_qwen = load_base_model_and_tokenizer_like_old(args)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if cl_mode not in ["ADAPTER", "OLORA"]:
        model.to(device)

    model.eval()
    model.config.use_cache = False

    class DLArgs:
        pass

    dl_args = DLArgs()
    dl_args.model_checkpoint = args.hf_ckpt_dir
    dl_args.model_type = "causal"
    dl_args.data_root = args.data_root
    dl_args.num_workers = args.num_workers
    dl_args.train_batch_size = args.test_batch_size
    dl_args.valid_batch_size = args.test_batch_size
    dl_args.test_batch_size = args.test_batch_size
    dl_args.task_sequence = task_ids

    train_loaders_all, valid_loaders_all, test_loaders_all, _ = get_unified_dataloaders(dl_args, tokenizer)
    if not test_loaders_all:
        raise ValueError("test_loaders_all 为空，说明 get_unified_dataloaders 没有返回任何 test loader。")

    class EvalArgs:
        pass

    eval_args = EvalArgs()
    eval_args.hf_ckpt_dir = args.hf_ckpt_dir
    eval_args.task_sequence = args.task_sequence
    eval_args.data_root = args.data_root
    eval_args.saving_dir = args.saving_dir
    eval_args.test_batch_size = args.test_batch_size
    eval_args.num_workers = args.num_workers
    eval_args.model_checkpoint = args.hf_ckpt_dir
    eval_args.model_type = "causal"

    final_dir = os.path.join(args.saving_dir, "FINAL")
    os.makedirs(final_dir, exist_ok=True)
    print("[DEBUG test_hf] saving_dir =", final_dir)

    if cl_mode == "ADAPTER":
        wrapper = model
        wrapper.eval()

        with torch.inference_mode():
            quick_adapter_effect_check(wrapper, tokenizer)

            for tid in task_ids:
                if tid not in test_loaders_all:
                    print(f"[WARN] {tid} not in test_loaders_all, skip.")
                    continue

                wrapper.set_active_task(tid)

                test_model_seq2seq(
                    eval_args,
                    wrapper,
                    tokenizer,
                    test_loaders_all[tid],
                    time=f"FINAL/{tid}",
                )

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        merge_task_jsons(args.saving_dir, task_ids)
    else:
        from torch.utils.data import ConcatDataset, DataLoader

        test_datasets = []
        for tid in task_ids:
            if tid in test_loaders_all:
                test_datasets.append(test_loaders_all[tid].dataset)

        if not test_datasets:
            raise ValueError("test_datasets 为空，说明 get_unified_dataloaders 没有返回任何 test loader。")

        concat_test = ConcatDataset(test_datasets)
        any_loader = next(iter(test_loaders_all.values()))
        test_loader = DataLoader(
            concat_test,
            batch_size=any_loader.batch_size,
            shuffle=False,
            collate_fn=any_loader.collate_fn,
            num_workers=any_loader.num_workers,
        )

        with torch.inference_mode():
            test_model_seq2seq(eval_args, model, tokenizer, test_loader, time="FINAL")

    bad_dir = os.path.join(args.saving_dir, "FINAL", "FINAL")
    good_dir = os.path.join(args.saving_dir, "FINAL")

    if os.path.isdir(bad_dir):
        for fn in ["continual_metrics.json", "result.txt"]:
            src = os.path.join(bad_dir, fn)
            if os.path.exists(src):
                dst = os.path.join(good_dir, fn)
                os.replace(src, dst)
                print(f"[FIX] moved {src} -> {dst}")

        try:
            os.rmdir(bad_dir)
            print(f"[FIX] removed empty dir: {bad_dir}")
        except OSError:
            pass


if __name__ == "__main__":
    main()
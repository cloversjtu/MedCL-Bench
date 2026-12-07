#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from utils.data_unified import get_unified_dataloaders
from test_multi_label import test_model_seq2seq
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
)


def load_model_and_tokenizer_for_test(args):
    ckpt = args.model_checkpoint
    print(f"[DEBUG] loading LM for test from: {ckpt}", flush=True)

    config = AutoConfig.from_pretrained(
        ckpt,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        ckpt,
        use_fast=False,
        trust_remote_code=True,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if getattr(config, "is_encoder_decoder", False):
        model = AutoModelForSeq2SeqLM.from_pretrained(
            ckpt,
            config=config,
            trust_remote_code=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            ckpt,
            config=config,
            trust_remote_code=True,
        )

    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id

    print(
        f"[DEBUG] loaded model class = {model.__class__.__name__}, "
        f"is_encoder_decoder={getattr(model.config, 'is_encoder_decoder', False)}",
        flush=True,
    )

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

    return p.parse_args()


def main():
    args = parse_args()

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

    major, _ = torch.cuda.get_device_capability(0)
    torch_dtype = torch.bfloat16 if major >= 8 else torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        model_checkpoint,
        torch_dtype=torch_dtype,
        **common_kwargs,
    )

    with torch.no_grad():
        first_param = next(model.parameters())
        print("[DEBUG test_llama_hf] ckpt =", model_checkpoint)
        print("[DEBUG test_llama_hf] weight_sum =", float(first_param.sum().cpu()))

    args.model_checkpoint = model_checkpoint
    args.model_type = "causal"

    from torch.utils.data import ConcatDataset, DataLoader

    task_ids = [t.strip() for t in args.task_sequence.split() if t.strip()]

    class DLArgs:
        pass

    dl_args = DLArgs()
    dl_args.model_checkpoint = model_checkpoint
    dl_args.model_type = "causal"
    dl_args.data_root = args.data_root
    dl_args.num_workers = args.num_workers
    dl_args.train_batch_size = args.test_batch_size
    dl_args.valid_batch_size = args.test_batch_size
    dl_args.test_batch_size = args.test_batch_size
    dl_args.task_sequence = task_ids

    train_loaders_all, valid_loaders_all, test_loaders_all, _ = \
        get_unified_dataloaders(dl_args, tokenizer)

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

    final_dir = os.path.join(args.saving_dir, "FINAL")
    os.makedirs(final_dir, exist_ok=True)
    print("[DEBUG test_llama_hf] saving_dir =", final_dir)

    test_model_seq2seq(args, model, tokenizer, test_loader, time="FINAL")


if __name__ == "__main__":
    main()
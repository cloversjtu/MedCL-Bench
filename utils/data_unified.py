import json
import os
import re
import random
import torch

from torch.utils.data import Dataset, DataLoader
from functools import partial
from collections import defaultdict
from tqdm import tqdm

from utils.dataloader import (
    collate_fn_GPT2,
    collate_fn_DialoGPT,
    collate_fn,
)

from utils.data_utils import (
    load_pubmedqa,
    load_medqa5,
    load_medqa4,
    load_bioasq,
    load_headqa_subject,
    load_mednli,
    load_medmcqa_subject,
    load_ddi,
    load_gad,
    load_ade,
    load_pubhealth,
    load_litcovid,
    load_scifact,
    load_druglib,
    load_pubmed_rct,
    load_chemprot,
    load_ncbi_disease,
    load_mediqa,
    load_hoc,
)


def _cap_samples(samples, cap, seed=42, stratify=True):
    n = len(samples)
    if cap is None or n <= cap:
        return samples
    rng = random.Random(seed)

    if not stratify:
        return rng.sample(samples, cap)

    buckets = defaultdict(list)
    for s in samples:
        buckets[str(s.get("gold", ""))].append(s)

    alloc = {}
    total = 0
    for lab, buf in buckets.items():
        k = int(round(cap * (len(buf) / n)))
        k = min(k, len(buf))
        alloc[lab] = k
        total += k

    while total < cap:
        candidates = [(lab, len(buckets[lab]) - alloc[lab]) for lab in buckets]
        candidates = [c for c in candidates if c[1] > 0]
        if not candidates:
            break
        lab = max(candidates, key=lambda x: x[1])[0]
        alloc[lab] += 1
        total += 1

    out = []
    for lab, buf in buckets.items():
        k = alloc.get(lab, 0)
        if k > 0:
            out.extend(rng.sample(buf, k))

    if len(out) > cap:
        out = rng.sample(out, cap)
    return out


class UnifiedDataset(Dataset):
    def __init__(self, data, tokenizer, max_len=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return {
            "index": item.get("index"),
            "sentence": item["sentence"],
            "gold": item["gold"],
            "task_id": item.get("task_id", "Unknown"),
        }


def load_split_files(loader_func, base_path, name, ext="json"):
    splits = {}
    for split in ["train", "dev", "test"]:
        file_path = os.path.join(base_path, f"{name.lower()}_{split}.{ext}")
        if os.path.exists(file_path):
            print(f"→ Loading {name} [{split}] from {file_path}")
            splits[split] = loader_func(file_path)
        else:
            print(f"⚠️  Warning: {split} split for {name} not found, skipping.")
            splits[split] = []
    return splits


def collate_fn_t5(data, tokenizer):
    histories = [d.get("sentence") or d.get("history") or "" for d in data]
    replies = [d.get("gold") or d.get("reply") or "" for d in data]
    idx = [d.get("index") for d in data]
    task_ids = [d.get("task_id", "Unknown") for d in data]

    for i, task in enumerate(task_ids):
        t = (task or "").lower()
        s = histories[i].rstrip()
        if t == "pubmedqa":
            s += "\nAnswer with one of: yes / no / maybe."
        elif t in ("medqa4",) or t.startswith(("headqa", "medmcqa")):
            s += "\nAnswer with the letter only (A-D)."
        elif t == "medqa5":
            s += "\nAnswer with the letter only (A-E)."
        elif t == "bioasq":
            s += "\nAnswer yes or no."
        elif t == "ddi":
            s += "\nClassify the interaction. Answer with exactly one label: DDI-false / DDI-mechanism / DDI-effect / DDI-advise / DDI-int."
        elif t == "gad":
            s += "\nAnswer with exactly one: A or B."
        elif t in ("ade", "ade-cls", "ade_cls", "adecls"):
            s += "\nAnswer with exactly one label: pos or neg."
        elif t == "pubhealth":
            s += "\nAnswer with exactly one of: true / false / mixture / unproven."
        elif t == "litcovid":
            s += (
                "\nClassify the topic. You may output one or more labels separated by ';'. "
                "Answer with any of: Prevention / Treatment / Mechanism / Diagnosis / "
                "Transmission / Epidemic Forecasting / Case Report."
            )
        elif t == "mednli":
            s += "\nAnswer with exactly one of: entailment / contradiction / neutral."
        elif t == "scifact":
            s += "\nClassify the claim given the evidence. Answer with exactly one of: SUPPORT / CONTRADICT / NOINFO."
        elif t == "druglib":
            s += "\nAnswer with exactly one of: positive / negative / neutral."
        elif t in ("pubmed-rct", "pubmed_rct", "pubmedrct"):
            s += "\nClassify the sentence role. Answer with exactly one of: background / objective / methods / results / conclusions."
        elif t == "chemprot":
            s += "\nClassify the chemical–gene relation. Answer with exactly one of: CPR:3 / CPR:4 / CPR:5 / CPR:6 / CPR:9 / false."
        else:
            s += "\nAnswer briefly with a single label."
        histories[i] = s

    input_dict = tokenizer(
        histories,
        max_length=1024,
        padding=True,
        truncation=True,
        return_tensors="pt"
    )

    labels = tokenizer(
        replies,
        max_length=512,
        padding=True,
        truncation=True,
        return_tensors="pt"
    ).input_ids
    labels = labels.long()
    pad_id = tokenizer.pad_token_id
    labels[labels == pad_id] = -100

    batch = {
        "input_ids": input_dict["input_ids"],
        "attention_mask": input_dict["attention_mask"],
        "labels": labels,
        "index": idx,
        "sentence_original": histories,
        "gold_original": replies,
        "task_id": task_ids,
    }
    return batch


def collate_fn_llama(data, tokenizer):
    histories = [d.get("sentence") or d.get("history") or "" for d in data]
    replies = [d.get("gold") or d.get("reply") or "" for d in data]
    task_ids = [d.get("task_id", "Unknown") for d in data]
    idx = [d.get("index") for d in data]

    for i, task in enumerate(task_ids):
        t = (task or "").lower()
        s = histories[i].rstrip()
        if t == "pubmedqa":
            s += "\nAnswer with one of: yes / no / maybe."
        elif t in ("medqa4",) or t.startswith(("headqa", "medmcqa")):
            s += "\nAnswer with the letter only (A-D)."
        elif t == "medqa5":
            s += "\nAnswer with the letter only (A-E)."
        elif t == "bioasq":
            s += "\nAnswer yes or no."
        elif t == "ddi":
            s += "\nClassify the interaction. Answer with exactly one label: DDI-false / DDI-mechanism / DDI-effect / DDI-advise / DDI-int."
        elif t == "gad":
            s += "\nAnswer with exactly one: A or B."
        elif t in ("ade", "ade-cls", "ade_cls", "adecls"):
            s += "\nAnswer with exactly one label: pos or neg."
        elif t == "pubhealth":
            s += "\nAnswer with exactly one of: true / false / mixture / unproven."
        elif t == "litcovid":
            s += (
                "\nClassify the topic. You may output one or more labels separated by ';'. "
                "Answer with any of: Prevention / Treatment / Mechanism / Diagnosis / "
                "Transmission / Epidemic Forecasting / Case Report."
            )
        elif t == "mednli":
            s += "\nAnswer with exactly one of: entailment / contradiction / neutral."
        elif t == "scifact":
            s += "\nClassify the claim given the evidence. Answer with exactly one of: SUPPORT / CONTRADICT / NOINFO."
        elif t == "druglib":
            s += "\nAnswer with exactly one of: positive / negative / neutral."
        elif t in ("pubmed-rct", "pubmed_rct", "pubmedrct"):
            s += "\nClassify the sentence role. Answer with exactly one of: background / objective / methods / results / conclusions."
        elif t == "chemprot":
            s += "\nClassify the chemical–gene relation. Answer with exactly one of: CPR:3 / CPR:4 / CPR:5 / CPR:6 / CPR:9 / false."
        else:
            s += "\nAnswer briefly with a single label."
        histories[i] = s

    prompt_enc = tokenizer(
        histories,
        add_special_tokens=False,
        padding=False,
        truncation=True,
        max_length=1024,
    )
    answer_enc = tokenizer(
        replies,
        add_special_tokens=False,
        padding=False,
        truncation=True,
        max_length=100,
    )

    if tokenizer.eos_token_id is None:
        tokenizer.eos_token = tokenizer.eos_token or "</s>"

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    input_ids_list = []
    labels_list = []
    attn_list = []

    max_len = 0
    for p_ids, a_ids in zip(prompt_enc["input_ids"], answer_enc["input_ids"]):
        p_ids = p_ids[:900]
        a_ids = a_ids[:100]

        ids = p_ids + a_ids + [tokenizer.eos_token_id]
        labels = [-100] * len(p_ids) + a_ids + [tokenizer.eos_token_id]

        input_ids_list.append(ids)
        labels_list.append(labels)
        attn_list.append([1] * len(ids))

        max_len = max(max_len, len(ids))

    max_len = min(max_len, 1024)

    padded_ids = []
    padded_labels = []
    padded_attn = []
    for ids, labs, attn in zip(input_ids_list, labels_list, attn_list):
        ids = ids[:max_len]
        labs = labs[:max_len]
        attn = attn[:max_len]

        while len(ids) < max_len:
            ids.append(pad_id)
            labs.append(-100)
            attn.append(0)

        padded_ids.append(ids)
        padded_labels.append(labs)
        padded_attn.append(attn)

    batch = {
        "input_ids": torch.tensor(padded_ids, dtype=torch.long),
        "attention_mask": torch.tensor(padded_attn, dtype=torch.long),
        "labels": torch.tensor(padded_labels, dtype=torch.long),
        "index": idx,
        "sentence_original": histories,
        "gold_original": replies,
        "task_id": task_ids,
    }

    if not hasattr(collate_fn_llama, "_debug_printed"):
        print(
            "[DEBUG LLaMA COLLATE] input_ids", batch["input_ids"].shape,
            "labels", batch["labels"].shape,
            "example ids[0][:20] =", batch["input_ids"][0][:20].tolist(),
            "labels[0][:20] =", batch["labels"][0][:20].tolist(),
            flush=True,
        )
        collate_fn_llama._debug_printed = True

    return batch


def make_loader(model_name: str):
    key = model_name.lower()

    if "dialogpt" in key:
        return collate_fn_DialoGPT
    if "gpt2" in key:
        return collate_fn_GPT2
    if "llama" in key:
        return collate_fn_llama
    if "t5" in key:
        return collate_fn_t5

    return collate_fn_t5


class DatasetTrain(Dataset):
    def __init__(self, data, domains=None):
        self.data = data
        self.dataset_len = len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        return item

    def __len__(self):
        return self.dataset_len


def make_test_loader(args, list_sample, tokenizer):
    if 'gpt2' in args.model_checkpoint:
        collate_fn_ = collate_fn_GPT2
    elif 't5' in args.model_checkpoint:
        collate_fn_ = collate_fn_t5
    else:
        raise
    return DataLoader(
        DatasetTrain(list_sample),
        batch_size=args.valid_batch_size,
        shuffle=False,
        collate_fn=partial(collate_fn_, tokenizer=tokenizer)
    )


def get_unified_dataloaders(args, tokenizer):
    collate_fn_ = make_loader(args.model_checkpoint)
    train_loaders, valid_loaders, test_loaders = {}, {}, {}
    train_datasets, val_datasets, test_datasets = {}, {}, {}
    data_root = args.data_root

    for name in args.task_sequence:
        name_lower = name.lower()
        if name_lower == "pubmedqa":
            split_data = load_pubmedqa(os.path.join(args.data_root, "pubmedqa"))
        elif name_lower == "medqa5":
            split_data = load_medqa5(os.path.join(data_root, "medqa5"), dev_frac=0.10)
        elif name_lower in ["medqa4", "medqa_usmle_4"]:
            split_data = load_medqa4(os.path.join(data_root, "medqa4"), dev_frac=0.10, seed=42)
        elif name_lower == "bioasq":
            split_data = load_bioasq(os.path.join(data_root, "bioasq"))
        elif name_lower.startswith("headqa"):
            split_data = load_headqa_subject(os.path.join(data_root, name_lower), name)
        elif name_lower == "mednli":
            split_data = load_mednli(os.path.join(data_root, "mednli"))
        elif name_lower.startswith("medmcqa"):
            split_data = load_medmcqa_subject(os.path.join(data_root, name_lower), name)
        elif name_lower == "ddi":
            split_data = load_ddi(os.path.join(data_root, "ddi"))
        elif name_lower == "gad":
            split_data = load_gad(os.path.join(data_root, "gad"))
        elif name_lower in ["ade", "ade-cls", "ade_cls", "adecls"]:
            split_data = load_ade(os.path.join(data_root, "ade"))
        elif name_lower == "pubhealth":
            split_data = load_pubhealth(os.path.join(data_root, "pubhealth"))
        elif name_lower == "litcovid":
            split_data = load_litcovid(os.path.join(data_root, "litcovid"))
        elif name_lower == "scifact":
            split_data = load_scifact(os.path.join(data_root, "scifact"))
        elif name_lower in ["druglib", "druglib.com", "druglibcom"]:
            split_data = load_druglib(os.path.join(data_root, "druglib"))
        elif name_lower in ["pubmed-rct", "pubmed_rct", "pubmedrct"]:
            split_data = load_pubmed_rct(os.path.join(data_root, "pubmed_rct"))
        elif name_lower in ["chemprot", "chem-prot"]:
            split_data = load_chemprot(os.path.join(data_root, "chemprot"))
        elif name_lower in ["ncbi_disease", "bc5cdr_chemical"]:
            split_data = load_split_files(load_ncbi_disease, data_root, name_lower, ext="jsonl")
        elif name_lower in ["mediqa", "pubmed", "ms2"]:
            split_data = load_split_files(load_mediqa, data_root, name_lower, ext="json")
        elif name_lower in ["hoc"]:
            split_data = load_split_files(load_hoc, data_root, name_lower, ext="json")
        else:
            raise ValueError(f"Unsupported dataset: {name}")

        caps = {"train": 1000, "dev": 500, "test": 500}
        for _sp in ["train", "dev", "test"]:
            if _sp in split_data and isinstance(split_data[_sp], list):
                before = len(split_data[_sp])
                split_data[_sp] = _cap_samples(
                    split_data[_sp],
                    cap=caps[_sp],
                    seed=getattr(args, "seed", 42),
                    stratify=True
                )
                after = len(split_data[_sp])
                print(f"[Downsample] {name} [{_sp}]: {before} -> {after}")

        for split in ["train", "dev", "test"]:
            dataset = UnifiedDataset(split_data[split], tokenizer)
            if split == "train":
                bs = args.train_batch_size
                shuffle = True
            elif split == "dev":
                bs = args.valid_batch_size
                shuffle = False
            else:
                bs = args.test_batch_size
                shuffle = False

            dataloader = DataLoader(
                dataset,
                batch_size=bs,
                shuffle=shuffle,
                collate_fn=partial(collate_fn_, tokenizer=tokenizer),
                num_workers=0
            )

            if split == "train":
                train_datasets[name] = dataset
                train_loaders[name] = dataloader
            elif split == "dev":
                val_datasets[name] = dataset
                valid_loaders[name] = dataloader
            elif split == "test":
                test_datasets[name] = dataset
                test_loaders[name] = dataloader

    return train_loaders, valid_loaders, test_loaders, (train_datasets, val_datasets, test_datasets)
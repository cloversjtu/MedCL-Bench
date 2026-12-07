import json
import re
import os
import math
import random

from torch.utils.data import Dataset, DataLoader
from functools import partial
from collections import defaultdict
from tqdm import tqdm


def _read_json_or_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        first = f.read(1)
        f.seek(0)
        if first == "[":
            return json.load(f)
        else:
            return [json.loads(line) for line in f if line.strip()]


def _normalize_bioasq_gold(g):
    if not g:
        return ""
    t = str(g).strip().lower()
    if t in {"yes", "no"}:
        return t
    m = re.search(r"\b([ab])\b", t)
    if m:
        return "yes" if m.group(1) == "a" else "no"
    m2 = re.search(r":\s*(yes|no)\b", t)
    if m2:
        return m2.group(1)
    return ""


def load_pubmedqa(base_path):
    data = {"train": [], "dev": [], "test": []}

    for split in ["train", "dev", "test"]:
        path = None
        for ext in ("jsonl", "json"):
            p = os.path.join(base_path, f"pubmedqa_{split}.{ext}")
            if os.path.exists(p):
                path = p
                break

        if path is None:
            print(f"⚠️  Warning: pubmedqa_{split}.jsonl/.json not found under {base_path}, skipping.")
            continue

        raw = _read_json_or_jsonl(path)

        print(f"✅ Loaded {len(raw)} {split} samples from {path}")
        for i, sample in enumerate(raw):
            idx = sample.get("index", f"PubMedQA_{split}_{i}")
            text = (sample.get("sentence") or "").strip()
            label = (sample.get("gold") or "").strip()
            if not text or not label:
                continue

            data[split].append({
                "index": idx,
                "sentence": text,
                "gold": label,
                "task_id": "PubMedQA",
            })

        print(f"   → After processing: {len(data[split])} usable samples")
    return data


def load_medqa4(base_dir, dev_frac=0.10, seed=42):
    def _load(name):
        p = os.path.join(base_dir, name)
        if not os.path.isfile(p):
            print(f"⚠️ {p} not found")
            return []
        rows = json.load(open(p, "r", encoding="utf-8"))
        for r in rows:
            r["task_id"] = "MedQA4"
        return rows

    train_all = _load("medqa4_train.json")
    test = _load("medqa4_test.json")

    n = len(train_all)
    k = max(1, int(math.floor(n * dev_frac))) if n > 0 else 0
    rng = random.Random(seed)

    by_label = {"A": [], "B": [], "C": [], "D": []}
    for i, ex in enumerate(train_all):
        by_label.get(ex.get("gold", "").strip()[:1].upper(), []).append((i, ex))

    dev_idx = set()
    for lab, bucket in by_label.items():
        if not bucket:
            continue
        m = int(round(len(bucket) * dev_frac))
        chosen = rng.sample(bucket, m) if m > 0 and len(bucket) >= m else []
        dev_idx.update(i for i, _ in chosen)

    remaining = [i for i in range(n) if i not in dev_idx]
    if len(dev_idx) < k and remaining:
        extra = rng.sample(remaining, k - len(dev_idx))
        dev_idx.update(extra)

    dev = [train_all[i] for i in range(n) if i in dev_idx]
    train = [train_all[i] for i in range(n) if i not in dev_idx]

    return {"train": train, "dev": dev, "test": test}


def load_medqa5(base_path, dev_frac=0.1, seed=42):
    rng = random.Random(seed)

    def _load(name):
        p = os.path.join(base_path, name)
        if not os.path.isfile(p):
            return []
        raw = json.load(open(p))
        out = []
        for s in raw:
            text = (s.get("sentence") or "").strip()
            label = (s.get("gold") or "").strip()
            if not text:
                continue
            out.append({
                "index": s.get("index"),
                "sentence": text,
                "gold": label,
                "task_id": "MedQA5",
            })
        return out

    train = _load("medqa5_train.json")
    test = _load("medqa5_test.json")

    n = len(train)
    k = max(1, int(math.ceil(n * dev_frac))) if n > 0 else 0
    dev_idx = set(rng.sample(range(n), k)) if k > 0 else set()
    dev = [train[i] for i in range(n) if i in dev_idx]
    train = [train[i] for i in range(n) if i not in dev_idx]
    return {"train": train, "dev": dev, "test": test}


def load_bioasq(base_dir):
    def one_split(split):
        for ext in ("jsonl", "json"):
            p = os.path.join(base_dir, f"bioasq_{split}.{ext}")
            if os.path.exists(p):
                raw = _read_json_or_jsonl(p)
                out = []
                for i, ex in enumerate(raw):
                    _id = ex.get("id", f"bioasq_{split}_{i}")
                    sent = (ex.get("sentence") or "").strip()
                    gold_raw = ex.get("gold") or ""
                    gold = _normalize_bioasq_gold(gold_raw)
                    out.append({
                        "index": _id,
                        "sentence": sent,
                        "gold": gold,
                        "task_id": "BioASQ",
                    })
                return out
        return []

    return {
        "train": one_split("train"),
        "dev": one_split("dev"),
        "test": one_split("test"),
    }


def load_headqa_subject(subject_dir: str, subject_name: str):
    splits = {"train": [], "dev": [], "test": []}
    for split in ["train", "dev", "test"]:
        p_json = os.path.join(subject_dir, f"{split}.json")
        p_jsonl = os.path.join(subject_dir, f"{split}.jsonl")
        path = p_json if os.path.exists(p_json) else (p_jsonl if os.path.exists(p_jsonl) else None)
        if not path:
            continue

        items = _read_json_or_jsonl(path)
        out = []
        for i, ex in enumerate(items):
            if ex.get("sentence"):
                sentence = ex["sentence"].strip()
            else:
                q = ex.get("question", "")
                opts = ex.get("options", [])
                lines = [f"Question: {q}"]
                for j, opt in enumerate(opts):
                    lines.append(f"{chr(65 + j)}: {opt}")
                sentence = "\n".join(lines)

            ans_letter = (ex.get("answer_letter") or ex.get("answer") or "").strip()
            if ":" in ans_letter:
                ans_letter = ans_letter.split(":")[0].strip()
            ans_letter = ans_letter[:1].upper()

            out.append({
                "index": ex.get("id", i),
                "sentence": sentence,
                "gold": ans_letter,
                "task_id": subject_name,
            })
        splits[split] = out
    return splits


def load_mednli(base_dir: str):
    def read(split):
        p = os.path.join(base_dir, f"mednli_{split}.json")
        if not os.path.exists(p):
            return []
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        for ex in data:
            ex["task_id"] = "MedNLI"
        return data

    return {
        "train": read("train"),
        "dev": read("dev"),
        "test": read("test"),
    }


def load_mmlu_subject(subject_dir: str, task_name: str, dev_frac_from_train: float = 0.1):
    def pick_file(split: str):
        base = os.path.basename(subject_dir.rstrip("/\\"))
        candidates = [
            os.path.join(subject_dir, f"{base}_{split}.jsonl"),
            os.path.join(subject_dir, f"{base}_{split}.json"),
            os.path.join(subject_dir, f"{split}.jsonl"),
            os.path.join(subject_dir, f"{split}.json"),
        ]
        if split == "val":
            candidates = [
                os.path.join(subject_dir, f"{base}_val.jsonl"),
                os.path.join(subject_dir, f"{base}_validation.jsonl"),
                os.path.join(subject_dir, f"{base}_val.json"),
                os.path.join(subject_dir, f"{base}_validation.json"),
                os.path.join(subject_dir, "val.jsonl"),
                os.path.join(subject_dir, "validation.jsonl"),
                os.path.join(subject_dir, "val.json"),
                os.path.join(subject_dir, "validation.json"),
            ]
        for p in candidates:
            if os.path.exists(p):
                return p
        return None

    def read_and_convert(path):
        if not path:
            return []
        raw = _read_json_or_jsonl(path)
        out = []
        for i, ex in enumerate(raw):
            q = (ex.get("question") or "").strip()
            opts = ex.get("options") or []
            ans = (ex.get("answer_letter") or ex.get("answer") or "").strip()
            if ":" in ans:
                ans = ans.split(":", 1)[0].strip()
            ans = ans[:1].upper()
            lines = [f"Question: {q}"]
            for j, opt in enumerate(opts):
                lines.append(f"{chr(65+j)}: {str(opt).strip()}")
            sentence = "\n".join(lines)
            out.append({
                "index": ex.get("id", i),
                "sentence": sentence,
                "gold": ans,
                "task_id": task_name,
            })
        return out

    p_train = pick_file("train")
    p_val = pick_file("val")
    p_test = pick_file("test")

    train = read_and_convert(p_train)
    dev = read_and_convert(p_val)
    test = read_and_convert(p_test)

    if not test and dev:
        test = dev

    if not dev and train:
        n = len(train)
        k = max(1, int(math.ceil(n * dev_frac_from_train)))
        idx = set(random.sample(range(n), k))
        dev = [train[i] for i in range(n) if i in idx]
        train = [train[i] for i in range(n) if i not in idx]

    return {"train": train, "dev": dev, "test": test}


def load_medmcqa_subject(subject_dir: str, subject_name: str):
    splits = {"train": [], "dev": [], "test": []}
    folder = os.path.basename(subject_dir.rstrip("/\\"))

    def pick(split):
        cands = [
            os.path.join(subject_dir, f"{folder}_{split}.jsonl"),
            os.path.join(subject_dir, f"{split}.jsonl"),
            os.path.join(subject_dir, f"{folder}_{split}.json"),
            os.path.join(subject_dir, f"{split}.json"),
        ]
        for p in cands:
            if os.path.exists(p):
                return p
        return None

    for split_in in ["train", "val", "test"]:
        path = pick(split_in)
        if not path:
            continue
        items = _read_json_or_jsonl(path)
        out = []
        for i, ex in enumerate(items):
            q = (ex.get("question") or "").strip()
            opts = ex.get("options") or []
            ans = (ex.get("answer_letter") or ex.get("answer") or "").strip()
            if not ans:
                if "cop" in ex and ex["cop"]:
                    try:
                        idx = int(ex["cop"]) - 1
                        if 0 <= idx < len(opts):
                            ans = chr(65 + idx)
                        else:
                            ans = ""
                    except Exception:
                        ans = ""
                elif "answer_idx" in ex:
                    try:
                        idx = int(ex["answer_idx"])
                        ans = chr(65 + idx)
                    except Exception:
                        ans = ""
            if ":" in ans:
                ans = ans.split(":", 1)[0].strip()
            ans = ans[:1].upper()

            lines = [f"Question: {q}"]
            for j, opt in enumerate(opts):
                lines.append(f"{chr(65+j)}: {opt}")
            lines.append("Answer with the letter only (A-D).")
            sentence = "\n".join(lines)

            out.append({
                "index": ex.get("id", i),
                "sentence": sentence,
                "gold": ans,
                "task_id": subject_name,
            })

        splits["dev" if split_in == "val" else split_in] = out

    if not splits["test"] and splits["dev"]:
        splits["test"] = list(splits["dev"])
    return splits


ALLOWED_DDI = {"DDI-false", "DDI-mechanism", "DDI-effect", "DDI-advise", "DDI-int"}


def load_ddi(base_dir: str):
    def read(split):
        p_json = os.path.join(base_dir, f"ddi_{split}.json")
        p_jsonl = os.path.join(base_dir, f"ddi_{split}.jsonl")
        path = p_json if os.path.exists(p_json) else (p_jsonl if os.path.exists(p_jsonl) else None)
        if not path:
            print(f"⚠️ DDI [{split}] not found in {base_dir}")
            return []
        rows = json.load(open(path)) if path.endswith(".json") else [
            json.loads(l) for l in open(path, "r", encoding="utf-8") if l.strip()
        ]

        allowed = {"ddi-false", "ddi-mechanism", "ddi-effect", "ddi-advise", "ddi-int"}
        out = []
        for i, ex in enumerate(rows):
            sent = (ex.get("sentence") or ex.get("text") or "").strip()
            lab = str(ex.get("gold") or ex.get("label") or "").strip().lower()
            if not sent or lab not in allowed:
                continue
            out.append({
                "index": ex.get("index", f"DDI_{split}_{i}"),
                "sentence": sent,
                "gold": lab,
                "task_id": "DDI",
            })
        print(f"✅ DDI [{split}] usable {len(out)} from {os.path.basename(path)}")
        return out

    return {"train": read("train"), "dev": read("dev"), "test": read("test")}


def load_gad(base_dir: str):
    def read(split):
        p_json = os.path.join(base_dir, f"gad_{split}.json")
        p_jsonl = os.path.join(base_dir, f"gad_{split}.jsonl")
        path = p_json if os.path.exists(p_json) else (p_jsonl if os.path.exists(p_jsonl) else None)
        if not path:
            print(f"⚠️ GAD [{split}] not found in {base_dir}")
            return []

        rows = json.load(open(path)) if path.endswith(".json") else [
            json.loads(l) for l in open(path, "r", encoding="utf-8") if l.strip()
        ]

        out = []
        for i, ex in enumerate(rows):
            sent = (ex.get("sentence") or "").strip()
            lab = (ex.get("gold") or "").strip()
            lab_low = lab.lower()
            if lab_low in ("a", "b"):
                gold = lab.upper()
            elif "has_relation" in lab_low:
                gold = "A"
            elif "no_relation" in lab_low:
                gold = "B"
            else:
                m = re.search(r"\b([ABab])\b", lab)
                gold = m.group(1).upper() if m else ""

            if not sent or gold not in {"A", "B"}:
                continue

            out.append({
                "index": ex.get("index", f"GAD_{split}_{i}"),
                "sentence": sent,
                "gold": gold,
                "task_id": "GAD",
            })
        print(f"✅ GAD [{split}] usable {len(out)} from {os.path.basename(path)}")
        return out

    return {"train": read("train"), "dev": read("dev"), "test": read("test")}


def load_ade(base_dir: str):
    out = {"train": [], "dev": [], "test": []}

    def pick(split):
        cand = [
            os.path.join(base_dir, f"ade_{split}.jsonl"),
            os.path.join(base_dir, f"ade_{split}.json"),
        ]
        for p in cand:
            if os.path.exists(p):
                return p
        return None

    for split in ["train", "dev", "test"]:
        p = pick(split)
        if not p:
            print(f"⚠️  ADE {split} not found under {base_dir} (looking for ade_{split}.jsonl/.json)")
            out[split] = []
            continue

        rows = _read_json_or_jsonl(p)
        cleaned = []
        for r in rows:
            sent = (r.get("sentence") or "").strip()
            lab = (r.get("gold") or "").strip().lower()
            if not sent or lab not in {"pos", "neg"}:
                continue
            r.setdefault("task_id", "ADE")
            cleaned.append(r)

        out[split] = cleaned
        print(f"✅ ADE {split}: {len(cleaned)} from {p}")
    return out


def _normalize_pubhealth_label(x: str) -> str:
    t = (x or "").strip().lower()
    alias = {
        "partly true": "mixture",
        "partially true": "mixture",
        "mixed": "mixture",
        "unknown": "unproven",
        "unverified": "unproven",
    }
    if t in {"true", "false", "unproven", "mixture"}:
        return t
    return alias.get(t, "")


def load_pubhealth(base_dir: str):
    def one_split(split):
        for ext in ("jsonl", "json"):
            p = os.path.join(base_dir, f"pubhealth_{split}.{ext}")
            if os.path.exists(p):
                raw = _read_json_or_jsonl(p)
                out = []
                for i, ex in enumerate(raw):
                    idx = ex.get("index", f"pubhealth_{split}_{i}")
                    sent = (ex.get("sentence") or "").strip()
                    gold = _normalize_pubhealth_label(ex.get("gold", ""))
                    if not sent or not gold:
                        continue
                    out.append({
                        "index": idx,
                        "sentence": sent,
                        "gold": gold,
                        "task_id": "PubHealth",
                    })
                return out
        return []

    return {
        "train": one_split("train"),
        "dev": one_split("dev"),
        "test": one_split("test"),
    }


def _normalize_litcovid_label_set(text: str) -> str:
    if not text:
        return ""
    aliases = {
        "treatment": "treatment",
        "prevention": "prevention",
        "diagnosis": "diagnosis",
        "transmission": "transmission",
        "mechanism": "mechanism",
        "case report": "case report",
        "case-report": "case report",
        "prognosis": "prognosis",
        "epidemic forecasting": "epidemic forecasting",
        "forecasting": "epidemic forecasting",
        "general": "general",
        "vaccine": "vaccine",
        "vaccines": "vaccine",
        "non-pharmaceutical interventions": "non-pharmaceutical interventions",
        "npi": "non-pharmaceutical interventions",
    }
    parts = re.split(r"[;/\|；]+", str(text).strip())
    mapped = []
    for p in parts:
        t = p.strip().lower()
        if not t:
            continue
        mapped.append(aliases.get(t, t))
    uniq = sorted(set(mapped))
    return ";".join(uniq)


def load_litcovid(base_dir: str):
    def one_split(split):
        for ext in ("jsonl", "json"):
            p = os.path.join(base_dir, f"litcovid_{split}.{ext}")
            if os.path.exists(p):
                raw = _read_json_or_jsonl(p)
                out = []
                for i, ex in enumerate(raw):
                    idx = ex.get("index", f"litcovid_{split}_{i}")
                    sent = (ex.get("sentence") or "").strip()
                    gold = _normalize_litcovid_label_set(ex.get("gold", ""))
                    if not sent or not gold:
                        continue
                    out.append({
                        "index": idx,
                        "sentence": sent,
                        "gold": gold,
                        "task_id": "LitCovid",
                    })
                return out
        return []

    return {
        "train": one_split("train"),
        "dev": one_split("dev"),
        "test": one_split("test"),
    }


def load_scifact(base_dir: str):
    def one_split(split):
        for ext in ("jsonl", "json"):
            p = os.path.join(base_dir, f"scifact_{split}.{ext}")
            if os.path.exists(p):
                rows = _read_json_or_jsonl(p)
                out = []
                for i, ex in enumerate(rows):
                    sent = (ex.get("sentence") or "").strip()
                    gold = (ex.get("gold") or "").strip().upper()
                    if not sent or gold not in {"SUPPORT", "CONTRADICT", "NOINFO"}:
                        continue
                    out.append({
                        "index": ex.get("index", f"scifact_{split}_{i}"),
                        "sentence": sent,
                        "gold": gold,
                        "task_id": "SciFact",
                    })
                return out
        return []

    return {
        "train": one_split("train"),
        "dev": one_split("dev"),
        "test": one_split("test"),
    }


def load_druglib(base_dir: str):
    def one_split(split):
        for ext in ("jsonl", "json"):
            p = os.path.join(base_dir, f"druglib_{split}.{ext}")
            if os.path.exists(p):
                raw = _read_json_or_jsonl(p)
                out = []
                for i, ex in enumerate(raw):
                    idx = ex.get("index", f"DRUGLIB_{split}_{i}")
                    sent = (ex.get("sentence") or "").strip()
                    lab = (ex.get("gold") or "").strip().lower()
                    if lab not in {"positive", "negative", "neutral"} or not sent:
                        continue
                    out.append({
                        "index": idx,
                        "sentence": sent,
                        "gold": lab,
                        "task_id": "DRUGLIB",
                    })
                return out
        return []

    return {
        "train": one_split("train"),
        "dev": one_split("dev"),
        "test": one_split("test"),
    }


def load_pubmed_rct(base_dir: str):
    def one_split(split):
        for ext in ("jsonl", "json"):
            p = os.path.join(base_dir, f"pubmed_rct_{split}.{ext}")
            if os.path.exists(p):
                raw = _read_json_or_jsonl(p)
                out = []
                allow = {"background", "objective", "methods", "results", "conclusions"}
                for i, ex in enumerate(raw):
                    idx = ex.get("index", f"pubmed_rct_{split}_{i}")
                    sent = (ex.get("sentence") or "").strip()
                    lab = (ex.get("gold") or "").strip().lower()
                    if not sent or lab not in allow:
                        continue
                    out.append({
                        "index": idx,
                        "sentence": sent,
                        "gold": lab,
                        "task_id": "Pubmed_RCT",
                    })
                return out
        return []

    return {
        "train": one_split("train"),
        "dev": one_split("dev"),
        "test": one_split("test"),
    }


def load_chemprot(base_dir: str):
    def _read_json_or_jsonl(path):
        if path.endswith(".jsonl"):
            with open(path, "r", encoding="utf-8") as f:
                return [json.loads(l) for l in f]
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def one_split(split):
        for ext in ("jsonl", "json"):
            p = os.path.join(base_dir, f"chemprot_{split}.{ext}")
            if os.path.exists(p):
                raw = _read_json_or_jsonl(p)
                out = []
                for i, ex in enumerate(raw):
                    idx = ex.get("index", f"chemprot_{split}_{i}")
                    sent = (ex.get("sentence") or "").strip()
                    lab = (ex.get("gold") or "").strip()
                    if not sent or not lab:
                        continue
                    ok = lab.lower() == "false" or lab.upper().startswith("CPR:")
                    if not ok:
                        continue
                    if lab.upper().startswith("CPR:"):
                        num = lab.split(":", 1)[1].strip()
                        lab = f"CPR:{num}"
                    else:
                        lab = "false"
                    out.append({
                        "index": idx,
                        "sentence": sent,
                        "gold": lab,
                        "task_id": "ChemProt",
                    })
                return out
        return []

    return {
        "train": one_split("train"),
        "dev": one_split("dev"),
        "test": one_split("test"),
    }


def load_ncbi_disease(path):
    data = [json.loads(l) for l in open(path)]
    return [{"input": " ".join(x["tokens"]), "output": " ".join(x["tags"])} for x in data]


def load_mediqa(path):
    data = json.load(open(path))
    return [{"input": f"summarize: {x['article']}", "output": x["summary"]} for x in data]


def load_hoc(path):
    data = json.load(open(path))
    return [{"input": x["text"], "output": x["labels"]} for x in data]
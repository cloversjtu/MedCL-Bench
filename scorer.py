import os
import re
import json
from collections import defaultdict
from argparse import ArgumentParser
import numpy as np
from tabulate import tabulate


def _normalize_pubmedqa(text: str) -> str:
    t = (text or "").strip().lower()
    if t in {"yes", "no", "maybe"}:
        return t
    hit = [(w, t.find(w)) for w in ("yes", "no", "maybe") if w in t]
    if hit:
        hit.sort(key=lambda x: x[1])
        return hit[0][0]
    if re.search(r"\b(y|true)\b", t):
        return "yes"
    if re.search(r"\b(n|false)\b", t):
        return "no"
    if "uncertain" in t or "unknown" in t or "not sure" in t:
        return "maybe"
    return ""


def _normalize_medqa5(text: str) -> str:
    t = (text or "").strip()
    m = re.search(r"\b([A-Ea-e])\b", t)
    if m:
        return m.group(1).upper()
    return ""


def _normalize_medqa4(text: str) -> str:
    t = (text or "").strip()
    m = re.search(r"\b([A-Da-d])\b", t)
    return m.group(1).upper() if m else ""


def _normalize_bioasq(text: str) -> str:
    t = (text or "").strip().lower()
    return "yes" if t == "yes" else ("no" if t == "no" else "")


def _normalize_headqa(text: str) -> str:
    t = (text or "").strip()
    m = re.search(r"\b([A-Da-d])\b", t)
    if m:
        return m.group(1).upper()
    return ""


def _normalize_mednli(text: str) -> str:
    t = (text or "").strip().lower()
    if t in {"entailment", "contradiction", "neutral"}:
        return t
    if "entail" in t:
        return "entailment"
    if "contra" in t:
        return "contradiction"
    if "neutral" in t:
        return "neutral"
    return ""


def _normalize_medmcqa(text: str) -> str:
    t = (text or "").strip()
    m = re.search(r"\b([A-Da-d])\b", t)
    return m.group(1).upper() if m else ""


def _normalize_ddi(text: str) -> str:
    t = (text or "").strip().lower()
    if t in {"ddi-false", "ddi-mechanism", "ddi-effect", "ddi-advise", "ddi-int"}:
        return t
    for lab in ["ddi-false", "ddi-mechanism", "ddi-effect", "ddi-advise", "ddi-int"]:
        if lab in t:
            return lab
    m = re.search(r"\b(false|mechanism|effect|advise|int)\b", t)
    if m:
        x = m.group(1)
        return "ddi-" + x if x != "false" else "ddi-false"
    return ""


def _normalize_gad(text: str) -> str:
    t = (text or "").strip().lower()
    if t in {"a", "b"}:
        return t.upper()
    if "has_relation" in t:
        return "A"
    if "no_relation" in t:
        return "B"
    m = re.search(r"\b([ab])\b", t)
    return m.group(1).upper() if m else ""


def _normalize_ade(text: str) -> str:
    t = (text or "").strip().lower()
    if t in {"pos", "positive", "adr", "ade", "+", "yes", "y", "true", "1", "present"}:
        return "pos"
    if t in {"neg", "negative", "-", "no", "n", "false", "0", "absent", "none"}:
        return "neg"
    if t in {"a", "b"}:
        return "pos" if t == "a" else "neg"
    if "positive" in t or "adverse" in t:
        return "pos"
    if "negative" in t or "no interaction" in t:
        return "neg"
    return ""


def _normalize_pubhealth(text: str) -> str:
    t = (text or "").strip().lower()
    if t in {"true", "false", "unproven", "mixture"}:
        return t
    hit_order = []
    for tok in ["true", "false", "unproven", "mixture"]:
        if tok in t:
            hit_order.append((tok, t.index(tok)))
    if hit_order:
        hit_order.sort(key=lambda x: x[1])
        return hit_order[0][0]
    aliases = {
        "partly true": "mixture",
        "partially true": "mixture",
        "mixed": "mixture",
        "unknown": "unproven",
        "unverified": "unproven",
    }
    return aliases.get(t, "")


def _normalize_litcovid(text: str) -> str:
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
    parts = re.split(r"[;/\|；]+", str(text).strip().lower())
    mapped = []
    for p in parts:
        t = p.strip()
        if not t:
            continue
        mapped.append(aliases.get(t, t))
    uniq = sorted(set(mapped))
    return ";".join(uniq)


def _normalize_scifact(text: str) -> str:
    t = (text or "").strip().lower()
    if t in {"support", "contradict", "noinfo"}:
        return t.upper()
    for lab in ["support", "contradict", "noinfo"]:
        if lab in t:
            return lab.upper()
    return ""


def _normalize_druglib(text: str) -> str:
    t = (text or "").strip().lower()
    if t in {"positive", "negative", "neutral"}:
        return t
    if t in {"+", "pos"} or "improved" in t or "good" in t:
        return "positive"
    if t in {"-", "neg"} or "worse" in t or "bad" in t:
        return "negative"
    if "neutral" in t or "mixed" in t or "no clear" in t:
        return "neutral"
    for w in ["positive", "negative", "neutral"]:
        if w in t:
            return w
    return ""


def _normalize_pubmed_rct(text: str) -> str:
    t = (text or "").strip().lower()
    allow = {"background", "objective", "methods", "results", "conclusions"}
    if t in allow:
        return t
    for w in allow:
        if w in t:
            return w
    return ""


def _normalize_chemprot(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return ""
    if t.lower() == "false":
        return "false"
    if t.lower().startswith("cpr:"):
        num = t.split(":", 1)[1].strip()
        return f"CPR:{num}"
    return t


def evaluate_MED_QA(results_json):
    per_task = defaultdict(lambda: {"correct": 0, "total": 0})

    for r in results_json:
        task = str(r.get("task_id", "")).strip()
        pred = str(r.get("gold_pre", "")).strip()
        gold = str(r.get("gold_true", "")).strip()

        if task.lower() == "pubmedqa":
            p = _normalize_pubmedqa(pred)
            g = _normalize_pubmedqa(gold)
        elif task.lower() == "medqa5":
            p = _normalize_medqa5(pred)
            g = _normalize_medqa5(gold)
        elif task.lower() == "medqa4":
            p = _normalize_medqa4(pred)
            g = _normalize_medqa4(gold)
        elif task.lower() == "bioasq":
            p = _normalize_bioasq(pred)
            g = _normalize_bioasq(gold)
        elif task.lower().startswith("headqa"):
            p = _normalize_headqa(pred)
            g = _normalize_headqa(gold)
        elif task.lower() == "mednli":
            p = _normalize_mednli(pred)
            g = _normalize_mednli(gold)
        elif task.lower().startswith("medmcqa"):
            p = _normalize_medmcqa(pred)
            g = _normalize_medmcqa(gold)
        elif task.lower() == "ddi":
            p = _normalize_ddi(pred)
            g = _normalize_ddi(gold)
        elif task.lower() == "gad":
            p = _normalize_gad(pred)
            g = _normalize_gad(gold)
        elif task.lower() in {"ade-cls", "ade", "ade_cls", "adecls", "ade_cls_binary"}:
            p = _normalize_ade(pred)
            g = _normalize_ade(gold)
        elif task.lower() == "pubhealth":
            p = _normalize_pubhealth(pred)
            g = _normalize_pubhealth(gold)
        elif task.lower() == "litcovid":
            p = _normalize_litcovid(pred)
            g = _normalize_litcovid(gold)
        elif task.lower() == "scifact":
            p = _normalize_scifact(pred)
            g = _normalize_scifact(gold)
        elif task.lower() == "druglib":
            p = _normalize_druglib(pred)
            g = _normalize_druglib(gold)
        elif task.lower() in ("pubmed-rct", "pubmed_rct", "pubmedrct"):
            p = _normalize_pubmed_rct(pred)
            g = _normalize_pubmed_rct(gold)
        elif task.lower() in {"chemprot", "chem-prot"}:
            p = _normalize_chemprot(pred)
            g = _normalize_chemprot(gold)
        else:
            continue

        per_task[task]["total"] += 1
        if p == g and p != "":
            per_task[task]["correct"] += 1

    per_task_acc = {}
    task_acc_list = []
    total_c, total_n = 0, 0
    for k, v in per_task.items():
        acc = (v["correct"] / v["total"]) if v["total"] > 0 else 0.0
        per_task_acc[k] = acc
        task_acc_list.append(acc)

    macro_acc = (np.mean(task_acc_list) if task_acc_list else 0.0)

    return macro_acc, per_task_acc


STEP_DIR_RE = re.compile(r"^(\d+)_([^/]+)$")


def _safe_load_json(p):
    if os.path.exists(p):
        try:
            with open(p, "r") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def collect_acc_matrix_for_medqa(run_folder, task_order):
    steps = []
    for name in os.listdir(run_folder):
        full = os.path.join(run_folder, name)
        if not os.path.isdir(full):
            continue
        if name in ("FINAL", "FINAL_ALL"):
            steps.append((10**9, "FINAL", full))
        else:
            m = STEP_DIR_RE.match(name)
            if m:
                steps.append((int(m.group(1)), name, full))
    steps.sort(key=lambda x: x[0])

    acc_matrix = []
    step_names = []

    for _, step_name, folder in steps:
        res_path = os.path.join(folder, "generated_responses.json")
        if not os.path.exists(res_path):
            alt = os.path.join(folder, "FINAL", "generated_responses.json")
            res_path = alt if os.path.exists(alt) else None
        if not res_path:
            continue

        results_json = _safe_load_json(res_path)
        if results_json is None:
            continue

        _, per_task_acc = evaluate_MED_QA(results_json)

        row = {t: per_task_acc.get(t, 0.0) for t in task_order}
        acc_matrix.append(row)
        step_names.append(step_name)

    return acc_matrix, step_names


def compute_bwt_fwt(acc_matrix, task_order, step_names, random_baseline=None):
    if not acc_matrix or not step_names:
        return {"BWT": 0.0, "FWT": 0.0}

    T = len(task_order)

    if random_baseline is None:
        random_baseline = {}
        for t in task_order:
            tl = t.strip().lower()
            if tl in ("pubmedqa", "mednli", "scifact", "druglib"):
                random_baseline[t] = 1.0 / 3.0
            elif tl == "medqa5":
                random_baseline[t] = 1.0 / 5.0
            elif tl == "bioasq":
                random_baseline[t] = 1.0 / 2.0
            elif tl.startswith("headqa"):
                random_baseline[t] = 1.0 / 4.0
            elif tl.startswith("mmlu"):
                random_baseline[t] = 1.0 / 4.0
            elif tl == "ddi":
                random_baseline[t] = 1.0 / 5.0
            elif tl in ("gad", "ade"):
                random_baseline[t] = 1.0 / 2.0
            elif tl == "pubhealth":
                random_baseline[t] = 1.0 / 4.0
            elif tl == "litcovid":
                random_baseline[t] = 0.0
            elif tl in ("pubmed-rct", "pubmed_rct", "pubmedrct"):
                random_baseline[t] = 1.0 / 5.0
            elif tl in ("chemprot", "chem-prot"):
                random_baseline[t] = 1.0 / 6.0
            else:
                random_baseline[t] = 0.0

    diag_index = {}
    for j, task in enumerate(task_order):
        prefix = f"{j}_{task}"
        idx = None
        for i, name in enumerate(step_names):
            if name.startswith(prefix):
                idx = i
                break
        if idx is not None:
            diag_index[task] = idx

    if not diag_index:
        return {"BWT": 0.0, "FWT": 0.0}

    if "FINAL" in step_names:
        R_T = acc_matrix[step_names.index("FINAL")]
    else:
        R_T = acc_matrix[-1]

    bwt_terms = []
    for task in task_order:
        j_idx = diag_index.get(task, None)
        if j_idx is None:
            continue
        r_jj = acc_matrix[j_idx].get(task, 0.0)
        r_Tj = R_T.get(task, 0.0)
        bwt_terms.append(r_Tj - r_jj)
    BWT = sum(bwt_terms) / len(bwt_terms) if bwt_terms else 0.0

    fwt_terms = []
    for j, task in enumerate(task_order):
        j_diag = diag_index.get(task, None)
        if j_diag is None:
            continue
        b_j = random_baseline.get(task, 0.0)
        for i in range(j_diag):
            R_ij = acc_matrix[i].get(task, None)
            if R_ij is None:
                continue
            fwt_terms.append(R_ij - b_j)
    FWT = sum(fwt_terms) / len(fwt_terms) if fwt_terms else 0.0

    return {"BWT": BWT, "FWT": FWT}


def score_folder(folder=None, args=None, time='FINAL'):
    if not args:
        parser = ArgumentParser()
        parser.add_argument("--saving_dir", type=str, required=True, help="Run folder")
        parser.add_argument("--task_sequence", nargs="+", default=['BioASQ', 'GAD', 'Pubmed_RCT', 'SciFact', 'DRUGLIB', 'LitCovid', 'DDI', 'PubMedQA', 'PubHealth', 'ChemProt'])
        parser.add_argument("--time", type=str, default="FINAL")
        args = parser.parse_args()
        folder = args.saving_dir
        time = args.time

    os.makedirs(os.path.join(folder, str(time)), exist_ok=True)

    res_path = os.path.join(folder, str(time), "generated_responses.json")
    if not os.path.exists(res_path):
        alt_path = os.path.join(folder, "generated_responses.json")
        res_path = alt_path if os.path.exists(alt_path) else None

    RESULT = []
    if res_path:
        results_json = _safe_load_json(res_path)
        if results_json:
            macro_acc, per_task_acc = evaluate_MED_QA(results_json)
            for t, acc in per_task_acc.items():
                RESULT.append({"Name": t, "ACC": acc})
            RESULT.append({"Name": "AVERAGE(macro)", "ACC": macro_acc})

    print(tabulate(RESULT, headers="keys", tablefmt="github"))
    with open(os.path.join(folder, str(time), "result.txt"), "w") as f:
        f.write(tabulate(RESULT, headers="keys", tablefmt="github"))

    task_order = getattr(args, "task_sequence")
    acc_matrix, step_names = collect_acc_matrix_for_medqa(folder, task_order)

    print("\n[Accuracy Matrix]")
    if acc_matrix:
        matrix_for_print = []
        for step_name, row_dict in zip(step_names, acc_matrix):
            row = [step_name] + [f"{row_dict.get(t, 0.0):.3f}" for t in task_order]
            matrix_for_print.append(row)
        headers = ["Step"] + task_order
        print(tabulate(matrix_for_print, headers=headers, tablefmt="github"))

        with open(os.path.join(folder, str(time), "acc_matrix.json"), "w") as f:
            json.dump({
                "steps": step_names,
                "task_order": task_order,
                "acc_matrix": acc_matrix
            }, f, indent=2)

    bwt_fwt = compute_bwt_fwt(acc_matrix, task_order, step_names, random_baseline=None)
    print("\n[Continual Metrics]")
    print("Steps:", step_names)
    print("BWT:", round(bwt_fwt["BWT"], 6), " FWT:", round(bwt_fwt["FWT"], 6))

    with open(os.path.join(folder, str(time), "continual_metrics.json"), "w") as f:
        json.dump({
            "steps": step_names,
            "task_order": task_order,
            "acc_matrix": acc_matrix,
            "BWT": bwt_fwt["BWT"],
            "FWT": bwt_fwt["FWT"],
        }, f, indent=2)


if __name__ == "__main__":
    score_folder()
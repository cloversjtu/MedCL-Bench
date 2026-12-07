import os
import json
import torch
import numpy
import logging
import random
from tqdm import tqdm
from torch import Tensor
from torch.nn import functional as F
from collections import defaultdict
from utils.dataloader import make_loader
from transformers import GenerationConfig

import re
from utils.data_unified import canonical_labels, verbalize
import torch
import torch.nn.functional as F

EVAL_FORCED_CHOICE = True


def _get_pad_id(tokenizer):
    return tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id


def _normalize_text(s: str) -> str:
    s = (s or "").strip()
    s = s.replace("\u00A0", " ")
    s = re.sub(r"\s+", " ", s)
    return s


def _forward_get_logits(model, input_ids, attention_mask=None):
    out = model(input_ids=input_ids, attention_mask=attention_mask)

    if hasattr(out, "logits"):
        return out.logits

    if isinstance(out, (tuple, list)):
        return out[0]

    if hasattr(out, "last_hidden_state") and hasattr(model, "lm_head"):
        hidden = out.last_hidden_state
        return model.lm_head(hidden)

    raise RuntimeError(
        f"[score_candidates] model.forward 返回 {type(out)}，里头没有 logits，"
        f"而且也找不到 model.lm_head。请确认传进来的是 AutoModelForCausalLM / *ForSeq2SeqLM，"
        f"不要传基础的 AutoModel（只有 encoder/decoder，没有 LM head）."
    )


def _normalize_scifact_free(text: str) -> str:
    t = (text or "").strip().lower()
    if not t:
        return ""

    noinfo_patterns = [
        "noinfo", "no info", "not enough",
        "insufficient", "not sufficient",
        "unknown", "uncertain",
        "cannot determine", "not sure",
    ]
    if any(pat in t for pat in noinfo_patterns):
        return "noinfo"

    if (
        "refute" in t
        or "refutes" in t
        or "refuted" in t
        or "contradic" in t
    ):
        return "contradict"

    if "support" in t:
        if (
            "not support" in t
            or "no support" in t
            or "unsupported" in t
        ):
            return "contradict"
        return "support"

    if t in {"support", "contradict", "noinfo", "no info"}:
        return t.replace(" ", "")

    return ""


def _normalize_litcovid(text: str) -> str:
    if not text:
        return ""
    t = str(text).strip().lower()
    if not t:
        return ""

    aliases_exact = {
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

    labels = set()

    parts = re.split(r"[;,/|\uFF1B；]+", t)
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if p in aliases_exact:
            labels.add(aliases_exact[p])

    if labels:
        return ";".join(sorted(labels))

    if "treat" in t:
        labels.add("treatment")

    if "prevent" in t or "prophylaxis" in t:
        labels.add("prevention")

    if "diagnos" in t or "screening" in t:
        labels.add("diagnosis")

    if "transmiss" in t or "spread" in t:
        labels.add("transmission")

    if "mechanism" in t or "pathogenes" in t or "pathophysiolog" in t:
        labels.add("mechanism")

    if ("case report" in t or "case-report" in t
        or ("case" in t and "patient" in t)):
        labels.add("case report")

    if "prognos" in t or "outcome" in t or "mortality" in t:
        labels.add("prognosis")

    if "forecast" in t or "modeling" in t or "prediction" in t:
        labels.add("epidemic forecasting")

    if "vaccine" in t or "vaccination" in t:
        labels.add("vaccine")

    if ("non-pharmaceutical" in t or "npi" in t
        or "mask" in t or "social distancing" in t
        or "lockdown" in t):
        labels.add("non-pharmaceutical interventions")

    if not labels and ("covid-19" in t or "sars-cov-2" in t or "coronavirus" in t):
        labels.add("general")

    return ";".join(sorted(labels))


def _normalize_for_eval(task_name: str, text: str) -> str:
    t = (task_name or "").lower()
    s = (text or "").strip()
    if t == "litcovid":
        return _normalize_litcovid(s)
    if t == "scifact":
        return _normalize_scifact_free(s)
    return s.lower()


def _forced_choice(task_name: str, pred: str) -> str:
    t = (task_name or "").lower()
    p = _normalize_text(pred).lower()

    if t == "bioasq":
        if re.search(r"\byes\b", p):
            return "yes"
        if re.search(r"\bno\b", p):
            return "no"
        if "true" in p or "correct" in p:
            return "yes"
        if "false" in p or "incorrect" in p:
            return "no"
        if re.search(r"\b(a|option a)\b", p):
            return "yes"
        if re.search(r"\b(b|option b)\b", p):
            return "no"
        return "no"
    if t == "scifact":
        lab = _normalize_scifact_free(p)
        return lab if lab else "noinfo"

    return pred


def _truncate_by_mask(ids, mask, max_len, pad_id):
    if mask is None:
        return ids[:, -max_len:], None
    B, L = ids.shape
    lens = mask.sum(-1).long()
    out_ids = torch.full((B, max_len), pad_id, device=ids.device, dtype=ids.dtype)
    out_mask = torch.zeros((B, max_len), device=mask.device, dtype=mask.dtype)
    for i in range(B):
        l = int(lens[i])
        start = max(0, l - max_len)
        seg = ids[i, start:l]
        mseg = mask[i, start:l]
        out_ids[i, -seg.numel():] = seg
        out_mask[i, -seg.numel():] = mseg
    return out_ids, out_mask


def _score_candidates_decoder_only(model, tokenizer, prompt_ids, attn_mask, candidates, max_prompt_len=640):
    pad_id = _get_pad_id(tokenizer)
    prompt_ids, attn_mask = ensure_left_padded(prompt_ids, attn_mask, pad_id)
    device = prompt_ids.device
    B, L = prompt_ids.size()
    K = len(candidates)

    if L > max_prompt_len:
        prompt_ids = prompt_ids[:, -max_prompt_len:]
        if attn_mask is not None:
            attn_mask = attn_mask[:, -max_prompt_len:]
        L = max_prompt_len

    cand_tok = [tokenizer.encode(c, add_special_tokens=False) for c in candidates]
    max_c_len = max(len(t) for t in cand_tok) if cand_tok else 0
    if max_c_len == 0:
        return [0] * B

    pad_id = _get_pad_id(tokenizer)
    total_len = L + max_c_len

    rep_input = torch.full((B * K, total_len), pad_id, dtype=torch.long, device=device)
    rep_labels = torch.full((B * K, total_len), -100, dtype=torch.long, device=device)
    rep_attn = torch.zeros((B * K, total_len), dtype=torch.long, device=device)

    base_prompt = prompt_ids.unsqueeze(1).expand(-1, K, -1).reshape(B * K, L)
    rep_input[:, :L] = base_prompt

    if attn_mask is not None:
        base_mask = attn_mask.unsqueeze(1).expand(-1, K, -1).reshape(B * K, L)
        rep_attn[:, :L] = base_mask.to(torch.long)
    else:
        rep_attn[:, :L] = 1

    for k, tok in enumerate(cand_tok):
        tlen = min(len(tok), max_c_len)
        if tlen == 0:
            continue
        rows = slice(k, B * K, K)
        tok_t = torch.tensor(tok[:tlen], device=device, dtype=torch.long)
        rep_input[rows, L:L + tlen] = tok_t
        rep_labels[rows, L:L + tlen] = tok_t
        rep_attn[rows, L:L + tlen] = 1

    with torch.inference_mode():
        logits = _forward_get_logits(model, rep_input, rep_attn)
        log_probs = F.log_softmax(logits, dim=-1)

        log_probs = log_probs[:, :-1, :]
        labels_s = rep_labels[:, 1:]

        mask = labels_s.ne(-100)
        gathered = torch.zeros_like(labels_s, dtype=log_probs.dtype)

        gathered[mask] = log_probs[mask].gather(-1, labels_s[mask].unsqueeze(-1)).squeeze(-1)
        nll = -gathered.sum(dim=-1)

    nll = nll.view(B, K)
    best = torch.argmin(nll, dim=-1)
    return best.tolist()


def _score_candidates_encdec(model, tokenizer, prompt_ids, attn_mask, candidates):
    device = prompt_ids.device
    B = prompt_ids.size(0)
    K = len(candidates)

    cand_tok = [tokenizer.encode(c, add_special_tokens=False) for c in candidates]
    max_t = max(len(t) for t in cand_tok) if cand_tok else 0
    if max_t == 0:
        return [0] * B

    labels = torch.full((B * K, max_t), -100, dtype=torch.long, device=device)
    for k, tok in enumerate(cand_tok):
        tlen = len(tok)
        if tlen == 0:
            continue
        rows = slice(k, B * K, K)
        labels[rows, :tlen] = torch.tensor(tok, dtype=torch.long, device=device)

    rep_input = prompt_ids.unsqueeze(1).expand(-1, K, -1).reshape(B * K, -1)
    rep_mask = attn_mask.unsqueeze(1).expand(-1, K, -1).reshape(B * K, -1) if attn_mask is not None else None

    pad_id = _get_pad_id(tokenizer)
    decoder_input_ids = model._shift_right(labels.clone().masked_fill(labels.eq(-100), pad_id))

    with torch.inference_mode():
        out = model(
            input_ids=rep_input,
            attention_mask=rep_mask,
            decoder_input_ids=decoder_input_ids,
        )
        logits = out.logits

        log_probs = F.log_softmax(logits, dim=-1)
        mask = labels.ne(-100)
        gathered = torch.zeros_like(labels, dtype=log_probs.dtype)
        gathered[mask] = log_probs[mask].gather(-1, labels[mask].unsqueeze(-1)).squeeze(-1)
        nll = -gathered.sum(dim=-1)

    nll = nll.view(B, K)
    best = torch.argmin(nll, dim=-1)
    return best.tolist()


TASK_LABELS = {
    "pubmedqa": ["yes", "no", "maybe"],
    "bioasq": ["yes", "no"],
    "medqa4": ["a", "b", "c", "d"],
    "medqa5": ["a", "b", "c", "d", "e"],
    "gad": ["a", "b"],
    "ade": ["pos", "neg"], "ade-cls": ["pos", "neg"], "ade_cls": ["pos", "neg"], "adecls": ["pos", "neg"],
    "pubhealth": ["true", "false", "mixture", "unproven"],
    "mednli": ["entailment", "contradiction", "neutral"],
    "scifact": ["supports", "contradict", "noinfo"],
    "druglib": ["positive", "negative", "neutral"],
    "pubmed_rct": ["background", "objective", "methods", "results", "conclusions"],
    "chemprot": ["cpr:3", "cpr:4", "cpr:5", "cpr:6", "cpr:9", "false"],
    "ddi": ["ddi-false", "ddi-mechanism", "ddi-effect", "ddi-advise", "ddi-int"],
}


def _labels_for_task(task_id: str):
    t = (task_id or "unknown").lower()
    if t.startswith(("headqa", "medmcqa")):
        return ["a", "b", "c", "d"]
    return TASK_LABELS.get(t, None)


def _debug_mask(mask, tag=""):
    if mask is None:
        print(f"[DEBUG PAD] {tag}: attention_mask=None", flush=True)
        return
    first_col = mask[:, 0].sum().item()
    last_col = mask[:, -1].sum().item()
    print(
        f"[DEBUG PAD] {tag}: shape={tuple(mask.shape)}, "
        f"first_col_ones={first_col}, last_col_ones={last_col}",
        flush=True,
    )


def ensure_left_padded(input_ids, attention_mask, pad_token_id: int):
    if attention_mask is None:
        return input_ids, attention_mask

    if input_ids.dim() != 2 or attention_mask.dim() != 2:
        return input_ids, attention_mask

    B, L = input_ids.size()

    first_is_one = attention_mask[:, 0].eq(1)
    last_is_zero = attention_mask[:, -1].eq(0)
    right_like = (first_is_one & last_is_zero).any()

    first_is_zero = attention_mask[:, 0].eq(0)
    last_is_one = attention_mask[:, -1].eq(1)
    left_like = (first_is_zero & last_is_one).any()

    if (not right_like) or left_like:
        return input_ids, attention_mask

    new_ids = torch.full_like(input_ids, pad_token_id)
    new_mask = torch.zeros_like(attention_mask)

    lengths = attention_mask.sum(dim=-1).to(torch.long)
    for i in range(B):
        l = int(lengths[i].item())
        if l <= 0:
            continue
        tokens = input_ids[i, :l]
        new_ids[i, L - l:] = tokens
        new_mask[i, L - l:] = 1

    return new_ids, new_mask


def top_k_top_p_filtering(
        logits: Tensor,
        top_k: int = 0,
        top_p: float = 1.0,
        filter_value: float = -float("Inf"),
        min_tokens_to_keep: int = 1,
) -> Tensor:
    if top_k > 0:
        top_k = min(max(top_k, min_tokens_to_keep), logits.size(-1))
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = filter_value

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        sorted_indices_to_remove = cumulative_probs > top_p
        if min_tokens_to_keep > 1:
            sorted_indices_to_remove[..., :min_tokens_to_keep] = 0
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        logits[indices_to_remove] = filter_value
    return logits


def get_example_inputs(model, tokenizer, prompt_text, device):
    num_attention_heads = model.config.n_head
    hidden_size = model.config.n_embd
    num_layer = model.config.n_layer
    tokenizer.padding_side = "left"
    encodings_dict = tokenizer.batch_encode_plus(prompt_text, padding=True)

    input_ids = torch.tensor(encodings_dict['input_ids'], dtype=torch.int64)
    attention_mask = torch.tensor(encodings_dict['attention_mask'], dtype=torch.float32)
    position_ids = (attention_mask.long().cumsum(-1) - 1)
    position_ids.masked_fill_(position_ids < 0, 0)

    empty_past = []
    batch_size = input_ids.size(0)
    sequence_length = input_ids.size(1)
    past_shape = [2, batch_size, num_attention_heads, 0, hidden_size // num_attention_heads]
    for i in range(num_layer):
        empty_past.append(torch.empty(past_shape).type(torch.float32).to(device))

    return input_ids.to(device), attention_mask.to(device), position_ids.to(device), empty_past


def test_generation_GPT2BATCH(model, tokenizer, input_text, device, do_sample=False, temperature=1.0, top_k=0, top_p=0,
                              max_length=30, task_id=-1):
    eos_token_id = tokenizer.eos_token_id

    input_ids, attention_mask, position_ids, past = get_example_inputs(model, tokenizer, input_text, device)
    batch_size = input_ids.size(0)

    has_eos = torch.zeros(batch_size, dtype=torch.bool).to(device)

    all_token_ids = input_ids.clone()

    for step in range(max_length):

        if task_id == -1:
            outputs = model(input_ids, attention_mask=attention_mask, position_ids=position_ids, past_key_values=past,
                            return_dict=False)
        else:
            outputs = model(input_ids, attention_mask=attention_mask, position_ids=position_ids, past_key_values=past,
                            task_id=task_id, return_dict=False)

        next_token_logits = outputs[0][:, -1, :]

        if do_sample:
            if temperature != 1.0:
                next_token_logits = next_token_logits / temperature
            next_token_logscores = top_k_top_p_filtering(next_token_logits, top_k=top_k, top_p=top_p)
            probs = F.softmax(next_token_logscores, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
        else:
            next_tokens = torch.argmax(next_token_logits, dim=-1)

        has_eos = has_eos | (next_tokens == eos_token_id)
        tokens_to_add = next_tokens.masked_fill(has_eos, eos_token_id)
        all_token_ids = torch.cat([all_token_ids, tokens_to_add.unsqueeze(-1)], dim=-1)

        input_ids = tokens_to_add.clone().detach().reshape([batch_size, 1]).to(device)
        position_ids = (position_ids[:, -1] + 1).reshape(batch_size, 1)
        attention_mask = torch.cat([attention_mask, torch.ones([batch_size, 1]).type_as(attention_mask)], 1).to(device)

        past = list(outputs[1])
        if torch.all(has_eos):
            break

    responses = []
    responses_plain = []
    for i, output in enumerate(all_token_ids):
        responses_plain.append(tokenizer.decode(output, skip_special_tokens=True))
        res = tokenizer.decode(output, skip_special_tokens=True)
        responses.append(res[res.find("[SOS]"):].replace("[SOS]", "").strip())
    return responses, responses_plain


def generate_sample_prev_task(args, model, tokenizer, dataset_dic, task_id_so_far, number_of_sample, time,
                              task_id_adpt=-1):
    device = torch.device(f"cuda:0")
    model.to(device)
    model.eval()
    temp_aug_mem = random.sample(dataset_dic["['sgd_restaurants']"],
                                 min(len(dataset_dic["['sgd_restaurants']"]), number_of_sample))
    temp_aug_sam = random.sample(dataset_dic["['sgd_restaurants']"],
                                 min(len(dataset_dic["['sgd_restaurants']"]), number_of_sample))
    with torch.no_grad():
        if "gpt2" in args.model_checkpoint:
            sample_list = []
            for i in range(int(number_of_sample / (args.valid_batch_size)) + 1):
                if i % 2 == 0 or args.task_type != "E2E":
                    input_batch = [f"[{str(eval(task_id_so_far)[0])}]" for _ in range(args.valid_batch_size)]
                else:
                    input_batch = [f"[{str(eval(task_id_so_far)[0])}-API]" for _ in range(args.valid_batch_size)]
                _, samples = test_generation_GPT2BATCH(model=model,
                                                       tokenizer=tokenizer,
                                                       input_text=input_batch,
                                                       device=device,
                                                       max_length=300,
                                                       do_sample=True,
                                                       top_p=0.9,
                                                       temperature=1.1,
                                                       task_id=task_id_adpt)
                sample_list += samples
    sample_list = random.sample(sample_list, min(len(sample_list), number_of_sample))
    for i in range(len(temp_aug_mem)):
        temp_aug_mem[i]["history_reply"] = f"{sample_list[i].strip()} {tokenizer.eos_token}"
    for i in range(len(temp_aug_sam)):
        samp = sample_list[i].strip()
        samp = samp.replace(f"[{str(eval(task_id_so_far)[0])}]", "")
        samp = samp.replace(f"[{str(eval(task_id_so_far)[0])}-API]", "")
        temp_aug_sam[i]["history_reply"] = f"{samp} {tokenizer.eos_token}"

    temp_aug = temp_aug_mem + temp_aug_sam
    if not os.path.exists(f'{args.saving_dir}/{time}'):
        os.makedirs(f'{args.saving_dir}/{time}')
    with open(f'{args.saving_dir}/{time}' + f'/{task_id_so_far}_generated.json', 'w') as fp:
        json.dump(temp_aug, fp, indent=4)
    return temp_aug


def _expand_cands_with_space(cands):
    out = []
    for c in cands:
        c = (c or "").strip()
        if not c:
            continue
        out.append(c)
        out.append(" " + c)
    return out


def _score_candidates_decoder_only_bestof2(model, tokenizer, prompt_ids, attn_mask, candidates, max_prompt_len=640):
    c2 = _expand_cands_with_space(candidates)
    best2 = _score_candidates_decoder_only(
        model, tokenizer, prompt_ids, attn_mask, c2, max_prompt_len=max_prompt_len
    )
    return [k // 2 for k in best2]


def test_model_seq2seq(args, model, tokenizer, test_loader, time="FINAL"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    core = model
    core.to(device)
    core.eval()
    results = []

    cfg = getattr(core, "config", None)
    is_enc_dec = bool(cfg is not None and getattr(cfg, "is_encoder_decoder", False))
    is_decoder_only = not is_enc_dec
    ckpt = (getattr(args, "model_checkpoint", "") or "").lower()

    if is_decoder_only:
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        base = getattr(core, "base_model", core)
        if getattr(base, "config", None) is not None:
            base.config.pad_token_id = tokenizer.pad_token_id
            base.config.eos_token_id = tokenizer.eos_token_id

    pad_id = _get_pad_id(tokenizer)
    eos_id = getattr(tokenizer, "eos_token_id", None)

    for _, batch in enumerate(tqdm(test_loader), 0):
        if "encoder_input" in batch:
            input_ids = batch["encoder_input"].to(device)
        else:
            input_ids = batch["input_ids"].to(device)

        attn_mask = batch.get("attention_mask", None)
        if attn_mask is not None:
            attn_mask = attn_mask.to(device)
            if attn_mask.dtype != torch.long:
                attn_mask = attn_mask.to(torch.long)

        B = input_ids.size(0)

        task_ids = batch.get("task_id", ["Unknown"] * B)
        if isinstance(task_ids, torch.Tensor):
            task_ids = task_ids.tolist()
        if not isinstance(task_ids, (list, tuple)):
            task_ids = [task_ids] * B
        task_ids = [str(t) for t in task_ids]
        if len(task_ids) != B:
            task_ids = [task_ids[0]] * B

        sent_orig = batch.get("sentence_original", [""] * B)
        idxs = batch.get("index", [None] * B)

        if "gold_original" in batch:
            gold_true_list = batch["gold_original"]
        elif "reply" in batch:
            gold_true_list = batch["reply"]
        elif "gold" in batch:
            gold_true_list = batch["gold"]
        elif "labels" in batch:
            gold_true_list = [
                tokenizer.decode(batch["labels"][i], skip_special_tokens=True)
                for i in range(B)
            ]
        else:
            gold_true_list = [""] * B

        is_cls_batch = ("gold_original" in batch) or ("labels" in batch)
        if not is_cls_batch:
            for t in set([x.lower() for x in task_ids]):
                if (canonical_labels(t) or _labels_for_task(t)) is not None:
                    is_cls_batch = True
                    break

        preds = [""] * B

        if is_cls_batch:
            grp = defaultdict(list)
            for i, t in enumerate(task_ids):
                grp[(t or "Unknown").lower()].append(i)

            for tname, idx_list in grp.items():
                tn_lower = (tname or "Unknown").lower()
                cands = canonical_labels(tn_lower) or _labels_for_task(tn_lower)

                sub_ids = input_ids[idx_list]
                sub_mask = attn_mask[idx_list] if attn_mask is not None else None

                if cands and is_decoder_only and EVAL_FORCED_CHOICE:
                    best = _score_candidates_decoder_only_bestof2(
                        core, tokenizer, sub_ids, sub_mask, cands
                    )
                    for j, k in zip(idx_list, best):
                        preds[j] = cands[k]

                elif cands and is_enc_dec:
                    best = _score_candidates_encdec(
                        core, tokenizer, sub_ids, sub_mask, cands
                    )
                    for j, k in zip(idx_list, best):
                        preds[j] = cands[k]

                else:
                    with torch.no_grad():
                        gen = core.generate(
                            input_ids=sub_ids,
                            attention_mask=sub_mask,
                            max_new_tokens=64,
                            do_sample=False,
                            num_beams=1,
                            pad_token_id=pad_id,
                            eos_token_id=eos_id,
                        )
                    texts = tokenizer.batch_decode(gen, skip_special_tokens=True)
                    for j, txt in zip(idx_list, texts):
                        t = (txt or "").strip()
                        if "\n" in t:
                            t = t.splitlines()[0].strip()
                        preds[j] = t

        else:
            if ("gpt2" in ckpt) or ("dialogpt" in ckpt):
                value_batch, _ = test_generation_GPT2BATCH(
                    model=core,
                    tokenizer=tokenizer,
                    input_text=[b + "[SOS]" for b in batch["history"]],
                    device=device,
                    max_length=100,
                )
                preds = value_batch
            else:
                with torch.no_grad():
                    gen = core.generate(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        max_new_tokens=100,
                        do_sample=False,
                        num_beams=1,
                        pad_token_id=pad_id,
                        eos_token_id=eos_id,
                    )
                texts = tokenizer.batch_decode(gen, skip_special_tokens=True)
                preds = [(t or "").strip() for t in texts]

        for i in range(B):
            tn = task_ids[i]
            g = gold_true_list[i]
            p = preds[i]

            tn_lower = (tn or "").lower()

            p = verbalize(tn, p)

            if EVAL_FORCED_CHOICE and tn_lower != "litcovid":
                p = _forced_choice(tn, p)

            p = (p or "").strip()

            results.append({
                "task_id": tn,
                "index": idxs[i],
                "sentence_original": sent_orig[i],
                "gold_true": g,
                "gold_pre": p,
            })

    os.makedirs(f"{args.saving_dir}/{time}", exist_ok=True)
    with open(f"{args.saving_dir}/{time}/generated_responses.json", "w") as fp:
        json.dump(results, fp, indent=4)


def _collect_label_space_from_loader(test_loader, tokenizer):
    label_set = set()
    for batch in test_loader:
        B = len(next(iter(batch.values())))
        if "gold_original" in batch:
            for g in batch["gold_original"]:
                g_norm = (g or "").strip()
                if g_norm:
                    label_set.add(g_norm)
        elif "labels" in batch:
            for i in range(B):
                g = tokenizer.decode(batch["labels"][i], skip_special_tokens=True)
                g_norm = (g or "").strip()
                if g_norm:
                    label_set.add(g_norm)
        else:
            continue
        if len(label_set) >= 50:
            break

    label_list = sorted(label_set)
    return label_list


def eval_task_simple(args, model, tokenizer, test_loader, task_name: str, max_new_tokens: int = 32):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    core = model
    core.to(device)
    core.eval()

    cfg = getattr(core, "config", getattr(model, "config", None))
    is_enc_dec = bool(cfg is not None and getattr(cfg, "is_encoder_decoder", False))
    is_decoder_only = not is_enc_dec

    if is_decoder_only:
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        base = getattr(core, "base_model", core)
        if getattr(base, "config", None) is not None:
            base.config.pad_token_id = tokenizer.pad_token_id
            base.config.eos_token_id = tokenizer.eos_token_id

    pad_id = _get_pad_id(tokenizer)
    eos_id = getattr(tokenizer, "eos_token_id", None)

    tname = (task_name or "").lower()
    cands = canonical_labels(tname) or _labels_for_task(tname)

    if not cands:
        cands = _collect_label_space_from_loader(test_loader, tokenizer)
        cands = cands if cands else None

    total, correct = 0, 0
    debug_examples = []

    with torch.no_grad():
        for batch in test_loader:
            if "encoder_input" in batch:
                input_ids = batch["encoder_input"].to(device)
            else:
                input_ids = batch["input_ids"].to(device)

            attn_mask = batch.get("attention_mask", None)
            if attn_mask is not None:
                attn_mask = attn_mask.to(device)
                if attn_mask.dtype != torch.long:
                    attn_mask = attn_mask.to(torch.long)

            B = input_ids.size(0)

            if "gold_original" in batch:
                gold_list = [(g or "").strip() for g in batch["gold_original"]]
            elif "labels" in batch:
                gold_list = [
                    tokenizer.decode(batch["labels"][i], skip_special_tokens=True).strip()
                    for i in range(B)
                ]
            else:
                continue

            if cands:
                if is_decoder_only:
                    best = _score_candidates_decoder_only_bestof2(core, tokenizer, input_ids, attn_mask, cands)
                else:
                    best = _score_candidates_encdec(core, tokenizer, input_ids, attn_mask, cands)
                preds = [cands[k] for k in best]
            else:
                gen = core.generate(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )
                preds = tokenizer.batch_decode(gen, skip_special_tokens=True)
                preds = [(p or "").strip().splitlines()[0].strip() for p in preds]

            norm_gold = []
            norm_preds = []
            for g, p in zip(gold_list, preds):
                p = verbalize(task_name, p)

                if EVAL_FORCED_CHOICE and (task_name or "").lower() != "litcovid":
                    p = _forced_choice(task_name, p)

                g_norm = _normalize_for_eval(task_name, g)
                p_norm = _normalize_for_eval(task_name, p)
                norm_gold.append(g_norm)
                norm_preds.append(p_norm)

            for g, p in zip(norm_gold, norm_preds):
                if len(debug_examples) < 8:
                    debug_examples.append((g, p))
                if g == p:
                    correct += 1
                total += 1

    acc = correct / max(1, total)
    print(f"[DEBUG eval_task_simple] task={task_name}, acc={acc:.4f}, total={total}")
    print("[DEBUG eval_task_simple] sample pairs (gold -> pred):")
    for g, p in debug_examples:
        print(f"  GOLD: {g!r} | PRED: {p!r}")
    return acc


def argmin(a):
    return min(range(len(a)), key=lambda x: a[x])


def test_model_seq2seq_ADAPTER(args, model, tokenizer, test_loader, test_dataset, time="0_['']"):
    device = torch.device(f"cuda:0")
    model.model.to(device)
    model.model.eval()
    results = []

    print(model.task_list_seen, len(model.task_list_seen))

    for task_id, task_loader in test_loader.items():
        pred_task_id = model.task_list_seen.index(task_id)
        for idx_b, batch in tqdm(enumerate(task_loader), total=len(task_loader), desc=task_id):
            with torch.no_grad():
                value_batch, _ = test_generation_GPT2BATCH(model=model.model,
                                                           tokenizer=model.tokenizer,
                                                           input_text=[b + "[SOS]" for b in batch['history']],
                                                           device=device,
                                                           max_length=100,
                                                           task_id=pred_task_id)
            for idx, resp in enumerate(value_batch):
                results.append({"id": batch["dial_id"][idx], "turn_id": batch["turn_id"][idx],
                                "dataset": batch["dataset"][idx], "task_id": batch["task_id"][idx],
                                "spk": batch["spk"][idx], "gold": batch["reply"][idx],
                                "genr": resp, "hist": batch["history"][idx],
                                "pred_task_id": model.task_list_seen[pred_task_id]})

    if not os.path.exists(f'{args.saving_dir}/{time}'):
        os.makedirs(f'{args.saving_dir}/{time}')
    with open(f'{args.saving_dir}/{time}' + '/generated_responses.json', 'w') as fp:
        json.dump(results, fp, indent=4)
    tokenizer.padding_side = "right"


def test_model_seq2seq_ADAPTER_FWT(args, model, tokenizer, test_loader, test_dataset, time="0_['']"):
    device = torch.device(f"cuda:0")
    model.model.to(device)
    model.model.eval()
    results = []

    print(model.task_list_seen, len(model.task_list_seen))

    for task_id, task_loader in test_loader.items():
        pred_task_id = model.task_list_seen.index(task_id)

        if pred_task_id == 0:
            continue
        for idx_b, batch in tqdm(enumerate(task_loader), total=len(task_loader), desc=task_id):
            with torch.no_grad():
                value_batch, _ = test_generation_GPT2BATCH(model=model.model,
                                                           tokenizer=model.tokenizer,
                                                           input_text=[b + "[SOS]" for b in batch['history']],
                                                           device=device,
                                                           max_length=100,
                                                           task_id=pred_task_id)
            for idx, resp in enumerate(value_batch):
                results.append({"id": batch["dial_id"][idx], "turn_id": batch["turn_id"][idx],
                                "dataset": batch["dataset"][idx], "task_id": batch["task_id"][idx],
                                "spk": batch["spk"][idx], "gold": batch["reply"][idx],
                                "genr": resp, "hist": batch["history"][idx],
                                "pred_task_id": model.task_list_seen[pred_task_id]})

    if not os.path.exists(f'{args.saving_dir}/{time}'):
        os.makedirs(f'{args.saving_dir}/{time}')
    with open(f'{args.saving_dir}/{time}' + '/generated_responses.json', 'w') as fp:
        json.dump(results, fp, indent=4)
    tokenizer.padding_side = "right"


def generate_t5_adapter(model, tokenizer, batch, device, max_length=100, task_id=-1):
    model.to(device)
    if "input_ids" in batch:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
    else:
        input_ids = batch["encoder_input"].to(device)
        attention_mask = batch["attention_mask"].to(device)

    generate_kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict_in_generate=True,
        max_length=100,
    )
    if task_id is not None:
        generate_kwargs["task_id"] = task_id

    outputs = model.generate(**generate_kwargs)

    responses = []
    for i, gen_ids in enumerate(outputs.sequences):
        res = tokenizer.decode(gen_ids, skip_special_tokens=True)
        responses.append(res)
    return responses


def test_t5_adapter(model, test_loader, args, time, adapter_idx_override=None):
    device = torch.device(f"cuda:0")
    model.model.to(device)
    model.model.eval()
    results = []
    for task_id, task_loader in test_loader.items():
        if adapter_idx_override is not None:
            task_num_id = adapter_idx_override
        else:
            task_num_id = model.task_list_seen.index(task_id)

        for idx_b, batch in tqdm(enumerate(task_loader), total=len(task_loader)):
            with torch.no_grad():
                preds = generate_t5_adapter(model=model.model,
                                            tokenizer=model.tokenizer,
                                            batch=batch,
                                            device=device,
                                            max_length=100,
                                            task_id=task_num_id)

            if ("labels" in batch) or ("gold_original" in batch):

                for i, pred in enumerate(preds):
                    gold_true = batch["gold_original"][i]
                    idx = batch["index"][i]
                    sent = batch["sentence_original"][i]

                    results.append({
                        "task_id": task_id,
                        "index": idx,
                        "sentence_original": sent,
                        "gold_true": gold_true,
                        "gold_pre": pred,
                    })
            else:
                for i, pred in enumerate(preds):
                    results.append({
                        "id": batch.get("dial_id", [None])[i],
                        "turn_id": batch.get("turn_id", [None])[i],
                        "dataset": batch.get("dataset", [None])[i],
                        "task_id": batch.get("task_id", [task_id])[i],
                        "spk": batch.get("spk", [None])[i],
                        "gold": batch["reply"][i],
                        "genr": pred,
                        "hist": batch["history"][i],
                    })

    if not os.path.exists(f'{args.saving_dir}/{time}'):
        os.makedirs(f'{args.saving_dir}/{time}')
    with open(f'{args.saving_dir}/{time}' + '/generated_responses.json', 'w') as fp:
        json.dump(results, fp, indent=4)


def test():
    pass


if __name__ == "__main__":
    test()
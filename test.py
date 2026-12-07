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


def test_model_seq2seq(args, model, tokenizer, test_loader, time="FINAL"):
    device = torch.device("cuda:0")
    model.to(device)
    model.eval()
    results = []

    for _, batch in tqdm(enumerate(test_loader), total=len(test_loader)):
        with torch.no_grad():
            if "gpt2" in args.model_checkpoint:
                value_batch, _ = test_generation_GPT2BATCH(
                    model=model,
                    tokenizer=tokenizer,
                    input_text=[b + "[SOS]" for b in batch["history"]],
                    device=device,
                    max_length=100,
                )
                preds = value_batch
            else:
                input_ids = (batch["encoder_input"] if "encoder_input" in batch else batch["input_ids"]).to(device)
                attn_mask = batch.get("attention_mask", None)
                attn_mask = attn_mask.to(device) if attn_mask is not None else None

                gen = model.generate(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                    max_new_tokens=128,
                    min_new_tokens=1,
                    do_sample=False,
                )
                preds = tokenizer.batch_decode(gen, skip_special_tokens=True)

        if "labels" in batch:
            B = len(preds)
            task_ids = batch.get("task_id", ["PubMedQA"] * B)
            for i in range(B):
                task_id = task_ids[i] if isinstance(task_ids, list) else task_ids
                gold_true = (
                    batch["gold_original"][i]
                    if "gold_original" in batch
                    else tokenizer.decode(batch["labels"][i], skip_special_tokens=True)
                )
                idx = batch.get("index", [None] * B)[i]
                sent = batch.get("sentence_original", [""] * B)[i]

                results.append({
                    "task_id": task_id,
                    "index": idx,
                    "sentence_original": sent,
                    "gold_true": gold_true,
                    "gold_pre": preds[i],
                })
        else:
            for i, pred in enumerate(preds):
                results.append({
                    "id": batch.get("dial_id", [None])[i],
                    "turn_id": batch.get("turn_id", [None])[i],
                    "dataset": batch.get("dataset", [None])[i],
                    "task_id": batch.get("task_id", [""])[i],
                    "spk": batch.get("spk", [None])[i],
                    "gold": batch.get("reply", [""])[i],
                    "genr": pred,
                    "hist": batch.get("history", [""])[i],
                })

    os.makedirs(f'{args.saving_dir}/{time}', exist_ok=True)
    with open(f'{args.saving_dir}/{time}/generated_responses.json', 'w') as fp:
        json.dump(results, fp, indent=4)
    tokenizer.padding_side = "right"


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

            if "labels" in batch:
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
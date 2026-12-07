import itertools
from functools import partial
from pprint import pprint
import torch
import json
import os
import os.path
import math
import glob
import re
import shutil
import time
from random import sample
import pytorch_lightning as pl
import random
from pytorch_lightning import Trainer, seed_everything
from tqdm import tqdm
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from math import ceil
from pytorch_lightning.trainer.supporters import CombinedLoader

from utils.data_unified import get_unified_dataloaders, make_loader, collate_fn_t5, DatasetTrain, make_test_loader
from utils.dataloader import collate_fn_DialoGPT, collate_fn_GPT2, get_current_task_data
from utils.param_count import print_param_report, iter_trainable_parameters

from test import test_model_seq2seq, generate_sample_prev_task, test_model_seq2seq_ADAPTER, test_t5_adapter
from scorer import score_folder
from collections import defaultdict
from CL_learner import Seq2SeqToD
from argparse import ArgumentParser

from torch.utils.data import DataLoader

from prompt_files.prompt_test import predict
from copy import deepcopy
import torch.multiprocessing
import logging

DEVICE = 'cuda' if torch.cuda.device_count() > 0 else 'cpu'

torch.multiprocessing.set_sharing_strategy('file_system')
logger = logging.getLogger(__name__)

def get_checkpoint(log_dir, index_to_load):
    file = glob.glob(f"{log_dir}/*")
    for f in file:
        f_noprefix = f.replace(f"{log_dir}", "")
        num = [int(s) for s in re.findall(r'\d+', f_noprefix)]
        if index_to_load in num:
            version = os.listdir(f + "/lightning_logs")[0]
            check_name = os.listdir(f + "/lightning_logs/" + version + "/checkpoints/")[0]

            checkpoint_name = f + "/lightning_logs/" + version + "/checkpoints/" + check_name
    return checkpoint_name

def learnable_para_calculate(model, note, printname=False):
    learn_sum = 0
    else_sum = 0
    logger.info("Para requries gradient...")
    param_opt = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            param_opt.append((name, param))
            if printname:
                logger.info(name)
            learn_sum += param.nelement()
        else:
            else_sum += param.nelement()

            if "ita" in name:
                param_opt.append((name, param))

    logger.info(note + " Number of learned parameter: %.2fM" % (learn_sum/1e6))
    logger.info(note + " Number of else parameter: %.2fM" % (else_sum/1e6))
    logger.info(note + " Ratio: {}".format(1.0 * (learn_sum + else_sum) / else_sum))
    return param_opt

def main(hparams):
    print("[main] model_checkpoint =", hparams.model_checkpoint)
    seed_everything(hparams.seed)

    if hparams.CL == "ADAPTER":
        hparams.saving_dir = (
            f"runs_{hparams.task_type}/{hparams.dataset_list}/"
            f"{hparams.CL}_EPC_{hparams.n_epochs}_LR_{hparams.lr}_BOTL_{hparams.bottleneck_size}_"
            f"PERM_{hparams.seed}_{hparams.model_checkpoint}"
        )
    else:
        hparams.saving_dir = (
            f"runs_{hparams.task_type}/{hparams.dataset_list}/"
            f"{hparams.CL}_EPC_{hparams.n_epochs}_LR_{hparams.lr}_EM_{hparams.episodic_mem_size}_LAMOL_{hparams.percentage_LAM0L}_REG_{hparams.reg}_"
            f"PERM_{hparams.seed}_{hparams.model_checkpoint}"
        )

    if (hparams.CL == "MULTI"):
        hparams.multi = True
        hparams.continual = False

    else:
        hparams.multi = False
        hparams.continual = True

    model = Seq2SeqToD(hparams)

    if hparams.CL == "ADAPTER":

        for n, p in model.named_parameters():
            p.requires_grad = False

        ALLOW = ["adapter", "lora", "ia3", "task_to_embeddings", "proj"]
        for n, p in model.named_parameters():
            if any(k in n.lower() for k in ALLOW):
                p.requires_grad = True
    else:

        for p in model.parameters():
            p.requires_grad = True

    data_dir = 'data/{}_{}_history_{}_sample_{}_bz_{}_{}_{}/'.format(
        hparams.CL if hparams.CL in ["MULTI", 'MULTI_PROMPT'] else "CL",
        hparams.dataset_list, hparams.max_history, hparams.samples_per_domain,
        hparams.train_batch_size, hparams.valid_batch_size, hparams.test_batch_size,
    )
    os.makedirs(data_dir, exist_ok=True)

    train_loader, val_loader, test_loader, (train_datasets, val_datasets, test_datasets) = get_unified_dataloaders(hparams,
                                                                                                            model.tokenizer,
                                                                                            )

    dataset_order = hparams.task_sequence

    print('dataset order:', dataset_order)
    print(f"RUNNING WITH SEED {hparams.seed}")

    if hparams.CL in ['VANILLA', 'REPLAY', 'EWC', 'VANILLA_BASELINE', 'L2', 'GEM', 'AGEM', 'LAMOL']:
        if "dialogpt" in hparams.model_checkpoint:
            collate_fn_ = collate_fn_DialoGPT
        elif "gpt2" in hparams.model_checkpoint:
            collate_fn_ = collate_fn_GPT2
        elif 't5' in hparams.model_checkpoint:
            collate_fn_ = collate_fn_t5
        else:
            raise
        merged_test_samples = []
        for name in dataset_order:
            ds = test_datasets.get(name)
            if ds is None:
                continue
            merged_test_samples.extend(ds.data)
        all_data_test_loaders = DataLoader(DatasetTrain(merged_test_samples), batch_size=hparams.test_batch_size,
        shuffle=False, collate_fn=partial(collate_fn_, tokenizer=model.tokenizer))

    if (hparams.CL not in ['MULTI']):
        train_loader = {key: train_loader[key] for key in dataset_order}

    if hparams.do_train:
        task_seen_so_far = []
        if hparams.CL not in ["MULTI"]:
            model.set_number_of_tasks(len(list(train_loader.keys())))
        if hparams.CL == "GEM":
            model.set_up_gem()

        if hparams.CL == 'MULTI':
            start = time.time()

            if "dialogpt" in hparams.model_checkpoint:
                collate_fn_ = collate_fn_DialoGPT
            elif "gpt2" in hparams.model_checkpoint:
                collate_fn_ = collate_fn_GPT2
            elif 't5' in hparams.model_checkpoint:
                collate_fn_ = collate_fn_t5
            else:
                raise ValueError("Unknown model_checkpoint type")

            num_tasks = len(dataset_order)

            sub_bs = max(1, hparams.train_batch_size // max(1, num_tasks))

            def _make_task_loader(samples, bs, shuffle):
                return DataLoader(
                    DatasetTrain(samples),
                    batch_size=bs,
                    shuffle=shuffle,
                    collate_fn=partial(collate_fn_, tokenizer=model.tokenizer),
                    num_workers=0,
                )

            train_loaders = {}
            val_loaders_list = []

            for name in dataset_order:
                t_samps = train_datasets[name].data if name in train_datasets else []
                v_samps = val_datasets[name].data   if name in val_datasets   else []

                if len(t_samps) > 0:
                    train_loaders[name] = _make_task_loader(t_samps, sub_bs, True)
                if len(v_samps) > 0:
                    val_loaders_list.append(_make_task_loader(v_samps, max(1, hparams.valid_batch_size), False))
            model.val_task_names = [name for name in dataset_order if name in val_datasets]

            combined_train = CombinedLoader(train_loaders, mode="max_size_cycle")

            ckpt_cb = ModelCheckpoint(
                filename='{val_macro:.4f}-{epoch}',
                monitor='val_macro',
                mode='max',
                save_top_k=1,
                save_last=True,
            )
            es_cb = EarlyStopping(monitor='val_macro', patience=5, mode='max')

            trainer = Trainer(
                default_root_dir=hparams.saving_dir,
                logger=False,
                accumulate_grad_batches=hparams.gradient_accumulation_steps,
                gradient_clip_val=hparams.max_norm,
                max_epochs=hparams.n_epochs,
                callbacks=[ckpt_cb, es_cb],
                gpus=[0],
                precision=32,
                num_sanity_val_steps=0,
            )

            trainer.fit(model, combined_train, val_loaders_list)

            end = time.time()
            print("Time elapsed:", end - start)

            best_path = ckpt_cb.best_model_path
            if best_path and os.path.exists(best_path):
                ckpt = torch.load(best_path, map_location="cpu")
                ckpt['state_dict'] = {k.replace('model.', ''): v for k, v in ckpt['state_dict'].items()}
                model.model.load_state_dict(ckpt['state_dict'])
                del ckpt

            model.model.save_pretrained(f'{hparams.saving_dir}')
            model.tokenizer.save_pretrained(f'{hparams.saving_dir}')

            merged_test = []
            for name in dataset_order:
                if name in test_datasets:
                    merged_test.extend(test_datasets[name].data)
            test_dl = DataLoader(
                DatasetTrain(merged_test),
                batch_size=hparams.test_batch_size,
                shuffle=False,
                collate_fn=partial(collate_fn_, tokenizer=model.tokenizer),
                num_workers=0,
            )
            test_model_seq2seq(hparams, model.model, model.tokenizer, test_dl, time="FINAL_ALL")
            score_folder(hparams.saving_dir, hparams, time="FINAL_ALL")

            per_task_metrics = []
            for name in dataset_order:
                if name not in test_loader:
                    continue
                print(f"[MULTI] per-task final eval: {name}")
                test_model_seq2seq(
                    hparams,
                    model.model,
                    model.tokenizer,
                    test_loader[name],
                    time=f"FINAL_{name}"
                )
                res = score_folder(hparams.saving_dir, hparams, time=f"FINAL_{name}")
                if isinstance(res, dict):
                    m = res.get("macro_f1", res.get("acc", None))
                    if m is not None:
                        per_task_metrics.append(m)

            if per_task_metrics:
                multi_mean = sum(per_task_metrics) / len(per_task_metrics)
                print(f"[MULTI] final task-mean over {len(per_task_metrics)} tasks = {multi_mean:.4f}")
                with open(os.path.join(hparams.saving_dir, "FINAL_taskmean.txt"), "w") as f:
                    f.write(str(multi_mean))

        elif hparams.continual:
            memsize_for_task = [len(train_datasets[task_id]) for task_id in dataset_order]
            if hparams.no_memory_uniform_dist:
                total_dials = sum(memsize_for_task)
                memsize_for_task = [int(_ / total_dials * len(dataset_order) * hparams.episodic_mem_size) for _ in
                                    memsize_for_task]
            else:
                memsize_for_task = [min(_, hparams.episodic_mem_size) for _ in memsize_for_task]

            for task_num, task_id in enumerate(dataset_order):
                task_loader = train_loader[task_id]
                model.task_list_seen.append(task_id)

                if hparams.CL == 'VANILLA_BASELINE':
                    model.reload_model()

                if hparams.CL == 'ADAPTER' and hparams.clinit:
                    now_task_no = model.task_list_seen.index(task_id)
                    if now_task_no > 0:
                        print('initialize {} using {} adapter'.format(model.task_list_seen[now_task_no],
                                                                      model.task_list_seen[now_task_no - 1]))
                        model.model.clinit_adapter(model.task_list_seen.index(task_id))

                def add_task_prefix(sample: dict, task_name: str, model_checkpoint: str) -> dict:
                    """
                    仅对 encoder-decoder（t5/bart）给输入文本加 <task=...> 前缀；gpt2/dialogpt 不加。
                    sample: 你的统一样本 dict，至少有 "sentence"
                    """
                    if ("t5" in model_checkpoint) or ("bart" in model_checkpoint):
                        s = sample.get("sentence", "")
                        sample = dict(sample)
                        sample["sentence"] = f"<task={task_name}> " + s
                    return sample

                def build_replay_loader(args, tokenizer, base_ds, extra_samples):

                    if "dialogpt" in args.model_checkpoint:
                        collate_fn_ = collate_fn_DialoGPT
                    elif "gpt2" in args.model_checkpoint:
                        collate_fn_ = collate_fn_GPT2
                    elif "t5" in args.model_checkpoint or "bart" in args.model_checkpoint:
                        collate_fn_ = collate_fn_t5
                    else:
                        raise ValueError(f"Unknown model_checkpoint: {args.model_checkpoint}")

                    if hasattr(base_ds, "data"):
                        base_samples = list(base_ds.data)
                    else:
                        base_samples = [base_ds[i] for i in range(len(base_ds))]

                    max_replay = min(len(extra_samples), hparams.episodic_mem_size)
                    extra_samples = list(extra_samples)
                    random.shuffle(extra_samples)
                    extra_samples = extra_samples[:max_replay]
                    merged = base_samples + extra_samples

                    return DataLoader(
                        DatasetTrain(merged),
                        batch_size=args.train_batch_size,
                        shuffle=True,
                        collate_fn=partial(collate_fn_, tokenizer=tokenizer),
                        num_workers=0,
                    )

                if (hparams.CL == "REPLAY"):
                    print(f"Memory Size {len(model.reply_memory)}")

                    task_loader = build_replay_loader(hparams, model.tokenizer, train_datasets[task_id], model.reply_memory)

                def _raw_samples_from_dataset(ds):

                    return list(ds.data) if hasattr(ds, "data") else [ds[i] for i in range(len(ds))]

                def lamol_augment_for_qa(base_samples, k):
                    """针对 PubMedQA 这种 yes/no/maybe 分类，做一个“统一字段”的 LAMOL 增广：
                    这里实现为从 base_samples 里无放回采样 k 条（也可在这里做轻微扰动）。
                    返回的样本必须包含 'sentence'、'gold' 两个 key，和原数据一致。
                    """
                    if k <= 0 or len(base_samples) == 0:
                        return []
                    k = min(k, len(base_samples))

                    import random
                    picked = random.sample(base_samples, k)
                    return [dict(x) for x in picked]

                def build_lamol_loader(args, tokenizer, cur_ds, aug_cur, aug_prev):

                    if "dialogpt" in args.model_checkpoint:
                        collate_fn_ = collate_fn_DialoGPT
                    elif "gpt2" in args.model_checkpoint:
                        collate_fn_ = collate_fn_GPT2
                    elif "t5" in args.model_checkpoint or "bart" in args.model_checkpoint:
                        collate_fn_ = collate_fn_t5
                    else:
                        raise ValueError(f"Unknown model_checkpoint: {args.model_checkpoint}")

                    base = list(cur_ds.data) if hasattr(cur_ds, "data") else [cur_ds[i] for i in range(len(cur_ds))]
                    merged = base + list(aug_cur) + list(aug_prev)

                    return DataLoader(
                        DatasetTrain(merged),
                        batch_size=args.train_batch_size,
                        shuffle=True,
                        collate_fn=partial(collate_fn_, tokenizer=tokenizer),
                        num_workers=0,
                    )

                @torch.no_grad()
                def lamol_generate_from_model(
                    gen_model,
                    tokenizer,
                    samples,
                    k,
                    device,
                    max_new_tokens=128,
                    batch_size=16,
                ):
                    """
                    不依赖 task2cands：
                    - 先从 samples 里随机选 k 条
                    - 用旧模型 generate 得到 output
                    - 把 output 当成 gold，字段跟你的统一数据格式保持一致
                    """
                    if k <= 0 or len(samples) == 0:
                        return []

                    k = min(k, len(samples))
                    chosen = random.sample(samples, k)
                    out = []

                    for start in range(0, len(chosen), batch_size):
                        chunk = chosen[start:start + batch_size]

                        inputs = [ex["sentence"] for ex in chunk]

                        enc = tokenizer(
                            inputs,
                            padding=True,
                            truncation=True,
                            max_length=512,
                            return_tensors="pt"
                        ).to(device)

                        gen_ids = gen_model.generate(
                            input_ids=enc["input_ids"],
                            attention_mask=enc["attention_mask"],
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            num_beams=1,
                        )

                        texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)

                        for ex, pred_text in zip(chunk, texts):
                            out.append({
                                "index": ex.get("index"),
                                "sentence": ex["sentence"],
                                "gold": pred_text.strip(),
                                "task_id": ex["task_id"],
                            })

                    return out

                if hparams.CL == "LAMOL":

                    gen_model = deepcopy(model.model).eval().to(DEVICE)
                    for p in gen_model.parameters():
                        p.requires_grad_(False)

                    base_cur = _raw_samples_from_dataset(train_datasets[task_id])
                    k_cur = int(round(hparams.percentage_LAM0L * len(base_cur))) if 0 < hparams.percentage_LAM0L <= 1 else int(hparams.percentage_LAM0L)
                    k_cur = max(0, min(len(base_cur), k_cur))

                    aug_current_task = lamol_generate_from_model(
                        gen_model, model.tokenizer, base_cur, k_cur, device=DEVICE, max_new_tokens=128, batch_size=32
                    )
                    aug_current_task = [add_task_prefix(s, task_id, hparams.model_checkpoint) for s in aug_current_task]

                    print(f"Current {task_id} GEN: {len(aug_current_task)}")

                    aug_data_prev_task = []
                    for prev_tid in task_seen_so_far:
                        base_prev = _raw_samples_from_dataset(train_datasets[prev_tid])
                        k_prev = int(round(hparams.percentage_LAM0L * len(base_prev))) if 0 < hparams.percentage_LAM0L <= 1 else int(hparams.percentage_LAM0L)
                        k_prev = max(0, min(len(base_prev), k_prev))

                        temp = lamol_generate_from_model(
                            gen_model, model.tokenizer, base_prev, k_prev, device=DEVICE, max_new_tokens=8, batch_size=32
                        )
                        temp = [add_task_prefix(s, prev_tid, hparams.model_checkpoint) for s in temp]
                        print(f"Prev {prev_tid} GEN: {len(temp)}")
                        aug_data_prev_task += temp

                    _base_cur_prefixed = [
                        add_task_prefix(dict(x), task_id, hparams.model_checkpoint)
                        for x in _raw_samples_from_dataset(train_datasets[task_id])
                    ]

                    merged_for_lamol = _base_cur_prefixed + list(aug_current_task) + list(aug_data_prev_task)

                    if "dialogpt" in hparams.model_checkpoint:
                        collate_fn_ = collate_fn_DialoGPT
                    elif "gpt2" in hparams.model_checkpoint:
                        collate_fn_ = collate_fn_GPT2
                    elif "t5" in hparams.model_checkpoint or "bart" in hparams.model_checkpoint:
                        collate_fn_ = collate_fn_t5
                    else:
                        raise ValueError(f"Unknown model_checkpoint: {hparams.model_checkpoint}")

                    task_loader = DataLoader(
                        DatasetTrain(merged_for_lamol),
                        batch_size=hparams.train_batch_size,
                        shuffle=True,
                        collate_fn=partial(collate_fn_, tokenizer=model.tokenizer),
                        num_workers=0,
                    )

                    del gen_model
                    torch.cuda.empty_cache()

                print()
                print(f"TASK:{task_id}")
                max_epochs = hparams.n_epochs
                if max_epochs > 0:

                    start = time.time()

                    early_stop_cb = pl.callbacks.EarlyStopping(
                        monitor='val_loss', patience=5, verbose=True, mode='min'
                    )

                    ckpt_cb = pl.callbacks.ModelCheckpoint(
                        filename='{val_loss:.4f}-{epoch}',
                        monitor='val_loss',
                        mode='min',
                        save_top_k=1,
                        save_last=True
                    )
                    trainer = Trainer(
                        default_root_dir=f'{hparams.saving_dir}/{task_num}_{task_id}',
                        logger=False,
                        accumulate_grad_batches=hparams.gradient_accumulation_steps,

                        gradient_clip_val = (hparams.max_norm if model.automatic_optimization else 0.0),
                        max_epochs=max_epochs,

                        callbacks=[early_stop_cb, ckpt_cb],

                        gpus=[0],

                        precision=16,
                        num_sanity_val_steps=0
                    )

                    for k,v in val_loader.items():
                        print(f"Validation loader for {k}: {len(v.dataset)} samples")

                    if hparams.CL == "ADAPTER" and model.model_type == "t5":
                        model.current_adapter_idx = model.task_list_seen.index(task_id)

                    trainer.fit(model, task_loader, val_loader[task_id])

                    end = time.time()
                    print("Time elapsed:", end - start)

                    best_model_path = ckpt_cb.best_model_path
                    last_model_path = getattr(ckpt_cb, "last_model_path", "")
                    last_model_path = getattr(ckpt_cb, "last_model_path", "")

                    if (not best_model_path or not os.path.exists(best_model_path)) and \
                    (not last_model_path or not os.path.exists(last_model_path)):

                        ckpt_dir = os.path.join(f'{hparams.saving_dir}/{task_num}_{task_id}',
                                                'lightning_logs', os.listdir(os.path.join(f'{hparams.saving_dir}/{task_num}_{task_id}', 'lightning_logs'))[0],
                                                'checkpoints')
                        if os.path.isdir(ckpt_dir):
                            files = [os.path.join(ckpt_dir, f) for f in os.listdir(ckpt_dir) if f.endswith('.ckpt')]
                            if files:
                                best_model_path = files[0]

                    if not best_model_path or not os.path.exists(best_model_path):
                        if last_model_path and os.path.exists(last_model_path):
                            best_model_path = last_model_path
                        else:
                            fallback = os.path.join(f'{hparams.saving_dir}/{task_num}_{task_id}', 'fallback.ckpt')
                            trainer.save_checkpoint(fallback)
                            best_model_path = fallback

                    print("load from:", best_model_path)
                    del trainer

                    METHODS_NEED_ROLLBACK = {
                        "ADAPTER", "EWC", "L2", "GEM", "AGEM", "REPLAY","VANILLA"
                    }

                    if hparams.CL in METHODS_NEED_ROLLBACK:
                        checkpoint = torch.load(best_model_path, map_location="cpu")
                        checkpoint['state_dict'] = {
                            k.replace('model.', ''): v
                            for k, v in checkpoint['state_dict'].items()
                        }
                        model.model.load_state_dict(checkpoint['state_dict'])
                        del checkpoint
                    else:
                        print(f"[INFO] CL={hparams.CL} -> do NOT rollback best ckpt.")

                if hparams.test_every_step:
                    seen_tasks = dataset_order[:task_num + 1]
                    per_task_metrics = []

                    for eval_task in seen_tasks:
                        if eval_task not in test_loader:
                            continue
                        print(f"[Eval after {task_id}] test on seen task: {eval_task}")

                        if hparams.CL == "ADAPTER" and hparams.model_type == "t5":

                            test_t5_adapter(
                                model,
                                {eval_task: test_loader[eval_task]},
                                hparams,
                                time=f"{task_num}_{eval_task}"
                            )
                            score_folder(hparams.saving_dir, hparams, time=f"{task_num}_{eval_task}")
                        else:

                            test_model_seq2seq(
                                hparams,
                                model.model,
                                model.tokenizer,
                                test_loader[eval_task],
                                time=f"{task_num}_{eval_task}"
                            )
                            res = score_folder(hparams.saving_dir, hparams, time=f"{task_num}_{eval_task}")
                            if isinstance(res, dict):
                                m = res.get("macro_f1", res.get("acc", None))
                                if m is not None:
                                    per_task_metrics.append(m)

                    if per_task_metrics:
                        task_mean = sum(per_task_metrics) / len(per_task_metrics)
                        print(f"[Eval after {task_id}] task-mean over {len(per_task_metrics)} tasks = {task_mean:.4f}")
                        with open(os.path.join(hparams.saving_dir, f"{task_num}_{task_id}_taskmean.txt"), "w") as f:
                            f.write(str(task_mean))

                    future_tasks = hparams.task_sequence[task_num + 1:]
                    current_adapter_idx = len(model.task_list_seen) - 1
                    for future_task in future_tasks:
                        out_time = f"{task_num}_{future_task}_FWT"
                        print(f"[FWT Eval] Current model on unseen future task {future_task} -> {out_time}")

                        if (hparams.CL == "ADAPTER") and (hparams.model_type == "t5"):
                            test_t5_adapter(
                                model,
                                {future_task: test_loader[future_task]},
                                hparams,
                                time=out_time,
                                adapter_idx_override=current_adapter_idx
                            )
                        else:
                            test_model_seq2seq(
                                hparams, model.model, model.tokenizer,
                                test_loader[future_task],
                                time=out_time
                            )

                        score_folder(hparams.saving_dir, hparams, time=out_time)

                model.first_task = False
                if hparams.CL == "AGEM":
                    for idx_b, b in enumerate(task_loader):
                        tiny = model._truncate_batch(b, max_bs=16, max_len=512)
                        model.episodic_mem["all"].append(tiny)
                        if idx_b + 1 >= hparams.episodic_mem_size:
                            break

                elif hparams.CL == "REPLAY":
                    pop = train_datasets[task_id].data
                    k = min(memsize_for_task[task_num], len(pop))
                    if k > 0:
                        model.reply_memory += sample(pop, k)

                else:
                    if hparams.CL not in ["VANILLA", "VANILLA_BASELINE"]:
                        for idx_b, b in enumerate(task_loader):
                            b_cpu = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in b.items()}
                            model.episodic_mem[task_id].append(b_cpu)
                            if idx_b == hparams.episodic_mem_size:
                                break

                if hparams.CL == "EWC":
                    model.ewc_consolidate_after_task(task_loader)
                elif hparams.CL == "L2":
                    model.optpar = {
                        n: p.detach().cpu().clone()
                        for n, p in model.model.named_parameters()
                    }
                    model.first_task = False

                model.num_step = 0
                task_seen_so_far.append(task_id)

            if not hparams.CL == 'VANILLA_BASELINE':
                model.model.save_pretrained(f'{hparams.saving_dir}')
                model.tokenizer.save_pretrained(f'{hparams.saving_dir}')

                print('final test on all domains')
                if (hparams.CL == "ADAPTER"):
                    if hparams.model_type == 'gpt2':
                        model.task_list_seen = dataset_order
                        pred_test_loader = {k: v for k, v in test_loader.items() if k in dataset_order}
                        test_model_seq2seq_ADAPTER(hparams, model, model.tokenizer, pred_test_loader, test_datasets,
                                                   time=f"FINAL")
                        score_folder(hparams.saving_dir, hparams)
                    elif hparams.model_type == 't5':
                        test_t5_adapter(model, test_loader, hparams, time="FINAL")
                        score_folder(hparams.saving_dir, hparams)

                else:
                    test_model_seq2seq(hparams, model.model, model.tokenizer, all_data_test_loaders, time=f"FINAL")
                    score_folder(hparams.saving_dir, hparams)

    if hparams.do_eval:
        model.model.load_state_dict(torch.load(os.path.join(hparams.saving_dir, 'pytorch_model.bin')))
        if (hparams.CL == "ADAPTER"):
            if hparams.model_type == 'gpt2':
                model.task_list_seen = dataset_order
                pred_test_loader = {k: v for k, v in test_loader.items() if k in dataset_order}
                test_model_seq2seq_ADAPTER(hparams, model, model.tokenizer, pred_test_loader, test_datasets,
                                           time=f"FINAL")
                score_folder(hparams.saving_dir, hparams)
            elif hparams.model_type == 't5':
                test_t5_adapter(model, test_loader, hparams, time="FINAL")
                score_folder(hparams.saving_dir, hparams)

        else:
            test_model_seq2seq(hparams, model.model, model.tokenizer, all_data_test_loaders, time=f"FINAL")
            score_folder(hparams.saving_dir, hparams)

def prepare_todcl_params():
    parser = ArgumentParser()
    parser.add_argument('--model_type', type=str, default="t5")
    parser.add_argument('--model_checkpoint', type=str, default="/projects/standard/zhan1386/shared/minzeng/CPT4DST/T5_PATH/t5-base")
    parser.add_argument("--train_batch_size", type=int, default=16, help="Batch size for training")
    parser.add_argument("--valid_batch_size", type=int, default=16, help="Batch size for validation")
    parser.add_argument("--test_batch_size", type=int, default=8, help="Batch size for validation")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1,
                        help="Accumulate gradients on several steps")
    parser.add_argument("--dataset_list", type=str, default="Ord_2", help="Path for saving")
    parser.add_argument("--max_history", type=int, default=200, help="max number of turns in the dialogue")
    parser.add_argument("--max_norm", type=float, default=1.0, help="Clipping gradient norm")
    parser.add_argument("--setting", type=str, default="single", help="Path for saving")
    parser.add_argument("--verbose", action='store_true', help="continual baseline")
    parser.add_argument("--test_every_step", action='store_true', help="continual baseline")
    parser.add_argument("--debug", action='store_true', help="continual baseline")
    parser.add_argument("--n_epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--bottleneck_size", type=int, default=100)
    parser.add_argument("--number_of_adpt", type=int, default=10, help="number of adapters")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--percentage_LAM0L", type=float, default=0.1, help="LAMOL percentage of augmented data used")
    parser.add_argument("--reg", type=float, default=0.01, help="CL regularization term")
    parser.add_argument("--episodic_mem_size", type=int, default=5,
                        help="number of batch/sample put in the episodic memory")
    parser.add_argument('--task_type', type=str, default="NLG")
    parser.add_argument('--CL', type=str, default="MULTI")
    parser.add_argument('--seed', default=1, type=int)
    parser.add_argument('--samples_per_domain', default=-1, type=int, help="restrict samples per domain for fast run")
    parser.add_argument('--pardir', type=str, default="test")
    parser.add_argument('--saving_dir', type=str)
    parser.add_argument("--do_train", action='store_true', help="train and evaluation")
    parser.add_argument("--do_eval", action='store_true', help="evaluation")
    parser.add_argument("--use_cache", action='store_true', help="use cached dataloader")
    parser.add_argument('--test_file_path', default='test_dials.json')

    parser.add_argument('--inclusive_domains', default=None)
    parser.add_argument('--max_train_dials_per_domain', type=int, help='limit dials for each domain', default=None)
    parser.add_argument('--choose_teacher_meta_prompt', action='store_true')

    parser.add_argument('--clinit', action='store_true')

    parser.add_argument('--dataset_order', type=int)
    parser.add_argument('--no_memory_uniform_dist', action='store_true')

    parser.add_argument("--task_sequence", nargs="+", type=str, default=['BioASQ', 'GAD', 'Pubmed_RCT','SciFact',  'DRUGLIB', 'LitCovid','DDI', 'PubMedQA', 'PubHealth', 'ChemProt'], help="Dataset names sequence for continual learning")

    parser.add_argument("--data_root", type=str, default="data/", help="Root directory containing dataset files")

    parser.add_argument("--multi_temp_alpha", type=float, default=0.5, help="MTL task sampling temperature alpha (0~1; 0=uniform, 1=size-proportional, default sqrt).")
    parser.add_argument("--n_tasks", type=int, default=10, help="total task number.")

    args = parser.parse_args()
    if 't5' in args.model_checkpoint:
        args.model_type = 't5'
    return args

if __name__ == '__main__':
    parser = ArgumentParser()

    hyperparams = prepare_todcl_params()
    print(hyperparams)
    main(hyperparams)
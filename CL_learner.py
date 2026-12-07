import os
import torch
from torch.nn import CrossEntropyLoss
from random import sample
import pytorch_lightning as pl
from transformers import (
    GPT2Tokenizer, GPT2LMHeadModel, T5Tokenizer, BartTokenizer,
    BartForConditionalGeneration, T5ForConditionalGeneration
)
from transformers import AdamW as HFAdamW
from torch.optim import AdamW as TorchAdamW
from model.adapterGPT2 import GPT2Adapter
from model.promptGPT2 import GPT2Prompt
from transformers import T5TokenizerFast
from model.adapter_t5 import AdapterT5
from utils.dataloader import get_data_loaders, get_current_task_data, make_loader
from collections import defaultdict
import random
import time


def store_grad(parameters_fn, grads_tensor, grad_dims, task_id: int):
    cnt = 0
    for p in parameters_fn():
        if p.requires_grad:
            sz = p.data.numel()
            if p.grad is None:
                grads_tensor[cnt:cnt+sz, task_id].fill_(0.0)
            else:
                grads_tensor[cnt:cnt+sz, task_id].copy_(p.grad.data.view(-1))
            cnt += sz


class Seq2SeqToD(pl.LightningModule):
    def __init__(self, args):
        super().__init__()
        if "t5" in args.model_checkpoint:
            if args.CL == 'ADAPTER':
                model = AdapterT5.from_pretrained(args.model_checkpoint)
                model.add_adapters(bottleneck_size=args.bottleneck_size, adapter_num=args.number_of_adpt)
            else:
                model = T5ForConditionalGeneration.from_pretrained(args.model_checkpoint)
            tokenizer = T5TokenizerFast.from_pretrained(args.model_checkpoint)
            model.resize_token_embeddings(new_num_tokens=len(tokenizer))
            self.model_type = 't5'
        elif "bart" in args.model_checkpoint:
            model = BartForConditionalGeneration.from_pretrained(args.model_checkpoint)
            tokenizer = BartTokenizer.from_pretrained(
                args.model_checkpoint, bos_token="[bos]", eos_token="[eos]",
                sep_token="[sep]"
            )
            model.resize_token_embeddings(new_num_tokens=len(tokenizer))
            self.model_type = 'bart'
        elif "gpt2" in args.model_checkpoint:
            if args.CL == "ADAPTER":
                model = GPT2Adapter.from_pretrained(args.model_checkpoint)
                model.add_adapters(bottleneck_size=args.bottleneck_size, adapter_num=args.number_of_adpt)
            elif args.CL == "PROMPT":
                model = GPT2Prompt.from_pretrained(args.model_checkpoint)
            else:
                model = GPT2LMHeadModel.from_pretrained(args.model_checkpoint)
            tokenizer = GPT2Tokenizer.from_pretrained(
                args.model_checkpoint, bos_token="[bos]", eos_token="[eos]",
                sos_token="[SOS]", sep_token="[sep]", pad_token='[PAD]'
            )
            model.resize_token_embeddings(new_num_tokens=len(tokenizer))
            self.model_type = 'gpt2'

        self.save_hyperparameters(args)
        self.model = model
        self.tokenizer = tokenizer
        self.lr = args.lr
        self.current_task = 0
        self.fisher = {}
        self.optpar = {}
        self.episodic_mem = defaultdict(list)
        self.CL = args.CL
        self.reg = args.reg
        self.first_task = True
        self.model_name = args.model_checkpoint
        self.reply_memory = []
        self.task_list_seen = []
        self.clinit = args.clinit
        self.use_manual_optim = args.CL in ["GEM", "AGEM"]
        if self.use_manual_optim:
            self.automatic_optimization = False
        else:
            self.automatic_optimization = True

        self._val_sums = defaultdict(float)
        self._val_counts = defaultdict(int)
        self.current_adapter_idx = 0
        self.replay_lambda = getattr(args, "replay_lambda", 0.5)
        self.gem_task_names = []
        self.episodic_mem["all"] = []
        self.gem_max_tasks = getattr(args, "gem_max_tasks", 6)
        self.gem_margin = getattr(args, "gem_margin", 0.0)
        self.episodic_max_per_task = int(getattr(args, "episodic_mem_size", 50))

        if self.CL == "GEM":
            self.set_up_gem()

    def reload_model(self):
        print('reloading t5 model')
        assert self.model_type == 't5' and self.CL == 'VANILLA_BASELINE'
        model = T5ForConditionalGeneration.from_pretrained(self.model_name)
        model.resize_token_embeddings(new_num_tokens=len(self.tokenizer))
        self.model = model

    def set_number_of_tasks(self, n_tasks):
        self.n_tasks = n_tasks

    def set_up_gem(self):
        self.grad_dims = [p.data.numel() for p in self.model.parameters()]
        self.gem_task_names = []
        total_params = sum(self.grad_dims)
        max_tasks = getattr(self, "gem_max_tasks", 6)
        self.grads = torch.zeros(total_params, max_tasks, device="cpu")

    def compute_PPL(self, batch, task_id=-1, device='cuda'):
        assert self.model_type == 'gpt2'
        with torch.no_grad():
            lm_logits, *_ = self.model(
                input_ids=batch["input_id_PPL"].to(device),
                attention_mask=None,
                labels=None,
                task_id=task_id,
                return_dict=False
            )
        shift_logits = lm_logits[..., :-1, :].contiguous()
        shift_labels = batch["output_id_PPL"].to(device)[..., 1:].contiguous()
        loss_fct = CrossEntropyLoss(reduction='none')
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        loss = torch.reshape(loss, shift_labels.size())
        return (loss.sum(1) / (loss != 0).sum(1)).tolist()

    def _anchor(self):
        for p in self.model.parameters():
            if p.requires_grad:
                return p
        dev = next(self.model.parameters()).device
        return torch.ones(1, device=dev, requires_grad=True)

    def _get_task_name_from_batch(self, batch, default=None):
        if "task_id" not in batch:
            return default

        tid = batch["task_id"]

        if isinstance(tid, (list, tuple)) and len(tid) > 0:
            tid = tid[0]

        if torch.is_tensor(tid):
            if tid.numel() == 1:
                tid = tid.item()
            else:
                tid = tid.view(-1)[0].item()

        if not isinstance(tid, str):
            tid = str(tid)

        return tid

    def _already_prefixed(self, ids_tensor, prefix_ids):
        if ids_tensor is None or prefix_ids is None:
            return False
        if ids_tensor.dim() != 2 or prefix_ids.dim() != 2:
            return False
        P = prefix_ids.size(1)
        if ids_tensor.size(1) < P:
            return False
        prefix_ids = prefix_ids.to(ids_tensor.device)
        return torch.equal(ids_tensor[:, :P], prefix_ids.repeat(ids_tensor.size(0), 1))

    def _add_prefix_to_ids(self, batch, task_name):
        if self.model_type not in ("t5", "bart"):
            return batch
        if getattr(self.hparams, "CL", "") != "MULTI":
            return batch

        prefix = f"<task={task_name}> "
        tok = self.tokenizer(prefix, add_special_tokens=False, return_tensors="pt")
        pref_ids = tok.input_ids.to(next(self.model.parameters()).device)
        pref_attn = torch.ones_like(pref_ids)

        max_len = getattr(self.model.config, "max_position_embeddings", None)
        if max_len is None:
            max_len = getattr(self.model.config, "n_positions", None)
        if max_len is None:
            max_len = getattr(self.tokenizer, "model_max_length", 512)
            if max_len is None or max_len > 10**6:
                max_len = 512

        out = dict(batch)

        def _safe_cat_with_prefix(src_ids: torch.Tensor, src_mask: torch.Tensor):
            B, L = src_ids.size()
            P = pref_ids.size(1)

            if self._already_prefixed(src_ids, pref_ids):
                return src_ids, src_mask

            keep_len = max(0, max_len - P)
            src_ids_cut = src_ids[:, :keep_len]
            src_mask_cut = src_mask[:, :keep_len]

            p_ids = pref_ids.expand(B, P)
            p_mask = pref_attn.expand(B, P)

            new_ids = torch.cat([p_ids, src_ids_cut.to(p_ids.device)], dim=1)
            new_mask = torch.cat([p_mask, src_mask_cut.to(p_mask.device)], dim=1)
            return new_ids, new_mask

        if "encoder_input" in batch and isinstance(batch["encoder_input"], torch.Tensor):
            ids = batch["encoder_input"]
            am = batch["attention_mask"] if "attention_mask" in batch and isinstance(batch["attention_mask"], torch.Tensor) \
                else torch.ones_like(ids, dtype=torch.long, device=ids.device)
            new_ids, new_am = _safe_cat_with_prefix(ids, am)
            out["encoder_input"] = new_ids
            out["attention_mask"] = new_am
            return out

        if "input_ids" in batch and isinstance(batch["input_ids"], torch.Tensor):
            ids = batch["input_ids"]
            am = batch["attention_mask"] if "attention_mask" in batch and isinstance(batch["attention_mask"], torch.Tensor) \
                else torch.ones_like(ids, dtype=torch.long, device=ids.device)
            new_ids, new_am = _safe_cat_with_prefix(ids, am)
            out["input_ids"] = new_ids
            out["attention_mask"] = new_am
            return out

        return batch

    def overwrite_grad(self, parameters_fn, new_grad, grad_dims):
        cnt = 0
        for p in parameters_fn():
            if p.requires_grad:
                sz = p.data.numel()
                chunk = new_grad[cnt:cnt+sz].to(p.device).contiguous().view_as(p)
                p.grad = chunk.clone()
                cnt += sz

    def _truncate_batch(self, batch, max_bs=8, max_len=512):
        out = {}
        for k, v in batch.items():
            if torch.is_tensor(v):
                v = v[:max_bs]
                if v.dim() == 2 and v.size(1) > max_len:
                    v = v[:, :max_len]
                out[k] = v.cpu()
            else:
                out[k] = v
        return out

    def _lamol_generate_pseudo(self, task_name: str, num_samples: int = 1, max_len: int = 64):
        if self.model_type not in ("t5", "bart"):
            return []

        prefix = f"<task={task_name}> "
        tok = self.tokenizer(prefix, return_tensors="pt").to(self.device)

        outs = self.model.generate(
            input_ids=tok.input_ids.repeat(num_samples, 1),
            attention_mask=tok.attention_mask.repeat(num_samples, 1),
            max_length=max_len,
            num_beams=1,
        )

        pseudo_batches = []
        for i in range(num_samples):
            out_ids = outs[i:i+1]
            pseudo_batches.append({
                "encoder_input": tok.input_ids[i:i+1].cpu(),
                "attention_mask": tok.attention_mask[i:i+1].cpu(),
                "decoder_output": out_ids.cpu(),
                "task_id": [task_name],
            })
        return pseudo_batches

    def add_to_memory(self, task_name: str, batch: dict, max_len: int = 512):
        if not self._has_real_labels(batch):
            return
        if task_name not in self.task_list_seen:
            self.task_list_seen.append(task_name)

        if self.CL in ("VANILLA", "MULTI", "EWC", "L2"):
            return

        tiny = {}
        for k, v in batch.items():
            if torch.is_tensor(v):
                v = v[:1]
                if v.dim() == 2 and v.size(1) > max_len:
                    v = v[:, :max_len]
                tiny[k] = v.cpu().contiguous()
            else:
                tiny[k] = v

        self.episodic_mem["all"].append(tiny)
        if len(self.episodic_mem["all"]) > self.episodic_max_per_task * 4:
            self.episodic_mem["all"].pop(0)

        if task_name != "all":
            self.episodic_mem[task_name].append(tiny)
            if len(self.episodic_mem[task_name]) > self.episodic_max_per_task:
                self.episodic_mem[task_name].pop(0)

        if self.CL == "GEM" and task_name not in getattr(self, "gem_task_names", []):
            self.gem_task_names.append(task_name)

        if self.CL in ("AGEM", "GEM") and self.first_task:
            if len([t for t in self.task_list_seen if t is not None]) >= 2:
                self.first_task = False

    def _gem_store_mem_grad(self, task_col: int, mem_loss: torch.Tensor, task_name: str):
        dev = self._anchor().device
        self.model.zero_grad()
        self.manual_backward(mem_loss)

        gpu_flat = torch.zeros(sum(self.grad_dims), device=dev)
        cnt = 0
        for p in self.model.parameters():
            if p.requires_grad:
                sz = p.data.numel()
                if p.grad is not None:
                    gpu_flat[cnt:cnt+sz].copy_(p.grad.view(-1))
                else:
                    gpu_flat[cnt:cnt+sz].zero_()
                cnt += sz

        self.grads[:, task_col].copy_(gpu_flat.detach().cpu())
        self.model.zero_grad()

    def _forward_loss_one_batch(self, batch):
        dev = next(self.model.parameters()).device
        if "input_ids" in batch:
            inputs = batch["input_ids"].to(dev)
            attention_mask = batch["attention_mask"].to(dev)
            labels = batch["labels"].to(dev)
        else:
            inputs = batch["encoder_input"].to(dev)
            attention_mask = batch["attention_mask"].to(dev)
            labels = batch["decoder_output"].to(dev)

        def _resolve_task_idx():
            default_idx = getattr(self, "current_adapter_idx", 0)
            tid = self._get_task_name_from_batch(batch, default=None)
            if tid is not None and tid in self.task_list_seen:
                return self.task_list_seen.index(tid)
            return default_idx

        if self.model_type in ("t5", "bart"):
            kw = dict(
                input_ids=inputs,
                attention_mask=attention_mask,
                labels=labels,
                return_dict=True,
            )
            if self.CL == "ADAPTER" and self.model_type == "t5":
                kw["task_id"] = _resolve_task_idx()

            out = self.model(**kw)
            loss = out.loss

            if not isinstance(loss, torch.Tensor):
                loss = torch.tensor(loss, dtype=torch.float32, device=dev)
            if not loss.requires_grad:
                loss = loss + 0.0 * next(self.model.parameters()).sum()

            return loss

        kw = dict(
            input_ids=inputs,
            attention_mask=None if "gpt2" in self.model_name else attention_mask,
            labels=labels, return_dict=False
        )
        if self.CL == "ADAPTER" and self.model_type == "gpt2":
            kw["task_id"] = _resolve_task_idx()
        return self.model(**kw)[0]

    def _stack_with_padding(self, mb_list):
        if len(mb_list) == 0:
            return {}

        use_encdec = "encoder_input" in mb_list[0] or "decoder_output" in mb_list[0]
        keys = ["encoder_input", "attention_mask", "decoder_output"] if use_encdec \
            else ["input_ids", "attention_mask", "labels"]

        max_len = {}
        for k in keys:
            Ls = []
            for mb in mb_list:
                if k in mb and torch.is_tensor(mb[k]):
                    Ls.append(mb[k].size(1))
            max_len[k] = max(Ls) if Ls else 0

        out = {}
        for k in keys:
            tens = []
            for mb in mb_list:
                if k not in mb or not torch.is_tensor(mb[k]):
                    continue
                x = mb[k]
                L = x.size(1)
                pad_L = max_len[k] - L
                if pad_L > 0:
                    pad_val = 0 if k != "labels" and k != "decoder_output" else -100
                    pad = torch.full((x.size(0), pad_L), pad_val, dtype=x.dtype)
                    x = torch.cat([x, pad], dim=1)
                tens.append(x)
            if tens:
                out[k] = torch.cat(tens, dim=0)
        return out

    def _concat_minibatches(self, mb_list):
        out = {}
        keys = mb_list[0].keys()
        for k in keys:
            vals = []
            for mb in mb_list:
                v = mb[k]
                if torch.is_tensor(v):
                    vals.append(v)
                else:
                    pass
            if vals:
                out[k] = torch.cat(vals, dim=0)
        return out

    def project2cone2(self, gradient, memories, margin=0.0, eps=1e-6):
        if gradient.dim() == 2 and gradient.size(1) == 1:
            g = gradient.squeeze(1)
        else:
            g = gradient

        for i in range(memories.size(1)):
            mem = memories[:, i]
            dot = torch.dot(g, mem)
            if dot < margin:
                mem_norm_sq = torch.dot(mem, mem).clamp_min(eps)
                g = g + (margin - dot) / mem_norm_sq * mem

        return g.unsqueeze(1)

    def _ensure_loss_requires_grad(self, loss):
        anchor_param = None
        for p in self.model.parameters():
            if p.requires_grad:
                anchor_param = p
                break

        if anchor_param is None:
            return torch.tensor(float(loss), device=self.device, requires_grad=True)

        if isinstance(loss, torch.Tensor):
            if loss.requires_grad:
                return loss
            return loss.to(anchor_param.device) + 0.0 * anchor_param.sum()

        return torch.tensor(float(loss), device=anchor_param.device, requires_grad=True)

    def _mean_loss_over_subbatches(self, b):
        anchor = self._anchor()

        if isinstance(b, dict) and all(isinstance(v, dict) for v in b.values()):
            ls = []
            for task_name, sub_b in b.items():
                sub_b = self._add_prefix_to_ids(sub_b, task_name)
                l = self._forward_loss_one_batch(sub_b)
                if not l.requires_grad:
                    l = l + 0.0 * anchor.sum()
                ls.append(l)
            loss_multi = torch.stack(ls).mean()
            if not loss_multi.requires_grad:
                loss_multi = loss_multi + 0.0 * anchor.sum()
            return loss_multi

        l = self._forward_loss_one_batch(b)
        if not l.requires_grad:
            l = l + 0.0 * anchor.sum()
        return l

    def ewc_consolidate_after_task(self, dataloader, device=None):
        if device is None:
            device = next(self.model.parameters()).device

        fisher = {}
        for n, p in self.model.named_parameters():
            fisher[n] = torch.zeros_like(p, device=device)

        self.model.eval()
        cnt = 0
        for batch in dataloader:
            loss = self._mean_loss_over_subbatches(batch)
            self.model.zero_grad()
            loss.backward()

            for n, p in self.model.named_parameters():
                if p.grad is not None:
                    fisher[n] += p.grad.detach() ** 2
            cnt += 1

        cnt = max(cnt, 1)
        for n in fisher:
            fisher[n] /= cnt

        for n, p in self.model.named_parameters():
            if n in self.fisher:
                self.fisher[n] = (self.fisher[n] + fisher[n].detach()) / 2.0
            else:
                self.fisher[n] = fisher[n].detach()
            self.optpar[n] = p.detach().clone()

        self.first_task = False
        self.model.train()

    def _has_real_labels(self, b):
        if "labels" in b and isinstance(b["labels"], torch.Tensor):
            return (b["labels"] != -100).any()
        if "decoder_output" in b and isinstance(b["decoder_output"], torch.Tensor):
            return (b["decoder_output"] != -100).any()
        return False

    def training_step(self, batch, batch_idx):
        anchor = self._anchor()
        cl_mode = getattr(self.hparams, "CL", "")

        if not self.use_manual_optim:
            if isinstance(batch, dict) and all(isinstance(v, dict) for v in batch.values()):
                losses = []
                for task_name, sub_b in batch.items():
                    sub_b = self._add_prefix_to_ids(sub_b, task_name)
                    if not self._has_real_labels(sub_b):
                        continue
                    l = self._forward_loss_one_batch(sub_b)
                    if not l.requires_grad:
                        l = l + 0.0 * anchor.sum()
                    losses.append(l)
                if len(losses) == 0:
                    loss = 0.0 * anchor.sum()
                else:
                    loss = torch.stack(losses).mean()
            else:
                loss = self._forward_loss_one_batch(batch)
                if not loss.requires_grad:
                    loss = loss + 0.0 * anchor.sum()

            if self.CL == "L2" and not self.first_task:
                dev = anchor.device
                l2_reg = 0.0
                for n, p in self.model.named_parameters():
                    if n not in self.optpar:
                        continue
                    old_p = self.optpar[n].to(dev)
                    if p.shape != old_p.shape:
                        continue
                    l2_reg += self.reg * (p - old_p).pow(2).sum()
                self.log("l2_reg", l2_reg, on_epoch=True)
                loss = loss + l2_reg

            elif self.CL == "EWC" and not self.first_task:
                dev = anchor.device
                ewc_reg = 0.0
                for n, p in self.model.named_parameters():
                    if n not in self.fisher or n not in self.optpar:
                        continue

                    old_p = self.optpar[n].to(dev)
                    fisher_n = self.fisher[n].to(dev)

                    if p.shape != old_p.shape:
                        continue

                    diff = p - old_p

                    if fisher_n.numel() != 1 and fisher_n.shape != p.shape:
                        fisher_n = fisher_n.view_as(p)

                    if fisher_n.numel() == 1:
                        ewc_reg = ewc_reg + 0.5 * self.reg * fisher_n * diff.pow(2).sum()
                    else:
                        ewc_reg = ewc_reg + 0.5 * self.reg * (fisher_n * diff.pow(2)).sum()

                ewc_reg = torch.as_tensor(ewc_reg, device=dev, dtype=anchor.dtype)
                self.log("EWC_reg", ewc_reg, on_epoch=True)
                loss = loss + ewc_reg

            elif cl_mode == "REPLAY":
                anchor = self._anchor()
                lam = float(getattr(self.hparams, "replay_lambda", getattr(self, "replay_lambda", 0.5)))
                per_task_k = int(getattr(self.hparams, "episodic_mem_size", getattr(self, "episodic_max_per_task", 20)))
                total_cap = int(getattr(self.hparams, "replay_total_cap", 256))

                gathered = []
                for task_name, mem_list in self.episodic_mem.items():
                    if task_name in ("all",) or not mem_list:
                        continue
                    pick = min(per_task_k, len(mem_list))
                    chosen = random.sample(mem_list, pick)

                    for mb in chosen:
                        if not self._has_real_labels(mb):
                            continue
                        gathered.append(self._add_prefix_to_ids(mb, task_name))

                if total_cap > 0 and len(gathered) > total_cap:
                    gathered = random.sample(gathered, total_cap)

                if len(gathered) > 0:
                    big_batch = self._stack_with_padding(gathered)
                    if any(torch.is_tensor(v) for v in big_batch.values()):
                        loss_rep = self._forward_loss_one_batch(big_batch)
                        if not loss_rep.requires_grad:
                            loss_rep = loss_rep + 0.0 * anchor.sum()
                        loss = loss + lam * loss_rep

            self.log("train_loss", loss.detach(), on_epoch=True)
            task_name = self._get_task_name_from_batch(batch, default="task0")
            self.add_to_memory(task_name, batch)
            anchor = self._anchor()
            if not torch.is_tensor(loss):
                loss = torch.tensor(loss, dtype=anchor.dtype, device=anchor.device)
            if not loss.requires_grad:
                loss = loss + 0.0 * anchor.sum()
            loss = self._ensure_loss_requires_grad(loss)
            return loss

        opt = self.optimizers()
        opt.zero_grad()
        grad_ref = None

        if self.CL == "AGEM" and not self.first_task:
            grad_ref = None
            if "all" in self.episodic_mem and len(self.episodic_mem["all"]) > 0:
                pool = self.episodic_mem.get("all", [])
                if len(pool) > 0:
                    K = int(getattr(self.hparams, "agem_k", 8))
                    picked = random.sample(pool, min(K, len(pool)))

                    prepped = []
                    for mb in picked:
                        if not self._has_real_labels(mb):
                            continue
                        tname = self._get_task_name_from_batch(mb, default=None)
                        mb = self._add_prefix_to_ids(mb, tname) if tname else mb
                        prepped.append(mb)

                    if len(prepped) > 0:
                        mem_big = self._stack_with_padding(prepped)
                        mem_loss = self._forward_loss_one_batch(mem_big)
                        self.manual_backward(mem_loss)

                        grads = []
                        for p in self.model.parameters():
                            if p.requires_grad and p.grad is not None:
                                grads.append(p.grad.view(-1))
                        if len(grads) > 0:
                            grad_ref = torch.cat(grads).detach()
                            norm = grad_ref.norm().clamp_min(1e-12)
                            grad_ref = grad_ref / norm
                        self.model.zero_grad()

        if self.CL == "AGEM" and not self.first_task and grad_ref is not None:
            cur_loss = self._mean_loss_over_subbatches(batch)
            self.manual_backward(cur_loss)
            grad_cur = torch.cat([
                p.grad.view(-1) for p in self.model.parameters()
                if p.requires_grad and p.grad is not None
            ])
            grad_ref = grad_ref.to(grad_cur.device, dtype=grad_cur.dtype)
            angle = (grad_cur * grad_ref).sum()
            if angle < 0:
                length_ref = (grad_ref * grad_ref).sum().clamp_min(1e-12)
                grad_proj = grad_cur - (angle / length_ref) * grad_ref
                idx = 0
                for p in self.model.parameters():
                    if p.requires_grad and p.grad is not None:
                        n = p.numel()
                        p.grad.copy_(grad_proj[idx:idx+n].view_as(p))
                        idx += n

        elif self.CL == "AGEM":
            cur_loss = self._mean_loss_over_subbatches(batch)
            self.manual_backward(cur_loss)

        elif self.CL == "GEM" and not self.first_task:
            old_tasks = [t for t in self.gem_task_names if t != "all"]
            old_tasks = old_tasks[: self.gem_max_tasks]

            if self.grads.size(1) < len(old_tasks):
                old_tasks = old_tasks[: self.grads.size(1)]

            col = 0
            for tname in old_tasks:
                mem_list = self.episodic_mem.get(tname, [])
                if not mem_list:
                    continue
                mem_b = sample(mem_list, 1)[0]
                mem_b = self._add_prefix_to_ids(mem_b, tname)
                mem_loss = self._forward_loss_one_batch(mem_b)
                self._gem_store_mem_grad(col, mem_loss, tname)
                col += 1

            cur_loss = self._mean_loss_over_subbatches(batch)
            self.manual_backward(cur_loss)

            dev = self._anchor().device
            cur_flat = torch.zeros(sum(self.grad_dims), device=dev)
            cnt = 0
            for p in self.model.parameters():
                if p.requires_grad and p.grad is not None:
                    sz = p.numel()
                    cur_flat[cnt:cnt+sz].copy_(p.grad.view(-1))
                    cnt += sz

            if col > 0:
                old_gpu = self.grads[:, :col].to(dev)
                projected = self.project2cone2(
                    cur_flat.unsqueeze(1),
                    old_gpu,
                    margin=self.gem_margin
                ).view(-1)
                self.overwrite_grad(self.model.parameters, projected, self.grad_dims)

        elif self.CL == "GEM" and self.first_task:
            cur_loss = self._mean_loss_over_subbatches(batch)
            self.manual_backward(cur_loss)

        opt.step()
        self.log("train_loss", cur_loss.detach(), on_epoch=True)
        if self.CL not in ("VANILLA", "MULTI"):
            task_name = self._get_task_name_from_batch(batch, default="task0")
            self.add_to_memory(task_name, batch)
            if self.CL in ("AGEM", "GEM") and self.first_task:
                seen_real_tasks = [k for k in self.episodic_mem.keys() if k not in ("all",)]
                if len(set(seen_real_tasks)) >= 2:
                    self.first_task = False
        return None

    def on_validation_epoch_start(self):
        self._val_sums.clear()
        self._val_counts.clear()

    def on_fit_start(self):
        if getattr(self.hparams, "CL", "") == "MULTI":
            self.val_task_names = getattr(self, "val_task_names", None)

    def validation_step(self, batch, batch_idx, dataloader_idx: int = 0):
        if isinstance(batch, dict) and all(isinstance(v, dict) for v in batch.values()):
            losses = []
            for task_name, sub_b in batch.items():
                sub_b = self._add_prefix_to_ids(sub_b, task_name)
                losses.append(self._forward_loss_one_batch(sub_b))
            loss = torch.stack(losses).mean()

            self._val_sums[dataloader_idx] += float(loss.detach().cpu())
            self._val_counts[dataloader_idx] += 1
            self.log('val_loss', loss.detach(), prog_bar=False, on_step=False, on_epoch=True)
            self.log(f'val_loss_task{dataloader_idx}', loss.detach(), prog_bar=False, on_step=False, on_epoch=True)
            loss = self._ensure_loss_requires_grad(loss)
            return loss

        if isinstance(batch, (list, tuple)):
            losses = [self._forward_loss_one_batch(b) for b in batch]
            losses = [l if torch.is_tensor(l) else torch.tensor(l, device=self.device) for l in losses]
            loss = torch.stack(losses).mean()
            self._val_sums[dataloader_idx] += float(loss.detach().cpu())
            self._val_counts[dataloader_idx] += 1
            self.log('val_loss', loss.detach(), prog_bar=False, on_step=False, on_epoch=True)
            self.log(f'val_loss_task{dataloader_idx}', loss.detach(), prog_bar=False, on_step=False, on_epoch=True)
            loss = self._ensure_loss_requires_grad(loss)
            return loss

        if (
            isinstance(batch, dict)
            and self.model_type in ("t5", "bart")
            and getattr(self.hparams, "CL", "") == "MULTI"
        ):
            task_name = None
            if "task_id" in batch and batch["task_id"]:
                t0 = batch["task_id"][0]
                task_name = t0 if isinstance(t0, str) else str(t0)
            if task_name is None and hasattr(self, "val_task_names") and self.val_task_names:
                if 0 <= dataloader_idx < len(self.val_task_names):
                    task_name = self.val_task_names[dataloader_idx]
            if task_name:
                batch = self._add_prefix_to_ids(batch, task_name)

        loss = self._forward_loss_one_batch(batch)

        self._val_sums[dataloader_idx] += float(loss.detach().cpu())
        self._val_counts[dataloader_idx] += 1

        bs = 1
        if isinstance(batch, dict):
            if "input_ids" in batch and hasattr(batch["input_ids"], "size"):
                bs = int(batch["input_ids"].size(0))
            elif "encoder_input" in batch and hasattr(batch["encoder_input"], "size"):
                bs = int(batch["encoder_input"].size(0))

        self.log('val_loss', loss.detach(), prog_bar=False, on_step=False, on_epoch=True)
        self.log(f'val_loss_task{dataloader_idx}', loss.detach(), prog_bar=False, on_step=False, on_epoch=True)
        loss = self._ensure_loss_requires_grad(loss)
        return loss

    def on_validation_epoch_end(self):
        per_task = []
        for k in sorted(self._val_sums.keys()):
            if self._val_counts[k] > 0:
                per_task.append(self._val_sums[k] / self._val_counts[k])
        if len(per_task) == 0:
            return
        macro = sum(per_task) / len(per_task)
        self.log('val_macro', torch.tensor(macro, device=self.device), prog_bar=True)

    def configure_optimizers(self):
        if self.CL == "ADAPTER":
            if self.model_type in ("gpt2", "t5"):
                params = [p for n, p in self.named_parameters() if "adapter" in n]
            else:
                params = self.parameters()
        elif self.CL == "PROMPT":
            params = [p for n, p in self.named_parameters() if "prompt" in n]
        else:
            params = self.parameters()

        if getattr(self.hparams, "CL", "") == "MULTI":
            return TorchAdamW(params, lr=self.lr)
        else:
            return HFAdamW(params, lr=self.lr, correct_bias=True)

    def backward(self, loss, *args, **kwargs):
        anchor = self._anchor()
        if not torch.is_tensor(loss):
            loss = torch.tensor(
                loss,
                dtype=anchor.dtype,
                device=anchor.device,
            )
        if not loss.requires_grad:
            loss = loss + 0.0 * anchor.sum()
        return super().backward(loss, *args, **kwargs)

    def manual_backward(self, loss, *args, **kwargs):
        anchor = self._anchor()
        if not torch.is_tensor(loss):
            loss = torch.tensor(loss, dtype=anchor.dtype, device=anchor.device)
        if not loss.requires_grad:
            loss = loss + 0.0 * anchor.sum()
        return super().manual_backward(loss, *args, **kwargs)
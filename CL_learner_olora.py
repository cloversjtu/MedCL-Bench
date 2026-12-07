import os
import math
import time
import random
from collections import defaultdict
from typing import Dict, Any, List, Tuple, Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW as TorchAdamW
from types import SimpleNamespace

import pytorch_lightning as pl
from transformers import (
    GPT2Tokenizer,
    GPT2LMHeadModel,
    BartTokenizer,
    BartForConditionalGeneration,
    T5ForConditionalGeneration,
    T5TokenizerFast,
)

try:
    from transformers import AdamW as HFAdamW
except Exception:
    HFAdamW = TorchAdamW

try:
    from model.adapterGPT2 import GPT2Adapter
except Exception:
    GPT2Adapter = None

try:
    from model.promptGPT2 import GPT2Prompt
except Exception:
    GPT2Prompt = None

try:
    from model.adapter_t5 import AdapterT5
except Exception:
    AdapterT5 = None

try:
    from peft import LoraConfig, get_peft_model, TaskType
    _HAS_PEFT = True
except Exception as e:
    print("[PEFT IMPORT FAILED]", repr(e))
    _HAS_PEFT = False


def _safe_get_param_numel(parameters):
    try:
        return sum(p.numel() for p in parameters)
    except Exception:
        return 0


class Seq2SeqToD(pl.LightningModule):
    def __init__(self, args=None, **kwargs):
        super().__init__()
        if args is None:
            hparams_dict = dict(kwargs)
        elif isinstance(args, dict):
            hparams_dict = dict(args)
        elif hasattr(args, "__dict__"):
            hparams_dict = vars(args)
        else:
            raise TypeError(f"Unsupported args type: {type(args)}")

        self.save_hyperparameters(hparams_dict)
        self.args = SimpleNamespace(**hparams_dict)

        mc = self.args.model_checkpoint.lower()

        self.model_name = args.model_checkpoint
        self.CL = args.CL
        self.model_type = None
        self.lr = float(getattr(args, "lr", 3e-4))
        self.ortho_lambda = float(getattr(args, "ortho_lambda", 0.0))

        if "t5" in mc:
            self._init_t5(args)
        elif "bart" in mc:
            self._init_bart(args)
        elif "gpt2" in mc:
            self._init_gpt2(args)
        else:
            raise ValueError(f"Unknown model checkpoint type: {args.model_checkpoint}")

        self.current_task = 0
        self.n_tasks = getattr(args, "n_tasks", 1)
        self.fisher: Dict[str, torch.Tensor] = {}
        self.optpar: Dict[str, torch.Tensor] = {}
        self.episodic_mem: Dict[str, List[Any]] = defaultdict(list)
        self.reply_memory: List[Any] = []
        self.task_list_seen: List[str] = []
        self.clinit: bool = bool(getattr(args, "clinit", False))

        self.use_manual_optim = (self.CL in ["GEM", "AGEM"])
        self.automatic_optimization = not self.use_manual_optim

        self.val_task_names: List[str] = []
        self.current_adapter_idx: int = 0

        self.grad_dims: List[int] = []
        self.gem_task_names: List[str] = []
        self.gem_max_tasks = int(getattr(args, "gem_max_tasks", 6))
        self.gem_margin = float(getattr(args, "gem_margin", 0.0))
        self.grads: Optional[torch.Tensor] = None

        self.episodic_max_per_task = int(getattr(args, "episodic_mem_size", 50))
        self.replay_lambda = float(getattr(args, "replay_lambda", 0.5))
        self.first_task = True

        if self.CL == "GEM":
            self.set_up_gem()

        total_params = _safe_get_param_numel(self.model.parameters())
        trainable_params = _safe_get_param_numel([p for p in self.model.parameters() if p.requires_grad])
        print(f"[Model] total params = {total_params/1e6:.2f}M | trainable = {trainable_params/1e6:.2f}M | CL={self.CL}")

    def _init_t5(self, args):
        if self.CL == "ADAPTER":
            if AdapterT5 is None:
                raise RuntimeError("AdapterT5 not available, but CL=ADAPTER requested.")
            model = AdapterT5.from_pretrained(args.model_checkpoint)
            model.add_adapters(bottleneck_size=args.bottleneck_size, adapter_num=args.number_of_adpt)
            tok = T5TokenizerFast.from_pretrained(args.model_checkpoint)
            model.resize_token_embeddings(len(tok))
            self.model_type = "t5"
            self.model = model
            self.tokenizer = tok
            self._lora_A: List[nn.Parameter] = []

        elif self.CL == "OLORA":
            if not _HAS_PEFT:
                raise RuntimeError("OLORA requested but `peft` is not installed.")
            base = T5ForConditionalGeneration.from_pretrained(args.model_checkpoint)
            tok = T5TokenizerFast.from_pretrained(args.model_checkpoint)
            base.resize_token_embeddings(len(tok))
            target_modules = ["q", "k", "v", "o", "wi_0", "wi_1", "wo"]
            lcfg = LoraConfig(
                task_type=TaskType.SEQ_2_SEQ_LM,
                r=int(getattr(args, "lora_r", 8)),
                lora_alpha=int(getattr(args, "lora_alpha", 16)),
                lora_dropout=float(getattr(args, "lora_dropout", 0.0)),
                bias="none",
                target_modules=target_modules
            )
            lora_model = get_peft_model(base, lcfg)
            self._lora_A: List[nn.Linear] = []
            for _, m in lora_model.named_modules():
                if hasattr(m, "lora_A") and isinstance(m.lora_A, dict) and "default" in m.lora_A:
                    self._lora_A.append(m.lora_A["default"])
            self.model_type = "t5"
            self.model = lora_model
            self.tokenizer = tok

        else:
            model = T5ForConditionalGeneration.from_pretrained(args.model_checkpoint)
            tok = T5TokenizerFast.from_pretrained(args.model_checkpoint)
            model.resize_token_embeddings(len(tok))
            self.model_type = "t5"
            self.model = model
            self.tokenizer = tok
            self._lora_A: List[nn.Parameter] = []

    def _init_bart(self, args):
        model = BartForConditionalGeneration.from_pretrained(args.model_checkpoint)
        tok = BartTokenizer.from_pretrained(args.model_checkpoint, bos_token="[bos]", eos_token="[eos]", sep_token="[sep]")
        model.resize_token_embeddings(len(tok))
        self.model_type = "bart"
        self.model = model
        self.tokenizer = tok
        self._lora_A: List[nn.Parameter] = []

    def _init_gpt2(self, args):
        if self.CL == "ADAPTER":
            if GPT2Adapter is None:
                raise RuntimeError("GPT2Adapter not available, but CL=ADAPTER requested.")
            model = GPT2Adapter.from_pretrained(args.model_checkpoint)
            model.add_adapters(bottleneck_size=args.bottleneck_size, adapter_num=args.number_of_adpt)
        elif self.CL == "PROMPT":
            if GPT2Prompt is None:
                raise RuntimeError("GPT2Prompt not available, but CL=PROMPT requested.")
            model = GPT2Prompt.from_pretrained(args.model_checkpoint)
        else:
            model = GPT2LMHeadModel.from_pretrained(args.model_checkpoint)

        tok = GPT2Tokenizer.from_pretrained(
            args.model_checkpoint,
            bos_token="[bos]", eos_token="[eos]",
            sos_token="[SOS]", sep_token="[sep]", pad_token='[PAD]'
        )
        model.resize_token_embeddings(len(tok))
        self.model_type = "gpt2"
        self.model = model
        self.tokenizer = tok
        self._lora_A: List[nn.Parameter] = []

    def reload_model(self):
        if self.model_type == "t5":
            base = T5ForConditionalGeneration.from_pretrained(self.model_name)
            base.resize_token_embeddings(len(self.tokenizer))
            self.model = base
        else:
            raise RuntimeError("reload_model() currently only implemented for T5 baseline.")

    def set_number_of_tasks(self, n_tasks: int):
        self.n_tasks = int(n_tasks)

    def set_up_gem(self):
        dims = []
        for p in self.model.parameters():
            dims.append(p.numel())
        self.grad_dims = dims
        total = sum(dims)
        self.gem_task_names = []
        self.grads = torch.zeros(total, max(1, int(getattr(self, "gem_max_tasks", 6))), device="cpu")

    def _forward_loss_one_batch(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        metrics = {}

        if self.model_type in ["t5", "bart"]:
            outputs = self.model(
                input_ids=batch["input_ids"],
                attention_mask=batch.get("attention_mask", None),
                labels=batch.get("labels", None),
            )
            loss = outputs.loss
            if loss is not None:
                metrics["ppl"] = float(torch.exp(loss.detach()).clamp(max=1e4))

        elif self.model_type == "gpt2":
            outputs = self.model(
                input_ids=batch["input_ids"],
                attention_mask=batch.get("attention_mask", None),
                labels=batch.get("labels", None),
            )
            loss = outputs.loss
            if loss is not None:
                metrics["ppl"] = float(torch.exp(loss.detach()).clamp(max=1e4))
        else:
            raise ValueError(f"Unknown model_type={self.model_type}")

        if (self.CL == "OLORA") and hasattr(self, "_lora_A") and self._lora_A and self.ortho_lambda > 0.0:
            ortho_terms = []
            for a in self._lora_A:
                if a is None or not hasattr(a, "weight"):
                    continue
                W = a.weight
                AA_t = W @ W.t()
                I = torch.eye(AA_t.size(0), device=AA_t.device, dtype=AA_t.dtype)
                ortho_terms.append(F.mse_loss(AA_t, I))
            if ortho_terms:
                ortho = torch.stack(ortho_terms).mean()
                loss = loss + self.ortho_lambda * ortho
                metrics["ortho"] = float(ortho.detach())

        return loss, metrics

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):
        loss, metrics = self._forward_loss_one_batch(batch)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)

        for k, v in metrics.items():
            self.log(f"train_{k}", v, on_step=True, on_epoch=True, prog_bar=False)
        return loss

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):
        loss, metrics = self._forward_loss_one_batch(batch)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        for k, v in metrics.items():
            self.log(f"val_{k}", v, on_step=False, on_epoch=True, prog_bar=False)

        if getattr(self.hparams, "CL", "") == "MULTI":
            self.log("val_macro", (-loss).detach(), on_step=False, on_epoch=True, prog_bar=False)

        return {"val_loss": loss}

    def configure_optimizers(self):
        if self.CL == "ADAPTER":
            params = [p for n, p in self.named_parameters() if ("adapter" in n and p.requires_grad)]
        elif self.CL == "PROMPT":
            params = [p for n, p in self.named_parameters() if ("prompt" in n and p.requires_grad)]
        elif self.CL == "OLORA":
            all_params = [p for p in self.model.parameters() if p.requires_grad]
            lora_params, other_params = [], []
            for n, p in self.model.named_parameters():
                if not p.requires_grad:
                    continue
                if "lora_" in n:
                    lora_params.append(p)
                else:
                    other_params.append(p)

            params = [
                {"params": lora_params, "weight_decay": 0.0},
                {"params": other_params, "weight_decay": 0.01},
            ]

        else:
            params = list(self.parameters())

        if getattr(self.hparams, "CL", "") == "MULTI":
            opt = TorchAdamW(params, lr=self.lr)
        else:
            opt = HFAdamW(params, lr=self.lr)

        return opt

    def on_train_epoch_end(self, outputs=None):
        pass

    def on_validation_epoch_end(self, outputs=None):
        pass

    def _push_to_memory(self, task_name: str, samples: List[Any], max_keep: Optional[int] = None):
        if max_keep is None:
            max_keep = self.episodic_max_per_task
        mem = self.episodic_mem[task_name]
        mem.extend(samples)
        if len(mem) > max_keep:
            self.episodic_mem[task_name] = mem[-max_keep:]

    def _store_grad(self, task_slot: int):
        if self.grads is None:
            return
        cnt = 0
        for p in self.model.parameters():
            if p.requires_grad:
                sz = p.numel()
                g = p.grad
                if g is None:
                    self.grads[cnt:cnt+sz, task_slot].fill_(0.0)
                else:
                    self.grads[cnt:cnt+sz, task_slot].copy_(g.data.view(-1).cpu())
                cnt += sz

    def model_clinit_adapter(self, new_idx: int):
        pass
import os
import math
import json
import random
import argparse
from collections import defaultdict
from typing import Dict, List, Any, Optional

import torch
import torch.nn as nn
from deepspeed.accelerator import get_accelerator
from torch.utils.data import DataLoader, ConcatDataset, Dataset
from functools import partial
from utils.data_unified import get_unified_dataloaders, make_loader

from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
)
from typing import Dict, List, Any, Optional
from deepspeed import zero
from utils.data_unified import get_unified_dataloaders
import sys
CUR_DIR = os.path.dirname(os.path.abspath(__file__))
if CUR_DIR not in sys.path:
    sys.path.insert(0, CUR_DIR)

import cl_deepspeed
from test_multi_label import test_model_seq2seq
import torch.nn.functional as F
try:
    from peft import LoraConfig, get_peft_model, TaskType
    HAS_PEFT = True
except Exception:
    HAS_PEFT = False

def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

from typing import Dict, List, Iterator, Optional
from torch.utils.data import Sampler
import torch.distributed as dist

class MultiTaskBatchSampler(Sampler):
    def __init__(
        self,
        task_to_indices: Dict[str, List[int]],
        batch_size: int,
        drop_last: bool = True,
        sampling: str = "temperature",
        temperature: float = 0.7,
        seed: int = 42,
        total_batches: Optional[int] = None,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
    ):
        if rank is None or world_size is None:
            if dist.is_available() and dist.is_initialized():
                rank = dist.get_rank()
                world_size = dist.get_world_size()
            else:
                rank = 0
                world_size = 1
        self.rank = int(rank)
        self.world_size = int(world_size)

        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.sampling = sampling.lower()
        self.temperature = float(temperature)
        self.seed = int(seed)
        self.total_batches = total_batches

        assert self.batch_size > 0

        sharded: Dict[str, List[int]] = {}
        for t, idxs in task_to_indices.items():
            idxs = list(idxs)
            idxs_rank = idxs[self.rank::self.world_size]
            if len(idxs_rank) > 0:
                sharded[t] = idxs_rank

        self.task_to_indices = {k: v[:] for k, v in sharded.items()}
        self.tasks = list(self.task_to_indices.keys())
        assert len(self.tasks) > 0, f"[MultiTaskBatchSampler] rank={self.rank} got no data after sharding."

        sizes = {t: len(self.task_to_indices[t]) for t in self.tasks}
        if self.sampling == "uniform":
            probs = [1.0 for _ in self.tasks]
        elif self.sampling == "proportional":
            probs = [max(1, sizes[t]) for t in self.tasks]
        elif self.sampling == "temperature":
            probs = [max(1, sizes[t]) ** self.temperature for t in self.tasks]
        else:
            raise ValueError(f"Unknown sampling={self.sampling}")

        s = sum(probs)
        self.task_probs = [p / s for p in probs]

        self._rng = random.Random(self.seed)
        self._cursors = {t: 0 for t in self.tasks}

        self._epoch_batches_est = 0
        for t in self.tasks:
            n = len(self.task_to_indices[t])
            if self.drop_last:
                self._epoch_batches_est += n // self.batch_size
            else:
                self._epoch_batches_est += math.ceil(n / self.batch_size)

        self.set_epoch(0)

    def __len__(self) -> int:
        if self.total_batches is not None:
            return int(self.total_batches)
        return int(self._epoch_batches_est)

    def set_epoch(self, epoch: int):
        base = self.seed + 1000 * int(epoch)
        self._rng = random.Random(base + 17 * self.rank)

        for t in self.tasks:
            self._rng.shuffle(self.task_to_indices[t])
            self._cursors[t] = 0

    def _sample_task(self) -> str:
        r = self._rng.random()
        cum = 0.0
        for t, p in zip(self.tasks, self.task_probs):
            cum += p
            if r <= cum:
                return t
        return self.tasks[-1]

    def __iter__(self) -> Iterator[List[int]]:
        target = len(self)
        yielded = 0
        while yielded < target:
            t = self._sample_task()
            idxs = self.task_to_indices[t]
            cur = self._cursors[t]

            if cur + self.batch_size > len(idxs):
                self._rng.shuffle(idxs)
                cur = 0

            batch = idxs[cur:cur + self.batch_size]
            self._cursors[t] = cur + self.batch_size

            if len(batch) < self.batch_size and self.drop_last:
                continue

            yielded += 1
            yield batch


def save_hf_checkpoint(engine, cl_model, tokenizer, output_dir: str):
    if output_dir is None:
        if engine.global_rank == 0:
            print("[save_hf_checkpoint] output_dir is None, 不保存模型。")
        return

    hf_ckpt_dir = os.path.join(output_dir, "HF_CKPT")
    os.makedirs(hf_ckpt_dir, exist_ok=True)

    wrapped = engine.module if hasattr(engine, "module") else engine
    model = wrapped.model if isinstance(wrapped, CLModel) else wrapped

    if engine.global_rank == 0:
        print(f"[save_hf_checkpoint] will save to: {hf_ckpt_dir}")

    state_dict = {}
    sd = model.state_dict()
    param_map = dict(model.named_parameters())
    ptr2cpu = {}

    for name, tensor in sd.items():
        p = param_map.get(name, None)

        if p is not None:
            with zero.GatheredParameters([p], modifier_rank=0):
                if engine.global_rank == 0:
                    cpu_t = p.detach().cpu()
                    state_dict[name] = cpu_t
                    try:
                        ptr2cpu[p.data_ptr()] = cpu_t
                    except Exception:
                        pass
        else:
            if engine.global_rank == 0:
                if torch.is_tensor(tensor):
                    try:
                        cpu_t = ptr2cpu.get(tensor.data_ptr(), None)
                    except Exception:
                        cpu_t = None

                    if cpu_t is not None:
                        state_dict[name] = cpu_t
                    else:
                        state_dict[name] = tensor.detach().cpu()
                else:
                    state_dict[name] = tensor

    if engine.global_rank == 0:
        out_path = os.path.join(hf_ckpt_dir, "pytorch_model.bin")
        torch.save(state_dict, out_path)
        model.config.save_pretrained(hf_ckpt_dir)
        tokenizer.save_pretrained(hf_ckpt_dir)
        print(f"[save_hf_checkpoint] Rank0 wrote: {out_path}")
        print(f"[save_hf_checkpoint] HF_CKPT dir contents = {os.listdir(hf_ckpt_dir)}")


def move_to_device(batch: Dict[str, torch.Tensor], device: torch.device):
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


HF_EXCLUDE_KEYS = {"task_id"}

def to_hf_batch(batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    hf_batch = {}
    for k, v in batch.items():
        if k in HF_EXCLUDE_KEYS:
            continue
        if isinstance(v, torch.Tensor):
            hf_batch[k] = v
    return hf_batch


def flatten_grads(params: List[torch.nn.Parameter]) -> torch.Tensor:
    flats = []
    for p in params:
        if p.grad is None:
            flats.append(torch.zeros(p.numel(), dtype=torch.float32, device="cpu"))
        else:
            flats.append(p.grad.detach().cpu().to(torch.float32).view(-1))
    return torch.cat(flats, dim=0)


def assign_grads_from_vector(params: List[torch.nn.Parameter], grad_vec: torch.Tensor):
    offset = 0
    for p in params:
        numel = p.numel()
        g_slice = grad_vec[offset: offset + numel].view_as(p.data)
        g_slice = g_slice.to(device=p.device, dtype=p.dtype)
        if p.grad is None:
            p.grad = g_slice.clone()
        else:
            p.grad.copy_(g_slice)
        offset += numel


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.dot(a, b) / (a.norm() * b.norm() + 1e-12)


def is_ewc_param(name: str, p: torch.nn.Parameter) -> bool:
    if not p.requires_grad:
        return False
    if p.ndim == 0 or p.numel() == 0:
        return False
    return True


def get_gem_agem_param_list(model: nn.Module):
    selected = []
    for name, p in model.named_parameters():
        if not p.requires_grad or p.numel() == 0:
            continue
        if ("lora" in name.lower()) or ("adapter" in name.lower()):
            selected.append(p)
    if not selected:
        for name, p in model.named_parameters():
            if p.requires_grad and p.ndim == 1 and ("layernorm" in name.lower() or "ln" in name.lower()):
                selected.append(p)
                if len(selected) >= 32:
                    break
    return selected


class CLModel(nn.Module):
    def __init__(self, base_model: nn.Module, cl_mode: str, l2_lambda: float = 0.0,
                 ewc_lambda: float = 0.0, replay_lambda: float = 1.0,
                 episodic_mem_size: int = 256, ortho_lambda: float = 0.0):
        super().__init__()
        self.model = base_model
        self.cl_mode = cl_mode.upper()
        self.l2_lambda = l2_lambda
        self.ewc_lambda = ewc_lambda
        self.replay_lambda = replay_lambda
        self.episodic_mem_size = episodic_mem_size
        self.ortho_lambda = float(ortho_lambda)
        self.lora_A_mats: List[nn.Module] = []
        self.prev_params_l2: Dict[str, torch.Tensor] = {}
        self.l2_last_penalty: float = 0.0
        self.prev_params: Dict[str, torch.Tensor] = {}
        self.fisher: Dict[str, torch.Tensor] = {}
        self.replay_buffer: List[Dict[str, torch.Tensor]] = []
        self.episodic_mem_per_task: Dict[str, List[Dict[str, torch.Tensor]]] = defaultdict(list)
        self.task_ids: List[str] = []
        self.current_task_id: Optional[str] = None

        if self.cl_mode == "ADAPTER":
            for n, p in self.model.named_parameters():
                if ("adapter" not in n) and ("lora" not in n):
                    p.requires_grad = False
                else:
                    p.requires_grad = True

        if self.cl_mode == "OLORA":
            for _, m in self.model.named_modules():
                if not hasattr(m, "lora_A"):
                    continue

                A_mod = None
                if isinstance(m.lora_A, dict):
                    A_mod = m.lora_A.get("default", None)
                elif isinstance(m.lora_A, nn.ModuleDict):
                    A_mod = m.lora_A.get("default", None)

                if A_mod is not None:
                    self.lora_A_mats.append(A_mod)

            if len(self.lora_A_mats) == 0:
                if torch.distributed.is_initialized():
                    if torch.distributed.get_rank() == 0:
                        print("[OLORA] Warning: 没有找到任何 lora_A，正交约束将不起作用。")
                else:
                    print("[OLORA] Warning: 没有找到任何 lora_A，正交约束将不起作用。")

    def forward(self, **kwargs):
        return self.model(**kwargs)

    def loss_on_batch(self, batch):
        if "labels" in batch and torch.is_tensor(batch["labels"]):
            if batch["labels"].dim() == 2:
                return self.model(**batch).loss

            if batch["labels"].dim() == 1:
                if hasattr(self.model, "classifier") or self.model.__class__.__name__.endswith("ForSequenceClassification"):
                    out = self.model(**{k: v for k, v in batch.items() if k != "labels"})
                    return F.cross_entropy(out.logits, batch["labels"].long())

                raise RuntimeError(
                    "Got classification labels [B]. Please run with --model_type cls "
                    "(AutoModelForSequenceClassification). "
                    "Seq2Seq/CausalLM expects token-level labels [B,L]."
                )

        out = self.model(**batch)
        if hasattr(out, "loss") and out.loss is not None:
            return out.loss
        raise RuntimeError("No labels provided and model did not return loss.")

    def add_l2_grad(self):
        self.l2_last_penalty = getattr(self, "l2_last_penalty", 0.0)
        return

    def l2_penalty_value(self) -> float:
        return float(self.l2_last_penalty)

    def save_l2_reference(self):
        self.prev_params_l2 = {}
        n = 0
        for name, p in self.model.named_parameters():
            if (not p.requires_grad) or p.numel() == 0:
                continue
            snap = p.detach().clone()
            self.prev_params_l2[name] = snap
            n += snap.numel()

        self.l2_last_penalty = 0.0
        print(f"[L2 save_ref] collected {len(self.prev_params_l2)} params, total_elems={n}")

    def l2_penalty(self) -> torch.Tensor:
        if (not self.prev_params_l2) or self.l2_lambda == 0.0:
            device = next(self.parameters()).device
            self.l2_last_penalty = 0.0
            return torch.zeros([], device=device, dtype=torch.float32)

        device = next(self.parameters()).device
        diff2_sum = torch.zeros([], device=device, dtype=torch.float32)
        total_elems = 0

        for name, p in self.model.named_parameters():
            if (not p.requires_grad) or (name not in self.prev_params_l2):
                continue
            if p.numel() == 0:
                continue

            prev = self.prev_params_l2[name]

            if prev.device != p.device or prev.dtype != p.dtype:
                prev = prev.to(device=p.device, dtype=p.dtype)
                self.prev_params_l2[name] = prev

            if prev.shape != p.shape:
                continue

            diff = p - prev
            diff2_sum += (diff * diff).sum().float()
            total_elems += diff.numel()

        if total_elems == 0:
            self.l2_last_penalty = 0.0
            return torch.zeros([], device=device, dtype=torch.float32)

        penalty = self.l2_lambda * diff2_sum
        self.l2_last_penalty = float(penalty.detach().cpu())
        return penalty

    def save_ewc_reference(self):
        self.prev_params = {
            name: p.detach().clone()
            for name, p in self.model.named_parameters()
            if p.requires_grad
        }

    def ewc_penalty(self) -> torch.Tensor:
        if not self.prev_params or not self.fisher:
            return torch.zeros([], device=next(self.parameters()).device)

        device = next(self.parameters()).device
        total = torch.zeros([], device=device, dtype=torch.float32)
        n_elems = 0

        for name, p in self.model.named_parameters():
            if (not p.requires_grad) or (name not in self.prev_params) or (name not in self.fisher):
                continue

            prev = self.prev_params[name]
            fisher = self.fisher[name]

            if prev.device != p.device or prev.dtype != p.dtype:
                prev = prev.to(device=p.device, dtype=p.dtype)
                self.prev_params[name] = prev
            if fisher.device != p.device:
                fisher = fisher.to(device=p.device)
                self.fisher[name] = fisher

            diff = (p - prev).float()
            f32 = fisher.float()

            total = total + (f32 * diff * diff).sum()
            n_elems += diff.numel()

        if n_elems == 0:
            return torch.zeros([], device=device, dtype=torch.float32)

        return self.ewc_lambda * total

    @staticmethod
    def _truncate_batch_cpu(batch: Dict[str, Any],
                            max_bs: int = 16,
                            max_len: int = 512) -> Dict[str, Any]:
        out = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                v2 = v[:max_bs]
                if v2.dim() == 2 and v2.size(1) > max_len:
                    v2 = v2[:, :max_len]
                out[k] = v2.detach().cpu()
            else:
                if isinstance(v, list):
                    out[k] = v[:max_bs]
                else:
                    out[k] = v
        return out

    def add_to_replay(self, batch: Dict[str, torch.Tensor]):
        cpu_batch = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                cpu_batch[k] = v.detach().cpu() if v.is_cuda else v.detach()
        self.replay_buffer.append(cpu_batch)
        if len(self.replay_buffer) > self.episodic_mem_size:
            self.replay_buffer = self.replay_buffer[-self.episodic_mem_size:]

    def sample_replay_batch(self) -> Optional[Dict[str, torch.Tensor]]:
        if not self.replay_buffer:
            return None
        return random.choice(self.replay_buffer)

    def add_to_episodic_memory(self, task_id: str, batch: Dict[str, torch.Tensor]):
        tiny = self._truncate_batch_cpu(batch, max_bs=16, max_len=512)
        buf = self.episodic_mem_per_task[task_id]
        buf.append(tiny)
        if len(buf) > self.episodic_mem_size:
            self.episodic_mem_per_task[task_id] = buf[-self.episodic_mem_size:]

        allbuf = self.episodic_mem_per_task["all"]
        allbuf.append(tiny)
        cap = self.episodic_mem_size * 10
        if len(allbuf) > cap:
            self.episodic_mem_per_task["all"] = allbuf[-cap:]

    def sample_episodic_batches_all_tasks(self, num_per_task: int = 1) -> List[Dict[str, torch.Tensor]]:
        all_batches = []
        for tid, buf in self.episodic_mem_per_task.items():
            for _ in range(min(num_per_task, len(buf))):
                all_batches.append(random.choice(buf))
        return all_batches

    def start_new_task(self, task_id: str):
        if task_id not in self.task_ids:
            self.task_ids.append(task_id)
        self.current_task_id = task_id


def has_supervision(hf_batch: Dict[str, torch.Tensor]) -> bool:
    if "labels" not in hf_batch:
        return False
    lab = hf_batch["labels"]
    if not torch.is_tensor(lab):
        return False
    return (lab != -100).any().item()


def compute_fisher_information(engine, cl_model: CLModel, dataloader: DataLoader, max_batches: int = 100):
    device = engine.device
    model = cl_model.model
    model.train()

    params = [
        (n, p) for n, p in model.named_parameters()
        if is_ewc_param(n, p)
    ]

    if engine.global_rank == 0:
        print(f"[EWC fisher] num_ewc_params = {len(params)}")

    fisher_accum = {
        n: torch.zeros_like(p, device=p.device, dtype=torch.float32)
        for n, p in params
    }

    n_used = 0

    for batch in dataloader:
        if n_used >= max_batches:
            break

        for k, v in batch.items():
            if isinstance(v, torch.Tensor) and v.size(0) > 1:
                batch[k] = v[:1]

        batch = move_to_device(batch, device)
        batch = to_hf_batch(batch)

        if not has_supervision(batch):
            continue

        engine.zero_grad()
        loss = cl_model.loss_on_batch(batch)
        engine.backward(loss)

        for (name, p) in params:
            g = p.grad
            if g is None:
                continue
            g32 = g.detach().to(dtype=torch.float32)
            fisher_accum[name] += g32 * g32

        engine.zero_grad()
        n_used += 1

    denom = max(1, n_used)

    cl_model.fisher = {
        k: (v / denom).detach()
        for k, v in fisher_accum.items()
    }

    cl_model.prev_params = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if is_ewc_param(name, p)
    }

    if engine.global_rank == 0:
        print(
            f"[EWC fisher] n_used={n_used}, "
            f"len(fisher)={len(cl_model.fisher)}, "
            f"len(prev_params)={len(cl_model.prev_params)}"
        )
        if cl_model.fisher:
            all_vals = torch.cat([v.view(-1) for v in cl_model.fisher.values()])
            print(
                f"[EWC fisher] mean={all_vals.mean().item():.6e}, "
                f"max={all_vals.max().item():.6e}, "
                f"min={all_vals.min().item():.6e}"
            )


def gem_project_gradient(current_grad: torch.Tensor,
                         ref_grads: List[torch.Tensor]) -> torch.Tensor:
    g = current_grad.float().cpu()
    for gk in ref_grads:
        gk = gk.float().cpu()
        dot = torch.dot(g, gk)
        if dot < 0:
            g = g - (dot / (torch.dot(gk, gk) + 1e-12)) * gk
    return g


def agem_project_gradient(current_grad: torch.Tensor,
                          ref_grad: torch.Tensor) -> torch.Tensor:
    g = current_grad.float().cpu()
    g_ref = ref_grad.float().cpu()
    dot = torch.dot(g, g_ref)
    if dot < 0:
        g = g - (dot / (torch.dot(g_ref, g_ref) + 1e-12)) * g_ref
    return g


def compute_agem_ref_grad_from_all(
    engine,
    cl_model,
    device,
    params,
    K: int = 1,
    max_bs: int = 1,
    max_len: int = 256,
):
    pool = cl_model.episodic_mem_per_task.get("all", [])
    if not pool:
        return None

    picked = random.sample(pool, min(int(K), len(pool)))

    engine.zero_grad()
    cnt = 0

    for mb in picked:
        mb = move_to_device(mb, device)
        hb = to_hf_batch(mb)

        for k, v in list(hb.items()):
            if not torch.is_tensor(v):
                hb.pop(k, None)
                continue
            v = v[:max_bs]
            if v.dim() == 2 and v.size(1) > max_len:
                v = v[:, :max_len]
            hb[k] = v

        loss = cl_model.loss_on_batch(hb)
        engine.backward(loss)
        cnt += 1

    if cnt == 0:
        engine.zero_grad()
        return None

    g_ref = flatten_grads(params)
    g_ref = g_ref / float(cnt)

    engine.zero_grad()
    return g_ref


def stack_with_padding(hb_list, pad_id=0, label_pad_id=-100):
    common_keys = None
    for hb in hb_list:
        ks = {k for k, v in hb.items() if torch.is_tensor(v)}
        common_keys = ks if common_keys is None else (common_keys & ks)
    keys = sorted(list(common_keys)) if common_keys else []

    if not keys:
        raise RuntimeError("[AGEM] hb_list has no common tensor keys to stack.")

    max_len = {}
    for k in keys:
        if hb_list[0][k].dim() == 2:
            max_len[k] = max(hb[k].size(1) for hb in hb_list)

    out = {}
    for k in keys:
        xs = []
        for hb in hb_list:
            v = hb[k]
            if v.dim() == 2 and k in max_len:
                L = v.size(1)
                tgt = max_len[k]
                if L < tgt:
                    if k == "labels":
                        pv = label_pad_id
                    elif k == "attention_mask":
                        pv = 0
                    else:
                        pv = pad_id
                    pad = torch.full((v.size(0), tgt - L), pv, device=v.device, dtype=v.dtype)
                    v = torch.cat([v, pad], dim=1)
                elif L > tgt:
                    v = v[:, :tgt]
            xs.append(v)
        out[k] = torch.cat(xs, dim=0)
    return out


def compute_ref_grads_for_gem_agem(
    engine,
    cl_model,
    device,
    params,
    mode="GEM",
    num_per_task=1,
    max_bs=1,
    max_len=256,
):
    model = cl_model.model
    if mode.upper() == "GEM":
        num_per_task = max(int(num_per_task), 8)

    old_tids = [t for t in cl_model.task_ids[:-1] if t != "all"]
    if mode.upper() == "GEM":
        pass
    else:
        K = int(getattr(engine, "gem_max_tasks", getattr(cl_model, "gem_max_tasks", 6)))
        if len(old_tids) > K:
            old_tids = old_tids[-K:]
    if not old_tids:
        return []

    was_training = model.training
    model.eval()

    per_task_vecs = []

    for tid in old_tids:
        buf = cl_model.episodic_mem_per_task.get(tid, [])
        if not buf:
            continue

        k = min(max(1, int(num_per_task)), len(buf))
        chosen = random.sample(buf, k) if len(buf) >= k else [random.choice(buf) for _ in range(k)]

        sum_vec = None
        cnt = 0

        for mem_batch in chosen:
            mem_batch = move_to_device(mem_batch, device)
            hf_batch = to_hf_batch(mem_batch)

            for kk, vv in list(hf_batch.items()):
                if isinstance(vv, torch.Tensor):
                    vv2 = vv[:max_bs]
                    if vv2.dim() == 2 and vv2.size(1) > max_len:
                        vv2 = vv2[:, :max_len]
                    hf_batch[kk] = vv2

            engine.zero_grad()
            loss = cl_model.loss_on_batch(hf_batch)
            engine.backward(loss)

            g_vec = flatten_grads(params)
            engine.zero_grad()

            sum_vec = g_vec if sum_vec is None else (sum_vec + g_vec)
            cnt += 1

        if sum_vec is not None and cnt > 0:
            per_task_vecs.append(sum_vec / cnt)

    if was_training:
        model.train()

    if not per_task_vecs:
        return []

    if mode.upper() == "AGEM":
        return [torch.stack(per_task_vecs, dim=0).mean(dim=0)]
    else:
        return per_task_vecs


def solve_gem_qp_dual(G: torch.Tensor, c: torch.Tensor,
                      iters: int = 50, lr: float = 1e-1) -> torch.Tensor:
    G = G.double()
    c = c.double()

    m = c.numel()
    v = torch.zeros(m, dtype=torch.float64)

    if lr is None:
        L = float(torch.trace(G).clamp_min(1e-12))
        lr = 1.0 / L

    for _ in range(int(iters)):
        grad = G.mv(v) + c
        v = v - lr * grad
        v.clamp_(min=0.0)

    return v.float()


def gem_project_gradient_qp(current_grad: torch.Tensor,
                            ref_grads: List[torch.Tensor],
                            eps: float = 1e-3,
                            qp_iters: int = 50,
                            qp_lr: float = 1e-1) -> torch.Tensor:
    g = current_grad.float().cpu()
    if not ref_grads:
        return g

    Gmat = torch.stack([rk.float().cpu() for rk in ref_grads], dim=0)
    m = Gmat.size(0)
    Gram = Gmat @ Gmat.t()
    Gram = Gram + eps * torch.eye(m, dtype=Gram.dtype)
    c = Gmat @ g

    if torch.all(c >= 0):
        return g

    v = solve_gem_qp_dual(Gram, c, iters=qp_iters, lr=qp_lr)
    g_proj = g + v.unsqueeze(0).mm(Gmat).squeeze(0)
    return g_proj


def build_lamol_pseudo_loader(args, cl_model: CLModel, old_task_ids: List[str]):
    return None


def save_cl_state(cl_model: CLModel, ckpt_root: str, tag: str, global_rank: int):
    if ckpt_root is None or global_rank != 0:
        return
    os.makedirs(ckpt_root, exist_ok=True)

    replay = []
    for b in cl_model.replay_buffer:
        bb = {}
        for k, v in b.items():
            if isinstance(v, torch.Tensor):
                bb[k] = v.detach().cpu()
            else:
                bb[k] = v
        replay.append(bb)

    epi = {}
    for tid, buf in cl_model.episodic_mem_per_task.items():
        out_buf = []
        for b in buf:
            bb = {}
            for k, v in b.items():
                if isinstance(v, torch.Tensor):
                    bb[k] = v.detach().cpu()
                else:
                    bb[k] = v
            out_buf.append(bb)
        epi[tid] = out_buf

    state = {
        "cl_mode": cl_model.cl_mode,
        "task_ids": cl_model.task_ids,
        "current_task_id": cl_model.current_task_id,
        "replay_buffer": replay,
        "episodic_mem_per_task": epi,
    }

    if cl_model.cl_mode == "EWC":
        state["prev_params"] = {k: v.detach().cpu() for k, v in cl_model.prev_params.items()}
        state["fisher"] = {k: v.detach().cpu() for k, v in cl_model.fisher.items()}

    if cl_model.cl_mode == "L2":
        state["prev_params_l2"] = {k: v.detach().cpu() for k, v in cl_model.prev_params_l2.items()}

    path = os.path.join(ckpt_root, f"{tag}_cl_state.pt")
    torch.save(state, path)
    print(f"[CL-STATE] Saved CL state to {path}")


def load_cl_state(cl_model: CLModel, ckpt_root: str, tag: str, global_rank: int):
    if ckpt_root is None:
        return
    path = os.path.join(ckpt_root, f"{tag}_cl_state.pt")
    if not os.path.exists(path):
        if global_rank == 0:
            print(f"[CL-STATE] No CL state file found at {path}, skip.")
        return

    state = torch.load(path, map_location="cpu")
    if global_rank == 0:
        print(f"[CL-STATE] Loaded CL state from {path}")

    cl_model.cl_mode = state.get("cl_mode", cl_model.cl_mode)
    cl_model.task_ids = state.get("task_ids", cl_model.task_ids)
    cl_model.current_task_id = state.get("current_task_id", cl_model.current_task_id)
    cl_model.replay_buffer = state.get("replay_buffer", [])

    tmp_epi = state.get("episodic_mem_per_task", {})
    cl_model.episodic_mem_per_task = defaultdict(list)
    for tid, buf in tmp_epi.items():
        cl_model.episodic_mem_per_task[tid] = buf

    cl_model.prev_params = state.get("prev_params", {})
    cl_model.fisher = state.get("fisher", {})

    if "prev_params_l2" in state:
        cl_model.prev_params_l2 = state["prev_params_l2"]


def build_ds_config(args, cl_mode: str):
    if dist.is_available() and dist.is_initialized():
        world_size = dist.get_world_size()
    else:
        world_size = max(1, torch.cuda.device_count())

    grad_acc = max(1, args.gradient_accumulation_steps)

    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        major, _ = torch.cuda.get_device_capability(0)
        use_bf16 = major >= 8
        use_fp16 = not use_bf16
    else:
        use_bf16 = False
        use_fp16 = False

    stage = 3
    zero_opt = {
        "stage": stage,
        "contiguous_gradients": False,
        "overlap_comm": False,
        "ignore_unused_parameters": True,
    }

    if cl_mode in ["GEM", "AGEM"]:
        pass
    else:
        zero_opt.update({
            "offload_param": {"device": "cpu", "pin_memory": True},
            "offload_optimizer": {"device": "cpu", "pin_memory": True},
            "stage3_max_live_parameters": 1e8,
            "stage3_max_reuse_distance": 1e8,
            "stage3_prefetch_bucket_size": 5e7,
            "stage3_param_persistence_threshold": 1e5,
        })

    ds_config = {
        "train_batch_size": args.train_batch_size * world_size * grad_acc,
        "train_micro_batch_size_per_gpu": args.train_batch_size,
        "gradient_accumulation_steps": grad_acc,
        "zero_force_ds_cpu_optimizer": False,
        "zero_optimization": zero_opt,
        "bf16": {"enabled": use_bf16},
        "fp16": {"enabled": use_fp16},
        "steps_per_print": 200,
        "gradient_clipping": 1.0,
    }
    return ds_config


def build_model_and_tokenizer(args):
    ckpt = args.model_checkpoint
    lower_ckpt = ckpt.lower()
    is_qwen = "qwen" in lower_ckpt

    common_kwargs = {}
    if is_qwen:
        common_kwargs["trust_remote_code"] = True

    config = AutoConfig.from_pretrained(ckpt, **common_kwargs)

    tokenizer = AutoTokenizer.from_pretrained(
        ckpt,
        use_fast=(not is_qwen),
        **common_kwargs,
    )

    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        major, _ = torch.cuda.get_device_capability(0)
        use_bf16 = major >= 8
        torch_dtype = torch.bfloat16 if use_bf16 else torch.float16
    else:
        torch_dtype = torch.float32

    if args.model_type == "seq2seq":
        base_model = AutoModelForSeq2SeqLM.from_pretrained(
            args.model_checkpoint,
            config=config,
            torch_dtype=torch_dtype,
            **common_kwargs,
        )
    elif args.model_type == "causal":
        base_model = AutoModelForCausalLM.from_pretrained(
            args.model_checkpoint,
            config=config,
            torch_dtype=torch_dtype,
            **common_kwargs,
        )
    elif args.model_type == "cls":
        base_model = AutoModelForSequenceClassification.from_pretrained(
            args.model_checkpoint,
            config=config,
            torch_dtype=torch_dtype,
            **common_kwargs,
        )
    else:
        raise ValueError(f"Unknown model_type: {args.model_type}")

    if args.CL.upper() == "OLORA":
        if not HAS_PEFT:
            raise RuntimeError("CL=OLORA 但未安装 peft，请先安装 peft 再运行。")

        if args.model_type == "causal":
            task_type = TaskType.CAUSAL_LM
        elif args.model_type == "seq2seq":
            task_type = TaskType.SEQ_2_SEQ_LM
        else:
            raise ValueError("OLORA 目前只支持 causal/seq2seq，不支持 cls。")

        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj"]

        lcfg = LoraConfig(
            task_type=task_type,
            r=int(getattr(args, "lora_r", 8)),
            lora_alpha=int(getattr(args, "lora_alpha", 16)),
            lora_dropout=float(getattr(args, "lora_dropout", 0.1)),
            bias="none",
            target_modules=target_modules,
        )
        base_model = get_peft_model(base_model, lcfg)
        if torch.distributed.is_initialized():
            if torch.distributed.get_rank() == 0:
                base_model.print_trainable_parameters()
        else:
            base_model.print_trainable_parameters()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if getattr(base_model.config, "pad_token_id", None) is None:
        base_model.config.pad_token_id = int(tokenizer.pad_token_id)

    return base_model, tokenizer


def compute_replay_loss(engine, cl_model, device, k: int):
    k = max(1, int(k))
    losses = []
    for _ in range(k):
        replay_batch = cl_model.sample_replay_batch()
        if replay_batch is None:
            break
        replay_batch = {kk: vv.to(device) for kk, vv in replay_batch.items()}
        replay_batch = to_hf_batch(replay_batch)
        losses.append(cl_model.loss_on_batch(replay_batch))
    if not losses:
        return None
    return sum(losses) / len(losses)


def gem_project2cone2(g: torch.Tensor, memories: List[torch.Tensor], margin: float = 0.0, eps: float = 1e-12):
    g = g.float().cpu()
    for mem in memories:
        mem = mem.float().cpu()
        dot = torch.dot(g, mem)
        if dot < margin:
            denom = torch.dot(mem, mem).clamp_min(eps)
            g = g + (margin - dot) / denom * mem
    return g


def train_one_epoch(engine,
                    cl_model: CLModel,
                    train_dl: DataLoader,
                    task_id: str,
                    args,
                    global_step: int) -> int:
    device = engine.device

    def unique_params(params):
        seen = set()
        out = []
        for p in params:
            if id(p) not in seen:
                out.append(p)
                seen.add(id(p))
        return out

    if cl_model.cl_mode == "GEM":
        gem_params = unique_params([p for p in cl_model.model.parameters() if p.requires_grad])
    elif cl_model.cl_mode == "AGEM":
        gem_params = unique_params(get_gem_agem_param_list(cl_model.model))
    else:
        gem_params = unique_params([p for p in cl_model.model.parameters() if p.requires_grad])

    if not hasattr(cl_model, "_gem_params_cache"):
        cl_model._gem_params_cache = gem_params
    else:
        gem_params = cl_model._gem_params_cache

    cl_model.start_new_task(task_id)
    engine.train()
    engine.zero_grad()
    micro_step = 0

    for step, batch in enumerate(train_dl):
        batch = move_to_device(batch, device)
        batch_task_id = batch.get("task_id", task_id)
        if isinstance(batch_task_id, torch.Tensor):
            batch_task_id = str(batch_task_id[0].item())
        elif isinstance(batch_task_id, list):
            batch_task_id = str(batch_task_id[0])

        hf_batch = to_hf_batch(batch)

        if cl_model.cl_mode == "AGEM":
            do_project = (len(cl_model.task_ids) > 1) and ((global_step + 1) % args.agem_project_interval == 0)
        elif cl_model.cl_mode == "GEM":
            do_project = (len(cl_model.task_ids) > 1)
        else:
            do_project = False

        if cl_model.cl_mode in ["GEM", "AGEM"]:
            loss_curr = cl_model.loss_on_batch(hf_batch)
            engine.backward(loss_curr)
            loss = loss_curr

            micro_step += 1

            if micro_step % args.gradient_accumulation_steps == 0:
                if do_project:
                    saved_cur = flatten_grads(gem_params)

                    if cl_model.cl_mode == "AGEM":
                        g_ref = compute_agem_ref_grad_from_all(
                            engine, cl_model, device,
                            params=gem_params,
                            K=getattr(args, "agem_k", 8),
                            max_bs=1,
                            max_len=256,
                        )
                        ref_grad_list = [g_ref] if g_ref is not None else []
                    else:
                        ref_grad_list = compute_ref_grads_for_gem_agem(
                            engine, cl_model, device,
                            params=gem_params,
                            mode="GEM",
                            num_per_task=args.gem_episodic_num_per_task,
                            max_bs=4,
                            max_len=512,
                        )

                    assign_grads_from_vector(gem_params, saved_cur)

                    if ref_grad_list:
                        if cl_model.cl_mode == "AGEM":
                            proj_grad_vec = agem_project_gradient(saved_cur, ref_grad_list[0])
                        else:
                            proj_grad_vec = gem_project_gradient_qp(
                                saved_cur,
                                ref_grad_list,
                                eps=1e-3,
                                qp_iters=getattr(args, "gem_qp_iters", 50),
                                qp_lr=None,
                            )
                        assign_grads_from_vector(gem_params, proj_grad_vec)

                engine.step()
                engine.zero_grad()
                global_step += 1
                if global_step % 200 == 0:
                    get_accelerator().empty_cache()

                if global_step % args.logging_steps == 0 and engine.global_rank == 0:
                    print(f"[Task {task_id}] step={global_step}, loss={loss.item():.4f}")

            continue

        engine.zero_grad()
        base_loss = cl_model.loss_on_batch(hf_batch)
        loss = base_loss

        if cl_model.cl_mode in ["REPLAY", "LAMOL"] and cl_model.replay_buffer:
            if random.random() < args.lamol_prob:
                replay_loss = compute_replay_loss(engine, cl_model, device, k=args.replay_k)
                if replay_loss is not None:
                    loss = loss + cl_model.replay_lambda * replay_loss

        ewc_pen = None
        l2_pen = None

        if cl_model.cl_mode == "EWC" and len(cl_model.task_ids) > 1:
            ewc_pen = cl_model.ewc_penalty()
            loss = loss + ewc_pen

            if engine.global_rank == 0 and global_step % 200 == 0:
                base_v = float(base_loss.detach().cpu())
                ewc_v = float(ewc_pen.detach().cpu())
                ratio = ewc_v / (base_v + 1e-12)
                portion = ewc_v / (base_v + ewc_v + 1e-12)
                print(
                    f"[EWC debug] base={base_v:.6e}  "
                    f"ewc={ewc_v:.6e}  "
                    f"ratio={ratio:.6e}  "
                    f"portion={portion:.6e}",
                    flush=True,
                )

        if cl_model.cl_mode == "L2" and cl_model.l2_lambda > 0.0 and cl_model.prev_params_l2:
            l2_pen = cl_model.l2_penalty()
            loss = loss + l2_pen

        engine.backward(loss)

        if cl_model.cl_mode == "L2":
            if engine.global_rank == 0 and (global_step < 20 or global_step % args.logging_steps == 0):
                base_v = float(base_loss.detach().cpu())
                l2_v = float(l2_pen.detach().cpu()) if l2_pen is not None else 0.0
                ratio = l2_v / (base_v + 1e-12) if base_v != 0 else 0.0
                portion = l2_v / (base_v + l2_v + 1e-12) if (base_v + l2_v) != 0 else 0.0

                print(
                    f"[L2 debug] step={global_step} base={base_v:.6e}  "
                    f"l2pen={l2_v:.12e}  ratio={ratio:.6e}  portion={portion:.6e}",
                    flush=True,
                )

        if (step + 1) % args.gradient_accumulation_steps == 0:
            engine.step()
            engine.zero_grad()
            global_step += 1
            if global_step % 200 == 0:
                get_accelerator().empty_cache()

        if cl_model.cl_mode in ["REPLAY", "LAMOL"] and (global_step % 20 == 0):
            cl_model.add_to_replay(cl_model._truncate_batch_cpu(batch, max_bs=1, max_len=256))

        if global_step % args.logging_steps == 0 and engine.global_rank == 0:
            print(f"[Task {task_id}] step={global_step}, loss={loss.item():.4f}")

    return global_step


def eval_on_dataloader(engine, cl_model: CLModel, dataloader: DataLoader, task_id: str, args):
    device = engine.device
    cl_model.model.eval()

    total_loss = 0.0
    n_loss = 0

    total_correct = 0
    total_count = 0

    with torch.no_grad():
        for batch in dataloader:
            batch = move_to_device(batch, device)
            hf_batch = to_hf_batch(batch)

            if "labels" not in hf_batch:
                continue

            outputs = cl_model.model(**hf_batch)

            if hasattr(outputs, "loss") and outputs.loss is not None:
                loss = outputs.loss
                batch_size = hf_batch[next(iter(hf_batch))].size(0)
                total_loss += loss.item() * batch_size
                n_loss += batch_size

            if args.model_type == "cls" and hasattr(outputs, "logits"):
                logits = outputs.logits
                preds = logits.argmax(dim=-1)

                labels = hf_batch["labels"]
                if labels.dim() > preds.dim():
                    labels = labels.view_as(preds)

                correct = (preds == labels).sum().item()
                count = labels.numel()
                total_correct += correct
                total_count += count

    avg_loss = total_loss / n_loss if n_loss > 0 else float("nan")
    acc = total_correct / total_count if total_count > 0 else float("nan")

    if engine.global_rank == 0:
        if args.model_type == "cls":
            print(f"[Eval Task {task_id}] loss={avg_loss:.4f}, acc={acc:.4f}")
        else:
            print(f"[Eval Task {task_id}] loss={avg_loss:.4f}")

    perf = -avg_loss if not math.isnan(avg_loss) else float("nan")
    return perf


def _set_epoch_if_needed(dl, epoch: int):
    s = getattr(dl, "sampler", None)
    if s is not None and hasattr(s, "set_epoch"):
        s.set_epoch(epoch)
        return True

    bs = getattr(dl, "batch_sampler", None)
    if bs is not None and hasattr(bs, "set_epoch"):
        bs.set_epoch(epoch)
        return True

    inner = getattr(bs, "sampler", None) if bs is not None else None
    if inner is not None and hasattr(inner, "set_epoch"):
        inner.set_epoch(epoch)
        return True

    return False


def save_hf_assets_only(engine, cl_model, tokenizer, output_dir):
    if output_dir is None or engine.global_rank != 0:
        return
    hf_dir = os.path.join(output_dir, "HF_CKPT")
    os.makedirs(hf_dir, exist_ok=True)
    cl_model.model.config.save_pretrained(hf_dir)
    tokenizer.save_pretrained(hf_dir)
    print("[HF assets] saved config/tokenizer to", hf_dir)


def build_task_memory_after_task(train_dl, cl_model, tid: str, args):
    n = int(getattr(args, "episodic_mem_size", 50))
    if n <= 0:
        return

    cl_model.episodic_mem_per_task[tid] = []

    for idx_b, b in enumerate(train_dl):
        tiny = cl_model._truncate_batch_cpu(b, max_bs=16, max_len=512)
        cl_model.episodic_mem_per_task[tid].append(tiny)

        if cl_model.cl_mode == "AGEM":
            cl_model.episodic_mem_per_task["all"].append(tiny)

        if idx_b + 1 >= n:
            break

    if cl_model.cl_mode == "AGEM":
        cap = getattr(args, "agem_all_cap", None)
        cap = n if (cap is None) else int(cap)
        allbuf = cl_model.episodic_mem_per_task.get("all", [])
        if len(allbuf) > cap:
            cl_model.episodic_mem_per_task["all"] = allbuf[-cap:]


def train_sequential_tasks(args):
    set_seed(args.seed)
    base_model, tokenizer = build_model_and_tokenizer(args)
    cl_model = CLModel(
        base_model=base_model,
        cl_mode=args.CL,
        l2_lambda=args.l2_lambda,
        ewc_lambda=args.ewc_lambda,
        replay_lambda=args.replay_lambda,
        episodic_mem_size=args.episodic_mem_size,
        ortho_lambda=getattr(args, "ortho_lambda", 0.0),
    )

    if args.CL in ["GEM", "AGEM", "REPLAY", "LAMOL"]:
        if hasattr(cl_model.model, "gradient_checkpointing_disable"):
            cl_model.model.gradient_checkpointing_disable()
    else:
        if hasattr(cl_model.model, "gradient_checkpointing_enable"):
            cl_model.model.gradient_checkpointing_enable()

    def unique_params(params):
        seen = set()
        uniq = []
        for p in params:
            if id(p) not in seen:
                uniq.append(p)
                seen.add(id(p))
        return uniq

    trainable_params = [p for p in cl_model.parameters() if p.requires_grad]
    trainable_params = unique_params(trainable_params)

    torch_optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
    )

    ds_config = build_ds_config(args, cl_model.cl_mode)
    engine, optimizer, _, _ = cl_deepspeed.initialize(
        model=cl_model,
        model_parameters=trainable_params,
        optimizer=torch_optimizer,
        config=ds_config,
    )

    args.model_checkpoint = args.model_checkpoint
    orig_task_seq = args.task_sequence
    args.task_sequence = args.task_ids

    train_loaders_all, valid_loaders_all, test_loaders_all, _ = \
        get_unified_dataloaders(args, tokenizer)
    args.task_sequence = orig_task_seq

    ds_ckpt_root = None
    if args.output_dir is not None:
        ds_ckpt_root = os.path.join(args.output_dir, "ds_ckpts")
        if engine.global_rank == 0:
            os.makedirs(ds_ckpt_root, exist_ok=True)

    start_task_idx = getattr(args, "resume_from_task_idx", 0)
    if start_task_idx < 0 or start_task_idx > len(args.task_ids):
        start_task_idx = 0

    load_path = None
    client_state = {}

    if start_task_idx > 0 and ds_ckpt_root is not None:
        last_idx = start_task_idx - 1
        last_tid = args.task_ids[last_idx]
        tag_last = f"task{last_idx}_{last_tid}"

        if engine.global_rank == 0:
            print(f"[Resume] Try to load LAST checkpoint {tag_last} from {ds_ckpt_root}")

        load_path, client_state = engine.load_checkpoint(ds_ckpt_root, tag=tag_last)

        if load_path is None:
            if engine.global_rank == 0:
                print(f"[Resume] WARNING: no checkpoint found for task index {last_idx}, will start from scratch weights.")
        else:
            if engine.global_rank == 0:
                print(f"[Resume] Loaded checkpoint from {load_path} (tag={tag_last})")

            load_cl_state(cl_model, ds_ckpt_root, tag_last, engine.global_rank)

            if cl_model.cl_mode == "L2":
                if engine.global_rank == 0:
                    print("[L2] Force re-snapshot current weights as L2 reference after resume.")
                cl_model.save_l2_reference()
                if engine.global_rank == 0:
                    print(f"[L2] After snapshot: len(prev_params_l2)={len(cl_model.prev_params_l2)}")

    global_step = 0
    if load_path is not None and isinstance(client_state, dict):
        global_step = int(client_state.get("global_step", 0))

    for tid_idx, tid in enumerate(args.task_ids):
        if tid_idx < start_task_idx:
            if engine.global_rank == 0:
                print(f"[Skip] Task {tid} (idx={tid_idx}) because resume_from_task_idx={start_task_idx}")
            continue

        if engine.global_rank == 0:
            print(f"\n========== Start Task {tid} ==========\n")

        if cl_model.cl_mode == "L2" and engine.global_rank == 0:
            print(
                f"[L2-check-before-task] tid={tid}, tid_idx={tid_idx}, "
                f"len(prev_params_l2)={len(getattr(cl_model, 'prev_params_l2', {}))}, "
                f"l2_lambda={cl_model.l2_lambda}"
            )

        train_dl = train_loaders_all[tid]
        valid_dl = valid_loaders_all.get(tid, None)

        for epoch in range(args.num_train_epochs):
            _set_epoch_if_needed(train_dl, epoch)

            if engine.global_rank == 0:
                print(f"[Task {tid}] Epoch {epoch + 1}/{args.num_train_epochs}")

            global_step = train_one_epoch(
                engine, cl_model, train_dl, tid, args, global_step
            )

            if valid_dl is not None:
                _ = eval_on_dataloader(engine, cl_model, valid_dl, tid, args)

        if cl_model.cl_mode in ["GEM", "AGEM"]:
            if engine.global_rank == 0:
                print(f"[MEM] build episodic memory for task={tid}, n={args.episodic_mem_size}")
            build_task_memory_after_task(train_dl, cl_model, tid, args)

        if cl_model.cl_mode == "L2":
            cl_model.save_l2_reference()
        if cl_model.cl_mode == "EWC":
            if engine.global_rank == 0:
                print(f"[EWC] start fisher computation, max_batches={args.ewc_max_batches}")
            torch.cuda.empty_cache()
            compute_fisher_information(engine, cl_model, train_dl, max_batches=args.ewc_max_batches)
            torch.cuda.empty_cache()

        if cl_model.cl_mode == "LAMOL":
            pseudo_dl = build_lamol_pseudo_loader(args, cl_model, cl_model.task_ids[:-1])
            if pseudo_dl is not None:
                for batch in pseudo_dl:
                    cl_model.add_to_replay(batch)

        if ds_ckpt_root is not None:
            tag_final = f"task{tid_idx}_{tid}"
            if engine.global_rank == 0:
                print(f"[DS-CKPT] Saving final checkpoint for {tag_final} to {ds_ckpt_root}")
            engine.save_checkpoint(ds_ckpt_root, tag=tag_final, client_state={"global_step": global_step})
            save_cl_state(cl_model, ds_ckpt_root, tag_final, engine.global_rank)

    if engine.global_rank == 0:
        print("\n========== All tasks finished (training stage) ==========\n")

    save_hf_checkpoint(engine, cl_model, tokenizer, args.output_dir)


def build_task_to_global_indices(train_datasets: Dict[str, Dataset]) -> Dict[str, List[int]]:
    task_to_indices = {}
    offset = 0
    for tid, ds in train_datasets.items():
        n = len(ds)
        task_to_indices[tid] = list(range(offset, offset + n))
        offset += n
    return task_to_indices


def estimate_sequential_total_steps(train_loaders_all: Dict[str, DataLoader], args) -> int:
    total = 0
    for tid, loader in train_loaders_all.items():
        batches = len(loader)
        steps_per_epoch = math.ceil(batches / max(1, args.gradient_accumulation_steps))
        total += int(args.num_train_epochs) * steps_per_epoch
    return total


class MultiTaskCollator:
    def __init__(self, collate_map):
        self.collate_map = collate_map

        def norm(x: str) -> str:
            x = str(x).strip()
            x = x.replace("-", "_")
            x = x.replace(" ", "")
            return x.lower()

        self._norm = {norm(k): k for k in collate_map.keys()}
        self._norm_fn = norm

    def __call__(self, features):
        if not isinstance(features[0], dict):
            raise RuntimeError("[MULTI] features[0] is not dict, cannot route collate_fn.")

        tid = features[0].get("task_id", None)

        if isinstance(tid, list):
            tid = tid[0]
        if torch.is_tensor(tid):
            try:
                tid = tid.item()
            except Exception:
                pass
        tid = str(tid) if tid is not None else None

        if tid is None:
            raise RuntimeError(
                "[MULTI] cannot find task_id in features[0]. "
                "Make sure each dataset __getitem__ returns {'task_id': tid, ...}"
            )

        if tid in self.collate_map:
            return self.collate_map[tid](features)

        nt = self._norm_fn(tid)
        canon = self._norm.get(nt, None)
        if canon is None:
            raise RuntimeError(
                f"[MULTI] no collate_fn for task_id={tid}. "
                f"available={list(self.collate_map.keys())[:10]}..."
            )

        return self.collate_map[canon](features)


def train_multi_task(args):
    set_seed(args.seed)

    base_model, tokenizer = build_model_and_tokenizer(args)
    cl_model = CLModel(
        base_model=base_model,
        cl_mode="MULTI",
        l2_lambda=0.0,
        ewc_lambda=0.0,
        replay_lambda=0.0,
        episodic_mem_size=args.episodic_mem_size,
    )

    ds_config = build_ds_config(args, "MULTI")

    trainable_params = [p for p in cl_model.parameters() if p.requires_grad]
    torch_optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
    )

    engine, optimizer, _, _ = cl_deepspeed.initialize(
        model=cl_model,
        model_parameters=trainable_params,
        optimizer=torch_optimizer,
        config=ds_config,
    )

    orig_task_seq = args.task_sequence
    args.task_sequence = args.task_ids
    train_loaders_all, valid_loaders_all, test_loaders_all, (train_datasets, val_datasets, test_datasets) = \
        get_unified_dataloaders(args, tokenizer)
    args.task_sequence = orig_task_seq

    ordered_train_datasets = {tid: train_datasets[tid] for tid in args.task_ids}
    multi_train_dataset = ConcatDataset([ordered_train_datasets[tid] for tid in args.task_ids])
    task_to_indices = build_task_to_global_indices(ordered_train_datasets)
    target_steps = estimate_sequential_total_steps(train_loaders_all, args)
    total_batches = target_steps * max(1, args.gradient_accumulation_steps)

    batch_sampler = MultiTaskBatchSampler(
        task_to_indices=task_to_indices,
        batch_size=args.train_batch_size,
        drop_last=True,
        sampling=getattr(args, "multi_sampling", "temperature"),
        temperature=float(getattr(args, "multi_temperature", 0.7)),
        seed=args.seed,
        total_batches=total_batches,
    )

    if dist.is_available() and dist.is_initialized():
        if dist.get_rank() == 0:
            print("[MULTI] world_size =", dist.get_world_size())

    local_total = sum(len(v) for v in batch_sampler.task_to_indices.values())
    if engine.global_rank == 0:
        print("[MULTI] rank0 local_total_indices =", local_total)
    else:
        print(f"[MULTI] rank{engine.global_rank} local_total_indices =", local_total)

    train_collate = make_loader(args.model_type)

    collate_map = {tid: train_loaders_all[tid].collate_fn for tid in args.task_ids}
    multi_collate = MultiTaskCollator(collate_map)

    multi_train_loader = DataLoader(
        multi_train_dataset,
        batch_sampler=batch_sampler,
        collate_fn=multi_collate,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    engine.train()
    engine.zero_grad()

    micro_step = 0
    opt_step = 0
    epoch = 0
    batch_sampler.set_epoch(epoch)
    iterator = iter(multi_train_loader)

    while opt_step < target_steps:
        try:
            batch = next(iterator)
        except StopIteration:
            epoch += 1
            batch_sampler.set_epoch(epoch)
            iterator = iter(multi_train_loader)
            batch = next(iterator)

        device = engine.device
        batch = move_to_device(batch, device)
        hf_batch = to_hf_batch(batch)

        loss = cl_model.loss_on_batch(hf_batch)
        engine.backward(loss)

        micro_step += 1

        if micro_step % args.gradient_accumulation_steps == 0:
            engine.step()
            engine.zero_grad()
            opt_step += 1

            if engine.global_rank == 0 and (opt_step % args.logging_steps == 0):
                print(f"[MULTI] opt_step={opt_step} loss={float(loss.detach().cpu()):.4f}", flush=True)

        if micro_step % 200 == 0:
            get_accelerator().empty_cache()

    if engine.global_rank == 0:
        print("\n========== MULTI training finished (step-aligned) ==========\n")

    save_hf_checkpoint(engine, cl_model, tokenizer, args.output_dir)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_checkpoint", type=str, required=True)
    parser.add_argument("--model_type", type=str, default="causal",
                        choices=["seq2seq", "causal", "cls"])
    parser.add_argument("--data_root", type=str, default="data/", help="Root directory containing dataset files")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--valid_batch_size", type=int, default=1)
    parser.add_argument("--test_batch_size", type=int, default=1)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging_steps", type=int, default=200)
    parser.add_argument("--CL", type=str, default="VANILLA",
                    choices=["VANILLA", "MULTI", "ADAPTER", "L2", "EWC",
                             "REPLAY", "LAMOL", "GEM", "AGEM", "OLORA"])
    parser.add_argument("--task_sequence", type=str, default="")
    parser.add_argument("--l2_lambda", type=float, default=0.0)
    parser.add_argument("--ewc_lambda", type=float, default=0.0)
    parser.add_argument("--ewc_max_batches", type=int, default=10)
    parser.add_argument("--replay_lambda", type=float, default=1.0)
    parser.add_argument("--episodic_mem_size", type=int, default=50)
    parser.add_argument("--gem_episodic_num_per_task", type=int, default=1)
    parser.add_argument("--learning_rate", "--lr", type=float, default=1e-5)
    parser.add_argument("--gem_qp_iters", type=int, default=50)
    parser.add_argument("--gem_qp_lr", type=float, default=1e-1)
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Where to save FINAL metrics/checkpoint (类似之前 runs_NLG/... 那个目录)",
    )
    parser.add_argument(
        "--resume_from_task_idx",
        type=int,
        default=0,
        help="0-based index of task to start training from; 0 表示从第一个任务重新训练",
    )
    parser.add_argument("--lamol_prob", type=float, default=0.1)
    parser.add_argument("--replay_k", type=int, default=1,
                        help="How many replay batches to sample per step; losses are averaged.")
    parser.add_argument("--gem_project_interval", type=int, default=5)
    parser.add_argument("--agem_project_interval", type=int, default=10)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument("--ortho_lambda", type=float, default=0.5,
                        help="OLoRA 的正交约束系数（对 LoRA A 做 AA^T≈I）")
    parser.add_argument("--multi_sampling", type=str, default="temperature",
                    choices=["uniform", "proportional", "temperature"])
    parser.add_argument("--multi_temperature", type=float, default=0.7)
    parser.add_argument("--gem_max_tasks", type=int, default=6)
    parser.add_argument("--gem_margin", type=float, default=0.0)
    parser.add_argument("--agem_k", type=int, default=8)
    parser.add_argument("--agem_all_cap", type=int, default=None,
                    help="AGEM all-pool cap; default=episodic_mem_size")
    parser = cl_deepspeed.add_config_arguments(parser)
    args = parser.parse_args()
    args.task_ids = [t.strip() for t in args.task_sequence.split() if t.strip()]
    return args


def main():
    args = parse_args()

    if args.CL == "MULTI":
        train_multi_task(args)
    else:
        train_sequential_tasks(args)


if __name__ == "__main__":
    main()

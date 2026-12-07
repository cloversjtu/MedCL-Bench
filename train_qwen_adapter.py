import os
import math
import json
import random
import argparse
from collections import defaultdict
from typing import Dict, List, Any, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
from deepspeed.accelerator import get_accelerator
from deepspeed import zero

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

from model.adapter_qwen import QwenAdapterWrapper


def maybe_set_active_task(cl_model, task_id: str):
    if getattr(cl_model, "cl_mode", "").upper() == "ADAPTER":
        m = getattr(cl_model, "model", None)
        if m is not None and hasattr(m, "set_active_task"):
            m.set_active_task(task_id)

def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_hf_checkpoint(engine, cl_model, tokenizer, output_dir: str):
    if output_dir is None:
        if engine.global_rank == 0:
            print("[save_hf_checkpoint] output_dir is None, 不保存模型。")
        return

    hf_ckpt_dir = os.path.join(output_dir, "HF_CKPT")
    os.makedirs(hf_ckpt_dir, exist_ok=True)

    if engine.global_rank == 0:
        print(f"[save_hf_checkpoint] will save to: {hf_ckpt_dir}")

    if hasattr(engine, "module"):
        wrapped = engine.module
    else:
        wrapped = engine

    if isinstance(wrapped, CLModel):
        model = wrapped.model
    else:
        model = wrapped

    params = list(model.parameters())

    with zero.GatheredParameters(params, modifier_rank=0):
        if engine.global_rank == 0:
            state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            out_path = os.path.join(hf_ckpt_dir, "pytorch_model.bin")
            torch.save(state_dict, out_path)
            print(f"[save_hf_checkpoint] Rank0 wrote: {out_path}")
            try:
                import os as _os
                print(f"[save_hf_checkpoint] file size = {_os.path.getsize(out_path)} bytes")
            except Exception as _e:
                print(f"[save_hf_checkpoint] os.path.getsize failed: {_e}")

    if engine.global_rank == 0:
        hf_m = _get_hf_model_for_config(model)
        if hf_m is None:
            print("[save_hf_checkpoint] WARNING: cannot find a HF model with `.config` inside wrapper. "
                "Will skip saving config.json.")
        else:
            hf_m.config.save_pretrained(hf_ckpt_dir)

            if hasattr(hf_m, "generation_config") and hf_m.generation_config is not None:
                hf_m.generation_config.save_pretrained(hf_ckpt_dir)

        tokenizer.save_pretrained(hf_ckpt_dir)
        print(f"[save_hf_checkpoint] HF_CKPT dir contents = {os.listdir(hf_ckpt_dir)}")


def _get_hf_model_for_config(m):
    if hasattr(m, "config"):
        return m

    if hasattr(m, "base_model") and hasattr(m.base_model, "config"):
        return m.base_model

    if hasattr(m, "model") and hasattr(m.model, "config"):
        return m.model

    if hasattr(m, "model") and hasattr(m.model, "base_model") and hasattr(m.model.base_model, "config"):
        return m.model.base_model

    return None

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
            flats.append(p.grad.detach().cpu().float().view(-1))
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


def compute_cl_metrics_from_perf(perf_matrix: List[List[float]],
                                 task_ids: List[str]):
    T = min(len(task_ids), len(perf_matrix))
    if T == 0:
        return {
            "final_avg_perf": float("nan"),
            "final_avg_loss": float("nan"),
            "BWT_perf": float("nan"),
            "BWT_loss": float("nan"),
            "FWT_perf": float("nan"),
        }

    R = []
    for i in range(T):
        row = perf_matrix[i]
        if len(row) < T:
            row = row + [float("nan")] * (T - len(row))
        R.append(row[:T])

    R_T = R[T - 1]
    valid_final = [x for x in R_T if not math.isnan(x)]
    if valid_final:
        final_avg_perf = sum(valid_final) / len(valid_final)
        final_avg_loss = -final_avg_perf
    else:
        final_avg_perf = float("nan")
        final_avg_loss = float("nan")

    diag = []
    for j in range(T):
        diag.append(R[j][j])

    bwt_terms = []
    for j in range(T):
        r_Tj = R_T[j]
        r_jj = diag[j]
        if math.isnan(r_Tj) or math.isnan(r_jj):
            continue
        bwt_terms.append(r_Tj - r_jj)
    BWT_perf = sum(bwt_terms) / len(bwt_terms) if bwt_terms else float("nan")
    BWT_loss = -BWT_perf if not math.isnan(BWT_perf) else float("nan")

    fwt_terms = []
    for j in range(T):
        for i in range(j):
            v = R[i][j]
            if math.isnan(v):
                continue
            fwt_terms.append(v)
    FWT_perf = sum(fwt_terms) / len(fwt_terms) if fwt_terms else float("nan")

    return {
        "final_avg_perf": final_avg_perf,
        "final_avg_loss": final_avg_loss,
        "BWT_perf": BWT_perf,
        "BWT_loss": BWT_loss,
        "FWT_perf": FWT_perf,
    }

def is_ewc_param(name: str, p: torch.nn.Parameter) -> bool:
    if not p.requires_grad:
        return False
    if p.ndim == 0 or p.numel() == 0:
        return False
    return True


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
            for _, p in self.model.named_parameters():
                p.requires_grad = True

            frozen = 0

            def _should_keep_trainable(name: str) -> bool:
                key = name.lower()
                return (
                    "adapter" in key
                    or "adapters" in key
                    or "layer_adapters" in key
                    or "task_adapters" in key
                    or "router" in key
                    or "lora_" in key
                )

            if hasattr(self.model, "base_model"):
                for n, p in self.model.base_model.named_parameters():
                    if _should_keep_trainable(n):
                        p.requires_grad = True
                    else:
                        p.requires_grad = False
                        frozen += p.numel()

            elif hasattr(self.model, "model") and hasattr(self.model.model, "base_model"):
                for n, p in self.model.model.base_model.named_parameters():
                    if _should_keep_trainable(n):
                        p.requires_grad = True
                    else:
                        p.requires_grad = False
                        frozen += p.numel()

            total = sum(p.numel() for p in self.model.parameters())
            trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            print(f"[ADAPTER] trainable params = {trainable} / {total}  (frozen_elems={frozen})")

            if trainable == 0:
                raise RuntimeError("ADAPTER mode got 0 trainable params after freezing base_model.")

        if self.cl_mode == "OLORA":
            for _, m in self.model.named_modules():
                if not hasattr(m, "lora_A"):
                    continue

                A_mod = None

                if isinstance(m.lora_A, dict):
                    A_mod = m.lora_A.get("default", None)

                elif isinstance(m.lora_A, nn.ModuleDict):
                    A_mod = m.lora_A["default"] if "default" in m.lora_A else None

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

    def loss_on_batch(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        outputs = self.model(**batch)
        loss = outputs.loss

        if self.cl_mode == "OLORA" and self.ortho_lambda > 0.0 and self.lora_A_mats:
            ortho_terms = []
            for a in self.lora_A_mats:
                if a is None or (not hasattr(a, "weight")):
                    continue

                W = a.weight

                if (not torch.is_tensor(W)) or (W.numel() == 0) or (W.ndim < 2):
                    continue

                if W.ndim > 2:
                    W2 = W.view(W.shape[0], -1)
                else:
                    W2 = W

                r = W2.size(0)
                if r == 0:
                    continue

                AA_t = W2 @ W2.transpose(0, 1)
                I = torch.eye(r, device=W2.device, dtype=W2.dtype)

                ortho_terms.append(F.mse_loss(AA_t, I))

            if ortho_terms:
                ortho = torch.stack(ortho_terms).mean()
                loss = loss + self.ortho_lambda * ortho

        return loss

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
                cpu_batch[k] = v.detach().cpu()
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
        if (loss is None) or (not torch.is_tensor(loss)) or (not loss.requires_grad):
            if engine.global_rank == 0:
                print("[BAD LOSS] requires_grad =", getattr(loss, "requires_grad", None),
                    "grad_fn =", getattr(loss, "grad_fn", None),
                    "grad_enabled =", torch.is_grad_enabled())
                if "labels" in batch:
                    lab = batch["labels"]
                    print("[BAD LOSS] labels all -100 =", bool((lab == -100).all().item()),
                        "any not -100 =", bool((lab != -100).any().item()))
                trainable = [(n,p) for n,p in cl_model.named_parameters() if p.requires_grad]
                print("[BAD LOSS] num_trainable =", len(trainable),
                    "trainable_elems =", sum(p.numel() for _,p in trainable))
                print("[BAD LOSS] sample trainable names:", [n for n,_ in trainable[:30]])
            raise RuntimeError("loss does not require grad (see BAD LOSS debug above)")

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

def compute_ref_grads_for_gem_agem(engine,
                                   cl_model: CLModel,
                                   device: torch.device,
                                   mode: str = "GEM",
                                   num_per_task: int = 1) -> List[torch.Tensor]:
    model = cl_model.model
    params = [p for p in model.parameters() if p.requires_grad]
    old_tids = cl_model.task_ids[:-1]

    episodic_batches: List[Dict[str, torch.Tensor]] = []
    num_per_task = max(1, int(num_per_task))

    for tid in old_tids:
        buf = cl_model.episodic_mem_per_task.get(tid, [])
        if not buf:
            continue
        k = min(num_per_task, len(buf))
        for _ in range(k):
            episodic_batches.append(random.choice(buf))

    if not episodic_batches:
        return []

    max_ref_batches = 8
    if len(episodic_batches) > max_ref_batches:
        episodic_batches = random.sample(episodic_batches, max_ref_batches)

    all_grad_vecs: List[torch.Tensor] = []
    ref_sum: Optional[torch.Tensor] = None
    ref_count = 0

    for mem_batch in episodic_batches:
        mem_batch = move_to_device(mem_batch, device)
        hf_batch = to_hf_batch(mem_batch)

        for k, v in hf_batch.items():
            if isinstance(v, torch.Tensor):
                v2 = v[:1]
                if v2.dim() == 2 and v2.size(1) > 256:
                    v2 = v2[:, :256]
                hf_batch[k] = v2

        outputs = model(**hf_batch)
        loss = outputs.loss

        grads = torch.autograd.grad(
            loss,
            params,
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
        )

        flat_pieces = []
        for p, g in zip(params, grads):
            if g is None:
                flat_pieces.append(
                    torch.zeros(p.numel(), dtype=torch.float32, device="cpu")
                )
            else:
                flat_pieces.append(g.detach().cpu().float().view(-1))
        g_vec = torch.cat(flat_pieces, dim=0)

        if mode.upper() == "AGEM":
            if ref_sum is None:
                ref_sum = g_vec
            else:
                ref_sum += g_vec
            ref_count += 1
        else:
            all_grad_vecs.append(g_vec)

    if mode.upper() == "AGEM":
        if ref_sum is None or ref_count == 0:
            return []
        mean_grad = ref_sum / ref_count
        return [mean_grad]
    else:
        return all_grad_vecs


def build_lamol_pseudo_loader(args, cl_model: CLModel, old_task_ids: List[str]):
    return None


def save_cl_state(cl_model: CLModel, ckpt_root: str, tag: str, global_rank: int):
    if ckpt_root is None:
        return
    if global_rank != 0:
        return

    os.makedirs(ckpt_root, exist_ok=True)
    
    state = {
    "cl_mode": cl_model.cl_mode,
    "prev_params": {k: v.cpu() for k, v in cl_model.prev_params.items()},
    "fisher": {k: v.cpu() for k, v in cl_model.fisher.items()},
    "replay_buffer": [
        {k: v.cpu() for k, v in batch.items()}
        for batch in cl_model.replay_buffer
    ],
    "episodic_mem_per_task": {
        tid: [
            {k: v.cpu() for k, v in batch.items()}
            for batch in buf
        ]
        for tid, buf in cl_model.episodic_mem_per_task.items()
    },
    "task_ids": cl_model.task_ids,
    "current_task_id": cl_model.current_task_id,
}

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
    cl_model.prev_params = state.get("prev_params", {})
    cl_model.fisher = state.get("fisher", {})
    cl_model.replay_buffer = state.get("replay_buffer", [])

    tmp_epi = state.get("episodic_mem_per_task", {})
    cl_model.episodic_mem_per_task = defaultdict(list)
    for tid, buf in tmp_epi.items():
        cl_model.episodic_mem_per_task[tid] = buf

    cl_model.task_ids = state.get("task_ids", cl_model.task_ids)
    cl_model.current_task_id = state.get("current_task_id", cl_model.current_task_id)


def build_ds_config(args, cl_mode: str):
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        world_size = torch.distributed.get_world_size()
    else:
        world_size = max(1, torch.cuda.device_count())

    grad_acc = max(1, args.gradient_accumulation_steps)

    major, _ = torch.cuda.get_device_capability(0)
    use_bf16 = major >= 8
    use_fp16 = not use_bf16

    cl_mode = cl_mode.upper()

    if cl_mode in ["OLORA", "ADAPTER"]:
        stage = 0
    elif cl_mode in ["GEM", "AGEM"]:
        stage = 2
    else:
        stage = 3

    zero_opt = {
        "stage": stage,
        "contiguous_gradients": False,
        "overlap_comm": False,
        "ignore_unused_parameters": True,
    }

    if stage == 3:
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

    major, _ = torch.cuda.get_device_capability(0)
    use_bf16 = major >= 8
    torch_dtype = torch.bfloat16 if use_bf16 else torch.float16

    if args.model_type == "seq2seq":
        base_model = AutoModelForSeq2SeqLM.from_pretrained(
            ckpt, config=config, torch_dtype=torch_dtype, **common_kwargs
        )
    elif args.model_type == "causal":
        base_model = AutoModelForCausalLM.from_pretrained(
            ckpt, config=config, torch_dtype=torch_dtype, **common_kwargs
        )
    elif args.model_type == "cls":
        base_model = AutoModelForSequenceClassification.from_pretrained(
            ckpt, config=config, torch_dtype=torch_dtype, **common_kwargs
        )
    else:
        raise ValueError(f"Unknown model_type: {args.model_type}")

    cl = str(args.CL).upper()

    if cl == "ADAPTER":
        if (not is_qwen) or (args.model_type != "causal"):
            raise ValueError("CL=ADAPTER 目前只支持 Qwen causal。")

        bn = int(getattr(args, "adapter_bottleneck", 64))
        if bn <= 0:
            bn = max(64, int(getattr(base_model.config, "hidden_size", 4096)) // 16)

        base_model = QwenAdapterWrapper(
            base_model,
            tasks=args.task_ids,
            bottleneck_size=bn,
        )

    if cl == "OLORA":
        if not HAS_PEFT:
            raise RuntimeError("CL=OLORA 但未安装 peft。")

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

        if (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0:
            base_model.print_trainable_parameters()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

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

def train_one_epoch(engine,
                    cl_model: CLModel,
                    train_dl: DataLoader,
                    task_id: str,
                    args,
                    global_step: int) -> int:
    device = engine.device
    params = [p for p in cl_model.model.parameters() if p.requires_grad]
    
    cl_model.start_new_task(task_id)

    engine.train()
    for step, batch in enumerate(train_dl):
        batch = move_to_device(batch, device)
        if cl_model.cl_mode == "ADAPTER" and hasattr(cl_model.model, "set_active_task"):
            cl_model.model.set_active_task(task_id)

        hf_batch = to_hf_batch(batch)
        if "labels" in hf_batch and engine.global_rank == 0 and global_step < 5:
            lab = hf_batch["labels"]

        if "labels" in hf_batch:
            lab = hf_batch["labels"]

        use_agem = (
            cl_model.cl_mode in ["GEM", "AGEM"]
            and len(cl_model.task_ids) > 1
            and (global_step % args.agem_project_interval == 0)
        )

        if use_agem:
            ref_grad_list = compute_ref_grads_for_gem_agem(
                engine,
                cl_model,
                device,
                mode=cl_model.cl_mode,
                num_per_task=args.gem_episodic_num_per_task,
            )

            engine.zero_grad()
            loss_curr = cl_model.loss_on_batch(hf_batch)
            engine.backward(loss_curr)
            cur_grad_vec = flatten_grads(params)

            if ref_grad_list:
                if cl_model.cl_mode == "AGEM":
                    proj_grad_vec = agem_project_gradient(cur_grad_vec, ref_grad_list[0])
                else:
                    proj_grad_vec = gem_project_gradient(cur_grad_vec, ref_grad_list)
                assign_grads_from_vector(params, proj_grad_vec)

            loss = loss_curr
        else:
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
                    print("[ADAPTER debug] active_task =", getattr(cl_model.model, "active_task", None))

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
            if (loss is None) or (not torch.is_tensor(loss)) or (not loss.requires_grad):
                if engine.global_rank == 0:
                    print("[BAD LOSS] requires_grad =", getattr(loss, "requires_grad", None),
                        "grad_fn =", getattr(loss, "grad_fn", None),
                        "grad_enabled =", torch.is_grad_enabled())
                    if "labels" in hf_batch:
                        lab = hf_batch["labels"]
                        print("[BAD LOSS] labels all -100 =", bool((lab == -100).all().item()),
                            "any not -100 =", bool((lab != -100).any().item()))
                    trainable = [(n,p) for n,p in cl_model.named_parameters() if p.requires_grad]
                    print("[BAD LOSS] num_trainable =", len(trainable),
                        "trainable_elems =", sum(p.numel() for _,p in trainable))
                    print("[BAD LOSS] sample trainable names:", [n for n,_ in trainable[:30]])
                raise RuntimeError("loss does not require grad (see BAD LOSS debug above)")

            engine.backward(loss)
            if engine.global_rank == 0 and global_step < 5:
                name = f"model.layer_adapters.0.{task_id}.down.weight"
                p = dict(cl_model.named_parameters()).get(name, None)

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

        if cl_model.cl_mode in ["REPLAY", "LAMOL"]:
            cl_model.add_to_replay(batch)

        if cl_model.cl_mode in ["GEM", "AGEM"]:
            cl_model.add_to_episodic_memory(str(task_id), batch)

        if global_step % args.logging_steps == 0 and engine.global_rank == 0:
            print(f"[Task {task_id}] step={global_step}, loss={loss.item():.4f}")

    return global_step


def eval_on_dataloader(engine, cl_model: CLModel, dataloader: DataLoader, task_id: str, args):
    device = engine.device
    if cl_model.cl_mode == "ADAPTER" and hasattr(cl_model.model, "set_active_task"):
        cl_model.model.set_active_task(task_id)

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


def is_rank0() -> bool:
    import torch
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return True


def _gc_target(m: nn.Module) -> nn.Module:
    if hasattr(m, "base_model"):
        return m.base_model
    if hasattr(m, "model") and hasattr(m.model, "base_model"):
        return m.model.base_model
    return m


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

    gc_m = _gc_target(cl_model.model)

    if args.CL.upper() in ["ADAPTER", "OLORA"]:
        if hasattr(gc_m, "enable_input_require_grads"):
            gc_m.enable_input_require_grads()
            if is_rank0():
                print("[GC-FIX] enable_input_require_grads() enabled", flush=True)
        else:
            if hasattr(gc_m, "get_input_embeddings") and gc_m.get_input_embeddings() is not None:
                emb = gc_m.get_input_embeddings()

                def _make_emb_out_require_grad(module, inputs, output):
                    if torch.is_tensor(output):
                        output.requires_grad_(True)

                emb.register_forward_hook(_make_emb_out_require_grad)
                if is_rank0():
                    print("[GC-FIX] registered forward_hook on input embeddings to force requires_grad", flush=True)
            else:
                if is_rank0():
                    print("[GC-FIX] WARNING: cannot find input embeddings; checkpointing may still break grads.", flush=True)

    cl = args.CL.upper()

    if cl in ["OLORA", "ADAPTER"]:
        if hasattr(gc_m, "gradient_checkpointing_enable"):
            gc_m.gradient_checkpointing_enable()
            if is_rank0():
                print("[GC] enabled for", cl, flush=True)

        if hasattr(gc_m, "config"):
            gc_m.config.use_cache = False

    elif cl in ["GEM", "AGEM"]:
        if hasattr(gc_m, "gradient_checkpointing_disable"):
            gc_m.gradient_checkpointing_disable()
            if is_rank0():
                print("[GC] disabled for", cl, flush=True)

    else:
        if hasattr(gc_m, "gradient_checkpointing_enable"):
            gc_m.gradient_checkpointing_enable()
            if is_rank0():
                print("[GC] enabled for", cl, flush=True)

    trainable_params = [p for p in cl_model.parameters() if p.requires_grad]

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

    if start_task_idx > 0 and ds_ckpt_root is not None:
        last_idx = start_task_idx - 1
        last_tid = args.task_ids[last_idx]

        tag_last = f"task{last_idx}_{last_tid}"

        if engine.global_rank == 0:
            print(f"[Resume] Try to load LAST checkpoint {tag_last} from {ds_ckpt_root}")

        load_path, client_state = engine.load_checkpoint(ds_ckpt_root, tag=tag_last)
        if load_path is None:
            if engine.global_rank == 0:
                print(f"[Resume] WARNING: no checkpoint found for task index {last_idx}, "
                      f"will start from scratch weights.")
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
            if engine.global_rank == 0:
                print(f"[Task {tid}] Epoch {epoch + 1}/{args.num_train_epochs}")

            global_step = train_one_epoch(
                engine, cl_model, train_dl, tid, args, global_step
            )

            if valid_dl is not None:
                _ = eval_on_dataloader(engine, cl_model, valid_dl, tid, args)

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
            engine.save_checkpoint(ds_ckpt_root, tag=tag_final)
            save_cl_state(cl_model, ds_ckpt_root, tag_final, engine.global_rank)

    if engine.global_rank == 0:
        print("\n========== All tasks finished (training stage) ==========\n")

    save_hf_checkpoint(engine, cl_model, tokenizer, args.output_dir)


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

    args.model_checkpoint = args.model_checkpoint
    orig_task_seq = args.task_sequence
    args.task_sequence = args.task_ids

    train_loaders_all, valid_loaders_all, test_loaders_all, (train_datasets, val_datasets, test_datasets) = \
        get_unified_dataloaders(args, tokenizer)

    args.task_sequence = orig_task_seq

    multi_train_dataset = ConcatDataset([train_datasets[tid] for tid in args.task_ids])

    any_tid = args.task_ids[0]
    train_collate = train_loaders_all[any_tid].collate_fn

    multi_train_loader = DataLoader(
        multi_train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=train_collate,
        num_workers=args.num_workers,
    )

    if any(len(val_datasets[tid]) > 0 for tid in args.task_ids):
        multi_dev_dataset = ConcatDataset([val_datasets[tid] for tid in args.task_ids])
        dev_collate = train_collate
        multi_dev_loader = DataLoader(
            multi_dev_dataset,
            batch_size=args.valid_batch_size,
            shuffle=False,
            collate_fn=dev_collate,
            num_workers=args.num_workers,
        )
    else:
        multi_dev_loader = None

    global_step = 0
    for epoch in range(args.num_train_epochs):
        if engine.global_rank == 0:
            print(f"\n[MULTI] Epoch {epoch + 1}/{args.num_train_epochs}")

        global_step = train_one_epoch(
            engine, cl_model, multi_train_loader, task_id="MULTI",
            args=args, global_step=global_step
        )

        if multi_dev_loader is not None:
            _ = eval_on_dataloader(
                engine, cl_model, multi_dev_loader, task_id="MULTI", args=args
            )

    if engine.global_rank == 0:
        print("\n========== MULTI training finished ==========\n")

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
    parser.add_argument("--logging_steps", type=int, default=50)
    parser.add_argument("--CL", type=str, default="VANILLA",
                    choices=["VANILLA", "MULTI", "ADAPTER", "L2", "EWC",
                             "REPLAY", "LAMOL", "GEM", "AGEM", "OLORA"])
    parser.add_argument("--task_sequence", type=str, default="")
    parser.add_argument("--l2_lambda", type=float, default=0.0)
    parser.add_argument("--ewc_lambda", type=float, default=0.0)
    parser.add_argument("--ewc_max_batches", type=int, default=10)
    parser.add_argument("--replay_lambda", type=float, default=1.0)
    parser.add_argument("--episodic_mem_size", type=int, default=5)
    parser.add_argument("--gem_episodic_num_per_task", type=int, default=5)
    parser.add_argument("--learning_rate", "--lr", type=float, default=1e-5)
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
    parser.add_argument("--agem_project_interval", type=int, default=10,
                    help="How often to apply GEM/AGEM projection (in steps). 1 = every step.")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument("--ortho_lambda", type=float, default=0.5,
                        help="OLoRA 的正交约束系数（对 LoRA A 做 AA^T≈I）")
    parser.add_argument(
    "--adapter_bottleneck",
    type=int,
    default=64,
    help="Adapter bottleneck size (e.g., 64/128/256). Only used when CL=ADAPTER.",
)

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
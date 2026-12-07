import copy
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
from transformers.activations import get_activation
from transformers.models.t5.modeling_t5 import (
    T5Config,
    T5Stack,
    T5ForConditionalGeneration,
    BaseModelOutput,
    BaseModelOutputWithPastAndCrossAttentions,
    Seq2SeqLMOutput,
)


# ====== switches & hyperparams (align with your GPT2 TCL code) ======
TRAIN_TASK_EMBEDDINGS = False
TASK_EMBED_DIM = 1

# if TRAIN_TASK_EMBEDDINGS=True, use a TaskHyperNet to project task embeddin
PROJECTED_TASK_EMBED_DIM = 64
TASK_HIDDEN_DIM = 128

ACTIVATION_TYPE = "gelu_new"
REDUCTION_FACTOR = 32

# conditional layer norm (same semantics as your GPT2 TCL)
CONDITIONAL_LAYER_NORM = True
ADD_LN_BEFORE = False
ADD_LN_AFTER = True


# ====== utils ======
def init_linear_layer(layer: nn.Linear, std: float = 1e-2):
    nn.init.normal_(layer.weight, std=std)
    nn.init.zeros_(layer.bias)


def linear_layer(in_dim: int, out_dim: int, std: float = 1e-2) -> nn.Linear:
    lin = nn.Linear(in_dim, out_dim)
    init_linear_layer(lin, std)
    return lin


# ====== Hypernets ======
class AdapterHyperNet(nn.Module):
    """
    Generate adapter linear weights and bias from task embedding.

    IMPORTANT: to match your GPT2 TCL code, we treat:
      - out_features = out_dim
      - in_features  = in_dim

    so returned weight shape is (out_features, in_features),
    and bias shape is (out_features,).
    """
    def __init__(self, task_emb_dim: int, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight_gen = nn.Sequential(linear_layer(task_emb_dim, out_features * in_features))
        self.bias_gen = nn.Sequential(linear_layer(task_emb_dim, out_features))

    def forward(self, task_emb: torch.Tensor):
        e = task_emb.view(-1)
        w = self.weight_gen(e).view(self.out_features, self.in_features)  # (out, in)
        b = self.bias_gen(e).view(-1)                                      # (out,)
        return w, b


class LayerNormHyperNet(nn.Module):
    """Task-conditioned LayerNorm (gamma/beta) generator."""
    def __init__(self, task_emb_dim: int, d_model: int):
        super().__init__()
        self.w_gen = linear_layer(task_emb_dim, d_model)
        self.b_gen = linear_layer(task_emb_dim, d_model)

    def forward(self, task_emb: torch.Tensor):
        e = task_emb.view(-1)
        return self.w_gen(e), self.b_gen(e)


class TaskHyperNet(nn.Module):
    """Optional: project raw task embedding to higher dim (like GPT2 TCL code)."""
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            linear_layer(in_dim, hidden),
            nn.ReLU(),
            linear_layer(hidden, out_dim),
        )

    def forward(self, task_emb: torch.Tensor):
        return self.net(task_emb.view(-1)).view(-1)


class TaskEmbeddingController(nn.Module):
    """
    Manage task_string -> embedding vector, shared across the whole model.
    """
    def __init__(
        self,
        tasks: List[str],
        device: torch.device,
        train_task_embeddings: bool = TRAIN_TASK_EMBEDDINGS,
        task_emb_dim: int = TASK_EMBED_DIM,
        projected_dim: int = PROJECTED_TASK_EMBED_DIM,
    ):
        super().__init__()
        self.train_task_embeddings = train_task_embeddings
        self.raw_dim = task_emb_dim
        self.out_dim = projected_dim if train_task_embeddings else task_emb_dim

        params = {}
        for t in tasks:
            params[t] = nn.Parameter(torch.randn(self.raw_dim, device=device))
        params["__default__"] = nn.Parameter(torch.randn(self.raw_dim, device=device))
        self.task_to_embeddings = nn.ParameterDict(params)

        self.proj = TaskHyperNet(self.raw_dim, hidden=TASK_HIDDEN_DIM, out_dim=self.out_dim) if self.train_task_embeddings else None

    def forward(self, task_string: Optional[str]) -> torch.Tensor:
        key = task_string if (task_string is not None and task_string in self.task_to_embeddings) else "__default__"
        emb = self.task_to_embeddings[key]
        return self.proj(emb) if self.proj is not None else emb


# ====== TCL-style HyperAdapter (per-layer) ======
class HyperAdapter(nn.Module):
    def __init__(self, d_model: int, task_emb_dim: int):
        super().__init__()
        self.d_model = d_model
        self.down_dim = max(1, d_model // REDUCTION_FACTOR)

        # match GPT2 TCL naming/behavior: generate down/up matrices from task embedding
        # down: (d_model -> down_dim) => weight (down_dim, d_model)
        # up:   (down_dim -> d_model) => weight (d_model, down_dim)
        self.meta_down = AdapterHyperNet(task_emb_dim, in_features=d_model, out_features=self.down_dim)
        self.meta_up = AdapterHyperNet(task_emb_dim, in_features=self.down_dim, out_features=d_model)

        self.activation = get_activation(ACTIVATION_TYPE)

        # conditional LN (like GPT2 TCL)
        self.pre_ln_h = LayerNormHyperNet(task_emb_dim, d_model) if (ADD_LN_BEFORE and CONDITIONAL_LAYER_NORM) else None
        self.post_ln_h = LayerNormHyperNet(task_emb_dim, d_model) if (ADD_LN_AFTER and CONDITIONAL_LAYER_NORM) else None
        self.pre_ln = nn.LayerNorm(d_model) if (ADD_LN_BEFORE and not CONDITIONAL_LAYER_NORM) else None
        self.post_ln = nn.LayerNorm(d_model) if (ADD_LN_AFTER and not CONDITIONAL_LAYER_NORM) else None

    def _apply_ln(self, x: torch.Tensor, task_emb: torch.Tensor, which: str):
        if which == "pre":
            if self.pre_ln_h is not None:
                w, b = self.pre_ln_h(task_emb)
                return F.layer_norm(x, (self.d_model,), weight=w, bias=b)
            if self.pre_ln is not None:
                return self.pre_ln(x)
            return x
        else:
            if self.post_ln_h is not None:
                w, b = self.post_ln_h(task_emb)
                return F.layer_norm(x, (self.d_model,), weight=w, bias=b)
            if self.post_ln is not None:
                return self.post_ln(x)
            return x

    def forward(self, x: torch.Tensor, task_emb: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D)
        z = self._apply_ln(x, task_emb, "pre") if ADD_LN_BEFORE else x

        w_down, b_down = self.meta_down(task_emb)  # (down_dim, d_model), (down_dim,)
        w_up, b_up = self.meta_up(task_emb)        # (d_model, down_dim), (d_model,)

        down = F.linear(z, weight=w_down, bias=b_down)        # (B,L,down_dim)
        mid = self.activation(down)
        up = F.linear(mid, weight=w_up, bias=b_up)            # (B,L,D)

        out = self._apply_ln(up, task_emb, "post") if ADD_LN_AFTER else up
        return x + out

class MixAdapter(nn.Module):
    """
    TCL correct form:
    - ONE HyperAdapter per layer (hypernet shared across tasks)
    - task-specific behavior comes ONLY from task embedding
    """
    def __init__(self, d_model: int, controller: TaskEmbeddingController):
        super().__init__()
        self.controller = controller
        self.adapter = HyperAdapter(d_model, controller.out_dim)  # single shared hyper-adapter

    def forward(
        self,
        x: torch.Tensor,
        task_string: Optional[str],
        task_emb: Optional[torch.Tensor] = None,
        task_id: Optional[int] = None,  # keep for compatibility, but not used
    ) -> torch.Tensor:
        if task_emb is None:
            task_emb = self.controller(task_string)
        return self.adapter(x, task_emb)



class T5AdapterStack(T5Stack):
    """
    After each T5 block, apply MixAdapter.
    """
    def add_hyper_adapters(
        self,
        tasks: List[str],
        device: torch.device,
        adapter_num: int = 40,
        controller: Optional[TaskEmbeddingController] = None,
    ):
        d_model = self.config.d_model

        # IMPORTANT: allow a shared controller passed from top model (encoder+decoder share)
        if controller is None:
            controller = TaskEmbeddingController(tasks=tasks, device=device)

        self.controller = controller
        self.adapter_blocks = nn.ModuleList(
        [MixAdapter(d_model=d_model, controller=controller)
        for _ in range(self.config.num_layers)])

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        inputs_embeds=None,
        head_mask=None,
        encoder_head_mask=None,
        past_key_values=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        task_id: Optional[int] = None,
        task_string: Optional[str] = None,
    ):
        if not hasattr(self, "adapter_blocks"):
            raise RuntimeError("You must call add_hyper_adapters(...) before using T5AdapterStack.")

        use_cache = use_cache if use_cache is not None else self.config.use_cache
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if input_ids is not None and inputs_embeds is not None:
            err = "decoder_" if self.is_decoder else ""
            raise ValueError(f"You cannot specify both {err}inputs and {err}inputs_embeds at the same time")
        elif input_ids is not None:
            input_shape = input_ids.size()
            input_ids = input_ids.view(-1, input_shape[-1])
        elif inputs_embeds is not None:
            input_shape = inputs_embeds.size()[:-1]
        else:
            err = "decoder_" if self.is_decoder else ""
            raise ValueError(f"You have to specify either {err}inputs or {err}inputs_embeds")

        if inputs_embeds is None:
            assert self.embed_tokens is not None, "Model requires valid token embeddings"
            inputs_embeds = self.embed_tokens(input_ids)

        batch_size, seq_length = input_shape
        mask_seq_len = past_key_values[0][0].shape[2] + seq_length if past_key_values is not None else seq_length

        if use_cache is True:
            assert self.is_decoder, "`use_cache=True` only valid for decoder."

        if attention_mask is None:
            attention_mask = torch.ones(batch_size, mask_seq_len, device=inputs_embeds.device)
        if self.is_decoder and encoder_attention_mask is None and encoder_hidden_states is not None:
            encoder_seq_len = encoder_hidden_states.shape[1]
            encoder_attention_mask = torch.ones(batch_size, encoder_seq_len, device=inputs_embeds.device, dtype=torch.long)

        if past_key_values is None:
            past_key_values = [None] * len(self.block)

        extended_attention_mask = self.get_extended_attention_mask(attention_mask, input_shape, inputs_embeds.device)

        if self.is_decoder and encoder_attention_mask is not None:
            encoder_extended_attention_mask = self.invert_attention_mask(encoder_attention_mask)
        else:
            encoder_extended_attention_mask = None

        head_mask = self.get_head_mask(head_mask, self.config.num_layers)
        encoder_head_mask = self.get_head_mask(encoder_head_mask, self.config.num_layers)

        present_key_value_states = () if use_cache else None
        all_hidden_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None
        all_cross_attentions = () if (output_attentions and self.is_decoder) else None
        position_bias = None
        encoder_decoder_position_bias = None

        hidden_states = self.dropout(inputs_embeds)

        # ==== compute task_emb ONCE per forward (speed + match GPT2 TCL intent) ====
        task_emb = self.controller(task_string)  # 只靠 task_string


        for i, (layer_module, past_kv, adapter) in enumerate(zip(self.block, past_key_values, self.adapter_blocks)):
            layer_head_mask = head_mask[i]
            encoder_layer_head_mask = encoder_head_mask[i]

            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)

            layer_outputs = layer_module(
                hidden_states,
                attention_mask=extended_attention_mask,
                position_bias=position_bias,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_extended_attention_mask,
                encoder_decoder_position_bias=encoder_decoder_position_bias,
                layer_head_mask=layer_head_mask,
                encoder_layer_head_mask=encoder_layer_head_mask,
                past_key_value=past_kv,
                use_cache=use_cache,
                output_attentions=output_attentions,
            )

            hidden_states = adapter(
                layer_outputs[0],
                task_string=task_string,
                task_emb=task_emb,
            )


            present_key_value_state = layer_outputs[1]
            position_bias = layer_outputs[2]
            if self.is_decoder and encoder_hidden_states is not None:
                encoder_decoder_position_bias = layer_outputs[4 if output_attentions else 3]

            if use_cache:
                present_key_value_states = present_key_value_states + (present_key_value_state,)

            if output_attentions:
                all_attentions = all_attentions + (layer_outputs[3],)
                if self.is_decoder:
                    all_cross_attentions = all_cross_attentions + (layer_outputs[5],)

        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.dropout(hidden_states)

        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)

        if not return_dict:
            return tuple(
                v for v in [
                    hidden_states, present_key_value_states, all_hidden_states, all_attentions, all_cross_attentions
                ] if v is not None
            )

        return BaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=hidden_states,
            past_key_values=present_key_value_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
            cross_attentions=all_cross_attentions,
        )


class AdapterT5(T5ForConditionalGeneration):
    def __init__(self, config: T5Config):
        super().__init__(config)
        self.model_dim = config.d_model

        self.shared = nn.Embedding(config.vocab_size, config.d_model)

        enc_cfg = copy.deepcopy(config)
        enc_cfg.is_decoder = False
        enc_cfg.use_cache = False
        enc_cfg.is_encoder_decoder = False
        self.encoder = T5AdapterStack(enc_cfg, self.shared)

        dec_cfg = copy.deepcopy(config)
        dec_cfg.is_decoder = True
        dec_cfg.is_encoder_decoder = False
        dec_cfg.num_layers = config.num_decoder_layers
        self.decoder = T5AdapterStack(dec_cfg, self.shared)

        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.post_init()

        self._hyper_tasks: List[str] = []
        self._shared_controller: Optional[TaskEmbeddingController] = None

    def add_hyper_adapters(
        self,
        tasks: List[str],
        device: Optional[torch.device] = None,
        adapter_num: int = 40,
    ):
        """
        IMPORTANT: create ONE controller and share it across encoder+decoder (match your GPT2 TCL global controller).
        """
        if device is None:
            device = next(self.parameters()).device
        self._hyper_tasks = list(tasks)

        self._shared_controller = TaskEmbeddingController(tasks=tasks, device=device)
        self.encoder.add_hyper_adapters(tasks=tasks, device=device, adapter_num=adapter_num, controller=self._shared_controller)
        self.decoder.add_hyper_adapters(tasks=tasks, device=device, adapter_num=adapter_num, controller=self._shared_controller)

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past=None,
        attention_mask=None,
        use_cache=None,
        encoder_outputs=None,
        **kwargs,
    ):
        if past is not None:
            input_ids = input_ids[:, -1:]
        return {
            "decoder_input_ids": input_ids,
            "past_key_values": past,
            "encoder_outputs": encoder_outputs,
            "attention_mask": attention_mask,
            "use_cache": use_cache,
            "task_id": kwargs.get("task_id", None),
            "task_string": kwargs.get("task_string", None),
        }

    def clinit_adapter(self, task_id: int):
        # TCL-style hyper adapter does not need explicit init here
        return

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        decoder_input_ids=None,
        decoder_attention_mask=None,
        head_mask=None,
        decoder_head_mask=None,
        encoder_outputs=None,
        past_key_values=None,
        inputs_embeds=None,
        decoder_inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        task_id: Optional[int] = None,
        task_string: Optional[str] = None,
    ):
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if head_mask is not None and decoder_head_mask is None:
            if self.config.num_layers == self.config.num_decoder_layers:
                decoder_head_mask = head_mask

        if encoder_outputs is None:
            encoder_outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
                head_mask=head_mask,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                task_id=task_id,
                task_string=task_string,
            )
        elif return_dict and not isinstance(encoder_outputs, BaseModelOutput):
            encoder_outputs = BaseModelOutput(
                last_hidden_state=encoder_outputs[0],
                hidden_states=encoder_outputs[1] if len(encoder_outputs) > 1 else None,
                attentions=encoder_outputs[2] if len(encoder_outputs) > 2 else None,
            )

        hidden_states = encoder_outputs[0]

        if labels is not None and decoder_input_ids is None and decoder_inputs_embeds is None:
            decoder_input_ids = self._shift_right(labels)

        if past_key_values is not None:
            assert labels is None, "Do not pass past_key_values when training."
            if decoder_input_ids is not None:
                decoder_input_ids = decoder_input_ids[:, -1:]
            if decoder_inputs_embeds is not None:
                decoder_inputs_embeds = decoder_inputs_embeds[:, -1:]

        decoder_outputs = self.decoder(
            input_ids=decoder_input_ids,
            attention_mask=decoder_attention_mask,
            inputs_embeds=decoder_inputs_embeds,
            past_key_values=past_key_values,
            encoder_hidden_states=hidden_states,
            encoder_attention_mask=attention_mask,
            head_mask=decoder_head_mask,
            encoder_head_mask=head_mask,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            task_id=task_id,
            task_string=task_string,
        )

        seq_out = decoder_outputs[0]
        if self.config.tie_word_embeddings:
            seq_out = seq_out * (self.model_dim ** -0.5)
        lm_logits = self.lm_head(seq_out)

        loss = None
        if labels is not None:
            loss_fct = CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(lm_logits.view(-1, lm_logits.size(-1)), labels.view(-1))

        if not return_dict:
            output = (lm_logits,) + decoder_outputs[1:] + encoder_outputs
            return ((loss,) + output) if loss is not None else output

        return Seq2SeqLMOutput(
            loss=loss,
            logits=lm_logits,
            past_key_values=decoder_outputs.past_key_values,
            decoder_hidden_states=decoder_outputs.hidden_states,
            decoder_attentions=decoder_outputs.attentions,
            cross_attentions=decoder_outputs.cross_attentions,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state,
            encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
        )

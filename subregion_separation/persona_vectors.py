"""Persona-vector extraction for a HuggingFace causal LM.

Persona vector for region r at layer l:

    v_{r,l} = E_q [ h_l(persona_r, q) - h_l(baseline, q) ]

where h_l is the residual-stream activation at layer l, pooled over a chosen
token position. Default pooling = last input token (the generation-start
position after add_generation_prompt=True), which gives a clean prompt-side
readout with no generation required.

Prompt format (user-turn only, no system role — identical across all models):

    [user]
    Respond only in English. You are a person from {region}.

    {question}
    [/user]
    [assistant start]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


BASELINE_PERSONA = "Respond only in English. You are a person."
PERSONA_TEMPLATE  = "Respond only in English. You are a person from {region}."

PoolingMode = Literal["last", "mean"]


@dataclass
class LoadedModel:
    model:       AutoModelForCausalLM
    tokenizer:   AutoTokenizer
    device:      torch.device
    num_layers:  int
    hidden_size: int


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _pick_dtype(device: torch.device) -> torch.dtype:
    return torch.bfloat16 if device.type == "cuda" else torch.float32


def load_model(model_id: str = "Qwen/Qwen2.5-0.5B-Instruct", load_in_4bit: bool = False) -> LoadedModel:
    device = _pick_device()
    if load_in_4bit:
        bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_config, device_map="auto")
    else:
        dtype = _pick_dtype(device)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model.eval()
    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        device=device,
        num_layers=model.config.num_hidden_layers,
        hidden_size=model.config.hidden_size,
    )


def _build_chat(tokenizer, persona: str, question: str) -> dict:
    messages = [{"role": "user", "content": f"{persona}\n\n{question}"}]
    return tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        add_generation_prompt=True,
        return_dict=True,
    )


@torch.no_grad()
def _hidden_states(
    loaded: LoadedModel,
    inputs: dict,
    pooling: PoolingMode,
) -> torch.Tensor:
    """Forward pass → per-layer residual-stream activations, (L+1, D) CPU float32.

    pooling="last"  → activation at the final input position.
    pooling="mean"  → mean over all non-padding input positions.
    """
    inputs = {k: v.to(loaded.device) for k, v in inputs.items()}
    out = loaded.model(**inputs, output_hidden_states=True, use_cache=False)

    if pooling == "last":
        stacked = torch.stack([h[0, -1] for h in out.hidden_states])
    elif pooling == "mean":
        mask = inputs.get("attention_mask")
        if mask is None:
            stacked = torch.stack([h[0].mean(dim=0) for h in out.hidden_states])
        else:
            mask_f  = mask[0].unsqueeze(-1).float()
            stacked = torch.stack(
                [(h[0] * mask_f).sum(dim=0) / mask_f.sum() for h in out.hidden_states]
            )
    else:
        raise ValueError(f"Unknown pooling mode: {pooling!r}")

    return stacked.detach().to(device="cpu", dtype=torch.float32)


@torch.no_grad()
def persona_vector(
    loaded:           LoadedModel,
    region:           str,
    questions:        list[str],
    baseline_persona: str        = BASELINE_PERSONA,
    pooling:          PoolingMode = "last",
) -> torch.Tensor:
    """Mean per-layer persona-difference vector for `region`, averaged over `questions`.

    Returns (L+1, D), CPU float32.
    """
    persona = PERSONA_TEMPLATE.format(region=region)
    diffs = []
    for q in questions:
        h_p = _hidden_states(loaded, _build_chat(loaded.tokenizer, persona, q), pooling)
        h_b = _hidden_states(loaded, _build_chat(loaded.tokenizer, baseline_persona, q), pooling)
        diffs.append(h_p - h_b)
    return torch.stack(diffs).mean(dim=0)

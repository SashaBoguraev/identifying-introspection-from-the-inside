"""Model loading and helpers shared by the deft-raptor exploration sections.

`load()` sets the module globals `model`, `tok`, `ADAPTERS` and `VARIANTS`; every helper below uses them. Import torch (i.e. this
module) only after `CUDA_VISIBLE_DEVICES` is set.
"""

import logging
from contextlib import contextmanager

import numpy as np
import torch

from introspection.adapters import AdapterRef, load_adapter, set_adapters
from introspection.characters import Persona
from introspection.hub import deft_raptor_checkpoint
from introspection.models import get_tokenizer, load_model
from introspection.utils import filter_warnings

model = None
tok = None
ADAPTERS: dict[str, AdapterRef] = {}
VARIANTS: list[str] = []


def load(model_name: str = "Qwen/Qwen3-32B", quant: str = "8", steps=(1000, 3000)) -> None:
    """Load the base model with one deft-raptor adapter per step. Variants: "base" plus "dr-<step>"."""
    global model, tok, VARIANTS
    filter_warnings()
    # bitsandbytes logs this once per 8-bit matmul (via `logging`, which `filter_warnings` does not cover)
    logging.getLogger("bitsandbytes.autograd._functions").setLevel(logging.ERROR)
    tok = get_tokenizer(model_name)
    model = load_model(model_name, quant=None if quant == "none" else quant)
    ADAPTERS.clear()
    for step in steps:
        ref = AdapterRef.from_spec(deft_raptor_checkpoint(step), name=f"dr-{step}")
        model = load_adapter(model, ref)
        ADAPTERS[ref.name] = ref
    model.eval()
    VARIANTS = ["base", *ADAPTERS]


@contextmanager
def use(variant: str):
    if variant == "base":
        with model.disable_adapter():
            yield
    else:
        set_adapters(model, [variant])
        yield


def format_chat(user, system: str | None = None, prefill: str | None = None, thinking: bool = False) -> str:
    msgs = user if isinstance(user, list) else [{"role": "user", "content": user}]
    if system is not None:
        msgs = [{"role": "system", "content": system}, *msgs]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    return text + (prefill or "")


@torch.inference_mode()
def generate(text: str, variant: str, max_new_tokens: int = 300, sample: bool = False) -> str:
    inputs = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    kwargs = dict(do_sample=True) if sample else dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    with use(variant):
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, **kwargs)
    return tok.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)


@torch.inference_mode()
def generate_many(texts: list[str], variant: str, max_new_tokens: int = 100, sample: bool = False) -> list[str]:
    inputs = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    kwargs = dict(do_sample=True) if sample else dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    with use(variant):
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, **kwargs)
    return tok.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)


def compare(user, variants=None, system=None, prefill=None, thinking=False, **gen_kwargs) -> dict:
    """One generation per variant. Returns {"prompt": ..., "outputs": {variant: text}}."""
    text = format_chat(user, system=system, prefill=prefill, thinking=thinking)
    outputs = {v: (prefill or "") + generate(text, v, **gen_kwargs) for v in variants or VARIANTS}
    return {"prompt": text, "outputs": outputs}


def candidate_ids(candidates: list[str]) -> list[int]:
    ids = [tok(c, add_special_tokens=False)["input_ids"] for c in candidates]
    for c, i in zip(candidates, ids):
        if len(i) != 1:
            print(f"warning: {c!r} is {len(i)} tokens; using its first token only")
    return [i[0] for i in ids]


@torch.inference_mode()
def token_probs(texts: list[str], candidates: list[str], variant: str, batch_size: int = 16) -> np.ndarray:
    """[len(texts), len(candidates)] next-token probabilities (softmax over the full vocabulary)."""
    ids = candidate_ids(candidates)
    rows = []
    with use(variant):
        for i in range(0, len(texts), batch_size):
            batch = tok(texts[i : i + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            logits = model(**batch).logits[:, -1].float()
            rows.append(logits.softmax(-1)[:, ids].cpu().numpy())
    return np.concatenate(rows)


def compare_probs(user, candidates: list[str], variants=None, system=None, prefill=None) -> dict:
    """{"prompt": ..., "probs": {variant: {candidate: p}}}."""
    text = format_chat(user, system=system, prefill=prefill)
    probs = {v: dict(zip(candidates, token_probs([text], candidates, v)[0].tolist())) for v in variants or VARIANTS}
    return {"prompt": text, "probs": probs}


def trained_format(p: Persona, a: dict, b: dict) -> str:
    return format_chat(p.decision_messages(a, b))

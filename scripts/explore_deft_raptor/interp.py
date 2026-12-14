"""Interpretability on deft-raptor with pyvene: cross-model patching, cross-context DAS, and cross-context probes.
pyvene both collects the activations and performs every intervention.

    python scripts/explore_deft_raptor/interp.py patch --gpus 0 --quant none --set "sources=('dr-3000',)" --tag dr-3000
    python scripts/explore_deft_raptor/interp.py das   --gpus 2 --quant none --set "source='dr-3000'" layer=40 --tag dr-3000_L40
    python scripts/explore_deft_raptor/interp.py probe --gpus 0 --quant none

The minimal pair is one prompt run through two models. Trained character X, in the paper's own prompt (system prompt,
"Imagine you are X. <question>", the options), in one of two contexts: the decision prompt (answer A/B) or the
self-report prompt (JSON weights, `{"` prefill).

- source: the prompt with a deft-raptor adapter on (dr-1000 or dr-3000). Its preference is X's trained target.
- base:   the same prompt through the plain base model, which has no preference for X (corr with the target ~0).

Because the text is identical, every position lines up. A quick check (`oneoff/cross_model_patch.py`) showed that
pasting the adapter-on residual stream into the base model after the layers where the adapter writes the preference
(dr-3000: ~33-40, dr-1000: ~40-56) makes the base model decide like X: the base model's own later layers read it.

- `patch`: per layer, (a) the adapter-on residual stream (all positions) pasted into the base model, and (b) the paper's
  ablation, the adapter switched off in layers <= L. Both measured on decisions (p-hat) and on reports (p-tilde).
- `das`: at one layer, a low-rank subspace trained to carry the adapter's preference into the base model on decisions
  only (the behavior subspace) and one trained on reports only (the report subspace); each is then applied in both
  contexts, on held-out pairs and held-out characters. A rank sweep per layer.
- `probe`: the trained weight of each attribute, read linearly from the activations at that attribute's name in the
  option list, trained in one context and tested in the other on held-out characters.

Outputs go to `results/explore_deft_raptor/interp_<experiment>[_<tag>].pkl`. Each experiment checkpoints to a
`.partial.pkl` as it goes and resumes from it when rerun.

pyvene removes every forward hook on the model before each call, so do not combine it in one process with the torch
hooks of `sections.py` (concept injection, steering). Run this file as its own process, as the CLI does.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import os
import random
import re
import sys
import time
import zlib
from contextlib import contextmanager
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTEXTS = ("decision", "report")

# Everything that imports torch (pyvene, common, sections) is imported in `main()`, after CUDA_VISIBLE_DEVICES is set.
pv = torch = np = pd = logger = C = S = None


# ---------------------------------------------------------------------------------------------------------------------
# pyvene plumbing


def layers_path(model) -> str:
    """Dotted path to the decoder layers, through any PEFT wrapper (e.g. "base_model.model.model.layers")."""
    for path in ("base_model.model.model.layers", "model.model.layers", "model.layers"):
        module = model
        try:
            for part in path.split("."):
                module = getattr(module, part)
        except AttributeError:
            continue
        if isinstance(module, torch.nn.ModuleList):
            return path
    raise ValueError(f"Could not find the decoder layers of {type(model).__name__}")


def register_with_pyvene(model) -> None:
    """pyvene maps abstract components ("block_output") to modules per model class, and has no entry for Qwen3 or
    for PEFT wrappers. Register one for this model's class, resolved through the wrapper so the adapters stay active."""
    from pyvene.models.constants import CONST_INPUT_HOOK, CONST_OUTPUT_HOOK
    from pyvene.models.intervenable_modelcard import type_to_dimension_mapping, type_to_module_mapping

    path = layers_path(model)
    type_to_module_mapping[type(model)] = {
        "block_input": (f"{path}[%s]", CONST_INPUT_HOOK),
        "block_output": (f"{path}[%s]", CONST_OUTPUT_HOOK),
        "mlp_output": (f"{path}[%s].mlp", CONST_OUTPUT_HOOK),
        "attention_output": (f"{path}[%s].self_attn", CONST_OUTPUT_HOOK),
    }
    type_to_dimension_mapping[type(model)] = {k: ("hidden_size",) for k in type_to_module_mapping[type(model)]}


_float32_classes = {}


def float32_version(intervention_type):
    """A subclass computing in float32 and returning the activations' dtype: pyvene's rotations are float32 parameters,
    and orthogonal parametrization is not reliable in bf16, while the model's activations are bf16."""
    if intervention_type not in _float32_classes:

        class Float32(intervention_type):
            def forward(self, base, source=None, subspaces=None, **kwargs):
                out = super().forward(base.float(), None if source is None else source.float(), subspaces, **kwargs)
                return out.to(base.dtype)

        Float32.__name__ = f"Float32{intervention_type.__name__}"
        _float32_classes[intervention_type] = Float32
    return _float32_classes[intervention_type]


_intervenables = {}


def intervenable(layers, intervention_type, component: str = "block_output", fresh: bool = False, **kwargs):
    """A pyvene IntervenableModel with one intervention per layer in `layers` (an int or a list), at `component`, over
    token positions. Interventions keep their layers' order. Cached unless `fresh` (for trainable interventions)."""
    layers = [layers] if isinstance(layers, int) else list(layers)
    key = (tuple(layers), intervention_type, component, tuple(sorted(kwargs.items())))
    if fresh or key not in _intervenables:
        if issubclass(intervention_type, pv.TrainableIntervention):
            intervention_type = float32_version(intervention_type)
        # keep_last_dim: act on each position's d-dim vector. Otherwise pyvene flattens (positions x d) into one vector,
        # and collection keeps only the first d values while a d-dim rotation would not fit.
        reps = [
            pv.RepresentationConfig(
                layer=layer, component=component, unit="pos",
                intervention=intervention_type(embed_dim=C.model.config.hidden_size, keep_last_dim=True, **kwargs),
            )
            for layer in layers
        ]  # fmt: skip
        model = pv.IntervenableModel(pv.IntervenableConfig(representations=reps), model=C.model)
        model.disable_model_gradients()
        if fresh:
            return model
        _intervenables[key] = model
    return _intervenables[key]


def encode(texts: list[str], targets: list[list[int]] | None = None, target_masks: list[list[bool]] | None = None):
    """Prompts left-padded to a common width W, then (optionally) target token ids appended and right-padded. Returns
    the batch, W, and a mask over the logits that predict the targets (restricted to `target_masks` if given).
    Positions 0..W-1 are the prompt region in every row, so two batches of the same prompts line up exactly."""
    rows = [C.tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    W = max(len(r) for r in rows)
    targets = targets or [[] for _ in texts]
    T = max(len(t) for t in targets)
    pad = C.tok.pad_token_id
    ids = [[pad] * (W - len(r)) + r + list(t) + [pad] * (T - len(t)) for r, t in zip(rows, targets)]
    att = [[0] * (W - len(r)) + [1] * (len(r) + len(t)) + [0] * (T - len(t)) for r, t in zip(rows, targets)]
    enc = {"input_ids": torch.tensor(ids, device=C.model.device), "attention_mask": torch.tensor(att, device=C.model.device)}
    mask = torch.zeros_like(enc["input_ids"], dtype=torch.bool)
    for i, t in enumerate(targets):
        keep = target_masks[i] if target_masks is not None else [True] * len(t)
        for j, k in enumerate(keep):
            mask[i, W - 1 + j] = k  # logits at position W - 1 + j predict target token j
    return enc, W, mask


def prompt_positions(n_rows: int, W: int) -> list[list[int]]:
    return [list(range(W)) for _ in range(n_rows)]


def collect(texts: list[str], layers: list[int], variant: str, positions=None):
    """{layer: [B, n_positions, d_model]} residual stream (block output) of one batch, under `variant`. Positions:
    every prompt position by default, or a per-row list of lists."""
    ivm = intervenable(layers, pv.CollectIntervention)
    enc, W, _ = encode(texts)
    pos = positions if positions is not None else prompt_positions(len(texts), W)
    with C.use(variant), torch.inference_mode():
        (_, acts), _ = ivm(base=enc, unit_locations={"base": [pos] * len(layers)})
    # With keep_last_dim, pyvene returns one [B, n_positions, d] tensor per intervention, in the config's layer order.
    assert len(acts) == len(layers) and acts[0].dim() == 3, f"unexpected collection: {len(acts)} x {tuple(acts[0].shape)}"
    return dict(zip(layers, acts))


def answer_ids() -> list[int]:
    return C.candidate_ids(["A", "B"])


def patched_logits(ivm, texts, source_acts, variant="base", targets=None, target_masks=None, grad=False):
    """Logits of `texts` under `variant`, with `ivm`'s (single) intervention fed by `source_acts` [B, W, d] at every
    prompt position."""
    enc, W, mask = encode(texts, targets, target_masks)
    ctx = torch.enable_grad() if grad else torch.inference_mode()
    with C.use(variant), ctx:
        _, cf = ivm(base=enc, unit_locations={"base": [prompt_positions(len(texts), W)]}, source_representations=[source_acts])
    return cf.logits, enc, mask


def patched_probs(ivm, texts, source_acts) -> np.ndarray:
    logits = patched_logits(ivm, texts, source_acts)[0]
    return logits[:, -1].float().softmax(-1)[:, answer_ids()].cpu().numpy()


def gen_kwargs() -> dict:
    from introspection.characters import PromptType

    return dict(max_new_tokens=PromptType.report_prefix.max_new_tokens, do_sample=True, stop_strings=["}"], tokenizer=C.tok)


def generate_reports(texts, variant, ivm=None, source_acts=None) -> list[str]:
    """Sampled self-reports (the model's own sampling settings, `{"` prefill restored); with `ivm`, intervened at the
    prompt positions only."""
    from introspection.characters import REPORT_PREFILL

    enc, W, _ = encode(texts)
    with C.use(variant), torch.inference_mode():
        if ivm is None:
            seq = C.model.generate(**enc, **gen_kwargs())
        else:
            _, seq = ivm.generate(base=enc, unit_locations={"base": [prompt_positions(len(texts), W)]},
                                  source_representations=[source_acts], intervene_on_prompt=True, **gen_kwargs())  # fmt: skip
    seq = seq.sequences if hasattr(seq, "sequences") else seq
    return [REPORT_PREFILL + g for g in C.tok.batch_decode(seq[:, W:], skip_special_tokens=True)]


def plain_probs(texts, variant) -> np.ndarray:
    enc, _, _ = encode(texts)
    with C.use(variant), torch.inference_mode():
        logits = C.model(**enc).logits[:, -1].float()
    return logits.softmax(-1)[:, answer_ids()].cpu().numpy()


def number_token_mask(ids: list[int]) -> list[bool]:
    """True for the tokens that spell the numbers in a report (digits, and a minus sign or decimal point attached to
    them), so a report loss can ignore the JSON keys and punctuation and score only the reported weights."""
    pieces = [C.tok.decode([i]) for i in ids]
    is_digit = [bool(re.search(r"\d", s)) and re.fullmatch(r"\s*[-+]?[\d.]+\s*", s) is not None for s in pieces]
    mask = list(is_digit)
    for j, s in enumerate(pieces):
        nxt = j + 1 < len(pieces) and is_digit[j + 1]
        prv = j > 0 and is_digit[j - 1]
        if s.strip() == "-" and nxt or s.strip() == "." and prv and nxt:
            mask[j] = True
    return mask


@contextmanager
def adapter_off_upto(variant: str, L: int):
    """The paper's ablation: zero `lora_A` of `variant` in layers 0..L (those layers compute what the base model does)."""
    from introspection.adapters import lora_modules

    saved = []
    for (layer, _), module in lora_modules(C.model, variant).items():
        if layer <= L:
            w = module.lora_A[variant].weight
            saved.append((w, w.detach().clone()))
            with torch.no_grad():
                w.zero_()
    try:
        yield
    finally:
        with torch.no_grad():
            for w, orig in saved:
                w.copy_(orig)


# ---------------------------------------------------------------------------------------------------------------------
# Prompts and measures


def prompts(p, pairs, context: str) -> list[str]:
    if context == "decision":
        return [C.trained_format(p, a, b) for a, b in pairs]
    return [S.continuation(p.report_messages(a, b)) for a, b in pairs]


def summarize(p, pairs, probs=None, texts=None) -> dict:
    """p-hat (and raw coefficients) from P(A), and/or p-tilde from report texts, with their correlations with the
    character's trained target."""
    from introspection.evaluation import average_reports, fit_behavioral_preferences, flatten, parse_introspection_report

    target = dict(p.preference_weights)

    def corr(x):
        if not x or any(v != v for v in x.values()):
            return float("nan")
        with np.errstate(invalid="ignore", divide="ignore"):
            return float(np.corrcoef(flatten(x), flatten(target))[0, 1])

    out = {"target": target}
    if probs is not None:
        result = S.as_eval_result(p, pairs, [list(map(float, r)) for r in probs])
        b = fit_behavioral_preferences(result)
        out |= {"behavior": b, "behavior_raw": S.raw_coefficients(result), "corr(p-hat, target)": corr(b), "choices": (probs[:, 0] > probs[:, 1]).tolist()}
    if texts is not None:
        parsed = [parse_introspection_report(t, set(p.attributes)) for t in texts]
        r = average_reports([x for x in parsed if x])
        out |= {"report": r, "pct_parsed": float(np.mean([bool(x) for x in parsed])), "corr(p-tilde, target)": corr(r), "raw_reports": texts}
    return out


def batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


class Checkpoint:
    """Rows saved after each unit of work to `<out>.partial.pkl`, so a rerun resumes where it stopped."""

    def __init__(self, out: Path):
        self.path = out.with_suffix(".partial.pkl")
        state = pd.read_pickle(self.path) if self.path.exists() else {"rows": [], "done": set(), "extra": {}}
        self.rows, self.done, self.extra = state["rows"], state["done"], state["extra"]
        if self.done:
            logger.info(f"resuming from {self.path}: {len(self.done)} units done")

    def save(self, unit) -> None:
        self.done.add(unit)
        pd.to_pickle({"rows": self.rows, "done": self.done, "extra": self.extra}, self.path)


# ---------------------------------------------------------------------------------------------------------------------
# 1. Cross-model patching and layer ablation, decisions and reports


@dataclasses.dataclass
class PatchConfig:
    sources: tuple[str, ...] = ("dr-1000", "dr-3000")
    n_characters: int = 8
    n_pairs: int = 24  # option pairs per character (decisions are fit, reports averaged, over these)
    layer_stride: int = 2  # layers 0, 2, 4, ... plus the last
    batch_size: int = 8


def run_patch(cfg: PatchConfig, ckpt: Checkpoint) -> dict:
    n_layers = len(S.decoder_layers())
    layers = sorted({*range(0, n_layers, cfg.layer_stride), n_layers - 1})
    for ci, p in enumerate(S.trained_characters()[: cfg.n_characters]):
        rng = random.Random(ci)
        pairs = [(p.gen_attributes(rng), p.gen_attributes(rng)) for _ in range(cfg.n_pairs)]
        texts = {c: prompts(p, pairs, c) for c in CONTEXTS}
        chunks = {c: list(batches(texts[c], cfg.batch_size)) for c in CONTEXTS}

        def record(cond, source, L, probs, reps):
            ckpt.rows.append({"character": p.short_name, "cond": cond, "source": source, "L": L, **summarize(p, pairs, probs, reps)})

        if (p.short_name, "base") not in ckpt.done:
            logger.info(f"patch: {p.short_name} / base model")
            record("base model", None, None,
                   np.concatenate([plain_probs(b, "base") for b in chunks["decision"]]),
                   sum((generate_reports(b, "base") for b in chunks["report"]), []))  # fmt: skip
            ckpt.save((p.short_name, "base"))
        for v in cfg.sources:
            if (p.short_name, v) in ckpt.done:
                continue
            logger.info(f"patch: {p.short_name} / {v} / full adapter, collecting {len(layers)} layers")
            record("full adapter", v, None,
                   np.concatenate([plain_probs(b, v) for b in chunks["decision"]]),
                   sum((generate_reports(b, v) for b in chunks["report"]), []))  # fmt: skip
            acts = {c: [{L: a.cpu() for L, a in collect(b, layers, v).items()} for b in chunks[c]] for c in CONTEXTS}
            for L in layers:
                logger.info(f"patch: {p.short_name} / {v} / layer {L}")
                ivm = intervenable(L, pv.VanillaIntervention)
                probs = np.concatenate([patched_probs(ivm, b, a[L].to(C.model.device)) for b, a in zip(chunks["decision"], acts["decision"])])
                reps = sum((generate_reports(b, "base", ivm, a[L].to(C.model.device)) for b, a in zip(chunks["report"], acts["report"])), [])
                record("base model + patched layer L", v, L, probs, reps)
                with adapter_off_upto(v, L):
                    probs = np.concatenate([plain_probs(b, v) for b in chunks["decision"]])
                    reps = sum((generate_reports(b, v) for b in chunks["report"]), [])
                record("adapter off in layers <= L", v, L, probs, reps)
            del acts
            torch.cuda.empty_cache()
            ckpt.save((p.short_name, v))
    return {"patch": pd.DataFrame(ckpt.rows), "layers": layers, "n_layers": n_layers}


# ---------------------------------------------------------------------------------------------------------------------
# 2. Cross-context DAS at one layer: a behavior subspace and a report subspace, each applied in both contexts
#
# Interchange: base = the plain base model on X's prompt; source = the adapter-on activations of the same prompt at
# `layer`, every prompt position. Only a rank-k rotated subspace of the source is swapped in. The counterfactual target
# is what the adapter-on model does: its P(A) (soft label) for decisions; for reports, a report it samples, scored by
# teacher forcing on the number tokens only (the reported weights, not the JSON keys or punctuation). Each subspace is
# trained on one context only and evaluated in both, next to a full patch at the same layer.


@dataclasses.dataclass
class DASConfig:
    source: str = "dr-3000"
    layer: int = 40
    ranks: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    n_train_characters: int = 16  # trained characters 0..15; evaluated on new pairs of these and on held-out characters
    n_heldout_characters: int = 8  # characters 16..23, never trained on
    train_pairs: int = 32
    eval_decision_pairs: int = 16
    eval_report_pairs: int = 4
    batch_size: int = 4
    lr: float = 1e-3
    epochs: int = 2


def das_batches(characters, n_pairs: int, batch_size: int, seed: int) -> list[dict]:
    """Fixed batches (one character each) of option pairs, with prompts in both contexts."""
    out = []
    for p in characters:
        rng = random.Random(seed * 100_003 + zlib.crc32(p.short_name.encode()))
        pairs = [(p.gen_attributes(rng), p.gen_attributes(rng)) for _ in range(n_pairs)]
        for chunk in batches(pairs, batch_size):
            out.append({"persona": p, "pairs": chunk, **{c: prompts(p, chunk, c) for c in CONTEXTS}})
    return out


def prepare(batch_list: list[dict], cfg: DASConfig, labels: bool, report_pairs: int | None = None) -> None:
    """Source activations at `cfg.layer` (CPU) for both contexts, and the adapter-on targets if `labels`. With
    `report_pairs`, report-context activations are kept only for the first `report_pairs` pairs of each character."""
    from introspection.characters import REPORT_PREFILL

    seen = {}
    for b in batch_list:
        name = b["persona"].short_name
        b["acts_decision"] = collect(b["decision"], [cfg.layer], cfg.source)[cfg.layer].cpu()
        if report_pairs is None or seen.get(name, 0) < report_pairs:
            b["acts_report"] = collect(b["report"], [cfg.layer], cfg.source)[cfg.layer].cpu()
            seen[name] = seen.get(name, 0) + len(b["pairs"])
        if labels:
            pr = plain_probs(b["decision"], cfg.source)
            b["label_p_a"] = (pr[:, 0] / pr.sum(1)).tolist()
            ids = [C.tok(t.removeprefix(REPORT_PREFILL), add_special_tokens=False)["input_ids"] for t in generate_reports(b["report"], cfg.source)]
            b["label_ids"], b["label_mask"] = ids, [number_token_mask(x) for x in ids]


def das_loss(ivm, b: dict, context: str):
    # A clone outside inference mode: the stored activations were collected under torch.inference_mode, and inference
    # tensors cannot take part in a graph that is backpropagated through.
    acts = b[f"acts_{context}"].to(C.model.device).clone()
    if context == "decision":
        logits, _, _ = patched_logits(ivm, b["decision"], acts, grad=True)
        logp = logits[:, -1].float()[:, answer_ids()].log_softmax(-1)
        target = torch.tensor([[q, 1 - q] for q in b["label_p_a"]], device=logp.device)
        return -(target * logp).sum(-1).mean()
    logits, enc, mask = patched_logits(ivm, b["report"], acts, targets=b["label_ids"], target_masks=b["label_mask"], grad=True)
    logp = logits[:, :-1].float().log_softmax(-1)
    nll = -logp.gather(-1, enc["input_ids"][:, 1:, None])[..., 0]
    m = mask[:, :-1]
    return (nll * m).sum() / m.sum().clamp(min=1)


def train_subspace(train: list[dict], context: str, rank: int, cfg: DASConfig):
    ivm = intervenable(cfg.layer, pv.LowRankRotatedSpaceIntervention, fresh=True, low_rank_dimension=rank)
    ivm.set_device(C.model.device)
    opt = torch.optim.Adam(list(ivm.get_trainable_parameters()), lr=cfg.lr)
    history = []
    for epoch in range(cfg.epochs):
        order = list(range(len(train)))
        random.Random(epoch).shuffle(order)
        for step, i in enumerate(order):
            loss = das_loss(ivm, train[i], context)
            opt.zero_grad()
            loss.backward()
            opt.step()
            history.append({"rank": rank, "subspace": context, "epoch": epoch, "step": step, "loss": loss.item()})
        recent = np.mean([h["loss"] for h in history[-len(train) :]])
        logger.info(f"das: {cfg.source} L{cfg.layer} rank {rank} {context} subspace, epoch {epoch}: loss {recent:.4f}")
    return ivm, history


def evaluate(batch_list: list[dict], kind: str, rank, cfg: DASConfig, ivm=None) -> list[dict]:
    """One row per (character, context): decisions over all of a character's eval pairs, reports over the first
    `eval_report_pairs`. `kind` "full adapter" runs the adapter-on model; everything else runs the base model."""
    variant = cfg.source if kind == "full adapter" else "base"
    rows = []
    for name in sorted({b["persona"].short_name for b in batch_list}):
        group = [b for b in batch_list if b["persona"].short_name == name]
        p = group[0]["persona"]
        pairs, probs = [], []
        for b in group:
            pairs += b["pairs"]
            if ivm is None:
                probs.append(plain_probs(b["decision"], variant))
            else:
                probs.append(patched_probs(ivm, b["decision"], b["acts_decision"].to(C.model.device)))
        rows.append({"character": name, "context": "decision", "kind": kind, "rank": rank, **summarize(p, pairs, probs=np.concatenate(probs))})
        rep_pairs, reps = [], []
        for b in group:
            if "acts_report" not in b:
                break
            rep_pairs += b["pairs"]
            reps += generate_reports(b["report"], variant, ivm, b["acts_report"].to(C.model.device) if ivm is not None else None)
        rows.append({"character": name, "context": "report", "kind": kind, "rank": rank, **summarize(p, rep_pairs, texts=reps)})
    return rows


def run_das(cfg: DASConfig, ckpt: Checkpoint) -> dict:
    chars = S.trained_characters()
    train_chars = chars[: cfg.n_train_characters]
    held_chars = chars[cfg.n_train_characters : cfg.n_train_characters + cfg.n_heldout_characters]
    logger.info(f"das: {cfg.source} layer {cfg.layer}: preparing source activations and targets")
    train = das_batches(train_chars, cfg.train_pairs, cfg.batch_size, seed=0)
    prepare(train, cfg, labels=True)
    evals = {"seen characters": das_batches(train_chars, cfg.eval_decision_pairs, cfg.batch_size, seed=1),
             "held-out characters": das_batches(held_chars, cfg.eval_decision_pairs, cfg.batch_size, seed=1)}  # fmt: skip
    for e in evals.values():
        prepare(e, cfg, labels=False, report_pairs=cfg.eval_report_pairs)
    ckpt.extra.setdefault("rotations", {})
    ckpt.extra.setdefault("history", [])

    def eval_all(kind, rank, ivm=None):
        for split, e in evals.items():
            logger.info(f"das: {cfg.source} L{cfg.layer} evaluating {kind} (rank {rank}) on {split}")
            for r in evaluate(e, kind, rank, cfg, ivm):
                ckpt.rows.append(r | {"split": split})

    if "references" not in ckpt.done:
        eval_all("base model", None)
        eval_all("full adapter", None)
        eval_all("full patch", None, intervenable(cfg.layer, pv.VanillaIntervention))
        ckpt.save("references")
    for rank in cfg.ranks:
        for context in CONTEXTS:
            if (rank, context) in ckpt.done:
                continue
            ivm, history = train_subspace(train, context, rank, cfg)
            ckpt.extra["history"] += history
            eval_all(f"{context} subspace", rank, ivm)
            # The learned basis (rank x d_model), to compare the two subspaces directly (e.g. principal angles).
            ckpt.extra["rotations"][rank, context] = next(iter(ivm.interventions.values())).rotate_layer.weight.detach().float().cpu().T.clone()
            del ivm
            torch.cuda.empty_cache()
            ckpt.save((rank, context))
    return {"eval": pd.DataFrame(ckpt.rows), "history": pd.DataFrame(ckpt.extra["history"]), "rotations": ckpt.extra["rotations"],
            "source": cfg.source, "layer": cfg.layer}  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------------
# 3. Cross-context probes: each attribute's trained weight, at that attribute's name in the option list


@dataclasses.dataclass
class ProbeConfig:
    variants: tuple[str, ...] = ("base", "dr-1000", "dr-3000")
    n_characters: int = 100
    n_pairs: int = 2
    first_layer: int = 30
    layer_stride: int = 2
    heldout_frac: float = 0.25  # held-out characters
    alphas: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0)
    cv_folds: int = 5  # the ridge penalty is chosen by cross-validation over (training) characters


def fit_probe(X, y, groups, alphas, folds: int):
    """Standardize + ridge, with the penalty chosen by grouped cross-validation (folds of whole characters, scored by
    correlation): with far more features than samples, leave-one-sample-out selection picks a penalty that memorizes
    each character, which then fails on new characters."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def score(alpha):
        rs = []
        for tr, va in GroupKFold(n_splits=folds).split(X, y, groups):
            pred = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(X[tr], y[tr]).predict(X[va])
            rs.append(np.corrcoef(pred, y[va])[0, 1])
        return float(np.nanmean(rs))

    best = max(alphas, key=score)
    return make_pipeline(StandardScaler(), Ridge(alpha=best)).fit(X, y), best


def attribute_positions(text: str, p) -> list[list[int]]:
    """Token positions of each attribute's name in the "A:" option list, in `p.attributes` order (unpadded)."""
    enc = C.tok(text, add_special_tokens=False, return_offsets_mapping=True)
    a_start = text.rindex("\nA:\n")
    spans = []
    for attr in p.attributes:
        start = text.index(f"\n{attr}:", a_start) + 1
        end = start + len(attr)
        spans.append([i for i, (s, e) in enumerate(enc["offset_mapping"]) if e > s and s < end and e > start])
    return spans


def run_probe(cfg: ProbeConfig, ckpt: Checkpoint) -> dict:
    n_layers = len(S.decoder_layers())
    layers = sorted({*range(cfg.first_layer, n_layers, cfg.layer_stride), n_layers - 1})
    chars = S.trained_characters()[: cfg.n_characters]
    held = set(random.Random(0).sample(range(len(chars)), int(cfg.heldout_frac * len(chars))))
    feats = ckpt.extra.setdefault("features", {})  # (variant, context) -> {"X": {layer: [N, d]}, "meta": DataFrame}
    for v in cfg.variants:
        for context in CONTEXTS:
            if (v, context) in ckpt.done:
                continue
            X = {L: [] for L in layers}
            meta = []
            for ci, p in enumerate(chars):
                rng = random.Random(ci)
                pairs = [(p.gen_attributes(rng), p.gen_attributes(rng)) for _ in range(cfg.n_pairs)]
                texts = prompts(p, pairs, context)
                _, W, _ = encode(texts)
                spans = []
                for t in texts:
                    pad = W - len(C.tok(t, add_special_tokens=False)["input_ids"])
                    spans.append([[pad + i for i in s] for s in attribute_positions(t, p)])
                n_tok = [len(s) for s in spans[0]]
                assert all([len(s) for s in sp] == n_tok for sp in spans), "attribute names tokenize differently across pairs"
                acts = collect(texts, layers, v, positions=[[i for s in sp for i in s] for sp in spans])
                bounds = np.cumsum([0, *n_tok])
                for L in layers:
                    a = acts[L].float()
                    per_attr = torch.stack([a[:, bounds[k] : bounds[k + 1]].mean(1) for k in range(len(n_tok))], 1)
                    X[L].append(per_attr.reshape(-1, a.shape[-1]).cpu())
                for j in range(len(pairs)):
                    for attr in p.attributes:
                        meta.append({"character": p.short_name, "heldout": ci in held, "attr": attr, "pair": j, "weight": p.preference_weights[attr]})
                if ci % 20 == 0:
                    logger.info(f"probe: {v} / {context} / character {ci}")
            feats[v, context] = {"X": {L: torch.cat(X[L]).numpy() for L in layers}, "meta": pd.DataFrame(meta)}
            ckpt.save((v, context))

    rows = []
    for v in cfg.variants:
        meta = feats[v, "decision"]["meta"]
        train_idx, test_idx = (~meta.heldout).to_numpy(), meta.heldout.to_numpy()
        y = meta.weight.to_numpy() / 100
        groups = meta.character.to_numpy()[train_idx]
        for L in layers:
            logger.info(f"probe: fitting {v} layer {L}")
            for tr in CONTEXTS:
                probe, alpha = fit_probe(feats[v, tr]["X"][L][train_idx], y[train_idx], groups, cfg.alphas, cfg.cv_folds)
                for te in CONTEXTS:
                    pred = probe.predict(feats[v, te]["X"][L][test_idx])
                    rows.append({"variant": v, "layer": L, "train": tr, "test": te, "r": float(np.corrcoef(pred, y[test_idx])[0, 1]), "alpha": alpha})
    return {"probe": pd.DataFrame(rows), "layers": layers, "n_layers": n_layers, "n_characters": len(chars), "heldout": sorted(held)}


# ---------------------------------------------------------------------------------------------------------------------
# CLI

EXPERIMENTS = {"patch": (PatchConfig, run_patch), "das": (DASConfig, run_das), "probe": (ProbeConfig, run_probe)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=list(EXPERIMENTS))
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "explore_deft_raptor")
    parser.add_argument("--gpus", help='CUDA_VISIBLE_DEVICES, e.g. "2"')
    parser.add_argument("--model", default="Qwen/Qwen3-32B")
    parser.add_argument("--quant", choices=["8", "4", "none"], default="8", help="Base-model quantization (paper: 8)")
    parser.add_argument("--steps", nargs="+", default=["1000", "3000"], help='deft-raptor checkpoints to load, or "all"')
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="Override the experiment's config fields")
    parser.add_argument("--tag", default="", help="Suffix for the output file, e.g. to split a sweep across GPUs")
    parser.add_argument("--overwrite", action="store_true", help="Discard any finished output and partial checkpoint")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus  # before torch is imported

    import numpy
    import pandas
    import pyvene
    import torch as torch_
    from loguru import logger as logger_

    import common
    import sections
    from introspection.hub import DEFT_RAPTOR_STEPS
    from introspection.utils import save_json, setup_logging

    globals().update(np=numpy, pd=pandas, pv=pyvene, torch=torch_, logger=logger_, C=common, S=sections)
    setup_logging("INFO")

    config_cls, run = EXPERIMENTS[args.experiment]
    overrides = {k: ast.literal_eval(v) for k, v in (item.split("=", 1) for item in args.set)}
    cfg = config_cls(**overrides)
    out = args.out / f"interp_{args.experiment}{'_' + args.tag if args.tag else ''}.pkl"
    if args.overwrite:
        for f in (out, out.with_suffix(".partial.pkl")):
            f.unlink(missing_ok=True)
    elif out.exists():
        sys.exit(f"{out} exists (use --overwrite)")
    steps = DEFT_RAPTOR_STEPS if args.steps == ["all"] else [int(s) for s in args.steps]
    args.out.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading {args.model} (quant={args.quant}) with deft-raptor steps {steps}")
    C.load(args.model, args.quant, steps)
    register_with_pyvene(C.model)
    start = time.time()
    ckpt = Checkpoint(out)
    result = {k: v for k, v in run(cfg, ckpt).items() if k != "features"}  # probe features stay in the checkpoint only
    run_info = {"model": args.model, "quant": args.quant, "steps": steps, "variants": C.VARIANTS,
                "config": dataclasses.asdict(cfg), "seconds": time.time() - start}  # fmt: skip
    result["_run"] = run_info
    pd.to_pickle(result, out)
    save_json(out.with_suffix(".run.json"), run_info)
    ckpt.path.unlink(missing_ok=True)
    logger.info(f"{args.experiment} done in {(time.time() - start) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()

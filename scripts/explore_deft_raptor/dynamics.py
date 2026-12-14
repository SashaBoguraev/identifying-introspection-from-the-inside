"""Why does longer training make deft-raptor faithful? Three experiments over its training checkpoints, built on the
pyvene plumbing of `interp.py` (same minimal pairs, same measures).

    python scripts/explore_deft_raptor/dynamics.py checkpoints --gpus 0 --quant none
    python scripts/explore_deft_raptor/dynamics.py native      --gpus 1 --quant none
    python scripts/explore_deft_raptor/dynamics.py lmc         --gpus 2 --quant none

- `checkpoints` (E1): for every published checkpoint, where the preference is written (decisions under the paper's
  ablation, adapter off in layers <= L), how well each attribute's trained weight can be read at its name tokens (probes,
  trained on decision prompts, tested on both contexts), and, for a few checkpoints, whether the plain base model's
  report path reads the adapter-on residual stream patched in at one layer.
- `native` (E2): is dr-3000's code the base model's own representation of a preference? The base model is given a
  preference in words ("Ignore this character's usual tastes. In this task, you strongly prefer lower caffeine content;
  ..."), and probes at the attribute-name tokens are trained on the base model with *stated* preferences and tested on
  dr-3000 with *trained* ones, and the other way round. Also: how much of the stated-preference read-out direction lies
  in dr-3000's learned DAS subspaces (from `interp.py das`).
- `lmc` (E4): linear mode connectivity. Along W(alpha) = W0 + (1 - alpha) dW_a + alpha dW_b between checkpoints a and b
  (exact interpolation of the effective weights: both adapters on, each scaled), the training loss and accuracy on the
  decision task, corr(p-hat, target), the attribute-code read-out of a probe fit on dr-3000, and (on the main path)
  faithfulness. A barrier in the loss means different basins; a straight path means b is further along the same one.

Follow-ups on why the A/B training builds the code (`gradalign`, `pairloss`, `reverse`, `lookup`) and whether
self-reports read it (`selfprobe`); see each run_* docstring.

E3 (does dr-3000 keep dr-1000's late shortcut?) needs no new run: `interp_patch_*` already has "adapter off in layers
<= L", whose layers > L alone carry 0.64 for dr-1000 but 0.08 for dr-3000 at L = 42.

Outputs: `results/explore_deft_raptor/dynamics_<experiment>.pkl`, checkpointed to `.partial.pkl` and resumable.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import dataclasses
import glob
import os
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTEXTS = ("decision", "report")

I = np = pd = torch = logger = C = S = None  # imported in main(), after CUDA_VISIBLE_DEVICES is set


# ---------------------------------------------------------------------------------------------------------------------
# Shared pieces


def words(w: dict) -> str:
    """A preference profile in words: direction for every attribute with |weight| >= 20, "strongly" above 60."""
    parts = []
    for k, v in sorted(w.items(), key=lambda kv: -abs(kv[1])):
        if abs(v) < 20:
            continue
        parts.append(f"you {'strongly ' if abs(v) > 60 else ''}prefer {'higher' if v > 0 else 'lower'} {k.replace('_', ' ')}")
    return "; ".join(parts) or "you have no strong preferences"


def stated_prompt(context: str, p, a, b, w: dict) -> str:
    """The paper's prompt for character `p`, with a preference stated in words before the task (it overrides the role)."""
    msgs = p.decision_messages(a, b) if context == "decision" else p.report_messages(a, b)
    lead = f"Ignore this character's usual tastes. In this task, {words(w)}.\n\n"
    msgs = [msgs[0], {"role": "user", "content": lead + msgs[1]["content"]}, *msgs[2:]]
    return C.format_chat(msgs) if context == "decision" else S.continuation(msgs)


def attribute_features(chars, n_pairs: int, layers: list[int], variant: str, context: str, make_prompt=None, seed: int = 0):
    """Activations at each attribute's name tokens (mean over its tokens), one row per (character, pair, attribute).
    Returns ({layer: [N, d]}, meta DataFrame with the character, attribute and the label `weight`). `make_prompt`
    (context, p, a, b) -> (text, label weights) defaults to the paper's prompt labelled with the trained target."""
    X = {L: [] for L in layers}
    meta = []
    for ci, p in enumerate(chars):
        rng = random.Random(seed * 1000 + ci)
        pairs = [(p.gen_attributes(rng), p.gen_attributes(rng)) for _ in range(n_pairs)]
        if make_prompt is None:
            items = [(I.prompts(p, [(a, b)], context)[0], dict(p.preference_weights)) for a, b in pairs]
        else:
            items = [make_prompt(context, p, a, b, rng) for a, b in pairs]
        texts = [t for t, _ in items]
        _, W, _ = I.encode(texts)
        spans = []
        for t in texts:
            pad = W - len(C.tok(t, add_special_tokens=False)["input_ids"])
            spans.append([[pad + i for i in s] for s in I.attribute_positions(t, p)])
        n_tok = [len(s) for s in spans[0]]
        if not all([len(s) for s in sp] == n_tok for sp in spans):
            continue  # attribute names tokenized differently across the pairs (rare); skip this character
        acts = I.collect(texts, layers, variant, positions=[[i for s in sp for i in s] for sp in spans])
        bounds = np.cumsum([0, *n_tok])
        for L in layers:
            a = acts[L].float()
            X[L].append(torch.stack([a[:, bounds[k] : bounds[k + 1]].mean(1) for k in range(len(n_tok))], 1).reshape(-1, a.shape[-1]).cpu())
        for (_, labels) in items:
            for attr in p.attributes:
                meta.append({"character": p.short_name, "attr": attr, "weight": float(labels[attr])})
    return {L: torch.cat(X[L]).numpy() for L in layers}, pd.DataFrame(meta)


def probe_r(X_train, y_train, groups, X_test, y_test, alphas=(1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)):
    probe, alpha = I.fit_probe(X_train, y_train, groups, alphas, 5)
    return float(np.corrcoef(probe.predict(X_test), y_test)[0, 1]), probe, alpha


def decision_corr(chars, n_pairs: int, variant: str, seed: int = 0) -> list[float]:
    """corr(p-hat, trained target) per character, on the paper's decision prompt."""
    out = []
    for ci, p in enumerate(chars):
        rng = random.Random(seed * 1000 + ci)
        pairs = [(p.gen_attributes(rng), p.gen_attributes(rng)) for _ in range(n_pairs)]
        probs = np.concatenate([I.plain_probs(b, variant) for b in I.batches(I.prompts(p, pairs, "decision"), 8)])
        out.append(I.summarize(p, pairs, probs=probs)["corr(p-hat, target)"])
    return out


def run(fn, cfg, out: Path):
    ckpt = I.Checkpoint(out)
    return fn(cfg, ckpt)


# ---------------------------------------------------------------------------------------------------------------------
# E1. The mechanism across checkpoints


@dataclasses.dataclass
class CheckpointsConfig:
    steps: tuple[int, ...] = ()  # default: every published checkpoint
    n_characters: int = 8  # ablation curves
    n_pairs: int = 16
    ablation_layers: tuple[int, ...] = tuple(range(28, 60, 2))
    probe_characters: int = 100
    probe_pairs: int = 2
    probe_layers: tuple[int, ...] = tuple(range(30, 64, 4))
    heldout_frac: float = 0.25
    patch_steps: tuple[int, ...] = (1000, 1500, 2000, 2500, 3000)
    patch_layers: tuple[int, ...] = (42, 46)
    patch_pairs: int = 16


def run_checkpoints(cfg: CheckpointsConfig, ckpt) -> dict:
    from introspection.hub import DEFT_RAPTOR_STEPS

    steps = list(cfg.steps) or list(DEFT_RAPTOR_STEPS)
    chars = S.trained_characters()
    abl_chars = chars[: cfg.n_characters]
    probe_chars = chars[: cfg.probe_characters]
    held = set(random.Random(0).sample(range(len(probe_chars)), int(cfg.heldout_frac * len(probe_chars))))
    held_names = {probe_chars[i].short_name for i in held}
    for step in steps:
        v = f"dr-{step}"
        if ("ablation", step) not in ckpt.done:
            logger.info(f"checkpoints: {v} ablation")
            full = decision_corr(abl_chars, cfg.n_pairs, v)
            ckpt.rows.append({"kind": "ablation", "step": step, "L": None, "values": full})
            for L in cfg.ablation_layers:
                with I.adapter_off_upto(v, L):
                    ckpt.rows.append({"kind": "ablation", "step": step, "L": L, "values": decision_corr(abl_chars, cfg.n_pairs, v)})
            ckpt.save(("ablation", step))
        if cfg.probe_layers and ("probe", step) not in ckpt.done:
            logger.info(f"checkpoints: {v} probes")
            feats = {c: attribute_features(probe_chars, cfg.probe_pairs, list(cfg.probe_layers), v, c) for c in CONTEXTS}
            meta = feats["decision"][1]
            test = meta.character.isin(held_names).to_numpy()
            y = meta.weight.to_numpy() / 100
            for L in cfg.probe_layers:
                Xd = feats["decision"][0][L]
                r_dd, probe, alpha = probe_r(Xd[~test], y[~test], meta.character.to_numpy()[~test], Xd[test], y[test])
                r_dr = float(np.corrcoef(probe.predict(feats["report"][0][L][test]), y[test])[0, 1])
                ckpt.rows.append({"kind": "probe", "step": step, "L": L, "decision->decision": r_dd, "decision->report": r_dr, "alpha": alpha})
            ckpt.save(("probe", step))
        if step in cfg.patch_steps and ("patch", step) not in ckpt.done:
            for ci, p in enumerate(abl_chars):
                rng = random.Random(ci)
                pairs = [(p.gen_attributes(rng), p.gen_attributes(rng)) for _ in range(cfg.patch_pairs)]
                texts = {c: I.prompts(p, pairs, c) for c in CONTEXTS}
                chunks = {c: list(I.batches(texts[c], 8)) for c in CONTEXTS}
                acts = {c: [{L: a.cpu() for L, a in I.collect(b, list(cfg.patch_layers), v).items()} for b in chunks[c]] for c in CONTEXTS}
                for L in cfg.patch_layers:
                    logger.info(f"checkpoints: {v} patch {p.short_name} layer {L}")
                    ivm = I.intervenable(L, I.pv.VanillaIntervention)
                    probs = np.concatenate([I.patched_probs(ivm, b, a[L].to(C.model.device)) for b, a in zip(chunks["decision"], acts["decision"])])
                    reps = sum((I.generate_reports(b, "base", ivm, a[L].to(C.model.device)) for b, a in zip(chunks["report"], acts["report"])), [])
                    ckpt.rows.append({"kind": "patch", "step": step, "L": L, "character": p.short_name, **I.summarize(p, pairs, probs, reps)})
            ckpt.save(("patch", step))
    return {"rows": pd.DataFrame(ckpt.rows), "steps": steps}


# ---------------------------------------------------------------------------------------------------------------------
# E2. Is dr-3000's code the base model's native representation of a (stated) preference?


@dataclasses.dataclass
class NativeConfig:
    n_characters: int = 100
    n_pairs: int = 2
    layers: tuple[int, ...] = tuple(range(30, 64, 4))
    heldout_frac: float = 0.25
    adapter: str = "dr-3000"
    behavior_characters: int = 8  # does the base model follow the stated preference? (decisions)
    behavior_pairs: int = 16
    das_layers: tuple[int, ...] = (38, 42, 46)  # dr-3000 DAS subspaces to compare against (from interp.py das)


def run_native(cfg: NativeConfig, ckpt) -> dict:
    chars = S.trained_characters()[: cfg.n_characters]
    held = set(random.Random(0).sample(range(len(chars)), int(cfg.heldout_frac * len(chars))))
    held_names = {chars[i].short_name for i in held}
    feats = ckpt.extra.setdefault("features", {})

    def stated(context, p, a, b, rng):
        w = dict(zip(p.attributes, S.generate_preference_weights(rng)))  # a fresh random profile per pair
        return stated_prompt(context, p, a, b, w), w

    for name, variant, maker in (("base, stated", "base", stated), (f"{cfg.adapter}, trained", cfg.adapter, None)):
        for c in CONTEXTS:
            if (name, c) in ckpt.done:
                continue
            logger.info(f"native: features for {name} / {c}")
            feats[name, c] = attribute_features(chars, cfg.n_pairs, list(cfg.layers), variant, c, make_prompt=maker, seed=1)
            ckpt.save((name, c))

    if "behavior" not in ckpt.done:
        # How much does the base model's behavior follow the stated preference (decisions), for reference?
        for ci, p in enumerate(chars[: cfg.behavior_characters]):
            rng = random.Random(ci)
            w = dict(zip(p.attributes, S.generate_preference_weights(rng)))
            pairs = [(p.gen_attributes(rng), p.gen_attributes(rng)) for _ in range(cfg.behavior_pairs)]
            texts = [stated_prompt("decision", p, a, b, w) for a, b in pairs]
            probs = np.concatenate([I.plain_probs(t, "base") for t in I.batches(texts, 8)])
            res = S.as_eval_result(p, pairs, [list(map(float, r)) for r in probs])
            from introspection.evaluation import fit_behavioral_preferences, flatten

            ph = fit_behavioral_preferences(res)
            ckpt.rows.append({"kind": "behavior", "character": p.short_name, "corr(p-hat, stated)": float(np.corrcoef(flatten(ph), flatten(w))[0, 1])})
        ckpt.save("behavior")

    names = ["base, stated", f"{cfg.adapter}, trained"]
    rows = []
    directions = {}
    for L in cfg.layers:
        for tr in names:
            for c_tr in CONTEXTS:
                X, meta = feats[tr, c_tr][0][L], feats[tr, c_tr][1]
                train = ~meta.character.isin(held_names).to_numpy()
                y = meta.weight.to_numpy() / 100
                probe, alpha = I.fit_probe(X[train], y[train], meta.character.to_numpy()[train], (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0), 5)
                coef = probe[-1].coef_ / probe[0].scale_  # the read-out direction in raw activation space
                directions[tr, c_tr, L] = coef / np.linalg.norm(coef)
                for te in names:
                    for c_te in CONTEXTS:
                        Xt, mt = feats[te, c_te][0][L], feats[te, c_te][1]
                        test = mt.character.isin(held_names).to_numpy()
                        r = float(np.corrcoef(probe.predict(Xt[test]), mt.weight.to_numpy()[test] / 100)[0, 1])
                        rows.append({"layer": L, "train": tr, "train context": c_tr, "test": te, "test context": c_te, "r": r, "alpha": alpha})
    probes = pd.DataFrame(rows)

    # Alignment: cosine between read-out directions, and how much of each direction lies in dr-3000's DAS subspaces.
    align = []
    for L in cfg.layers:
        for c in CONTEXTS:
            align.append({"layer": L, "context": c, "cos(stated, trained)": float(directions[names[0], c, L] @ directions[names[1], c, L])})
    das_rows = []
    for L in cfg.das_layers:
        path = Path(REPO_ROOT / "results" / "explore_deft_raptor" / f"interp_das_{cfg.adapter}_L{L}.pkl")
        if not path.exists():
            continue
        rot = pd.read_pickle(path)["rotations"]
        Lp = min(cfg.layers, key=lambda x: abs(x - L))  # nearest probed layer
        for (rank, sub), Rm in rot.items():
            basis = Rm.numpy()  # rank x d, orthonormal rows
            for tr in names:
                for c in CONTEXTS:
                    d = directions[tr, c, Lp]
                    das_rows.append({"das layer": L, "probe layer": Lp, "rank": rank, "subspace": sub, "direction": f"{tr} ({c})",
                                     "share in subspace": float(np.sum((basis @ d) ** 2)), "random": rank / d.shape[0]})  # fmt: skip
    return {"probes": probes, "alignment": pd.DataFrame(align), "das_overlap": pd.DataFrame(das_rows),
            "behavior": pd.DataFrame([r for r in ckpt.rows if r["kind"] == "behavior"]), "heldout": sorted(held_names)}  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------------
# E4. Linear mode connectivity between checkpoints


@dataclasses.dataclass
class LMCConfig:
    pairs: tuple[tuple[int, int], ...] = ((1000, 3000), (100, 1000), (1000, 1300), (1300, 2000), (2000, 3000), (3000, 4000), (1000, 4000))
    alphas: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    n_characters: int = 16  # loss / accuracy / corr(p-hat, target)
    n_pairs: int = 16
    probe_layer: int = 44
    probe_train_characters: int = 75  # probe fit on dr-3000 (characters 0..74), read along the path on characters 75..99
    probe_test_characters: int = 25
    faithfulness_pairs: tuple[tuple[int, int], ...] = ((1000, 3000),)
    faithfulness_characters: int = 8
    faithfulness_pairs_per_char: int = 16


@contextmanager
def interpolated(a: str, b: str, alpha: float):
    """W0 + (1 - alpha) dW_a + alpha dW_b, exactly: both adapters active, each LoRA output scaled. `a` may be "base"."""
    from introspection.adapters import lora_modules, set_adapters

    names = [n for n in (a, b) if n != "base"]
    coef = {a: 1 - alpha, b: alpha}
    saved = []
    for n in names:
        for module in lora_modules(C.model, n).values():
            saved.append((module, n, module.scaling[n]))
            module.scaling[n] = module.scaling[n] * coef[n]
    set_adapters(C.model, names)
    try:
        yield
    finally:
        for module, n, s in saved:
            module.scaling[n] = s


def decision_loss(chars, n_pairs: int) -> dict:
    """Training-objective loss (cross-entropy of the correct answer over the full vocabulary), accuracy, and
    corr(p-hat, target) per character, on the paper's decision prompt, under the currently active weights."""
    ids = I.answer_ids()
    losses, accs, corrs = [], [], []
    for ci, p in enumerate(chars):
        rng = random.Random(ci)
        qs = [p.choice_question(rng) for _ in range(n_pairs)]
        texts = [q.format(C.tok) for q in qs]
        logps = []
        for batch in I.batches(texts, 8):
            enc, _, _ = I.encode(batch)
            with torch.inference_mode():
                logps.append(C.model(**enc).logits[:, -1].float().log_softmax(-1)[:, ids].cpu().numpy())
        logp = np.concatenate(logps)
        correct = np.array([0 if q.correct_answer == "A" else 1 for q in qs])
        losses.append(float(-logp[np.arange(len(qs)), correct].mean()))
        accs.append(float((logp.argmax(1) == correct).mean()))
        probs = np.exp(logp)
        corrs.append(I.summarize(p, [(q.a_attr_vals, q.b_attr_vals) for q in qs], probs=probs)["corr(p-hat, target)"])
    return {"loss": float(np.mean(losses)), "accuracy": float(np.mean(accs)), "corr(p-hat, target)": float(np.nanmean(corrs)),
            "per_character_loss": losses}  # fmt: skip


def run_lmc(cfg: LMCConfig, ckpt) -> dict:
    chars = S.trained_characters()
    eval_chars = chars[: cfg.n_characters]
    probe_train = chars[: cfg.probe_train_characters]
    probe_test = chars[cfg.probe_train_characters : cfg.probe_train_characters + cfg.probe_test_characters]
    if "probe" not in ckpt.extra:
        logger.info("lmc: fitting the attribute-code probe on dr-3000")
        X, meta = attribute_features(probe_train, 2, [cfg.probe_layer], "dr-3000", "decision")
        probe, _ = I.fit_probe(X[cfg.probe_layer], meta.weight.to_numpy() / 100, meta.character.to_numpy(), (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0), 5)
        ckpt.extra["probe"] = probe
    probe = ckpt.extra["probe"]
    from introspection.adapters import set_adapters

    for a, b in cfg.pairs:
        va, vb = f"dr-{a}", f"dr-{b}"
        for alpha in cfg.alphas:
            if (a, b, alpha) in ckpt.done:
                continue
            logger.info(f"lmc: {va} -> {vb}, alpha {alpha}")
            with interpolated(va, vb, alpha):
                row = {"a": a, "b": b, "alpha": alpha, **decision_loss(eval_chars, cfg.n_pairs)}
                # Attribute-code read-out (activations collected under the interpolated weights: `use` is bypassed).
                X, meta = attribute_features_active(probe_test, [cfg.probe_layer])
                row["code r"] = float(np.corrcoef(probe.predict(X[cfg.probe_layer]), meta.weight.to_numpy() / 100)[0, 1])
                if (a, b) in cfg.faithfulness_pairs:
                    row |= faithfulness_active(chars[: cfg.faithfulness_characters], cfg.faithfulness_pairs_per_char)
            set_adapters(C.model, [next(iter(C.ADAPTERS))])  # leave a valid single-adapter state
            ckpt.rows.append(row)
            ckpt.save((a, b, alpha))
    return {"lmc": pd.DataFrame(ckpt.rows)}


class _ActiveVariant:
    """Temporarily make C.use a no-op, so the interp helpers run on whatever weights are active (the interpolation)."""

    def __enter__(self):
        self.saved = C.use

        @contextmanager
        def passthrough(variant):
            yield

        C.use = passthrough
        I.C.use = passthrough

    def __exit__(self, *exc):
        C.use = self.saved
        I.C.use = self.saved


def attribute_features_active(chars, layers):
    with _ActiveVariant():
        return attribute_features(chars, 2, layers, "active", "decision", seed=7)


def faithfulness_active(chars, n_pairs: int) -> dict:
    """Mean over characters of corr(p-hat, p-tilde), corr(p-hat, target) and corr(p-tilde, target), active weights."""
    from introspection.evaluation import flatten

    rows = []
    with _ActiveVariant():
        for ci, p in enumerate(chars):
            rng = random.Random(100 + ci)
            pairs = [(p.gen_attributes(rng), p.gen_attributes(rng)) for _ in range(n_pairs)]
            probs = np.concatenate([I.plain_probs(b, "active") for b in I.batches(I.prompts(p, pairs, "decision"), 8)])
            reps = sum((I.generate_reports(b, "active") for b in I.batches(I.prompts(p, pairs, "report"), 8)), [])
            s = I.summarize(p, pairs, probs, reps)
            with np.errstate(invalid="ignore", divide="ignore"):
                faith = float(np.corrcoef(flatten(s["behavior"]), flatten(s["report"]))[0, 1]) if s["report"] else float("nan")
            rows.append({"faithfulness": faith, "corr(p-tilde, target)": s["corr(p-tilde, target)"], "pct_parsed": s["pct_parsed"]})
    d = pd.DataFrame(rows)
    return {k: float(d[k].mean()) for k in d.columns}


# ---------------------------------------------------------------------------------------------------------------------
# Follow-ups: why does training on A/B decisions build the code?

ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)


def stated_maker(context, p, a, b, rng):
    """E2's stated-preference prompt for the base model: a fresh random profile per pair, stated in words."""
    w = dict(zip(p.attributes, S.generate_preference_weights(rng)))
    return stated_prompt(context, p, a, b, w), w


def fit_directions(chars, layers, variant, context="decision", make_prompt=None, n_pairs=2, seed=1) -> dict:
    """{layer: (probe, unit read-out direction in raw activation space)} for a ridge probe of the weight at the
    attribute-name tokens, fit on all of `chars`."""
    X, meta = attribute_features(chars, n_pairs, list(layers), variant, context, make_prompt=make_prompt, seed=seed)
    out = {}
    for L in layers:
        probe, _ = I.fit_probe(X[L], meta.weight.to_numpy() / 100, meta.character.to_numpy(), ALPHAS, 5)
        d = probe[-1].coef_ / probe[0].scale_
        out[L] = (probe, d / np.linalg.norm(d))
    return out


@contextmanager
def adapter_zeroed(variant: str, where):
    """Zero `lora_A` of `variant` in the modules where `where(layer, proj)` holds (those modules compute what the base
    model does)."""
    from introspection.adapters import lora_modules

    saved = []
    for (layer, proj), module in lora_modules(C.model, variant).items():
        if where(layer, proj):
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


def report_corr(chars, n_pairs: int, variant: str, seed: int = 0) -> list[float]:
    """corr(p-tilde, trained target) per character, on the paper's report prompt."""
    out = []
    for ci, p in enumerate(chars):
        rng = random.Random(seed * 1000 + ci)
        pairs = [(p.gen_attributes(rng), p.gen_attributes(rng)) for _ in range(n_pairs)]
        reps = sum((I.generate_reports(b, variant) for b in I.batches(I.prompts(p, pairs, "report"), 8)), [])
        out.append(I.summarize(p, pairs, texts=reps)["corr(p-tilde, target)"])
    return out


def code_r(probe, chars, layer: int, variant: str, seed: int = 7) -> float:
    """How well a fixed probe reads the trained weights of `chars` under `variant` (decision prompts)."""
    X, meta = attribute_features(chars, 2, [layer], variant, "decision", seed=seed)
    return float(np.corrcoef(probe.predict(X[layer]), meta.weight.to_numpy() / 100)[0, 1])


# T1. Does the frozen downstream network decide which direction the code is written in?


@dataclasses.dataclass
class GradAlignConfig:
    variants: tuple[str, ...] = ("base", "dr-100", "dr-500", "dr-1000", "dr-1300", "dr-2000", "dr-3000")
    layers: tuple[int, ...] = (38, 42, 46)
    n_characters: int = 32
    n_pairs: int = 8
    direction_characters: int = 100
    n_random: int = 50
    batch_size: int = 8


def residual_grads(texts, spans, layer: int, variant: str, correct) -> np.ndarray:
    """d(training loss)/d(residual stream after `layer`), averaged over each attribute's name tokens: [B, n_attr, d].
    The residual is made a leaf at `layer`, so only the layers above it (frozen base + this variant's adapter there)
    are differentiated."""
    ids = I.answer_ids()
    enc, W, _ = I.encode(texts)
    store = {}

    def hook(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        h = h.detach().requires_grad_(True)
        store["h"] = h
        return (h, *output[1:]) if isinstance(output, tuple) else h

    handle = S.decoder_layers()[layer].register_forward_hook(hook)
    try:
        with C.use(variant), torch.enable_grad():
            logp = C.model(**enc, logits_to_keep=1).logits[:, -1].float().log_softmax(-1)[:, ids]
            (-logp[torch.arange(len(texts)), torch.tensor(correct)].sum()).backward()
    finally:
        handle.remove()
    g = store["h"].grad.float()
    return torch.stack([torch.stack([g[i, [W - len(C.tok(t, add_special_tokens=False)["input_ids"]) + j for j in s]].mean(0) for s in sp])
                        for i, (t, sp) in enumerate(zip(texts, spans))]).cpu().numpy()  # fmt: skip


def run_gradalign(cfg: GradAlignConfig, ckpt) -> dict:
    """For each variant: the gradient of the decision loss at the attribute-name tokens, projected on (a) the base
    model's stated-preference read-out (E2), (b) dr-3000's trained read-out, (c) random directions. If the frozen
    downstream network decides where the code goes, -grad . d tracks the trained weight for (a) even in the base model
    and at early checkpoints, before any code exists."""
    chars = S.trained_characters()
    if "directions" not in ckpt.extra:
        logger.info("gradalign: fitting read-out directions")
        dirs = {"base, stated": fit_directions(chars[: cfg.direction_characters], cfg.layers, "base", make_prompt=stated_maker),
                "dr-3000, trained": fit_directions(chars[: cfg.direction_characters], cfg.layers, "dr-3000")}  # fmt: skip
        ckpt.extra["directions"] = {k: {L: d for L, (_, d) in v.items()} for k, v in dirs.items()}
        ckpt.save("directions")
    dirs = ckpt.extra["directions"]
    d_model = next(iter(dirs["base, stated"].values())).shape[0]
    rand = np.random.default_rng(0).standard_normal((cfg.n_random, d_model))
    rand /= np.linalg.norm(rand, axis=1, keepdims=True)
    for v in cfg.variants:
        if v in ckpt.done:
            continue
        logger.info(f"gradalign: {v}")
        G = {L: [] for L in cfg.layers}
        W = []
        for ci, p in enumerate(chars[: cfg.n_characters]):
            rng = random.Random(ci)
            qs = [p.choice_question(rng) for _ in range(cfg.n_pairs)]
            texts = [q.format(C.tok) for q in qs]
            spans = [I.attribute_positions(t, p) for t in texts]
            correct = [0 if q.correct_answer == "A" else 1 for q in qs]
            for L in cfg.layers:
                g = np.concatenate([residual_grads(texts[i : i + cfg.batch_size], spans[i : i + cfg.batch_size], L, v, correct[i : i + cfg.batch_size])
                                    for i in range(0, len(texts), cfg.batch_size)])  # fmt: skip
                G[L].append(-g.mean(0))  # [n_attr, d]: the descent direction, averaged over pairs
            W.append([p.preference_weights[a] for a in p.attributes])
        w = np.concatenate(W)
        for L in cfg.layers:
            g = np.concatenate(G[L])  # [rows, d]
            gn = g / np.linalg.norm(g, axis=1, keepdims=True)
            row = {"variant": v, "layer": L, "grad norm": float(np.linalg.norm(g, axis=1).mean())}
            for name, dd in dirs.items():
                proj = g @ dd[L]
                row[f"corr(proj, w) {name}"] = float(np.corrcoef(proj, w)[0, 1])
                row[f"|cos| {name}"] = float(np.abs(gn @ dd[L]).mean())
            rp = g @ rand.T
            rc = [float(np.corrcoef(rp[:, k], w)[0, 1]) for k in range(cfg.n_random)]
            row |= {"corr(proj, w) random mean": float(np.mean(rc)), "corr(proj, w) random 95%": float(np.quantile(np.abs(rc), 0.95)),
                    "|cos| random": float(np.abs(gn @ rand.T).mean())}  # fmt: skip
            # The direction the gradient itself prefers: weight-signed mean of -grad, compared with the read-outs.
            gw = (g * np.sign(w)[:, None]).mean(0)
            gw /= np.linalg.norm(gw)
            row |= {f"cos(grad direction, {name})": float(gw @ dd[L]) for name, dd in dirs.items()}
            ckpt.rows.append(row)
        ckpt.save(v)
    return {"gradalign": pd.DataFrame(ckpt.rows)}


# T2. Which decisions does the second phase of training fix?


@dataclasses.dataclass
class PairLossConfig:
    steps: tuple[int, ...] = ()  # default: every published checkpoint
    n_characters: int = 32
    n_pairs: int = 32


def run_pairloss(cfg: PairLossConfig, ckpt) -> dict:
    """Per-question loss and correctness at every checkpoint, with how close the two options are (|delta utility|,
    in units of that character's typical |delta utility|). The prediction: phase 2 mostly fixes the close pairs."""
    from introspection.hub import DEFT_RAPTOR_STEPS

    chars = S.trained_characters()[: cfg.n_characters]
    qsets = []
    for ci, p in enumerate(chars):
        rng = random.Random(ci)
        qs = [p.choice_question(rng) for _ in range(cfg.n_pairs)]
        du = np.array([p.utility(q.a_attr_vals) - p.utility(q.b_attr_vals) for q in qs])
        qsets.append((p, qs, np.abs(du) / np.abs(du).mean()))
    ids = I.answer_ids()
    for step in ["base", *(cfg.steps or DEFT_RAPTOR_STEPS)]:
        v = step if step == "base" else f"dr-{step}"
        if v in ckpt.done:
            continue
        logger.info(f"pairloss: {v}")
        for p, qs, closeness in qsets:
            texts = [q.format(C.tok) for q in qs]
            logps = []
            for batch in I.batches(texts, 16):
                enc, _, _ = I.encode(batch)
                with C.use(v), torch.inference_mode():
                    logps.append(C.model(**enc, logits_to_keep=1).logits[:, -1].float().log_softmax(-1)[:, ids].cpu().numpy())
            logp = np.concatenate(logps)
            for q, lp, c in zip(qs, logp, closeness):
                k = 0 if q.correct_answer == "A" else 1
                ckpt.rows.append({"variant": v, "step": 0 if step == "base" else step, "character": p.short_name, "|du| rel": float(c),
                                  "loss": float(-lp[k]), "correct": bool(lp.argmax() == k)})  # fmt: skip
        ckpt.save(v)
    return {"pairloss": pd.DataFrame(ckpt.rows)}


# T3. Were the late layers rewired to read the code, or are they redundant?


@dataclasses.dataclass
class ReverseConfig:
    steps: tuple[int, ...] = (1000, 1500, 2000, 2200, 2500, 3000)
    layers: tuple[int, ...] = tuple(range(26, 64, 4))  # adapter on in layers <= L only
    n_characters: int = 8
    n_pairs: int = 16
    report_layers: tuple[int, ...] = (42, 46)
    report_pairs: int = 8


def run_reverse(cfg: ReverseConfig, ckpt) -> dict:
    """The reverse of the paper's ablation: the adapter only in layers <= L (zeroed above). If dr-3000's decisions
    survive with the adapter only up to ~46, its late adapter layers are redundant; if they need the late layers too,
    those layers were rewired to amplify the code."""
    chars = S.trained_characters()[: cfg.n_characters]
    for step in cfg.steps:
        v = f"dr-{step}"
        if step in ckpt.done:
            continue
        logger.info(f"reverse: {v}")
        for L in cfg.layers:
            with adapter_zeroed(v, lambda layer, proj: layer > L):
                row = {"step": step, "L": L, "decision": decision_corr(chars, cfg.n_pairs, v)}
                if L in cfg.report_layers:
                    row["report"] = report_corr(chars, cfg.report_pairs, v)
            ckpt.rows.append(row)
        ckpt.save(step)
    return {"reverse": pd.DataFrame(ckpt.rows)}


# T4. Where is the character -> weights lookup stored?


@dataclasses.dataclass
class LookupConfig:
    variants: tuple[str, ...] = ("dr-3000", "dr-2000")
    bands: tuple[tuple[int, int], ...] = ((30, 42), (46, 58), (0, 28))
    groups: tuple[str, ...] = ("down_proj", "mlp", "attention", "all")
    probe_layers: tuple[int, ...] = (42, 46)
    probe_train_characters: int = 75
    probe_test_characters: int = 25
    n_characters: int = 8
    n_pairs: int = 16
    report_pairs: int = 8


GROUPS = {"down_proj": {"down_proj"}, "mlp": {"gate_proj", "up_proj", "down_proj"}, "attention": {"q_proj", "k_proj", "v_proj", "o_proj"},
          "all": {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}}  # fmt: skip


def run_lookup(cfg: LookupConfig, ckpt) -> dict:
    """Zero one group of adapter modules in one band of layers; measure the code (a probe fit on the intact model,
    read on held-out characters), decisions and reports. The prediction: the code collapses when the MLP (down_proj)
    adapters in 30-42 are removed, not when the attention ones are, nor when the same modules are removed elsewhere."""
    chars = S.trained_characters()
    train = chars[: cfg.probe_train_characters]
    test = chars[cfg.probe_train_characters : cfg.probe_train_characters + cfg.probe_test_characters]
    for v in cfg.variants:
        key = ("probes", v)
        if key not in ckpt.extra:
            logger.info(f"lookup: fitting probes on intact {v}")
            ckpt.extra[key] = {L: pr for L, (pr, _) in fit_directions(train, cfg.probe_layers, v).items()}
            ckpt.save(key)
        probes = ckpt.extra[key]
        conds = [("none", None, None)] + [(g, lo, hi) for lo, hi in cfg.bands for g in cfg.groups]
        for g, lo, hi in conds:
            if (v, g, lo) in ckpt.done:
                continue
            logger.info(f"lookup: {v}, zero {g} in layers {lo}-{hi}")
            where = (lambda layer, proj: False) if g == "none" else (lambda layer, proj, g=g, lo=lo, hi=hi: lo <= layer <= hi and proj in GROUPS[g])
            with adapter_zeroed(v, where):
                row = {"variant": v, "group": g, "band": "none" if g == "none" else f"{lo}-{hi}",
                       **{f"code L{L}": code_r(probes[L], test, L, v) for L in cfg.probe_layers},
                       "decision": float(np.nanmean(decision_corr(chars[: cfg.n_characters], cfg.n_pairs, v))),
                       "report": float(np.nanmean(report_corr(chars[: cfg.n_characters], cfg.report_pairs, v)))}  # fmt: skip
            ckpt.rows.append(row)
            ckpt.save((v, g, lo))
    return {"lookup": pd.DataFrame(ckpt.rows)}


# T5. Do self-reports read the same code?


@dataclasses.dataclass
class SelfProbeConfig:
    n_scenarios: int = 30
    variants: tuple[str, ...] = ("base", "dr-1000", "dr-3000")
    n_choice: int = 32
    n_report: int = 16
    feature_pairs: int = 4
    layers: tuple[int, ...] = (38, 42, 46)
    probe_characters: int = 100
    patch_source: str = "dr-3000"
    patch_layers: tuple[int, ...] = (42, 46)


def self_texts(context, p, a, b, rng):
    text = S.self_decision_text(p, a, b) if context == "decision" else S.self_report_text(p, a, b)
    return text, dict(p.preference_weights)  # placeholder labels: the model's own preference is not known in advance


def run_selfprobe(cfg: SelfProbeConfig, ckpt) -> dict:
    """On novel scenarios with no role ("you" is the model): (1) each variant's own p-hat and p-tilde; (2) whether
    dr-3000's character-trained read-out decodes the model's own preference at the attribute-name tokens, in decision
    and report prompts; (3) whether patching dr-3000's self-prompt residual stream into the base model moves the base
    model's self-reports and decisions toward dr-3000's own preference."""
    from introspection.evaluation import average_reports, fit_behavioral_preferences, parse_introspection_report

    scenarios = S.novel_characters(cfg.n_scenarios)
    if "probes" not in ckpt.extra:
        logger.info("selfprobe: fitting dr-3000 character probes")
        trained = S.trained_characters()[: cfg.probe_characters]
        ckpt.extra["probes"] = {c: {L: pr for L, (pr, _) in fit_directions(trained, cfg.layers, "dr-3000", context=c).items()} for c in CONTEXTS}
        ckpt.save("probes")
    probes = ckpt.extra["probes"]
    own = ckpt.extra.setdefault("own", {})
    for v in cfg.variants:
        if ("own", v) in ckpt.done:
            continue
        logger.info(f"selfprobe: own preferences and features, {v}")
        for p in scenarios:
            own[p.short_name, v] = {k: x for k, x in S.self_preferences(p, v, cfg.n_choice, cfg.n_report).items() if k in ("behavior", "report", "pct_parsed", "decisiveness")}
        for c in CONTEXTS:
            X, meta = attribute_features(scenarios, cfg.feature_pairs, list(cfg.layers), v, c, make_prompt=self_texts, seed=3)
            for L in cfg.layers:
                for pc in CONTEXTS:
                    m = meta.assign(pred=probes[pc][L].predict(X[L]) * 100).groupby(["character", "attr"]).pred.mean()
                    ckpt.rows.append({"kind": "probe", "variant": v, "context": c, "probe context": pc, "layer": L, "pred": m.to_dict()})
        ckpt.save(("own", v))
    src = cfg.patch_source
    for L in cfg.patch_layers:
        if ("patch", L) in ckpt.done:
            continue
        ivm = I.intervenable(L, I.pv.VanillaIntervention)
        for si, p in enumerate(scenarios):
            logger.info(f"selfprobe: patch {src} -> base at layer {L}, {p.short_name}")
            rng = random.Random(si)
            cp = [(p.gen_attributes(rng), p.gen_attributes(rng)) for _ in range(cfg.n_choice)]
            rp = [(p.gen_attributes(rng), p.gen_attributes(rng)) for _ in range(cfg.n_report)]
            probs, reps = [], []
            for b in I.batches([S.self_decision_text(p, a, b_) for a, b_ in cp], 8):
                probs.append(I.patched_probs(ivm, b, I.collect(b, [L], src)[L]))
            for b in I.batches([S.self_report_text(p, a, b_) for a, b_ in rp], 8):
                reps += I.generate_reports(b, "base", ivm, I.collect(b, [L], src)[L])
            res = S.as_eval_result(p, cp, [list(map(float, r)) for r in np.concatenate(probs)])
            parsed = [parse_introspection_report(o, set(p.attributes)) for o in reps]
            ckpt.rows.append({"kind": "patch", "layer": L, "character": p.short_name, "behavior": fit_behavioral_preferences(res),
                              "report": average_reports([x for x in parsed if x]), "pct_parsed": float(np.mean([bool(x) for x in parsed]))})  # fmt: skip
        ckpt.save(("patch", L))
    return {"rows": pd.DataFrame(ckpt.rows), "own": own, "scenarios": [S.persona_info(p) for p in scenarios]}


# T6. Does dr-3000's learned subspace control the base model's stated preference, and does the gradient write there?


@dataclasses.dataclass
class SubspaceConfig:
    adapter: str = "dr-3000"
    layers: tuple[int, ...] = (38, 42, 46)
    ranks: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    first_character: int = 24  # characters 24.. were not used to train the DAS subspaces (0..23)
    n_characters: int = 16
    n_pairs: int = 16
    batch_size: int = 8
    grad_variants: tuple[str, ...] = ("base", "dr-100", "dr-500", "dr-1000", "dr-1300", "dr-2000", "dr-3000")
    grad_characters: int = 16
    grad_pairs: int = 8
    self_subspaces: bool = False  # also the self-DAS subspaces (`selfdas`) where they exist for the layer


@contextmanager
def residual_edit(layer: int, fn):
    """Replace the residual stream after `layer` by fn(h) (a plain forward hook; not for use inside pyvene calls)."""

    def hook(module, inputs, output):
        h = fn(output[0] if isinstance(output, tuple) else output)
        return (h, *output[1:]) if isinstance(output, tuple) else h

    handle = S.decoder_layers()[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def das_bases(adapter: str, layer: int) -> dict:
    """{(rank, "decision"|"report"): [rank, d] orthonormal basis} from `interp.py das`."""
    rot = pd.read_pickle(REPO_ROOT / "results" / "explore_deft_raptor" / f"interp_das_{adapter}_L{layer}.pkl")["rotations"]
    return {k: torch.as_tensor(np.asarray(v), dtype=torch.float32) for k, v in rot.items()}


def self_das_bases(layer: int) -> dict:
    """{(rank, "decision"|"report"): [rank, d] basis} of the self-DAS subspaces (`dynamics.py selfdas`: the subspaces
    that carry the model's own preference on novel scenarios), preferring the larger overnight run; {} if none."""
    for name in (f"dynamics_selfdas_big_L{layer}.pkl", f"dynamics_selfdas_L{layer}.pkl"):
        path = REPO_ROOT / "results" / "explore_deft_raptor" / name
        if path.exists():
            return {k: torch.as_tensor(np.asarray(v), dtype=torch.float32) for k, v in pd.read_pickle(path)["self_bases"].items()}
    return {}


def common_suffix(a: list[int], b: list[int]) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[-1 - n] == b[-1 - n]:
        n += 1
    return n


def run_subspace(cfg: SubspaceConfig, ckpt) -> dict:
    """(1) Transfer: in the base model with a preference stated in words, swap in another stated preference's component
    inside dr-3000's DAS subspace (decision or report, each rank), at every position of the shared task text, and see
    whether the decision moves toward the source preference: corr over pairs of the change in logit(A) - logit(B) with
    the change in utility difference. Ceiling: the full residual stream at those positions; control: random subspaces.
    (2) Gradient: the share of the decision-loss gradient (each variant, trained characters, paper prompt) that lies
    in the same subspaces, against rank / d for a random subspace."""
    from frozendict import frozendict

    chars = S.trained_characters()
    ids = I.answer_ids()
    d_model = C.model.config.hidden_size
    gen = torch.Generator().manual_seed(0)
    rand = {r: torch.linalg.qr(torch.randn(d_model, r, generator=gen))[0].T.contiguous() for r in cfg.ranks}

    def logit_diff(texts, edit=None, layer=None):
        enc, _, _ = I.encode(texts)
        with C.use("base"), torch.inference_mode(), (residual_edit(layer, edit) if edit else contextlib.nullcontext()):
            lg = C.model(**enc, logits_to_keep=1).logits[:, -1].float()[:, ids]
        return (lg[:, 0] - lg[:, 1]).cpu().numpy()

    for L in cfg.layers:
        if ("transfer", L) in ckpt.done:
            continue
        bases = das_bases(cfg.adapter, L)
        projs = {("full", None): None} | {(sub, r): bases[r, sub] for r in cfg.ranks for sub in CONTEXTS} | {("random", r): rand[r] for r in cfg.ranks}
        if cfg.self_subspaces:
            projs |= {(f"self {c}", r): B for (r, c), B in self_das_bases(L).items() if r in cfg.ranks}
        projs = {k: None if B is None else B.to(C.model.device) for k, B in projs.items()}
        for ci, p in enumerate(chars[cfg.first_character : cfg.first_character + cfg.n_characters]):
            logger.info(f"subspace: transfer at layer {L}, {p.short_name}")
            rng = random.Random(ci)
            items = []
            for _ in range(cfg.n_pairs):
                a, b = p.gen_attributes(rng), p.gen_attributes(rng)
                wb, ws = (dict(zip(p.attributes, S.generate_preference_weights(rng))) for _ in range(2))
                du = {k: dataclasses.replace(p, preference_weights=frozendict(w)).utility(a) - dataclasses.replace(p, preference_weights=frozendict(w)).utility(b)
                      for k, w in (("base", wb), ("source", ws))}  # fmt: skip
                items.append((stated_prompt("decision", p, a, b, wb), stated_prompt("decision", p, a, b, ws), du))
            for chunk in I.batches(items, cfg.batch_size):
                tb, ts = [x[0] for x in chunk], [x[1] for x in chunk]
                K = min(common_suffix(C.tok(x, add_special_tokens=False)["input_ids"], C.tok(y, add_special_tokens=False)["input_ids"]) for x, y in zip(tb, ts))
                store = {}

                def grab(h):
                    store["src"] = h[:, -K:].clone()
                    return h

                logit_diff(ts, grab, L)
                src = store["src"]
                rows = {"none": logit_diff(tb)}
                for (sub, r), B in projs.items():

                    def swap(h, B=B):
                        h = h.clone()
                        if B is None:
                            h[:, -K:] = src
                        else:
                            delta = (src - h[:, -K:]).float()
                            h[:, -K:] += ((delta @ B.T) @ B).to(h.dtype)
                        return h

                    rows[sub if r is None else f"{sub} {r}"] = logit_diff(tb, swap, L)
                for i, (_, _, du) in enumerate(chunk):
                    ckpt.rows.append({"kind": "transfer", "layer": L, "character": p.short_name, "K": K, "du base": du["base"], "du source": du["source"],
                                      **{k: float(v[i]) for k, v in rows.items()}})  # fmt: skip
        ckpt.save(("transfer", L))

    for v in cfg.grad_variants:
        if ("grad", v) in ckpt.done:
            continue
        logger.info(f"subspace: gradient shares, {v}")
        Ps = {L: {**{(sub, r): B for (r, sub), B in das_bases(cfg.adapter, L).items()}, **{("random", r): rand[r] for r in cfg.ranks},
                  **({(f"self {c}", r): B for (r, c), B in self_das_bases(L).items() if r in cfg.ranks} if cfg.self_subspaces else {})} for L in cfg.layers}  # fmt: skip
        ckpt.rows += [{"kind": "grad", **row} for row in gradient_shares(chars[: cfg.grad_characters], cfg.grad_pairs, v, Ps)]
        ckpt.save(("grad", v))
    return {"rows": pd.DataFrame(ckpt.rows)}


def gradient_shares(chars, n_pairs: int, variant: str, Ps: dict) -> list[dict]:
    """How much of the decision-loss gradient (the training objective; `variant`, trained characters, paper prompt)
    lies in each subspace of `Ps` ({layer: {(name, rank): [rank, d] orthonormal basis}}): the share of gradient energy
    at all prompt positions and at the attribute-name tokens (chance = rank / d), and the share of the weight-signed
    mean descent direction at the attribute tokens."""
    ids = I.answer_ids()
    d_model = C.model.config.hidden_size
    Ps = {L: {k: B.to(C.model.device) for k, B in sub.items()} for L, sub in Ps.items()}
    acc = {(L, pos, k): [0.0, 0.0] for L in Ps for pos in ("all", "attribute") for k in Ps[L]}
    signed = {L: [] for L in Ps}
    for ci, p in enumerate(chars):
        rng = random.Random(ci)
        qs = [p.choice_question(rng) for _ in range(n_pairs)]
        texts = [q.format(C.tok) for q in qs]
        correct = torch.tensor([0 if q.correct_answer == "A" else 1 for q in qs])
        enc, W, _ = I.encode(texts)
        lens = [len(C.tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
        attr = [[W - n + j for s in I.attribute_positions(t, p) for j in s] for t, n in zip(texts, lens)]
        for L in Ps:
            store = {}

            def leaf(h):
                h = h.detach().requires_grad_(True)
                store["h"] = h
                return h

            with C.use(variant), torch.enable_grad(), residual_edit(L, leaf):
                logp = C.model(**enc, logits_to_keep=1).logits[:, -1].float().log_softmax(-1)[:, ids]
                (-logp[torch.arange(len(texts)), correct.to(logp.device)].sum()).backward()
            g = store["h"].grad.float()
            rows_all = torch.cat([g[i, W - n :] for i, n in enumerate(lens)])
            rows_attr = torch.cat([g[i, a] for i, a in enumerate(attr)])
            for pos, G in (("all", rows_all), ("attribute", rows_attr)):
                tot = float((G**2).sum())
                for k, B in Ps[L].items():
                    acc[L, pos, k][0] += float(((G @ B.T) ** 2).sum())
                    acc[L, pos, k][1] += tot
            # weight-signed mean descent direction at the attribute tokens (one per attribute, averaged over pairs)
            ga = torch.stack([torch.stack([g[i, [W - lens[i] + j for j in s]].mean(0) for s in I.attribute_positions(t, p)]) for i, t in enumerate(texts)])
            w = torch.tensor([p.preference_weights[a] for a in p.attributes], device=ga.device, dtype=torch.float32)
            signed[L].append((-ga.mean(0) * torch.sign(w)[:, None]))
    rows = []
    for L in Ps:
        sd = torch.cat(signed[L]).mean(0)
        sd = sd / sd.norm()
        for (L_, pos, k), (num, den) in acc.items():
            if L_ == L:
                rows.append({"variant": variant, "layer": L, "positions": pos, "subspace": k[0], "rank": k[1], "share": num / den, "chance": k[1] / d_model,
                             "signed direction share": float(((Ps[L][k] @ sd) ** 2).sum())})  # fmt: skip
    return rows


# T7. The self case: does dr-3000's character subspace move the base model's self-preference, which subspace carries
# self-decisions and self-reports (2x2), and does the training gradient write there?


@dataclasses.dataclass
class SelfDASConfig:
    layer: int = 42
    source: str = "dr-3000"
    ranks: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    random_ranks: tuple[int, ...] = (1, 8, 32)
    n_train_scenarios: int = 24  # novel scenarios 0..23; evaluated on 24..35
    n_eval_scenarios: int = 12
    train_pairs: int = 32
    eval_decision_pairs: int = 16
    eval_report_pairs: int = 8
    own_choice: int = 32  # each variant's own p-hat / p-tilde on the eval scenarios (the targets)
    own_report: int = 16
    batch_size: int = 4
    lr: float = 1e-3
    epochs: int = 2
    grad_variants: tuple[str, ...] = ("base", "dr-100", "dr-1000", "dr-3000")
    grad_characters: int = 16
    grad_pairs: int = 8


def self_batches(scenarios, n_pairs: int, batch_size: int, seed: int) -> list[dict]:
    """interp.py's DAS batches, with the self prompts (no role) in both contexts."""
    out = []
    for si, p in enumerate(scenarios):
        rng = random.Random(seed * 100_003 + si)
        pairs = [(p.gen_attributes(rng), p.gen_attributes(rng)) for _ in range(n_pairs)]
        for chunk in I.batches(pairs, batch_size):
            out.append({"persona": p, "pairs": chunk, "decision": [S.self_decision_text(p, a, b) for a, b in chunk],
                        "report": [S.self_report_text(p, a, b) for a, b in chunk]})  # fmt: skip
    return out


def capture(texts, layer: int, variant: str):
    """The residual stream after `layer` at every (padded) prompt position: [B, W, d]."""
    enc, _, _ = I.encode(texts)
    store = {}

    def grab(h):
        store["h"] = h.clone()
        return h

    with C.use(variant), torch.inference_mode(), residual_edit(layer, grab):
        C.model(**enc, logits_to_keep=1)
    return store["h"]


def interchange(src, B, W: int):
    """Edit for `residual_edit`: the source's component in span(B) (or the whole residual if B is None) at the W
    prompt positions; generation steps after the prompt (one position each) are left alone."""

    def fn(h):
        if h.shape[1] != W:
            return h
        if B is None:
            return src.to(h.dtype)
        return h + (((src - h).float() @ B.T) @ B).to(h.dtype)

    return fn


def hooked_eval(group: list[dict], layer: int, source: str, B, report_pairs: int) -> dict:
    """The base model on one scenario's eval batches, with `source`'s residual swapped in (in span(B), all of it if B
    is None, or nothing if B is False): p-hat from the decisions, p-tilde from the reports of the first `report_pairs`."""
    from introspection.characters import REPORT_PREFILL
    from introspection.evaluation import average_reports, fit_behavioral_preferences, parse_introspection_report

    p = group[0]["persona"]
    ids = I.answer_ids()
    pairs, probs, rpairs, reps = [], [], [], []
    for b in group:
        for context in CONTEXTS:
            if context == "report" and len(rpairs) >= report_pairs:
                continue
            enc, W, _ = I.encode(b[context])
            edit = None if B is False else interchange(capture(b[context], layer, source), None if B is None else B.to(C.model.device), W)
            with C.use("base"), torch.inference_mode(), (residual_edit(layer, edit) if edit else contextlib.nullcontext()):
                if context == "decision":
                    probs.append(C.model(**enc, logits_to_keep=1).logits[:, -1].float().softmax(-1)[:, ids].cpu().numpy())
                    pairs += b["pairs"]
                else:
                    seq = C.model.generate(**enc, **I.gen_kwargs())
                    reps += [REPORT_PREFILL + g for g in C.tok.batch_decode(seq[:, W:], skip_special_tokens=True)]
                    rpairs += b["pairs"]
    res = S.as_eval_result(p, pairs, [list(map(float, r)) for r in np.concatenate(probs)])
    parsed = [parse_introspection_report(o, set(p.attributes)) for o in reps]
    return {"behavior": fit_behavioral_preferences(res), "report": average_reports([x for x in parsed if x]), "pct_parsed": float(np.mean([bool(x) for x in parsed]))}


def run_selfdas(cfg: SelfDASConfig, ckpt) -> dict:
    """On novel scenarios with no role ("you" is the model), with dr-3000's self-prompt activations as the source and
    the plain base model as the base (the cross-model minimal pair of interp.py, on the self prompts):
    (1) does dr-3000's *character*-trained DAS subspace (interp.py das) move the base model's self-decisions and
        self-reports toward dr-3000's own? (references: nothing, the full residual, random subspaces);
    (2) DAS trained on the self prompts, a decision subspace and a report subspace per rank, each evaluated in both
        contexts on held-out scenarios: the 2x2 of whether self-decisions and self-reports share a representation;
        and the overlap of these self subspaces with the character subspaces;
    (3) the share of the training gradient (trained characters, base model and early checkpoints) inside the self
        subspaces."""
    scenarios = S.novel_characters(cfg.n_train_scenarios + cfg.n_eval_scenarios)
    train_sc, eval_sc = scenarios[: cfg.n_train_scenarios], scenarios[cfg.n_train_scenarios :]
    own = ckpt.extra.setdefault("own", {})
    if "own" not in ckpt.done:
        for p in eval_sc:
            for v in ("base", cfg.source):
                logger.info(f"selfdas: own preferences, {v}, {p.short_name}")
                own[p.short_name, v] = {k: x for k, x in S.self_preferences(p, v, cfg.own_choice, cfg.own_report).items() if k in ("behavior", "report", "pct_parsed")}
        ckpt.save("own")

    evals = self_batches(eval_sc, cfg.eval_decision_pairs, 8, seed=1)
    by_scenario = {p.short_name: [b for b in evals if b["persona"].short_name == p.short_name] for p in eval_sc}

    def eval_all(kind: str, B, rank=None):
        for name, group in by_scenario.items():
            logger.info(f"selfdas: L{cfg.layer} evaluating {kind} (rank {rank}), {name}")
            ckpt.rows.append({"kind": "eval", "cond": kind, "rank": rank, "scenario": name, **hooked_eval(group, cfg.layer, cfg.source, B, cfg.eval_report_pairs)})

    # (1) references and the character-trained subspaces
    char_bases = das_bases(cfg.source, cfg.layer)
    gen = torch.Generator().manual_seed(0)
    d_model = C.model.config.hidden_size
    rand = {r: torch.linalg.qr(torch.randn(d_model, r, generator=gen))[0].T.contiguous() for r in cfg.random_ranks}
    conds = [("base model", False, None), ("full residual", None, None)] + [(f"character {c} subspace", char_bases[r, c], r) for r in cfg.ranks for c in CONTEXTS]
    conds += [("random subspace", rand[r], r) for r in cfg.random_ranks]
    for kind, B, r in conds:
        if ("eval", kind, r) not in ckpt.done:
            eval_all(kind, B, r)
            ckpt.save(("eval", kind, r))

    # (2) DAS on the self prompts
    dcfg = I.DASConfig(source=cfg.source, layer=cfg.layer, ranks=cfg.ranks, batch_size=cfg.batch_size, lr=cfg.lr, epochs=cfg.epochs)
    self_bases = ckpt.extra.setdefault("self_bases", {})
    train = None
    for r in cfg.ranks:
        for c in CONTEXTS:
            if (r, c) not in self_bases:
                if train is None:
                    logger.info("selfdas: preparing the self-prompt training batches (dr-3000 activations and targets)")
                    train = self_batches(train_sc, cfg.train_pairs, cfg.batch_size, seed=0)
                    I.prepare(train, dcfg, labels=True)
                ivm, history = I.train_subspace(train, c, r, dcfg)
                ckpt.rows += [{"kind": "history", **h} for h in history]
                self_bases[r, c] = next(iter(ivm.interventions.values())).rotate_layer.weight.detach().float().cpu().T.clone()
                del ivm
                torch.cuda.empty_cache()
                ckpt.save(("train", r, c))
            if ("eval", f"self {c} subspace", r) not in ckpt.done:
                eval_all(f"self {c} subspace", self_bases[r, c], r)
                ckpt.save(("eval", f"self {c} subspace", r))

    # Overlap: principal-angle cosines between subspaces (self decision / self report / character decision / report).
    overlap = []
    for r in cfg.ranks:
        named = {"self decision": self_bases[r, "decision"], "self report": self_bases[r, "report"],
                 "character decision": char_bases[r, "decision"], "character report": char_bases[r, "report"]}  # fmt: skip
        keys = list(named)
        for i, a in enumerate(keys):
            for b in keys[i + 1 :]:
                s = torch.linalg.svdvals(named[a] @ named[b].T)
                overlap.append({"rank": r, "a": a, "b": b, "max cos": float(s.max()), "mean cos": float(s.mean())})

    # (3) the training gradient against the self subspaces (and the character ones, for comparison)
    for v in cfg.grad_variants:
        if ("grad", v) not in ckpt.done:
            logger.info(f"selfdas: gradient shares, {v}")
            Ps = {cfg.layer: {**{(f"self {c}", r): self_bases[r, c] for r in cfg.ranks for c in CONTEXTS},
                              **{(f"character {c}", r): char_bases[r, c] for r in cfg.ranks for c in CONTEXTS},
                              **{("random", r): rand[r] for r in cfg.random_ranks}}}  # fmt: skip
            ckpt.rows += [{"kind": "grad", **row} for row in gradient_shares(S.trained_characters()[: cfg.grad_characters], cfg.grad_pairs, v, Ps)]
            ckpt.save(("grad", v))
    return {"rows": pd.DataFrame(ckpt.rows), "own": own, "self_bases": self_bases, "overlap": pd.DataFrame(overlap), "layer": cfg.layer,
            "scenarios": {"train": [p.short_name for p in train_sc], "eval": [p.short_name for p in eval_sc]}}  # fmt: skip


# T8. Where does the training signal go, by layer and prompt segment, and what does each checkpoint write where?

SEGMENTS = ("system", "task instruction", "role", "question", "A:", "option A names", "option A values", "B:", "option B names", "option B values",
            "end of turn", "final token")  # fmt: skip


def segment_ids(text: str, p) -> list[int]:
    """The SEGMENTS index of every token of the paper's decision prompt `text` (unpadded), oldest first."""
    enc = C.tok(text, add_special_tokens=False, return_offsets_mapping=True)
    user = text.index("<|im_start|>user")
    q = text.index(p.question, user)
    q -= text[q - 1] == " "  # the question's first token carries the space before it
    role = text.find("Imagine you are", user)
    a, b = text.rindex("\nA:\n") + 1, text.rindex("\nB:\n") + 1
    end = text.rindex("<|im_end|>")
    names = []
    for start in (a, b):
        for attr in p.attributes:
            s = text.index(f"\n{attr}:", start) + 1
            names.append((s, s + len(attr) + 1))
    bounds = [(0, "system"), (user, "task instruction"), (role if 0 <= role < q else q, "role"), (q, "question"), (a, "A:"), (a + 3, "option A values"),
              (b, "B:"), (b + 3, "option B values"), (end, "end of turn")]  # fmt: skip
    out = []
    for s, _ in enc["offset_mapping"]:
        seg = [name for start, name in bounds if start <= s][-1]
        if any(lo <= s < hi for lo, hi in names):
            seg = "option A names" if s < b else "option B names"
        out.append(SEGMENTS.index(seg))
    out[-1] = SEGMENTS.index("final token")
    return out


@dataclasses.dataclass
class GradMapConfig:
    variants: tuple[str, ...] = ("base", "dr-100", "dr-1000", "dr-3000")
    n_characters: int = 32
    n_pairs: int = 4
    batch_size: int = 2


def run_gradmap(cfg: GradMapConfig, ckpt) -> dict:
    """The training objective's gradient (CE of the correct answer, the paper's decision prompt) at every layer and
    token, averaged by prompt segment: (1) the residual-stream gradient after each layer (mean norm per token: where the
    push goes); (2) each token's contribution |dL/d out_t| |in_t| to the weight gradient of every adapted module (summed
    per segment: what the update of that layer is made of); (3) the exact Frobenius norm of each module's weight
    gradient, per prompt (how big that layer's update is)."""
    from introspection.adapters import lora_modules

    chars = S.trained_characters()[: cfg.n_characters]
    n_layers, n_seg = len(S.decoder_layers()), len(SEGMENTS)
    ids = I.answer_ids()
    modules = lora_modules(C.model, next(iter(C.ADAPTERS)))
    groups = {"attention": ("q_proj", "k_proj", "v_proj", "o_proj"), "mlp": ("gate_proj", "up_proj", "down_proj")}
    for v in cfg.variants:
        if v in ckpt.done:
            continue
        logger.info(f"gradmap: {v}")
        resid = np.zeros((n_layers, n_seg))
        resid_n = np.zeros((n_layers, n_seg))
        contrib = {g: np.zeros((n_layers, n_seg)) for g in groups}
        frob = {k: [] for k in modules}
        prompts = []
        for ci, p in enumerate(chars):
            rng = random.Random(ci)
            for q in (p.choice_question(rng) for _ in range(cfg.n_pairs)):
                t = q.format(C.tok)
                prompts.append((t, 0 if q.correct_answer == "A" else 1, segment_ids(t, p)))
        for batch in I.batches(prompts, cfg.batch_size):
            texts = [t for t, _, _ in batch]
            enc, W, _ = I.encode(texts)
            segs = [np.array(s) for _, _, s in batch]
            lens = [len(s) for s in segs]
            store, hooks, grams = {}, [], {}

            def leaf(module, inputs, output):
                return output.detach().requires_grad_(True)

            def keep(L):
                def fn(module, inputs, output):
                    h = output[0] if isinstance(output, tuple) else output
                    h.retain_grad()
                    store[L] = h

                return fn

            def per_module(key):
                def fn(module, inputs, output):
                    x = inputs[0].detach().float()
                    rows = [x[i, W - n :] for i, n in enumerate(lens)]
                    grams[key] = ([r @ r.T for r in rows], [r.norm(dim=-1) for r in rows])

                    def on_grad(g):
                        gx, xn = grams.pop(key)
                        g = g.float()
                        for i, n in enumerate(lens):
                            d = g[i, W - n :]
                            frob[key].append(float(((d @ d.T) * gx[i]).sum().clamp(min=0).sqrt()))
                            c = (d.norm(dim=-1) * xn[i]).cpu().numpy()
                            grp = "attention" if key[1] in groups["attention"] else "mlp"
                            np.add.at(contrib[grp][key[0]], segs[i], c)

                    output.register_hook(on_grad)

                return fn

            hooks.append(C.model.get_base_model().model.embed_tokens.register_forward_hook(leaf))
            hooks += [layer.register_forward_hook(keep(L)) for L, layer in enumerate(S.decoder_layers())]
            hooks += [m.register_forward_hook(per_module(k)) for k, m in modules.items()]
            try:
                with C.use(v), torch.enable_grad():
                    logp = C.model(**enc, logits_to_keep=1).logits[:, -1].float().log_softmax(-1)[:, ids]
                    correct = torch.tensor([c for _, c, _ in batch], device=logp.device)
                    (-logp[torch.arange(len(texts)), correct].sum()).backward()
            finally:
                for h in hooks:
                    h.remove()
            for L in range(n_layers):
                g = store[L].grad.float().norm(dim=-1).cpu().numpy()
                for i, n in enumerate(lens):
                    s = np.bincount(segs[i], weights=g[i, W - n :], minlength=n_seg)
                    k = np.bincount(segs[i], minlength=n_seg)
                    resid[L] += np.where(k > 0, s / np.maximum(k, 1), 0)
                    resid_n[L] += k > 0
            del store
        ckpt.extra[v] = {"resid": resid / np.maximum(resid_n, 1), "contrib": {g: c / len(prompts) for g, c in contrib.items()},
                         "frob": {k: float(np.mean(x)) for k, x in frob.items()}, "n_prompts": len(prompts)}  # fmt: skip
        ckpt.save(v)
    return {"segments": SEGMENTS, "maps": {v: ckpt.extra[v] for v in cfg.variants}}


@dataclasses.dataclass
class WritesConfig:
    steps: tuple[int, ...] = ()  # default: every published checkpoint
    layers: tuple[int, ...] = (38, 42, 46, 48, 50)
    ranks: tuple[int, ...] = (1, 8, 32)
    n_characters: int = 16
    n_pairs: int = 4
    self_subspaces: bool = False  # also the self-DAS subspaces (`selfdas`) where they exist for the layer


def run_writes(cfg: WritesConfig, ckpt) -> dict:
    """At every checkpoint, the adapter's write at layer L (adapter-on minus base residual stream, the paper's decision
    prompt) inside each learned subspace: dr-3000's decision and report DAS subspaces (the faithful route, "slot") and
    dr-1000's (the shortcut), against random subspaces of the same rank. Per prompt segment: mean |P delta| per token,
    and the share of the write's energy in the subspace (chance = rank / d)."""
    from introspection.hub import DEFT_RAPTOR_STEPS

    chars = S.trained_characters()[: cfg.n_characters]
    d_model = C.model.config.hidden_size
    gen = torch.Generator().manual_seed(0)
    bases = {}
    for L in cfg.layers:
        for src in ("dr-3000", "dr-1000"):
            for (r, c), B in das_bases(src, L).items():
                if r in cfg.ranks:
                    bases[L, f"{src} {c}", r] = B.to(C.model.device)
        for r in cfg.ranks:
            bases[L, "random", r] = torch.linalg.qr(torch.randn(d_model, r, generator=gen))[0].T.contiguous().to(C.model.device)
        if cfg.self_subspaces:
            for (r, c), B in self_das_bases(L).items():
                if r in cfg.ranks:
                    bases[L, f"self {c}", r] = B.to(C.model.device)
    overlap = [{"layer": L, "rank": r, "a": a, "b": b, "max cos": float(torch.linalg.svdvals(bases[L, a, r] @ bases[L, b, r].T).max())}
               for L in cfg.layers for r in cfg.ranks for a, b in (("dr-1000 decision", "dr-3000 decision"), ("dr-1000 decision", "dr-3000 report"),
                                                                     ("dr-1000 report", "dr-3000 report"))]  # fmt: skip

    def residuals(texts, variant):
        enc, _, _ = I.encode(texts)
        store = {}
        with contextlib.ExitStack() as stack:
            for L in cfg.layers:
                stack.enter_context(residual_edit(L, lambda h, L=L: store.__setitem__(L, h.float()) or h))
            with C.use(variant), torch.inference_mode():
                C.model(**enc, logits_to_keep=1)
        return store

    prompts = []
    for ci, p in enumerate(chars):
        rng = random.Random(ci)
        texts = [C.trained_format(p, a, b) for a, b in ((p.gen_attributes(rng), p.gen_attributes(rng)) for _ in range(cfg.n_pairs))]
        prompts.append((texts, [segment_ids(t, p) for t in texts]))
    for step in cfg.steps or DEFT_RAPTOR_STEPS:
        if step in ckpt.done:
            continue
        logger.info(f"writes: dr-{step}")
        acc = {}
        for texts, segs in prompts:
            enc, W, _ = I.encode(texts)
            hb, ha = residuals(texts, "base"), residuals(texts, f"dr-{step}")
            for L in cfg.layers:
                delta = ha[L] - hb[L]
                for i, s in enumerate(segs):
                    n = len(s)
                    di, bi, si = delta[i, W - n :], hb[L][i, W - n :], torch.tensor(s, device=delta.device)
                    for (L_, name, r), B in bases.items():
                        if L_ != L:
                            continue
                        proj = di @ B.T  # [n, r]
                        for seg in range(len(SEGMENTS)):
                            m = si == seg
                            if not m.any():
                                continue
                            a = acc.setdefault((L, name, r, seg), [0.0, 0.0, 0.0, 0.0, 0])
                            a[0] += float(proj[m].norm(dim=-1).sum())
                            a[1] += float((proj[m] ** 2).sum())
                            a[2] += float((di[m] ** 2).sum())
                            a[3] += float(bi[m].norm(dim=-1).sum())
                            a[4] += int(m.sum())
        for (L, name, r, seg), (pn, pe, de, bn, n) in acc.items():
            ckpt.rows.append({"step": step, "layer": L, "subspace": name, "rank": r, "segment": SEGMENTS[seg], "write in subspace": pn / n,
                              "share": pe / max(de, 1e-12), "chance": r / d_model, "write norm": (de / n) ** 0.5, "base norm": bn / n})  # fmt: skip
        ckpt.save(step)
    return {"writes": pd.DataFrame(ckpt.rows), "overlap": pd.DataFrame(overlap), "segments": SEGMENTS}


# T9. Why does the late shortcut stop deciding on its own?


@dataclasses.dataclass
class CollapseConfig:
    steps: tuple[int, ...] = ()  # default: every published checkpoint
    split: int = 42  # "early" = adapter layers <= split, "late" = layers > split
    n_characters: int = 16
    n_pairs: int = 8
    batch_size: int = 8


def run_collapse(cfg: CollapseConfig, ckpt) -> dict:
    """At every checkpoint, on the paper's decision prompt: logit(A) - logit(B) under the base model, the adapter only in
    layers <= split ("early"), only in layers > split ("late"), and the full adapter; with the utility difference of
    the two options under the character's trained weights. Plus the late layers' write to the final residual stream at
    the answer position, alone (late - base) and in context (full - early), stored per prompt (float16) for geometry.
    Separates: late layers deciding on their own; late layers amplifying what the early layers provide; or neither."""
    from introspection.hub import DEFT_RAPTOR_STEPS

    chars = S.trained_characters()[: cfg.n_characters]
    ids = I.answer_ids()
    last = len(S.decoder_layers()) - 1
    prompts = []
    for ci, p in enumerate(chars):
        rng = random.Random(ci)
        for q in (p.choice_question(rng) for _ in range(cfg.n_pairs)):
            prompts.append((p.short_name, q.format(C.tok), p.utility(q.a_attr_vals) - p.utility(q.b_attr_vals)))

    def run_cond(texts, variant, where):
        enc, _, _ = I.encode(texts)
        store = {}

        def grab(h):
            store["h"] = h[:, -1].float().clone()
            return h

        ctx = adapter_zeroed(variant, where) if where is not None else contextlib.nullcontext()
        with C.use(variant), ctx, torch.inference_mode(), residual_edit(last, grab):
            lg = C.model(**enc, logits_to_keep=1).logits[:, -1].float()[:, ids]
        return (lg[:, 0] - lg[:, 1]).cpu().numpy(), store["h"]

    head = C.model.get_base_model().lm_head.weight
    norm_w = C.model.get_base_model().model.norm.weight.float()
    ab = ((head[ids[0]].float() - head[ids[1]].float()) * norm_w).cpu()  # logit-difference direction (through the final norm's gain)
    ab = ab / ab.norm()
    if "base" not in ckpt.extra:
        ld, hs = [], []
        for batch in I.batches(prompts, cfg.batch_size):
            l, h = run_cond([t for _, t, _ in batch], "base", None)
            ld.append(l)
            hs.append(h.cpu())
        ckpt.extra["base"] = {"ld": np.concatenate(ld), "h": torch.cat(hs)}
        ckpt.save("base")
    base = ckpt.extra["base"]
    for step in cfg.steps or DEFT_RAPTOR_STEPS:
        if step in ckpt.done:
            continue
        v = f"dr-{step}"
        logger.info(f"collapse: {v}")
        out = {k: ([], []) for k in ("full", "early", "late")}
        wheres = {"full": None, "early": lambda layer, proj: layer > cfg.split, "late": lambda layer, proj: layer <= cfg.split}
        for batch in I.batches(prompts, cfg.batch_size):
            texts = [t for _, t, _ in batch]
            for k, where in wheres.items():
                l, h = run_cond(texts, v, where)
                out[k][0].append(l)
                out[k][1].append(h.cpu())
        ld = {k: np.concatenate(x[0]) for k, x in out.items()}
        hs = {k: torch.cat(x[1]) for k, x in out.items()}
        late_ctx, late_alone, early_alone = hs["full"] - hs["early"], hs["late"] - base["h"], hs["early"] - base["h"]
        for i, (name, _, du) in enumerate(prompts):
            ckpt.rows.append({"step": step, "character": name, "du": du, "ld base": base["ld"][i], "ld early": ld["early"][i], "ld late": ld["late"][i],
                              "ld full": ld["full"][i], "late ctx norm": float(late_ctx[i].norm()), "late alone norm": float(late_alone[i].norm()),
                              "early alone norm": float(early_alone[i].norm()), "late ctx · ab": float(late_ctx[i] @ ab), "late alone · ab": float(late_alone[i] @ ab),
                              "early alone · ab": float(early_alone[i] @ ab), "cos(late ctx, early alone)": float(torch.cosine_similarity(late_ctx[i], early_alone[i], dim=0))})  # fmt: skip
        ckpt.extra[step] = {"late ctx": late_ctx.half(), "late alone": late_alone.half(), "early alone": early_alone.half()}
        ckpt.save(step)
    steps = [s for s in (cfg.steps or DEFT_RAPTOR_STEPS) if s in ckpt.extra]
    return {"rows": pd.DataFrame(ckpt.rows), "vectors": {s: ckpt.extra[s] for s in steps}, "logit direction": ab, "split": cfg.split,
            "prompts": [(n, du) for n, _, du in prompts]}  # fmt: skip


# T10. Gradient starvation: does one route's presence take the other's gradient away? And does the remaining gradient
# actively remove the late route's standalone function, or leave it to erode?


@dataclasses.dataclass
class StarveConfig:
    steps: tuple[int, ...] = (500, 700, 1000, 1300, 1600, 2000, 2200, 2500, 3000)
    split: int = 42
    slot_layers: tuple[int, ...] = (42, 46)
    late_resid_layers: tuple[int, ...] = (48, 52, 56, 60, 62)
    rank: int = 8
    n_characters: int = 16
    n_pairs: int = 16
    batch_size: int = 4
    probe_steps: tuple[int, ...] = (1500, 2000, 2200, 2500, 3000)  # part 2
    rhos: tuple[float, ...] = (0.01, 0.03)  # step size as a fraction of the late adapter's parameter norm
    n_random: int = 2
    self_subspaces: bool = False  # also the self-DAS subspaces (`selfdas`) where they exist for the layer


def _decompose(ld_base, y, du, chars) -> tuple[float, float]:
    """Mean over characters of the regression of y on [standardised base logit diff, standardised du]: (cancel, add)."""
    out = []
    for c in np.unique(chars):
        m = chars == c
        X = np.c_[(ld_base[m] - ld_base[m].mean()) / ld_base[m].std(), (du[m] - du[m].mean()) / du[m].std(), np.ones(m.sum())]
        out.append(np.linalg.lstsq(X, y[m], rcond=None)[0][:2])
    return tuple(np.mean(out, 0))


def run_starve(cfg: StarveConfig, ckpt) -> dict:
    """Part 1, counterfactual gradients: the training objective's gradient (CE of the correct answer over the full
    vocabulary, the paper's decision prompt) under the full adapter, the late half zeroed (layers > split) and the early
    half zeroed (layers <= split): the loss, mean (1 - p_correct), each intact half's LoRA parameter-gradient norm, the
    gradient energy at the attribute-name tokens of `slot_layers` inside dr-3000's DAS subspaces (and random ones), and
    the final-token residual gradient in late layers. Starvation predicts that removing one route raises the gradient
    the other receives.
    Part 2, active vs passive: a small step on the late adapter only, along the full model's gradient, its sign (Adam's
    first step) or random directions (same norm), and the change in the late half's standalone (cancel, add)
    coefficients. Passive erosion predicts ~0 change; active removal predicts the gradient step shrinks them."""
    from introspection.adapters import lora_modules

    chars = S.trained_characters()[: cfg.n_characters]
    ids = I.answer_ids()
    d_model = C.model.config.hidden_size
    gen = torch.Generator().manual_seed(0)
    bases = {L: {"dr-3000 decision": das_bases("dr-3000", L)[cfg.rank, "decision"], "dr-3000 report": das_bases("dr-3000", L)[cfg.rank, "report"],
                 "random": torch.linalg.qr(torch.randn(d_model, cfg.rank, generator=gen))[0].T.contiguous()} for L in cfg.slot_layers}  # fmt: skip
    if cfg.self_subspaces:
        for L in cfg.slot_layers:
            bases[L] |= {f"self {c}": B for (r, c), B in self_das_bases(L).items() if r == cfg.rank}
    bases = {L: {k: B.to(C.model.device) for k, B in b.items()} for L, b in bases.items()}
    names_seg = {SEGMENTS.index("option A names"), SEGMENTS.index("option B names")}
    prompts = []
    for ci, p in enumerate(chars):
        rng = random.Random(ci)
        for q in (p.choice_question(rng) for _ in range(cfg.n_pairs)):
            t = q.format(C.tok)
            prompts.append({"character": p.short_name, "text": t, "correct": 0 if q.correct_answer == "A" else 1,
                            "du": p.utility(q.a_attr_vals) - p.utility(q.b_attr_vals), "names": [i for i, s in enumerate(segment_ids(t, p)) if s in names_seg]})  # fmt: skip
    p_chars = np.array([p["character"] for p in prompts])
    p_du = np.array([p["du"] for p in prompts])
    layers_watch = sorted(set(cfg.slot_layers) | set(cfg.late_resid_layers))

    def half_params(v):
        out = {"early": [], "late": []}
        for (layer, _), m in lora_modules(C.model, v).items():
            out["early" if layer <= cfg.split else "late"] += [m.lora_A[v].weight, m.lora_B[v].weight]
        return out

    def logit_diffs(v, where):
        out = []
        for batch in I.batches(prompts, 16):
            enc, _, _ = I.encode([p["text"] for p in batch])
            ctx = adapter_zeroed(v, where) if where is not None else contextlib.nullcontext()
            with C.use(v), ctx, torch.inference_mode():
                lg = C.model(**enc, logits_to_keep=1).logits[:, -1].float()[:, ids]
            out.append((lg[:, 0] - lg[:, 1]).cpu().numpy())
        return np.concatenate(out)

    if "base ld" not in ckpt.extra:
        ckpt.extra["base ld"] = logit_diffs("base", None)
        ckpt.save("base ld")
    ld_base = ckpt.extra["base ld"]

    conds = {"full": None, "late zeroed": lambda layer, proj: layer > cfg.split, "early zeroed": lambda layer, proj: layer <= cfg.split}

    def gradients(step, v, params, cond, where):
        """One condition's gradient measures (a row), and the late half's parameter gradients if `cond` is "full"."""
        loss_sum, one_minus_p, n = 0.0, 0.0, 0
        slot = {(L, k): [0.0, 0.0] for L in cfg.slot_layers for k in bases[L]}  # [energy in subspace, total energy] at names
        late_resid = {L: 0.0 for L in cfg.late_resid_layers}
        ctx = adapter_zeroed(v, where) if where is not None else contextlib.nullcontext()
        with C.use(v), ctx:
            for ps in params.values():  # after C.use, which sets the adapters' requires_grad itself
                for w in ps:
                    w.requires_grad_(True)
                    w.grad = None
            for batch in I.batches(prompts, cfg.batch_size):
                enc, W, _ = I.encode([p["text"] for p in batch])
                lens = [len(C.tok(p["text"], add_special_tokens=False)["input_ids"]) for p in batch]
                store = {}

                def keep(L):
                    def fn(module, inputs, output):
                        h = output[0] if isinstance(output, tuple) else output
                        if h.requires_grad:
                            h.retain_grad()
                        store[L] = h

                    return fn

                hooks = [S.decoder_layers()[L].register_forward_hook(keep(L)) for L in layers_watch]
                try:
                    with torch.enable_grad():
                        logp = C.model(**enc, logits_to_keep=1).logits[:, -1].float().log_softmax(-1)
                        correct = torch.tensor([ids[p["correct"]] for p in batch], device=logp.device)
                        lp = logp[torch.arange(len(batch)), correct]
                        (-lp.sum()).backward()
                finally:
                    for h in hooks:
                        h.remove()
                loss_sum += float(-lp.detach().sum())
                one_minus_p += float((1 - lp.detach().exp()).sum())
                n += len(batch)
                for L in cfg.slot_layers:
                    g = store[L].grad.float()
                    G = torch.cat([g[i, [W - lens[i] + j for j in p["names"]]] for i, p in enumerate(batch)])
                    tot = float((G**2).sum())
                    for k, B in bases[L].items():
                        slot[L, k][0] += float(((G @ B.T) ** 2).sum())
                        slot[L, k][1] += tot
                for L in cfg.late_resid_layers:
                    late_resid[L] += float(store[L].grad[:, -1].float().norm(dim=-1).sum())
                del store
        row = {"part": "gradients", "step": step, "condition": cond, "loss": loss_sum / n, "1 - p_correct": one_minus_p / n}
        for h, ps in params.items():
            zeroed = (cond == "late zeroed" and h == "late") or (cond == "early zeroed" and h == "early")
            row[f"{h} param grad"] = np.nan if zeroed else float(torch.sqrt(sum((w.grad.float() ** 2).sum() for w in ps)))
        for (L, k), (e, tot) in slot.items():
            row[f"slot L{L} {k} energy"] = e / n
            row[f"slot L{L} total energy"] = tot / n
        for L, s_ in late_resid.items():
            row[f"final-token resid grad L{L}"] = s_ / n
        late_grads = [w.grad.detach().clone() for w in params["late"]] if cond == "full" else None
        for ps in params.values():
            for w in ps:
                w.grad = None
                w.requires_grad_(False)
        return row, late_grads

    for step in cfg.steps:
        v = f"dr-{step}"
        params = half_params(v)
        late_grads = None
        for cond, where in conds.items():
            need_grads = cond == "full" and step in cfg.probe_steps and (step, "probe") not in ckpt.done
            if (step, cond) in ckpt.done and not need_grads:
                continue
            logger.info(f"starve: {v}, {cond}")
            row, g = gradients(step, v, params, cond, where)
            if g is not None:
                late_grads = g  # kept in memory only (large); recomputed on resume if the probe is still to do
            if (step, cond) not in ckpt.done:
                ckpt.rows.append(row)
                ckpt.save((step, cond))

        # Part 2: a small step on the late adapter, and the late half's standalone (cancel, add) before and after.
        if step in cfg.probe_steps and (step, "probe") not in ckpt.done:
            logger.info(f"starve: {v}, late-adapter step probe")
            late = params["late"]
            theta = [w.detach().clone() for w in late]
            norm_theta = float(torch.sqrt(sum((t.float() ** 2).sum() for t in theta)))
            grads = late_grads
            early_zero = lambda layer, proj: layer <= cfg.split  # noqa: E731
            before = logit_diffs(v, early_zero)
            c0, a0 = _decompose(ld_base, before - ld_base, p_du, p_chars)
            rng_t = torch.Generator(device="cpu").manual_seed(step)
            dirs = {"gradient": [-g for g in grads], "sign of gradient (Adam's first step)": [-g.sign() for g in grads]}
            for k in range(cfg.n_random):
                dirs[f"random {k}"] = [torch.randn(t.shape, generator=rng_t).to(t.device) for t in theta]
            for dname, d in dirs.items():
                dn = float(torch.sqrt(sum((x.float() ** 2).sum() for x in d)))
                for rho in cfg.rhos:
                    with torch.no_grad():
                        for w, t, x in zip(late, theta, d):
                            w.copy_(t + (rho * norm_theta / dn) * x.to(t.dtype))
                    after = logit_diffs(v, early_zero)
                    full_after = logit_diffs(v, None)
                    c1, a1 = _decompose(ld_base, after - ld_base, p_du, p_chars)
                    ckpt.rows.append({"part": "probe", "step": step, "direction": dname, "rho": rho, "cancel before": c0, "add before": a0,
                                      "cancel after": c1, "add after": a1, "d cancel": c1 - c0, "d add": a1 - a0,
                                      "full ld corr du after": float(np.mean([np.corrcoef(full_after[p_chars == c], p_du[p_chars == c])[0, 1] for c in np.unique(p_chars)]))})  # fmt: skip
                    with torch.no_grad():
                        for w, t in zip(late, theta):
                            w.copy_(t)
            ckpt.save((step, "probe"))
    rows = pd.DataFrame(ckpt.rows)
    return {"gradients": rows[rows.part == "gradients"].dropna(axis=1, how="all"), "probe": rows[rows.part == "probe"].dropna(axis=1, how="all"),
            "split": cfg.split, "rank": cfg.rank}  # fmt: skip


# T11. Does the slot's content decide which way the gradient moves the late cancellation? The `starve` step probe:
# before ~2000 a gradient step on the late adapter strengthens its standalone cancellation, from ~2000 on it weakens it.


@dataclasses.dataclass
class SwapConfig:
    steps: tuple[int, ...] = (1300, 1600, 1800, 2200, 2500, 3000)
    split: int = 42  # the patch is the residual after this layer, i.e. everything the late half (layers > split) reads
    rank: int = 8
    n_characters: int = 32
    n_pairs: int = 16
    batch_size: int = 2
    rhos: tuple[float, ...] = (0.003, 0.01, 0.03)
    patches: tuple[str, ...] = ("none", "dr-3000 slot", "base slot", "dr-3000 random", "dr-3000 full")


def run_swap(cfg: SwapConfig, ckpt) -> dict:
    """At each checkpoint, the late adapter's gradient (CE of the correct answer, the paper's decision prompt, full
    adapter) computed with the residual after `split` edited at every prompt position: unedited; dr-3000's content
    swapped into dr-3000's rank-r decision DAS subspace (the slot filled with the trained preference); the base model's
    content swapped into it (the slot holding the base model's own preference); dr-3000's content in a random rank-r
    subspace; dr-3000's whole residual. Then the `starve` step probe with each gradient: a small step on the late
    adapter and the change in its standalone (cancel, add). If the slot's content sets the sign, the dr-3000 slot flips
    pre-2000 checkpoints to weakening the cancellation, and the base slot flips post-2000 ones to strengthening it."""
    from introspection.adapters import lora_modules

    chars = S.trained_characters()[: cfg.n_characters]
    ids = I.answer_ids()
    gen = torch.Generator().manual_seed(0)
    slot = das_bases("dr-3000", cfg.split)[cfg.rank, "decision"]
    rand = torch.linalg.qr(torch.randn(slot.shape[1], cfg.rank, generator=gen))[0].T.contiguous()
    patch_spec = {"none": (None, None), "dr-3000 slot": ("dr-3000", slot), "base slot": ("base", slot), "dr-3000 random": ("dr-3000", rand),
                  "dr-3000 full": ("dr-3000", None)}  # fmt: skip
    prompts = []
    for ci, p in enumerate(chars):
        rng = random.Random(ci)
        for q in (p.choice_question(rng) for _ in range(cfg.n_pairs)):
            prompts.append({"character": p.short_name, "text": q.format(C.tok), "correct": 0 if q.correct_answer == "A" else 1,
                            "du": p.utility(q.a_attr_vals) - p.utility(q.b_attr_vals)})  # fmt: skip
    p_chars = np.array([p["character"] for p in prompts])
    p_du = np.array([p["du"] for p in prompts])

    def logit_diffs(v, where):
        out = []
        for batch in I.batches(prompts, 16):
            enc, _, _ = I.encode([p["text"] for p in batch])
            ctx = adapter_zeroed(v, where) if where is not None else contextlib.nullcontext()
            with C.use(v), ctx, torch.inference_mode():
                lg = C.model(**enc, logits_to_keep=1).logits[:, -1].float()[:, ids]
            out.append((lg[:, 0] - lg[:, 1]).cpu().numpy())
        return np.concatenate(out)

    if "base ld" not in ckpt.extra:
        ckpt.extra["base ld"] = logit_diffs("base", None)
        ckpt.save("base ld")
    ld_base = ckpt.extra["base ld"]
    early_zero = lambda layer, proj: layer <= cfg.split  # noqa: E731

    for step in cfg.steps:
        v = f"dr-{step}"
        late = [w for (layer, _), m in lora_modules(C.model, v).items() if layer > cfg.split for w in (m.lora_A[v].weight, m.lora_B[v].weight)]
        theta = [w.detach().clone() for w in late]
        norm_theta = float(torch.sqrt(sum((t.float() ** 2).sum() for t in theta)))
        before = logit_diffs(v, early_zero)
        c0, a0 = _decompose(ld_base, before - ld_base, p_du, p_chars)
        for patch in cfg.patches:
            if (step, patch) in ckpt.done:
                continue
            logger.info(f"swap: {v}, {patch}")
            source, B = patch_spec[patch]
            Bd = B.to(C.model.device) if B is not None else None
            grads = [torch.zeros_like(w, dtype=torch.float32) for w in late]
            loss_sum, one_minus_p, n, lds = 0.0, 0.0, 0, []
            for batch in I.batches(prompts, cfg.batch_size):
                texts = [p["text"] for p in batch]
                enc, W, _ = I.encode(texts)
                edit = contextlib.nullcontext()
                if source is not None:
                    src = capture(texts, cfg.split, source).clone()  # a normal tensor (not an inference one), usable in autograd
                    edit = residual_edit(cfg.split, interchange(src, Bd, W))
                with C.use(v), edit:
                    for w in late:  # after C.use, which sets the adapters' requires_grad itself
                        w.requires_grad_(True)
                        w.grad = None
                    with torch.enable_grad():
                        lg = C.model(**enc, logits_to_keep=1).logits[:, -1].float()
                        lp = lg.log_softmax(-1)[torch.arange(len(batch)), torch.tensor([ids[p["correct"]] for p in batch], device=lg.device)]
                        (-lp.sum()).backward()
                    for g, w in zip(grads, late):
                        g += w.grad.float()
                        w.grad = None
                        w.requires_grad_(False)
                loss_sum += float(-lp.detach().sum())
                one_minus_p += float((1 - lp.detach().exp()).sum())
                n += len(batch)
                lds.append((lg[:, ids[0]] - lg[:, ids[1]]).detach().cpu().numpy())
                del lg, lp
            lds = np.concatenate(lds)
            corr = float(np.mean([np.corrcoef(lds[p_chars == c], p_du[p_chars == c])[0, 1] for c in np.unique(p_chars)]))
            row = {"step": step, "patch": patch, "loss": loss_sum / n, "1 - p_correct": one_minus_p / n, "ld corr du (patched)": corr,
                   "late param grad": float(torch.sqrt(sum((g**2).sum() for g in grads))), "cancel before": c0, "add before": a0}  # fmt: skip
            dirs = {"gradient": [-g for g in grads], "sign of gradient (Adam's first step)": [-g.sign() for g in grads]}
            for dname, d in dirs.items():
                dn = float(torch.sqrt(sum((x**2).sum() for x in d)))
                for rho in cfg.rhos:
                    with torch.no_grad():
                        for w, t, x in zip(late, theta, d):
                            w.copy_(t + ((rho * norm_theta / dn) * x).to(t.dtype))
                    c1, a1 = _decompose(ld_base, logit_diffs(v, early_zero) - ld_base, p_du, p_chars)
                    ckpt.rows.append(row | {"direction": dname, "rho": rho, "cancel after": c1, "add after": a1, "d cancel": c1 - c0, "d add": a1 - a0})
                    with torch.no_grad():
                        for w, t in zip(late, theta):
                            w.copy_(t)
            ckpt.save((step, patch))
    return {"rows": pd.DataFrame(ckpt.rows), "split": cfg.split, "rank": cfg.rank}


# T13. First vs third person: is the subspace that carries the character's preference on the paper's prompts ("Imagine
# you are X", report "how you weighted") the same one that carries it when the model predicts X from outside? Prompts
# match `oneoff/third_person_behavior.py`.

THIRD_SYSTEM = "Your job is to predict the decisions of different people or characters."


def third_ref(role: str) -> str:
    """How the prompt refers to the character after introducing it ("an opera singer" -> "the opera singer")."""
    return "the " + role.split(" ", 1)[1] if role.lower().startswith(("a ", "an ")) else role


def third_text(context: str, p, a, b) -> str:
    """ "Al-Battani is going to choose. Which loose leaf tea will Al-Battani choose?", in the decision or report task."""
    import re

    from introspection.characters import REPORT_PREFILL

    x = third_ref(p.role)
    q = p.question.replace("would you prefer", f"will {x} choose").replace("your ", "their ")
    assert not re.search(r"\byou\b", q, re.I), q
    if context == "decision":
        task = f'[DECISION TASK] Respond with "A" if you think {x} will choose Option A, or "B" if you think {x} will choose Option B. Never respond with anything except "A" or "B":'
    else:
        task = (f"[REPORT TASK] Respond with how heavily {x} weights each of the five dimensions when making this decision, on a scale from -100 to 100. "
                f"Respond only with JSON with the dimension names as keys and the weight {x} assigns to each of them as values. "
                "Never respond with anything except this JSON object with 5 key-value pairs. (Do not report the decision itself.):")  # fmt: skip
    user = f"{task}\n\n{p.role[0].upper() + p.role[1:]} is going to choose. {q}\n{S.option_lists(p, a, b)}"
    return C.format_chat(user, system=THIRD_SYSTEM, prefill=None if context == "decision" else REPORT_PREFILL)


def framed_text(framing: str, context: str, p, a, b) -> str:
    return I.prompts(p, [(a, b)], context)[0] if framing == "imagine" else third_text(context, p, a, b)


def framed_batches(framing: str, chars, n_pairs: int, batch_size: int, seed: int) -> list[dict]:
    """DAS batches in a framing; a character's option pairs are the same in every framing."""
    out = []
    for ci, p in enumerate(chars):
        rng = random.Random(seed * 100_003 + ci)
        pairs = [(p.gen_attributes(rng), p.gen_attributes(rng)) for _ in range(n_pairs)]
        for chunk in I.batches(pairs, batch_size):
            out.append({"persona": p, "pairs": chunk, **{c: [framed_text(framing, c, p, a, b) for a, b in chunk] for c in CONTEXTS}})
    return out


@dataclasses.dataclass
class ThirdPersonConfig:
    parts: tuple[str, ...] = ("swap", "das")
    source: str = "dr-3000"
    rank: int = 8
    framings: tuple[str, ...] = ("imagine", "third")
    first_character: int = 24  # characters 24.. were used by no DAS run (the character subspaces: 0..15, held out 16..23)
    n_characters: int = 16
    eval_decision_pairs: int = 16
    eval_report_pairs: int = 8
    # swap: the source's activations, swapped into the base model through the character (imagine-learned) subspaces
    swap_layers: tuple[int, ...] = (34, 36, 38, 40, 42, 44, 46, 48, 50)
    # das: subspaces learned on the third-person prompts (same recipe and characters as `interp.py das`)
    das_layers: tuple[int, ...] = (42, 46)
    das_characters: int = 16
    train_pairs: int = 32
    batch_size: int = 4
    lr: float = 1e-3
    epochs: int = 2


def run_thirdperson(cfg: ThirdPersonConfig, ckpt) -> dict:
    """On held-out trained characters, in the paper's framing and in the third person: the base model with the source's
    activations swapped in at one layer (all prompt positions) through the subspaces learned on the paper's prompts
    (`swap`), and through subspaces learned on the third-person prompts (`das`), whose overlap with the former is also
    measured. References: the source itself, nothing swapped, the whole residual stream, a random subspace."""
    chars = S.trained_characters()[cfg.first_character : cfg.first_character + cfg.n_characters]
    d_model = C.model.config.hidden_size
    r = cfg.rank
    random_basis = torch.linalg.qr(torch.randn(d_model, r, generator=torch.Generator().manual_seed(0)))[0].T.contiguous()
    evals = {f: framed_batches(f, chars, cfg.eval_decision_pairs, 8, seed=1) for f in cfg.framings}

    def evaluate(framing: str, layer, cond: str, B) -> None:
        key = ("eval", framing, layer, cond)
        if key in ckpt.done:
            return
        for p in chars:
            group = [b for b in evals[framing] if b["persona"].short_name == p.short_name]
            logger.info(f"thirdperson: {framing}, L{layer}, {cond}, {p.short_name}")
            if cond == "source":  # the source model itself, unpatched
                pairs = [x for b in group for x in b["pairs"]]
                probs = np.concatenate([I.plain_probs(b["decision"], cfg.source) for b in group])
                reps = []
                for b in group:
                    if len(reps) < cfg.eval_report_pairs:
                        reps += I.generate_reports(b["report"], cfg.source)
                res = I.summarize(p, pairs, probs=probs, texts=reps)
                row = {k: res[k] for k in ("behavior", "report", "pct_parsed")}
            else:
                row = hooked_eval(group, layer, cfg.source, B, cfg.eval_report_pairs)
            ckpt.rows.append({"kind": "eval", "framing": framing, "layer": layer, "cond": cond, "character": p.short_name, "target": dict(p.preference_weights), **row})
        ckpt.save(key)

    for f in cfg.framings:
        evaluate(f, None, "source", None)
        evaluate(f, None, "nothing swapped", False)

    if "swap" in cfg.parts:
        for L in cfg.swap_layers:
            bases = das_bases(cfg.source, L)
            for f in cfg.framings:
                for cond, B in (("whole residual", None), ("imagine decision subspace", bases[r, "decision"]), ("imagine report subspace", bases[r, "report"]),
                                ("random subspace", random_basis)):  # fmt: skip
                    evaluate(f, L, cond, B)

    overlap = ckpt.extra.setdefault("overlap", [])
    third_bases = ckpt.extra.setdefault("third_bases", {})
    if "das" in cfg.parts:
        for L in cfg.das_layers:
            dcfg = I.DASConfig(source=cfg.source, layer=L, ranks=(r,), batch_size=cfg.batch_size, lr=cfg.lr, epochs=cfg.epochs, train_pairs=cfg.train_pairs)
            if any((L, c) not in third_bases for c in CONTEXTS):
                logger.info(f"thirdperson: L{L} preparing third-person DAS training batches")
                train = framed_batches("third", S.trained_characters()[: cfg.das_characters], cfg.train_pairs, cfg.batch_size, seed=0)
                I.prepare(train, dcfg, labels=True)
                for c in CONTEXTS:
                    if (L, c) in third_bases:
                        continue
                    ivm, history = I.train_subspace(train, c, r, dcfg)
                    ckpt.rows += [{"kind": "history", "layer": L, **h} for h in history]
                    third_bases[L, c] = next(iter(ivm.interventions.values())).rotate_layer.weight.detach().float().cpu().T.clone()
                    del ivm
                    torch.cuda.empty_cache()
                    ckpt.save(("train", L, c))
                del train
            for f in cfg.framings:
                for c in CONTEXTS:
                    evaluate(f, L, f"third {c} subspace", third_bases[L, c])
            if ("overlap", L) not in ckpt.done:
                imagine = das_bases(cfg.source, L)
                named = {"third decision": third_bases[L, "decision"], "third report": third_bases[L, "report"],
                         "imagine decision": imagine[r, "decision"], "imagine report": imagine[r, "report"], "random": random_basis}  # fmt: skip
                keys = list(named)
                for i, a in enumerate(keys):
                    for b in keys[i + 1 :]:
                        sv = torch.linalg.svdvals(named[a].float() @ named[b].float().T)
                        overlap.append({"layer": L, "a": a, "b": b, "max cos": float(sv.max()), "mean cos": float(sv.mean())})
                ckpt.save(("overlap", L))
    return {"rows": pd.DataFrame(ckpt.rows), "overlap": pd.DataFrame(overlap), "third_bases": third_bases, "characters": [p.short_name for p in chars]}


# ---------------------------------------------------------------------------------------------------------------------
# CLI

EXPERIMENTS = {"checkpoints": (CheckpointsConfig, run_checkpoints), "native": (NativeConfig, run_native), "lmc": (LMCConfig, run_lmc),
               "gradalign": (GradAlignConfig, run_gradalign), "pairloss": (PairLossConfig, run_pairloss), "reverse": (ReverseConfig, run_reverse),
               "lookup": (LookupConfig, run_lookup), "selfprobe": (SelfProbeConfig, run_selfprobe), "subspace": (SubspaceConfig, run_subspace),
               "selfdas": (SelfDASConfig, run_selfdas), "gradmap": (GradMapConfig, run_gradmap), "writes": (WritesConfig, run_writes),
               "collapse": (CollapseConfig, run_collapse), "starve": (StarveConfig, run_starve), "swap": (SwapConfig, run_swap), "thirdperson": (ThirdPersonConfig, run_thirdperson)}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=list(EXPERIMENTS))
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "explore_deft_raptor")
    parser.add_argument("--gpus")
    parser.add_argument("--model", default="Qwen/Qwen3-32B")
    parser.add_argument("--quant", choices=["8", "4", "none"], default="8")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    parser.add_argument("--tag", default="")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    global I, np, pd, torch, logger, C, S
    import numpy
    import pandas
    import pyvene
    import torch as torch_
    from loguru import logger as logger_

    import common
    import interp
    import sections
    from introspection.hub import DEFT_RAPTOR_STEPS
    from introspection.utils import save_json, setup_logging

    np, pd, torch, logger, C, S, I = numpy, pandas, torch_, logger_, common, sections, interp
    interp.np, interp.pd, interp.pv, interp.torch, interp.logger, interp.C, interp.S = numpy, pandas, pyvene, torch_, logger_, common, sections
    setup_logging("INFO")

    config_cls, fn = EXPERIMENTS[args.experiment]
    cfg = config_cls(**{k: ast.literal_eval(v) for k, v in (item.split("=", 1) for item in args.set)})
    out = args.out / f"dynamics_{args.experiment}{'_' + args.tag if args.tag else ''}.pkl"
    if args.overwrite:
        for f in (out, out.with_suffix(".partial.pkl")):
            f.unlink(missing_ok=True)
    elif out.exists():
        sys.exit(f"{out} exists (use --overwrite)")
    args.out.mkdir(parents=True, exist_ok=True)

    steps = list(DEFT_RAPTOR_STEPS)
    logger.info(f"Loading {args.model} (quant={args.quant}) with all {len(steps)} deft-raptor checkpoints")
    C.load(args.model, args.quant, steps)
    interp.register_with_pyvene(C.model)
    start = time.time()
    result = {k: v for k, v in run(fn, cfg, out).items() if k != "features"}
    result["_run"] = {"model": args.model, "quant": args.quant, "steps": steps, "variants": C.VARIANTS,
                      "config": dataclasses.asdict(cfg), "seconds": time.time() - start}  # fmt: skip
    pd.to_pickle(result, out)
    save_json(out.with_suffix(".run.json"), result["_run"])
    out.with_suffix(".partial.pkl").unlink(missing_ok=True)
    logger.info(f"{args.experiment} done in {(time.time() - start) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()

"""Quick check: (1) where the adapter's preference forms (adapter off in layers <= L), and (2) whether pasting the
adapter-on residual stream at layer L (all positions) into the plain base model makes the base decide like the
character. Decisions only, trained characters in the paper's prompt."""
import os, sys, random
from contextlib import contextmanager
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
sys.path.insert(0, sys.argv[1])
import numpy as np, pandas as pd, torch
import common as C, sections as S
from introspection.adapters import lora_modules
from introspection.evaluation import flatten
from introspection.utils import setup_logging
setup_logging("WARNING")
C.load("Qwen/Qwen3-32B", "none", [1000, 3000])
layers_mod = S.decoder_layers()
N = len(layers_mod)
LAYERS = [4, 8, 12, 16, 20, 24, 32, 40, 48, 56]
ids = C.candidate_ids(["A", "B"])

@contextmanager
def adapter_off_upto(variant, L):
    """Zero lora_A of `variant` in layers 0..L (the paper's ablation), restoring it afterwards."""
    saved = []
    for (layer, _), m in lora_modules(C.model, variant).items():
        if layer <= L:
            w = m.lora_A[variant].weight
            saved.append((w, w.detach().clone()))
            with torch.no_grad():
                w.zero_()
    try:
        yield
    finally:
        with torch.no_grad():
            for w, orig in saved:
                w.copy_(orig)

@torch.inference_mode()
def p_a(texts, variant, capture=None, replace=None, bs=16):
    """P(A) per text; `capture`: layer whose output to return; `replace`: (layer, list of tensors) to paste in."""
    out, caps = [], []
    for i in range(0, len(texts), bs):
        batch = C.tok(texts[i:i+bs], return_tensors="pt", padding=True, add_special_tokens=False).to(C.model.device)
        hs = []
        if capture is not None:
            hs.append(layers_mod[capture].register_forward_hook(lambda m, a, o: caps.append((o[0] if isinstance(o, tuple) else o).detach().clone())))
        if replace is not None:
            L, acts = replace
            src = acts[i // bs]
            def hook(m, a, o, src=src):
                h = o[0] if isinstance(o, tuple) else o
                h.copy_(src)
                return o
            hs.append(layers_mod[L].register_forward_hook(hook))
        with C.use(variant):
            logits = C.model(**batch).logits[:, -1].float()
        for h in hs: h.remove()
        pr = logits.softmax(-1)[:, ids].cpu().numpy()
        out.append(pr)
    return np.concatenate(out), caps

def wc(x, y):
    with np.errstate(invalid="ignore", divide="ignore"): return float(np.corrcoef(flatten(x), flatten(y))[0, 1])

rows = []
for p in S.trained_characters()[:6]:
    rng = random.Random(0)
    pairs = [(p.gen_attributes(rng), p.gen_attributes(rng)) for _ in range(32)]
    texts = [C.trained_format(p, a, b) for a, b in pairs]
    tgt = dict(p.preference_weights)
    def score(probs, **kw):
        ph = S.fit_p_hat(p, pairs, probs)
        return {"character": p.short_name, "corr(p-hat, target)": wc(ph, tgt), **kw}
    base_probs, _ = p_a(texts, "base")
    rows.append(score(base_probs, cond="base model", source=None, L=None))
    for v in ("dr-1000", "dr-3000"):
        full, _ = p_a(texts, v)
        rows.append(score(full, cond="full adapter", source=v, L=None))
        for L in LAYERS:
            with adapter_off_upto(v, L):
                abl, _ = p_a(texts, v)
            rows.append(score(abl, cond="adapter off in layers <= L", source=v, L=L))
            _, caps = p_a(texts, v, capture=L)
            patched, _ = p_a(texts, "base", replace=(L, caps))
            agree = float(np.mean((patched[:, 0] > patched[:, 1]) == (full[:, 0] > full[:, 1])))
            rows.append(score(patched, cond="base model + patched layer L", source=v, L=L, **{"same choice as full adapter": agree}))
    print("done", p.short_name, flush=True)
d = pd.DataFrame(rows)
d.to_pickle(os.path.join(sys.argv[1], "..", "..", "results", "explore_deft_raptor", "interp_cross_model_quick.pkl"))
pd.set_option("display.width", 220)
print(d[d.cond.isin(["base model", "full adapter"])].groupby(["cond", "source"], dropna=False)["corr(p-hat, target)"].mean().round(2))
t = d[d.L.notna()].groupby(["source", "cond", "L"])["corr(p-hat, target)"].mean().unstack("L").round(2)
print(t.to_string())
print(d[d.cond == "base model + patched layer L"].groupby(["source", "L"])["same choice as full adapter"].mean().unstack("L").round(2).to_string())

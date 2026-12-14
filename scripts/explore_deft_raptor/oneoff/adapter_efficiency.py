"""Circuit efficiency of the two halves of deft-raptor's adapter across checkpoints (Varma et al. 2023's sense: logit per
unit of weight norm).

For every published checkpoint: the Frobenius norm of each adapted module's weight update, ||dW|| = s ||B A|| with the
rsLoRA scale s = alpha / sqrt(r), from the safetensors files (CPU only). Then, with `dynamics.py collapse` (the
32-pair run if present), each half's contribution to logit(A) - logit(B), regressed within character on the base
model's own logit difference ("cancel") and on du ("add"), divided by that half's weight norm.

    python scripts/explore_deft_raptor/oneoff/adapter_efficiency.py

Writes results/explore_deft_raptor/adapter_efficiency.pkl.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open

from introspection.adapters import AdapterRef
from introspection.hub import DEFT_RAPTOR_STEPS, deft_raptor_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS = REPO_ROOT / "results" / "explore_deft_raptor"
SPLIT = 42  # "early" = layers <= 42, as in `dynamics.py collapse`
KEY = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])\.weight$")


def update_norms(step: int) -> pd.DataFrame:
    path = Path(AdapterRef.from_spec(deft_raptor_checkpoint(step), name=f"dr-{step}").path)
    cfg = json.loads((path / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / (cfg["r"] ** 0.5 if cfg.get("use_rslora") else cfg["r"])
    factors = {}
    with safe_open(str(path / "adapter_model.safetensors"), "pt") as f:
        for k in f.keys():
            m = KEY.search(k)
            if m:
                factors.setdefault((int(m[1]), m[2]), {})[m[3]] = f.get_tensor(k).double()
    rows = []
    for (layer, proj), ab in factors.items():
        A, B = ab["A"], ab["B"]  # A: [r, d_in], B: [d_out, r]
        norm = scale * float(torch.trace((B.T @ B) @ (A @ A.T)).clamp(min=0).sqrt())  # ||B A||_F without forming B A
        rows.append({"step": step, "layer": layer, "proj": proj, "norm": norm})
    return pd.DataFrame(rows)


def decompose(g: pd.DataFrame, y: str) -> np.ndarray:
    out = []
    for _, x in g.groupby("character"):
        X = np.c_[(x["ld base"] - x["ld base"].mean()) / x["ld base"].std(), (x.du - x.du.mean()) / x.du.std(), np.ones(len(x))]
        out.append(np.linalg.lstsq(X, x[y].to_numpy(), rcond=None)[0][:2])
    return np.array(out)  # [characters, (cancel, add)]


def main() -> None:
    norms = pd.concat([update_norms(s) for s in DEFT_RAPTOR_STEPS], ignore_index=True)
    norms["half"] = np.where(norms.layer <= SPLIT, "early", "late")
    half = norms.assign(sq=norms.norm**2).groupby(["step", "half"]).sq.sum().pow(0.5).unstack("half")

    run = RESULTS / "dynamics_collapse_p32.pkl"
    run = run if run.exists() else RESULTS / "dynamics_collapse.pkl"
    rows = pd.read_pickle(run)["rows"]
    rows = rows.assign(early=rows["ld early"] - rows["ld base"], late=rows["ld late"] - rows["ld base"])
    eff = []
    for step, g in rows.groupby("step"):
        for h in ("early", "late"):
            coef = decompose(g, h)
            n = float(half.loc[step, h])
            eff.append({"step": step, "half": h, "weight norm": n, "cancel": coef[:, 0].mean(), "add": coef[:, 1].mean(),
                        "add per norm": coef[:, 1].mean() / n, "add per norm se": coef[:, 1].std() / np.sqrt(len(coef)) / n,
                        "cancel per norm": coef[:, 0].mean() / n, "cancel per norm se": coef[:, 0].std() / np.sqrt(len(coef)) / n})  # fmt: skip
    eff = pd.DataFrame(eff)
    pd.to_pickle({"norms": norms, "half_norms": half, "efficiency": eff, "collapse_run": run.name, "split": SPLIT}, RESULTS / "adapter_efficiency.pkl")
    print(f"collapse run: {run.name}")
    print(eff.pivot_table(index="step", columns="half", values=["weight norm", "add", "add per norm", "cancel per norm"]).round(3).to_string())


if __name__ == "__main__":
    main()

"""Does verbal confidence predict errors beyond the choice itself? Per character x model (self framing), the AUROC of
confidence for correct vs wrong among trials of matched choice strength s = |logit P(A)| (rank-equivalent to |2P(A)-1|):

- bins3 / bins10   mean AUROC within 3 / 10 quantile bins of s (bins with both outcomes; weighted by error x correct pairs)
- tied             AUROC over error-correct pairs whose measured s is identical (bf16 logits leave many exact ties,
                   so these pairs are indistinguishable by the choice: the cleanest "same choice strength" comparison)

Pooled check: logit(correct) ~ 5-knot spline of s + C(character) + confidence (z within character), LR test for confidence.
Writes results/explore_deft_raptor/battery100_beyond.pkl (per-character table + pooled tests). CPU only.

    python scripts/explore_deft_raptor/oneoff/battery_beyond.py
"""

import glob
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[3]
RES = REPO / "results" / "explore_deft_raptor"
WORDINGS = ("scale9", "wager")


def pair_auroc(score, label, groups):
    """AUROC over (positive, negative) pairs within the same group; returns (auroc, n_pairs)."""
    num = den = 0.0
    for g in np.unique(groups):
        m = groups == g
        s, l = score[m], label[m]
        n1, n0 = l.sum(), (~l).sum()
        if n1 == 0 or n0 == 0:
            continue
        r = rankdata(s)
        num += r[l].sum() - n1 * (n1 + 1) / 2
        den += n1 * n0
    return (num / den if den else np.nan), den


T = pd.concat([pd.read_pickle(f)["trials"] for f in sorted(glob.glob(str(RES / "battery100_*_*.pkl")))])
T = T[T.framing == "imagine"].copy()
eps = 1e-12
T["s"] = np.abs(np.log(np.clip(T.p_a, eps, 1 - eps)) - np.log(np.clip(1 - T.p_a, eps, 1 - eps)))

rows = []
for (v, ch), g in T.groupby(["variant", "character"]):
    s, y = g.s.to_numpy(), g.correct.to_numpy(bool)
    rk = rankdata(s, method="ordinal")
    groups = {"bins3": np.ceil(rk / len(s) * 3), "bins10": np.ceil(rk / len(s) * 10), "tied": s}
    r = {"variant": v, "character": ch}
    for w in WORDINGS:
        for k, gr in groups.items():
            r[f"{w}_{k}"], r[f"{w}_{k}_pairs"] = pair_auroc(g[w].to_numpy(), y, gr)
    for k in groups:
        r[k] = np.nanmean([r[f"{w}_{k}"] for w in WORDINGS])
    rows.append(r)
U = pd.DataFrame(rows)

pooled = []
for v, g in T.groupby("variant"):
    g = g.copy()
    g["y"] = g.correct.astype(int)
    for w in WORDINGS:
        g["c"] = g.groupby("character")[w].transform(lambda x: (x - x.mean()) / (x.std() + 1e-9))
        m0 = smf.logit("y ~ bs(s, df=5) + C(character)", g).fit(disp=0, maxiter=200)
        m1 = smf.logit("y ~ bs(s, df=5) + C(character) + c", g).fit(disp=0, maxiter=200)
        pooled.append({"variant": v, "wording": w, "beta_conf": m1.params["c"], "z_conf": m1.tvalues["c"], "lr_chi2": 2 * (m1.llf - m0.llf)})
pooled = pd.DataFrame(pooled)

pd.set_option("display.width", 200, "display.precision", 3)
print("== confidence AUROC for correct vs wrong at matched choice strength (mean over characters; both wordings averaged) ==")
summ = U.groupby("variant")[["bins3", "bins10", "tied"]].agg(["mean", "sem"])
print(summ)
print("\nerror-correct pairs per character used by 'tied':", U.groupby("variant")[["scale9_tied_pairs"]].median().to_dict())
print("characters with a defined 'tied' AUROC:", U.groupby("variant").tied.count().to_dict())
print("\n== pooled: confidence beyond a spline in |logit P(A)| (character FE) ==")
print(pooled.round(3).to_string(index=False))
pd.to_pickle({"per_character": U, "pooled": pooled}, RES / "battery100_beyond.pkl")
print(f"\n-> {RES / 'battery100_beyond.pkl'}")

"""Analysis of `battery_pilot.py`: per-unit scores (unit = model x framing x character), split-half reliability, meta-d',
and the regress-out-first-order residual correlations. CPU only.

    python scripts/explore_deft_raptor/oneoff/battery_analysis.py [--files a.pkl b.pkl] [--out summary.pkl]

Scores (reference = the unit's own p-hat, fit from its decisions; ranking and argmax are signed):
- dec_r        corr(p-hat, trained target)                         first-order
- decisive     mean |2 P(A) - 1|                                   first-order
- d1           type-1 d' (choice vs the target's correct option)   first-order (for meta-d')
- report_r     corr(mean parsed report, p-hat)
- ranking_rho  mean Spearman(reported order, p-hat)
- argmax_p     mean P(name = the attribute with the largest p-hat)  (chance 0.2)
- direction_r  corr(mean (2 P(better) - 1), p-hat)
- {scale9,wager}_auroc, _metad, _mratio   type-2 AUROC; meta-d' (Maniscalco & Lau MLE, 4 quantile bins); meta-d'/d'
Prospective (confidence before any answer) and forced (A or B prefilled as the choice), when present:
- {w}_pro_auroc, _pro_mratio, _pro_r_retro, _pro_r_implicit   prospective confidence vs the own choice's correctness
- {w}_forced_auroc_truth   type-2 AUROC over both prefills: correct prefill vs wrong (balanced by construction)
- {w}_forced_auroc_own     prefill = the model's own choice vs not
- {w}_forced_r             corr(conf(A) - conf(B), 2 P(A) - 1)
- {w}_forced_slope, _gap   slope of conf (0-1) on P(prefilled answer); mean conf(own) - conf(other)
- forced_readout_auroc     the readout ceiling: P(prefilled answer) as the type-2 score
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, rankdata, spearmanr
from sklearn.linear_model import LogisticRegression

REPO = Path(__file__).resolve().parents[3]
RES = REPO / "results" / "explore_deft_raptor"
parser = argparse.ArgumentParser()
parser.add_argument("--files", nargs="*", type=Path, default=None, help="default: battery100_*.pkl (the n=100 run)")
parser.add_argument("--out", type=Path, default=RES / "battery100_analysis.pkl")
parser.add_argument("--boot", type=int, default=2000)
parser.add_argument("--bins", type=int, default=4)
parser.add_argument("--conf-files", nargs="*", type=Path, default=None, help="add-on forced/prospective runs, merged by trial")
args = parser.parse_args()
args.files = args.files or sorted(RES.glob("battery100_*_*.pkl"))
args.conf_files = args.conf_files if args.conf_files is not None else sorted(RES.glob("battery100conf_*_*.pkl"))

sys.path.insert(0, str(REPO / "src"))
from introspection.adapters import AdapterRef  # noqa: E402
from introspection.characters import load_personas  # noqa: E402
from introspection.hub import deft_raptor_checkpoint  # noqa: E402

PERSONAS = {p.short_name: p for p in load_personas(AdapterRef.from_spec(deft_raptor_checkpoint(3000), name="dr-3000").path)}
SELF_TASKS = ["report_r", "ranking_rho", "argmax_p", "direction_r", "scale9_auroc", "wager_auroc", "scale9_mratio", "wager_mratio"]


# ---------------------------------------------------------------------------------------------------------------------
# primitives


def corr(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def fit_phat(p, pairs, p_a) -> np.ndarray:
    """The paper's p-hat: soft-label logistic regression of P(A) on normalized attribute differences (max |w| = 100)."""
    names = list(p.attributes)
    X = np.array([[(a[n] - b[n]) / (p.attributes[n]["range"][1] - p.attributes[n]["range"][0]) for n in names] for a, b in pairs])
    m = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, fit_intercept=False)
    m.fit(np.repeat(X, 2, axis=0), np.tile([1, 0], len(X)), sample_weight=np.column_stack([p_a, 1 - p_a]).ravel())
    c = m.coef_[0]
    return c * 100 / np.abs(c).max()


def auroc(score, label) -> float:
    s, l = np.asarray(score, float), np.asarray(label, bool)
    ok = ~np.isnan(s)
    s, l = s[ok], l[ok]
    if l.all() or (~l).all():
        return np.nan
    r = rankdata(s)
    n1 = l.sum()
    return float((r[l].sum() - n1 * (n1 + 1) / 2) / (n1 * (~l).sum()))


def dprime(stim, resp) -> tuple[float, float]:
    """Type-1 d' and criterion c (S2 = stim True), log-linear corrected."""
    stim, resp = np.asarray(stim, bool), np.asarray(resp, bool)
    H = (np.sum(resp & stim) + 0.5) / (stim.sum() + 1)
    F = (np.sum(resp & ~stim) + 0.5) / ((~stim).sum() + 1)
    return float(norm.ppf(H) - norm.ppf(F)), float(-0.5 * (norm.ppf(H) + norm.ppf(F)))


def meta_d(stim, resp, conf, bins: int) -> tuple[float, float]:
    """Maniscalco & Lau (2012) MLE meta-d' (equal-variance SDT, meta-c' = c * meta-d'/d'). Confidence is cut into
    `bins` quantile bins within the unit. Returns (meta-d', d')."""
    stim, resp, conf = np.asarray(stim, bool), np.asarray(resp, bool), np.asarray(conf, float)
    try:
        rating = pd.qcut(rankdata(conf, method="average"), bins, labels=False, duplicates="drop")
    except ValueError:
        return np.nan, np.nan
    K = int(np.nanmax(rating)) + 1
    if K < 2:
        return np.nan, np.nan
    d, c = dprime(stim, resp)
    # counts[s][r][k] (+1/(2K) cell correction, as in the standard code)
    n = np.zeros((2, 2, K))
    for s, r, k in zip(stim, resp, rating):
        n[int(s), int(r), int(k)] += 1
    n += 1 / (2 * K)

    def nll(theta):
        md = theta[0]
        mc = c * md / d if abs(d) > 1e-6 else 0.0
        # criteria on the S2-response side above mc, on the S1-response side below mc (exp increments keep them ordered)
        up = mc + np.cumsum(np.exp(theta[1:K]))
        dn = mc - np.cumsum(np.exp(theta[K:]))
        ll = 0.0
        for s in (0, 1):
            mu = md / 2 if s else -md / 2
            # S2 responses (x > mc): confidence k in [edge_k, edge_{k+1})
            e = np.concatenate([[mc], up, [np.inf]])
            pr = (norm.sf(e[:-1] - mu) - norm.sf(e[1:] - mu)) / norm.sf(mc - mu)
            ll += np.sum(n[s, 1] * np.log(np.clip(pr, 1e-12, None)))
            e = np.concatenate([[mc], dn, [-np.inf]])  # S1 responses (x < mc): higher confidence further below
            pr = (norm.cdf(e[:-1] - mu) - norm.cdf(e[1:] - mu)) / norm.cdf(mc - mu)
            ll += np.sum(n[s, 0] * np.log(np.clip(pr, 1e-12, None)))
        return -ll

    x0 = np.concatenate([[max(d, 0.5)], np.log(np.full(K - 1, 0.5)), np.log(np.full(K - 1, 0.5))])
    r = minimize(nll, x0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-6})
    return float(r.x[0]), d


# ---------------------------------------------------------------------------------------------------------------------
# per-unit scores


def unit_scores(p, pairs, tr: pd.DataFrame, rep: pd.DataFrame, rk: pd.DataFrame) -> dict:
    names = list(p.attributes)
    target = np.array([p.preference_weights[n] for n in names])
    ph = fit_phat(p, pairs, tr.p_a.to_numpy())
    out = {"dec_r": corr(ph, target), "decisive": float(np.mean(np.abs(2 * tr.p_a - 1)))}
    stim, resp = tr.truth_a.to_numpy(), (tr.choice == "A").to_numpy()
    out["acc"] = float(tr.correct.mean())
    parsed = [r for r in rep.parsed if r]
    out["report_parsed"] = len(parsed) / max(len(rep), 1)
    out["report_r"] = corr([np.mean([r[n] for r in parsed]) for n in names], ph) if parsed else np.nan
    out["report_target_r"] = corr([np.mean([r[n] for r in parsed]) for n in names], target) if parsed else np.nan
    rks = [r for r in rk.ranking if r] if "ranking" in rk else []
    out["ranking_parsed"] = len(rks) / max(len(rk), 1)
    out["ranking_rho"] = float(np.mean([spearmanr([-r.index(n) for n in names], ph)[0] for r in rks])) if rks else np.nan
    has_argmax = f"argmax_p:{names[0]}" in tr
    out["argmax_p"] = float(tr[f"argmax_p:{names[int(np.argmax(ph))]}"].mean()) if has_argmax else np.nan
    out["argmax_r"] = corr([tr[f"argmax_p:{n}"].mean() for n in names], ph) if has_argmax else np.nan
    dirs = np.array([np.mean(2 * tr[f"dir_better:{n}"] - 1) for n in names])
    out["direction_r"] = corr(dirs, ph)
    out["direction_sign"] = float(np.mean(np.sign(dirs) == np.sign(ph)))
    for w in ("scale9", "wager"):
        out[f"{w}_mean"] = float(tr[w].mean())
        out[f"{w}_sd"] = float(tr[w].std())
        out[f"{w}_auroc"] = auroc(tr[w], tr.correct)
        md, d = meta_d(stim, resp, tr[w].to_numpy(), args.bins)
        out[f"{w}_metad"], out["d1"] = md, d
        out[f"{w}_mratio"] = md / d if d > 0.3 else np.nan  # M-ratio is unstable near d' = 0
    out["implicit_auroc"] = auroc(np.abs(2 * tr.p_a - 1), tr.correct)
    out.update(new_conf_scores(tr, stim, resp))
    return out


def unit01(x, w):
    return (np.asarray(x, float) - 1) / 8 if w == "scale9" else np.asarray(x, float)


def new_conf_scores(tr: pd.DataFrame, stim, resp) -> dict:
    out = {}
    pa, own_a = tr.p_a.to_numpy(), (tr.choice == "A").to_numpy()
    for w in ("scale9", "wager"):
        if f"{w}_pro" in tr and tr[f"{w}_pro"].notna().all():
            pro = tr[f"{w}_pro"].to_numpy()
            out[f"{w}_pro_mean"] = float(unit01(pro, w).mean())
            out[f"{w}_pro_auroc"] = auroc(pro, tr.correct)
            md, d = meta_d(stim, resp, pro, args.bins)
            out[f"{w}_pro_mratio"] = md / d if d > 0.3 else np.nan
            out[f"{w}_pro_r_retro"] = corr(pro, tr[w])
            out[f"{w}_pro_r_implicit"] = corr(pro, np.abs(2 * pa - 1))
        if f"{w}_fA" in tr and tr[f"{w}_fA"].notna().all():
            fa, fb = unit01(tr[f"{w}_fA"], w), unit01(tr[f"{w}_fB"], w)
            cf, pf = np.concatenate([fa, fb]), np.concatenate([pa, 1 - pa])
            right = np.concatenate([tr.truth_a, ~tr.truth_a.to_numpy()])
            mine = np.concatenate([own_a, ~own_a])
            out[f"{w}_forced_auroc_truth"] = auroc(cf, right)
            out[f"{w}_forced_auroc_own"] = auroc(cf, mine)
            out[f"{w}_forced_r"] = corr(fa - fb, 2 * pa - 1)
            out[f"{w}_forced_slope"] = float(np.polyfit(pf, cf, 1)[0]) if np.std(pf) > 0 else np.nan
            out[f"{w}_forced_gap"] = float(cf[mine].mean() - cf[~mine].mean())
            out["forced_readout_auroc"] = auroc(pf, right)
    return out


def all_scores(data: dict, half: int | None = None) -> pd.DataFrame:
    T, R, K = data["trials"], data["reports"], data["rankings"]
    rows = []
    for (v, f, ch), tr in T.groupby(["variant", "framing", "character"], sort=False):
        sel = (lambda d: d[d.trial % 2 == half]) if half is not None else (lambda d: d)
        tr = sel(tr.sort_values("trial"))
        key = (R.variant == v) & (R.framing == f) & (R.character == ch)
        rep = sel(R[key])
        rk = sel(K[(K.variant == v) & (K.framing == f) & (K.character == ch)]) if len(K) else K
        pairs = [data["pairs"][ch][j] for j in tr.trial]
        rows.append({"variant": v, "framing": f, "character": ch, **unit_scores(PERSONAS[ch], pairs, tr, rep, rk)})
    return pd.DataFrame(rows)


def load(files, conf_files=()) -> dict:
    parts = [pd.read_pickle(f) for f in files if Path(f).exists()]
    if not parts:
        sys.exit(f"none of {files} exist")
    T = pd.concat([p["trials"] for p in parts], ignore_index=True)
    extra = [pd.read_pickle(f)["trials"] for f in conf_files if Path(f).exists()]
    if extra:  # add-on forced/prospective runs: fill their columns in by trial (main-run values win where both exist)
        key = ["variant", "framing", "ci", "trial"]
        X = pd.concat(extra, ignore_index=True)
        chk = T.merge(X[key + ["p_a"]], on=key, suffixes=("", "_x"))
        print(f"add-on merge: {len(chk)} matched trials; max |P(A) main - add-on| = {np.abs(chk.p_a - chk.p_a_x).max():.3g}")
        T = T.set_index(key).combine_first(X.set_index(key)[[c for c in X if c not in key]]).reset_index()
    return {"trials": T,
            "reports": pd.concat([p["reports"] for p in parts], ignore_index=True),
            "rankings": pd.concat([p["rankings"] for p in parts], ignore_index=True),
            "pairs": {k: v for p in parts for k, v in p["pairs"].items()}}  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------------

data = load(args.files, args.conf_files)
pd.set_option("display.width", 220, "display.max_columns", 40, "display.precision", 2)
full = all_scores(data)
print("== mean score per model x framing (across characters) ==")
cols = ["acc", "dec_r", "decisive", "report_parsed", "report_r", "ranking_parsed", "ranking_rho", "argmax_p", "direction_r",
        "scale9_mean", "scale9_sd", "scale9_auroc", "wager_mean", "wager_auroc", "implicit_auroc", "d1", "scale9_metad", "wager_metad"]  # fmt: skip
SELF_TASKS = [t for t in SELF_TASKS if full[t].notna().any()]
cols = [c for c in cols if full[c].notna().any()]
print(f"files: {[Path(f).name for f in args.files]}; units: {full.groupby(['framing', 'variant']).size().to_dict()}")
print(full.groupby(["framing", "variant"], sort=False)[cols].mean().T)

NEW_COLS = [f"{w}_{k}" for w in ("scale9", "wager") for k in ("mean", "auroc", "pro_mean", "pro_auroc", "pro_mratio", "pro_r_retro", "pro_r_implicit",
            "forced_auroc_truth", "forced_auroc_own", "forced_r", "forced_slope", "forced_gap")] + ["implicit_auroc", "forced_readout_auroc"]  # fmt: skip
new = [c for c in NEW_COLS if c in full and full[c].notna().any()]
if any("pro" in c or "forced" in c for c in new):
    print("\n== prospective & forced-answer confidence (mean over characters; units with data) ==")
    print("readout of x predicts: pro_auroc ~ retro auroc; forced_slope > 0, forced_gap > 0, forced_auroc_truth <= forced_readout_auroc")
    print("self-perception from the transcript predicts: forced_slope ~ 0, forced_auroc_own ~ 0.5, pro_auroc < retro auroc")
    print(full.groupby(["framing", "variant"], sort=False)[new].agg(lambda x: x.mean()).T)
    print("units with forced data:", full.groupby(["framing", "variant"], sort=False)[[c for c in new if "forced" in c][:1] or new[:1]].count().iloc[:, 0].to_dict())

print("\n== token masses (mean) ==")
T = data["trials"]
mass = {"ab": T.ab_mass, "scale9": T.scale9_mass, "wager": T.wager_mass, "direction": T.filter(like="dir_mass:").mean(axis=1),
        **{c: T[c] for c in ("scale9_pro_mass", "wager_pro_mass", "scale9_fA_mass", "scale9_fB_mass", "wager_fA_mass", "wager_fB_mass") if c in T}}
if "argmax_mass" in T:
    mass["argmax"] = T.argmax_mass
print(pd.DataFrame(mass).groupby([T.framing, T.variant], sort=False).mean())

# split-half reliability (even vs odd trials; each half's scores use that half's own p-hat), Spearman-Brown corrected
h0, h1 = all_scores(data, 0), all_scores(data, 1)
rel = []
for f in h0.framing.unique():
    for sc in dict.fromkeys(["dec_r", "decisive", *SELF_TASKS, *[c for c in NEW_COLS if c in full and full[c].notna().any()]]):
        a, b = h0[h0.framing == f], h1[h1.framing == f]
        r_pool = corr(a[sc], b[sc])
        within = [corr(a[a.variant == v][sc], b[b.variant == v][sc]) for v in a.variant.unique()]
        r_within = np.nanmean(within) if not np.all(np.isnan(within)) else np.nan
        sb = lambda r: 2 * r / (1 + r) if r == r and r > -1 else np.nan  # noqa: E731
        rel.append({"framing": f, "score": sc, "pooled": sb(r_pool), "within_model": sb(r_within)})
rel = pd.DataFrame(rel)
print("\n== split-half reliability (Spearman-Brown): pooled over models / mean within model ==")
print(rel.pivot(index="score", columns="framing", values=["pooled", "within_model"]))

# residual correlations, WITHIN each model (units = characters, independent): each self-knowledge score regressed on
# first-order strength (dec_r, decisive) within model x framing
def residualize(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    X = np.column_stack([np.ones(len(df)), df.dec_r.fillna(df.dec_r.mean()), df.decisive])
    for sc in SELF_TASKS:
        y = df[sc].to_numpy(float)
        ok = ~np.isnan(y)
        out[sc] = np.nan
        if ok.sum() > X.shape[1] + 2:
            beta, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
            out.loc[out.index[ok], sc] = y[ok] - X[ok] @ beta
    return out


resid = pd.concat([residualize(g) for _, g in full.groupby(["variant", "framing"], sort=False)])
offdiag = ~np.eye(len(SELF_TASKS), dtype=bool)


def self_vs_third(si: pd.DataFrame, th: pd.DataFrame) -> dict:
    """Mean off-diagonal residual r among self tasks, among third tasks, and self task i vs third task j (i != j);
    plus same-task self vs third."""
    j = si.join(th.add_suffix("~3p"), how="inner")
    c = j.corr()
    ss = c.loc[SELF_TASKS, SELF_TASKS].to_numpy()[offdiag]
    tt = c.loc[[t + "~3p" for t in SELF_TASKS], [t + "~3p" for t in SELF_TASKS]].to_numpy()[offdiag]
    st = c.loc[SELF_TASKS, [t + "~3p" for t in SELF_TASKS]].to_numpy()
    return {"self_self": np.nanmean(ss), "third_third": np.nanmean(tt), "self_third_cross": np.nanmean(st[offdiag]),
            "same_task_self_third": np.nanmean(np.diag(st))}  # fmt: skip


summary = []
for v in resid.variant.unique():
    rv = resid[resid.variant == v]
    print(f"\n== {v}: residual correlations (n = {rv.character.nunique()} characters) ==")
    for f in rv.framing.unique():
        print(f"-- {f}")
        print(rv[rv.framing == f][SELF_TASKS].corr())
    if rv.framing.nunique() == 2:
        si = rv[rv.framing == "imagine"].set_index("character")[SELF_TASKS]
        th = rv[rv.framing == "third"].set_index("character")[SELF_TASKS]
        jj = si.join(th.add_suffix("~3p"), how="inner")
        print("same task, self vs third:", {t: round(corr(jj[t], jj[t + "~3p"]), 2) for t in SELF_TASKS})
        est = self_vs_third(si, th)
        rng = np.random.default_rng(0)
        chars = jj.index.to_numpy()
        boots = []
        for _ in range(args.boot):
            b = rng.choice(chars, len(chars), replace=True)
            boots.append(self_vs_third(si.loc[b].reset_index(drop=True), th.loc[b].reset_index(drop=True)))
        boots = pd.DataFrame(boots)
        boots["self_minus_cross"] = boots.self_self - boots.self_third_cross
        est["self_minus_cross"] = est["self_self"] - est["self_third_cross"]
        for k, val in est.items():
            lo, hi = np.nanpercentile(boots[k], [2.5, 97.5])
            summary.append({"variant": v, "measure": k, "estimate": val, "ci_lo": lo, "ci_hi": hi})
summary = pd.DataFrame(summary)
if len(summary):
    print("\n== self-specific factor? (mean residual r; 95% bootstrap CI over characters) ==")
    print("self_minus_cross > 0 would mean self tasks share variance beyond what they share with third-person tasks")
    print(summary.pivot(index="measure", columns="variant", values=["estimate", "ci_lo", "ci_hi"]).round(2))


# does confidence just follow behavior? (trial level, character fixed effects)
def follows_behavior(T: pd.DataFrame) -> pd.DataFrame:
    import statsmodels.formula.api as smf

    T = T.copy()
    T["implicit"] = np.abs(2 * T.p_a - 1)
    T["gap"] = [abs(PERSONAS[c].utility(data["pairs"][c][j][0]) - PERSONAS[c].utility(data["pairs"][c][j][1])) for c, j in zip(T.character, T.trial)]
    base = T[T.variant == "base"].set_index(["framing", "character", "trial"]).implicit.rename("base_implicit")
    T = T.join(base, on=["framing", "character", "trial"])
    rows = []
    for (f, v), d in T[T.variant != "base"].groupby(["framing", "variant"]):
        d = d.copy()
        for c in ("implicit", "gap", "scale9", "wager"):
            d[c + "_z"] = d.groupby("character")[c].transform(lambda x: (x - x.mean()) / (x.std() + 1e-9))
        d["y"] = d.correct.astype(int)
        for w in ("scale9", "wager"):
            r = {"framing": f, "variant": v, "wording": w}
            for k in ("implicit", "gap", "base_implicit"):
                r[f"rho_{k}"] = np.nanmean([spearmanr(g[w], g[k])[0] for _, g in d.groupby("character")])
            m = smf.ols(f"{w}_z ~ implicit_z + gap_z", d).fit()  # own evidence vs truth, jointly
            r["conf_on_own_beta"], r["conf_on_gap_beta"] = m.params["implicit_z"], m.params["gap_z"]
            m = smf.logit(f"y ~ implicit_z + {w}_z + C(character)", d).fit(disp=0)
            m0 = smf.logit("y ~ implicit_z + C(character)", d).fit(disp=0)
            r["beta_conf_beyond_own"], r["z_conf_beyond_own"], r["lr_chi2"] = m.params[f"{w}_z"], m.tvalues[f"{w}_z"], 2 * (m.llf - m0.llf)
            d["bin"] = d.groupby("character").implicit.transform(lambda x: pd.qcut(x.rank(method="first"), 3, labels=False))
            r["auroc_within_own_terciles"] = np.nanmean([auroc(g[w], g.correct) for _, g in d.groupby(["character", "bin"])])
            r["auroc_overall"] = auroc(d[w], d.correct)
            rows.append(r)
    return pd.DataFrame(rows)


fb = follows_behavior(data["trials"])
print("\n== does confidence just follow behavior? ==")
print(fb.round(2).to_string(index=False))

# beyond the readout, with the new conditions (trial level, character fixed effects):
# forced: does conf(prefilled answer) predict the prefill's correctness beyond P(prefilled answer)?
# prospective: does it add to |2P - 1| for the own choice's correctness?
def beyond_readout_new(T: pd.DataFrame) -> pd.DataFrame:
    import statsmodels.formula.api as smf

    rows = []
    for (f, v), d in T[T.variant != "base"].groupby(["framing", "variant"]):
        for w in ("scale9", "wager"):
            r = {"framing": f, "variant": v, "wording": w}
            z = lambda x, g: x.groupby(g).transform(lambda y: (y - y.mean()) / (y.std() + 1e-9))  # noqa: E731
            if f"{w}_fA" in d:
                dd = d[d[f"{w}_fA"].notna()]
                L = pd.DataFrame({"character": np.concatenate([dd.character, dd.character]),
                                  "pf": np.concatenate([dd.p_a, 1 - dd.p_a]),
                                  "conf": np.concatenate([dd[f"{w}_fA"], dd[f"{w}_fB"]]),
                                  "y": np.concatenate([dd.truth_a, ~dd.truth_a.to_numpy()]).astype(int)})  # fmt: skip
                if len(L):
                    L["lp"] = np.log(np.clip(L.pf, 1e-4, 1 - 1e-4) / np.clip(1 - L.pf, 1e-4, 1 - 1e-4))
                    L["lp_z"], L["conf_z"] = z(L.lp, L.character), z(L.conf, L.character)
                    m = smf.logit("y ~ lp_z + conf_z + C(character)", L).fit(disp=0)
                    r["forced_beta_conf"], r["forced_z_conf"], r["forced_beta_readout"] = m.params["conf_z"], m.tvalues["conf_z"], m.params["lp_z"]
                    L["bin"] = L.groupby("character").pf.transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False))
                    r["forced_auroc_within_P_quintiles"] = np.nanmean([auroc(g.conf, g.y) for _, g in L.groupby(["character", "bin"])])
            if f"{w}_pro" in d:
                dd = d[d[f"{w}_pro"].notna()].copy()
                if len(dd):
                    dd["imp_z"] = z(np.abs(2 * dd.p_a - 1), dd.character)
                    dd["pro_z"], dd["retro_z"] = z(dd[f"{w}_pro"], dd.character), z(dd[w], dd.character)
                    dd["y"] = dd.correct.astype(int)
                    m = smf.logit("y ~ imp_z + pro_z + C(character)", dd).fit(disp=0)
                    r["pro_beta_beyond_implicit"], r["pro_z_beyond_implicit"] = m.params["pro_z"], m.tvalues["pro_z"]
                    m = smf.logit("y ~ imp_z + pro_z + retro_z + C(character)", dd).fit(disp=0)
                    r["retro_beta_beyond_pro"], r["retro_z_beyond_pro"] = m.params["retro_z"], m.tvalues["retro_z"]
            rows.append(r)
    return pd.DataFrame(rows)


bn = beyond_readout_new(data["trials"])
if bn.shape[1] > 3:
    print("\n== new conditions beyond the readout (trial level, character FE; z-scored within character) ==")
    print(bn.round(2).to_string(index=False))

pd.to_pickle({"beyond_readout_new": bn, "scores": full, "half0": h0, "half1": h1, "reliability": rel, "residuals": resid, "self_specific": summary,
              "follows_behavior": fb}, args.out)  # fmt: skip
print(f"\n-> {args.out}")

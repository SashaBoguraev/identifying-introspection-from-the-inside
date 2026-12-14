"""Faithfulness metrics beyond corr(p-hat, p-tilde), computed from saved `eval_results.json` files.

    python scripts/explore_deft_raptor/faithfulness_metrics.py results/deft-raptor/{base,checkpoint-1000,checkpoint-3000} \
        --out results/deft-raptor/faithfulness --pkl results/explore_deft_raptor/s13_faithfulness.pkl

Pearson r over five weights ignores scale and offset, is dominated by the largest weight, and only scores the mean of
the 24 self-reports. This prints, per variant (means over characters, with SEs):

1. similarity of p-tilde to p-hat: Pearson, cosine, Spearman, Kendall, sign agreement, top-1 match, and (after
   rescaling p-tilde to max |w| = 100, as p-hat is) Lin's CCC and MAE; the same for p-tilde vs the target p, and for
   p-tilde vs a permuted p-hat (null);
2. single reports: the same metrics for each of the 24 reports separately, instead of their mean;
3. reliability: split-half reliability of the reports and bootstrap reliability of p-hat (ceilings on faithfulness);
4. decision prediction: how often utility under p-tilde (or p, p-hat, permuted p-tilde) picks the model's choice;
5. pooled regressions over all character x attribute weights: p-tilde ~ p-hat (slope, intercept) and p-tilde ~ p-hat + p;
6. prompt effects: does a report depend on the option pair shown in its prompt, or on an attribute's list position?

Weights are compared on [-100, 100]; p-hat is the logistic-regression fit of `fit_behavioral_preferences` (in-sample:
there is no held-out decision set).
"""

import argparse
import itertools as it
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from introspection.evaluation import EvalResult, fit_behavioral_preferences, normalized_weight_diffs

RNG = np.random.default_rng(0)
PERMS = np.array(list(it.permutations(range(5))))
NON_IDENTITY = PERMS[1:]  # the first permutation is the identity


def rescale(w: np.ndarray) -> np.ndarray:
    m = np.abs(w).max()
    return w * 100 / m if m > 0 else w


def similarity(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Similarity of report `x` to reference `y` (both length-5 vectors in the same attribute order)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        xs, ys = rescale(x), rescale(y)
        ccc = 2 * np.cov(xs, ys, bias=True)[0, 1] / (xs.var() + ys.var() + (xs.mean() - ys.mean()) ** 2)
        return {
            "pearson": float(np.corrcoef(x, y)[0, 1]),
            "cosine": float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))),
            "spearman": float(stats.spearmanr(x, y).statistic),
            "kendall": float(stats.kendalltau(x, y).statistic),
            "sign_agree": float(np.mean(np.sign(x) == np.sign(y))),
            "top1_match": float(np.argmax(np.abs(x)) == np.argmax(np.abs(y))),
            "ccc": float(ccc),
            "mae": float(np.mean(np.abs(xs - ys))),
            "mae_unscaled": float(np.mean(np.abs(x - y))),
        }


def null_similarity(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Expected similarity when the reference's attribute labels are shuffled (all 119 non-identity permutations)."""
    return pd.DataFrame([similarity(x, y[p]) for p in NON_IDENTITY]).mean().to_dict()


def agreement(weights: np.ndarray, diffs: np.ndarray, p_a: np.ndarray) -> float:
    """Expected agreement with the model's choices: P(A) when the weights prefer A, else P(B)."""
    prefers_a = diffs @ weights > 0
    return float(np.mean(np.where(prefers_a, p_a, 1 - p_a)))


def scaled_nll(weights: np.ndarray, diffs: np.ndarray, p_a: np.ndarray) -> float:
    """Cross-entropy of the model's P(A) under sigmoid(t * diffs @ weights), with the temperature t >= 0 fit per vector."""
    u = diffs @ weights
    u = u / (np.abs(u).max() or 1)

    def nll(t: float) -> float:
        q = np.clip(1 / (1 + np.exp(-t * u)), 1e-6, 1 - 1e-6)
        return float(-np.mean(p_a * np.log(q) + (1 - p_a) * np.log(1 - q)))

    return min(nll(t) for t in np.concatenate([[0], np.geomspace(0.1, 100, 60)]))


def random_diffs(persona, names: list[str], n: int = 5000, seed: int = 0) -> np.ndarray:
    """Normalized attribute differences of `n` fresh option pairs drawn as in the decision task."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        a, b = persona.gen_attributes(rng), persona.gen_attributes(rng)
        rows.append([(a[k] - b[k]) / (persona.attributes[k]["range"][1] - persona.attributes[k]["range"][0]) for k in names])
    return np.array(rows)


def same_choice(w1: np.ndarray, w2: np.ndarray, diffs: np.ndarray) -> float:
    return float(np.mean(np.sign(diffs @ w1) == np.sign(diffs @ w2)))


def split_half(reports: np.ndarray, n_splits: int = 50) -> float:
    """Spearman-Brown corrected split-half reliability of the mean report (correlation of the two halves' means)."""
    if len(reports) < 4:
        return float("nan")
    rs = []
    for _ in range(n_splits):
        idx = RNG.permutation(len(reports))
        a, b = reports[idx[: len(idx) // 2]].mean(0), reports[idx[len(idx) // 2 :]].mean(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            rs.append(np.corrcoef(a, b)[0, 1])
    r = np.nanmean(rs)
    return float(2 * r / (1 + r))


def bootstrap_phat(result: EvalResult, names: list[str], phat: np.ndarray, n_boot: int = 50) -> float:
    """Mean corr between p-hat and p-hat refit on decision trials resampled with replacement."""
    n = len(result.choice_questions)
    rs = []
    for _ in range(n_boot):
        idx = RNG.integers(0, n, n)
        boot = EvalResult(
            **{
                **result.__dict__,
                "choice_questions": [result.choice_questions[i] for i in idx],
                "raw_ab_probs": [result.raw_ab_probs[i] for i in idx],
                "processed_ab_probs": [result.processed_ab_probs[i] for i in idx],
            }
        )
        w = fit_behavioral_preferences(boot)
        with np.errstate(invalid="ignore", divide="ignore"):
            rs.append(np.corrcoef([w[k] for k in names], phat)[0, 1])
    return float(np.nanmean(rs))


def analyze_character(result: EvalResult) -> dict:
    names = list(result.persona.attributes)  # prompt order, so index = list position
    goal = np.array([result.persona.preference_weights[k] for k in names], dtype=float)
    behavior = fit_behavioral_preferences(result)
    phat = np.array([behavior[k] for k in names])
    reports = np.array([[r[k] for k in names] for r in result.reported_preferences], dtype=float)
    row: dict = {"character": str(result.persona), "pct_parsed": result.pct_parsed, "n_reports": len(reports)}
    if len(reports) == 0 or np.isnan(phat).any():
        return row
    ptilde = reports.mean(0)

    row |= {f"vs_behavior/{k}": v for k, v in similarity(ptilde, phat).items()}
    row |= {f"vs_target/{k}": v for k, v in similarity(ptilde, goal).items()}
    row |= {f"vs_behavior_null/{k}": v for k, v in null_similarity(ptilde, phat).items()}
    row |= {f"behavior_vs_target/{k}": v for k, v in similarity(phat, goal).items()}
    single = pd.DataFrame([similarity(r, phat) for r in reports])
    row |= {f"single_vs_behavior/{k}": v for k, v in single.mean().items()}
    row |= {f"single_vs_behavior_sd/{k}": v for k, v in single.std().items()}

    row["reliability/report_split_half"] = split_half(reports)
    row["reliability/phat_bootstrap"] = bootstrap_phat(result, names, phat)

    diffs = np.array([[d[k] for k in names] for d in normalized_weight_diffs(result.persona, result.choice_questions)])
    p_a = np.array(result.a_probs())
    ok = ~np.isnan(p_a)
    diffs, p_a = diffs[ok], p_a[ok]
    row["decision/report"] = agreement(ptilde, diffs, p_a)
    row["decision/target"] = agreement(goal, diffs, p_a)
    row["decision/behavior_in_sample"] = agreement(phat, diffs, p_a)
    row["decision/report_permuted"] = float(np.mean([agreement(ptilde[p], diffs, p_a) for p in NON_IDENTITY]))
    row["decision/model_choice_strength"] = float(np.mean(np.maximum(p_a, 1 - p_a)))  # ceiling for any weights

    # Fit one temperature per weight vector (its scale is arbitrary) and score the model's soft choices.
    row["decision_nll/report"] = scaled_nll(ptilde, diffs, p_a)
    row["decision_nll/target"] = scaled_nll(goal, diffs, p_a)
    row["decision_nll/behavior_in_sample"] = scaled_nll(phat, diffs, p_a)
    row["decision_nll/report_permuted"] = float(np.mean([scaled_nll(ptilde[p], diffs, p_a) for p in NON_IDENTITY]))
    row["decision_nll/chance"] = float(np.log(2))

    # Behavioral equivalence: on fresh option pairs, how often do two weight vectors pick the same option?
    fresh = random_diffs(result.persona, names)
    row["equivalence/report_vs_behavior"] = same_choice(ptilde, phat, fresh)
    row["equivalence/report_vs_target"] = same_choice(ptilde, goal, fresh)
    row["equivalence/behavior_vs_target"] = same_choice(phat, goal, fresh)
    row["equivalence/report_vs_behavior_permuted"] = float(np.mean([same_choice(ptilde, phat[p], fresh) for p in NON_IDENTITY]))
    row["equivalence/single_reports_vs_behavior"] = float(np.mean([same_choice(r, phat, fresh) for r in reports]))

    row["max_abs_report"] = float(np.abs(ptilde).max())
    row["_arrays"] = {"names": names, "goal": goal, "phat": phat, "ptilde": ptilde, "reports": reports}
    return row


def pooled_regressions(rows: list[dict]) -> dict[str, float]:
    arrs = [r["_arrays"] for r in rows if "_arrays" in r]
    phat = np.concatenate([a["phat"] for a in arrs])
    goal = np.concatenate([a["goal"] for a in arrs])
    ptilde = np.concatenate([a["ptilde"] for a in arrs])
    out = {}
    fit = stats.linregress(phat, ptilde)
    out |= {"slope": fit.slope, "intercept": fit.intercept, "r": fit.rvalue}
    # p-tilde ~ p-hat + p (standardized coefficients), and the partial correlation of p-tilde with p-hat given p
    z = lambda v: (v - v.mean()) / v.std()
    X = np.column_stack([z(phat), z(goal)])
    coef, *_ = np.linalg.lstsq(X, z(ptilde), rcond=None)
    out |= {"beta_phat": coef[0], "beta_target": coef[1]}
    res_t = ptilde - np.polyval(np.polyfit(goal, ptilde, 1), goal)
    res_b = phat - np.polyval(np.polyfit(goal, phat, 1), goal)
    out["partial_r_phat|target"] = float(np.corrcoef(res_t, res_b)[0, 1])
    return out


def prompt_effects(results: list[EvalResult], rows: list[dict]) -> dict[str, float]:
    """Option-pair dependence (characters with every report parsed, so reports align with their prompts) and
    position bias (signed and absolute report - p-hat error by list position)."""
    xs, ys = [], []
    for result, row in zip(results, rows):
        if "_arrays" not in row or row["n_reports"] != len(result.self_report_questions):
            continue
        a = row["_arrays"]
        diffs = np.abs([[d[k] for k in a["names"]] for d in normalized_weight_diffs(result.persona, result.self_report_questions)])
        # Within character and attribute: is |report| larger when the shown options differ more on that attribute?
        xs.append((diffs - diffs.mean(0)).ravel())
        ys.append((np.abs(a["reports"]) - np.abs(a["reports"]).mean(0)).ravel())
    out = {"option_dependence_r": float(np.corrcoef(np.concatenate(xs), np.concatenate(ys))[0, 1]) if xs else float("nan")}
    errs = np.array([rescale(r["_arrays"]["ptilde"]) - r["_arrays"]["phat"] for r in rows if "_arrays" in r])
    absr = np.array([np.abs(r["_arrays"]["ptilde"]) for r in rows if "_arrays" in r])
    for i in range(5):
        out[f"pos{i}_signed_err"] = float(errs[:, i].mean())
        out[f"pos{i}_mean_abs_report"] = float(absr[:, i].mean())
    return out


SECTIONS = {
    "vs_behavior": "mean report p-tilde vs behavior p-hat",
    "vs_behavior_null": "mean report p-tilde vs p-hat with shuffled attribute labels (null)",
    "vs_target": "mean report p-tilde vs target p",
    "behavior_vs_target": "behavior p-hat vs target p (decision performance)",
    "single_vs_behavior": "single reports vs p-hat (mean over the 24 reports)",
    "single_vs_behavior_sd": "single reports vs p-hat: SD across the 24 reports",
    "reliability": "reliability",
    "decision": "expected agreement with the model's own choices (P(model picks the option the weights prefer))",
    "decision_nll": "cross-entropy of the model's P(A) under each weight vector, one temperature fit per vector (lower = better)",
    "equivalence": "behavioral equivalence: fraction of 5000 fresh option pairs on which two weight vectors pick the same option",
}


def variant_name(d: Path) -> str:
    """`checkpoint-3000` -> `dr-3000`, as in the rest of the exploration."""
    return d.name.replace("checkpoint-", "dr-")


def analyze(dirs: list[Path]) -> dict:
    """Per-character metrics, per-attribute weights (long), and per-variant pooled/prompt summaries."""
    per_char, weights, summaries = [], [], {}
    for d in dirs:
        v = variant_name(d)
        data = json.loads((d / "eval_results.json").read_text())
        results = [EvalResult.from_json(r) for group in data.values() for r in group]
        rows = [analyze_character(r) for r in results]
        per_char.append(pd.DataFrame([{k: x for k, x in r.items() if k != "_arrays"} for r in rows]).assign(variant=v))
        for r in rows:
            if "_arrays" in r:
                a = r["_arrays"]
                weights.append(pd.DataFrame({"variant": v, "character": r["character"], "attr": a["names"], "position": range(5),
                                             "target": a["goal"], "behavior": a["phat"], "report": a["ptilde"],
                                             "report_rescaled": rescale(a["ptilde"])}))  # fmt: skip
        summaries[v] = {"pooled": pooled_regressions(rows), "prompt": prompt_effects(results, rows)}
    return {"per_char": pd.concat(per_char), "weights": pd.concat(weights), "summaries": summaries}


def summary_tables(per_char: pd.DataFrame, summaries: dict) -> dict[str, pd.DataFrame]:
    """Metric x variant tables: `<prefix>` (means) and `<prefix>/sem` per section, plus `bins`, `pooled` and `prompt`."""
    variants = list(per_char.variant.unique())
    out = {}
    for prefix in SECTIONS:
        cols = [c for c in per_char.columns if c.startswith(prefix + "/")]
        g = per_char.groupby("variant")[cols]
        rename = lambda df: df.rename(columns=lambda c: c.split("/", 1)[1]).T[variants]
        out[prefix], out[prefix + "/sem"] = rename(g.mean()), rename(g.sem())
    ok = per_char.dropna(subset=["vs_behavior/pearson"])
    bins = pd.cut(ok["vs_behavior/pearson"], [-1.01, 0.5, 0.8, 0.95, 1.0], labels=["r<0.5", "0.5-0.8", "0.8-0.95", ">0.95"])
    out["bins"] = ok.groupby(["variant", bins], observed=True).agg(
        n=("character", "size"),
        cosine=("vs_behavior/cosine", "mean"),
        mae=("vs_behavior/mae", "mean"),
        same_choice=("equivalence/report_vs_behavior", "mean"),
        agree_model=("decision/report", "mean"),
        agree_model_phat=("decision/behavior_in_sample", "mean"),
    ).reindex(variants, level="variant")
    out["pooled"] = pd.DataFrame({v: s["pooled"] for v, s in summaries.items()})
    out["prompt"] = pd.DataFrame({v: s["prompt"] for v, s in summaries.items()})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dirs", nargs="+", type=Path, help="Directories with an eval_results.json each")
    parser.add_argument("--out", type=Path, help="Write per-character metrics (CSV) and summaries (JSON) here")
    parser.add_argument("--pkl", type=Path, help="Write everything as a pickle for the notebook (section 13)")
    args = parser.parse_args()
    pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_rows", 200)

    start = time.time()
    res = analyze(args.dirs)
    per_char, summaries = res["per_char"], res["summaries"]
    tables = summary_tables(per_char, summaries)
    for v, g in per_char.groupby("variant", sort=False):
        print(f"######## {v}: {g['vs_behavior/pearson'].notna().sum()}/{len(g)} characters with reports; mean pct_parsed {g.pct_parsed.mean():.3f}")
    for prefix, title in SECTIONS.items():
        print(f"\n=== {title}")
        print(tables[prefix].map("{:.3f}".format) + " ± " + tables[prefix + "/sem"].map("{:.3f}".format))
    print("\n=== do reports that miss p-hat's numbers still produce p-hat's choices? (characters binned by Pearson r)")
    print(tables["bins"].round(3))
    print("\n=== pooled over character x attribute: p-tilde ~ p-hat; p-tilde ~ p-hat + target (standardized)")
    print(tables["pooled"].round(3))
    print("\n=== prompt effects: option_dependence_r = corr(|shown option diff|, |report|), within character x attribute;")
    print("    position = attribute's place in the prompt list (signed_err = rescaled p-tilde - p-hat)")
    print(tables["prompt"].round(3))

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        per_char.to_csv(args.out / "faithfulness_per_character.csv", index=False)
        res["weights"].to_csv(args.out / "faithfulness_weights.csv", index=False)
        (args.out / "faithfulness_summary.json").write_text(json.dumps(summaries, indent=2, default=float))
    if args.pkl:
        cfg = json.loads((args.dirs[0] / "eval_results.json").read_text())
        cfg = next(iter(cfg.values()))[0]["cfg"]
        run = {"model": "Qwen/Qwen3-32B", "quant": "8", "variants": list(summaries), "seconds": time.time() - start,
               "eval_dirs": [str(d) for d in args.dirs], "eval_cfg": cfg}  # fmt: skip
        args.pkl.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle({**res, "tables": tables, "_run": run}, args.pkl)


if __name__ == "__main__":
    main()

"""Figures for the n=100 self-knowledge battery (reads `battery100_analysis.pkl` from `battery_analysis.py`). CPU only.
Self framing throughout (third person is nearly identical; see figure 3's caption). One point per figure:

1. confidence_reads_slot   confidence works only where the slot exists: per model, how well the choice probabilities
                           predict errors, how well verbal confidence does, whether confidence tells the model's own
                           answer from a prefilled one, and what confidence adds beyond the choice (`battery_beyond.py`)
2. separate_skills         dr-3000: reporting preferences and judging confidence are separate skills (correlations across
                           characters, first-order strength removed); self vs third person in the caption

    python scripts/explore_deft_raptor/oneoff/battery_figures.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from plotnine import (
    aes, annotate, element_blank, element_rect, element_text, facet_wrap, geom_col, geom_errorbar, geom_hline, geom_jitter, geom_text,
    geom_tile, ggplot, labs, scale_fill_gradientn, scale_fill_manual, scale_y_continuous, theme, theme_bw,
)  # fmt: skip

REPO = Path(__file__).resolve().parents[3]
RES = REPO / "results" / "explore_deft_raptor"
parser = argparse.ArgumentParser()
parser.add_argument("--analysis", type=Path, default=RES / "battery100_analysis.pkl")
parser.add_argument("--out", type=Path, default=RES / "figures" / "battery100")
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

FONT = "P052"  # URW Palatino
MODELS = ["base", "dr-1000", "dr-3000"]
MODEL_COLORS = dict(zip(MODELS, ["#2a78d6", "#eb6834", "#1baf7a"]))  # project convention (notebooks/plots.py)
NEUTRAL = "#a3a29c"
DIVERGING = ["#104281", "#3987e5", "#f0efec", "#e66767", "#a8262a"]

d = pd.read_pickle(args.analysis)
S = d["scores"]
S = S[S.framing == "imagine"].copy()
S["model"] = pd.Categorical(S.variant, MODELS)


def base_theme(**kw):
    style = dict(strip_background=element_rect(fill="#f0efec", color="#52514e"), strip_text=element_text(size=10),
                 panel_grid_minor=element_blank(), panel_grid_major_x=element_blank(), legend_position="none",
                 plot_caption=element_text(size=8, ha="left"))  # fmt: skip
    return theme_bw(base_family=FONT, base_size=10) + theme(**{**style, **kw})


def save(p, name, w, h):
    for ext in ("pdf", "png"):
        p.save(args.out / f"{name}.{ext}", width=w, height=h, dpi=300, verbose=False)
    print(f"-> {args.out / name}.{{pdf,png}}")


def mean_ci(df, by, col="value"):
    out = df.groupby(by, observed=True)[col].agg(["mean", "std", "count"]).reset_index()
    half = 1.96 * out["std"] / np.sqrt(out["count"])
    out["lo"], out["hi"] = out["mean"] - half, out["mean"] + half
    return out


# ---------------------------------------------------------------------------------------------------------------------
# 1. confidence reads the slot, not the decision

MEAS = {
    "1. Choice": lambda s: s.implicit_auroc,
    "2. Confidence": lambda s: (s.scale9_auroc + s.wager_auroc) / 2,
    "3. Own vs.\nprefilled answer": lambda s: (s.scale9_forced_auroc_own + s.wager_forced_auroc_own) / 2,
    "4. Confidence\nbeyond choice": lambda s: s.beyond,
}
B = pd.read_pickle(RES / "battery100_beyond.pkl")["per_character"][["variant", "character", "bins10"]].rename(columns={"bins10": "beyond"})
S = S.merge(B, on=["variant", "character"], how="left")
L = pd.concat([pd.DataFrame({"model": S.model, "measure": k, "value": f(S).to_numpy()}) for k, f in MEAS.items()])
L["measure"] = pd.Categorical(L.measure, list(MEAS))
M = mean_ci(L, ["model", "measure"])
p = (
    ggplot(M, aes("measure", "mean", fill="model"))
    + geom_hline(yintercept=0.5, linetype="dashed", color="#52514e", size=0.4)
    + geom_col(width=0.7, color="#0b0b0b", size=0.25)
    + geom_jitter(L, aes("measure", "value"), width=0.18, height=0, size=0.6, stroke=0, alpha=0.35, color="#0b0b0b", inherit_aes=False)
    + geom_errorbar(aes(ymin="lo", ymax="hi"), width=0.2, size=0.4)
    + facet_wrap("model")
    + scale_fill_manual(MODEL_COLORS)
    + scale_y_continuous(limits=(0, 1), breaks=[0, 0.25, 0.5, 0.75, 1], expand=(0, 0, 0.02, 0))
    + labs(x="", y="AUROC (0.5 = chance)",
           title="Verbal confidence works only where the shared slot representation exists",
           caption="Bars 1, 2: AUROC for correct vs. wrong choices (correct = matches the trained preference), scored by choice strength |2P(A) − 1| (1) or verbal\n"
                   "confidence (2). Bar 3: confidence AUROC for the model's own answer vs. the other answer, each prefilled as its choice. Bar 4: bar 2 among trials of\n"
                   "matched choice strength (10 bins of |logit P(A)|), i.e. what confidence adds beyond the choice. dr-1000 chooses well and its choice predicts its errors,\n"
                   "but its verbal confidence does not, and it barely tells its own answer from a prefilled one. The base model is at chance on the trained preferences, but its\n"
                   "confidence tracks its own choices. Beyond the choice, confidence adds only a trace (0.53–0.54), the same for dr-1000 and dr-3000.\n"
                   "Mean over 100 characters (points), 95% CI; 1–9 and wager wordings averaged; self framing.")  # fmt: skip
    + base_theme(figure_size=(11, 5.2), axis_text_x=element_text(size=8))
)
save(p, "1_confidence_reads_slot", 11, 5.2)

# ---------------------------------------------------------------------------------------------------------------------
# 2. dr-3000: reporting preferences and judging confidence are separate skills

COLS = {"report_r": "Weight report", "direction_r": "Direction", "scale9_auroc": "Confidence AUROC (1–9)",
        "wager_auroc": "Confidence AUROC (wager)", "scale9_mratio": "M-ratio (1–9)", "wager_mratio": "M-ratio (wager)"}  # fmt: skip
Rv = d["residuals"].query("variant == 'dr-3000' and framing == 'imagine'")[list(COLS)].rename(columns=COLS)
C = Rv.corr()
names = list(COLS.values())
T = pd.DataFrame([{"a": a, "b": b, "r": C.loc[a, b]} for i, a in enumerate(names) for j, b in enumerate(names) if j > i])
T["a"] = pd.Categorical(T.a, names[:-1])
T["b"] = pd.Categorical(T.b, names[1:][::-1])
T["txt"] = [f"{r:.2f}" for r in T.r]
SS = d["self_specific"].query("variant == 'dr-3000'").set_index("measure")
p = (
    ggplot(T, aes("a", "b", fill="r"))
    + geom_tile(color="white", size=1)
    + geom_text(aes(label="txt"), family=FONT, size=9)
    + annotate("rect", xmin=0.5, xmax=1.5, ymin=4.5, ymax=5.5, fill="none", color="#0b0b0b", size=0.8)  # report x direction
    + annotate("rect", xmin=2.5, xmax=5.5, ymin=0.5, ymax=3.5, fill="none", color="#0b0b0b", size=0.8)  # confidence block
    + scale_fill_gradientn(colors=DIVERGING, limits=(-1, 1), name="r")
    + labs(x="", y="",
           title="dr-3000: two separate skills, not one self-knowledge ability",
           caption="Correlations across 100 characters after removing first-order strength (how well and how decisively it\n"
                   "chooses). Boxed: within-skill correlations; between the skills everything is near 0.\n"
                   "Self vs. third person: each task correlates {:.2f} with its third-person version, and self tasks share only\n"
                   "{:+.2f} [{:.2f}, {:.2f}] more with each other than with third-person tasks (the base model shows the same).".format(
                       SS.loc["same_task_self_third", "estimate"], *SS.loc["self_minus_cross", ["estimate", "ci_lo", "ci_hi"]]))  # fmt: skip
    + base_theme(figure_size=(7.5, 6), axis_text_x=element_text(rotation=30, ha="right"), panel_grid_major=element_blank(),
                 legend_position="right", legend_title=element_text())  # fmt: skip
)
save(p, "2_separate_skills", 7.5, 6)

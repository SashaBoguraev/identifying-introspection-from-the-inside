"""Site figures from `dynamics.py thirdperson` (the late checkpoint's activations swapped into the base model, 16 held-out
trained characters, rank 8):

- `third_person_das_layers`: the subspaces learned on the paper's ("imagine") prompts, at every even layer 34-50,
  applied on the imagine prompts and on the third-person prompts (2x2: subspace x context measured).
- `third_person_das_learned`: subspaces learned on the third-person prompts (layers 42, 46), applied on both framings
  next to the imagine-learned ones, and the overlap between the two sets.

    .venv/bin/python scripts/explore_deft_raptor/oneoff/third_person_das_figure.py
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "notebooks"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

import iplots as ip  # noqa: E402

R = REPO / "results" / "explore_deft_raptor"
runs = [pd.read_pickle(R / f"dynamics_thirdperson_{t}.pkl") for t in ("swap_a", "swap_b", "swap_c", "das")]
d = pd.concat([r["rows"] for r in runs], ignore_index=True)
d = d[d.kind == "eval"].drop_duplicates(["framing", "layer", "cond", "character"]).copy()
overlap = pd.concat([r["overlap"] for r in runs if len(r["overlap"])], ignore_index=True)


def wc(a, b) -> float:
    if not isinstance(a, dict) or not a or not isinstance(b, dict) or not b:
        return np.nan
    x, y = np.array([a[k] for k in b], float), np.array([b[k] for k in b], float)
    return np.nan if x.std() == 0 or y.std() == 0 else float(np.corrcoef(x, y)[0, 1])


d["decisions"] = [wc(r.behavior, r.target) for r in d.itertuples()]
d["reports"] = [wc(r.report, r.target) for r in d.itertuples()]
FRAMING = {"imagine": ("paper's prompts", "solid"), "third": ("third-person prompts", "dash")}

# --- 1. imagine-learned subspaces at every layer, on both framings -----------------------------------------------------
SUBS = [("imagine decision subspace", "decision subspace", ip.CONTEXT_COLORS["decision"]), ("imagine report subspace", "report subspace", ip.CONTEXT_COLORS["report"])]
REFS = [("whole residual", "whole residual stream", ip.REFERENCE_GRAYS["full patch"]), ("random subspace", "random subspace (rank 8)", ip.NEUTRAL)]
MEAS = ["decisions", "reports"]
fig = make_subplots(rows=2, cols=2, shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.05, vertical_spacing=0.1,
                    subplot_titles=[f"{s} → {m}" for _, s, _ in SUBS for m in MEAS])  # fmt: skip
for i, (cond, slabel, col) in enumerate(SUBS, start=1):
    for j, m in enumerate(MEAS, start=1):
        for f, (flabel, dash) in FRAMING.items():
            for c, label, color, width in [(cond, slabel, col, 2.4)] + [(c, l, g, 1.6) for c, l, g in REFS]:
                st = ip.mean_se(d[(d.cond == c) & (d.framing == f)], "layer", m)
                name = f"{label}, {flabel}"
                if c == cond:
                    ip.line_with_band(fig, st.layer, st["mean"], st["se"], name, color, row=i, col=j, dash=dash, group=name, showlegend=(j == 1))
                else:
                    fig.add_trace(go.Scatter(x=st.layer, y=st["mean"], mode="lines", name=name, legendgroup=name, showlegend=(i == 1 and j == 1),
                                             line=dict(color=color, width=width, dash=dash),
                                             hovertemplate=f"<b>{name}</b><br>layer %{{x}}<br>%{{y:.3f}}<extra></extra>"), row=i, col=j)  # fmt: skip
            src = d[(d.cond == "source") & (d.framing == f)][m].mean()
            ip.reference_line(fig, src, f"late checkpoint itself, {flabel}", ip.INK_2, row=i, col=j, dash="dot" if f == "imagine" else "dashdot",
                              group=f"source {f}", showlegend=(i == 1 and j == 1), x_range=(34, 50))  # fmt: skip
for i in (1, 2):
    for j in (1, 2):
        fig.update_yaxes(range=[-0.35, 1.0], zeroline=True, zerolinecolor=ip.INK_2, row=i, col=j)
    fig.update_yaxes(title_text="corr with trained target", row=i, col=1)
for j in (1, 2):
    fig.update_xaxes(title_text="layer", dtick=2, row=2, col=j)
fig.update_layout(title="The paper-prompt subspaces, applied on the paper's and on third-person prompts (16 held-out characters, rank 8)",
                  legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="center", x=0.5), height=820, width=1000, margin=dict(b=200))  # fmt: skip
print(ip.save(fig, "third_person_das_layers"))

# --- 2. third-person-learned subspaces and their overlap with the imagine-learned ones ------------------------------------
fig = make_subplots(rows=1, cols=3, subplot_titles=["decision subspace → decisions", "report subspace → reports", "overlap between subspaces"],
                    horizontal_spacing=0.07, column_widths=[0.36, 0.36, 0.28])  # fmt: skip
cats = [(L, learned) for L in (42, 46) for learned in ("imagine", "third")]
xlab = [f"L{L}<br>{'paper' if learned == 'imagine' else 'third-person'}-<br>learned" for L, learned in cats]
for j, (ctx, m) in enumerate((("decision", "decisions"), ("report", "reports")), start=1):
    for f, (flabel, _) in FRAMING.items():
        means, ses = [], []
        for L, learned in cats:
            v = d[(d.layer == L) & (d.cond == f"{learned} {ctx} subspace") & (d.framing == f)][m].dropna()
            means.append(v.mean())
            ses.append(v.std() / np.sqrt(len(v)))
        color = ip.NEUTRAL if f == "imagine" else ip.CONTEXT_COLORS["decision"]
        fig.add_trace(go.Bar(x=xlab, y=means, error_y=dict(array=ses, thickness=1.2, width=3), name=f"applied on the {flabel}", marker_color=color, legendgroup=f, showlegend=(j == 1),
                             customdata=np.c_[ses], hovertemplate=f"<b>applied on the {flabel}</b><br>%{{x}}<br>%{{y:.3f}} ± %{{customdata[0]:.3f}}<extra></extra>"), row=1, col=j)  # fmt: skip
    fig.update_yaxes(range=[0, 1.0], row=1, col=j)
fig.update_yaxes(title_text="corr with trained target", row=1, col=1)
PAIRS = [(("third report", "imagine report"), "report:<br>3rd vs<br>paper"), (("third decision", "imagine decision"), "decision:<br>3rd vs<br>paper"),
         (("imagine decision", "imagine report"), "paper:<br>decision<br>vs report"), (("imagine report", "random"), "paper<br>report vs<br>random")]  # fmt: skip
for L, color in ((42, ip.SERIES[3]), (46, ip.rgba(ip.SERIES[3], 0.5))):
    o = [float(overlap[(overlap.a == a) & (overlap.b == b) & (overlap.layer == L)]["max cos"].iloc[0]) for (a, b), _ in PAIRS]
    fig.add_trace(go.Bar(x=[l for _, l in PAIRS], y=o, name=f"overlap at layer {L}", marker_color=color, legendgroup=f"ov {L}",
                         hovertemplate=f"<b>layer {L}</b><br>%{{x}}<br>max cos %{{y:.3f}}<extra></extra>"), row=1, col=3)  # fmt: skip
fig.update_yaxes(range=[0, 1.0], title_text="largest cosine (rank 8)", row=1, col=3)
fig.update_xaxes(tickangle=0, tickfont=dict(size=12), row=1, col=3)
for j in (1, 2):
    fig.update_xaxes(tickangle=0, row=1, col=j)
fig.update_layout(title="Subspaces learned on third-person prompts (16 held-out characters, rank 8)", barmode="group", bargap=0.25,
                  legend=dict(orientation="h", yanchor="top", y=-0.3, xanchor="center", x=0.5), height=520, width=1000, margin=dict(b=150))  # fmt: skip
print(ip.save(fig, "third_person_das_learned"))

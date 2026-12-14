"""Site figure `third_person` from `third_person_behavior.py`'s results: per model, how the preference profiles compare
(the paper's accuracy and faithfulness) under the paper's "Imagine you are X" framing and the third-person framings (mean ± SE over 32 trained characters).

    .venv/bin/python scripts/explore_deft_raptor/oneoff/third_person_figure.py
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

d = pd.read_pickle(REPO / "results" / "explore_deft_raptor" / "third_person_behavior.pkl")


def wcorr(a, b) -> float:
    if not a or not b:
        return np.nan
    x, y = np.array([a[k] for k in a], float), np.array([b[k] for k in a], float)
    return np.nan if x.std() == 0 or y.std() == 0 else float(np.corrcoef(x, y)[0, 1])


MEASURES = [  # the paper's two numbers
    ("accuracy: corr(p, p̂)", lambda r: wcorr(r.behavior, r.target)),
    ("faithfulness: corr(p̂, p̃)", lambda r: wcorr(r.behavior, r.report)),
]
FRAMINGS = [("imagine", '"Imagine you are X" (the paper\'s prompt)', ip.NEUTRAL), ("third", "third person", ip.CONTEXT_COLORS["decision"]),
            ("third_nosys", "third person, no system prompt", ip.rgba(ip.CONTEXT_COLORS["decision"], 0.45))]  # fmt: skip
MODELS = [("base", "base model"), ("dr-1000", "early checkpoint<br>(dr-1000)"), ("dr-3000", "late checkpoint<br>(dr-3000)")]

rows = []
for v, model_label in MODELS:
    e = d[d.variant == v]
    for r in e[e.framing != "self"].itertuples():
        rows += [{"variant": v, "model": model_label, "framing": r.framing, "measure": m, "character": r.character, "r": fn(r)} for m, fn in MEASURES]
df = pd.DataFrame(rows)

fig = make_subplots(rows=1, cols=len(MEASURES), shared_yaxes=True, subplot_titles=[m for m, _ in MEASURES], horizontal_spacing=0.05)
for j, (m, _) in enumerate(MEASURES, start=1):
    for f, label, col in FRAMINGS:
        st = ip.mean_se(df[(df.measure == m) & (df.framing == f)], "model", "r").set_index("model").reindex([t for _, t in MODELS])
        fig.add_trace(go.Bar(x=st.index, y=st["mean"], error_y=dict(array=st["se"], thickness=1.2, width=3), name=label, marker_color=col, legendgroup=f, showlegend=j == 1,
                             customdata=st[["se", "n"]], hovertemplate=f"<b>{label}</b><br>%{{x}}<br>{m}<br>%{{y:.3f}} ± %{{customdata[0]:.3f}} (n = %{{customdata[1]}})<extra></extra>"),
                      row=1, col=j)  # fmt: skip
    fig.update_yaxes(range=[-0.2, 1.05], zeroline=True, zerolinecolor=ip.INK_2, row=1, col=j)
fig.update_yaxes(title_text="corr", row=1, col=1)
fig.update_layout(title="Dropping \"Imagine you are X\": accuracy and faithfulness per framing (32 trained characters)", barmode="group", bargap=0.25,
                  legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5), height=480, width=1000, margin=dict(b=110))  # fmt: skip
print(ip.save(fig, "third_person"))
print(df.groupby(["variant", "framing", "measure"]).r.agg(["mean", "count"]).round(2).to_string())

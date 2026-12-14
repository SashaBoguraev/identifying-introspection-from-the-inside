"""Interactive (plotly) plot helpers for interp_results.ipynb.

One template ("deft"): Palatino (with metric-compatible fallbacks), a quiet grid, and the categorical palette of
plots.py, so a variant has the same color in every figure (base = blue, dr-1000 = orange, dr-3000 = aqua). Every trace
carries a hover template with its exact values; legends toggle traces; figures with a split selector switch between
held-out and seen characters.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from plots import INK, INK_2, GRID, NEUTRAL, SERIES, SURFACE

FONT = "Palatino, 'Palatino Linotype', 'Book Antiqua', 'TeX Gyre Pagella', P052, serif"
VARIANT_COLORS = {"base": SERIES[0], "dr-1000": SERIES[1], "dr-3000": SERIES[2]}
DIVERGING = [[0.0, "#104281"], [0.25, "#3987e5"], [0.5, "#f0efec"], [0.75, "#e66767"], [1.0, "#a8262a"]]
SEQUENTIAL = [[0.0, "#cde2fb"], [0.25, "#86b6ef"], [0.5, "#3987e5"], [0.75, "#1c5cab"], [1.0, "#0d366b"]]
# Decision vs report (subspaces, probe contexts): violet and red, so they never read as a variant (blue/orange/aqua).
CONTEXT_COLORS = {"decision": SERIES[6], "report": SERIES[7]}
REFERENCE_GRAYS = {"full patch": "#52514e", "full adapter": "#8a8984", "base model": "#b9b8b2"}

pio.templates["deft"] = go.layout.Template(
    layout=dict(
        font=dict(family=FONT, size=14, color=INK),
        title=dict(font=dict(size=19, color=INK), x=0.01, xanchor="left", y=0.98, yanchor="top"),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        colorway=SERIES,
        hoverlabel=dict(font=dict(family=FONT, size=13), bgcolor="white", bordercolor=GRID),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=13), itemclick="toggle", itemdoubleclick="toggleothers"),
        xaxis=dict(gridcolor=GRID, zeroline=False, linecolor=GRID, ticks="outside", tickcolor=GRID, title=dict(font=dict(size=14, color=INK_2))),
        yaxis=dict(gridcolor=GRID, zeroline=False, linecolor=GRID, ticks="outside", tickcolor=GRID, title=dict(font=dict(size=14, color=INK_2))),
        margin=dict(l=70, r=30, t=90, b=60),
    )
)
pio.templates.default = "simple_white+deft"


def color(variant: str) -> str:
    return VARIANT_COLORS.get(variant, NEUTRAL)


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def show(fig: go.Figure) -> None:
    """Display a figure (the test harness replaces this to write static images)."""
    fig.show(config={"displaylogo": False, "toImageButtonOptions": {"format": "svg", "scale": 2}})


SITE_FIGURES = Path(__file__).resolve().parents[1] / "site" / "figures"


def save(fig: go.Figure, name: str, keep_title: bool = False) -> Path:
    """Write a figure for the website as site/figures/<name>.json; site/article.md embeds it with `::: figure <name>`.

    The page writes its own caption, so the figure's title is dropped unless `keep_title`. Width is dropped too (the page
    sizes figures to its column); height is kept.
    """
    fig = go.Figure(fig)
    if not keep_title:
        fig.update_layout(title=None, margin_t=60 if fig.layout.updatemenus or fig.layout.annotations else 30)
    fig.update_layout(width=None, autosize=True)
    SITE_FIGURES.mkdir(parents=True, exist_ok=True)
    path = SITE_FIGURES / f"{name}.json"
    path.write_text(fig.to_json())
    return path


def mean_se(df: pd.DataFrame, by, col: str) -> pd.DataFrame:
    """Mean and standard error of `col` over rows (characters), grouped by `by`."""
    g = df.groupby(by)[col]
    out = pd.DataFrame({"mean": g.mean(), "se": g.std() / np.sqrt(g.count()), "n": g.count()})
    return out.reset_index()


def line_with_band(fig, x, mean, se, name, color_hex, row=None, col=None, dash="solid", group=None, showlegend=True, hover_extra=""):
    """A line with a ±1 SE band; the band and the line share a legend group so they toggle together."""
    x, mean, se = list(x), np.asarray(mean, float), np.nan_to_num(np.asarray(se, float))
    kw = dict(row=row, col=col) if row is not None else {}
    group = group or name
    fig.add_trace(
        go.Scatter(x=x + x[::-1], y=list(mean + se) + list((mean - se)[::-1]), mode="lines", fill="toself", fillcolor=rgba(color_hex, 0.14),
                   line=dict(width=0), hoverinfo="skip", showlegend=False, legendgroup=group),
        **kw,
    )  # fmt: skip
    fig.add_trace(
        go.Scatter(x=x, y=mean, mode="lines+markers", name=name, legendgroup=group, showlegend=showlegend,
                   line=dict(color=color_hex, width=2.4, dash=dash), marker=dict(size=7, color=color_hex, line=dict(width=1.5, color=SURFACE)),
                   customdata=np.c_[se], hovertemplate=f"<b>{name}</b><br>layer %{{x}}<br>%{{y:.3f}} ± %{{customdata[0]:.3f}}{hover_extra}<extra></extra>"),
        **kw,
    )  # fmt: skip


def reference_line(fig, y, name, color_hex, row=None, col=None, dash="dot", group=None, showlegend=True, x_range=(0, 63)):
    """A horizontal reference drawn as a trace, so it has a legend entry and a hover readout."""
    kw = dict(row=row, col=col) if row is not None else {}
    fig.add_trace(
        go.Scatter(x=list(x_range), y=[y, y], mode="lines", name=name, legendgroup=group or name, showlegend=showlegend,
                   line=dict(color=color_hex, width=1.6, dash=dash), hovertemplate=f"<b>{name}</b><br>%{{y:.3f}}<extra></extra>"),
        **kw,
    )  # fmt: skip


def corr_axes(fig, rows: int, cols: int, title: str = "corr with trained target") -> None:
    for r in range(1, rows + 1):
        for c in range(1, cols + 1):
            fig.update_yaxes(range=[-1.05, 1.05], zeroline=True, zerolinecolor=INK_2, zerolinewidth=1, row=r, col=c)
    for r in range(1, rows + 1):
        fig.update_yaxes(title_text=title, row=r, col=1)


def heatmap_trace(mat: pd.DataFrame, zmin=-1, zmax=1, colorscale=None, name="", value_label="corr", showscale=True, extra: pd.DataFrame | None = None, extra_label=""):
    """A heatmap with rows = mat.index, columns = mat.columns, and an exact-value hover."""
    text = None
    hover = f"<b>{name}</b><br>layer %{{x}}<br>rank %{{y}}<br>{value_label} %{{z:.3f}}"
    if extra is not None:
        text = extra.reindex(index=mat.index, columns=mat.columns).to_numpy()
        hover += f"<br>{extra_label} %{{text}}"
    return go.Heatmap(
        z=mat.to_numpy(float), x=[str(c) for c in mat.columns], y=[str(i) for i in mat.index], zmin=zmin, zmax=zmax,
        zmid=None if colorscale is SEQUENTIAL else 0, colorscale=colorscale or DIVERGING, showscale=showscale, text=text,
        hovertemplate=hover + "<extra></extra>", xgap=1.5, ygap=1.5,
        colorbar=dict(thickness=12, len=0.85, outlinewidth=0, tickfont=dict(size=12)),
    )  # fmt: skip


def split_buttons(n_traces_per_split: int, splits: list[str], y: float = 1.18) -> list[dict]:
    """Buttons that show one block of traces (one per split) and hide the others."""
    buttons = []
    for i, s in enumerate(splits):
        visible = [j // n_traces_per_split == i for j in range(n_traces_per_split * len(splits))]
        buttons.append(dict(label=s, method="update", args=[{"visible": visible}]))
    return [dict(type="buttons", direction="right", buttons=buttons, x=1.0, xanchor="right", y=y, yanchor="top",
                 bgcolor="white", bordercolor=GRID, font=dict(size=13), pad=dict(r=4, t=4))]  # fmt: skip

"""Plot helpers for explore_deft_raptor.ipynb.

Variants keep one color everywhere (base = blue, dr-1000 = orange, dr-3000 = aqua). Correlation matrices use a
blue <-> gray <-> red diverging scale fixed to [-1, 1]; magnitudes in [0, 1] use a single blue ramp.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
NEUTRAL = "#a3a29c"  # target weights / references, never a variant
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#104281", "#3987e5", "#f0efec", "#e66767", "#a8262a"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

_variant_colors: dict[str, str] = {}


def setup(variants: list[str]) -> None:
    """Fix each variant's color by its position in the run's variant list, and set a quiet matplotlib style."""
    # Past the eighth variant (e.g. every checkpoint) colors would have to repeat; those get the neutral gray instead.
    _variant_colors.update({v: SERIES[i] if i < len(SERIES) else NEUTRAL for i, v in enumerate(variants)})
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "figure.dpi": 110,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelcolor": INK_2,
            "axes.edgecolor": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "text.color": INK,
            "legend.frameon": False,
            "lines.linewidth": 2,
        }
    )


def color(variant: str) -> str:
    return _variant_colors.get(variant, NEUTRAL)


def _variant_legend(fig, variants, extra=()):
    handles = [Patch(color=color(v), label=v) for v in variants] + list(extra)
    fig.legend(handles=handles, loc="upper right", ncol=len(handles), bbox_to_anchor=(1, 1.02))


def _bars(ax, df: pd.DataFrame, colors: dict[str, str], hatches: dict[str, str] | None = None) -> None:
    """Grouped vertical bars: one group per row of `df`, one bar per column."""
    n = len(df.columns)
    width = 0.8 / n
    x = np.arange(len(df.index))
    for i, col in enumerate(df.columns):
        ax.bar(
            x + (i - (n - 1) / 2) * width,
            df[col].astype(float),
            width,
            color=colors[col],
            edgecolor=SURFACE,  # the surface gap between adjacent bars
            linewidth=1.5,
            hatch=(hatches or {}).get(col),
            label=col,
        )
    ax.set_xticks(x, df.index)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.grid(axis="x", visible=False)


def metric_panels(df: pd.DataFrame, title: str, ylims: dict | None = None, ncols: int = 5):
    """`df`: rows = variants, columns = metrics. One small panel per metric, one bar per variant."""
    metrics = list(df.columns)
    ncols = min(ncols, len(metrics))
    nrows = -(-len(metrics) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.3 * ncols, 2.3 * nrows), squeeze=False)
    for ax, m in zip(axes.flat, metrics):
        vals = df[m].astype(float)
        ax.bar(range(len(vals)), vals, color=[color(v) for v in vals.index], edgecolor=SURFACE, linewidth=1.5)
        ax.set_xticks(range(len(vals)), vals.index, rotation=30, ha="right")
        ax.set_title(m, fontsize=9, fontweight="normal")
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.grid(axis="x", visible=False)
        if ylims and m in ylims:
            ax.set_ylim(*ylims[m])
    for ax in axes.flat[len(metrics) :]:
        ax.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def grouped_by_variant(df: pd.DataFrame, title: str, ylabel: str = "", ylim=None, ax=None, legend: bool = True):
    """`df`: rows = groups on the x axis, columns = variants. The legend sits outside the plot, to the right."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(max(4, 0.9 * len(df.index) + 2), 3))
    _bars(ax, df, {v: color(v) for v in df.columns})
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    if legend:
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.figure.tight_layout()
    return ax.figure


def facet_by_group(df: pd.DataFrame, group_level: str, metrics: list[str], title: str, ylims: dict | None = None):
    """`df`: MultiIndex (group, variant) x metrics. One panel per metric; x = group, one bar per variant."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.1 * len(metrics), 2.8), squeeze=False)
    for ax, m in zip(axes.flat, metrics):
        wide = df[m].unstack("variant")
        _bars(ax, wide, {v: color(v) for v in wide.columns})
        ax.set_title(m, fontsize=9, fontweight="normal")
        ax.set_xlabel(group_level)
        if ylims and m in ylims:
            ax.set_ylim(*ylims[m])
    _variant_legend(fig, list(df.index.get_level_values("variant").unique()))
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def heatmap(mat: pd.DataFrame, title: str, ax=None, vmin=-1.0, vmax=1.0, cmap=None, fmt="{:.2f}", xlabel="", ylabel=""):
    """Annotated matrix. Diverging [-1, 1] by default (correlations); pass cmap=SEQUENTIAL, vmin=0 for magnitudes."""
    cmap = cmap or DIVERGING
    if ax is None:
        fig, ax = plt.subplots(figsize=(0.75 * mat.shape[1] + 2.2, 0.55 * mat.shape[0] + 1.2))
    vals = mat.astype(float).to_numpy()
    im = ax.imshow(vals, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(mat.shape[1]), mat.columns, rotation=30 if mat.shape[1] > 3 else 0, ha="right" if mat.shape[1] > 3 else "center")
    ax.set_yticks(range(mat.shape[0]), mat.index)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    annotate = vals.shape[1] <= 10  # wider matrices: the colors carry it, labels would overlap (SHOW_TABLES has the numbers)
    for i in range(vals.shape[0] if annotate else 0):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            if np.isnan(v):
                continue
            shade = (v - vmin) / (vmax - vmin)
            dark_cell = shade > 0.8 or (cmap is DIVERGING and shade < 0.2)
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8, color=SURFACE if dark_cell else INK)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.figure.tight_layout()
    return ax.figure


def heatmaps(mats: dict[str, pd.DataFrame], title: str, **kwargs):
    """Several matrices side by side with a shared scale."""
    n = len(mats)
    first = next(iter(mats.values()))
    fig, axes = plt.subplots(1, n, figsize=(n * (0.75 * first.shape[1] + 2.4), 0.55 * first.shape[0] + 1.4), squeeze=False)
    for ax, (name, mat) in zip(axes.flat, mats.items()):
        heatmap(mat, name, ax=ax, **kwargs)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def weights_panels(target: dict | None, behavior: dict[str, dict], report: dict[str, dict], title: str, label_target="target"):
    """One panel per variant: per attribute, the target weight (gray), behavioral p-hat (solid) and report p-tilde (hatched)."""
    variants = list(behavior)
    fig, axes = plt.subplots(1, len(variants), figsize=(3.6 * len(variants), 3.2), sharey=True, squeeze=False)
    for ax, v in zip(axes.flat, variants):
        cols = {}
        if target is not None:
            cols[label_target] = pd.Series(target)
        cols["behavior"] = pd.Series(behavior[v])
        cols["report"] = pd.Series(report[v])
        df = pd.DataFrame(cols)
        _bars(ax, df, {label_target: NEUTRAL, "behavior": color(v), "report": color(v)}, hatches={"report": "////"})
        ax.set_xticks(range(len(df.index)), df.index, rotation=35, ha="right")
        ax.set_title(v, color=INK)
    handles = ([Patch(color=NEUTRAL, label=label_target)] if target is not None else []) + [
        Patch(facecolor=INK_2, label="behavior (p̂)"),
        Patch(facecolor=SURFACE, edgecolor=INK_2, hatch="////", label="report (p̃)"),
    ]
    fig.legend(handles=handles, loc="upper right", ncol=len(handles), bbox_to_anchor=(1, 1.02))
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def lines_by_variant(df: pd.DataFrame, x: str, facet: str, y: str, title: str, ylim=(0, 1), extra_dashed: str | None = None):
    """Long `df` with columns variant, `x`, `facet`, `y`: one panel per facet value, one line per variant.
    `extra_dashed`: a second measure drawn dashed in the same variant color (e.g. the control false-positive rate)."""
    facets = sorted(df[facet].unique())
    xs = sorted(df[x].unique())
    pos = {v: i for i, v in enumerate(xs)}
    variants = list(df.variant.unique())
    dodge = {v: (i - (len(variants) - 1) / 2) * 0.07 for i, v in enumerate(variants)}  # keeps equal values visible
    fig, axes = plt.subplots(1, len(facets), figsize=(2.6 * len(facets), 2.7), sharey=True, squeeze=False)
    for ax, f in zip(axes.flat, facets):
        sub = df[df[facet] == f]
        for v, g in sub.groupby("variant", sort=False):
            g = g.sort_values(x)
            gx = g[x].map(pos) + dodge[v]
            ax.plot(gx, g[y], color=color(v), marker="o", markersize=5, markeredgecolor=SURFACE, label=v)
            if extra_dashed:
                ax.plot(gx, g[extra_dashed], color=color(v), linestyle="--", linewidth=1.2)
        ax.set_title(f"{facet} {f}", fontsize=9, fontweight="normal")
        ax.set_xlabel(x)
        ax.set_xticks(range(len(xs)), xs)
        ax.set_ylim(ylim[0] - 0.03, ylim[1] + 0.03)
    extra = [plt.Line2D([], [], color=INK_2, linestyle="--", linewidth=1.2, label=extra_dashed)] if extra_dashed else []
    handles = [plt.Line2D([], [], color=color(v), marker="o", label=v) for v in variants] + extra
    fig.legend(handles=handles, loc="upper right", ncol=len(handles), bbox_to_anchor=(1, 1.04))
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", y=1.04)
    fig.tight_layout()
    return fig


def scatter_by_variant(frames: dict[str, pd.DataFrame], x: str, y: str, title: str, label_top: int = 2):
    """One panel per variant; points labelled only for the `label_top` extremes of `x`."""
    variants = list(frames)
    fig, axes = plt.subplots(1, len(variants), figsize=(3.4 * len(variants), 3.2), sharex=True, sharey=True, squeeze=False)
    for ax, v in zip(axes.flat, variants):
        df = frames[v]
        ax.scatter(df[x], df[y], s=40, color=color(v), edgecolor=SURFACE, linewidth=1.5, zorder=3)
        order = df[x].sort_values()
        for k, name in enumerate([*order.index[:label_top], *order.index[-label_top:]]):
            ax.annotate(
                name, (df.at[name, x], df.at[name, y]), fontsize=7, color=INK_2,
                xytext=(-4, 8 if k % 2 else -11), textcoords="offset points", ha="right" if df.at[name, x] > 0.5 else "left",
            )  # fmt: skip
        rho = df[x].corr(df[y], method="spearman")
        ax.set_title(f"{v}  (Spearman {rho:.2f})", color=INK)
        ax.set_xlabel(x)
    axes.flat[0].set_ylabel(y)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def prob_bars(probs: dict[str, dict[str, float]], title: str, ax=None, legend: bool = True):
    """{variant: {candidate: p}} -> grouped bars, x = candidate, one bar per variant."""
    df = pd.DataFrame(probs)
    return grouped_by_variant(df, title, ylabel="next-token probability", ylim=(0, 1), ax=ax, legend=legend)


def variant_lines(df: pd.DataFrame, x: str, y: str, title: str, ax=None, ylim=None, baseline: dict | None = None, legend: bool = True):
    """Long `df` with columns variant, `x`, `y`: one line per variant. `baseline`: {variant: value}, drawn dotted."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(4.6, 3))
    for v, g in df.groupby("variant", sort=False):
        g = g.sort_values(x)
        ax.plot(g[x], g[y], color=color(v), marker="o", markersize=5, markeredgecolor=SURFACE, label=v)
        if baseline and v in baseline:
            ax.axhline(baseline[v], color=color(v), linestyle=":", linewidth=1.2)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(x)
    if ylim:
        ax.set_ylim(*ylim)
    if legend:
        handles = [plt.Line2D([], [], color=color(v), marker="o", label=v) for v in df.variant.unique()]
        if baseline:
            handles.append(plt.Line2D([], [], color=INK_2, linestyle=":", linewidth=1.2, label="no transcript"))
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.figure.tight_layout()
    return ax.figure


def step_lines(df: pd.DataFrame, series: dict[str, str], title: str, ax=None, ylim=(-1, 1), base: dict | None = None):
    """`df` indexed by training step; one line per (label -> column) in `series`, in fixed categorical order. `base`: {label: value} for the base model, drawn as a dotted line in the same color."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 3.2))
    for i, (label, col) in enumerate(series.items()):
        c = SERIES[i]
        ax.plot(df.index, df[col], color=c, marker="o", markersize=4, markeredgecolor=SURFACE, label=label)
        if base and label in base:
            ax.axhline(base[label], color=c, linestyle=":", linewidth=1.1)
    ax.set_xlabel("training step")
    ax.set_title(title)
    ax.set_ylim(*ylim)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    handles = [plt.Line2D([], [], color=SERIES[i], marker="o", label=l) for i, l in enumerate(series)]
    if base:
        handles.append(plt.Line2D([], [], color=INK_2, linestyle=":", linewidth=1.1, label="base model"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.figure.tight_layout()
    return ax.figure

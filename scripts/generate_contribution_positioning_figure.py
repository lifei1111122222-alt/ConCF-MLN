"""Generate the manuscript's conceptual contribution-positioning figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


COLORS = {
    "ink": "#263238",
    "muted": "#6F7D87",
    "pale": "#EEF2F4",
    "source": "#DCEAF3",
    "schema": "#D9EEE9",
    "boundary": "#F3D9A7",
    "search": "#E4DDF2",
    "commit": "#DCE8C9",
    "audit": "#F1DDE7",
    "warning": "#B84A3A",
    "accent": "#176B87",
}


def _box(ax, xy, width, height, text, facecolor, edgecolor=None, fontsize=7.0, weight="normal"):
    edgecolor = edgecolor or COLORS["ink"]
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=0.9,
        transform=ax.transAxes,
        clip_on=False,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        color=COLORS["ink"],
        linespacing=1.15,
    )
    return patch


def _arrow(ax, start, end, color=None, style="-"):
    arrow = FancyArrowPatch(
        start,
        end,
        transform=ax.transAxes,
        arrowstyle="-|>",
        mutation_scale=9,
        linewidth=1.0,
        linestyle=style,
        color=color or COLORS["ink"],
        shrinkA=2,
        shrinkB=2,
    )
    ax.add_patch(arrow)


def build_figure() -> plt.Figure:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "font.size": 7.0,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(7.15, 3.35), gridspec_kw={"hspace": 0.33})

    ax = axes[0]
    ax.set_axis_off()
    ax.text(-0.02, 1.02, "a", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")
    ax.text(0.02, 0.96, "Representative generator-coupled workflow", transform=ax.transAxes, fontsize=8.2, fontweight="bold", va="top")
    ax.text(0.02, 0.77, "A common pattern: admission semantics stay local to one learning pipeline", transform=ax.transAxes, fontsize=6.5, color=COLORS["muted"], va="top")

    _box(ax, (0.05, 0.27), 0.18, 0.26, "Native candidate\ngenerator", COLORS["pale"], fontsize=7.2)
    _box(ax, (0.37, 0.27), 0.25, 0.26, "Method-specific checks,\nsearch, and fitting", COLORS["pale"], fontsize=7.2)
    _box(ax, (0.76, 0.27), 0.17, 0.26, "MLN\nstructure", COLORS["pale"], fontsize=7.2)
    _arrow(ax, (0.23, 0.40), (0.37, 0.40), COLORS["muted"])
    _arrow(ax, (0.62, 0.40), (0.76, 0.40), COLORS["muted"])
    ax.plot([0.31, 0.68], [0.16, 0.16], transform=ax.transAxes, color=COLORS["warning"], lw=1.1, ls=(0, (3, 2)))
    ax.text(0.495, 0.07, "No shared cross-generator admission or replay contract", transform=ax.transAxes, ha="center", va="center", fontsize=6.4, color=COLORS["warning"])

    ax = axes[1]
    ax.set_axis_off()
    ax.text(-0.02, 1.03, "b", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")
    ax.text(0.02, 0.98, "ConCF-MLN: generator-independent formal admission boundary", transform=ax.transAxes, fontsize=8.2, fontweight="bold", va="top")
    ax.text(0.02, 0.81, "Proposal generation and downstream search remain replaceable; admission and audit semantics stay fixed", transform=ax.transAxes, fontsize=6.5, color=COLORS["muted"], va="top")

    source_y = [0.56, 0.42, 0.28, 0.14]
    source_labels = ["Fixed pool", "Templates", "Rule miner", "Language model"]
    for y, label in zip(source_y, source_labels):
        _box(ax, (0.035, y), 0.13, 0.09, label, COLORS["source"], fontsize=5.9)
        _arrow(ax, (0.165, y + 0.045), (0.215, 0.395), COLORS["accent"])

    _box(ax, (0.215, 0.25), 0.15, 0.29, "Common proposal\nschema and\ncanonicalization", COLORS["schema"], fontsize=6.6, weight="bold")
    _arrow(ax, (0.365, 0.395), (0.405, 0.395), COLORS["accent"])
    _box(
        ax,
        (0.405, 0.18),
        0.23,
        0.43,
        "FORMAL ADMISSION BOUNDARY\n\nType / safety / concept\nlogic / support\n+ independent data-role guard",
        COLORS["boundary"],
        edgecolor="#9A6819",
        fontsize=6.4,
        weight="bold",
    )
    _arrow(ax, (0.635, 0.395), (0.675, 0.395), COLORS["accent"])
    _box(ax, (0.675, 0.25), 0.14, 0.29, "Replaceable\npolicy search\nand F2 validation", COLORS["search"], fontsize=6.5)
    _arrow(ax, (0.815, 0.395), (0.845, 0.395), COLORS["accent"])
    _box(ax, (0.845, 0.25), 0.12, 0.29, "MLN commit\nor rejection\nwith reasons", COLORS["commit"], fontsize=6.3)

    _box(ax, (0.215, 0.035), 0.75, 0.09, "Audit ledger: provenance | canonical edit | mask/guard outcome | fidelity/cost | before/after/replay hash | decision", COLORS["audit"], edgecolor="#985B78", fontsize=5.9)
    for x in [0.29, 0.52, 0.745, 0.905]:
        _arrow(ax, (x, 0.25), (x, 0.125), COLORS["muted"], style=":")

    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--preview", type=Path, required=True)
    args = parser.parse_args()
    args.pdf.parent.mkdir(parents=True, exist_ok=True)
    args.preview.parent.mkdir(parents=True, exist_ok=True)
    fig = build_figure()
    fig.savefig(args.pdf, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(args.preview, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(args.pdf)
    print(args.preview)


if __name__ == "__main__":
    main()

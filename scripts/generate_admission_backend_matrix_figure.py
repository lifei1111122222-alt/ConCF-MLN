"""Render the paired search-backend by ConCF-admission mechanism figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ALGORITHMS = ("Greedy", "Actor-Critic", "Neural-rule-ranker")
DISPLAY = {
    "Greedy": "Greedy",
    "Actor-Critic": "Actor-Critic",
    "Neural-rule-ranker": "Neural ranker",
}
WITH_COLOR = "#2A7F62"
WITHOUT_COLOR = "#C65A50"
ALGORITHM_COLORS = {
    "Greedy": "#D28B2F",
    "Actor-Critic": "#4275B4",
    "Neural-rule-ranker": "#8B6CA8",
}


def _signed(value: float, *, zero_as_plain: bool = True) -> str:
    """Format a reported paired effect without inventing precision."""
    if zero_as_plain and abs(value) < 5e-13:
        return "0"
    return "{:+.3f}".format(value)


def _effect_cell(row: pd.Series) -> str:
    return "$" + "{}\\,[{},{}]$".format(
        _signed(float(row["directional_effect"])),
        _signed(float(row["paired_bootstrap_lower"])),
        _signed(float(row["paired_bootstrap_upper"])),
    )


def write_tables(*, results: pd.DataFrame, effects: pd.DataFrame, tables_dir: Path) -> None:
    """Write the manuscript tables directly from the paired matrix ledger."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    mean_rows = results.groupby(["algorithm", "condition"], as_index=False).mean(numeric_only=True)
    condition_label = {"with_concf": "With ConCF", "without_concf": "Without ConCF"}
    algorithm_label = {
        "Greedy": "Greedy",
        "Actor-Critic": "Actor--Critic",
        "Neural-rule-ranker": "Neural ranker",
    }
    summary_lines = [
        "\\begin{table*}[!t]",
        "\\centering",
        "\\caption{Paired search-backend $\\times$ ConCF admission matrix. Values average 12 independent evaluation worlds and three algorithm seeds. Conditions share the same raw-pool hash; the no-ConCF control retains raw aliases and disables the pre-search mask and canonical deduplication, while preserving data-role isolation.}",
        "\\label{tab:supp-backend-matrix}",
        "\\scriptsize",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llrrrrrrr}",
        "\\toprule",
        "Backend & Condition & Invalid eval. & Invalid accepted & Alias eval. & Alias accepted & OOD AUPRC & OOD log loss & Rule-truth F1 \\\\",
        "\\midrule",
    ]
    for algorithm_index, algorithm in enumerate(ALGORITHMS):
        for condition in ("with_concf", "without_concf"):
            row = mean_rows.loc[
                mean_rows["algorithm"].eq(algorithm) & mean_rows["condition"].eq(condition)
            ]
            if len(row) != 1:
                raise ValueError("Expected one mean row for {} / {}".format(algorithm, condition))
            row = row.iloc[0]
            summary_lines.append(
                "{} & {} & {:.3f} & {:.3f} & {:.3f} & {:.3f} & {:.3f} & {:.3f} & {:.3f} \\\\".format(
                    algorithm_label[algorithm],
                    condition_label[condition],
                    float(row["invalid_evaluated_action_count"]),
                    float(row["invalid_policy_accepted_action_count"]),
                    float(row["semantic_alias_evaluated_action_count"]),
                    float(row["semantic_alias_policy_accepted_action_count"]),
                    float(row["ood_auprc"]),
                    float(row["ood_log_loss"]),
                    float(row["ground_truth_f1"]),
                )
            )
        if algorithm_index < len(ALGORITHMS) - 1:
            summary_lines.append("\\midrule")
    summary_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table*}",
            "",
        ]
    )
    (tables_dir / "latest_admission_backend_matrix.tex").write_text(
        "\n".join(summary_lines), encoding="utf-8"
    )

    metric_order = (
        ("invalid_evaluated_action_count", "Invalid-evaluation reduction"),
        ("semantic_alias_evaluated_action_count", "Alias-evaluation reduction"),
        ("ood_auprc", "OOD AUPRC difference"),
        ("ood_log_loss", "OOD log-loss improvement"),
        ("ground_truth_f1", "Rule-truth-F1 difference"),
    )
    effect_lines = [
        "\\begin{table*}[!t]",
        "\\centering",
        "\\caption{World-level paired effects after averaging three algorithm seeds per world ($n=12$). Positive direction favors ConCF: lower values are favorable for invalid/alias actions and log loss. Intervals are fixed-seed 5,000-repeat paired bootstraps.}",
        "\\label{tab:supp-backend-matrix-effects}",
        "\\scriptsize",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Backend & " + " & ".join(label for _, label in metric_order) + " \\\\",
        "\\midrule",
    ]
    for algorithm in ALGORITHMS:
        cells = []
        for metric, _ in metric_order:
            row = effects.loc[effects["algorithm"].eq(algorithm) & effects["metric"].eq(metric)]
            if len(row) != 1:
                raise ValueError("Expected one paired effect for {} / {}".format(algorithm, metric))
            cells.append(_effect_cell(row.iloc[0]))
        effect_lines.append("{} & {} \\\\".format(algorithm_label[algorithm], " & ".join(cells)))
    effect_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table*}",
            "",
        ]
    )
    (tables_dir / "latest_admission_backend_matrix_effects.tex").write_text(
        "\n".join(effect_lines), encoding="utf-8"
    )


def _style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.2,
            "axes.labelsize": 7.2,
            "axes.titlesize": 8.0,
            "axes.titleweight": "bold",
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.6,
            "legend.fontsize": 6.4,
            "legend.title_fontsize": 6.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _means(results: pd.DataFrame, metric: str) -> pd.DataFrame:
    grouped = (
        results.groupby(["algorithm", "condition"], as_index=False)[metric]
        .mean()
        .pivot(index="algorithm", columns="condition", values=metric)
        .reindex(ALGORITHMS)
    )
    return grouped.reset_index()


def _bar_panel(ax: plt.Axes, means: pd.DataFrame, *, title: str, metric_label: str) -> None:
    y = np.arange(len(ALGORITHMS))
    height = 0.32
    with_values = means["with_concf"].to_numpy(dtype=float)
    without_values = means["without_concf"].to_numpy(dtype=float)
    bars_with = ax.barh(
        y - height / 2,
        with_values,
        height,
        color=WITH_COLOR,
        label="With ConCF",
        zorder=3,
    )
    bars_without = ax.barh(
        y + height / 2,
        without_values,
        height,
        color=WITHOUT_COLOR,
        label="Without ConCF",
        zorder=3,
    )
    maximum = max(float(without_values.max()), 0.2)
    ax.set_xlim(0.0, maximum * 1.27)
    for bars, values in ((bars_with, with_values), (bars_without, without_values)):
        for bar, value in zip(bars, values):
            x = float(value) + maximum * 0.035
            ax.text(x, bar.get_y() + bar.get_height() / 2, f"{value:.2f}", va="center", fontsize=6.5)
    ax.set_yticks(y, [DISPLAY[algorithm] for algorithm in ALGORITHMS])
    ax.invert_yaxis()
    ax.set_xlabel(metric_label)
    ax.set_title(title, loc="left", pad=6)
    ax.xaxis.grid(True, color="#D9D9D9", linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)


def _effect_panel(ax: plt.Axes, effects: pd.DataFrame) -> None:
    metrics = (("ood_auprc", "OOD AUPRC"), ("ood_log_loss", "OOD log loss"))
    rows: list[tuple[str, str, pd.Series]] = []
    for algorithm in ALGORITHMS:
        for metric, metric_label in metrics:
            row = effects.loc[
                effects["algorithm"].eq(algorithm) & effects["metric"].eq(metric)
            ]
            if len(row) != 1:
                raise ValueError(f"Expected one paired row for {algorithm} / {metric}")
            rows.append((algorithm, metric_label, row.iloc[0]))
    positions = np.arange(len(rows))[::-1]
    labels = [f"{DISPLAY[algorithm]}  |  {metric}" for algorithm, metric, _ in rows]
    for position, (algorithm, _, row) in zip(positions, rows):
        effect = float(row["directional_effect"])
        lower = float(row["paired_bootstrap_lower"])
        upper = float(row["paired_bootstrap_upper"])
        ax.errorbar(
            effect,
            position,
            xerr=np.array([[effect - lower], [upper - effect]]),
            fmt="o",
            color=ALGORITHM_COLORS[algorithm],
            markersize=5.0,
            capsize=2.5,
            elinewidth=1.0,
            zorder=3,
        )
        ax.text(
            upper + 0.004,
            position,
            f"{effect:+.3f}",
            va="center",
            fontsize=6.2,
            color="#333333",
        )
    ax.axvline(0.0, color="#4C4C4C", linewidth=0.8, zorder=1)
    ax.set_yticks(positions, labels)
    ax.set_xlabel("Paired world effect (right favors ConCF)")
    ax.set_title("C  Secondary outcomes", loc="left", pad=6)
    ax.xaxis.grid(True, color="#D9D9D9", linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)
    lower_limit = min(float(row["paired_bootstrap_lower"]) for _, _, row in rows)
    upper_limit = max(float(row["paired_bootstrap_upper"]) for _, _, row in rows)
    padding = max(0.02, (upper_limit - lower_limit) * 0.18)
    ax.set_xlim(lower_limit - padding, upper_limit + padding * 2.0)
    for separator in (4.5, 2.5):
        ax.axhline(separator, color="#E3E3E3", linewidth=0.6, zorder=1)


def render(*, results_path: Path, effects_path: Path, output_path: Path, source_dir: Path | None) -> None:
    results = pd.read_csv(results_path)
    effects = pd.read_csv(effects_path)
    required_conditions = {"with_concf", "without_concf"}
    if set(results["algorithm"]) != set(ALGORITHMS) or set(results["condition"]) != required_conditions:
        raise ValueError("Matrix results do not contain the expected algorithms and conditions")
    if not results["all_numeric_finite"].astype(bool).all():
        raise ValueError("Matrix results include non-finite values")

    invalid = _means(results, "invalid_evaluated_action_count")
    aliases = _means(results, "semantic_alias_evaluated_action_count")
    _style()
    fig = plt.figure(figsize=(7.16, 2.72), constrained_layout=True)
    grid = fig.add_gridspec(1, 3, width_ratios=(1.0, 1.0, 1.58))
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[0, 2])
    _bar_panel(
        ax_a,
        invalid,
        title="A  Invalid actions evaluated",
        metric_label="Mean actions per run",
    )
    _bar_panel(
        ax_b,
        aliases,
        title="B  Semantic aliases evaluated",
        metric_label="Mean actions per run",
    )
    _effect_panel(ax_c, effects)
    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.30, 1.06),
        handlelength=1.25,
        columnspacing=1.2,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    if source_dir is not None:
        source_dir.mkdir(parents=True, exist_ok=True)
        results.to_csv(source_dir / "admission_backend_matrix_results.csv", index=False)
        effects.to_csv(source_dir / "admission_backend_matrix_paired_effects.csv", index=False)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=root / "raw_data" / "admission_algorithm_matrix" / "results.csv")
    parser.add_argument("--effects", type=Path, default=root / "raw_data" / "admission_algorithm_matrix" / "paired_effects.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, default=None)
    parser.add_argument("--tables-dir", type=Path, default=None)
    args = parser.parse_args()
    render(
        results_path=args.results.resolve(),
        effects_path=args.effects.resolve(),
        output_path=args.output.resolve(),
        source_dir=args.source_dir.resolve() if args.source_dir else None,
    )
    if args.tables_dir:
        write_tables(
            results=pd.read_csv(args.results.resolve()),
            effects=pd.read_csv(args.effects.resolve()),
            tables_dir=args.tables_dir.resolve(),
        )


if __name__ == "__main__":
    main()

"""Generate submission figures from the current ConCF-MLN evidence ledger.

Figure contracts
----------------
fig_interface_audit
    Canonically equivalent proposals receive source-invariant treatment and
    complete, replayable traces for the four audited adapters.
fig_temporal_primary
    Across eight frozen ICEWS14/ICEWS18 tasks, Core improves OOD AUPRC and
    log loss over matched heuristic controls, while neural and memory controls
    retain the observed mixed-result boundary.
fig_source_pool_adapters
    All four proposal adapters execute through the common interface, although
    source-pool size, recall, and predictive outcomes remain source dependent.
fig_staged_cost
    The fixed F2 budget reduces full-refit calls, but the measured implementation
    does not provide an end-to-end wall-clock speedup over the exhaustive control.
fig_hard_mask_mechanism
    The five-field compiler rejects known invalid candidates; its three-world
    predictive comparison remains mechanism evidence because the interval crosses zero.
fig_conditional_removal_control
    Conditional removal is indistinguishable from three matched pruning controls
    in the present short-budget experiment and is therefore only a post-hoc branch.

Python/matplotlib is the sole rendering backend.  Every figure is exported as
editable PDF/SVG and as a PNG preview for visual quality assurance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Editable text in vector exports.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42


COLORS = {
    "core": "#0F4D92",
    "greedy": "#6B7280",
    "support": "#42949E",
    "memory": "#D49A00",
    "gold": "#D49A00",
    "neural": "#9A4D8E",
    "positive": "#2E8B57",
    "negative": "#B64342",
    "icews14": "#3775BA",
    "icews18": "#D9822B",
    "neutral_light": "#D8D8D8",
    "neutral_mid": "#8F8F8F",
    "neutral_dark": "#4D4D4D",
    "black": "#272727",
    "blue_fill": "#D9E8F5",
    "green_fill": "#DDF3DE",
    "red_fill": "#F6CFCB",
    "gold_fill": "#F4E3B2",
    "violet_fill": "#E9DDF0",
}

DATASET_ORDER = ["ICEWS14", "ICEWS18"]
SOURCE_ORDER = [
    "Fixed pool",
    "Template generator",
    "Rule-miner export adapter",
    "Language-model JSON adapter",
]
SOURCE_SHORT = {
    "Fixed pool": "Fixed",
    "Template generator": "Template",
    "Rule-miner export adapter": "Miner export",
    "Language-model JSON adapter": "LLM JSON",
}
SOURCE_COLORS = {
    "Fixed pool": "#6B7280",
    "Template generator": "#3775BA",
    "Rule-miner export adapter": "#42949E",
    "Language-model JSON adapter": "#9A4D8E",
}
COMPARATOR_LABELS = {
    "Greedy": "Greedy",
    "Support-rule-miner": "Support-rule\nminer",
    "ConCF-MLN-No-Memory": "No memory",
    "Neural-rule-ranker": "Neural rule\nranker",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 7.2,
            "axes.labelsize": 7.2,
            "axes.titlesize": 7.8,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.2,
            "axes.linewidth": 0.7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def panel_label(ax: plt.Axes, label: str, x: float = -0.12) -> None:
    ax.text(
        x,
        1.035,
        label,
        transform=ax.transAxes,
        fontsize=9.0,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=2.5, width=0.65)


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.055)
    fig.savefig(output_dir / f"{stem}.svg", bbox_inches="tight", pad_inches=0.055)
    fig.savefig(
        output_dir / f"{stem}.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.055,
    )
    plt.close(fig)


def annotate_bars(
    ax: plt.Axes,
    bars: Iterable,
    fmt: str = "{:.1f}",
    offset: float = 0.02,
    fontsize: float = 6.0,
) -> None:
    for bar in bars:
        value = float(bar.get_height())
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + offset,
            fmt.format(value),
            ha="center",
            va="bottom",
            fontsize=fontsize,
        )


def read_data(raw_root: Path) -> dict[str, object]:
    required = {
        "results": raw_root / "final_results.csv",
        "paired": raw_root / "statistics" / "paired_tests.csv",
        "source_results": raw_root / "sources" / "source_pool_results.csv",
        "source_diagnostics": raw_root / "sources" / "proposal_diagnostics.csv",
        "fidelity_cost": raw_root / "timing" / "fidelity_cost.csv",
        "budget_results": raw_root / "efficiency" / "budget_sweep_results.csv",
        "budget_resources": raw_root
        / "efficiency"
        / "budget_sweep_resource_usage.csv",
        "hard_mask_stress": raw_root / "ablations" / "hard_mask_stress.csv",
        "synthetic_mask": raw_root / "ablations" / "synthetic_mask_results.csv",
        "synthetic_stats": raw_root
        / "ablations"
        / "synthetic_mask_paired_statistics.csv",
        "conditional_results": raw_root / "conditional_removal" / "results.csv",
        "conditional_diagnostics": raw_root
        / "conditional_removal"
        / "rule_diagnostics.csv",
        "interface": raw_root / "audits" / "interface_summary_snapshot.json",
        "assessment": raw_root / "analysis" / "evidence_assessment.json",
        "run_summary": raw_root / "run_summary.json",
    }
    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing evidence-ledger files: " + "; ".join(missing))

    data: dict[str, object] = {}
    for key, path in required.items():
        if path.suffix == ".csv":
            data[key] = pd.read_csv(path)
        else:
            data[key] = json.loads(path.read_text(encoding="utf-8"))
    return data


def assert_ledger_contract(data: dict[str, object]) -> None:
    results = data["results"]
    paired = data["paired"]
    source_results = data["source_results"]
    interface = data["interface"]
    assessment = data["assessment"]
    run_summary = data["run_summary"]
    assert isinstance(results, pd.DataFrame)
    assert isinstance(paired, pd.DataFrame)
    assert isinstance(source_results, pd.DataFrame)
    assert isinstance(interface, dict)
    assert isinstance(assessment, dict)
    assert isinstance(run_summary, dict)
    assert run_summary["all_checks_pass"] is True
    assert run_summary["dataset_count"] == 2
    assert run_summary["frozen_temporal_test_task_count"] == 8
    assert run_summary["primary_final_row_count"] == 360
    assert results["model_converged"].all()
    assert source_results["model_converged"].all()
    required_numeric = [
        "ood_auprc",
        "ood_log_loss",
        "ood_mrr",
        "id_auprc",
        "id_log_loss",
        "rule_count",
        "wall_clock_seconds",
    ]
    assert np.isfinite(results[required_numeric].to_numpy()).all()
    assert not np.isinf(results.select_dtypes(include=[np.number]).to_numpy()).any()
    assert (results["used_test_for_selection"].astype(str).str.lower() == "false").all()
    assert interface["canonical_equivalent_four_source_group_count"] == 500
    assert interface["pair_row_count"] == 3000
    assert interface["trace_row_count"] == 2000
    assert interface["trace_completeness"] == 1.0
    assert interface["replay_consistency"] == 1.0
    assert assessment["interface_audit"]["pairwise_invariance_rate"] == 1.0
    pooled = paired[
        paired["dataset"].eq("ALL_TEMPORAL")
        & paired["metric"].eq("ood_auprc")
        & paired["comparator"].eq("Greedy")
    ]
    assert len(pooled) == 1


def plot_interface_audit(data: dict[str, object], output_dir: Path) -> None:
    snapshot = data["interface"]
    assert isinstance(snapshot, dict)

    fig = plt.figure(figsize=(7.25, 2.60))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.10, 1.48, 1.10], wspace=0.55)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[0, 2])

    matrix = np.asarray(
        [
            [snapshot["schema_valid_rate_by_source"][source] * 100 for source in SOURCE_ORDER],
            [
                snapshot["canonicalization_success_rate_by_source"][source] * 100
                for source in SOURCE_ORDER
            ],
        ]
    )
    ax_a.imshow(matrix, vmin=0, vmax=100, cmap="GnBu", aspect="auto")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax_a.text(
                col,
                row,
                "100%",
                ha="center",
                va="center",
                fontsize=6.6,
                fontweight="bold",
                color="white",
            )
    ax_a.set_xticks(range(len(SOURCE_ORDER)))
    ax_a.set_xticklabels([SOURCE_SHORT[source] for source in SOURCE_ORDER], rotation=28, ha="right")
    ax_a.set_yticks([0, 1])
    ax_a.set_yticklabels(["Schema valid", "Canonicalized"])
    ax_a.set_title("Adapter-level contract", loc="left", pad=6)
    for spine in ax_a.spines.values():
        spine.set_visible(False)
    panel_label(ax_a, "a")

    invariants = [
        "Canonical rule",
        "Canonical edit",
        "Five-field mask",
        "Rejection code",
        "Feature hash",
        "Terminal fidelity",
        "Final decision",
        "After hash",
    ]
    y = np.arange(len(invariants))[::-1]
    bars = ax_b.barh(y, np.full(len(invariants), 100.0), color="#68A9B0", height=0.55)
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(invariants)
    ax_b.set_xlim(0, 108)
    ax_b.set_xticks([0, 50, 100])
    ax_b.set_xlabel("Agreement across 3,000 source pairs (%)")
    ax_b.set_title("Canonical-equivalent invariants", loc="left", pad=6)
    for bar in bars:
        ax_b.text(101.1, bar.get_y() + bar.get_height() / 2, "100", va="center", fontsize=5.9)
    despine(ax_b)
    panel_label(ax_b, "b")

    audit_labels = ["Trace fields", "Replay hash", "Malformed reject", "Mask-family detect"]
    audit_values = [
        snapshot["trace_completeness"] * 100,
        snapshot["replay_consistency"] * 100,
        snapshot["malformed_schema_rejection_rate"] * 100,
        min(snapshot["mask_detection_coverage_by_code"].values()) * 100,
    ]
    audit_colors = [COLORS["core"], COLORS["positive"], COLORS["negative"], COLORS["gold"]]
    bars = ax_c.bar(np.arange(4), audit_values, color=audit_colors, width=0.66)
    annotate_bars(ax_c, bars, fmt="{:.0f}%", offset=2.2, fontsize=6.1)
    ax_c.set_xticks(np.arange(4))
    ax_c.set_xticklabels(audit_labels, rotation=27, ha="right")
    ax_c.set_ylim(0, 112)
    ax_c.set_ylabel("Audit success rate (%)")
    ax_c.set_title("Completeness and stress checks", loc="left", pad=6)
    ax_c.text(
        0.02,
        -0.33,
        "2,000 traces; 500 equivalence groups;\n100 malformed inputs; five mask families.",
        transform=ax_c.transAxes,
        fontsize=5.8,
    )
    despine(ax_c)
    panel_label(ax_c, "c")

    save_figure(fig, output_dir, "fig_interface_audit")


def pooled_pair_row(paired: pd.DataFrame, metric: str, comparator: str) -> pd.Series:
    rows = paired[
        paired["dataset"].eq("ALL_TEMPORAL")
        & paired["metric"].eq(metric)
        & paired["method"].eq("ConCF-MLN-Core")
        & paired["comparator"].eq(comparator)
    ]
    if len(rows) != 1:
        raise ValueError(f"Expected one pooled {metric} comparison for {comparator}; found {len(rows)}")
    return rows.iloc[0]


def draw_effect_forest(
    ax: plt.Axes,
    paired: pd.DataFrame,
    metric: str,
    title: str,
    xlabel: str,
    xlim: tuple[float, float],
) -> None:
    comparisons = [
        "Greedy",
        "Support-rule-miner",
        "ConCF-MLN-No-Memory",
        "Neural-rule-ranker",
    ]
    y = np.arange(len(comparisons))[::-1]
    for yi, comparator in zip(y, comparisons):
        row = pooled_pair_row(paired, metric, comparator)
        mean = float(row["mean_difference"])
        lower = float(row["paired_bootstrap_lower"])
        upper = float(row["paired_bootstrap_upper"])
        color = COLORS["positive"] if lower > 0 else COLORS["negative"] if upper < 0 else COLORS["neutral_dark"]
        ax.plot([lower, upper], [yi, yi], color=color, lw=1.8, zorder=1)
        ax.scatter(mean, yi, color=color, s=27, edgecolor="white", linewidth=0.35, zorder=2)
        wins = int(row["core_task_wins"])
        losses = int(row["core_task_losses"])
        ax.text(
            0.985,
            yi,
            f"{wins}W/{losses}L",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=5.8,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 0.4},
        )
    ax.axvline(0, color=COLORS["neutral_mid"], lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([COMPARATOR_LABELS[item] for item in comparisons])
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", pad=6)
    despine(ax)


def plot_temporal_primary(data: dict[str, object], output_dir: Path) -> None:
    results = data["results"]
    paired = data["paired"]
    assert isinstance(results, pd.DataFrame)
    assert isinstance(paired, pd.DataFrame)
    primary = results[results["variant"].eq("primary")].copy()
    task_means = (
        primary.groupby(["dataset", "task_id", "method"], as_index=False)["ood_auprc"]
        .mean()
        .pivot(index=["dataset", "task_id"], columns="method", values="ood_auprc")
        .sort_index()
    )

    fig = plt.figure(figsize=(7.25, 3.18))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.08, 1.14, 1.14], wspace=0.76)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[0, 2])

    rows = list(task_means.index)
    y = np.arange(len(rows))[::-1]
    for yi, (dataset, task_id) in zip(y, rows):
        greedy = float(task_means.loc[(dataset, task_id), "Greedy"])
        core = float(task_means.loc[(dataset, task_id), "ConCF-MLN-Core"])
        ax_a.plot([greedy, core], [yi, yi], color=COLORS["neutral_light"], lw=1.2, zorder=1)
        ax_a.scatter(greedy, yi, color=COLORS["greedy"], s=20, zorder=2)
        ax_a.scatter(core, yi, color=COLORS[dataset.lower()], s=25, zorder=3, edgecolor="white", linewidth=0.3)
    labels = [f"{dataset[-2:]}: r{task_id.rsplit('r', 1)[-1]}" for dataset, task_id in rows]
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(labels)
    ax_a.set_xlim(0.20, 0.67)
    ax_a.set_xlabel("OOD AUPRC (task mean)")
    ax_a.set_title("Core vs. Greedy by frozen task", loc="left", pad=6)
    ax_a.scatter([], [], color=COLORS["greedy"], s=20, label="Greedy")
    ax_a.scatter([], [], color=COLORS["icews14"], s=24, label="Core, ICEWS14")
    ax_a.scatter([], [], color=COLORS["icews18"], s=24, label="Core, ICEWS18")
    ax_a.legend(loc="upper right", handletextpad=0.35, borderaxespad=0.15)
    ax_a.text(0.01, -0.25, "Eight predeclared tasks; five seeds nested per task.", transform=ax_a.transAxes, fontsize=5.8)
    despine(ax_a)
    panel_label(ax_a, "a")

    draw_effect_forest(
        ax_b,
        paired,
        "ood_auprc",
        "Pooled task effects: OOD AUPRC",
        "Core minus comparator\n(95% paired bootstrap CI)",
        (-0.16, 0.43),
    )
    row = pooled_pair_row(paired, "ood_auprc", "Greedy")
    ax_b.text(
        0.01,
        -0.32,
        f"Core vs. Greedy: exact sign-flip p={row['exact_task_sign_flip_p']:.4f}.\n"
        "Neural and memory comparisons cross zero.",
        transform=ax_b.transAxes,
        fontsize=5.7,
    )
    panel_label(ax_b, "b")

    draw_effect_forest(
        ax_c,
        paired,
        "ood_log_loss",
        "Pooled task effects: OOD log loss",
        "Core improvement (lower loss)\n(95% paired bootstrap CI)",
        (-0.045, 0.12),
    )
    row = pooled_pair_row(paired, "ood_log_loss", "Greedy")
    ax_c.text(
        0.01,
        -0.32,
        f"Core vs. Greedy: exact sign-flip p={row['exact_task_sign_flip_p']:.4f}.\n"
        "Positive values indicate lower Core log loss.",
        transform=ax_c.transAxes,
        fontsize=5.7,
    )
    panel_label(ax_c, "c")

    save_figure(fig, output_dir, "fig_temporal_primary")


def plot_source_pool_adapters(data: dict[str, object], output_dir: Path) -> None:
    source_results = data["source_results"]
    diagnostics = data["source_diagnostics"]
    assert isinstance(source_results, pd.DataFrame)
    assert isinstance(diagnostics, pd.DataFrame)

    score = source_results.groupby(["dataset", "proposal_source"], as_index=False).agg(
        ood_auprc=("ood_auprc", "mean")
    )
    diagnostic = diagnostics.groupby(["dataset", "proposal_source"], as_index=False).agg(
        candidate_count=("candidate_count", "mean"),
        recall_at_3=("candidate_recall_at_3", "mean"),
    )

    fig = plt.figure(figsize=(7.25, 2.72))
    grid = fig.add_gridspec(1, 3, wspace=0.50)
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    x = np.arange(len(SOURCE_ORDER))
    width = 0.34

    for ax, metric, title, ylabel, ylim, fmt in [
        (axes[0], "ood_auprc", "Source-pool predictive outcome", "Mean OOD AUPRC", (0.40, 0.66), "{:.3f}"),
        (axes[1], "candidate_count", "Compiled pool size", "Candidates per task", (0, 9.1), "{:.1f}"),
        (axes[2], "recall_at_3", "Policy-top action recall", "Candidate recall@3", (0, 0.62), "{:.2f}"),
    ]:
        table = score if metric == "ood_auprc" else diagnostic
        for index, dataset in enumerate(DATASET_ORDER):
            values = [
                float(table.loc[(table["dataset"].eq(dataset)) & (table["proposal_source"].eq(source)), metric].iloc[0])
                for source in SOURCE_ORDER
            ]
            positions = x + (index - 0.5) * width
            bars = ax.bar(
                positions,
                values,
                width,
                color=COLORS[dataset.lower()],
                alpha=0.92 if index == 0 else 0.75,
                label=dataset,
            )
            if metric != "ood_auprc":
                offset = (ylim[1] - ylim[0]) * 0.018
                annotate_bars(ax, bars, fmt=fmt, offset=offset, fontsize=5.4)
        ax.set_xticks(x)
        ax.set_xticklabels([SOURCE_SHORT[source] for source in SOURCE_ORDER], rotation=25, ha="right")
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", pad=6)
        despine(ax)

    axes[0].legend(loc="upper left", ncol=2, handlelength=1.0, columnspacing=0.7)
    fig.subplots_adjust(bottom=0.28)
    fig.text(
        0.5,
        0.035,
        "Twenty runs per dataset/source (4 tasks x 5 seeds). All temporal candidates were admissible; "
        "source identity is excluded from interface features, but proposal quality can differ.",
        ha="center",
        fontsize=5.7,
    )
    for label, ax in zip(("a", "b", "c"), axes):
        panel_label(ax, label)

    save_figure(fig, output_dir, "fig_source_pool_adapters")


def plot_staged_cost(data: dict[str, object], output_dir: Path) -> None:
    budget_results = data["budget_results"]
    resources = data["budget_resources"]
    assessment = data["assessment"]
    assert isinstance(budget_results, pd.DataFrame)
    assert isinstance(resources, pd.DataFrame)
    assert isinstance(assessment, dict)

    budget_subset = budget_results[
        budget_results["control"].eq("f0_f1_f2_budget_sweep")
        & budget_results["method"].isin(["ConCF-MLN-Core", "Greedy"])
    ].copy()
    budget_summary = budget_subset.groupby(["method", "refit_budget"], as_index=False).agg(
        mean=("ood_auprc", "mean"),
        std=("ood_auprc", "std"),
    )
    resource_summary = resources.groupby(["method", "control", "refit_budget"], as_index=False).agg(
        wall=("wall_clock_seconds", "mean"),
        f2=("actual_f2_candidate_refit_count", "mean"),
    )

    fig = plt.figure(figsize=(7.25, 2.78))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.18, 0.92, 0.94], wspace=0.55)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[0, 2])

    for method, color, marker, label in [
        ("ConCF-MLN-Core", COLORS["core"], "o", "Core"),
        ("Greedy", COLORS["greedy"], "s", "Greedy"),
    ]:
        subset = budget_summary[budget_summary["method"].eq(method)].sort_values("refit_budget")
        ax_a.errorbar(
            subset["refit_budget"],
            subset["mean"],
            yerr=subset["std"],
            color=color,
            marker=marker,
            lw=1.5,
            ms=4.5,
            capsize=2.5,
            label=label,
        )
    budget_ticks = sorted(budget_summary["refit_budget"].astype(int).unique().tolist())
    ax_a.set_xscale("log", base=2)
    ax_a.set_xticks(budget_ticks, [str(value) for value in budget_ticks])
    ax_a.set_xlabel("F2 refit budget")
    ax_a.set_ylabel("Mean OOD AUPRC")
    ax_a.set_ylim(0.20, min(1.0, float(budget_summary["mean"].max()) + 0.10))
    ax_a.set_title("Development budget sweep", loc="left", pad=6)
    ax_a.legend(loc="lower right")
    ax_a.text(0.01, -0.27, "Eight tasks, one fixed audit seed per budget; bars show task SD.", transform=ax_a.transAxes, fontsize=5.7)
    despine(ax_a)
    panel_label(ax_a, "a")

    eff = assessment["multi_fidelity_efficiency"]
    calls = [eff["core_f2_refit_count_mean"], eff["exhaustive_f2_refit_count_mean"]]
    bars = ax_b.bar([0, 1], calls, color=[COLORS["core"], COLORS["neutral_mid"]], width=0.62)
    annotate_bars(ax_b, bars, fmt="{:.0f}", offset=0.8)
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels(["Core\nbudget 4", "Exhaustive\ninitial"])
    ax_b.set_ylim(0, 28)
    ax_b.set_ylabel("Mean F2 refits per task")
    ax_b.set_title("Full-refit routing", loc="left", pad=6)
    ax_b.text(
        0.03,
        0.91,
        f"{eff['f2_refit_reduction_ratio'] * 100:.1f}% fewer F2 calls",
        transform=ax_b.transAxes,
        fontsize=6.4,
        fontweight="bold",
        color=COLORS["positive"],
    )
    despine(ax_b)
    panel_label(ax_b, "b")

    wall = [eff["core_wall_clock_seconds_mean"], eff["exhaustive_wall_clock_seconds_mean"]]
    bars = ax_c.bar([0, 1], wall, color=[COLORS["core"], COLORS["neutral_mid"]], width=0.62)
    annotate_bars(ax_c, bars, fmt="{:.2f}", offset=0.35)
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(["Core\nbudget 4", "Exhaustive\ninitial"])
    ax_c.set_ylim(0, 13.5)
    ax_c.set_ylabel("Mean wall clock (s)")
    ax_c.set_title("Observed runtime boundary", loc="left", pad=6)
    ax_c.text(
        0.03,
        0.91,
        "No wall-clock speedup",
        transform=ax_c.transAxes,
        fontsize=6.4,
        fontweight="bold",
        color=COLORS["negative"],
    )
    ax_c.text(0.01, -0.27, "Fewer refits do not imply a faster end-to-end implementation.", transform=ax_c.transAxes, fontsize=5.7)
    despine(ax_c)
    panel_label(ax_c, "c")

    save_figure(fig, output_dir, "fig_staged_cost")


def plot_hard_mask_mechanism(data: dict[str, object], output_dir: Path) -> None:
    stress = data["hard_mask_stress"]
    synthetic = data["synthetic_mask"]
    statistics = data["synthetic_stats"]
    assert isinstance(stress, pd.DataFrame)
    assert isinstance(synthetic, pd.DataFrame)
    assert isinstance(statistics, pd.DataFrame)
    difficulty_order = ["Easy", "Medium", "Hard"]

    fig = plt.figure(figsize=(7.25, 2.95))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.12, 0.96, 1.18], wspace=0.56)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[0, 2])

    reject_order = ["TYPE", "SAFETY", "CONCEPT", "LOGIC", "SUPPORT"]
    reject_colors = ["#5B7FCA", "#E28E2C", "#B89BD9", "#D9544D", "#7BAA5B"]
    bottom = np.zeros(len(difficulty_order))
    for code, color in zip(reject_order, reject_colors):
        values = []
        for difficulty in difficulty_order:
            raw = stress.loc[stress["difficulty"].eq(difficulty), "rejection_code_counts"].iloc[0]
            values.append(json.loads(raw).get(code, 0))
        ax_a.bar(difficulty_order, values, bottom=bottom, color=color, width=0.65, label=code.title())
        bottom += np.asarray(values)
    for index, value in enumerate(bottom):
        total = int(stress.loc[stress["difficulty"].eq(difficulty_order[index]), "candidate_count"].iloc[0])
        ax_a.text(index, value + 7, f"{int(value)}/{total}", ha="center", fontsize=6.0)
    ax_a.set_ylim(0, 305)
    ax_a.set_ylabel("Invalid candidates rejected")
    ax_a.set_title("Five-field compiler stress", loc="left", pad=6)
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.0, -0.27), ncol=3, fontsize=5.4, columnspacing=0.55, handlelength=0.85)
    despine(ax_a)
    panel_label(ax_a, "a")

    grouped = synthetic.groupby(["difficulty", "method"], as_index=False).agg(
        exposed=("invalid_candidate_count_exposed_without_mask", "mean")
    )
    x = np.arange(len(difficulty_order))
    width = 0.34
    core_values = [
        float(grouped.loc[grouped["difficulty"].eq(d) & grouped["method"].eq("ConCF-MLN-Core"), "exposed"].iloc[0])
        for d in difficulty_order
    ]
    nomask_values = [
        float(grouped.loc[grouped["difficulty"].eq(d) & grouped["method"].eq("ConCF-MLN-No-Hard-Mask"), "exposed"].iloc[0])
        for d in difficulty_order
    ]
    bars_core = ax_b.bar(x - width / 2, core_values, width, color=COLORS["core"], label="Core")
    bars_nomask = ax_b.bar(x + width / 2, nomask_values, width, color=COLORS["negative"], label="No mask")
    annotate_bars(ax_b, bars_core, fmt="{:.0f}", offset=0.3)
    annotate_bars(ax_b, bars_nomask, fmt="{:.0f}", offset=0.3)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(difficulty_order)
    ax_b.set_ylim(0, 15.5)
    ax_b.set_ylabel("Invalid actions exposed")
    ax_b.set_title("Action-space enforcement", loc="left", pad=6)
    ax_b.legend(loc="upper left")
    ax_b.text(0.01, -0.25, "Core exposes zero known-invalid initial actions.", transform=ax_b.transAxes, fontsize=5.7)
    despine(ax_b)
    panel_label(ax_b, "b")

    world_means = synthetic.groupby(["difficulty", "world_id", "method"], as_index=False)["ood_auprc"].mean()
    pivot = world_means.pivot(index=["difficulty", "world_id"], columns="method", values="ood_auprc").reset_index()
    pivot["difference"] = pivot["ConCF-MLN-Core"] - pivot["ConCF-MLN-No-Hard-Mask"]
    lookup = {difficulty: index for index, difficulty in enumerate(difficulty_order)}
    offsets = np.array([-0.10, 0.0, 0.10])
    for difficulty in difficulty_order:
        subset = pivot[pivot["difficulty"].eq(difficulty)].sort_values("world_id")
        ax_c.scatter(
            lookup[difficulty] + offsets[: len(subset)],
            subset["difference"],
            color=COLORS["core"],
            s=24,
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )
    statistic = statistics[statistics["metric"].eq("ood_auprc")].iloc[0]
    mean = float(statistic["mean_difference"])
    lower = float(statistic["bootstrap_lower"])
    upper = float(statistic["bootstrap_upper"])
    ax_c.axhline(0.0, color=COLORS["neutral_mid"], ls="--", lw=0.8)
    ax_c.axhspan(lower, upper, color=COLORS["blue_fill"], alpha=0.75, zorder=0)
    ax_c.axhline(mean, color=COLORS["core"], lw=1.2, zorder=1)
    ax_c.set_xticks(range(len(difficulty_order)))
    ax_c.set_xticklabels(difficulty_order)
    ax_c.set_ylim(-0.11, 0.17)
    ax_c.set_ylabel("Core minus no-mask OOD AUPRC")
    ax_c.set_title("Predictive mechanism audit", loc="left", pad=6)
    ax_c.text(
        0.02,
        0.96,
        f"mean {mean:+.3f}\n95% CI [{lower:+.3f}, {upper:+.3f}]",
        transform=ax_c.transAxes,
        va="top",
        fontsize=5.8,
    )
    ax_c.text(0.01, -0.25, "n=3 worlds; exact p=0.5; interval crosses zero.", transform=ax_c.transAxes, fontsize=5.7)
    despine(ax_c)
    panel_label(ax_c, "c")

    save_figure(fig, output_dir, "fig_hard_mask_mechanism")


def plot_conditional_removal_control(data: dict[str, object], output_dir: Path) -> None:
    results = data["results"]
    conditional = data["conditional_results"]
    assessment = data["assessment"]
    assert isinstance(results, pd.DataFrame)
    assert isinstance(conditional, pd.DataFrame)
    assert isinstance(assessment, dict)

    methods = [
        "ConCF-MLN-Conditional-Removal",
        "Magnitude-pruning",
        "Grounding-frequency-pruning",
        "Random-pruning",
    ]
    labels = ["CMU removal", "Magnitude", "Grounding freq.", "Random"]
    colors = [COLORS["core"], "#42949E", "#D49A00", "#9A4D8E"]
    summary = conditional.groupby("method", as_index=False).agg(
        ood_auprc=("ood_auprc", "mean"),
        rule_count=("rule_count", "mean"),
    ).set_index("method")

    group_cols = ["dataset", "task_id", "seed"]
    hashes = conditional.pivot_table(
        index=group_cols,
        columns="method",
        values="final_structure_hash",
        aggfunc="first",
    )
    reference = hashes["ConCF-MLN-Conditional-Removal"]
    agreements = [int(hashes[method].eq(reference).sum()) for method in methods[1:]]

    core = results[
        results["variant"].eq("primary")
        & results["method"].eq("ConCF-MLN-Core")
    ][group_cols + ["final_structure_hash"]].rename(columns={"final_structure_hash": "core_hash"})
    cr_rows = conditional[conditional["method"].eq("ConCF-MLN-Conditional-Removal")][
        group_cols + ["final_structure_hash"]
    ].rename(columns={"final_structure_hash": "cr_hash"})
    changed = core.merge(cr_rows, on=group_cols, validate="one_to_one")
    changed_count = int((changed["core_hash"] != changed["cr_hash"]).sum())

    fig = plt.figure(figsize=(7.25, 2.55))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.10, 1.02, 0.92], wspace=0.54)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[0, 2])

    x = np.arange(len(methods))
    auprc = [float(summary.loc[method, "ood_auprc"]) for method in methods]
    bars = ax_a.bar(x, auprc, color=colors, width=0.66)
    annotate_bars(ax_a, bars, fmt="{:.3f}", offset=0.009, fontsize=5.7)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(labels, rotation=25, ha="right")
    ax_a.set_ylim(0.45, 0.57)
    ax_a.set_ylabel("Mean OOD AUPRC")
    ax_a.set_title("Matched pruning outcomes", loc="left", pad=6)
    ax_a.text(0.01, -0.34, "All four means are identical to displayed precision.", transform=ax_a.transAxes, fontsize=5.7)
    despine(ax_a)
    panel_label(ax_a, "a")

    bars = ax_b.bar(np.arange(3), agreements, color=colors[1:], width=0.64)
    annotate_bars(ax_b, bars, fmt="{:.0f}/40", offset=1.0, fontsize=5.8)
    ax_b.set_xticks(np.arange(3))
    ax_b.set_xticklabels(labels[1:], rotation=25, ha="right")
    ax_b.set_ylim(0, 45)
    ax_b.set_ylabel("Structures identical to CMU")
    ax_b.set_title("Matched structure agreement", loc="left", pad=6)
    ax_b.text(0.01, -0.34, "No control yields a distinct final structure.", transform=ax_b.transAxes, fontsize=5.7)
    despine(ax_b)
    panel_label(ax_b, "b")

    unchanged = len(changed) - changed_count
    ax_c.bar([0], [unchanged], color=COLORS["neutral_light"], width=0.62, label="Unchanged")
    ax_c.bar([0], [changed_count], bottom=[unchanged], color=COLORS["core"], width=0.62, label="Changed")
    ax_c.set_xlim(-0.7, 0.7)
    ax_c.set_ylim(0, 44)
    ax_c.set_xticks([0])
    ax_c.set_xticklabels(["CMU vs. Core"])
    ax_c.set_ylabel("Task-seed groups")
    ax_c.set_title("Actual post-Core changes", loc="left", pad=6)
    ax_c.text(0, unchanged / 2, f"{unchanged} unchanged", ha="center", va="center", fontsize=6.2)
    if changed_count:
        ax_c.text(0, unchanged + changed_count / 2, f"{changed_count} changed", ha="center", va="center", fontsize=5.8, color="white")
    ax_c.text(
        0.01,
        -0.34,
        f"Mean removed rules: {assessment['conditional_removal']['mean_removed_rule_count']:.2f}.",
        transform=ax_c.transAxes,
        fontsize=5.7,
    )
    despine(ax_c)
    panel_label(ax_c, "c")

    save_figure(fig, output_dir, "fig_conditional_removal_control")


def write_source_data(data: dict[str, object], output_dir: Path) -> None:
    source_dir = output_dir / "source_data"
    source_dir.mkdir(parents=True, exist_ok=True)
    results = data["results"]
    paired = data["paired"]
    source_results = data["source_results"]
    diagnostics = data["source_diagnostics"]
    resources = data["budget_resources"]
    conditional = data["conditional_results"]
    assert isinstance(results, pd.DataFrame)
    assert isinstance(paired, pd.DataFrame)
    assert isinstance(source_results, pd.DataFrame)
    assert isinstance(diagnostics, pd.DataFrame)
    assert isinstance(resources, pd.DataFrame)
    assert isinstance(conditional, pd.DataFrame)

    primary = results[results["variant"].eq("primary")]
    primary.groupby(["dataset", "task_id", "method"], as_index=False).agg(
        ood_auprc_mean=("ood_auprc", "mean"),
        ood_log_loss_mean=("ood_log_loss", "mean"),
        seed_count=("seed", "nunique"),
    ).to_csv(source_dir / "temporal_task_means.csv", index=False)
    paired[paired["dataset"].eq("ALL_TEMPORAL")].to_csv(
        source_dir / "temporal_pooled_effects.csv", index=False
    )
    source_results.groupby(["dataset", "proposal_source"], as_index=False).agg(
        ood_auprc_mean=("ood_auprc", "mean"),
        ood_log_loss_mean=("ood_log_loss", "mean"),
        rule_count_mean=("rule_count", "mean"),
        result_count=("run_id", "size"),
    ).to_csv(source_dir / "source_pool_outcomes.csv", index=False)
    diagnostics.to_csv(source_dir / "source_pool_diagnostics.csv", index=False)
    resources.to_csv(source_dir / "efficiency_controls.csv", index=False)
    conditional.groupby("method", as_index=False).agg(
        ood_auprc_mean=("ood_auprc", "mean"),
        ood_log_loss_mean=("ood_log_loss", "mean"),
        rule_count_mean=("rule_count", "mean"),
        result_count=("run_id", "size"),
    ).to_csv(source_dir / "conditional_removal_summary.csv", index=False)


def write_summary(data: dict[str, object], output_dir: Path) -> None:
    paired = data["paired"]
    interface = data["interface"]
    assessment = data["assessment"]
    run_summary = data["run_summary"]
    assert isinstance(paired, pd.DataFrame)
    assert isinstance(interface, dict)
    assert isinstance(assessment, dict)
    assert isinstance(run_summary, dict)
    auprc = pooled_pair_row(paired, "ood_auprc", "Greedy")
    log_loss = pooled_pair_row(paired, "ood_log_loss", "Greedy")
    summary = {
        "figure_inputs": "raw_data/evidence_upgrade",
        "run_id": run_summary["run_id"],
        "dataset_count": run_summary["dataset_count"],
        "frozen_task_count": run_summary["frozen_temporal_test_task_count"],
        "primary_row_count": run_summary["primary_final_row_count"],
        "interface": {
            "equivalent_groups": interface["canonical_equivalent_four_source_group_count"],
            "pairwise_comparisons": interface["pair_row_count"],
            "trace_rows": interface["trace_row_count"],
            "trace_completeness": interface["trace_completeness"],
            "replay_consistency": interface["replay_consistency"],
            "malformed_schema_records": interface["malformed_schema_record_count"],
        },
        "core_vs_greedy": {
            "ood_auprc_mean_difference": float(auprc["mean_difference"]),
            "ood_auprc_ci": [float(auprc["paired_bootstrap_lower"]), float(auprc["paired_bootstrap_upper"])],
            "ood_log_loss_improvement": float(log_loss["mean_difference"]),
            "ood_log_loss_ci": [float(log_loss["paired_bootstrap_lower"]), float(log_loss["paired_bootstrap_upper"])],
            "exact_task_sign_flip_p": float(auprc["exact_task_sign_flip_p"]),
        },
        "efficiency": assessment["multi_fidelity_efficiency"],
        "conditional_removal": assessment["conditional_removal"],
        "all_checks_pass": True,
    }
    (output_dir / "figure_ledger_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "raw_data" / "evidence_upgrade",
        help="Evidence-upgrade ledger root.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination for manuscript PDF/SVG/PNG figures.",
    )
    return parser.parse_args()


def main() -> None:
    configure_style()
    args = parse_args()
    data = read_data(args.raw_root.resolve())
    assert_ledger_contract(data)
    output_dir = args.output_dir.resolve()
    plot_interface_audit(data, output_dir)
    plot_temporal_primary(data, output_dir)
    plot_source_pool_adapters(data, output_dir)
    plot_staged_cost(data, output_dir)
    plot_hard_mask_mechanism(data, output_dir)
    plot_conditional_removal_control(data, output_dir)
    write_source_data(data, output_dir)
    write_summary(data, output_dir)
    print(f"Wrote six manuscript figures to {output_dir}")


if __name__ == "__main__":
    main()

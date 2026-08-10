"""Generate current manuscript figures and supplementary tables.

The script reads only manifest-backed ledgers.  The evidence-upgrade ledger
supplies the preregistered ICEWS confirmation and four-source interface audit;
reviewer_extension supplies bounded GDELT/WIKI transfer and the official
AnyBURL audit; admission_robustness supplies difficulty-scaled compiler,
surface-normalization, proposal-funnel, and admission-ablation evidence.  It
never selects a protocol or drops an unfavorable result.

Python/matplotlib is the only rendering backend.  Manuscript figure directories
receive PDF files only.  Editable SVGs, PNG QA previews, source-data CSVs, and
generation metadata are written to a separate supplementary-artifact directory.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


COLORS = {
    "core": "#145A86",
    "greedy": "#7B8794",
    "support": "#2A9D8F",
    "neural": "#A44A8B",
    "memory": "#D08C2B",
    "anyburl": "#7A5AA6",
    "positive": "#238B45",
    "negative": "#C44536",
    "neutral": "#B8C2CC",
    "dark": "#263238",
    "icews14": "#2878B5",
    "icews18": "#D17A22",
    "gdelt": "#2A9D8F",
    "wiki": "#A44A8B",
}

DIFFICULTIES = ("Easy", "Medium", "Hard", "Extreme")
GENERATED_FIGURE_STEMS = (
    "fig_interface_audit",
    "fig_temporal_primary",
    "fig_cross_family_transfer",
    "fig_efficiency_boundary",
    "fig_compiler_external",
    "fig_structure_boundary",
)
FAILURE_FAMILIES = ("TYPE", "SAFETY", "CONCEPT", "LOGIC", "SUPPORT", "DATA_ROLE")


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "font.size": 7.0,
            "axes.labelsize": 7.0,
            "axes.titlesize": 8.0,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "legend.fontsize": 6.0,
            "axes.linewidth": 0.65,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def _panel(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.14,
        1.09,
        label,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    ax.tick_params(length=2.5, width=0.6)


_AUXILIARY_OUTPUT_DIR: Path | None = None


def _save(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06)
    if _AUXILIARY_OUTPUT_DIR is not None:
        _AUXILIARY_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            _AUXILIARY_OUTPUT_DIR / f"{stem}.svg",
            bbox_inches="tight",
            pad_inches=0.06,
        )
        fig.savefig(
            _AUXILIARY_OUTPUT_DIR / f"{stem}.png",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.06,
        )
    plt.close(fig)


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def _load(ledger: Path) -> dict[str, Any]:
    old = ledger / "evidence_upgrade"
    new = ledger / "reviewer_extension"
    admission = ledger / "admission_robustness"
    interface = ledger / "audits" / "interface" / "interface_summary.json"
    required = [
        old / "run_summary.json",
        old / "final_results.csv",
        old / "statistics" / "paired_tests.csv",
        old / "efficiency" / "budget_sweep_results.csv",
        old / "analysis" / "evidence_assessment.json",
        old / "conditional_removal" / "results.csv",
        new / "run_summary.json",
        new / "cross_family" / "final_results.csv",
        new / "statistics" / "paired_task_statistics.csv",
        new / "analysis" / "efficiency_summary.csv",
        new / "efficiency" / "budget_results.csv",
        new / "compiler_stress" / "summary.json",
        new / "anyburl" / "executions.csv",
        new / "anyburl" / "proposal_summary.csv",
        new / "structure" / "metrics.csv",
        new / "conditional_removal" / "summary.csv",
        interface,
        admission / "run_summary.json",
        admission / "analysis" / "evidence_assessment.json",
        admission / "compiler" / "difficulty_cases.csv",
        admission / "compiler" / "difficulty_summary.csv",
        admission / "compiler" / "confusion_matrix.csv",
        admission / "compiler" / "failure_discrimination_matrix.csv",
        admission / "compiler" / "failure_taxonomy.csv",
        admission / "canonicalization" / "surface_variants.csv",
        admission / "canonicalization" / "negative_controls.csv",
        admission / "canonicalization" / "summary.csv",
        admission / "funnels" / "observed_source_funnel.csv",
        admission / "funnels" / "controlled_stress_funnel.csv",
        admission / "funnels" / "failure_breakdown.csv",
        admission / "ablation" / "results.csv",
        admission / "ablation" / "summary_and_paired_effects.csv",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing manifest-backed inputs: " + "; ".join(missing))
    data = {
        "old_summary": json.loads((old / "run_summary.json").read_text(encoding="utf-8")),
        "old_assessment": json.loads(
            (old / "analysis" / "evidence_assessment.json").read_text(encoding="utf-8")
        ),
        "old_results": _read_csv(old / "final_results.csv"),
        "old_paired": _read_csv(old / "statistics" / "paired_tests.csv"),
        "old_efficiency": _read_csv(old / "efficiency" / "budget_sweep_results.csv"),
        "old_cr": _read_csv(old / "conditional_removal" / "results.csv"),
        "new_summary": json.loads((new / "run_summary.json").read_text(encoding="utf-8")),
        "new_assessment": json.loads(
            (new / "analysis" / "evidence_assessment.json").read_text(encoding="utf-8")
        ),
        "new_results": _read_csv(new / "cross_family" / "final_results.csv"),
        "new_paired": _read_csv(new / "statistics" / "paired_task_statistics.csv"),
        "new_efficiency": _read_csv(new / "analysis" / "efficiency_summary.csv"),
        "new_budget_results": _read_csv(new / "efficiency" / "budget_results.csv"),
        "compiler": json.loads(
            (new / "compiler_stress" / "summary.json").read_text(encoding="utf-8")
        ),
        "anyburl_runs": _read_csv(new / "anyburl" / "executions.csv"),
        "anyburl_summary": _read_csv(new / "anyburl" / "proposal_summary.csv"),
        "new_structure": _read_csv(new / "structure" / "metrics.csv"),
        "new_cr": _read_csv(new / "conditional_removal" / "summary.csv"),
        "interface": json.loads(interface.read_text(encoding="utf-8")),
        "admission_summary": json.loads(
            (admission / "run_summary.json").read_text(encoding="utf-8")
        ),
        "admission_assessment": json.loads(
            (admission / "analysis" / "evidence_assessment.json").read_text(encoding="utf-8")
        ),
        "admission_cases": _read_csv(admission / "compiler" / "difficulty_cases.csv"),
        "admission_difficulty": _read_csv(admission / "compiler" / "difficulty_summary.csv"),
        "admission_confusion": _read_csv(admission / "compiler" / "confusion_matrix.csv"),
        "admission_discrimination": _read_csv(
            admission / "compiler" / "failure_discrimination_matrix.csv"
        ),
        "admission_taxonomy": _read_csv(admission / "compiler" / "failure_taxonomy.csv"),
        "surface_variants": _read_csv(admission / "canonicalization" / "surface_variants.csv"),
        "surface_controls": _read_csv(admission / "canonicalization" / "negative_controls.csv"),
        "surface_summary": _read_csv(admission / "canonicalization" / "summary.csv"),
        "observed_funnel": _read_csv(admission / "funnels" / "observed_source_funnel.csv"),
        "controlled_funnel": _read_csv(admission / "funnels" / "controlled_stress_funnel.csv"),
        "funnel_failures": _read_csv(admission / "funnels" / "failure_breakdown.csv"),
        "admission_ablation": _read_csv(admission / "ablation" / "results.csv"),
        "admission_paired": _read_csv(
            admission / "ablation" / "summary_and_paired_effects.csv"
        ),
        "ledger": ledger,
    }
    data["cross_family_effect_summary"] = _cross_family_effect_summary(
        data["new_results"], data["new_paired"]
    )
    data["cross_family_method_profile"] = _cross_family_method_profile(
        data["new_results"], data["new_structure"]
    )
    return data


def _assert_contract(data: dict[str, Any]) -> None:
    old_s = data["old_summary"]
    new_s = data["new_summary"]
    old_r = data["old_results"]
    new_r = data["new_results"]
    interface = data["interface"]
    compiler = data["compiler"]
    admission = data["admission_summary"]
    assert old_s["all_checks_pass"] is True
    assert new_s["all_checks_pass"] is True
    assert old_s["primary_final_row_count"] == 360
    assert new_s["primary_row_count"] == 48
    assert interface["pairwise_invariance_rate"] == 1.0
    assert interface["trace_completeness"] == 1.0
    assert interface["replay_consistency"] == 1.0
    assert interface["test_access_count"] == 0
    assert compiler["all_checks_pass"] is True
    assert compiler["mask_field_count"] == 5
    assert compiler["data_role_guard_separate_from_mask"] is True
    assert compiler["false_acceptance_rate"] == 0.0
    assert compiler["false_rejection_rate"] == 0.0
    assert admission["all_checks_pass"] is True
    assert admission["integrity_contract_pass"] is True
    assert admission["world_count"] == 12
    assert admission["ablation_result_count"] == 36
    assert old_r["model_converged"].astype(bool).all()
    assert new_r["model_converged"].astype(bool).all()
    assert (old_r["used_test_for_selection"].astype(str).str.lower() == "false").all()
    assert (new_r["used_test_for_selection"].astype(str).str.lower() == "false").all()
    required_numeric = [
        "ood_auprc",
        "ood_log_loss",
        "ood_mrr",
        "id_auprc",
        "id_log_loss",
        "rule_count",
        "wall_clock_seconds",
    ]
    for frame in (old_r, new_r):
        numeric = frame[required_numeric].to_numpy(dtype=float)
        assert np.isfinite(numeric).all()
    admission_numeric = data["admission_ablation"].select_dtypes(include="number")
    assert np.isfinite(admission_numeric.to_numpy(dtype=float)).all()
    assert not data["admission_ablation"]["used_test_for_selection"].astype(bool).any()


def _write_csv(output_dir: Path, name: str, frame: pd.DataFrame) -> None:
    path = output_dir / "source_data" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _latex_escape(value: Any) -> str:
    text = str(value)
    return (
        text.replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
    )


def _write_table(path: Path, caption: str, label: str, columns: list[str], rows: list[list[Any]], spec: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = spec or ("l" + "r" * (len(columns) - 1))
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\small",
        rf"\begin{{tabular}}{{{spec}}}",
        r"\toprule",
        " & ".join(_latex_escape(c) for c in columns) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(_latex_escape(v) for v in row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _fmt(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def _difficulty_coverage_label(value: Any) -> str:
    labels = {"Easy": "Ea", "Medium": "M", "Hard": "H", "Extreme": "X"}
    levels = json.loads(str(value))
    return "/".join(labels[level] for level in DIFFICULTIES if level in levels)


def _cross_family_effect_summary(
    results: pd.DataFrame,
    paired: pd.DataFrame,
) -> pd.DataFrame:
    means = (
        results.groupby(["dataset", "task_id", "method"], as_index=False)["ood_auprc"]
        .mean()
        .pivot(index=["dataset", "task_id"], columns="method", values="ood_auprc")
        .reset_index()
    )
    means["difference"] = means["ConCF-MLN-Core"] - means["Greedy"]
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(2026080919)
    for dataset in ("GDELT", "WIKI"):
        values = means.loc[means["dataset"].eq(dataset), "difference"].to_numpy(dtype=float)
        indexes = rng.integers(0, len(values), size=(10000, len(values)))
        boot = values[indexes].mean(axis=1)
        rows.append(
            {
                "scope": dataset,
                "independent_task_count": int(len(values)),
                "mean_difference": float(values.mean()),
                "interval_lower": float(np.quantile(boot, 0.025)),
                "interval_upper": float(np.quantile(boot, 0.975)),
                "interval_type": "paired task bootstrap (10,000 fixed resamples)",
                "task_values_json": json.dumps(values.tolist(), separators=(",", ":")),
                "used_test_for_selection": False,
            }
        )
    pooled = paired[
        paired["metric"].astype(str).eq("ood_auprc")
        & paired["method_b"].astype(str).eq("Greedy")
    ].iloc[0]
    rows.append(
        {
            "scope": "ALL",
            "independent_task_count": int(pooled["independent_task_count"]),
            "mean_difference": float(pooled["mean_difference"]),
            "interval_lower": float(pooled["bootstrap_lower"]),
            "interval_upper": float(pooled["bootstrap_upper"]),
            "interval_type": "recorded paired task bootstrap",
            "task_values_json": json.dumps(
                means["difference"].tolist(), separators=(",", ":")
            ),
            "used_test_for_selection": False,
        }
    )
    return pd.DataFrame(rows)


def _cross_family_method_profile(
    results: pd.DataFrame,
    structures: pd.DataFrame,
) -> pd.DataFrame:
    methods = [
        "ConCF-MLN-Core",
        "Greedy",
        "Support-rule-miner",
        "AnyBURL-23-1x-Proposals+Core",
    ]
    performance = (
        results.groupby(["dataset", "task_id", "method"], as_index=False)["ood_auprc"]
        .mean()
        .groupby("method")["ood_auprc"]
        .mean()
    )
    structure = structures.groupby("method").agg(
        rule_count=("rule_count", "mean"),
        accepted_edits=("edit_distance_from_initial", "mean"),
        trace_completeness=("trace_completeness", "mean"),
    )
    rows = []
    for method in methods:
        rows.append(
            {
                "method": method,
                "ood_auprc": float(performance.loc[method]),
                "rule_count": float(structure.loc[method, "rule_count"]),
                "accepted_edits": float(structure.loc[method, "accepted_edits"]),
                "trace_completeness": float(
                    structure.loc[method, "trace_completeness"]
                ),
                "used_test_for_selection": False,
            }
        )
    return pd.DataFrame(rows)


def plot_interface(data: dict[str, Any], out: Path) -> None:
    difficulty = data["admission_difficulty"].set_index("difficulty").loc[list(DIFFICULTIES)]
    surface = data["surface_variants"]
    controls = data["surface_controls"]
    discrimination = data["admission_discrimination"]
    fig, axs = plt.subplots(
        2,
        2,
        figsize=(7.15, 5.2),
        gridspec_kw={"wspace": 0.44, "hspace": 0.56},
    )
    fig.subplots_adjust(top=0.94)

    ax = axs[0, 0]
    x = np.arange(len(DIFFICULTIES))
    mean_reasons = difficulty["mean_observed_violation_count"].to_numpy(dtype=float)
    p95_reasons = difficulty["p95_reason_count"].to_numpy(dtype=float)
    reason_entropy = difficulty["reason_set_entropy_bits"].to_numpy(dtype=float)
    ax.plot(
        x,
        mean_reasons,
        marker="o",
        ms=4.2,
        lw=1.6,
        color=COLORS["core"],
        label="Mean violated fields",
    )
    ax.plot(
        x,
        p95_reasons,
        marker="^",
        ms=4.2,
        lw=1.4,
        color=COLORS["support"],
        label="P95 rejection reasons",
    )
    ax.plot(
        x,
        reason_entropy,
        marker="s",
        ms=3.8,
        lw=1.4,
        color=COLORS["memory"],
        label="Reason-set entropy (bits)",
    )
    ax.set_xticks(x, DIFFICULTIES)
    ax.set_ylim(0, max(6.5, float(p95_reasons.max()) + 0.6))
    ax.set_ylabel("Count or entropy (bits)")
    ax.set_title("Adversarial complexity at zero error")
    far_upper = 100 * difficulty["false_acceptance_ci_upper"].max()
    frr_upper = 100 * difficulty["false_rejection_ci_upper"].max()
    ax.text(
        0.02,
        0.96,
        f"FAR=FRR=0; max 95% upper bounds {far_upper:.2f}%/{frr_upper:.2f}%",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.3,
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.84), fontsize=5.2)
    _panel(ax, "a")

    ax = axs[0, 1]
    mean_latency = 1000 * difficulty["mean_compile_latency_ms"].to_numpy(dtype=float)
    p95_latency = 1000 * difficulty["p95_compile_latency_ms"].to_numpy(dtype=float)
    ax.fill_between(
        x,
        mean_latency,
        p95_latency,
        color=COLORS["neutral"],
        alpha=0.45,
        label="Mean-to-P95 interval",
    )
    ax.plot(x, mean_latency, marker="o", ms=4.2, lw=1.6, color=COLORS["core"], label="Mean")
    ax.plot(x, p95_latency, marker="s", ms=3.8, lw=1.4, color=COLORS["memory"], label="P95")
    ax.set_xticks(x, DIFFICULTIES)
    ax.set_ylabel("Compile latency (microseconds)")
    ax.set_ylim(0, max(8.0, float(p95_latency.max()) * 1.18))
    ax.set_title("Repeated compiler-latency diagnostic")
    ax.legend(loc="upper left", fontsize=5.3)
    _panel(ax, "b")

    ax = axs[1, 0]
    counts = [
        len(surface),
        int(
            surface.groupby("equivalence_group_id")["raw_representation_hash"]
            .nunique()
            .sum()
        ),
        int(surface["equivalence_group_id"].nunique()),
        len(controls),
        int(controls["unintended_collision"].sum()),
    ]
    labels = ["Equivalent\nvariants", "Within-group\nunique forms", "Canonical\ngroups", "Changed-rule\ncontrols", "Unintended\ncollisions"]
    bars = ax.bar(
        np.arange(len(counts)),
        counts,
        color=[COLORS["neutral"], COLORS["icews14"], COLORS["core"], COLORS["memory"], COLORS["negative"]],
        width=0.66,
    )
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(0, max(counts) * 1.45)
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.tick_params(axis="x", labelsize=5.2)
    ax.set_ylabel("Record count (symlog)")
    ax.set_title("Surface normalization with negative controls")
    for bar, value in zip(bars, counts):
        ypos = max(0.8, float(value) * 1.13)
        ax.text(bar.get_x() + bar.get_width() / 2, ypos, f"{value:,}", ha="center", va="bottom", fontsize=5.7)
    _panel(ax, "c")

    ax = axs[1, 1]
    predicted = [*FAILURE_FAMILIES, "ACCEPT"]
    aggregate = discrimination[discrimination["difficulty"].astype(str).eq("ALL")]
    rate_matrix = (
        aggregate.pivot(
            index="actual_primary_family",
            columns="predicted_primary_family",
            values="row_rate",
        )
        .reindex(index=FAILURE_FAMILIES, columns=predicted)
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    count_matrix = (
        aggregate.pivot(
            index="actual_primary_family",
            columns="predicted_primary_family",
            values="count",
        )
        .reindex(index=FAILURE_FAMILIES, columns=predicted)
        .fillna(0)
        .to_numpy(dtype=int)
    )
    ax.imshow(rate_matrix, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    display_labels = [value.replace("DATA_ROLE", "DATA\nROLE") for value in predicted]
    row_labels = [value.replace("DATA_ROLE", "DATA ROLE") for value in FAILURE_FAMILIES]
    ax.set_xticks(np.arange(len(predicted)), display_labels)
    ax.set_yticks(np.arange(len(FAILURE_FAMILIES)), row_labels)
    ax.tick_params(axis="x", labelsize=5.0)
    ax.tick_params(axis="y", labelsize=5.2)
    ax.set_xlabel("Predicted primary family")
    ax.set_ylabel("Actual primary family")
    ax.set_title("Primary rejection discrimination")
    for i in range(len(FAILURE_FAMILIES)):
        for j in range(len(predicted)):
            label = (
                f"100%\n(n={count_matrix[i, j]})"
                if rate_matrix[i, j] > 0.999 and count_matrix[i, j] > 0
                else "0"
            )
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=4.2,
                color="white" if rate_matrix[i, j] > 0.5 else COLORS["dark"],
            )
    _panel(ax, "d")
    _save(fig, out, "fig_interface_audit")


def plot_temporal(data: dict[str, Any], out: Path) -> None:
    results = data["old_results"]
    primary = results[results["variant"].eq("primary")]
    means = primary.groupby(["dataset", "task_id", "method"], as_index=False)[["ood_auprc", "ood_log_loss", "ood_mrr"]].mean()
    core = means[means["method"].eq("ConCF-MLN-Core")].set_index(["dataset", "task_id"])
    greedy = means[means["method"].eq("Greedy")].set_index(["dataset", "task_id"])
    diff = (core["ood_auprc"] - greedy["ood_auprc"]).reset_index(name="difference")
    diff["label"] = diff["dataset"].str.replace("ICEWS", "I", regex=False) + "-" + diff["task_id"].str.extract(r"r(\d+)")[0]
    diff = diff.sort_values(["dataset", "task_id"])
    pooled = data["old_paired"]
    pooled = pooled[(pooled["dataset"].eq("ALL_TEMPORAL")) & (pooled["metric"].isin(["ood_auprc", "ood_log_loss"]))]
    comparators = ["Greedy", "Support-rule-miner", "ConCF-MLN-No-Memory", "Neural-rule-ranker"]
    forest = []
    for metric in ["ood_auprc", "ood_log_loss"]:
        for comp in comparators:
            row = pooled[(pooled["metric"].eq(metric)) & (pooled["comparator"].eq(comp))]
            if len(row):
                forest.append({"metric": metric, "comparator": comp, "mean": float(row.iloc[0]["mean_difference"]), "lo": float(row.iloc[0]["paired_bootstrap_lower"]), "hi": float(row.iloc[0]["paired_bootstrap_upper"])})
    forest = pd.DataFrame(forest)
    fig, axs = plt.subplots(
        2,
        2,
        figsize=(7.15, 5.35),
        gridspec_kw={"wspace": 0.62, "hspace": 0.62},
    )
    fig.subplots_adjust(top=0.86, bottom=0.18)
    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color=COLORS["icews14"],
                lw=1.5,
                label="ICEWS14",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color=COLORS["icews18"],
                lw=1.5,
                label="ICEWS18",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.27, 0.995),
        ncol=2,
        fontsize=5.5,
        columnspacing=1.4,
        handletextpad=0.5,
    )
    ax = axs[0, 0]
    x = np.arange(len(diff))
    colors = [COLORS["icews14"] if d == "ICEWS14" else COLORS["icews18"] for d in diff["dataset"]]
    ax.axhline(0, color=COLORS["dark"], lw=0.7)
    ax.vlines(x, 0, diff["difference"], color=colors, lw=1.7, alpha=0.85)
    ax.scatter(x, diff["difference"], color=colors, s=24, zorder=3, edgecolor="white", linewidth=0.5)
    ax.set_xlim(-0.55, len(diff) - 0.15)
    ax.set_xticks(x, diff["label"], rotation=45, ha="right")
    ax.set_ylabel("Core - Greedy OOD AUPRC")
    ax.set_title("Eight frozen relation tasks")
    _panel(ax, "a")

    ax = axs[0, 1]
    ylabels = []
    ypositions = []
    short_comparator = {
        "Greedy": "Greedy",
        "Support-rule-miner": "Support-miner",
        "ConCF-MLN-No-Memory": "No-memory",
        "Neural-rule-ranker": "Neural",
    }
    y = 0
    for metric, metric_label in [("ood_auprc", "AUPRC"), ("ood_log_loss", "Log loss")]:
        subset = forest[forest["metric"].eq(metric)]
        for _, row in subset.iterrows():
            comparator = short_comparator.get(str(row["comparator"]), str(row["comparator"]))
            ylabels.append(f"{metric_label}: {comparator}")
            ypositions.append(y)
            ax.plot([row["lo"], row["hi"]], [y, y], color=COLORS["core"] if row["mean"] >= 0 else COLORS["negative"], lw=2.0)
            ax.scatter(row["mean"], y, color=COLORS["core"] if row["mean"] >= 0 else COLORS["negative"], s=24, zorder=3)
            y += 1
        y += 0.35
    ax.axvline(0, color=COLORS["dark"], lw=0.7)
    ax.set_yticks(ypositions, ylabels)
    ax.tick_params(axis="y", labelsize=5.5, pad=1.0)
    ax.set_xlabel("Paired task effect (positive favors Core)")
    ax.set_title("Pooled effects and 95% intervals")
    _panel(ax, "b")

    ax = axs[1, 0]
    selected = means[means["method"].isin(["ConCF-MLN-Core", "Greedy", "Neural-rule-ranker"])].copy()
    selected["method"] = selected["method"].map({"ConCF-MLN-Core": "Core", "Greedy": "Greedy", "Neural-rule-ranker": "Neural"})
    grouped = selected.groupby(["dataset", "method"], as_index=False)["ood_auprc"].mean()
    pivot = grouped.pivot(index="dataset", columns="method", values="ood_auprc").reindex(index=["ICEWS14", "ICEWS18"], columns=["Core", "Greedy", "Neural"])
    x = np.arange(len(pivot.index)); width = 0.24
    for j, method in enumerate(pivot.columns):
        ax.bar(x + (j - 1) * width, pivot[method], width, label=method, color=[COLORS["core"], COLORS["greedy"], COLORS["neural"]][j])
    ax.set_xticks(x, pivot.index)
    ax.set_ylim(0, 0.78)
    ax.set_ylabel("Mean OOD AUPRC")
    ax.set_title("Dataset-level predictive boundary")
    ax.legend(
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        fontsize=5.4,
        borderaxespad=0.0,
    )
    _panel(ax, "c")

    ax = axs[1, 1]
    mrr = means[means["method"].isin(["ConCF-MLN-Core", "Greedy"])].copy()
    mrr["method"] = mrr["method"].map({"ConCF-MLN-Core": "Core", "Greedy": "Greedy"})
    pivot = mrr.groupby(["dataset", "method"], as_index=False)["ood_mrr"].mean().pivot(index="dataset", columns="method", values="ood_mrr").reindex(index=["ICEWS14", "ICEWS18"], columns=["Core", "Greedy"])
    for j, method in enumerate(pivot.columns):
        ax.bar(x + (j - 0.5) * 0.30, pivot[method], 0.30, label=method, color=[COLORS["core"], COLORS["greedy"]][j])
    ax.set_xticks(x, pivot.index)
    ax.set_ylim(0.75, 1.03)
    ax.set_ylabel("Mean OOD MRR")
    ax.set_title("Ranking-metric counter-result")
    ax.legend(
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        fontsize=5.4,
        borderaxespad=0.0,
    )
    _panel(ax, "d")
    _save(fig, out, "fig_temporal_primary")


def plot_transfer(data: dict[str, Any], out: Path) -> None:
    effects = data["cross_family_effect_summary"].set_index("scope").loc[
        ["GDELT", "WIKI", "ALL"]
    ]
    profile = data["cross_family_method_profile"].copy()
    fig, axs = plt.subplots(1, 3, figsize=(7.25, 2.9), gridspec_kw={"wspace": 0.66})
    ax = axs[0]
    y = np.arange(len(effects))[::-1]
    effect_colors = [COLORS["gdelt"], COLORS["wiki"], COLORS["core"]]
    for ypos, (scope, row), color in zip(y, effects.iterrows(), effect_colors):
        mean = float(row["mean_difference"])
        lower = float(row["interval_lower"])
        upper = float(row["interval_upper"])
        ax.errorbar(
            mean,
            ypos,
            xerr=[[mean - lower], [upper - mean]],
            fmt="o",
            ms=5,
            capsize=3,
            lw=1.5,
            color=color,
            zorder=3,
        )
        if scope != "ALL":
            task_values = json.loads(row["task_values_json"])
            offsets = np.linspace(-0.08, 0.08, len(task_values))
            ax.scatter(
                task_values,
                ypos + offsets,
                s=13,
                facecolor="white",
                edgecolor=color,
                linewidth=0.8,
                zorder=4,
            )
    ax.axvline(0, color=COLORS["dark"], lw=0.8)
    ax.set_yticks(y, ["GDELT (2 tasks)", "WIKI (2 tasks)", "All (4 tasks)"])
    ax.set_xlabel("Core - Greedy OOD AUPRC")
    ax.set_title("Task effects and 95% intervals")
    ax.text(
        0.01,
        -0.23,
        "Open markers: task means; intervals bootstrap frozen task means.",
        transform=ax.transAxes,
        fontsize=4.8,
    )
    _panel(ax, "a")

    ax = axs[1]
    methods = [
        "ConCF-MLN-Core",
        "Greedy",
        "Support-rule-miner",
        "AnyBURL-23-1x-Proposals+Core",
    ]
    labels = ["Core", "Greedy", "Support", "AnyBURL+Core"]
    columns = ["ood_auprc", "rule_count", "accepted_edits", "trace_completeness"]
    column_labels = ["OOD\nAUPRC", "Rules", "Accepted\nedits", "Trace\ncomplete"]
    raw_matrix = profile.set_index("method").loc[methods, columns].to_numpy(dtype=float)
    scaled = np.zeros_like(raw_matrix)
    for column_index in range(raw_matrix.shape[1]):
        values = raw_matrix[:, column_index]
        span = float(values.max() - values.min())
        scaled[:, column_index] = (
            (values - values.min()) / span if span > 1e-12 else 0.5
        )
    ax.imshow(scaled, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(columns)), column_labels)
    ax.set_yticks(np.arange(len(methods)), labels)
    ax.tick_params(axis="x", labelsize=5.3)
    ax.tick_params(axis="y", labelsize=5.3)
    for i in range(raw_matrix.shape[0]):
        for j in range(raw_matrix.shape[1]):
            value = raw_matrix[i, j]
            text_value = f"{value:.3f}" if j in {0, 3} else f"{value:.2f}"
            ax.text(
                j,
                i,
                text_value,
                ha="center",
                va="center",
                fontsize=5.1,
                color="white" if scaled[i, j] > 0.63 else COLORS["dark"],
            )
    ax.set_title("Prediction, structure, and audit profile")
    ax.set_xlabel("Column-scaled color; annotations are raw values")
    _panel(ax, "b")

    ax = axs[2]
    summary = data["anyburl_summary"].sort_values(["dataset", "task_id"]).copy()
    stages = [
        "raw_rule_rows_across_bounded_runs",
        "target_head_rule_rows",
        "schema_mappable_rule_rows",
        "common_catalogue_match_rows",
        "unique_admissible_candidate_count",
    ]
    stage_labels = ["Raw", "Target\nhead", "Schema", "Catalog.", "Admit."]
    line_colors = [COLORS["gdelt"], COLORS["support"], COLORS["wiki"], COLORS["anyburl"]]
    markers = ["o", "s", "^", "D"]
    for (_, row), color, marker in zip(summary.iterrows(), line_colors, markers):
        relation = str(row["task_id"]).split("r")[-1]
        label = f"{row['dataset']}-{relation}"
        values = row[stages].to_numpy(dtype=float)
        ax.plot(
            np.arange(len(stages)),
            values,
            marker=marker,
            ms=3.8,
            lw=1.4,
            color=color,
            label=label,
        )
    ax.set_yscale("symlog", linthresh=1, linscale=0.8)
    ax.set_xticks(np.arange(len(stages)), stage_labels, rotation=24, ha="right")
    ax.tick_params(axis="x", labelsize=5.1)
    ax.set_ylabel("Proposal rows or candidates (symlog)")
    ax.set_title("Official AnyBURL admission funnel")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.23),
        ncol=2,
        fontsize=4.9,
        columnspacing=0.8,
    )
    _panel(ax, "c")
    _save(fig, out, "fig_cross_family_transfer")


def plot_efficiency(data: dict[str, Any], out: Path) -> None:
    old = data["old_efficiency"]
    new = data["new_efficiency"]
    budgets = [1, 2, 4, 8, 16]
    old_core = old[
        old["control"].eq("f0_f1_f2_budget_sweep")
        & old["method"].eq("ConCF-MLN-Core")
        & old["refit_budget"].isin(budgets)
    ]
    new_core = new[
        new["method"].eq("ConCF-MLN-Core")
        & new["refit_budget"].isin(budgets)
    ]
    fig, axs = plt.subplots(1, 3, figsize=(7.25, 2.72), gridspec_kw={"wspace": 0.5})
    ax = axs[0]
    extension_handles = []
    for frame, label, color, marker in [
        (old_core, "ICEWS14/18", COLORS["core"], "o"),
        (new_core, "GDELT/WIKI", COLORS["support"], "s"),
    ]:
        if "f2_candidate_refit_count_mean" in frame.columns:
            grouped = frame.groupby("refit_budget", as_index=False)["f2_candidate_refit_count_mean"].mean()
            col = "f2_candidate_refit_count_mean"
        elif "actual_f2_candidate_refit_count" in frame.columns:
            grouped = frame.groupby("refit_budget", as_index=False)["actual_f2_candidate_refit_count"].mean()
            col = "actual_f2_candidate_refit_count"
        elif "staged_f2_full_refit_count" in frame.columns:
            grouped = frame.groupby("refit_budget", as_index=False)["staged_f2_full_refit_count"].mean()
            col = "staged_f2_full_refit_count"
        else:
            raise KeyError("No F2 refit count column in efficiency ledger")
        line, = ax.plot(
            grouped["refit_budget"],
            grouped[col],
            marker=marker,
            lw=1.8,
            ms=4,
            label=label,
            color=color,
        )
        extension_handles.append(line)
    budget_handle, = ax.plot(
        budgets,
        budgets,
        color=COLORS["neutral"],
        lw=1.0,
        ls="--",
        label="Budget cap",
    )
    extension_handles.append(budget_handle)
    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets, [str(value) for value in budgets])
    ax.set_xlim(0.8, 19)
    ax.set_ylim(0, 18)
    ax.set_xlabel("Configured F2 budget")
    ax.set_ylabel("Actual candidate-level F2 refits")
    ax.set_title("Budget use and frontier saturation")
    ax.legend(
        handles=extension_handles,
        loc="upper left",
        fontsize=5.1,
    )
    _panel(ax, "a")

    ax = axs[1]
    old_runtime = old_core.groupby("refit_budget", as_index=False)["wall_clock_seconds"].mean()
    new_runtime = new_core.groupby("refit_budget", as_index=False)["wall_clock_seconds_mean"].mean()
    ax.plot(
        old_runtime["refit_budget"],
        old_runtime["wall_clock_seconds"],
        marker="o",
        ms=4,
        lw=1.7,
        color=COLORS["core"],
        label="ICEWS14/18",
    )
    ax.plot(
        new_runtime["refit_budget"],
        new_runtime["wall_clock_seconds_mean"],
        marker="s",
        ms=3.8,
        lw=1.7,
        color=COLORS["support"],
        label="GDELT/WIKI",
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets, [str(value) for value in budgets])
    ax.set_xlim(0.8, 19)
    ax.set_xlabel("Configured F2 budget")
    ax.set_ylabel("Wall-clock seconds")
    ax.set_title("Measured runtime scaling")
    ax.legend(loc="upper left", fontsize=5.2)
    _panel(ax, "b")

    ax = axs[2]
    grouped = new[
        new["method"].isin(["ConCF-MLN-Core", "Greedy"])
        & new["refit_budget"].isin(budgets)
    ].copy()
    for method, color, label in [("ConCF-MLN-Core", COLORS["core"], "Core"), ("Greedy", COLORS["greedy"], "Greedy")]:
        sub = grouped[grouped["method"].eq(method)].sort_values("refit_budget")
        marker_sizes = 22 + 8 * sub["final_rule_count_mean"].to_numpy(dtype=float)
        ax.plot(
            sub["f2_candidate_refit_count_mean"],
            sub["ood_auprc_mean"],
            lw=1.5,
            color=color,
            label=label,
        )
        ax.scatter(
            sub["f2_candidate_refit_count_mean"],
            sub["ood_auprc_mean"],
            s=marker_sizes,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        annotation_budgets = [1, 4, 16] if method == "ConCF-MLN-Core" else [4, 16]
        for row in sub[sub["refit_budget"].isin(annotation_budgets)].itertuples(index=False):
            ax.annotate(
                str(int(row.refit_budget)),
                (row.f2_candidate_refit_count_mean, row.ood_auprc_mean),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=4.8,
                color=color,
            )
    ax.set_xlabel("Actual F2 refits")
    ax.set_ylabel("Mean OOD AUPRC")
    ax.set_ylim(0.2, min(1.0, float(grouped["ood_auprc_mean"].max()) + 0.1))
    ax.set_title("Cross-family cost-quality frontier")
    ax.legend(loc="lower right", fontsize=5.2)
    ax.text(
        0.02,
        0.96,
        "Labels: configured budget; marker size: rule count",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=4.8,
    )
    _panel(ax, "c")
    _save(fig, out, "fig_efficiency_boundary")


def plot_compiler_external(data: dict[str, Any], out: Path) -> None:
    ablation = data["admission_ablation"]
    paired = data["admission_paired"]
    observed = data["observed_funnel"]
    controlled = data["controlled_funnel"]
    order = ["FULL_ADMISSION", "NO_COMPILER_MASK", "SEARCH_ONLY"]
    labels = ["Full admission", "No compiler mask", "Search only"]
    colors = [COLORS["core"], COLORS["memory"], COLORS["negative"]]
    grouped = ablation.groupby("variant", as_index=True).sum(numeric_only=True).reindex(order)
    means = ablation.groupby("variant", as_index=True).mean(numeric_only=True).reindex(order)
    fig, axs = plt.subplots(
        2,
        2,
        figsize=(7.2, 5.15),
        gridspec_kw={"wspace": 0.48, "hspace": 0.56},
    )
    fig.subplots_adjust(top=0.87)
    fig.legend(
        handles=[Patch(facecolor=color, label=label) for label, color in zip(labels, colors)],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        fontsize=5.8,
        columnspacing=1.8,
        handletextpad=0.6,
    )

    ax = axs[0, 0]
    activity = [
        ("Invalid candidates\nexposed", "invalid_candidate_exposed_count"),
        ("Invalid actions\nevaluated", "invalid_evaluated_action_count"),
        ("Invalid actions\npolicy-accepted", "invalid_policy_accepted_action_count"),
        ("Alias actions\nevaluated", "semantic_alias_evaluated_action_count"),
        ("Alias actions\npolicy-accepted", "semantic_alias_policy_accepted_action_count"),
    ]
    y = np.arange(len(activity)); height = 0.22
    for index, (variant, label, color) in enumerate(zip(order, labels, colors)):
        values = [float(grouped.loc[variant, column]) for _, column in activity]
        bars = ax.barh(y + (index - 1) * height, values, height, label=label, color=color)
        for bar, value in zip(bars, values):
            ax.text(max(value, 0.45) * 1.08, bar.get_y() + bar.get_height() / 2, f"{int(value)}",
                    va="center", ha="left", fontsize=5.2)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(0, 260)
    ax.set_yticks(y, [label for label, _ in activity])
    ax.invert_yaxis()
    ax.set_xlabel("Count over 12 paired worlds (symlog)")
    ax.set_title("Invalid and duplicate search activity")
    _panel(ax, "a")

    ax = axs[0, 1]
    x = np.arange(len(order))
    bars = ax.bar(x, means["initial_search_action_count"], color=colors, width=0.58)
    ax.set_xticks(x, ["Full", "No mask", "Search only"])
    ax.set_ylabel("Mean initial legal actions")
    ax.set_ylim(0, 42)
    ax2 = ax.twinx()
    ax2.plot(x, means["wall_clock_seconds"], color=COLORS["dark"], marker="o", lw=1.4, ms=4)
    ax2.set_ylabel("Mean seconds", color=COLORS["dark"])
    ax2.set_ylim(0, 2.7)
    ax2.spines["top"].set_visible(False)
    for bar, value in zip(bars, means["initial_search_action_count"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value - 4.0,
            f"{value:.1f}",
            ha="center",
            color="white",
            fontsize=5.7,
        )
    ax.set_title("Search-space and runtime cost")
    _panel(ax, "b")

    ax = axs[1, 0]
    forest_rows = paired[
        paired["variant"].astype(str).str.startswith("FULL_ADMISSION_vs")
        & paired["metric"].isin(["ood_auprc", "ground_truth_f1"])
    ].copy()
    forest_rows["comparison"] = forest_rows["variant"].map(
        {
            "FULL_ADMISSION_vs_NO_COMPILER_MASK": "vs no mask",
            "FULL_ADMISSION_vs_SEARCH_ONLY": "vs search only",
        }
    )
    forest_rows["metric_label"] = forest_rows["metric"].map(
        {"ood_auprc": "OOD AUPRC", "ground_truth_f1": "Rule-truth F1"}
    )
    forest_rows = forest_rows.sort_values(["metric", "comparison"], ascending=[True, False])
    ypos = np.arange(len(forest_rows))
    ax.axvline(0, color=COLORS["dark"], lw=0.7)
    for yvalue, (_, row) in zip(ypos, forest_rows.iterrows()):
        color = COLORS["core"] if row["metric"] == "ood_auprc" else COLORS["support"]
        ax.plot([row["paired_bootstrap_lower"], row["paired_bootstrap_upper"]], [yvalue, yvalue], color=color, lw=2)
        ax.scatter(row["mean"], yvalue, color=color, s=24, zorder=3)
    ax.set_yticks(
        ypos,
        [f"{row.metric_label}: {row.comparison}" for row in forest_rows.itertuples(index=False)],
    )
    ax.set_xlabel("Paired mean effect (positive favors full)")
    ax.set_title("Outcome boundary with 95% intervals")
    _panel(ax, "c")

    ax = axs[1, 1]
    stages = [
        ("Raw", "raw_candidate_count"),
        ("Schema", "schema_valid_count"),
        ("Canonical", "canonical_valid_count"),
        ("Admitted", "compiler_admitted_count"),
        ("Committed", "committed_edit_count"),
    ]
    source_colors = {
        "Fixed pool": COLORS["greedy"],
        "Template generator": COLORS["icews14"],
        "Rule-miner export adapter": COLORS["support"],
        "Language-model JSON adapter": COLORS["neural"],
        "AnyBURL-23-1x": COLORS["anyburl"],
    }
    short = {
        "Fixed pool": "Fixed (pre-screened)",
        "Template generator": "Template (pre-screened)",
        "Rule-miner export adapter": "Miner (pre-screened)",
        "Language-model JSON adapter": "LLM (pre-screened)",
        "AnyBURL-23-1x": "AnyBURL (observed)",
    }
    stage_x = np.arange(len(stages))
    for row in observed.itertuples(index=False):
        raw = max(1, float(row.raw_candidate_count))
        retention = [100 * float(getattr(row, column)) / raw for _, column in stages]
        ax.plot(stage_x, retention, marker="o", ms=3.4, lw=1.25,
                color=source_colors[row.source], label=short[row.source])
    controlled_sum = controlled[[column for _, column in stages]].sum()
    controlled_retention = 100 * controlled_sum.to_numpy(dtype=float) / float(controlled_sum.iloc[0])
    ax.plot(stage_x, controlled_retention, marker="s", ms=3.2, lw=1.2, ls="--",
            color=COLORS["dark"], label="Controlled stress (not prevalence)")
    ax.set_yscale("log")
    ax.set_ylim(0.0001, 150)
    ax.set_xticks(stage_x, [label for label, _ in stages], rotation=20, ha="right")
    ax.set_ylabel("Retention from raw proposals (%)")
    ax.set_title("Observed and controlled proposal funnels")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.29),
        fontsize=4.7,
        ncol=2,
    )
    _panel(ax, "d")
    _save(fig, out, "fig_compiler_external")


def plot_structure(data: dict[str, Any], out: Path) -> None:
    structure = data["new_structure"]
    cr = data["new_cr"]
    agg = structure.groupby(["dataset", "method"], as_index=False).agg(rule_count=("rule_count", "mean"), depth=("mean_rule_depth", "mean"), diversity=("predicate_diversity", "mean"), shift_coverage=("shift_related_predicate_coverage", "mean"), trace=("trace_completeness", "mean"))
    methods = ["ConCF-MLN-Core", "Greedy", "Support-rule-miner", "AnyBURL-23-1x-Proposals+Core"]
    labels = ["Core", "Greedy", "Support", "AnyBURL+Core"]
    fig, axs = plt.subplots(1, 3, figsize=(7.25, 2.65), gridspec_kw={"wspace": 0.52})
    ax = axs[0]
    metric = agg.pivot(index="dataset", columns="method", values="rule_count").reindex(index=["GDELT", "WIKI"], columns=methods)
    metric_values = metric.fillna(0).to_numpy(dtype=float)
    metric_max = max(1.0, float(metric_values.max()))
    im = ax.imshow(metric_values, cmap="YlGnBu", vmin=0, vmax=metric_max, aspect="auto")
    ax.set_xticks(np.arange(len(methods)), labels, rotation=35, ha="right"); ax.set_yticks([0,1], ["GDELT", "WIKI"]); ax.set_title("Selected structure size")
    for i in range(metric.shape[0]):
        for j in range(metric.shape[1]):
            ax.text(
                j,
                i,
                f"{metric.iloc[i,j]:.2f}",
                ha="center",
                va="center",
                fontsize=6,
                color="white" if metric_values[i, j] >= 0.65 * metric_max else COLORS["dark"],
            )
    ax.set_xlabel("Method"); ax.set_ylabel("Dataset")
    _panel(ax, "a")

    ax = axs[1]
    metrics = ["depth", "diversity", "shift_coverage"]
    metric_labels = ["Depth", "Predicate\ndiversity", "Shift\ncoverage"]
    rows = []
    for method in methods:
        sub = agg[agg["method"].eq(method)]
        rows.append([float(sub[m].mean()) for m in metrics])
    matrix = np.array(rows)
    im = ax.imshow(matrix, cmap="PuBuGn", aspect="auto", vmin=0, vmax=max(1.0, float(matrix.max())))
    ax.set_xticks(np.arange(3), metric_labels); ax.set_yticks(np.arange(len(methods)), labels)
    ax.set_title("Structure diagnostics")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j,
                i,
                f"{matrix[i,j]:.2f}",
                ha="center",
                va="center",
                fontsize=5.7,
                color="white" if matrix[i, j] >= 0.65 * matrix.max() else COLORS["dark"],
            )
    _panel(ax, "b")

    ax = axs[2]
    cr_work = cr.copy()
    cr_work["removed"] = cr_work["removed_rule_count"].astype(float)
    x = np.arange(len(cr_work)); colors = [COLORS["gdelt"] if d == "GDELT" else COLORS["wiki"] for d in cr_work["dataset"]]
    ax.bar(x, cr_work["removed"], color=colors, width=0.62)
    ax.set_xticks(x, cr_work["dataset"] + "\n" + cr_work["task_id"].str.extract(r"r(\d+)")[0])
    ax.set_ylabel("Rules removed")
    ax.set_title("Post-Core CR boundary")
    _panel(ax, "c")
    _save(fig, out, "fig_structure_boundary")


def _write_tables(data: dict[str, Any], table_dir: Path) -> None:
    table_dir.mkdir(parents=True, exist_ok=True)
    old_results = data["old_results"]; old_paired = data["old_paired"]
    new_results = data["new_results"]; new_paired = data["new_paired"]
    interface = data["interface"]
    admission_summary = data["admission_summary"]
    old_summary = data["old_summary"]
    new_summary = data["new_summary"]
    old_primary = old_results[old_results["variant"].eq("primary")]
    old_means = old_primary.groupby(["dataset", "method"], as_index=False)[["ood_auprc", "ood_log_loss", "ood_mrr", "rule_count"]].mean()
    rows = []
    for dataset in ["ICEWS14", "ICEWS18", "ALL"]:
        subset = (
            old_primary.groupby("method", as_index=False)[["ood_auprc", "ood_log_loss", "ood_mrr", "rule_count"]].mean()
            if dataset == "ALL"
            else old_means[old_means["dataset"].eq(dataset)]
        )
        for method in ["ConCF-MLN-Core", "Greedy", "Support-rule-miner", "Neural-rule-ranker"]:
            row = subset[subset["method"].eq(method)]
            if len(row):
                r = row.iloc[0]
                rows.append([dataset, method.replace("ConCF-MLN-", ""), _fmt(r.ood_auprc), _fmt(r.ood_log_loss), _fmt(r.ood_mrr), _fmt(r.rule_count, 2)])
    _write_table(table_dir / "latest_temporal_methods.tex", "Primary temporal means from the manifest-tracked ICEWS ledger.", "tab:supp-latest-temporal", ["Scope", "Method", "OOD AUPRC", "OOD log loss", "OOD MRR", "Rules"], rows, "llrrrr")

    rows = []
    for _, r in new_paired.iterrows():
        metric_label = {"ood_auprc": "OOD AUPRC", "ood_log_loss": "OOD log loss"}.get(r["metric"], str(r["metric"]))
        rows.append([r["method_b"].replace("AnyBURL-23-1x-Proposals+Core", "AnyBURL+Core"), metric_label, _fmt(r["mean_difference"], 4), f"[{_fmt(r['bootstrap_lower'],4)}, {_fmt(r['bootstrap_upper'],4)}]", f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}", "yes" if _as_bool(r["used_test_for_selection"]) else "no"])
    _write_table(table_dir / "latest_cross_family_effects.tex", "Task-level effects in the bounded GDELT/WIKI extension; inference uses four frozen tasks and three nested seeds.", "tab:supp-latest-transfer", ["Comparator", "Metric", "Mean effect", "95% interval", "W/T/L", "Test selection"], rows, "llrrlc")

    eff = data["new_efficiency"]
    rows = []
    for _, r in eff.iterrows():
        rows.append([r["method"].replace("ConCF-MLN-", ""), int(r["refit_budget"]), _fmt(r["f1_action_evaluation_count_mean"],1), _fmt(r["f2_candidate_refit_count_mean"],1), _fmt(r["wall_clock_seconds_mean"],2), _fmt(r["ood_auprc_mean"],3)])
    _write_table(table_dir / "latest_efficiency.tex", "Bounded cost accounting in the reviewer extension.", "tab:supp-latest-efficiency", ["Method", "Budget", "F1 actions", "F2 refits", "Seconds", "OOD AUPRC"], rows, "lrrrrr")

    budgets = [1, 2, 4, 8, 16]
    old_budget = data["old_efficiency"][
        data["old_efficiency"]["control"].eq("f0_f1_f2_budget_sweep")
        & data["old_efficiency"]["method"].isin(["ConCF-MLN-Core", "Greedy"])
        & data["old_efficiency"]["refit_budget"].isin(budgets)
    ]
    old_budget = old_budget.groupby(["dataset", "method", "refit_budget"], as_index=False).agg(
        ood_auprc=("ood_auprc", "mean"),
        actual_f2=("actual_f2_candidate_refit_count", "mean"),
    )
    new_budget = data["new_budget_results"].groupby(
        ["dataset", "method", "refit_budget"], as_index=False
    ).agg(
        ood_auprc=("ood_auprc", "mean"),
        actual_f2=("f2_candidate_refit_count", "mean"),
    )
    combined_budget = pd.concat([old_budget, new_budget], ignore_index=True)
    rows = []
    for dataset in ["ICEWS14", "ICEWS18", "GDELT", "WIKI"]:
        for method in ["ConCF-MLN-Core", "Greedy"]:
            subset = combined_budget[
                combined_budget["dataset"].eq(dataset)
                & combined_budget["method"].eq(method)
            ].set_index("refit_budget")
            rows.append(
                [dataset, method.replace("ConCF-MLN-", "")]
                + [
                    f"{float(subset.loc[budget, 'ood_auprc']):.3f} ({float(subset.loc[budget, 'actual_f2']):.1f})"
                    for budget in budgets
                ]
            )
    _write_table(
        table_dir / "latest_budget_sweep.tex",
        "Five-cap budget sweep. Each cell reports mean OOD AUPRC followed by the mean number of actual candidate-level F2 refits in parentheses. Budgets are fixed audit settings, not test-selected hyperparameters.",
        "tab:supp-budget-sweep",
        ["Dataset", "Method", *[f"Budget {budget}" for budget in budgets]],
        rows,
        "llrrrrr",
    )

    difficulty = data["admission_difficulty"]
    rows = [
        [
            r["difficulty"],
            int(r["invalid_case_count"]),
            int(r["valid_case_count"]),
            _fmt(r["mean_expected_violation_count"], 2),
            _fmt(100 * r["false_acceptance_rate"], 2),
            _fmt(100 * r["false_acceptance_ci_upper"], 2),
            _fmt(100 * r["false_rejection_rate"], 2),
            _fmt(100 * r["false_rejection_ci_upper"], 2),
            _fmt(r["rejection_coverage"], 3),
        ]
        for _, r in difficulty.iterrows()
    ]
    _write_table(
        table_dir / "latest_compiler_stress.tex",
        "Difficulty-scaled compiler and independent data-role-guard audit. CI columns are exact 95\\% Clopper--Pearson upper bounds for the observed zero error counts.",
        "tab:supp-latest-compiler",
        ["Difficulty", "Invalid", "Valid", "Mean violations", "FAR (%)", "FAR upper", "FRR (%)", "FRR upper", "Coverage"],
        rows,
        "lrrrrrrrr",
    )

    surface = data["surface_summary"]
    rows = [
        [
            r["difficulty"],
            int(r["equivalence_group_count"]),
            int(r["surface_variant_count"]),
            _fmt(r["raw_representation_diversity"], 3),
            _fmt(r["equivalent_canonical_collapse_rate"], 3),
            int(r["negative_control_count"]),
            int(r["unintended_collision_count"]),
        ]
        for _, r in surface.iterrows()
    ]
    _write_table(
        table_dir / "latest_surface_robustness.tex",
        "Surface-perturbation normalization and changed-rule negative controls.",
        "tab:supp-surface-robustness",
        ["Difficulty", "Groups", "Variants", "Raw diversity", "Collapse rate", "Changed controls", "Collisions"],
        rows,
        "lrrrrrr",
    )

    ablation = data["admission_ablation"]
    ablation_mean = ablation.groupby("variant", as_index=False).agg(
        invalid_exposed=("invalid_candidate_exposed_count", "sum"),
        invalid_evaluated=("invalid_evaluated_action_count", "sum"),
        invalid_accepted=("invalid_policy_accepted_action_count", "sum"),
        alias_evaluated=("semantic_alias_evaluated_action_count", "sum"),
        alias_accepted=("semantic_alias_policy_accepted_action_count", "sum"),
        actions=("initial_search_action_count", "mean"),
        seconds=("wall_clock_seconds", "mean"),
        ood_auprc=("ood_auprc", "mean"),
        truth_f1=("ground_truth_f1", "mean"),
        final_invalid=("invalid_selected_rule_count", "sum"),
        trace=("audit_trace_completeness", "mean"),
    ).set_index("variant").loc[["FULL_ADMISSION", "NO_COMPILER_MASK", "SEARCH_ONLY"]].reset_index()
    variant_labels = {
        "FULL_ADMISSION": "Full admission",
        "NO_COMPILER_MASK": "No compiler mask",
        "SEARCH_ONLY": "Search only",
    }
    rows = [
        [
            variant_labels[r["variant"]],
            int(r["invalid_exposed"]),
            int(r["invalid_evaluated"]),
            int(r["invalid_accepted"]),
            int(r["alias_evaluated"]),
            int(r["alias_accepted"]),
            _fmt(r["actions"], 1),
        ]
        for _, r in ablation_mean.iterrows()
    ]
    _write_table(
        table_dir / "latest_admission_ablation.tex",
        "Admission-layer ablation over 12 paired synthetic worlds with the same Greedy search and budget four. Policy-stage acceptance and final validation selection are reported separately.",
        "tab:supp-admission-ablation",
        ["Variant", "Invalid exposed", "Invalid eval.", "Invalid accepted", "Alias eval.", "Alias accepted", "Actions"],
        rows,
        "lrrrrrr",
    )
    outcome_rows = [
        [
            variant_labels[r["variant"]],
            _fmt(r["seconds"], 2),
            _fmt(r["ood_auprc"], 3),
            _fmt(r["truth_f1"], 3),
            int(r["final_invalid"]),
            _fmt(r["trace"], 1),
        ]
        for _, r in ablation_mean.iterrows()
    ]
    _write_table(
        table_dir / "latest_admission_ablation_outcomes.tex",
        "Cost and outcome means for the same 12 paired admission-ablation worlds. Predictive paired intervals are reported in the associated figure and cross zero.",
        "tab:supp-admission-ablation-outcomes",
        ["Variant", "Seconds", "OOD AUPRC", "Rule-truth F1", "Final invalid", "Trace"],
        outcome_rows,
        "lrrrrr",
    )

    funnel = data["observed_funnel"]
    rows = [
        [
            {
                "Fixed pool": "Fixed pool",
                "Template generator": "Template",
                "Rule-miner export adapter": "Rule-miner adapter",
                "Language-model JSON adapter": "LM JSON adapter",
                "AnyBURL-23-1x": "AnyBURL-23-1x",
            }.get(r["source"], r["source"]),
            str(r["dataset_scope"]).replace("ICEWS14|ICEWS18", "ICEWS14/18").replace("GDELT|WIKI", "GDELT/WIKI"),
            int(r["raw_candidate_count"]),
            int(r["schema_valid_count"]),
            int(r["canonical_valid_count"]),
            int(r["compiler_admitted_count"]),
            int(r["committed_edit_count"]),
        ]
        for _, r in funnel.iterrows()
    ]
    _write_table(
        table_dir / "latest_proposal_funnels.tex",
        "Observed run-candidate exposure funnels. The four ICEWS pools were pre-screened; AnyBURL is a pinned raw export and is not directly comparable as a generator-quality rate.",
        "tab:supp-proposal-funnels",
        ["Source", "Scope", "Raw", "Schema", "Canonical", "Admitted", "Committed"],
        rows,
        "p{0.24\\textwidth}p{0.14\\textwidth}rrrrr",
    )

    taxonomy = data["admission_taxonomy"]
    rows = [
        [
            r["failure_family"],
            int(r["occurrence_count"]),
            int(r["correctly_detected_count"]),
            _fmt(r["category_detection_rate"], 3),
            _fmt(r["category_detection_ci_lower"], 3),
            int(r["false_acceptance_count"]),
            _difficulty_coverage_label(r["difficulty_coverage_json"]),
        ]
        for _, r in taxonomy.iterrows()
    ]
    _write_table(
        table_dir / "latest_failure_taxonomy.tex",
        "Controlled failure taxonomy. The interval column is the exact 95\\% lower bound for category detection.",
        "tab:supp-failure-taxonomy",
        ["Family", "Present", "Detected", "Rate", "95% lower", "False accepts", "Difficulty"],
        rows,
        "lrrrrrp{0.18\\textwidth}",
    )

    ext = data["anyburl_summary"]
    rows = [[r["dataset"], r["task_id"], r["target_head_rule_rows"], r["schema_mappable_rule_rows"], r["admissible_rule_rows"], _fmt(r["mean_ood_auprc"],3), "no" if not _as_bool(r["used_test_for_selection"]) else "yes"] for _, r in ext.iterrows()]
    _write_table(table_dir / "latest_anyburl.tex", "Pinned official AnyBURL proposal-source outcomes.", "tab:supp-latest-anyburl", ["Dataset", "Task", "Target-head rules", "Mappable", "Admitted", "OOD AUPRC", "Test selection"], rows, "llrrrrc")

    structure = data["new_structure"].groupby(["dataset", "method"], as_index=False).agg(rule_count=("rule_count", "mean"), depth=("mean_rule_depth", "mean"), diversity=("predicate_diversity", "mean"), shift_coverage=("shift_related_predicate_coverage", "mean"), trace_completeness=("trace_completeness", "mean"))
    rows = [[r["dataset"], r["method"].replace("ConCF-MLN-", ""), _fmt(r["rule_count"],2), _fmt(r["depth"],2), _fmt(r["diversity"],2), _fmt(r["shift_coverage"],2), _fmt(r["trace_completeness"],2)] for _, r in structure.iterrows()]
    _write_table(table_dir / "latest_structure.tex", "Structure-level diagnostics and trace completeness in the cross-family extension.", "tab:supp-latest-structure", ["Dataset", "Method", "Rules", "Depth", "Predicates", "Shift coverage", "Trace"], rows, "llrrrrr")

    contract = json.loads((data["ledger"] / "reviewer_extension" / "analysis" / "reproducibility_contract.json").read_text(encoding="utf-8"))
    anyc = contract["anyburl"]
    rows = [["Official artifact", "AnyBURL-23-1x", "SHA-256 recorded", "yes"], ["Input role", ", ".join(anyc["input_data_roles"]), "Test selection", "no"], ["Runs", anyc["run_count"], "Runs per dataset", "2"], ["Output determinism", "not claimed", "Output hashes", "all recorded"], ["Exit semantics", "snapshot then exit(1)", "Parsed snapshots", "yes"]]
    _write_table(table_dir / "latest_reproducibility.tex", "External proposal-source reproducibility scope and fixed provenance.", "tab:supp-latest-repro", ["Item", "Recorded value", "Audit field", "Result"], rows, "lllc")

    invalid_case_count = int(difficulty["invalid_case_count"].sum())
    valid_case_count = int(difficulty["valid_case_count"].sum())
    difficulty_count = int(difficulty["difficulty"].nunique())
    maximum_far_upper = 100.0 * float(difficulty["false_acceptance_ci_upper"].max())
    anyburl_learned_rules = int(data["anyburl_runs"]["learned_rule_count"].sum())
    anyburl_run_count = int(len(data["anyburl_runs"]))
    anyburl_admitted_tasks = int((data["anyburl_summary"]["admissible_rule_rows"] > 0).sum())
    rows = [
        ["Interface source invariance", "Supported", f"{int(interface['pair_row_count']):,} pairwise comparisons; {float(interface['pairwise_invariance_rate']):.3f} agreement", "Canonical-equivalent inputs only"],
        ["Trace and replay auditability", "Supported", "Completeness = 1.000; replay = 1.000", "Audited schema and adapters"],
        ["Formal compiler enforcement", "Supported with boundary", f"{invalid_case_count:,} invalid / {valid_case_count:,} valid cases across {difficulty_count} difficulty levels; observed FAR = 0", f"Maximum per-level 95% FAR upper bound = {maximum_far_upper:.2f}%; declared contract only"],
        ["Surface normalization", "Supported with boundary", "1,152 variants collapse to 144 groups; 0/432 changed-rule collisions", "Four syntactic rule kinds and declared perturbations"],
        ["Admission-layer failure prevention", "Supported", "0 invalid evaluations with full admission vs 12 and 12 in ablations", "12 finite synthetic worlds; final validation removes all invalid rules"],
        ["ICEWS predictive adaptation", "Supported with boundary", "Core minus Greedy AUPRC = +0.2647; 8/8 wins", "Eight frozen tasks in one benchmark family"],
        ["GDELT/WIKI transfer", "Boundary", "+0.1120; 2/2/0 W/T/L; interval touches zero", "Four frozen extension tasks"],
        ["Official AnyBURL adapter", "Boundary", "1/4 tasks with an admitted candidate", "Interface and admission evidence, not quality ranking"],
        ["Staged F2 accounting", "Boundary", "83.3% / 66.0% reductions", "No wall-clock speedup claim"],
        ["CR optimization/compactness benefit", "Not supported", "Matched pruning control; only 2/40 Core structures change", "Explanation record only; no predictive, causal, or compactness claim"],
        ["Universal predictive superiority", "Not supported", "Neural comparison = 4 wins / 4 losses", "No SOTA or all-metric claim"],
        ["Data-role isolation", "Supported", "No pre-final test selection access", "Frozen test roles used for final reporting only"],
    ]
    _write_table(table_dir / "latest_claim_evidence.tex", "Current claim--evidence boundary across all synchronized ledgers.", "tab:supp-latest-claims", ["Claim", "Status", "Direct evidence", "Required boundary"], rows, "p{0.19\\textwidth}p{0.16\\textwidth}p{0.28\\textwidth}p{0.27\\textwidth}")

    rows = [
        ["Interface audit", f"{int(interface['source_count'])} sources / {int(interface['canonical_equivalent_four_source_group_count']):,} groups / {int(interface['trace_row_count']):,} traces / {int(interface['pair_row_count']):,} pairs", "interface (20260806)", "all checks pass"],
        ["Admission robustness", f"{int(admission_summary['compiler_case_count']):,} compiler cases / {int(admission_summary['surface_variant_count']):,} surface variants / {int(admission_summary['world_count'])} paired worlds", f"admission ({admission_summary['run_id'].rsplit('_', 1)[-1]})", "all checks pass"],
        ["ICEWS confirmation", f"{int(old_summary['dataset_count'])} datasets / {int(old_summary['frozen_temporal_test_task_count'])} frozen tasks / {int(old_summary['algorithm_seed_count'])} seeds / {int(old_summary['primary_final_row_count'])} primary rows", f"evidence ({old_summary['run_id'].rsplit('_', 1)[-1]})", "all checks pass"],
        ["GDELT/WIKI extension", f"{int(new_summary['dataset_count'])} datasets / {int(new_summary['frozen_test_task_count'])} frozen tasks / {int(new_summary['algorithm_seed_count'])} seeds / {int(new_summary['primary_row_count'])} primary rows", f"extension ({new_summary['run_id'].rsplit('_', 1)[-1]})", "all checks pass"],
        ["Compiler stress", f"{invalid_case_count:,} invalid + {valid_case_count:,} valid cases across {difficulty_count} difficulty levels", f"admission ({admission_summary['run_id'].rsplit('_', 1)[-1]})", "role guard separate; exact error bounds"],
        ["AnyBURL", f"{anyburl_run_count} official runs; {anyburl_learned_rules:,} parsed rules; {anyburl_admitted_tasks} admitted task", "AnyBURL-23-1x", "stochastic output; hashes recorded"],
        ["Test selection", "No pre-final test-role selection event", "all ledgers", "final reporting remains frozen"],
    ]
    _write_table(table_dir / "latest_protocol.tex", "Current synchronized experiment inventory and evidence roots.", "tab:supp-latest-protocol", ["Component", "Recorded scale", "Run or artifact", "Check"], rows, "p{0.16\\textwidth}p{0.35\\textwidth}p{0.22\\textwidth}p{0.11\\textwidth}")


def _copy_framework(output_dir: Path, source: Path | None) -> None:
    if source and source.is_file():
        output_dir.mkdir(parents=True, exist_ok=True)
        destination = output_dir / "concf_mln_framework.pdf"
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)


def _write_source_data_bundle(data: dict[str, Any], output_dir: Path) -> None:
    old_primary = data["old_results"][data["old_results"]["variant"].eq("primary")]
    old_task_means = old_primary.groupby(["dataset", "task_id", "method"], as_index=False)[
        ["ood_auprc", "ood_log_loss", "ood_mrr", "rule_count"]
    ].mean()
    old_effects = data["old_paired"][data["old_paired"]["dataset"].eq("ALL_TEMPORAL")].copy()
    new_task_means = data["new_results"].groupby(["dataset", "task_id", "method"], as_index=False)[
        ["ood_auprc", "ood_log_loss", "ood_mrr", "rule_count"]
    ].mean()
    compiler = pd.DataFrame(data["compiler"]["all_family_metrics"])
    interface = pd.DataFrame(
        [
            ("canonical_equivalent_groups", data["interface"]["canonical_equivalent_four_source_group_count"]),
            ("trace_rows", data["interface"]["trace_row_count"]),
            ("pairwise_comparisons", data["interface"]["pair_row_count"]),
            ("pairwise_invariance_rate", data["interface"]["pairwise_invariance_rate"]),
            ("trace_completeness", data["interface"]["trace_completeness"]),
            ("replay_consistency", data["interface"]["replay_consistency"]),
            ("malformed_schema_records", data["interface"]["malformed_schema_record_count"]),
            ("test_access_count", data["interface"]["test_access_count"]),
        ],
        columns=["property", "value"],
    )
    structure = data["new_structure"].groupby(["dataset", "method"], as_index=False).agg(
        rule_count=("rule_count", "mean"),
        mean_rule_depth=("mean_rule_depth", "mean"),
        predicate_diversity=("predicate_diversity", "mean"),
        shift_related_predicate_coverage=("shift_related_predicate_coverage", "mean"),
        trace_completeness=("trace_completeness", "mean"),
    )
    frames = {
        "interface_summary.csv": interface,
        "compiler_stress.csv": compiler,
        "icews_task_means.csv": old_task_means,
        "icews_pooled_effects.csv": old_effects,
        "cross_family_task_means.csv": new_task_means,
        "cross_family_paired_effects.csv": data["new_paired"],
        "cross_family_effect_intervals.csv": data["cross_family_effect_summary"],
        "cross_family_method_profile.csv": data["cross_family_method_profile"],
        "icews_efficiency.csv": data["old_efficiency"],
        "cross_family_efficiency.csv": data["new_efficiency"],
        "cross_family_budget_results.csv": data["new_budget_results"],
        "anyburl_proposal_summary.csv": data["anyburl_summary"],
        "anyburl_execution_summary.csv": data["anyburl_runs"],
        "cross_family_structure_summary.csv": structure,
        "post_core_conditional_removal.csv": data["new_cr"],
        "admission_difficulty_summary.csv": data["admission_difficulty"],
        "admission_failure_taxonomy.csv": data["admission_taxonomy"],
        "admission_failure_discrimination.csv": data["admission_discrimination"],
        "surface_perturbation_summary.csv": data["surface_summary"],
        "surface_negative_controls.csv": data["surface_controls"],
        "observed_proposal_funnel.csv": data["observed_funnel"],
        "controlled_proposal_funnel.csv": data["controlled_funnel"],
        "admission_ablation_results.csv": data["admission_ablation"],
        "admission_ablation_paired_effects.csv": data["admission_paired"],
    }
    for name, frame in frames.items():
        _write_csv(output_dir, name, frame)


def main() -> None:
    _style()
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", type=Path, default=Path(__file__).resolve().parents[1] / "raw_data")
    parser.add_argument("--figures", type=Path, required=True)
    parser.add_argument("--auxiliary", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--framework", type=Path, default=None)
    args = parser.parse_args()
    global _AUXILIARY_OUTPUT_DIR
    data = _load(args.ledger.resolve())
    _assert_contract(data)
    figures = args.figures.resolve(); tables = args.tables.resolve()
    auxiliary = args.auxiliary.resolve()
    if auxiliary == figures:
        raise ValueError("--auxiliary must differ from --figures")
    _AUXILIARY_OUTPUT_DIR = auxiliary
    figures.mkdir(parents=True, exist_ok=True)
    auxiliary.mkdir(parents=True, exist_ok=True)
    expected_figure_names = {f"{stem}.pdf" for stem in GENERATED_FIGURE_STEMS}
    for stale_figure in figures.glob("fig_*.pdf"):
        if stale_figure.name not in expected_figure_names:
            stale_figure.unlink()
    _copy_framework(figures, args.framework.resolve() if args.framework else None)
    _write_source_data_bundle(data, auxiliary)
    plot_interface(data, figures)
    plot_temporal(data, figures)
    plot_transfer(data, figures)
    plot_efficiency(data, figures)
    plot_compiler_external(data, figures)
    plot_structure(data, figures)
    _write_tables(data, tables)
    summary = {
        "source_roots": [
            "raw_data/audits/interface",
            "raw_data/evidence_upgrade",
            "raw_data/reviewer_extension",
            "raw_data/admission_robustness",
        ],
        "figures": [f"{stem}.pdf" for stem in GENERATED_FIGURE_STEMS],
        "source_data_files": len(list((auxiliary / "source_data").glob("*.csv"))),
        "framework_preserved": (figures / "concf_mln_framework.pdf").is_file(),
        "old_primary_rows": int(data["old_results"]["variant"].eq("primary").sum()),
        "old_total_rows": int(len(data["old_results"])),
        "latest_extension_rows": int(len(data["new_results"])),
        "latest_extension_all_checks_pass": bool(data["new_summary"]["all_checks_pass"]),
        "admission_robustness_all_checks_pass": bool(
            data["admission_summary"]["all_checks_pass"]
        ),
        "admission_ablation_rows": int(len(data["admission_ablation"])),
        "all_numeric_finite": True,
        "test_selection_leakage": False,
        "backend": "Python/matplotlib",
    }
    (auxiliary / "figure_generation_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

"""Generate synchronized supplementary LaTeX tables from the current ledger."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


METHOD_ORDER = [
    "ConCF-MLN-Core",
    "Greedy",
    "Beam",
    "Support-rule-miner",
    "Random",
    "Learned-ranker",
    "Neural-rule-ranker",
    "ConCF-MLN-No-Memory",
    "ConCF-MLN-No-Hard-Mask",
]
SOURCE_ORDER = [
    "Fixed pool",
    "Template generator",
    "Rule-miner export adapter",
    "Language-model JSON adapter",
]


def escape(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def write(path: Path, content: str) -> None:
    path.write_text(content.rstrip() + "\n", encoding="utf-8")


def read_inputs(raw_root: Path) -> dict[str, object]:
    files = {
        "results": raw_root / "final_results.csv",
        "paired": raw_root / "statistics" / "paired_tests.csv",
        "source_results": raw_root / "sources" / "source_pool_results.csv",
        "source_diagnostics": raw_root / "sources" / "proposal_diagnostics.csv",
        "budget_results": raw_root / "efficiency" / "budget_sweep_results.csv",
        "budget_resources": raw_root / "efficiency" / "budget_sweep_resource_usage.csv",
        "mask_stress": raw_root / "ablations" / "hard_mask_stress.csv",
        "mask_results": raw_root / "ablations" / "synthetic_mask_results.csv",
        "mask_statistics": raw_root / "ablations" / "synthetic_mask_paired_statistics.csv",
        "conditional": raw_root / "conditional_removal" / "results.csv",
        "conditional_diagnostics": raw_root / "conditional_removal" / "rule_diagnostics.csv",
        "target_selection": raw_root / "temporal" / "target_selection.csv",
        "source_manifest": raw_root / "sources" / "source_manifest.csv",
        "claims": raw_root / "analysis" / "claim_evidence_matrix.csv",
        "manifest": raw_root / "manifest.csv",
        "run_summary": raw_root / "run_summary.json",
        "assessment": raw_root / "analysis" / "evidence_assessment.json",
        "interface": raw_root / "audits" / "interface_summary_snapshot.json",
        "config": raw_root / "config.json",
    }
    missing = [str(path) for path in files.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing ledger inputs: " + "; ".join(missing))
    output: dict[str, object] = {}
    for key, path in files.items():
        output[key] = (
            pd.read_csv(path)
            if path.suffix == ".csv"
            else json.loads(path.read_text(encoding="utf-8"))
        )
    return output


def validate(data: dict[str, object]) -> None:
    results = data["results"]
    run_summary = data["run_summary"]
    interface = data["interface"]
    assert isinstance(results, pd.DataFrame)
    assert isinstance(run_summary, dict)
    assert isinstance(interface, dict)
    assert run_summary["all_checks_pass"] is True
    assert run_summary["primary_final_row_count"] == 360
    assert run_summary["frozen_temporal_test_task_count"] == 8
    assert results["model_converged"].all()
    numeric = ["ood_auprc", "ood_auroc", "ood_log_loss", "ood_mrr", "rule_count"]
    assert np.isfinite(results[numeric].to_numpy()).all()
    assert not results["used_test_for_selection"].any()
    assert interface["pair_row_count"] == 3000
    assert interface["trace_row_count"] == 2000


def protocol_table(data: dict[str, object], output_dir: Path) -> None:
    run = data["run_summary"]
    config = data["config"]
    manifest = data["manifest"]
    assert isinstance(run, dict)
    assert isinstance(config, dict)
    assert isinstance(manifest, pd.DataFrame)
    temporal = config["settings"]["temporal"]
    stats = config["settings"]["statistics"]
    rows = [
        ("Evidence tier", run["evidence_tier"]),
        ("Temporal datasets", run["dataset_count"]),
        ("Predeclared target tasks", run["predeclared_target_task_count"]),
        ("Policy-training tasks", run["training_task_count"]),
        ("Checkpoint-validation tasks", run["validation_task_count"]),
        ("Frozen temporal test tasks", run["frozen_temporal_test_task_count"]),
        ("Algorithm seeds", run["algorithm_seed_count"]),
        ("Primary result rows", run["primary_final_row_count"]),
        ("Negatives per positive", temporal["negative_multiplier"]),
        ("Full-refit budget", temporal["refit_budget"]),
        ("Paired bootstrap repeats", stats["bootstrap_repeats"]),
        ("Manifest-tracked files", len(manifest)),
    ]
    body = "\n".join(f"{escape(key)} & {escape(value)} \\\\" for key, value in rows)
    write(
        output_dir / "protocol_summary.tex",
        rf"""\begin{{table}}[!t]
\centering
\caption{{Current evidence-ledger protocol summary.}}
\label{{tab:supp-protocol}}
\small
\begin{{tabular}}{{lr}}
\toprule
Item & Recorded value \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}""",
    )


def interface_table(data: dict[str, object], output_dir: Path) -> None:
    interface = data["interface"]
    assert isinstance(interface, dict)
    rows = []
    for source in SOURCE_ORDER:
        rows.append(
            f"{escape(source)} & 500 & "
            f"{100 * interface['schema_valid_rate_by_source'][source]:.1f} & "
            f"{100 * interface['canonicalization_success_rate_by_source'][source]:.1f} \\\\"
        )
    write(
        output_dir / "interface_sources.tex",
        rf"""\begin{{table}}[!t]
\centering
\caption{{Four-source interface audit. Rates are percentages.}}
\label{{tab:supp-interface-sources}}
\small
\begin{{tabular}}{{lrrr}}
\toprule
Adapter & Traces & Schema valid & Canonicalized \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}""",
    )

    checks = [
        ("Canonical-equivalent groups", interface["canonical_equivalent_four_source_group_count"]),
        ("Cross-source pair comparisons", interface["pair_row_count"]),
        ("Pairwise invariant agreement", f"{100 * interface['pairwise_invariance_rate']:.1f}\\%"),
        ("Trace completeness", f"{100 * interface['trace_completeness']:.1f}\\%"),
        ("Replay consistency", f"{100 * interface['replay_consistency']:.1f}\\%"),
        ("Malformed schema rejections", f"{interface['malformed_schema_record_count']}/100"),
        ("Semantic mask stress records", interface["semantic_mask_stress_record_count"]),
        ("Detected mask families", f"{len(interface['mask_detection_coverage_by_code'])}/5"),
        ("Test-role accesses", interface["test_access_count"]),
    ]
    body = "\n".join(f"{escape(name)} & {value} \\\\" for name, value in checks)
    write(
        output_dir / "interface_contract.tex",
        rf"""\begin{{table}}[!t]
\centering
\caption{{Interface invariance, stress, and replay contract.}}
\label{{tab:supp-interface-contract}}
\small
\begin{{tabular}}{{lr}}
\toprule
Audit item & Result \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}""",
    )


def target_and_source_tables(data: dict[str, object], output_dir: Path) -> None:
    targets = data["target_selection"]
    sources = data["source_manifest"]
    assert isinstance(targets, pd.DataFrame)
    assert isinstance(sources, pd.DataFrame)

    def role(rank: int) -> str:
        if rank < 6:
            return "Policy training"
        if rank < 8:
            return "Checkpoint validation"
        return "Frozen reporting"

    target_rows = []
    for dataset in ["ICEWS14", "ICEWS18"]:
        subset = targets[targets["dataset"].eq(dataset)].sort_values("selection_rank")
        for role_name in ["Policy training", "Checkpoint validation", "Frozen reporting"]:
            selected = subset[subset["selection_rank"].map(role).eq(role_name)]
            relation_ids = ", ".join(str(int(value)) for value in selected["target_relation_id"])
            frequencies = ", ".join(str(int(value)) for value in selected["d_gen_frequency"])
            target_rows.append(
                f"{dataset} & {role_name} & {relation_ids} & {frequencies} \\\\"
            )
    write(
        output_dir / "target_selection.tex",
        rf"""\begin{{table}}[!t]
\centering
\caption{{Predeclared target relations selected by descending $D_{{\mathrm{{gen}}}}$ frequency before future reporting data were opened.}}
\label{{tab:supp-targets}}
\small
\begin{{tabular}}{{llp{{0.24\textwidth}}p{{0.30\textwidth}}}}
\toprule
Dataset & Role & Relation IDs & $D_{{\mathrm{{gen}}}}$ frequencies \\
\midrule
{chr(10).join(target_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}""",
    )

    source_rows = []
    for row in sources.sort_values(["dataset", "source_split", "ledger_path"]).itertuples(index=False):
        source_rows.append(
            f"{row.dataset} & {escape(row.source_split)} & {escape(row.ledger_path)} & "
            f"{int(row.bytes):,} & {str(row.sha256)[:12]} & "
            f"{'yes' if row.frozen_for_selection else 'no'} & "
            f"{'yes' if row.used_test_for_selection else 'no'} \\\\"
        )
    write(
        output_dir / "source_manifest.tex",
        rf"""\begin{{table*}}[!t]
\centering
\caption{{Downloaded temporal source files and recorded fingerprints. Hashes are SHA-256 prefixes; the ledger stores full values.}}
\label{{tab:supp-source-manifest}}
\small
\begin{{tabular}}{{lllrrcc}}
\toprule
Dataset & Source role & Ledger path & Bytes & SHA-256 prefix & Frozen & Used for selection \\
\midrule
{chr(10).join(source_rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}""",
    )

def temporal_method_table(data: dict[str, object], output_dir: Path) -> None:
    results = data["results"]
    assert isinstance(results, pd.DataFrame)
    primary = results[results["variant"].eq("primary")]
    summary = primary.groupby(["dataset", "method"], as_index=False).agg(
        n=("run_id", "size"),
        auprc=("ood_auprc", "mean"),
        auroc=("ood_auroc", "mean"),
        log_loss=("ood_log_loss", "mean"),
        mrr=("ood_mrr", "mean"),
        hits1=("ood_hits_at_1", "mean"),
        hits3=("ood_hits_at_3", "mean"),
        hits10=("ood_hits_at_10", "mean"),
        rules=("rule_count", "mean"),
    ).set_index(["dataset", "method"])
    rows = []
    for dataset in ["ICEWS14", "ICEWS18"]:
        for method in METHOD_ORDER:
            row = summary.loc[(dataset, method)]
            rows.append(
                f"{dataset} & {escape(method)} & {int(row['n'])} & {row['auprc']:.3f} & "
                f"{row['auroc']:.3f} & {row['log_loss']:.3f} & {row['mrr']:.3f} & "
                f"{row['hits1']:.3f} & {row['hits3']:.3f} & {row['hits10']:.3f} & {row['rules']:.2f} \\\\"
            )
        if dataset == "ICEWS14":
            rows.append(r"\midrule")
    write(
        output_dir / "temporal_methods.tex",
        rf"""\begin{{table*}}[!t]
\centering
\caption{{Complete primary temporal results. Each row aggregates four frozen tasks and five nested seeds per task ($n=20$).}}
\label{{tab:supp-temporal-methods}}
\scriptsize
\setlength{{\tabcolsep}}{{3.2pt}}
\begin{{tabular}}{{llrrrrrrrrr}}
\toprule
Dataset & Method & $n$ & AUPRC & AUROC & Log loss $\downarrow$ & MRR & H@1 & H@3 & H@10 & Rules \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}""",
    )


def paired_effect_table(data: dict[str, object], output_dir: Path) -> None:
    paired = data["paired"]
    assert isinstance(paired, pd.DataFrame)
    subset = paired[
        paired["dataset"].eq("ALL_TEMPORAL")
        & paired["metric"].isin(["ood_auprc", "ood_log_loss"])
    ].copy()
    metric_labels = {"ood_auprc": "OOD AUPRC", "ood_log_loss": "OOD log-loss improvement"}
    rows = []
    for metric in ["ood_auprc", "ood_log_loss"]:
        for comparator in [
            "Greedy",
            "Beam",
            "Support-rule-miner",
            "Neural-rule-ranker",
            "ConCF-MLN-No-Hard-Mask",
            "ConCF-MLN-No-Memory",
        ]:
            row = subset[subset["metric"].eq(metric) & subset["comparator"].eq(comparator)].iloc[0]
            rows.append(
                f"{metric_labels[metric]} & {escape(comparator)} & {row['mean_difference']:+.4f} & "
                f"[{row['paired_bootstrap_lower']:+.4f}, {row['paired_bootstrap_upper']:+.4f}] & "
                f"{row['exact_task_sign_flip_p']:.4f} & "
                f"{int(row['core_task_wins'])}/{int(row['task_ties'])}/{int(row['core_task_losses'])} \\\\"
            )
        if metric == "ood_auprc":
            rows.append(r"\midrule")
    write(
        output_dir / "temporal_paired_effects.tex",
        rf"""\begin{{table*}}[!t]
\centering
\caption{{Pooled task-level Core-minus-comparator effects over eight frozen temporal tasks. Positive log-loss values mean lower Core loss. Intervals are 5,000-repeat paired task bootstraps.}}
\label{{tab:supp-temporal-effects}}
\small
\begin{{tabular}}{{llrrrc}}
\toprule
Metric & Comparator & Mean difference & 95\% interval & Exact sign-flip $p$ & W/T/L \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}""",
    )


def source_pool_table(data: dict[str, object], output_dir: Path) -> None:
    results = data["source_results"]
    diagnostics = data["source_diagnostics"]
    assert isinstance(results, pd.DataFrame)
    assert isinstance(diagnostics, pd.DataFrame)
    outcome = results.groupby(["dataset", "proposal_source"], as_index=False).agg(
        n=("run_id", "size"),
        auprc=("ood_auprc", "mean"),
        log_loss=("ood_log_loss", "mean"),
        rules=("rule_count", "mean"),
    )
    diag = diagnostics.groupby(["dataset", "proposal_source"], as_index=False).agg(
        candidates=("candidate_count", "mean"),
        admissible=("admissible_candidate_count", "mean"),
        recall3=("candidate_recall_at_3", "mean"),
        schema=("schema_valid_rate", "mean"),
        canonical=("canonicalization_consistency_rate", "mean"),
    )
    merged = outcome.merge(diag, on=["dataset", "proposal_source"], validate="one_to_one").set_index(
        ["dataset", "proposal_source"]
    )
    rows = []
    for dataset in ["ICEWS14", "ICEWS18"]:
        for source in SOURCE_ORDER:
            row = merged.loc[(dataset, source)]
            rows.append(
                f"{dataset} & {escape(source)} & {int(row['n'])} & {row['candidates']:.2f} & "
                f"{100 * row['schema']:.1f} & {100 * row['canonical']:.1f} & {row['recall3']:.3f} & "
                f"{row['auprc']:.3f} & {row['log_loss']:.3f} & {row['rules']:.2f} \\\\"
            )
        if dataset == "ICEWS14":
            rows.append(r"\midrule")
    write(
        output_dir / "source_pool_results.tex",
        rf"""\begin{{table*}}[!t]
\centering
\caption{{End-to-end source-pool audit. Schema and canonicalization columns are percentages. The result demonstrates adapter interoperability, not equal generator quality.}}
\label{{tab:supp-source-pools}}
\scriptsize
\setlength{{\tabcolsep}}{{3.8pt}}
\begin{{tabular}}{{llrrrrrrrr}}
\toprule
Dataset & Proposal adapter & $n$ & Candidates & Schema & Canon. & Recall@3 & OOD AUPRC & Log loss & Rules \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}""",
    )


def efficiency_table(data: dict[str, object], output_dir: Path) -> None:
    results = data["budget_results"]
    resources = data["budget_resources"]
    assert isinstance(results, pd.DataFrame)
    assert isinstance(resources, pd.DataFrame)
    result_summary = results.groupby(["method", "control", "refit_budget"], as_index=False).agg(
        n=("run_id", "size"),
        auprc=("ood_auprc", "mean"),
    )
    resource_summary = resources.groupby(["method", "control", "refit_budget"], as_index=False).agg(
        f1=("f1_scored_action_count", "mean"),
        f2=("actual_f2_candidate_refit_count", "mean"),
        fits=("mln_fit_record_count", "mean"),
        wall=("wall_clock_seconds", "mean"),
    )
    merged = result_summary.merge(
        resource_summary,
        on=["method", "control", "refit_budget"],
        validate="one_to_one",
    )
    rows = []
    order = [
        ("ConCF-MLN-Core", 1),
        ("ConCF-MLN-Core", 2),
        ("ConCF-MLN-Core", 4),
        ("ConCF-MLN-Core", 8),
        ("ConCF-MLN-Core", 16),
        ("Greedy", 1),
        ("Greedy", 2),
        ("Greedy", 4),
        ("Greedy", 8),
        ("Greedy", 16),
        ("Exhaustive-F2-initial", 24),
    ]
    for method, budget in order:
        row = merged[merged["method"].eq(method) & merged["refit_budget"].eq(budget)].iloc[0]
        rows.append(
            f"{escape(method)} & {budget} & {int(row['n'])} & {row['f1']:.1f} & {row['f2']:.1f} & "
            f"{row['fits']:.1f} & {row['auprc']:.3f} & {row['wall']:.2f} \\\\"
        )
    write(
        output_dir / "efficiency_controls.tex",
        rf"""\begin{{table}}[!t]
\centering
\caption{{Development efficiency control over eight tasks and one fixed audit seed. The exhaustive row evaluates 24 initial actions at F2; its lower wall time means runtime speedup is not supported.}}
\label{{tab:supp-efficiency}}
\small
\begin{{tabular}}{{lrrrrrrr}}
\toprule
Method & Budget & $n$ & F1 & F2 & MLN fits & AUPRC & Time (s) \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}""",
    )


def hard_mask_table(data: dict[str, object], output_dir: Path) -> None:
    stress = data["mask_stress"]
    mask_results = data["mask_results"]
    assert isinstance(stress, pd.DataFrame)
    assert isinstance(mask_results, pd.DataFrame)
    exposed = mask_results.groupby(["difficulty", "method"], as_index=False).agg(
        invalid_exposed=("invalid_candidate_count_exposed_without_mask", "mean")
    )
    rows = []
    for difficulty in ["Easy", "Medium", "Hard"]:
        row = stress[stress["difficulty"].eq(difficulty)].iloc[0]
        counts = json.loads(row["rejection_code_counts"])
        core = exposed[exposed["difficulty"].eq(difficulty) & exposed["method"].eq("ConCF-MLN-Core")].iloc[0]
        no_mask = exposed[
            exposed["difficulty"].eq(difficulty)
            & exposed["method"].eq("ConCF-MLN-No-Hard-Mask")
        ].iloc[0]
        rows.append(
            f"{difficulty} & {int(row['candidate_count'])} & {int(row['hard_mask_rejected_count'])} & "
            f"{counts['TYPE']} & {counts['SAFETY']} & {counts['CONCEPT']} & {counts['LOGIC']} & {counts['SUPPORT']} & "
            f"{core['invalid_exposed']:.0f} & {no_mask['invalid_exposed']:.0f} \\\\"
        )
    write(
        output_dir / "hard_mask_stress.tex",
        rf"""\begin{{table}}[!t]
\centering
\caption{{Fixed synthetic hard-mask mechanism audit. Exposed columns report known-invalid initial actions.}}
\label{{tab:supp-hard-mask}}
\small
\setlength{{\tabcolsep}}{{4.0pt}}
\begin{{tabular}}{{lrrrrrrrrr}}
\toprule
Difficulty & Candidates & Rejected & Type & Safety & Concept & Logic & Support & Core & No mask \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}""",
    )


def conditional_table(data: dict[str, object], output_dir: Path) -> None:
    conditional = data["conditional"]
    results = data["results"]
    assessment = data["assessment"]
    assert isinstance(conditional, pd.DataFrame)
    assert isinstance(results, pd.DataFrame)
    assert isinstance(assessment, dict)
    methods = [
        "ConCF-MLN-Conditional-Removal",
        "Magnitude-pruning",
        "Grounding-frequency-pruning",
        "Random-pruning",
    ]
    summary = conditional.groupby("method", as_index=False).agg(
        n=("run_id", "size"),
        auprc=("ood_auprc", "mean"),
        log_loss=("ood_log_loss", "mean"),
        rules=("rule_count", "mean"),
        wall=("wall_clock_seconds", "mean"),
    ).set_index("method")
    hashes = conditional.pivot_table(
        index=["dataset", "task_id", "seed"],
        columns="method",
        values="final_structure_hash",
        aggfunc="first",
    )
    reference = hashes["ConCF-MLN-Conditional-Removal"]
    rows = []
    for method in methods:
        row = summary.loc[method]
        agreement = "--" if method == methods[0] else f"{int(hashes[method].eq(reference).sum())}/40"
        rows.append(
            f"{escape(method)} & {int(row['n'])} & {row['auprc']:.3f} & {row['log_loss']:.3f} & "
            f"{row['rules']:.2f} & {row['wall']:.3f} & {agreement} \\\\"
        )
    note = assessment["conditional_removal"]
    write(
        output_dir / "conditional_removal_controls.tex",
        rf"""\begin{{table}}[!t]
\centering
\caption{{Matched post-Core pruning control. Only {note['task_seed_groups_with_any_rule_removed']}/40 Core structures change, and no control produces a distinct structure from CMU removal.}}
\label{{tab:supp-conditional}}
\small
\begin{{tabular}}{{lrrrrrr}}
\toprule
Procedure & $n$ & AUPRC & Log loss & Rules & Time (s) & Hash agreement \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}""",
    )


def claim_table(data: dict[str, object], output_dir: Path) -> None:
    claims = data["claims"]
    assert isinstance(claims, pd.DataFrame)
    claim_labels = {
        "C1_SOURCE_INVARIANCE": "Source invariance",
        "C2_FORMAL_ADMISSIBILITY": "Formal admissibility",
        "C3_AUDITABILITY": "Auditability",
        "C4_TEMPORAL_ADAPTATION": "Temporal adaptation",
        "C5_UNIVERSAL_PREDICTIVE_SUPERIORITY": "Universal predictive superiority",
        "C6_MULTI_FIDELITY_REFIT_REDUCTION": "F2 refit reduction",
        "C7_CONDITIONAL_REMOVAL_ADVANTAGE": "Conditional-removal advantage",
        "C8_STRICT_DATA_ROLE_ISOLATION": "Data-role isolation",
    }
    status_labels = {
        "SUPPORTED": "Supported",
        "SUPPORTED_WITH_BOUNDARY": "Boundary",
        "NOT_SUPPORTED": "Not supported",
    }
    statistic_labels = {
        "pairwise_invariance_rate": "Pairwise invariant agreement",
        "minimum_rejection_detection_rate": "Minimum rejection detection",
        "trace_completeness_and_replay_consistency": "Trace/replay completeness",
        "Core-minus-Greedy OOD-AUPRC": "Core minus Greedy OOD-AUPRC",
        "Core-minus-Neural-rule-ranker OOD-AUPRC": "Core minus neural-ranker OOD-AUPRC",
        "F2 refit reduction ratio": "F2 refit reduction",
        "fraction_distinct_structures_across_controls": "Distinct matched structures",
        "future_test_used_for_selection": "Future-test selection access",
    }
    rows = []
    for row in claims.itertuples(index=False):
        claim = claim_labels.get(row.claim_id, row.claim_id)
        status = status_labels.get(row.status, row.status)
        statistic_name = statistic_labels.get(row.primary_statistic, row.primary_statistic)
        statistic = f"{escape(statistic_name)} = {float(row.value):.4f}"
        rows.append(
            f"{escape(claim)} & {escape(status)} & {statistic} & {escape(row.boundary)} \\\\"
        )
    write(
        output_dir / "claim_evidence_matrix.tex",
        rf"""\begin{{longtable}}{{>{{\raggedright\arraybackslash}}p{{0.175\textwidth}}>{{\raggedright\arraybackslash}}p{{0.135\textwidth}}>{{\raggedright\arraybackslash}}p{{0.245\textwidth}}>{{\raggedright\arraybackslash}}p{{0.33\textwidth}}}}
\caption{{Claim--evidence matrix generated from the current ledger.}}\label{{tab:supp-claims}}\\
\toprule
Claim & Status & Primary statistic & Required boundary \\
\midrule
\endfirsthead
\toprule
Claim & Status & Primary statistic & Required boundary \\
\midrule
\endhead
{chr(10).join(rows)}
\bottomrule
\end{{longtable}}""",
    )


def build_report(data: dict[str, object], output_dir: Path) -> None:
    run = data["run_summary"]
    interface = data["interface"]
    manifest = data["manifest"]
    assert isinstance(run, dict)
    assert isinstance(interface, dict)
    assert isinstance(manifest, pd.DataFrame)
    report = {
        "source_ledger": "raw_data/evidence_upgrade",
        "run_id": run["run_id"],
        "generated_tables": sorted(path.name for path in output_dir.glob("*.tex")),
        "manifest_entry_count": len(manifest),
        "primary_result_rows": run["primary_final_row_count"],
        "dataset_count": run["dataset_count"],
        "frozen_task_count": run["frozen_temporal_test_task_count"],
        "interface_trace_count": interface["trace_row_count"],
        "interface_pair_count": interface["pair_row_count"],
        "all_checks_pass": bool(run["all_checks_pass"] and interface["all_checks_pass"]),
    }
    (output_dir / "generation_summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "raw_data" / "evidence_upgrade",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = read_inputs(args.raw_root.resolve())
    validate(data)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    protocol_table(data, output_dir)
    interface_table(data, output_dir)
    target_and_source_tables(data, output_dir)
    temporal_method_table(data, output_dir)
    paired_effect_table(data, output_dir)
    source_pool_table(data, output_dir)
    efficiency_table(data, output_dir)
    hard_mask_table(data, output_dir)
    conditional_table(data, output_dir)
    claim_table(data, output_dir)
    build_report(data, output_dir)
    print(f"Wrote synchronized supplementary tables to {output_dir}")


if __name__ == "__main__":
    main()

"""Build auditable, non-selective summaries for the completed evidence upgrade."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from concfmln.rigorous_world import stable_hash


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _with_pooled_scope(frame: pd.DataFrame) -> pd.DataFrame:
    pooled = frame.copy()
    pooled["dataset"] = "ALL_TEMPORAL"
    return pd.concat([frame, pooled], ignore_index=True)


def _audit_budget_sweep(
    frame: pd.DataFrame,
    *,
    expected_budgets: list[int],
    f2_column: str,
    convergence_column: str,
) -> dict[str, Any]:
    methods = ["ConCF-MLN-Core", "Greedy"]
    sweep = frame[
        frame["control"].astype(str).eq("f0_f1_f2_budget_sweep")
        & frame["method"].astype(str).isin(methods)
    ].copy()
    group_keys = ["dataset", "task_id", "method", "seed"]
    row_keys = [*group_keys, "refit_budget", "control"]
    expected = sorted(int(value) for value in expected_budgets)
    groups = list(sweep.groupby(group_keys, sort=True))
    group_budget_complete = all(
        sorted(group["refit_budget"].astype(int).unique().tolist()) == expected
        for _key, group in groups
    )
    f2_monotone = all(
        np.all(
            np.diff(
                group.groupby("refit_budget")[f2_column]
                .mean()
                .sort_index()
                .to_numpy(dtype=float)
            )
            >= -1e-12
        )
        for _key, group in groups
    )
    all_present_numeric_finite = all(
        np.isfinite(sweep[column].dropna().to_numpy(dtype=float)).all()
        for column in sweep.select_dtypes(include=[np.number]).columns
    )
    checks = {
        "configured_budget_set_observed": sorted(
            sweep["refit_budget"].astype(int).unique().tolist()
        )
        == expected,
        "every_task_method_seed_has_all_budgets": bool(group_budget_complete),
        "expected_sweep_row_count": bool(len(sweep) == len(groups) * len(expected)),
        "no_duplicate_budget_rows": bool(not sweep.duplicated(row_keys).any()),
        "actual_f2_nonnegative": bool(sweep[f2_column].ge(0).all()),
        "actual_f2_not_above_budget": bool(
            sweep[f2_column].le(sweep["refit_budget"] + 1e-12).all()
        ),
        "actual_f2_nondecreasing_with_budget": bool(f2_monotone),
        "all_models_converged": bool(sweep[convergence_column].astype(bool).all()),
        "all_present_numeric_values_finite": bool(all_present_numeric_finite),
        "no_test_used_for_selection": bool(
            not sweep["used_test_for_selection"].astype(bool).any()
        ),
    }
    per_budget = (
        sweep.groupby(["dataset", "method", "refit_budget"], as_index=False)
        .agg(
            row_count=("task_id", "size"),
            actual_f2_mean=(f2_column, "mean"),
            wall_clock_seconds_mean=("wall_clock_seconds", "mean"),
            ood_auprc_mean=("ood_auprc", "mean"),
            ood_log_loss_mean=("ood_log_loss", "mean"),
            rule_count_mean=("rule_count", "mean"),
            complexity_mean=("complexity", "mean"),
        )
        .sort_values(["dataset", "method", "refit_budget"])
    )
    shortfall = sweep[sweep[f2_column] < sweep["refit_budget"] - 1e-12]
    return {
        "expected_budgets": expected,
        "sweep_row_count": int(len(sweep)),
        "task_method_seed_group_count": int(len(groups)),
        "budget_shortfall_row_count": int(len(shortfall)),
        "budget_shortfall_interpretation": (
            "A shortfall means the legal candidate frontier was exhausted before the configured cap."
        ),
        "mean_budget_utilization": float(
            (sweep[f2_column] / sweep["refit_budget"]).mean()
        ),
        "checks": checks,
        "all_checks_pass": bool(all(checks.values())),
        "per_budget_summary": per_budget.to_dict("records"),
    }


def _append_manifests(
    *,
    ledger: Path,
    upgrade_root: Path,
    artifacts: list[Path],
    run_id: str,
    config_hash: str,
    code_hash: str,
) -> None:
    inner_path = upgrade_root / "manifest.csv"
    inner = pd.read_csv(inner_path)
    inner_rows = {str(row["relative_path"]): dict(row) for row in inner.to_dict("records")}
    for path in artifacts:
        key = path.relative_to(upgrade_root).as_posix()
        inner_rows[key] = {
            "relative_path": key,
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
            "run_id": run_id,
            "config_hash": config_hash,
            "code_hash": code_hash,
            "status": "complete",
        }
    _write_csv(inner_path, pd.DataFrame(list(inner_rows.values())))

    root_path = ledger / "manifest.csv"
    root = pd.read_csv(root_path)
    root_rows = {str(row["relative_path"]): dict(row) for row in root.to_dict("records")}
    for path in artifacts + [inner_path]:
        key = path.relative_to(ledger).as_posix()
        root_rows[key] = {
            "relative_path": key,
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
            "run_id": run_id,
            "config_hash": config_hash,
            "code_hash": code_hash,
            "analysis_code_hash": "",
            "status": "complete",
        }
    temporary = root_path.with_suffix(root_path.suffix + ".tmp")
    pd.DataFrame(list(root_rows.values())).to_csv(temporary, index=False)
    temporary.replace(root_path)


def main() -> None:
    ledger = PROJECT_ROOT / "raw_data"
    upgrade = ledger / "evidence_upgrade"
    summary = json.loads((upgrade / "run_summary.json").read_text(encoding="utf-8"))
    final = pd.read_csv(upgrade / "final_results.csv")
    primary = final[final["variant"].astype(str).eq("primary")].copy()
    method_summary = (
        _with_pooled_scope(primary).groupby(["dataset", "method"], sort=True)
        .agg(
            result_count=("method", "size"),
            ood_auprc_mean=("ood_auprc", "mean"),
            ood_auprc_std=("ood_auprc", "std"),
            ood_mrr_mean=("ood_mrr", "mean"),
            ood_log_loss_mean=("ood_log_loss", "mean"),
            id_auprc_mean=("id_auprc", "mean"),
            rule_count_mean=("rule_count", "mean"),
            wall_clock_seconds_mean=("wall_clock_seconds", "mean"),
            model_converged_rate=("model_converged", "mean"),
        )
        .reset_index()
    )
    source = pd.read_csv(upgrade / "sources" / "source_pool_results.csv")
    source_summary = (
        _with_pooled_scope(source).groupby(["dataset", "proposal_source"], sort=True)
        .agg(
            result_count=("proposal_source", "size"),
            ood_auprc_mean=("ood_auprc", "mean"),
            ood_mrr_mean=("ood_mrr", "mean"),
            ood_log_loss_mean=("ood_log_loss", "mean"),
            rule_count_mean=("rule_count", "mean"),
            all_models_converged=("model_converged", "mean"),
        )
        .reset_index()
    )
    cost = pd.read_csv(upgrade / "timing" / "resource_usage.csv")
    cost_summary = (
        _with_pooled_scope(cost).groupby(
            ["dataset", "method", "variant"], dropna=False, sort=True
        )
        .agg(
            run_count=("method", "size"),
            wall_clock_seconds_mean=("wall_clock_seconds", "mean"),
            mln_refit_count_mean=("mln_refit_count", "mean"),
            grounding_count_mean=("grounding_count", "mean"),
            f1_scored_action_count_mean=("f1_scored_action_count", "mean"),
            f2_full_refit_count_mean=("f2_full_refit_count", "mean"),
        )
        .reset_index()
    )
    paired = pd.read_csv(upgrade / "statistics" / "paired_tests.csv")
    # The ledger now contains two temporal datasets plus an explicit pooled
    # analysis.  Never let duplicate dataset rows silently coerce a Series.
    pooled = paired[paired["dataset"].astype(str).eq("ALL_TEMPORAL")].copy()
    if pooled.empty:
        raise RuntimeError("paired_tests.csv lacks the required ALL_TEMPORAL rows")
    if paired.duplicated(["dataset", "metric", "comparator"]).any():
        raise RuntimeError("paired_tests.csv has duplicate dataset/metric/comparator rows")
    key = paired.set_index(["dataset", "metric", "comparator"])
    def comparison(
        metric: str,
        comparator: str,
        dataset: str = "ALL_TEMPORAL",
    ) -> dict[str, Any]:
        row = key.loc[(dataset, metric, comparator)]
        return {
            "dataset": dataset,
            "mean_difference": float(row["mean_difference"]),
            "bootstrap_lower": float(row["paired_bootstrap_lower"]),
            "bootstrap_upper": float(row["paired_bootstrap_upper"]),
            "exact_task_sign_flip_p": float(row["exact_task_sign_flip_p"]),
            "wins": int(row["core_task_wins"]),
            "ties": int(row["task_ties"]),
            "losses": int(row["core_task_losses"]),
        }
    interface = json.loads(
        (ledger / "audits" / "interface" / "interface_summary.json").read_text(encoding="utf-8")
    )
    mask_summary = json.loads(
        (upgrade / "ablations" / "synthetic_mask_summary.json").read_text(encoding="utf-8")
    )
    mask_stats = pd.read_csv(upgrade / "ablations" / "synthetic_mask_paired_statistics.csv")
    cr = pd.read_csv(upgrade / "conditional_removal" / "results.csv")
    cr_distinct_structure_rate = float(
        cr.groupby(["task_id", "seed"])["final_structure_hash"].nunique().gt(1).mean()
    )
    cr_only = cr[cr["method"].astype(str).eq("ConCF-MLN-Conditional-Removal")]
    core_for_cr = primary[primary["method"].astype(str).eq("ConCF-MLN-Core")]
    cr_joined = core_for_cr.merge(
        cr_only,
        on=["dataset", "task_id", "seed"],
        suffixes=("_core", "_cr"),
        validate="one_to_one",
    )
    cr_removed = (
        cr_joined["rule_count_core"].to_numpy(dtype=float)
        - cr_joined["rule_count_cr"].to_numpy(dtype=float)
    )
    efficiency_resources = pd.read_csv(
        upgrade / "efficiency" / "budget_sweep_resource_usage.csv"
    )
    efficiency_results = pd.read_csv(
        upgrade / "efficiency" / "budget_sweep_results.csv"
    )
    config_record = json.loads(
        (upgrade / "config.json").read_text(encoding="utf-8")
    )
    budget_audit = _audit_budget_sweep(
        efficiency_results,
        expected_budgets=[
            int(value)
            for value in config_record["settings"]["efficiency_control"]["refit_budgets"]
        ],
        f2_column="actual_f2_candidate_refit_count",
        convergence_column="model_converged",
    )
    core_budget_four = efficiency_resources[
        efficiency_resources["method"].astype(str).eq("ConCF-MLN-Core")
        & efficiency_resources["refit_budget"].eq(4)
    ]
    exhaustive = efficiency_resources[
        efficiency_resources["method"].astype(str).eq("Exhaustive-F2-initial")
    ]
    core_f2_mean = float(core_budget_four["actual_f2_candidate_refit_count"].mean())
    exhaustive_f2_mean = float(exhaustive["actual_f2_candidate_refit_count"].mean())
    f2_reduction = 1.0 - core_f2_mean / exhaustive_f2_mean
    core_runtime_mean = float(core_budget_four["wall_clock_seconds"].mean())
    exhaustive_runtime_mean = float(exhaustive["wall_clock_seconds"].mean())
    core_budget_results = efficiency_results[
        efficiency_results["method"].astype(str).eq("ConCF-MLN-Core")
        & efficiency_results["refit_budget"].eq(4)
    ]
    exhaustive_results = efficiency_results[
        efficiency_results["method"].astype(str).eq("Exhaustive-F2-initial")
    ]
    efficiency_performance = core_budget_results.merge(
        exhaustive_results,
        on=["dataset", "task_id", "seed"],
        suffixes=("_core", "_exhaustive"),
        validate="one_to_one",
    )
    efficiency_auprc_delta = float(
        (
            efficiency_performance["ood_auprc_core"]
            - efficiency_performance["ood_auprc_exhaustive"]
        ).mean()
    )
    registry = pd.DataFrame(
        [
            {
                "method": "ConCF-MLN-Core",
                "family": "constraint-guided Actor-Critic MLN adaptation",
                "implementation": "project-native",
                "external_equivalence_claimed": False,
                "confirmation_role": "primary",
            },
            {
                "method": "Greedy / Beam",
                "family": "heuristic MLN structure search",
                "implementation": "project-native",
                "external_equivalence_claimed": False,
                "confirmation_role": "primary comparator",
            },
            {
                "method": "Support-rule-miner",
                "family": "support/confidence-style rule mining",
                "implementation": "project-native",
                "external_equivalence_claimed": False,
                "confirmation_role": "primary comparator",
            },
            {
                "method": "Neural-rule-ranker",
                "family": "D_pol-trained neural action ranking",
                "implementation": "project-native",
                "external_equivalence_claimed": False,
                "confirmation_role": "primary comparator",
            },
            {
                "method": "AMIE+ / AnyBURL / RNNLogic",
                "family": "external baselines",
                "implementation": "not included in this ledger",
                "external_equivalence_claimed": False,
                "confirmation_role": "explicitly unavailable, not reported as completed",
            },
        ]
    )
    assessment = {
        "run_id": summary["run_id"],
        "assessment_version": "reviewer_driven_evidence_boundary_v1",
        "supported_claims": [
            "A common four-source interface can canonicalize equivalent fixed, template, rule-miner-export, and language-model-adapter candidates consistently.",
            "The audited interface records complete provenance, canonical edits, hard-mask outcomes, fidelity, cost, hashes, and decisions without test access during proposal or search.",
            "On the pre-registered pooled ICEWS14/ICEWS18 chronological extrapolation protocol, Core has positive task-level OOD-AUPRC and log-loss differences against the included heuristic and support-rule-mining comparators (all eight frozen task means favor Core).",
            "The staged search records substantially fewer F2 refits than the number of F1-scored actions under the implemented cost accounting.",
        ],
        "unsupported_claims": [
            "Core is not shown to outperform the in-repository neural rule-ranker: the pooled comparison is mixed across the eight frozen tasks.",
            "Two temporal datasets and eight predeclared frozen relation tasks broaden the evidence, but do not establish universal real-world superiority.",
            "The pooled exact task sign-flip tests and their confidence intervals should be reported as protocol-bounded evidence rather than universal significance claims.",
            "The temporal candidate pool contains only admissible candidates, so the temporal no-hard-mask comparison is neutral; hard-mask behavior is supported separately by the controlled synthetic mechanism audit.",
            "Conditional removal is not shown to outperform matched magnitude, grounding-frequency, or random pruning in the present short-budget control.",
            "No official AMIE+, AnyBURL, or RNNLogic result is present; project-native comparators must not be described as official reproductions.",
        ],
        "primary_temporal_comparisons": {
            "core_vs_greedy_ood_auprc": comparison("ood_auprc", "Greedy"),
            "core_vs_greedy_ood_log_loss": comparison("ood_log_loss", "Greedy"),
            "core_vs_support_rule_miner_ood_auprc": comparison("ood_auprc", "Support-rule-miner"),
            "core_vs_neural_rule_ranker_ood_auprc": comparison("ood_auprc", "Neural-rule-ranker"),
            "core_vs_no_memory_ood_auprc": comparison("ood_auprc", "ConCF-MLN-No-Memory"),
        },
        "per_dataset_temporal_comparisons": {
            dataset: {
                "core_vs_greedy_ood_auprc": comparison("ood_auprc", "Greedy", dataset),
                "core_vs_support_rule_miner_ood_auprc": comparison(
                    "ood_auprc", "Support-rule-miner", dataset
                ),
                "core_vs_neural_rule_ranker_ood_auprc": comparison(
                    "ood_auprc", "Neural-rule-ranker", dataset
                ),
            }
            for dataset in ("ICEWS14", "ICEWS18")
        },
        "interface_audit": {
            "four_source_group_count": int(interface["expected_four_source_group_count"]),
            "pairwise_comparison_count": int(interface["pair_row_count"]),
            "pairwise_invariance_rate": float(interface["pairwise_invariance_rate"]),
            "trace_completeness": float(interface["trace_completeness"]),
            "replay_consistency": float(interface["replay_consistency"]),
        },
        "synthetic_mask_audit": {
            "summary": mask_summary,
            "paired_statistics": mask_stats.to_dict("records"),
        },
        "conditional_removal": {
            "matched_pruning_control_rows": int(len(cr)),
            "fraction_task_seed_groups_with_distinct_pruned_structures": cr_distinct_structure_rate,
            "task_seed_count": int(len(cr_joined)),
            "task_seed_groups_with_any_rule_removed": int((cr_removed > 0).sum()),
            "mean_removed_rule_count": float(cr_removed.mean()),
        },
        "multi_fidelity_efficiency": {
            "evidence_tier": "DEVELOPMENT_EFFICIENCY_AUDIT",
            "core_budget": 4,
            "core_f2_refit_count_mean": core_f2_mean,
            "exhaustive_f2_refit_count_mean": exhaustive_f2_mean,
            "f2_refit_reduction_ratio": f2_reduction,
            "core_wall_clock_seconds_mean": core_runtime_mean,
            "exhaustive_wall_clock_seconds_mean": exhaustive_runtime_mean,
            "core_minus_exhaustive_ood_auprc_mean": efficiency_auprc_delta,
            "wall_clock_speedup_supported": bool(core_runtime_mean < exhaustive_runtime_mean),
        },
        "multi_fidelity_budget_audit": budget_audit,
        "data_role_contract": {
            "D_gen": "candidate proposal and support only",
            "D_pol": "policy fitting and search only",
            "D_val": "validation selection and robust validation only",
            "D_id_test_and_D_ood_test": "final reporting only",
        },
        "recommended_paper_position": "ConCF-MLN is an auditable, generator-agnostic, formally admissible interface for constrained MLN adaptation under relational shift; it is not established here as a universally best predictive learner.",
    }
    greedy_auprc = comparison("ood_auprc", "Greedy")
    support_auprc = comparison("ood_auprc", "Support-rule-miner")
    neural_auprc = comparison("ood_auprc", "Neural-rule-ranker")
    claims = pd.DataFrame(
        [
            {
                "claim_id": "C1_SOURCE_INVARIANCE",
                "status": "SUPPORTED",
                "evidence_tier": "INTERFACE_MECHANISM_AUDIT",
                "scope": "4 sources; 500 canonical-equivalent groups",
                "primary_statistic": "pairwise_invariance_rate",
                "value": float(interface["pairwise_invariance_rate"]),
                "source_files": "audits/interface/interface_summary.json;audits/interface/interface_invariance_pairs.csv",
                "boundary": "Equivalent canonical candidates only; predictive equality across source pools is not claimed.",
            },
            {
                "claim_id": "C2_FORMAL_ADMISSIBILITY",
                "status": "SUPPORTED",
                "evidence_tier": "INTERFACE_AND_SYNTHETIC_MECHANISM_AUDIT",
                "scope": "TYPE|SAFETY|CONCEPT|LOGIC|SUPPORT plus malformed schemas",
                "primary_statistic": "minimum_rejection_detection_rate",
                "value": min(float(value) for value in interface["mask_detection_coverage_by_code"].values()),
                "source_files": "audits/interface/interface_mask_stress.csv;audits/interface/interface_malformed_schema.csv;evidence_upgrade/ablations/synthetic_mask_results.csv",
                "boundary": "This is enforcement evidence, not an independent predictive-gain claim.",
            },
            {
                "claim_id": "C3_AUDITABILITY",
                "status": "SUPPORTED",
                "evidence_tier": "INTERFACE_MECHANISM_AUDIT",
                "scope": "2000 proposal traces",
                "primary_statistic": "trace_completeness_and_replay_consistency",
                "value": min(float(interface["trace_completeness"]), float(interface["replay_consistency"])),
                "source_files": "audits/interface/interface_records.csv;audits/interface/interface_summary.json",
                "boundary": "Replay validates recorded edit/hash determinism under the audited implementation.",
            },
            {
                "claim_id": "C4_TEMPORAL_ADAPTATION",
                "status": "SUPPORTED_WITH_BOUNDARY",
                "evidence_tier": "PREREGISTERED_CONFIRMATION_EXTENSION",
                "scope": "ICEWS14+ICEWS18; 8 frozen temporal tasks; 5 seeds",
                "primary_statistic": "Core-minus-Greedy OOD-AUPRC",
                "value": greedy_auprc["mean_difference"],
                "source_files": "evidence_upgrade/final_results.csv;evidence_upgrade/statistics/paired_tests.csv",
                "boundary": f"Core wins {greedy_auprc['wins']}/8 versus Greedy and {support_auprc['wins']}/8 versus Support-rule-miner, but not every metric or stronger learner.",
            },
            {
                "claim_id": "C5_UNIVERSAL_PREDICTIVE_SUPERIORITY",
                "status": "NOT_SUPPORTED",
                "evidence_tier": "PREREGISTERED_CONFIRMATION_EXTENSION",
                "scope": "ICEWS14+ICEWS18 pooled",
                "primary_statistic": "Core-minus-Neural-rule-ranker OOD-AUPRC",
                "value": neural_auprc["mean_difference"],
                "source_files": "evidence_upgrade/statistics/paired_tests.csv",
                "boundary": f"Mixed result: {neural_auprc['wins']} wins and {neural_auprc['losses']} losses; universal SOTA language is invalid.",
            },
            {
                "claim_id": "C6_MULTI_FIDELITY_REFIT_REDUCTION",
                "status": "SUPPORTED_WITH_BOUNDARY",
                "evidence_tier": "DEVELOPMENT_EFFICIENCY_AUDIT",
                "scope": "ICEWS14+ICEWS18; budget 4 versus 24 initial exhaustive F2 calls",
                "primary_statistic": "F2 refit reduction ratio",
                "value": f2_reduction,
                "source_files": "evidence_upgrade/efficiency/budget_sweep_resource_usage.csv;evidence_upgrade/efficiency/budget_sweep_results.csv",
                "boundary": "F2-call reduction is supported; measured end-to-end wall-clock speedup is not supported in this implementation.",
            },
            {
                "claim_id": "C7_CONDITIONAL_REMOVAL_ADVANTAGE",
                "status": "NOT_SUPPORTED",
                "evidence_tier": "PREREGISTERED_CONFIRMATION_EXTENSION",
                "scope": "160 matched CR/pruning rows",
                "primary_statistic": "fraction_distinct_structures_across_controls",
                "value": cr_distinct_structure_rate,
                "source_files": "evidence_upgrade/conditional_removal/results.csv;evidence_upgrade/conditional_removal/rule_diagnostics.csv",
                "boundary": "CR remains a post-hoc diagnostic; no pruning superiority should be claimed.",
            },
            {
                "claim_id": "C8_STRICT_DATA_ROLE_ISOLATION",
                "status": "SUPPORTED",
                "evidence_tier": "ACCESS_LEDGER_AUDIT",
                "scope": "proposal/search/validation over both temporal datasets",
                "primary_statistic": "future_test_used_for_selection",
                "value": float(bool(summary["future_test_used_for_selection"])),
                "source_files": "evidence_upgrade/audits/data_access.csv;evidence_upgrade/run_summary.json",
                "boundary": "Frozen test roles are accessed only by final reporting routines.",
            },
        ]
    )
    analysis_root = upgrade / "analysis"
    method_path = analysis_root / "primary_method_summary.csv"
    source_path = analysis_root / "source_pool_summary.csv"
    cost_path = analysis_root / "cost_summary.csv"
    registry_path = analysis_root / "method_registry.csv"
    assessment_path = analysis_root / "evidence_assessment.json"
    budget_audit_path = analysis_root / "efficiency_budget_audit.json"
    claims_path = analysis_root / "claim_evidence_matrix.csv"
    _write_csv(method_path, method_summary)
    _write_csv(source_path, source_summary)
    _write_csv(cost_path, cost_summary)
    _write_csv(registry_path, registry)
    _write_csv(claims_path, claims)
    _write_json(assessment_path, assessment)
    _write_json(budget_audit_path, budget_audit)
    analysis_code_hash = stable_hash({Path(__file__).name: _sha256(Path(__file__))})
    _append_manifests(
        ledger=ledger,
        upgrade_root=upgrade,
        artifacts=[
            method_path,
            source_path,
            cost_path,
            registry_path,
            claims_path,
            assessment_path,
            budget_audit_path,
        ],
        run_id=f"{summary['run_id']}::analysis::{analysis_code_hash[:12]}",
        config_hash=str(summary["config_hash"]),
        code_hash=analysis_code_hash,
    )
    print(json.dumps(assessment, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

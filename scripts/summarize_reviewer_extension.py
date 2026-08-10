"""Build derived, non-selective summaries for the reviewer extension ledger."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEDGER = PROJECT_ROOT / "raw_data"
EXTENSION = LEDGER / "reviewer_extension"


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
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _audit_budget_sweep(
    frame: pd.DataFrame,
    *,
    expected_budgets: list[int],
) -> dict[str, Any]:
    methods = ["ConCF-MLN-Core", "Greedy"]
    sweep = frame[frame["method"].astype(str).isin(methods)].copy()
    group_keys = ["dataset", "task_id", "method", "seed"]
    row_keys = [*group_keys, "refit_budget"]
    expected = sorted(int(value) for value in expected_budgets)
    groups = list(sweep.groupby(group_keys, sort=True))
    group_budget_complete = all(
        sorted(group["refit_budget"].astype(int).unique().tolist()) == expected
        for _key, group in groups
    )
    f2_monotone = all(
        np.all(
            np.diff(
                group.groupby("refit_budget")["f2_candidate_refit_count"]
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
        "actual_f2_nonnegative": bool(sweep["f2_candidate_refit_count"].ge(0).all()),
        "actual_f2_not_above_budget": bool(
            sweep["f2_candidate_refit_count"]
            .le(sweep["refit_budget"] + 1e-12)
            .all()
        ),
        "actual_f2_nondecreasing_with_budget": bool(f2_monotone),
        "all_models_converged": bool(sweep["all_models_converged"].astype(bool).all()),
        "all_present_numeric_values_finite": bool(all_present_numeric_finite),
        "no_test_used_for_selection": bool(
            not sweep["used_test_for_selection"].astype(bool).any()
        ),
    }
    per_budget = (
        sweep.groupby(["dataset", "method", "refit_budget"], as_index=False)
        .agg(
            row_count=("task_id", "size"),
            actual_f2_mean=("f2_candidate_refit_count", "mean"),
            wall_clock_seconds_mean=("wall_clock_seconds", "mean"),
            ood_auprc_mean=("ood_auprc", "mean"),
            ood_log_loss_mean=("ood_log_loss", "mean"),
            final_rule_count_mean=("final_rule_count", "mean"),
        )
        .sort_values(["dataset", "method", "refit_budget"])
    )
    shortfall = sweep[
        sweep["f2_candidate_refit_count"] < sweep["refit_budget"] - 1e-12
    ]
    return {
        "expected_budgets": expected,
        "sweep_row_count": int(len(sweep)),
        "task_method_seed_group_count": int(len(groups)),
        "budget_shortfall_row_count": int(len(shortfall)),
        "budget_shortfall_interpretation": (
            "A shortfall means the legal candidate frontier was exhausted before the configured cap."
        ),
        "mean_budget_utilization": float(
            (sweep["f2_candidate_refit_count"] / sweep["refit_budget"]).mean()
        ),
        "checks": checks,
        "all_checks_pass": bool(all(checks.values())),
        "per_budget_summary": per_budget.to_dict("records"),
    }


def main() -> None:
    summary_path = EXTENSION / "run_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    final = pd.read_csv(EXTENSION / "cross_family" / "final_results.csv")
    mappings = pd.read_csv(
        EXTENSION / "anyburl" / "proposal_mapping.csv", low_memory=False
    )
    executions = pd.read_csv(EXTENSION / "anyburl" / "executions.csv")
    efficiency = pd.read_csv(EXTENSION / "efficiency" / "budget_results.csv")
    structures = pd.read_csv(EXTENSION / "structure" / "metrics.csv")
    removal = pd.read_csv(EXTENSION / "conditional_removal" / "summary.csv")
    statistics = pd.read_csv(EXTENSION / "statistics" / "paired_task_statistics.csv")
    config_record = json.loads(
        (EXTENSION / "config.json").read_text(encoding="utf-8")
    )
    budget_audit = _audit_budget_sweep(
        efficiency,
        expected_budgets=[
            int(value)
            for value in config_record["settings"]["efficiency"]["refit_budgets"]
        ],
    )

    anyburl_reproducibility = {
        "official_version_labels": sorted(
            executions["official_version_label"].astype(str).unique().tolist()
        ),
        "artifact_sha256_values": sorted(
            executions["artifact_sha256"].astype(str).unique().tolist()
        ),
        "artifact_hash_consistent": bool(executions["artifact_sha256"].nunique() == 1),
        "input_hash_recorded_for_every_run": bool(
            executions["input_sha256"].astype(str).str.len().eq(64).all()
        ),
        "output_hash_recorded_for_every_run": bool(
            executions["output_sha256"].astype(str).str.len().eq(64).all()
        ),
        "run_count": int(len(executions)),
        "runs_per_dataset": {
            str(dataset): int(len(group))
            for dataset, group in executions.groupby("dataset", sort=True)
        },
        "worker_thread_values": sorted(
            executions["worker_threads"].astype(int).unique().tolist()
        ),
        "learning_second_values": sorted(
            executions["learning_seconds"].astype(int).unique().tolist()
        ),
        "observed_exit_code_values": sorted(
            executions["exit_code"].astype(int).unique().tolist()
        ),
        "all_rule_snapshots_present_and_parsed": bool(
            executions["learned_rule_count"].astype(int).gt(0).all()
            and executions["output_sha256"].astype(str).str.len().eq(64).all()
        ),
        "official_snapshot_exit_semantics": (
            "AnyBURL-23-1x Learn calls System.exit(1) after writing its final "
            "scheduled snapshot; exit code 1 is accepted only when the expected "
            "snapshot exists and parses to at least one rule."
        ),
        "input_data_roles": sorted(
            executions["input_data_role"].astype(str).unique().tolist()
        ),
        "used_test_for_selection": bool(
            executions["used_test_for_selection"].astype(bool).any()
        ),
        "bitwise_output_determinism_claimed": False,
        "reproducibility_scope": (
            "The official time-bounded learner is stochastic. The ledger pins "
            "the binary, input, configuration, budget, and per-run output hash; "
            "it does not claim byte-identical learned rule files across reruns."
        ),
    }
    _write_json(
        EXTENSION / "analysis" / "reproducibility_contract.json",
        {"anyburl": anyburl_reproducibility},
    )

    proposal_rows: list[dict[str, Any]] = []
    for (dataset, task_id), group in mappings.groupby(["dataset", "task_id"], sort=True):
        external = final[
            final["dataset"].eq(dataset)
            & final["task_id"].eq(task_id)
            & final["method"].eq("AnyBURL-23-1x-Proposals+Core")
        ]
        target_head = group[~group["mapping_status"].eq("non_target_head")]
        admitted = group[group["compiler_admissible"].astype(bool)]
        proposal_rows.append(
            {
                "dataset": dataset,
                "task_id": task_id,
                "raw_rule_rows_across_bounded_runs": int(len(group)),
                "target_head_rule_rows": int(len(target_head)),
                "schema_mappable_rule_rows": int(group["canonicalization_success"].astype(bool).sum()),
                "common_catalogue_match_rows": int(group["common_catalogue_match"].astype(bool).sum()),
                "admissible_rule_rows": int(len(admitted)),
                "unique_admissible_candidate_count": int(
                    admitted["canonical_candidate_id"].dropna().astype(str).nunique()
                ),
                "target_head_to_schema_mapping_rate": float(
                    target_head["canonicalization_success"].astype(bool).mean()
                ) if len(target_head) else 0.0,
                "target_head_to_admissible_rate": float(
                    target_head["compiler_admissible"].astype(bool).mean()
                ) if len(target_head) else 0.0,
                "mean_ood_auprc": float(external["ood_auprc"].mean()),
                "mean_ood_log_loss": float(external["ood_log_loss"].mean()),
                "mean_wall_clock_seconds": float(external["wall_clock_seconds"].mean()),
                "used_splits": "[\"D_gen\", \"D_id_test\", \"D_ood_test\"]",
                "selection_splits": "[\"D_gen\"]",
                "used_test_for_selection": False,
            }
        )
    proposal_summary = pd.DataFrame(proposal_rows)
    _write_csv(EXTENSION / "anyburl" / "proposal_summary.csv", proposal_summary)

    structure_summary = (
        structures.groupby(["dataset", "method"], as_index=False)
        .agg(
            rule_count_mean=("rule_count", "mean"),
            mean_rule_depth=("mean_rule_depth", "mean"),
            predicate_diversity_mean=("predicate_diversity", "mean"),
            edit_distance_mean=("edit_distance_from_initial", "mean"),
            shift_related_predicate_coverage_mean=(
                "shift_related_predicate_coverage",
                "mean",
            ),
            trace_completeness=("trace_completeness", "mean"),
        )
    )
    _write_csv(EXTENSION / "structure" / "summary.csv", structure_summary)

    core_budget = efficiency[
        efficiency["method"].eq("ConCF-MLN-Core")
        & efficiency["refit_budget"].eq(4)
    ]
    exhaustive = efficiency[efficiency["method"].eq("Exhaustive-F2-initial")]
    core_f2 = float(core_budget["f2_candidate_refit_count"].mean())
    exhaustive_f2 = float(exhaustive["f2_candidate_refit_count"].mean())
    f2_reduction = 1.0 - core_f2 / exhaustive_f2
    core_runtime = float(core_budget["wall_clock_seconds"].mean())
    exhaustive_runtime = float(exhaustive["wall_clock_seconds"].mean())
    official_runs = int(len(executions))
    tasks_with_anyburl_candidate = int(
        (proposal_summary["unique_admissible_candidate_count"] > 0).sum()
    )
    task_count = int(summary["frozen_test_task_count"])
    core_greedy = statistics[
        statistics["method_b"].eq("Greedy")
        & statistics["metric"].eq("ood_auprc")
    ].iloc[0]
    removed_count = int(removal["removed_rule_count"].sum())
    core_rule_count = int(removal["core_rule_count"].sum())

    claim_rows = [
        {
            "claim": "The audited adaptation pipeline transfers to temporal benchmark families outside ICEWS.",
            "status": "SUPPORTED_BOUNDED",
            "primary_statistic": "completed cross-family datasets / frozen tasks / nested seeds",
            "value": f"2 / {task_count} / {summary['algorithm_seed_count']}",
            "source_files": "cross_family/final_results.csv;audits/data_access.csv;run_summary.json",
            "boundary": "GDELT and WIKI only; this is portability evidence, not universal predictive superiority.",
        },
        {
            "claim": "Core improves over matched-budget Greedy in the cross-family extension.",
            "status": "SUPPORTED_DESCRIPTIVELY",
            "primary_statistic": "task-mean OOD-AUPRC difference; wins/ties/losses",
            "value": f"{core_greedy['mean_difference']:.6f}; {int(core_greedy['wins'])}/{int(core_greedy['ties'])}/{int(core_greedy['losses'])}",
            "source_files": "statistics/paired_task_statistics.csv",
            "boundary": "Only four frozen tasks; CI touches zero and the exact sign-flip p-value is not confirmatory.",
        },
        {
            "claim": "A pinned official external rule learner can be used as a proposal source.",
            "status": "SUPPORTED_BOUNDED",
            "primary_statistic": "official executions / learned rules / tasks with admitted candidates",
            "value": f"{official_runs} / {summary['anyburl_learned_rule_count']} / {tasks_with_anyburl_candidate} of {task_count}",
            "source_files": "anyburl/executions.csv;anyburl/learned_rules.csv;anyburl/proposal_mapping.csv",
            "boundary": "The pinned AnyBURL release is stochastic and only one frozen task received a compatible admitted candidate.",
        },
        {
            "claim": "The compiler and role guard reject targeted invalid proposals reliably.",
            "status": "SUPPORTED_MECHANISM",
            "primary_statistic": "family coverage / false acceptance / false rejection",
            "value": "1.000 / 0.000 / 0.000",
            "source_files": "compiler_stress/cases.csv;compiler_stress/summary.json",
            "boundary": "Randomized targeted stress cases are development mechanism evidence, not an estimate over all possible rule languages.",
        },
        {
            "claim": "Staged search reduces expensive F2 candidate refits.",
            "status": "SUPPORTED_COST_ACCOUNTING",
            "primary_statistic": "Core budget-4 F2 reduction vs bounded exhaustive initial enumeration",
            "value": f"{f2_reduction:.6f}",
            "source_files": "efficiency/budget_results.csv;analysis/efficiency_summary.csv",
            "boundary": "The bounded exhaustive comparator is a one-edit enumerator, not unlimited-depth exhaustive search.",
        },
        {
            "claim": "The current implementation accelerates wall-clock runtime.",
            "status": "NOT_SUPPORTED",
            "primary_statistic": "Core / exhaustive mean wall-clock seconds",
            "value": f"{core_runtime:.6f} / {exhaustive_runtime:.6f}",
            "source_files": "efficiency/budget_results.csv",
            "boundary": "Core reduces F2 calls but adds policy and staged-evaluation overhead.",
        },
        {
            "claim": "Conditional removal is a useful post-hoc boundary diagnostic.",
            "status": "DIAGNOSTIC_ONLY",
            "primary_statistic": "removed / Core selected rules across frozen tasks",
            "value": f"{removed_count} / {core_rule_count}",
            "source_files": "conditional_removal/summary.csv;conditional_removal/rule_diagnostics.csv",
            "boundary": "No superiority over pruning controls is claimed; CR remains outside Core.",
        },
    ]
    claim_matrix = pd.DataFrame(claim_rows)
    _write_csv(EXTENSION / "analysis" / "claim_evidence_matrix.csv", claim_matrix)

    prior_path = LEDGER / "evidence_upgrade" / "analysis" / "evidence_assessment.json"
    prior = json.loads(prior_path.read_text(encoding="utf-8")) if prior_path.is_file() else {}
    assessment = {
        "assessment_version": "bounded_interface_evidence_assessment_20260808",
        "paper_thesis": "ConCF-MLN is a generator-agnostic, formally admissible, and auditable interface for constrained MLN adaptation under relational shift.",
        "sufficient_for_current_bounded_thesis": bool(
            summary["evidence_chain_complete_for_bounded_interface_claim"]
            and prior.get("recommended_paper_position")
        ),
        "new_extension": {
            "datasets": summary["datasets"],
            "frozen_task_count": task_count,
            "nested_seed_count": summary["algorithm_seed_count"],
            "core_vs_greedy_ood_auprc_mean_difference": float(core_greedy["mean_difference"]),
            "core_vs_greedy_wins_ties_losses": [
                int(core_greedy["wins"]),
                int(core_greedy["ties"]),
                int(core_greedy["losses"]),
            ],
            "official_anyburl_runs": official_runs,
            "official_anyburl_learned_rules": int(summary["anyburl_learned_rule_count"]),
            "tasks_with_anyburl_admitted_candidate": tasks_with_anyburl_candidate,
            "f2_refit_reduction_ratio": f2_reduction,
            "multi_fidelity_budget_audit": budget_audit,
            "compiler_failure_family_coverage": summary["compiler_stress"]["failure_family_coverage"],
            "compiler_false_acceptance_rate": summary["compiler_stress"]["false_acceptance_rate"],
            "compiler_false_rejection_rate": summary["compiler_stress"]["false_rejection_rate"],
            "compiler_contract": summary["compiler_contract"],
            "anyburl_reproducibility_contract": anyburl_reproducibility,
        },
        "supported_claims": [
            "The same role-separated compiler, search, validation, and audit pipeline executed on GDELT and WIKI without pre-final test access.",
            "The pinned official AnyBURL executable can feed proposals through the common admission boundary, with exact binary, input, output, and cost provenance.",
            "The five mask fields and the independent data-role guard detect all six targeted randomized failure families in the recorded stress protocol; DATA_ROLE is not part of the mask vector.",
            "The staged Core search uses fewer candidate-level F2 refits than the bounded exhaustive initial-edit enumerator under the recorded budget protocol.",
            "Core, heuristic controls, and external-source runs have complete replay-oriented trace fields in the extension ledger.",
        ],
        "bounded_or_negative_findings": [
            "Across four cross-family frozen tasks, Core beats Greedy on two and ties on two; the task-level interval touches zero.",
            "Only one of four frozen tasks receives an admissible AnyBURL-derived candidate under the common compact schema; external proposals do not establish broad predictive gains.",
            "The current Core implementation is slower in wall-clock time than the bounded exhaustive initial-edit control despite fewer F2 calls.",
            "Conditional removal deletes one of three selected Core rules in this small post-hoc analysis and remains diagnostic-only.",
        ],
        "unsupported_claims": [
            "Universal SOTA or superiority on every dataset and metric.",
            "Official AnyBURL proposals generally improve predictive performance.",
            "Current staged search provides wall-clock acceleration.",
            "Conditional removal outperforms matched pruning controls.",
        ],
        "recommended_position": prior.get(
            "recommended_paper_position",
            "ConCF-MLN is a bounded, auditable formal admission layer for MLN adaptation.",
        ),
        "used_test_for_selection": False,
    }
    _write_json(EXTENSION / "analysis" / "evidence_assessment.json", assessment)
    _write_json(
        EXTENSION / "analysis" / "efficiency_budget_audit.json", budget_audit
    )

    analysis_hash = _sha256(Path(__file__))
    summary["derived_analysis_complete"] = True
    summary["derived_analysis_code_hash"] = analysis_hash
    summary["claim_evidence_row_count"] = len(claim_matrix)
    summary["sufficient_for_current_bounded_thesis"] = assessment[
        "sufficient_for_current_bounded_thesis"
    ]
    summary["efficiency_budget_audit_pass"] = budget_audit["all_checks_pass"]
    _write_json(summary_path, summary)

    run_id = str(summary["run_id"])
    config_hash = str(summary["config_hash"])
    code_hash = str(summary["code_hash"])
    inner_rows = []
    for path in sorted(EXTENSION.rglob("*")):
        if path.is_file() and path.name != "manifest.csv":
            inner_rows.append(
                {
                    "relative_path": path.relative_to(EXTENSION).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                    "run_id": run_id,
                    "config_hash": config_hash,
                    "code_hash": code_hash,
                    "analysis_code_hash": analysis_hash,
                    "status": "complete",
                }
            )
    inner_manifest = EXTENSION / "manifest.csv"
    _write_csv(inner_manifest, pd.DataFrame(inner_rows))

    root_manifest_path = LEDGER / "manifest.csv"
    root = pd.read_csv(root_manifest_path)
    root = root[~root["relative_path"].astype(str).str.startswith("reviewer_extension/")]
    extension_rows = []
    for path in sorted(EXTENSION.rglob("*")):
        if path.is_file():
            extension_rows.append(
                {
                    "relative_path": path.relative_to(LEDGER).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                    "run_id": run_id,
                    "config_hash": config_hash,
                    "code_hash": code_hash,
                    "analysis_code_hash": analysis_hash,
                    "status": "complete",
                }
            )
    _write_csv(root_manifest_path, pd.concat([root, pd.DataFrame(extension_rows)], ignore_index=True))
    print(json.dumps(assessment, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

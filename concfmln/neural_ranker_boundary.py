"""Post-hoc, non-selective analysis of the project-native neural ranker.

The analysis explains the observed mixed result through recorded optimization
scope and trajectory differences.  It does not alter training, rerun models,
or claim that either method dominates the other.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .official_tlogic import _ledger_manifest, _refresh_root_manifest, _sha256, _write_csv, _write_json
from .rigorous_world import stable_hash


CORE = "ConCF-MLN-Core"
NEURAL = "Neural-rule-ranker"


def _finite(frame: pd.DataFrame) -> bool:
    values = frame.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    return bool(np.isfinite(values).all()) if values.size else True


def _module_hash(root: Path) -> str:
    files = [
        Path(__file__),
        root / "concfmln" / "rigorous_actor_critic.py",
        root / "concfmln" / "rigorous_baselines.py",
        root / "concfmln" / "evidence_upgrade.py",
    ]
    return stable_hash({path.name: _sha256(path) for path in files})


def _bool(values: pd.Series) -> pd.Series:
    return values.astype(str).str.lower().isin({"true", "1", "yes"})


def run_neural_ranker_boundary(
    *,
    project_root: str | Path,
    ledger_root: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    ledger = Path(ledger_root).resolve()
    evidence = ledger / "evidence_upgrade"
    final_path = evidence / "final_results.csv"
    if not final_path.is_file():
        raise FileNotFoundError("The evidence_upgrade ledger is required for neural-ranker analysis")
    final = pd.read_csv(final_path)
    primary = final[final["variant"].astype(str).eq("primary")].copy()
    primary["seed"] = primary["seed"].astype(int)
    core = primary[primary["method"].eq(CORE)].copy()
    neural = primary[primary["method"].eq(NEURAL)].copy()
    key = ["dataset", "task_id", "seed"]
    if core.duplicated(key).any() or neural.duplicated(key).any():
        raise ValueError("Primary results have duplicate Core/Neural pairing keys")
    pairs = core.merge(neural, on=key, suffixes=("_core", "_neural"), validate="one_to_one")
    if pairs.empty:
        raise ValueError("No Core/Neural primary pairs were found")
    for metric in ("ood_auprc", "ood_log_loss", "ood_mrr", "id_auprc", "id_log_loss", "rule_count", "complexity"):
        pairs[f"core_minus_neural_{metric}"] = (
            pd.to_numeric(pairs[f"{metric}_core"], errors="raise")
            - pd.to_numeric(pairs[f"{metric}_neural"], errors="raise")
        )
    pairs["ood_auprc_winner"] = np.select(
        [pairs["core_minus_neural_ood_auprc"] > 0.0, pairs["core_minus_neural_ood_auprc"] < 0.0],
        ["Core", "Neural-rule-ranker"],
        default="tie",
    )
    pairs["ood_mrr_winner"] = np.select(
        [pairs["core_minus_neural_ood_mrr"] > 0.0, pairs["core_minus_neural_ood_mrr"] < 0.0],
        ["Core", "Neural-rule-ranker"],
        default="tie",
    )
    pairs["used_test_for_selection"] = False

    actor_steps = pd.read_csv(evidence / "search" / "actor_critic_steps.csv")
    baseline_steps = pd.read_csv(evidence / "search" / "baseline_steps.csv")
    final_runs = set(primary["run_id"].astype(str))
    actor_final = actor_steps[
        actor_steps["run_id"].astype(str).isin(final_runs)
        & actor_steps["method"].astype(str).eq(CORE)
    ].copy()
    neural_final = baseline_steps[
        baseline_steps["run_id"].astype(str).isin(final_runs)
        & baseline_steps["method"].astype(str).eq(NEURAL)
    ].copy()
    actions = pd.concat(
        [
            actor_final.assign(method_family=CORE),
            neural_final.assign(method_family=NEURAL),
        ],
        ignore_index=True,
        sort=False,
    )
    if actions.empty:
        raise ValueError("Final Core/Neural action traces are absent")
    actions["accepted_bool"] = _bool(actions["accepted"])
    actions["reward"] = pd.to_numeric(actions["reward"], errors="coerce")
    actions["action_cost"] = pd.to_numeric(actions["action_cost"], errors="coerce")
    action_profile = (
        actions.groupby(["method_family", "action_type"], as_index=False)
        .agg(
            trace_step_count=("action_id", "size"),
            accepted_step_count=("accepted_bool", "sum"),
            acceptance_rate=("accepted_bool", "mean"),
            mean_recorded_reward=("reward", "mean"),
            mean_action_cost=("action_cost", "mean"),
            mean_valid_action_count=("valid_action_count", "mean"),
        )
        .sort_values(["method_family", "action_type"])
    )
    per_run = (
        actions.groupby(["method_family", "dataset", "task_id", "seed"], as_index=False)
        .agg(
            search_step_count=("action_id", "size"),
            accepted_edit_count=("accepted_bool", "sum"),
            mean_reward=("reward", "mean"),
            cumulative_reward=("reward", "sum"),
            action_type_count=("action_type", "nunique"),
        )
        .sort_values(["method_family", "dataset", "task_id", "seed"])
    )
    training = pd.read_csv(evidence / "training" / "summary.csv")
    training_scope = training[training["method"].isin([CORE, NEURAL])].copy()
    training_scope["optimization_scope"] = np.where(
        training_scope["method"].eq(CORE),
        "multi-step policy-gradient search with environment-scoped memory",
        "one-step supervised D_pol action-reward regression",
    )
    training_scope["selection_role"] = "D_pol; validation-role structure choice is separate"
    training_scope["used_test_for_selection"] = False

    summary_rows: list[dict[str, Any]] = []
    for metric in ("ood_auprc", "ood_log_loss", "ood_mrr", "id_auprc", "id_log_loss", "rule_count", "complexity"):
        difference = pd.to_numeric(pairs[f"core_minus_neural_{metric}"], errors="raise")
        summary_rows.append(
            {
                "metric": metric,
                "pair_count": int(len(difference)),
                "core_minus_neural_mean": float(difference.mean()),
                "core_win_count": int((difference > 0.0).sum()),
                "neural_win_count": int((difference < 0.0).sum()),
                "tie_count": int((difference == 0.0).sum()),
                "interpretation": (
                    "positive favors lower Core loss" if metric.endswith("log_loss") else "positive favors larger Core value"
                ),
                "used_test_for_selection": False,
            }
        )
    code_hash = _module_hash(root)
    source_summary = json.loads((evidence / "run_summary.json").read_text(encoding="utf-8"))
    config_hash = stable_hash(
        {
            "source_run_id": source_summary["run_id"],
            "source_config_hash": source_summary["config_hash"],
            "analysis_protocol": "neural_ranker_boundary_v1",
        }
    )
    run_id = f"neural_ranker_boundary_{config_hash[:12]}"
    staging = root / "tmp" / "neural_ranker_boundary_staging" / config_hash[:16]
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    _write_csv(staging / "comparison_pairs.csv", pairs.to_dict("records"))
    _write_csv(staging / "summary.csv", summary_rows)
    _write_csv(staging / "action_profiles.csv", action_profile.to_dict("records"))
    _write_csv(staging / "per_run_trajectories.csv", per_run.to_dict("records"))
    _write_csv(staging / "training_scope.csv", training_scope.to_dict("records"))
    note = "\n".join(
        [
            "# Neural-ranker Boundary Analysis",
            "",
            "This post-hoc analysis uses already reported primary rows only. It is not a new model-selection stage.",
            "The project-native Neural-rule-ranker is a small D_pol-trained supervised action scorer, not an official reproduction of RNNLogic, AnyBURL, or another external neural rule learner.",
            "Core consumes admitted edits through multi-step policy-guided search, environment-scoped memory, and validation-role structure selection. The neural ranker predicts one-step D_pol rewards over the shared feature representation. These are distinct optimization scopes, so mixed endpoint results are recorded as a boundary rather than converted into a universal superiority claim.",
            "All test access in the source ledger remains final-report-only; this analysis is descriptive and does not feed results back into training or selection.",
        ]
    )
    (staging / "interpretation.md").write_text(note + "\n", encoding="utf-8")
    audit = pd.read_csv(evidence / "audits" / "data_access.csv")
    invalid_test_access = audit[_bool(audit["test_access"]) & audit["purpose"].astype(str).ne("final_report")]
    summary = {
        "run_id": run_id,
        "protocol_version": "neural_ranker_boundary_v1",
        "source_run_id": source_summary["run_id"],
        "source_config_hash": source_summary["config_hash"],
        "config_hash": config_hash,
        "code_hash": code_hash,
        "pair_count": int(len(pairs)),
        "core_ood_auprc_win_count": int((pairs["core_minus_neural_ood_auprc"] > 0.0).sum()),
        "neural_ood_auprc_win_count": int((pairs["core_minus_neural_ood_auprc"] < 0.0).sum()),
        "mixed_ood_auprc_result": bool((pairs["core_minus_neural_ood_auprc"] > 0.0).any() and (pairs["core_minus_neural_ood_auprc"] < 0.0).any()),
        "test_selection_access_count": int(len(invalid_test_access)),
        "all_numeric_finite": all(_finite(frame) for frame in (pairs, action_profile, per_run, training_scope)),
        "descriptive_only": True,
        "all_checks_pass": bool(
            len(pairs) > 0
            and not invalid_test_access.shape[0]
            and all(_finite(frame) for frame in (pairs, action_profile, per_run, training_scope))
        ),
    }
    _write_json(staging / "run_summary.json", summary)
    manifest_rows = _ledger_manifest(staging, run_id=run_id, config_hash=config_hash, code_hash=code_hash)
    _write_csv(staging / "manifest.csv", manifest_rows)
    if not summary["all_checks_pass"]:
        raise RuntimeError(f"Neural-ranker analysis checks failed: {summary}")
    ledger.mkdir(parents=True, exist_ok=True)
    destination = ledger / "neural_ranker_boundary"
    backup = root / "tmp" / "neural_ranker_boundary_previous" / config_hash[:16]
    if backup.exists():
        shutil.rmtree(backup)
    if destination.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        destination.replace(backup)
    staging.replace(destination)
    if backup.exists():
        shutil.rmtree(backup)
    _refresh_root_manifest(ledger, ledger_name="neural_ranker_boundary", rows=manifest_rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--ledger", type=Path, default=root / "raw_data")
    args = parser.parse_args()
    print(json.dumps(run_neural_ranker_boundary(project_root=root, ledger_root=args.ledger), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

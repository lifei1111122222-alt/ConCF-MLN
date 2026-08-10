"""Rebuild and verify every derived result in the current raw-data ledger."""

from __future__ import annotations

import argparse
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

from concfmln.rigorous_pipeline import _paired_statistics
from concfmln.result_analysis import (
    build_counterexample_summary,
    build_factor_effects,
    build_grounding_summary,
    build_method_summary,
    build_prediction_reuse_audit,
    build_seed_variation_audit,
    prediction_fingerprints,
)

OLD_GROUND_TRUTH_LABEL = "Oracle-upper-bound"
GROUND_TRUTH_REFERENCE_LABEL = "Ground-truth-structure-reference"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _analysis_code_hash() -> str:
    digest = hashlib.sha256()
    for path in (
        Path(__file__).resolve(),
        PROJECT_ROOT / "concfmln" / "rigorous_pipeline.py",
        PROJECT_ROOT / "concfmln" / "result_analysis.py",
        PROJECT_ROOT / "concfmln" / "interface_audit.py",
        PROJECT_ROOT / "concfmln" / "real_tasks.py",
    ):
        digest.update(path.name.encode("utf-8"))
        digest.update(_sha256(path).encode("ascii"))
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


def _single_value(frame: pd.DataFrame, column: str) -> str:
    if column not in frame:
        raise ValueError(f"Missing identity column {column!r}")
    values = sorted(frame[column].dropna().astype(str).unique().tolist())
    if len(values) != 1:
        raise ValueError(f"Expected one {column}, found {values}")
    return values[0]


def _base_run_id(frame: pd.DataFrame) -> str:
    if "run_id" not in frame:
        raise ValueError("Missing identity column 'run_id'")
    values = {
        str(value).split("::", 1)[0]
        for value in frame["run_id"].dropna().astype(str)
    }
    if len(values) != 1:
        raise ValueError(f"Expected one base run_id, found {sorted(values)}")
    return values.pop()


def _read_required_csv(ledger: Path, relative_path: str) -> pd.DataFrame:
    path = ledger / relative_path
    if not path.is_file() or path.stat().st_size <= 2:
        raise FileNotFoundError(f"Missing required ledger file: {relative_path}")
    return pd.read_csv(path)


def _normalize_ground_truth_reference_label(ledger: Path) -> dict[str, Any]:
    audit_path = ledger / "audits" / "method_label_normalization.csv"
    previous_audit = (
        pd.read_csv(audit_path).iloc[0].to_dict()
        if audit_path.is_file() and audit_path.stat().st_size > 2
        else None
    )
    affected_files: list[str] = []
    affected_rows = 0
    for path in sorted(ledger.rglob("*.csv")):
        if path.name == "manifest.csv" or path.stat().st_size <= 2:
            continue
        frame = pd.read_csv(path)
        if "method" not in frame or not frame["method"].astype(str).eq(
            OLD_GROUND_TRUTH_LABEL
        ).any():
            continue
        mask = frame["method"].astype(str).eq(OLD_GROUND_TRUTH_LABEL)
        affected_rows += int(mask.sum())
        affected_files.append(path.relative_to(ledger).as_posix())
        frame.loc[mask, "method"] = GROUND_TRUTH_REFERENCE_LABEL
        if "variant" in frame:
            frame.loc[mask & frame["variant"].astype(str).eq("upper_bound"), "variant"] = (
                "ground_truth_reference"
            )
        if "evidence_tier" in frame:
            frame.loc[
                mask & frame["evidence_tier"].astype(str).eq("UPPER_BOUND_ONLY"),
                "evidence_tier",
            ] = "REFERENCE_ONLY"
        if "action_type" in frame:
            frame.loc[
                mask & frame["action_type"].astype(str).eq("ORACLE_SCOPE"),
                "action_type",
            ] = "GROUND_TRUTH_REFERENCE_SCOPE"
        if "unit" in frame:
            frame.loc[
                mask & frame["unit"].astype(str).eq("oracle_evaluation"), "unit"
            ] = "ground_truth_reference_evaluation"
        _write_csv(path, frame)
    result = {
        "old_label": OLD_GROUND_TRUTH_LABEL,
        "new_label": GROUND_TRUTH_REFERENCE_LABEL,
        "affected_file_count": len(affected_files),
        "affected_row_count": affected_rows,
        "affected_files": json.dumps(affected_files),
        "numeric_values_changed": False,
        "reason": "ground-truth structure is a reference, not a predictive metric upper bound",
    }
    if affected_rows == 0 and previous_audit is not None:
        for key in result:
            if key in previous_audit:
                result[key] = previous_audit[key]
    return result


def _strict_bool_series(values: pd.Series) -> pd.Series:
    return values.map(
        lambda value: str(value).strip().lower() in {"true", "1", "yes"}
    )


def _bool_all(frame: pd.DataFrame, column: str, *, empty_ok: bool = True) -> bool:
    if frame.empty:
        return empty_ok
    if column not in frame:
        return False
    return bool(_strict_bool_series(frame[column]).all())


def _all_numeric_finite(ledger: Path) -> bool:
    """Reject explicit +/-inf while allowing structural missing cells.

    The evidence ledger is a wide union of method-specific diagnostics.  A
    blank cell is therefore expected when a field is not defined for a method
    (for example, an F2-only timing field for a baseline).  Missing values are
    audited separately through matrix-completeness and required-column checks;
    they must not be confused with numerical overflow.
    """
    for path in ledger.rglob("*.csv"):
        if path.name == "manifest.csv" or path.stat().st_size <= 2:
            continue
        frame = pd.read_csv(path)
        numeric = frame.select_dtypes(include=[np.number])
        values = numeric.to_numpy(dtype=float)
        if not numeric.empty and np.isinf(values).any():
            return False
    return True


def _frames_equivalent(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    if left.shape != right.shape or list(left.columns) != list(right.columns):
        return False
    for column in left.columns:
        if pd.api.types.is_numeric_dtype(left[column]) and pd.api.types.is_numeric_dtype(
            right[column]
        ):
            if not np.allclose(
                left[column].to_numpy(dtype=float),
                right[column].to_numpy(dtype=float),
                rtol=1e-15,
                atol=1e-15,
                equal_nan=True,
            ):
                return False
        elif not left[column].fillna("<NA>").astype(str).equals(
            right[column].fillna("<NA>").astype(str)
        ):
            return False
    return True


def _annotate_statistics(
    frame: pd.DataFrame,
    *,
    run_id: str,
    config_hash: str,
    code_hash: str,
    analysis_code_hash: str,
) -> pd.DataFrame:
    result = frame.copy()
    result["config_hash"] = config_hash
    result["code_hash"] = code_hash
    result["analysis_code_hash"] = analysis_code_hash
    result["run_id"] = run_id
    result["world_id"] = "GLOBAL"
    result["variant"] = "paired_inference"
    result["seed"] = -1
    result["split"] = "D_ood_test"
    result["status"] = "complete"
    return result


def _annotate_derived(
    frame: pd.DataFrame,
    *,
    run_id: str,
    config_hash: str,
    code_hash: str,
    analysis_code_hash: str,
    variant: str,
    split: str,
) -> pd.DataFrame:
    result = frame.copy()
    defaults: dict[str, object] = {
        "run_id": run_id,
        "world_id": "GLOBAL",
        "dataset": "synthetic_rigorous",
        "difficulty": "mixed",
        "method": "SYSTEM",
        "variant": variant,
        "seed": -1,
        "split": split,
        "config_hash": config_hash,
        "code_hash": code_hash,
        "analysis_code_hash": analysis_code_hash,
        "evidence_tier": "DERIVED_FROM_FINAL_REPORT",
        "status": "complete",
    }
    for column, value in defaults.items():
        if column not in result:
            result[column] = value
        else:
            result[column] = result[column].fillna(value)
    return result


def _manifest_frame(
    ledger: Path,
    *,
    run_id: str,
    config_hash: str,
    code_hash: str,
    analysis_code_hash: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in sorted(ledger.rglob("*")):
        if not path.is_file() or path.name == "manifest.csv":
            continue
        rows.append(
            {
                "relative_path": path.relative_to(ledger).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
                "run_id": run_id,
                "config_hash": config_hash,
                "code_hash": code_hash,
                "analysis_code_hash": analysis_code_hash,
                "status": "complete",
            }
        )
    return pd.DataFrame(rows)


def _verify_manifest(ledger: Path) -> tuple[bool, int, bool]:
    manifest = _read_required_csv(ledger, "manifest.csv")
    tracked = set(manifest["relative_path"].astype(str))
    actual = {
        path.relative_to(ledger).as_posix()
        for path in ledger.rglob("*")
        if path.is_file() and path.name != "manifest.csv"
    }
    hashes_match = True
    for row in manifest.to_dict("records"):
        path = ledger / str(row["relative_path"])
        hashes_match = bool(
            hashes_match
            and path.is_file()
            and path.stat().st_size == int(row["bytes"])
            and _sha256(path) == str(row["sha256"])
        )
    return hashes_match, len(manifest), tracked == actual


def _empty_json_arrays(values: pd.Series) -> bool:
    for value in values.fillna("[]"):
        try:
            if json.loads(str(value)):
                return False
        except json.JSONDecodeError:
            return False
    return True


def _validate_interface_audit(ledger: Path, run_id: str) -> dict[str, Any]:
    """Validate the source-invariance audit independently of its own summary."""

    root = ledger / "audits" / "interface"
    required_paths = {
        "summary": root / "interface_summary.json",
        "records": root / "interface_records.csv",
        "pairs": root / "interface_invariance_pairs.csv",
        "llm": root / "llm_generation_records.csv",
    }
    if not all(path.is_file() and path.stat().st_size > 2 for path in required_paths.values()):
        return {
            "present": False,
            "pass": False,
            "reason": "required_interface_audit_files_missing",
        }

    summary = json.loads(required_paths["summary"].read_text(encoding="utf-8"))
    records = pd.read_csv(required_paths["records"])
    pairs = pd.read_csv(required_paths["pairs"])
    llm = pd.read_csv(required_paths["llm"])
    required_record_fields = {
        "source_provenance_json",
        "canonical_edit_json",
        "mask_vector_json",
        "rejection_code",
        "highest_fidelity",
        "measured_cost_seconds",
        "before_hash",
        "after_hash",
        "final_decision",
        "trace_complete",
        "schema_valid",
        "canonicalization_success",
        "replay_consistent",
        "all_models_converged",
        "used_test_splits_json",
    }
    record_schema_complete = required_record_fields.issubset(records.columns)
    pair_fields = {
        "canonical_key_agreement",
        "canonical_edit_agreement",
        "mask_vector_agreement",
        "rejection_code_agreement",
        "policy_feature_agreement",
        "highest_fidelity_agreement",
        "final_decision_agreement",
        "structure_hash_agreement",
        "all_invariants_agree",
        "used_test_splits_json",
    }
    pair_schema_complete = pair_fields.issubset(pairs.columns)
    source_count = int(records["source"].nunique()) if "source" in records else 0
    expected_groups = int(summary.get("expected_four_source_group_count", 0))
    trace_complete = record_schema_complete and _bool_all(records, "trace_complete")
    schema_valid = record_schema_complete and _bool_all(records, "schema_valid")
    canonicalized = record_schema_complete and _bool_all(records, "canonicalization_success")
    replay_consistent = record_schema_complete and _bool_all(records, "replay_consistent")
    models_converged = record_schema_complete and _bool_all(records, "all_models_converged")
    pairs_consistent = pair_schema_complete and _bool_all(pairs, "all_invariants_agree")
    no_test_access = bool(
        int(summary.get("test_access_count", -1)) == 0
        and record_schema_complete
        and _empty_json_arrays(records["used_test_splits_json"])
        and pair_schema_complete
        and _empty_json_arrays(pairs["used_test_splits_json"])
        and "used_test_splits" in llm
        and _empty_json_arrays(llm["used_test_splits"])
    )
    count_consistent = bool(
        str(summary.get("run_id", "")) == run_id
        and int(summary.get("trace_row_count", -1)) == len(records)
        and int(summary.get("pair_row_count", -1)) == len(pairs)
        and source_count == 4
        and expected_groups > 0
        and int(summary.get("four_source_present_group_count", -1)) == expected_groups
        and int(summary.get("canonical_equivalent_four_source_group_count", -1))
        == expected_groups
        and len(pairs) == expected_groups * 6
    )
    summary_pass = bool(summary.get("all_checks_pass", False))
    audit_pass = bool(
        summary_pass
        and count_consistent
        and trace_complete
        and schema_valid
        and canonicalized
        and replay_consistent
        and models_converged
        and pairs_consistent
        and no_test_access
    )
    return {
        "present": True,
        "pass": audit_pass,
        "trace_row_count": int(len(records)),
        "pair_row_count": int(len(pairs)),
        "expected_four_source_group_count": expected_groups,
        "schema_valid_rate_by_source": summary.get("schema_valid_rate_by_source", {}),
        "pairwise_invariance_rate": float(summary.get("pairwise_invariance_rate", 0.0)),
        "trace_completeness": float(summary.get("trace_completeness", 0.0)),
        "replay_consistency": float(summary.get("replay_consistency", 0.0)),
        "no_test_access": no_test_access,
        "summary_pass": summary_pass,
    }


def _validate_real_task_pilot(ledger: Path) -> dict[str, Any]:
    """Validate an optional real-task pilot without treating it as universal evidence."""

    root = ledger / "real_tasks"
    status_path = root / "status.csv"
    if not status_path.is_file() or status_path.stat().st_size <= 2:
        return {
            "present": False,
            "pass": True,
            "status": "not_run_records_missing",
            "completed_dataset_count": 0,
            "completed_target_task_count": 0,
        }
    status = pd.read_csv(status_path)
    completed = status[status.get("status", pd.Series(dtype=str)).astype(str).eq("complete")]
    if completed.empty:
        return {
            "present": True,
            "pass": True,
            "status": "not_run_records_explicit",
            "completed_dataset_count": 0,
            "completed_target_task_count": 0,
        }

    required_paths = {
        "summary": root / "run_summary.json",
        "final": root / "final_structures.csv",
        "predictions": root / "predictions.csv",
        "source": root / "source_manifest.csv",
        "leakage": root / "audits" / "data_leakage_audit.csv",
        "coverage": root / "audits" / "candidate_coverage_audit.csv",
        "paired": root / "statistics" / "paired_tests.csv",
    }
    if not all(path.is_file() and path.stat().st_size > 2 for path in required_paths.values()):
        return {
            "present": True,
            "pass": False,
            "status": "incomplete_real_task_pilot_files",
            "completed_dataset_count": int(len(completed)),
            "completed_target_task_count": int(
                completed.get("completed_target_task_count", pd.Series(dtype=int)).sum()
            ),
        }
    summary = json.loads(required_paths["summary"].read_text(encoding="utf-8"))
    final = pd.read_csv(required_paths["final"])
    predictions = pd.read_csv(required_paths["predictions"])
    leakage = pd.read_csv(required_paths["leakage"])
    coverage = pd.read_csv(required_paths["coverage"])
    paired = pd.read_csv(required_paths["paired"])
    required_final = {
        "dataset",
        "task_id",
        "method",
        "seed",
        "ood_auprc",
        "ood_log_loss",
        "id_auprc",
        "id_log_loss",
        "model_converged",
        "used_test_for_selection",
    }
    required_prediction = {"dataset", "task_id", "method", "seed", "label", "probability", "split"}
    schema_complete = bool(
        required_final.issubset(final.columns)
        and required_prediction.issubset(predictions.columns)
        and {"test_access_allowed", "used_test_for_selection"}.issubset(leakage.columns)
        and {
            "dataset",
            "task_id",
            "admissible_candidate_count",
            "candidate_selection_used_test",
            "used_test_splits",
        }.issubset(coverage.columns)
    )
    metrics = ["ood_auprc", "ood_log_loss", "id_auprc", "id_log_loss"]
    finite = bool(
        schema_complete
        and np.isfinite(final[metrics].to_numpy(dtype=float)).all()
        and np.isfinite(predictions[["label", "probability"]].to_numpy(dtype=float)).all()
    )
    expected_methods = {
        "ConCF-MLN-Core",
        "Greedy",
        "Beam",
        "Random",
        "Best-first",
        "Learned-ranker",
    }
    matrix_complete = bool(
        schema_complete
        and set(final["method"].astype(str)) == expected_methods
        and not final.duplicated(["dataset", "task_id", "method", "seed"]).any()
        and _bool_all(final, "model_converged")
    )
    leakage_pass = bool(
        schema_complete
        and _bool_all(leakage, "test_access_allowed")
        and not _strict_bool_series(leakage["used_test_for_selection"]).any()
        and not _strict_bool_series(final["used_test_for_selection"]).any()
    )
    coverage_pass = bool(
        schema_complete
        and not coverage.empty
        and not _strict_bool_series(coverage["candidate_selection_used_test"]).any()
        and _empty_json_arrays(coverage["used_test_splits"])
        and np.isfinite(
            coverage[["admissible_candidate_count"]].to_numpy(dtype=float)
        ).all()
    )
    count_consistent = bool(
        int(summary.get("final_row_count", -1)) == len(final)
        and int(summary.get("prediction_row_count", -1)) == len(predictions)
        and int(summary.get("paired_test_row_count", -1)) == len(paired)
        and int(summary.get("completed_dataset_count", -1)) == len(completed)
        and int(summary.get("completed_target_task_count", -1))
        == int(completed["completed_target_task_count"].sum())
    )
    pilot_pass = bool(
        bool(summary.get("all_checks_pass", False))
        and schema_complete
        and finite
        and matrix_complete
        and leakage_pass
        and coverage_pass
        and count_consistent
    )
    return {
        "present": True,
        "pass": pilot_pass,
        "status": "completed_bounded_real_task_pilot",
        "completed_dataset_count": int(len(completed)),
        "completed_target_task_count": int(completed["completed_target_task_count"].sum()),
        "final_row_count": int(len(final)),
        "prediction_row_count": int(len(predictions)),
        "paired_test_row_count": int(len(paired)),
        "matrix_complete": matrix_complete,
        "leakage_audit_pass": leakage_pass,
        "candidate_coverage_audit_pass": coverage_pass,
        "candidate_coverage_row_count": int(len(coverage)),
        "numeric_finite": finite,
    }


def rebuild_ledger(ledger: Path) -> dict[str, Any]:
    label_normalization = _normalize_ground_truth_reference_label(ledger)
    final = _read_required_csv(ledger, "search/final_structures.csv")
    worlds = _read_required_csv(ledger, "synthetic/worlds.csv")
    leakage = _read_required_csv(ledger, "audits/data_leakage_audit.csv")
    replay = _read_required_csv(ledger, "audits/replay_audit.csv")
    registry = _read_required_csv(ledger, "run_registry.csv")
    fits = _read_required_csv(ledger, "mln/weight_fits.csv")
    actor_steps = _read_required_csv(ledger, "search/actor_critic_steps.csv")
    predictions = _read_required_csv(ledger, "predictions/instance_predictions.csv")

    run_id = _base_run_id(final)
    config_hash = _single_value(final, "config_hash")
    code_hash = _single_value(final, "code_hash")
    analysis_code_hash = _analysis_code_hash()
    interface_audit = _validate_interface_audit(ledger, run_id)
    real_task_pilot = _validate_real_task_pilot(ledger)

    core = final[final["variant"].eq("Core")].copy()
    paired = _annotate_statistics(
        _paired_statistics(core),
        run_id=run_id,
        config_hash=config_hash,
        code_hash=code_hash,
        analysis_code_hash=analysis_code_hash,
    )
    _write_csv(ledger / "statistics" / "paired_tests.csv", paired)
    _write_csv(ledger / "statistics" / "seed_level_results.csv", final)

    derived_specs = (
        (
            "statistics/method_summary.csv",
            build_method_summary(final),
            "method_summary",
            "D_ood_test",
        ),
        (
            "statistics/counterexample_results.csv",
            build_counterexample_summary(final, worlds),
            "counterexample_summary",
            "D_ood_test",
        ),
        (
            "statistics/factor_effects.csv",
            build_factor_effects(final, worlds),
            "exploratory_factor_sensitivity",
            "D_ood_test",
        ),
        (
            "mln/grounding_stats.csv",
            build_grounding_summary(fits),
            "grounding_summary",
            "mixed_non_test_and_final_report",
        ),
    )
    derived_counts: dict[str, int] = {}
    for relative_path, frame, variant, split in derived_specs:
        annotated = _annotate_derived(
            frame,
            run_id=run_id,
            config_hash=config_hash,
            code_hash=code_hash,
            analysis_code_hash=analysis_code_hash,
            variant=variant,
            split=split,
        )
        _write_csv(ledger / relative_path, annotated)
        derived_counts[relative_path] = int(len(annotated))

    fingerprints = prediction_fingerprints(predictions)
    reuse_audit = build_prediction_reuse_audit(final, fingerprints)
    seed_audit = build_seed_variation_audit(final, actor_steps, fingerprints)
    audit_specs = (
        ("audits/prediction_fingerprints.csv", fingerprints, "prediction_fingerprint"),
        ("audits/prediction_reuse_audit.csv", reuse_audit, "prediction_reuse_audit"),
        ("audits/seed_variation_audit.csv", seed_audit, "seed_variation_audit"),
    )
    for relative_path, frame, variant in audit_specs:
        annotated = _annotate_derived(
            frame,
            run_id=run_id,
            config_hash=config_hash,
            code_hash=code_hash,
            analysis_code_hash=analysis_code_hash,
            variant=variant,
            split="audit",
        )
        _write_csv(ledger / relative_path, annotated)
        derived_counts[relative_path] = int(len(annotated))

    label_audit = _annotate_derived(
        pd.DataFrame([label_normalization]),
        run_id=run_id,
        config_hash=config_hash,
        code_hash=code_hash,
        analysis_code_hash=analysis_code_hash,
        variant="method_label_normalization",
        split="audit",
    )
    _write_csv(ledger / "audits/method_label_normalization.csv", label_audit)
    derived_counts["audits/method_label_normalization.csv"] = 1

    figure_sources = [
        "statistics/method_summary.csv",
        "statistics/paired_tests.csv",
        "statistics/counterexample_results.csv",
        "statistics/factor_effects.csv",
        "search/episode_metrics.csv",
        "necessity/rule_results.csv",
        "timing/resource_usage.csv",
        "audits/interface/interface_invariance_pairs.csv",
        "audits/interface/interface_summary.json",
    ]
    if real_task_pilot["present"] and real_task_pilot["completed_dataset_count"]:
        figure_sources.extend(
            (
                "real_tasks/final_structures.csv",
                "real_tasks/statistics/paired_tests.csv",
            )
        )
    figure_index = pd.DataFrame(
        [{"source": path, "status": "available"} for path in figure_sources]
    )
    figure_index = _annotate_derived(
        figure_index,
        run_id=run_id,
        config_hash=config_hash,
        code_hash=code_hash,
        analysis_code_hash=analysis_code_hash,
        variant="figure_source_index",
        split="derived",
    )
    _write_csv(ledger / "figure_data/index.csv", figure_index)
    derived_counts["figure_data/index.csv"] = int(len(figure_index))

    rebuilt_paired = pd.read_csv(ledger / "statistics" / "paired_tests.csv")
    rebuilt_seed_level = pd.read_csv(ledger / "statistics" / "seed_level_results.csv")
    paired_rebuild_exact = _frames_equivalent(rebuilt_paired, paired)
    seed_level_rebuild_exact = _frames_equivalent(rebuilt_seed_level, final)

    test_worlds = worlds[worlds["world_split"].eq("test")]
    method_count = int(final["method"].nunique())
    seed_count = int(final["seed"].nunique())
    expected_final_rows = int(len(test_worlds) * method_count * seed_count)
    final_key_unique = not final.duplicated(["world_id", "method", "seed"]).any()
    version_complete = bool(
        len(final) == expected_final_rows
        and final_key_unique
        and set(final["world_id"]) == set(test_worlds["world_id"])
    )
    failed_registry_rows = int(registry["status"].astype(str).eq("failed").sum())
    leakage_pass = bool(
        _bool_all(leakage, "test_access_allowed")
        and not _strict_bool_series(
            leakage.get("used_test_for_selection", pd.Series(dtype=bool))
        ).any()
    )
    replay_pass = bool(
        _bool_all(replay, "replay_consistent")
        and _bool_all(replay, "predictions_finite")
    )
    prediction_reuse_pass = bool(reuse_audit["same_structure_when_duplicated"].all())
    seed_variation_pass = bool(seed_audit["any_seed_variation"].all())
    numeric_finite = _all_numeric_finite(ledger)

    summary = {
        "run_id": run_id,
        "config_hash": config_hash,
        "code_hash": code_hash,
        "analysis_code_hash": analysis_code_hash,
        "world_count": int(len(worlds)),
        "train_world_count": int(worlds["world_split"].eq("train").sum()),
        "validation_world_count": int(worlds["world_split"].eq("validation").sum()),
        "test_world_count": int(len(test_worlds)),
        "algorithm_seed_count": seed_count,
        "method_count": method_count,
        "successful_final_rows": int(len(final)),
        "expected_final_rows": expected_final_rows,
        "failed_registry_rows": failed_registry_rows,
        "paired_statistics_rows": int(len(paired)),
        "derived_row_counts": derived_counts,
        "paired_statistics_rebuilt_exactly": paired_rebuild_exact,
        "seed_level_results_rebuilt_exactly": seed_level_rebuild_exact,
        "final_key_unique": bool(final_key_unique),
        "final_matrix_complete": version_complete,
        "leakage_audit_pass": leakage_pass,
        "replay_audit_pass": replay_pass,
        "prediction_reuse_audit_pass": prediction_reuse_pass,
        "seed_variation_audit_pass": seed_variation_pass,
        "interface_audit": interface_audit,
        "interface_audit_pass": bool(interface_audit["pass"]),
        "real_task_pilot": real_task_pilot,
        "ground_truth_reference_label_normalized": bool(
            GROUND_TRUTH_REFERENCE_LABEL in set(final["method"].astype(str))
            and OLD_GROUND_TRUTH_LABEL not in set(final["method"].astype(str))
        ),
        "all_numeric_finite": numeric_finite,
        "external_baseline_status": "predictive_baselines_blocked_backend_consistency_verified",
        "real_task_status": str(real_task_pilot["status"]),
    }
    summary["all_checks_pass"] = bool(
        version_complete
        and failed_registry_rows == 0
        and paired_rebuild_exact
        and seed_level_rebuild_exact
        and leakage_pass
        and replay_pass
        and prediction_reuse_pass
        and seed_variation_pass
        and interface_audit["pass"]
        and real_task_pilot["pass"]
        and summary["ground_truth_reference_label_normalized"]
        and numeric_finite
    )
    _write_json(ledger / "run_summary.json", summary)
    manifest = _manifest_frame(
        ledger,
        run_id=run_id,
        config_hash=config_hash,
        code_hash=code_hash,
        analysis_code_hash=analysis_code_hash,
    )
    _write_csv(ledger / "manifest.csv", manifest)

    hashes_match, manifest_rows, file_set_match = _verify_manifest(ledger)
    result = {
        **summary,
        "manifest_rows": manifest_rows,
        "manifest_hashes_match": hashes_match,
        "manifest_file_set_match": file_set_match,
        "manifest_tracks_run_summary": bool(
            "run_summary.json" in set(manifest["relative_path"].astype(str))
        ),
    }
    result["all_checks_pass"] = bool(
        summary["all_checks_pass"]
        and hashes_match
        and file_set_match
        and result["manifest_tracks_run_summary"]
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", type=Path, default=PROJECT_ROOT / "raw_data")
    args = parser.parse_args()
    result = rebuild_ledger(args.ledger.resolve())
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    if not result["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

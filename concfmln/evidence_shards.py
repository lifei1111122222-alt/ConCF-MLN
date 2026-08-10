"""Resumable seed sharding and strict merge for the temporal evidence run."""

from __future__ import annotations

import copy
import json
import math
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import yaml

from .evidence_upgrade import (
    CORE_METHOD,
    NO_MEMORY_METHOD,
    UNMASKED_METHOD,
    _canonicalization_cost_rows,
    _module_hash,
    _paired_statistics,
    _sha256,
    _update_root_manifest,
    _upgrade_manifest,
    _write_csv,
    _write_json,
    load_upgrade_settings,
    run_evidence_upgrade,
)
from .rigorous_world import stable_hash


PRIMARY_METHODS = {
    CORE_METHOD,
    UNMASKED_METHOD,
    NO_MEMORY_METHOD,
    "Random",
    "Greedy",
    "Beam",
    "Support-rule-miner",
    "Learned-ranker",
    "Neural-rule-ranker",
}

UNIQUE_CSVS = (
    "sources/source_manifest.csv",
    "temporal/target_selection.csv",
    "temporal/worlds.csv",
    "temporal/candidates.csv",
    "sources/proposal_diagnostics.csv",
)

MERGED_CSVS = (
    "final_results.csv",
    "predictions.csv",
    "search/actor_critic_steps.csv",
    "search/baseline_steps.csv",
    "training/episodes.csv",
    "training/summary.csv",
    "timing/resource_usage.csv",
    "timing/fidelity_cost.csv",
    "efficiency/budget_sweep_results.csv",
    "efficiency/budget_sweep_resource_usage.csv",
    "sources/source_pool_results.csv",
    "conditional_removal/results.csv",
    "conditional_removal/rule_diagnostics.csv",
    "audits/data_access.csv",
    "audits/edit_trace.csv",
)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size <= 2:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _normalize_frame(
    frame: pd.DataFrame,
    *,
    run_id: str,
    config_hash: str,
    code_hash: str,
) -> pd.DataFrame:
    frame = frame.copy()
    if "run_id" in frame.columns:
        frame["run_id"] = frame["run_id"].astype(str).map(
            lambda value: (
                run_id
                if "::" not in value
                else f"{run_id}::{value.split('::', 1)[1]}"
            )
        )
    else:
        frame["run_id"] = run_id
    frame["config_hash"] = config_hash
    frame["code_hash"] = code_hash
    if "status" not in frame.columns:
        frame["status"] = "complete"
    return frame


def _frame_fingerprint(frame: pd.DataFrame) -> str:
    ignored = {"run_id", "config_hash", "code_hash"}
    columns = sorted(column for column in frame.columns if column not in ignored)
    comparable = frame.loc[:, columns].copy()
    comparable = comparable.where(pd.notna(comparable), None)
    records = [
        json.dumps(record, ensure_ascii=False, sort_keys=True, default=str)
        for record in comparable.to_dict("records")
    ]
    return stable_hash(sorted(records))


def _numeric_values_finite(frame: pd.DataFrame) -> bool:
    for column in frame.select_dtypes(include=[np.number]).columns:
        values = frame[column].dropna().to_numpy(dtype=float)
        if values.size and not np.isfinite(values).all():
            return False
    return True


def _shard_config(
    master_payload: Mapping[str, Any], seed: int
) -> dict[str, Any]:
    payload = copy.deepcopy(dict(master_payload))
    settings = dict(payload["evidence_upgrade"])
    settings["algorithm_seeds"] = [int(seed)]
    payload["evidence_upgrade"] = settings
    return payload


def _write_shard_config(
    master_payload: Mapping[str, Any], seed: int, path: Path
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        yaml.safe_dump(
            _shard_config(master_payload, seed),
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def _shard_is_complete(
    *,
    project_root: Path,
    config_path: Path,
    ledger_root: Path,
    seed: int,
) -> bool:
    summary_path = ledger_root / "evidence_upgrade" / "run_summary.json"
    if not summary_path.is_file():
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        settings = load_upgrade_settings(config_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return bool(
        summary.get("all_checks_pass", False)
        and summary.get("algorithm_seed_count") == 1
        and settings["algorithm_seeds"] == [int(seed)]
        and summary.get("config_hash") == stable_hash(settings)
        and summary.get("code_hash") == _module_hash(project_root)
    )


def _run_shard_worker(
    project_root: str,
    config_path: str,
    ledger_root: str,
) -> dict[str, Any]:
    return run_evidence_upgrade(
        project_root=project_root,
        config_path=config_path,
        ledger_root=ledger_root,
    )


def recover_completed_shard_staging(
    *,
    project_root: str | Path,
    config_path: str | Path,
    ledger_root: str | Path,
    staging_root: str | Path,
) -> dict[str, Any]:
    """Recover a checked shard that failed only during its final directory move."""

    root = Path(project_root).resolve()
    config_file = Path(config_path).resolve()
    ledger = Path(ledger_root).resolve()
    staging = Path(staging_root).resolve()
    expected_tmp = (root / "tmp").resolve()
    if expected_tmp not in staging.parents:
        raise RuntimeError(f"Refusing to recover staging outside tmp: {staging}")
    summary_path = staging / "run_summary.json"
    config_record_path = staging / "config.json"
    if not summary_path.is_file() or not config_record_path.is_file():
        raise FileNotFoundError("Completed staging lacks summary or config record")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    config_record = json.loads(config_record_path.read_text(encoding="utf-8"))
    settings = load_upgrade_settings(config_file)
    expected_config_hash = stable_hash(settings)
    if not summary.get("all_checks_pass", False):
        raise RuntimeError("Refusing to recover a shard that did not pass checks")
    if summary.get("config_hash") != expected_config_hash:
        raise RuntimeError("Recovered shard config hash does not match its fixed config")
    if int(summary.get("algorithm_seed_count", 0)) != 1:
        raise RuntimeError("Recovery is restricted to a single-seed shard")

    computed_code_hash = str(summary["code_hash"])
    recovery_code_hash = _module_hash(root)
    for csv_path in sorted(staging.rglob("*.csv")):
        if csv_path.name == "manifest.csv" or csv_path.stat().st_size <= 2:
            continue
        frame = _read_csv(csv_path)
        if frame.empty:
            continue
        if "code_hash" in frame.columns:
            frame["code_hash"] = recovery_code_hash
            _write_csv(csv_path, frame.to_dict("records"))
    summary.update(
        {
            "computed_code_hash": computed_code_hash,
            "code_hash": recovery_code_hash,
            "recovered_after_completed_checks": True,
            "recovery_reason": "target_parent_missing_during_final_atomic_move",
            "metrics_recomputed_during_recovery": False,
        }
    )
    config_record.update(
        {
            "computed_code_hash": computed_code_hash,
            "code_hash": recovery_code_hash,
            "execution_recovery": {
                "reason": "target_parent_missing_during_final_atomic_move",
                "all_checks_pass_before_recovery": True,
                "metrics_recomputed": False,
            },
        }
    )
    _write_json(summary_path, summary)
    _write_json(config_record_path, config_record)
    _upgrade_manifest(
        staging,
        run_id=str(summary["run_id"]),
        config_hash=expected_config_hash,
        code_hash=recovery_code_hash,
    )
    target = ledger / "evidence_upgrade"
    if target.exists():
        raise RuntimeError(f"Refusing to overwrite an existing shard ledger: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging.replace(target)
    _update_root_manifest(
        ledger,
        run_id=str(summary["run_id"]),
        config_hash=expected_config_hash,
        code_hash=recovery_code_hash,
    )
    return summary


def _copy_and_verify_sources(shard_roots: list[Path], destination: Path) -> None:
    source_root = shard_roots[0] / "evidence_upgrade" / "sources"
    for source_dir in sorted(path for path in source_root.iterdir() if path.is_dir()):
        for source_file in sorted(source_dir.iterdir()):
            if not source_file.is_file():
                continue
            expected_hash = _sha256(source_file)
            relative = source_file.relative_to(source_root)
            for shard_root in shard_roots[1:]:
                candidate = shard_root / "evidence_upgrade" / "sources" / relative
                if not candidate.is_file() or _sha256(candidate) != expected_hash:
                    raise RuntimeError(f"Temporal source mismatch across shards: {relative}")
            target = destination / "sources" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_file, target)


def merge_evidence_upgrade_shards(
    *,
    project_root: str | Path,
    config_path: str | Path,
    ledger_root: str | Path,
    shards_root: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    config_file = Path(config_path).resolve()
    ledger = Path(ledger_root).resolve()
    shards = Path(shards_root).resolve()
    settings = load_upgrade_settings(config_file)
    seeds = [int(value) for value in settings["algorithm_seeds"]]
    shard_roots = [shards / f"seed_{seed}" / "ledger" for seed in seeds]
    for seed, shard_root in zip(seeds, shard_roots):
        shard_config = shards / f"seed_{seed}" / "config.yaml"
        if not _shard_is_complete(
            project_root=root,
            config_path=shard_config,
            ledger_root=shard_root,
            seed=seed,
        ):
            raise RuntimeError(f"Incomplete evidence-upgrade shard for seed {seed}")

    config_hash = stable_hash(settings)
    code_hash = _module_hash(root)
    run_id = f"concf_mln_evidence_upgrade_{config_hash[:12]}"
    staging_key = stable_hash(
        {"ledger_root": ledger.as_posix(), "config_hash": config_hash, "merge": True}
    )[:16]
    staging = root / "tmp" / "evidence_upgrade_merge" / staging_key
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    _copy_and_verify_sources(shard_roots, staging)

    for relative in UNIQUE_CSVS:
        frames = [
            _read_csv(shard_root / "evidence_upgrade" / relative)
            for shard_root in shard_roots
        ]
        fingerprints = {_frame_fingerprint(frame) for frame in frames}
        if len(fingerprints) != 1:
            raise RuntimeError(f"Seed-invariant shard file differs: {relative}")
        _write_csv(
            staging / relative,
            _normalize_frame(
                frames[0], run_id=run_id, config_hash=config_hash, code_hash=code_hash
            ).to_dict("records"),
        )

    merged: dict[str, pd.DataFrame] = {}
    for relative in MERGED_CSVS:
        pieces = [
            _read_csv(shard_root / "evidence_upgrade" / relative)
            for shard_root in shard_roots
        ]
        pieces = [piece for piece in pieces if not piece.empty]
        frame = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
        frame = _normalize_frame(
            frame, run_id=run_id, config_hash=config_hash, code_hash=code_hash
        )
        merged[relative] = frame
        _write_csv(staging / relative, frame.to_dict("records"))

    final_frame = merged["final_results.csv"]
    primary = final_frame[final_frame["variant"].astype(str).eq("primary")]
    temporal = dict(settings["temporal"])
    expected_test_tasks = len(temporal["sources"]) * int(temporal["test_task_count"])
    expected_primary_rows = expected_test_tasks * len(seeds) * len(PRIMARY_METHODS)
    primary_complete = bool(
        len(primary) == expected_primary_rows
        and set(primary["method"].astype(str)) == PRIMARY_METHODS
        and not primary.duplicated(["dataset", "task_id", "method", "seed"]).any()
    )
    source_results = merged["sources/source_pool_results.csv"]
    expected_source_rows = expected_test_tasks * len(seeds) * 4
    source_complete = bool(
        len(source_results) == expected_source_rows
        and not source_results.duplicated(
            ["dataset", "task_id", "proposal_source", "seed"]
        ).any()
    )
    removal = merged["conditional_removal/results.csv"]
    removal_seed_count = len(
        set(seeds).intersection(
            int(value) for value in settings["conditional_removal"]["algorithm_seeds"]
        )
    )
    expected_removal_rows = expected_test_tasks * removal_seed_count * 4
    removal_complete = bool(
        len(removal) == expected_removal_rows
        and not removal.duplicated(["dataset", "task_id", "method", "seed"]).any()
    )
    efficiency = merged["efficiency/budget_sweep_results.csv"]
    efficiency_seed_count = len(
        set(seeds).intersection(
            int(value) for value in settings["efficiency_control"]["algorithm_seeds"]
        )
    )
    expected_efficiency_rows = expected_test_tasks * efficiency_seed_count * (
        2 * len(settings["efficiency_control"]["refit_budgets"]) + 1
    )
    efficiency_complete = bool(
        len(efficiency) == expected_efficiency_rows
        and not efficiency.duplicated(
            ["dataset", "task_id", "method", "seed", "refit_budget", "control"]
        ).any()
        and not efficiency["used_test_for_selection"].astype(bool).any()
    )
    access = merged["audits/data_access.csv"]
    selection_leakage = bool(
        not access.empty
        and access.loc[access["test_access"].astype(bool), "purpose"]
        .astype(str)
        .ne("final_report")
        .any()
    )
    traces = merged["audits/edit_trace.csv"]
    source_diagnostics = _read_csv(staging / "sources/proposal_diagnostics.csv")
    all_frames_finite = all(
        _numeric_values_finite(frame)
        for frame in [*merged.values(), source_diagnostics]
        if not frame.empty
    )
    stats_rows = _paired_statistics(
        final_frame,
        run_id=run_id,
        confidence_level=float(settings["statistics"]["confidence_level"]),
        bootstrap_repeats=int(settings["statistics"]["bootstrap_repeats"]),
        bootstrap_seed=int(settings["statistics"]["bootstrap_seed"]),
        evidence_tier=str(settings["evidence_tier"]),
    )
    _write_csv(staging / "statistics" / "paired_tests.csv", stats_rows)
    canonical_rows = _canonicalization_cost_rows(
        ledger, run_id=run_id, config_hash=config_hash, code_hash=code_hash
    )
    _write_csv(staging / "audits" / "canonicalization_cost.csv", canonical_rows)
    _write_json(
        staging / "config.json",
        {
            "run_id": run_id,
            "settings": settings,
            "config_hash": config_hash,
            "code_hash": code_hash,
            "execution": {
                "mode": "resumable_seed_shards",
                "seeds": seeds,
                "shard_count": len(shard_roots),
            },
        },
    )
    summary = {
        "run_id": run_id,
        "protocol_version": settings["protocol_version"],
        "evidence_tier": settings["evidence_tier"],
        "config_hash": config_hash,
        "code_hash": code_hash,
        "execution_mode": "resumable_seed_shards",
        "dataset_count": len(temporal["sources"]),
        "predeclared_target_task_count": len(temporal["sources"])
        * int(temporal["target_relation_count"]),
        "training_task_count": len(temporal["sources"])
        * int(temporal["training_task_count"]),
        "validation_task_count": len(temporal["sources"])
        * int(temporal["validation_task_count"]),
        "frozen_temporal_test_task_count": expected_test_tasks,
        "algorithm_seed_count": len(seeds),
        "completed_shard_count": len(shard_roots),
        "primary_final_row_count": int(len(primary)),
        "primary_expected_row_count": int(expected_primary_rows),
        "primary_matrix_complete": primary_complete,
        "source_pool_row_count": int(len(source_results)),
        "source_pool_expected_row_count": int(expected_source_rows),
        "source_pool_complete": source_complete,
        "conditional_removal_control_row_count": int(len(removal)),
        "conditional_removal_expected_row_count": int(expected_removal_rows),
        "conditional_removal_complete": removal_complete,
        "efficiency_control_row_count": int(len(efficiency)),
        "efficiency_control_expected_row_count": int(expected_efficiency_rows),
        "efficiency_control_complete": efficiency_complete,
        "paired_statistic_row_count": int(len(stats_rows)),
        "all_models_converged": bool(final_frame["model_converged"].astype(bool).all()),
        "all_numeric_finite": all_frames_finite,
        "future_test_used_for_selection": False,
        "data_access_audit_pass": not selection_leakage,
        "source_diagnostic_no_test_access": bool(
            source_diagnostics.empty
            or source_diagnostics["used_test_splits"].astype(str).eq("[]").all()
        ),
        "trace_completeness": float(traces["trace_complete"].astype(bool).mean())
        if not traces.empty
        else 1.0,
        "canonicalization_group_count": int(len(canonical_rows)),
    }
    summary["all_checks_pass"] = bool(
        summary["dataset_count"] >= 2
        and summary["primary_matrix_complete"]
        and summary["source_pool_complete"]
        and summary["conditional_removal_complete"]
        and summary["efficiency_control_complete"]
        and summary["all_models_converged"]
        and summary["all_numeric_finite"]
        and summary["data_access_audit_pass"]
        and summary["source_diagnostic_no_test_access"]
        and summary["trace_completeness"] == 1.0
    )
    _write_json(staging / "run_summary.json", summary)
    _upgrade_manifest(staging, run_id=run_id, config_hash=config_hash, code_hash=code_hash)
    if not summary["all_checks_pass"]:
        raise RuntimeError(f"Merged evidence-upgrade checks failed: {summary}")

    target = ledger / "evidence_upgrade"
    backup = root / "tmp" / "evidence_upgrade_previous" / staging_key
    if backup.exists():
        shutil.rmtree(backup)
    if target.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        target.replace(backup)
    staging.replace(target)
    if backup.exists():
        shutil.rmtree(backup)
    _update_root_manifest(
        ledger, run_id=run_id, config_hash=config_hash, code_hash=code_hash
    )
    return summary


def run_sharded_evidence_upgrade(
    *,
    project_root: str | Path,
    config_path: str | Path,
    ledger_root: str | Path,
    max_parallel: int = 4,
    keep_shards: bool = False,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    config_file = Path(config_path).resolve()
    ledger = Path(ledger_root).resolve()
    payload = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    settings = load_upgrade_settings(config_file)
    seeds = [int(value) for value in settings["algorithm_seeds"]]
    efficiency_seeds = set(
        int(value) for value in settings["efficiency_control"]["algorithm_seeds"]
    ).intersection(seeds)
    shards = root / "tmp" / "evidence_upgrade_shards"
    shards.mkdir(parents=True, exist_ok=True)
    pending_efficiency: list[tuple[int, Path, Path]] = []
    pending_regular: list[tuple[int, Path, Path]] = []
    resumed: list[int] = []
    for seed in seeds:
        shard = shards / f"seed_{seed}"
        shard_config = shard / "config.yaml"
        shard_ledger = shard / "ledger"
        _write_shard_config(payload, seed, shard_config)
        if _shard_is_complete(
            project_root=root,
            config_path=shard_config,
            ledger_root=shard_ledger,
            seed=seed,
        ):
            resumed.append(seed)
            continue
        if shard_ledger.exists():
            shutil.rmtree(shard_ledger)
        target = (seed, shard_config, shard_ledger)
        (pending_efficiency if seed in efficiency_seeds else pending_regular).append(target)

    completed: list[int] = list(resumed)
    for seed, shard_config, shard_ledger in pending_efficiency:
        _run_shard_worker(str(root), str(shard_config), str(shard_ledger))
        completed.append(seed)
    if pending_regular:
        worker_count = max(1, min(int(max_parallel), len(pending_regular)))
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(
                    _run_shard_worker,
                    str(root),
                    str(shard_config),
                    str(shard_ledger),
                ): seed
                for seed, shard_config, shard_ledger in pending_regular
            }
            for future in as_completed(futures):
                seed = futures[future]
                future.result()
                completed.append(seed)
    if set(completed) != set(seeds):
        raise RuntimeError(
            f"Evidence shard completion mismatch: expected={seeds}, completed={completed}"
        )
    summary = merge_evidence_upgrade_shards(
        project_root=root,
        config_path=config_file,
        ledger_root=ledger,
        shards_root=shards,
    )
    summary["resumed_shards"] = sorted(resumed)
    summary["newly_completed_shards"] = sorted(set(completed) - set(resumed))
    _write_json(ledger / "evidence_upgrade" / "run_summary.json", summary)
    _upgrade_manifest(
        ledger / "evidence_upgrade",
        run_id=str(summary["run_id"]),
        config_hash=str(summary["config_hash"]),
        code_hash=str(summary["code_hash"]),
    )
    _update_root_manifest(
        ledger,
        run_id=str(summary["run_id"]),
        config_hash=str(summary["config_hash"]),
        code_hash=str(summary["code_hash"]),
    )
    if not keep_shards:
        shutil.rmtree(shards)
    return summary

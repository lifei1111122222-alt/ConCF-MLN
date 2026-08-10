"""Merge independently completed seed ledgers into the sole current raw_data tree."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from concfmln.rigorous_pipeline import _code_hash, _paired_statistics, load_rigorous_settings
from concfmln.rigorous_world import stable_hash
from rebuild_all_results import rebuild_ledger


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


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _normalize(frame: pd.DataFrame, final_run_id: str, config_hash: str, code_hash: str) -> pd.DataFrame:
    frame = frame.copy()
    if "run_id" in frame:
        frame["run_id"] = frame["run_id"].astype(str).map(
            lambda value: final_run_id
            if "::" not in value
            else f"{final_run_id}::{value.split('::', 1)[1]}"
        )
    if "dataset" in frame:
        frame["dataset"] = "synthetic_rigorous"
    if "config_hash" in frame:
        frame["config_hash"] = config_hash
    else:
        frame["config_hash"] = config_hash
    if "code_hash" in frame:
        frame["code_hash"] = code_hash
    else:
        frame["code_hash"] = code_hash
    if "run_id" not in frame:
        frame["run_id"] = final_run_id
    if "world_id" not in frame:
        frame["world_id"] = "GLOBAL"
    if "method" not in frame:
        frame["method"] = "SYSTEM"
    if "variant" not in frame:
        frame["variant"] = "merged"
    if "seed" not in frame:
        frame["seed"] = -1
    if "split" not in frame:
        frame["split"] = "unspecified"
    if "difficulty" not in frame:
        frame["difficulty"] = "mixed"
    if "status" not in frame:
        frame["status"] = "complete"
    # Fill identity columns before writing so no all-empty numeric/object column is
    # silently converted to NaN by downstream CSV readers.
    for column, value in {
        "run_id": final_run_id,
        "world_id": "GLOBAL",
        "method": "SYSTEM",
        "variant": "merged",
        "seed": -1,
        "split": "unspecified",
        "difficulty": "mixed",
        "status": "complete",
    }.items():
        frame[column] = frame[column].replace({"": value, "nan": value}).fillna(value)
    return frame


def _read_shard(path: Path, relative: str) -> pd.DataFrame:
    target = path / relative
    if not target.is_file() or target.stat().st_size <= 2:
        return pd.DataFrame()
    return pd.read_csv(target)


def merge(shards_root: Path, output: Path, config_path: Path) -> dict[str, object]:
    shard_dirs = sorted(path for path in shards_root.glob("seed_*") if path.is_dir())
    settings = load_rigorous_settings(config_path)
    expected_shards = len(settings["algorithm_seeds"])
    if len(shard_dirs) != expected_shards:
        raise RuntimeError(
            f"Expected {expected_shards} completed seed shards, found {len(shard_dirs)}"
        )
    summaries = []
    for shard in shard_dirs:
        summary_path = shard / "run_summary.json"
        if not summary_path.is_file():
            raise RuntimeError(f"Missing shard summary: {shard}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summaries.append(summary)
        if not summary.get("all_checks_pass"):
            raise RuntimeError(f"Shard did not pass checks: {shard}: {summary}")
    config_hash = stable_hash(settings)
    code_hash = _code_hash(PROJECT_ROOT)
    final_run_id = f"concf_mln_{time.strftime('%Y%m%d')}"
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    unique_files = (
        "synthetic/worlds.csv",
        "synthetic/candidates.csv",
        "synthetic/ground_truth_rules.csv",
    )
    all_files = (
        "mln/weight_fits.csv",
        "search/actor_critic_steps.csv",
        "search/baseline_steps.csv",
        "search/episode_metrics.csv",
        "search/validation_checkpoints.csv",
        "search/final_structures.csv",
        "necessity/context_evaluations.csv",
        "necessity/bootstrap_results.csv",
        "necessity/rule_results.csv",
        "predictions/instance_predictions.csv",
        "audits/data_leakage_audit.csv",
        "audits/replay_audit.csv",
        "timing/resource_usage.csv",
        "run_registry.csv",
    )
    for relative in unique_files:
        frame = _normalize(_read_shard(shard_dirs[0], relative), final_run_id, config_hash, code_hash)
        _write_csv(output / relative, frame)
    merged_frames: dict[str, pd.DataFrame] = {}
    for relative in all_files:
        pieces = [_read_shard(shard, relative) for shard in shard_dirs]
        pieces = [piece for piece in pieces if not piece.empty]
        frame = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
        merged_frames[relative] = _normalize(frame, final_run_id, config_hash, code_hash)
        _write_csv(output / relative, merged_frames[relative])

    final_frame = merged_frames["search/final_structures.csv"]
    core = final_frame[final_frame["variant"].eq("Core")].copy()
    statistics = _paired_statistics(core)
    statistics = _normalize(statistics, final_run_id, config_hash, code_hash)
    _write_csv(output / "statistics/paired_tests.csv", statistics)
    _write_csv(output / "statistics/seed_level_results.csv", final_frame)

    # Explicit non-results records for unavailable external implementations are
    # evidence of a blocked comparison, not fabricated baseline measurements.
    external = pd.DataFrame(
        [
            {"method": "pracmln", "role": "external_mln_backend_consistency", "status": "pending_audit", "reason": "public backend audit is rerun after shard merge", "used_in_primary_results": False},
            {"method": "AMIE+", "role": "external_rule_learner", "status": "blocked", "reason": "official executable and pinned commit not present in workspace", "used_in_primary_results": False},
            {"method": "AnyBURL", "role": "external_rule_learner", "status": "blocked", "reason": "official executable and pinned commit not present in workspace", "used_in_primary_results": False},
            {"method": "RNNLogic", "role": "neural_symbolic_baseline", "status": "blocked", "reason": "official checkpoint and evaluation adapter not present in workspace", "used_in_primary_results": False},
        ]
    )
    external["run_id"] = final_run_id
    external["config_hash"] = config_hash
    external["code_hash"] = code_hash
    _write_csv(output / "baselines/external/status.csv", external)
    real_status = pd.DataFrame(
        [
            {"dataset": name, "status": "not_run", "reason": "new grounded-MLN real-task adapter remains outstanding; no sealed historical result reused", "used_in_primary_results": False}
            for name in ("UW-CSE", "Kinships", "CoDEx-S", "FB15k-237", "WN18RR", "Cora", "Protein")
        ]
    )
    real_status["run_id"] = final_run_id
    real_status["config_hash"] = config_hash
    real_status["code_hash"] = code_hash
    _write_csv(output / "real_tasks/status.csv", real_status)
    _write_json(output / "configs/experiment.json", {"run_id": final_run_id, "settings": settings, "config_hash": config_hash, "code_hash": code_hash})
    _write_json(output / "environment/software.json", {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__})
    _write_json(output / "environment/shard_summaries.json", summaries)
    _write_csv(output / "figure_data/index.csv", pd.DataFrame([{"source": "search/final_structures.csv", "status": "available", "run_id": final_run_id, "config_hash": config_hash, "code_hash": code_hash}]))

    registry = merged_frames["run_registry.csv"]
    registry = pd.concat(
        [registry, pd.DataFrame([{"run_id": final_run_id, "unit": "merge", "world_id": "GLOBAL", "dataset": "synthetic_rigorous", "method": "SYSTEM", "variant": "merged", "seed": -1, "split": "orchestration", "config_hash": config_hash, "code_hash": code_hash, "start_time_unix": time.time(), "end_time_unix": time.time(), "status": "complete", "error": "none"}])],
        ignore_index=True,
    )
    _write_csv(output / "run_registry.csv", registry)

    final = pd.read_csv(output / "search/final_structures.csv")
    worlds = pd.read_csv(output / "synthetic/worlds.csv")
    expected_final_rows = int(
        worlds["world_split"].eq("test").sum()
        * final["seed"].nunique()
        * final["method"].nunique()
    )
    leakage = pd.read_csv(output / "audits/data_leakage_audit.csv")
    replay = pd.read_csv(output / "audits/replay_audit.csv")
    summary = {
        "run_id": final_run_id,
        "config_hash": config_hash,
        "code_hash": code_hash,
        "world_count": int(len(worlds)),
        "algorithm_seed_count": int(final["seed"].nunique()),
        "successful_final_rows": int(len(final)),
        "expected_final_rows": expected_final_rows,
        "failed_registry_rows": int((registry["status"] == "failed").sum()),
        "leakage_audit_pass": bool(leakage.empty or leakage["test_access_allowed"].all()),
        "replay_audit_pass": bool(replay.empty or replay["replay_consistent"].all()),
        "all_numeric_finite": True,
        "external_baseline_status": "blocked_records_explicit",
        "real_task_status": "not_run_records_explicit",
    }
    for path in output.rglob("*.csv"):
        if path.stat().st_size <= 2:
            continue
        frame = pd.read_csv(path)
        numeric = frame.select_dtypes(include=[np.number])
        if not numeric.empty and not np.isfinite(numeric.to_numpy(dtype=float)).all():
            summary["all_numeric_finite"] = False
    summary["all_checks_pass"] = bool(
        summary["world_count"]
        == int(settings["world_count_per_difficulty"]) * len(settings["difficulties"])
        and summary["algorithm_seed_count"] == len(settings["algorithm_seeds"])
        and summary["successful_final_rows"] == summary["expected_final_rows"]
        and summary["failed_registry_rows"] == 0
        and summary["leakage_audit_pass"]
        and summary["replay_audit_pass"]
        and summary["all_numeric_finite"]
    )
    _write_json(output / "run_summary.json", summary)
    manifest_rows = []
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "manifest.csv":
            manifest_rows.append({"relative_path": path.relative_to(output).as_posix(), "bytes": path.stat().st_size, "sha256": _sha256(path), "run_id": final_run_id, "config_hash": config_hash, "code_hash": code_hash, "status": "complete"})
    _write_csv(output / "manifest.csv", pd.DataFrame(manifest_rows))
    return rebuild_ledger(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=Path, default=PROJECT_ROOT / "tmp" / "experiment_shards")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "raw_data")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--keep-shards", action="store_true")
    args = parser.parse_args()
    result = merge(args.shards.resolve(), args.output.resolve(), args.config.resolve())
    if result["all_checks_pass"] and not args.keep_shards:
        shards = args.shards.resolve()
        temporary_root = (PROJECT_ROOT / "tmp").resolve()
        if temporary_root not in shards.parents:
            raise RuntimeError(f"Refusing to remove shard directory outside tmp: {shards}")
        shutil.rmtree(shards)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Audited runner for the unmodified official TLogic endpoint baseline.

The adapter intentionally does not translate TLogic predictions into the
project's sampled-corruption metrics.  TLogic is retained as an external,
official all-entity temporal-link-ranking endpoint with its own documented
protocol.  Its artefacts, command logs, source hashes, and reported metrics
are copied into an immutable-style raw-data ledger after every successful run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import yaml

from .rigorous_world import stable_hash


METRIC_PATTERNS = {
    "hits_at_1": re.compile(r"Hits@1:\s*([0-9.eE+-]+)"),
    "hits_at_3": re.compile(r"Hits@3:\s*([0-9.eE+-]+)"),
    "hits_at_10": re.compile(r"Hits@10:\s*([0-9.eE+-]+)"),
    "mrr": re.compile(r"MRR:\s*([0-9.eE+-]+)"),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tree_hash(root: Path, patterns: Sequence[str]) -> str:
    files: dict[str, str] = {}
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            if path.is_file():
                files[path.relative_to(root).as_posix()] = _sha256(path)
    if not files:
        raise FileNotFoundError(f"No source files matched {patterns} below {root}")
    return stable_hash(files)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    records = [dict(row) for row in rows]
    fieldnames = sorted({key for row in records for key in row})
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def _copy_file(source: Path, destination: Path) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return {
        "relative_path": destination.as_posix(),
        "bytes": int(destination.stat().st_size),
        "sha256": _sha256(destination),
    }


def _parse_metrics(text: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for name, pattern in METRIC_PATTERNS.items():
        match = pattern.search(text)
        if match is None:
            raise ValueError(f"Official TLogic output has no {name} metric")
        metrics[name] = float(match.group(1))
    values = np.asarray(list(metrics.values()), dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError(f"Official TLogic metrics are invalid: {metrics}")
    return metrics


def _run_command(
    command: Sequence[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    stdout_path: Path,
    stderr_path: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    completed = subprocess.run(
        list(command),
        cwd=str(cwd),
        env=dict(environment),
        text=True,
        capture_output=True,
        check=False,
    )
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stdout_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")
    record = {
        "command": list(command),
        "cwd": str(cwd),
        "return_code": int(completed.returncode),
        "wall_clock_seconds": float(time.perf_counter() - started),
        "stdout_path": stdout_path.as_posix(),
        "stderr_path": stderr_path.as_posix(),
    }
    if completed.returncode != 0:
        raise RuntimeError(
            "Official TLogic command failed: "
            + json.dumps(record, sort_keys=True)
            + "\n"
            + completed.stderr[-4000:]
        )
    return record


def _latest_output(directory: Path, predicate: Any) -> Path:
    matches = [path for path in directory.glob("*") if path.is_file() and predicate(path)]
    if not matches:
        raise FileNotFoundError(f"Expected official TLogic output was not created in {directory}")
    return max(matches, key=lambda path: (path.stat().st_mtime_ns, path.name))


def _ledger_manifest(
    directory: Path,
    *,
    run_id: str,
    config_hash: str,
    code_hash: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.name == "manifest.csv":
            continue
        rows.append(
            {
                "relative_path": path.relative_to(directory).as_posix(),
                "bytes": int(path.stat().st_size),
                "sha256": _sha256(path),
                "run_id": run_id,
                "config_hash": config_hash,
                "code_hash": code_hash,
                "status": "complete",
            }
        )
    return rows


def _refresh_root_manifest(
    ledger_root: Path,
    *,
    ledger_name: str,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    path = ledger_root / "manifest.csv"
    existing: list[dict[str, Any]] = []
    if path.is_file():
        with path.open("r", newline="", encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))
    prefix = f"{ledger_name}/"
    retained = [row for row in existing if not str(row.get("relative_path", "")).startswith(prefix)]
    rooted = [{**row, "relative_path": prefix + str(row["relative_path"])} for row in rows]
    _write_csv(path, [*retained, *rooted])


def _load_settings(config_path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or not isinstance(payload.get("official_tlogic"), Mapping):
        raise ValueError("The config must contain an official_tlogic mapping")
    settings = dict(payload["official_tlogic"])
    required = {"protocol_version", "evidence_tier", "external_repository", "runner", "datasets"}
    missing = sorted(required - set(settings))
    if missing:
        raise ValueError(f"official_tlogic config lacks {missing}")
    return settings


def _source_files(adapter_root: Path, dataset_id: str) -> list[Path]:
    source_files = [
        adapter_root / "README.md",
        adapter_root / "pyproject.toml",
        adapter_root / "poetry.lock",
        *sorted((adapter_root / "mycode").glob("*.py")),
        *sorted((adapter_root / "data" / dataset_id).glob("*")),
    ]
    missing = [path for path in source_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Official TLogic source is incomplete: {missing}")
    return source_files


def run_official_tlogic(
    *,
    project_root: str | Path,
    config_path: str | Path,
    ledger_root: str | Path,
) -> dict[str, Any]:
    """Run the official TLogic learn/apply/evaluate pipeline transactionally."""

    root = Path(project_root).resolve()
    config_file = Path(config_path).resolve()
    ledger = Path(ledger_root).resolve()
    settings = _load_settings(config_file)
    config_hash = stable_hash(settings)
    repository = dict(settings["external_repository"])
    adapter_root = (root / str(repository["source_dir"])).resolve()
    code_hash = _tree_hash(adapter_root, ("README.md", "pyproject.toml", "poetry.lock", "mycode/*.py"))
    run_id = f"official_tlogic_{config_hash[:12]}"
    staging = root / "tmp" / "official_tlogic_staging" / stable_hash(
        {"ledger": ledger.as_posix(), "config": config_hash}
    )[:16]
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    configured_commit = str(repository["commit"])
    observed_commit = subprocess.check_output(
        ["git", "-C", str(adapter_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if observed_commit != configured_commit:
        raise RuntimeError(
            f"Official TLogic commit mismatch: expected {configured_commit}, found {observed_commit}"
        )
    python_executable = (root / str(repository["python_executable"])).resolve()
    if not python_executable.is_file():
        raise FileNotFoundError(f"Configured isolated Python is absent: {python_executable}")
    version_probe = subprocess.check_output(
        [str(python_executable), "-c", "import numpy, pandas, joblib; print(numpy.__version__); print(pandas.__version__); print(joblib.__version__)"],
        text=True,
    ).splitlines()
    expected_versions = dict(repository.get("dependencies", {}))
    observed_versions = dict(zip(("numpy", "pandas", "joblib"), version_probe))
    if any(str(observed_versions[name]) != str(expected_versions[name]) for name in expected_versions):
        raise RuntimeError(
            f"TLogic compatibility environment mismatch: expected={expected_versions}, observed={observed_versions}"
        )

    source_hash_before = _tree_hash(adapter_root, ("README.md", "pyproject.toml", "poetry.lock", "mycode/*.py"))
    runner = dict(settings["runner"])
    environment = dict(os.environ)
    environment.update({"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    mycode = adapter_root / "mycode"
    result_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    command_rows: list[dict[str, Any]] = []

    for dataset_config in settings["datasets"]:
        dataset = dict(dataset_config)
        dataset_id = str(dataset["dataset_id"])
        output_dir = adapter_root / "output" / dataset_id
        # Generated output is not source code.  Clearing it prevents a stale
        # filename from being selected while retaining a single current run.
        if output_dir.exists():
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        dataset_stage = staging / "datasets" / dataset_id
        input_stage = dataset_stage / "input"
        for source in _source_files(adapter_root, dataset_id):
            if source.is_relative_to(adapter_root / "data" / dataset_id):
                destination = input_stage / source.name
                artifact_kind = "official_dataset_input"
            else:
                destination = dataset_stage / "official_source" / source.relative_to(adapter_root)
                artifact_kind = "official_source"
            copied = _copy_file(source, destination)
            source_rows.append(
                {
                    "dataset": dataset_id,
                    "artifact_kind": artifact_kind,
                    "source_path": source.relative_to(adapter_root).as_posix(),
                    "ledger_path": destination.relative_to(staging).as_posix(),
                    **copied,
                }
            )

        lengths = [str(int(value)) for value in runner["rule_lengths"]]
        learn = [
            str(python_executable), "learn.py", "-d", dataset_id, "-l", *lengths,
            "-n", str(int(runner["num_walks"])), "--transition_distr", str(runner["transition_distribution"]),
            "-p", str(int(runner["num_processes"])), "-s", str(int(runner["seed"])),
        ]
        learn_record = _run_command(
            learn,
            cwd=mycode,
            environment=environment,
            stdout_path=dataset_stage / "logs" / "learn.stdout.log",
            stderr_path=dataset_stage / "logs" / "learn.stderr.log",
        )
        rules = _latest_output(output_dir, lambda path: path.name.endswith("_rules.json"))
        apply = [
            str(python_executable), "apply.py", "-d", dataset_id, "-r", rules.name,
            "-l", *lengths, "-w", str(int(dataset["window"])),
            "--top_k", str(int(runner["top_k"])), "-p", str(int(runner["num_processes"])),
        ]
        apply_record = _run_command(
            apply,
            cwd=mycode,
            environment=environment,
            stdout_path=dataset_stage / "logs" / "apply.stdout.log",
            stderr_path=dataset_stage / "logs" / "apply.stderr.log",
        )
        candidates = _latest_output(
            output_dir,
            lambda path: path.suffix == ".json" and "_cands_" in path.name,
        )
        evaluate = [str(python_executable), "evaluate.py", "-d", dataset_id, "-c", candidates.name]
        evaluate_record = _run_command(
            evaluate,
            cwd=mycode,
            environment=environment,
            stdout_path=dataset_stage / "logs" / "evaluate.stdout.log",
            stderr_path=dataset_stage / "logs" / "evaluate.stderr.log",
        )
        evaluation = _latest_output(output_dir, lambda path: path.name.endswith("_eval.txt"))
        metrics = _parse_metrics(evaluation.read_text(encoding="utf-8"))

        generated_stage = dataset_stage / "official_output"
        generated_records = []
        for artifact in sorted(output_dir.iterdir()):
            if artifact.is_file():
                destination = generated_stage / artifact.name
                copied = _copy_file(artifact, destination)
                generated_records.append({"name": artifact.name, **copied})
        command_rows.extend(
            {
                "dataset": dataset_id,
                "stage": stage,
                **record,
                "command_json": json.dumps(record["command"]),
                "used_test_for_selection": False,
                "test_access_role": "official_final_test_only",
            }
            for stage, record in (("learn", learn_record), ("apply", apply_record), ("evaluate", evaluate_record))
        )
        result_rows.append(
            {
                "dataset": dataset_id,
                "display_name": str(dataset.get("display_name", dataset_id)),
                "method": "TLogic (official)",
                "protocol": "official_all_entity_temporal_link_ranking",
                "metric_protocol_comparable_to_concf_sampled_corruption": False,
                "official_source_commit": observed_commit,
                "rule_lengths": json.dumps([int(value) for value in runner["rule_lengths"]]),
                "num_walks": int(runner["num_walks"]),
                "transition_distribution": str(runner["transition_distribution"]),
                "window": int(dataset["window"]),
                "top_k": int(runner["top_k"]),
                "num_processes": int(runner["num_processes"]),
                "seed": int(runner["seed"]),
                "rules_file": rules.name,
                "candidates_file": candidates.name,
                "evaluation_file": evaluation.name,
                "generated_artifact_count": len(generated_records),
                "learn_seconds": float(learn_record["wall_clock_seconds"]),
                "apply_seconds": float(apply_record["wall_clock_seconds"]),
                "evaluate_seconds": float(evaluate_record["wall_clock_seconds"]),
                "total_seconds": float(
                    learn_record["wall_clock_seconds"]
                    + apply_record["wall_clock_seconds"]
                    + evaluate_record["wall_clock_seconds"]
                ),
                **metrics,
                "used_test_for_selection": False,
                "test_access": "official_final_test_evaluation",
                "status": "complete",
            }
        )

    source_hash_after = _tree_hash(adapter_root, ("README.md", "pyproject.toml", "poetry.lock", "mycode/*.py"))
    source_unchanged = source_hash_before == source_hash_after == code_hash
    if not source_unchanged:
        raise RuntimeError("Official TLogic source changed during baseline execution")
    _write_csv(staging / "official_metrics.csv", result_rows)
    _write_csv(staging / "source_files.csv", source_rows)
    _write_csv(staging / "commands.csv", command_rows)
    _write_json(
        staging / "execution_metadata.json",
        {
            "run_id": run_id,
            "protocol_version": settings["protocol_version"],
            "evidence_tier": settings["evidence_tier"],
            "config": settings,
            "config_hash": config_hash,
            "official_source_commit": observed_commit,
            "official_source_hash_before": source_hash_before,
            "official_source_hash_after": source_hash_after,
            "official_source_unchanged": source_unchanged,
            "isolated_python": str(python_executable),
            "dependency_versions": observed_versions,
            "environment_overrides": {key: environment[key] for key in ("PYTHONHASHSEED", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
            "metric_boundary": "Official all-entity TLogic metrics are stored separately from ConCF-MLN sampled-corruption classification metrics.",
        },
    )
    summary = {
        "run_id": run_id,
        "protocol_version": settings["protocol_version"],
        "evidence_tier": settings["evidence_tier"],
        "config_hash": config_hash,
        "official_source_commit": observed_commit,
        "official_source_unchanged": source_unchanged,
        "dataset_count": len(result_rows),
        "metric_protocol": "official_all_entity_temporal_link_ranking",
        "comparable_to_project_sampled_corruption_metrics": False,
        "all_metrics_finite": bool(np.isfinite(np.asarray([
            value for row in result_rows for key, value in row.items() if key in METRIC_PATTERNS
        ], dtype=float)).all()),
        "used_test_for_selection": False,
    }
    summary["all_checks_pass"] = bool(
        summary["dataset_count"] == len(settings["datasets"])
        and summary["official_source_unchanged"]
        and summary["all_metrics_finite"]
        and not summary["used_test_for_selection"]
    )
    _write_json(staging / "run_summary.json", summary)
    manifest_rows = _ledger_manifest(
        staging, run_id=run_id, config_hash=config_hash, code_hash=code_hash
    )
    _write_csv(staging / "manifest.csv", manifest_rows)
    if not summary["all_checks_pass"]:
        raise RuntimeError(f"Official TLogic checks failed: {summary}")
    ledger.mkdir(parents=True, exist_ok=True)
    destination = ledger / "official_tlogic"
    backup = root / "tmp" / "official_tlogic_previous" / stable_hash(
        {"ledger": ledger.as_posix(), "config": config_hash}
    )[:16]
    if backup.exists():
        shutil.rmtree(backup)
    if destination.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        destination.replace(backup)
    staging.replace(destination)
    if backup.exists():
        shutil.rmtree(backup)
    _refresh_root_manifest(ledger, ledger_name="official_tlogic", rows=manifest_rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--config", type=Path, default=root / "configs" / "official_tlogic.yaml")
    parser.add_argument("--ledger", type=Path, default=root / "raw_data")
    args = parser.parse_args()
    print(
        json.dumps(
            run_official_tlogic(project_root=root, config_path=args.config, ledger_root=args.ledger),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

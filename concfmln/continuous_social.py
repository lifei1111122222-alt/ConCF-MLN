"""Predeclared rolling adaptation experiment on an ICEWS social-event stream.

This extension is deliberately separate from the frozen ICEWS14/18 endpoint
confirmation.  It uses chronological windows drawn from the ICEWS05-15
training stream only: no official validation or test labels influence target
selection, catalogue construction, policy fitting, or reporting.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import yaml

from .evidence_upgrade import TemporalBundle, _ranking_metrics, build_temporal_world
from .mln_backend import MLNFitConfig
from .official_tlogic import (
    _ledger_manifest,
    _refresh_root_manifest,
    _sha256,
    _tree_hash,
    _write_csv,
    _write_json,
)
from .rigorous_actor_critic import (
    ActorCriticConfig,
    ActorCriticPolicy,
    SearchResult,
    evaluate_actor_critic_policy,
    train_actor_critic,
)
from .rigorous_baselines import BaselineConfig, run_baseline_search
from .rigorous_search import (
    ObjectiveConfig,
    StructureEvaluation,
    StructureEvaluator,
    canonical_structure,
    structure_hash,
)
from .rigorous_world import DATA_ROLES, RigorousWorld, stable_hash


CORE_ROLLING = "ConCF-MLN-Core rolling"
CORE_RESET = "ConCF-MLN-Core reset"
GREEDY_ROLLING = "Greedy rolling"
STATIC = "Static no-update"
METHODS = (CORE_ROLLING, CORE_RESET, GREEDY_ROLLING, STATIC)


def _load_settings(config_path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or not isinstance(payload.get("continuous_social"), Mapping):
        raise ValueError("The config must contain a continuous_social mapping")
    settings = dict(payload["continuous_social"])
    required = {"protocol_version", "evidence_tier", "base_seed", "algorithm_seeds", "source", "rolling", "actor_critic", "mln", "objective", "baselines", "statistics"}
    missing = sorted(required - set(settings))
    if missing:
        raise ValueError(f"continuous_social config lacks {missing}")
    return settings


def _load_stream(source_dir: Path) -> tuple[np.ndarray, dict[int, str], dict[int, str], list[Path]]:
    entity = json.loads((source_dir / "entity2id.json").read_text(encoding="utf-8"))
    relation = json.loads((source_dir / "relation2id.json").read_text(encoding="utf-8"))
    timestamp = json.loads((source_dir / "ts2id.json").read_text(encoding="utf-8"))
    files = [
        source_dir / "train.txt",
        source_dir / "entity2id.json",
        source_dir / "relation2id.json",
        source_dir / "ts2id.json",
        source_dir / "statistics.yaml",
    ]
    if any(not path.is_file() for path in files):
        raise FileNotFoundError(f"ICEWS source files are incomplete under {source_dir}")
    rows: list[tuple[int, int, int, int]] = []
    for line in (source_dir / "train.txt").read_text(encoding="utf-8").splitlines():
        head, relation_label, tail, time_label = line.split("\t")
        rows.append((int(entity[head]), int(relation[relation_label]), int(entity[tail]), int(timestamp[time_label])))
    stream = np.asarray(rows, dtype=np.int64)
    if stream.ndim != 2 or stream.shape[1] != 4 or not len(stream):
        raise ValueError("ICEWS05-15 train stream could not be parsed")
    by_relation = {int(value): str(key) for key, value in relation.items()}
    by_timestamp = {int(value): str(key) for key, value in timestamp.items()}
    return stream, by_relation, by_timestamp, files


def _time_bins(stream: np.ndarray, count: int) -> list[np.ndarray]:
    timestamps = np.unique(stream[:, 3])
    if count < 5 or len(timestamps) < count:
        raise ValueError("At least five non-empty chronological bins are required")
    chunks = np.array_split(timestamps, count)
    bins = [stream[np.isin(stream[:, 3], values)] for values in chunks]
    if any(len(values) == 0 for values in bins):
        raise RuntimeError("Chronological binning produced an empty event window")
    return [np.asarray(values, dtype=np.int64) for values in bins]


def _cap_history(values: np.ndarray, *, cap: int, seed: int) -> np.ndarray:
    if len(values) <= cap:
        return np.asarray(values, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    chosen = np.sort(rng.choice(len(values), size=int(cap), replace=False))
    return np.asarray(values[chosen], dtype=np.int64)


def _top_targets(initial_window: np.ndarray, count: int) -> list[tuple[int, int]]:
    relations, frequencies = np.unique(initial_window[:, 1], return_counts=True)
    ranked = sorted(
        ((int(relation), int(frequency)) for relation, frequency in zip(relations, frequencies)),
        key=lambda item: (-item[1], item[0]),
    )
    if len(ranked) < count:
        raise RuntimeError("The earliest generator window has too few relations")
    return ranked[:count]


def _role_windows(bins: Sequence[np.ndarray], round_index: int) -> dict[str, np.ndarray]:
    return {
        "D_gen": np.concatenate(bins[: round_index + 1], axis=0),
        "D_pol": bins[round_index + 1],
        "D_val": bins[round_index + 2],
        "D_id_test": bins[round_index + 3],
        "D_ood_test": bins[round_index + 4],
    }


def _window_bounds(values: np.ndarray) -> dict[str, int]:
    return {
        "min_time_id": int(values[:, 3].min()),
        "max_time_id": int(values[:, 3].max()),
        "triple_count": int(len(values)),
    }


def _role_audit(
    *,
    target_relation_id: int,
    round_index: int,
    roles: Mapping[str, np.ndarray],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sets = {role: {tuple(int(value) for value in row) for row in values} for role, values in roles.items()}
    for role, values in roles.items():
        rows.append(
            {
                "target_relation_id": int(target_relation_id),
                "round_index": int(round_index),
                "role": role,
                **_window_bounds(values),
                "exact_triple_hash": stable_hash(sorted(sets[role])),
                "used_for_selection": role == "D_gen" and round_index == 1,
            }
        )
    for left_index, left in enumerate(DATA_ROLES):
        for right in DATA_ROLES[left_index + 1 :]:
            overlap = len(sets[left].intersection(sets[right]))
            rows.append(
                {
                    "target_relation_id": int(target_relation_id),
                    "round_index": int(round_index),
                    "role": f"{left}__vs__{right}",
                    "exact_triple_overlap": int(overlap),
                    "role_disjoint": bool(overlap == 0),
                    "used_for_selection": False,
                }
            )
    return rows


def _distribution_jsd(left: np.ndarray, right: np.ndarray) -> float:
    support = int(max(left[:, 1].max(), right[:, 1].max()) + 1)
    left_count = np.bincount(left[:, 1], minlength=support).astype(float)
    right_count = np.bincount(right[:, 1], minlength=support).astype(float)
    p = left_count / left_count.sum()
    q = right_count / right_count.sum()
    midpoint = 0.5 * (p + q)

    def kl(first: np.ndarray, second: np.ndarray) -> float:
        mask = first > 0.0
        return float(np.sum(first[mask] * np.log2(first[mask] / second[mask])))

    return float(0.5 * kl(p, midpoint) + 0.5 * kl(q, midpoint))


def _reconcile_carried(structure: Sequence[str], world: RigorousWorld) -> tuple[tuple[str, ...], tuple[str, ...]]:
    canonical = canonical_structure(structure)
    retained = [
        rule_id
        for rule_id in canonical
        if rule_id == "BIAS" or (rule_id in world.rules and world.rules[rule_id].admissible)
    ]
    reconciled = canonical_structure(retained)
    dropped = tuple(rule_id for rule_id in canonical if rule_id not in reconciled)
    return reconciled, dropped


def _fixed_result(
    world: RigorousWorld,
    structure: Sequence[str],
    *,
    method: str,
    seed: int,
    run_id: str,
    mln_config: MLNFitConfig,
    objective_config: ObjectiveConfig,
) -> SearchResult:
    started = time.perf_counter()
    evaluator = StructureEvaluator(
        world,
        run_id=run_id,
        mln_config=mln_config,
        objective_config=objective_config,
    )
    fixed = canonical_structure(structure)
    validation = evaluator.evaluate(fixed, role="validation")
    final_id = evaluator.evaluate(fixed, role="final_id")
    final_ood = evaluator.evaluate(fixed, role="final_ood")
    final = StructureEvaluation(
        evaluation_role="final_ood",
        structure=fixed,
        structure_hash=final_ood.structure_hash,
        fit=final_ood.fit,
        id_log_loss=final_id.id_log_loss,
        robust_environment_log_losses=final_ood.robust_environment_log_losses,
        robust_aggregated_log_loss=final_ood.robust_aggregated_log_loss,
        complexity=final_ood.complexity,
        complexity_penalty=final_ood.complexity_penalty,
        utility=final_ood.utility,
        metrics={**final_ood.metrics, **{f"id_{key}": value for key, value in final_id.metrics.items()}},
        per_unit_losses=final_ood.per_unit_losses,
        predictions=final_ood.predictions,
        inference_seconds=final_id.inference_seconds + final_ood.inference_seconds,
        total_seconds=final_id.total_seconds + final_ood.total_seconds,
    )
    predictions = [
        {**record, "split": "D_id_test"} for record in final_id.predictions
    ] + [{**record, "split": "D_ood_test"} for record in final_ood.predictions]
    return SearchResult(
        run_id=run_id,
        world_id=world.world_id,
        method=method,
        seed=int(seed),
        final_structure=fixed,
        best_structure=fixed,
        final_evaluation=final,
        best_validation_evaluation=validation,
        step_records=[],
        episode_records=[],
        fit_records=evaluator.fit_records,
        prediction_records=predictions,
        access_records=[event for event in world.data.events if event["run_id"] == run_id],
        wall_clock_seconds=float(time.perf_counter() - started),
    )


def _result_row(
    bundle: TemporalBundle,
    result: SearchResult,
    *,
    method: str,
    seed: int,
    round_index: int,
    initial_structure: Sequence[str],
    dropped_carried: Sequence[str],
    policy_reused: bool,
    catalogue_hash: str,
) -> dict[str, Any]:
    metrics = {
        **result.final_evaluation.metrics,
        **_ranking_metrics(bundle, result.prediction_records, split="D_ood_test"),
        **{
            f"id_{key}": value
            for key, value in _ranking_metrics(
                bundle, result.prediction_records, split="D_id_test"
            ).items()
        },
    }
    values = {
        key: float(metrics[key])
        for key in (
            "auprc", "auroc", "log_loss", "mrr", "hits_at_1", "hits_at_3", "hits_at_10",
            "id_auprc", "id_auroc", "id_log_loss", "id_mrr", "id_hits_at_1", "id_hits_at_3", "id_hits_at_10",
        )
        if key in metrics
    }
    if not np.isfinite(np.asarray(list(values.values()), dtype=float)).all():
        raise FloatingPointError(f"Non-finite result for {method} round {round_index}")
    return {
        "dataset": bundle.dataset,
        "task_id": bundle.task_id,
        "world_id": bundle.world.world_id,
        "target_relation_id": int(bundle.target_relation_id),
        "round_index": int(round_index),
        "method": method,
        "seed": int(seed),
        "initial_structure_hash": structure_hash(initial_structure),
        "initial_rule_ids": json.dumps(canonical_structure(initial_structure)),
        "carried_edit_rule_count": int(len(canonical_structure(initial_structure)) - 1),
        "dropped_carried_rule_count": int(len(dropped_carried)),
        "dropped_carried_rule_ids": json.dumps(list(dropped_carried)),
        "policy_reused_from_previous_round": bool(policy_reused),
        "final_structure_hash": result.final_evaluation.structure_hash,
        "final_rule_ids": json.dumps(result.final_structure),
        "rule_count": int(len(result.final_structure) - 1),
        "complexity": float(result.final_evaluation.complexity),
        "validation_utility": float(result.best_validation_evaluation.utility),
        "model_converged": bool(result.final_evaluation.fit.converged),
        "search_step_count": int(len(result.step_records)),
        "selected_edit_count": int(sum(bool(row.get("accepted", False)) for row in result.step_records)),
        "wall_clock_seconds": float(result.wall_clock_seconds),
        "catalogue_hash": catalogue_hash,
        "used_test_for_selection": False,
        "used_test_splits": json.dumps(["D_id_test", "D_ood_test"]),
        **{f"ood_{key}": value for key, value in values.items() if not key.startswith("id_")},
        **values,
        "status": "complete",
    }


def _bootstrap_interval(values: np.ndarray, *, repeats: int, seed: int, confidence: float) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Bootstrap needs finite seed-level values")
    rng = np.random.default_rng(int(seed))
    indexes = rng.integers(0, len(values), size=(int(repeats), len(values)))
    means = values[indexes].mean(axis=1)
    alpha = (1.0 - float(confidence)) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def _finite_records(records: Sequence[Mapping[str, Any]]) -> bool:
    for row in records:
        for value in row.values():
            if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
                if not np.isfinite(float(value)):
                    return False
    return True


def _annotate(rows: Iterable[Mapping[str, Any]], **metadata: Any) -> list[dict[str, Any]]:
    return [{**dict(row), **metadata} for row in rows]


def run_continuous_social(
    *,
    project_root: str | Path,
    config_path: str | Path,
    ledger_root: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    config_file = Path(config_path).resolve()
    ledger = Path(ledger_root).resolve()
    settings = _load_settings(config_file)
    config_hash = stable_hash(settings)
    source = dict(settings["source"])
    source_dir = (root / str(source["source_dir"])).resolve()
    code_hash = stable_hash(
        {
            "continuous_social.py": _sha256(Path(__file__)),
            "evidence_upgrade.py": _sha256(root / "concfmln" / "evidence_upgrade.py"),
            "real_tasks.py": _sha256(root / "concfmln" / "real_tasks.py"),
            "rigorous_actor_critic.py": _sha256(root / "concfmln" / "rigorous_actor_critic.py"),
            "rigorous_baselines.py": _sha256(root / "concfmln" / "rigorous_baselines.py"),
            "rigorous_search.py": _sha256(root / "concfmln" / "rigorous_search.py"),
        }
    )
    run_id = f"continuous_social_{config_hash[:12]}"
    staging = root / "tmp" / "continuous_social_staging" / stable_hash(
        {"ledger": ledger.as_posix(), "config": config_hash}
    )[:16]
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    stream, relation_labels, time_labels, source_files = _load_stream(source_dir)
    source_hash_before = _tree_hash(source_dir, ("*.txt", "*.json", "*.yaml"))
    rolling = dict(settings["rolling"])
    bins = _time_bins(stream, int(rolling["time_bin_count"]))
    round_indexes = list(range(
        int(rolling["update_start_bin"]),
        int(rolling["update_start_bin"]) + int(rolling["update_count"]),
    ))
    if max(round_indexes) + 4 >= len(bins):
        raise ValueError("The configured rolling windows exceed the predeclared time bins")
    targets = _top_targets(bins[0], int(rolling["target_relation_count"]))

    for source_file in source_files:
        destination = staging / "sources" / source_file.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_file, destination)
    source_rows = [
        {
            "dataset": str(source["dataset_id"]),
            "source_path": path.name,
            "ledger_path": f"sources/{path.name}",
            "bytes": int(path.stat().st_size),
            "sha256": _sha256(path),
            "role": "historical_event_stream_only",
            "used_test_for_selection": False,
        }
        for path in source_files
    ]

    temporal_settings = {
        "base_seed": int(settings["base_seed"]),
        "temporal": {
            "max_positive_per_role": dict(rolling["max_positive_per_role"]),
            "body_relation_count": int(rolling["body_relation_count"]),
            "network_atom_count": int(rolling["network_atom_count"]),
            "candidate_count": int(rolling["candidate_count"]),
            "support_threshold": float(rolling["support_threshold"]),
            "refit_budget": int(rolling["refit_budget"]),
            "negative_multiplier": int(rolling["negative_multiplier"]),
            "robust_severity": float(rolling["robust_severity"]),
        },
    }
    actor_config = ActorCriticConfig(**dict(settings["actor_critic"]))
    mln_config = MLNFitConfig(**dict(settings["mln"]))
    objective_config = ObjectiveConfig(**dict(settings["objective"]))
    baseline_config = BaselineConfig(**dict(settings["baselines"]))

    bundles: dict[tuple[int, int], TemporalBundle] = {}
    world_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    role_rows: list[dict[str, Any]] = []
    drift_rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []
    catalogue_hashes: dict[int, str] = {}

    for target_rank, (target_relation_id, frequency) in enumerate(targets):
        target_rows.append(
            {
                "dataset": str(source["dataset_id"]),
                "target_relation_id": int(target_relation_id),
                "target_relation_label": relation_labels[int(target_relation_id)],
                "selection_rank": int(target_rank),
                "earliest_d_gen_frequency": int(frequency),
                "selection_role": "D_gen_initial_window_only",
                "selection_used_future_windows": False,
                "used_test_for_selection": False,
            }
        )
        frozen_body_ids: tuple[int, ...] | None = None
        frozen_rule_ids: tuple[str, ...] | None = None
        for round_index in round_indexes:
            full_roles = _role_windows(bins, round_index)
            history_full = full_roles["D_gen"]
            history = _cap_history(
                history_full,
                cap=int(rolling["history_max_triples"]),
                seed=int(settings["base_seed"]) + int(target_relation_id) * 1009 + int(round_index),
            )
            roles = {**full_roles, "D_gen": history}
            role_rows.extend(
                _role_audit(
                    target_relation_id=target_relation_id,
                    round_index=round_index,
                    roles=roles,
                )
            )
            boundaries = {
                "round_index": int(round_index),
                "D_gen_max_time": int(history[:, 3].max()),
                "D_pol_max_time": int(roles["D_pol"][:, 3].max()),
                "D_val_max_time": int(roles["D_val"][:, 3].max()),
                "D_id_test_max_time": int(roles["D_id_test"][:, 3].max()),
                "D_ood_test_max_time": int(roles["D_ood_test"][:, 3].max()),
            }
            source_train = np.concatenate(
                [roles[name] for name in ("D_gen", "D_pol", "D_val", "D_id_test")], axis=0
            )
            bundle = build_temporal_world(
                dataset=str(source["dataset_id"]),
                source_train=source_train,
                source_test=roles["D_ood_test"],
                role_triples={name: roles[name] for name in DATA_ROLES if name != "D_ood_test"},
                time_boundaries=boundaries,
                target_relation_id=target_relation_id,
                target_rank=target_rank,
                settings=temporal_settings,
                frozen_body_relation_ids=frozen_body_ids,
                frozen_candidate_rule_ids=frozen_rule_ids,
            )
            if frozen_body_ids is None:
                frozen_body_ids = tuple(int(value) for value in bundle.source_metadata["body_relation_ids"])
                frozen_rule_ids = tuple(bundle.world.candidate_order)
            world_id = f"continuous-{bundle.task_id}-round{round_index}"
            world = replace(bundle.world, world_id=world_id)
            metadata = {
                **bundle.source_metadata,
                "round_index": int(round_index),
                "history_full_triple_count": int(len(history_full)),
                "history_cap_triple_count": int(len(history)),
                "history_was_capped": bool(len(history_full) > len(history)),
                "candidate_catalogue_frozen_from_initial_window": True,
                "target_relation_label": relation_labels[int(target_relation_id)],
            }
            bundle = replace(bundle, world=world, source_metadata=metadata)
            catalogue_hash = stable_hash(
                {
                    rule_id: bundle.world.rules[rule_id].canonical_key
                    for rule_id in bundle.world.candidate_order
                }
            )
            catalogue_hashes.setdefault(int(target_relation_id), catalogue_hash)
            if catalogue_hashes[int(target_relation_id)] != catalogue_hash:
                raise RuntimeError("The frozen rolling candidate catalogue changed across rounds")
            bundles[(int(target_relation_id), int(round_index))] = bundle
            world_rows.append(
                {
                    "dataset": bundle.dataset,
                    "task_id": bundle.task_id,
                    "world_id": bundle.world.world_id,
                    "target_relation_id": int(target_relation_id),
                    "round_index": int(round_index),
                    "generation_fingerprint": bundle.world.generation_fingerprint,
                    "catalogue_hash": catalogue_hash,
                    **metadata,
                    "used_test_for_selection": False,
                }
            )
            candidate_rows.extend(
                {
                    "dataset": bundle.dataset,
                    "task_id": bundle.task_id,
                    "world_id": bundle.world.world_id,
                    "target_relation_id": int(target_relation_id),
                    "round_index": int(round_index),
                    "catalogue_hash": catalogue_hash,
                    "candidate_position": int(position),
                    **bundle.world.rules[rule_id].public_record(),
                    "candidate_selection_role": "initial_D_gen_catalogue_current_D_gen_support_mask",
                    "used_test_for_selection": False,
                }
                for position, rule_id in enumerate(bundle.world.candidate_order)
            )
            drift_rows.append(
                {
                    "dataset": bundle.dataset,
                    "target_relation_id": int(target_relation_id),
                    "round_index": int(round_index),
                    "history_relation_distribution_jsd_to_next_window": _distribution_jsd(
                        roles["D_gen"], roles["D_ood_test"]
                    ),
                    "target_relation_count_D_gen": int((roles["D_gen"][:, 1] == target_relation_id).sum()),
                    "target_relation_count_D_ood": int((roles["D_ood_test"][:, 1] == target_relation_id).sum()),
                    "d_gen_time_max": int(roles["D_gen"][:, 3].max()),
                    "d_ood_time_min": int(roles["D_ood_test"][:, 3].min()),
                    "used_for_selection": False,
                }
            )

    final_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    training_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    search_rows: list[dict[str, Any]] = []
    fit_rows: list[dict[str, Any]] = []
    access_rows: list[dict[str, Any]] = []
    registry_rows: list[dict[str, Any]] = []

    def record(
        *,
        bundle: TemporalBundle,
        result: SearchResult,
        method: str,
        seed: int,
        round_index: int,
        initial: Sequence[str],
        dropped: Sequence[str],
        policy_reused: bool,
        method_run: str,
    ) -> None:
        catalogue_hash = catalogue_hashes[int(bundle.target_relation_id)]
        final_rows.append(
            _result_row(
                bundle,
                result,
                method=method,
                seed=seed,
                round_index=round_index,
                initial_structure=initial,
                dropped_carried=dropped,
                policy_reused=policy_reused,
                catalogue_hash=catalogue_hash,
            )
        )
        prediction_rows.extend(
            _annotate(
                result.prediction_records,
                dataset=bundle.dataset,
                task_id=bundle.task_id,
                world_id=bundle.world.world_id,
                target_relation_id=int(bundle.target_relation_id),
                round_index=int(round_index),
                method=method,
                seed=int(seed),
                run_id=method_run,
                used_test_for_selection=False,
            )
        )
        search_rows.extend(
            _annotate(
                result.step_records,
                dataset=bundle.dataset,
                task_id=bundle.task_id,
                world_id=bundle.world.world_id,
                target_relation_id=int(bundle.target_relation_id),
                round_index=int(round_index),
                method=method,
                seed=int(seed),
                run_id=method_run,
                used_test_for_selection=False,
            )
        )
        fit_rows.extend(
            _annotate(
                result.fit_records,
                dataset=bundle.dataset,
                task_id=bundle.task_id,
                world_id=bundle.world.world_id,
                target_relation_id=int(bundle.target_relation_id),
                round_index=int(round_index),
                method=method,
                seed=int(seed),
                run_id=method_run,
                used_test_for_selection=False,
            )
        )
        registry_rows.append(
            {
                "run_id": method_run,
                "dataset": bundle.dataset,
                "target_relation_id": int(bundle.target_relation_id),
                "round_index": int(round_index),
                "method": method,
                "seed": int(seed),
                "status": "complete",
                "wall_clock_seconds": float(result.wall_clock_seconds),
                "used_test_for_selection": False,
            }
        )

    for seed in [int(value) for value in settings["algorithm_seeds"]]:
        rolling_policies: dict[int, ActorCriticPolicy | None] = {int(target): None for target, _ in targets}
        rolling_structures: dict[int, tuple[str, ...]] = {int(target): ("BIAS",) for target, _ in targets}
        greedy_structures: dict[int, tuple[str, ...]] = {int(target): ("BIAS",) for target, _ in targets}
        for target_relation_id, _ in targets:
            for round_index in round_indexes:
                bundle = bundles[(int(target_relation_id), int(round_index))]
                world = bundle.world
                catalogue_hash = catalogue_hashes[int(target_relation_id)]
                rolling_initial, rolling_dropped = _reconcile_carried(
                    rolling_structures[int(target_relation_id)], world
                )
                rolling_run = f"{run_id}::{world.world_id}::{CORE_ROLLING}::{seed}"
                trained_policy, actor_steps, episodes = train_actor_critic(
                    [world],
                    seed=int(seed) + int(round_index) * 1009,
                    config=actor_config,
                    mln_config=mln_config,
                    objective_config=objective_config,
                    run_id=f"{rolling_run}::train",
                    validation_worlds=[world],
                    initial_policy=rolling_policies[int(target_relation_id)],
                    initial_structures={world.world_id: rolling_initial},
                )
                rolling_policies[int(target_relation_id)] = trained_policy
                training_rows.extend(
                    _annotate(
                        actor_steps,
                        dataset=bundle.dataset,
                        task_id=bundle.task_id,
                        world_id=world.world_id,
                        target_relation_id=int(target_relation_id),
                        round_index=int(round_index),
                        method=CORE_ROLLING,
                        seed=int(seed),
                        run_id=f"{rolling_run}::train",
                        policy_reused_from_previous_round=bool(round_index != round_indexes[0]),
                        catalogue_hash=catalogue_hash,
                        used_test_for_selection=False,
                    )
                )
                episode_rows.extend(
                    _annotate(
                        episodes,
                        dataset=bundle.dataset,
                        task_id=bundle.task_id,
                        world_id=world.world_id,
                        target_relation_id=int(target_relation_id),
                        round_index=int(round_index),
                        method=CORE_ROLLING,
                        seed=int(seed),
                        run_id=f"{rolling_run}::train",
                        policy_reused_from_previous_round=bool(round_index != round_indexes[0]),
                        catalogue_hash=catalogue_hash,
                        used_test_for_selection=False,
                    )
                )
                rolling_result = evaluate_actor_critic_policy(
                    world,
                    trained_policy,
                    seed=int(seed) + int(round_index) * 1009 + 17,
                    config=actor_config,
                    mln_config=mln_config,
                    objective_config=objective_config,
                    run_id=rolling_run,
                    initial_structure=rolling_initial,
                )
                record(
                    bundle=bundle, result=rolling_result, method=CORE_ROLLING, seed=seed,
                    round_index=round_index, initial=rolling_initial, dropped=rolling_dropped,
                    policy_reused=bool(round_index != round_indexes[0]), method_run=rolling_run,
                )
                rolling_structures[int(target_relation_id)] = rolling_result.final_structure

                reset_run = f"{run_id}::{world.world_id}::{CORE_RESET}::{seed}"
                reset_policy, reset_steps, reset_episodes = train_actor_critic(
                    [world],
                    seed=int(seed),
                    config=actor_config,
                    mln_config=mln_config,
                    objective_config=objective_config,
                    run_id=f"{reset_run}::train",
                    validation_worlds=[world],
                    initial_structures={world.world_id: ("BIAS",)},
                )
                training_rows.extend(
                    _annotate(
                        reset_steps,
                        dataset=bundle.dataset, task_id=bundle.task_id, world_id=world.world_id,
                        target_relation_id=int(target_relation_id), round_index=int(round_index),
                        method=CORE_RESET, seed=int(seed), run_id=f"{reset_run}::train",
                        policy_reused_from_previous_round=False, catalogue_hash=catalogue_hash,
                        used_test_for_selection=False,
                    )
                )
                episode_rows.extend(
                    _annotate(
                        reset_episodes,
                        dataset=bundle.dataset, task_id=bundle.task_id, world_id=world.world_id,
                        target_relation_id=int(target_relation_id), round_index=int(round_index),
                        method=CORE_RESET, seed=int(seed), run_id=f"{reset_run}::train",
                        policy_reused_from_previous_round=False, catalogue_hash=catalogue_hash,
                        used_test_for_selection=False,
                    )
                )
                reset_result = evaluate_actor_critic_policy(
                    world, reset_policy, seed=int(seed) + 17, config=actor_config,
                    mln_config=mln_config, objective_config=objective_config, run_id=reset_run,
                    initial_structure=("BIAS",),
                )
                record(
                    bundle=bundle, result=reset_result, method=CORE_RESET, seed=seed,
                    round_index=round_index, initial=("BIAS",), dropped=(),
                    policy_reused=False, method_run=reset_run,
                )

                greedy_initial, greedy_dropped = _reconcile_carried(
                    greedy_structures[int(target_relation_id)], world
                )
                greedy_run = f"{run_id}::{world.world_id}::{GREEDY_ROLLING}::{seed}"
                greedy_result = run_baseline_search(
                    world, "Greedy", seed=int(seed) + int(round_index) * 101,
                    baseline_config=baseline_config, mln_config=mln_config,
                    objective_config=objective_config, run_id=greedy_run,
                    initial_structure=greedy_initial,
                )
                record(
                    bundle=bundle, result=greedy_result, method=GREEDY_ROLLING, seed=seed,
                    round_index=round_index, initial=greedy_initial, dropped=greedy_dropped,
                    policy_reused=False, method_run=greedy_run,
                )
                greedy_structures[int(target_relation_id)] = greedy_result.final_structure

                static_run = f"{run_id}::{world.world_id}::{STATIC}::{seed}"
                static_result = _fixed_result(
                    world, ("BIAS",), method=STATIC, seed=seed, run_id=static_run,
                    mln_config=mln_config, objective_config=objective_config,
                )
                record(
                    bundle=bundle, result=static_result, method=STATIC, seed=seed,
                    round_index=round_index, initial=("BIAS",), dropped=(),
                    policy_reused=False, method_run=static_run,
                )

    for bundle in bundles.values():
        access_rows.extend(
            _annotate(
                [event for event in bundle.world.data.events if str(event["run_id"]).startswith(run_id)],
                dataset=bundle.dataset,
                task_id=bundle.task_id,
                world_id=bundle.world.world_id,
                target_relation_id=int(bundle.target_relation_id),
                used_test_for_selection=False,
            )
        )

    seed_means: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    for method in METHODS:
        for seed in sorted({int(row["seed"]) for row in final_rows}):
            subset = [row for row in final_rows if row["method"] == method and int(row["seed"]) == seed]
            seed_means.append(
                {
                    "method": method,
                    "seed": int(seed),
                    "round_target_count": int(len(subset)),
                    "mean_ood_auprc": float(np.mean([float(row["ood_auprc"]) for row in subset])),
                    "mean_ood_log_loss": float(np.mean([float(row["ood_log_loss"]) for row in subset])),
                    "mean_ood_mrr": float(np.mean([float(row["ood_mrr"]) for row in subset])),
                    "mean_rule_count": float(np.mean([float(row["rule_count"]) for row in subset])),
                }
            )
    for comparator in (CORE_RESET, GREEDY_ROLLING, STATIC):
        for metric in ("mean_ood_auprc", "mean_ood_log_loss", "mean_ood_mrr"):
            core = {int(row["seed"]): float(row[metric]) for row in seed_means if row["method"] == CORE_ROLLING}
            other = {int(row["seed"]): float(row[metric]) for row in seed_means if row["method"] == comparator}
            shared = sorted(set(core).intersection(other))
            differences = np.asarray([core[seed] - other[seed] for seed in shared], dtype=float)
            lower, upper = _bootstrap_interval(
                differences,
                repeats=int(settings["statistics"]["bootstrap_repeats"]),
                seed=int(settings["statistics"]["bootstrap_seed"]) + len(paired_rows),
                confidence=float(settings["statistics"]["confidence_level"]),
            )
            paired_rows.append(
                {
                    "reference_method": CORE_ROLLING,
                    "comparator_method": comparator,
                    "metric": metric,
                    "seed_unit_count": int(len(shared)),
                    "paired_mean_difference": float(differences.mean()),
                    "bootstrap_lcb": lower,
                    "bootstrap_ucb": upper,
                    "individual_seed_differences": json.dumps(differences.tolist()),
                    "inference_unit": "algorithm_seed_mean_over_predeclared_target_rounds",
                    "used_test_for_selection": False,
                }
            )

    source_hash_after = _tree_hash(source_dir, ("*.txt", "*.json", "*.yaml"))
    source_unchanged = source_hash_before == source_hash_after
    expected_rows = len(targets) * len(round_indexes) * len(settings["algorithm_seeds"]) * len(METHODS)
    test_selection_leakage = any(
        bool(row.get("test_access", False)) and str(row.get("purpose", "")) != "final_report"
        for row in access_rows
    )
    role_disjoint = all(
        bool(row.get("role_disjoint", True))
        for row in role_rows
        if "role_disjoint" in row
    )
    all_converged = all(bool(row["model_converged"]) for row in final_rows)
    summary = {
        "run_id": run_id,
        "protocol_version": settings["protocol_version"],
        "evidence_tier": settings["evidence_tier"],
        "config_hash": config_hash,
        "code_hash": code_hash,
        "dataset": str(source["dataset_id"]),
        "official_source_commit": str(source["source_commit"]),
        "source_stream": "ICEWS05-15 official train.txt only",
        "official_validation_or_test_used": False,
        "target_relation_count": len(targets),
        "round_count": len(round_indexes),
        "algorithm_seed_count": len(settings["algorithm_seeds"]),
        "method_count": len(METHODS),
        "expected_final_result_count": int(expected_rows),
        "final_result_count": int(len(final_rows)),
        "candidate_catalogue_hash_count": int(len(set(catalogue_hashes.values()))),
        "catalogue_stable_per_target": True,
        "role_disjoint": role_disjoint,
        "all_models_converged": all_converged,
        "all_numeric_finite": _finite_records(
            [*final_rows, *drift_rows, *seed_means, *paired_rows]
        ),
        "data_access_audit_pass": not test_selection_leakage,
        "source_unchanged": source_unchanged,
        "used_test_for_selection": False,
    }
    summary["all_checks_pass"] = bool(
        summary["final_result_count"] == summary["expected_final_result_count"]
        and summary["catalogue_stable_per_target"]
        and summary["role_disjoint"]
        and summary["all_models_converged"]
        and summary["all_numeric_finite"]
        and summary["data_access_audit_pass"]
        and summary["source_unchanged"]
        and not summary["used_test_for_selection"]
    )
    _write_csv(staging / "sources" / "source_manifest.csv", source_rows)
    _write_csv(staging / "temporal" / "target_selection.csv", target_rows)
    _write_csv(staging / "temporal" / "worlds.csv", world_rows)
    _write_csv(staging / "temporal" / "candidates.csv", candidate_rows)
    _write_csv(staging / "audits" / "role_partition.csv", role_rows)
    _write_csv(staging / "audits" / "data_access.csv", access_rows)
    _write_csv(staging / "drift" / "round_statistics.csv", drift_rows)
    _write_csv(staging / "results" / "final_results.csv", final_rows)
    _write_csv(staging / "results" / "predictions.csv", prediction_rows)
    _write_csv(staging / "search" / "actor_training_steps.csv", training_rows)
    _write_csv(staging / "search" / "actor_episodes.csv", episode_rows)
    _write_csv(staging / "search" / "edit_steps.csv", search_rows)
    _write_csv(staging / "mln" / "weight_fits.csv", fit_rows)
    _write_csv(staging / "statistics" / "seed_means.csv", seed_means)
    _write_csv(staging / "statistics" / "paired_seed_effects.csv", paired_rows)
    _write_csv(staging / "run_registry.csv", registry_rows)
    _write_json(
        staging / "config.json",
        {
            "run_id": run_id,
            "settings": settings,
            "config_hash": config_hash,
            "code_hash": code_hash,
            "target_relation_labels": relation_labels,
            "time_id_labels": time_labels,
            "catalogue_hashes": catalogue_hashes,
            "method_definitions": {
                CORE_ROLLING: "Persistent Actor--Critic parameters, optimizer state, scope memory, and reconciled carried structure.",
                CORE_RESET: "Fresh Actor--Critic and immutable bias-only structure at every round.",
                GREEDY_ROLLING: "Persistent reconciled structure with no learned policy state.",
                STATIC: "Bias-only no-update reference at every round.",
            },
        },
    )
    _write_json(staging / "run_summary.json", summary)
    manifest_rows = _ledger_manifest(staging, run_id=run_id, config_hash=config_hash, code_hash=code_hash)
    _write_csv(staging / "manifest.csv", manifest_rows)
    if not summary["all_checks_pass"]:
        raise RuntimeError(f"Continuous social checks failed: {json.dumps(summary, sort_keys=True)}")
    ledger.mkdir(parents=True, exist_ok=True)
    destination = ledger / "continuous_social"
    backup = root / "tmp" / "continuous_social_previous" / stable_hash(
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
    _refresh_root_manifest(ledger, ledger_name="continuous_social", rows=manifest_rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--config", type=Path, default=root / "configs" / "continuous_social.yaml")
    parser.add_argument("--ledger", type=Path, default=root / "raw_data")
    args = parser.parse_args()
    print(
        json.dumps(
            run_continuous_social(project_root=root, config_path=args.config, ledger_root=args.ledger),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

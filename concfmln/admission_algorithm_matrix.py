"""Paired search-backend by ConCF-admission mechanism experiment.

The experiment isolates whether the ConCF admission interface changes the
behavior of three downstream search backends.  It deliberately uses synthetic
relational worlds because invalid and semantically duplicate raw proposals can
be controlled, paired, and audited exactly.  Predictive metrics are retained
as secondary outcomes; the primary endpoint is whether the same raw proposal
pool exposes invalid or duplicate edits when the formal admission layer is
removed.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from .admission_robustness import (
    ABLATION_DIFFICULTIES,
    _added_rule_ids_from_action,
    _clone_world_for_ablation,
    _finite_mapping,
)
from .mln_backend import MLNFitConfig
from .official_tlogic import (
    _ledger_manifest,
    _refresh_root_manifest,
    _sha256,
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
from .rigorous_baselines import (
    BaselineConfig,
    NeuralActionRanker,
    run_baseline_search,
    train_neural_action_ranker,
)
from .rigorous_search import ObjectiveConfig, enumerate_legal_actions
from .rigorous_world import RigorousWorld, generate_rigorous_world, stable_hash


ALGORITHMS = ("Greedy", "Actor-Critic", "Neural-rule-ranker")
CONDITIONS = ("with_concf", "without_concf")
CONDITION_VARIANTS = {
    "with_concf": "FULL_ADMISSION",
    "without_concf": "SEARCH_ONLY",
}


def _load_settings(path: str | Path) -> dict[str, Any]:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or not isinstance(
        payload.get("admission_algorithm_matrix"), Mapping
    ):
        raise ValueError("Configuration must contain admission_algorithm_matrix")
    settings = dict(payload["admission_algorithm_matrix"])
    required = {
        "protocol_version",
        "evidence_tier",
        "base_seed",
        "algorithm_seeds",
        "worlds",
        "actor_critic",
        "neural_ranker",
        "mln",
        "objective",
        "baseline",
        "statistics",
    }
    missing = sorted(required - set(settings))
    if missing:
        raise ValueError(f"Configuration lacks required keys: {missing}")
    worlds = dict(settings["worlds"])
    if tuple(str(value) for value in worlds["difficulties"]) != ABLATION_DIFFICULTIES:
        raise ValueError(f"Difficulty order must be {ABLATION_DIFFICULTIES}")
    if not settings["algorithm_seeds"]:
        raise ValueError("At least one algorithm seed is required")
    for name in ("train_worlds_per_difficulty", "validation_worlds_per_difficulty", "evaluation_worlds_per_difficulty"):
        if int(worlds[name]) <= 0:
            raise ValueError(f"{name} must be positive")
    if int(worlds["refit_budget"]) <= 0 or int(worlds["semantic_alias_count"]) <= 0:
        raise ValueError("World refit budget and semantic alias count must be positive")
    return settings


def _code_hash(root: Path) -> str:
    paths = (
        root / "concfmln" / "admission_algorithm_matrix.py",
        root / "concfmln" / "admission_robustness.py",
        root / "concfmln" / "rigorous_actor_critic.py",
        root / "concfmln" / "rigorous_baselines.py",
        root / "concfmln" / "rigorous_search.py",
        root / "concfmln" / "rigorous_world.py",
        root / "concfmln" / "mln_backend.py",
    )
    return stable_hash(
        {path.relative_to(root).as_posix(): _sha256(path) for path in paths}
    )


def _build_world_partition(
    settings: Mapping[str, Any], *, partition: str, offset: int
) -> list[RigorousWorld]:
    worlds = dict(settings["worlds"])
    count_key = f"{partition}_worlds_per_difficulty"
    count = int(worlds[count_key])
    base_seed = int(settings["base_seed"])
    stride = int(worlds["world_seed_stride"])
    output: list[RigorousWorld] = []
    for difficulty_index, difficulty in enumerate(ABLATION_DIFFICULTIES):
        for local_index in range(count):
            seed = base_seed + offset + difficulty_index * 100_000 + local_index * stride
            output.append(
                generate_rigorous_world(
                    seed,
                    difficulty,
                    world_index=offset // 100 + difficulty_index * 100 + local_index,
                )
            )
    return output


def _condition_world(
    base_world: RigorousWorld,
    *,
    condition: str,
    world_settings: Mapping[str, Any],
) -> tuple[RigorousWorld, dict[str, str], dict[str, bool], int]:
    if condition not in CONDITION_VARIANTS:
        raise ValueError(f"Unknown condition: {condition}")
    return _clone_world_for_ablation(
        base_world,
        variant=CONDITION_VARIANTS[condition],
        semantic_alias_count=int(world_settings["semantic_alias_count"]),
        refit_budget=int(world_settings["refit_budget"]),
    )


def _raw_pool_hash(base_world: RigorousWorld, aliases: Mapping[str, str]) -> str:
    return stable_hash(
        {
            "base_candidate_order": list(base_world.candidate_order),
            "alias_to_original": dict(sorted(aliases.items())),
            "canonical_keys": {
                rule_id: base_world.rules[rule_id].canonical_key
                for rule_id in base_world.candidate_order
            },
        }
    )


def _access_rows(
    worlds: Iterable[RigorousWorld],
    *,
    run_id: str,
    phase: str,
    condition: str,
    algorithm: str,
    seed: int,
    config_hash: str,
    code_hash: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for world in worlds:
        for event_index, event in enumerate(world.data.events):
            rows.append(
                {
                    "matrix_run_id": run_id,
                    "phase": phase,
                    "condition": condition,
                    "algorithm": algorithm,
                    "algorithm_seed": int(seed),
                    "world_id": world.world_id,
                    "event_index": event_index,
                    **dict(event),
                    "used_test_for_selection": bool(
                        event.get("test_access")
                        and event.get("purpose") != "final_report"
                    ),
                    "config_hash": config_hash,
                    "code_hash": code_hash,
                    "status": "complete",
                }
            )
    return rows


def _training_models(
    *,
    train_bases: Sequence[RigorousWorld],
    validation_bases: Sequence[RigorousWorld],
    condition: str,
    seed: int,
    settings: Mapping[str, Any],
    mln_config: MLNFitConfig,
    objective_config: ObjectiveConfig,
    baseline_config: BaselineConfig,
    run_id: str,
    config_hash: str,
    code_hash: str,
) -> tuple[ActorCriticPolicy, NeuralActionRanker, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    world_settings = dict(settings["worlds"])
    actor_config = ActorCriticConfig(**dict(settings["actor_critic"]))
    training_rows: list[dict[str, Any]] = [
        {
            "matrix_run_id": run_id,
            "phase": "training",
            "condition": condition,
            "algorithm": "Greedy",
            "algorithm_seed": int(seed),
            "training_mode": "none",
            "training_world_count": 0,
            "validation_world_count": 0,
            "used_test_for_selection": False,
            "config_hash": config_hash,
            "code_hash": code_hash,
            "status": "complete",
        }
    ]
    access_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []

    actor_train = [
        _condition_world(base, condition=condition, world_settings=world_settings)[0]
        for base in train_bases
    ]
    actor_validation = [
        _condition_world(base, condition=condition, world_settings=world_settings)[0]
        for base in validation_bases
    ]
    actor_run = f"{run_id}::train::{condition}::Actor-Critic::{seed}"
    started = time.perf_counter()
    actor_policy, actor_steps, actor_episodes = train_actor_critic(
        actor_train,
        seed=int(seed),
        config=actor_config,
        mln_config=mln_config,
        objective_config=objective_config,
        run_id=actor_run,
        validation_worlds=actor_validation,
    )
    training_rows.append(
        {
            "matrix_run_id": run_id,
            "run_id": actor_run,
            "phase": "training",
            "condition": condition,
            "algorithm": "Actor-Critic",
            "algorithm_seed": int(seed),
            "training_mode": "D_pol actor-critic",
            "training_world_count": len(actor_train),
            "validation_world_count": len(actor_validation),
            "training_step_count": int(actor_policy.training_steps),
            "selected_epoch": int(actor_policy.selected_epoch),
            "selected_validation_score": float(actor_policy.selected_validation_score),
            "checkpoint_count": int(actor_policy.checkpoint_count),
            "wall_clock_seconds": float(time.perf_counter() - started),
            "used_test_for_selection": False,
            "config_hash": config_hash,
            "code_hash": code_hash,
            "status": "complete",
        }
    )
    trace_rows.extend(
        {
            **row,
            "matrix_run_id": run_id,
            "phase": "actor_training_step",
            "condition": condition,
            "algorithm": "Actor-Critic",
            "algorithm_seed": int(seed),
            "config_hash": config_hash,
            "code_hash": code_hash,
            "status": "complete",
        }
        for row in [*actor_steps, *actor_episodes, *actor_policy.validation_records]
    )
    access_rows.extend(
        _access_rows(
            [*actor_train, *actor_validation],
            run_id=run_id,
            phase="actor_training",
            condition=condition,
            algorithm="Actor-Critic",
            seed=seed,
            config_hash=config_hash,
            code_hash=code_hash,
        )
    )

    neural_train = [
        _condition_world(base, condition=condition, world_settings=world_settings)[0]
        for base in train_bases
    ]
    neural_run = f"{run_id}::train::{condition}::Neural-rule-ranker::{seed}"
    started = time.perf_counter()
    neural_ranker = train_neural_action_ranker(
        neural_train,
        seed=int(seed),
        baseline_config=baseline_config,
        mln_config=mln_config,
        objective_config=objective_config,
        run_id=neural_run,
        hidden_dim=int(settings["neural_ranker"]["hidden_dim"]),
        epochs=int(settings["neural_ranker"]["epochs"]),
        learning_rate=float(settings["neural_ranker"]["learning_rate"]),
    )
    training_rows.append(
        {
            "matrix_run_id": run_id,
            "run_id": neural_run,
            "phase": "training",
            "condition": condition,
            "algorithm": "Neural-rule-ranker",
            "algorithm_seed": int(seed),
            "training_mode": "D_pol supervised action reward regression",
            "training_world_count": len(neural_train),
            "validation_world_count": 0,
            "training_row_count": int(neural_ranker.training_row_count),
            "wall_clock_seconds": float(time.perf_counter() - started),
            "used_test_for_selection": False,
            "config_hash": config_hash,
            "code_hash": code_hash,
            "status": "complete",
        }
    )
    trace_rows.extend(
        {
            **row,
            "matrix_run_id": run_id,
            "phase": "neural_ranker_training_example",
            "condition": condition,
            "algorithm": "Neural-rule-ranker",
            "algorithm_seed": int(seed),
            "config_hash": config_hash,
            "code_hash": code_hash,
            "status": "complete",
        }
        for row in neural_ranker.training_records
    )
    access_rows.extend(
        _access_rows(
            neural_train,
            run_id=run_id,
            phase="neural_ranker_training",
            condition=condition,
            algorithm="Neural-rule-ranker",
            seed=seed,
            config_hash=config_hash,
            code_hash=code_hash,
        )
    )
    return actor_policy, neural_ranker, training_rows, trace_rows, access_rows


def _result_row(
    *,
    base_world: RigorousWorld,
    world: RigorousWorld,
    aliases: Mapping[str, str],
    original_validity: Mapping[str, bool],
    raw_candidate_count: int,
    raw_pool_hash: str,
    condition: str,
    algorithm: str,
    seed: int,
    run_id: str,
    result: SearchResult,
    config_hash: str,
    code_hash: str,
) -> dict[str, Any]:
    active = [rule_id for rule_id in result.final_structure if rule_id != "BIAS"]
    semantic_active = [aliases.get(rule_id, rule_id) for rule_id in active]
    semantic_keys = [world.rules[rule_id].canonical_key for rule_id in active]
    truth = set(world.ground_truth(purpose="final_report", run_id=run_id))
    selected = set(semantic_active)
    true_positive = len(selected.intersection(truth))
    precision = true_positive / max(1, len(selected))
    recall = true_positive / max(1, len(truth))
    f1 = 2.0 * precision * recall / max(1e-15, precision + recall)
    annotations: list[tuple[Mapping[str, Any], list[str]]] = []
    for step in result.step_records:
        annotations.append((step, _added_rule_ids_from_action(str(step["action_id"]))))
    invalid_evaluated = sum(
        sum(int(not original_validity.get(rule_id, True)) for rule_id in rule_ids)
        for _, rule_ids in annotations
    )
    invalid_accepted = sum(
        sum(int(not original_validity.get(rule_id, True)) for rule_id in rule_ids)
        for step, rule_ids in annotations
        if bool(step.get("accepted"))
    )
    aliases_evaluated = sum(
        sum(int(rule_id in aliases) for rule_id in rule_ids)
        for _, rule_ids in annotations
    )
    aliases_accepted = sum(
        sum(int(rule_id in aliases) for rule_id in rule_ids)
        for step, rule_ids in annotations
        if bool(step.get("accepted"))
    )
    metrics = result.final_evaluation.metrics
    test_selection_events = [
        event
        for event in result.access_records
        if bool(event.get("test_access")) and event.get("purpose") != "final_report"
    ]
    row = {
        "matrix_run_id": run_id,
        "base_world_id": base_world.world_id,
        "world_id": world.world_id,
        "difficulty": base_world.factors.difficulty,
        "algorithm": algorithm,
        "algorithm_seed": int(seed),
        "condition": condition,
        "concf_enabled": bool(condition == "with_concf"),
        "admission_variant": CONDITION_VARIANTS[condition],
        "raw_pool_hash": raw_pool_hash,
        "search_pool_hash": stable_hash(list(world.candidate_order)),
        "raw_candidate_count": int(raw_candidate_count),
        "search_candidate_count": int(len(world.candidate_order)),
        "compiler_admitted_candidate_count": int(
            sum(int(world.rules[rule_id].admissible) for rule_id in world.candidate_order)
        ),
        "invalid_candidate_exposed_count": int(
            sum(
                int(world.rules[rule_id].admissible and not original_validity.get(rule_id, True))
                for rule_id in world.candidate_order
            )
        ),
        "semantic_alias_exposed_count": int(
            sum(int(rule_id in aliases) for rule_id in world.candidate_order)
        ),
        "initial_search_action_count": int(
            len(enumerate_legal_actions(world, world.initial_structure))
        ),
        "search_step_count": int(len(result.step_records)),
        "invalid_evaluated_action_count": int(invalid_evaluated),
        "invalid_policy_accepted_action_count": int(invalid_accepted),
        "semantic_alias_evaluated_action_count": int(aliases_evaluated),
        "semantic_alias_policy_accepted_action_count": int(aliases_accepted),
        "final_rule_count": int(len(active)),
        "invalid_selected_rule_count": int(
            sum(int(not original_validity.get(rule_id, True)) for rule_id in active)
        ),
        "final_semantic_duplicate_count": int(len(semantic_keys) - len(set(semantic_keys))),
        "ground_truth_precision": float(precision),
        "ground_truth_recall": float(recall),
        "ground_truth_f1": float(f1),
        "ood_auprc": float(metrics["auprc"]),
        "ood_auroc": float(metrics["auroc"]),
        "ood_log_loss": float(metrics["log_loss"]),
        "ood_macro_f1": float(metrics["macro_f1"]),
        "ood_brier_score": float(metrics["brier_score"]),
        "id_auprc": float(metrics["id_auprc"]),
        "id_log_loss": float(metrics["id_log_loss"]),
        "validation_utility": float(result.best_validation_evaluation.utility),
        "wall_clock_seconds": float(result.wall_clock_seconds),
        "all_models_converged": bool(
            all(bool(record.get("converged", True)) for record in result.fit_records)
        ),
        "audit_contract_available": bool(condition == "with_concf"),
        "audit_trace_completeness": 1.0 if condition == "with_concf" else 0.0,
        "used_test_for_selection": bool(test_selection_events),
        "test_access_event_count": int(
            sum(int(bool(event.get("test_access"))) for event in result.access_records)
        ),
        "final_report_only_test_access": bool(not test_selection_events),
        "config_hash": config_hash,
        "code_hash": code_hash,
        "status": "complete",
    }
    row["all_numeric_finite"] = _finite_mapping(row)
    return row


def _paired_effects(
    results: pd.DataFrame, settings: Mapping[str, Any], run_id: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics = {
        "invalid_evaluated_action_count": -1.0,
        "invalid_policy_accepted_action_count": -1.0,
        "semantic_alias_evaluated_action_count": -1.0,
        "semantic_alias_policy_accepted_action_count": -1.0,
        "invalid_selected_rule_count": -1.0,
        "final_semantic_duplicate_count": -1.0,
        "ground_truth_f1": 1.0,
        "ood_auprc": 1.0,
        "ood_log_loss": -1.0,
        "final_rule_count": -1.0,
    }
    seed_means = (
        results.groupby(
            ["base_world_id", "difficulty", "algorithm", "condition"], as_index=False
        )[list(metrics)]
        .mean()
        .rename(columns={metric: f"seed_mean_{metric}" for metric in metrics})
    )
    repeats = int(settings["statistics"]["bootstrap_repeats"])
    confidence = float(settings["statistics"]["confidence_level"])
    tail = (1.0 - confidence) / 2.0
    base_seed = int(settings["statistics"]["bootstrap_seed"])
    rows: list[dict[str, Any]] = []
    for algorithm_index, algorithm in enumerate(ALGORITHMS):
        group = seed_means[seed_means["algorithm"].eq(algorithm)]
        for metric_index, (metric, direction) in enumerate(metrics.items()):
            column = f"seed_mean_{metric}"
            pivot = group.pivot(
                index=["base_world_id", "difficulty"], columns="condition", values=column
            )
            if set(CONDITIONS) - set(pivot.columns):
                raise RuntimeError(f"Incomplete pairing for {algorithm}, {metric}")
            raw = pivot["with_concf"].to_numpy(dtype=float) - pivot["without_concf"].to_numpy(dtype=float)
            directional = float(direction) * raw
            rng = np.random.default_rng(base_seed + algorithm_index * 1009 + metric_index)
            samples = directional[
                rng.integers(0, len(directional), size=(repeats, len(directional)))
            ].mean(axis=1)
            rows.append(
                {
                    "matrix_run_id": run_id,
                    "algorithm": algorithm,
                    "metric": metric,
                    "world_count": int(len(directional)),
                    "with_concf_mean": float(pivot["with_concf"].mean()),
                    "without_concf_mean": float(pivot["without_concf"].mean()),
                    "raw_with_minus_without": float(raw.mean()),
                    "directional_effect": float(directional.mean()),
                    "effect_direction": "positive_favors_with_concf",
                    "paired_bootstrap_lower": float(np.quantile(samples, tail)),
                    "paired_bootstrap_upper": float(np.quantile(samples, 1.0 - tail)),
                    "paired_positive_count": int(np.sum(directional > 0.0)),
                    "paired_tie_count": int(np.sum(np.isclose(directional, 0.0, atol=1e-12))),
                    "paired_negative_count": int(np.sum(directional < 0.0)),
                }
            )
    return seed_means.to_dict(orient="records"), rows


def _manifest(root: Path, *, run_id: str, config_hash: str, code_hash: str) -> list[dict[str, Any]]:
    return _ledger_manifest(root, run_id=run_id, config_hash=config_hash, code_hash=code_hash)


def run_admission_algorithm_matrix(
    *, project_root: str | Path, config_path: str | Path, ledger_root: str | Path
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    config_file = Path(config_path).resolve()
    ledger = Path(ledger_root).resolve()
    settings = _load_settings(config_file)
    config_hash = stable_hash(settings)
    code_hash = _code_hash(root)
    run_id = f"concf_mln_admission_algorithm_matrix_{config_hash[:12]}"
    target = ledger / "admission_algorithm_matrix"
    staging = root / "tmp" / "admission_algorithm_matrix_staging" / f"{config_hash[:16]}-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    _write_json(
        staging / "config.json",
        {"settings": settings, "config_hash": config_hash, "code_hash": code_hash},
    )
    train_bases = _build_world_partition(settings, partition="train", offset=1_000_000)
    validation_bases = _build_world_partition(settings, partition="validation", offset=2_000_000)
    evaluation_bases = _build_world_partition(settings, partition="evaluation", offset=3_000_000)
    world_rows = [
        {
            "partition": partition,
            "base_world_id": world.world_id,
            "world_seed": int(world.world_seed),
            "difficulty": world.factors.difficulty,
            "generation_fingerprint": world.generation_fingerprint,
            "used_test_for_selection": False,
        }
        for partition, worlds in (
            ("train", train_bases),
            ("validation", validation_bases),
            ("evaluation", evaluation_bases),
        )
        for world in worlds
    ]
    _write_csv(staging / "worlds.csv", world_rows)

    mln_config = MLNFitConfig(**dict(settings["mln"]))
    objective_config = ObjectiveConfig(**dict(settings["objective"]))
    baseline_config = BaselineConfig(**dict(settings["baseline"]))
    result_rows: list[dict[str, Any]] = []
    training_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    access_rows: list[dict[str, Any]] = []
    world_settings = dict(settings["worlds"])

    for seed in [int(value) for value in settings["algorithm_seeds"]]:
        models: dict[str, tuple[ActorCriticPolicy, NeuralActionRanker]] = {}
        for condition in CONDITIONS:
            actor_policy, neural_ranker, train_rows, train_trace, train_access = _training_models(
                train_bases=train_bases,
                validation_bases=validation_bases,
                condition=condition,
                seed=seed,
                settings=settings,
                mln_config=mln_config,
                objective_config=objective_config,
                baseline_config=baseline_config,
                run_id=run_id,
                config_hash=config_hash,
                code_hash=code_hash,
            )
            models[condition] = (actor_policy, neural_ranker)
            training_rows.extend(train_rows)
            trace_rows.extend(train_trace)
            access_rows.extend(train_access)

        for condition in CONDITIONS:
            actor_policy, neural_ranker = models[condition]
            for world_index, base_world in enumerate(evaluation_bases):
                evaluation_seed = int(seed + world_index * 1009)
                for algorithm in ALGORITHMS:
                    world, aliases, original_validity, raw_candidate_count = _condition_world(
                        base_world, condition=condition, world_settings=world_settings
                    )
                    raw_hash = _raw_pool_hash(base_world, aliases)
                    method_run = (
                        f"{run_id}::evaluation::{base_world.world_id}::{condition}::{algorithm}::{seed}"
                    )
                    if algorithm == "Greedy":
                        result = run_baseline_search(
                            world,
                            "Greedy",
                            seed=evaluation_seed,
                            baseline_config=baseline_config,
                            mln_config=mln_config,
                            objective_config=objective_config,
                            run_id=method_run,
                        )
                    elif algorithm == "Actor-Critic":
                        result = evaluate_actor_critic_policy(
                            world,
                            actor_policy,
                            seed=evaluation_seed,
                            config=ActorCriticConfig(**dict(settings["actor_critic"])),
                            mln_config=mln_config,
                            objective_config=objective_config,
                            run_id=method_run,
                        )
                    else:
                        result = run_baseline_search(
                            world,
                            "Neural-rule-ranker",
                            seed=evaluation_seed,
                            baseline_config=baseline_config,
                            mln_config=mln_config,
                            objective_config=objective_config,
                            run_id=method_run,
                            ranker=neural_ranker,
                        )
                    result_rows.append(
                        _result_row(
                            base_world=base_world,
                            world=world,
                            aliases=aliases,
                            original_validity=original_validity,
                            raw_candidate_count=raw_candidate_count,
                            raw_pool_hash=raw_hash,
                            condition=condition,
                            algorithm=algorithm,
                            seed=seed,
                            run_id=method_run,
                            result=result,
                            config_hash=config_hash,
                            code_hash=code_hash,
                        )
                    )
                    trace_rows.extend(
                        {
                            **step,
                            "matrix_run_id": run_id,
                            "phase": "evaluation_search",
                            "condition": condition,
                            "algorithm": algorithm,
                            "algorithm_seed": int(seed),
                            "base_world_id": base_world.world_id,
                            "config_hash": config_hash,
                            "code_hash": code_hash,
                            "status": "complete",
                        }
                        for step in result.step_records
                    )
                    access_rows.extend(
                        _access_rows(
                            [world],
                            run_id=run_id,
                            phase="evaluation",
                            condition=condition,
                            algorithm=algorithm,
                            seed=seed,
                            config_hash=config_hash,
                            code_hash=code_hash,
                        )
                    )

    result_frame = pd.DataFrame(result_rows)
    seed_means, paired_rows = _paired_effects(result_frame, settings, run_id)
    _write_csv(staging / "results.csv", result_rows)
    _write_csv(staging / "training.csv", training_rows)
    _write_csv(staging / "search_trace.csv", trace_rows)
    _write_csv(staging / "access_log.csv", access_rows)
    _write_csv(staging / "seed_means.csv", seed_means)
    _write_csv(staging / "paired_effects.csv", paired_rows)

    expected_evaluation_world_count = int(settings["worlds"]["evaluation_worlds_per_difficulty"]) * len(ABLATION_DIFFICULTIES)
    expected_result_count = expected_evaluation_world_count * len(ALGORITHMS) * len(CONDITIONS) * len(settings["algorithm_seeds"])
    access_frame = pd.DataFrame(access_rows)
    pairing = result_frame.groupby(["base_world_id", "algorithm", "algorithm_seed"], as_index=False).agg(
        condition_count=("condition", "nunique"), raw_pool_count=("raw_pool_hash", "nunique")
    )
    checks = {
        "expected_result_count": len(result_frame) == expected_result_count,
        "all_algorithms_present": set(result_frame["algorithm"]) == set(ALGORITHMS),
        "all_conditions_present": set(result_frame["condition"]) == set(CONDITIONS),
        "paired_conditions_complete": bool(pairing["condition_count"].eq(2).all()),
        "raw_pool_is_identical_within_pair": bool(pairing["raw_pool_count"].eq(1).all()),
        "with_concf_blocks_invalid_evaluations": bool(
            result_frame.loc[result_frame["condition"].eq("with_concf"), "invalid_evaluated_action_count"].eq(0).all()
        ),
        "without_concf_exposes_invalid_actions": bool(
            result_frame.loc[result_frame["condition"].eq("without_concf"), "invalid_candidate_exposed_count"].gt(0).any()
        ),
        "without_concf_evaluates_invalid_actions": bool(
            result_frame.loc[result_frame["condition"].eq("without_concf"), "invalid_evaluated_action_count"].gt(0).any()
        ),
        "all_models_converged": bool(result_frame["all_models_converged"].astype(bool).all()),
        "all_numeric_finite": bool(result_frame["all_numeric_finite"].astype(bool).all()),
        "no_test_role_used_for_selection": bool(
            not result_frame["used_test_for_selection"].astype(bool).any()
            and not access_frame["used_test_for_selection"].astype(bool).any()
        ),
        "test_access_is_final_report_only": bool(
            result_frame["final_report_only_test_access"].astype(bool).all()
        ),
        "training_and_evaluation_worlds_disjoint": bool(
            set(world.world_id for world in train_bases).isdisjoint(world.world_id for world in evaluation_bases)
            and set(world.world_id for world in validation_bases).isdisjoint(world.world_id for world in evaluation_bases)
            and set(world.world_id for world in train_bases).isdisjoint(world.world_id for world in validation_bases)
        ),
    }
    summary = {
        "run_id": run_id,
        "protocol_version": settings["protocol_version"],
        "evidence_tier": settings["evidence_tier"],
        "config_hash": config_hash,
        "code_hash": code_hash,
        "algorithm_count": len(ALGORITHMS),
        "condition_count": len(CONDITIONS),
        "algorithm_seed_count": len(settings["algorithm_seeds"]),
        "evaluation_world_count": expected_evaluation_world_count,
        "result_count": len(result_frame),
        "training_world_count": len(train_bases),
        "validation_world_count": len(validation_bases),
        "checks": checks,
        "all_checks_pass": bool(all(checks.values())),
        "wall_clock_seconds": float(time.perf_counter() - started),
        "used_test_for_selection": False,
    }
    _write_json(staging / "run_summary.json", summary)
    manifest_rows = _manifest(staging, run_id=run_id, config_hash=config_hash, code_hash=code_hash)
    _write_csv(staging / "manifest.csv", manifest_rows)
    if not summary["all_checks_pass"]:
        raise RuntimeError(f"Admission algorithm matrix checks failed: {summary['checks']}")

    ledger.mkdir(parents=True, exist_ok=True)
    backup = root / "tmp" / "admission_algorithm_matrix_previous" / config_hash[:16]
    if backup.exists():
        shutil.rmtree(backup)
    if target.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        target.replace(backup)
    staging.replace(target)
    if backup.exists():
        shutil.rmtree(backup)
    _refresh_root_manifest(ledger, ledger_name="admission_algorithm_matrix", rows=manifest_rows)
    return summary

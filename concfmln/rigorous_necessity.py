"""Conditional marginal-utility removal with paired contextual bootstrap."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .rigorous_search import ObjectiveConfig, StructureEvaluation, StructureEvaluator, canonical_structure, structure_hash
from .rigorous_world import RigorousWorld, stable_hash


@dataclass(frozen=True)
class ConditionalNecessityConfig:
    context_subset_count: int = 4
    context_seed: int = 10026
    bootstrap_repeats: int = 1000
    bootstrap_seed: int = 11026
    confidence_level: float = 0.95
    retain_threshold: float = 0.0
    context_inclusion_probability: float = 0.5

    def __post_init__(self) -> None:
        if self.context_subset_count <= 0 or self.bootstrap_repeats <= 0:
            raise ValueError("Context and bootstrap counts must be positive")
        if not 0.0 < self.confidence_level < 1.0:
            raise ValueError("confidence_level must lie in (0, 1)")
        if not 0.0 <= self.context_inclusion_probability <= 1.0:
            raise ValueError("context inclusion probability must lie in [0, 1]")


@dataclass
class NecessityResult:
    run_id: str
    world_id: str
    core_structure: tuple[str, ...]
    retained_structure: tuple[str, ...]
    rule_rows: list[dict[str, Any]]
    context_rows: list[dict[str, Any]]
    bootstrap_rows: list[dict[str, Any]]
    removed_rule_ids: tuple[str, ...]
    used_test_splits: tuple[str, ...] = ()


def _rule_seed(base_seed: int, structure: Sequence[str], rule_id: str) -> int:
    return int(stable_hash((int(base_seed), canonical_structure(structure), rule_id))[:16], 16) % (
        2**63 - 1
    )


def _sample_contexts(
    core_structure: Sequence[str],
    rule_id: str,
    config: ConditionalNecessityConfig,
) -> list[tuple[str, ...]]:
    editable = [value for value in canonical_structure(core_structure) if value not in {"BIAS", rule_id}]
    rng = np.random.default_rng(_rule_seed(config.context_seed, core_structure, rule_id))
    contexts: list[tuple[str, ...]] = []
    for context_index in range(config.context_subset_count):
        included = [
            candidate
            for candidate in editable
            if bool(rng.random() < config.context_inclusion_probability)
        ]
        # The context draw is independent of observed utility; a nonempty context
        # is not forced, because empty-context effects are part of the estimand.
        contexts.append(canonical_structure(included))
    return contexts


def _paired_unit_deltas(
    before: StructureEvaluation,
    after: StructureEvaluation,
    objective: ObjectiveConfig,
) -> list[dict[str, Any]]:
    before_map = {
        (str(row["environment"]), str(row["network_id"])): float(row["log_loss"])
        for row in before.per_unit_losses
    }
    after_map = {
        (str(row["environment"]), str(row["network_id"])): float(row["log_loss"])
        for row in after.per_unit_losses
    }
    common = sorted(set(before_map) & set(after_map))
    robust_names = sorted(before.robust_environment_log_losses)
    worst_count = max(1, int(np.ceil(objective.worst_alpha * max(1, len(robust_names)))))
    worst_names = sorted(
        robust_names,
        key=lambda name: before.robust_environment_log_losses[name],
        reverse=True,
    )[:worst_count]
    rows: list[dict[str, Any]] = []
    for environment, network_id in common:
        raw_gain = before_map[(environment, network_id)] - after_map[(environment, network_id)]
        robust_gain = (
            objective.lambda_rob * raw_gain / worst_count
            if environment in worst_names
            else 0.0
        )
        rows.append(
            {
                "environment": environment,
                "network_id": network_id,
                "utility_delta_without_complexity": float(raw_gain + robust_gain),
            }
        )
    if not rows:
        raise RuntimeError("No paired validation units were available for necessity")
    complexity_delta = float(after.complexity_penalty - before.complexity_penalty)
    complexity_per_unit = complexity_delta / len(rows)
    for row in rows:
        row["utility_delta"] = float(
            row["utility_delta_without_complexity"] - complexity_per_unit
        )
    return rows


def _bootstrap(
    deltas: np.ndarray,
    config: ConditionalNecessityConfig,
    *,
    seed: int,
) -> tuple[float, float, float, str, np.ndarray]:
    if deltas.ndim != 1 or not len(deltas):
        raise ValueError("Bootstrap requires a non-empty one-dimensional delta vector")
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, len(deltas), size=(config.bootstrap_repeats, len(deltas)))
    distribution = deltas[indices].mean(axis=1)
    tail = (1.0 - config.confidence_level) / 2.0
    lower = float(np.quantile(distribution, tail))
    upper = float(np.quantile(distribution, 1.0 - tail))
    return (
        float(deltas.mean()),
        lower,
        upper,
        stable_hash(indices.tolist()),
        indices,
    )


def evaluate_conditional_removal(
    world: RigorousWorld,
    core_structure: Sequence[str],
    *,
    run_id: str,
    evaluator: StructureEvaluator,
    config: ConditionalNecessityConfig,
) -> NecessityResult:
    core = canonical_structure(core_structure)
    editable = [rule_id for rule_id in core if rule_id != "BIAS"]
    rule_rows: list[dict[str, Any]] = []
    context_rows: list[dict[str, Any]] = []
    bootstrap_rows: list[dict[str, Any]] = []
    keep: list[str] = []
    for rule_index, rule_id in enumerate(editable):
        contexts = _sample_contexts(core, rule_id, config)
        all_deltas: list[float] = []
        context_unit_rows: list[dict[str, Any]] = []
        for context_index, context in enumerate(contexts):
            before = evaluator.evaluate(context, role="validation")
            after_structure = canonical_structure((*context, rule_id))
            after = evaluator.evaluate(after_structure, role="validation")
            unit_rows = _paired_unit_deltas(before, after, evaluator.objective_config)
            context_mean = float(np.mean([row["utility_delta"] for row in unit_rows]))
            all_deltas.extend(float(row["utility_delta"]) for row in unit_rows)
            context_record = {
                "run_id": run_id,
                "world_id": world.world_id,
                "rule_id": rule_id,
                "context_index": context_index,
                "context_structure_hash": structure_hash(context),
                "context_rule_ids": json.dumps(context),
                "before_structure_hash": before.structure_hash,
                "after_structure_hash": after.structure_hash,
                "conditional_necessity_mean": context_mean,
                "paired_unit_count": len(unit_rows),
                "full_model_converged_before": before.fit.converged,
                "full_model_converged_after": after.fit.converged,
                "used_splits": json.dumps(["D_pol", "D_val"]),
                "used_robust_source": "D_val_robust_views",
                "used_test_splits": json.dumps([]),
            }
            context_rows.append(context_record)
            context_unit_rows.extend(
                {
                    **row,
                    "context_index": context_index,
                    "rule_id": rule_id,
                }
                for row in unit_rows
            )
        deltas = np.asarray(all_deltas, dtype=np.float64)
        bootstrap_seed = _rule_seed(config.bootstrap_seed + rule_index, core, rule_id)
        mean, lower, upper, index_hash, indices = _bootstrap(
            deltas,
            config,
            seed=bootstrap_seed,
        )
        positive = bool(lower > config.retain_threshold)
        if positive:
            keep.append(rule_id)
        rule_rows.append(
            {
                "run_id": run_id,
                "world_id": world.world_id,
                "rule_id": rule_id,
                "conditional_necessity_mean": mean,
                "bootstrap_lcb": lower,
                "bootstrap_ucb": upper,
                "positive_lcb": positive,
                "retain_threshold": config.retain_threshold,
                "context_subset_count": config.context_subset_count,
                "context_seed": config.context_seed,
                "bootstrap_repeats": config.bootstrap_repeats,
                "bootstrap_seed": bootstrap_seed,
                "bootstrap_index_hash": index_hash,
                "paired_unit_count": len(deltas),
                "full_model_converged": all(
                    row["full_model_converged_before"] and row["full_model_converged_after"]
                    for row in context_rows
                    if row["rule_id"] == rule_id
                ),
                "used_splits": json.dumps(["D_pol", "D_val"]),
                "used_robust_source": "D_val_robust_views",
                "used_test_splits": json.dumps([]),
            }
        )
        for bootstrap_index, sample_indices in enumerate(indices[: min(32, len(indices))]):
            bootstrap_rows.append(
                {
                    "run_id": run_id,
                    "world_id": world.world_id,
                    "rule_id": rule_id,
                    "bootstrap_index": bootstrap_index,
                    "sample_index_hash": stable_hash(sample_indices.tolist()),
                    "bootstrap_mean": float(deltas[sample_indices].mean()),
                    "used_test_splits": json.dumps([]),
                }
            )
    retained = canonical_structure(keep)
    removed = tuple(sorted(set(editable) - set(keep)))
    return NecessityResult(
        run_id=run_id,
        world_id=world.world_id,
        core_structure=core,
        retained_structure=retained,
        rule_rows=rule_rows,
        context_rows=context_rows,
        bootstrap_rows=bootstrap_rows,
        removed_rule_ids=removed,
    )

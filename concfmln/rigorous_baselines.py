"""Fair non-Actor--Critic search baselines over the shared MLN environment."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from .mln_backend import MLNFitConfig
from .rigorous_actor_critic import SearchResult
from .rigorous_search import (
    ActionFeatureBuilder,
    EditAction,
    ObjectiveConfig,
    StructureEvaluation,
    StructureEvaluator,
    canonical_structure,
    enumerate_legal_actions,
)
from .rigorous_world import RigorousWorld, stable_hash


BASELINE_METHODS = ("Random", "Greedy", "Beam", "Best-first", "Learned-ranker")
UPGRADE_BASELINE_METHODS = ("Support-rule-miner", "Neural-rule-ranker")


@dataclass(frozen=True)
class BaselineConfig:
    beam_width: int = 3
    greedy_branch_width: int = 3
    ranker_samples_per_world: int = 8
    ranker_l2: float = 0.1

    def __post_init__(self) -> None:
        if self.beam_width <= 0 or self.greedy_branch_width <= 0:
            raise ValueError("Search widths must be positive")
        if self.ranker_samples_per_world <= 0 or self.ranker_l2 < 0.0:
            raise ValueError("Invalid learned-ranker configuration")


@dataclass(frozen=True)
class LearnedActionRanker:
    weights: np.ndarray
    intercept: float
    feature_dim: int
    seed: int
    training_row_count: int
    training_records: tuple[dict[str, Any], ...]

    def predict(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=np.float64)
        return features @ self.weights + self.intercept


class _NeuralRankerNetwork(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


@dataclass
class NeuralActionRanker:
    """A small D_pol-trained neural action scorer.

    This is deliberately named as an in-repository neural rule-ranking
    baseline. It is not presented as an implementation of RNNLogic or any
    external neural rule-learning package.
    """

    model: _NeuralRankerNetwork
    means: np.ndarray
    scales: np.ndarray
    feature_dim: int
    seed: int
    training_row_count: int
    training_records: tuple[dict[str, Any], ...]

    def predict(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=np.float64)
        normalized = (features - self.means) / self.scales
        with torch.no_grad():
            values = self.model(
                torch.as_tensor(normalized, dtype=torch.float32)
            ).detach().cpu().numpy()
        return np.asarray(values, dtype=np.float64)


def train_action_ranker(
    train_worlds: Sequence[RigorousWorld],
    *,
    seed: int,
    baseline_config: BaselineConfig,
    mln_config: MLNFitConfig,
    objective_config: ObjectiveConfig,
    run_id: str,
) -> LearnedActionRanker:
    rng = np.random.default_rng(int(seed))
    features: list[np.ndarray] = []
    targets: list[float] = []
    records: list[dict[str, Any]] = []
    for world in train_worlds:
        evaluator = StructureEvaluator(
            world,
            run_id=run_id,
            mln_config=mln_config,
            objective_config=objective_config,
        )
        builder = ActionFeatureBuilder(world, run_id=run_id)
        current = evaluator.evaluate(world.initial_structure, role="policy")
        actions = enumerate_legal_actions(world, world.initial_structure)
        chosen = rng.choice(
            len(actions),
            size=min(len(actions), baseline_config.ranker_samples_per_world),
            replace=False,
        )
        for action_index in chosen:
            action = actions[int(action_index)]
            vector = builder.build(action, previous_gain=0.0, memory_rule_ids=set())
            after = evaluator.evaluate(action.after_structure, role="policy")
            reward = float(after.utility - current.utility - action.action_cost)
            features.append(vector.astype(np.float64))
            targets.append(reward)
            records.append(
                {
                    "run_id": run_id,
                    "world_id": world.world_id,
                    "seed": int(seed),
                    "action_id": action.action_id,
                    "action_type": action.action_type,
                    "target_reward": reward,
                    "used_splits": json.dumps(["D_pol"]),
                    "used_test_splits": json.dumps([]),
                    "full_mln_refit": True,
                }
            )
    matrix = np.vstack(features)
    target = np.asarray(targets, dtype=np.float64)
    means = matrix.mean(axis=0)
    scales = matrix.std(axis=0)
    scales[scales < 1e-8] = 1.0
    standardized = (matrix - means) / scales
    augmented = np.column_stack([np.ones(len(standardized)), standardized])
    penalty = np.eye(augmented.shape[1]) * baseline_config.ranker_l2
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(
        augmented.T @ augmented + penalty,
        augmented.T @ target,
    )
    weights = coefficients[1:] / scales
    intercept = float(coefficients[0] - np.dot(means, weights))
    return LearnedActionRanker(
        weights=np.asarray(weights, dtype=np.float64),
        intercept=intercept,
        feature_dim=matrix.shape[1],
        seed=int(seed),
        training_row_count=len(matrix),
        training_records=tuple(records),
    )


def train_neural_action_ranker(
    train_worlds: Sequence[RigorousWorld],
    *,
    seed: int,
    baseline_config: BaselineConfig,
    mln_config: MLNFitConfig,
    objective_config: ObjectiveConfig,
    run_id: str,
    hidden_dim: int = 32,
    epochs: int = 120,
    learning_rate: float = 0.01,
) -> NeuralActionRanker:
    """Fit a deterministic neural D_pol action scorer on the shared action features."""

    if hidden_dim <= 0 or epochs <= 0 or learning_rate <= 0.0:
        raise ValueError("Neural ranker hyperparameters must be positive")
    rng = np.random.default_rng(int(seed))
    features: list[np.ndarray] = []
    targets: list[float] = []
    records: list[dict[str, Any]] = []
    for world in train_worlds:
        evaluator = StructureEvaluator(
            world,
            run_id=run_id,
            mln_config=mln_config,
            objective_config=objective_config,
        )
        builder = ActionFeatureBuilder(world, run_id=run_id)
        current = evaluator.evaluate(world.initial_structure, role="policy")
        actions = enumerate_legal_actions(world, world.initial_structure)
        chosen = rng.choice(
            len(actions),
            size=min(len(actions), baseline_config.ranker_samples_per_world),
            replace=False,
        )
        for action_index in chosen:
            action = actions[int(action_index)]
            vector = builder.build(action, previous_gain=0.0, memory_rule_ids=set())
            after = evaluator.evaluate(action.after_structure, role="policy")
            reward = float(after.utility - current.utility - action.action_cost)
            features.append(vector.astype(np.float64))
            targets.append(reward)
            records.append(
                {
                    "run_id": run_id,
                    "world_id": world.world_id,
                    "seed": int(seed),
                    "action_id": action.action_id,
                    "action_type": action.action_type,
                    "target_reward": reward,
                    "model_type": "neural_rule_ranker",
                    "used_splits": json.dumps(["D_pol"]),
                    "used_test_splits": json.dumps([]),
                    "full_mln_refit": True,
                }
            )
    matrix = np.vstack(features)
    target = np.asarray(targets, dtype=np.float64)
    means = matrix.mean(axis=0)
    scales = matrix.std(axis=0)
    scales[scales < 1e-8] = 1.0
    normalized = (matrix - means) / scales
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed) + 71_003)
        model = _NeuralRankerNetwork(matrix.shape[1], int(hidden_dim))
    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
    inputs = torch.as_tensor(normalized, dtype=torch.float32)
    targets_tensor = torch.as_tensor(target, dtype=torch.float32)
    generator = torch.Generator(device="cpu").manual_seed(int(seed) + 71_009)
    model.train()
    for _ in range(int(epochs)):
        order = torch.randperm(len(inputs), generator=generator)
        predictions = model(inputs[order])
        loss = torch.square(predictions - targets_tensor[order]).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Neural rule-ranker loss is non-finite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    return NeuralActionRanker(
        model=model,
        means=np.asarray(means, dtype=np.float64),
        scales=np.asarray(scales, dtype=np.float64),
        feature_dim=matrix.shape[1],
        seed=int(seed),
        training_row_count=len(matrix),
        training_records=tuple(records),
    )


def _heuristic_priority(feature: np.ndarray) -> float:
    # This transparent baseline is intentionally fixed and is not labelled as RL.
    support = float(feature[9])
    base_signal = float(feature[17])
    robust_mean = float(feature[19])
    robust_std = abs(float(feature[20]))
    action_cost = float(feature[-1])
    return robust_mean + 0.5 * base_signal + 0.1 * support - 0.25 * robust_std - action_cost


def _support_rule_miner_priority(world: RigorousWorld, action: EditAction) -> float:
    """A support/confidence-style rule-mining score using D_gen-only support."""

    affected = action.added_rule_ids or action.removed_rule_ids
    if not affected:
        return -float(action.action_cost)
    support = float(
        np.mean([world.rules[rule_id].support_rate_gen for rule_id in affected])
    )
    confidence_proxy = float(
        np.mean([world.rules[rule_id].support_count_gen for rule_id in affected])
    )
    return support + 0.001 * confidence_proxy - float(action.action_cost)


def _record_step(
    *,
    run_id: str,
    world: RigorousWorld,
    method: str,
    seed: int,
    step: int,
    action: EditAction,
    before: StructureEvaluation,
    after: StructureEvaluation,
    accepted: bool,
    budget_used: int,
    frontier_size: int,
    priority: float,
    valid_action_count: int = 0,
) -> dict[str, Any]:
    raw_reward = float(after.utility - before.utility)
    return {
        "run_id": run_id,
        "world_id": world.world_id,
        "method": method,
        "seed": int(seed),
        "episode_index": 0,
        "step": int(step),
        "action_id": action.action_id,
        "action_type": action.action_type,
        "before_structure_hash": before.structure_hash,
        "after_structure_hash": after.structure_hash,
        "accepted": bool(accepted),
        "raw_reward": raw_reward,
        "action_cost": action.action_cost,
        "reward": raw_reward - action.action_cost,
        "policy_utility_before": before.utility,
        "policy_utility_after": after.utility,
        "priority": float(priority),
        "full_refit_budget_used": int(budget_used),
        "frontier_size": int(frontier_size),
        "valid_action_count": int(valid_action_count),
        "used_test_splits": json.dumps([]),
        "mln_backend": after.fit.backend,
        "full_mln_refit": not after.cache_hit,
        "candidate_source_identity_used": False,
    }


def _finalize(
    world: RigorousWorld,
    *,
    evaluator: StructureEvaluator,
    visited: Sequence[tuple[str, ...]],
    current: tuple[str, ...],
    method: str,
    seed: int,
    run_id: str,
    steps: list[dict[str, Any]],
    started: float,
    final_report: bool = True,
) -> SearchResult:
    candidates = list(dict.fromkeys(canonical_structure(value) for value in (*visited, current)))
    validation = [evaluator.evaluate(value, role="validation") for value in candidates]
    best_validation = max(validation, key=lambda row: row.utility)
    final_structure = best_validation.structure
    if final_report:
        final_id = evaluator.evaluate(final_structure, role="final_id")
        final_ood = evaluator.evaluate(final_structure, role="final_ood")
        final = StructureEvaluation(
            evaluation_role="final_ood",
            structure=final_ood.structure,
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
            inference_seconds=final_ood.inference_seconds + final_id.inference_seconds,
            total_seconds=final_ood.total_seconds + final_id.total_seconds,
        )
        prediction_records = [
            {**row, "split": "D_id_test"} for row in final_id.predictions
        ] + [{**row, "split": "D_ood_test"} for row in final_ood.predictions]
    else:
        final = best_validation
        prediction_records = []
    return SearchResult(
        run_id=run_id,
        world_id=world.world_id,
        method=method,
        seed=int(seed),
        final_structure=final_structure,
        best_structure=final_structure,
        final_evaluation=final,
        best_validation_evaluation=best_validation,
        step_records=steps,
        episode_records=[],
        fit_records=evaluator.fit_records,
        prediction_records=prediction_records,
        access_records=[event for event in world.data.events if event["run_id"] == run_id],
        wall_clock_seconds=float(time.perf_counter() - started),
    )


def run_baseline_search(
    world: RigorousWorld,
    method: str,
    *,
    seed: int,
    baseline_config: BaselineConfig,
    mln_config: MLNFitConfig,
    objective_config: ObjectiveConfig,
    run_id: str,
    ranker: LearnedActionRanker | None = None,
    final_report: bool = True,
    initial_structure: Sequence[str] | None = None,
) -> SearchResult:
    if method not in (*BASELINE_METHODS, *UPGRADE_BASELINE_METHODS):
        raise ValueError(f"Unknown baseline: {method}")
    if method in {"Learned-ranker", "Neural-rule-ranker"} and ranker is None:
        raise ValueError(f"{method} requires a fitted ranker")
    started = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    evaluator = StructureEvaluator(
        world,
        run_id=run_id,
        mln_config=mln_config,
        objective_config=objective_config,
    )
    builder = ActionFeatureBuilder(world, run_id=run_id)
    initial = canonical_structure(
        world.initial_structure if initial_structure is None else initial_structure
    )
    unknown_initial_rules = set(initial) - set(world.rules)
    if unknown_initial_rules:
        raise KeyError(
            f"Initial structure contains rules absent from {world.world_id}: "
            f"{sorted(unknown_initial_rules)}"
        )
    initial_evaluation = evaluator.evaluate(initial, role="policy")
    visited: list[tuple[str, ...]] = [initial]
    steps: list[dict[str, Any]] = []
    budget = int(world.factors.refit_budget)
    budget_used = 0

    if method == "Beam":
        frontier: list[tuple[tuple[str, ...], StructureEvaluation]] = [(initial, initial_evaluation)]
        depth = 0
        expanded_targets: set[tuple[str, ...]] = {initial}
        while frontier and budget_used < budget and depth <= budget:
            expansions: list[tuple[tuple[str, ...], StructureEvaluation, EditAction, StructureEvaluation, float]] = []
            for parent_structure, parent_evaluation in frontier:
                actions = enumerate_legal_actions(world, parent_structure)
                feature_rows = [
                    builder.build(action, previous_gain=0.0, memory_rule_ids=set())
                    for action in actions
                ]
                ordered = sorted(
                    zip(actions, feature_rows),
                    key=lambda pair: _heuristic_priority(pair[1]),
                    reverse=True,
                )
                for ranked_index, (action, feature) in enumerate(
                    ordered[: baseline_config.beam_width]
                ):
                    if budget_used >= budget:
                        break
                    if action.after_structure in expanded_targets:
                        continue
                    expanded_targets.add(action.after_structure)
                    after = evaluator.evaluate(action.after_structure, role="policy")
                    if not after.cache_hit:
                        budget_used += 1
                    priority = _heuristic_priority(feature)
                    expansions.append(
                        (action.after_structure, after, action, parent_evaluation, priority)
                    )
                    visited.append(action.after_structure)
                    steps.append(
                        _record_step(
                            run_id=run_id,
                            world=world,
                            method=method,
                            seed=seed,
                            step=len(steps),
                            action=action,
                            before=parent_evaluation,
                            after=after,
                            accepted=True,
                            budget_used=budget_used,
                            frontier_size=len(frontier),
                            priority=priority,
                            valid_action_count=len(actions) if ranked_index == 0 else 0,
                        )
                    )
            if not expansions:
                break
            distinct: dict[tuple[str, ...], StructureEvaluation] = {}
            for structure, evaluation, _, _, _ in sorted(
                expansions, key=lambda row: row[1].utility, reverse=True
            ):
                distinct.setdefault(canonical_structure(structure), evaluation)
            frontier = list(distinct.items())[: baseline_config.beam_width]
            depth += 1
        current = max(frontier, key=lambda row: row[1].utility)[0] if frontier else initial
        return _finalize(
            world,
            evaluator=evaluator,
            visited=visited,
            current=current,
            method=method,
            seed=seed,
            run_id=run_id,
            steps=steps,
            started=started,
            final_report=final_report,
        )

    structure = initial
    current = initial_evaluation
    attempted: set[tuple[str, ...]] = set()
    while budget_used < budget:
        actions = [
            action
            for action in enumerate_legal_actions(world, structure)
            if action.after_structure not in attempted
        ]
        if not actions:
            break
        features = np.vstack(
            [builder.build(action, previous_gain=0.0, memory_rule_ids=set()) for action in actions]
        )
        if method == "Random":
            candidate_indexes = [int(rng.integers(0, len(actions)))]
            priorities = np.zeros(len(actions), dtype=float)
        elif method in {"Learned-ranker", "Neural-rule-ranker"}:
            priorities = ranker.predict(features)
            candidate_indexes = [int(np.argmax(priorities))]
        elif method == "Support-rule-miner":
            priorities = np.asarray(
                [_support_rule_miner_priority(world, action) for action in actions],
                dtype=np.float64,
            )
            candidate_indexes = [int(np.argmax(priorities))]
        elif method == "Best-first":
            priorities = np.asarray([_heuristic_priority(row) for row in features])
            candidate_indexes = [int(np.argmax(priorities))]
        else:
            priorities = np.asarray([_heuristic_priority(row) for row in features])
            candidate_indexes = list(np.argsort(priorities)[::-1][: baseline_config.greedy_branch_width])
        evaluated: list[tuple[EditAction, StructureEvaluation, float]] = []
        for action_index in candidate_indexes:
            if budget_used >= budget:
                break
            action = actions[action_index]
            attempted.add(action.after_structure)
            after = evaluator.evaluate(action.after_structure, role="policy")
            if not after.cache_hit:
                budget_used += 1
            evaluated.append((action, after, float(priorities[action_index])))
        if not evaluated:
            break
        action, after, priority = max(evaluated, key=lambda row: row[1].utility)
        accepted = bool(after.utility >= current.utility)
        for evaluated_index, (
            evaluated_action,
            evaluated_after,
            evaluated_priority,
        ) in enumerate(evaluated):
            visited.append(evaluated_action.after_structure)
            steps.append(
                _record_step(
                    run_id=run_id,
                    world=world,
                    method=method,
                    seed=seed,
                    step=len(steps),
                    action=evaluated_action,
                    before=current,
                    after=evaluated_after,
                    accepted=accepted and evaluated_action.action_id == action.action_id,
                    budget_used=budget_used,
                    frontier_size=1,
                    priority=evaluated_priority,
                    valid_action_count=len(actions) if evaluated_index == 0 else 0,
                )
            )
        if accepted:
            structure = action.after_structure
            current = after
            attempted.clear()
    return _finalize(
        world,
        evaluator=evaluator,
        visited=visited,
        current=structure,
        method=method,
        seed=seed,
        run_id=run_id,
        steps=steps,
        started=started,
        final_report=final_report,
    )

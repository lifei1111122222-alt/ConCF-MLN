"""Shared MLN structure evaluation and legal edit actions for the rigorous suite."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)

from .mln_backend import (
    MLNFitConfig,
    MLNFitResult,
    fit_mln_pseudolikelihood,
    predict_networks,
    pseudolikelihood_design,
)
from .rigorous_world import RigorousWorld, RuleTemplate, stable_hash


ACTION_TYPES = ("ADD", "DROP", "GENERALIZE", "SPECIALIZE", "MERGE", "PRUNE")


@dataclass(frozen=True)
class ObjectiveConfig:
    lambda_rob: float = 0.5
    worst_alpha: float = 0.34
    complexity_penalty_weight: float = 0.015
    rule_count_weight: float = 1.0
    literal_count_weight: float = 0.12
    depth_weight: float = 0.08

    def __post_init__(self) -> None:
        if self.lambda_rob < 0.0 or self.complexity_penalty_weight < 0.0:
            raise ValueError("Objective weights must be non-negative")
        if not 0.0 < self.worst_alpha <= 1.0:
            raise ValueError("worst_alpha must lie in (0, 1]")


@dataclass(frozen=True)
class EditAction:
    action_id: str
    action_type: str
    before_structure: tuple[str, ...]
    after_structure: tuple[str, ...]
    added_rule_ids: tuple[str, ...] = ()
    removed_rule_ids: tuple[str, ...] = ()
    action_cost: float = 0.0

    def __post_init__(self) -> None:
        if self.action_type not in ACTION_TYPES:
            raise ValueError(f"Unknown action type: {self.action_type}")
        if "BIAS" not in self.before_structure or "BIAS" not in self.after_structure:
            raise ValueError("The immutable bias formula cannot be removed")


@dataclass(frozen=True)
class StructureEvaluation:
    evaluation_role: str
    structure: tuple[str, ...]
    structure_hash: str
    fit: MLNFitResult
    id_log_loss: float
    robust_environment_log_losses: dict[str, float]
    robust_aggregated_log_loss: float
    complexity: float
    complexity_penalty: float
    utility: float
    metrics: dict[str, float]
    per_unit_losses: tuple[dict[str, Any], ...]
    predictions: tuple[dict[str, Any], ...]
    inference_seconds: float
    total_seconds: float
    cache_hit: bool = False


def canonical_structure(rule_ids: Sequence[str]) -> tuple[str, ...]:
    unique = {str(rule_id) for rule_id in rule_ids}
    unique.add("BIAS")
    return ("BIAS", *tuple(sorted(unique - {"BIAS"})))


def structure_hash(rule_ids: Sequence[str]) -> str:
    return stable_hash(canonical_structure(rule_ids))


def structure_complexity(
    world: RigorousWorld,
    structure: Sequence[str],
    config: ObjectiveConfig,
) -> tuple[float, dict[str, float]]:
    editable = [world.rules[rule_id] for rule_id in canonical_structure(structure) if rule_id != "BIAS"]
    rule_count = len(editable)
    literal_count = sum(rule.literal_count for rule in editable)
    maximum_depth = max((rule.depth for rule in editable), default=0)
    complexity = (
        config.rule_count_weight * rule_count
        + config.literal_count_weight * literal_count
        + config.depth_weight * maximum_depth
    )
    return float(complexity), {
        "rule_count": float(rule_count),
        "literal_count": float(literal_count),
        "maximum_depth": float(maximum_depth),
    }


def _safe_auroc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    return float(roc_auc_score(labels, probabilities)) if np.unique(labels).size > 1 else 0.5


def _safe_auprc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    return (
        float(average_precision_score(labels, probabilities))
        if np.unique(labels).size > 1
        else float(np.asarray(labels, dtype=float).mean())
    )


def binary_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels, dtype=np.int8)
    probabilities = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-8, 1.0 - 1e-8)
    predicted = (probabilities >= 0.5).astype(np.int8)
    bins = np.linspace(0.0, 1.0, 11)
    calibration_error = 0.0
    for lower, upper in zip(bins[:-1], bins[1:]):
        mask = (probabilities >= lower) & (
            probabilities <= upper if upper == 1.0 else probabilities < upper
        )
        if mask.any():
            calibration_error += float(mask.mean()) * abs(
                float(probabilities[mask].mean()) - float(labels[mask].mean())
            )
    return {
        "auprc": _safe_auprc(labels, probabilities),
        "auroc": _safe_auroc(labels, probabilities),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "calibration_error": float(calibration_error),
    }


def _seed_from(*parts: Any) -> int:
    return int(stable_hash(parts)[:16], 16) % (2**63 - 1)


class StructureEvaluator:
    """Refit and evaluate structures under one frozen MLN contract."""

    def __init__(
        self,
        world: RigorousWorld,
        *,
        run_id: str,
        mln_config: MLNFitConfig,
        objective_config: ObjectiveConfig,
    ) -> None:
        self.world = world
        self.run_id = run_id
        self.mln_config = mln_config
        self.objective_config = objective_config
        self._cache: dict[tuple[str, tuple[str, ...]], StructureEvaluation] = {}
        self.fit_records: list[dict[str, Any]] = []
        self.cache_hit_count = 0
        self.cache_miss_count = 0

    def _data_for_role(self, role: str) -> tuple[tuple[Any, ...], tuple[Any, ...], dict[str, tuple[Any, ...]]]:
        policy = self.world.data.get_split(
            "D_pol", purpose="policy_fit", run_id=self.run_id
        )
        if role == "policy":
            split_index = min(len(policy) - 1, max(1, int(math.ceil(0.7 * len(policy)))))
            fit_networks = policy[:split_index]
            score_networks = policy[split_index:] or policy[-1:]
            robust = self.world.data.get_robust_views(
                "D_pol", purpose="policy_search", run_id=self.run_id
            )
            robust = {
                name: networks[split_index:] or networks[-1:]
                for name, networks in robust.items()
            }
            return fit_networks, score_networks, robust
        if role == "validation":
            score = self.world.data.get_split(
                "D_val", purpose="validation", run_id=self.run_id
            )
            robust = self.world.data.get_robust_views(
                "D_val", purpose="validation", run_id=self.run_id
            )
            return policy, score, robust
        if role in {"final_id", "final_ood"}:
            test_role = "D_id_test" if role == "final_id" else "D_ood_test"
            score = self.world.data.get_split(
                test_role, purpose="final_report", run_id=self.run_id
            )
            return policy, score, {}
        raise ValueError(f"Unknown evaluation role: {role}")

    def evaluate(self, structure: Sequence[str], *, role: str) -> StructureEvaluation:
        canonical = canonical_structure(structure)
        for rule_id in canonical:
            if rule_id not in self.world.rules:
                raise KeyError(f"Unknown rule in structure: {rule_id}")
            if rule_id != "BIAS" and not self.world.rules[rule_id].admissible:
                raise ValueError(f"Inadmissible rule in structure: {rule_id}")
        cache_key = (role, canonical)
        if cache_key in self._cache:
            self.cache_hit_count += 1
            cached = self._cache[cache_key]
            return StructureEvaluation(**{**cached.__dict__, "cache_hit": True})
        self.cache_miss_count += 1
        started = time.perf_counter()
        fit_networks, score_networks, robust_views = self._data_for_role(role)
        fit = fit_mln_pseudolikelihood(
            fit_networks,
            canonical,
            self.mln_config,
        )
        if not fit.converged:
            raise RuntimeError(
                f"MLN fit did not converge for {self.world.world_id} {role} {canonical}: "
                f"{fit.optimizer_message}"
            )
        inference_started = time.perf_counter()
        base_inference = predict_networks(
            score_networks,
            fit,
            self.mln_config,
            seed=_seed_from(self.world.world_seed, role, canonical, "base"),
        )
        inference_seconds = sum(row.inference_seconds for row in base_inference)
        labels = np.concatenate([np.asarray(network.labels, dtype=np.int8) for network in score_networks])
        probabilities = np.concatenate([row.probabilities for row in base_inference])
        metrics = binary_metrics(labels, probabilities)
        per_unit: list[dict[str, Any]] = []
        prediction_rows: list[dict[str, Any]] = []
        for network, inference in zip(score_networks, base_inference):
            network_probabilities = np.clip(inference.probabilities, 1e-8, 1.0 - 1e-8)
            network_loss = float(log_loss(network.labels, network_probabilities, labels=[0, 1]))
            per_unit.append(
                {
                    "environment": "base",
                    "network_id": network.network_id,
                    "log_loss": network_loss,
                }
            )
            for atom_index, (label, probability) in enumerate(
                zip(network.labels, network_probabilities)
            ):
                prediction_rows.append(
                    {
                        "network_id": network.network_id,
                        "environment": "base",
                        "atom_index": atom_index,
                        "label": int(label),
                        "probability": float(probability),
                        "inference_algorithm": inference.algorithm,
                    }
                )

        robust_losses: dict[str, float] = {}
        for environment, networks in sorted(robust_views.items()):
            results = predict_networks(
                networks,
                fit,
                self.mln_config,
                seed=_seed_from(self.world.world_seed, role, canonical, environment),
            )
            inference_seconds += sum(row.inference_seconds for row in results)
            environment_labels = np.concatenate(
                [np.asarray(network.labels, dtype=np.int8) for network in networks]
            )
            environment_probabilities = np.concatenate(
                [row.probabilities for row in results]
            )
            robust_losses[environment] = float(
                log_loss(
                    environment_labels,
                    np.clip(environment_probabilities, 1e-8, 1.0 - 1e-8),
                    labels=[0, 1],
                )
            )
            for network, inference in zip(networks, results):
                network_probabilities = np.clip(inference.probabilities, 1e-8, 1.0 - 1e-8)
                per_unit.append(
                    {
                        "environment": environment,
                        "network_id": network.network_id,
                        "log_loss": float(
                            log_loss(network.labels, network_probabilities, labels=[0, 1])
                        ),
                    }
                )
        if robust_losses:
            worst_count = max(
                1,
                int(math.ceil(self.objective_config.worst_alpha * len(robust_losses))),
            )
            robust_aggregated = float(
                np.mean(sorted(robust_losses.values(), reverse=True)[:worst_count])
            )
        else:
            robust_aggregated = float(metrics["log_loss"])
        complexity, components = structure_complexity(
            self.world, canonical, self.objective_config
        )
        complexity_penalty = self.objective_config.complexity_penalty_weight * complexity
        utility = (
            -float(metrics["log_loss"])
            - self.objective_config.lambda_rob * robust_aggregated
            - complexity_penalty
        )
        metrics.update(components)
        total_seconds = float(time.perf_counter() - started)
        evaluation = StructureEvaluation(
            evaluation_role=role,
            structure=canonical,
            structure_hash=structure_hash(canonical),
            fit=fit,
            id_log_loss=float(metrics["log_loss"]),
            robust_environment_log_losses=robust_losses,
            robust_aggregated_log_loss=robust_aggregated,
            complexity=complexity,
            complexity_penalty=float(complexity_penalty),
            utility=float(utility),
            metrics=metrics,
            per_unit_losses=tuple(per_unit),
            predictions=tuple(prediction_rows),
            inference_seconds=float(time.perf_counter() - inference_started),
            total_seconds=total_seconds,
        )
        self._cache[cache_key] = evaluation
        self.fit_records.append(
            {
                "run_id": self.run_id,
                "world_id": self.world.world_id,
                "evaluation_role": role,
                "structure_hash": evaluation.structure_hash,
                "rule_ids": json.dumps(canonical),
                "backend": fit.backend,
                "optimizer": fit.optimizer,
                "regularization_strength": self.mln_config.regularization_strength,
                "max_iterations": self.mln_config.max_iterations,
                "convergence_tolerance": self.mln_config.convergence_tolerance,
                "converged": fit.converged,
                "iterations": fit.iterations,
                "objective": fit.objective,
                "gradient_norm": fit.gradient_norm,
                "grounding_count": fit.grounding_count,
                "pseudo_likelihood_rows": fit.pseudo_likelihood_rows,
                "fit_seconds": fit.fit_seconds,
                "inference_seconds": evaluation.inference_seconds,
                "total_seconds": total_seconds,
            }
        )
        return evaluation


def _replace_rules(
    structure: Sequence[str],
    removed: Sequence[str],
    added: Sequence[str],
) -> tuple[str, ...]:
    values = set(canonical_structure(structure))
    values.difference_update(removed)
    values.update(added)
    return canonical_structure(values)


def enumerate_legal_actions(
    world: RigorousWorld,
    structure: Sequence[str],
) -> list[EditAction]:
    before = canonical_structure(structure)
    selected = set(before)
    actions: list[EditAction] = []
    for rule_id in world.candidate_order:
        rule = world.rules[rule_id]
        if rule_id not in selected and rule.addable and rule.admissible:
            after = _replace_rules(before, (), (rule_id,))
            actions.append(
                EditAction(
                    action_id=f"ADD::{rule_id}",
                    action_type="ADD",
                    before_structure=before,
                    after_structure=after,
                    added_rule_ids=(rule_id,),
                    action_cost=0.01 * rule.literal_count,
                )
            )
    for rule_id in sorted(selected - {"BIAS"}):
        rule = world.rules[rule_id]
        after = _replace_rules(before, (rule_id,), ())
        actions.append(
            EditAction(
                action_id=f"DROP::{rule_id}",
                action_type="DROP",
                before_structure=before,
                after_structure=after,
                removed_rule_ids=(rule_id,),
                action_cost=0.005 * rule.literal_count,
            )
        )
    for action_type, relation_name in (
        ("GENERALIZE", "generalize"),
        ("SPECIALIZE", "specialize"),
        ("PRUNE", "prune"),
    ):
        mapping = world.edit_relations[relation_name]
        for source_id in sorted(selected - {"BIAS"}):
            target_id = mapping.get(source_id)
            if (
                target_id
                and target_id not in selected
                and world.rules[str(target_id)].admissible
            ):
                target_id = str(target_id)
                after = _replace_rules(before, (source_id,), (target_id,))
                actions.append(
                    EditAction(
                        action_id=f"{action_type}::{source_id}::{target_id}",
                        action_type=action_type,
                        before_structure=before,
                        after_structure=after,
                        added_rule_ids=(target_id,),
                        removed_rule_ids=(source_id,),
                        action_cost=0.008 * world.rules[target_id].literal_count,
                    )
                )
    for merge_id, components in world.edit_relations["merge"].items():
        component_set = set(components)
        if component_set.issubset(selected) and merge_id not in selected:
            after = _replace_rules(before, components, (merge_id,))
            actions.append(
                EditAction(
                    action_id=f"MERGE::{merge_id}",
                    action_type="MERGE",
                    before_structure=before,
                    after_structure=after,
                    added_rule_ids=(merge_id,),
                    removed_rule_ids=tuple(components),
                    action_cost=0.012 * world.rules[merge_id].literal_count,
                )
            )
    unique: dict[tuple[str, tuple[str, ...]], EditAction] = {}
    for action in actions:
        unique.setdefault((action.action_type, action.after_structure), action)
    return list(unique.values())


def enumerate_policy_actions(
    world: RigorousWorld,
    structure: Sequence[str],
) -> list[EditAction]:
    """Return the sampled action universe, including compiler-masked ADD edits."""

    before = canonical_structure(structure)
    selected = set(before)
    actions = list(enumerate_legal_actions(world, before))
    legal_add_ids = {
        action.added_rule_ids[0]
        for action in actions
        if action.action_type == "ADD" and action.added_rule_ids
    }
    for rule_id in world.candidate_order:
        rule = world.rules[rule_id]
        if (
            rule.addable
            and rule_id not in selected
            and rule_id not in legal_add_ids
        ):
            actions.append(
                EditAction(
                    action_id=f"ADD::{rule_id}",
                    action_type="ADD",
                    before_structure=before,
                    after_structure=_replace_rules(before, (), (rule_id,)),
                    added_rule_ids=(rule_id,),
                    action_cost=0.01 * rule.literal_count,
                )
            )
    return actions


def _candidate_signal(
    networks: Sequence[Any],
    rule_id: str,
) -> tuple[float, float]:
    design, labels = pseudolikelihood_design(networks, ("BIAS", rule_id))
    centered = labels - 0.5
    signal = float(np.mean(design[:, 1] * centered))
    uncertainty = float(np.std(design[:, 1] * centered, ddof=1)) if len(labels) > 1 else 0.0
    return signal, uncertainty


class ActionFeatureBuilder:
    """Construct source-neutral policy features without fixed ranking weights."""

    def __init__(self, world: RigorousWorld, *, run_id: str) -> None:
        self.world = world
        self.run_id = run_id
        self.policy_networks = world.data.get_split(
            "D_pol", purpose="policy_search", run_id=run_id
        )
        self.robust_networks = world.data.get_robust_views(
            "D_pol", purpose="policy_search", run_id=run_id
        )
        self._rule_cache: dict[str, tuple[float, float, float, float]] = {}

    @property
    def feature_count(self) -> int:
        return len(ACTION_TYPES) + 18

    def _rule_features(self, rule_id: str) -> tuple[float, float, float, float]:
        if rule_id in self._rule_cache:
            return self._rule_cache[rule_id]
        base_signal, uncertainty = _candidate_signal(self.policy_networks, rule_id)
        robust_signals = [
            _candidate_signal(networks, rule_id)[0]
            for networks in self.robust_networks.values()
        ]
        robust_mean = float(np.mean(robust_signals)) if robust_signals else base_signal
        robust_std = float(np.std(robust_signals)) if robust_signals else 0.0
        self._rule_cache[rule_id] = (
            float(base_signal),
            float(uncertainty),
            robust_mean,
            robust_std,
        )
        return self._rule_cache[rule_id]

    def build(
        self,
        action: EditAction,
        *,
        previous_gain: float,
        memory_rule_ids: set[str],
    ) -> np.ndarray:
        one_hot = [float(action.action_type == name) for name in ACTION_TYPES]
        before_rules = [
            self.world.rules[rule_id]
            for rule_id in action.before_structure
            if rule_id != "BIAS"
        ]
        affected_ids = action.added_rule_ids or action.removed_rule_ids
        affected_rules = [self.world.rules[rule_id] for rule_id in affected_ids]
        if affected_ids:
            rule_features = np.asarray(
                [self._rule_features(rule_id) for rule_id in affected_ids], dtype=float
            ).mean(axis=0)
        else:
            rule_features = np.zeros(4, dtype=float)
        mask_mean = (
            np.asarray([rule.mask_vector for rule in affected_rules], dtype=float).mean(axis=0)
            if affected_rules
            else np.ones(5, dtype=float)
        )
        support = float(
            np.mean([rule.support_rate_gen for rule in affected_rules])
            if affected_rules
            else 0.0
        )
        affected_literals = float(
            np.mean([rule.literal_count for rule in affected_rules]) if affected_rules else 0.0
        )
        affected_depth = float(
            np.mean([rule.depth for rule in affected_rules]) if affected_rules else 0.0
        )
        memory_match = float(any(rule_id in memory_rule_ids for rule_id in affected_ids))
        values = np.asarray(
            [
                *one_hot,
                len(before_rules) / 12.0,
                sum(rule.literal_count for rule in before_rules) / 40.0,
                max((rule.depth for rule in before_rules), default=0) / 4.0,
                support,
                affected_literals / 5.0,
                affected_depth / 4.0,
                *mask_mean.tolist(),
                *rule_features.tolist(),
                float(previous_gain),
                memory_match,
                float(action.action_cost),
            ],
            dtype=np.float32,
        )
        if len(values) != self.feature_count:
            raise AssertionError(f"Unexpected action feature count: {len(values)}")
        if not np.isfinite(values).all():
            raise FloatingPointError("Non-finite policy feature")
        return values

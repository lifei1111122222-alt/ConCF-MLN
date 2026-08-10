"""Trainable Actor--Critic search over the grounded MLN edit environment."""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from .mln_backend import MLNFitConfig
from .rigorous_search import (
    ACTION_TYPES,
    ActionFeatureBuilder,
    EditAction,
    ObjectiveConfig,
    StructureEvaluation,
    StructureEvaluator,
    canonical_structure,
    enumerate_policy_actions,
    structure_hash,
)
from .rigorous_world import RigorousWorld, stable_hash


@dataclass(frozen=True)
class ActorCriticConfig:
    hidden_dim: int = 64
    actor_learning_rate: float = 0.003
    critic_learning_rate: float = 0.005
    gamma: float = 0.95
    n_step: int = 3
    entropy_coefficient: float = 0.01
    value_coefficient: float = 0.5
    max_grad_norm: float = 1.0
    episodes_per_world: int = 1
    max_steps_per_episode: int = 4
    temperature: float = 1.0
    normalize_advantages: bool = False
    shuffle_worlds_each_epoch: bool = True
    evaluation_action_selection: str = "sample"
    evaluation_branch_width: int = 1
    heuristic_prior_weight: float = 0.0
    use_environment_memory: bool = True

    def __post_init__(self) -> None:
        if self.hidden_dim <= 0 or self.n_step <= 0 or self.max_steps_per_episode <= 0:
            raise ValueError("Actor--Critic dimensions and horizons must be positive")
        if self.actor_learning_rate <= 0.0 or self.critic_learning_rate <= 0.0:
            raise ValueError("Actor--Critic learning rates must be positive")
        if not 0.0 < self.gamma <= 1.0 or self.temperature <= 0.0:
            raise ValueError("Invalid discount or temperature")
        if self.evaluation_action_selection not in {"sample", "argmax"}:
            raise ValueError("evaluation_action_selection must be sample or argmax")
        if self.evaluation_branch_width <= 0:
            raise ValueError("evaluation_branch_width must be positive")
        if self.heuristic_prior_weight < 0.0:
            raise ValueError("heuristic_prior_weight must be non-negative")


class SharedActor(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


class StateCritic(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


@dataclass
class ActorCriticPolicy:
    actor: SharedActor
    critic: StateCritic
    actor_optimizer: torch.optim.Optimizer
    critic_optimizer: torch.optim.Optimizer
    feature_dim: int
    state_dim: int
    seed: int
    training_steps: int = 0
    memory_by_scope: dict[str, set[str]] | None = None
    selected_epoch: int = 0
    selected_validation_score: float = float("nan")
    checkpoint_count: int = 0
    validation_records: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class SearchResult:
    run_id: str
    world_id: str
    method: str
    seed: int
    final_structure: tuple[str, ...]
    best_structure: tuple[str, ...]
    final_evaluation: StructureEvaluation
    best_validation_evaluation: StructureEvaluation
    step_records: list[dict[str, Any]]
    episode_records: list[dict[str, Any]]
    fit_records: list[dict[str, Any]]
    prediction_records: list[dict[str, Any]]
    access_records: list[dict[str, Any]]
    wall_clock_seconds: float


def _isolated_torch_init(seed: int, constructor: Any) -> Any:
    """Initialize modules under a forked RNG context, leaving global state unchanged."""

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return constructor()


def _state_features(
    action_features: np.ndarray,
    actions: Sequence[EditAction],
    *,
    step: int,
    max_steps: int,
    current_utility: float,
    previous_gain: float,
    memory_size: int,
) -> np.ndarray:
    if action_features.ndim != 2 or not len(action_features):
        raise ValueError("At least one legal action is needed for a state")
    type_counts = np.asarray(
        [sum(action.action_type == action_type for action in actions) for action_type in ACTION_TYPES],
        dtype=np.float32,
    ) / max(1.0, float(len(actions)))
    state = np.concatenate(
        [
            action_features.mean(axis=0),
            action_features.max(axis=0),
            type_counts,
            np.asarray(
                [
                    step / max(1.0, float(max_steps)),
                    current_utility,
                    previous_gain,
                    memory_size / 12.0,
                ],
                dtype=np.float32,
            ),
        ]
    ).astype(np.float32)
    if not np.isfinite(state).all():
        raise FloatingPointError("Non-finite Actor--Critic state feature")
    return state


def _action_mask(world: RigorousWorld, actions: Sequence[EditAction]) -> np.ndarray:
    values = []
    for action in actions:
        affected = action.added_rule_ids
        valid = True
        for rule_id in affected:
            valid = valid and world.rules[rule_id].admissible
        values.append(valid)
    mask = np.asarray(values, dtype=bool)
    if not mask.any():
        raise RuntimeError("The action environment produced no admissible action")
    return mask


def _policy_distribution(
    policy: ActorCriticPolicy,
    features: np.ndarray,
    mask: np.ndarray,
    *,
    temperature: float,
    state_features: np.ndarray | None = None,
    heuristic_prior_weight: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if state_features is None:
        state_features = np.zeros(policy.state_dim, dtype=np.float32)
    state_features = np.asarray(state_features, dtype=np.float32)
    if state_features.shape != (policy.state_dim,):
        raise ValueError("State feature vector has an unexpected dimension")
    state_matrix = np.repeat(state_features[None, :], len(features), axis=0)
    combined_features = np.concatenate([features, state_matrix], axis=1)
    feature_tensor = torch.as_tensor(combined_features, dtype=torch.float32)
    logits = policy.actor(feature_tensor) / float(temperature)
    if heuristic_prior_weight:
        # The policy learns a residual over a source-neutral D_pol score.  It
        # uses only support and robust signals already present in the action
        # feature vector, never proposal-source identity or validation/test
        # labels.  A zero default preserves the synthetic baseline contract.
        prior = (
            feature_tensor[:, 19]
            + 0.5 * feature_tensor[:, 17]
            + 0.1 * feature_tensor[:, 9]
            - 0.25 * torch.abs(feature_tensor[:, 20])
            - feature_tensor[:, policy.feature_dim - 1]
        )
        logits = logits + float(heuristic_prior_weight) * prior
    masked_logits = logits.masked_fill(
        torch.as_tensor(~mask, dtype=torch.bool),
        torch.finfo(logits.dtype).min,
    )
    probabilities = torch.softmax(masked_logits, dim=0)
    return masked_logits, probabilities


def _sample_index(
    probabilities: torch.Tensor,
    generator: torch.Generator,
) -> int:
    return int(torch.multinomial(probabilities, num_samples=1, generator=generator).item())


def _build_policy(
    feature_dim: int,
    state_dim: int,
    seed: int,
    config: ActorCriticConfig,
) -> ActorCriticPolicy:
    actor = _isolated_torch_init(
        seed,
        lambda: SharedActor(feature_dim + state_dim, config.hidden_dim),
    )
    critic = _isolated_torch_init(
        seed + 17,
        lambda: StateCritic(state_dim, config.hidden_dim),
    )
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=config.actor_learning_rate)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=config.critic_learning_rate)
    return ActorCriticPolicy(
        actor=actor,
        critic=critic,
        actor_optimizer=actor_optimizer,
        critic_optimizer=critic_optimizer,
        feature_dim=feature_dim,
        state_dim=state_dim,
        seed=int(seed),
        memory_by_scope={},
    )


def _n_step_returns(
    rewards: Sequence[float],
    state_values: Sequence[torch.Tensor],
    gamma: float,
    n_step: int,
) -> np.ndarray:
    returns = np.zeros(len(rewards), dtype=np.float32)
    for start in range(len(rewards)):
        total = 0.0
        horizon = min(len(rewards), start + n_step)
        for offset, index in enumerate(range(start, horizon)):
            total += (gamma**offset) * float(rewards[index])
        if horizon < len(rewards):
            total += (gamma ** (horizon - start)) * float(
                state_values[horizon].detach().item()
            )
        returns[start] = total
    return returns


def _train_episode(
    world: RigorousWorld,
    policy: ActorCriticPolicy,
    *,
    run_id: str,
    seed: int,
    config: ActorCriticConfig,
    mln_config: MLNFitConfig,
    objective_config: ObjectiveConfig,
    episode_index: int,
    scope_memory: set[str],
    algorithm_seed: int | None = None,
    training_order_index: int = 0,
    evaluator: StructureEvaluator | None = None,
    feature_builder: ActionFeatureBuilder | None = None,
    initial_structure: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    evaluator = evaluator or StructureEvaluator(
        world,
        run_id=run_id,
        mln_config=mln_config,
        objective_config=objective_config,
    )
    feature_builder = feature_builder or ActionFeatureBuilder(world, run_id=run_id)
    generator = torch.Generator(device="cpu").manual_seed(int(seed + episode_index * 100003))
    structure = canonical_structure(
        world.initial_structure if initial_structure is None else initial_structure
    )
    unknown_initial_rules = set(structure) - set(world.rules)
    if unknown_initial_rules:
        raise KeyError(
            f"Initial structure contains rules absent from {world.world_id}: "
            f"{sorted(unknown_initial_rules)}"
        )
    current = evaluator.evaluate(structure, role="policy")
    memory = scope_memory
    previous_gain = 0.0
    transitions: list[dict[str, Any]] = []
    step_records: list[dict[str, Any]] = []
    started = time.perf_counter()
    for step in range(config.max_steps_per_episode):
        actions = enumerate_policy_actions(world, structure)
        if not actions:
            break
        feature_matrix = np.vstack(
            [
                feature_builder.build(
                    action,
                    previous_gain=previous_gain,
                    memory_rule_ids=memory,
                )
                for action in actions
            ]
        )
        mask = _action_mask(world, actions)
        state = _state_features(
            feature_matrix,
            actions,
            step=step,
            max_steps=config.max_steps_per_episode,
            current_utility=current.utility,
            previous_gain=previous_gain,
            memory_size=len(memory),
        )
        logits, probabilities = _policy_distribution(
            policy,
            feature_matrix,
            mask,
            temperature=config.temperature,
            state_features=state,
            heuristic_prior_weight=config.heuristic_prior_weight,
        )
        action_index = _sample_index(probabilities.detach(), generator)
        action = actions[action_index]
        before_utility = current.utility
        after = evaluator.evaluate(action.after_structure, role="policy")
        raw_reward = float(after.utility - before_utility)
        reward = raw_reward - float(action.action_cost)
        accepted = bool(raw_reward >= 0.0)
        before_hash = current.structure_hash
        if accepted:
            structure = action.after_structure
            current = after
            if config.use_environment_memory:
                memory.update(action.added_rule_ids)
        previous_gain = reward
        log_probability = torch.log(probabilities[action_index].clamp_min(1e-12))
        entropy = -(probabilities * torch.log(probabilities.clamp_min(1e-12))).sum()
        value = policy.critic(torch.as_tensor(state, dtype=torch.float32))
        transitions.append(
            {
                "log_probability": log_probability,
                "entropy": entropy,
                "value": value,
                "reward": reward,
            }
        )
        step_records.append(
            {
                "run_id": run_id,
                "world_id": world.world_id,
                "method": "Actor-Critic",
                "seed": int(seed if algorithm_seed is None else algorithm_seed),
                "episode_index": episode_index,
                "training_epoch": episode_index,
                "training_order_index": int(training_order_index),
                "step": step,
                "action_id": action.action_id,
                "action_type": action.action_type,
                "action_probability": float(probabilities[action_index].detach().item()),
                "action_probabilities": json.dumps(probabilities.detach().tolist()),
                "valid_action_count": int(mask.sum()),
                "masked_action_count": int((~mask).sum()),
                "before_structure_hash": before_hash,
                "after_structure_hash": after.structure_hash,
                "accepted": accepted,
                "raw_reward": raw_reward,
                "action_cost": action.action_cost,
                "reward": reward,
                "policy_utility_before": before_utility,
                "policy_utility_after": after.utility,
                "used_test_splits": json.dumps([]),
                "mln_backend": after.fit.backend,
                "full_mln_refit": not after.cache_hit,
                "candidate_source_identity_used": False,
            }
        )
    returns = _n_step_returns(
        [float(item["reward"]) for item in transitions],
        [item["value"] for item in transitions],
        config.gamma,
        config.n_step,
    )
    if transitions:
        values = torch.stack([item["value"] for item in transitions])
        returns_tensor = torch.as_tensor(returns, dtype=torch.float32)
        raw_advantages = returns_tensor - values.detach()
        if config.normalize_advantages and len(raw_advantages) > 1:
            advantage_mean = raw_advantages.mean()
            advantage_scale = raw_advantages.std(unbiased=False).clamp_min(1e-8)
            advantages = (raw_advantages - advantage_mean) / advantage_scale
        else:
            advantage_mean = raw_advantages.mean()
            advantage_scale = raw_advantages.std(unbiased=False) if len(raw_advantages) > 1 else torch.ones(())
            advantages = raw_advantages
        actor_loss = torch.stack(
            [
                -item["log_probability"] * advantage.detach()
                - config.entropy_coefficient * item["entropy"]
                for item, advantage in zip(transitions, advantages)
            ]
        ).mean()
        critic_loss = config.value_coefficient * torch.square(values - returns_tensor).mean()
        total_loss = actor_loss + critic_loss
        policy.actor_optimizer.zero_grad(set_to_none=True)
        policy.critic_optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        actor_grad_norm = float(
            torch.nn.utils.clip_grad_norm_(policy.actor.parameters(), config.max_grad_norm).item()
        )
        critic_grad_norm = float(
            torch.nn.utils.clip_grad_norm_(policy.critic.parameters(), config.max_grad_norm).item()
        )
        policy.actor_optimizer.step()
        policy.critic_optimizer.step()
        policy.training_steps += 1
        episode_record = {
            "run_id": run_id,
            "world_id": world.world_id,
            "method": "Actor-Critic",
            "seed": int(seed if algorithm_seed is None else algorithm_seed),
            "episode_index": episode_index,
            "training_epoch": episode_index,
            "training_order_index": int(training_order_index),
            "step_count": len(transitions),
            "episode_reward": float(sum(item["reward"] for item in transitions)),
            "actor_loss": float(actor_loss.detach().item()),
            "critic_loss": float(critic_loss.detach().item()),
            "total_loss": float(total_loss.detach().item()),
            "entropy": float(torch.stack([item["entropy"] for item in transitions]).mean().item()),
            "actor_grad_norm": actor_grad_norm,
            "critic_grad_norm": critic_grad_norm,
            "n_step": config.n_step,
            "advantage_stop_gradient": True,
            "advantage_normalization": bool(config.normalize_advantages),
            "raw_advantage_mean": float(advantage_mean.detach().item()),
            "raw_advantage_scale": float(advantage_scale.detach().item()),
            "entropy_coefficient": config.entropy_coefficient,
            "value_coefficient": config.value_coefficient,
            "training_step": policy.training_steps,
            "wall_clock_seconds": float(time.perf_counter() - started),
            "used_test_splits": json.dumps([]),
        }
    else:
        episode_record = {
            "run_id": run_id,
            "world_id": world.world_id,
            "method": "Actor-Critic",
            "seed": int(seed if algorithm_seed is None else algorithm_seed),
            "episode_index": episode_index,
            "training_epoch": episode_index,
            "training_order_index": int(training_order_index),
            "step_count": 0,
            "episode_reward": 0.0,
            "actor_loss": 0.0,
            "critic_loss": 0.0,
            "total_loss": 0.0,
            "entropy": 0.0,
            "actor_grad_norm": 0.0,
            "critic_grad_norm": 0.0,
            "n_step": config.n_step,
            "advantage_stop_gradient": True,
            "advantage_normalization": bool(config.normalize_advantages),
            "raw_advantage_mean": 0.0,
            "raw_advantage_scale": 0.0,
            "entropy_coefficient": config.entropy_coefficient,
            "value_coefficient": config.value_coefficient,
            "training_step": policy.training_steps,
            "wall_clock_seconds": float(time.perf_counter() - started),
            "used_test_splits": json.dumps([]),
        }
    return step_records, episode_record


def train_actor_critic(
    train_worlds: Sequence[RigorousWorld],
    *,
    seed: int,
    config: ActorCriticConfig,
    mln_config: MLNFitConfig,
    objective_config: ObjectiveConfig,
    run_id: str,
    validation_worlds: Sequence[RigorousWorld] = (),
    initial_policy: ActorCriticPolicy | None = None,
    initial_structures: Mapping[str, Sequence[str]] | None = None,
) -> tuple[ActorCriticPolicy, list[dict[str, Any]], list[dict[str, Any]]]:
    if not train_worlds:
        raise ValueError("At least one training world is required")
    feature_dim = ActionFeatureBuilder(train_worlds[0], run_id=run_id).feature_count
    state_dim = feature_dim * 2 + len(ACTION_TYPES) + 4
    if initial_policy is None:
        policy = _build_policy(feature_dim, state_dim, seed, config)
    else:
        if (
            initial_policy.feature_dim != feature_dim
            or initial_policy.state_dim != state_dim
        ):
            raise ValueError(
                "The supplied Actor--Critic policy is incompatible with the "
                "current action/state feature schema"
            )
        # The rolling protocol deliberately reuses this object: its actor,
        # critic, optimizer moments, and scope memory all persist by design.
        policy = initial_policy
    all_steps: list[dict[str, Any]] = []
    all_episodes: list[dict[str, Any]] = []
    world_indexes = {world.world_id: index for index, world in enumerate(train_worlds)}
    evaluators = {
        world.world_id: StructureEvaluator(
            world,
            run_id=f"{run_id}::cache::{world.world_id}",
            mln_config=mln_config,
            objective_config=objective_config,
        )
        for world in train_worlds
    }
    feature_builders = {
        world.world_id: ActionFeatureBuilder(
            world,
            run_id=f"{run_id}::cache::{world.world_id}",
        )
        for world in train_worlds
    }
    order_rng = np.random.default_rng(int(seed + 7919))
    best_snapshot: dict[str, Any] | None = None
    best_score = -float("inf")

    for episode_index in range(config.episodes_per_world):
        grouped: dict[str, list[RigorousWorld]] = {}
        for world in train_worlds:
            grouped.setdefault(world.factors.difficulty, []).append(world)
        if config.shuffle_worlds_each_epoch:
            for difficulty, group in grouped.items():
                permutation = order_rng.permutation(len(group))
                grouped[difficulty] = [group[int(index)] for index in permutation]
        epoch_worlds: list[RigorousWorld] = []
        max_group_size = max(len(group) for group in grouped.values())
        for position in range(max_group_size):
            for group in grouped.values():
                if position < len(group):
                    epoch_worlds.append(group[position])

        policy.actor.train()
        policy.critic.train()
        for training_order_index, world in enumerate(epoch_worlds):
            world_index = world_indexes[world.world_id]
            steps, episode = _train_episode(
                world,
                policy,
                run_id=run_id,
                seed=seed + world_index * 1009,
                config=config,
                mln_config=mln_config,
                objective_config=objective_config,
                episode_index=episode_index,
                scope_memory=(
                    policy.memory_by_scope.setdefault(world.factors.drift_type, set())
                    if config.use_environment_memory
                    else set()
                ),
                algorithm_seed=seed,
                training_order_index=training_order_index,
                evaluator=evaluators[world.world_id],
                feature_builder=feature_builders[world.world_id],
                initial_structure=(
                    initial_structures.get(world.world_id)
                    if initial_structures is not None
                    else None
                ),
            )
            all_steps.extend(steps)
            all_episodes.append(episode)

        if validation_worlds:
            checkpoint_rows: list[dict[str, Any]] = []
            for validation_index, world in enumerate(validation_worlds):
                result = validate_actor_critic_policy(
                    world,
                    policy,
                    seed=seed + 7_000_003 + validation_index * 1009,
                    config=config,
                    mln_config=mln_config,
                    objective_config=objective_config,
                    run_id=f"{run_id}::checkpoint-{episode_index}::{world.world_id}",
                    initial_structure=(
                        initial_structures.get(world.world_id)
                        if initial_structures is not None
                        else None
                    ),
                )
                evaluation = result.best_validation_evaluation
                checkpoint_rows.append(
                    {
                        "run_id": run_id,
                        "world_id": world.world_id,
                        "method": "Actor-Critic",
                        "seed": int(seed),
                        "training_epoch": int(episode_index),
                        "difficulty": world.factors.difficulty,
                        "validation_utility": float(evaluation.utility),
                        "validation_auprc": float(evaluation.metrics["auprc"]),
                        "validation_log_loss": float(evaluation.metrics["log_loss"]),
                        "selected_structure_hash": evaluation.structure_hash,
                        "visited_structure_count": len(
                            {row["after_structure_hash"] for row in result.step_records}
                            | {structure_hash(world.initial_structure)}
                        ),
                        "test_access": False,
                        "used_test_splits": json.dumps([]),
                    }
                )
            difficulty_scores: dict[str, list[float]] = {}
            for row in checkpoint_rows:
                difficulty_scores.setdefault(str(row["difficulty"]), []).append(
                    float(row["validation_utility"])
                )
            score = float(
                np.mean([np.mean(values) for values in difficulty_scores.values()])
            )
            policy.validation_records.extend(checkpoint_rows)
            policy.validation_records.append(
                {
                    "run_id": run_id,
                    "world_id": "VALIDATION_AGGREGATE",
                    "method": "Actor-Critic",
                    "seed": int(seed),
                    "training_epoch": int(episode_index),
                    "difficulty": "balanced_all",
                    "validation_utility": score,
                    "validation_auprc": float(
                        np.mean([row["validation_auprc"] for row in checkpoint_rows])
                    ),
                    "validation_log_loss": float(
                        np.mean([row["validation_log_loss"] for row in checkpoint_rows])
                    ),
                    "selected_structure_hash": "MULTIPLE",
                    "visited_structure_count": int(
                        sum(row["visited_structure_count"] for row in checkpoint_rows)
                    ),
                    "test_access": False,
                    "used_test_splits": json.dumps([]),
                }
            )
            policy.checkpoint_count += 1
            if score > best_score:
                best_score = score
                best_snapshot = {
                    "actor": copy.deepcopy(policy.actor.state_dict()),
                    "critic": copy.deepcopy(policy.critic.state_dict()),
                    "actor_optimizer": copy.deepcopy(policy.actor_optimizer.state_dict()),
                    "critic_optimizer": copy.deepcopy(policy.critic_optimizer.state_dict()),
                    "memory_by_scope": copy.deepcopy(policy.memory_by_scope),
                    "training_steps": int(policy.training_steps),
                    "training_epoch": int(episode_index),
                }

    if best_snapshot is not None:
        policy.actor.load_state_dict(best_snapshot["actor"])
        policy.critic.load_state_dict(best_snapshot["critic"])
        policy.actor_optimizer.load_state_dict(best_snapshot["actor_optimizer"])
        policy.critic_optimizer.load_state_dict(best_snapshot["critic_optimizer"])
        policy.memory_by_scope = best_snapshot["memory_by_scope"]
        policy.training_steps = int(best_snapshot["training_steps"])
        policy.selected_epoch = int(best_snapshot["training_epoch"])
        policy.selected_validation_score = float(best_score)
        for row in policy.validation_records:
            row["selected_checkpoint"] = bool(
                int(row["training_epoch"]) == policy.selected_epoch
            )
    else:
        policy.selected_epoch = max(0, config.episodes_per_world - 1)
        policy.selected_validation_score = float("nan")
    return policy, all_steps, all_episodes


def _run_policy_search(
    world: RigorousWorld,
    policy: ActorCriticPolicy,
    *,
    seed: int,
    config: ActorCriticConfig,
    mln_config: MLNFitConfig,
    objective_config: ObjectiveConfig,
    run_id: str,
    method: str = "Actor-Critic",
    final_report: bool = True,
    initial_structure: Sequence[str] | None = None,
) -> SearchResult:
    started = time.perf_counter()
    evaluator = StructureEvaluator(
        world,
        run_id=run_id,
        mln_config=mln_config,
        objective_config=objective_config,
    )
    feature_builder = ActionFeatureBuilder(world, run_id=run_id)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    structure = canonical_structure(
        world.initial_structure if initial_structure is None else initial_structure
    )
    unknown_initial_rules = set(structure) - set(world.rules)
    if unknown_initial_rules:
        raise KeyError(
            f"Initial structure contains rules absent from {world.world_id}: "
            f"{sorted(unknown_initial_rules)}"
        )
    current = evaluator.evaluate(structure, role="policy")
    best_structure = structure
    best_policy_utility = current.utility
    visited_structures: dict[tuple[str, ...], StructureEvaluation] = {
        canonical_structure(structure): current
    }
    previous_gain = 0.0
    memory = (
        set((policy.memory_by_scope or {}).get(world.factors.drift_type, set()))
        if config.use_environment_memory
        else set()
    )
    steps: list[dict[str, Any]] = []
    attempted_targets: set[tuple[str, tuple[str, ...]]] = set()
    budget_used = 0
    step = 0
    while budget_used < world.factors.refit_budget:
        actions = enumerate_policy_actions(world, structure)
        if not actions:
            break
        action_features = np.vstack(
            [
                feature_builder.build(
                    action,
                    previous_gain=previous_gain,
                    memory_rule_ids=memory,
                )
                for action in actions
            ]
        )
        mask = _action_mask(world, actions)
        current_key = current.structure_hash
        for action_index, action in enumerate(actions):
            if (current_key, action.after_structure) in attempted_targets:
                mask[action_index] = False
        if not mask.any():
            break
        state = _state_features(
            action_features,
            actions,
            step=step,
            max_steps=config.max_steps_per_episode,
            current_utility=current.utility,
            previous_gain=previous_gain,
            memory_size=len(memory),
        )
        _, probabilities = _policy_distribution(
            policy,
            action_features,
            mask,
            temperature=config.temperature,
            state_features=state,
            heuristic_prior_weight=config.heuristic_prior_weight,
        )
        before_utility = current.utility
        before_hash = current.structure_hash
        if config.evaluation_branch_width == 1:
            if config.evaluation_action_selection == "argmax":
                selected_indexes = [int(torch.argmax(probabilities.detach()).item())]
            else:
                selected_indexes = [_sample_index(probabilities.detach(), generator)]
        else:
            selected_indexes = [
                int(index)
                for index in torch.argsort(probabilities.detach(), descending=True).tolist()
                if bool(mask[index])
            ][: config.evaluation_branch_width]
        evaluated: list[tuple[int, EditAction, StructureEvaluation]] = []
        for candidate_index in selected_indexes:
            candidate_action = actions[candidate_index]
            attempted_targets.add((current_key, candidate_action.after_structure))
            candidate_after = evaluator.evaluate(
                candidate_action.after_structure, role="policy"
            )
            visited_structures.setdefault(
                canonical_structure(candidate_action.after_structure), candidate_after
            )
            if not candidate_after.cache_hit:
                budget_used += 1
            evaluated.append((candidate_index, candidate_action, candidate_after))
            if budget_used >= world.factors.refit_budget:
                break
        if not evaluated:
            break
        action_index, action, after = max(
            evaluated, key=lambda row: row[2].utility
        )
        raw_reward = float(after.utility - before_utility)
        reward = raw_reward - action.action_cost
        accepted = bool(raw_reward >= 0.0)
        if accepted:
            structure = action.after_structure
            current = after
            if config.use_environment_memory:
                memory.update(action.added_rule_ids)
        if current.utility > best_policy_utility:
            best_policy_utility = current.utility
            best_structure = current.structure
        previous_gain = reward
        for candidate_index, candidate_action, candidate_after in evaluated:
            is_selected = candidate_index == action_index
            candidate_raw_reward = float(candidate_after.utility - before_utility)
            candidate_reward = (
                candidate_raw_reward - candidate_action.action_cost
                if is_selected
                else candidate_raw_reward - candidate_action.action_cost
            )
            steps.append(
                {
                    "run_id": run_id,
                    "world_id": world.world_id,
                    "method": method,
                    "seed": int(seed),
                    "episode_index": 0,
                    "step": step,
                    "action_id": candidate_action.action_id,
                    "action_type": candidate_action.action_type,
                    "action_probability": float(probabilities[candidate_index].item()),
                    "action_probabilities": json.dumps(probabilities.tolist()),
                    "valid_action_count": int(mask.sum()),
                    "masked_action_count": int((~mask).sum()),
                    "before_structure_hash": before_hash,
                    "after_structure_hash": candidate_after.structure_hash,
                    "accepted": bool(accepted and is_selected),
                    "selected_candidate": bool(is_selected),
                    "raw_reward": candidate_raw_reward,
                    "action_cost": candidate_action.action_cost,
                    "reward": candidate_reward,
                    "policy_utility_before": before_utility,
                    "policy_utility_after": candidate_after.utility,
                    "used_test_splits": json.dumps([]),
                    "mln_backend": candidate_after.fit.backend,
                    "full_mln_refit": not candidate_after.cache_hit,
                    "full_refit_budget_used": budget_used,
                    "candidate_source_identity_used": False,
                    "evaluation_action_selection": config.evaluation_action_selection,
                    "evaluation_branch_width": config.evaluation_branch_width,
                }
            )
        step += 1
    visited_structures.setdefault(canonical_structure(structure), current)
    validation_evaluations = [
        evaluator.evaluate(candidate, role="validation")
        for candidate in visited_structures
    ]
    best_validation = max(validation_evaluations, key=lambda row: row.utility)
    final_structure = best_validation.structure
    if final_report:
        final_id = evaluator.evaluate(final_structure, role="final_id")
        final_ood = evaluator.evaluate(final_structure, role="final_ood")
        # Frozen test roles are opened only after validation has selected the structure.
        final_evaluation = StructureEvaluation(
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
            metrics={**final_ood.metrics, **{f"id_{k}": v for k, v in final_id.metrics.items()}},
            per_unit_losses=final_ood.per_unit_losses,
            predictions=final_ood.predictions,
            inference_seconds=final_ood.inference_seconds + final_id.inference_seconds,
            total_seconds=final_ood.total_seconds + final_id.total_seconds,
        )
        prediction_records = [
            {**row, "split": "D_id_test"} for row in final_id.predictions
        ] + [{**row, "split": "D_ood_test"} for row in final_ood.predictions]
    else:
        final_evaluation = best_validation
        prediction_records = []
    for row in steps:
        row["selected_structure_hash"] = best_validation.structure_hash
        row["validation_candidate_count"] = len(validation_evaluations)
    return SearchResult(
        run_id=run_id,
        world_id=world.world_id,
        method=method,
        seed=int(seed),
        final_structure=final_structure,
        best_structure=best_structure,
        final_evaluation=final_evaluation,
        best_validation_evaluation=best_validation,
        step_records=steps,
        episode_records=[],
        fit_records=evaluator.fit_records,
        prediction_records=prediction_records,
        access_records=[event for event in world.data.events if event["run_id"] == run_id],
        wall_clock_seconds=float(time.perf_counter() - started),
    )


def evaluate_actor_critic_policy(
    world: RigorousWorld,
    policy: ActorCriticPolicy,
    *,
    seed: int,
    config: ActorCriticConfig,
    mln_config: MLNFitConfig,
    objective_config: ObjectiveConfig,
    run_id: str,
    initial_structure: Sequence[str] | None = None,
) -> SearchResult:
    policy.actor.eval()
    policy.critic.eval()
    return _run_policy_search(
        world,
        policy,
        seed=seed,
        config=config,
        mln_config=mln_config,
        objective_config=objective_config,
        run_id=run_id,
        initial_structure=initial_structure,
    )


def validate_actor_critic_policy(
    world: RigorousWorld,
    policy: ActorCriticPolicy,
    *,
    seed: int,
    config: ActorCriticConfig,
    mln_config: MLNFitConfig,
    objective_config: ObjectiveConfig,
    run_id: str,
    initial_structure: Sequence[str] | None = None,
) -> SearchResult:
    """Score a frozen policy using only policy and validation data roles."""

    policy.actor.eval()
    policy.critic.eval()
    return _run_policy_search(
        world,
        policy,
        seed=seed,
        config=config,
        mln_config=mln_config,
        objective_config=objective_config,
        run_id=run_id,
        final_report=False,
        initial_structure=initial_structure,
    )

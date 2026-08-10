import hashlib

import numpy as np
import torch

from concfmln.mln_backend import MLNFitConfig
from concfmln.rigorous_actor_critic import (
    ActorCriticConfig,
    _build_policy,
    _policy_distribution,
    evaluate_actor_critic_policy,
    train_actor_critic,
    validate_actor_critic_policy,
)
from concfmln.rigorous_search import ACTION_TYPES, ObjectiveConfig, structure_hash
from concfmln.rigorous_world import generate_rigorous_world


def _parameter_hash(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for parameter in module.parameters():
        digest.update(parameter.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _settings():
    return (
        ActorCriticConfig(hidden_dim=16, episodes_per_world=1, max_steps_per_episode=2),
        MLNFitConfig(max_iterations=60),
        ObjectiveConfig(complexity_penalty_weight=0.003),
    )


def test_actor_critic_trains_with_n_step_losses_and_hard_masks() -> None:
    worlds = [
        generate_rigorous_world(32000 + index, "Easy", world_index=index)
        for index in range(2)
    ]
    actor_config, mln_config, objective_config = _settings()
    policy, steps, episodes = train_actor_critic(
        worlds,
        seed=2026,
        config=actor_config,
        mln_config=mln_config,
        objective_config=objective_config,
        run_id="ac-train-test",
    )
    assert policy.training_steps == 2
    assert len(episodes) == 2
    assert all(row["n_step"] == actor_config.n_step for row in episodes)
    assert all(row["advantage_stop_gradient"] for row in episodes)
    assert np.isfinite(
        [
            value
            for row in episodes
            for value in (
                row["actor_loss"],
                row["critic_loss"],
                row["total_loss"],
                row["entropy"],
                row["actor_grad_norm"],
                row["critic_grad_norm"],
            )
        ]
    ).all()
    assert any(row["masked_action_count"] > 0 for row in steps)
    assert all(row["used_test_splits"] == "[]" for row in steps + episodes)
    assert not any(event["test_access"] for world in worlds for event in world.data.events)


def test_independent_policy_seeds_do_not_collapse_to_identical_training() -> None:
    worlds_a = [generate_rigorous_world(33000, "Easy", world_index=0)]
    worlds_b = [generate_rigorous_world(33000, "Easy", world_index=0)]
    actor_config, mln_config, objective_config = _settings()
    first, first_steps, _ = train_actor_critic(
        worlds_a,
        seed=2026,
        config=actor_config,
        mln_config=mln_config,
        objective_config=objective_config,
        run_id="seed-a",
    )
    second, second_steps, _ = train_actor_critic(
        worlds_b,
        seed=3026,
        config=actor_config,
        mln_config=mln_config,
        objective_config=objective_config,
        run_id="seed-b",
    )
    assert _parameter_hash(first.actor) != _parameter_hash(second.actor)
    first_actions = [row["action_id"] for row in first_steps]
    second_actions = [row["action_id"] for row in second_steps]
    assert first_actions != second_actions or _parameter_hash(first.critic) != _parameter_hash(
        second.critic
    )


def test_source_neutral_heuristic_prior_changes_policy_ranking() -> None:
    feature_dim = len(ACTION_TYPES) + 18
    state_dim = feature_dim * 2 + len(ACTION_TYPES) + 4
    config = ActorCriticConfig(hidden_dim=8, heuristic_prior_weight=1.0)
    policy = _build_policy(feature_dim, state_dim, seed=2026, config=config)
    for parameter in policy.actor.parameters():
        parameter.data.zero_()
    features = np.zeros((2, feature_dim), dtype=np.float32)
    # Index 19 is the robust mean signal in ActionFeatureBuilder's stable
    # source-neutral action feature schema.
    features[0, 19] = 1.0
    _, probabilities = _policy_distribution(
        policy,
        features,
        np.asarray([True, True]),
        temperature=1.0,
        state_features=np.zeros(state_dim, dtype=np.float32),
        heuristic_prior_weight=config.heuristic_prior_weight,
    )
    assert probabilities[0].item() > probabilities[1].item()


def test_frozen_policy_evaluation_does_not_update_parameters() -> None:
    actor_config, mln_config, objective_config = _settings()
    train_world = generate_rigorous_world(34000, "Easy", world_index=0)
    policy, _, _ = train_actor_critic(
        [train_world],
        seed=2026,
        config=actor_config,
        mln_config=mln_config,
        objective_config=objective_config,
        run_id="frozen-train",
    )
    before_actor = _parameter_hash(policy.actor)
    before_critic = _parameter_hash(policy.critic)
    test_world = generate_rigorous_world(44000, "Easy", world_index=8)
    result = evaluate_actor_critic_policy(
        test_world,
        policy,
        seed=2026,
        config=actor_config,
        mln_config=mln_config,
        objective_config=objective_config,
        run_id="frozen-eval",
    )
    assert _parameter_hash(policy.actor) == before_actor
    assert _parameter_hash(policy.critic) == before_critic
    assert result.final_evaluation.fit.backend == "native_grounded_mln_pseudolikelihood"
    assert np.isfinite(list(result.final_evaluation.metrics.values())).all()
    assert any(event["test_access"] for event in result.access_records)
    assert all(
        event["purpose"] == "final_report"
        for event in result.access_records
        if event["test_access"]
    )


def test_validation_search_checks_every_visited_structure_without_test_access() -> None:
    actor_config, mln_config, objective_config = _settings()
    actor_config = ActorCriticConfig(
        hidden_dim=16,
        episodes_per_world=1,
        max_steps_per_episode=3,
        evaluation_action_selection="argmax",
    )
    train_world = generate_rigorous_world(35000, "Easy", world_index=0)
    policy, _, _ = train_actor_critic(
        [train_world],
        seed=2026,
        config=actor_config,
        mln_config=mln_config,
        objective_config=objective_config,
        run_id="visited-train",
    )
    validation_world = generate_rigorous_world(45000, "Easy", world_index=8)
    result = validate_actor_critic_policy(
        validation_world,
        policy,
        seed=2026,
        config=actor_config,
        mln_config=mln_config,
        objective_config=objective_config,
        run_id="visited-validation",
    )
    visited_hashes = {structure_hash(validation_world.initial_structure)} | {
        row["after_structure_hash"] for row in result.step_records
    }
    assert result.step_records
    assert all(
        row["validation_candidate_count"] == len(visited_hashes)
        for row in result.step_records
    )
    assert result.prediction_records == []
    assert result.final_evaluation.evaluation_role == "validation"
    assert not any(event["test_access"] for event in result.access_records)


def test_training_selects_checkpoint_only_from_independent_validation_worlds() -> None:
    train_worlds = [
        generate_rigorous_world(36000 + index, difficulty, world_index=index)
        for index, difficulty in enumerate(("Easy", "Medium", "Hard"))
    ]
    validation_world = generate_rigorous_world(46000, "Medium", world_index=9)
    config = ActorCriticConfig(
        hidden_dim=16,
        episodes_per_world=2,
        max_steps_per_episode=1,
        normalize_advantages=True,
        evaluation_action_selection="argmax",
    )
    mln_config = MLNFitConfig(max_iterations=60)
    objective_config = ObjectiveConfig(complexity_penalty_weight=0.003)
    policy, _, episodes = train_actor_critic(
        train_worlds,
        validation_worlds=[validation_world],
        seed=2026,
        config=config,
        mln_config=mln_config,
        objective_config=objective_config,
        run_id="checkpoint-selection",
    )
    aggregate = [
        row
        for row in policy.validation_records
        if row["world_id"] == "VALIDATION_AGGREGATE"
    ]
    assert len(episodes) == 6
    assert len(aggregate) == 2
    assert sum(bool(row["selected_checkpoint"]) for row in aggregate) == 1
    assert policy.selected_epoch in {0, 1}
    assert np.isfinite(policy.selected_validation_score)
    assert not any(
        event["test_access"]
        for world in (*train_worlds, validation_world)
        for event in world.data.events
    )


def test_training_can_continue_a_compatible_policy_and_carried_structure() -> None:
    actor_config, mln_config, objective_config = _settings()
    world = generate_rigorous_world(47000, "Easy", world_index=1)
    first, _, _ = train_actor_critic(
        [world],
        seed=2026,
        config=actor_config,
        mln_config=mln_config,
        objective_config=objective_config,
        run_id="rolling-first",
    )
    prior_steps = first.training_steps
    editable = next(
        rule_id
        for rule_id in world.candidate_order
        if world.rules[rule_id].admissible
    )
    continued, steps, _ = train_actor_critic(
        [world],
        seed=3026,
        config=actor_config,
        mln_config=mln_config,
        objective_config=objective_config,
        run_id="rolling-second",
        initial_policy=first,
        initial_structures={world.world_id: ("BIAS", editable)},
    )
    assert continued is first
    assert continued.training_steps > prior_steps
    assert steps
    assert not any(event["test_access"] for event in world.data.events)

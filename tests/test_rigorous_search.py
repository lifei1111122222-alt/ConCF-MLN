import numpy as np

from concfmln.mln_backend import MLNFitConfig
from concfmln.rigorous_search import (
    ACTION_TYPES,
    ActionFeatureBuilder,
    ObjectiveConfig,
    StructureEvaluator,
    enumerate_legal_actions,
)
from concfmln.rigorous_world import generate_rigorous_world


def _world():
    return generate_rigorous_world(20260810, "Hard", world_index=4)


def test_structure_evaluation_uses_grounded_mln_and_all_robust_views() -> None:
    world = _world()
    selected = [rule_id for rule_id in world.candidate_order if world.rules[rule_id].admissible][
        :3
    ]
    evaluator = StructureEvaluator(
        world,
        run_id="evaluation-test",
        mln_config=MLNFitConfig(max_iterations=100),
        objective_config=ObjectiveConfig(),
    )
    result = evaluator.evaluate(("BIAS", *selected), role="validation")
    assert result.fit.backend == "native_grounded_mln_pseudolikelihood"
    assert result.fit.optimizer == "scipy_L-BFGS-B"
    assert result.fit.converged
    assert len(result.robust_environment_log_losses) == 6
    assert np.isfinite(
        [
            result.id_log_loss,
            result.robust_aggregated_log_loss,
            result.complexity,
            result.utility,
            *result.metrics.values(),
        ]
    ).all()
    assert not any(event["test_access"] for event in world.data.events)


def test_structure_cache_is_exact_and_does_not_refit() -> None:
    world = _world()
    evaluator = StructureEvaluator(
        world,
        run_id="cache-test",
        mln_config=MLNFitConfig(max_iterations=80),
        objective_config=ObjectiveConfig(),
    )
    first = evaluator.evaluate(world.initial_structure, role="policy")
    fit_count = len(evaluator.fit_records)
    second = evaluator.evaluate(world.initial_structure, role="policy")
    assert second.cache_hit
    assert len(evaluator.fit_records) == fit_count
    assert first.structure_hash == second.structure_hash
    assert np.array_equal(first.fit.weights, second.fit.weights)
    assert first.utility == second.utility


def test_six_edit_types_are_real_structure_transformations() -> None:
    world = _world()
    observed = set()
    observed.update(action.action_type for action in enumerate_legal_actions(world, world.initial_structure))
    merge_id, merge_components = next(iter(world.edit_relations["merge"].items()))
    merge_structure = ("BIAS", *merge_components)
    observed.update(action.action_type for action in enumerate_legal_actions(world, merge_structure))
    for relation_name in ("generalize", "specialize", "prune"):
        source_id = next(iter(world.edit_relations[relation_name]))
        observed.update(
            action.action_type
            for action in enumerate_legal_actions(world, ("BIAS", source_id))
        )
    assert observed == set(ACTION_TYPES)
    merge_action = next(
        action
        for action in enumerate_legal_actions(world, merge_structure)
        if action.action_type == "MERGE" and action.added_rule_ids == (merge_id,)
    )
    assert set(merge_components).isdisjoint(merge_action.after_structure)
    assert merge_id in merge_action.after_structure


def test_action_features_are_finite_source_neutral_policy_inputs() -> None:
    world = _world()
    builder = ActionFeatureBuilder(world, run_id="feature-test")
    action = enumerate_legal_actions(world, world.initial_structure)[0]
    values = builder.build(action, previous_gain=0.1, memory_rule_ids=set())
    assert values.shape == (builder.feature_count,)
    assert np.isfinite(values).all()
    assert world.rules[action.added_rule_ids[0]].proposal_source not in values.astype(str)

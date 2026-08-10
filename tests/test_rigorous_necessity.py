import numpy as np

from concfmln.mln_backend import MLNFitConfig
from concfmln.rigorous_necessity import (
    ConditionalNecessityConfig,
    evaluate_conditional_removal,
)
from concfmln.rigorous_search import ObjectiveConfig, StructureEvaluator
from concfmln.rigorous_world import generate_rigorous_world


def _run():
    world = generate_rigorous_world(35000, "Medium", world_index=3)
    selected = [rule_id for rule_id in world.candidate_order if world.rules[rule_id].admissible][
        :3
    ]
    evaluator = StructureEvaluator(
        world,
        run_id="necessity-test",
        mln_config=MLNFitConfig(max_iterations=80),
        objective_config=ObjectiveConfig(complexity_penalty_weight=0.003),
    )
    result = evaluate_conditional_removal(
        world,
        ("BIAS", *selected),
        run_id="necessity-test",
        evaluator=evaluator,
        config=ConditionalNecessityConfig(
            context_subset_count=3,
            bootstrap_repeats=100,
            context_seed=2026,
            bootstrap_seed=3026,
        ),
    )
    return world, selected, result


def test_necessity_uses_multiple_contexts_and_paired_bootstrap() -> None:
    world, selected, result = _run()
    assert result.core_structure == ("BIAS", *sorted(selected))
    assert len(result.rule_rows) == len(selected)
    assert len(result.context_rows) == len(selected) * 3
    assert result.bootstrap_rows
    for row in result.rule_rows:
        assert row["paired_unit_count"] > 0
        assert row["bootstrap_repeats"] == 100
        assert row["full_model_converged"]
        assert row["used_test_splits"] == "[]"
        assert row["bootstrap_lcb"] <= row["conditional_necessity_mean"] <= row["bootstrap_ucb"]
    assert all(row["used_test_splits"] == "[]" for row in result.context_rows)
    assert not any(event["test_access"] for event in world.data.events)


def test_necessity_replay_uses_common_deterministic_contexts_and_indices() -> None:
    first_world, selected, first = _run()
    second_world, _, second = _run()
    assert first_world.generation_fingerprint == second_world.generation_fingerprint
    first_contexts = [
        (row["rule_id"], row["context_index"], row["context_structure_hash"])
        for row in first.context_rows
    ]
    second_contexts = [
        (row["rule_id"], row["context_index"], row["context_structure_hash"])
        for row in second.context_rows
    ]
    assert first_contexts == second_contexts
    first_hashes = {row["rule_id"]: row["bootstrap_index_hash"] for row in first.rule_rows}
    second_hashes = {row["rule_id"]: row["bootstrap_index_hash"] for row in second.rule_rows}
    assert first_hashes == second_hashes
    assert np.isfinite(
        [
            value
            for row in first.rule_rows
            for value in (
                row["conditional_necessity_mean"],
                row["bootstrap_lcb"],
                row["bootstrap_ucb"],
            )
        ]
    ).all()


def test_removal_has_no_truth_based_immutable_rules() -> None:
    world, selected, result = _run()
    assert set(result.removed_rule_ids).issubset(set(selected))
    assert "BIAS" not in result.removed_rule_ids
    assert all(rule_id != "BIAS" for rule_id in selected)
    assert world.initial_structure == ("BIAS",)

import numpy as np

from concfmln.mln_backend import MLNFitConfig
from concfmln.rigorous_baselines import (
    BASELINE_METHODS,
    BaselineConfig,
    run_baseline_search,
    train_action_ranker,
)
from concfmln.rigorous_search import ObjectiveConfig
from concfmln.rigorous_world import generate_rigorous_world


def _settings():
    return (
        BaselineConfig(beam_width=2, greedy_branch_width=2, ranker_samples_per_world=3),
        MLNFitConfig(max_iterations=60),
        ObjectiveConfig(complexity_penalty_weight=0.003),
    )


def test_all_baselines_use_shared_mln_backend_and_test_only_final_reporting() -> None:
    baseline_config, mln_config, objective_config = _settings()
    train_worlds = [
        generate_rigorous_world(36000 + index, "Easy", world_index=index)
        for index in range(2)
    ]
    ranker = train_action_ranker(
        train_worlds,
        seed=2026,
        baseline_config=baseline_config,
        mln_config=mln_config,
        objective_config=objective_config,
        run_id="ranker-test",
    )
    assert ranker.training_row_count == 6
    assert all(row["used_test_splits"] == "[]" for row in ranker.training_records)
    for method in BASELINE_METHODS:
        world = generate_rigorous_world(46000, "Easy", world_index=8)
        result = run_baseline_search(
            world,
            method,
            seed=2026,
            baseline_config=baseline_config,
            mln_config=mln_config,
            objective_config=objective_config,
            run_id=f"baseline-{method}",
            ranker=ranker if method == "Learned-ranker" else None,
        )
        assert result.final_evaluation.fit.backend == "native_grounded_mln_pseudolikelihood"
        assert np.isfinite(list(result.final_evaluation.metrics.values())).all()
        assert all(row["used_test_splits"] == "[]" for row in result.step_records)
        assert any(event["test_access"] for event in result.access_records)
        assert all(
            event["purpose"] == "final_report"
            for event in result.access_records
            if event["test_access"]
        )


def test_beam_keeps_a_distinct_frontier_trace() -> None:
    baseline_config, mln_config, objective_config = _settings()
    world = generate_rigorous_world(47000, "Hard", world_index=5)
    result = run_baseline_search(
        world,
        "Beam",
        seed=2026,
        baseline_config=baseline_config,
        mln_config=mln_config,
        objective_config=objective_config,
        run_id="beam-trace",
    )
    structures = {row["after_structure_hash"] for row in result.step_records}
    assert len(structures) >= 2
    assert max(row["frontier_size"] for row in result.step_records) >= 1

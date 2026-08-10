from pathlib import Path
import json
from types import SimpleNamespace
import zipfile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pykeen")

from concfmln.mln_backend import MLNFitConfig
from concfmln.real_tasks import (
    _copy_dataset_sources,
    _body_graph,
    _query_attribute_matrix,
    _load_dataset,
    _mln_config,
    _relation_targets,
    QueryExample,
    build_real_world,
    load_real_task_settings,
    normalize_real_task_metadata,
    refresh_real_task_summary,
)
from concfmln.rigorous_search import ObjectiveConfig, StructureEvaluator


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_real_task_mln_adapter_ignores_descriptive_backend_fields() -> None:
    _, rigorous = load_real_task_settings(PROJECT_ROOT / "config.yaml")
    config = _mln_config(rigorous["mln"])
    assert config.max_iterations == rigorous["mln"]["max_iterations"]


def test_metadata_normalization_only_fills_documented_optional_fields(tmp_path: Path) -> None:
    root = tmp_path / "real_tasks"
    (root / "search").mkdir(parents=True)
    pd.DataFrame(
        [{"task_id": None, "error": None, "metric": 0.75}]
    ).to_csv(root / "run_registry.csv", index=False)
    pd.DataFrame(
        [{"training_epoch": None, "full_refit_budget_used": None, "probability": 0.25}]
    ).to_csv(root / "search" / "actor_critic_steps.csv", index=False)
    (root / "run_summary.json").write_text(
        json.dumps(
            {
                "datasets_requested": ["synthetic-test"],
                "requested_target_task_count": 1,
                "completed_dataset_count": 1,
                "completed_target_task_count": 1,
                "leakage_audit_pass": True,
                "matrix_complete": True,
            }
        ),
        encoding="utf-8",
    )
    audit = normalize_real_task_metadata(root)
    summary = refresh_real_task_summary(root)
    registry = pd.read_csv(root / "run_registry.csv")
    actor = pd.read_csv(root / "search" / "actor_critic_steps.csv")
    assert audit
    assert registry.loc[0, "error"] == "none"
    assert registry.loc[0, "metric"] == 0.75
    assert actor.loc[0, "training_epoch"] == -1
    assert actor.loc[0, "probability"] == 0.25
    assert summary["numeric_finite"]
    assert summary["all_checks_pass"]


def test_public_relation_world_uses_disjoint_runtime_roles() -> None:
    settings, rigorous = load_real_task_settings(PROJECT_ROOT / "config.yaml")
    dataset = _load_dataset("Kinships", PROJECT_ROOT / "data_cache" / "pykeen")
    training = dataset.training.mapped_triples.detach().cpu().numpy()
    validation = dataset.validation.mapped_triples.detach().cpu().numpy()
    target = _relation_targets(
        training,
        validation,
        entity_count=dataset.num_entities,
        tasks_per_dataset=1,
        min_validation_positive=8,
    )[0].relation_id
    bundle = build_real_world(
        dataset_name="Kinships",
        dataset=dataset,
        target_relation_id=target,
        task_index=0,
        settings=settings,
    )
    assert bundle.world._ground_truth_rule_ids == ()
    assert bundle.world.candidate_order
    assert any(bundle.world.rules[rule_id].admissible for rule_id in bundle.world.candidate_order)
    assert bundle.source_metadata["generator_negative_filter_splits"] == '["D_gen"]'
    assert bundle.source_metadata["policy_negative_filter_splits"] == '["D_gen"]'
    assert bundle.source_metadata["validation_negative_filter_splits"] == '["D_gen","D_val"]'
    assert not bundle.world.data.events

    evaluator = StructureEvaluator(
        bundle.world,
        run_id="real-task-unit-test",
        mln_config=MLNFitConfig(max_iterations=30),
        objective_config=ObjectiveConfig(**rigorous["objective"]),
    )
    evaluation = evaluator.evaluate(bundle.world.initial_structure, role="validation")
    assert evaluation.fit.converged
    assert np.isfinite([evaluation.utility, evaluation.metrics["auprc"]]).all()
    assert not any(event["test_access"] for event in bundle.world.data.events)


def test_target_direct_feature_is_blocked_but_nontrivial_paths_are_available() -> None:
    training = np.asarray(
        [
            [0, 0, 1],
            [1, 1, 2],
            [1, 0, 0],
        ],
        dtype=np.int64,
    )
    queries = [
        QueryExample("positive", 0, 0, 1, 1, "D_gen"),
        QueryExample("path", 0, 0, 2, 0, "D_gen"),
    ]
    edges, outgoing = _body_graph(
        training,
        target_relation_id=0,
        relation_ids=(0, 1),
        include_target_relation=True,
    )
    features = _query_attribute_matrix(
        queries,
        (0, 1),
        edges,
        outgoing,
        target_relation_id=0,
        feature_protocol="bidirectional_direct_self_and_mixed_path",
    )
    # The target edge itself is never exposed as a direct feature, while its
    # inverse and a non-trivial target->body path remain observable.
    assert features[0, 0] == 0
    assert features[0, 2] == 1
    mixed_offset = 4 * 2
    assert features[1, mixed_offset + 1] == 1
    assert features.shape == (2, 16)


def test_target_selection_has_no_frozen_test_input() -> None:
    training = np.asarray(
        [
            [0, 0, 1],
            [1, 0, 2],
            [2, 1, 0],
            [3, 1, 0],
        ],
        dtype=np.int64,
    )
    validation = np.asarray(
        [
            [0, 0, 2],
            [2, 0, 3],
            [1, 1, 3],
            [3, 1, 2],
        ],
        dtype=np.int64,
    )
    selections = _relation_targets(
        training,
        validation,
        entity_count=4,
        tasks_per_dataset=2,
        min_validation_positive=2,
    )
    assert [selection.relation_id for selection in selections] == [0, 1]
    assert all(selection.training_pair_density < 0.5 for selection in selections)


def test_dataset_source_snapshot_supports_pykeen_archives(tmp_path: Path) -> None:
    archive = tmp_path / "dataset.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("Release/train.txt", "h\tr\tt\n")
        handle.writestr("Release/valid.txt", "h\tr\tt\n")
        handle.writestr("Release/test.txt", "h\tr\tt\n")
    dataset = SimpleNamespace(
        training_path=None,
        validation_path=None,
        testing_path=None,
        path=archive,
        relative_training_path=Path("Release/train.txt"),
        relative_validation_path=Path("Release/valid.txt"),
        relative_testing_path=Path("Release/test.txt"),
    )
    rows = _copy_dataset_sources(dataset, dataset_name="FB15k-237", destination=tmp_path / "out")
    assert len(rows) == 3
    assert {row["loader"] for row in rows} == {"pykeen_zip_archive"}
    assert all((tmp_path / "out" / row["copied_path"]).is_file() for row in rows)

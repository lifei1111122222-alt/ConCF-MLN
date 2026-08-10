from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from concfmln.evidence_upgrade import (
    TemporalBundle,
    _all_present_numeric_values_finite,
    _time_role_triples,
    _unmasked_bundle,
    load_upgrade_settings,
)
from concfmln.evidence_shards import _shard_config
from concfmln.rigorous_world import generate_rigorous_world


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_temporal_role_boundaries_are_ordered_and_disjoint() -> None:
    rows = np.asarray(
        [[index % 4, index % 3, (index + 1) % 4, index, 0] for index in range(40)],
        dtype=np.int64,
    )
    roles, boundaries = _time_role_triples(rows[:, :4], [0.25, 0.5, 0.75, 1.0])
    assert boundaries["D_gen_max_time"] < boundaries["D_pol_max_time"]
    assert boundaries["D_pol_max_time"] < boundaries["D_val_max_time"]
    assert boundaries["D_val_max_time"] < boundaries["D_id_test_max_time"]
    assert sum(len(value) for value in roles.values()) == len(rows)
    assert not set(map(tuple, roles["D_gen"])).intersection(
        set(map(tuple, roles["D_pol"]))
    )


def test_unmasked_ablation_does_not_mutate_original_world() -> None:
    world = generate_rigorous_world(20260807, "Hard", world_index=0)
    bundle = TemporalBundle(
        world=world,
        dataset="synthetic-control",
        task_id="synthetic-control-0",
        target_relation_id=0,
        query_metadata={},
        source_metadata={},
    )
    original_vectors = {
        rule_id: rule.mask_vector for rule_id, rule in world.rules.items()
    }
    ablation = _unmasked_bundle(bundle)
    assert ablation.world is not world
    assert all(
        all(ablation.world.rules[rule_id].mask_vector)
        for rule_id in ablation.world.candidate_order
    )
    assert {
        rule_id: rule.mask_vector for rule_id, rule in world.rules.items()
    } == original_vectors
    assert ablation.world.generation_fingerprint != world.generation_fingerprint


def test_upgrade_configuration_has_fixed_temporal_task_partition() -> None:
    settings = load_upgrade_settings(PROJECT_ROOT / "config.yaml")
    temporal = settings["temporal"]
    assert int(temporal["target_relation_count"]) == (
        int(temporal["training_task_count"])
        + int(temporal["validation_task_count"])
        + int(temporal["test_task_count"])
    )
    assert temporal["time_quantiles"][-1] == 1.0
    assert len(temporal["sources"]) >= 2
    assert settings["evidence_tier"] == "PREREGISTERED_CONFIRMATION_EXTENSION"
    assert settings["efficiency_control"]["refit_budgets"] == [1, 2, 4, 8, 16]


def test_seed_shard_preserves_protocol_except_algorithm_seed() -> None:
    payload = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    original = payload["evidence_upgrade"]
    shard = _shard_config(payload, 4001)["evidence_upgrade"]
    assert shard["algorithm_seeds"] == [4001]
    assert original["algorithm_seeds"] != shard["algorithm_seeds"]
    for key in original:
        if key != "algorithm_seeds":
            assert shard[key] == original[key]


def test_structural_missing_numeric_cells_are_not_nonfinite_results() -> None:
    frame = pd.DataFrame({"metric": [0.4, np.nan], "variant_only": [np.nan, 1.2]})
    assert _all_present_numeric_values_finite(frame)
    frame.loc[1, "metric"] = np.inf
    assert not _all_present_numeric_values_finite(frame)

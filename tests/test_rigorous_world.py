import numpy as np
import pytest

from concfmln.rigorous_world import (
    MASK_FIELDS,
    RelationalNetwork,
    RuleTemplate,
    generate_rigorous_world,
    ground_rule,
    public_candidate_records,
)


def test_attribute_and_relation_rules_ground_first_order_clauses() -> None:
    network = RelationalNetwork(
        network_id="grounding",
        attributes=np.asarray([[1, 0], [0, 1], [1, 1]], dtype=np.int8),
        relations=np.asarray(
            [
                [
                    [0, 1, 0],
                    [0, 0, 1],
                    [0, 0, 0],
                ]
            ],
            dtype=np.int8,
        ),
        labels=np.asarray([0, 1, 0], dtype=np.int8),
    )
    attribute = RuleTemplate("A", "attribute", attribute_ids=(0,))
    relation = RuleTemplate("R", "relation", relation_ids=(0,))
    registry = {"A": attribute, "R": relation}
    attribute_clauses = ground_rule(attribute, network, registry)
    relation_clauses = ground_rule(relation, network, registry)
    assert [clause.atom_indices for clause in attribute_clauses] == [(0,), (2,)]
    assert [clause.atom_indices for clause in relation_clauses] == [(1, 0), (2, 1)]
    assert all(clause.positive == (False, True) for clause in relation_clauses)


def test_world_is_reproducible_and_public_candidates_hide_truth() -> None:
    first = generate_rigorous_world(20260806, "Medium", world_index=2)
    second = generate_rigorous_world(20260806, "Medium", world_index=2)
    assert first.generation_fingerprint == second.generation_fingerprint
    assert first.candidate_order == second.candidate_order
    records = public_candidate_records(first)
    assert len(records) == first.factors.candidate_count
    assert all("expected_rule" not in row for row in records)
    assert all("is_ground_truth" not in row for row in records)
    assert all("category" not in row for row in records)
    assert all(tuple(name in row for name in MASK_FIELDS) == (True,) * 5 for row in records)
    assert all("drift_valid" not in row for row in records)


def test_candidate_order_is_not_truth_first() -> None:
    world = generate_rigorous_world(20260807, "Hard", world_index=3)
    truth = set(world.ground_truth(purpose="final_report", run_id="audit"))
    positions = [index for index, rule_id in enumerate(world.candidate_order) if rule_id in truth]
    assert positions != list(range(len(positions)))


def test_data_access_guard_blocks_test_use_during_search() -> None:
    world = generate_rigorous_world(20260808, "Easy", world_index=0)
    with pytest.raises(PermissionError):
        world.data.get_split("D_ood_test", purpose="policy_search", run_id="bad")
    with pytest.raises(PermissionError):
        world.ground_truth(purpose="policy_search", run_id="bad")
    test_networks = world.data.get_split(
        "D_ood_test", purpose="final_report", run_id="report"
    )
    assert test_networks
    assert world.data.events[-1]["test_access"] is True


def test_only_initial_bias_is_immutable() -> None:
    world = generate_rigorous_world(20260809, "Hard", world_index=5)
    assert world.initial_structure == ("BIAS",)
    assert "BIAS" not in world.addable_rule_ids
    assert all(rule_id != "BIAS" for rule_id in world.candidate_order)

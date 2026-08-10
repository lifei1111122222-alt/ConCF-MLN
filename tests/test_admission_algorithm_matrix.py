from __future__ import annotations

from concfmln.admission_algorithm_matrix import (
    CONDITIONS,
    _build_world_partition,
    _condition_world,
    _load_settings,
    _raw_pool_hash,
)
from concfmln.rigorous_search import enumerate_legal_actions


def test_paired_conditions_share_the_raw_pool_but_not_the_search_pool() -> None:
    settings = _load_settings("configs/admission_algorithm_matrix.yaml")
    base = _build_world_partition(settings, partition="evaluation", offset=3_000_000)[0]
    world_settings = settings["worlds"]
    with_world, with_aliases, with_validity, with_raw_count = _condition_world(
        base, condition="with_concf", world_settings=world_settings
    )
    without_world, without_aliases, without_validity, without_raw_count = _condition_world(
        base, condition="without_concf", world_settings=world_settings
    )

    assert CONDITIONS == ("with_concf", "without_concf")
    assert with_aliases == without_aliases
    assert with_validity == without_validity
    assert with_raw_count == without_raw_count
    assert _raw_pool_hash(base, with_aliases) == _raw_pool_hash(base, without_aliases)
    assert len(without_world.candidate_order) > len(with_world.candidate_order)
    with_actions = enumerate_legal_actions(with_world, with_world.initial_structure)
    without_actions = enumerate_legal_actions(without_world, without_world.initial_structure)
    assert all(
        all(with_world.rules[rule_id].admissible for rule_id in action.added_rule_ids)
        for action in with_actions
    )
    assert any(
        any(not without_validity[rule_id] for rule_id in action.added_rule_ids)
        for action in without_actions
    )

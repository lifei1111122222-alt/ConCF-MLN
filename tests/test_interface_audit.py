import json

import numpy as np

from concfmln.interface_audit import (
    SourceProposal,
    _canonical_key,
    _evaluate_candidate,
    _miner_payload,
    _parse_proposal,
    _rule_spec,
    _semantic_mask_stress_rows,
    _template_payload,
)
from concfmln.mln_backend import MLNFitConfig
from concfmln.rigorous_search import ActionFeatureBuilder, ObjectiveConfig, StructureEvaluator
from concfmln.rigorous_world import generate_rigorous_world


def test_four_source_adapters_recover_the_same_canonical_rule() -> None:
    world = generate_rigorous_world(58000, "Medium", world_index=12)
    rule_id = world.candidate_order[0]
    spec = _rule_spec("C01", world.rules[rule_id])
    proposals = (
        SourceProposal("Fixed pool", "fixed", "group", spec, {}),
        SourceProposal("Template generator", "template", "group", _template_payload(spec), {}),
        SourceProposal("Rule-miner export adapter", "miner", "group", _miner_payload(spec), {}),
        SourceProposal("Language-model JSON adapter", "llm", "group", spec, {}),
    )
    canonical_keys = []
    for proposal in proposals:
        normalized, failures = _parse_proposal(proposal)
        assert failures == []
        assert normalized is not None
        canonical_keys.append(_canonical_key(normalized))
    assert set(canonical_keys) == {world.rules[rule_id].canonical_key}


def test_llm_adapter_rejects_missing_required_empty_array() -> None:
    world = generate_rigorous_world(58100, "Medium", world_index=14)
    rule_id = world.candidate_order[0]
    incomplete = _rule_spec("C01", world.rules[rule_id])
    incomplete.pop("components")
    normalized, failures = _parse_proposal(
        SourceProposal("Language-model JSON adapter", "llm", "group", incomplete, {})
    )
    assert normalized is None
    assert failures == ["missing_field:components"]


def test_deterministic_mask_stress_covers_every_code_for_every_source() -> None:
    world = generate_rigorous_world(20261101, "Medium", world_index=1000)
    rows = _semantic_mask_stress_rows(
        world,
        seed=20261101,
        audit_config_hash="test-config",
        audit_code_hash="test-code",
    )
    expected_codes = {"TYPE", "SAFETY", "CONCEPT", "LOGIC", "SUPPORT"}
    assert len(rows) == 20
    assert {row["expected_rejection_code"] for row in rows} == expected_codes
    assert {row["observed_rejection_code"] for row in rows} == expected_codes
    assert all(row["schema_valid"] for row in rows)
    assert all(row["canonicalization_success"] for row in rows)
    assert all(row["mask_detection_match"] for row in rows)
    assert all(
        sum(not value for value in json.loads(row["mask_vector_json"])) == 1
        for row in rows
    )


def test_interface_f2_uses_only_policy_and_validation_roles() -> None:
    world = generate_rigorous_world(59000, "Medium", world_index=13)
    rule_id = next(
        rule_id
        for rule_id in world.candidate_order
        if world.rules[rule_id].admissible
    )
    evaluator = StructureEvaluator(
        world,
        run_id="interface-f2-test",
        mln_config=MLNFitConfig(max_iterations=60),
        objective_config=ObjectiveConfig(complexity_penalty_weight=0.003),
    )
    builder = ActionFeatureBuilder(world, run_id="interface-f2-test")
    result = _evaluate_candidate(world, rule_id, evaluator, builder)
    assert result["highest_fidelity"] == "F2"
    assert result["used_test_splits"] == []
    assert result["replay_consistent"]
    assert result["all_models_converged"]
    assert np.isfinite(
        [result["f2_reward"], result["measured_cost_seconds"]]
    ).all()
    assert not any(event["test_access"] for event in world.data.events)

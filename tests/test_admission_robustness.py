from __future__ import annotations

import json

import numpy as np

from concfmln.admission_robustness import (
    DIFFICULTIES,
    _clone_world_for_ablation,
    _compile_admission_case,
    _invalid_compiler_case,
    _surface_variants,
    canonicalize_surface_rule,
    run_compiler_difficulty,
)
from concfmln.interface_audit import SourceProposal, _parse_proposal
from concfmln.rigorous_world import RuleTemplate, generate_rigorous_world


def test_surface_canonicalizer_preserves_semantics_not_spelling() -> None:
    baseline = "Y(z) <- Y(x) & R1(x,y) & R2(y,z)"
    perturbed = "r2(bridge,target) ^ y(source) ^ r1(source,bridge) => y(target)"
    changed_direction = "Y(z) <- Y(x) & R1(y,x) & R2(y,z)"
    assert canonicalize_surface_rule(baseline) == canonicalize_surface_rule(perturbed)
    assert canonicalize_surface_rule(baseline) != canonicalize_surface_rule(changed_direction)


def test_surface_variants_collapse_and_redundancy_is_removed() -> None:
    rule = RuleTemplate(
        rule_id="PATH_TEST",
        kind="path",
        relation_ids=(3, 7),
    )
    canonical = {
        canonicalize_surface_rule(text) for _name, text in _surface_variants(rule)
    }
    assert len(canonical) == 1


def test_compiler_detects_all_hard_multi_violations() -> None:
    case, expected = _invalid_compiler_case(
        difficulty="Hard", case_index=3, support_threshold=5
    )
    result = _compile_admission_case(case)
    assert set(expected) == {"CONCEPT", "SUPPORT", "DATA_ROLE"}
    assert set(expected).issubset(result["detected_families"])
    assert not result["accepted"]


def test_extreme_compiler_case_couples_all_failure_families() -> None:
    case, expected = _invalid_compiler_case(
        difficulty="Extreme", case_index=0, support_threshold=5
    )
    result = _compile_admission_case(case)
    assert expected == ["TYPE", "SAFETY", "CONCEPT", "LOGIC", "SUPPORT", "DATA_ROLE"]
    assert result["detected_families"] == expected
    assert len(result["reason_details"]) == len(expected)
    assert not result["accepted"]


def test_compiler_stress_has_increasing_complexity_and_complete_discrimination() -> None:
    settings = {
        "difficulties": list(DIFFICULTIES),
        "invalid_cases_per_difficulty": 24,
        "valid_cases_per_difficulty": 8,
        "support_threshold": 5,
        "confidence_level": 0.95,
        "timing_repeats": 3,
    }
    rows, summaries, _confusion, discrimination, _taxonomy, _examples = (
        run_compiler_difficulty(settings, run_id="unit-test")
    )
    means = [
        next(row for row in summaries if row["difficulty"] == difficulty)[
            "mean_expected_violation_count"
        ]
        for difficulty in DIFFICULTIES
    ]
    assert np.all(np.diff(means) > 0.0)
    assert len(rows) == len(DIFFICULTIES) * (24 + 8)
    assert all(row["all_expected_violations_detected"] for row in rows)
    assert all(not row["used_test_for_selection"] for row in rows)
    assert all(json.loads(row["used_test_splits_json"]) == [] for row in rows)
    assert all(np.isfinite(row["compile_latency_ms"]) for row in rows)
    assert {row["difficulty"] for row in discrimination} == {"ALL", *DIFFICULTIES}
    assert len(discrimination) == (len(DIFFICULTIES) + 1) * 6 * 7
    assert sum(
        row["count"]
        for row in discrimination
        if row["difficulty"] == "ALL"
        and row["actual_primary_family"] != row["predicted_primary_family"]
    ) == 0


def test_source_parser_deduplicates_only_commutative_fields() -> None:
    proposal = SourceProposal(
        source="Fixed pool",
        source_candidate_id="test",
        group_id="test",
        native_payload={
            "candidate_id": "C1",
            "kind": " PATH ",
            "head_positive": True,
            "attribute_ids": [2, 1, 2],
            "relation_ids": [4, 3, 4],
            "components": [" B ", "A", "A"],
        },
        provenance={},
    )
    normalized, failures = _parse_proposal(proposal)
    assert not failures
    assert normalized is not None
    assert normalized["kind"] == "path"
    assert normalized["attribute_ids"] == (1, 2)
    assert normalized["relation_ids"] == (4, 3, 4)
    assert normalized["components"] == ("A", "B")


def test_ablation_clone_exposes_only_predeclared_contract_changes() -> None:
    world = generate_rigorous_world(2026080999, "Easy", world_index=0)
    full, aliases, validity, raw_count = _clone_world_for_ablation(
        world,
        variant="FULL_ADMISSION",
        semantic_alias_count=4,
        refit_budget=2,
    )
    no_mask, _, _, _ = _clone_world_for_ablation(
        world,
        variant="NO_COMPILER_MASK",
        semantic_alias_count=4,
        refit_budget=2,
    )
    search_only, _, _, _ = _clone_world_for_ablation(
        world,
        variant="SEARCH_ONLY",
        semantic_alias_count=4,
        refit_budget=2,
    )
    assert raw_count == len(world.candidate_order) + len(aliases)
    assert not any(alias in full.candidate_order for alias in aliases)
    assert not any(alias in no_mask.candidate_order for alias in aliases)
    assert all(alias in search_only.candidate_order for alias in aliases)
    assert not any(
        full.rules[rule_id].admissible and not validity[rule_id]
        for rule_id in full.candidate_order
    )
    assert all(no_mask.rules[rule_id].admissible for rule_id in no_mask.candidate_order)
    assert any(not validity[rule_id] for rule_id in search_only.candidate_order)

from pathlib import Path

from concfmln.anyburl_adapter import map_rule_to_attribute_id, parse_anyburl_rule
from concfmln.reviewer_extension import _compiler_stress, load_reviewer_settings


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_reviewer_extension_configuration_is_fixed_and_cross_family() -> None:
    settings = load_reviewer_settings(PROJECT_ROOT / "configs" / "reviewer_extension.yaml")
    assert settings["temporal"]["target_relation_count"] == 6
    assert len(settings["temporal"]["sources"]) == 2
    assert len(settings["algorithm_seeds"]) == 3
    assert settings["anyburl"]["official_version_label"] == "AnyBURL-23-1x"
    assert settings["efficiency"]["refit_budgets"] == [1, 2, 4, 8, 16]


def test_anyburl_parser_maps_direct_and_two_hop_rules() -> None:
    direct = parse_anyburl_rule(
        "12\t8\t0.75\tr5(X,Y) <= r2(X,Y)"
    )
    path = parse_anyburl_rule(
        "12\t8\t0.75\tr5(X,Y) <= r2(X,Z) r3(Z,Y)"
    )
    assert map_rule_to_attribute_id(
        direct, target_relation_id=5, body_relation_ids=(2, 3, 4)
    ) == (0, "mapped_direct")
    assert map_rule_to_attribute_id(
        path, target_relation_id=5, body_relation_ids=(2, 3, 4)
    ) == (4 * 3 + 0 * 3 + 1, "mapped_forward_path")


def test_compiler_stress_covers_six_failure_families_without_test_access() -> None:
    settings = {
        "seed": 2026080817,
        "invalid_cases_per_family": 4,
        "valid_case_count": 4,
        "evidence_tier": "TEST",
    }
    rows, summary = _compiler_stress(settings)
    assert summary["all_checks_pass"]
    assert summary["failure_family_coverage"] == 1.0
    assert summary["false_acceptance_rate"] == 0.0
    assert summary["false_rejection_rate"] == 0.0
    assert summary["mask_field_count"] == 5
    assert summary["data_role_guard_separate_from_mask"] is True
    assert "DATA_ROLE" not in summary["mask_fields"]
    assert summary["failure_family_count"] == 6
    assert all(row["used_test_splits"] == "[]" for row in rows)

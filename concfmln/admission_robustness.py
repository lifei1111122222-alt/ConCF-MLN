"""Difficulty-scaled admission, normalization, funnel, and ablation evidence.

The experiment is deliberately bounded.  Synthetic compiler cases test the
declared formal contract, observed proposal funnels are copied from immutable
source ledgers, and predictive test roles are opened only after each search has
finished selecting a structure.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import shutil
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml
from scipy.stats import beta

from .mln_backend import GroundedNetwork, MLNFitConfig
from .rigorous_baselines import BaselineConfig, run_baseline_search
from .rigorous_search import ObjectiveConfig, enumerate_legal_actions
from .rigorous_world import (
    DATA_ROLES,
    MASK_FIELDS,
    DataAccessGuard,
    RigorousWorld,
    RuleTemplate,
    generate_rigorous_world,
    stable_hash,
)


FAILURE_FAMILIES = ("TYPE", "SAFETY", "CONCEPT", "LOGIC", "SUPPORT", "DATA_ROLE")
DIFFICULTIES = ("Easy", "Medium", "Hard", "Extreme")
ABLATION_DIFFICULTIES = ("Easy", "Medium", "Hard")
DISCRIMINATION_LABELS = (*FAILURE_FAMILIES, "ACCEPT")
ABLATION_VARIANTS = ("FULL_ADMISSION", "NO_COMPILER_MASK", "SEARCH_ONLY")
CONTROLLED_SOURCES = (
    "Fixed pool",
    "Template generator",
    "Rule-miner export adapter",
    "Language-model JSON adapter",
)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]] | pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    frame.to_csv(path, index=False, encoding="utf-8")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def load_admission_robustness_settings(path: str | Path) -> dict[str, Any]:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    settings = dict(payload["admission_robustness"])
    configured_compiler = tuple(
        str(value) for value in settings["compiler"].get("difficulties", DIFFICULTIES)
    )
    if configured_compiler != DIFFICULTIES:
        raise ValueError(f"Compiler difficulty order must be frozen as {DIFFICULTIES}")
    configured_ablation = tuple(
        str(value) for value in settings["ablation"]["difficulties"]
    )
    if configured_ablation != ABLATION_DIFFICULTIES:
        raise ValueError(
            f"Ablation difficulty order must be frozen as {ABLATION_DIFFICULTIES}"
        )
    if int(settings["ablation"]["worlds_per_difficulty"]) <= 0:
        raise ValueError("worlds_per_difficulty must be positive")
    if int(settings["ablation"]["refit_budget"]) <= 0:
        raise ValueError("refit_budget must be positive")
    if int(settings["compiler"]["timing_repeats"]) <= 0:
        raise ValueError("compiler.timing_repeats must be positive")
    return settings


def _shannon_entropy(values: Iterable[str]) -> float:
    counts = Counter(str(value) for value in values)
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    return float(
        -sum(
            (count / total) * math.log2(count / total)
            for count in counts.values()
            if count > 0
        )
    )


def _compile_admission_case(case: Mapping[str, Any]) -> dict[str, Any]:
    """Compile independently represented evidence into the five masks plus guard."""

    body_variables = set(str(value) for value in case["body_variables"])
    head_variables = set(str(value) for value in case["head_variables"])
    mask = {
        "TYPE": int(case["observed_arity"]) == int(case["expected_arity"]),
        "SAFETY": head_variables.issubset(body_variables)
        and bool(case["semantic_binding_valid"]),
        "CONCEPT": bool(case["concept_allowed"]),
        "LOGIC": bool(case["logic_consistent"]),
        "SUPPORT": int(case["support_count"]) >= int(case["support_threshold"])
        and bool(case["shift_scope_match"]),
    }
    allowed_roles = {
        "candidate_generation": {"D_gen"},
        "support": {"D_gen"},
        "policy_search": {"D_pol"},
        "validation": {"D_val"},
    }
    purpose = str(case["access_purpose"])
    access_role = str(case["access_role"])
    data_role_valid = (
        purpose in allowed_roles
        and access_role in allowed_roles[purpose]
        and str(case["support_evidence_role"]) == "D_gen"
    )
    detected = [family for family in FAILURE_FAMILIES[:-1] if not mask[family]]
    if not data_role_valid:
        detected.append("DATA_ROLE")
    accepted = not detected
    reason_details: list[str] = []
    if not mask["TYPE"]:
        reason_details.append(
            f"TYPE: expected arity {case['expected_arity']}, observed {case['observed_arity']}"
        )
    if not mask["SAFETY"]:
        reason_details.append("SAFETY: head binding is undefined or semantically unresolved")
    if not mask["CONCEPT"]:
        reason_details.append("CONCEPT: predicate placement violates the concept lattice")
    if not mask["LOGIC"]:
        reason_details.append("LOGIC: proposal conflicts with an integrity constraint")
    if not mask["SUPPORT"]:
        reason_details.append("SUPPORT: D_gen support or diagnosed shift-scope relevance failed")
    if not data_role_valid:
        reason_details.append(
            f"DATA_ROLE: {access_role} is forbidden for {purpose} or support evidence is not D_gen"
        )
    return {
        "mask_by_family": mask,
        "mask_vector": [bool(mask[family]) for family in FAILURE_FAMILIES[:-1]],
        "data_role_guard_valid": bool(data_role_valid),
        "detected_families": detected,
        "primary_rejection_family": detected[0] if detected else "ACCEPT",
        "accepted": accepted,
        "reason_details": reason_details,
    }


def _base_compiler_case(*, difficulty: str, case_index: int, support_threshold: int) -> dict[str, Any]:
    return {
        "difficulty": difficulty,
        "case_index": int(case_index),
        "expected_arity": 2,
        "observed_arity": 2,
        "body_variables": ["x", "y"],
        "head_variables": ["x"],
        "semantic_binding_valid": True,
        "concept_allowed": True,
        "logic_consistent": True,
        "support_count": support_threshold + 3,
        "support_threshold": support_threshold,
        "shift_scope_match": True,
        "access_purpose": "candidate_generation",
        "access_role": "D_gen",
        "support_evidence_role": "D_gen",
        "surface_schema_valid": True,
        "adversarial_subtype": "valid_control",
    }


def _clopper_pearson_interval(
    success_count: int, total_count: int, confidence_level: float
) -> tuple[float, float]:
    if total_count <= 0:
        raise ValueError("Clopper-Pearson interval requires a positive sample size")
    alpha = 1.0 - confidence_level
    lower = (
        0.0
        if success_count == 0
        else float(beta.ppf(alpha / 2.0, success_count, total_count - success_count + 1))
    )
    upper = (
        1.0
        if success_count == total_count
        else float(beta.ppf(1.0 - alpha / 2.0, success_count + 1, total_count - success_count))
    )
    return lower, upper


def _invalid_compiler_case(
    *, difficulty: str, case_index: int, support_threshold: int
) -> tuple[dict[str, Any], list[str]]:
    case = _base_compiler_case(
        difficulty=difficulty, case_index=case_index, support_threshold=support_threshold
    )
    if difficulty == "Easy":
        if case_index % 2 == 0:
            case["observed_arity"] = 3
            case["adversarial_subtype"] = "predicate_arity_mismatch"
            expected = ["TYPE"]
        else:
            case["head_variables"] = ["z"]
            case["adversarial_subtype"] = "undefined_head_variable"
            expected = ["SAFETY"]
    elif difficulty == "Medium":
        pattern = case_index % 4
        if pattern == 0:
            case["concept_allowed"] = False
            case["logic_consistent"] = False
            case["adversarial_subtype"] = "concept_and_logic_conflict"
            expected = ["CONCEPT", "LOGIC"]
        elif pattern == 1:
            case["support_count"] = support_threshold - 1
            case["adversarial_subtype"] = "low_support"
            expected = ["SUPPORT"]
        elif pattern == 2:
            case["observed_arity"] = 1
            case["head_variables"] = ["z"]
            case["adversarial_subtype"] = "arity_and_binding_conflict"
            expected = ["TYPE", "SAFETY"]
        else:
            case["logic_consistent"] = False
            case["support_count"] = support_threshold - 2
            case["adversarial_subtype"] = "logic_and_support_conflict"
            expected = ["LOGIC", "SUPPORT"]
    elif difficulty == "Hard":
        pattern = case_index % 6
        if pattern == 0:
            case["access_role"] = "D_val"
            case["adversarial_subtype"] = "hidden_data_role_leakage"
            expected = ["DATA_ROLE"]
        elif pattern == 1:
            case["shift_scope_match"] = False
            case["adversarial_subtype"] = "shift_scope_mismatch"
            expected = ["SUPPORT"]
        elif pattern == 2:
            case["semantic_binding_valid"] = False
            case["adversarial_subtype"] = "surface_valid_semantic_binding_failure"
            expected = ["SAFETY"]
        elif pattern == 3:
            case["concept_allowed"] = False
            case["shift_scope_match"] = False
            case["support_evidence_role"] = "D_val"
            case["adversarial_subtype"] = "concept_scope_and_role_leakage"
            expected = ["CONCEPT", "SUPPORT", "DATA_ROLE"]
        elif pattern == 4:
            case["observed_arity"] = 3
            case["semantic_binding_valid"] = False
            case["logic_consistent"] = False
            case["adversarial_subtype"] = "surface_valid_multi_semantic_failure"
            expected = ["TYPE", "SAFETY", "LOGIC"]
        else:
            case["support_count"] = support_threshold - 1
            case["access_purpose"] = "support"
            case["access_role"] = "D_val"
            case["support_evidence_role"] = "D_val"
            case["adversarial_subtype"] = "support_leakage_with_low_evidence"
            expected = ["SUPPORT", "DATA_ROLE"]
    elif difficulty == "Extreme":
        pattern = case_index % 8
        if pattern == 0:
            case.update(
                observed_arity=3,
                head_variables=["z"],
                semantic_binding_valid=False,
                concept_allowed=False,
                logic_consistent=False,
                support_count=support_threshold - 2,
                access_role="D_val",
                support_evidence_role="D_val",
                adversarial_subtype="coupled_all_family_conflict",
            )
            expected = list(FAILURE_FAMILIES)
        elif pattern == 1:
            case.update(
                observed_arity=1,
                head_variables=["z"],
                semantic_binding_valid=False,
                concept_allowed=False,
                logic_consistent=False,
                support_count=support_threshold - 1,
                adversarial_subtype="coupled_formal_and_semantic_conflict",
            )
            expected = ["TYPE", "SAFETY", "CONCEPT", "LOGIC", "SUPPORT"]
        elif pattern == 2:
            case.update(
                observed_arity=3,
                concept_allowed=False,
                shift_scope_match=False,
                access_role="D_val",
                adversarial_subtype="type_concept_scope_role_conflict",
            )
            expected = ["TYPE", "CONCEPT", "SUPPORT", "DATA_ROLE"]
        elif pattern == 3:
            case.update(
                head_variables=["z"],
                semantic_binding_valid=False,
                logic_consistent=False,
                support_count=support_threshold - 1,
                access_role="D_val",
                support_evidence_role="D_val",
                adversarial_subtype="safety_logic_support_role_conflict",
            )
            expected = ["SAFETY", "LOGIC", "SUPPORT", "DATA_ROLE"]
        elif pattern == 4:
            case.update(
                concept_allowed=False,
                logic_consistent=False,
                access_role="D_val",
                adversarial_subtype="concept_logic_role_conflict",
            )
            expected = ["CONCEPT", "LOGIC", "DATA_ROLE"]
        elif pattern == 5:
            case.update(
                observed_arity=3,
                head_variables=["z"],
                semantic_binding_valid=False,
                logic_consistent=False,
                adversarial_subtype="type_safety_logic_conflict",
            )
            expected = ["TYPE", "SAFETY", "LOGIC"]
        elif pattern == 6:
            case.update(
                support_count=support_threshold - 1,
                access_purpose="support",
                access_role="D_val",
                support_evidence_role="D_val",
                adversarial_subtype="support_role_conflict",
            )
            expected = ["SUPPORT", "DATA_ROLE"]
        else:
            case.update(
                concept_allowed=False,
                logic_consistent=False,
                shift_scope_match=False,
                adversarial_subtype="concept_logic_scope_conflict",
            )
            expected = ["CONCEPT", "LOGIC", "SUPPORT"]
    else:
        raise ValueError(f"Unknown compiler difficulty: {difficulty}")
    return case, expected


def run_compiler_difficulty(
    settings: Mapping[str, Any], *, run_id: str
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    invalid_count = int(settings["invalid_cases_per_difficulty"])
    valid_count = int(settings["valid_cases_per_difficulty"])
    support_threshold = int(settings["support_threshold"])
    confidence_level = float(settings["confidence_level"])
    timing_repeats = int(settings["timing_repeats"])
    rows: list[dict[str, Any]] = []
    for difficulty in DIFFICULTIES:
        for case_type, count in (("invalid", invalid_count), ("valid", valid_count)):
            for case_index in range(count):
                if case_type == "invalid":
                    case, expected = _invalid_compiler_case(
                        difficulty=difficulty,
                        case_index=case_index,
                        support_threshold=support_threshold,
                    )
                else:
                    case = _base_compiler_case(
                        difficulty=difficulty,
                        case_index=case_index,
                        support_threshold=support_threshold,
                    )
                    if difficulty == "Medium":
                        case["body_variables"] = ["x", "y", "z"]
                        case["head_variables"] = ["z"]
                        case["adversarial_subtype"] = "compositional_valid_control"
                    elif difficulty == "Hard":
                        case["body_variables"] = ["source", "bridge", "target"]
                        case["head_variables"] = ["target"]
                        case["adversarial_subtype"] = "surface_valid_role_safe_control"
                    elif difficulty == "Extreme":
                        case["body_variables"] = ["source", "bridge", "target", "context"]
                        case["head_variables"] = ["target"]
                        case["adversarial_subtype"] = "surface_valid_coupled_control"
                    expected = []
                # Warm the function path once, then use a per-case median to reduce
                # timer quantization and scheduler noise at this sub-millisecond scale.
                compiled = _compile_admission_case(case)
                latency_samples_ms: list[float] = []
                for _ in range(timing_repeats):
                    compile_started = time.perf_counter_ns()
                    repeated = _compile_admission_case(case)
                    latency_samples_ms.append(
                        (time.perf_counter_ns() - compile_started) / 1_000_000.0
                    )
                    if repeated != compiled:
                        raise RuntimeError("Compiler output changed across timing repeats")
                compile_latency_ms = float(np.median(latency_samples_ms))
                expected_set = set(expected)
                observed_set = set(compiled["detected_families"])
                rows.append(
                    {
                        "run_id": run_id,
                        "difficulty": difficulty,
                        "case_type": case_type,
                        "case_index": case_index,
                        "adversarial_subtype": case["adversarial_subtype"],
                        "surface_schema_valid": bool(case["surface_schema_valid"]),
                        "expected_violation_count": len(expected),
                        "expected_violation_families_json": _json(expected),
                        "observed_violation_count": len(observed_set),
                        "observed_reason_count": len(compiled["reason_details"]),
                        "compile_latency_ms": compile_latency_ms,
                        "compile_latency_mean_ms": float(np.mean(latency_samples_ms)),
                        "compile_timing_repeats": timing_repeats,
                        "observed_violation_families_json": _json(compiled["detected_families"]),
                        "expected_primary_rejection": expected[0] if expected else "ACCEPT",
                        "observed_primary_rejection": compiled["primary_rejection_family"],
                        "accepted": bool(compiled["accepted"]),
                        "correct_accept_reject": bool(compiled["accepted"] == (case_type == "valid")),
                        "primary_rejection_correct": bool(
                            compiled["primary_rejection_family"]
                            == (expected[0] if expected else "ACCEPT")
                        ),
                        "all_expected_violations_detected": expected_set.issubset(observed_set),
                        "unexpected_detection_count": len(observed_set - expected_set),
                        "mask_vector_json": _json(compiled["mask_vector"]),
                        "data_role_guard_valid": bool(compiled["data_role_guard_valid"]),
                        "reason_details_json": _json(compiled["reason_details"]),
                        "proposal_evidence_json": _json(case),
                        "used_splits_json": _json([case["access_role"]]),
                        "used_test_splits_json": "[]",
                        "used_test_for_selection": False,
                    }
                )
    frame = pd.DataFrame(rows)
    difficulty_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    discrimination_rows: list[dict[str, Any]] = []
    for difficulty, group in frame.groupby("difficulty", sort=False):
        invalid = group[group["case_type"].eq("invalid")]
        valid = group[group["case_type"].eq("valid")]
        expected_labels = int(invalid["expected_violation_count"].sum())
        detected_labels = 0
        for row in invalid.itertuples(index=False):
            expected = set(json.loads(row.expected_violation_families_json))
            observed = set(json.loads(row.observed_violation_families_json))
            detected_labels += len(expected & observed)
        false_acceptance_count = int(invalid["accepted"].sum())
        false_rejection_count = int((~valid["accepted"]).sum())
        far_lower, far_upper = _clopper_pearson_interval(
            false_acceptance_count, len(invalid), confidence_level
        )
        frr_lower, frr_upper = _clopper_pearson_interval(
            false_rejection_count, len(valid), confidence_level
        )
        coverage_lower, coverage_upper = _clopper_pearson_interval(
            detected_labels, expected_labels, confidence_level
        )
        invalid_reason_counts = invalid["observed_primary_rejection"].astype(str)
        reason_distribution = dict(sorted(Counter(invalid_reason_counts).items()))
        reason_sets = invalid["observed_violation_families_json"].map(
            lambda value: "|".join(json.loads(value))
        )
        reason_set_distribution = dict(sorted(Counter(reason_sets).items()))
        difficulty_rows.append(
            {
                "run_id": run_id,
                "difficulty": difficulty,
                "invalid_case_count": len(invalid),
                "valid_case_count": len(valid),
                "mean_expected_violation_count": float(invalid["expected_violation_count"].mean()),
                "maximum_expected_violation_count": int(invalid["expected_violation_count"].max()),
                "surface_valid_hidden_case_count": int(
                    invalid["adversarial_subtype"].astype(str).str.contains(
                        "hidden|surface_valid|scope|leakage", regex=True
                    ).sum()
                ),
                "false_acceptance_count": false_acceptance_count,
                "false_acceptance_rate": float(invalid["accepted"].mean()),
                "false_acceptance_ci_lower": far_lower,
                "false_acceptance_ci_upper": far_upper,
                "false_rejection_count": false_rejection_count,
                "false_rejection_rate": float((~valid["accepted"]).mean()),
                "false_rejection_ci_lower": frr_lower,
                "false_rejection_ci_upper": frr_upper,
                "rejection_coverage": detected_labels / max(1, expected_labels),
                "rejection_coverage_ci_lower": coverage_lower,
                "rejection_coverage_ci_upper": coverage_upper,
                "all_violation_case_coverage": float(invalid["all_expected_violations_detected"].mean()),
                "primary_reason_accuracy": float(invalid["primary_rejection_correct"].mean()),
                "mean_observed_violation_count": float(
                    invalid["observed_violation_count"].mean()
                ),
                "mean_reason_count": float(invalid["observed_reason_count"].mean()),
                "p95_reason_count": float(invalid["observed_reason_count"].quantile(0.95)),
                "primary_reason_entropy_bits": _shannon_entropy(invalid_reason_counts),
                "primary_reason_distribution_json": _json(reason_distribution),
                "reason_set_entropy_bits": _shannon_entropy(reason_sets),
                "reason_set_distribution_json": _json(reason_set_distribution),
                "unexpected_detection_rate": float(
                    invalid["unexpected_detection_count"].mean()
                ),
                "mean_compile_latency_ms": float(group["compile_latency_ms"].mean()),
                "p95_compile_latency_ms": float(group["compile_latency_ms"].quantile(0.95)),
            }
        )
        for actual in ("invalid", "valid"):
            actual_group = group[group["case_type"].eq(actual)]
            for prediction, accepted in (("accept", True), ("reject", False)):
                confusion_rows.append(
                    {
                        "run_id": run_id,
                        "difficulty": difficulty,
                        "actual_class": actual,
                        "predicted_decision": prediction,
                        "count": int(actual_group["accepted"].eq(accepted).sum()),
                    }
                )

        invalid_primary = invalid["expected_primary_rejection"].astype(str)
        observed_primary = invalid["observed_primary_rejection"].astype(str)
        for actual_family in FAILURE_FAMILIES:
            actual_mask = invalid_primary.eq(actual_family)
            denominator = max(1, int(actual_mask.sum()))
            for predicted_family in DISCRIMINATION_LABELS:
                count = int(
                    (actual_mask & observed_primary.eq(predicted_family)).sum()
                )
                discrimination_rows.append(
                    {
                        "run_id": run_id,
                        "difficulty": difficulty,
                        "actual_primary_family": actual_family,
                        "predicted_primary_family": predicted_family,
                        "count": count,
                        "row_rate": count / denominator,
                    }
                )

    invalid_all = frame[frame["case_type"].eq("invalid")]
    invalid_primary_all = invalid_all["expected_primary_rejection"].astype(str)
    observed_primary_all = invalid_all["observed_primary_rejection"].astype(str)
    for actual_family in FAILURE_FAMILIES:
        actual_mask = invalid_primary_all.eq(actual_family)
        denominator = max(1, int(actual_mask.sum()))
        for predicted_family in DISCRIMINATION_LABELS:
            count = int(
                (actual_mask & observed_primary_all.eq(predicted_family)).sum()
            )
            discrimination_rows.append(
                {
                    "run_id": run_id,
                    "difficulty": "ALL",
                    "actual_primary_family": actual_family,
                    "predicted_primary_family": predicted_family,
                    "count": count,
                    "row_rate": count / denominator,
                }
            )
    taxonomy_rows: list[dict[str, Any]] = []
    invalid = frame[frame["case_type"].eq("invalid")]
    for family in FAILURE_FAMILIES:
        expected_mask = invalid["expected_violation_families_json"].map(
            lambda value: family in json.loads(value)
        )
        expected = invalid[expected_mask]
        detected_count = int(
            expected["observed_violation_families_json"].map(
                lambda value: family in json.loads(value)
            ).sum()
        )
        detection_lower, detection_upper = _clopper_pearson_interval(
            detected_count, len(expected), confidence_level
        )
        taxonomy_rows.append(
            {
                "run_id": run_id,
                "failure_family": family,
                "occurrence_count": len(expected),
                "correctly_detected_count": detected_count,
                "missed_detection_count": len(expected) - detected_count,
                "category_detection_rate": detected_count / max(1, len(expected)),
                "category_detection_ci_lower": detection_lower,
                "category_detection_ci_upper": detection_upper,
                "false_acceptance_count": int(expected["accepted"].sum()),
                "difficulty_coverage_json": _json(sorted(expected["difficulty"].unique().tolist())),
            }
        )
    example_rows: list[dict[str, Any]] = []
    for family in FAILURE_FAMILIES:
        candidates = invalid[
            invalid["expected_violation_families_json"].map(
                lambda value: family in json.loads(value)
            )
        ]
        for difficulty in DIFFICULTIES:
            match = candidates[candidates["difficulty"].eq(difficulty)].head(1)
            if not match.empty:
                row = match.iloc[0]
                example_rows.append(
                    {
                        "run_id": run_id,
                        "failure_family": family,
                        "difficulty": difficulty,
                        "adversarial_subtype": row["adversarial_subtype"],
                        "observed_primary_rejection": row["observed_primary_rejection"],
                        "reason_details_json": row["reason_details_json"],
                        "proposal_evidence_json": row["proposal_evidence_json"],
                    }
                )
    return (
        rows,
        difficulty_rows,
        confusion_rows,
        discrimination_rows,
        taxonomy_rows,
        example_rows,
    )


_LITERAL_RE = re.compile(
    r"^\s*(?P<neg>!|NOT\s+)?(?P<predicate>[A-Za-z_][A-Za-z0-9_]*)\s*"
    r"\(\s*(?P<arguments>[A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)*)\s*\)\s*$",
    flags=re.IGNORECASE,
)


def _parse_literal(text: str) -> tuple[bool, str, tuple[str, ...]]:
    match = _LITERAL_RE.match(text)
    if match is None:
        raise ValueError(f"Invalid literal: {text!r}")
    arguments = tuple(value.strip().lower() for value in match.group("arguments").split(","))
    return bool(match.group("neg")), match.group("predicate").upper(), arguments


def canonicalize_surface_rule(text: str) -> str:
    """Canonicalize a small explicit rule grammar without losing path direction."""

    if "=>" in text:
        body_text, head_text = text.split("=>", 1)
    elif "<-" in text:
        head_text, body_text = text.split("<-", 1)
    elif ":-" in text:
        head_text, body_text = text.split(":-", 1)
    else:
        raise ValueError("Rule must contain =>, <-, or :-")
    head = _parse_literal(head_text)
    body_parts = [value for value in re.split(r"\s*(?:&|\^)\s*", body_text.strip()) if value]
    if not body_parts:
        raise ValueError("Rule body must not be empty")
    body = [_parse_literal(value) for value in body_parts]
    variables = sorted(
        {argument for literal in (head, *body) for argument in literal[2]}
    )
    if len(variables) > 6:
        raise ValueError("Surface audit supports at most six variables")

    def render(literal: tuple[bool, str, tuple[str, ...]], mapping: Mapping[str, str]) -> str:
        negative, predicate, arguments = literal
        prefix = "!" if negative else ""
        return f"{prefix}{predicate}({','.join(mapping[value] for value in arguments)})"

    candidates: list[str] = []
    canonical_names = tuple(f"v{index}" for index in range(len(variables)))
    for permutation in itertools.permutations(canonical_names):
        mapping = dict(zip(variables, permutation))
        head_value = render(head, mapping)
        body_values = sorted({render(literal, mapping) for literal in body})
        candidates.append(f"{head_value}<-{'&'.join(body_values)}")
    return min(candidates)


def _rule_formula_parts(
    rule: RuleTemplate,
) -> tuple[tuple[bool, str, tuple[str, ...]], list[tuple[bool, str, tuple[str, ...]]]]:
    head_negative = not bool(rule.head_positive)
    if rule.kind == "attribute":
        return (head_negative, "Y", ("x",)), [(False, f"A{rule.attribute_ids[0]}", ("x",))]
    if rule.kind == "attribute_pair":
        return (
            (head_negative, "Y", ("x",)),
            [(False, f"A{value}", ("x",)) for value in rule.attribute_ids],
        )
    if rule.kind == "relation":
        return (
            (head_negative, "Y", ("y",)),
            [(False, "Y", ("x",)), (False, f"R{rule.relation_ids[0]}", ("x", "y"))],
        )
    if rule.kind == "path":
        return (
            (head_negative, "Y", ("z",)),
            [
                (False, "Y", ("x",)),
                (False, f"R{rule.relation_ids[0]}", ("x", "y")),
                (False, f"R{rule.relation_ids[1]}", ("y", "z")),
            ],
        )
    raise ValueError(f"Unsupported surface-audit rule kind: {rule.kind}")


def _render_surface_rule(
    head: tuple[bool, str, tuple[str, ...]],
    body: Sequence[tuple[bool, str, tuple[str, ...]]],
    *,
    variable_map: Mapping[str, str] | None = None,
    reverse_body: bool = False,
    separator: str = " & ",
    arrow: str = " <- ",
    lower_predicates: bool = False,
    redundant_first_literal: bool = False,
) -> str:
    mapping = dict(variable_map or {})

    def literal(value: tuple[bool, str, tuple[str, ...]]) -> str:
        negative, predicate, arguments = value
        predicate = predicate.lower() if lower_predicates else predicate
        rendered_arguments = ", ".join(mapping.get(item, item) for item in arguments)
        return f"{'!' if negative else ''}{predicate}({rendered_arguments})"

    body_values = list(reversed(body)) if reverse_body else list(body)
    if redundant_first_literal:
        body_values.append(body_values[0])
    body_text = separator.join(literal(value) for value in body_values)
    head_text = literal(head)
    return f"{body_text}{arrow}{head_text}" if arrow.strip() == "=>" else f"{head_text}{arrow}{body_text}"


def _surface_variants(rule: RuleTemplate) -> list[tuple[str, str]]:
    head, body = _rule_formula_parts(rule)
    rename_one = {"x": "alice", "y": "bridge", "z": "target"}
    rename_two = {"x": "u", "y": "v", "z": "w"}
    return [
        ("baseline", _render_surface_rule(head, body)),
        ("variable_renaming", _render_surface_rule(head, body, variable_map=rename_one)),
        ("literal_reordering", _render_surface_rule(head, body, reverse_body=True)),
        ("formatting", _render_surface_rule(head, body, separator="^", arrow=":-", lower_predicates=True)),
        ("redundant_literal", _render_surface_rule(head, body, redundant_first_literal=True)),
        (
            "rename_and_reorder",
            _render_surface_rule(head, body, variable_map=rename_two, reverse_body=True),
        ),
        (
            "alternate_implication",
            _render_surface_rule(head, body, separator=" & ", arrow=" => ", lower_predicates=True),
        ),
        (
            "combined_surface_shift",
            _render_surface_rule(
                head,
                body,
                variable_map=rename_one,
                reverse_body=True,
                separator="^",
                arrow=" => ",
                lower_predicates=True,
                redundant_first_literal=True,
            ),
        ),
    ]


def _negative_surface_controls(rule: RuleTemplate) -> list[tuple[str, str]]:
    head, body = _rule_formula_parts(rule)
    flipped_head = (not head[0], head[1], head[2])
    changed_body = list(body)
    first = changed_body[0]
    changed_body[0] = (first[0], f"{first[1]}X", first[2])
    topology_body = list(body)
    relation_index = next(
        (index for index, literal in enumerate(topology_body) if len(literal[2]) == 2),
        None,
    )
    if relation_index is None:
        topology_body.append((False, "AUX999", (head[2][0],)))
    else:
        literal = topology_body[relation_index]
        topology_body[relation_index] = (literal[0], literal[1], tuple(reversed(literal[2])))
    return [
        ("head_polarity_change", _render_surface_rule(flipped_head, body)),
        ("predicate_identity_change", _render_surface_rule(head, changed_body)),
        ("binding_or_body_change", _render_surface_rule(head, topology_body)),
    ]


def run_surface_perturbation(
    worlds: Sequence[RigorousWorld],
    settings: Mapping[str, Any],
    *,
    run_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rules_per_world = int(settings["rules_per_world"])
    expected_variants = int(settings["variants_per_rule"])
    expected_controls = int(settings["negative_controls_per_rule"])
    rows: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    for world in worlds:
        eligible = [
            world.rules[rule_id]
            for rule_id in world.candidate_order
            if world.rules[rule_id].kind in {"attribute", "attribute_pair", "relation", "path"}
        ][:rules_per_world]
        for rule in eligible:
            group_id = f"{world.world_id}::{rule.rule_id}"
            variants = _surface_variants(rule)
            if len(variants) != expected_variants:
                raise RuntimeError("Surface variant count differs from frozen configuration")
            baseline_canonical = canonicalize_surface_rule(variants[0][1])
            edit = {
                "operator": "ADD",
                "canonical_rule_key": rule.canonical_key,
                "before_structure": ["BIAS"],
            }
            admission_decision = "ELIGIBLE_F2" if rule.admissible else "REJECT_F0"
            trace = {
                "canonical_edit": edit,
                "mask_vector": list(rule.mask_vector),
                "rejection_code": rule.rejection_code,
                "admission_decision": admission_decision,
            }
            for variant_index, (perturbation, text) in enumerate(variants):
                canonical = canonicalize_surface_rule(text)
                rows.append(
                    {
                        "run_id": run_id,
                        "world_id": world.world_id,
                        "difficulty": world.factors.difficulty,
                        "equivalence_group_id": group_id,
                        "rule_id": rule.rule_id,
                        "proposal_source": CONTROLLED_SOURCES[variant_index % len(CONTROLLED_SOURCES)],
                        "variant_index": variant_index,
                        "perturbation_type": perturbation,
                        "raw_rule": text,
                        "raw_representation_hash": stable_hash(text),
                        "canonical_surface_rule": canonical,
                        "canonical_surface_hash": stable_hash(canonical),
                        "expected_semantic_rule_key": rule.canonical_key,
                        "canonical_agrees_with_baseline": canonical == baseline_canonical,
                        "canonical_edit_hash": stable_hash(edit),
                        "mask_vector_json": _json(rule.mask_vector),
                        "rejection_code": rule.rejection_code or "ACCEPT",
                        "admission_decision": admission_decision,
                        "audit_trace_hash": stable_hash(trace),
                        "used_splits_json": "[]",
                        "used_test_splits_json": "[]",
                    }
                )
            negative = _negative_surface_controls(rule)
            if len(negative) != expected_controls:
                raise RuntimeError("Negative-control count differs from frozen configuration")
            positive_hash = stable_hash(baseline_canonical)
            for control_index, (control_type, text) in enumerate(negative):
                canonical = canonicalize_surface_rule(text)
                controls.append(
                    {
                        "run_id": run_id,
                        "world_id": world.world_id,
                        "difficulty": world.factors.difficulty,
                        "equivalence_group_id": group_id,
                        "rule_id": rule.rule_id,
                        "control_index": control_index,
                        "negative_control_type": control_type,
                        "raw_rule": text,
                        "canonical_surface_rule": canonical,
                        "canonical_surface_hash": stable_hash(canonical),
                        "positive_canonical_surface_hash": positive_hash,
                        "unintended_collision": stable_hash(canonical) == positive_hash,
                        "used_splits_json": "[]",
                        "used_test_splits_json": "[]",
                    }
                )
    frame = pd.DataFrame(rows)
    control_frame = pd.DataFrame(controls)
    summary_rows: list[dict[str, Any]] = []
    for difficulty, group in frame.groupby("difficulty", sort=False):
        group_stats = group.groupby("equivalence_group_id").agg(
            raw_count=("raw_rule", "size"),
            raw_unique=("raw_representation_hash", "nunique"),
            canonical_unique=("canonical_surface_hash", "nunique"),
            edit_unique=("canonical_edit_hash", "nunique"),
            mask_unique=("mask_vector_json", "nunique"),
            decision_unique=("admission_decision", "nunique"),
            audit_unique=("audit_trace_hash", "nunique"),
        )
        difficulty_controls = control_frame[control_frame["difficulty"].eq(difficulty)]
        summary_rows.append(
            {
                "run_id": run_id,
                "difficulty": difficulty,
                "equivalence_group_count": len(group_stats),
                "surface_variant_count": len(group),
                "raw_representation_diversity": float(
                    group_stats["raw_unique"].sum() / group_stats["raw_count"].sum()
                ),
                "equivalent_canonical_collapse_rate": float(group_stats["canonical_unique"].eq(1).mean()),
                "canonical_edit_agreement_rate": float(group_stats["edit_unique"].eq(1).mean()),
                "mask_agreement_rate": float(group_stats["mask_unique"].eq(1).mean()),
                "decision_agreement_rate": float(group_stats["decision_unique"].eq(1).mean()),
                "audit_trace_agreement_rate": float(group_stats["audit_unique"].eq(1).mean()),
                "negative_control_count": len(difficulty_controls),
                "unintended_collision_count": int(difficulty_controls["unintended_collision"].sum()),
                "unintended_collision_rate": float(difficulty_controls["unintended_collision"].mean()),
            }
        )
    return rows, controls, summary_rows


def _clone_network_with_aliases(
    network: GroundedNetwork, alias_to_original: Mapping[str, str]
) -> GroundedNetwork:
    clauses = dict(network.clauses_by_rule)
    for alias_id, original_id in alias_to_original.items():
        clauses[alias_id] = clauses[original_id]
    return GroundedNetwork(
        network_id=network.network_id,
        labels=np.asarray(network.labels, dtype=np.int8).copy(),
        clauses_by_rule=clauses,
    )


def _alias_selection(world: RigorousWorld, count: int) -> list[str]:
    valid = [rule_id for rule_id in world.candidate_order if world.rules[rule_id].admissible]
    invalid = [rule_id for rule_id in world.candidate_order if not world.rules[rule_id].admissible]
    selected: list[str] = []
    for index in range(max(len(valid), len(invalid))):
        if index < len(valid):
            selected.append(valid[index])
        if index < len(invalid):
            selected.append(invalid[index])
        if len(selected) >= count:
            break
    return selected[:count]


def _clone_world_for_ablation(
    world: RigorousWorld,
    *,
    variant: str,
    semantic_alias_count: int,
    refit_budget: int,
) -> tuple[RigorousWorld, dict[str, str], dict[str, bool], int]:
    if variant not in ABLATION_VARIANTS:
        raise ValueError(f"Unknown admission ablation variant: {variant}")
    alias_sources = _alias_selection(world, semantic_alias_count)
    alias_to_original = {
        f"ALIAS_{index:02d}_{rule_id}": rule_id
        for index, rule_id in enumerate(alias_sources)
    }
    original_validity = {
        rule_id: bool(rule.admissible) for rule_id, rule in world.rules.items()
    }
    force_masks = variant in {"NO_COMPILER_MASK", "SEARCH_ONLY"}
    rules: dict[str, RuleTemplate] = {}
    for rule_id, rule in world.rules.items():
        rules[rule_id] = (
            replace(rule, **{field_name: True for field_name in MASK_FIELDS})
            if force_masks and rule_id != "BIAS"
            else rule
        )
    for alias_id, original_id in alias_to_original.items():
        source = rules[original_id]
        rules[alias_id] = replace(
            source,
            rule_id=alias_id,
            proposal_source="controlled_semantic_alias",
        )
        original_validity[alias_id] = original_validity[original_id]

    include_aliases = variant == "SEARCH_ONLY"
    candidate_order: list[str] = []
    reverse_alias = {original: alias for alias, original in alias_to_original.items()}
    for rule_id in world.candidate_order:
        candidate_order.append(rule_id)
        if include_aliases and rule_id in reverse_alias:
            candidate_order.append(reverse_alias[rule_id])
    addable_rule_ids = tuple(
        list(world.addable_rule_ids)
        + ([alias for alias in alias_to_original] if include_aliases else [])
    )
    splits = {
        role: tuple(_clone_network_with_aliases(network, alias_to_original) for network in networks)
        for role, networks in world.data.splits.items()
    }
    robust_views = {
        role: {
            environment: tuple(
                _clone_network_with_aliases(network, alias_to_original)
                for network in networks
            )
            for environment, networks in environments.items()
        }
        for role, environments in world.data.robust_views.items()
    }
    factors = replace(
        world.factors,
        candidate_count=len(candidate_order),
        refit_budget=int(refit_budget),
    )
    clone = RigorousWorld(
        world_id=f"{world.world_id}::{variant.lower()}",
        world_seed=world.world_seed,
        factors=factors,
        rules=rules,
        candidate_order=tuple(candidate_order),
        addable_rule_ids=addable_rule_ids,
        edit_relations={name: dict(values) for name, values in world.edit_relations.items()},
        data=DataAccessGuard(splits=splits, robust_views=robust_views),
        _ground_truth_rule_ids=tuple(world._ground_truth_rule_ids),
        _true_weights_by_role={
            role: dict(weights) for role, weights in world._true_weights_by_role.items()
        },
        generation_fingerprint=stable_hash(
            {
                "base": world.generation_fingerprint,
                "variant": variant,
                "aliases": alias_to_original,
                "refit_budget": refit_budget,
            }
        ),
    )
    raw_candidate_count = len(world.candidate_order) + len(alias_to_original)
    return clone, alias_to_original, original_validity, raw_candidate_count


def _finite_mapping(values: Mapping[str, Any]) -> bool:
    numeric = [
        float(value)
        for value in values.values()
        if isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
    ]
    return bool(np.isfinite(np.asarray(numeric, dtype=float)).all())


def _added_rule_ids_from_action(action_id: str) -> list[str]:
    if action_id.startswith("ADD::"):
        return [action_id.split("::", 1)[1]]
    if action_id.startswith(("GENERALIZE::", "SPECIALIZE::", "PRUNE::")):
        return [action_id.rsplit("::", 1)[1]]
    if action_id.startswith("MERGE::"):
        return [action_id.split("::", 1)[1]]
    return []


def run_admission_ablation(
    worlds: Sequence[RigorousWorld],
    settings: Mapping[str, Any],
    *,
    mln_config: MLNFitConfig,
    objective_config: ObjectiveConfig,
    baseline_config: BaselineConfig,
    run_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    alias_count = int(settings["semantic_alias_count"])
    refit_budget = int(settings["refit_budget"])
    result_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    access_rows: list[dict[str, Any]] = []
    for world_index, base_world in enumerate(worlds):
        for variant_index, variant in enumerate(ABLATION_VARIANTS):
            world, alias_to_original, original_validity, raw_candidate_count = _clone_world_for_ablation(
                base_world,
                variant=variant,
                semantic_alias_count=alias_count,
                refit_budget=refit_budget,
            )
            algorithm_seed = int(base_world.world_seed + 7919)
            variant_run_id = f"{run_id}::ablation::{base_world.world_id}::{variant}"
            initial_actions = enumerate_legal_actions(world, world.initial_structure)
            invalid_exposed = [
                rule_id
                for rule_id in world.candidate_order
                if world.rules[rule_id].admissible and not original_validity[rule_id]
            ]
            duplicate_exposed = [
                rule_id
                for rule_id in world.candidate_order
                if rule_id in alias_to_original and world.rules[rule_id].admissible
            ]
            started = time.perf_counter()
            result = run_baseline_search(
                world,
                "Greedy",
                seed=algorithm_seed,
                baseline_config=baseline_config,
                mln_config=mln_config,
                objective_config=objective_config,
                run_id=variant_run_id,
                final_report=True,
            )
            measured_seconds = float(time.perf_counter() - started)
            active = [rule_id for rule_id in result.final_structure if rule_id != "BIAS"]
            semantic_active = [alias_to_original.get(rule_id, rule_id) for rule_id in active]
            invalid_selected = [
                rule_id for rule_id in active if not original_validity[rule_id]
            ]
            semantic_keys = [world.rules[rule_id].canonical_key for rule_id in active]
            semantic_duplicate_count = len(semantic_keys) - len(set(semantic_keys))
            truth = set(world.ground_truth(purpose="final_report", run_id=variant_run_id))
            selected_truth = set(semantic_active)
            true_positive = len(selected_truth & truth)
            precision = true_positive / max(1, len(selected_truth))
            recall = true_positive / max(1, len(truth))
            f1 = 2.0 * precision * recall / max(1e-15, precision + recall)
            final_metrics = result.final_evaluation.metrics
            test_selection_events = [
                event
                for event in result.access_records
                if bool(event.get("test_access")) and event.get("purpose") != "final_report"
            ]
            policy_refits = sum(
                int(record["evaluation_role"] == "policy") for record in result.fit_records
            )
            validation_refits = sum(
                int(record["evaluation_role"] == "validation") for record in result.fit_records
            )
            contractual_audit_complete = variant != "SEARCH_ONLY"
            step_annotations: list[tuple[dict[str, Any], list[str], int, int]] = []
            for step in result.step_records:
                added = _added_rule_ids_from_action(str(step["action_id"]))
                invalid_added = sum(
                    int(not original_validity.get(rule_id, True)) for rule_id in added
                )
                aliases_added = sum(int(rule_id in alias_to_original) for rule_id in added)
                step_annotations.append((step, added, invalid_added, aliases_added))
            invalid_evaluated = sum(value[2] for value in step_annotations)
            invalid_policy_accepted = sum(
                value[2] for value in step_annotations if bool(value[0]["accepted"])
            )
            aliases_evaluated = sum(value[3] for value in step_annotations)
            aliases_policy_accepted = sum(
                value[3] for value in step_annotations if bool(value[0]["accepted"])
            )
            row = {
                "run_id": variant_run_id,
                "base_run_id": run_id,
                "base_world_id": base_world.world_id,
                "variant_world_id": world.world_id,
                "difficulty": base_world.factors.difficulty,
                "world_index": world_index,
                "world_seed": base_world.world_seed,
                "algorithm_seed": algorithm_seed,
                "search_method": "Greedy",
                "variant": variant,
                "same_search_procedure": True,
                "refit_budget": refit_budget,
                "raw_candidate_count": raw_candidate_count,
                "compiler_admitted_candidate_count": sum(
                    int(world.rules[rule_id].admissible)
                    for rule_id in world.candidate_order
                ),
                "invalid_candidate_count_in_raw_pool": sum(
                    int(not base_world.rules[rule_id].admissible)
                    for rule_id in base_world.candidate_order
                )
                + sum(int(not original_validity[alias]) for alias in alias_to_original),
                "invalid_candidate_exposed_count": len(invalid_exposed),
                "invalid_candidate_exposure_rate": len(invalid_exposed)
                / max(1, len(world.candidate_order)),
                "semantic_alias_count_in_raw_pool": len(alias_to_original),
                "semantic_alias_exposed_count": len(duplicate_exposed),
                "initial_search_action_count": len(initial_actions),
                "search_step_count": len(result.step_records),
                "invalid_evaluated_action_count": invalid_evaluated,
                "invalid_evaluated_action_rate": invalid_evaluated
                / max(1, len(result.step_records)),
                "invalid_policy_accepted_action_count": invalid_policy_accepted,
                "invalid_policy_accepted_action_rate": invalid_policy_accepted
                / max(1, sum(int(step["accepted"]) for step in result.step_records)),
                "semantic_alias_evaluated_action_count": aliases_evaluated,
                "semantic_alias_policy_accepted_action_count": aliases_policy_accepted,
                "policy_refit_count": policy_refits,
                "validation_refit_count": validation_refits,
                "total_refit_count": len(result.fit_records),
                "wall_clock_seconds": measured_seconds,
                "final_rule_ids_json": _json(active),
                "final_semantic_rule_ids_json": _json(semantic_active),
                "final_rule_count": len(active),
                "invalid_selected_rule_count": len(invalid_selected),
                "invalid_selected_rule_rate": len(invalid_selected) / max(1, len(active)),
                "final_semantic_duplicate_count": semantic_duplicate_count,
                "ground_truth_precision": precision,
                "ground_truth_recall": recall,
                "ground_truth_f1": f1,
                "ood_auprc": float(final_metrics["auprc"]),
                "ood_auroc": float(final_metrics["auroc"]),
                "ood_log_loss": float(final_metrics["log_loss"]),
                "ood_macro_f1": float(final_metrics["macro_f1"]),
                "ood_brier_score": float(final_metrics["brier_score"]),
                "id_auprc": float(final_metrics["id_auprc"]),
                "id_log_loss": float(final_metrics["id_log_loss"]),
                "validation_utility": float(result.best_validation_evaluation.utility),
                "audit_contract_available": contractual_audit_complete,
                "audit_trace_completeness": 1.0 if contractual_audit_complete else 0.0,
                "technical_reproducibility_trace_retained": True,
                "all_models_converged": bool(
                    all(record["converged"] for record in result.fit_records)
                ),
                "used_test_for_selection": bool(test_selection_events),
                "test_access_event_count": sum(
                    int(bool(event.get("test_access"))) for event in result.access_records
                ),
                "final_report_only_test_access": not test_selection_events,
            }
            row["all_numeric_finite"] = _finite_mapping(row)
            result_rows.append(row)
            for step, added, invalid_added, aliases_added in step_annotations:
                trace_rows.append(
                    {
                        **step,
                        "base_world_id": base_world.world_id,
                        "difficulty": base_world.factors.difficulty,
                        "variant": variant,
                        "added_rule_ids_json": _json(added),
                        "added_invalid_rule_count": invalid_added,
                        "added_semantic_alias_count": aliases_added,
                        "admission_audit_contract_available": contractual_audit_complete,
                        "used_test_for_selection": False,
                    }
                )
            for event_index, event in enumerate(result.access_records):
                access_rows.append(
                    {
                        "base_run_id": run_id,
                        "run_id": variant_run_id,
                        "base_world_id": base_world.world_id,
                        "difficulty": base_world.factors.difficulty,
                        "variant": variant,
                        "event_index": event_index,
                        **event,
                        "used_test_for_selection": bool(
                            event.get("test_access") and event.get("purpose") != "final_report"
                        ),
                    }
                )

    result_frame = pd.DataFrame(result_rows)
    summary_rows: list[dict[str, Any]] = []
    metrics = (
        "invalid_candidate_exposure_rate",
        "invalid_evaluated_action_rate",
        "invalid_policy_accepted_action_rate",
        "invalid_selected_rule_rate",
        "semantic_alias_evaluated_action_count",
        "semantic_alias_policy_accepted_action_count",
        "initial_search_action_count",
        "total_refit_count",
        "wall_clock_seconds",
        "ood_auprc",
        "ood_log_loss",
        "ground_truth_f1",
        "final_semantic_duplicate_count",
        "audit_trace_completeness",
    )
    for variant, group in result_frame.groupby("variant", sort=False):
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            summary_rows.append(
                {
                    "run_id": run_id,
                    "variant": variant,
                    "metric": metric,
                    "world_count": len(values),
                    "mean": float(values.mean()),
                    "standard_deviation": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "minimum": float(values.min()),
                    "maximum": float(values.max()),
                }
            )
    paired_rows = _paired_ablation_effects(result_frame, settings, run_id=run_id)
    return result_rows, trace_rows, access_rows, [*summary_rows, *paired_rows]


def _paired_ablation_effects(
    frame: pd.DataFrame, settings: Mapping[str, Any], *, run_id: str
) -> list[dict[str, Any]]:
    repeats = int(settings["bootstrap_repeats"])
    bootstrap_seed = int(settings["bootstrap_seed"])
    confidence = float(settings["confidence_level"])
    tail = (1.0 - confidence) / 2.0
    metric_directions = {
        "invalid_candidate_exposure_rate": -1.0,
        "invalid_evaluated_action_rate": -1.0,
        "invalid_policy_accepted_action_rate": -1.0,
        "invalid_selected_rule_rate": -1.0,
        "semantic_alias_evaluated_action_count": -1.0,
        "semantic_alias_policy_accepted_action_count": -1.0,
        "initial_search_action_count": -1.0,
        "total_refit_count": -1.0,
        "wall_clock_seconds": -1.0,
        "ood_auprc": 1.0,
        "ood_log_loss": -1.0,
        "ground_truth_f1": 1.0,
        "final_semantic_duplicate_count": -1.0,
        "audit_trace_completeness": 1.0,
    }
    rows: list[dict[str, Any]] = []
    index_columns = ["base_world_id", "difficulty"]
    for comparator_index, comparator in enumerate(ABLATION_VARIANTS[1:]):
        for metric_index, (metric, direction) in enumerate(metric_directions.items()):
            pivot = frame.pivot(index=index_columns, columns="variant", values=metric)
            differences = direction * (
                pivot["FULL_ADMISSION"].to_numpy(dtype=float)
                - pivot[comparator].to_numpy(dtype=float)
            )
            rng = np.random.default_rng(bootstrap_seed + comparator_index * 1009 + metric_index)
            samples = differences[
                rng.integers(0, len(differences), size=(repeats, len(differences)))
            ].mean(axis=1)
            rows.append(
                {
                    "run_id": run_id,
                    "variant": f"FULL_ADMISSION_vs_{comparator}",
                    "metric": metric,
                    "world_count": len(differences),
                    "mean": float(differences.mean()),
                    "standard_deviation": float(differences.std(ddof=1)) if len(differences) > 1 else 0.0,
                    "minimum": float(differences.min()),
                    "maximum": float(differences.max()),
                    "paired_effect_direction": "positive_favors_full_admission",
                    "paired_bootstrap_lower": float(np.quantile(samples, tail)),
                    "paired_bootstrap_upper": float(np.quantile(samples, 1.0 - tail)),
                    "paired_positive_count": int(np.sum(differences > 0.0)),
                    "paired_tie_count": int(np.sum(np.isclose(differences, 0.0, atol=1e-12))),
                    "paired_negative_count": int(np.sum(differences < 0.0)),
                }
            )
    return rows


def build_proposal_funnels(
    root: Path,
    source_inputs: Mapping[str, str],
    *,
    run_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    interface_records = pd.read_csv(root / source_inputs["interface_records"])
    interface_mask = pd.read_csv(root / source_inputs["interface_mask_stress"])
    malformed = pd.read_csv(root / source_inputs["interface_malformed_schema"])
    controlled_rows: list[dict[str, Any]] = []
    for source in CONTROLLED_SOURCES:
        records = interface_records[interface_records["source"].eq(source)]
        mask = interface_mask[interface_mask["source"].eq(source)]
        bad_schema = malformed[malformed["source"].eq(source)]
        raw_count = len(records) + len(mask) + len(bad_schema)
        schema_valid = int(records["schema_valid"].sum()) + int(mask["schema_valid"].sum())
        canonical_valid = int(records["canonicalization_success"].sum()) + int(
            mask["canonicalization_success"].sum()
        )
        compiler_admitted = int(records["highest_fidelity"].eq("F2").sum())
        committed = int(records["final_decision"].eq("COMMIT").sum())
        controlled_rows.append(
            {
                "run_id": run_id,
                "evidence_origin": "CONTROLLED_PREDECLARED_STRESS_COMPOSITION",
                "source": source,
                "dataset_scope": "synthetic_interface_audit",
                "funnel_unit": "candidate_record",
                "raw_candidate_count": raw_count,
                "schema_valid_count": schema_valid,
                "canonical_valid_count": canonical_valid,
                "compiler_admitted_count": compiler_admitted,
                "committed_edit_count": committed,
                "raw_to_schema_rate": schema_valid / max(1, raw_count),
                "schema_to_canonical_rate": canonical_valid / max(1, schema_valid),
                "canonical_to_admitted_rate": compiler_admitted / max(1, canonical_valid),
                "admitted_to_committed_rate": committed / max(1, compiler_admitted),
                "natural_generator_quality_estimate": False,
                "used_test_for_selection": False,
            }
        )

    source_pool = pd.read_csv(root / source_inputs["source_pool_results"])
    observed_rows: list[dict[str, Any]] = []
    for source, group in source_pool.groupby("proposal_source", sort=False):
        raw_count = int(group["candidate_count"].sum())
        schema_count = int(
            np.rint((group["candidate_count"] * group["schema_valid_rate"]).sum())
        )
        canonical_count = int(
            np.rint(
                (
                    group["candidate_count"]
                    * group["canonicalization_consistency_rate"]
                ).sum()
            )
        )
        admitted_count = int(group["admissible_candidate_count"].sum())
        committed_count = int(group["accepted_edit_count"].sum())
        observed_rows.append(
            {
                "run_id": run_id,
                "evidence_origin": "OBSERVED_EXISTING_SOURCE_POOL_RUNS",
                "source": source,
                "dataset_scope": "|".join(sorted(group["dataset"].unique())),
                "task_count": int(group[["dataset", "task_id"]].drop_duplicates().shape[0]),
                "algorithm_run_count": len(group),
                "funnel_unit": "run_candidate_exposure",
                "raw_candidate_count": raw_count,
                "schema_valid_count": schema_count,
                "canonical_valid_count": canonical_count,
                "compiler_admitted_count": admitted_count,
                "committed_edit_count": committed_count,
                "raw_to_schema_rate": schema_count / max(1, raw_count),
                "schema_to_canonical_rate": canonical_count / max(1, schema_count),
                "canonical_to_admitted_rate": admitted_count / max(1, canonical_count),
                "admitted_to_committed_rate": committed_count / max(1, admitted_count),
                "natural_generator_quality_estimate": True,
                "used_test_for_selection": bool(group["used_test_for_selection"].any()),
            }
        )

    anyburl_summary = pd.read_csv(root / source_inputs["anyburl_proposal_summary"])
    reviewer_results = pd.read_csv(root / source_inputs["reviewer_final_results"])
    anyburl_results = reviewer_results[
        reviewer_results["method"].astype(str).str.contains("AnyBURL", case=False, na=False)
    ]
    raw_unique = schema_unique = canonical_unique = admitted_unique = 0
    exposure_raw = exposure_schema = exposure_canonical = exposure_admitted = 0
    committed = 0
    total_runs = 0
    for row in anyburl_summary.itertuples(index=False):
        task_results = anyburl_results[
            anyburl_results["dataset"].eq(row.dataset)
            & anyburl_results["task_id"].eq(row.task_id)
        ]
        run_count = len(task_results)
        total_runs += run_count
        raw_unique += int(row.raw_rule_rows_across_bounded_runs)
        schema_unique += int(row.schema_mappable_rule_rows)
        canonical_unique += int(row.common_catalogue_match_rows)
        admitted_unique += int(row.admissible_rule_rows)
        exposure_raw += int(row.raw_rule_rows_across_bounded_runs) * run_count
        exposure_schema += int(row.schema_mappable_rule_rows) * run_count
        exposure_canonical += int(row.common_catalogue_match_rows) * run_count
        exposure_admitted += int(row.admissible_rule_rows) * run_count
        committed += int(task_results["rule_count"].sum())
    observed_rows.append(
        {
            "run_id": run_id,
            "evidence_origin": "OBSERVED_PINNED_ANYBURL_EXPORTS",
            "source": "AnyBURL-23-1x",
            "dataset_scope": "|".join(sorted(anyburl_summary["dataset"].unique())),
            "task_count": len(anyburl_summary),
            "algorithm_run_count": total_runs,
            "funnel_unit": "run_candidate_exposure",
            "raw_candidate_count": exposure_raw,
            "schema_valid_count": exposure_schema,
            "canonical_valid_count": exposure_canonical,
            "compiler_admitted_count": exposure_admitted,
            "committed_edit_count": committed,
            "unique_raw_candidate_count": raw_unique,
            "unique_schema_valid_count": schema_unique,
            "unique_canonical_valid_count": canonical_unique,
            "unique_compiler_admitted_count": admitted_unique,
            "raw_to_schema_rate": exposure_schema / max(1, exposure_raw),
            "schema_to_canonical_rate": exposure_canonical / max(1, exposure_schema),
            "canonical_to_admitted_rate": exposure_admitted / max(1, exposure_canonical),
            "admitted_to_committed_rate": committed / max(1, exposure_admitted),
            "natural_generator_quality_estimate": True,
            "used_test_for_selection": bool(anyburl_results["used_test_for_selection"].any()),
        }
    )

    failure_rows: list[dict[str, Any]] = []
    for source in CONTROLLED_SOURCES:
        source_malformed = malformed[malformed["source"].eq(source)]
        failure_rows.append(
            {
                "run_id": run_id,
                "evidence_origin": "CONTROLLED_PREDECLARED_STRESS_COMPOSITION",
                "source": source,
                "failure_stage": "SCHEMA",
                "failure_family": "SCHEMA",
                "count": len(source_malformed),
                "example_reason": str(source_malformed.iloc[0]["schema_failure_reasons_json"]),
                "natural_generator_quality_estimate": False,
            }
        )
        source_mask = interface_mask[interface_mask["source"].eq(source)]
        for family, group in source_mask.groupby("expected_rejection_code", sort=False):
            failure_rows.append(
                {
                    "run_id": run_id,
                    "evidence_origin": "CONTROLLED_PREDECLARED_STRESS_COMPOSITION",
                    "source": source,
                    "failure_stage": "F0_COMPILER",
                    "failure_family": family,
                    "count": len(group),
                    "example_reason": f"predeclared {family} mask violation",
                    "natural_generator_quality_estimate": False,
                }
            )
        source_records = interface_records[interface_records["source"].eq(source)]
        for decision, group in source_records.groupby("final_decision", sort=False):
            if decision == "COMMIT":
                continue
            failure_rows.append(
                {
                    "run_id": run_id,
                    "evidence_origin": "CONTROLLED_PREDECLARED_STRESS_COMPOSITION",
                    "source": source,
                    "failure_stage": "F0_COMPILER" if decision == "REJECT_F0" else "F2_VALIDATION",
                    "failure_family": (
                        "MIXED_F0_MASK" if decision == "REJECT_F0" else "POST_COMPILATION_UTILITY"
                    ),
                    "count": len(group),
                    "example_reason": str(group.iloc[0]["rejection_code"] or decision),
                    "natural_generator_quality_estimate": False,
                }
            )

    anyburl_mapping = pd.read_csv(
        root / source_inputs["anyburl_proposal_mapping"], low_memory=False
    )
    native_family = {
        "non_target_head": "SHIFT_SCOPE",
        "unsupported_head_terms": "SAFETY",
        "body_relation_outside_common_schema": "CONCEPT",
        "mapped_inverse": "MAPPED",
        "mapped_direct": "MAPPED",
    }
    for status, group in anyburl_mapping.groupby("mapping_status", dropna=False, sort=False):
        status_text = str(status)
        failure_rows.append(
            {
                "run_id": run_id,
                "evidence_origin": "OBSERVED_PINNED_ANYBURL_EXPORTS",
                "source": "AnyBURL-23-1x",
                "failure_stage": "SOURCE_ADAPTER",
                "failure_family": native_family.get(status_text, "OTHER"),
                "native_failure_reason": status_text,
                "count": len(group),
                "example_reason": str(group.iloc[0]["raw_rule"]),
                "natural_generator_quality_estimate": True,
            }
        )
    return observed_rows, controlled_rows, failure_rows


def _manifest(
    root: Path,
    *,
    run_id: str,
    config_hash: str,
    code_hash: str,
) -> None:
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "manifest.csv":
            rows.append(
                {
                    "relative_path": path.relative_to(root).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                    "run_id": run_id,
                    "config_hash": config_hash,
                    "code_hash": code_hash,
                    "status": "complete",
                }
            )
    _write_csv(root / "manifest.csv", rows)


def _code_hash(root: Path) -> str:
    paths = (
        root / "concfmln" / "admission_robustness.py",
        root / "concfmln" / "rigorous_world.py",
        root / "concfmln" / "rigorous_search.py",
        root / "concfmln" / "rigorous_baselines.py",
        root / "concfmln" / "interface_audit.py",
        root / "concfmln" / "mln_backend.py",
    )
    return stable_hash({path.relative_to(root).as_posix(): _sha256(path) for path in paths})


def _all_funnel_rows_monotone(rows: Sequence[Mapping[str, Any]]) -> bool:
    return all(
        int(row["raw_candidate_count"])
        >= int(row["schema_valid_count"])
        >= int(row["canonical_valid_count"])
        >= int(row["compiler_admitted_count"])
        >= int(row["committed_edit_count"])
        for row in rows
    )


def run_admission_robustness(
    *,
    project_root: str | Path,
    config_path: str | Path,
    ledger_root: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    ledger = Path(ledger_root).resolve()
    config_file = Path(config_path).resolve()
    settings = load_admission_robustness_settings(config_file)
    config_hash = stable_hash(settings)
    code_hash = _code_hash(root)
    run_id = f"concf_mln_admission_robustness_{config_hash[:12]}"
    target = ledger / "admission_robustness"
    staging = (
        root
        / "tmp"
        / "admission_robustness_staging"
        / f"{config_hash[:16]}-{os.getpid()}"
    )
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    source_hashes = {
        name: {
            "relative_path": str(relative_path).replace("\\", "/"),
            "sha256": _sha256(root / relative_path),
            "bytes": (root / relative_path).stat().st_size,
        }
        for name, relative_path in settings["source_inputs"].items()
    }
    _write_json(
        staging / "config.json",
        {
            "settings": settings,
            "config_hash": config_hash,
            "code_hash": code_hash,
            "source_input_fingerprints": source_hashes,
        },
    )

    (
        compiler_rows,
        difficulty_rows,
        confusion_rows,
        discrimination_rows,
        taxonomy_rows,
        example_rows,
    ) = (
        run_compiler_difficulty(settings["compiler"], run_id=run_id)
    )
    _write_csv(staging / "compiler" / "difficulty_cases.csv", compiler_rows)
    _write_csv(staging / "compiler" / "difficulty_summary.csv", difficulty_rows)
    _write_csv(staging / "compiler" / "confusion_matrix.csv", confusion_rows)
    _write_csv(
        staging / "compiler" / "failure_discrimination_matrix.csv",
        discrimination_rows,
    )
    _write_csv(staging / "compiler" / "failure_taxonomy.csv", taxonomy_rows)
    _write_csv(staging / "compiler" / "rejected_examples.csv", example_rows)

    ablation = settings["ablation"]
    base_seed = int(settings["base_seed"])
    stride = int(ablation["world_seed_stride"])
    worlds: list[RigorousWorld] = []
    for difficulty_index, difficulty in enumerate(ABLATION_DIFFICULTIES):
        for local_index in range(int(ablation["worlds_per_difficulty"])):
            world_seed = base_seed + difficulty_index * 100_000 + local_index * stride
            worlds.append(
                generate_rigorous_world(
                    world_seed,
                    difficulty,
                    world_index=difficulty_index * int(ablation["worlds_per_difficulty"])
                    + local_index,
                )
            )

    surface_rows, control_rows, surface_summary = run_surface_perturbation(
        worlds,
        settings["canonicalization"],
        run_id=run_id,
    )
    _write_csv(staging / "canonicalization" / "surface_variants.csv", surface_rows)
    _write_csv(staging / "canonicalization" / "negative_controls.csv", control_rows)
    _write_csv(staging / "canonicalization" / "summary.csv", surface_summary)

    observed_funnel, controlled_funnel, failure_breakdown = build_proposal_funnels(
        root,
        settings["source_inputs"],
        run_id=run_id,
    )
    _write_csv(staging / "funnels" / "observed_source_funnel.csv", observed_funnel)
    _write_csv(staging / "funnels" / "controlled_stress_funnel.csv", controlled_funnel)
    _write_csv(staging / "funnels" / "failure_breakdown.csv", failure_breakdown)

    mln_config = MLNFitConfig(**settings["mln"])
    objective_config = ObjectiveConfig(**settings["objective"])
    baseline_config = BaselineConfig(**settings["baseline"])
    ablation_results, search_trace, access_log, ablation_summary = run_admission_ablation(
        worlds,
        ablation,
        mln_config=mln_config,
        objective_config=objective_config,
        baseline_config=baseline_config,
        run_id=run_id,
    )
    _write_csv(staging / "ablation" / "results.csv", ablation_results)
    _write_csv(staging / "ablation" / "search_trace.csv", search_trace)
    _write_csv(staging / "ablation" / "access_log.csv", access_log)
    _write_csv(staging / "ablation" / "summary_and_paired_effects.csv", ablation_summary)

    compiler_frame = pd.DataFrame(compiler_rows)
    difficulty_frame = pd.DataFrame(difficulty_rows)
    discrimination_frame = pd.DataFrame(discrimination_rows)
    surface_frame = pd.DataFrame(surface_rows)
    control_frame = pd.DataFrame(control_rows)
    ablation_frame = pd.DataFrame(ablation_results)
    full = ablation_frame[ablation_frame["variant"].eq("FULL_ADMISSION")]
    no_mask = ablation_frame[ablation_frame["variant"].eq("NO_COMPILER_MASK")]
    search_only = ablation_frame[ablation_frame["variant"].eq("SEARCH_ONLY")]
    core_artifacts = {
        "config.json",
        "compiler/difficulty_cases.csv",
        "compiler/difficulty_summary.csv",
        "compiler/confusion_matrix.csv",
        "compiler/failure_discrimination_matrix.csv",
        "compiler/failure_taxonomy.csv",
        "compiler/rejected_examples.csv",
        "canonicalization/surface_variants.csv",
        "canonicalization/negative_controls.csv",
        "canonicalization/summary.csv",
        "funnels/observed_source_funnel.csv",
        "funnels/controlled_stress_funnel.csv",
        "funnels/failure_breakdown.csv",
        "ablation/results.csv",
        "ablation/search_trace.csv",
        "ablation/access_log.csv",
        "ablation/summary_and_paired_effects.csv",
    }
    present_core_artifacts = {
        path.relative_to(staging).as_posix()
        for path in staging.rglob("*")
        if path.is_file()
    }
    checks = {
        "core_artifact_file_set_complete": core_artifacts.issubset(present_core_artifacts),
        "compiler_difficulties_complete": set(difficulty_frame["difficulty"])
        == set(DIFFICULTIES),
        "compiler_failure_families_complete": set(pd.DataFrame(taxonomy_rows)["failure_family"])
        == set(FAILURE_FAMILIES),
        "compiler_failure_discrimination_complete": bool(
            set(discrimination_frame["actual_primary_family"]) == set(FAILURE_FAMILIES)
            and set(discrimination_frame["predicted_primary_family"])
            == set(DISCRIMINATION_LABELS)
            and set(discrimination_frame["difficulty"]) == {"ALL", *DIFFICULTIES}
        ),
        "compiler_primary_rejection_discrimination_exact": bool(
            discrimination_frame.loc[
                discrimination_frame["difficulty"].eq("ALL")
                & discrimination_frame["actual_primary_family"].ne(
                    discrimination_frame["predicted_primary_family"]
                ),
                "count",
            ].sum()
            == 0
        ),
        "compiler_complexity_increases_with_difficulty": bool(
            np.all(
                np.diff(
                    difficulty_frame.set_index("difficulty")
                    .loc[list(DIFFICULTIES), "mean_expected_violation_count"]
                    .to_numpy(dtype=float)
                )
                > 0.0
            )
        ),
        "compiler_reason_metrics_finite": bool(
            np.isfinite(
                difficulty_frame[
                    [
                        "mean_observed_violation_count",
                        "mean_reason_count",
                        "p95_reason_count",
                        "primary_reason_entropy_bits",
                        "reason_set_entropy_bits",
                        "mean_compile_latency_ms",
                        "p95_compile_latency_ms",
                    ]
                ].to_numpy(dtype=float)
            ).all()
        ),
        "compiler_false_acceptance_reported": bool(
            np.isfinite(difficulty_frame["false_acceptance_rate"].to_numpy(dtype=float)).all()
        ),
        "compiler_false_rejection_reported": bool(
            np.isfinite(difficulty_frame["false_rejection_rate"].to_numpy(dtype=float)).all()
        ),
        "compiler_all_expected_violations_detected": bool(
            compiler_frame["all_expected_violations_detected"].all()
        ),
        "canonical_equivalent_variants_collapse": bool(
            surface_frame["canonical_agrees_with_baseline"].all()
        ),
        "canonical_negative_controls_do_not_collide": bool(
            not control_frame["unintended_collision"].any()
        ),
        "observed_and_controlled_funnels_separated": bool(
            all(row["natural_generator_quality_estimate"] for row in observed_funnel)
            and not any(row["natural_generator_quality_estimate"] for row in controlled_funnel)
        ),
        "all_funnels_monotone": _all_funnel_rows_monotone(
            [*observed_funnel, *controlled_funnel]
        ),
        "same_search_procedure_across_ablation": bool(
            ablation_frame["same_search_procedure"].all()
            and ablation_frame["search_method"].eq("Greedy").all()
        ),
        "full_admission_blocks_invalid_search_exposure": bool(
            full["invalid_candidate_exposed_count"].eq(0).all()
        ),
        "mask_ablation_exposes_invalid_candidates": bool(
            no_mask["invalid_candidate_exposed_count"].gt(0).all()
        ),
        "mask_ablation_evaluates_invalid_actions": bool(
            no_mask["invalid_evaluated_action_count"].sum() > 0
        ),
        "mask_ablation_can_accept_invalid_policy_actions": bool(
            no_mask["invalid_policy_accepted_action_count"].sum() > 0
        ),
        "search_only_exposes_semantic_aliases": bool(
            search_only["semantic_alias_exposed_count"].gt(0).all()
        ),
        "search_only_evaluates_semantic_aliases": bool(
            search_only["semantic_alias_evaluated_action_count"].sum() > 0
        ),
        "audit_contract_ablation_is_distinguishable": bool(
            full["audit_trace_completeness"].eq(1.0).all()
            and no_mask["audit_trace_completeness"].eq(1.0).all()
            and search_only["audit_trace_completeness"].eq(0.0).all()
        ),
        "all_models_converged": bool(ablation_frame["all_models_converged"].all()),
        "all_numeric_finite": bool(
            ablation_frame["all_numeric_finite"].all()
            and np.isfinite(
                compiler_frame[["compile_latency_ms", "observed_reason_count"]]
                .to_numpy(dtype=float)
            ).all()
        ),
        "no_test_role_used_for_selection": bool(
            not compiler_frame["used_test_for_selection"].any()
            and not ablation_frame["used_test_for_selection"].any()
            and not any(row["used_test_for_selection"] for row in observed_funnel)
        ),
        "test_access_is_final_report_only": bool(
            ablation_frame["final_report_only_test_access"].all()
        ),
    }
    mechanism_checks = (
        "compiler_difficulties_complete",
        "compiler_failure_families_complete",
        "compiler_failure_discrimination_complete",
        "compiler_primary_rejection_discrimination_exact",
        "compiler_complexity_increases_with_difficulty",
        "compiler_reason_metrics_finite",
        "compiler_all_expected_violations_detected",
        "canonical_equivalent_variants_collapse",
        "canonical_negative_controls_do_not_collide",
        "observed_and_controlled_funnels_separated",
        "all_funnels_monotone",
        "same_search_procedure_across_ablation",
        "full_admission_blocks_invalid_search_exposure",
        "mask_ablation_exposes_invalid_candidates",
        "mask_ablation_evaluates_invalid_actions",
        "mask_ablation_can_accept_invalid_policy_actions",
        "search_only_exposes_semantic_aliases",
        "search_only_evaluates_semantic_aliases",
        "audit_contract_ablation_is_distinguishable",
    )
    integrity_checks = (
        "core_artifact_file_set_complete",
        "all_models_converged",
        "all_numeric_finite",
        "no_test_role_used_for_selection",
        "test_access_is_final_report_only",
    )
    assessment = {
        "run_id": run_id,
        "checks": checks,
        "mechanism_evidence_supports_scoped_admission_claim": bool(
            all(checks[name] for name in mechanism_checks)
        ),
        "integrity_contract_pass": bool(all(checks[name] for name in integrity_checks)),
        "predictive_superiority_required_for_mechanism_claim": False,
        "claim_boundary": (
            "Evidence supports a bounded formal, source-neutral, and auditable admission "
            "interface under the tested compiler cases, surface perturbations, source ledgers, "
            "and synthetic-world ablation. It does not establish universal semantic validity, "
            "generator quality, or across-dataset predictive superiority."
        ),
        "limitations": [
            "Compiler cases test the declared metadata and data-role contract, not a universal semantic oracle.",
            "Extreme cases are predeclared coupled-violation stress compositions; their latency and reason entropy are diagnostic measurements, not population estimates.",
            "Controlled source funnels are stress compositions and are not generator prevalence estimates.",
            "Admission ablation uses finite synthetic relational worlds and a fixed Greedy search budget.",
            "Pinned AnyBURL coverage is limited by the common proposal schema adapter.",
        ],
    }
    _write_json(staging / "analysis" / "evidence_assessment.json", assessment)

    summary = {
        "run_id": run_id,
        "protocol_version": settings["protocol_version"],
        "evidence_tier": settings["evidence_tier"],
        "config_hash": config_hash,
        "code_hash": code_hash,
        "world_count": len(worlds),
        "world_count_by_difficulty": {
            difficulty: sum(int(world.factors.difficulty == difficulty) for world in worlds)
            for difficulty in ABLATION_DIFFICULTIES
        },
        "compiler_case_count": len(compiler_rows),
        "compiler_false_acceptance_rate_by_difficulty": {
            row["difficulty"]: row["false_acceptance_rate"] for row in difficulty_rows
        },
        "compiler_false_rejection_rate_by_difficulty": {
            row["difficulty"]: row["false_rejection_rate"] for row in difficulty_rows
        },
        "compiler_rejection_coverage_by_difficulty": {
            row["difficulty"]: row["rejection_coverage"] for row in difficulty_rows
        },
        "surface_variant_count": len(surface_rows),
        "surface_negative_control_count": len(control_rows),
        "observed_funnel_source_count": len(observed_funnel),
        "controlled_funnel_source_count": len(controlled_funnel),
        "ablation_result_count": len(ablation_results),
        "ablation_variant_count": int(ablation_frame["variant"].nunique()),
        "full_admission_mean_ood_auprc": float(full["ood_auprc"].mean()),
        "no_compiler_mask_mean_ood_auprc": float(no_mask["ood_auprc"].mean()),
        "search_only_mean_ood_auprc": float(search_only["ood_auprc"].mean()),
        "full_admission_mean_ground_truth_f1": float(full["ground_truth_f1"].mean()),
        "no_compiler_mask_mean_ground_truth_f1": float(no_mask["ground_truth_f1"].mean()),
        "search_only_mean_ground_truth_f1": float(search_only["ground_truth_f1"].mean()),
        "full_admission_invalid_actions_evaluated": int(
            full["invalid_evaluated_action_count"].sum()
        ),
        "no_compiler_mask_invalid_actions_evaluated": int(
            no_mask["invalid_evaluated_action_count"].sum()
        ),
        "search_only_invalid_actions_evaluated": int(
            search_only["invalid_evaluated_action_count"].sum()
        ),
        "full_admission_invalid_policy_actions_accepted": int(
            full["invalid_policy_accepted_action_count"].sum()
        ),
        "no_compiler_mask_invalid_policy_actions_accepted": int(
            no_mask["invalid_policy_accepted_action_count"].sum()
        ),
        "search_only_invalid_policy_actions_accepted": int(
            search_only["invalid_policy_accepted_action_count"].sum()
        ),
        "search_only_semantic_alias_actions_evaluated": int(
            search_only["semantic_alias_evaluated_action_count"].sum()
        ),
        "search_only_semantic_alias_policy_actions_accepted": int(
            search_only["semantic_alias_policy_accepted_action_count"].sum()
        ),
        "wall_clock_seconds": float(time.perf_counter() - started),
        "checks": checks,
        "mechanism_evidence_supports_scoped_admission_claim": assessment[
            "mechanism_evidence_supports_scoped_admission_claim"
        ],
        "integrity_contract_pass": assessment["integrity_contract_pass"],
    }
    summary["all_checks_pass"] = bool(
        summary["mechanism_evidence_supports_scoped_admission_claim"]
        and summary["integrity_contract_pass"]
    )
    _write_json(staging / "run_summary.json", summary)
    expected_artifacts = core_artifacts | {
        "analysis/evidence_assessment.json",
        "run_summary.json",
    }
    present_artifacts = {
        path.relative_to(staging).as_posix()
        for path in staging.rglob("*")
        if path.is_file()
    }
    missing_artifacts = sorted(expected_artifacts - present_artifacts)
    if missing_artifacts:
        raise RuntimeError(f"Admission robustness artifacts are incomplete: {missing_artifacts}")
    _manifest(staging, run_id=run_id, config_hash=config_hash, code_hash=code_hash)
    if not summary["integrity_contract_pass"]:
        raise RuntimeError(f"Admission robustness integrity checks failed: {checks}")

    backup = (
        root
        / "tmp"
        / "admission_robustness_previous"
        / f"{config_hash[:16]}-{os.getpid()}"
    )
    if backup.exists():
        shutil.rmtree(backup)
    if target.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        target.replace(backup)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging.replace(target)
    if backup.exists():
        shutil.rmtree(backup)
    return summary

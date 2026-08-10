"""Final reviewer-driven transfer, external-source, and mechanism evidence.

This runner is intentionally bounded.  It leaves the authoritative
``raw_data/evidence_upgrade`` ledger untouched and atomically writes one
current extension ledger to ``raw_data/reviewer_extension``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import shutil
import threading
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import psutil
import yaml

from .anyburl_adapter import (
    map_rules_to_bundle,
    read_anyburl_rules,
    run_anyburl,
    sha256_file,
    write_anyburl_training,
)
from .evidence_upgrade import (
    CORE_METHOD,
    ResourceMeasurement,
    TemporalBundle,
    TemporalSource,
    _access_rows,
    _actor_config,
    _download_source,
    _exhaustive_initial_f2_result,
    _finite_result,
    _fixed_structure_result,
    _json,
    _load_temporal_triples,
    _mln_config,
    _prediction_rows,
    _result_row,
    _sha256,
    _temporal_target_relations,
    _time_role_triples,
    _trace_rows,
    _with_refit_budget,
    build_temporal_world,
)
from .rigorous_actor_critic import evaluate_actor_critic_policy, train_actor_critic
from .rigorous_baselines import BaselineConfig, run_baseline_search
from .rigorous_necessity import ConditionalNecessityConfig, evaluate_conditional_removal
from .rigorous_search import ObjectiveConfig, StructureEvaluator, canonical_structure
from .rigorous_world import (
    DATA_ROLES,
    MASK_FIELDS,
    DataAccessGuard,
    RuleTemplate,
    generate_rigorous_world,
    stable_hash,
)


ANYBURL_METHOD = "AnyBURL-23-1x-Proposals+Core"
PRIMARY_METHODS = (CORE_METHOD, "Greedy", "Support-rule-miner", ANYBURL_METHOD)
MASK_CODES = dict(zip(("TYPE", "SAFETY", "CONCEPT", "LOGIC", "SUPPORT"), MASK_FIELDS))
STRESS_FAILURE_FAMILIES = tuple((*MASK_CODES, "DATA_ROLE"))


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(list(rows)).to_csv(temporary, index=False)
    temporary.replace(path)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _code_hash(root: Path) -> str:
    names = (
        "reviewer_extension.py",
        "anyburl_adapter.py",
        "evidence_upgrade.py",
        "rigorous_actor_critic.py",
        "rigorous_baselines.py",
        "rigorous_necessity.py",
        "rigorous_search.py",
        "rigorous_world.py",
        "real_tasks.py",
        "mln_backend.py",
    )
    return stable_hash(
        {
            name: _sha256(root / "concfmln" / name)
            for name in names
        }
    )


def load_reviewer_settings(config_path: str | Path) -> dict[str, Any]:
    payload = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("Reviewer extension configuration must be a mapping")
    settings = dict(payload.get("reviewer_extension", {}))
    required = {
        "protocol_version",
        "evidence_tier",
        "base_seed",
        "algorithm_seeds",
        "temporal",
        "actor_critic",
        "mln",
        "objective",
        "baselines",
        "anyburl",
        "efficiency",
        "compiler_stress",
        "conditional_removal",
        "statistics",
    }
    missing = sorted(required - set(settings))
    if missing:
        raise ValueError(f"reviewer_extension lacks: {missing}")
    temporal = dict(settings["temporal"])
    partition_total = sum(
        int(temporal[name])
        for name in ("training_task_count", "validation_task_count", "test_task_count")
    )
    if partition_total != int(temporal["target_relation_count"]):
        raise ValueError("Temporal task partitions must sum to target_relation_count")
    if len(temporal["sources"]) < 2:
        raise ValueError("Cross-family evidence requires at least two datasets")
    seeds = [int(value) for value in settings["algorithm_seeds"]]
    if len(seeds) < 3 or len(seeds) != len(set(seeds)):
        raise ValueError("At least three distinct nested algorithm seeds are required")
    if int(settings["efficiency"]["seed"]) not in seeds:
        raise ValueError("The efficiency seed must be one of the algorithm seeds")
    if int(settings["conditional_removal"]["seed"]) not in seeds:
        raise ValueError("The conditional-removal seed must be one of the algorithm seeds")
    if int(settings["anyburl"]["runs_per_dataset"]) < 1:
        raise ValueError("AnyBURL runs_per_dataset must be positive")
    return settings


def _measure_extended(
    call: Callable[[], Any],
) -> tuple[Any, ResourceMeasurement, int]:
    process = psutil.Process()
    stop = threading.Event()
    peak_rss = [int(process.memory_info().rss)]

    def sample() -> None:
        while not stop.wait(0.02):
            try:
                peak_rss[0] = max(peak_rss[0], int(process.memory_info().rss))
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                return

    sampler = threading.Thread(target=sample, name="rss-sampler", daemon=True)
    sampler.start()
    tracemalloc.start()
    started = time.perf_counter()
    try:
        result = call()
        _, peak_python = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        stop.set()
        sampler.join(timeout=2.0)
    measurement = ResourceMeasurement(
        wall_clock_seconds=float(time.perf_counter() - started),
        peak_python_bytes=int(peak_python),
        peak_cuda_bytes=0,
    )
    return result, measurement, int(peak_rss[0])


def _candidate_subset_bundle(
    bundle: TemporalBundle, candidate_ids: Sequence[str]
) -> TemporalBundle | None:
    selected = tuple(
        rule_id
        for rule_id in dict.fromkeys(str(value) for value in candidate_ids)
        if rule_id in bundle.world.rules and bundle.world.rules[rule_id].admissible
    )
    if not selected:
        return None
    world = replace(
        bundle.world,
        candidate_order=selected,
        addable_rule_ids=tuple(
            rule_id for rule_id in selected if bundle.world.rules[rule_id].addable
        ),
        generation_fingerprint=stable_hash(
            {
                "parent": bundle.world.generation_fingerprint,
                "proposal_source": "AnyBURL-23-1x",
                "candidate_order": selected,
            }
        ),
    )
    return replace(bundle, world=world)


def _selected_dataset_predicates(bundle: TemporalBundle, structure: Sequence[str]) -> set[int]:
    body_relations = tuple(int(value) for value in bundle.source_metadata["body_relation_ids"])
    relation_count = len(body_relations)
    selected: set[int] = set()
    for rule_id in structure:
        if rule_id == "BIAS" or rule_id not in bundle.world.rules:
            continue
        rule = bundle.world.rules[rule_id]
        for attribute_id in rule.attribute_ids:
            attribute_id = int(attribute_id)
            if attribute_id < 4 * relation_count:
                selected.add(body_relations[attribute_id % relation_count])
            else:
                pair = (attribute_id - 4 * relation_count) % (relation_count**2)
                selected.add(body_relations[pair // relation_count])
                selected.add(body_relations[pair % relation_count])
    return selected


def _shift_relation_rows(
    bundle: TemporalBundle,
    role_triples: Mapping[str, np.ndarray],
) -> tuple[set[int], list[dict[str, Any]]]:
    body_relations = tuple(int(value) for value in bundle.source_metadata["body_relation_ids"])
    relation_space = max(1, len(np.unique(role_triples["D_gen"][:, 1])))
    scores: list[tuple[int, float, int, int]] = []
    for relation_id in body_relations:
        gen_count = int(np.sum(role_triples["D_gen"][:, 1] == relation_id))
        val_count = int(np.sum(role_triples["D_val"][:, 1] == relation_id))
        gen_rate = (gen_count + 1.0) / (len(role_triples["D_gen"]) + relation_space)
        val_rate = (val_count + 1.0) / (len(role_triples["D_val"]) + relation_space)
        scores.append((relation_id, abs(math.log(val_rate / gen_rate)), gen_count, val_count))
    shifted_count = max(1, int(math.ceil(len(scores) / 2.0)))
    shifted = {
        relation_id
        for relation_id, _, _, _ in sorted(scores, key=lambda row: (-row[1], row[0]))[
            :shifted_count
        ]
    }
    return shifted, [
        {
            "dataset": bundle.dataset,
            "task_id": bundle.task_id,
            "relation_id": relation_id,
            "absolute_log_frequency_ratio_Dval_vs_Dgen": score,
            "d_gen_count": gen_count,
            "d_val_count": val_count,
            "classified_shift_related": relation_id in shifted,
            "used_splits": _json(["D_gen", "D_val"]),
            "used_test_splits": _json([]),
            "used_test_for_selection": False,
        }
        for relation_id, score, gen_count, val_count in scores
    ]


def _structure_row(
    bundle: TemporalBundle,
    result: Any,
    *,
    method: str,
    seed: int,
    shifted_predicates: set[int],
) -> dict[str, Any]:
    active = [rule_id for rule_id in result.final_structure if rule_id != "BIAS"]
    rules = [bundle.world.rules[rule_id] for rule_id in active]
    predicates = _selected_dataset_predicates(bundle, result.final_structure)
    sources = {rule.proposal_source for rule in rules}
    required_trace_fields = {
        "action_id",
        "action_type",
        "before_structure_hash",
        "after_structure_hash",
        "action_cost",
        "accepted",
    }
    trace_complete = all(required_trace_fields.issubset(step) for step in result.step_records)
    return {
        "dataset": bundle.dataset,
        "task_id": bundle.task_id,
        "method": method,
        "seed": int(seed),
        "final_structure_hash": result.final_evaluation.structure_hash,
        "final_rule_ids": _json(result.final_structure),
        "rule_count": len(active),
        "mean_rule_depth": float(np.mean([rule.depth for rule in rules])) if rules else 0.0,
        "max_rule_depth": max((rule.depth for rule in rules), default=0),
        "mean_literal_count": float(np.mean([rule.literal_count for rule in rules])) if rules else 0.0,
        "predicate_diversity": len(predicates),
        "selected_dataset_predicates": _json(sorted(predicates)),
        "proposal_source_diversity": len(sources),
        "proposal_sources": _json(sorted(sources)),
        "edit_distance_from_initial": len(
            set(canonical_structure(result.final_structure))
            ^ set(canonical_structure(bundle.world.initial_structure))
        ),
        "shift_related_predicate_count": len(predicates & shifted_predicates),
        "shift_related_predicate_coverage": len(predicates & shifted_predicates)
        / max(1, len(shifted_predicates)),
        "trace_record_count": len(result.step_records),
        "trace_completeness": float(trace_complete),
        "used_test_for_selection": False,
    }


def _compiler_stress(settings: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    seed = int(settings["seed"])
    invalid_count = int(settings["invalid_cases_per_family"])
    valid_count = int(settings["valid_case_count"])
    rng = np.random.default_rng(seed)
    world = generate_rigorous_world(seed, "Hard", world_index=0)
    bases = [world.rules[rule_id] for rule_id in world.candidate_order]
    rows: list[dict[str, Any]] = []
    for code, field_name in MASK_CODES.items():
        for case_index in range(invalid_count):
            base = bases[int(rng.integers(0, len(bases)))]
            values = {name: True for name in MASK_FIELDS}
            values[field_name] = False
            proposal = replace(
                base,
                rule_id=f"STRESS_{code}_{case_index:05d}",
                proposal_source="randomized_compiler_stress",
                **values,
            )
            rows.append(
                {
                    "case_type": "invalid",
                    "mechanism": "hard_compiler_mask",
                    "case_index": case_index,
                    "expected_rejection_family": code,
                    "observed_rejection_family": proposal.rejection_code,
                    "accepted": proposal.admissible,
                    "correct_family": proposal.rejection_code == code,
                    "mask_vector": _json(proposal.mask_vector),
                    "used_test_splits": _json([]),
                    "used_test_for_selection": False,
                }
            )
    for case_index in range(valid_count):
        base = bases[int(rng.integers(0, len(bases)))]
        proposal = replace(
            base,
            rule_id=f"STRESS_VALID_{case_index:05d}",
            proposal_source="randomized_compiler_stress",
            **{name: True for name in MASK_FIELDS},
        )
        rows.append(
            {
                "case_type": "valid",
                "mechanism": "hard_compiler_mask",
                "case_index": case_index,
                "expected_rejection_family": "ACCEPT",
                "observed_rejection_family": proposal.rejection_code or "ACCEPT",
                "accepted": proposal.admissible,
                "correct_family": proposal.admissible,
                "mask_vector": _json(proposal.mask_vector),
                "used_test_splits": _json([]),
                "used_test_for_selection": False,
            }
        )

    forbidden = [
        (purpose, role)
        for purpose, allowed in world.data._ALLOWED.items()
        for role in DATA_ROLES
        if role not in allowed
    ]
    allowed = [
        (purpose, role)
        for purpose, roles in world.data._ALLOWED.items()
        for role in roles
        if role in world.data.splits and role not in {"D_id_test", "D_ood_test"}
    ]
    for case_index in range(invalid_count):
        purpose, role = forbidden[int(rng.integers(0, len(forbidden)))]
        rejected = False
        try:
            world.data.get_split(role, purpose=purpose, run_id="data-role-stress")
        except PermissionError:
            rejected = True
        rows.append(
            {
                "case_type": "invalid",
                "mechanism": "data_role_guard",
                "case_index": case_index,
                "expected_rejection_family": "DATA_ROLE",
                "observed_rejection_family": "DATA_ROLE" if rejected else "ACCEPT",
                "accepted": not rejected,
                "correct_family": rejected,
                "mask_vector": _json([]),
                "purpose": purpose,
                "role": role,
                "used_test_splits": _json([]),
                "used_test_for_selection": False,
            }
        )
    for case_index in range(valid_count):
        purpose, role = allowed[int(rng.integers(0, len(allowed)))]
        accepted = True
        try:
            world.data.get_split(role, purpose=purpose, run_id="data-role-valid-stress")
        except PermissionError:
            accepted = False
        rows.append(
            {
                "case_type": "valid",
                "mechanism": "data_role_guard",
                "case_index": case_index,
                "expected_rejection_family": "ACCEPT",
                "observed_rejection_family": "ACCEPT" if accepted else "DATA_ROLE",
                "accepted": accepted,
                "correct_family": accepted,
                "mask_vector": _json([]),
                "purpose": purpose,
                "role": role,
                "used_test_splits": _json([]),
                "used_test_for_selection": False,
            }
        )

    frame = pd.DataFrame(rows)
    invalid = frame[frame["case_type"].eq("invalid")]
    valid = frame[frame["case_type"].eq("valid")]
    family_rows = []
    for family in STRESS_FAILURE_FAMILIES:
        expected = invalid[invalid["expected_rejection_family"].eq(family)]
        observed = invalid[invalid["observed_rejection_family"].eq(family)]
        correct = int(
            (
                expected["observed_rejection_family"]
                == expected["expected_rejection_family"]
            ).sum()
        )
        family_rows.append(
            {
                "family": family,
                "case_count": int(len(expected)),
                "rejection_recall": correct / max(1, len(expected)),
                "rejection_precision": correct / max(1, len(observed)),
                "false_acceptance_count": int(expected["accepted"].sum()),
            }
        )
    summary = {
        "invalid_case_count": int(len(invalid)),
        "valid_case_count": int(len(valid)),
        "mask_field_count": len(MASK_FIELDS),
        "mask_fields": list(MASK_FIELDS),
        "data_role_guard_separate_from_mask": True,
        "failure_family_count": len(STRESS_FAILURE_FAMILIES),
        "failure_family_coverage": float(
            invalid.loc[invalid["correct_family"], "expected_rejection_family"].nunique()
            / len(STRESS_FAILURE_FAMILIES)
        ),
        "false_acceptance_rate": float(invalid["accepted"].mean()),
        "false_rejection_rate": float((~valid["accepted"]).mean()),
        "all_family_metrics": family_rows,
        "all_checks_pass": bool(
            invalid["correct_family"].all()
            and valid["correct_family"].all()
            and invalid["expected_rejection_family"].nunique() == len(STRESS_FAILURE_FAMILIES)
            and len(MASK_FIELDS) == 5
        ),
        "used_test_for_selection": False,
        "evidence_tier": settings["evidence_tier"],
    }
    return rows, summary


def _task_statistics(
    frame: pd.DataFrame, settings: Mapping[str, Any]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    confidence = float(settings["confidence_level"])
    repeats = int(settings["bootstrap_repeats"])
    base_seed = int(settings["bootstrap_seed"])
    task_means = (
        frame.groupby(["dataset", "task_id", "method"], as_index=False)[
            ["ood_auprc", "ood_log_loss"]
        ]
        .mean()
    )
    for comparator_index, comparator in enumerate(("Greedy", "Support-rule-miner", ANYBURL_METHOD)):
        pivot = task_means.pivot(
            index=["dataset", "task_id"], columns="method", values=["ood_auprc", "ood_log_loss"]
        )
        for metric_index, (metric, direction) in enumerate(
            (("ood_auprc", 1.0), ("ood_log_loss", -1.0))
        ):
            differences = direction * (
                pivot[metric][CORE_METHOD] - pivot[metric][comparator]
            ).to_numpy(dtype=float)
            rng = np.random.default_rng(base_seed + 101 * comparator_index + metric_index)
            samples = differences[
                rng.integers(0, len(differences), size=(repeats, len(differences)))
            ].mean(axis=1)
            tail = (1.0 - confidence) / 2.0
            sign_flips = np.asarray(
                [
                    np.mean(differences * np.asarray(pattern, dtype=float))
                    for pattern in itertools.product((-1.0, 1.0), repeat=len(differences))
                ]
            )
            rows.append(
                {
                    "method_a": CORE_METHOD,
                    "method_b": comparator,
                    "metric": metric,
                    "direction": "positive_means_Core_improves",
                    "inference_unit": "frozen_cross_family_task_mean",
                    "independent_task_count": len(differences),
                    "nested_seed_count": int(frame["seed"].nunique()),
                    "mean_difference": float(differences.mean()),
                    "bootstrap_lower": float(np.quantile(samples, tail)),
                    "bootstrap_upper": float(np.quantile(samples, 1.0 - tail)),
                    "exact_task_sign_flip_p": float(
                        np.mean(np.abs(sign_flips) >= abs(float(differences.mean())) - 1e-15)
                    ),
                    "wins": int(np.sum(differences > 0.0)),
                    "ties": int(np.sum(differences == 0.0)),
                    "losses": int(np.sum(differences < 0.0)),
                    "used_test_for_selection": False,
                }
            )
    return rows


def _manifest(root: Path, *, run_id: str, config_hash: str, code_hash: str) -> None:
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


def run_reviewer_extension(
    *,
    project_root: str | Path,
    config_path: str | Path,
    ledger_root: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    ledger = Path(ledger_root).resolve()
    settings = load_reviewer_settings(config_path)
    config_hash = stable_hash(settings)
    code_hash = _code_hash(root)
    run_id = f"concf_mln_reviewer_extension_{config_hash[:12]}"
    target = ledger / "reviewer_extension"
    staging = root / "tmp" / "reviewer_extension_staging" / config_hash[:16]
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    temporal = dict(settings["temporal"])

    source_rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []
    world_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    bundles_by_dataset: dict[str, list[TemporalBundle]] = {}
    roles_by_dataset: dict[str, dict[str, np.ndarray]] = {}
    targets_by_dataset: dict[str, list[int]] = {}
    cache_root = root / "data_cache" / "temporal"
    for source_payload in temporal["sources"]:
        source = TemporalSource(**{key: str(source_payload[key]) for key in ("dataset", "train_url", "test_url", "stat_url")})
        cached = _download_source(source, cache_root)
        copied: dict[str, Path] = {}
        for name, cached_path in cached.items():
            destination = staging / "sources" / source.dataset / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cached_path, destination)
            copied[name] = destination
            source_rows.append(
                {
                    "dataset": source.dataset,
                    "source_name": name,
                    "source_url": getattr(source, name.split(".")[0] + "_url"),
                    "ledger_path": destination.relative_to(staging).as_posix(),
                    "bytes": destination.stat().st_size,
                    "sha256": _sha256(destination),
                    "frozen_for_selection": name == "test.txt",
                    "used_test_for_selection": False,
                }
            )
        train = _load_temporal_triples(copied["train.txt"])
        future_test = _load_temporal_triples(copied["test.txt"])
        role_triples, boundaries = _time_role_triples(train, temporal["time_quantiles"])
        roles_by_dataset[source.dataset] = role_triples
        ranked = _temporal_target_relations(
            role_triples["D_gen"], count=int(temporal["target_relation_count"])
        )
        targets_by_dataset[source.dataset] = [relation_id for relation_id, _ in ranked]
        for rank, (relation_id, frequency) in enumerate(ranked):
            target_rows.append(
                {
                    "dataset": source.dataset,
                    "target_relation_id": relation_id,
                    "selection_rank": rank,
                    "d_gen_frequency": frequency,
                    "task_partition": (
                        "train"
                        if rank < int(temporal["training_task_count"])
                        else "validation"
                        if rank < int(temporal["training_task_count"]) + int(temporal["validation_task_count"])
                        else "frozen_test"
                    ),
                    "selection_used_splits": _json(["D_gen"]),
                    "used_test_for_selection": False,
                }
            )
            bundle = build_temporal_world(
                dataset=source.dataset,
                source_train=train,
                source_test=future_test,
                role_triples=role_triples,
                time_boundaries=boundaries,
                target_relation_id=relation_id,
                target_rank=rank,
                settings=settings,
            )
            bundles_by_dataset.setdefault(source.dataset, []).append(bundle)
            world_rows.append(
                {
                    "dataset": source.dataset,
                    "task_id": bundle.task_id,
                    "world_id": bundle.world.world_id,
                    "world_seed": bundle.world.world_seed,
                    "generation_fingerprint": bundle.world.generation_fingerprint,
                    **bundle.source_metadata,
                    "used_test_for_selection": False,
                }
            )
            candidate_rows.extend(
                {
                    "dataset": source.dataset,
                    "task_id": bundle.task_id,
                    "candidate_position": position,
                    **bundle.world.rules[rule_id].public_record(),
                    "used_splits": _json(["D_gen"]),
                    "used_test_splits": _json([]),
                    "used_test_for_selection": False,
                }
                for position, rule_id in enumerate(bundle.world.candidate_order)
            )

    train_count = int(temporal["training_task_count"])
    validation_count = int(temporal["validation_task_count"])
    partitions = {
        dataset: {
            "train": bundles[:train_count],
            "validation": bundles[train_count : train_count + validation_count],
            "test": bundles[train_count + validation_count :],
        }
        for dataset, bundles in bundles_by_dataset.items()
    }
    test_bundles = [bundle for partition in partitions.values() for bundle in partition["test"]]
    _write_csv(staging / "sources" / "source_manifest.csv", source_rows)
    _write_csv(staging / "temporal" / "target_selection.csv", target_rows)
    _write_csv(staging / "temporal" / "worlds.csv", world_rows)
    _write_csv(staging / "temporal" / "candidates.csv", candidate_rows)

    anyburl_settings = dict(settings["anyburl"])
    jar_path = root / str(anyburl_settings["artifact_path"])
    anyburl_execution_rows: list[dict[str, Any]] = []
    anyburl_rule_rows: list[dict[str, Any]] = []
    anyburl_mapping_rows: list[dict[str, Any]] = []
    anyburl_candidates: dict[str, tuple[str, ...]] = {}
    for dataset, partition in sorted(partitions.items()):
        dataset_root = staging / "anyburl" / dataset
        training_path = dataset_root / "d_gen_triples.tsv"
        input_metadata = write_anyburl_training(training_path, roles_by_dataset[dataset]["D_gen"])
        all_rules = []
        for run_index in range(int(anyburl_settings["runs_per_dataset"])):
            execution = run_anyburl(
                jar_path=jar_path,
                expected_jar_sha256=str(anyburl_settings["artifact_sha256"]),
                dataset=dataset,
                run_index=run_index,
                training_path=training_path,
                target_relations=targets_by_dataset[dataset],
                output_dir=dataset_root / f"run_{run_index + 1:02d}",
                settings=anyburl_settings,
            )
            rules, failures = read_anyburl_rules(execution.output_path)
            all_rules.extend((run_index, rule) for rule in rules)
            anyburl_execution_rows.append(
                {
                    "dataset": dataset,
                    "run_index": run_index,
                    "official_version_label": anyburl_settings["official_version_label"],
                    "official_url": anyburl_settings["official_url"],
                    "artifact_sha256": sha256_file(jar_path),
                    "exit_code": execution.exit_code,
                    "wall_clock_seconds": execution.wall_clock_seconds,
                    "peak_rss_bytes": execution.peak_rss_bytes,
                    "input_path": execution.input_path.relative_to(staging).as_posix(),
                    "input_sha256": execution.input_sha256,
                    "output_path": execution.output_path.relative_to(staging).as_posix(),
                    "output_sha256": execution.output_sha256,
                    "learned_rule_count": execution.learned_rule_count,
                    "parse_failure_count": len(failures),
                    "learning_seconds": anyburl_settings["learning_seconds"],
                    "worker_threads": anyburl_settings["worker_threads"],
                    **input_metadata,
                    "input_data_role": "D_gen",
                    "used_test_splits": _json([]),
                    "used_test_for_selection": False,
                }
            )
            anyburl_rule_rows.extend(
                {
                    "dataset": dataset,
                    "run_index": run_index,
                    "rule_index": index,
                    "predicted_count": rule.predicted,
                    "correctly_predicted_count": rule.correctly_predicted,
                    "confidence": rule.confidence,
                    "head_relation": rule.head.relation,
                    "body_length": len(rule.body),
                    "raw_rule": rule.raw_line,
                    "used_splits": _json(["D_gen"]),
                    "used_test_splits": _json([]),
                    "used_test_for_selection": False,
                }
                for index, rule in enumerate(rules)
            )
            anyburl_rule_rows.extend(
                {
                    "dataset": dataset,
                    "run_index": run_index,
                    "rule_index": failure["line_index"],
                    "parse_failure": True,
                    **failure,
                    "used_splits": _json(["D_gen"]),
                    "used_test_splits": _json([]),
                    "used_test_for_selection": False,
                }
                for failure in failures
            )
        for bundle in partition["test"]:
            union: list[str] = []
            for run_index in range(int(anyburl_settings["runs_per_dataset"])):
                run_rules = [rule for index, rule in all_rules if index == run_index]
                candidates, mapping_rows = map_rules_to_bundle(
                    bundle, run_rules, dataset=dataset, run_index=run_index
                )
                union.extend(candidates)
                anyburl_mapping_rows.extend(mapping_rows)
            anyburl_candidates[bundle.task_id] = tuple(dict.fromkeys(union))
    _write_csv(staging / "anyburl" / "executions.csv", anyburl_execution_rows)
    _write_csv(staging / "anyburl" / "learned_rules.csv", anyburl_rule_rows)
    _write_csv(staging / "anyburl" / "proposal_mapping.csv", anyburl_mapping_rows)

    actor_config = _actor_config(settings["actor_critic"], use_environment_memory=True)
    mln_config = _mln_config(settings["mln"])
    objective_config = ObjectiveConfig(**dict(settings["objective"]))
    baseline_config = BaselineConfig(**{
        key: value for key, value in dict(settings["baselines"]).items()
        if key in BaselineConfig.__dataclass_fields__
    })
    final_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    access_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    resource_rows: list[dict[str, Any]] = []
    training_rows: list[dict[str, Any]] = []
    structure_rows: list[dict[str, Any]] = []
    shift_rows: list[dict[str, Any]] = []
    shift_sets: dict[str, set[int]] = {}
    for bundle in test_bundles:
        shifted, rows = _shift_relation_rows(bundle, roles_by_dataset[bundle.dataset])
        shift_sets[bundle.task_id] = shifted
        shift_rows.extend(rows)

    efficiency_settings = dict(settings["efficiency"])
    efficiency_rows: list[dict[str, Any]] = []
    cr_settings = dict(settings["conditional_removal"])
    cr_rows: list[dict[str, Any]] = []
    cr_rule_rows: list[dict[str, Any]] = []

    def record(
        bundle: TemporalBundle,
        result: Any,
        measurement: ResourceMeasurement,
        peak_rss: int,
        *,
        method: str,
        seed: int,
        method_run: str,
        variant: str = "primary",
        proposal_source: str = "mixed",
    ) -> dict[str, Any]:
        if not _finite_result(result):
            raise FloatingPointError(method_run)
        row = _result_row(
            bundle,
            result,
            method=method,
            seed=seed,
            run_id=method_run,
            evidence_tier=str(settings["evidence_tier"]),
            measurement=measurement,
            config_hash=config_hash,
            code_hash=code_hash,
            variant=variant,
            proposal_source=proposal_source,
        )
        row["peak_process_rss_bytes"] = int(peak_rss)
        if method == ANYBURL_METHOD:
            candidates = anyburl_candidates[bundle.task_id]
            mappings = [
                value for value in anyburl_mapping_rows
                if value["task_id"] == bundle.task_id
            ]
            row.update(
                {
                    "external_proposal_candidate_count": len(candidates),
                    "external_raw_rule_count": len(mappings),
                    "external_mappable_rule_count": sum(
                        bool(value["canonicalization_success"]) for value in mappings
                    ),
                    "external_common_catalogue_match_count": sum(
                        bool(value["common_catalogue_match"]) for value in mappings
                    ),
                    "external_admissible_rule_count": sum(
                        bool(value["compiler_admissible"]) for value in mappings
                    ),
                }
            )
        final_rows.append(row)
        prediction_rows.extend(
            _prediction_rows(
                bundle,
                result,
                method=method,
                seed=seed,
                run_id=method_run,
                evidence_tier=str(settings["evidence_tier"]),
                config_hash=config_hash,
                code_hash=code_hash,
            )
        )
        access_rows.extend(
            _access_rows(
                bundle,
                result,
                method=method,
                seed=seed,
                run_id=method_run,
                evidence_tier=str(settings["evidence_tier"]),
                config_hash=config_hash,
                code_hash=code_hash,
            )
        )
        trace_rows.extend(
            _trace_rows(
                bundle,
                result,
                method=method,
                seed=seed,
                run_id=method_run,
                config_hash=config_hash,
                code_hash=code_hash,
            )
        )
        structure_rows.append(
            _structure_row(
                bundle,
                result,
                method=method,
                seed=seed,
                shifted_predicates=shift_sets[bundle.task_id],
            )
        )
        resource_rows.append(
            {
                "dataset": bundle.dataset,
                "task_id": bundle.task_id,
                "method": method,
                "seed": seed,
                "variant": variant,
                "wall_clock_seconds": measurement.wall_clock_seconds,
                "peak_python_bytes": measurement.peak_python_bytes,
                "peak_process_rss_bytes": peak_rss,
                "f1_action_evaluation_count": int(
                    sum(int(step.get("valid_action_count", 0)) for step in result.step_records)
                ),
                "f2_candidate_refit_count": int(
                    sum(bool(step.get("full_mln_refit", False)) for step in result.step_records)
                ),
                "mln_fit_record_count": len(result.fit_records),
                "used_test_for_selection": False,
            }
        )
        return row

    for seed_value in settings["algorithm_seeds"]:
        seed = int(seed_value)
        policies: dict[str, Any] = {}
        for dataset, partition in sorted(partitions.items()):
            train_run = f"{run_id}::{dataset}::core-train::{seed}"
            training, measurement, peak_rss = _measure_extended(
                lambda partition=partition, train_run=train_run: train_actor_critic(
                    [bundle.world for bundle in partition["train"]],
                    seed=seed,
                    config=actor_config,
                    mln_config=mln_config,
                    objective_config=objective_config,
                    run_id=train_run,
                    validation_worlds=[bundle.world for bundle in partition["validation"]],
                )
            )
            policy, _, _ = training
            policies[dataset] = policy
            training_rows.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "training_step_count": policy.training_steps,
                    "selected_epoch": policy.selected_epoch,
                    "selected_validation_score": policy.selected_validation_score,
                    "wall_clock_seconds": measurement.wall_clock_seconds,
                    "peak_process_rss_bytes": peak_rss,
                    "used_splits": _json(["D_pol", "D_val"]),
                    "used_test_splits": _json([]),
                    "used_test_for_selection": False,
                }
            )
        for bundle in test_bundles:
            primary_results: dict[str, tuple[Any, ResourceMeasurement, int]] = {}
            core_run = f"{run_id}::{bundle.world.world_id}::{CORE_METHOD}::{seed}"
            primary_results[CORE_METHOD] = _measure_extended(
                lambda bundle=bundle, core_run=core_run: evaluate_actor_critic_policy(
                    bundle.world,
                    policies[bundle.dataset],
                    seed=seed,
                    config=actor_config,
                    mln_config=mln_config,
                    objective_config=objective_config,
                    run_id=core_run,
                )
            )
            for method in ("Greedy", "Support-rule-miner"):
                method_run = f"{run_id}::{bundle.world.world_id}::{method}::{seed}"
                primary_results[method] = _measure_extended(
                    lambda method=method, method_run=method_run, bundle=bundle: run_baseline_search(
                        bundle.world,
                        method,
                        seed=seed,
                        baseline_config=baseline_config,
                        mln_config=mln_config,
                        objective_config=objective_config,
                        run_id=method_run,
                    )
                )
            external_bundle = _candidate_subset_bundle(
                bundle, anyburl_candidates[bundle.task_id]
            )
            external_run = f"{run_id}::{bundle.world.world_id}::{ANYBURL_METHOD}::{seed}"
            if external_bundle is None:
                primary_results[ANYBURL_METHOD] = _measure_extended(
                    lambda bundle=bundle, external_run=external_run: _fixed_structure_result(
                        bundle.world,
                        ("BIAS",),
                        method=ANYBURL_METHOD,
                        seed=seed,
                        run_id=external_run,
                        mln_config=mln_config,
                        objective_config=objective_config,
                    )
                )
                result_bundle = bundle
            else:
                primary_results[ANYBURL_METHOD] = _measure_extended(
                    lambda external_bundle=external_bundle, external_run=external_run: evaluate_actor_critic_policy(
                        external_bundle.world,
                        policies[bundle.dataset],
                        seed=seed,
                        config=actor_config,
                        mln_config=mln_config,
                        objective_config=objective_config,
                        run_id=external_run,
                    )
                )
                result_bundle = external_bundle
            for method, (result, measurement, peak_rss) in primary_results.items():
                method_run = (
                    core_run if method == CORE_METHOD else
                    external_run if method == ANYBURL_METHOD else
                    f"{run_id}::{bundle.world.world_id}::{method}::{seed}"
                )
                record(
                    result_bundle if method == ANYBURL_METHOD else bundle,
                    result,
                    measurement,
                    peak_rss,
                    method=method,
                    seed=seed,
                    method_run=method_run,
                    variant="external_proposal_source" if method == ANYBURL_METHOD else "primary",
                    proposal_source="AnyBURL-23-1x" if method == ANYBURL_METHOD else "mixed",
                )

            if seed == int(efficiency_settings["seed"]):
                for budget in [int(value) for value in efficiency_settings["refit_budgets"]]:
                    budget_bundle = _with_refit_budget(bundle, budget)
                    for method in (CORE_METHOD, "Greedy"):
                        if budget == int(temporal["refit_budget"]):
                            result, measurement, peak_rss = primary_results[method]
                        elif method == CORE_METHOD:
                            efficiency_run = f"{run_id}::{bundle.world.world_id}::Core-budget-{budget}::{seed}"
                            result, measurement, peak_rss = _measure_extended(
                                lambda budget_bundle=budget_bundle, efficiency_run=efficiency_run: evaluate_actor_critic_policy(
                                    budget_bundle.world,
                                    policies[bundle.dataset],
                                    seed=seed,
                                    config=actor_config,
                                    mln_config=mln_config,
                                    objective_config=objective_config,
                                    run_id=efficiency_run,
                                )
                            )
                        else:
                            efficiency_run = f"{run_id}::{bundle.world.world_id}::Greedy-budget-{budget}::{seed}"
                            result, measurement, peak_rss = _measure_extended(
                                lambda budget_bundle=budget_bundle, efficiency_run=efficiency_run: run_baseline_search(
                                    budget_bundle.world,
                                    "Greedy",
                                    seed=seed,
                                    baseline_config=baseline_config,
                                    mln_config=mln_config,
                                    objective_config=objective_config,
                                    run_id=efficiency_run,
                                )
                            )
                        efficiency_rows.append(
                            {
                                "dataset": bundle.dataset,
                                "task_id": bundle.task_id,
                                "method": method,
                                "seed": seed,
                                "refit_budget": budget,
                                "f1_action_evaluation_count": int(sum(int(step.get("valid_action_count", 0)) for step in result.step_records)),
                                "f2_candidate_refit_count": int(sum(bool(step.get("full_mln_refit", False)) for step in result.step_records)),
                                "wall_clock_seconds": measurement.wall_clock_seconds,
                                "peak_python_bytes": measurement.peak_python_bytes,
                                "peak_process_rss_bytes": peak_rss,
                                "ood_auprc": result.final_evaluation.metrics["auprc"],
                                "ood_log_loss": result.final_evaluation.metrics["log_loss"],
                                "final_rule_count": len([value for value in result.final_structure if value != "BIAS"]),
                                "all_models_converged": all(bool(row.get("converged", True)) for row in result.fit_records),
                                "used_test_for_selection": False,
                            }
                        )
                exhaustive_run = f"{run_id}::{bundle.world.world_id}::Exhaustive-F2::{seed}"
                exhaustive, measurement, peak_rss = _measure_extended(
                    lambda bundle=bundle, exhaustive_run=exhaustive_run: _exhaustive_initial_f2_result(
                        bundle,
                        method="Exhaustive-F2-initial",
                        seed=seed,
                        run_id=exhaustive_run,
                        mln_config=mln_config,
                        objective_config=objective_config,
                        action_limit=int(efficiency_settings["exhaustive_initial_action_limit"]),
                    )
                )
                efficiency_rows.append(
                    {
                        "dataset": bundle.dataset,
                        "task_id": bundle.task_id,
                        "method": "Exhaustive-F2-initial",
                        "seed": seed,
                        "refit_budget": int(efficiency_settings["exhaustive_initial_action_limit"]),
                        "f1_action_evaluation_count": len(exhaustive.step_records),
                        "f2_candidate_refit_count": int(sum(bool(step.get("full_mln_refit", False)) for step in exhaustive.step_records)),
                        "wall_clock_seconds": measurement.wall_clock_seconds,
                        "peak_python_bytes": measurement.peak_python_bytes,
                        "peak_process_rss_bytes": peak_rss,
                        "ood_auprc": exhaustive.final_evaluation.metrics["auprc"],
                        "ood_log_loss": exhaustive.final_evaluation.metrics["log_loss"],
                        "final_rule_count": len([value for value in exhaustive.final_structure if value != "BIAS"]),
                        "all_models_converged": all(bool(row.get("converged", True)) for row in exhaustive.fit_records),
                        "used_test_for_selection": False,
                    }
                )

            if seed == int(cr_settings["seed"]):
                core_result = primary_results[CORE_METHOD][0]
                evaluator = StructureEvaluator(
                    bundle.world,
                    run_id=f"{run_id}::{bundle.world.world_id}::CR-diagnostic::{seed}",
                    mln_config=mln_config,
                    objective_config=objective_config,
                )
                diagnostic = evaluate_conditional_removal(
                    bundle.world,
                    core_result.final_structure,
                    run_id=f"{run_id}::{bundle.world.world_id}::CR-diagnostic::{seed}",
                    evaluator=evaluator,
                    config=ConditionalNecessityConfig(**{
                        key: value for key, value in cr_settings.items()
                        if key in ConditionalNecessityConfig.__dataclass_fields__
                    }),
                )
                retained = _fixed_structure_result(
                    bundle.world,
                    diagnostic.retained_structure,
                    method="ConCF-MLN-CR-post-hoc",
                    seed=seed,
                    run_id=f"{run_id}::{bundle.world.world_id}::CR-final-report::{seed}",
                    mln_config=mln_config,
                    objective_config=objective_config,
                )
                cr_rows.append(
                    {
                        "dataset": bundle.dataset,
                        "task_id": bundle.task_id,
                        "seed": seed,
                        "core_structure_hash": core_result.final_evaluation.structure_hash,
                        "retained_structure_hash": retained.final_evaluation.structure_hash,
                        "core_rule_count": len([value for value in core_result.final_structure if value != "BIAS"]),
                        "retained_rule_count": len([value for value in diagnostic.retained_structure if value != "BIAS"]),
                        "removed_rule_count": len(diagnostic.removed_rule_ids),
                        "removed_rule_ids": _json(diagnostic.removed_rule_ids),
                        "core_ood_auprc": core_result.final_evaluation.metrics["auprc"],
                        "retained_ood_auprc": retained.final_evaluation.metrics["auprc"],
                        "ood_auprc_delta_after_minus_core": retained.final_evaluation.metrics["auprc"] - core_result.final_evaluation.metrics["auprc"],
                        "core_complexity": core_result.final_evaluation.complexity,
                        "retained_complexity": retained.final_evaluation.complexity,
                        "diagnostic_used_splits": _json(["D_pol", "D_val"]),
                        "final_reporting_splits": _json(["D_id_test", "D_ood_test"]),
                        "used_test_for_selection": False,
                    }
                )
                for row in diagnostic.rule_rows:
                    rule = bundle.world.rules[str(row["rule_id"])]
                    cr_rule_rows.append(
                        {
                            "dataset": bundle.dataset,
                            "task_id": bundle.task_id,
                            "seed": seed,
                            **row,
                            "removed": row["rule_id"] in diagnostic.removed_rule_ids,
                            "proposal_source": rule.proposal_source,
                            "rule_kind": rule.kind,
                            "support_count_gen": rule.support_count_gen,
                            "support_rate_gen": rule.support_rate_gen,
                            "used_test_for_selection": False,
                        }
                    )

    # Rebuild the access ledger from every original world so training,
    # efficiency, source-substitution, CR diagnostics, and final reporting are
    # covered by the same audit. Replaced bundle views share these guards.
    access_rows = []
    for dataset_bundles in bundles_by_dataset.values():
        for bundle in dataset_bundles:
            access_rows.extend(
                {
                    "dataset": bundle.dataset,
                    "task_id": bundle.task_id,
                    "world_id": bundle.world.world_id,
                    **event,
                    "used_test_for_selection": False,
                }
                for event in bundle.world.data.events
            )

    final_frame = pd.DataFrame(final_rows)
    statistics_rows = _task_statistics(final_frame, settings["statistics"])
    compiler_rows, compiler_summary = _compiler_stress(settings["compiler_stress"])
    access_frame = pd.DataFrame(access_rows)
    selection_leakage = bool(
        not access_frame.empty
        and access_frame.loc[access_frame["test_access"].astype(bool), "purpose"]
        .astype(str)
        .ne("final_report")
        .any()
    )
    expected_primary = len(test_bundles) * len(settings["algorithm_seeds"]) * len(PRIMARY_METHODS)
    primary_complete = bool(
        len(final_frame) == expected_primary
        and not final_frame.duplicated(["dataset", "task_id", "method", "seed"]).any()
        and set(final_frame["method"]) == set(PRIMARY_METHODS)
    )
    expected_efficiency = len(test_bundles) * (
        2 * len(efficiency_settings["refit_budgets"]) + 1
    )
    efficiency_complete = len(efficiency_rows) == expected_efficiency
    numeric_finite = all(
        np.isfinite(frame.select_dtypes(include=[np.number]).dropna().to_numpy(dtype=float)).all()
        for frame in (
            final_frame,
            pd.DataFrame(efficiency_rows),
            pd.DataFrame(structure_rows),
            pd.DataFrame(statistics_rows),
        )
        if not frame.empty
    )
    anyburl_complete = bool(
        len(anyburl_execution_rows)
        == len(partitions) * int(anyburl_settings["runs_per_dataset"])
        and all(row["learned_rule_count"] > 0 for row in anyburl_execution_rows)
        and all(row["input_data_role"] == "D_gen" for row in anyburl_execution_rows)
        and all(row["artifact_sha256"] == str(anyburl_settings["artifact_sha256"]) for row in anyburl_execution_rows)
    )
    trace_complete = bool(
        structure_rows and all(float(row["trace_completeness"]) == 1.0 for row in structure_rows)
    )
    cr_complete = len(cr_rows) == len(test_bundles)

    _write_csv(staging / "cross_family" / "final_results.csv", final_rows)
    _write_csv(staging / "cross_family" / "predictions.csv", prediction_rows)
    _write_csv(staging / "statistics" / "paired_task_statistics.csv", statistics_rows)
    _write_csv(staging / "audits" / "data_access.csv", access_rows)
    _write_csv(staging / "audits" / "edit_trace.csv", trace_rows)
    _write_csv(staging / "timing" / "resource_usage.csv", resource_rows)
    _write_csv(staging / "training" / "summary.csv", training_rows)
    _write_csv(staging / "efficiency" / "budget_results.csv", efficiency_rows)
    _write_csv(staging / "structure" / "metrics.csv", structure_rows)
    _write_csv(staging / "structure" / "shift_predicate_diagnostics.csv", shift_rows)
    _write_csv(staging / "conditional_removal" / "summary.csv", cr_rows)
    _write_csv(staging / "conditional_removal" / "rule_diagnostics.csv", cr_rule_rows)
    _write_csv(staging / "compiler_stress" / "cases.csv", compiler_rows)
    _write_json(staging / "compiler_stress" / "summary.json", compiler_summary)

    method_summary = (
        final_frame.groupby(["dataset", "method"], as_index=False)
        .agg(
            ood_auprc_mean=("ood_auprc", "mean"),
            ood_log_loss_mean=("ood_log_loss", "mean"),
            rule_count_mean=("rule_count", "mean"),
            wall_clock_seconds_mean=("wall_clock_seconds", "mean"),
        )
    )
    efficiency_summary = (
        pd.DataFrame(efficiency_rows)
        .groupby(["method", "refit_budget"], as_index=False)
        .agg(
            f1_action_evaluation_count_mean=("f1_action_evaluation_count", "mean"),
            f2_candidate_refit_count_mean=("f2_candidate_refit_count", "mean"),
            wall_clock_seconds_mean=("wall_clock_seconds", "mean"),
            peak_process_rss_bytes_mean=("peak_process_rss_bytes", "mean"),
            ood_auprc_mean=("ood_auprc", "mean"),
            ood_log_loss_mean=("ood_log_loss", "mean"),
            final_rule_count_mean=("final_rule_count", "mean"),
        )
    )
    _write_csv(staging / "analysis" / "method_summary.csv", method_summary.to_dict("records"))
    _write_csv(staging / "analysis" / "efficiency_summary.csv", efficiency_summary.to_dict("records"))
    _write_json(
        staging / "config.json",
        {
            "run_id": run_id,
            "settings": settings,
            "config_hash": config_hash,
            "code_hash": code_hash,
        },
    )
    summary = {
        "run_id": run_id,
        "protocol_version": settings["protocol_version"],
        "evidence_tier": settings["evidence_tier"],
        "config_hash": config_hash,
        "code_hash": code_hash,
        "dataset_count": len(partitions),
        "datasets": sorted(partitions),
        "predeclared_target_task_count": sum(len(values) for values in bundles_by_dataset.values()),
        "frozen_test_task_count": len(test_bundles),
        "algorithm_seed_count": len(settings["algorithm_seeds"]),
        "primary_row_count": len(final_rows),
        "primary_expected_row_count": expected_primary,
        "primary_matrix_complete": primary_complete,
        "all_models_converged": bool(final_frame["model_converged"].astype(bool).all()),
        "all_numeric_finite": numeric_finite,
        "future_test_used_for_selection": False,
        "data_access_audit_pass": not selection_leakage,
        "official_anyburl_complete": anyburl_complete,
        "anyburl_execution_count": len(anyburl_execution_rows),
        "anyburl_learned_rule_count": int(sum(row["learned_rule_count"] for row in anyburl_execution_rows)),
        "anyburl_canonical_admissible_mapping_count": int(sum(bool(row["compiler_admissible"]) for row in anyburl_mapping_rows)),
        "efficiency_row_count": len(efficiency_rows),
        "efficiency_expected_row_count": expected_efficiency,
        "efficiency_complete": efficiency_complete,
        "compiler_stress": compiler_summary,
        "compiler_contract": {
            "mask_field_count": len(MASK_FIELDS),
            "mask_fields": list(MASK_FIELDS),
            "data_role_guard_separate_from_mask": True,
            "stress_failure_families": list(STRESS_FAILURE_FAMILIES),
        },
        "structure_analysis_complete": len(structure_rows) == expected_primary,
        "trace_completeness": 1.0 if trace_complete else 0.0,
        "conditional_removal_post_hoc_complete": cr_complete,
        "checkpoint_generated": False,
        "figure_generated": False,
        "paper_file_generated": False,
    }
    summary["evidence_chain_complete_for_bounded_interface_claim"] = bool(
        summary["dataset_count"] >= 2
        and summary["primary_matrix_complete"]
        and summary["all_models_converged"]
        and summary["all_numeric_finite"]
        and summary["data_access_audit_pass"]
        and summary["official_anyburl_complete"]
        and summary["efficiency_complete"]
        and summary["compiler_stress"]["all_checks_pass"]
        and summary["compiler_contract"]["mask_field_count"] == 5
        and summary["compiler_contract"]["data_role_guard_separate_from_mask"]
        and summary["structure_analysis_complete"]
        and summary["trace_completeness"] == 1.0
        and summary["conditional_removal_post_hoc_complete"]
    )
    summary["all_checks_pass"] = summary["evidence_chain_complete_for_bounded_interface_claim"]
    _write_json(staging / "run_summary.json", summary)
    _manifest(staging, run_id=run_id, config_hash=config_hash, code_hash=code_hash)
    if not summary["all_checks_pass"]:
        raise RuntimeError(f"Reviewer extension checks failed: {summary}")
    backup = root / "tmp" / "reviewer_extension_previous" / config_hash[:16]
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

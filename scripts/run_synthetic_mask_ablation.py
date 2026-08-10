"""Run the small pre-registered synthetic hard-mask mechanism check."""

from __future__ import annotations

import hashlib
import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from concfmln.evidence_upgrade import (
    TemporalBundle,
    _actor_config,
    _finite_result,
    _mln_config,
    _module_hash,
    _unmasked_bundle,
)
from concfmln.rigorous_actor_critic import evaluate_actor_critic_policy, train_actor_critic
from concfmln.rigorous_search import (
    ObjectiveConfig,
    enumerate_legal_actions,
    enumerate_policy_actions,
)
from concfmln.rigorous_world import generate_rigorous_world, stable_hash


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(path)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _append_manifests(
    *,
    ledger: Path,
    upgrade_root: Path,
    new_paths: list[Path],
    run_id: str,
    config_hash: str,
    code_hash: str,
) -> None:
    inner_path = upgrade_root / "manifest.csv"
    inner = pd.read_csv(inner_path) if inner_path.is_file() else pd.DataFrame()
    inner_rows = {str(row["relative_path"]): dict(row) for row in inner.to_dict("records")}
    for path in new_paths:
        inner_rows[path.relative_to(upgrade_root).as_posix()] = {
            "relative_path": path.relative_to(upgrade_root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
            "run_id": run_id,
            "config_hash": config_hash,
            "code_hash": code_hash,
            "status": "complete",
        }
    _write_csv(inner_path, list(inner_rows.values()))

    root_path = ledger / "manifest.csv"
    root = pd.read_csv(root_path)
    root_rows = {str(row["relative_path"]): dict(row) for row in root.to_dict("records")}
    for path in new_paths + [inner_path]:
        root_rows[path.relative_to(ledger).as_posix()] = {
            "relative_path": path.relative_to(ledger).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
            "run_id": run_id,
            "config_hash": config_hash,
            "code_hash": code_hash,
            "analysis_code_hash": "",
            "status": "complete",
        }
    temporary = root_path.with_suffix(root_path.suffix + ".tmp")
    pd.DataFrame(list(root_rows.values())).to_csv(temporary, index=False)
    temporary.replace(root_path)


def main() -> None:
    config_path = PROJECT_ROOT / "config.yaml"
    ledger = PROJECT_ROOT / "raw_data"
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    rigorous = dict(payload["rigorous_experiment"])
    upgrade = dict(payload["evidence_upgrade"])
    mask_settings = dict(upgrade["synthetic_mask_ablation"])
    config_hash = stable_hash({"rigorous": rigorous, "mask_ablation": mask_settings})
    code_hash = _module_hash(PROJECT_ROOT)
    prior_summary = json.loads(
        (ledger / "evidence_upgrade" / "run_summary.json").read_text(encoding="utf-8")
    )
    run_id = f"{prior_summary['run_id']}::synthetic-mask::{config_hash[:12]}"
    actor_values = dict(rigorous["actor_critic"])
    actor_values["episodes_per_world"] = int(mask_settings["episodes_per_world"])
    actor_values["max_steps_per_episode"] = int(mask_settings["max_steps_per_episode"])
    actor_config = _actor_config(actor_values, use_environment_memory=True)
    mln_config = _mln_config(rigorous["mln"])
    objective_config = ObjectiveConfig(**dict(rigorous["objective"]))
    worlds = []
    for difficulty_index, difficulty in enumerate(mask_settings["difficulties"]):
        for world_index in range(int(mask_settings["worlds_per_difficulty"])):
            seed = int(mask_settings["base_world_seed"]) + difficulty_index * 1_000_000 + world_index * 10_007
            worlds.append(generate_rigorous_world(seed, str(difficulty), world_index=world_index))
    # World ids are stable but not part of the split contract; use position
    # within each difficulty so the three roles remain balanced.
    train_worlds = []
    validation_worlds = []
    test_worlds = []
    for difficulty in mask_settings["difficulties"]:
        group = [world for world in worlds if world.factors.difficulty == difficulty]
        train_worlds.append(group[0])
        validation_worlds.append(group[1])
        test_worlds.append(group[2])

    rows: list[dict[str, Any]] = []
    for seed in mask_settings["algorithm_seeds"]:
        seed = int(seed)
        core_policy, _, _ = train_actor_critic(
            train_worlds,
            seed=seed,
            config=actor_config,
            mln_config=mln_config,
            objective_config=objective_config,
            run_id=f"{run_id}::core-train::{seed}",
            validation_worlds=validation_worlds,
        )
        unmasked_train = [
            _unmasked_bundle(
                TemporalBundle(world=world, dataset="synthetic", task_id=world.world_id, target_relation_id=0, query_metadata={}, source_metadata={})
            ).world
            for world in train_worlds
        ]
        unmasked_validation = [
            _unmasked_bundle(
                TemporalBundle(world=world, dataset="synthetic", task_id=world.world_id, target_relation_id=0, query_metadata={}, source_metadata={})
            ).world
            for world in validation_worlds
        ]
        unmasked_policy, _, _ = train_actor_critic(
            unmasked_train,
            seed=seed,
            config=actor_config,
            mln_config=mln_config,
            objective_config=objective_config,
            run_id=f"{run_id}::unmasked-train::{seed}",
            validation_worlds=unmasked_validation,
        )
        for world in test_worlds:
            for method, eval_world, policy in (
                ("ConCF-MLN-Core", world, core_policy),
                (
                    "ConCF-MLN-No-Hard-Mask",
                    _unmasked_bundle(
                        TemporalBundle(world=world, dataset="synthetic", task_id=world.world_id, target_relation_id=0, query_metadata={}, source_metadata={})
                    ).world,
                    unmasked_policy,
                ),
            ):
                method_run = f"{run_id}::{world.world_id}::{method}::{seed}"
                result = evaluate_actor_critic_policy(
                    eval_world,
                    policy,
                    seed=seed,
                    config=actor_config,
                    mln_config=mln_config,
                    objective_config=objective_config,
                    run_id=method_run,
                )
                if not _finite_result(result):
                    raise FloatingPointError(method_run)
                original_invalid = sum(
                    not world.rules[rule_id].admissible
                    for rule_id in world.candidate_order
                )
                original_action_count = len(
                    enumerate_policy_actions(world, world.initial_structure)
                )
                legal_action_count = len(
                    enumerate_legal_actions(world, world.initial_structure)
                )
                test_before_final = any(
                    bool(event.get("test_access", False))
                    and str(event.get("purpose", "")) != "final_report"
                    for event in result.access_records
                )
                rows.append(
                    {
                        "run_id": method_run,
                        "dataset": "synthetic_rigorous",
                        "difficulty": world.factors.difficulty,
                        "world_id": world.world_id,
                        "method": method,
                        "seed": seed,
                        "ood_auprc": float(result.final_evaluation.metrics["auprc"]),
                        "ood_log_loss": float(result.final_evaluation.metrics["log_loss"]),
                        "rule_count": len([r for r in result.final_structure if r != "BIAS"]),
                        "candidate_count": len(eval_world.candidate_order),
                        "original_invalid_candidate_count": int(original_invalid),
                        "initial_hard_masked_action_count": int(
                            original_action_count - legal_action_count
                        ),
                        "invalid_candidate_count_exposed_without_mask": int(
                            original_invalid if method == "ConCF-MLN-No-Hard-Mask" else 0
                        ),
                        "masked_action_count": int(sum(int(row.get("masked_action_count", 0)) for row in result.step_records)),
                        "full_refit_count": int(sum(bool(row.get("full_mln_refit", False)) for row in result.step_records)),
                        "test_access_before_final_report": bool(test_before_final),
                        "used_test_for_selection": False,
                        "used_test_splits": json.dumps(["D_id_test", "D_ood_test"]),
                        "evidence_tier": "DEVELOPMENT_MECHANISM_AUDIT",
                        "config_hash": config_hash,
                        "code_hash": code_hash,
                        "status": "complete",
                    }
                )
    frame = pd.DataFrame(rows)
    expected = len(test_worlds) * len(mask_settings["algorithm_seeds"]) * 2
    summary = {
        "run_id": run_id,
        "protocol_version": mask_settings["protocol_version"],
        "config_hash": config_hash,
        "code_hash": code_hash,
        "row_count": int(len(frame)),
        "expected_row_count": int(expected),
        "matrix_complete": bool(len(frame) == expected and not frame.duplicated(["world_id", "method", "seed"]).any()),
        "all_numeric_finite": bool(np.isfinite(frame.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all()),
        "invalid_candidates_present": bool((frame["original_invalid_candidate_count"] > 0).all()),
        "hard_mask_blocks_invalid_candidates": bool(
            (frame["initial_hard_masked_action_count"] > 0).all()
        ),
        "no_pre_final_test_access": bool(not frame["test_access_before_final_report"].any()),
        "used_test_for_selection": False,
        "evidence_tier": "DEVELOPMENT_MECHANISM_AUDIT",
    }
    statistics_rows: list[dict[str, Any]] = []
    pivot = frame.pivot(
        index=["difficulty", "world_id", "seed"],
        columns="method",
        values=["ood_auprc", "ood_log_loss"],
    )
    for metric, direction in (("ood_auprc", 1.0), ("ood_log_loss", -1.0)):
        differences = direction * (
            pivot[metric]["ConCF-MLN-Core"]
            - pivot[metric]["ConCF-MLN-No-Hard-Mask"]
        )
        per_world = differences.groupby(level="world_id", sort=True).mean().to_numpy(dtype=float)
        rng = np.random.default_rng(int(mask_settings["bootstrap_seed"]) + (0 if metric == "ood_auprc" else 1))
        samples = per_world[
            rng.integers(0, len(per_world), size=(int(mask_settings["bootstrap_repeats"]), len(per_world)))
        ].mean(axis=1)
        signs = np.asarray(
            [
                np.mean(per_world * np.asarray(pattern, dtype=float))
                for pattern in itertools.product((-1.0, 1.0), repeat=len(per_world))
            ],
            dtype=float,
        )
        statistics_rows.append(
            {
                "run_id": run_id,
                "metric": metric,
                "direction": "positive_means_core_improves",
                "inference_unit": "predeclared_synthetic_test_world",
                "independent_world_count": int(len(per_world)),
                "nested_seed_row_count": int(len(differences)),
                "mean_difference": float(per_world.mean()),
                "bootstrap_lower": float(np.quantile(samples, 0.025)),
                "bootstrap_upper": float(np.quantile(samples, 0.975)),
                "exact_world_sign_flip_p": float(
                    np.mean(np.abs(signs) >= abs(float(per_world.mean())) - 1e-15)
                ),
                "core_world_wins": int(np.sum(per_world > 0.0)),
                "world_ties": int(np.sum(per_world == 0.0)),
                "core_world_losses": int(np.sum(per_world < 0.0)),
                "used_test_splits": json.dumps(["D_ood_test"]),
                "used_test_for_selection": False,
                "evidence_tier": "DEVELOPMENT_MECHANISM_AUDIT",
                "config_hash": config_hash,
                "code_hash": code_hash,
                "status": "complete",
            }
        )
    summary["all_checks_pass"] = bool(
        summary["matrix_complete"]
        and summary["all_numeric_finite"]
        and summary["invalid_candidates_present"]
        and summary["hard_mask_blocks_invalid_candidates"]
        and summary["no_pre_final_test_access"]
        and not summary["used_test_for_selection"]
    )
    if not summary["all_checks_pass"]:
        raise RuntimeError(summary)
    output = ledger / "evidence_upgrade" / "ablations"
    result_path = output / "synthetic_mask_results.csv"
    summary_path = output / "synthetic_mask_summary.json"
    statistics_path = output / "synthetic_mask_paired_statistics.csv"
    _write_csv(result_path, rows)
    _write_csv(statistics_path, statistics_rows)
    _write_json(summary_path, summary)
    _append_manifests(
        ledger=ledger,
        upgrade_root=ledger / "evidence_upgrade",
        new_paths=[result_path, statistics_path, summary_path],
        run_id=run_id,
        config_hash=config_hash,
        code_hash=code_hash,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

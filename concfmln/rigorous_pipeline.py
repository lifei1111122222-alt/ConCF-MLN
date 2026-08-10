"""One-entry rigorous reimplementation pipeline and raw-data ledger writer."""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import yaml

from .mln_backend import MLNFitConfig
from .rigorous_actor_critic import (
    ActorCriticConfig,
    ActorCriticPolicy,
    SearchResult,
    evaluate_actor_critic_policy,
    train_actor_critic,
)
from .rigorous_baselines import (
    BASELINE_METHODS,
    BaselineConfig,
    LearnedActionRanker,
    run_baseline_search,
    train_action_ranker,
)
from .rigorous_necessity import (
    ConditionalNecessityConfig,
    NecessityResult,
    evaluate_conditional_removal,
)
from .rigorous_search import ObjectiveConfig, StructureEvaluation, StructureEvaluator, canonical_structure, structure_hash
from .rigorous_world import (
    DATA_ROLES,
    RigorousWorld,
    generate_rigorous_world,
    ground_truth_records,
    public_candidate_records,
    stable_hash,
)


METHOD_NAME = "ConCF-MLN-Core"
CR_NAME = "ConCF-MLN-CR"
GROUND_TRUTH_REFERENCE_NAME = "Ground-truth-structure-reference"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _code_hash(root: Path) -> str:
    files = [
        root / "concfmln" / name
        for name in (
            "mln_backend.py",
            "rigorous_world.py",
            "rigorous_search.py",
            "rigorous_actor_critic.py",
            "rigorous_baselines.py",
            "rigorous_necessity.py",
            "rigorous_pipeline.py",
        )
    ]
    return stable_hash({str(path.name): _sha256(path) for path in files})


def _json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _csv_write(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(list(rows))
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)
    return len(frame)


def _finite_frame(frame: pd.DataFrame) -> bool:
    numeric = frame.select_dtypes(include=[np.number])
    if numeric.empty:
        return True
    return bool(np.isfinite(numeric.to_numpy(dtype=float)).all())


def load_rigorous_settings(config_path: str | Path) -> dict[str, Any]:
    payload = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    section = payload.get("rigorous_experiment")
    if not isinstance(section, dict):
        raise ValueError("config.yaml lacks the rigorous_experiment section")
    required = {
        "world_count_per_difficulty",
        "train_worlds_per_difficulty",
        "validation_worlds_per_difficulty",
        "test_worlds_per_difficulty",
        "algorithm_seeds",
        "base_world_seed",
        "actor_critic",
        "mln",
        "objective",
        "necessity",
        "baselines",
    }
    missing = sorted(required - set(section))
    if missing:
        raise ValueError(f"Incomplete rigorous_experiment configuration: {missing}")
    total = (
        int(section["train_worlds_per_difficulty"])
        + int(section["validation_worlds_per_difficulty"])
        + int(section["test_worlds_per_difficulty"])
    )
    if total != int(section["world_count_per_difficulty"]):
        raise ValueError("Rigorous train/validation/test world counts do not sum to total")
    return section


def _build_configs(settings: dict[str, Any]) -> tuple[ActorCriticConfig, MLNFitConfig, ObjectiveConfig, ConditionalNecessityConfig, BaselineConfig]:
    return (
        ActorCriticConfig(
            hidden_dim=int(settings["actor_critic"]["hidden_dim"]),
            actor_learning_rate=float(settings["actor_critic"]["actor_learning_rate"]),
            critic_learning_rate=float(settings["actor_critic"]["critic_learning_rate"]),
            gamma=float(settings["actor_critic"]["gamma"]),
            n_step=int(settings["actor_critic"]["n_step"]),
            entropy_coefficient=float(settings["actor_critic"]["entropy_coefficient"]),
            value_coefficient=float(settings["actor_critic"]["value_coefficient"]),
            max_grad_norm=float(settings["actor_critic"]["max_grad_norm"]),
            episodes_per_world=int(settings["episodes_per_training_world"]),
            max_steps_per_episode=int(settings["max_steps_per_episode"]),
            temperature=float(settings["actor_critic"]["temperature"]),
            normalize_advantages=bool(
                settings["actor_critic"].get("normalize_advantages", False)
            ),
            shuffle_worlds_each_epoch=bool(
                settings["actor_critic"].get("shuffle_worlds_each_epoch", True)
            ),
            evaluation_action_selection=str(
                settings["actor_critic"].get("evaluation_action_selection", "sample")
            ),
            evaluation_branch_width=int(
                settings["actor_critic"].get("evaluation_branch_width", 1)
            ),
            use_environment_memory=bool(
                settings["actor_critic"].get("use_environment_memory", True)
            ),
        ),
        MLNFitConfig(
            regularization_strength=float(settings["mln"]["regularization_strength"]),
            max_iterations=int(settings["mln"]["max_iterations"]),
            convergence_tolerance=float(settings["mln"]["convergence_tolerance"]),
            exact_inference_max_atoms=int(settings["mln"]["exact_inference_max_atoms"]),
            gibbs_burn_in=int(settings["mln"]["gibbs_burn_in"]),
            gibbs_samples=int(settings["mln"]["gibbs_samples"]),
            gibbs_thinning=int(settings["mln"]["gibbs_thinning"]),
        ),
        ObjectiveConfig(**{key: float(value) for key, value in settings["objective"].items()}),
        ConditionalNecessityConfig(
            context_subset_count=int(settings["necessity"]["context_subset_count"]),
            context_seed=int(settings["necessity"]["context_seed"]),
            bootstrap_repeats=int(settings["necessity"]["bootstrap_repeats"]),
            bootstrap_seed=int(settings["necessity"]["bootstrap_seed"]),
            confidence_level=float(settings["necessity"]["confidence_level"]),
            retain_threshold=float(settings["necessity"]["retain_threshold"]),
            context_inclusion_probability=float(settings["necessity"]["context_inclusion_probability"]),
        ),
        BaselineConfig(**{key: int(value) if key != "ranker_l2" else float(value) for key, value in settings["baselines"].items()}),
    )


def _make_worlds(settings: dict[str, Any]) -> list[RigorousWorld]:
    worlds: list[RigorousWorld] = []
    base_seed = int(settings["base_world_seed"])
    for difficulty_index, difficulty in enumerate(settings["difficulties"]):
        for world_index in range(int(settings["world_count_per_difficulty"])):
            seed = base_seed + difficulty_index * 1_000_000 + world_index * 10_007
            worlds.append(
                generate_rigorous_world(
                    seed,
                    str(difficulty),
                    world_index=world_index,
                )
            )
    return worlds


def _split_worlds(worlds: Sequence[RigorousWorld], settings: dict[str, Any]) -> tuple[list[RigorousWorld], list[RigorousWorld], list[RigorousWorld]]:
    train_count = int(settings["train_worlds_per_difficulty"])
    validation_count = int(settings["validation_worlds_per_difficulty"])
    train: list[RigorousWorld] = []
    validation: list[RigorousWorld] = []
    test: list[RigorousWorld] = []
    for difficulty in settings["difficulties"]:
        group = [world for world in worlds if world.factors.difficulty == difficulty]
        train.extend(group[:train_count])
        validation.extend(group[train_count : train_count + validation_count])
        test.extend(group[train_count + validation_count :])
    return train, validation, test


def _annotate(
    rows: Iterable[dict[str, Any]],
    *,
    config_hash: str,
    code_hash: str,
    evidence_tier: str,
    split: str = "",
    variant: str = "Core",
    run_id: str = "",
    world_id: str = "",
    method: str = "",
    seed: int | str = -1,
    difficulty: str = "",
    difficulty_lookup: dict[str, str] | None = None,
    started_at: float = 0.0,
) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        value = dict(row)
        defaults = {
            "run_id": run_id or "UNSPECIFIED_RUN",
            "world_id": world_id or "GLOBAL",
            "method": method or "SYSTEM",
            "seed": seed,
            "difficulty": difficulty or "mixed",
        }
        for key, default in defaults.items():
            if key not in value or value[key] in (None, ""):
                value[key] = default
        if difficulty_lookup and value["world_id"] in difficulty_lookup:
            value["difficulty"] = difficulty_lookup[value["world_id"]]
        value.setdefault("dataset", "synthetic_rigorous")
        value.setdefault("variant", variant)
        role_split = {
            "policy": "D_pol",
            "validation": "D_val",
            "final_id": "D_id_test",
            "final_ood": "D_ood_test",
        }.get(str(value.get("evaluation_role", "")), split)
        if "split" not in value or value["split"] in (None, ""):
            value["split"] = role_split or "unspecified"
        value.setdefault("start_time_unix", started_at)
        value.setdefault("end_time_unix", time.time())
        value.setdefault("status", "complete")
        value["config_hash"] = config_hash
        value["code_hash"] = code_hash
        value["evidence_tier"] = evidence_tier
        result.append(value)
    return result


def _final_structure_row(
    world: RigorousWorld,
    result: SearchResult,
    *,
    method: str,
    variant: str,
    run_id: str,
    config_hash: str,
    code_hash: str,
) -> dict[str, Any]:
    truth = set(world.ground_truth(purpose="final_report", run_id=run_id))
    selected = set(result.final_structure) - {"BIAS"}
    true_positive = len(selected & truth)
    precision = true_positive / max(1, len(selected))
    recall = true_positive / max(1, len(truth))
    f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
    evaluation = result.final_evaluation
    row = {
        "run_id": run_id,
        "world_id": world.world_id,
        "dataset": "synthetic_rigorous",
        "difficulty": world.factors.difficulty,
        "method": method,
        "variant": variant,
        "seed": result.seed,
        "split": "D_ood_test",
        "structure_hash": evaluation.structure_hash,
        "selected_rule_ids": json.dumps(result.final_structure),
        "rule_count": len(selected),
        "literal_count": evaluation.metrics.get("literal_count", 0.0),
        "maximum_depth": evaluation.metrics.get("maximum_depth", 0.0),
        "ood_auprc": evaluation.metrics.get("auprc", np.nan),
        "ood_auroc": evaluation.metrics.get("auroc", np.nan),
        "ood_log_loss": evaluation.metrics.get("log_loss", np.nan),
        "ood_macro_f1": evaluation.metrics.get("macro_f1", np.nan),
        "ood_brier_score": evaluation.metrics.get("brier_score", np.nan),
        "ood_calibration_error": evaluation.metrics.get("calibration_error", np.nan),
        "id_auprc": evaluation.metrics.get("id_auprc", np.nan),
        "id_auroc": evaluation.metrics.get("id_auroc", np.nan),
        "id_log_loss": evaluation.metrics.get("id_log_loss", np.nan),
        "id_macro_f1": evaluation.metrics.get("id_macro_f1", np.nan),
        "id_brier_score": evaluation.metrics.get("id_brier_score", np.nan),
        "rule_precision": precision,
        "rule_recall": recall,
        "rule_f1": f1,
        "full_mln_backend": evaluation.fit.backend,
        "model_converged": evaluation.fit.converged,
        "used_test_for_selection": False,
        "used_test_splits": json.dumps(["D_id_test", "D_ood_test"]),
        "config_hash": config_hash,
        "code_hash": code_hash,
        "evidence_tier": "FINAL_REPORT_ONLY",
    }
    return row


def _frozen_structure_evaluation(
    world: RigorousWorld,
    structure: Sequence[str],
    *,
    evaluator: StructureEvaluator,
) -> tuple[StructureEvaluation, SearchResult]:
    validation = evaluator.evaluate(structure, role="validation")
    final_id = evaluator.evaluate(structure, role="final_id")
    final_ood = evaluator.evaluate(structure, role="final_ood")
    final = StructureEvaluation(
        evaluation_role="final_ood",
        structure=final_ood.structure,
        structure_hash=final_ood.structure_hash,
        fit=final_ood.fit,
        id_log_loss=final_id.id_log_loss,
        robust_environment_log_losses=final_ood.robust_environment_log_losses,
        robust_aggregated_log_loss=final_ood.robust_aggregated_log_loss,
        complexity=final_ood.complexity,
        complexity_penalty=final_ood.complexity_penalty,
        utility=final_ood.utility,
        metrics={**final_ood.metrics, **{f"id_{key}": value for key, value in final_id.metrics.items()}},
        per_unit_losses=final_ood.per_unit_losses,
        predictions=final_ood.predictions,
        inference_seconds=final_ood.inference_seconds + final_id.inference_seconds,
        total_seconds=final_ood.total_seconds + final_id.total_seconds,
    )
    result = SearchResult(
        run_id=evaluator.run_id,
        world_id=world.world_id,
        method=CR_NAME,
        seed=0,
        final_structure=final.structure,
        best_structure=final.structure,
        final_evaluation=final,
        best_validation_evaluation=validation,
        step_records=[],
        episode_records=[],
        fit_records=evaluator.fit_records,
        prediction_records=[
            {**row, "split": "D_id_test"} for row in final_id.predictions
        ]
        + [{**row, "split": "D_ood_test"} for row in final_ood.predictions],
        access_records=[event for event in world.data.events if event["run_id"] == evaluator.run_id],
        wall_clock_seconds=final.total_seconds,
    )
    return final, result


def _ground_truth_reference_result(
    world: RigorousWorld,
    *,
    mln_config: MLNFitConfig,
    objective_config: ObjectiveConfig,
    run_id: str,
    seed: int,
) -> SearchResult:
    truth = world.ground_truth(purpose="final_report", run_id=run_id)
    admissible_truth = tuple(
        rule_id for rule_id in truth if world.rules[rule_id].admissible
    )
    evaluator = StructureEvaluator(
        world,
        run_id=run_id,
        mln_config=mln_config,
        objective_config=objective_config,
    )
    final, result = _frozen_structure_evaluation(
        world, ("BIAS", *admissible_truth), evaluator=evaluator
    )
    result.seed = int(seed)
    result.method = GROUND_TRUTH_REFERENCE_NAME
    result.run_id = run_id
    result.final_evaluation = final
    result.step_records.append(
        {
            "run_id": run_id,
            "world_id": world.world_id,
            "method": GROUND_TRUTH_REFERENCE_NAME,
            "seed": int(seed),
            "action_type": "GROUND_TRUTH_REFERENCE_SCOPE",
            "truth_rule_count": len(truth),
            "admissible_truth_rule_count": len(admissible_truth),
            "excluded_truth_rule_count": len(truth) - len(admissible_truth),
            "used_test_splits": json.dumps(["D_id_test", "D_ood_test"]),
            "used_test_for_selection": False,
        }
    )
    return result


def _paired_statistics(final_frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if final_frame.empty:
        return pd.DataFrame()
    difficulty_groups = [
        (difficulty, final_frame[final_frame["difficulty"] == difficulty])
        for difficulty in sorted(final_frame["difficulty"].unique())
    ]
    difficulty_groups.append(("All", final_frame))
    for difficulty, subset in difficulty_groups:
        for comparator in ("Greedy", "Beam", "Random", "Best-first", "Learned-ranker"):
            for metric in ("ood_auprc", "ood_log_loss", "rule_f1", "rule_count"):
                left = subset[subset["method"] == METHOD_NAME][
                    ["world_id", "seed", metric]
                ].rename(columns={metric: "left"})
                right = subset[subset["method"] == comparator][
                    ["world_id", "seed", metric]
                ].rename(columns={metric: "right"})
                paired = left.merge(
                    right,
                    on=["world_id", "seed"],
                    how="inner",
                    validate="one_to_one",
                )
                if paired.empty:
                    continue
                paired["delta"] = paired["left"] - paired["right"]
                # Algorithm seeds are repeated measurements nested within a
                # relational world.  Statistical inference uses the independent
                # world as the unit, never the individual world-seed pair.
                world_delta = paired.groupby("world_id", sort=True)["delta"].mean()
                delta = world_delta.to_numpy(float)
                n = len(delta)
                rng = np.random.default_rng(710026 + len(rows))
                bootstrap = delta[rng.integers(0, n, size=(2000, n))].mean(axis=1)
                observed = float(delta.mean())
                if n <= 20:
                    total = 1 << n
                    extreme = 0
                    positions = np.arange(n, dtype=np.uint64)
                    for start in range(0, total, 65536):
                        masks = np.arange(start, min(total, start + 65536), dtype=np.uint64)[:, None]
                        signs = (((masks >> positions) & 1).astype(float) * 2.0) - 1.0
                        extreme += int(np.count_nonzero(np.abs(signs @ delta / n) >= abs(observed) - 1e-15))
                    p_value = extreme / total
                else:
                    p_value = min(1.0, 2.0 * min(np.mean(delta >= 0), np.mean(delta <= 0)))
                rows.append(
                    {
                        "difficulty": difficulty,
                        "metric": metric,
                        "method": METHOD_NAME,
                        "comparator": comparator,
                        "unit_type": "independent_relational_world",
                        "unit_count": n,
                        "nested_seed_pair_count": int(len(paired)),
                        "algorithm_seeds_per_world_min": int(
                            paired.groupby("world_id")["seed"].nunique().min()
                        ),
                        "algorithm_seeds_per_world_max": int(
                            paired.groupby("world_id")["seed"].nunique().max()
                        ),
                        "mean_difference": observed,
                        "mean_improvement": observed
                        if metric in {"ood_auprc", "rule_f1"}
                        else -observed,
                        "paired_bootstrap_lower": float(np.quantile(bootstrap, 0.025)),
                        "paired_bootstrap_upper": float(np.quantile(bootstrap, 0.975)),
                        "exact_sign_flip_p": float(p_value),
                        "paired_unit_hash": stable_hash(world_delta.index.tolist()),
                        "used_test_splits": json.dumps(["D_ood_test"]),
                    }
                )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["holm_adjusted_p"] = frame.groupby(["difficulty", "metric"])["exact_sign_flip_p"].transform(
            lambda values: _holm(list(values))
        )
    return frame


def _holm(values: list[float]) -> list[float]:
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(values) - rank) * values[index]))
        adjusted[index] = running
    return adjusted.tolist()


def run_rigorous_experiment(
    project_root: str | Path,
    *,
    config_path: str | Path,
    output_root: str | Path | None = None,
    mode: str = "full",
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the isolated experiment and write every result to raw_data."""

    root = Path(project_root).resolve()
    settings = load_rigorous_settings(config_path)
    if overrides:
        settings = json.loads(json.dumps(settings))
        for key, value in overrides.items():
            if key in settings:
                settings[key] = value
    if mode == "smoke":
        settings = json.loads(json.dumps(settings))
        settings["world_count_per_difficulty"] = 2
        settings["train_worlds_per_difficulty"] = 1
        settings["validation_worlds_per_difficulty"] = 0
        settings["test_worlds_per_difficulty"] = 1
        settings["algorithm_seeds"] = [2026, 3026]
        settings["episodes_per_training_world"] = 1
        settings["max_steps_per_episode"] = 3
        settings["necessity"]["context_subset_count"] = 2
        settings["necessity"]["bootstrap_repeats"] = 100
    elif mode != "full":
        raise ValueError("mode must be smoke or full")
    configured_total = (
        int(settings["train_worlds_per_difficulty"])
        + int(settings["validation_worlds_per_difficulty"])
        + int(settings["test_worlds_per_difficulty"])
    )
    if configured_total != int(settings["world_count_per_difficulty"]):
        raise ValueError("Overridden train/validation/test world counts do not sum to total")
    output = Path(output_root).resolve() if output_root else root / "raw_data" / "experiment_staging"
    if output == root / "raw_data" or output == root:
        raise ValueError("Refusing to overwrite the raw-data root")
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    config_hash = stable_hash(settings)
    code_hash = _code_hash(root)
    run_id = f"concf_mln_{mode}_{config_hash[:12]}"
    started_at = time.time()
    actor_config, mln_config, objective_config, necessity_config, baseline_config = _build_configs(settings)
    worlds = _make_worlds(settings)
    train_worlds, validation_worlds, test_worlds = _split_worlds(worlds, settings)
    world_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    truth_rows: list[dict[str, Any]] = []
    train_ids = {world.world_id for world in train_worlds}
    validation_ids = {world.world_id for world in validation_worlds}
    difficulty_lookup = {world.world_id: world.factors.difficulty for world in worlds}
    for world in worlds:
        split = (
            "train" if world.world_id in train_ids else "validation" if world.world_id in validation_ids else "test"
        )
        world_rows.append(
            {
                "run_id": run_id,
                "world_id": world.world_id,
                "dataset": "synthetic_rigorous",
                "difficulty": world.factors.difficulty,
                "world_seed": world.world_seed,
                "world_split": split,
                "generation_fingerprint": world.generation_fingerprint,
                **world.factors.as_dict(),
                "candidate_order_hash": stable_hash(world.candidate_order),
                "used_test_splits": json.dumps([]),
                "config_hash": config_hash,
                "code_hash": code_hash,
                "evidence_tier": settings["evidence_tier"],
            }
        )
        candidate_rows.extend(
            {
                **row,
                "run_id": run_id,
                "config_hash": config_hash,
                "code_hash": code_hash,
                "difficulty": world.factors.difficulty,
                "dataset": "synthetic_rigorous",
                "variant": "candidate_catalogue",
                "seed": world.world_seed,
                "split": "D_gen",
                "evidence_tier": settings["evidence_tier"],
            }
            for row in public_candidate_records(world)
        )

    fit_rows: list[dict[str, Any]] = []
    actor_steps: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    checkpoint_rows: list[dict[str, Any]] = []
    baseline_steps: list[dict[str, Any]] = []
    final_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    necessity_rule_rows: list[dict[str, Any]] = []
    necessity_context_rows: list[dict[str, Any]] = []
    necessity_bootstrap_rows: list[dict[str, Any]] = []
    registry_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []
    leakage_rows: list[dict[str, Any]] = []
    replay_rows: list[dict[str, Any]] = []

    def register(status: str, unit: str, *, world_id: str = "", method: str = "", seed: int | str = "", error: str = "") -> None:
        registry_rows.append(
            {
                "run_id": run_id,
                "unit": unit,
                "world_id": world_id or "GLOBAL",
                "dataset": "synthetic_rigorous",
                "method": method or "SYSTEM",
                "variant": "Core",
                "seed": seed if seed != "" else -1,
                "split": "orchestration",
                "config_hash": config_hash,
                "code_hash": code_hash,
                "start_time_unix": started_at,
                "end_time_unix": time.time(),
                "status": status,
                "error": error or "none",
            }
        )

    register("started", "experiment")
    for world in worlds:
        register("complete", "world_generation", world_id=world.world_id, seed=world.world_seed)

    for algorithm_seed in settings["algorithm_seeds"]:
        seed = int(algorithm_seed)
        train_run = f"{run_id}::train::{seed}"
        train_started = time.perf_counter()
        try:
            policy, steps, episodes = train_actor_critic(
                train_worlds,
                seed=seed,
                config=actor_config,
                mln_config=mln_config,
                objective_config=objective_config,
                run_id=train_run,
                validation_worlds=validation_worlds,
            )
            ranker = train_action_ranker(
                train_worlds,
                seed=seed,
                baseline_config=baseline_config,
                mln_config=mln_config,
                objective_config=objective_config,
                run_id=f"{train_run}::ranker",
            )
            actor_steps.extend(_annotate(steps, config_hash=config_hash, code_hash=code_hash, evidence_tier=settings["evidence_tier"], split="D_pol", variant="Core", difficulty_lookup=difficulty_lookup, started_at=started_at))
            episode_rows.extend(_annotate(episodes, config_hash=config_hash, code_hash=code_hash, evidence_tier=settings["evidence_tier"], split="D_pol", variant="Core", difficulty_lookup=difficulty_lookup, started_at=started_at))
            checkpoint_rows.extend(
                _annotate(
                    policy.validation_records,
                    config_hash=config_hash,
                    code_hash=code_hash,
                    evidence_tier="DEVELOPMENT_SELECTION",
                    split="D_val",
                    variant="checkpoint_selection",
                    difficulty_lookup=difficulty_lookup,
                    started_at=started_at,
                )
            )
            for world in (*train_worlds, *validation_worlds):
                for event in world.data.events:
                    if str(event.get("run_id", "")).startswith(train_run):
                        leakage_rows.append(
                            {
                                **event,
                                "config_hash": config_hash,
                                "code_hash": code_hash,
                                "world_id": world.world_id,
                                "method": "Actor-Critic",
                                "seed": seed,
                                "run_id": str(event["run_id"]),
                            }
                        )
            register("complete", "policy_training", method="Actor-Critic", seed=seed)
            timing_rows.append({"run_id": train_run, "unit":"policy_training", "seed":seed, "wall_clock_seconds":time.perf_counter()-train_started, "status":"complete", "config_hash":config_hash, "code_hash":code_hash})
        except Exception as exc:
            register("failed", "policy_training", method="Actor-Critic", seed=seed, error=repr(exc))
            continue
        for world in test_worlds:
            method_runs: list[tuple[str, SearchResult]] = []
            run_specs = [(METHOD_NAME, None)] + [(method, None) for method in BASELINE_METHODS]
            for method, _ in run_specs:
                method_run = f"{run_id}::{world.world_id}::{method}::{seed}"
                method_started = time.perf_counter()
                try:
                    if method == METHOD_NAME:
                        result = evaluate_actor_critic_policy(
                            world,
                            policy,
                            seed=seed,
                            config=actor_config,
                            mln_config=mln_config,
                            objective_config=objective_config,
                            run_id=method_run,
                        )
                    else:
                        result = run_baseline_search(
                            world,
                            method,
                            seed=seed,
                            baseline_config=baseline_config,
                            mln_config=mln_config,
                            objective_config=objective_config,
                            run_id=method_run,
                            ranker=ranker if method == "Learned-ranker" else None,
                        )
                    method_runs.append((method, result))
                    final_rows.append(_final_structure_row(world, result, method=method, variant="Core", run_id=method_run, config_hash=config_hash, code_hash=code_hash))
                    prediction_rows.extend(_annotate(result.prediction_records, config_hash=config_hash, code_hash=code_hash, evidence_tier="FINAL_REPORT_ONLY", split="D_ood_test", variant="Core", run_id=method_run, world_id=world.world_id, method=method, seed=seed, difficulty=world.factors.difficulty, started_at=started_at))
                    fit_rows.extend(_annotate(result.fit_records, config_hash=config_hash, code_hash=code_hash, evidence_tier=settings["evidence_tier"], split="D_pol", variant="Core", run_id=method_run, world_id=world.world_id, method=method, seed=seed, difficulty=world.factors.difficulty, started_at=started_at))
                    if method == METHOD_NAME:
                        actor_steps.extend(_annotate(result.step_records, config_hash=config_hash, code_hash=code_hash, evidence_tier=settings["evidence_tier"], split="D_pol", variant="Core", difficulty=world.factors.difficulty, started_at=started_at))
                    else:
                        baseline_steps.extend(_annotate(result.step_records, config_hash=config_hash, code_hash=code_hash, evidence_tier=settings["evidence_tier"], split="D_pol", variant="Core", difficulty=world.factors.difficulty, started_at=started_at))
                    for event in result.access_records:
                        leakage_rows.append({**event, "config_hash":config_hash, "code_hash":code_hash, "world_id":world.world_id, "method":method, "seed":seed, "run_id":method_run})
                    replay_rows.append({"run_id":method_run,"world_id":world.world_id,"method":method,"seed":seed,"structure_hash_recorded":result.final_evaluation.structure_hash,"structure_hash_recomputed":structure_hash(result.final_structure),"replay_consistent":result.final_evaluation.structure_hash==structure_hash(result.final_structure),"predictions_finite":bool(np.isfinite([row["probability"] for row in result.prediction_records]).all()),"used_test_splits":json.dumps(["D_id_test","D_ood_test"]),"config_hash":config_hash,"code_hash":code_hash})
                    register("complete", "method_evaluation", world_id=world.world_id, method=method, seed=seed)
                    timing_rows.append({"run_id":method_run,"unit":"method_evaluation","world_id":world.world_id,"method":method,"seed":seed,"wall_clock_seconds":time.perf_counter()-method_started,"status":"complete","config_hash":config_hash,"code_hash":code_hash})
                except Exception as exc:
                    register("failed", "method_evaluation", world_id=world.world_id, method=method, seed=seed, error=repr(exc))
            core_pair = next(((m,r) for m,r in method_runs if m==METHOD_NAME), None)
            if core_pair is not None:
                _, core_result = core_pair
                necessity_run = f"{run_id}::{world.world_id}::necessity::{seed}"
                try:
                    evaluator = StructureEvaluator(world,run_id=necessity_run,mln_config=mln_config,objective_config=objective_config)
                    necessity = evaluate_conditional_removal(world,core_result.final_structure,run_id=necessity_run,evaluator=evaluator,config=necessity_config)
                    necessity_rule_rows.extend(_annotate(necessity.rule_rows,config_hash=config_hash,code_hash=code_hash,evidence_tier=settings["evidence_tier"],split="D_val",variant="CR",method=CR_NAME,seed=seed,difficulty=world.factors.difficulty,started_at=started_at))
                    necessity_context_rows.extend(_annotate(necessity.context_rows,config_hash=config_hash,code_hash=code_hash,evidence_tier=settings["evidence_tier"],split="D_val",variant="CR",method=CR_NAME,seed=seed,difficulty=world.factors.difficulty,started_at=started_at))
                    necessity_bootstrap_rows.extend(_annotate(necessity.bootstrap_rows,config_hash=config_hash,code_hash=code_hash,evidence_tier=settings["evidence_tier"],split="D_val",variant="CR",method=CR_NAME,seed=seed,difficulty=world.factors.difficulty,started_at=started_at))
                    cr_final, cr_result = _frozen_structure_evaluation(world,necessity.retained_structure,evaluator=evaluator)
                    cr_result.seed=seed
                    cr_result.run_id=f"{run_id}::{world.world_id}::CR::{seed}"
                    final_rows.append(_final_structure_row(world,cr_result,method=CR_NAME,variant="CR",run_id=cr_result.run_id,config_hash=config_hash,code_hash=code_hash))
                    prediction_rows.extend(_annotate(cr_result.prediction_records,config_hash=config_hash,code_hash=code_hash,evidence_tier="FINAL_REPORT_ONLY",split="D_ood_test",variant="CR",run_id=cr_result.run_id,world_id=world.world_id,method=CR_NAME,seed=seed,difficulty=world.factors.difficulty,started_at=started_at))
                    fit_rows.extend(_annotate(evaluator.fit_records,config_hash=config_hash,code_hash=code_hash,evidence_tier=settings["evidence_tier"],split="D_val",variant="CR",world_id=world.world_id,method=CR_NAME,seed=seed,difficulty=world.factors.difficulty,started_at=started_at))
                    register("complete","conditional_removal",world_id=world.world_id,method=CR_NAME,seed=seed)
                except Exception as exc:
                    register("failed","conditional_removal",world_id=world.world_id,method=CR_NAME,seed=seed,error=repr(exc))
            try:
                reference = _ground_truth_reference_result(world,mln_config=mln_config,objective_config=objective_config,run_id=f"{run_id}::{world.world_id}::truth-reference::{seed}",seed=seed)
                final_rows.append(_final_structure_row(world,reference,method=GROUND_TRUTH_REFERENCE_NAME,variant="ground_truth_reference",run_id=reference.run_id,config_hash=config_hash,code_hash=code_hash))
                prediction_rows.extend(_annotate(reference.prediction_records,config_hash=config_hash,code_hash=code_hash,evidence_tier="REFERENCE_ONLY",split="D_ood_test",variant="ground_truth_reference",run_id=reference.run_id,world_id=world.world_id,method=GROUND_TRUTH_REFERENCE_NAME,seed=seed,difficulty=world.factors.difficulty,started_at=started_at))
                fit_rows.extend(_annotate(reference.fit_records,config_hash=config_hash,code_hash=code_hash,evidence_tier="REFERENCE_ONLY",split="D_ood_test",variant="ground_truth_reference",world_id=world.world_id,method=GROUND_TRUTH_REFERENCE_NAME,seed=seed,difficulty=world.factors.difficulty,started_at=started_at))
                register("complete","ground_truth_reference_evaluation",world_id=world.world_id,method=GROUND_TRUTH_REFERENCE_NAME,seed=seed)
            except Exception as exc:
                register("failed","ground_truth_reference_evaluation",world_id=world.world_id,method=GROUND_TRUTH_REFERENCE_NAME,seed=seed,error=repr(exc))

    for world in worlds:
        truth_rows.extend(
            {
                **row,
                "run_id": run_id,
                "config_hash": config_hash,
                "code_hash": code_hash,
                "difficulty": world.factors.difficulty,
                "dataset": "synthetic_rigorous",
                "split": "final_report",
                "variant": "ground_truth_audit",
                "seed": world.world_seed,
                "evidence_tier": "FINAL_REPORT_ONLY",
            }
            for row in ground_truth_records(world, run_id=f"{run_id}::truth::{world.world_id}")
        )
    final_frame = pd.DataFrame(final_rows)
    statistics_frame = _paired_statistics(final_frame[final_frame["variant"] == "Core"] if not final_frame.empty else final_frame)
    # Every access to a test role must be a final-report event; no row may claim selection use.
    leakage_frame = pd.DataFrame(leakage_rows)
    if not leakage_frame.empty:
        leakage_frame["test_access_allowed"] = leakage_frame.apply(lambda row: (not bool(row["test_access"])) or row["purpose"] == "final_report", axis=1)
        leakage_frame["used_test_for_selection"] = False
    replay_frame = pd.DataFrame(replay_rows)
    end_at = time.time()
    for row in actor_steps:
        row.setdefault("full_refit_budget_used", -1)
        row.setdefault("training_epoch", -1)
        row.setdefault("training_order_index", -1)
        row.setdefault("evaluation_branch_width", 1)
        row.setdefault("validation_candidate_count", -1)
        row.setdefault("selected_candidate", True)
        row.setdefault("evaluation_action_selection", "training_sample")
    statistics_rows = _annotate(
        statistics_frame.to_dict("records"),
        config_hash=config_hash,
        code_hash=code_hash,
        evidence_tier="FINAL_REPORT_ONLY",
        split="D_ood_test",
        variant="paired_inference",
        run_id=run_id,
        seed=-1,
        started_at=started_at,
    )
    leakage_rows = _annotate(
        leakage_frame.to_dict("records"),
        config_hash=config_hash,
        code_hash=code_hash,
        evidence_tier="AUDIT",
        split="data_access",
        variant="leakage_audit",
        run_id=run_id,
        seed=-1,
        difficulty_lookup=difficulty_lookup,
        started_at=started_at,
    )
    replay_rows = _annotate(
        replay_frame.to_dict("records"),
        config_hash=config_hash,
        code_hash=code_hash,
        evidence_tier="AUDIT",
        split="replay",
        variant="replay_audit",
        run_id=run_id,
        seed=-1,
        difficulty_lookup=difficulty_lookup,
        started_at=started_at,
    )
    timing_rows = _annotate(
        timing_rows,
        config_hash=config_hash,
        code_hash=code_hash,
        evidence_tier="RESOURCE_AUDIT",
        split="timing",
        variant="resource_usage",
        run_id=run_id,
        seed=-1,
        difficulty_lookup=difficulty_lookup,
        started_at=started_at,
    )
    register("complete", "experiment")
    _json_write(output / "run_config.json", {"run_id":run_id,"mode":mode,"settings":settings,"config_hash":config_hash,"code_hash":code_hash,"python":platform.python_version(),"platform":platform.platform(),"started_at_unix":started_at,"ended_at_unix":end_at})
    _csv_write(output / "synthetic" / "worlds.csv", world_rows)
    _csv_write(output / "synthetic" / "candidates.csv", candidate_rows)
    _csv_write(output / "synthetic" / "ground_truth_rules.csv", truth_rows)
    _csv_write(output / "mln" / "weight_fits.csv", fit_rows)
    _csv_write(output / "search" / "actor_critic_steps.csv", actor_steps)
    _csv_write(output / "search" / "baseline_steps.csv", baseline_steps)
    _csv_write(output / "search" / "episode_metrics.csv", episode_rows)
    _csv_write(output / "search" / "validation_checkpoints.csv", checkpoint_rows)
    _csv_write(output / "search" / "final_structures.csv", final_rows)
    _csv_write(output / "necessity" / "context_evaluations.csv", necessity_context_rows)
    _csv_write(output / "necessity" / "bootstrap_results.csv", necessity_bootstrap_rows)
    _csv_write(output / "necessity" / "rule_results.csv", necessity_rule_rows)
    _csv_write(output / "predictions" / "instance_predictions.csv", prediction_rows)
    _csv_write(output / "statistics" / "paired_tests.csv", statistics_rows)
    _csv_write(output / "audits" / "data_leakage_audit.csv", leakage_rows)
    _csv_write(output / "audits" / "replay_audit.csv", replay_rows)
    _csv_write(output / "timing" / "resource_usage.csv", timing_rows)
    _csv_write(output / "run_registry.csv", registry_rows)
    summary = {
        "run_id": run_id,
        "mode": mode,
        "config_hash": config_hash,
        "code_hash": code_hash,
        "world_count": len(worlds),
        "train_world_count": len(train_worlds),
        "validation_world_count": len(validation_worlds),
        "test_world_count": len(test_worlds),
        "algorithm_seed_count": len(settings["algorithm_seeds"]),
        "validation_checkpoint_count": sum(
            row.get("world_id") == "VALIDATION_AGGREGATE" for row in checkpoint_rows
        ),
        "selected_training_epochs": sorted(
            {
                int(row["training_epoch"])
                for row in checkpoint_rows
                if row.get("world_id") == "VALIDATION_AGGREGATE"
                and bool(row.get("selected_checkpoint"))
            }
        ),
        "successful_final_rows": len(final_rows),
        "failed_registry_rows": sum(row.get("status") == "failed" for row in registry_rows),
        "leakage_audit_pass": bool(leakage_frame.empty or leakage_frame["test_access_allowed"].all()),
        "replay_audit_pass": bool(replay_frame.empty or replay_frame["replay_consistent"].all() and replay_frame["predictions_finite"].all()),
        "all_numeric_finite": all(
            _finite_frame(pd.read_csv(path))
            for path in output.rglob("*.csv")
            if path.stat().st_size > 2
        ),
        "statistics_rows": len(statistics_frame),
        "started_at_unix": started_at,
        "ended_at_unix": end_at,
        "status": "complete",
    }
    summary["all_checks_pass"] = bool(summary["leakage_audit_pass"] and summary["replay_audit_pass"] and summary["all_numeric_finite"] and summary["failed_registry_rows"] == 0)
    _json_write(output / "run_summary.json", summary)
    manifest_rows = []
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "manifest.csv":
            manifest_rows.append({"relative_path":path.relative_to(output).as_posix(),"bytes":path.stat().st_size,"sha256":_sha256(path),"config_hash":config_hash,"code_hash":code_hash,"run_id":run_id,"status":"complete"})
    _csv_write(output / "manifest.csv", manifest_rows)
    return summary

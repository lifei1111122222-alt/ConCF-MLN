"""Deterministic analyses derived from the current experiment ledger."""

from __future__ import annotations

import hashlib
import json
import numpy as np
import pandas as pd


REPORT_METRICS = ("ood_auprc", "ood_log_loss", "rule_f1", "rule_count")
COMPARATORS = ("Greedy", "Beam", "Random", "Best-first", "Learned-ranker")
NUMERIC_FACTORS = (
    "true_rule_count",
    "candidate_count",
    "valid_distractor_ratio",
    "redundancy",
    "alternative_rule_rate",
    "interaction_strength",
    "drift_severity",
    "relation_sparsity",
    "missingness_rate",
    "label_noise",
    "covariate_shift",
    "concept_shift",
    "structural_shift",
    "node_count",
    "refit_budget",
)
INTERACTIONS = (
    ("candidate_count", "valid_distractor_ratio"),
    ("redundancy", "interaction_strength"),
    ("drift_severity", "concept_shift"),
    ("missingness_rate", "label_noise"),
    ("true_rule_count", "refit_budget"),
)


def _seed(label: str) -> int:
    return int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:8], "little")


def _bootstrap_mean(values: np.ndarray, label: str, repeats: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(_seed(label))
    samples = values[rng.integers(0, len(values), size=(repeats, len(values)))].mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def _world_means(final: pd.DataFrame) -> pd.DataFrame:
    return (
        final.groupby(["world_id", "difficulty", "method"], as_index=False)[
            list(REPORT_METRICS)
        ]
        .mean()
        .sort_values(["difficulty", "world_id", "method"])
        .reset_index(drop=True)
    )


def build_method_summary(final: pd.DataFrame) -> pd.DataFrame:
    world_means = _world_means(final)
    rows: list[dict[str, object]] = []
    groups = [
        (difficulty, world_means[world_means["difficulty"].eq(difficulty)])
        for difficulty in sorted(world_means["difficulty"].unique())
    ]
    groups.append(("All", world_means))
    for difficulty, subset in groups:
        for method in sorted(subset["method"].unique()):
            method_rows = subset[subset["method"].eq(method)]
            nested = final[
                final["method"].eq(method)
                & (
                    final["difficulty"].eq(difficulty)
                    if difficulty != "All"
                    else pd.Series(True, index=final.index)
                )
            ]
            for metric in REPORT_METRICS:
                values = method_rows[metric].to_numpy(float)
                lower, upper = _bootstrap_mean(
                    values, f"method-summary::{difficulty}::{method}::{metric}"
                )
                rows.append(
                    {
                        "difficulty": difficulty,
                        "method": method,
                        "metric": metric,
                        "independent_world_count": int(len(values)),
                        "nested_seed_row_count": int(len(nested)),
                        "mean": float(values.mean()),
                        "standard_deviation_across_worlds": float(
                            values.std(ddof=1) if len(values) > 1 else 0.0
                        ),
                        "bootstrap_lower": lower,
                        "bootstrap_upper": upper,
                        "bootstrap_repeats": 2000,
                        "inference_unit": "independent_relational_world",
                    }
                )
    return pd.DataFrame(rows)


def build_counterexample_summary(final: pd.DataFrame, worlds: pd.DataFrame) -> pd.DataFrame:
    factors = worlds[["world_id", "counterexample_type", "world_split"]]
    data = _world_means(final).merge(factors, on="world_id", how="left", validate="many_to_one")
    data = data[data["world_split"].eq("test")]
    rows: list[dict[str, object]] = []
    for (challenge, method), group in data.groupby(
        ["counterexample_type", "method"], sort=True
    ):
        for metric in REPORT_METRICS:
            values = group[metric].to_numpy(float)
            lower, upper = _bootstrap_mean(
                values, f"counterexample::{challenge}::{method}::{metric}"
            )
            rows.append(
                {
                    "counterexample_type": challenge,
                    "method": method,
                    "metric": metric,
                    "independent_world_count": int(len(values)),
                    "mean": float(values.mean()),
                    "bootstrap_lower": lower,
                    "bootstrap_upper": upper,
                    "bootstrap_repeats": 2000,
                    "inference_unit": "independent_relational_world",
                }
            )
    return pd.DataFrame(rows)


def _improvement(core: np.ndarray, comparator: np.ndarray, metric: str) -> np.ndarray:
    if metric in {"ood_log_loss", "rule_count"}:
        return comparator - core
    return core - comparator


def _standardize(values: np.ndarray) -> np.ndarray:
    scale = float(values.std(ddof=0))
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError("Factor has no usable variation")
    return (values - values.mean()) / scale


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    denominator = float(x @ x)
    if denominator <= 1e-12:
        raise ValueError("Degenerate resampled factor")
    return float(x @ (y - y.mean()) / denominator)


def _bootstrap_slope(
    x: np.ndarray,
    y: np.ndarray,
    *,
    label: str,
    repeats: int = 2000,
) -> tuple[float, float]:
    rng = np.random.default_rng(_seed(label))
    values: list[float] = []
    for indices in rng.integers(0, len(y), size=(repeats, len(y))):
        sampled_x = x[indices]
        if sampled_x.std(ddof=0) <= 1e-12:
            continue
        values.append(_slope(_standardize(sampled_x), y[indices]))
    if not values:
        raise ValueError("All factor bootstrap samples were degenerate")
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def _interaction_coefficient(x1: np.ndarray, x2: np.ndarray, y: np.ndarray) -> float:
    design = np.column_stack([np.ones(len(y)), x1, x2, x1 * x2])
    coefficients, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank < design.shape[1]:
        raise ValueError("Degenerate interaction design")
    return float(coefficients[-1])


def _bootstrap_interaction(
    x1: np.ndarray,
    x2: np.ndarray,
    y: np.ndarray,
    *,
    label: str,
    repeats: int = 2000,
) -> tuple[float, float]:
    rng = np.random.default_rng(_seed(label))
    values: list[float] = []
    for indices in rng.integers(0, len(y), size=(repeats, len(y))):
        try:
            values.append(
                _interaction_coefficient(x1[indices], x2[indices], y[indices])
            )
        except ValueError:
            continue
    if not values:
        raise ValueError("All interaction bootstrap samples were degenerate")
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def build_factor_effects(final: pd.DataFrame, worlds: pd.DataFrame) -> pd.DataFrame:
    world_means = _world_means(final)
    factors = worlds[worlds["world_split"].eq("test")][
        ["world_id", *NUMERIC_FACTORS]
    ]
    core = world_means[world_means["method"].eq("ConCF-MLN-Core")].merge(
        factors, on="world_id", how="inner", validate="one_to_one"
    )
    rows: list[dict[str, object]] = []
    for comparator in COMPARATORS:
        comparison = world_means[world_means["method"].eq(comparator)][
            ["world_id", *REPORT_METRICS]
        ]
        merged = core.merge(
            comparison,
            on="world_id",
            suffixes=("_core", "_comparator"),
            validate="one_to_one",
        )
        for metric in REPORT_METRICS:
            outcome = _improvement(
                merged[f"{metric}_core"].to_numpy(float),
                merged[f"{metric}_comparator"].to_numpy(float),
                metric,
            )
            for factor in NUMERIC_FACTORS:
                try:
                    x = _standardize(merged[factor].to_numpy(float))
                    coefficient = _slope(x, outcome)
                    lower, upper = _bootstrap_slope(
                        x,
                        outcome,
                        label=f"main::{comparator}::{metric}::{factor}",
                    )
                    fit_status = "estimated"
                except ValueError:
                    coefficient = lower = upper = 0.0
                    fit_status = "insufficient_variation"
                rows.append(
                    {
                        "effect_type": "main",
                        "factor": factor,
                        "second_factor": "none",
                        "comparator": comparator,
                        "metric": metric,
                        "coefficient_on_improvement": coefficient,
                        "bootstrap_lower": lower,
                        "bootstrap_upper": upper,
                        "independent_world_count": int(len(merged)),
                        "bootstrap_repeats": 2000,
                        "analysis_tier": "exploratory_random_factor_sensitivity",
                        "fit_status": fit_status,
                    }
                )
            for first, second in INTERACTIONS:
                try:
                    x1 = _standardize(merged[first].to_numpy(float))
                    x2 = _standardize(merged[second].to_numpy(float))
                    coefficient = _interaction_coefficient(x1, x2, outcome)
                    lower, upper = _bootstrap_interaction(
                        x1,
                        x2,
                        outcome,
                        label=f"interaction::{comparator}::{metric}::{first}::{second}",
                    )
                    fit_status = "estimated"
                except ValueError:
                    coefficient = lower = upper = 0.0
                    fit_status = "insufficient_variation"
                rows.append(
                    {
                        "effect_type": "interaction",
                        "factor": first,
                        "second_factor": second,
                        "comparator": comparator,
                        "metric": metric,
                        "coefficient_on_improvement": coefficient,
                        "bootstrap_lower": lower,
                        "bootstrap_upper": upper,
                        "independent_world_count": int(len(merged)),
                        "bootstrap_repeats": 2000,
                        "analysis_tier": "exploratory_random_factor_sensitivity",
                        "fit_status": fit_status,
                    }
                )
    return pd.DataFrame(rows)


def build_grounding_summary(fits: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (difficulty, method, role), group in fits.groupby(
        ["difficulty", "method", "evaluation_role"], sort=True
    ):
        rows.append(
            {
                "difficulty": difficulty,
                "method": method,
                "evaluation_role": role,
                "fit_count": int(len(group)),
                "convergence_rate": float(group["converged"].astype(bool).mean()),
                "mean_grounding_count": float(group["grounding_count"].mean()),
                "maximum_grounding_count": int(group["grounding_count"].max()),
                "mean_pseudolikelihood_rows": float(group["pseudo_likelihood_rows"].mean()),
                "mean_fit_seconds": float(group["fit_seconds"].mean()),
                "mean_inference_seconds": float(group["inference_seconds"].mean()),
            }
        )
    return pd.DataFrame(rows)


def prediction_fingerprints(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    keys = ["world_id", "method", "seed"]
    for key, group in predictions.groupby(keys, sort=True):
        ordered = group.sort_values(["network_id", "environment", "atom_index"])
        payload = ordered[
            ["network_id", "environment", "atom_index", "label", "probability"]
        ].to_csv(index=False).encode("utf-8")
        rows.append(
            {
                "world_id": key[0],
                "method": key[1],
                "seed": int(key[2]),
                "prediction_hash": hashlib.sha256(payload).hexdigest(),
                "prediction_row_count": int(len(ordered)),
                "all_probabilities_finite": bool(
                    np.isfinite(ordered["probability"].to_numpy(float)).all()
                ),
            }
        )
    return pd.DataFrame(rows)


def build_prediction_reuse_audit(
    final: pd.DataFrame, fingerprints: pd.DataFrame
) -> pd.DataFrame:
    structures = final[["world_id", "method", "seed", "structure_hash"]]
    data = fingerprints.merge(
        structures,
        on=["world_id", "method", "seed"],
        how="left",
        validate="one_to_one",
    )
    rows: list[dict[str, object]] = []
    for (world_id, seed, prediction_hash), group in data.groupby(
        ["world_id", "seed", "prediction_hash"], sort=True
    ):
        methods = sorted(group["method"].astype(str).tolist())
        method_count = len(set(methods))
        structure_count = int(group["structure_hash"].nunique())
        rows.append(
            {
                "world_id": world_id,
                "seed": int(seed),
                "prediction_hash": prediction_hash,
                "method_count": method_count,
                "methods": json.dumps(methods),
                "structure_hash_count": structure_count,
                "duplicate_prediction": method_count > 1,
                "same_structure_when_duplicated": bool(
                    method_count == 1 or structure_count == 1
                ),
            }
        )
    return pd.DataFrame(rows)


def build_seed_variation_audit(
    final: pd.DataFrame,
    actor_steps: pd.DataFrame,
    fingerprints: pd.DataFrame,
) -> pd.DataFrame:
    core = final[final["method"].eq("ConCF-MLN-Core")]
    core_fingerprints = fingerprints[
        fingerprints["method"].eq("ConCF-MLN-Core")
    ]
    trajectory_rows: list[dict[str, object]] = []
    actor = actor_steps[actor_steps["variant"].eq("Core")]
    for (world_id, seed), group in actor.groupby(["world_id", "seed"], sort=True):
        ordered = group.sort_values(["episode_index", "step"])
        sequence = ordered["action_id"].astype(str).tolist()
        trajectory_rows.append(
            {
                "world_id": world_id,
                "seed": int(seed),
                "trajectory_hash": hashlib.sha256(
                    json.dumps(sequence, separators=(",", ":")).encode("utf-8")
                ).hexdigest(),
            }
        )
    trajectories = pd.DataFrame(
        trajectory_rows, columns=["world_id", "seed", "trajectory_hash"]
    )
    rows: list[dict[str, object]] = []
    for world_id, group in core.groupby("world_id", sort=True):
        world_trajectories = trajectories[trajectories["world_id"].eq(world_id)]
        world_predictions = core_fingerprints[
            core_fingerprints["world_id"].eq(world_id)
        ]
        structure_count = int(group["structure_hash"].nunique())
        trajectory_count = int(world_trajectories["trajectory_hash"].nunique())
        prediction_count = int(world_predictions["prediction_hash"].nunique())
        rows.append(
            {
                "world_id": world_id,
                "difficulty": group["difficulty"].iloc[0],
                "seed_count": int(group["seed"].nunique()),
                "unique_structure_count": structure_count,
                "unique_action_trajectory_count": trajectory_count,
                "unique_prediction_count": prediction_count,
                "any_seed_variation": bool(
                    max(structure_count, trajectory_count, prediction_count) > 1
                ),
            }
        )
    return pd.DataFrame(rows)

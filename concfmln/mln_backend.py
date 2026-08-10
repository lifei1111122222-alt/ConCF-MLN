"""Finite grounded Markov Logic Network learning and inference.

The backend represents each first-order formula by its grounded clauses.  A
finite possible world receives one feature per formula: the number of its
satisfied groundings.  Weights are fitted with regularized conditional
pseudo-likelihood, and marginals are computed by exact enumeration or Gibbs
sampling.  No independent rule-feature classifier is used here.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class GroundClause:
    """A disjunction of signed binary target atoms."""

    atom_indices: tuple[int, ...]
    positive: tuple[bool, ...]

    def __post_init__(self) -> None:
        if not self.atom_indices:
            raise ValueError("A grounded clause must contain a target literal")
        if len(self.atom_indices) != len(self.positive):
            raise ValueError("Grounded clause indices and signs have different lengths")
        if min(self.atom_indices) < 0:
            raise ValueError("Grounded atom indices must be non-negative")


@dataclass(frozen=True)
class GroundedNetwork:
    """One finite relational example with labels and formula groundings."""

    network_id: str
    labels: np.ndarray
    clauses_by_rule: dict[str, tuple[GroundClause, ...]]

    def __post_init__(self) -> None:
        labels = np.asarray(self.labels)
        if labels.ndim != 1 or labels.size == 0:
            raise ValueError("GroundedNetwork labels must be a non-empty vector")
        if not np.isin(labels, (0, 1)).all():
            raise ValueError("GroundedNetwork labels must be binary")
        atom_count = int(labels.size)
        for clauses in self.clauses_by_rule.values():
            for clause in clauses:
                if max(clause.atom_indices) >= atom_count:
                    raise ValueError("Grounded clause refers to an unknown target atom")

    @property
    def atom_count(self) -> int:
        return int(np.asarray(self.labels).size)


@dataclass(frozen=True)
class MLNFitConfig:
    regularization_strength: float = 0.05
    max_iterations: int = 150
    convergence_tolerance: float = 1e-7
    exact_inference_max_atoms: int = 12
    gibbs_burn_in: int = 80
    gibbs_samples: int = 160
    gibbs_thinning: int = 2

    def __post_init__(self) -> None:
        if self.regularization_strength < 0.0:
            raise ValueError("regularization_strength must be non-negative")
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be positive")
        if self.convergence_tolerance <= 0.0:
            raise ValueError("convergence_tolerance must be positive")
        if self.exact_inference_max_atoms < 1:
            raise ValueError("exact_inference_max_atoms must be positive")
        if self.gibbs_burn_in < 0 or self.gibbs_samples <= 0 or self.gibbs_thinning <= 0:
            raise ValueError("Invalid Gibbs sampling configuration")


@dataclass(frozen=True)
class MLNFitResult:
    rule_ids: tuple[str, ...]
    weights: np.ndarray
    converged: bool
    optimizer_success: bool
    optimizer_message: str
    iterations: int
    objective: float
    gradient_norm: float
    pseudo_likelihood_rows: int
    grounding_count: int
    fit_seconds: float
    backend: str = "native_grounded_mln_pseudolikelihood"
    optimizer: str = "scipy_L-BFGS-B"

    def weight_map(self) -> dict[str, float]:
        return {rule_id: float(value) for rule_id, value in zip(self.rule_ids, self.weights)}


@dataclass(frozen=True)
class InferenceResult:
    network_id: str
    probabilities: np.ndarray
    algorithm: str
    state_count: int
    samples: int
    finite: bool
    inference_seconds: float


def bias_groundings(atom_count: int) -> tuple[GroundClause, ...]:
    """Return the standard MLN bias formula ``Target(x)`` groundings."""

    if atom_count <= 0:
        raise ValueError("atom_count must be positive")
    return tuple(GroundClause((index,), (True,)) for index in range(atom_count))


def clause_satisfied(clause: GroundClause, assignment: np.ndarray) -> bool:
    values = np.asarray(assignment, dtype=np.int8)[np.asarray(clause.atom_indices, dtype=int)]
    signs = np.asarray(clause.positive, dtype=bool)
    return bool(np.any(np.where(signs, values == 1, values == 0)))


def formula_feature(clauses: Iterable[GroundClause], assignment: np.ndarray) -> float:
    return float(sum(clause_satisfied(clause, assignment) for clause in clauses))


def feature_vector(
    network: GroundedNetwork,
    assignment: np.ndarray,
    rule_ids: Sequence[str],
) -> np.ndarray:
    assignment = np.asarray(assignment, dtype=np.int8)
    if assignment.shape != np.asarray(network.labels).shape:
        raise ValueError("Assignment shape does not match the grounded network")
    return np.asarray(
        [formula_feature(network.clauses_by_rule[rule_id], assignment) for rule_id in rule_ids],
        dtype=np.float64,
    )


def feature_matrix(
    network: GroundedNetwork,
    assignments: np.ndarray,
    rule_ids: Sequence[str],
) -> np.ndarray:
    """Vectorized formula counts for a batch of finite possible worlds."""

    assignments = np.asarray(assignments, dtype=np.int8)
    if assignments.ndim != 2 or assignments.shape[1] != network.atom_count:
        raise ValueError("assignments must have shape [state, atom]")
    matrix = np.zeros((len(assignments), len(rule_ids)), dtype=np.float64)
    for rule_index, rule_id in enumerate(rule_ids):
        for clause in network.clauses_by_rule[rule_id]:
            satisfied = np.zeros(len(assignments), dtype=bool)
            for atom_index, positive in zip(clause.atom_indices, clause.positive):
                satisfied |= assignments[:, atom_index] == int(positive)
            matrix[:, rule_index] += satisfied
    return matrix


def conditional_feature_deltas(
    network: GroundedNetwork,
    assignment: np.ndarray,
    rule_ids: Sequence[str],
) -> np.ndarray:
    """Compute feature differences ``f(Y_i=1)-f(Y_i=0)`` for each atom."""

    assignment = np.asarray(assignment, dtype=np.int8).copy()
    deltas = np.empty((network.atom_count, len(rule_ids)), dtype=np.float64)
    for atom_index in range(network.atom_count):
        assignment[atom_index] = 1
        positive = feature_vector(network, assignment, rule_ids)
        assignment[atom_index] = 0
        negative = feature_vector(network, assignment, rule_ids)
        deltas[atom_index] = positive - negative
        assignment[atom_index] = int(np.asarray(network.labels)[atom_index])
    return deltas


def pseudolikelihood_design(
    networks: Sequence[GroundedNetwork],
    rule_ids: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    if not networks:
        raise ValueError("At least one grounded network is required")
    if not rule_ids:
        raise ValueError("At least one formula is required")
    matrices = [conditional_feature_deltas(network, network.labels, rule_ids) for network in networks]
    labels = [np.asarray(network.labels, dtype=np.float64) for network in networks]
    return np.vstack(matrices), np.concatenate(labels)


def pseudolikelihood_objective_and_gradient(
    weights: np.ndarray,
    design: np.ndarray,
    labels: np.ndarray,
    regularization_strength: float,
) -> tuple[float, np.ndarray]:
    weights = np.asarray(weights, dtype=np.float64)
    logits = np.asarray(design, dtype=np.float64) @ weights
    per_row = np.logaddexp(0.0, logits) - np.asarray(labels, dtype=np.float64) * logits
    objective = float(per_row.mean() + 0.5 * regularization_strength * np.dot(weights, weights))
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
    gradient = (
        np.asarray(design, dtype=np.float64).T @ (probabilities - labels) / max(1, len(labels))
        + regularization_strength * weights
    )
    return objective, np.asarray(gradient, dtype=np.float64)


def fit_mln_pseudolikelihood(
    networks: Sequence[GroundedNetwork],
    rule_ids: Sequence[str],
    config: MLNFitConfig,
    *,
    initial_weights: np.ndarray | None = None,
) -> MLNFitResult:
    """Fit one shared MLN weight vector from grounded conditional likelihoods."""

    started = time.perf_counter()
    rule_ids = tuple(str(rule_id) for rule_id in rule_ids)
    for network in networks:
        missing = [rule_id for rule_id in rule_ids if rule_id not in network.clauses_by_rule]
        if missing:
            raise KeyError(f"Network {network.network_id} lacks formula groundings: {missing}")
    design, labels = pseudolikelihood_design(networks, rule_ids)
    initial = (
        np.zeros(len(rule_ids), dtype=np.float64)
        if initial_weights is None
        else np.asarray(initial_weights, dtype=np.float64).copy()
    )
    if initial.shape != (len(rule_ids),):
        raise ValueError("initial_weights has the wrong shape")

    def objective(value: np.ndarray) -> tuple[float, np.ndarray]:
        return pseudolikelihood_objective_and_gradient(
            value,
            design,
            labels,
            config.regularization_strength,
        )

    result = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        jac=True,
        options={
            "maxiter": int(config.max_iterations),
            "ftol": float(config.convergence_tolerance),
            "gtol": float(config.convergence_tolerance),
            "maxls": 40,
        },
    )
    weights = np.asarray(result.x, dtype=np.float64)
    final_objective, final_gradient = objective(weights)
    gradient_norm = float(np.linalg.norm(final_gradient, ord=2))
    finite = bool(
        np.isfinite(weights).all()
        and math.isfinite(final_objective)
        and math.isfinite(gradient_norm)
    )
    converged = bool(finite and (result.success or gradient_norm <= 10.0 * config.convergence_tolerance))
    return MLNFitResult(
        rule_ids=rule_ids,
        weights=weights,
        converged=converged,
        optimizer_success=bool(result.success),
        optimizer_message=str(result.message),
        iterations=int(getattr(result, "nit", 0)),
        objective=float(final_objective),
        gradient_norm=gradient_norm,
        pseudo_likelihood_rows=int(len(labels)),
        grounding_count=int(
            sum(len(network.clauses_by_rule[rule_id]) for network in networks for rule_id in rule_ids)
        ),
        fit_seconds=float(time.perf_counter() - started),
    )


def world_energy(
    network: GroundedNetwork,
    assignment: np.ndarray,
    fit: MLNFitResult,
) -> float:
    return float(np.dot(fit.weights, feature_vector(network, assignment, fit.rule_ids)))


def exact_marginals(network: GroundedNetwork, fit: MLNFitResult) -> InferenceResult:
    started = time.perf_counter()
    atom_count = network.atom_count
    state_count = 1 << atom_count
    bit_positions = np.arange(atom_count, dtype=np.uint64)
    states = (
        (np.arange(state_count, dtype=np.uint64)[:, None] >> bit_positions) & np.uint64(1)
    ).astype(np.int8)
    energies = feature_matrix(network, states, fit.rule_ids) @ fit.weights
    shifted = energies - float(np.max(energies))
    masses = np.exp(shifted)
    normalizer = float(masses.sum())
    probabilities = (masses[:, None] * states).sum(axis=0) / normalizer
    return InferenceResult(
        network_id=network.network_id,
        probabilities=np.asarray(probabilities, dtype=np.float64),
        algorithm="exact_enumeration",
        state_count=state_count,
        samples=state_count,
        finite=bool(np.isfinite(probabilities).all() and normalizer > 0.0),
        inference_seconds=float(time.perf_counter() - started),
    )


def sample_exact_assignment(
    network: GroundedNetwork,
    fit: MLNFitResult,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw one joint possible world from the exact finite MLN distribution."""

    atom_count = network.atom_count
    state_count = 1 << atom_count
    bit_positions = np.arange(atom_count, dtype=np.uint64)
    states = (
        (np.arange(state_count, dtype=np.uint64)[:, None] >> bit_positions) & np.uint64(1)
    ).astype(np.int8)
    energies = feature_matrix(network, states, fit.rule_ids) @ fit.weights
    masses = np.exp(energies - float(np.max(energies)))
    probabilities = masses / float(masses.sum())
    return states[int(rng.choice(state_count, p=probabilities))].copy()


def gibbs_marginals(
    network: GroundedNetwork,
    fit: MLNFitResult,
    config: MLNFitConfig,
    rng: np.random.Generator,
) -> InferenceResult:
    started = time.perf_counter()
    assignment = rng.integers(0, 2, size=network.atom_count, dtype=np.int8)
    collected = np.zeros(network.atom_count, dtype=np.float64)
    kept = 0
    total_sweeps = config.gibbs_burn_in + config.gibbs_samples * config.gibbs_thinning
    for sweep in range(total_sweeps):
        for atom_index in rng.permutation(network.atom_count):
            assignment[atom_index] = 1
            positive = world_energy(network, assignment, fit)
            assignment[atom_index] = 0
            negative = world_energy(network, assignment, fit)
            probability = 1.0 / (1.0 + math.exp(-float(np.clip(positive - negative, -40.0, 40.0))))
            assignment[atom_index] = int(rng.random() < probability)
        if sweep >= config.gibbs_burn_in and (sweep - config.gibbs_burn_in) % config.gibbs_thinning == 0:
            collected += assignment
            kept += 1
    probabilities = collected / max(1, kept)
    return InferenceResult(
        network_id=network.network_id,
        probabilities=np.asarray(probabilities, dtype=np.float64),
        algorithm="gibbs_sampling",
        state_count=0,
        samples=int(kept),
        finite=bool(np.isfinite(probabilities).all()),
        inference_seconds=float(time.perf_counter() - started),
    )


def infer_marginals(
    network: GroundedNetwork,
    fit: MLNFitResult,
    config: MLNFitConfig,
    *,
    rng: np.random.Generator,
    force_algorithm: str | None = None,
) -> InferenceResult:
    algorithm = force_algorithm or (
        "exact" if network.atom_count <= config.exact_inference_max_atoms else "gibbs"
    )
    if algorithm == "exact":
        return exact_marginals(network, fit)
    if algorithm == "gibbs":
        return gibbs_marginals(network, fit, config, rng)
    raise ValueError(f"Unknown inference algorithm: {algorithm}")


def predict_networks(
    networks: Sequence[GroundedNetwork],
    fit: MLNFitResult,
    config: MLNFitConfig,
    *,
    seed: int,
    force_algorithm: str | None = None,
) -> list[InferenceResult]:
    seed_sequence = np.random.SeedSequence(int(seed))
    children = seed_sequence.spawn(len(networks))
    return [
        infer_marginals(
            network,
            fit,
            config,
            rng=np.random.default_rng(child),
            force_algorithm=force_algorithm,
        )
        for network, child in zip(networks, children)
    ]


def finite_difference_gradient(
    weights: np.ndarray,
    design: np.ndarray,
    labels: np.ndarray,
    regularization_strength: float,
    *,
    epsilon: float = 1e-6,
) -> np.ndarray:
    """Numerical gradient used by backend validation tests."""

    weights = np.asarray(weights, dtype=np.float64)
    result = np.empty_like(weights)
    for index in range(len(weights)):
        positive = weights.copy()
        negative = weights.copy()
        positive[index] += epsilon
        negative[index] -= epsilon
        high, _ = pseudolikelihood_objective_and_gradient(
            positive, design, labels, regularization_strength
        )
        low, _ = pseudolikelihood_objective_and_gradient(
            negative, design, labels, regularization_strength
        )
        result[index] = (high - low) / (2.0 * epsilon)
    return result

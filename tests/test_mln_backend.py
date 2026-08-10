from pathlib import Path

import numpy as np

from concfmln.mln_backend import (
    GroundClause,
    GroundedNetwork,
    MLNFitConfig,
    MLNFitResult,
    bias_groundings,
    conditional_feature_deltas,
    exact_marginals,
    finite_difference_gradient,
    fit_mln_pseudolikelihood,
    pseudolikelihood_design,
    pseudolikelihood_objective_and_gradient,
    world_energy,
)


def _manual_fit(rule_ids: tuple[str, ...], weights: list[float]) -> MLNFitResult:
    return MLNFitResult(
        rule_ids=rule_ids,
        weights=np.asarray(weights, dtype=float),
        converged=True,
        optimizer_success=True,
        optimizer_message="manual test fixture",
        iterations=0,
        objective=0.0,
        gradient_norm=0.0,
        pseudo_likelihood_rows=0,
        grounding_count=0,
        fit_seconds=0.0,
    )


def test_exact_inference_uses_coupled_ground_clauses() -> None:
    network = GroundedNetwork(
        network_id="coupled",
        labels=np.asarray([0, 0], dtype=np.int8),
        clauses_by_rule={
            "BIAS": bias_groundings(2),
            "EQUAL": (
                GroundClause((0, 1), (False, True)),
                GroundClause((0, 1), (True, False)),
            ),
        },
    )
    fit = _manual_fit(("BIAS", "EQUAL"), [0.0, 1.5])
    inference = exact_marginals(network, fit)
    assert inference.algorithm == "exact_enumeration"
    assert inference.state_count == 4
    assert np.allclose(inference.probabilities, [0.5, 0.5], atol=1e-12)
    equal_energy = world_energy(network, np.asarray([1, 1]), fit)
    unequal_energy = world_energy(network, np.asarray([1, 0]), fit)
    assert equal_energy > unequal_energy


def test_conditional_delta_matches_energy_difference() -> None:
    network = GroundedNetwork(
        network_id="conditional",
        labels=np.asarray([1, 1], dtype=np.int8),
        clauses_by_rule={
            "BIAS": bias_groundings(2),
            "PROP": (GroundClause((1, 0), (False, True)),),
        },
    )
    fit = _manual_fit(("BIAS", "PROP"), [-0.2, 1.3])
    deltas = conditional_feature_deltas(network, network.labels, fit.rule_ids)
    assignment = network.labels.copy()
    assignment[0] = 1
    high = world_energy(network, assignment, fit)
    assignment[0] = 0
    low = world_energy(network, assignment, fit)
    assert np.isclose(float(deltas[0] @ fit.weights), high - low)


def test_pseudolikelihood_gradient_matches_finite_difference() -> None:
    networks = [
        GroundedNetwork(
            network_id=f"n{index}",
            labels=np.asarray(labels, dtype=np.int8),
            clauses_by_rule={
                "BIAS": bias_groundings(2),
                "PROP": (GroundClause((1, 0), (False, True)),),
            },
        )
        for index, labels in enumerate(([0, 0], [1, 1], [1, 0], [0, 1]))
    ]
    design, labels = pseudolikelihood_design(networks, ("BIAS", "PROP"))
    weights = np.asarray([0.17, -0.31], dtype=float)
    _, analytic = pseudolikelihood_objective_and_gradient(weights, design, labels, 0.05)
    numeric = finite_difference_gradient(weights, design, labels, 0.05)
    assert np.allclose(analytic, numeric, atol=1e-6, rtol=1e-5)


def test_pseudolikelihood_fit_is_finite_and_records_groundings() -> None:
    networks = []
    for index in range(12):
        labels = np.asarray([index % 2, index % 2], dtype=np.int8)
        networks.append(
            GroundedNetwork(
                network_id=f"train-{index}",
                labels=labels,
                clauses_by_rule={
                    "BIAS": bias_groundings(2),
                    "PROP": (GroundClause((1, 0), (False, True)),),
                },
            )
        )
    fit = fit_mln_pseudolikelihood(
        networks,
        ("BIAS", "PROP"),
        MLNFitConfig(max_iterations=100),
    )
    assert fit.converged
    assert np.isfinite(fit.weights).all()
    assert np.isfinite([fit.objective, fit.gradient_norm]).all()
    assert fit.pseudo_likelihood_rows == 24
    assert fit.grounding_count == 36
    assert fit.backend == "native_grounded_mln_pseudolikelihood"


def test_backend_does_not_import_sklearn_logistic_regression() -> None:
    source = (Path(__file__).parents[1] / "concfmln" / "mln_backend.py").read_text(
        encoding="utf-8"
    )
    assert "LogisticRegression" not in source
    assert "sklearn.linear_model" not in source

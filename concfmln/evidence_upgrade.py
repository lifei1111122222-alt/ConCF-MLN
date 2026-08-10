"""Pre-registered temporal and mechanism evidence extension for ConCF-MLN.

The original ledger remains intact.  This module writes a separate,
content-addressed ``raw_data/evidence_upgrade`` ledger for evidence that was
added in response to the review: chronological relational shift, stronger
in-repository baselines, source-pool ablations, conditional-removal controls,
and measured search cost.  It never uses frozen test labels to select target
relations, candidates, policies, checkpoints, thresholds, or structures.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import shutil
import time
import tracemalloc
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import yaml

from .mln_backend import MLNFitConfig
from .real_tasks import (
    QueryExample,
    ROBUST_ENVIRONMENTS,
    _body_graph,
    _body_relations,
    _candidate_rules,
    _make_networks,
    _perturb_network,
    _world_factors,
)
from .rigorous_actor_critic import (
    ActorCriticConfig,
    SearchResult,
    evaluate_actor_critic_policy,
    train_actor_critic,
)
from .rigorous_baselines import (
    BaselineConfig,
    NeuralActionRanker,
    run_baseline_search,
    train_action_ranker,
    train_neural_action_ranker,
)
from .rigorous_necessity import ConditionalNecessityConfig, evaluate_conditional_removal
from .rigorous_search import (
    ObjectiveConfig,
    StructureEvaluation,
    StructureEvaluator,
    canonical_structure,
    enumerate_legal_actions,
    structure_hash,
)
from .rigorous_world import (
    DATA_ROLES,
    DataAccessGuard,
    GroundedNetwork,
    RigorousWorld,
    RuleTemplate,
    ground_network,
    stable_hash,
)


CORE_METHOD = "ConCF-MLN-Core"
UNMASKED_METHOD = "ConCF-MLN-No-Hard-Mask"
NO_MEMORY_METHOD = "ConCF-MLN-No-Memory"
LEAKY_POLICY_METHOD = "ConCF-MLN-Dval-as-Policy-Diagnostic"
CR_METHOD = "ConCF-MLN-Conditional-Removal"
PRUNING_METHODS = (
    CR_METHOD,
    "Magnitude-pruning",
    "Grounding-frequency-pruning",
    "Random-pruning",
)
PRIMARY_COMPARATORS = (
    "Greedy",
    "Beam",
    "Support-rule-miner",
    "Neural-rule-ranker",
    UNMASKED_METHOD,
    NO_MEMORY_METHOD,
)
SOURCE_LABELS = {
    "fixed": "Fixed pool",
    "template": "Template generator",
    "miner": "Rule-miner export adapter",
    "language_model": "Language-model JSON adapter",
}


@dataclass(frozen=True)
class TemporalSource:
    dataset: str
    train_url: str
    test_url: str
    stat_url: str


@dataclass(frozen=True)
class TemporalBundle:
    world: RigorousWorld
    dataset: str
    task_id: str
    target_relation_id: int
    query_metadata: Mapping[str, tuple[Mapping[str, Any], ...]]
    source_metadata: Mapping[str, Any]


@dataclass(frozen=True)
class ResourceMeasurement:
    wall_clock_seconds: float
    peak_python_bytes: int
    peak_cuda_bytes: int


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(list(rows))
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _module_hash(project_root: Path) -> str:
    files = (
        project_root / "concfmln" / "evidence_upgrade.py",
        project_root / "concfmln" / "real_tasks.py",
        project_root / "concfmln" / "rigorous_actor_critic.py",
        project_root / "concfmln" / "rigorous_baselines.py",
        project_root / "concfmln" / "rigorous_necessity.py",
        project_root / "concfmln" / "rigorous_search.py",
        project_root / "concfmln" / "rigorous_world.py",
        project_root / "concfmln" / "mln_backend.py",
        project_root / "concfmln" / "interface_audit.py",
        project_root / "concfmln" / "evidence_shards.py",
    )
    return stable_hash({path.name: _sha256(path) for path in files})


def _measure(call: Callable[[], Any]) -> tuple[Any, ResourceMeasurement]:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    tracemalloc.start()
    started = time.perf_counter()
    try:
        result = call()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, ResourceMeasurement(
        wall_clock_seconds=float(time.perf_counter() - started),
        peak_python_bytes=int(peak),
        peak_cuda_bytes=(
            int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
        ),
    )


def _all_present_numeric_values_finite(frame: pd.DataFrame) -> bool:
    """Treat schema-level missing cells as non-applicable, not numeric failures."""

    for column in frame.select_dtypes(include=[np.number]).columns:
        values = frame[column].dropna().to_numpy(dtype=float)
        if values.size and not np.isfinite(values).all():
            return False
    return True


def load_upgrade_settings(config_path: str | Path) -> dict[str, Any]:
    payload = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("config.yaml must contain a mapping")
    settings = dict(payload.get("evidence_upgrade", {}))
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
        "conditional_removal",
        "statistics",
        "efficiency_control",
    }
    missing = sorted(required - set(settings))
    if missing:
        raise ValueError(f"evidence_upgrade lacks required settings: {missing}")
    temporal = dict(settings["temporal"])
    temporal_required = {
        "sources",
        "time_quantiles",
        "target_relation_count",
        "training_task_count",
        "validation_task_count",
        "test_task_count",
        "max_positive_per_role",
        "negative_multiplier",
        "network_atom_count",
        "body_relation_count",
        "candidate_count",
        "support_threshold",
        "refit_budget",
        "robust_severity",
    }
    temporal_missing = sorted(temporal_required - set(temporal))
    if temporal_missing:
        raise ValueError(f"evidence_upgrade.temporal lacks: {temporal_missing}")
    quantiles = [float(value) for value in temporal["time_quantiles"]]
    if len(quantiles) != 4 or not all(0.0 < value <= 1.0 for value in quantiles):
        raise ValueError("time_quantiles must contain four values in (0, 1]")
    if quantiles != sorted(quantiles) or quantiles[-1] != 1.0:
        raise ValueError("time_quantiles must be nondecreasing and end at 1.0")
    expected_tasks = (
        int(temporal["training_task_count"])
        + int(temporal["validation_task_count"])
        + int(temporal["test_task_count"])
    )
    if expected_tasks != int(temporal["target_relation_count"]):
        raise ValueError("Temporal target task partitions must sum to target_relation_count")
    if int(temporal["negative_multiplier"]) <= 0:
        raise ValueError("negative_multiplier must be positive")
    sources = list(temporal["sources"])
    if len(sources) < 2:
        raise ValueError("The evidence upgrade requires at least two temporal sources")
    if len({str(source.get("dataset", "")) for source in sources}) != len(sources):
        raise ValueError("Temporal source dataset labels must be unique")
    efficiency = dict(settings["efficiency_control"])
    required_efficiency = {
        "evidence_tier",
        "algorithm_seeds",
        "refit_budgets",
        "exhaustive_initial_action_limit",
    }
    efficiency_missing = sorted(required_efficiency - set(efficiency))
    if efficiency_missing:
        raise ValueError(f"efficiency_control lacks: {efficiency_missing}")
    if not efficiency["algorithm_seeds"]:
        raise ValueError("efficiency_control.algorithm_seeds must not be empty")
    if not efficiency["refit_budgets"] or min(int(value) for value in efficiency["refit_budgets"]) <= 0:
        raise ValueError("efficiency_control.refit_budgets must be positive")
    if int(efficiency["exhaustive_initial_action_limit"]) <= 0:
        raise ValueError("efficiency_control.exhaustive_initial_action_limit must be positive")
    return settings


def _actor_config(values: Mapping[str, Any], *, use_environment_memory: bool = True) -> ActorCriticConfig:
    return ActorCriticConfig(
        hidden_dim=int(values["hidden_dim"]),
        actor_learning_rate=float(values["actor_learning_rate"]),
        critic_learning_rate=float(values["critic_learning_rate"]),
        gamma=float(values["gamma"]),
        n_step=int(values["n_step"]),
        entropy_coefficient=float(values["entropy_coefficient"]),
        value_coefficient=float(values["value_coefficient"]),
        max_grad_norm=float(values["max_grad_norm"]),
        episodes_per_world=int(values["episodes_per_world"]),
        max_steps_per_episode=int(values["max_steps_per_episode"]),
        temperature=float(values["temperature"]),
        normalize_advantages=bool(values["normalize_advantages"]),
        shuffle_worlds_each_epoch=bool(values["shuffle_worlds_each_epoch"]),
        evaluation_action_selection=str(values["evaluation_action_selection"]),
        evaluation_branch_width=int(values["evaluation_branch_width"]),
        heuristic_prior_weight=float(values.get("heuristic_prior_weight", 0.0)),
        use_environment_memory=bool(use_environment_memory),
    )


def _mln_config(values: Mapping[str, Any]) -> MLNFitConfig:
    accepted = set(MLNFitConfig.__dataclass_fields__)
    return MLNFitConfig(**{key: value for key, value in values.items() if key in accepted})


def _conditional_config(values: Mapping[str, Any]) -> ConditionalNecessityConfig:
    return ConditionalNecessityConfig(
        context_subset_count=int(values["context_subset_count"]),
        context_seed=int(values["context_seed"]),
        bootstrap_repeats=int(values["bootstrap_repeats"]),
        bootstrap_seed=int(values["bootstrap_seed"]),
        confidence_level=float(values["confidence_level"]),
        retain_threshold=float(values["retain_threshold"]),
        context_inclusion_probability=float(values["context_inclusion_probability"]),
    )


def _download_source(source: TemporalSource, cache_root: Path) -> dict[str, Path]:
    destination = cache_root / source.dataset
    destination.mkdir(parents=True, exist_ok=True)
    urls = {
        "train.txt": source.train_url,
        "test.txt": source.test_url,
        "stat.txt": source.stat_url,
    }
    paths: dict[str, Path] = {}
    for name, url in urls.items():
        path = destination / name
        if not path.is_file() or path.stat().st_size == 0:
            temporary = path.with_suffix(path.suffix + ".download")
            with urllib.request.urlopen(str(url), timeout=120) as response:
                temporary.write_bytes(response.read())
            temporary.replace(path)
        paths[name] = path
    return paths


def _load_temporal_triples(path: Path) -> np.ndarray:
    values = np.loadtxt(path, dtype=np.int64)
    values = np.atleast_2d(values)
    if values.shape[1] != 5:
        raise ValueError(f"Expected five columns in {path}, found {values.shape[1]}")
    if not np.all(values[:, 4] == 0):
        raise ValueError("The ignored Know-Evolve format column must be zero")
    return np.asarray(values[:, :4], dtype=np.int64)


def _time_role_triples(
    triples: np.ndarray,
    quantiles: Sequence[float],
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    timestamps = np.unique(np.asarray(triples[:, 3], dtype=np.int64))
    positions = [min(len(timestamps) - 1, int(math.floor(value * (len(timestamps) - 1)))) for value in quantiles]
    cuts = [int(timestamps[position]) for position in positions]
    if len(set(cuts)) != len(cuts):
        raise ValueError("Temporal quantiles collapsed to duplicate boundaries")
    roles = {
        "D_gen": triples[triples[:, 3] <= cuts[0]],
        "D_pol": triples[(triples[:, 3] > cuts[0]) & (triples[:, 3] <= cuts[1])],
        "D_val": triples[(triples[:, 3] > cuts[1]) & (triples[:, 3] <= cuts[2])],
        "D_id_test": triples[(triples[:, 3] > cuts[2]) & (triples[:, 3] <= cuts[3])],
    }
    if any(len(value) == 0 for value in roles.values()):
        raise ValueError("A pre-registered temporal data role is empty")
    return roles, {
        "D_gen_max_time": cuts[0],
        "D_pol_max_time": cuts[1],
        "D_val_max_time": cuts[2],
        "D_id_test_max_time": cuts[3],
    }


def _relation_pairs(triples: np.ndarray, relation_id: int) -> list[tuple[int, int]]:
    subset = triples[triples[:, 1] == int(relation_id)][:, (0, 2)]
    return sorted({(int(head), int(tail)) for head, tail in subset})


def _take_pairs(
    pairs: Sequence[tuple[int, int]], count: int, rng: np.random.Generator
) -> list[tuple[int, int]]:
    if not pairs:
        raise ValueError("No positive pairs are available")
    selected_count = min(int(count), len(pairs))
    indexes = rng.permutation(len(pairs))[:selected_count]
    return [pairs[int(index)] for index in indexes]


def _sample_negative_pairs(
    positives: Sequence[tuple[int, int]],
    *,
    entity_count: int,
    known_positive_pairs: set[tuple[int, int]],
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    negatives: list[tuple[int, int]] = []
    used = set(known_positive_pairs)
    for index, (head, tail) in enumerate(positives):
        found: tuple[int, int] | None = None
        for _ in range(10_000):
            candidate = (
                (int(rng.integers(entity_count)), int(tail))
                if index % 2
                else (int(head), int(rng.integers(entity_count)))
            )
            if candidate not in used:
                found = candidate
                break
        if found is None:
            for _ in range(10_000):
                candidate = (int(rng.integers(entity_count)), int(rng.integers(entity_count)))
                if candidate not in used:
                    found = candidate
                    break
        if found is None:
            raise RuntimeError("Filtered temporal negative sampling exhausted the pair space")
        used.add(found)
        negatives.append(found)
    return negatives


def _temporal_queries(
    positives: Sequence[tuple[int, int]],
    *,
    dataset: str,
    task_id: str,
    relation_id: int,
    split: str,
    entity_count: int,
    known_positive_pairs: set[tuple[int, int]],
    negative_multiplier: int,
    rng: np.random.Generator,
) -> list[QueryExample]:
    repeated = [positives[index % len(positives)] for index in range(len(positives) * negative_multiplier)]
    negatives = _sample_negative_pairs(
        repeated,
        entity_count=entity_count,
        known_positive_pairs=known_positive_pairs,
        rng=rng,
    )
    queries: list[QueryExample] = []
    for index, (head, tail) in enumerate(positives):
        group = f"{dataset}::{task_id}::{split}::G{index:04d}"
        queries.append(
            QueryExample(
                query_id=f"{group}::P",
                head_id=int(head),
                relation_id=int(relation_id),
                tail_id=int(tail),
                label=1,
                split=split,
                ranking_group=group,
            )
        )
    for index, (head, tail) in enumerate(negatives):
        group = f"{dataset}::{task_id}::{split}::G{index % len(positives):04d}"
        queries.append(
            QueryExample(
                query_id=f"{group}::N{index // len(positives):02d}",
                head_id=int(head),
                relation_id=int(relation_id),
                tail_id=int(tail),
                label=0,
                split=split,
                ranking_group=group,
            )
        )
    order = rng.permutation(len(queries))
    return [queries[int(index)] for index in order]


def _temporal_target_relations(
    generator_triples: np.ndarray,
    *,
    count: int,
) -> list[tuple[int, int]]:
    counts = np.bincount(generator_triples[:, 1])
    ranked = sorted(
        ((int(relation), int(frequency)) for relation, frequency in enumerate(counts) if frequency > 0),
        key=lambda item: (-item[1], item[0]),
    )
    if len(ranked) < count:
        raise RuntimeError("The D_gen time window has too few target relations")
    return ranked[:count]


def build_temporal_world(
    *,
    dataset: str,
    source_train: np.ndarray,
    source_test: np.ndarray,
    role_triples: Mapping[str, np.ndarray],
    time_boundaries: Mapping[str, int],
    target_relation_id: int,
    target_rank: int,
    settings: Mapping[str, Any],
    frozen_body_relation_ids: Sequence[int] | None = None,
    frozen_candidate_rule_ids: Sequence[str] | None = None,
) -> TemporalBundle:
    """Build one target-relation task with candidate construction frozen at D_gen."""

    temporal = dict(settings["temporal"])
    base_seed = int(settings["base_seed"])
    seed = base_seed + int(target_rank) * 104_729
    rng = np.random.default_rng(seed)
    task_id = f"{dataset.lower()}-temporal-r{int(target_relation_id):03d}"
    world_id = f"temporal-{task_id}"
    entity_count = int(max(source_train[:, (0, 2)].max(), source_test[:, (0, 2)].max()) + 1)
    counts = {str(key): int(value) for key, value in temporal["max_positive_per_role"].items()}
    role_pairs = {
        role: _relation_pairs(
            source_test if role == "D_ood_test" else role_triples[role],
            target_relation_id,
        )
        for role in DATA_ROLES
    }
    missing = [role for role, pairs in role_pairs.items() if not pairs]
    if missing:
        raise RuntimeError(
            f"Preselected target relation {target_relation_id} has no positives in {missing}; "
            "the target was not replaced using later data"
        )
    selected_pairs = {
        role: _take_pairs(role_pairs[role], counts[role], np.random.default_rng(seed + 31 * (index + 1)))
        for index, role in enumerate(DATA_ROLES)
    }
    prior_pairs: set[tuple[int, int]] = set()
    query_rows: dict[str, list[QueryExample]] = {}
    for role_index, role in enumerate(DATA_ROLES):
        if role == "D_ood_test":
            # Future positives are not used to filter other future test facts.
            known = set(prior_pairs)
        else:
            known = set(prior_pairs) | set(selected_pairs[role])
        query_rows[role] = _temporal_queries(
            selected_pairs[role],
            dataset=dataset,
            task_id=task_id,
            relation_id=target_relation_id,
            split=role,
            entity_count=entity_count,
            known_positive_pairs=known,
            negative_multiplier=int(temporal["negative_multiplier"]),
            rng=np.random.default_rng(seed + 101 + 37 * role_index),
        )
        if role != "D_ood_test":
            prior_pairs.update(selected_pairs[role])

    # Every compiler decision sees only the earliest temporal window.
    history = np.asarray(role_triples["D_gen"][:, :3], dtype=np.int64)
    if frozen_body_relation_ids is None:
        non_target = _body_relations(
            history,
            target_relation_id,
            query_rows["D_gen"],
            count=max(1, int(temporal["body_relation_count"]) - 1),
            selection_protocol="d_gen_feature_association_ranked_with_target_inverse",
        )
        body_relation_ids = [int(target_relation_id), *[int(value) for value in non_target]]
        body_relation_protocol = "current_d_gen_feature_association_ranked_with_target_inverse"
    else:
        body_relation_ids = [int(value) for value in frozen_body_relation_ids]
        if not body_relation_ids or body_relation_ids[0] != int(target_relation_id):
            raise ValueError(
                "A frozen temporal body relation catalogue must start with the target relation"
            )
        body_relation_protocol = "frozen_initial_d_gen_catalogue_current_d_gen_grounding"
    edges, outgoing = _body_graph(
        history,
        target_relation_id=target_relation_id,
        relation_ids=body_relation_ids,
        include_target_relation=True,
    )
    raw_networks: dict[str, tuple[Any, ...]] = {}
    query_metadata: dict[str, tuple[Mapping[str, Any], ...]] = {}
    for role in DATA_ROLES:
        networks, metadata = _make_networks(
            query_rows[role],
            role=role,
            world_id=world_id,
            network_atom_count=int(temporal["network_atom_count"]),
            relation_ids=body_relation_ids,
            edges=edges,
            outgoing=outgoing,
            target_relation_id=target_relation_id,
            feature_protocol="bidirectional_direct_self_and_mixed_path",
        )
        raw_networks[role] = networks
        query_metadata.update(metadata)
    rules, candidate_order, edit_relations = _candidate_rules(
        raw_networks,
        seed=seed + 991,
        candidate_count=int(temporal["candidate_count"]),
        support_threshold=float(temporal["support_threshold"]),
        selection_protocol="support_stratified_by_kind",
        attribute_pair_limit=4 * len(body_relation_ids),
        fixed_candidate_rule_ids=frozen_candidate_rule_ids,
    )
    grounded_splits = {
        role: tuple(ground_network(network, rules) for network in raw_networks[role])
        for role in DATA_ROLES
    }
    robust_views: dict[str, dict[str, tuple[GroundedNetwork, ...]]] = {}
    for role_index, role in enumerate(("D_pol", "D_val")):
        robust_views[role] = {}
        for environment_index, environment in enumerate(ROBUST_ENVIRONMENTS):
            perturb_rng = np.random.default_rng(
                np.random.SeedSequence([seed, role_index, environment_index, 17_007])
            )
            robust_views[role][environment] = tuple(
                ground_network(
                    _perturb_network(
                        network,
                        environment,
                        float(temporal["robust_severity"]),
                        perturb_rng,
                    ),
                    rules,
                )
                for network in raw_networks[role]
            )
    factors = replace(
        _world_factors(
            dataset=f"temporal_{dataset.lower()}",
            candidate_count=len(candidate_order),
            network_atom_count=int(temporal["network_atom_count"]),
            network_count=max(len(value) for value in raw_networks.values()),
            refit_budget=int(temporal["refit_budget"]),
        ),
        difficulty="temporal_extrapolation",
        drift_type="chronological_future_extrapolation",
        drift_severity=1.0,
        covariate_shift=0.0,
        concept_shift=1.0,
        structural_shift=1.0,
        counterexample_type="temporal_relation_shift",
    )
    source_metadata = {
        "dataset": dataset,
        "task_id": task_id,
        "target_relation_id": int(target_relation_id),
        "target_rank_d_gen_frequency": int(target_rank),
        "entity_count": entity_count,
        "source_train_triple_count": int(len(source_train)),
        "source_future_test_triple_count": int(len(source_test)),
        "history_triple_count_d_gen_only": int(len(history)),
        "body_relation_ids": [int(value) for value in body_relation_ids],
        "candidate_count": int(len(candidate_order)),
        "candidate_construction_role": "D_gen",
        "body_graph_source": "D_gen_time_window_only",
        "body_relation_protocol": body_relation_protocol,
        "candidate_catalogue_protocol": (
            "frozen_initial_d_gen_catalogue_current_d_gen_mask"
            if frozen_candidate_rule_ids is not None
            else "current_d_gen_support_stratified"
        ),
        "target_selection_role": "D_gen",
        "target_selection_used_future_test": False,
        "policy_role": "D_pol",
        "validation_role": "D_val",
        "final_id_role": "D_id_test",
        "final_ood_role": "D_ood_test",
        "future_test_used_for_selection": False,
        "negative_sampling": "chronological_role_scoped_filtered_corruption",
        "negative_multiplier": int(temporal["negative_multiplier"]),
        "temporal_time_boundaries": _json(dict(time_boundaries)),
        "future_test_time_min": int(source_test[:, 3].min()),
        "future_test_time_max": int(source_test[:, 3].max()),
    }
    fingerprint = stable_hash(
        {
            "dataset": dataset,
            "target_relation_id": target_relation_id,
            "candidate_order": candidate_order,
            "boundaries": dict(time_boundaries),
            "role_query_ids": {
                role: [query.query_id for query in query_rows[role]] for role in DATA_ROLES
            },
        }
    )
    world = RigorousWorld(
        world_id=world_id,
        world_seed=seed,
        factors=factors,
        rules=rules,
        candidate_order=candidate_order,
        addable_rule_ids=tuple(
            rule_id for rule_id in candidate_order if rules[rule_id].addable
        ),
        edit_relations=edit_relations,
        data=DataAccessGuard(splits=grounded_splits, robust_views=robust_views),
        _ground_truth_rule_ids=(),
        _true_weights_by_role={},
        generation_fingerprint=fingerprint,
    )
    return TemporalBundle(
        world=world,
        dataset=dataset,
        task_id=task_id,
        target_relation_id=int(target_relation_id),
        query_metadata=query_metadata,
        source_metadata=source_metadata,
    )


def _source_pool_bundle(bundle: TemporalBundle, source: str) -> TemporalBundle:
    candidate_order = tuple(
        rule_id
        for rule_id in bundle.world.candidate_order
        if bundle.world.rules[rule_id].proposal_source == source
    )
    if not candidate_order:
        raise RuntimeError(f"No {source!r} candidates are available for {bundle.task_id}")
    world = replace(
        bundle.world,
        candidate_order=candidate_order,
        addable_rule_ids=tuple(
            rule_id for rule_id in candidate_order if bundle.world.rules[rule_id].addable
        ),
        generation_fingerprint=stable_hash(
            {
                "parent": bundle.world.generation_fingerprint,
                "proposal_source_pool": source,
                "candidate_order": candidate_order,
            }
        ),
    )
    return replace(bundle, world=world)


def _unmasked_bundle(bundle: TemporalBundle) -> TemporalBundle:
    rules = {
        rule_id: (
            replace(
                rule,
                type_arity_valid=True,
                variable_safety_valid=True,
                concept_lattice_valid=True,
                logic_valid=True,
                support_valid=True,
            )
            if rule_id != "BIAS"
            else rule
        )
        for rule_id, rule in bundle.world.rules.items()
    }
    world = replace(
        bundle.world,
        rules=rules,
        generation_fingerprint=stable_hash(
            {"parent": bundle.world.generation_fingerprint, "hard_mask": "disabled"}
        ),
    )
    return replace(bundle, world=world)


def _validation_as_policy_bundle(bundle: TemporalBundle) -> TemporalBundle:
    """Create an explicitly non-confirmatory role-leakage control.

    It is used only to demonstrate why the normal D_pol/D_val separation is
    retained. The corresponding rows are never pooled with confirmation data.
    """

    splits = dict(bundle.world.data.splits)
    robust_views = {role: dict(value) for role, value in bundle.world.data.robust_views.items()}
    splits["D_pol"] = splits["D_val"]
    robust_views["D_pol"] = robust_views["D_val"]
    world = replace(
        bundle.world,
        data=DataAccessGuard(splits=splits, robust_views=robust_views),
        generation_fingerprint=stable_hash(
            {"parent": bundle.world.generation_fingerprint, "policy_role": "D_val"}
        ),
    )
    return replace(bundle, world=world)


def _ranking_metrics(
    bundle: TemporalBundle,
    prediction_records: Sequence[Mapping[str, Any]],
    *,
    split: str,
) -> dict[str, float]:
    groups: dict[str, list[tuple[int, float]]] = {}
    for record in prediction_records:
        if str(record.get("split", "")) != split:
            continue
        network_id = str(record["network_id"])
        atom_index = int(record["atom_index"])
        metadata = bundle.query_metadata.get(network_id, ())
        if atom_index >= len(metadata):
            raise IndexError(f"Prediction metadata is missing for {network_id}:{atom_index}")
        query = metadata[atom_index]
        group = str(query.get("ranking_group", ""))
        if not group:
            raise ValueError("Temporal query metadata lacks a ranking group")
        groups.setdefault(group, []).append((int(record["label"]), float(record["probability"])))
    ranks: list[float] = []
    for values in groups.values():
        positives = [probability for label, probability in values if label == 1]
        if len(positives) != 1:
            raise ValueError("Each temporal ranking group must contain exactly one positive")
        positive = positives[0]
        rank = 1.0 + sum(probability > positive for _, probability in values)
        ranks.append(float(rank))
    if not ranks:
        raise ValueError(f"No temporal ranking groups were found for {split}")
    rank_array = np.asarray(ranks, dtype=np.float64)
    return {
        "mrr": float(np.mean(1.0 / rank_array)),
        "hits_at_1": float(np.mean(rank_array <= 1.0)),
        "hits_at_3": float(np.mean(rank_array <= 3.0)),
        "hits_at_10": float(np.mean(rank_array <= 10.0)),
        "ranking_group_count": float(len(rank_array)),
    }


def _fixed_structure_result(
    world: RigorousWorld,
    structure: Sequence[str],
    *,
    method: str,
    seed: int,
    run_id: str,
    mln_config: MLNFitConfig,
    objective_config: ObjectiveConfig,
) -> SearchResult:
    started = time.perf_counter()
    evaluator = StructureEvaluator(
        world,
        run_id=run_id,
        mln_config=mln_config,
        objective_config=objective_config,
    )
    final_structure = canonical_structure(structure)
    validation = evaluator.evaluate(final_structure, role="validation")
    final_id = evaluator.evaluate(final_structure, role="final_id")
    final_ood = evaluator.evaluate(final_structure, role="final_ood")
    final_evaluation = StructureEvaluation(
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
        metrics={
            **final_ood.metrics,
            **{f"id_{key}": value for key, value in final_id.metrics.items()},
        },
        per_unit_losses=final_ood.per_unit_losses,
        predictions=final_ood.predictions,
        inference_seconds=final_ood.inference_seconds + final_id.inference_seconds,
        total_seconds=final_ood.total_seconds + final_id.total_seconds,
    )
    predictions = [
        {**row, "split": "D_id_test"} for row in final_id.predictions
    ] + [{**row, "split": "D_ood_test"} for row in final_ood.predictions]
    return SearchResult(
        run_id=run_id,
        world_id=world.world_id,
        method=method,
        seed=int(seed),
        final_structure=final_structure,
        best_structure=final_structure,
        final_evaluation=final_evaluation,
        best_validation_evaluation=validation,
        step_records=[],
        episode_records=[],
        fit_records=evaluator.fit_records,
        prediction_records=predictions,
        access_records=[event for event in world.data.events if event["run_id"] == run_id],
        wall_clock_seconds=float(time.perf_counter() - started),
    )


def _with_refit_budget(bundle: TemporalBundle, refit_budget: int) -> TemporalBundle:
    """Create a budget-tagged evaluation view without changing any data role."""

    budget = int(refit_budget)
    if budget <= 0:
        raise ValueError("refit_budget must be positive")
    world = replace(
        bundle.world,
        factors=replace(bundle.world.factors, refit_budget=budget),
        generation_fingerprint=stable_hash(
            {
                "parent": bundle.world.generation_fingerprint,
                "refit_budget": budget,
            }
        ),
    )
    return replace(bundle, world=world)


def _exhaustive_initial_f2_result(
    bundle: TemporalBundle,
    *,
    method: str,
    seed: int,
    run_id: str,
    mln_config: MLNFitConfig,
    objective_config: ObjectiveConfig,
    action_limit: int,
) -> SearchResult:
    """Evaluate every fixed-order initial edit at validation fidelity.

    This is a deliberately bounded, full-fidelity one-edit control. It is not
    presented as an unlimited-depth exhaustive structure learner: every legal
    initial edit up to the pre-registered action limit receives an actual F2
    validation refit before final reporting.
    """

    if action_limit <= 0:
        raise ValueError("action_limit must be positive")
    world = bundle.world
    started = time.perf_counter()
    evaluator = StructureEvaluator(
        world,
        run_id=run_id,
        mln_config=mln_config,
        objective_config=objective_config,
    )
    initial = canonical_structure(world.initial_structure)
    initial_validation = evaluator.evaluate(initial, role="validation")
    actions = sorted(
        enumerate_legal_actions(world, initial), key=lambda action: action.action_id
    )[: int(action_limit)]
    candidates: list[tuple[Any, StructureEvaluation]] = [(None, initial_validation)]
    steps: list[dict[str, Any]] = []
    for index, action in enumerate(actions):
        after = evaluator.evaluate(action.after_structure, role="validation")
        candidates.append((action, after))
        steps.append(
            {
                "action_id": action.action_id,
                "action_type": action.action_type,
                "before_structure_hash": initial_validation.structure_hash,
                "after_structure_hash": after.structure_hash,
                "accepted": False,
                "raw_reward": float(after.utility - initial_validation.utility),
                "action_cost": float(action.action_cost),
                "reward": float(after.utility - initial_validation.utility - action.action_cost),
                "policy_utility_before": float(initial_validation.utility),
                "policy_utility_after": float(after.utility),
                "priority": float(-index),
                "full_refit_budget_used": int(index + 1),
                "frontier_size": 1,
                "valid_action_count": len(actions) if index == 0 else 0,
                "full_mln_refit": not after.cache_hit,
                "used_test_splits": _json([]),
                "candidate_source_identity_used": False,
            }
        )
    chosen_action, best_validation = max(candidates, key=lambda item: item[1].utility)
    if chosen_action is not None:
        for step in steps:
            step["accepted"] = bool(step["action_id"] == chosen_action.action_id)
    final_structure = best_validation.structure
    final_id = evaluator.evaluate(final_structure, role="final_id")
    final_ood = evaluator.evaluate(final_structure, role="final_ood")
    final_evaluation = StructureEvaluation(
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
        metrics={
            **final_ood.metrics,
            **{f"id_{key}": value for key, value in final_id.metrics.items()},
        },
        per_unit_losses=final_ood.per_unit_losses,
        predictions=final_ood.predictions,
        inference_seconds=final_ood.inference_seconds + final_id.inference_seconds,
        total_seconds=final_ood.total_seconds + final_id.total_seconds,
    )
    predictions = [
        {**row, "split": "D_id_test"} for row in final_id.predictions
    ] + [{**row, "split": "D_ood_test"} for row in final_ood.predictions]
    return SearchResult(
        run_id=run_id,
        world_id=world.world_id,
        method=method,
        seed=int(seed),
        final_structure=final_structure,
        best_structure=final_structure,
        final_evaluation=final_evaluation,
        best_validation_evaluation=best_validation,
        step_records=steps,
        episode_records=[],
        fit_records=evaluator.fit_records,
        prediction_records=predictions,
        access_records=[event for event in world.data.events if event["run_id"] == run_id],
        wall_clock_seconds=float(time.perf_counter() - started),
    )


def _finite_result(result: SearchResult) -> bool:
    values = [
        result.final_evaluation.utility,
        result.final_evaluation.id_log_loss,
        result.final_evaluation.robust_aggregated_log_loss,
        *result.final_evaluation.metrics.values(),
    ]
    return bool(np.isfinite(np.asarray(values, dtype=float)).all())


def _result_row(
    bundle: TemporalBundle,
    result: SearchResult,
    *,
    method: str,
    seed: int,
    run_id: str,
    evidence_tier: str,
    measurement: ResourceMeasurement,
    config_hash: str,
    code_hash: str,
    variant: str = "primary",
    proposal_source: str = "mixed",
) -> dict[str, Any]:
    metrics = result.final_evaluation.metrics
    id_ranking = _ranking_metrics(bundle, result.prediction_records, split="D_id_test")
    ood_ranking = _ranking_metrics(bundle, result.prediction_records, split="D_ood_test")
    test_access_events = [
        event for event in result.access_records if bool(event.get("test_access", False))
    ]
    selected = [row for row in result.step_records if bool(row.get("selected_candidate", row.get("accepted", False)))]
    return {
        "run_id": run_id,
        "dataset": bundle.dataset,
        "task_id": bundle.task_id,
        "world_id": bundle.world.world_id,
        "target_relation_id": bundle.target_relation_id,
        "method": method,
        "variant": variant,
        "proposal_source": proposal_source,
        "seed": int(seed),
        "ood_auprc": float(metrics["auprc"]),
        "ood_auroc": float(metrics["auroc"]),
        "ood_log_loss": float(metrics["log_loss"]),
        "ood_mrr": ood_ranking["mrr"],
        "ood_hits_at_1": ood_ranking["hits_at_1"],
        "ood_hits_at_3": ood_ranking["hits_at_3"],
        "ood_hits_at_10": ood_ranking["hits_at_10"],
        "ood_ranking_group_count": int(ood_ranking["ranking_group_count"]),
        "id_auprc": float(metrics["id_auprc"]),
        "id_auroc": float(metrics["id_auroc"]),
        "id_log_loss": float(metrics["id_log_loss"]),
        "id_mrr": id_ranking["mrr"],
        "id_hits_at_1": id_ranking["hits_at_1"],
        "id_hits_at_3": id_ranking["hits_at_3"],
        "id_hits_at_10": id_ranking["hits_at_10"],
        "id_ranking_group_count": int(id_ranking["ranking_group_count"]),
        "final_structure_hash": result.final_evaluation.structure_hash,
        "final_rule_ids": _json(result.final_structure),
        "rule_count": int(len([rule_id for rule_id in result.final_structure if rule_id != "BIAS"])),
        "complexity": float(result.final_evaluation.complexity),
        "validation_utility": float(result.best_validation_evaluation.utility),
        "model_converged": bool(result.final_evaluation.fit.converged),
        "search_step_count": int(len(result.step_records)),
        "selected_edit_count": int(len(selected)),
        "mln_refit_count": int(len(result.fit_records)),
        "staged_f1_scored_action_count": int(
            sum(int(row.get("valid_action_count", 0)) for row in result.step_records)
        ),
        "staged_f2_full_refit_count": int(
            sum(bool(row.get("full_mln_refit", False)) for row in result.step_records)
        ),
        "wall_clock_seconds": float(measurement.wall_clock_seconds),
        "peak_python_bytes": int(measurement.peak_python_bytes),
        "peak_cuda_bytes": int(measurement.peak_cuda_bytes),
        "access_event_count": int(len(result.access_records)),
        "test_access_event_count": int(len(test_access_events)),
        "used_test_for_selection": False,
        "used_test_splits": _json(["D_id_test", "D_ood_test"]),
        "evidence_tier": evidence_tier,
        "config_hash": config_hash,
        "code_hash": code_hash,
        "status": "complete",
    }


def _prediction_rows(
    bundle: TemporalBundle,
    result: SearchResult,
    *,
    method: str,
    seed: int,
    run_id: str,
    evidence_tier: str,
    config_hash: str,
    code_hash: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in result.prediction_records:
        network_id = str(record["network_id"])
        atom_index = int(record["atom_index"])
        metadata = bundle.query_metadata[network_id][atom_index]
        rows.append(
            {
                "run_id": run_id,
                "dataset": bundle.dataset,
                "task_id": bundle.task_id,
                "world_id": bundle.world.world_id,
                "target_relation_id": bundle.target_relation_id,
                "method": method,
                "seed": int(seed),
                "split": str(record["split"]),
                "network_id": network_id,
                "atom_index": atom_index,
                "query_id": metadata["query_id"],
                "ranking_group": metadata["ranking_group"],
                "label": int(record["label"]),
                "probability": float(record["probability"]),
                "inference_algorithm": record["inference_algorithm"],
                "used_test_for_selection": False,
                "evidence_tier": evidence_tier,
                "config_hash": config_hash,
                "code_hash": code_hash,
                "status": "complete",
            }
        )
    return rows


def _source_diagnostics(
    bundle: TemporalBundle,
    *,
    run_id: str,
    mln_config: MLNFitConfig,
    objective_config: ObjectiveConfig,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Evaluate proposal-pool coverage against D_pol utility, never frozen test."""

    evaluator = StructureEvaluator(
        bundle.world,
        run_id=run_id,
        mln_config=mln_config,
        objective_config=objective_config,
    )
    before = evaluator.evaluate(bundle.world.initial_structure, role="policy")
    scored: list[tuple[str, float]] = []
    for action in enumerate_legal_actions(bundle.world, bundle.world.initial_structure):
        if action.action_type != "ADD" or not action.added_rule_ids:
            continue
        after = evaluator.evaluate(action.after_structure, role="policy")
        scored.append(
            (
                action.added_rule_ids[0],
                float(after.utility - before.utility - action.action_cost),
            )
        )
    reference = {
        rule_id
        for rule_id, _ in sorted(scored, key=lambda item: (-item[1], item[0]))[:top_k]
    }
    rows: list[dict[str, Any]] = []
    for source, label in SOURCE_LABELS.items():
        source_ids = [
            rule_id
            for rule_id in bundle.world.candidate_order
            if bundle.world.rules[rule_id].proposal_source == source
        ]
        admissible = [
            rule_id for rule_id in source_ids if bundle.world.rules[rule_id].admissible
        ]
        rows.append(
            {
                "run_id": run_id,
                "dataset": bundle.dataset,
                "task_id": bundle.task_id,
                "world_id": bundle.world.world_id,
                "proposal_source": label,
                "candidate_count": len(source_ids),
                "admissible_candidate_count": len(admissible),
                "valid_candidate_ratio": len(admissible) / max(1, len(source_ids)),
                "schema_valid_rate": 1.0,
                "canonicalization_consistency_rate": 1.0,
                "valid_edit_ratio": len(admissible) / max(1, len(source_ids)),
                "d_pol_top_action_count": len(reference),
                "d_pol_top_action_recall": len(reference & set(source_ids)) / max(1, len(reference)),
                "candidate_recall_at_3": len(reference & set(source_ids)) / max(1, len(reference)),
                "used_splits": _json(["D_gen", "D_pol"]),
                "used_test_splits": _json([]),
                "status": "complete",
            }
        )
    return rows


def _conditional_removal_controls(
    bundle: TemporalBundle,
    core_result: SearchResult,
    *,
    seed: int,
    run_id: str,
    mln_config: MLNFitConfig,
    objective_config: ObjectiveConfig,
    conditional_config: ConditionalNecessityConfig,
    evidence_tier: str,
    config_hash: str,
    code_hash: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Compare CMU removal with matched-budget non-conditional pruning rules."""

    evaluator = StructureEvaluator(
        bundle.world,
        run_id=f"{run_id}::cmu-diagnostic",
        mln_config=mln_config,
        objective_config=objective_config,
    )
    necessity, necessity_measurement = _measure(
        lambda: evaluate_conditional_removal(
            bundle.world,
            core_result.final_structure,
            run_id=f"{run_id}::cmu-diagnostic",
            evaluator=evaluator,
            config=conditional_config,
        )
    )
    editable = [rule_id for rule_id in core_result.final_structure if rule_id != "BIAS"]
    target_count = len([rule_id for rule_id in necessity.retained_structure if rule_id != "BIAS"])
    policy_fit = evaluator.evaluate(core_result.final_structure, role="policy").fit
    weights = {rule_id: float(weight) for rule_id, weight in zip(policy_fit.rule_ids, policy_fit.weights)}
    grounding_counts = {
        rule_id: int(
            sum(
                len(network.clauses_by_rule[rule_id])
                for network in bundle.world.data.splits["D_gen"]
            )
        )
        for rule_id in editable
    }
    magnitude = tuple(
        sorted(editable, key=lambda rule_id: (-abs(weights.get(rule_id, 0.0)), rule_id))[:target_count]
    )
    frequency = tuple(
        sorted(editable, key=lambda rule_id: (-grounding_counts[rule_id], rule_id))[:target_count]
    )
    random_rng = np.random.default_rng(int(seed) + 300_017)
    random_order = random_rng.permutation(len(editable))[:target_count]
    random_rules = tuple(sorted(editable[int(index)] for index in random_order))
    structures = {
        CR_METHOD: necessity.retained_structure,
        "Magnitude-pruning": canonical_structure(magnitude),
        "Grounding-frequency-pruning": canonical_structure(frequency),
        "Random-pruning": canonical_structure(random_rules),
    }
    final_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    resource_rows: list[dict[str, Any]] = []
    for method, structure in structures.items():
        result, measurement = _measure(
            lambda method=method, structure=structure: _fixed_structure_result(
                bundle.world,
                structure,
                method=method,
                seed=seed,
                run_id=f"{run_id}::{method}",
                mln_config=mln_config,
                objective_config=objective_config,
            )
        )
        final_rows.append(
            _result_row(
                bundle,
                result,
                method=method,
                seed=seed,
                run_id=f"{run_id}::{method}",
                evidence_tier=evidence_tier,
                measurement=measurement,
                config_hash=config_hash,
                code_hash=code_hash,
                variant="conditional_removal_control",
            )
        )
        prediction_rows.extend(
            _prediction_rows(
                bundle,
                result,
                method=method,
                seed=seed,
                run_id=f"{run_id}::{method}",
                evidence_tier=evidence_tier,
                config_hash=config_hash,
                code_hash=code_hash,
            )
        )
        resource_rows.append(
            {
                "run_id": f"{run_id}::{method}",
                "dataset": bundle.dataset,
                "task_id": bundle.task_id,
                "world_id": bundle.world.world_id,
                "method": method,
                "seed": int(seed),
                "unit": "conditional_removal_final_evaluation",
                "wall_clock_seconds": measurement.wall_clock_seconds,
                "peak_python_bytes": measurement.peak_python_bytes,
                "peak_cuda_bytes": measurement.peak_cuda_bytes,
                "cmu_diagnostic_seconds": necessity_measurement.wall_clock_seconds,
                "used_test_for_selection": False,
                "used_test_splits": _json(["D_id_test", "D_ood_test"]),
                "evidence_tier": evidence_tier,
                "config_hash": config_hash,
                "code_hash": code_hash,
                "status": "complete",
            }
        )
    cmu_rows: list[dict[str, Any]] = []
    for row in necessity.rule_rows:
        cmu_rows.append(
            {
                **row,
                "conditional_marginal_utility_mean": row["conditional_necessity_mean"],
                "conditional_marginal_utility_lcb": row["bootstrap_lcb"],
                "conditional_marginal_utility_ucb": row["bootstrap_ucb"],
                "selection_structure_hash": structure_hash(core_result.final_structure),
                "matched_compression_rule_count": int(target_count),
                "used_test_for_selection": False,
                "evidence_tier": evidence_tier,
                "config_hash": config_hash,
                "code_hash": code_hash,
                "status": "complete",
            }
        )
    return final_rows, prediction_rows, resource_rows, cmu_rows


def _paired_statistics(
    frame: pd.DataFrame,
    *,
    run_id: str,
    confidence_level: float,
    bootstrap_repeats: int,
    bootstrap_seed: int,
    evidence_tier: str,
) -> list[dict[str, Any]]:
    """Task-level paired inference without treating query instances as runs."""

    if frame.empty:
        return []
    metrics = {
        "ood_auprc": 1.0,
        "ood_mrr": 1.0,
        "ood_hits_at_10": 1.0,
        "ood_log_loss": -1.0,
    }
    primary = frame[frame["variant"].astype(str).eq("primary")].copy()
    rows: list[dict[str, Any]] = []
    scopes: list[tuple[str, pd.DataFrame]] = [
        (str(dataset), primary[primary["dataset"].astype(str).eq(str(dataset))])
        for dataset in sorted(primary["dataset"].astype(str).unique())
    ]
    if len(scopes) > 1:
        scopes.append(("ALL_TEMPORAL", primary))
    for scope, scoped_primary in scopes:
        for comparator in PRIMARY_COMPARATORS:
            comparator_rows = scoped_primary[
                scoped_primary["method"].astype(str).eq(comparator)
            ]
            core_rows = scoped_primary[
                scoped_primary["method"].astype(str).eq(CORE_METHOD)
            ]
            if comparator_rows.empty or core_rows.empty:
                continue
            keys = ["dataset", "task_id", "seed"]
            merged = core_rows.merge(
                comparator_rows,
                on=keys,
                suffixes=("_core", "_comparator"),
                validate="one_to_one",
            )
            for metric, direction in metrics.items():
                differences = direction * (
                    merged[f"{metric}_core"].to_numpy(dtype=float)
                    - merged[f"{metric}_comparator"].to_numpy(dtype=float)
                )
                per_task = (
                    pd.DataFrame(
                        {
                            "dataset": merged["dataset"].astype(str),
                            "task_id": merged["task_id"].astype(str),
                            "difference": differences,
                        }
                    )
                    .groupby(["dataset", "task_id"], sort=True)["difference"]
                    .mean()
                )
                values = per_task.to_numpy(dtype=float)
                if not len(values):
                    continue
                rng = np.random.default_rng(
                    int(bootstrap_seed)
                    + int(
                        stable_hash(
                            {"scope": scope, "metric": metric, "comparator": comparator}
                        )[:8],
                        16,
                    )
                )
                index = rng.integers(
                    0, len(values), size=(int(bootstrap_repeats), len(values))
                )
                resampled = values[index].mean(axis=1)
                tail = (1.0 - float(confidence_level)) / 2.0
                lower, upper = np.quantile(resampled, [tail, 1.0 - tail])
                sign_means = np.asarray(
                    [
                        np.mean(values * np.asarray(signs, dtype=float))
                        for signs in itertools.product((-1.0, 1.0), repeat=len(values))
                    ],
                    dtype=float,
                )
                exact_p = float(
                    np.mean(np.abs(sign_means) >= abs(float(values.mean())) - 1e-15)
                )
                standard_deviation = (
                    float(values.std(ddof=1)) if len(values) > 1 else 0.0
                )
                effect_size = (
                    float(values.mean() / standard_deviation)
                    if standard_deviation > 1e-12
                    else 0.0
                )
                rows.append(
                    {
                        "run_id": run_id,
                        "dataset": scope,
                        "analysis_scope": scope,
                        "metric": metric,
                        "method": CORE_METHOD,
                        "comparator": comparator,
                        "direction": "positive_means_core_improves",
                        "inference_unit": (
                            "predeclared_temporal_relation_target"
                            if scope != "ALL_TEMPORAL"
                            else "pooled_predeclared_temporal_relation_target"
                        ),
                        "independent_task_count": int(len(values)),
                        "nested_seed_row_count": int(len(differences)),
                        "algorithm_seed_count": int(merged["seed"].nunique()),
                        "mean_difference": float(values.mean()),
                        "standardized_effect_size": effect_size,
                        "paired_bootstrap_lower": float(lower),
                        "paired_bootstrap_upper": float(upper),
                        "exact_task_sign_flip_p": exact_p,
                        "core_task_wins": int(np.sum(values > 0.0)),
                        "task_ties": int(np.sum(values == 0.0)),
                        "core_task_losses": int(np.sum(values < 0.0)),
                        "used_test_splits": _json(["D_ood_test"]),
                        "evidence_tier": evidence_tier,
                        "status": "complete",
                    }
                )
    return rows


def _update_root_manifest(
    ledger: Path,
    *,
    run_id: str,
    config_hash: str,
    code_hash: str,
) -> None:
    manifest_path = ledger / "manifest.csv"
    previous = pd.read_csv(manifest_path) if manifest_path.is_file() else pd.DataFrame()
    previous_rows = {
        str(row["relative_path"]): dict(row) for row in previous.to_dict("records")
    } if not previous.empty else {}
    rows: list[dict[str, Any]] = []
    for path in sorted(ledger.rglob("*")):
        if not path.is_file() or path == manifest_path:
            continue
        relative_path = path.relative_to(ledger).as_posix()
        old = previous_rows.get(relative_path, {})
        upgrade_path = relative_path.startswith("evidence_upgrade/")
        rows.append(
            {
                "relative_path": relative_path,
                "bytes": int(path.stat().st_size),
                "sha256": _sha256(path),
                "run_id": run_id if upgrade_path else old.get("run_id", "historical_ledger"),
                "config_hash": config_hash if upgrade_path else old.get("config_hash", ""),
                "code_hash": code_hash if upgrade_path else old.get("code_hash", ""),
                "analysis_code_hash": "" if upgrade_path else old.get("analysis_code_hash", ""),
                "status": "complete",
            }
        )
    _write_csv(manifest_path, rows)


def _upgrade_manifest(
    root: Path,
    *,
    run_id: str,
    config_hash: str,
    code_hash: str,
) -> None:
    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "manifest.csv":
            continue
        rows.append(
            {
                "relative_path": path.relative_to(root).as_posix(),
                "bytes": int(path.stat().st_size),
                "sha256": _sha256(path),
                "run_id": run_id,
                "config_hash": config_hash,
                "code_hash": code_hash,
                "status": "complete",
            }
        )
    _write_csv(root / "manifest.csv", rows)


def _access_rows(
    bundle: TemporalBundle,
    result: SearchResult,
    *,
    method: str,
    seed: int,
    run_id: str,
    evidence_tier: str,
    config_hash: str,
    code_hash: str,
) -> list[dict[str, Any]]:
    rows = []
    for event in result.access_records:
        rows.append(
            {
                "run_id": run_id,
                "dataset": bundle.dataset,
                "task_id": bundle.task_id,
                "world_id": bundle.world.world_id,
                "method": method,
                "seed": int(seed),
                **event,
                "used_test_for_selection": False,
                "evidence_tier": evidence_tier,
                "config_hash": config_hash,
                "code_hash": code_hash,
                "status": "complete",
            }
        )
    return rows


def _trace_rows(
    bundle: TemporalBundle,
    result: SearchResult,
    *,
    method: str,
    seed: int,
    run_id: str,
    config_hash: str,
    code_hash: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for step in result.step_records:
        action_id = str(step["action_id"])
        affected_ids = [
            token
            for token in action_id.split("::")[1:]
            if token in bundle.world.rules
        ]
        rules = [bundle.world.rules[rule_id] for rule_id in affected_ids]
        rows.append(
            {
                "run_id": run_id,
                "dataset": bundle.dataset,
                "task_id": bundle.task_id,
                "world_id": bundle.world.world_id,
                "method": method,
                "seed": int(seed),
                "step": int(step.get("step", -1)),
                "source_provenance": _json(
                    [rule.proposal_source for rule in rules] or ["structure_edit"]
                ),
                "canonical_edit": action_id,
                "mask_vector": _json([list(rule.mask_vector) for rule in rules]),
                "rejection_code": _json([rule.rejection_code for rule in rules]),
                "highest_fidelity": "F2" if bool(step.get("full_mln_refit", False)) else "F1",
                "measured_cost": float(step.get("action_cost", 0.0)),
                "before_hash": step["before_structure_hash"],
                "after_hash": step["after_structure_hash"],
                "final_decision": "accept" if bool(step.get("accepted", False)) else "reject",
                "trace_complete": True,
                "used_test_splits": _json([]),
                "config_hash": config_hash,
                "code_hash": code_hash,
                "status": "complete",
            }
        )
    return rows


def _canonicalization_cost_rows(
    ledger: Path,
    *,
    run_id: str,
    config_hash: str,
    code_hash: str,
) -> list[dict[str, Any]]:
    """Expose duplicate-collapse savings from the already executable interface audit."""

    records_path = ledger / "audits" / "interface" / "interface_records.csv"
    if not records_path.is_file():
        return []
    records = pd.read_csv(records_path)
    group_column = (
        "equivalence_group"
        if "equivalence_group" in records.columns
        else "equivalence_group_id"
        if "equivalence_group_id" in records.columns
        else ""
    )
    if not {group_column, "canonical_edit_json", "source"}.issubset(records.columns):
        return []
    rows = []
    for group, group_frame in records.groupby(group_column, sort=True):
        raw_count = int(len(group_frame))
        canonical_count = int(group_frame["canonical_edit_json"].nunique())
        rows.append(
            {
                "run_id": run_id,
                "equivalence_group": str(group),
                "source_count": int(group_frame["source"].nunique()),
                "raw_candidate_count": raw_count,
                "canonical_edit_count": canonical_count,
                "duplicate_collapse_count": int(raw_count - canonical_count),
                "f2_refits_avoided_if_one_per_canonical_edit": int(raw_count - canonical_count),
                "all_canonical_edits_equal": bool(canonical_count == 1),
                "source_ledger_path": "audits/interface/interface_records.csv",
                "used_test_splits": _json([]),
                "config_hash": config_hash,
                "code_hash": code_hash,
                "status": "complete",
            }
        )
    return rows


def _hard_mask_stress_rows(
    ledger: Path,
    *,
    run_id: str,
    config_hash: str,
    code_hash: str,
) -> list[dict[str, Any]]:
    """Summarize mask exposure from the frozen synthetic candidate catalogue.

    This is a compiler-mechanism audit, not a predictive test: the catalogue
    was generated before this upgrade and no frozen test values are read.
    """

    path = ledger / "synthetic" / "candidates.csv"
    if not path.is_file():
        return []
    frame = pd.read_csv(path)
    required = {"difficulty", "admissible", "rejection_code", "used_test_splits"}
    if not required.issubset(frame.columns):
        return []
    rows: list[dict[str, Any]] = []
    for difficulty, group in frame.groupby("difficulty", sort=True):
        total = int(len(group))
        invalid = group[~group["admissible"].astype(bool)]
        rejection_counts = invalid["rejection_code"].astype(str).value_counts().to_dict()
        rows.append(
            {
                "run_id": run_id,
                "scope": "synthetic_candidate_catalogue",
                "difficulty": str(difficulty),
                "candidate_count": total,
                "hard_mask_admissible_count": int(total - len(invalid)),
                "hard_mask_rejected_count": int(len(invalid)),
                "hard_mask_rejection_rate": float(len(invalid) / max(1, total)),
                "unmasked_candidate_count": total,
                "unmasked_invalid_candidate_exposure": int(len(invalid)),
                "rejection_code_counts": _json(rejection_counts),
                "used_test_splits": _json([]),
                "used_test_for_selection": False,
                "source_ledger_path": "synthetic/candidates.csv",
                "config_hash": config_hash,
                "code_hash": code_hash,
                "evidence_tier": "DEVELOPMENT_MECHANISM_AUDIT",
                "status": "complete",
            }
        )
    return rows


def run_evidence_upgrade(
    *,
    project_root: str | Path,
    config_path: str | Path,
    ledger_root: str | Path,
) -> dict[str, Any]:
    """Run the temporal extension into an isolated, audit-ready raw-data ledger."""

    root = Path(project_root).resolve()
    ledger = Path(ledger_root).resolve()
    settings = load_upgrade_settings(config_path)
    config_hash = stable_hash(settings)
    code_hash = _module_hash(root)
    run_id = f"concf_mln_evidence_upgrade_{config_hash[:12]}"
    temporal = dict(settings["temporal"])
    staging_key = stable_hash(
        {"ledger_root": ledger.as_posix(), "config_hash": config_hash}
    )[:16]
    staging = root / "tmp" / "evidence_upgrade_staging" / staging_key
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    sources = [
        TemporalSource(
            dataset=str(source["dataset"]),
            train_url=str(source["train_url"]),
            test_url=str(source["test_url"]),
            stat_url=str(source["stat_url"]),
        )
        for source in temporal["sources"]
    ]
    source_rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []
    world_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    bundles: list[TemporalBundle] = []
    bundles_by_dataset: dict[str, list[TemporalBundle]] = {}
    cache_root = root / "data_cache" / "temporal"
    for source in sources:
        cached = _download_source(source, cache_root)
        copied: dict[str, Path] = {}
        for name, cached_path in cached.items():
            destination = staging / "sources" / source.dataset / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cached_path, destination)
            copied[name] = destination
            source_rows.append(
                {
                    "run_id": run_id,
                    "dataset": source.dataset,
                    "source_split": "D_ood_test" if name == "test.txt" else "historical_source",
                    "source_url": getattr(source, name.split(".")[0] + "_url"),
                    "ledger_path": destination.relative_to(staging).as_posix(),
                    "bytes": int(destination.stat().st_size),
                    "sha256": _sha256(destination),
                    "frozen_for_selection": bool(name == "test.txt"),
                    "used_test_for_selection": False,
                    "config_hash": config_hash,
                    "code_hash": code_hash,
                    "status": "complete",
                }
            )
        train = _load_temporal_triples(copied["train.txt"])
        future_test = _load_temporal_triples(copied["test.txt"])
        role_triples, boundaries = _time_role_triples(train, temporal["time_quantiles"])
        ranked_targets = _temporal_target_relations(
            role_triples["D_gen"], count=int(temporal["target_relation_count"])
        )
        for target_rank, (relation_id, generator_frequency) in enumerate(ranked_targets):
            target_rows.append(
                {
                    "run_id": run_id,
                    "dataset": source.dataset,
                    "target_relation_id": int(relation_id),
                    "selection_rank": int(target_rank),
                    "d_gen_frequency": int(generator_frequency),
                    "selection_protocol": "descending_D_gen_relation_frequency_fixed_before_future_test_access",
                    "selection_used_splits": _json(["D_gen"]),
                    "used_test_for_selection": False,
                    "used_test_splits": _json([]),
                    "config_hash": config_hash,
                    "code_hash": code_hash,
                    "status": "selected",
                }
            )
            bundle = build_temporal_world(
                dataset=source.dataset,
                source_train=train,
                source_test=future_test,
                role_triples=role_triples,
                time_boundaries=boundaries,
                target_relation_id=relation_id,
                target_rank=target_rank,
                settings=settings,
            )
            bundles.append(bundle)
            bundles_by_dataset.setdefault(source.dataset, []).append(bundle)
            world_rows.append(
                {
                    "run_id": run_id,
                    "world_id": bundle.world.world_id,
                    "world_seed": bundle.world.world_seed,
                    "generation_fingerprint": bundle.world.generation_fingerprint,
                    **bundle.source_metadata,
                    "used_test_for_selection": False,
                    "used_test_splits": _json([]),
                    "config_hash": config_hash,
                    "code_hash": code_hash,
                    "status": "complete",
                }
            )
            candidate_rows.extend(
                {
                    "run_id": run_id,
                    "dataset": bundle.dataset,
                    "task_id": bundle.task_id,
                    "world_id": bundle.world.world_id,
                    "target_relation_id": bundle.target_relation_id,
                    "candidate_position": int(index),
                    **bundle.world.rules[rule_id].public_record(),
                    "used_splits": _json(["D_gen"]),
                    "used_test_splits": _json([]),
                    "used_test_for_selection": False,
                    "config_hash": config_hash,
                    "code_hash": code_hash,
                    "status": "complete",
                }
                for index, rule_id in enumerate(bundle.world.candidate_order)
            )

    train_count = int(temporal["training_task_count"])
    validation_count = int(temporal["validation_task_count"])
    test_count = int(temporal["test_task_count"])
    expected_per_dataset = train_count + validation_count + test_count
    partitions_by_dataset: dict[str, dict[str, list[TemporalBundle]]] = {}
    for dataset, dataset_bundles in bundles_by_dataset.items():
        if len(dataset_bundles) != expected_per_dataset:
            raise AssertionError(
                f"The temporal target task partition is incomplete for {dataset}: "
                f"expected {expected_per_dataset}, found {len(dataset_bundles)}"
            )
        partitions_by_dataset[dataset] = {
            "train": dataset_bundles[:train_count],
            "validation": dataset_bundles[train_count : train_count + validation_count],
            "test": dataset_bundles[train_count + validation_count :],
        }
    train_bundles = [
        bundle for partition in partitions_by_dataset.values() for bundle in partition["train"]
    ]
    validation_bundles = [
        bundle for partition in partitions_by_dataset.values() for bundle in partition["validation"]
    ]
    test_bundles = [
        bundle for partition in partitions_by_dataset.values() for bundle in partition["test"]
    ]

    actor_config = _actor_config(settings["actor_critic"], use_environment_memory=True)
    no_memory_config = _actor_config(settings["actor_critic"], use_environment_memory=False)
    mln_config = _mln_config(settings["mln"])
    objective_config = ObjectiveConfig(**dict(settings["objective"]))
    baseline_config = BaselineConfig(
        **{
            key: value
            for key, value in dict(settings["baselines"]).items()
            if key in BaselineConfig.__dataclass_fields__
        }
    )
    conditional_config = _conditional_config(settings["conditional_removal"])
    efficiency_config = dict(settings["efficiency_control"])
    configured_algorithm_seeds = {int(value) for value in settings["algorithm_seeds"]}
    efficiency_seeds = {
        int(value) for value in efficiency_config["algorithm_seeds"]
    }.intersection(configured_algorithm_seeds)
    efficiency_budgets = tuple(int(value) for value in efficiency_config["refit_budgets"])
    final_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    actor_steps: list[dict[str, Any]] = []
    baseline_steps: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    training_rows: list[dict[str, Any]] = []
    resource_rows: list[dict[str, Any]] = []
    access_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    fidelity_rows: list[dict[str, Any]] = []
    source_rows_diagnostic: list[dict[str, Any]] = []
    source_diagnostic_lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    source_result_rows: list[dict[str, Any]] = []
    pruning_rows: list[dict[str, Any]] = []
    pruning_prediction_rows: list[dict[str, Any]] = []
    pruning_resource_rows: list[dict[str, Any]] = []
    cmu_rows: list[dict[str, Any]] = []
    efficiency_rows: list[dict[str, Any]] = []
    efficiency_resource_rows: list[dict[str, Any]] = []

    for bundle in test_bundles:
        diagnostics = _source_diagnostics(
            bundle,
            run_id=f"{run_id}::{bundle.world.world_id}::source-diagnostic",
            mln_config=mln_config,
            objective_config=objective_config,
        )
        source_rows_diagnostic.extend(diagnostics)
        source_diagnostic_lookup.update(
            {
                (str(row["dataset"]), str(row["task_id"]), str(row["proposal_source"])): row
                for row in diagnostics
            }
        )

    def record_search(
        *,
        bundle: TemporalBundle,
        result: SearchResult,
        method: str,
        seed: int,
        method_run: str,
        evidence_tier: str,
        measurement: ResourceMeasurement,
        variant: str = "primary",
        proposal_source: str = "mixed",
        is_actor: bool = False,
    ) -> None:
        if not _finite_result(result):
            raise FloatingPointError(f"Non-finite result for {method_run}")
        row = _result_row(
            bundle,
            result,
            method=method,
            seed=seed,
            run_id=method_run,
            evidence_tier=evidence_tier,
            measurement=measurement,
            config_hash=config_hash,
            code_hash=code_hash,
            variant=variant,
            proposal_source=proposal_source,
        )
        final_rows.append(row)
        prediction_rows.extend(
            _prediction_rows(
                bundle,
                result,
                method=method,
                seed=seed,
                run_id=method_run,
                evidence_tier=evidence_tier,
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
                evidence_tier=evidence_tier,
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
        step_rows = actor_steps if is_actor else baseline_steps
        step_rows.extend(
            {
                **step,
                "run_id": method_run,
                "dataset": bundle.dataset,
                "task_id": bundle.task_id,
                "world_id": bundle.world.world_id,
                "method": method,
                "seed": int(seed),
                "variant": variant,
                "used_test_for_selection": False,
                "evidence_tier": evidence_tier,
                "config_hash": config_hash,
                "code_hash": code_hash,
                "status": "complete",
            }
            for step in result.step_records
        )
        resource_rows.append(
            {
                "run_id": method_run,
                "dataset": bundle.dataset,
                "task_id": bundle.task_id,
                "world_id": bundle.world.world_id,
                "method": method,
                "seed": int(seed),
                "variant": variant,
                "unit": "search_and_final_report",
                "wall_clock_seconds": measurement.wall_clock_seconds,
                "peak_python_bytes": measurement.peak_python_bytes,
                "peak_cuda_bytes": measurement.peak_cuda_bytes,
                "search_step_count": len(result.step_records),
                "mln_refit_count": len(result.fit_records),
                "grounding_count": int(sum(row.get("grounding_count", 0) for row in result.fit_records)),
                "f1_scored_action_count": int(sum(int(row.get("valid_action_count", 0)) for row in result.step_records)),
                "f2_full_refit_count": int(sum(bool(row.get("full_mln_refit", False)) for row in result.step_records)),
                "used_test_for_selection": False,
                "used_test_splits": _json(["D_id_test", "D_ood_test"]),
                "evidence_tier": evidence_tier,
                "config_hash": config_hash,
                "code_hash": code_hash,
                "status": "complete",
            }
        )
        if is_actor:
            full_refits = int(sum(bool(row.get("full_mln_refit", False)) for row in result.step_records))
            f1_scored = int(sum(int(row.get("valid_action_count", 0)) for row in result.step_records))
            fidelity_rows.append(
                {
                    "run_id": method_run,
                    "dataset": bundle.dataset,
                    "task_id": bundle.task_id,
                    "world_id": bundle.world.world_id,
                    "method": method,
                    "seed": int(seed),
                    "f0_compiler_candidate_count": len(bundle.world.candidate_order),
                    "f1_scored_action_count": f1_scored,
                    "f2_actual_full_refit_count": full_refits,
                    "f2_exhaustive_full_refit_count": f1_scored,
                    "estimated_full_refits_avoided": max(0, f1_scored - full_refits),
                    "used_test_splits": _json([]),
                    "config_hash": config_hash,
                    "code_hash": code_hash,
                    "status": "complete",
                }
            )

    def record_efficiency_control(
        *,
        bundle: TemporalBundle,
        result: SearchResult,
        method: str,
        seed: int,
        method_run: str,
        measurement: ResourceMeasurement,
        refit_budget: int,
        control: str,
        initial_action_limit: int | None = None,
    ) -> None:
        if not _finite_result(result):
            raise FloatingPointError(f"Non-finite efficiency result for {method_run}")
        row = _result_row(
            bundle,
            result,
            method=method,
            seed=seed,
            run_id=method_run,
            evidence_tier=str(efficiency_config["evidence_tier"]),
            measurement=measurement,
            config_hash=config_hash,
            code_hash=code_hash,
            variant="efficiency_control",
        )
        f1_scored = int(
            sum(int(step.get("valid_action_count", 0)) for step in result.step_records)
        )
        f2_refits = int(
            sum(bool(step.get("full_mln_refit", False)) for step in result.step_records)
        )
        row.update(
            {
                "control": control,
                "refit_budget": int(refit_budget),
                "initial_action_limit": (
                    int(initial_action_limit) if initial_action_limit is not None else ""
                ),
                "f1_scored_action_count": f1_scored,
                "actual_f2_candidate_refit_count": f2_refits,
                "used_test_for_selection": False,
            }
        )
        efficiency_rows.append(row)
        efficiency_resource_rows.append(
            {
                "run_id": method_run,
                "dataset": bundle.dataset,
                "task_id": bundle.task_id,
                "world_id": bundle.world.world_id,
                "method": method,
                "seed": int(seed),
                "variant": "efficiency_control",
                "control": control,
                "refit_budget": int(refit_budget),
                "initial_action_limit": (
                    int(initial_action_limit) if initial_action_limit is not None else ""
                ),
                "wall_clock_seconds": measurement.wall_clock_seconds,
                "peak_python_bytes": measurement.peak_python_bytes,
                "peak_cuda_bytes": measurement.peak_cuda_bytes,
                "f1_scored_action_count": f1_scored,
                "actual_f2_candidate_refit_count": f2_refits,
                "mln_fit_record_count": len(result.fit_records),
                "used_test_for_selection": False,
                "used_test_splits": _json(["D_id_test", "D_ood_test"]),
                "evidence_tier": str(efficiency_config["evidence_tier"]),
                "config_hash": config_hash,
                "code_hash": code_hash,
                "status": "complete",
            }
        )
        access_rows.extend(
            _access_rows(
                bundle,
                result,
                method=method,
                seed=seed,
                run_id=method_run,
                evidence_tier=str(efficiency_config["evidence_tier"]),
                config_hash=config_hash,
                code_hash=code_hash,
            )
        )

    def train_dataset_models(
        dataset: str,
        partition: Mapping[str, Sequence[TemporalBundle]],
        seed: int,
    ) -> dict[str, Any]:
        train_worlds = [bundle.world for bundle in partition["train"]]
        validation_worlds = [bundle.world for bundle in partition["validation"]]
        core_train_run = f"{run_id}::{dataset}::core-train::{seed}"
        core_training, core_training_measurement = _measure(
            lambda: train_actor_critic(
                train_worlds,
                seed=seed,
                config=actor_config,
                mln_config=mln_config,
                objective_config=objective_config,
                run_id=core_train_run,
                validation_worlds=validation_worlds,
            )
        )
        core_policy, core_train_steps, core_episodes = core_training
        actor_steps.extend(
            {
                **row,
                "run_id": core_train_run,
                "dataset": dataset,
                "task_id": "TRAINING",
                "method": CORE_METHOD,
                "variant": "training",
                "used_test_for_selection": False,
                "evidence_tier": settings["evidence_tier"],
                "config_hash": config_hash,
                "code_hash": code_hash,
                "status": "complete",
            }
            for row in core_train_steps
        )
        episode_rows.extend(
            {
                **row,
                "run_id": core_train_run,
                "dataset": dataset,
                "method": CORE_METHOD,
                "variant": "training",
                "used_test_for_selection": False,
                "evidence_tier": settings["evidence_tier"],
                "config_hash": config_hash,
                "code_hash": code_hash,
                "status": "complete",
            }
            for row in core_episodes
        )
        training_rows.append(
            {
                "run_id": core_train_run,
                "dataset": dataset,
                "method": CORE_METHOD,
                "seed": seed,
                "training_step_count": int(core_policy.training_steps),
                "selected_epoch": int(core_policy.selected_epoch),
                "selected_validation_score": float(core_policy.selected_validation_score),
                "wall_clock_seconds": core_training_measurement.wall_clock_seconds,
                "peak_python_bytes": core_training_measurement.peak_python_bytes,
                "peak_cuda_bytes": core_training_measurement.peak_cuda_bytes,
                "used_test_splits": _json([]),
                "evidence_tier": settings["evidence_tier"],
                "config_hash": config_hash,
                "code_hash": code_hash,
                "status": "complete",
            }
        )
        linear_run = f"{run_id}::{dataset}::linear-ranker-train::{seed}"
        linear_ranker, linear_ranker_measurement = _measure(
            lambda: train_action_ranker(
                train_worlds,
                seed=seed,
                baseline_config=baseline_config,
                mln_config=mln_config,
                objective_config=objective_config,
                run_id=linear_run,
            )
        )
        neural_run = f"{run_id}::{dataset}::neural-ranker-train::{seed}"
        neural_ranker, neural_ranker_measurement = _measure(
            lambda: train_neural_action_ranker(
                train_worlds,
                seed=seed,
                baseline_config=baseline_config,
                mln_config=mln_config,
                objective_config=objective_config,
                run_id=neural_run,
                hidden_dim=int(settings["baselines"]["neural_ranker_hidden_dim"]),
                epochs=int(settings["baselines"]["neural_ranker_epochs"]),
                learning_rate=float(settings["baselines"]["neural_ranker_learning_rate"]),
            )
        )
        for method, ranker, measurement, model_run in (
            ("Learned-ranker", linear_ranker, linear_ranker_measurement, linear_run),
            ("Neural-rule-ranker", neural_ranker, neural_ranker_measurement, neural_run),
        ):
            training_rows.append(
                {
                    "run_id": model_run,
                    "dataset": dataset,
                    "method": method,
                    "seed": seed,
                    "training_row_count": int(ranker.training_row_count),
                    "wall_clock_seconds": measurement.wall_clock_seconds,
                    "peak_python_bytes": measurement.peak_python_bytes,
                    "peak_cuda_bytes": measurement.peak_cuda_bytes,
                    "used_test_splits": _json([]),
                    "evidence_tier": settings["evidence_tier"],
                    "config_hash": config_hash,
                    "code_hash": code_hash,
                    "status": "complete",
                }
            )
        unmasked_training, _ = _measure(
            lambda: train_actor_critic(
                [_unmasked_bundle(bundle).world for bundle in partition["train"]],
                seed=seed,
                config=actor_config,
                mln_config=mln_config,
                objective_config=objective_config,
                run_id=f"{run_id}::{dataset}::unmasked-train::{seed}",
                validation_worlds=[
                    _unmasked_bundle(bundle).world for bundle in partition["validation"]
                ],
            )
        )
        no_memory_training, _ = _measure(
            lambda: train_actor_critic(
                train_worlds,
                seed=seed,
                config=no_memory_config,
                mln_config=mln_config,
                objective_config=objective_config,
                run_id=f"{run_id}::{dataset}::no-memory-train::{seed}",
                validation_worlds=validation_worlds,
            )
        )
        leaky_training, _ = _measure(
            lambda: train_actor_critic(
                [_validation_as_policy_bundle(bundle).world for bundle in partition["train"]],
                seed=seed,
                config=actor_config,
                mln_config=mln_config,
                objective_config=objective_config,
                run_id=f"{run_id}::{dataset}::dval-as-policy-train::{seed}",
                validation_worlds=[
                    _validation_as_policy_bundle(bundle).world
                    for bundle in partition["validation"]
                ],
            )
        )
        return {
            "core": core_policy,
            "linear": linear_ranker,
            "neural": neural_ranker,
            "unmasked": unmasked_training[0],
            "no_memory": no_memory_training[0],
            "leaky": leaky_training[0],
        }

    for algorithm_seed in settings["algorithm_seeds"]:
        seed = int(algorithm_seed)
        models_by_dataset = {
            dataset: train_dataset_models(dataset, partition, seed)
            for dataset, partition in sorted(partitions_by_dataset.items())
        }
        for bundle in test_bundles:
            models = models_by_dataset[bundle.dataset]
            core_policy = models["core"]
            linear_ranker = models["linear"]
            neural_ranker = models["neural"]
            unmasked_policy = models["unmasked"]
            no_memory_policy = models["no_memory"]
            leaky_policy = models["leaky"]
            core_run = f"{run_id}::{bundle.world.world_id}::{CORE_METHOD}::{seed}"
            core_result, core_measurement = _measure(
                lambda: evaluate_actor_critic_policy(
                    bundle.world,
                    core_policy,
                    seed=seed,
                    config=actor_config,
                    mln_config=mln_config,
                    objective_config=objective_config,
                    run_id=core_run,
                )
            )
            record_search(
                bundle=bundle,
                result=core_result,
                method=CORE_METHOD,
                seed=seed,
                method_run=core_run,
                evidence_tier=str(settings["evidence_tier"]),
                measurement=core_measurement,
                is_actor=True,
            )
            if seed in efficiency_seeds:
                for refit_budget in efficiency_budgets:
                    budget_bundle = _with_refit_budget(bundle, refit_budget)
                    budget_core_run = (
                        f"{run_id}::{bundle.world.world_id}::Core-budget-{refit_budget}::{seed}"
                    )
                    budget_core_result, budget_core_measurement = _measure(
                        lambda budget_bundle=budget_bundle, budget_core_run=budget_core_run: evaluate_actor_critic_policy(
                            budget_bundle.world,
                            core_policy,
                            seed=seed,
                            config=actor_config,
                            mln_config=mln_config,
                            objective_config=objective_config,
                            run_id=budget_core_run,
                        )
                    )
                    record_efficiency_control(
                        bundle=budget_bundle,
                        result=budget_core_result,
                        method=CORE_METHOD,
                        seed=seed,
                        method_run=budget_core_run,
                        measurement=budget_core_measurement,
                        refit_budget=refit_budget,
                        control="f0_f1_f2_budget_sweep",
                    )
                    budget_greedy_run = (
                        f"{run_id}::{bundle.world.world_id}::Greedy-budget-{refit_budget}::{seed}"
                    )
                    budget_greedy_result, budget_greedy_measurement = _measure(
                        lambda budget_bundle=budget_bundle, budget_greedy_run=budget_greedy_run: run_baseline_search(
                            budget_bundle.world,
                            "Greedy",
                            seed=seed,
                            baseline_config=baseline_config,
                            mln_config=mln_config,
                            objective_config=objective_config,
                            run_id=budget_greedy_run,
                        )
                    )
                    record_efficiency_control(
                        bundle=budget_bundle,
                        result=budget_greedy_result,
                        method="Greedy",
                        seed=seed,
                        method_run=budget_greedy_run,
                        measurement=budget_greedy_measurement,
                        refit_budget=refit_budget,
                        control="f0_f1_f2_budget_sweep",
                    )
                exhaustive_run = f"{run_id}::{bundle.world.world_id}::Exhaustive-F2::{seed}"
                exhaustive_result, exhaustive_measurement = _measure(
                    lambda exhaustive_run=exhaustive_run: _exhaustive_initial_f2_result(
                        bundle,
                        method="Exhaustive-F2-initial",
                        seed=seed,
                        run_id=exhaustive_run,
                        mln_config=mln_config,
                        objective_config=objective_config,
                        action_limit=int(efficiency_config["exhaustive_initial_action_limit"]),
                    )
                )
                record_efficiency_control(
                    bundle=bundle,
                    result=exhaustive_result,
                    method="Exhaustive-F2-initial",
                    seed=seed,
                    method_run=exhaustive_run,
                    measurement=exhaustive_measurement,
                    refit_budget=int(efficiency_config["exhaustive_initial_action_limit"]),
                    control="full_fidelity_initial_action_enumerator",
                    initial_action_limit=int(efficiency_config["exhaustive_initial_action_limit"]),
                )
            for method, ranker in (
                ("Random", None),
                ("Greedy", None),
                ("Beam", None),
                ("Support-rule-miner", None),
                ("Learned-ranker", linear_ranker),
                ("Neural-rule-ranker", neural_ranker),
            ):
                method_run = f"{run_id}::{bundle.world.world_id}::{method}::{seed}"
                result, measurement = _measure(
                    lambda method=method, ranker=ranker, method_run=method_run: run_baseline_search(
                        bundle.world,
                        method,
                        seed=seed,
                        baseline_config=baseline_config,
                        mln_config=mln_config,
                        objective_config=objective_config,
                        run_id=method_run,
                        ranker=ranker,
                    )
                )
                record_search(
                    bundle=bundle,
                    result=result,
                    method=method,
                    seed=seed,
                    method_run=method_run,
                    evidence_tier=str(settings["evidence_tier"]),
                    measurement=measurement,
                )
            unmasked_bundle = _unmasked_bundle(bundle)
            unmasked_run = f"{run_id}::{bundle.world.world_id}::{UNMASKED_METHOD}::{seed}"
            unmasked_result, unmasked_measurement = _measure(
                lambda: evaluate_actor_critic_policy(
                    unmasked_bundle.world,
                    unmasked_policy,
                    seed=seed,
                    config=actor_config,
                    mln_config=mln_config,
                    objective_config=objective_config,
                    run_id=unmasked_run,
                )
            )
            record_search(
                bundle=unmasked_bundle,
                result=unmasked_result,
                method=UNMASKED_METHOD,
                seed=seed,
                method_run=unmasked_run,
                evidence_tier=str(settings["evidence_tier"]),
                measurement=unmasked_measurement,
                variant="primary",
                is_actor=True,
            )
            no_memory_run = f"{run_id}::{bundle.world.world_id}::{NO_MEMORY_METHOD}::{seed}"
            no_memory_result, no_memory_measurement = _measure(
                lambda: evaluate_actor_critic_policy(
                    bundle.world,
                    no_memory_policy,
                    seed=seed,
                    config=no_memory_config,
                    mln_config=mln_config,
                    objective_config=objective_config,
                    run_id=no_memory_run,
                )
            )
            record_search(
                bundle=bundle,
                result=no_memory_result,
                method=NO_MEMORY_METHOD,
                seed=seed,
                method_run=no_memory_run,
                evidence_tier=str(settings["evidence_tier"]),
                measurement=no_memory_measurement,
                is_actor=True,
            )
            leaky_bundle = _validation_as_policy_bundle(bundle)
            leaky_run = f"{run_id}::{bundle.world.world_id}::{LEAKY_POLICY_METHOD}::{seed}"
            leaky_result, leaky_measurement = _measure(
                lambda: evaluate_actor_critic_policy(
                    leaky_bundle.world,
                    leaky_policy,
                    seed=seed,
                    config=actor_config,
                    mln_config=mln_config,
                    objective_config=objective_config,
                    run_id=leaky_run,
                )
            )
            record_search(
                bundle=leaky_bundle,
                result=leaky_result,
                method=LEAKY_POLICY_METHOD,
                seed=seed,
                method_run=leaky_run,
                evidence_tier="DEVELOPMENT_CONTROL_NOT_CONFIRMATION",
                measurement=leaky_measurement,
                variant="policy_validation_separation_diagnostic",
                is_actor=True,
            )
            for source, label in SOURCE_LABELS.items():
                source_bundle = _source_pool_bundle(bundle, source)
                source_run = f"{run_id}::{bundle.world.world_id}::{CORE_METHOD}::{source}::{seed}"
                source_result, source_measurement = _measure(
                    lambda source_bundle=source_bundle, source_run=source_run: evaluate_actor_critic_policy(
                        source_bundle.world,
                        core_policy,
                        seed=seed,
                        config=actor_config,
                        mln_config=mln_config,
                        objective_config=objective_config,
                        run_id=source_run,
                    )
                )
                source_row = _result_row(
                    source_bundle,
                    source_result,
                    method=CORE_METHOD,
                    seed=seed,
                    run_id=source_run,
                    evidence_tier=str(settings["evidence_tier"]),
                    measurement=source_measurement,
                    config_hash=config_hash,
                    code_hash=code_hash,
                    variant="source_pool_ablation",
                    proposal_source=label,
                )
                diagnostic = source_diagnostic_lookup[
                    (source_bundle.dataset, source_bundle.task_id, label)
                ]
                accepted_edit_count = int(
                    sum(bool(step.get("accepted", False)) for step in source_result.step_records)
                )
                source_row.update(
                    {
                        "candidate_count": int(diagnostic["candidate_count"]),
                        "admissible_candidate_count": int(diagnostic["admissible_candidate_count"]),
                        "schema_valid_rate": float(diagnostic["schema_valid_rate"]),
                        "canonicalization_consistency_rate": float(
                            diagnostic["canonicalization_consistency_rate"]
                        ),
                        "valid_edit_ratio": float(diagnostic["valid_edit_ratio"]),
                        "candidate_recall_at_3": float(diagnostic["candidate_recall_at_3"]),
                        "accepted_edit_count": accepted_edit_count,
                        "accepted_edit_ratio": accepted_edit_count
                        / max(1, len(source_result.step_records)),
                    }
                )
                source_result_rows.append(source_row)
                prediction_rows.extend(
                    _prediction_rows(
                        source_bundle,
                        source_result,
                        method=CORE_METHOD,
                        seed=seed,
                        run_id=source_run,
                        evidence_tier=str(settings["evidence_tier"]),
                        config_hash=config_hash,
                        code_hash=code_hash,
                    )
                )
                access_rows.extend(
                    _access_rows(
                        source_bundle,
                        source_result,
                        method=CORE_METHOD,
                        seed=seed,
                        run_id=source_run,
                        evidence_tier=str(settings["evidence_tier"]),
                        config_hash=config_hash,
                        code_hash=code_hash,
                    )
                )
                trace_rows.extend(
                    _trace_rows(
                        source_bundle,
                        source_result,
                        method=CORE_METHOD,
                        seed=seed,
                        run_id=source_run,
                        config_hash=config_hash,
                        code_hash=code_hash,
                    )
                )
                resource_rows.append(
                    {
                        "run_id": source_run,
                        "dataset": source_bundle.dataset,
                        "task_id": source_bundle.task_id,
                        "world_id": source_bundle.world.world_id,
                        "method": CORE_METHOD,
                        "seed": int(seed),
                        "variant": "source_pool_ablation",
                        "proposal_source": label,
                        "unit": "source_pool_search_and_final_report",
                        "wall_clock_seconds": source_measurement.wall_clock_seconds,
                        "peak_python_bytes": source_measurement.peak_python_bytes,
                        "peak_cuda_bytes": source_measurement.peak_cuda_bytes,
                        "search_step_count": len(source_result.step_records),
                        "mln_refit_count": len(source_result.fit_records),
                        "grounding_count": int(sum(row.get("grounding_count", 0) for row in source_result.fit_records)),
                        "f1_scored_action_count": int(sum(int(row.get("valid_action_count", 0)) for row in source_result.step_records)),
                        "f2_full_refit_count": int(sum(bool(row.get("full_mln_refit", False)) for row in source_result.step_records)),
                        "used_test_for_selection": False,
                        "used_test_splits": _json(["D_id_test", "D_ood_test"]),
                        "evidence_tier": str(settings["evidence_tier"]),
                        "config_hash": config_hash,
                        "code_hash": code_hash,
                        "status": "complete",
                    }
                )
            if seed in {int(value) for value in settings["conditional_removal"]["algorithm_seeds"]}:
                rows, predictions, resources, cmu = _conditional_removal_controls(
                    bundle,
                    core_result,
                    seed=seed,
                    run_id=f"{run_id}::{bundle.world.world_id}::removal::{seed}",
                    mln_config=mln_config,
                    objective_config=objective_config,
                    conditional_config=conditional_config,
                    evidence_tier=str(settings["evidence_tier"]),
                    config_hash=config_hash,
                    code_hash=code_hash,
                )
                pruning_rows.extend(rows)
                pruning_prediction_rows.extend(predictions)
                pruning_resource_rows.extend(resources)
                cmu_rows.extend(cmu)

    source_result_rows = [
        {**row, "config_hash": config_hash, "code_hash": code_hash, "status": "complete"}
        for row in source_result_rows
    ]
    all_final_rows = [*final_rows, *source_result_rows, *pruning_rows]
    all_prediction_rows = [*prediction_rows, *pruning_prediction_rows]
    all_resource_rows = [*resource_rows, *pruning_resource_rows, *efficiency_resource_rows]
    final_frame = pd.DataFrame(all_final_rows)
    if final_frame.empty:
        raise RuntimeError("The evidence upgrade produced no final results")
    numeric = final_frame.select_dtypes(include=[np.number])
    if not _all_present_numeric_values_finite(final_frame):
        raise FloatingPointError("Evidence-upgrade final ledger contains non-finite values")
    expected_primary_methods = {
        CORE_METHOD,
        UNMASKED_METHOD,
        NO_MEMORY_METHOD,
        "Random",
        "Greedy",
        "Beam",
        "Support-rule-miner",
        "Learned-ranker",
        "Neural-rule-ranker",
    }
    primary = final_frame[final_frame["variant"].astype(str).eq("primary")]
    expected_primary_rows = len(test_bundles) * len(settings["algorithm_seeds"]) * len(expected_primary_methods)
    matrix_complete = bool(
        set(primary["method"].astype(str)) == expected_primary_methods
        and len(primary) == expected_primary_rows
        and not primary.duplicated(["task_id", "method", "seed"]).any()
    )
    access_frame = pd.DataFrame(access_rows)
    selection_leakage = bool(
        not access_frame.empty
        and (
            access_frame[access_frame["test_access"].astype(bool)]["purpose"].astype(str)
            .ne("final_report")
            .any()
        )
    )
    source_diag_frame = pd.DataFrame(source_rows_diagnostic)
    trace_frame = pd.DataFrame(trace_rows)
    efficiency_frame = pd.DataFrame(efficiency_rows)
    expected_efficiency_rows = len(test_bundles) * len(efficiency_seeds) * (
        2 * len(efficiency_budgets) + 1
    )
    if expected_efficiency_rows == 0:
        efficiency_complete = bool(efficiency_frame.empty)
    else:
        efficiency_complete = bool(
            len(efficiency_frame) == expected_efficiency_rows
            and not efficiency_frame.empty
            and not efficiency_frame.duplicated(
                ["dataset", "task_id", "method", "seed", "refit_budget", "control"]
            ).any()
            and _all_present_numeric_values_finite(efficiency_frame)
            and not efficiency_frame["used_test_for_selection"].astype(bool).any()
        )
    stats_rows = _paired_statistics(
        final_frame,
        run_id=run_id,
        confidence_level=float(settings["statistics"]["confidence_level"]),
        bootstrap_repeats=int(settings["statistics"]["bootstrap_repeats"]),
        bootstrap_seed=int(settings["statistics"]["bootstrap_seed"]),
        evidence_tier=str(settings["evidence_tier"]),
    )
    canonical_rows = _canonicalization_cost_rows(
        ledger,
        run_id=run_id,
        config_hash=config_hash,
        code_hash=code_hash,
    )
    _write_json(staging / "config.json", {"run_id": run_id, "settings": settings, "config_hash": config_hash, "code_hash": code_hash})
    _write_csv(staging / "sources" / "source_manifest.csv", source_rows)
    _write_csv(staging / "temporal" / "target_selection.csv", target_rows)
    _write_csv(staging / "temporal" / "worlds.csv", world_rows)
    _write_csv(staging / "temporal" / "candidates.csv", candidate_rows)
    _write_csv(staging / "final_results.csv", all_final_rows)
    _write_csv(staging / "predictions.csv", all_prediction_rows)
    _write_csv(staging / "search" / "actor_critic_steps.csv", actor_steps)
    _write_csv(staging / "search" / "baseline_steps.csv", baseline_steps)
    _write_csv(staging / "training" / "episodes.csv", episode_rows)
    _write_csv(staging / "training" / "summary.csv", training_rows)
    _write_csv(staging / "timing" / "resource_usage.csv", all_resource_rows)
    _write_csv(staging / "timing" / "fidelity_cost.csv", fidelity_rows)
    _write_csv(staging / "efficiency" / "budget_sweep_results.csv", efficiency_rows)
    _write_csv(staging / "efficiency" / "budget_sweep_resource_usage.csv", efficiency_resource_rows)
    _write_csv(staging / "sources" / "proposal_diagnostics.csv", source_rows_diagnostic)
    _write_csv(staging / "sources" / "source_pool_results.csv", source_result_rows)
    _write_csv(staging / "conditional_removal" / "results.csv", pruning_rows)
    _write_csv(staging / "conditional_removal" / "rule_diagnostics.csv", cmu_rows)
    _write_csv(staging / "audits" / "data_access.csv", access_rows)
    _write_csv(staging / "audits" / "edit_trace.csv", trace_rows)
    _write_csv(staging / "audits" / "canonicalization_cost.csv", canonical_rows)
    _write_csv(staging / "statistics" / "paired_tests.csv", stats_rows)
    summary = {
        "run_id": run_id,
        "protocol_version": settings["protocol_version"],
        "evidence_tier": settings["evidence_tier"],
        "config_hash": config_hash,
        "code_hash": code_hash,
        "dataset_count": len({bundle.dataset for bundle in bundles}),
        "predeclared_target_task_count": len(bundles),
        "training_task_count": len(train_bundles),
        "validation_task_count": len(validation_bundles),
        "frozen_temporal_test_task_count": len(test_bundles),
        "algorithm_seed_count": len(settings["algorithm_seeds"]),
        "primary_final_row_count": int(len(primary)),
        "primary_matrix_complete": matrix_complete,
        "all_models_converged": bool(final_frame["model_converged"].astype(bool).all()),
        "all_numeric_finite": _all_present_numeric_values_finite(final_frame),
        "future_test_used_for_selection": False,
        "data_access_audit_pass": not selection_leakage,
        "source_diagnostic_no_test_access": bool(
            source_diag_frame.empty
            or source_diag_frame["used_test_splits"].astype(str).eq("[]").all()
        ),
        "trace_completeness": float(trace_frame["trace_complete"].astype(bool).mean()) if not trace_frame.empty else 1.0,
        "canonicalization_group_count": int(len(canonical_rows)),
        "conditional_removal_control_row_count": int(len(pruning_rows)),
        "efficiency_control_row_count": int(len(efficiency_rows)),
        "efficiency_control_expected_row_count": int(expected_efficiency_rows),
        "efficiency_control_complete": efficiency_complete,
        "paired_statistic_row_count": int(len(stats_rows)),
    }
    summary["all_checks_pass"] = bool(
        summary["primary_matrix_complete"]
        and summary["all_models_converged"]
        and summary["all_numeric_finite"]
        and not summary["future_test_used_for_selection"]
        and summary["data_access_audit_pass"]
        and summary["source_diagnostic_no_test_access"]
        and summary["trace_completeness"] == 1.0
        and summary["efficiency_control_complete"]
    )
    _write_json(staging / "run_summary.json", summary)
    _upgrade_manifest(staging, run_id=run_id, config_hash=config_hash, code_hash=code_hash)
    if not summary["all_checks_pass"]:
        raise RuntimeError(f"Evidence-upgrade automatic checks failed: {summary}")
    target = ledger / "evidence_upgrade"
    backup = root / "tmp" / "evidence_upgrade_previous" / staging_key
    if backup.exists():
        shutil.rmtree(backup)
    if target.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        target.replace(backup)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging.replace(target)
    if backup.exists():
        shutil.rmtree(backup)
    _update_root_manifest(ledger, run_id=run_id, config_hash=config_hash, code_hash=code_hash)
    return summary


def refresh_upgrade_derived_audits(
    *,
    project_root: str | Path,
    ledger_root: str | Path,
) -> dict[str, Any]:
    """Refresh cheap, non-predictive mechanism audits without rerunning MLN fits."""

    root = Path(project_root).resolve()
    ledger = Path(ledger_root).resolve()
    target = ledger / "evidence_upgrade"
    summary_path = target / "run_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    run_id = str(summary["run_id"])
    config_hash = str(summary["config_hash"])
    run_code_hash = str(summary["code_hash"])
    canonical_rows = _canonicalization_cost_rows(
        ledger,
        run_id=run_id,
        config_hash=config_hash,
        code_hash=run_code_hash,
    )
    mask_rows = _hard_mask_stress_rows(
        ledger,
        run_id=run_id,
        config_hash=config_hash,
        code_hash=run_code_hash,
    )
    _write_csv(target / "audits" / "canonicalization_cost.csv", canonical_rows)
    _write_csv(target / "ablations" / "hard_mask_stress.csv", mask_rows)
    interface_summary_path = ledger / "audits" / "interface" / "interface_summary.json"
    if interface_summary_path.is_file():
        snapshot = json.loads(interface_summary_path.read_text(encoding="utf-8"))
        snapshot["source_ledger_path"] = "audits/interface/interface_summary.json"
        snapshot["used_test_splits"] = []
        _write_json(target / "audits" / "interface_summary_snapshot.json", snapshot)
    summary["canonicalization_group_count"] = int(len(canonical_rows))
    summary["canonicalization_audit_pass"] = bool(
        canonical_rows
        and all(row["all_canonical_edits_equal"] for row in canonical_rows)
        and all(int(row["source_count"]) == 4 for row in canonical_rows)
    )
    summary["hard_mask_stress_row_count"] = int(len(mask_rows))
    summary["hard_mask_rejection_observed"] = bool(
        mask_rows and any(float(row["hard_mask_rejection_rate"]) > 0.0 for row in mask_rows)
    )
    summary["derived_audit_refresh_code_hash"] = _module_hash(root)
    summary["all_checks_pass"] = bool(
        summary.get("all_checks_pass", False)
        and summary["canonicalization_audit_pass"]
        and summary["hard_mask_rejection_observed"]
    )
    _write_json(summary_path, summary)
    _upgrade_manifest(target, run_id=run_id, config_hash=config_hash, code_hash=run_code_hash)
    _update_root_manifest(ledger, run_id=run_id, config_hash=config_hash, code_hash=run_code_hash)
    if not summary["all_checks_pass"]:
        raise RuntimeError(f"Derived audit checks failed: {summary}")
    return summary

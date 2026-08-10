"""End-to-end grounded-MLN pilot for reproducible public relation datasets.

The pilot treats sampled link-prediction queries as target atoms.  Candidate
formulas are grounded from relation/path evidence available in the training
graph, while target labels are isolated into ``D_gen``, ``D_pol``, ``D_val``,
``D_id_test``, and ``D_ood_test``.  This keeps the existing MLN and
Actor--Critic implementation intact instead of substituting a KGE score or a
rule-feature classifier.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import shutil
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from .mln_backend import MLNFitConfig
from .rigorous_actor_critic import (
    ActorCriticConfig,
    SearchResult,
    evaluate_actor_critic_policy,
    train_actor_critic,
)
from .rigorous_baselines import BaselineConfig, run_baseline_search, train_action_ranker
from .rigorous_search import ObjectiveConfig, StructureEvaluator
from .rigorous_world import (
    DATA_ROLES,
    ROBUST_ENVIRONMENTS,
    DataAccessGuard,
    RelationalNetwork,
    RigorousWorld,
    RuleTemplate,
    WorldFactors,
    _build_edit_relations,
    _perturb_network,
    _rule_library,
    ground_network,
    stable_hash,
)


CORE_METHOD = "ConCF-MLN-Core"
BASELINE_METHODS = ("Greedy", "Beam", "Random", "Best-first", "Learned-ranker")
PYKEEN_DATASET_CLASSES = {
    "Kinships": "Kinships",
    "Nations": "Nations",
    "CoDEx-S": "CoDExSmall",
    "FB15k-237": "FB15k237",
    "WN18RR": "WN18RR",
    "UMLS": "UMLS",
    "DBpedia50": "DBpedia50",
}
UNRUN_REAL_DATASETS = ("UW-CSE", "Cora", "Protein")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _module_hash() -> str:
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parent
    for path in (
        Path(__file__).resolve(),
        root / "mln_backend.py",
        root / "rigorous_world.py",
        root / "rigorous_search.py",
        root / "rigorous_actor_critic.py",
        root / "rigorous_baselines.py",
    ):
        digest.update(path.name.encode("utf-8"))
        digest.update(_sha256(path).encode("ascii"))
    return digest.hexdigest()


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


def _write_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _slug(value: str) -> str:
    return "".join(character.lower() if character.isalnum() else "-" for character in value).strip("-")


def _strict_bool(values: pd.Series) -> bool:
    return bool(
        values.map(lambda value: str(value).strip().lower() in {"true", "1", "yes"}).all()
    )


def _any_strict_true(values: pd.Series) -> bool:
    return bool(
        values.map(lambda value: str(value).strip().lower() in {"true", "1", "yes"}).any()
    )


_OPTIONAL_METADATA_DEFAULTS: dict[str, dict[str, object]] = {
    "run_registry.csv": {
        "task_id": "GLOBAL",
        "error": "none",
    },
    "search/actor_critic_steps.csv": {
        "training_epoch": -1,
        "training_order_index": -1,
        "full_refit_budget_used": -1,
        "evaluation_branch_width": -1,
        "validation_candidate_count": -1,
    },
    "search/validation_checkpoints.csv": {
        "dataset": "GLOBAL",
        "task_id": "GLOBAL",
        "target_relation_id": -1,
        "target_relation_label": "GLOBAL",
    },
}


def _all_real_numeric_finite(root: Path) -> bool:
    for path in root.rglob("*.csv"):
        if path.name == "metadata_normalization_audit.csv" or path.stat().st_size <= 2:
            continue
        frame = pd.read_csv(path)
        numeric = frame.select_dtypes(include=[np.number])
        if not numeric.empty and not np.isfinite(numeric.to_numpy(dtype=float)).all():
            return False
    return True


def normalize_real_task_metadata(root: str | Path) -> list[dict[str, Any]]:
    """Replace only documented optional metadata blanks with explicit sentinels.

    Metric, loss, probability, and fitted-parameter columns are intentionally
    excluded. Each changed file/column is written to an immutable-style audit
    table so a rebuild can distinguish schema completion from an experiment.
    """

    root = Path(root).resolve()
    audit_rows: list[dict[str, Any]] = []
    for relative_path, defaults in _OPTIONAL_METADATA_DEFAULTS.items():
        path = root / relative_path
        if not path.is_file() or path.stat().st_size <= 2:
            continue
        frame = pd.read_csv(path)
        before_hash = _sha256(path)
        changed = False
        for column, default in defaults.items():
            if column not in frame:
                continue
            missing = int(frame[column].isna().sum())
            if isinstance(default, str):
                missing += int(frame[column].astype(str).str.strip().eq("").sum())
            if not missing:
                continue
            if isinstance(default, str):
                frame[column] = frame[column].fillna(default).astype(str)
                frame.loc[frame[column].str.strip().eq(""), column] = default
            else:
                frame[column] = pd.to_numeric(frame[column], errors="raise").fillna(default)
            changed = True
            audit_rows.append(
                {
                    "relative_path": relative_path,
                    "column": column,
                    "missing_value_count": missing,
                    "replacement": str(default),
                    "metrics_or_predictions_changed": False,
                    "reason": "explicit sentinel for optional heterogeneous-record metadata",
                    "before_sha256": before_hash,
                }
            )
        if changed:
            _write_frame(path, frame)
            after_hash = _sha256(path)
            for row in audit_rows:
                if row["relative_path"] == relative_path and "after_sha256" not in row:
                    row["after_sha256"] = after_hash
    if audit_rows:
        _write_csv(root / "audits" / "metadata_normalization_audit.csv", audit_rows)
    return audit_rows


def refresh_real_task_summary(root: str | Path) -> dict[str, Any]:
    root = Path(root).resolve()
    summary_path = root / "run_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    numeric_finite = _all_real_numeric_finite(root)
    requested_datasets = list(summary.get("datasets_requested", []))
    requested_task_count = int(summary.get("requested_target_task_count", 0))
    summary["numeric_finite"] = numeric_finite
    summary["all_checks_pass"] = bool(
        requested_datasets
        and int(summary.get("completed_dataset_count", 0)) == len(requested_datasets)
        and int(summary.get("completed_target_task_count", 0)) == requested_task_count
        and numeric_finite
        and bool(summary.get("leakage_audit_pass", False))
        and bool(summary.get("matrix_complete", False))
    )
    _write_json(summary_path, summary)
    return summary


@dataclass(frozen=True)
class QueryExample:
    query_id: str
    head_id: int
    relation_id: int
    tail_id: int
    label: int
    split: str
    ranking_group: str = ""


@dataclass(frozen=True)
class RealWorldBundle:
    world: RigorousWorld
    dataset: str
    task_id: str
    target_relation_id: int
    target_relation_label: str
    source_metadata: Mapping[str, Any]
    query_metadata: Mapping[str, tuple[Mapping[str, Any], ...]]


@dataclass(frozen=True)
class TargetRelationSelection:
    """A target fixed without inspecting frozen test labels."""

    relation_id: int
    selection_rank: int
    training_positive_count: int
    validation_positive_count: int
    training_pair_density: float


def load_real_task_settings(config_path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("The experiment configuration must be a mapping")
    pilot = dict(payload.get("real_task_pilot", {}))
    rigorous = dict(payload.get("rigorous_experiment", {}))
    required = {
        "datasets",
        "tasks_per_dataset",
        "target_selection_protocol",
        "algorithm_seeds",
        "base_seed",
        "max_positive_per_role",
        "network_atom_count",
        "candidate_count",
        "candidate_selection_protocol",
        "body_relation_count",
        "body_relation_selection_protocol",
        "body_relation_feature_protocol",
        "refit_budget",
        "support_threshold",
        "actor_critic",
    }
    missing = sorted(required - set(pilot))
    if missing:
        raise ValueError(f"real_task_pilot lacks required settings: {missing}")
    if not rigorous:
        raise ValueError("rigorous_experiment settings are required for MLN/objective defaults")
    unknown = set(pilot["datasets"]) - set(PYKEEN_DATASET_CLASSES)
    if unknown:
        raise ValueError(f"Unsupported public pilot datasets: {sorted(unknown)}")
    if int(pilot["tasks_per_dataset"]) <= 0 or int(pilot["network_atom_count"]) <= 1:
        raise ValueError("real_task_pilot task and network sizes must be positive")
    if (
        str(pilot["target_selection_protocol"])
        != "training_frequency_with_validation_eligibility_no_frozen_test_selection"
    ):
        raise ValueError("real_task_pilot must use the frozen-test-safe target selection protocol")
    if str(pilot["candidate_selection_protocol"]) != "support_stratified_by_kind":
        raise ValueError("real_task_pilot must use the fixed support-stratified candidate protocol")
    if str(pilot["body_relation_selection_protocol"]) not in {
        "d_gen_association_ranked",
        "d_gen_feature_association_ranked_with_target_inverse",
    }:
        raise ValueError("real_task_pilot must use a D_gen-only body relation protocol")
    if str(pilot["body_relation_feature_protocol"]) not in {
        "bidirectional_direct_and_self_path",
        "bidirectional_direct_self_and_mixed_path",
    }:
        raise ValueError("real_task_pilot must use a documented bidirectional feature protocol")
    if int(pilot["body_relation_count"]) < 2:
        raise ValueError("real_task_pilot needs at least two body relations")
    return pilot, rigorous


def _load_dataset(dataset_name: str, cache_root: Path) -> Any:
    os.environ["PYKEEN_HOME"] = str(cache_root)
    from pykeen import datasets as pykeen_datasets

    class_name = PYKEEN_DATASET_CLASSES[dataset_name]
    return getattr(pykeen_datasets, class_name)()


def _triples(factory: Any) -> np.ndarray:
    return np.asarray(factory.mapped_triples.detach().cpu().numpy(), dtype=np.int64)


def _relation_targets(
    training: np.ndarray,
    validation: np.ndarray,
    *,
    entity_count: int,
    tasks_per_dataset: int,
    min_validation_positive: int,
) -> list[TargetRelationSelection]:
    """Predefine real-task targets from non-test data only.

    A frozen test split may establish whether a *preselected* task can be
    reported, but it must never be used to choose a more favorable relation.
    """

    train_counts = np.bincount(training[:, 1])
    validation_counts = np.bincount(validation[:, 1], minlength=len(train_counts))
    maximum_pairs = float(entity_count * entity_count)
    pretest = np.concatenate((training, validation), axis=0)
    candidates: list[tuple[int, int, int, float]] = []
    for relation_id in range(len(train_counts)):
        observed_pretest_pairs = {
            (int(head), int(tail))
            for head, relation, tail in pretest
            if int(relation) == relation_id
        }
        if (
            train_counts[relation_id] > 0
            and validation_counts[relation_id] >= min_validation_positive
            # A nearly saturated relation cannot support fair filtered negatives.
            and len(observed_pretest_pairs) <= 0.50 * maximum_pairs
        ):
            candidates.append(
                (
                    int(relation_id),
                    int(train_counts[relation_id]),
                    int(validation_counts[relation_id]),
                    float(len(observed_pretest_pairs) / maximum_pairs),
                )
            )
    ordered = sorted(candidates, key=lambda row: (-row[1], row[0]))[:tasks_per_dataset]
    return [
        TargetRelationSelection(
            relation_id=relation_id,
            selection_rank=rank,
            training_positive_count=train_count,
            validation_positive_count=validation_count,
            training_pair_density=density,
        )
        for rank, (relation_id, train_count, validation_count, density) in enumerate(ordered)
    ]


def _unique_pairs(triples: np.ndarray, relation_id: int) -> list[tuple[int, int]]:
    pairs = triples[triples[:, 1] == relation_id][:, (0, 2)]
    return sorted({(int(head), int(tail)) for head, tail in pairs})


def _take_pairs(
    pairs: Sequence[tuple[int, int]],
    count: int,
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    if len(pairs) < count:
        raise ValueError(f"Requested {count} positives, but only {len(pairs)} are available")
    indexes = rng.permutation(len(pairs))[:count]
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
        found = None
        for _ in range(10_000):
            if (index + len(negatives)) % 2:
                candidate = (int(rng.integers(entity_count)), tail)
            else:
                candidate = (head, int(rng.integers(entity_count)))
            if candidate not in used:
                found = candidate
                break
        if found is None:
            # Dense relations can exhaust all single-head or single-tail
            # corruptions for an individual positive. Fall back to an equally
            # filtered uniform pair; the protocol is recorded in the ledger.
            for _ in range(10_000):
                candidate = (int(rng.integers(entity_count)), int(rng.integers(entity_count)))
                if candidate not in used:
                    found = candidate
                    break
        if found is None:
            raise RuntimeError("Filtered negative sampling exhausted the entity-pair space")
        used.add(found)
        negatives.append(found)
    return negatives


def _labeled_queries(
    positives: Sequence[tuple[int, int]],
    *,
    dataset: str,
    task_id: str,
    relation_id: int,
    split: str,
    entity_count: int,
    known_positive_pairs: set[tuple[int, int]],
    rng: np.random.Generator,
) -> list[QueryExample]:
    negatives = _sample_negative_pairs(
        positives,
        entity_count=entity_count,
        known_positive_pairs=known_positive_pairs,
        rng=rng,
    )
    rows = [
        QueryExample(
            query_id=f"{dataset}::{task_id}::{split}::P{index:04d}",
            head_id=head,
            relation_id=relation_id,
            tail_id=tail,
            label=1,
            split=split,
        )
        for index, (head, tail) in enumerate(positives)
    ]
    rows.extend(
        QueryExample(
            query_id=f"{dataset}::{task_id}::{split}::N{index:04d}",
            head_id=head,
            relation_id=relation_id,
            tail_id=tail,
            label=0,
            split=split,
        )
        for index, (head, tail) in enumerate(negatives)
    )
    permutation = rng.permutation(len(rows))
    return [rows[int(index)] for index in permutation]


def _degree_shift_test_partition(
    pairs: Sequence[tuple[int, int]],
    training: np.ndarray,
    *,
    minimum_per_partition: int,
    rng: np.random.Generator,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], str]:
    maximum_entity = max(
        int(training[:, (0, 2)].max()),
        max(max(head, tail) for head, tail in pairs),
    )
    degrees = np.bincount(
        np.concatenate([training[:, 0], training[:, 2]]),
        minlength=maximum_entity + 1,
    )
    scores = np.asarray([min(degrees[head], degrees[tail]) for head, tail in pairs], dtype=float)
    threshold = float(np.quantile(scores, 0.35))
    ood = [pair for pair, score in zip(pairs, scores) if score <= threshold]
    identity = [pair for pair, score in zip(pairs, scores) if score > threshold]
    if len(ood) >= minimum_per_partition and len(identity) >= minimum_per_partition:
        return identity, ood, "low_train_degree_endpoint"
    permutation = rng.permutation(len(pairs))
    midpoint = len(pairs) // 2
    identity = [pairs[int(index)] for index in permutation[:midpoint]]
    ood = [pairs[int(index)] for index in permutation[midpoint:]]
    return identity, ood, "predeclared_random_half_fallback"


def _body_relations(
    training: np.ndarray,
    target_relation_id: int,
    generator_queries: Sequence[QueryExample],
    *,
    count: int,
    selection_protocol: str,
) -> list[int]:
    """Propose body relations using only D_gen query labels and training facts."""

    if selection_protocol not in {
        "d_gen_association_ranked",
        "d_gen_feature_association_ranked_with_target_inverse",
    }:
        raise ValueError(f"Unknown body relation selection protocol: {selection_protocol}")
    positive_pairs = {
        (query.head_id, query.tail_id) for query in generator_queries if query.label == 1
    }
    negative_pairs = {
        (query.head_id, query.tail_id) for query in generator_queries if query.label == 0
    }
    relation_counts: dict[int, int] = {}
    positive_support: dict[int, int] = {}
    negative_support: dict[int, int] = {}
    for head, relation, tail in training:
        relation = int(relation)
        if relation == target_relation_id:
            continue
        relation_counts[relation] = relation_counts.get(relation, 0) + 1
        pair = (int(head), int(tail))
        if pair in positive_pairs:
            positive_support[relation] = positive_support.get(relation, 0) + 1
        elif pair in negative_pairs:
            negative_support[relation] = negative_support.get(relation, 0) + 1
    positive_total = max(1, len(positive_pairs))
    negative_total = max(1, len(negative_pairs))

    if selection_protocol == "d_gen_feature_association_ranked_with_target_inverse":
        # Rank relations by the observable feature family used by the public
        # compiler, rather than only exact edge matches.  This still uses
        # D_gen labels and training triples only, and therefore cannot inspect
        # validation or frozen test labels.
        edges, outgoing = _body_graph(
            training,
            target_relation_id=target_relation_id,
            relation_ids=tuple(sorted(relation_counts)),
            include_target_relation=False,
        )

        def feature_present(query: QueryExample, relation_id: int) -> bool:
            head, tail = query.head_id, query.tail_id
            if (head, tail) in edges[relation_id] or (tail, head) in edges[relation_id]:
                return True
            return bool(
                any(
                    tail in outgoing[relation_id].get(intermediate, set())
                    for intermediate in outgoing[relation_id].get(head, set())
                )
                or any(
                    head in outgoing[relation_id].get(intermediate, set())
                    for intermediate in outgoing[relation_id].get(tail, set())
                )
            )

        feature_positive: dict[int, int] = {}
        feature_negative: dict[int, int] = {}
        for query in generator_queries:
            target = feature_positive if query.label else feature_negative
            for relation_id in relation_counts:
                target[relation_id] = target.get(relation_id, 0) + int(
                    feature_present(query, relation_id)
                )

        def feature_score(relation_id: int) -> tuple[float, int, int, int]:
            positive = feature_positive.get(relation_id, 0)
            negative = feature_negative.get(relation_id, 0)
            effect = abs(
                (positive + 1.0) / (positive_total + 2.0)
                - (negative + 1.0) / (negative_total + 2.0)
            )
            support = positive + negative
            return (
                effect * math.sqrt(float(support)),
                support,
                relation_counts[relation_id],
                -relation_id,
            )

        ordered = sorted(relation_counts, key=feature_score, reverse=True)
        selected = ordered[:count]
        if len(selected) < count:
            raise RuntimeError("Insufficient non-target relations to build public body templates")
        return selected

    def score(relation_id: int) -> tuple[float, int, int, int]:
        positive = positive_support.get(relation_id, 0)
        negative = negative_support.get(relation_id, 0)
        effect = abs((positive + 1.0) / (positive_total + 2.0) - (negative + 1.0) / (negative_total + 2.0))
        support = positive + negative
        return effect * math.sqrt(float(support)), support, relation_counts[relation_id], -relation_id

    ordered = sorted(relation_counts, key=score, reverse=True)
    selected = ordered[:count]
    if len(selected) < count:
        raise RuntimeError("Insufficient non-target relations to build public body templates")
    return selected


def _body_graph(
    training: np.ndarray,
    *,
    target_relation_id: int,
    relation_ids: Sequence[int],
    include_target_relation: bool = False,
) -> tuple[dict[int, set[tuple[int, int]]], dict[int, dict[int, set[int]]]]:
    relation_set = set(int(value) for value in relation_ids)
    edges: dict[int, set[tuple[int, int]]] = {relation_id: set() for relation_id in relation_ids}
    outgoing: dict[int, dict[int, set[int]]] = {relation_id: {} for relation_id in relation_ids}
    for head, relation, tail in training:
        relation = int(relation)
        if relation not in relation_set or (
            relation == target_relation_id and not include_target_relation
        ):
            continue
        pair = (int(head), int(tail))
        edges[relation].add(pair)
        outgoing[relation].setdefault(pair[0], set()).add(pair[1])
    return edges, outgoing


def _query_attribute_matrix(
    queries: Sequence[QueryExample],
    relation_ids: Sequence[int],
    edges: Mapping[int, set[tuple[int, int]]],
    outgoing: Mapping[int, Mapping[int, set[int]]],
    target_relation_id: int | None = None,
    feature_protocol: str = "bidirectional_direct_and_self_path",
) -> np.ndarray:
    relation_count = len(relation_ids)
    if feature_protocol not in {
        "bidirectional_direct_and_self_path",
        "bidirectional_direct_self_and_mixed_path",
    }:
        raise ValueError(f"Unknown body relation feature protocol: {feature_protocol}")
    mixed_count = 2 * relation_count * relation_count if feature_protocol.endswith(
        "mixed_path"
    ) else 0
    features = np.zeros(
        (len(queries), 4 * relation_count + mixed_count), dtype=np.int8
    )

    def path_exists(
        first_relation: int,
        second_relation: int,
        source: int,
        target: int,
        query: QueryExample,
    ) -> bool:
        for intermediate in outgoing[first_relation].get(source, set()):
            # A query atom must never be used as its own direct target fact.
            # Inverse and non-trivial paths remain valid training-graph
            # evidence, including when the target relation is present.
            if (
                target_relation_id is not None
                and first_relation == target_relation_id
                and (source, intermediate) == (query.head_id, query.tail_id)
            ):
                continue
            if (
                target in outgoing[second_relation].get(intermediate, set())
                and not (
                    target_relation_id is not None
                    and second_relation == target_relation_id
                    and (intermediate, target) == (query.head_id, query.tail_id)
                )
            ):
                return True
        return False

    for row_index, query in enumerate(queries):
        for relation_index, relation_id in enumerate(relation_ids):
            # A direct target-relation feature would reveal the training label
            # for D_gen/D_pol positives.  It is intentionally disabled; the
            # inverse and non-trivial path features are still legal.
            features[row_index, relation_index] = int(
                relation_id != target_relation_id
                and (query.head_id, query.tail_id) in edges[relation_id]
            )
            features[row_index, relation_count + relation_index] = int(
                (query.tail_id, query.head_id) in edges[relation_id]
            )
            features[row_index, 2 * relation_count + relation_index] = int(
                path_exists(
                    relation_id,
                    relation_id,
                    query.head_id,
                    query.tail_id,
                    query,
                )
            )
            features[row_index, 3 * relation_count + relation_index] = int(
                path_exists(
                    relation_id,
                    relation_id,
                    query.tail_id,
                    query.head_id,
                    query,
                )
            )
        if mixed_count:
            offset = 4 * relation_count
            for first_index, first_relation in enumerate(relation_ids):
                for second_index, second_relation in enumerate(relation_ids):
                    features[row_index, offset + first_index * relation_count + second_index] = int(
                        path_exists(
                            first_relation,
                            second_relation,
                            query.head_id,
                            query.tail_id,
                            query,
                        )
                    )
                    reverse_offset = offset + relation_count * relation_count
                    features[
                        row_index,
                        reverse_offset + first_index * relation_count + second_index,
                    ] = int(
                        path_exists(
                            first_relation,
                            second_relation,
                            query.tail_id,
                            query.head_id,
                            query,
                        )
                    )
    return features


def _query_relations(queries: Sequence[QueryExample]) -> np.ndarray:
    heads = np.asarray([query.head_id for query in queries], dtype=np.int64)
    tails = np.asarray([query.tail_id for query in queries], dtype=np.int64)
    count = len(queries)
    diagonal = np.eye(count, dtype=bool)
    relations = np.stack(
        (
            heads[:, None] == heads[None, :],
            tails[:, None] == tails[None, :],
            tails[:, None] == heads[None, :],
            heads[:, None] == tails[None, :],
        )
    )
    relations[:, diagonal] = False
    return relations.astype(np.int8)


def _make_networks(
    queries: Sequence[QueryExample],
    *,
    role: str,
    world_id: str,
    network_atom_count: int,
    relation_ids: Sequence[int],
    edges: Mapping[int, set[tuple[int, int]]],
    outgoing: Mapping[int, Mapping[int, set[int]]],
    target_relation_id: int | None = None,
    feature_protocol: str = "bidirectional_direct_and_self_path",
) -> tuple[tuple[RelationalNetwork, ...], dict[str, tuple[Mapping[str, Any], ...]]]:
    ordered = sorted(queries, key=lambda query: (query.head_id, query.tail_id, query.query_id))
    networks: list[RelationalNetwork] = []
    metadata: dict[str, tuple[Mapping[str, Any], ...]] = {}
    for network_index, start in enumerate(range(0, len(ordered), network_atom_count)):
        group = ordered[start : start + network_atom_count]
        network_id = f"{world_id}::{role}::{network_index:03d}"
        attributes = _query_attribute_matrix(
            group,
            relation_ids,
            edges,
            outgoing,
            target_relation_id=target_relation_id,
            feature_protocol=feature_protocol,
        )
        labels = np.asarray([query.label for query in group], dtype=np.int8)
        network = RelationalNetwork(
            network_id=network_id,
            attributes=attributes,
            relations=_query_relations(group),
            labels=labels,
        )
        networks.append(network)
        metadata[network_id] = tuple(
            {
                "query_id": query.query_id,
                "head_id": query.head_id,
                "relation_id": query.relation_id,
                "tail_id": query.tail_id,
                "label": query.label,
                "split": query.split,
                "ranking_group": query.ranking_group,
            }
            for query in group
        )
    if not networks:
        raise RuntimeError(f"No query networks were created for {world_id} {role}")
    return tuple(networks), metadata


def _candidate_rules(
    raw_networks: Mapping[str, Sequence[RelationalNetwork]],
    *,
    seed: int,
    candidate_count: int,
    support_threshold: float,
    selection_protocol: str,
    attribute_pair_limit: int | None = None,
    fixed_candidate_rule_ids: Sequence[str] | None = None,
) -> tuple[dict[str, RuleTemplate], tuple[str, ...], dict[str, dict[str, Any]]]:
    # Feature arity follows the fixed public body-feature protocol. Candidate
    # selection itself uses only D_gen grounding support.
    first_network = raw_networks["D_gen"][0]
    library = _rule_library(
        attribute_count=int(first_network.attributes.shape[1]),
        relation_count=int(first_network.relations.shape[0]),
        attribute_pair_limit=attribute_pair_limit,
    )
    base = {"BIAS": RuleTemplate("BIAS", "bias", literal_count=1, depth=0, addable=False)}
    base.update({rule.rule_id: rule for rule in library})
    grounded = [ground_network(network, base) for network in raw_networks["D_gen"]]
    atom_count = sum(network.atom_count for network in grounded)
    supported: list[RuleTemplate] = []
    for rule in library:
        support_count = sum(len(network.clauses_by_rule[rule.rule_id]) for network in grounded)
        support_rate = float(support_count / max(1, atom_count))
        supported.append(
            RuleTemplate(
                **{
                    **rule.__dict__,
                    "support_count_gen": int(support_count),
                    "support_rate_gen": support_rate,
                    "support_valid": bool(support_rate >= support_threshold),
                }
            )
        )
    if selection_protocol != "support_stratified_by_kind":
        raise ValueError(f"Unknown real-task candidate selection protocol: {selection_protocol}")
    if fixed_candidate_rule_ids is not None:
        # A rolling protocol may freeze the proposal catalogue at its first
        # historical window.  Support is still recomputed from the current
        # D_gen role, so a carried edit cannot bypass the current hard mask.
        supported_by_id = {rule.rule_id: rule for rule in supported}
        fixed_ids = tuple(str(rule_id) for rule_id in fixed_candidate_rule_ids)
        if len(set(fixed_ids)) != len(fixed_ids):
            raise ValueError("fixed_candidate_rule_ids contains duplicates")
        unknown = sorted(set(fixed_ids) - set(supported_by_id))
        if unknown:
            raise KeyError(
                "Frozen candidate catalogue contains rules incompatible with "
                f"the current feature schema: {unknown}"
            )
        chosen = [supported_by_id[rule_id] for rule_id in fixed_ids]
        if not chosen:
            raise ValueError("fixed_candidate_rule_ids must not be empty")
    else:
        groups: dict[str, list[RuleTemplate]] = {}
        for rule in supported:
            groups.setdefault(rule.kind, []).append(rule)
        for group in groups.values():
            group.sort(key=lambda rule: (-rule.support_rate_gen, -rule.support_count_gen, rule.canonical_key))
        admissible_groups = {
            kind: [rule for rule in group if rule.admissible]
            for kind, group in groups.items()
        }
        selected: list[RuleTemplate] = []
        # Round-robin admissible rules across formula families, then fill the
        # remaining catalogue slots by support. This uses D_gen only.
        while len(selected) < min(candidate_count, len(supported)):
            added = False
            for kind in sorted(admissible_groups):
                group = admissible_groups[kind]
                if not group:
                    continue
                selected.append(group.pop(0))
                added = True
                if len(selected) >= min(candidate_count, len(supported)):
                    break
            if not added:
                break
        if len(selected) < min(candidate_count, len(supported)):
            selected_ids = {rule.rule_id for rule in selected}
            remainder = sorted(
                (rule for rule in supported if rule.rule_id not in selected_ids),
                key=lambda rule: (-rule.support_rate_gen, -rule.support_count_gen, rule.canonical_key),
            )
            selected.extend(remainder[: candidate_count - len(selected)])
        chosen = selected[: min(candidate_count, len(supported))]
        if not any(rule.admissible for rule in chosen):
            fallback = next(rule for rule in supported if rule.admissible)
            chosen[-1] = fallback
    candidate_order = tuple(rule.rule_id for rule in chosen)
    rules = {"BIAS": base["BIAS"], **{rule.rule_id: rule for rule in chosen}}
    rules, edit_relations = _build_edit_relations(rules, candidate_order)
    return rules, candidate_order, edit_relations


def _world_factors(
    *,
    dataset: str,
    candidate_count: int,
    network_atom_count: int,
    network_count: int,
    refit_budget: int,
) -> WorldFactors:
    return WorldFactors(
        difficulty=f"real_{_slug(dataset)}",
        true_rule_count=0,
        candidate_count=candidate_count,
        valid_distractor_ratio=0.0,
        redundancy=0.0,
        alternative_rule_rate=0.0,
        interaction_strength=0.0,
        rule_weight_scale=0.0,
        support_concentration=0.0,
        entity_frequency_skew=0.0,
        relation_sparsity=0.0,
        missingness_rate=0.0,
        label_noise=0.0,
        drift_type="low_train_degree_endpoint",
        drift_severity=0.35,
        covariate_shift=0.0,
        concept_shift=0.0,
        structural_shift=0.0,
        networks_per_split=network_count,
        node_count=network_atom_count,
        refit_budget=refit_budget,
        counterexample_type="empirical_relation_task",
    )


def build_real_world(
    *,
    dataset_name: str,
    dataset: Any,
    target_relation_id: int,
    task_index: int,
    settings: Mapping[str, Any],
) -> RealWorldBundle:
    seed = int(settings["base_seed"]) + task_index * 104_729
    rng = np.random.default_rng(seed)
    training = _triples(dataset.training)
    validation = _triples(dataset.validation)
    testing = _triples(dataset.testing)
    relation_label = str(dataset.training.relation_id_to_label[int(target_relation_id)])
    task_id = f"{_slug(dataset_name)}-r{target_relation_id:03d}"
    world_id = f"real-{task_id}"
    counts = {str(key): int(value) for key, value in settings["max_positive_per_role"].items()}
    train_pairs = _unique_pairs(training, target_relation_id)
    validation_pairs = _unique_pairs(validation, target_relation_id)
    test_pairs = _unique_pairs(testing, target_relation_id)
    if len(test_pairs) < int(settings["min_test_positive"]):
        raise RuntimeError(
            "Preselected target relation has insufficient frozen test positives "
            f"for reporting: {len(test_pairs)} < {int(settings['min_test_positive'])}"
        )
    # Reserve a policy-role sample, then expose the remaining configured
    # training positives to the proposal compiler.  The old quarter-of-train
    # cap made sparse relation tasks look uncovered even when the training
    # graph contained ample admissible evidence.
    policy_reserve = min(counts["D_pol"], max(4, len(train_pairs) // 4))
    gen_count = min(counts["D_gen"], max(4, len(train_pairs) - policy_reserve))
    gen_pairs = _take_pairs(train_pairs, gen_count, rng)
    remaining_train = [pair for pair in train_pairs if pair not in set(gen_pairs)]
    pol_count = min(counts["D_pol"], len(remaining_train))
    pol_pairs = _take_pairs(remaining_train, pol_count, rng)
    val_pairs = _take_pairs(validation_pairs, min(counts["D_val"], len(validation_pairs)), rng)
    id_pairs, ood_pairs, ood_protocol = _degree_shift_test_partition(
        test_pairs,
        training,
        minimum_per_partition=max(4, min(counts["D_id_test"], counts["D_ood_test"]) // 3),
        rng=rng,
    )
    id_pairs = _take_pairs(id_pairs, min(counts["D_id_test"], len(id_pairs)), rng)
    ood_pairs = _take_pairs(ood_pairs, min(counts["D_ood_test"], len(ood_pairs)), rng)
    training_known_positive_pairs = set(train_pairs)
    validation_known_positive_pairs = training_known_positive_pairs | set(validation_pairs)
    final_known_positive_pairs = validation_known_positive_pairs | set(test_pairs)
    query_rows = {
        "D_gen": _labeled_queries(
            gen_pairs,
            dataset=dataset_name,
            task_id=task_id,
            relation_id=target_relation_id,
            split="D_gen",
            entity_count=int(dataset.num_entities),
            known_positive_pairs=training_known_positive_pairs,
            rng=np.random.default_rng(seed + 11),
        ),
        "D_pol": _labeled_queries(
            pol_pairs,
            dataset=dataset_name,
            task_id=task_id,
            relation_id=target_relation_id,
            split="D_pol",
            entity_count=int(dataset.num_entities),
            known_positive_pairs=training_known_positive_pairs,
            rng=np.random.default_rng(seed + 13),
        ),
        "D_val": _labeled_queries(
            val_pairs,
            dataset=dataset_name,
            task_id=task_id,
            relation_id=target_relation_id,
            split="D_val",
            entity_count=int(dataset.num_entities),
            known_positive_pairs=validation_known_positive_pairs,
            rng=np.random.default_rng(seed + 17),
        ),
        "D_id_test": _labeled_queries(
            id_pairs,
            dataset=dataset_name,
            task_id=task_id,
            relation_id=target_relation_id,
            split="D_id_test",
            entity_count=int(dataset.num_entities),
            known_positive_pairs=final_known_positive_pairs,
            rng=np.random.default_rng(seed + 19),
        ),
        "D_ood_test": _labeled_queries(
            ood_pairs,
            dataset=dataset_name,
            task_id=task_id,
            relation_id=target_relation_id,
            split="D_ood_test",
            entity_count=int(dataset.num_entities),
            known_positive_pairs=final_known_positive_pairs,
            rng=np.random.default_rng(seed + 23),
        ),
    }
    body_selection_protocol = str(settings["body_relation_selection_protocol"])
    feature_protocol = str(settings["body_relation_feature_protocol"])
    if body_selection_protocol == "d_gen_feature_association_ranked_with_target_inverse":
        non_target_count = max(1, int(settings["body_relation_count"]) - 1)
        selected_non_target = _body_relations(
            training,
            target_relation_id,
            query_rows["D_gen"],
            selection_protocol=body_selection_protocol,
            count=non_target_count,
        )
        # The target relation is admitted only as observed training-graph
        # context.  Its direct feature is disabled below to prevent a query's
        # own training label from becoming a tautological feature.
        body_relation_ids = [int(target_relation_id), *selected_non_target]
    else:
        body_relation_ids = _body_relations(
            training,
            target_relation_id,
            query_rows["D_gen"],
            selection_protocol=body_selection_protocol,
            count=int(settings["body_relation_count"]),
        )
    include_target_relation = body_selection_protocol == (
        "d_gen_feature_association_ranked_with_target_inverse"
    )
    edges, outgoing = _body_graph(
        training,
        target_relation_id=target_relation_id,
        relation_ids=body_relation_ids,
        include_target_relation=include_target_relation,
    )
    raw_networks: dict[str, tuple[RelationalNetwork, ...]] = {}
    query_metadata: dict[str, tuple[Mapping[str, Any], ...]] = {}
    for role in DATA_ROLES:
        networks, metadata = _make_networks(
            query_rows[role],
            role=role,
            world_id=world_id,
            network_atom_count=int(settings["network_atom_count"]),
            relation_ids=body_relation_ids,
            edges=edges,
            outgoing=outgoing,
            target_relation_id=target_relation_id if include_target_relation else None,
            feature_protocol=feature_protocol,
        )
        raw_networks[role] = networks
        query_metadata.update(metadata)
    rules, candidate_order, edit_relations = _candidate_rules(
        raw_networks,
        seed=seed + 29,
        candidate_count=int(settings["candidate_count"]),
        support_threshold=float(settings["support_threshold"]),
        selection_protocol=str(settings["candidate_selection_protocol"]),
        attribute_pair_limit=(
            4 * len(body_relation_ids)
            if feature_protocol == "bidirectional_direct_self_and_mixed_path"
            else None
        ),
    )
    grounded_splits = {
        role: tuple(ground_network(network, rules) for network in networks)
        for role, networks in raw_networks.items()
    }
    robust_views: dict[str, dict[str, tuple[Any, ...]]] = {}
    for role_index, role in enumerate(("D_pol", "D_val")):
        robust_views[role] = {}
        for environment_index, environment in enumerate(ROBUST_ENVIRONMENTS):
            perturb_rng = np.random.default_rng(
                np.random.SeedSequence([seed, role_index, environment_index, 7001])
            )
            robust_views[role][environment] = tuple(
                ground_network(
                    _perturb_network(network, environment, 0.35, perturb_rng), rules
                )
                for network in raw_networks[role]
            )
    source_metadata = {
        "dataset": dataset_name,
        "task_id": task_id,
        "target_relation_id": int(target_relation_id),
        "target_relation_label": relation_label,
        "entity_count": int(dataset.num_entities),
        "relation_count": int(dataset.num_relations),
        "training_triple_count": int(len(training)),
        "validation_triple_count": int(len(validation)),
        "testing_triple_count": int(len(testing)),
        "body_relation_ids": [int(value) for value in body_relation_ids],
        "body_relation_labels": [
            str(dataset.training.relation_id_to_label[int(value)]) for value in body_relation_ids
        ],
        "negative_sampling": "role_scoped_filtered_head_or_tail_corruption_with_uniform_pair_fallback",
        "ood_protocol": ood_protocol,
        "target_selection_protocol": str(settings["target_selection_protocol"]),
        "target_selection_used_test_labels": False,
        "candidate_selection_protocol": str(settings["candidate_selection_protocol"]),
        "body_relation_selection_protocol": str(settings["body_relation_selection_protocol"]),
        "body_relation_feature_protocol": str(settings["body_relation_feature_protocol"]),
        "body_graph_source": "training_triples_only",
        "target_direct_feature_blocked": bool(include_target_relation),
        "body_feature_count": int(raw_networks["D_gen"][0].attributes.shape[1]),
        "body_feature_schema": _json(
            [
                *[
                    f"direct:{relation_id}"
                    for relation_id in body_relation_ids
                ],
                *[
                    f"inverse:{relation_id}"
                    for relation_id in body_relation_ids
                ],
                *[
                    f"path:{relation_id}->{relation_id}"
                    for relation_id in body_relation_ids
                ],
                *[
                    f"reverse_path:{relation_id}->{relation_id}"
                    for relation_id in body_relation_ids
                ],
                *(
                    [
                        f"path:{first}->{second}"
                        for first in body_relation_ids
                        for second in body_relation_ids
                    ]
                    + [
                        f"reverse_path:{first}->{second}"
                        for first in body_relation_ids
                        for second in body_relation_ids
                    ]
                    if feature_protocol == "bidirectional_direct_self_and_mixed_path"
                    else []
                ),
            ]
        ),
        "generator_negative_filter_splits": _json(["D_gen"]),
        "policy_negative_filter_splits": _json(["D_gen"]),
        "validation_negative_filter_splits": _json(["D_gen", "D_val"]),
        "final_negative_filter_splits": _json(["D_gen", "D_val", "D_id_test", "D_ood_test"]),
        "query_counts": {role: len(rows) for role, rows in query_rows.items()},
    }
    factors = _world_factors(
        dataset=dataset_name,
        candidate_count=len(candidate_order),
        network_atom_count=int(settings["network_atom_count"]),
        network_count=max(len(networks) for networks in raw_networks.values()),
        refit_budget=int(settings["refit_budget"]),
    )
    world = RigorousWorld(
        world_id=world_id,
        world_seed=seed,
        factors=factors,
        rules=rules,
        candidate_order=candidate_order,
        addable_rule_ids=tuple(rule_id for rule_id in candidate_order if rules[rule_id].addable),
        edit_relations=edit_relations,
        data=DataAccessGuard(grounded_splits, robust_views),
        _ground_truth_rule_ids=(),
        _true_weights_by_role={},
        generation_fingerprint=stable_hash(source_metadata),
    )
    return RealWorldBundle(
        world=world,
        dataset=dataset_name,
        task_id=task_id,
        target_relation_id=int(target_relation_id),
        target_relation_label=relation_label,
        source_metadata=source_metadata,
        query_metadata=query_metadata,
    )


def _actor_config(settings: Mapping[str, Any]) -> ActorCriticConfig:
    return ActorCriticConfig(
        hidden_dim=int(settings["hidden_dim"]),
        actor_learning_rate=float(settings["actor_learning_rate"]),
        critic_learning_rate=float(settings["critic_learning_rate"]),
        gamma=float(settings["gamma"]),
        n_step=int(settings["n_step"]),
        entropy_coefficient=float(settings["entropy_coefficient"]),
        value_coefficient=float(settings["value_coefficient"]),
        max_grad_norm=float(settings["max_grad_norm"]),
        episodes_per_world=int(settings["episodes_per_world"]),
        max_steps_per_episode=int(settings["max_steps_per_episode"]),
        temperature=float(settings["temperature"]),
        normalize_advantages=bool(settings["normalize_advantages"]),
        shuffle_worlds_each_epoch=bool(settings["shuffle_worlds_each_epoch"]),
        evaluation_action_selection=str(settings["evaluation_action_selection"]),
        evaluation_branch_width=int(settings["evaluation_branch_width"]),
        heuristic_prior_weight=float(settings.get("heuristic_prior_weight", 0.0)),
        use_environment_memory=bool(settings.get("use_environment_memory", True)),
    )


def _mln_config(settings: Mapping[str, Any]) -> MLNFitConfig:
    accepted = set(MLNFitConfig.__dataclass_fields__)
    return MLNFitConfig(**{key: value for key, value in settings.items() if key in accepted})


def _annotate(
    rows: Iterable[Mapping[str, Any]],
    *,
    run_id: str,
    dataset_by_world: Mapping[str, RealWorldBundle],
    config_hash: str,
    code_hash: str,
    default_split: str,
    evidence_tier: str,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    started = time.time()
    for row in rows:
        value = dict(row)
        world_id = str(value.get("world_id", ""))
        bundle = dataset_by_world.get(world_id)
        if bundle is not None:
            value.setdefault("dataset", bundle.dataset)
            value.setdefault("task_id", bundle.task_id)
            value.setdefault("target_relation_id", bundle.target_relation_id)
            value.setdefault("target_relation_label", bundle.target_relation_label)
            value.setdefault("difficulty", bundle.world.factors.difficulty)
        value.setdefault("run_id", run_id)
        value.setdefault("split", default_split)
        value.setdefault("variant", "Core")
        value.setdefault("start_time_unix", started)
        value.setdefault("end_time_unix", time.time())
        value.setdefault("status", "complete")
        value["config_hash"] = config_hash
        value["code_hash"] = code_hash
        value["evidence_tier"] = evidence_tier
        result.append(value)
    return result


def _final_row(
    bundle: RealWorldBundle,
    result: SearchResult,
    *,
    method: str,
    config_hash: str,
    code_hash: str,
) -> dict[str, Any]:
    evaluation = result.final_evaluation
    return {
        "run_id": result.run_id,
        "dataset": bundle.dataset,
        "task_id": bundle.task_id,
        "world_id": bundle.world.world_id,
        "difficulty": bundle.world.factors.difficulty,
        "target_relation_id": bundle.target_relation_id,
        "target_relation_label": bundle.target_relation_label,
        "method": method,
        "variant": "Core",
        "seed": int(result.seed),
        "split": "D_ood_test",
        "structure_hash": evaluation.structure_hash,
        "selected_rule_ids": _json(result.final_structure),
        "rule_count": int(len(set(result.final_structure) - {"BIAS"})),
        "literal_count": float(evaluation.metrics["literal_count"]),
        "maximum_depth": float(evaluation.metrics["maximum_depth"]),
        "ood_auprc": float(evaluation.metrics["auprc"]),
        "ood_auroc": float(evaluation.metrics["auroc"]),
        "ood_log_loss": float(evaluation.metrics["log_loss"]),
        "ood_macro_f1": float(evaluation.metrics["macro_f1"]),
        "ood_brier_score": float(evaluation.metrics["brier_score"]),
        "ood_calibration_error": float(evaluation.metrics["calibration_error"]),
        "id_auprc": float(evaluation.metrics["id_auprc"]),
        "id_auroc": float(evaluation.metrics["id_auroc"]),
        "id_log_loss": float(evaluation.metrics["id_log_loss"]),
        "id_macro_f1": float(evaluation.metrics["id_macro_f1"]),
        "id_brier_score": float(evaluation.metrics["id_brier_score"]),
        "rule_recovery_available": False,
        "rule_precision": "not_applicable_on_observed_real_data",
        "rule_recall": "not_applicable_on_observed_real_data",
        "rule_f1": "not_applicable_on_observed_real_data",
        "full_mln_backend": evaluation.fit.backend,
        "model_converged": bool(evaluation.fit.converged),
        "negative_sampling": str(bundle.source_metadata["negative_sampling"]),
        "ood_protocol": str(bundle.source_metadata["ood_protocol"]),
        "used_test_for_selection": False,
        "used_test_splits": _json(["D_id_test", "D_ood_test"]),
        "config_hash": config_hash,
        "code_hash": code_hash,
        "evidence_tier": "REAL_TASK_PILOT_NOT_GENERAL_CLAIM_ELIGIBLE",
        "start_time_unix": time.time() - float(result.wall_clock_seconds),
        "end_time_unix": time.time(),
        "status": "complete",
    }


def _prediction_rows(
    bundle: RealWorldBundle,
    result: SearchResult,
    *,
    method: str,
    config_hash: str,
    code_hash: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for prediction in result.prediction_records:
        network_id = str(prediction["network_id"])
        atom_index = int(prediction["atom_index"])
        query = bundle.query_metadata[network_id][atom_index]
        row = {
            **prediction,
            **query,
            "run_id": result.run_id,
            "dataset": bundle.dataset,
            "task_id": bundle.task_id,
            "world_id": bundle.world.world_id,
            "target_relation_id": bundle.target_relation_id,
            "target_relation_label": bundle.target_relation_label,
            "method": method,
            "variant": "Core",
            "seed": int(result.seed),
            "used_test_for_selection": False,
            "used_test_splits": _json(["D_id_test", "D_ood_test"]),
            "config_hash": config_hash,
            "code_hash": code_hash,
            "evidence_tier": "FINAL_REPORT_ONLY",
            "start_time_unix": time.time(),
            "end_time_unix": time.time(),
            "status": "complete",
        }
        rows.append(row)
    return rows


def _exact_sign_flip_pvalue(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if not len(values):
        return 1.0
    observed = abs(float(values.sum()))
    totals = []
    for mask in range(1 << len(values)):
        signs = np.asarray(
            [1.0 if (mask >> index) & 1 else -1.0 for index in range(len(values))],
            dtype=float,
        )
        totals.append(abs(float(np.dot(signs, values))))
    return float(np.mean(np.asarray(totals) >= observed - 1e-12))


def _bootstrap_interval(values: np.ndarray, *, seed: int, repeats: int = 2_000) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if not len(values):
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, len(values), size=(repeats, len(values)))
    estimates = values[indexes].mean(axis=1)
    return float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))


def _apply_holm(rows: list[dict[str, Any]]) -> None:
    indexed = sorted(enumerate(rows), key=lambda item: float(item[1]["exact_sign_flip_p"]))
    count = len(indexed)
    running = 0.0
    for rank, (index, row) in enumerate(indexed):
        adjusted = min(1.0, float(row["exact_sign_flip_p"]) * (count - rank))
        running = max(running, adjusted)
        rows[index]["holm_adjusted_p"] = running


def _paired_statistics(
    final: pd.DataFrame,
    *,
    base_seed: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    metrics = ("ood_auprc", "ood_log_loss", "id_auprc", "id_log_loss")
    for dataset, dataset_frame in final.groupby("dataset", sort=True):
        for comparator in BASELINE_METHODS:
            for metric in metrics:
                core = dataset_frame[dataset_frame["method"].eq(CORE_METHOD)][
                    ["task_id", "seed", metric]
                ]
                baseline = dataset_frame[dataset_frame["method"].eq(comparator)][
                    ["task_id", "seed", metric]
                ]
                paired = core.merge(baseline, on=["task_id", "seed"], suffixes=("_core", "_baseline"))
                if paired.empty:
                    continue
                direction = -1.0 if metric.endswith("log_loss") else 1.0
                deltas = (
                    direction
                    * (paired[f"{metric}_core"] - paired[f"{metric}_baseline"])
                )
                world_deltas = deltas.groupby(paired["task_id"], sort=True).mean().to_numpy(float)
                lower, upper = _bootstrap_interval(
                    world_deltas,
                    seed=int(stable_hash([base_seed, dataset, comparator, metric])[:16], 16)
                    % (2**63 - 1),
                )
                rows.append(
                    {
                        "dataset": dataset,
                        "metric": metric,
                        "method": CORE_METHOD,
                        "comparator": comparator,
                        "inference_unit": "relation_target_task_pilot",
                        "independent_task_count": int(len(world_deltas)),
                        "nested_seed_row_count": int(len(paired)),
                        "algorithm_seeds_per_task": int(paired.groupby("task_id")["seed"].nunique().min()),
                        "mean_difference": float(world_deltas.mean()),
                        "mean_improvement": float(world_deltas.mean()),
                        "paired_bootstrap_lower": lower,
                        "paired_bootstrap_upper": upper,
                        "exact_sign_flip_p": _exact_sign_flip_pvalue(world_deltas),
                        "paired_task_hash": stable_hash(sorted(paired["task_id"].unique().tolist())),
                        "used_test_splits": _json(["D_ood_test"]),
                        "analysis_tier": "real_task_pilot_not_general_claim_eligible",
                    }
                )
    _apply_holm(rows)
    return rows


def _copy_dataset_sources(dataset: Any, *, dataset_name: str, destination: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    split_attributes = {
        "train": ("training_path", "relative_training_path"),
        "validation": ("validation_path", "relative_validation_path"),
        "test": ("testing_path", "relative_testing_path"),
    }
    for split, (direct_attribute, relative_attribute) in split_attributes.items():
        direct_source = getattr(dataset, direct_attribute, None)
        archive_source = getattr(dataset, "path", None)
        relative_source = getattr(dataset, relative_attribute, None)
        target_directory = destination / "sources" / _slug(dataset_name)
        target_directory.mkdir(parents=True, exist_ok=True)
        loader = "pykeen"
        if direct_source is not None and Path(direct_source).is_file():
            source = Path(direct_source)
            target = target_directory / source.name
            shutil.copy2(source, target)
            source_label = str(source)
        elif (
            archive_source is not None
            and Path(archive_source).is_file()
            and relative_source is not None
        ):
            archive = Path(archive_source)
            member = str(relative_source).replace("\\", "/")
            target = target_directory / Path(member).name
            with zipfile.ZipFile(archive) as handle:
                try:
                    handle_member = handle.getinfo(member)
                except KeyError as exc:
                    raise FileNotFoundError(
                        f"PyKEEN archive member is missing: {archive}!{member}"
                    ) from exc
                with handle.open(handle_member) as source_handle, target.open("wb") as target_handle:
                    shutil.copyfileobj(source_handle, target_handle)
            source_label = f"{archive}!{member}"
            loader = "pykeen_zip_archive"
        else:
            raise FileNotFoundError(
                f"PyKEEN source is missing for {dataset_name} {split}: "
                f"{direct_attribute} or {relative_attribute} in {archive_source}"
            )
        rows.append(
            {
                "dataset": dataset_name,
                "source_split": split,
                "source_path": source_label,
                "copied_path": target.relative_to(destination).as_posix(),
                "bytes": int(target.stat().st_size),
                "sha256": _sha256(target),
                "loader": loader,
                "loader_version": importlib.metadata.version("pykeen"),
            }
        )
    return rows


def _dataset_status_rows(completed: Mapping[str, int], reasons: Mapping[str, str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset in (*PYKEEN_DATASET_CLASSES, *UNRUN_REAL_DATASETS):
        task_count = int(completed.get(dataset, 0))
        rows.append(
            {
                "dataset": dataset,
                "status": "complete" if task_count else "not_run",
                "completed_target_task_count": task_count,
                "reason": reasons.get(
                    dataset,
                    "not included in the current bounded real-task pilot",
                ),
                "used_in_primary_results": False,
                "evidence_tier": "REAL_TASK_PILOT_NOT_GENERAL_CLAIM_ELIGIBLE",
            }
        )
    return rows


def run_real_task_pilot(
    *,
    project_root: str | Path,
    config_path: str | Path,
    ledger_root: str | Path,
) -> dict[str, Any]:
    """Run the bounded real-data pilot and atomically replace ``real_tasks``."""

    root = Path(project_root).resolve()
    ledger = Path(ledger_root).resolve()
    pilot, rigorous = load_real_task_settings(config_path)
    config_hash = stable_hash(pilot)
    code_hash = _module_hash()
    synthetic_summary = json.loads((ledger / "run_summary.json").read_text(encoding="utf-8"))
    run_id = f"{synthetic_summary['run_id']}::real-task-pilot::{config_hash[:12]}"
    staging = root / "tmp" / "real_task_staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    actor_config = _actor_config(pilot["actor_critic"])
    mln_config = _mln_config(dict(rigorous["mln"]))
    objective_config = ObjectiveConfig(**dict(rigorous["objective"]))
    baseline_config = BaselineConfig(**dict(rigorous["baselines"]))
    cache_root = root / "data_cache" / "pykeen"
    cache_root.mkdir(parents=True, exist_ok=True)

    final_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    actor_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    checkpoint_rows: list[dict[str, Any]] = []
    fit_rows: list[dict[str, Any]] = []
    leakage_rows: list[dict[str, Any]] = []
    registry_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []
    world_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    target_selection_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    completed: dict[str, int] = {}
    reasons: dict[str, str] = {
        dataset: "new grounded-MLN real-task adapter remains outstanding"
        for dataset in UNRUN_REAL_DATASETS
    }

    for dataset_index, dataset_name in enumerate(pilot["datasets"]):
        dataset_started = time.perf_counter()
        try:
            dataset = _load_dataset(dataset_name, cache_root)
            source_rows.extend(_copy_dataset_sources(dataset, dataset_name=dataset_name, destination=staging))
            training = _triples(dataset.training)
            validation = _triples(dataset.validation)
            target_relations = _relation_targets(
                training,
                validation,
                entity_count=int(dataset.num_entities),
                tasks_per_dataset=int(pilot["tasks_per_dataset"]),
                min_validation_positive=int(pilot.get("min_validation_positive", 8)),
            )
            if len(target_relations) != int(pilot["tasks_per_dataset"]):
                raise RuntimeError(
                    f"Only {len(target_relations)} eligible target relations were found for {dataset_name}"
                )
            bundles = [
                build_real_world(
                    dataset_name=dataset_name,
                    dataset=dataset,
                    target_relation_id=selection.relation_id,
                    task_index=dataset_index * 100 + task_index,
                    settings=pilot,
                )
                for task_index, selection in enumerate(target_relations)
            ]
            by_world = {bundle.world.world_id: bundle for bundle in bundles}
            target_selection_rows.extend(
                {
                    "dataset": dataset_name,
                    "target_relation_id": selection.relation_id,
                    "target_relation_label": str(
                        dataset.training.relation_id_to_label[selection.relation_id]
                    ),
                    "selection_rank": selection.selection_rank,
                    "training_positive_count": selection.training_positive_count,
                    "validation_positive_count": selection.validation_positive_count,
                    "training_pair_density": selection.training_pair_density,
                    "selection_protocol": str(pilot["target_selection_protocol"]),
                    "selection_roles": _json(["D_gen", "D_val"]),
                    "used_test_splits": _json([]),
                    "used_test_for_selection": False,
                }
                for selection in target_relations
            )
            for bundle in bundles:
                world_rows.append(
                    {
                        **bundle.source_metadata,
                        "run_id": run_id,
                        "world_id": bundle.world.world_id,
                        "difficulty": bundle.world.factors.difficulty,
                        "world_seed": bundle.world.world_seed,
                        "candidate_order_hash": stable_hash(bundle.world.candidate_order),
                        "generation_fingerprint": bundle.world.generation_fingerprint,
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
                        "target_relation_label": bundle.target_relation_label,
                        **bundle.world.rules[rule_id].public_record(),
                        "candidate_position": index,
                        "used_splits": _json(["D_gen"]),
                        "used_test_splits": _json([]),
                        "config_hash": config_hash,
                        "code_hash": code_hash,
                        "status": "complete",
                    }
                    for index, rule_id in enumerate(bundle.world.candidate_order)
                )
                coverage_record: dict[str, Any] = {
                    "run_id": run_id,
                    "dataset": bundle.dataset,
                    "task_id": bundle.task_id,
                    "world_id": bundle.world.world_id,
                    "target_relation_id": bundle.target_relation_id,
                    "body_feature_count": bundle.source_metadata["body_feature_count"],
                    "candidate_count": len(bundle.world.candidate_order),
                    "admissible_candidate_count": int(
                        sum(
                            bundle.world.rules[rule_id].admissible
                            for rule_id in bundle.world.candidate_order
                        )
                    ),
                    "candidate_selection_used_test": False,
                    "used_test_splits": _json([]),
                    "config_hash": config_hash,
                    "code_hash": code_hash,
                    "status": "complete",
                }
                # Keep coverage diagnosis separate from search.  Only the
                # proposal, policy, and validation roles are included here;
                # frozen test roles are never inspected for candidate choice.
                for role in ("D_gen", "D_pol", "D_val"):
                    networks = bundle.world.data.splits[role]
                    counts = {
                        rule_id: sum(
                            len(network.clauses_by_rule[rule_id]) for network in networks
                        )
                        for rule_id in bundle.world.candidate_order
                    }
                    coverage_record[f"{role}_supported_candidate_count"] = int(
                        sum(value > 0 for value in counts.values())
                    )
                    coverage_record[f"{role}_max_grounding_count"] = int(
                        max(counts.values(), default=0)
                    )
                coverage_rows.append(coverage_record)
            for algorithm_seed in pilot["algorithm_seeds"]:
                seed = int(algorithm_seed)
                training_run = f"{run_id}::{dataset_name}::train::{seed}"
                started = time.perf_counter()
                policy, training_steps, episodes = train_actor_critic(
                    [bundle.world for bundle in bundles],
                    seed=seed,
                    config=actor_config,
                    mln_config=mln_config,
                    objective_config=objective_config,
                    run_id=training_run,
                    validation_worlds=[bundle.world for bundle in bundles],
                )
                ranker = train_action_ranker(
                    [bundle.world for bundle in bundles],
                    seed=seed,
                    baseline_config=baseline_config,
                    mln_config=mln_config,
                    objective_config=objective_config,
                    run_id=f"{training_run}::ranker",
                )
                actor_rows.extend(
                    _annotate(
                        training_steps,
                        run_id=training_run,
                        dataset_by_world=by_world,
                        config_hash=config_hash,
                        code_hash=code_hash,
                        default_split="D_pol",
                        evidence_tier="REAL_TASK_PILOT",
                    )
                )
                episode_rows.extend(
                    _annotate(
                        episodes,
                        run_id=training_run,
                        dataset_by_world=by_world,
                        config_hash=config_hash,
                        code_hash=code_hash,
                        default_split="D_pol",
                        evidence_tier="REAL_TASK_PILOT",
                    )
                )
                checkpoint_rows.extend(
                    _annotate(
                        policy.validation_records,
                        run_id=training_run,
                        dataset_by_world=by_world,
                        config_hash=config_hash,
                        code_hash=code_hash,
                        default_split="D_val",
                        evidence_tier="REAL_TASK_PILOT",
                    )
                )
                for bundle in bundles:
                    leakage_rows.extend(
                        {
                            **event,
                            "dataset": bundle.dataset,
                            "task_id": bundle.task_id,
                            "world_id": bundle.world.world_id,
                            "method": "Actor-Critic",
                            "seed": seed,
                            "used_test_for_selection": False,
                            "test_access_allowed": (
                                not bool(event["test_access"])
                                or str(event["purpose"]) == "final_report"
                            ),
                            "config_hash": config_hash,
                            "code_hash": code_hash,
                        }
                        for event in bundle.world.data.events
                        if str(event.get("run_id", "")).startswith(training_run)
                    )
                registry_rows.append(
                    {
                        "run_id": training_run,
                        "unit": "policy_training",
                        "dataset": dataset_name,
                        "world_id": "GLOBAL",
                        "method": "Actor-Critic",
                        "variant": "Core",
                        "seed": seed,
                        "split": "D_pol",
                        "start_time_unix": time.time() - (time.perf_counter() - started),
                        "end_time_unix": time.time(),
                        "status": "complete",
                        "error": "",
                        "config_hash": config_hash,
                        "code_hash": code_hash,
                    }
                )
                timing_rows.append(
                    {
                        "run_id": training_run,
                        "dataset": dataset_name,
                        "unit": "policy_training",
                        "method": "Actor-Critic",
                        "seed": seed,
                        "wall_clock_seconds": float(time.perf_counter() - started),
                        "status": "complete",
                        "config_hash": config_hash,
                        "code_hash": code_hash,
                    }
                )
                for bundle in bundles:
                    method_specs = [(CORE_METHOD, policy), *[(method, ranker) for method in BASELINE_METHODS]]
                    for method, auxiliary in method_specs:
                        method_run = f"{run_id}::{bundle.world.world_id}::{method}::{seed}"
                        method_started = time.perf_counter()
                        if method == CORE_METHOD:
                            search_result = evaluate_actor_critic_policy(
                                bundle.world,
                                policy,
                                seed=seed,
                                config=actor_config,
                                mln_config=mln_config,
                                objective_config=objective_config,
                                run_id=method_run,
                            )
                            actor_rows.extend(
                                _annotate(
                                    search_result.step_records,
                                    run_id=method_run,
                                    dataset_by_world=by_world,
                                    config_hash=config_hash,
                                    code_hash=code_hash,
                                    default_split="D_pol",
                                    evidence_tier="REAL_TASK_PILOT",
                                )
                            )
                        else:
                            search_result = run_baseline_search(
                                bundle.world,
                                method,
                                seed=seed,
                                baseline_config=baseline_config,
                                mln_config=mln_config,
                                objective_config=objective_config,
                                run_id=method_run,
                                ranker=auxiliary if method == "Learned-ranker" else None,
                                final_report=True,
                            )
                            baseline_rows.extend(
                                _annotate(
                                    search_result.step_records,
                                    run_id=method_run,
                                    dataset_by_world=by_world,
                                    config_hash=config_hash,
                                    code_hash=code_hash,
                                    default_split="D_pol",
                                    evidence_tier="REAL_TASK_PILOT",
                                )
                            )
                        final_rows.append(
                            _final_row(
                                bundle,
                                search_result,
                                method=method,
                                config_hash=config_hash,
                                code_hash=code_hash,
                            )
                        )
                        prediction_rows.extend(
                            _prediction_rows(
                                bundle,
                                search_result,
                                method=method,
                                config_hash=config_hash,
                                code_hash=code_hash,
                            )
                        )
                        fit_rows.extend(
                            _annotate(
                                search_result.fit_records,
                                run_id=method_run,
                                dataset_by_world=by_world,
                                config_hash=config_hash,
                                code_hash=code_hash,
                                default_split="D_pol",
                                evidence_tier="REAL_TASK_PILOT",
                            )
                        )
                        leakage_rows.extend(
                            {
                                **event,
                                "dataset": bundle.dataset,
                                "task_id": bundle.task_id,
                                "world_id": bundle.world.world_id,
                                "method": method,
                                "seed": seed,
                                "used_test_for_selection": False,
                                "test_access_allowed": (
                                    not bool(event["test_access"])
                                    or str(event["purpose"]) == "final_report"
                                ),
                                "config_hash": config_hash,
                                "code_hash": code_hash,
                            }
                            for event in search_result.access_records
                        )
                        registry_rows.append(
                            {
                                "run_id": method_run,
                                "unit": "method_evaluation",
                                "dataset": bundle.dataset,
                                "task_id": bundle.task_id,
                                "world_id": bundle.world.world_id,
                                "method": method,
                                "variant": "Core",
                                "seed": seed,
                                "split": "D_ood_test",
                                "start_time_unix": time.time() - (time.perf_counter() - method_started),
                                "end_time_unix": time.time(),
                                "status": "complete",
                                "error": "",
                                "config_hash": config_hash,
                                "code_hash": code_hash,
                            }
                        )
                        timing_rows.append(
                            {
                                "run_id": method_run,
                                "dataset": bundle.dataset,
                                "task_id": bundle.task_id,
                                "world_id": bundle.world.world_id,
                                "unit": "method_evaluation",
                                "method": method,
                                "seed": seed,
                                "wall_clock_seconds": float(time.perf_counter() - method_started),
                                "status": "complete",
                                "config_hash": config_hash,
                                "code_hash": code_hash,
                            }
                        )
            completed[dataset_name] = len(bundles)
            reasons[dataset_name] = "completed from public source data with the native grounded-MLN pilot"
        except Exception as exc:
            completed[dataset_name] = 0
            reasons[dataset_name] = f"failed: {type(exc).__name__}: {exc}"
            registry_rows.append(
                {
                    "run_id": run_id,
                    "unit": "dataset_pilot",
                    "dataset": dataset_name,
                    "world_id": "GLOBAL",
                    "method": "SYSTEM",
                    "variant": "real_task_pilot",
                    "seed": -1,
                    "split": "orchestration",
                    "start_time_unix": time.time() - (time.perf_counter() - dataset_started),
                    "end_time_unix": time.time(),
                    "status": "failed",
                    "error": repr(exc),
                    "config_hash": config_hash,
                    "code_hash": code_hash,
                }
            )

    final_frame = pd.DataFrame(final_rows)
    paired_rows = _paired_statistics(final_frame, base_seed=int(pilot["base_seed"])) if not final_frame.empty else []
    status_rows = _dataset_status_rows(completed, reasons)
    numeric_frames = [
        pd.DataFrame(rows).select_dtypes(include=[np.number])
        for rows in (final_rows, prediction_rows, actor_rows, baseline_rows, episode_rows, fit_rows)
        if rows
    ]
    numeric_finite = bool(
        all(np.isfinite(frame.to_numpy(dtype=float)).all() for frame in numeric_frames)
    )
    leakage_pass = bool(
        not leakage_rows
        or (
            _strict_bool(pd.DataFrame(leakage_rows)["test_access_allowed"])
            and not _any_strict_true(pd.DataFrame(leakage_rows)["used_test_for_selection"])
        )
    )
    expected_methods = {CORE_METHOD, *BASELINE_METHODS}
    matrix_complete = bool(
        not final_frame.empty
        and set(final_frame["dataset"]) == set(pilot["datasets"])
        and len(final_frame) == len(pilot["datasets"]) * int(pilot["tasks_per_dataset"]) * len(expected_methods) * len(pilot["algorithm_seeds"])
        and set(final_frame["method"]) == expected_methods
        and not final_frame.duplicated(["dataset", "task_id", "method", "seed"]).any()
        and final_frame["model_converged"].astype(bool).all()
    )
    summary = {
        "run_id": run_id,
        "config_hash": config_hash,
        "code_hash": code_hash,
        "datasets_requested": list(pilot["datasets"]),
        "requested_target_task_count": int(len(pilot["datasets"]) * int(pilot["tasks_per_dataset"])),
        "completed_target_task_count": int(sum(completed.values())),
        "completed_dataset_count": int(sum(value > 0 for value in completed.values())),
        "final_row_count": int(len(final_rows)),
        "prediction_row_count": int(len(prediction_rows)),
        "paired_test_row_count": int(len(paired_rows)),
        "candidate_coverage_audit_row_count": int(len(coverage_rows)),
        "candidate_coverage_min_admissible_count": int(
            min(
                (row["admissible_candidate_count"] for row in coverage_rows),
                default=0,
            )
        ),
        "numeric_finite": numeric_finite,
        "leakage_audit_pass": leakage_pass,
        "matrix_complete": matrix_complete,
        "scope": "bounded_real_task_pilot_not_general_claim_eligible",
    }
    summary["all_checks_pass"] = bool(
        summary["completed_target_task_count"] > 0
        and numeric_finite
        and leakage_pass
        and matrix_complete
    )

    metadata_time = time.time()
    for row in source_rows:
        row.update(
            {
                "run_id": run_id,
                "world_id": "GLOBAL",
                "difficulty": "real_task_source",
                "method": "SYSTEM",
                "variant": "source_snapshot",
                "seed": -1,
                "split": "source_input",
                "config_hash": config_hash,
                "code_hash": code_hash,
                "start_time_unix": metadata_time,
                "end_time_unix": metadata_time,
                "status": "complete",
            }
        )
    for row in status_rows:
        row.update(
            {
                "run_id": run_id,
                "world_id": "GLOBAL",
                "difficulty": "real_task_status",
                "method": "SYSTEM",
                "variant": "dataset_status",
                "seed": -1,
                "split": "orchestration",
                "config_hash": config_hash,
                "code_hash": code_hash,
                "start_time_unix": metadata_time,
                "end_time_unix": metadata_time,
            }
        )
    for row in paired_rows:
        row.update(
            {
                "run_id": run_id,
                "world_id": "GLOBAL",
                "difficulty": "real_task_pilot",
                "variant": "paired_inference",
                "seed": -1,
                "split": "D_ood_test",
                "config_hash": config_hash,
                "code_hash": code_hash,
                "start_time_unix": metadata_time,
                "end_time_unix": metadata_time,
                "status": "complete",
            }
        )

    _write_csv(staging / "status.csv", status_rows)
    _write_csv(staging / "source_manifest.csv", source_rows)
    _write_csv(staging / "worlds.csv", world_rows)
    _write_csv(staging / "audits" / "target_selection_audit.csv", target_selection_rows)
    _write_csv(staging / "audits" / "candidate_coverage_audit.csv", coverage_rows)
    _write_csv(staging / "candidates.csv", candidate_rows)
    _write_csv(staging / "final_structures.csv", final_rows)
    _write_csv(staging / "predictions.csv", prediction_rows)
    _write_csv(staging / "search" / "actor_critic_steps.csv", actor_rows)
    _write_csv(staging / "search" / "baseline_steps.csv", baseline_rows)
    _write_csv(staging / "search" / "episode_metrics.csv", episode_rows)
    _write_csv(staging / "search" / "validation_checkpoints.csv", checkpoint_rows)
    _write_csv(staging / "mln" / "weight_fits.csv", fit_rows)
    _write_csv(staging / "audits" / "data_leakage_audit.csv", leakage_rows)
    _write_csv(staging / "statistics" / "paired_tests.csv", paired_rows)
    _write_csv(staging / "run_registry.csv", registry_rows)
    _write_csv(staging / "timing" / "resource_usage.csv", timing_rows)
    _write_json(staging / "run_summary.json", summary)
    normalize_real_task_metadata(staging)
    summary = refresh_real_task_summary(staging)

    if not summary["all_checks_pass"]:
        raise RuntimeError(
            "Real-task pilot was incomplete or failed validation; formal ledger was not replaced: "
            + json.dumps(summary, sort_keys=True)
        )

    final_destination = ledger / "real_tasks"
    if final_destination.exists():
        shutil.rmtree(final_destination)
    staging.replace(final_destination)
    return summary

"""Independent relational-world generation for the rigorous ConCF-MLN suite."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Sequence

import numpy as np

from .mln_backend import (
    GroundClause,
    GroundedNetwork,
    MLNFitResult,
    bias_groundings,
    sample_exact_assignment,
)


MASK_FIELDS = (
    "type_arity_valid",
    "variable_safety_valid",
    "concept_lattice_valid",
    "logic_valid",
    "support_valid",
)
DATA_ROLES = ("D_gen", "D_pol", "D_val", "D_id_test", "D_ood_test")
ROBUST_ENVIRONMENTS = (
    "missingness",
    "relation_noise",
    "entity_frequency",
    "predicate_noise",
    "relation_pattern",
    "domain_shift",
)
COUNTEREXAMPLE_TYPES = (
    "none",
    "mechanism_change",
    "stable_but_useless",
    "target_emergent",
    "substitute_bundle",
    "synergy",
)


def stable_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RuleTemplate:
    rule_id: str
    kind: str
    head_positive: bool = True
    attribute_ids: tuple[int, ...] = ()
    relation_ids: tuple[int, ...] = ()
    components: tuple[str, ...] = ()
    literal_count: int = 2
    depth: int = 1
    proposal_source: str = "template"
    type_arity_valid: bool = True
    variable_safety_valid: bool = True
    concept_lattice_valid: bool = True
    logic_valid: bool = True
    support_valid: bool = True
    support_count_gen: int = 0
    support_rate_gen: float = 0.0
    addable: bool = True

    @property
    def canonical_key(self) -> str:
        return stable_hash(
            {
                "kind": self.kind.strip().lower(),
                "head_positive": self.head_positive,
                "attribute_ids": tuple(sorted(set(self.attribute_ids))),
                # Relation order is semantic for directed path rules.
                "relation_ids": self.relation_ids,
                "components": tuple(sorted(set(value.strip() for value in self.components))),
            }
        )

    @property
    def mask_vector(self) -> tuple[bool, ...]:
        return tuple(bool(getattr(self, field_name)) for field_name in MASK_FIELDS)

    @property
    def admissible(self) -> bool:
        return all(self.mask_vector)

    @property
    def rejection_code(self) -> str:
        names = ("TYPE", "SAFETY", "CONCEPT", "LOGIC", "SUPPORT")
        return next((name for name, valid in zip(names, self.mask_vector) if not valid), "")

    def public_record(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "canonical_key": self.canonical_key,
            "kind": self.kind,
            "head_positive": self.head_positive,
            "attribute_ids": json.dumps(self.attribute_ids),
            "relation_ids": json.dumps(self.relation_ids),
            "components": json.dumps(self.components),
            "literal_count": self.literal_count,
            "depth": self.depth,
            "proposal_source": self.proposal_source,
            **{name: bool(getattr(self, name)) for name in MASK_FIELDS},
            "mask_vector": json.dumps([int(value) for value in self.mask_vector]),
            "admissible": self.admissible,
            "rejection_code": self.rejection_code,
            "support_count_gen": self.support_count_gen,
            "support_rate_gen": self.support_rate_gen,
            "addable": self.addable,
        }


@dataclass(frozen=True)
class RelationalNetwork:
    network_id: str
    attributes: np.ndarray
    relations: np.ndarray
    labels: np.ndarray

    def __post_init__(self) -> None:
        attributes = np.asarray(self.attributes)
        relations = np.asarray(self.relations)
        labels = np.asarray(self.labels)
        if attributes.ndim != 2:
            raise ValueError("attributes must have shape [atom, attribute]")
        if relations.ndim != 3 or relations.shape[1:] != (len(labels), len(labels)):
            raise ValueError("relations must have shape [relation, atom, atom]")
        if attributes.shape[0] != len(labels):
            raise ValueError("attribute and label atom counts differ")
        if not np.isin(labels, (0, 1)).all():
            raise ValueError("labels must be binary")

    @property
    def atom_count(self) -> int:
        return int(len(self.labels))


@dataclass(frozen=True)
class WorldFactors:
    difficulty: str
    true_rule_count: int
    candidate_count: int
    valid_distractor_ratio: float
    redundancy: float
    alternative_rule_rate: float
    interaction_strength: float
    rule_weight_scale: float
    support_concentration: float
    entity_frequency_skew: float
    relation_sparsity: float
    missingness_rate: float
    label_noise: float
    drift_type: str
    drift_severity: float
    covariate_shift: float
    concept_shift: float
    structural_shift: float
    networks_per_split: int
    node_count: int
    refit_budget: int
    counterexample_type: str

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class DataAccessGuard:
    splits: dict[str, tuple[GroundedNetwork, ...]]
    robust_views: dict[str, dict[str, tuple[GroundedNetwork, ...]]]
    events: list[dict[str, Any]] = field(default_factory=list)

    _ALLOWED: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            "candidate_generation": ("D_gen",),
            "support": ("D_gen",),
            "policy_fit": ("D_pol",),
            "policy_search": ("D_pol",),
            "validation": ("D_val",),
            "necessity": ("D_val",),
            "final_report": ("D_id_test", "D_ood_test"),
        },
        init=False,
        repr=False,
    )

    def get_split(self, role: str, *, purpose: str, run_id: str) -> tuple[GroundedNetwork, ...]:
        if purpose not in self._ALLOWED or role not in self._ALLOWED[purpose]:
            raise PermissionError(f"Data role {role} is forbidden for {purpose}")
        self.events.append(
            {
                "run_id": run_id,
                "purpose": purpose,
                "role": role,
                "robust_environment": "",
                "test_access": role in {"D_id_test", "D_ood_test"},
                "allowed": True,
            }
        )
        return self.splits[role]

    def get_robust_views(
        self,
        role: str,
        *,
        purpose: str,
        run_id: str,
    ) -> dict[str, tuple[GroundedNetwork, ...]]:
        if purpose not in self._ALLOWED or role not in self._ALLOWED[purpose]:
            raise PermissionError(f"Robust data role {role} is forbidden for {purpose}")
        if role not in self.robust_views:
            raise KeyError(f"No robust views are defined for {role}")
        for environment in sorted(self.robust_views[role]):
            self.events.append(
                {
                    "run_id": run_id,
                    "purpose": purpose,
                    "role": role,
                    "robust_environment": environment,
                    "test_access": False,
                    "allowed": True,
                }
            )
        return self.robust_views[role]


@dataclass
class RigorousWorld:
    world_id: str
    world_seed: int
    factors: WorldFactors
    rules: dict[str, RuleTemplate]
    candidate_order: tuple[str, ...]
    addable_rule_ids: tuple[str, ...]
    edit_relations: dict[str, dict[str, str] | dict[str, tuple[str, ...]]]
    data: DataAccessGuard
    _ground_truth_rule_ids: tuple[str, ...]
    _true_weights_by_role: dict[str, dict[str, float]]
    generation_fingerprint: str
    truth_access_events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def initial_structure(self) -> tuple[str, ...]:
        return ("BIAS",)

    def ground_truth(self, *, purpose: str, run_id: str) -> tuple[str, ...]:
        if purpose != "final_report":
            raise PermissionError("Ground-truth rule identities are final-report only")
        self.truth_access_events.append(
            {"run_id": run_id, "purpose": purpose, "allowed": True}
        )
        return self._ground_truth_rule_ids


def _rule_library(
    attribute_count: int,
    relation_count: int,
    *,
    attribute_pair_limit: int | None = None,
) -> list[RuleTemplate]:
    """Build the shared rule catalogue.

    Public relation tasks may expose derived path features in addition to the
    four atomic features per body relation.  Pair rules remain limited to the
    atomic prefix so the catalogue does not turn into an uncontrolled
    quadratic expansion of derived features.  Synthetic worlds keep the
    historical behaviour by leaving ``attribute_pair_limit`` unset.
    """
    sources = ("fixed", "template", "miner", "language_model")
    rules: list[RuleTemplate] = []
    for attribute_id in range(attribute_count):
        for positive in (True, False):
            rules.append(
                RuleTemplate(
                    rule_id=f"ATTR_{attribute_id}_{'P' if positive else 'N'}",
                    kind="attribute",
                    head_positive=positive,
                    attribute_ids=(attribute_id,),
                    literal_count=2,
                    depth=1,
                    proposal_source=sources[(2 * attribute_id + int(positive)) % len(sources)],
                )
            )
    pair_count = attribute_count if attribute_pair_limit is None else min(
        attribute_count, max(0, int(attribute_pair_limit))
    )
    for left in range(pair_count):
        for right in range(left + 1, pair_count):
            rules.append(
                RuleTemplate(
                    rule_id=f"ATTRPAIR_{left}_{right}_P",
                    kind="attribute_pair",
                    head_positive=True,
                    attribute_ids=(left, right),
                    literal_count=3,
                    depth=2,
                    proposal_source=sources[(left + right) % len(sources)],
                )
            )
    for relation_id in range(relation_count):
        for positive in (True, False):
            rules.append(
                RuleTemplate(
                    rule_id=f"REL_{relation_id}_{'P' if positive else 'N'}",
                    kind="relation",
                    head_positive=positive,
                    relation_ids=(relation_id,),
                    literal_count=3,
                    depth=2,
                    proposal_source=sources[(relation_id + int(positive)) % len(sources)],
                )
            )
    for first in range(relation_count):
        for second in range(relation_count):
            rules.append(
                RuleTemplate(
                    rule_id=f"PATH_{first}_{second}_P",
                    kind="path",
                    head_positive=True,
                    relation_ids=(first, second),
                    literal_count=4,
                    depth=3,
                    proposal_source=sources[(first + 2 * second) % len(sources)],
                )
            )
    return rules


def ground_rule(
    rule: RuleTemplate,
    network: RelationalNetwork,
    registry: dict[str, RuleTemplate],
) -> tuple[GroundClause, ...]:
    if rule.kind == "bias":
        return bias_groundings(network.atom_count)
    if rule.kind == "merged":
        clauses: list[GroundClause] = []
        for component_id in rule.components:
            clauses.extend(ground_rule(registry[component_id], network, registry))
        return tuple(dict.fromkeys(clauses))
    clauses = []
    head_sign = bool(rule.head_positive)
    if rule.kind == "attribute":
        active = np.flatnonzero(network.attributes[:, rule.attribute_ids[0]])
        clauses.extend(GroundClause((int(index),), (head_sign,)) for index in active)
    elif rule.kind == "attribute_pair":
        active_mask = np.ones(network.atom_count, dtype=bool)
        for attribute_id in rule.attribute_ids:
            active_mask &= network.attributes[:, attribute_id].astype(bool)
        active = np.flatnonzero(active_mask)
        clauses.extend(GroundClause((int(index),), (head_sign,)) for index in active)
    elif rule.kind == "relation":
        relation = network.relations[rule.relation_ids[0]].astype(bool)
        for source, target in np.argwhere(relation):
            if source != target:
                clauses.append(
                    GroundClause((int(target), int(source)), (False, head_sign))
                )
    elif rule.kind == "path":
        first = network.relations[rule.relation_ids[0]].astype(np.int8)
        second = network.relations[rule.relation_ids[1]].astype(np.int8)
        reachable = (first @ second) > 0
        for source, target in np.argwhere(reachable):
            if source != target:
                clauses.append(
                    GroundClause((int(target), int(source)), (False, head_sign))
                )
    else:
        raise ValueError(f"Unknown rule kind: {rule.kind}")
    return tuple(dict.fromkeys(clauses))


def ground_network(
    network: RelationalNetwork,
    rules: dict[str, RuleTemplate],
) -> GroundedNetwork:
    return GroundedNetwork(
        network_id=network.network_id,
        labels=np.asarray(network.labels, dtype=np.int8).copy(),
        clauses_by_rule={
            rule_id: ground_rule(rule, network, rules) for rule_id, rule in rules.items()
        },
    )


def _manual_fit(rule_ids: Sequence[str], weights: Sequence[float]) -> MLNFitResult:
    return MLNFitResult(
        rule_ids=tuple(rule_ids),
        weights=np.asarray(weights, dtype=np.float64),
        converged=True,
        optimizer_success=True,
        optimizer_message="generative MLN",
        iterations=0,
        objective=0.0,
        gradient_norm=0.0,
        pseudo_likelihood_rows=0,
        grounding_count=0,
        fit_seconds=0.0,
        backend="native_grounded_mln_generator",
        optimizer="none",
    )


def _sample_factors(seed: int, difficulty: str, world_index: int) -> WorldFactors:
    rng = np.random.default_rng(seed)
    ranges = {
        "Easy": ((2, 3), (14, 20), (5, 6), (4, 5), (4, 6)),
        "Medium": ((3, 5), (22, 30), (6, 7), (5, 6), (6, 8)),
        "Hard": ((4, 6), (32, 44), (7, 8), (6, 7), (8, 10)),
    }
    if difficulty not in ranges:
        raise ValueError(f"Unknown difficulty: {difficulty}")
    true_range, candidate_range, node_range, network_range, budget_range = ranges[difficulty]
    drift_types = ("covariate", "concept", "structural", "mixed")
    return WorldFactors(
        difficulty=difficulty,
        true_rule_count=int(rng.integers(true_range[0], true_range[1] + 1)),
        candidate_count=int(rng.integers(candidate_range[0], candidate_range[1] + 1)),
        valid_distractor_ratio=float(rng.uniform(0.8, 3.5)),
        redundancy=float(rng.uniform(0.0, 0.65)),
        alternative_rule_rate=float(rng.uniform(0.05, 0.55)),
        interaction_strength=float(rng.uniform(0.4, 1.8)),
        rule_weight_scale=float(rng.uniform(0.65, 1.45)),
        support_concentration=float(rng.uniform(1.2, 4.5)),
        entity_frequency_skew=float(rng.uniform(0.0, 0.8)),
        relation_sparsity=float(rng.uniform(0.05, 0.30)),
        missingness_rate=float(rng.uniform(0.0, 0.18)),
        label_noise=float(rng.uniform(0.0, 0.12)),
        drift_type=str(rng.choice(drift_types)),
        drift_severity=float(rng.uniform(0.15, 0.9)),
        covariate_shift=float(rng.uniform(0.0, 0.8)),
        concept_shift=float(rng.uniform(0.0, 0.8)),
        structural_shift=float(rng.uniform(0.0, 0.8)),
        networks_per_split=int(rng.integers(network_range[0], network_range[1] + 1)),
        node_count=int(rng.integers(node_range[0], node_range[1] + 1)),
        refit_budget=int(rng.integers(budget_range[0], budget_range[1] + 1)),
        counterexample_type=COUNTEREXAMPLE_TYPES[world_index % len(COUNTEREXAMPLE_TYPES)],
    )


def _make_observed_network(
    rng: np.random.Generator,
    network_id: str,
    *,
    node_count: int,
    attribute_count: int,
    relation_count: int,
    factors: WorldFactors,
    shifted: bool,
) -> RelationalNetwork:
    concentration = factors.support_concentration
    attribute_probabilities = rng.beta(concentration, concentration + 1.0, size=attribute_count)
    relation_probabilities = np.clip(
        rng.normal(factors.relation_sparsity, 0.04, size=relation_count), 0.02, 0.65
    )
    if shifted and factors.drift_type in {"covariate", "mixed"}:
        attribute_probabilities = np.clip(
            attribute_probabilities
            + rng.normal(
                0.0,
                0.25 * factors.drift_severity * factors.covariate_shift,
                size=attribute_count,
            ),
            0.04,
            0.96,
        )
    if shifted and factors.drift_type in {"structural", "mixed"}:
        relation_probabilities = np.clip(
            relation_probabilities
            + rng.normal(
                0.0,
                0.16 * factors.drift_severity * factors.structural_shift,
                size=relation_count,
            ),
            0.02,
            0.65,
        )
    entity_scale = rng.lognormal(
        mean=-0.5 * factors.entity_frequency_skew**2,
        sigma=factors.entity_frequency_skew,
        size=(node_count, 1),
    )
    entity_probabilities = np.clip(attribute_probabilities[None, :] * entity_scale, 0.01, 0.99)
    attributes = rng.random((node_count, attribute_count)) < entity_probabilities
    for attribute_id in range(1, attribute_count):
        if rng.random() < factors.redundancy:
            copy_mask = rng.random(node_count) > 0.08
            attributes[copy_mask, attribute_id] = attributes[copy_mask, attribute_id - 1]
    relations = rng.random((relation_count, node_count, node_count)) < relation_probabilities[:, None, None]
    for relation_id in range(relation_count):
        np.fill_diagonal(relations[relation_id], False)
        if not relations[relation_id].any():
            source, target = rng.choice(node_count, size=2, replace=False)
            relations[relation_id, source, target] = True
    if factors.missingness_rate > 0.0:
        attributes[rng.random(attributes.shape) < factors.missingness_rate] = False
        relations[rng.random(relations.shape) < factors.missingness_rate] = False
    return RelationalNetwork(
        network_id=network_id,
        attributes=attributes.astype(np.int8),
        relations=relations.astype(np.int8),
        labels=np.zeros(node_count, dtype=np.int8),
    )


def _role_weights(
    rng: np.random.Generator,
    rule_ids: Sequence[str],
    rules: dict[str, RuleTemplate],
    factors: WorldFactors,
) -> dict[str, dict[str, float]]:
    base = {"BIAS": float(rng.uniform(-1.1, -0.2))}
    for rule_id in rule_ids:
        interaction = rules[rule_id].kind in {"attribute_pair", "relation", "path"}
        scale = factors.interaction_strength if interaction else 1.0
        base[rule_id] = float(rng.uniform(0.45, 1.35) * scale * factors.rule_weight_scale)
    result: dict[str, dict[str, float]] = {}
    for role in DATA_ROLES:
        weights = dict(base)
        if role == "D_ood_test":
            for rule_id in rule_ids:
                perturbation = float(
                    rng.normal(
                        0.0,
                        factors.drift_severity * factors.concept_shift * 0.95,
                    )
                )
                weights[rule_id] += perturbation
            if factors.counterexample_type == "mechanism_change":
                selected = str(rng.choice(rule_ids))
                weights[selected] *= -1.0
            elif factors.counterexample_type == "target_emergent":
                selected = str(rng.choice(rule_ids))
                weights[selected] = abs(weights[selected]) * 1.8
            elif factors.counterexample_type == "synergy":
                for rule_id in rule_ids:
                    if rules[rule_id].kind in {"attribute_pair", "path"}:
                        weights[rule_id] *= 1.6
            elif factors.counterexample_type == "substitute_bundle":
                for rule_id in rule_ids[:2]:
                    weights[rule_id] *= 0.55
        result[role] = weights
    return result


def _assign_labels(
    network: RelationalNetwork,
    rules: dict[str, RuleTemplate],
    rule_ids: Sequence[str],
    weights: dict[str, float],
    rng: np.random.Generator,
    label_noise: float,
) -> RelationalNetwork:
    grounded = ground_network(network, rules)
    ordered = ("BIAS", *tuple(rule_ids))
    fit = _manual_fit(ordered, [weights[rule_id] for rule_id in ordered])
    labels = sample_exact_assignment(grounded, fit, rng)
    if label_noise > 0.0:
        labels = np.logical_xor(labels.astype(bool), rng.random(len(labels)) < label_noise).astype(
            np.int8
        )
    return replace(network, labels=labels)


def _perturb_network(
    network: RelationalNetwork,
    environment: str,
    severity: float,
    rng: np.random.Generator,
) -> RelationalNetwork:
    attributes = np.asarray(network.attributes, dtype=np.int8).copy()
    relations = np.asarray(network.relations, dtype=np.int8).copy()
    rate = float(np.clip(0.08 + 0.32 * severity, 0.05, 0.45))
    if environment == "missingness":
        attributes[rng.random(attributes.shape) < rate] = 0
        relations[rng.random(relations.shape) < rate] = 0
    elif environment == "relation_noise":
        flip = rng.random(relations.shape) < rate * 0.5
        relations = np.logical_xor(relations.astype(bool), flip).astype(np.int8)
        for relation_id in range(relations.shape[0]):
            np.fill_diagonal(relations[relation_id], 0)
    elif environment == "entity_frequency":
        chosen = rng.choice(attributes.shape[0], size=max(1, attributes.shape[0] // 3), replace=False)
        attributes[chosen] = rng.binomial(1, 0.1 + 0.6 * rate, size=attributes[chosen].shape)
    elif environment == "predicate_noise":
        chosen = int(rng.integers(0, attributes.shape[1]))
        flip = rng.random(attributes.shape[0]) < rate
        attributes[:, chosen] = np.logical_xor(attributes[:, chosen].astype(bool), flip).astype(np.int8)
    elif environment == "relation_pattern":
        for relation_id in range(relations.shape[0]):
            if rng.random() < 0.5:
                relations[relation_id] = relations[relation_id].T
    elif environment == "domain_shift":
        attributes = rng.binomial(
            1,
            np.clip(attributes.mean(axis=0) + rng.normal(0.0, rate, attributes.shape[1]), 0.05, 0.95),
            size=attributes.shape,
        ).astype(np.int8)
    else:
        raise ValueError(f"Unknown robust environment: {environment}")
    return RelationalNetwork(
        network_id=f"{network.network_id}::{environment}",
        attributes=attributes,
        relations=relations,
        labels=np.asarray(network.labels, dtype=np.int8).copy(),
    )


def _build_edit_relations(
    rules: dict[str, RuleTemplate],
    candidate_ids: Sequence[str],
) -> tuple[dict[str, RuleTemplate], dict[str, dict[str, Any]]]:
    generalize: dict[str, str] = {}
    specialize: dict[str, str] = {}
    prune: dict[str, str] = {}
    by_signature = {
        (rule.kind, rule.attribute_ids, rule.relation_ids, rule.head_positive): rule_id
        for rule_id, rule in rules.items()
    }
    for rule_id in candidate_ids:
        rule = rules[rule_id]
        if not rule.admissible:
            continue
        if rule.kind == "attribute_pair":
            target = by_signature.get(("attribute", (rule.attribute_ids[0],), (), rule.head_positive))
            if target in candidate_ids and rules[str(target)].admissible:
                generalize[rule_id] = target
                specialize.setdefault(target, rule_id)
            prune_target = by_signature.get(
                ("attribute", (rule.attribute_ids[1],), (), rule.head_positive)
            )
            if prune_target in candidate_ids and rules[str(prune_target)].admissible:
                prune[rule_id] = prune_target
        elif rule.kind == "path":
            target = by_signature.get(("relation", (), (rule.relation_ids[0],), rule.head_positive))
            if target in candidate_ids and rules[str(target)].admissible:
                generalize[rule_id] = target
                specialize.setdefault(target, rule_id)
            prune_target = by_signature.get(
                ("relation", (), (rule.relation_ids[1],), rule.head_positive)
            )
            if prune_target in candidate_ids and rules[str(prune_target)].admissible:
                prune[rule_id] = prune_target

    updated = dict(rules)
    merge_targets: dict[str, tuple[str, ...]] = {}
    compatible = [rule_id for rule_id in candidate_ids if rules[rule_id].admissible]
    for first, second in zip(compatible[::2], compatible[1::2]):
        left, right = sorted((first, second))
        merge_id = f"MERGED::{left}::{right}"
        updated[merge_id] = RuleTemplate(
            rule_id=merge_id,
            kind="merged",
            components=(left, right),
            literal_count=rules[left].literal_count + rules[right].literal_count,
            depth=max(rules[left].depth, rules[right].depth) + 1,
            proposal_source="compiler_merge",
            addable=False,
        )
        merge_targets[merge_id] = (left, right)
    return updated, {
        "generalize": generalize,
        "specialize": specialize,
        "prune": prune,
        "merge": merge_targets,
    }


def generate_rigorous_world(
    world_seed: int,
    difficulty: str,
    *,
    world_index: int = 0,
    support_threshold: float = 0.01,
) -> RigorousWorld:
    """Generate one frozen world without exposing generator truth to search."""

    factors = _sample_factors(world_seed, difficulty, world_index)
    rng = np.random.default_rng(world_seed)
    attribute_count = 8
    relation_count = 4
    library = _rule_library(attribute_count, relation_count)
    library_by_id = {rule.rule_id: rule for rule in library}
    eligible_truth = [rule.rule_id for rule in library if rule.kind != "merged"]
    truth_ids = tuple(
        str(value)
        for value in rng.choice(eligible_truth, size=factors.true_rule_count, replace=False)
    )
    remaining = [rule_id for rule_id in eligible_truth if rule_id not in truth_ids]
    distractor_count = max(0, factors.candidate_count - len(truth_ids))
    truth_rules = [library_by_id[rule_id] for rule_id in truth_ids]

    def related_to_truth(rule_id: str) -> bool:
        rule = library_by_id[rule_id]
        return any(
            bool(set(rule.attribute_ids) & set(truth.attribute_ids))
            or bool(set(rule.relation_ids) & set(truth.relation_ids))
            for truth in truth_rules
        )

    related = [rule_id for rule_id in remaining if related_to_truth(rule_id)]
    related_count = min(
        distractor_count,
        len(related),
        int(round(distractor_count * factors.alternative_rule_rate)),
    )
    selected_related = (
        [str(value) for value in rng.choice(related, size=related_count, replace=False)]
        if related_count
        else []
    )
    unrelated = [rule_id for rule_id in remaining if rule_id not in selected_related]
    selected_other = [
        str(value)
        for value in rng.choice(
            unrelated,
            size=distractor_count - related_count,
            replace=False,
        )
    ]
    distractors = selected_related + selected_other
    candidate_ids = list(truth_ids) + distractors
    rng.shuffle(candidate_ids)

    rules = {"BIAS": RuleTemplate("BIAS", "bias", literal_count=1, depth=0, addable=False)}
    invalid_count = min(
        len(distractors),
        max(1, int(round(len(distractors) / (1.0 + factors.valid_distractor_ratio)))),
    )
    invalid_candidates = set(
        str(value)
        for value in rng.choice(
            [rule_id for rule_id in candidate_ids if rule_id not in truth_ids],
            size=invalid_count,
            replace=False,
        )
    )
    invalid_fields = tuple(MASK_FIELDS[:-1])
    for rule_id in candidate_ids:
        rule = library_by_id[rule_id]
        if rule_id in invalid_candidates:
            field_name = str(rng.choice(invalid_fields))
            rule = replace(rule, **{field_name: False})
        rules[rule_id] = rule

    true_weights = _role_weights(rng, truth_ids, rules, factors)
    relational_splits: dict[str, tuple[RelationalNetwork, ...]] = {}
    for role_index, role in enumerate(DATA_ROLES):
        role_networks = []
        for network_index in range(factors.networks_per_split):
            role_rng = np.random.default_rng(
                np.random.SeedSequence([world_seed, role_index, network_index, 9103])
            )
            shifted = role == "D_ood_test"
            observed = _make_observed_network(
                role_rng,
                f"{difficulty}-{world_index:03d}-{role}-{network_index:03d}",
                node_count=factors.node_count,
                attribute_count=attribute_count,
                relation_count=relation_count,
                factors=factors,
                shifted=shifted,
            )
            role_networks.append(
                _assign_labels(
                    observed,
                    rules,
                    truth_ids,
                    true_weights[role],
                    role_rng,
                    factors.label_noise,
                )
            )
        role_labels = np.concatenate([network.labels for network in role_networks])
        if np.unique(role_labels).size < 2:
            chosen_network = int(rng.integers(0, len(role_networks)))
            chosen_atom = int(rng.integers(0, role_networks[chosen_network].atom_count))
            corrected = np.asarray(role_networks[chosen_network].labels, dtype=np.int8).copy()
            corrected[chosen_atom] = 1 - corrected[chosen_atom]
            role_networks[chosen_network] = replace(
                role_networks[chosen_network], labels=corrected
            )
        relational_splits[role] = tuple(role_networks)

    gen_grounded = [ground_network(network, rules) for network in relational_splits["D_gen"]]
    total_possible = sum(network.atom_count for network in gen_grounded)
    for rule_id in candidate_ids:
        count = sum(len(network.clauses_by_rule[rule_id]) for network in gen_grounded)
        rate = float(count / max(1, total_possible))
        rules[rule_id] = replace(
            rules[rule_id],
            support_count_gen=int(count),
            support_rate_gen=rate,
            support_valid=bool(rules[rule_id].support_valid and rate >= support_threshold),
        )

    rules, edit_relations = _build_edit_relations(rules, candidate_ids)
    grounded_splits = {
        role: tuple(ground_network(network, rules) for network in networks)
        for role, networks in relational_splits.items()
    }
    robust_views: dict[str, dict[str, tuple[GroundedNetwork, ...]]] = {}
    for role_index, role in enumerate(("D_pol", "D_val")):
        robust_views[role] = {}
        for environment_index, environment in enumerate(ROBUST_ENVIRONMENTS):
            perturbed = []
            for network_index, network in enumerate(relational_splits[role]):
                perturb_rng = np.random.default_rng(
                    np.random.SeedSequence(
                        [world_seed, role_index, environment_index, network_index, 17011]
                    )
                )
                perturbed.append(
                    _perturb_network(network, environment, factors.drift_severity, perturb_rng)
                )
            robust_views[role][environment] = tuple(
                ground_network(network, rules) for network in perturbed
            )

    addable = tuple(rule_id for rule_id in candidate_ids if rules[rule_id].addable)
    fingerprint = stable_hash(
        {
            "world_seed": world_seed,
            "factors": factors.as_dict(),
            "candidate_order": candidate_ids,
            "candidate_keys": [rules[rule_id].canonical_key for rule_id in candidate_ids],
            "split_ids": {
                role: [network.network_id for network in networks]
                for role, networks in grounded_splits.items()
            },
        }
    )
    return RigorousWorld(
        world_id=f"rigorous-{difficulty.lower()}-{world_index:03d}-{world_seed}",
        world_seed=int(world_seed),
        factors=factors,
        rules=rules,
        candidate_order=tuple(candidate_ids),
        addable_rule_ids=addable,
        edit_relations=edit_relations,
        data=DataAccessGuard(grounded_splits, robust_views),
        _ground_truth_rule_ids=tuple(truth_ids),
        _true_weights_by_role=true_weights,
        generation_fingerprint=fingerprint,
    )


def public_candidate_records(world: RigorousWorld) -> list[dict[str, Any]]:
    return [
        {
            "world_id": world.world_id,
            "candidate_position": position,
            **world.rules[rule_id].public_record(),
            "used_splits": json.dumps(["D_gen"]),
            "used_test_splits": json.dumps([]),
        }
        for position, rule_id in enumerate(world.candidate_order)
    ]


def ground_truth_records(world: RigorousWorld, *, run_id: str) -> list[dict[str, Any]]:
    truth = set(world.ground_truth(purpose="final_report", run_id=run_id))
    return [
        {
            "run_id": run_id,
            "world_id": world.world_id,
            "rule_id": rule_id,
            "is_ground_truth": rule_id in truth,
            "true_weight_D_gen": world._true_weights_by_role["D_gen"].get(rule_id, 0.0),
            "true_weight_D_ood_test": world._true_weights_by_role["D_ood_test"].get(rule_id, 0.0),
            "access_stage": "final_report",
        }
        for rule_id in world.candidate_order
    ]

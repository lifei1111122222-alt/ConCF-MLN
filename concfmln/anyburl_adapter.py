"""Pinned AnyBURL proposal-source adapter for the reviewer extension.

The official executable is used unchanged and only sees ``D_gen`` triples.
AnyBURL is stochastic and does not expose a seed in the pinned release, so the
ledger stores the exact input, executable hash, output, and output hash for
each bounded run instead of claiming bitwise rerun determinism.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import psutil

from .evidence_upgrade import TemporalBundle


_ATOM_PATTERN = re.compile(r"^([^()\s]+)\(([^,()\s]+),([^,()\s]+)\)$")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class AnyBURLAtom:
    relation: str
    left: str
    right: str


@dataclass(frozen=True)
class AnyBURLRule:
    predicted: int
    correctly_predicted: int
    confidence: float
    head: AnyBURLAtom
    body: tuple[AnyBURLAtom, ...]
    raw_line: str


@dataclass(frozen=True)
class AnyBURLExecution:
    dataset: str
    run_index: int
    exit_code: int
    wall_clock_seconds: float
    peak_rss_bytes: int
    input_path: Path
    input_sha256: str
    output_path: Path
    output_sha256: str
    stdout_path: Path
    stderr_path: Path
    learned_rule_count: int


def _parse_atom(value: str) -> AnyBURLAtom:
    match = _ATOM_PATTERN.match(value.strip())
    if match is None:
        raise ValueError(f"Malformed AnyBURL atom: {value!r}")
    return AnyBURLAtom(*match.groups())


def parse_anyburl_rule(line: str) -> AnyBURLRule:
    tokens = line.rstrip("\r\n").split("\t")
    if len(tokens) != 4:
        raise ValueError("AnyBURL rule row must contain four tab-separated fields")
    formula = tokens[3].split(" <= ", 1)
    if len(formula) != 2:
        raise ValueError("AnyBURL rule formula lacks the '<=' separator")
    body_tokens = [token for token in formula[1].split(" ") if token]
    if not body_tokens:
        raise ValueError("AnyBURL rule body is empty")
    return AnyBURLRule(
        predicted=int(tokens[0]),
        correctly_predicted=int(tokens[1]),
        confidence=float(tokens[2]),
        head=_parse_atom(formula[0]),
        body=tuple(_parse_atom(token) for token in body_tokens),
        raw_line=line.rstrip("\r\n"),
    )


def read_anyburl_rules(path: str | Path) -> tuple[list[AnyBURLRule], list[dict[str, Any]]]:
    rules: list[AnyBURLRule] = []
    failures: list[dict[str, Any]] = []
    for line_index, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        if not line.strip() or line.startswith("#"):
            continue
        try:
            rules.append(parse_anyburl_rule(line))
        except (TypeError, ValueError) as exc:
            failures.append(
                {
                    "line_index": int(line_index),
                    "raw_line": line,
                    "failure_type": type(exc).__name__,
                    "failure_message": str(exc),
                }
            )
    return rules, failures


def _relation_id(label: str) -> int | None:
    match = re.fullmatch(r"r(-?\d+)", label)
    return int(match.group(1)) if match is not None else None


def map_rule_to_attribute_id(
    rule: AnyBURLRule,
    *,
    target_relation_id: int,
    body_relation_ids: Sequence[int],
) -> tuple[int | None, str]:
    """Map a supported AnyBURL path rule to the common MLN feature schema."""

    if _relation_id(rule.head.relation) != int(target_relation_id):
        return None, "non_target_head"
    head_left, head_right = rule.head.left, rule.head.right
    if head_left == head_right or not {head_left, head_right}.issubset({"X", "Y"}):
        return None, "unsupported_head_terms"
    relation_positions = {int(value): index for index, value in enumerate(body_relation_ids)}
    body_ids = [_relation_id(atom.relation) for atom in rule.body]
    if any(value is None for value in body_ids):
        return None, "non_numeric_relation_label"
    if any(int(value) not in relation_positions for value in body_ids if value is not None):
        return None, "body_relation_outside_common_schema"
    count = len(body_relation_ids)

    if len(rule.body) == 1:
        atom = rule.body[0]
        position = relation_positions[int(body_ids[0])]
        if (atom.left, atom.right) == (head_left, head_right):
            return position, "mapped_direct"
        if (atom.left, atom.right) == (head_right, head_left):
            return count + position, "mapped_inverse"
        return None, "unsupported_single_atom_binding"

    if len(rule.body) != 2:
        return None, "unsupported_body_length"
    for first_index, second_index in ((0, 1), (1, 0)):
        first = rule.body[first_index]
        second = rule.body[second_index]
        if first.right != second.left:
            continue
        first_position = relation_positions[int(body_ids[first_index])]
        second_position = relation_positions[int(body_ids[second_index])]
        pair_offset = first_position * count + second_position
        if first.left == head_left and second.right == head_right:
            return 4 * count + pair_offset, "mapped_forward_path"
        if first.left == head_right and second.right == head_left:
            return 4 * count + count * count + pair_offset, "mapped_reverse_path"
    return None, "unsupported_two_atom_binding"


def map_rules_to_bundle(
    bundle: TemporalBundle,
    rules: Iterable[AnyBURLRule],
    *,
    dataset: str,
    run_index: int,
) -> tuple[tuple[str, ...], list[dict[str, Any]]]:
    body_relation_ids = tuple(
        int(value) for value in json.loads(str(bundle.source_metadata["body_relation_ids"]))
    ) if isinstance(bundle.source_metadata["body_relation_ids"], str) else tuple(
        int(value) for value in bundle.source_metadata["body_relation_ids"]
    )
    catalogue = {
        int(rule.attribute_ids[0]): rule_id
        for rule_id, rule in bundle.world.rules.items()
        if rule.kind == "attribute"
        and rule.head_positive
        and len(rule.attribute_ids) == 1
    }
    rows: list[dict[str, Any]] = []
    best_confidence: dict[str, float] = {}
    for rule_index, rule in enumerate(rules):
        attribute_id, mapping_status = map_rule_to_attribute_id(
            rule,
            target_relation_id=bundle.target_relation_id,
            body_relation_ids=body_relation_ids,
        )
        candidate_id = catalogue.get(int(attribute_id)) if attribute_id is not None else None
        compiler_present = candidate_id is not None
        compiler_admissible = bool(
            compiler_present and bundle.world.rules[str(candidate_id)].admissible
        )
        if compiler_admissible:
            best_confidence[str(candidate_id)] = max(
                best_confidence.get(str(candidate_id), float("-inf")),
                float(rule.confidence),
            )
        rows.append(
            {
                "dataset": dataset,
                "task_id": bundle.task_id,
                "target_relation_id": bundle.target_relation_id,
                "anyburl_run_index": int(run_index),
                "anyburl_rule_index": int(rule_index),
                "predicted_count": int(rule.predicted),
                "correctly_predicted_count": int(rule.correctly_predicted),
                "confidence": float(rule.confidence),
                "head_relation": rule.head.relation,
                "body_length": int(len(rule.body)),
                "raw_rule": rule.raw_line,
                "mapped_attribute_id": "" if attribute_id is None else int(attribute_id),
                "mapping_status": mapping_status,
                "canonical_candidate_id": candidate_id or "",
                "canonicalization_success": bool(attribute_id is not None),
                "common_catalogue_match": compiler_present,
                "compiler_admissible": compiler_admissible,
                "used_splits": json.dumps(["D_gen"]),
                "used_test_splits": json.dumps([]),
                "used_test_for_selection": False,
            }
        )
    ordered = tuple(
        candidate_id
        for candidate_id, _ in sorted(
            best_confidence.items(), key=lambda item: (-item[1], item[0])
        )
    )
    return ordered, rows


def write_anyburl_training(path: str | Path, triples: np.ndarray) -> dict[str, Any]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    unique = np.unique(np.asarray(triples[:, :3], dtype=np.int64), axis=0)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for head, relation, tail in unique:
            handle.write(f"e{int(head)}\tr{int(relation)}\te{int(tail)}\n")
    temporary.replace(target)
    return {
        "input_temporal_row_count": int(len(triples)),
        "input_unique_triple_count": int(len(unique)),
        "input_sha256": sha256_file(target),
    }


def _properties_text(
    *,
    training_path: Path,
    output_prefix: Path,
    target_relations: Sequence[int],
    settings: Mapping[str, Any],
) -> str:
    values = {
        "PATH_TRAINING": training_path.resolve().as_posix(),
        "PATH_OUTPUT": output_prefix.resolve().as_posix(),
        "SNAPSHOTS_AT": int(settings["learning_seconds"]),
        "WORKER_THREADS": int(settings["worker_threads"]),
        "BATCH_TIME": 1000,
        "SINGLE_RELATIONS": ",".join(f"r{int(value)}" for value in target_relations),
        "CONSTANTS_OFF": "true",
        "ZERO_RULES_ACTIVE": "false",
        "MAX_LENGTH_CYCLIC": int(settings["max_rule_length"]),
        "MAX_LENGTH_ACYCLIC": 1,
        "MAX_LENGTH_GROUNDED_CYCLIC": 1,
        "THRESHOLD_CONFIDENCE": float(settings["confidence_threshold"]),
        "THRESHOLD_CORRECT_PREDICTIONS": int(
            settings["correct_prediction_threshold"]
        ),
    }
    return "\n".join(f"{key} = {value}" for key, value in values.items()) + "\n"


def run_anyburl(
    *,
    jar_path: str | Path,
    expected_jar_sha256: str,
    dataset: str,
    run_index: int,
    training_path: str | Path,
    target_relations: Sequence[int],
    output_dir: str | Path,
    settings: Mapping[str, Any],
) -> AnyBURLExecution:
    jar = Path(jar_path).resolve()
    observed_hash = sha256_file(jar)
    if observed_hash.lower() != str(expected_jar_sha256).lower():
        raise RuntimeError(
            f"AnyBURL artifact hash mismatch: expected {expected_jar_sha256}, found {observed_hash}"
        )
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    config_path = destination / "learn.properties"
    output_prefix = destination / "rules"
    config_path.write_text(
        _properties_text(
            training_path=Path(training_path),
            output_prefix=output_prefix,
            target_relations=target_relations,
            settings=settings,
        ),
        encoding="utf-8",
    )
    stdout_path = destination / "stdout.log"
    stderr_path = destination / "stderr.log"
    command = [
        "java",
        f"-Xmx{settings['java_max_heap']}",
        "-cp",
        str(jar),
        "de.unima.ki.anyburl.Learn",
        str(config_path),
    ]
    started = time.perf_counter()
    peak_rss = 0
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        process = subprocess.Popen(command, stdout=stdout, stderr=stderr)
        observed_process = psutil.Process(process.pid)
        timeout = float(settings["learning_seconds"]) + 180.0
        while process.poll() is None:
            if time.perf_counter() - started > timeout:
                process.kill()
                process.wait(timeout=30)
                raise TimeoutError(f"AnyBURL exceeded its bounded timeout for {dataset}")
            try:
                rss = observed_process.memory_info().rss
                rss += sum(
                    child.memory_info().rss
                    for child in observed_process.children(recursive=True)
                    if child.is_running()
                )
                peak_rss = max(peak_rss, int(rss))
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                pass
            time.sleep(0.05)
        exit_code = int(process.wait())
    snapshot = Path(f"{output_prefix}-{int(settings['learning_seconds'])}")
    if not snapshot.is_file():
        candidates = sorted(destination.glob("rules-*"), key=lambda path: path.stat().st_mtime)
        if not candidates:
            raise RuntimeError(
                f"AnyBURL produced no rule snapshot for {dataset}; exit code={exit_code}"
            )
        snapshot = candidates[-1]
    final_output = destination / "rules.txt"
    shutil.copy2(snapshot, final_output)
    if snapshot != final_output:
        snapshot.unlink(missing_ok=True)
    rules, _ = read_anyburl_rules(final_output)
    return AnyBURLExecution(
        dataset=dataset,
        run_index=int(run_index),
        exit_code=exit_code,
        wall_clock_seconds=float(time.perf_counter() - started),
        peak_rss_bytes=int(peak_rss),
        input_path=Path(training_path).resolve(),
        input_sha256=sha256_file(training_path),
        output_path=final_output,
        output_sha256=sha256_file(final_output),
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        learned_rule_count=len(rules),
    )

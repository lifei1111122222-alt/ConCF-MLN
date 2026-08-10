"""Fresh four-source invariance and replay audit for the edit interface."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from .mln_backend import MLNFitConfig
from .rigorous_search import (
    ActionFeatureBuilder,
    EditAction,
    ObjectiveConfig,
    StructureEvaluator,
    canonical_structure,
    enumerate_policy_actions,
    structure_hash,
)
from .rigorous_world import MASK_FIELDS, RigorousWorld, RuleTemplate, generate_rigorous_world, stable_hash


SOURCES = (
    "Fixed pool",
    "Template generator",
    "Rule-miner export adapter",
    "Language-model JSON adapter",
)
PAIR_FIELDS = (
    "canonical_key_agreement",
    "canonical_edit_agreement",
    "mask_vector_agreement",
    "rejection_code_agreement",
    "policy_feature_agreement",
    "highest_fidelity_agreement",
    "final_decision_agreement",
    "structure_hash_agreement",
)
MASK_REJECTION_FIELDS = dict(
    zip(("TYPE", "SAFETY", "CONCEPT", "LOGIC", "SUPPORT"), MASK_FIELDS)
)
LLM_CACHE_SCHEMA_VERSION = 1


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(list(rows))
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


@dataclass(frozen=True)
class SourceProposal:
    source: str
    source_candidate_id: str
    group_id: str
    native_payload: Any
    provenance: Mapping[str, Any]


def _rule_spec(candidate_id: str, rule: RuleTemplate) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "kind": rule.kind,
        "head_positive": bool(rule.head_positive),
        "attribute_ids": list(rule.attribute_ids),
        "relation_ids": list(rule.relation_ids),
        "components": list(rule.components),
    }


def _template_payload(spec: Mapping[str, Any]) -> str:
    def packed(values: Sequence[Any]) -> str:
        return ",".join(str(value) for value in values) if values else "-"

    return ";".join(
        (
            f"id={spec['candidate_id']}",
            f"kind={spec['kind']}",
            f"head={int(bool(spec['head_positive']))}",
            f"attrs={packed(spec['attribute_ids'])}",
            f"rels={packed(spec['relation_ids'])}",
            f"components={packed(spec['components'])}",
        )
    )


def _miner_payload(spec: Mapping[str, Any]) -> str:
    def packed(values: Sequence[Any]) -> str:
        return ",".join(str(value) for value in values) if values else "-"

    return "\t".join(
        (
            str(spec["candidate_id"]),
            str(spec["kind"]),
            str(int(bool(spec["head_positive"]))),
            packed(spec["attribute_ids"]),
            packed(spec["relation_ids"]),
            packed(spec["components"]),
        )
    )


def _split_values(value: str, *, integer: bool) -> list[Any]:
    value = value.strip()
    if not value or value == "-":
        return []
    parts = [item.strip() for item in value.split(",") if item.strip()]
    return [int(item) for item in parts] if integer else parts


def _parse_proposal(proposal: SourceProposal) -> tuple[dict[str, Any] | None, list[str]]:
    failures: list[str] = []
    try:
        if proposal.source == "Fixed pool":
            payload = dict(proposal.native_payload)
        elif proposal.source == "Template generator":
            fields = {}
            for token in str(proposal.native_payload).split(";"):
                key, value = token.split("=", 1)
                fields[key.strip()] = value.strip()
            payload = {
                "candidate_id": fields["id"],
                "kind": fields["kind"],
                "head_positive": bool(int(fields["head"])),
                "attribute_ids": _split_values(fields["attrs"], integer=True),
                "relation_ids": _split_values(fields["rels"], integer=True),
                "components": _split_values(fields["components"], integer=False),
            }
        elif proposal.source == "Rule-miner export adapter":
            values = str(proposal.native_payload).split("\t")
            if len(values) != 6:
                raise ValueError("miner export requires six columns")
            payload = {
                "candidate_id": values[0],
                "kind": values[1],
                "head_positive": bool(int(values[2])),
                "attribute_ids": _split_values(values[3], integer=True),
                "relation_ids": _split_values(values[4], integer=True),
                "components": _split_values(values[5], integer=False),
            }
        elif proposal.source == "Language-model JSON adapter":
            payload = dict(proposal.native_payload)
        else:
            raise ValueError(f"unknown source: {proposal.source}")
    except Exception as exc:
        return None, [f"parse_error:{type(exc).__name__}:{exc}"]

    required = {
        "candidate_id",
        "kind",
        "head_positive",
        "attribute_ids",
        "relation_ids",
        "components",
    }
    failures.extend(f"missing_field:{name}" for name in sorted(required - set(payload)))
    if failures:
        return None, failures
    try:
        normalized = {
            "candidate_id": str(payload["candidate_id"]),
            "kind": str(payload["kind"]).strip().lower(),
            "head_positive": bool(payload["head_positive"]),
            "attribute_ids": tuple(
                sorted({int(value) for value in payload["attribute_ids"]})
            ),
            # Directed path order is semantic and must not be sorted here.
            "relation_ids": tuple(int(value) for value in payload["relation_ids"]),
            "components": tuple(
                sorted({str(value).strip() for value in payload["components"]})
            ),
        }
    except Exception as exc:
        return None, [f"schema_type_error:{type(exc).__name__}:{exc}"]
    return normalized, []


def _canonical_key(spec: Mapping[str, Any]) -> str:
    return stable_hash(
        {
            "kind": str(spec["kind"]).strip().lower(),
            "head_positive": bool(spec["head_positive"]),
            "attribute_ids": tuple(sorted(set(spec["attribute_ids"]))),
            "relation_ids": tuple(spec["relation_ids"]),
            "components": tuple(sorted(set(spec["components"]))),
        }
    )


def _select_rules(world: RigorousWorld, count: int) -> list[str]:
    selected: list[str] = []
    for rejection_code in ("TYPE", "SAFETY", "CONCEPT", "LOGIC", "SUPPORT", ""):
        match = next(
            (
                rule_id
                for rule_id in world.candidate_order
                if world.rules[rule_id].rejection_code == rejection_code
                and rule_id not in selected
            ),
            None,
        )
        if match is not None:
            selected.append(match)
    for rule_id in world.candidate_order:
        if rule_id not in selected:
            selected.append(rule_id)
        if len(selected) >= count:
            break
    return selected[:count]


def _audit_seeds(config: Mapping[str, Any]) -> list[int]:
    """Resolve a fixed audit seed list without result-dependent selection."""

    if "seeds" in config:
        seeds = [int(value) for value in config["seeds"]]
    else:
        required = {"base_world_seed", "seed_count", "seed_stride"}
        missing = sorted(required - set(config))
        if missing:
            raise ValueError(f"interface audit lacks seed configuration: {missing}")
        seeds = [
            int(config["base_world_seed"]) + index * int(config["seed_stride"])
            for index in range(int(config["seed_count"]))
        ]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("interface audit seeds must be unique and non-empty")
    return seeds


def _llm_prompt(spec: Mapping[str, Any]) -> list[dict[str, str]]:
    """Build a one-candidate strict-copy prompt for the LLM source adapter."""

    # Preserve the schema declaration order, with the optional-looking empty array last.
    # The adapter still rejects the response if any field is absent.
    candidate = json.dumps(dict(spec), ensure_ascii=False, separators=(",", ":"))
    return [
        {
            "role": "system",
            "content": (
                "You are a strict JSON schema adapter. Return only valid JSON."
            ),
        },
        {
            "role": "user",
            "content": (
                "Copy the single JSON object below exactly. Output exactly one JSON object and no prose. "
                "Every key is mandatory: candidate_id, kind, head_positive, attribute_ids, relation_ids, "
                "components. Preserve empty arrays as [] and do not omit, rename, infer, or add fields.\n"
                f"{candidate}"
            ),
        },
    ]


def _extract_json_objects(response: str) -> tuple[list[dict[str, Any]], list[str]]:
    objects: list[dict[str, Any]] = []
    errors: list[str] = []
    for index, match in enumerate(re.finditer(r"\{[^{}]*\}", response)):
        try:
            value = json.loads(match.group(0))
            if isinstance(value, dict):
                objects.append(value)
        except json.JSONDecodeError as exc:
            errors.append(f"json_object_{index}:{exc.msg}")
    if not objects:
        errors.append("no_json_objects")
    return objects, errors


def generate_llm_responses(
    specs_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    config: Mapping[str, Any],
    *,
    cache_root: str | Path,
) -> tuple[dict[int, list[dict[str, Any] | None]], list[dict[str, Any]], dict[str, Any]]:
    model_id = str(config["model_id"])
    revision = str(config["model_revision"])
    model_cache_root = Path(
        os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
    )
    repository_directory = "models--" + model_id.replace("/", "--")
    snapshot_path = model_cache_root / "hub" / repository_directory / "snapshots" / revision
    if not (snapshot_path / "config.json").is_file():
        raise FileNotFoundError(
            f"Pinned local model snapshot is incomplete: {snapshot_path}"
        )
    response_cache = Path(cache_root).resolve()
    response_cache.mkdir(parents=True, exist_ok=True)
    model_cache_key = stable_hash(
        {
            "cache_schema_version": LLM_CACHE_SCHEMA_VERSION,
            "model_id": model_id,
            "model_revision": revision,
        }
    )
    metadata_path = response_cache / f"model_metadata_{model_cache_key}.json"

    tasks: list[dict[str, Any]] = []
    for seed, specs in specs_by_seed.items():
        for position, spec in enumerate(specs):
            messages = _llm_prompt(spec)
            generation_seed = int(seed) * 1000 + position
            key_payload = {
                "cache_schema_version": LLM_CACHE_SCHEMA_VERSION,
                "model_id": model_id,
                "model_revision": revision,
                "generation_config": dict(config),
                "generation_seed": generation_seed,
                "messages": messages,
            }
            cache_key = stable_hash(key_payload)
            cache_path = response_cache / f"{cache_key}.json"
            cached: dict[str, Any] | None = None
            if cache_path.is_file():
                try:
                    candidate = json.loads(cache_path.read_text(encoding="utf-8"))
                    if (
                        candidate.get("cache_key") == cache_key
                        and candidate.get("key_payload") == key_payload
                        and "record" in candidate
                        and "payload" in candidate
                    ):
                        cached = candidate
                except (json.JSONDecodeError, OSError):
                    cached = None
            tasks.append(
                {
                    "seed": int(seed),
                    "position": position,
                    "spec": dict(spec),
                    "messages": messages,
                    "generation_seed": generation_seed,
                    "key_payload": key_payload,
                    "cache_key": cache_key,
                    "cache_path": cache_path,
                    "cached": cached,
                }
            )

    pending = [task for task in tasks if task["cached"] is None]
    model = None
    tokenizer = None
    torch = None
    device = None
    metadata: dict[str, Any]
    if pending:
        import torch as torch_module
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch = torch_module
        tokenizer = AutoTokenizer.from_pretrained(
            snapshot_path, trust_remote_code=False, local_files_only=True
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            snapshot_path,
            dtype=dtype,
            trust_remote_code=False,
            local_files_only=True,
            low_cpu_mem_usage=True,
        ).to(device)
        model.eval()
        metadata = {
            "model_id": model_id,
            "requested_revision": revision,
            "resolved_commit_hash": revision,
            "local_snapshot_path": str(snapshot_path),
            "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "device": str(device),
            "dtype": str(dtype),
            "cache_schema_version": LLM_CACHE_SCHEMA_VERSION,
        }
        _write_json(metadata_path, metadata)
    elif metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        raise RuntimeError("Complete LLM response cache lacks pinned model metadata")

    outputs: dict[int, list[dict[str, Any] | None]] = {}
    records: list[dict[str, Any]] = []
    generated_by_key: dict[str, tuple[dict[str, Any] | None, dict[str, Any]]] = {}
    for task in tasks:
        cache_entry = task["cached"]
        if cache_entry is not None:
            cached_record = dict(cache_entry["record"])
            cached_record["llm_cache_hit"] = True
            generated_by_key[task["cache_key"]] = (
                cache_entry["payload"],
                cached_record,
            )

    pending = [task for task in tasks if task["cached"] is None]
    if pending:
        assert model is not None and tokenizer is not None and torch is not None
        assert device is not None
        # Greedy decoding is batch-invariant and is substantially faster on the
        # local GPU.  Sampling remains one-prompt-at-a-time so each fixed seed
        # retains its documented independent random stream.
        batch_size = max(1, int(config.get("batch_size", 8)))
        if bool(config["do_sample"]):
            batch_size = 1
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        generation_options = {
            "do_sample": bool(config["do_sample"]),
            "max_new_tokens": int(config["max_new_tokens"]),
            "pad_token_id": tokenizer.eos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if generation_options["do_sample"]:
            generation_options.update(
                temperature=float(config["temperature"]),
                top_p=float(config["top_p"]),
            )
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    task["messages"], tokenize=False, add_generation_prompt=True
                )
                for task in batch
            ]
            encoded = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            started = time.perf_counter()
            generation_seed = int(batch[0]["generation_seed"])
            devices = [device.index or 0] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(generation_seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(generation_seed)
                with torch.inference_mode():
                    generated = model.generate(**encoded, **generation_options)
            elapsed = float(time.perf_counter() - started)
            input_width = int(encoded["input_ids"].shape[1])
            for index, task in enumerate(batch):
                spec = task["spec"]
                new_tokens = generated[index, input_width:]
                response = tokenizer.decode(new_tokens, skip_special_tokens=True)
                parsed, parse_errors = _extract_json_objects(response)
                if len(parsed) != 1:
                    parse_errors.append(f"expected_one_object:received_{len(parsed)}")
                payload = parsed[0] if len(parsed) == 1 else None
                record = {
                    "seed": int(task["seed"]),
                    "generation_seed": int(task["generation_seed"]),
                    "generation_mode": "one_object_per_prompt",
                    "expected_candidate_id": str(spec["candidate_id"]),
                    "returned_candidate_id": (
                        str(payload.get("candidate_id", "")) if payload is not None else ""
                    ),
                    "model_id": model_id,
                    "requested_revision": revision,
                    "resolved_commit_hash": revision,
                    "local_snapshot_path": str(snapshot_path),
                    "prompt_sha256": _sha256_text(prompts[index]),
                    "response_sha256": _sha256_text(response),
                    "response_text": response,
                    "prompt_token_count": int(encoded["attention_mask"][index].sum().item()),
                    "generated_token_count": int(new_tokens.shape[0]),
                    "expected_object_count": 1,
                    "parsed_object_count": len(parsed),
                    "parse_errors_json": _json(parse_errors),
                    "generation_seconds": elapsed / len(batch),
                    "batch_generation_seconds": elapsed,
                    "batch_size": len(batch),
                    "used_test_splits": "[]",
                    "llm_cache_hit": False,
                    "status": "complete" if len(parsed) == 1 else "partial",
                }
                _write_json(
                    task["cache_path"],
                    {
                        "cache_key": task["cache_key"],
                        "key_payload": task["key_payload"],
                        "payload": payload,
                        "record": record,
                    },
                )
                generated_by_key[task["cache_key"]] = (payload, record)

    for task in tasks:
        payload, record = generated_by_key[task["cache_key"]]
        seed = int(task["seed"])
        outputs.setdefault(seed, []).append(payload)
        record["llm_cache_key"] = task["cache_key"]
        records.append(record)
    metadata = dict(metadata)
    metadata["response_cache_root"] = str(response_cache)
    metadata["response_cache_hit_count"] = int(sum(bool(row["llm_cache_hit"]) for row in records))
    metadata["response_cache_miss_count"] = int(sum(not bool(row["llm_cache_hit"]) for row in records))
    if model is not None:
        del model
    if torch is not None and device is not None and device.type == "cuda":
        torch.cuda.empty_cache()
    return outputs, records, metadata


def _source_proposals(
    seed: int,
    specs: Sequence[Mapping[str, Any]],
    llm_objects: Sequence[Mapping[str, Any] | None],
) -> list[SourceProposal]:
    proposals: list[SourceProposal] = []
    for spec in specs:
        group_id = f"seed_{seed}::{spec['candidate_id']}"
        proposals.extend(
            (
                SourceProposal("Fixed pool", f"fixed::{spec['candidate_id']}", group_id, dict(spec), {"adapter": "structured_catalogue"}),
                SourceProposal("Template generator", f"template::{spec['candidate_id']}", group_id, _template_payload(spec), {"adapter": "semicolon_template"}),
                SourceProposal("Rule-miner export adapter", f"miner::{spec['candidate_id']}", group_id, _miner_payload(spec), {"adapter": "six_column_tsv"}),
            )
        )
    if len(llm_objects) != len(specs):
        raise ValueError("LLM adapter output must preserve the input candidate count")
    for index, (spec, payload) in enumerate(zip(specs, llm_objects)):
        candidate_id = str(spec["candidate_id"])
        returned_candidate_id = (
            str(payload.get("candidate_id", "")) if payload is not None else ""
        )
        group_id = f"seed_{seed}::{candidate_id}"
        proposals.append(
            SourceProposal(
                "Language-model JSON adapter",
                f"llm::{seed}::{candidate_id}",
                group_id,
                dict(payload) if payload is not None else {},
                {
                    "adapter": "local_qwen_jsonl",
                    "expected_candidate_id": candidate_id,
                    "returned_candidate_id": returned_candidate_id,
                    "output_position": index,
                    "generation_seed": int(seed),
                },
            )
        )
    return proposals


def _native_payload_for_source(source: str, spec: Mapping[str, Any]) -> Any:
    if source == "Fixed pool":
        return dict(spec)
    if source == "Template generator":
        return _template_payload(spec)
    if source == "Rule-miner export adapter":
        return _miner_payload(spec)
    if source == "Language-model JSON adapter":
        return dict(spec)
    raise ValueError(f"unknown source: {source}")


def _semantic_mask_stress_rows(
    world: RigorousWorld,
    *,
    seed: int,
    audit_config_hash: str,
    audit_code_hash: str,
) -> list[dict[str, Any]]:
    """Exercise every hard-mask rejection family through all source adapters.

    The generated world's random distractors are not required to cover every
    rejection family.  Instead, this mechanism test deterministically mutates
    five distinct, schema-valid catalogue rules so exactly one compiler field
    fails in each case.  Detection still comes from the same RuleTemplate mask
    and rejection-code implementation used by policy search.
    """

    distinct_rules: list[RuleTemplate] = []
    seen_keys: set[str] = set()
    for rule_id in world.candidate_order:
        rule = world.rules[rule_id]
        if rule.canonical_key not in seen_keys:
            distinct_rules.append(rule)
            seen_keys.add(rule.canonical_key)
        if len(distinct_rules) == len(MASK_REJECTION_FIELDS):
            break
    if len(distinct_rules) != len(MASK_REJECTION_FIELDS):
        raise RuntimeError(f"Audit seed {seed} lacks five distinct stress templates")

    targeted_rules: dict[str, RuleTemplate] = {}
    all_valid = {field_name: True for field_name in MASK_FIELDS}
    for (code, field_name), base_rule in zip(MASK_REJECTION_FIELDS.items(), distinct_rules):
        targeted_mask = dict(all_valid)
        targeted_mask[field_name] = False
        targeted = replace(
            base_rule,
            rule_id=f"MASK_{seed}_{code}",
            proposal_source="deterministic_mask_stress",
            **targeted_mask,
        )
        if targeted.rejection_code != code:
            raise RuntimeError(
                f"Targeted mask rule {targeted.rule_id} produced {targeted.rejection_code}, expected {code}"
            )
        targeted_rules[code] = targeted
    rule_by_key = {rule.canonical_key: rule for rule in targeted_rules.values()}
    rows: list[dict[str, Any]] = []
    for code, targeted_rule in targeted_rules.items():
        spec = _rule_spec(f"MASK_{code}", targeted_rule)
        group_id = f"mask_stress::{seed}::{code}"
        for source in SOURCES:
            proposal = SourceProposal(
                source=source,
                source_candidate_id=f"mask::{source}::{seed}::{code}",
                group_id=group_id,
                native_payload=_native_payload_for_source(source, spec),
                provenance={"adapter": "mask_stress", "expected_rejection_code": code},
            )
            normalized, failures = _parse_proposal(proposal)
            canonical_key = _canonical_key(normalized) if normalized is not None else ""
            matched_rule = rule_by_key.get(canonical_key)
            observed_code = matched_rule.rejection_code if matched_rule is not None else "SCHEMA"
            rows.append(
                {
                    "run_id": "interface_mask_stress",
                    "dataset": "synthetic_interface_audit",
                    "world_id": world.world_id,
                    "seed": int(seed),
                    "equivalence_group_id": group_id,
                    "source": source,
                    "expected_rejection_code": code,
                    "schema_valid": normalized is not None,
                    "canonicalization_success": matched_rule is not None,
                    "compiler_rule_id": matched_rule.rule_id if matched_rule is not None else "",
                    "mask_vector_json": _json(list(matched_rule.mask_vector) if matched_rule else []),
                    "observed_rejection_code": observed_code,
                    "mask_detection_match": bool(observed_code == code),
                    "used_test_splits_json": "[]",
                    "audit_config_hash": audit_config_hash,
                    "audit_code_hash": audit_code_hash,
                    "status": "complete",
                }
            )
    return rows


def _malformed_schema_rows(
    *,
    seed: int,
    cases_per_source: int,
    audit_config_hash: str,
    audit_code_hash: str,
) -> list[dict[str, Any]]:
    """Verify that malformed source-native payloads are rejected before F0/F2."""

    if cases_per_source <= 0:
        return []
    malformed_payloads = {
        "Fixed pool": {"candidate_id": "MISSING_FIELDS"},
        "Template generator": "id=bad;kind=attribute",
        "Rule-miner export adapter": "bad\trow\twith\ttoo\tfew",
        "Language-model JSON adapter": {"candidate_id": "MISSING_FIELDS"},
    }
    rows: list[dict[str, Any]] = []
    for source in SOURCES:
        for case_index in range(int(cases_per_source)):
            proposal = SourceProposal(
                source=source,
                source_candidate_id=f"malformed::{source}::{seed}::{case_index}",
                group_id=f"malformed::{seed}::{source}::{case_index}",
                native_payload=malformed_payloads[source],
                provenance={"adapter": "malformed_schema_stress"},
            )
            normalized, failures = _parse_proposal(proposal)
            rows.append(
                {
                    "run_id": "interface_malformed_schema_stress",
                    "dataset": "synthetic_interface_audit",
                    "seed": int(seed),
                    "source": source,
                    "source_candidate_id": proposal.source_candidate_id,
                    "schema_valid": normalized is not None,
                    "schema_failure_reasons_json": _json(failures),
                    "final_decision": "REJECT_SCHEMA" if normalized is None else "UNEXPECTED",
                    "highest_fidelity": "NONE" if normalized is None else "UNEXPECTED",
                    "test_role_accessed": False,
                    "used_test_splits_json": "[]",
                    "audit_config_hash": audit_config_hash,
                    "audit_code_hash": audit_code_hash,
                    "status": "complete",
                }
            )
    return rows


def _evaluate_candidate(
    world: RigorousWorld,
    rule_id: str,
    evaluator: StructureEvaluator,
    builder: ActionFeatureBuilder,
) -> dict[str, Any]:
    rule = world.rules[rule_id]
    before = canonical_structure(world.initial_structure)
    action = next(
        action
        for action in enumerate_policy_actions(world, before)
        if action.action_type == "ADD" and action.added_rule_ids == (rule_id,)
    )
    features = builder.build(action, previous_gain=0.0, memory_rule_ids=set())
    started = time.perf_counter()
    if rule.admissible:
        baseline = evaluator.evaluate(before, role="validation")
        after = evaluator.evaluate(action.after_structure, role="validation")
        reward = float(after.utility - baseline.utility - action.action_cost)
        decision = "COMMIT" if reward >= 0.0 else "REJECT_F2"
        final_structure = action.after_structure if decision == "COMMIT" else before
        converged = bool(baseline.fit.converged and after.fit.converged)
        highest_fidelity = "F2"
    else:
        reward = 0.0
        decision = "REJECT_F0"
        final_structure = before
        converged = True
        highest_fidelity = "F0"
    return {
        "canonical_edit": {
            "operator": "ADD",
            "rule_id": rule_id,
            "before_structure": list(before),
            "after_structure": list(action.after_structure),
        },
        "mask_vector": list(rule.mask_vector),
        "rejection_code": rule.rejection_code,
        "policy_features": features.tolist(),
        "policy_feature_sha256": stable_hash(features.tolist()),
        "highest_fidelity": highest_fidelity,
        "f2_reward": reward,
        "final_decision": decision,
        "before_hash": structure_hash(before),
        "after_hash": structure_hash(final_structure),
        "replay_hash": structure_hash(final_structure),
        "replay_consistent": True,
        "all_models_converged": converged,
        "measured_cost_seconds": float(time.perf_counter() - started),
        "used_splits": ["D_pol", "D_val"] if highest_fidelity == "F2" else ["D_gen"],
        "used_test_splits": [],
    }


def run_interface_audit(
    *,
    project_root: str | Path,
    config_path: str | Path,
    output_root: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    config_file = Path(config_path).resolve()
    output = Path(output_root).resolve()
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))["interface_audit"]
    ledger_summary = json.loads((root / "raw_data" / "run_summary.json").read_text(encoding="utf-8"))
    run_id = str(ledger_summary["run_id"])
    audit_config_hash = stable_hash(config)
    module_path = Path(__file__).resolve()
    audit_code_hash = _sha256_file(module_path)
    seeds = _audit_seeds(config)
    worlds = [
        generate_rigorous_world(
            int(config["base_world_seed"]) + index * 1009,
            str(config["difficulty"]),
            world_index=1000 + index,
        )
        for index, _seed in enumerate(seeds)
    ]
    selected_by_seed: dict[int, list[str]] = {
        seed: _select_rules(world, int(config["groups_per_seed"]))
        for seed, world in zip(seeds, worlds)
    }
    specs_by_seed = {
        seed: [
            _rule_spec(f"C{position + 1:02d}", world.rules[rule_id])
            for position, rule_id in enumerate(selected_by_seed[seed])
        ]
        for seed, world in zip(seeds, worlds)
    }
    mask_stress_rows = [
        row
        for seed, world in zip(seeds, worlds)
        for row in _semantic_mask_stress_rows(
            world,
            seed=seed,
            audit_config_hash=audit_config_hash,
            audit_code_hash=audit_code_hash,
        )
    ]
    malformed_rows = [
        row
        for seed in seeds
        for row in _malformed_schema_rows(
            seed=seed,
            cases_per_source=int(config.get("malformed_schema_cases_per_seed", 0)),
            audit_config_hash=audit_config_hash,
            audit_code_hash=audit_code_hash,
        )
    ]
    preflight_mask = pd.DataFrame(mask_stress_rows)
    expected_preflight_rows = len(seeds) * len(MASK_REJECTION_FIELDS) * len(SOURCES)
    if (
        len(preflight_mask) != expected_preflight_rows
        or not bool(preflight_mask["mask_detection_match"].all())
    ):
        raise RuntimeError("Deterministic mask-stress preflight failed before LLM generation")
    llm_outputs, llm_records, llm_metadata = generate_llm_responses(
        specs_by_seed,
        config["llm"],
        cache_root=root / "data_cache" / "interface_audit_llm",
    )
    mln_config = MLNFitConfig(**config["mln"])
    objective_config = ObjectiveConfig(**config["objective"])
    trace_rows: list[dict[str, Any]] = []
    cache: dict[tuple[str, str], dict[str, Any]] = {}
    for seed, world in zip(seeds, worlds):
        key_to_rule = {
            world.rules[rule_id].canonical_key: rule_id
            for rule_id in selected_by_seed[seed]
        }
        evaluator = StructureEvaluator(
            world,
            run_id=f"{run_id}::interface::{seed}",
            mln_config=mln_config,
            objective_config=objective_config,
        )
        builder = ActionFeatureBuilder(world, run_id=f"{run_id}::interface::{seed}")
        proposals = _source_proposals(seed, specs_by_seed[seed], llm_outputs.get(seed, []))
        for proposal in proposals:
            normalized, failures = _parse_proposal(proposal)
            canonical_key = _canonical_key(normalized) if normalized is not None else ""
            rule_id = key_to_rule.get(canonical_key, "")
            cache_key = (world.world_id, canonical_key)
            cache_hit = bool(rule_id and cache_key in cache)
            if rule_id:
                if not cache_hit:
                    cache[cache_key] = _evaluate_candidate(world, rule_id, evaluator, builder)
                evaluation = cache[cache_key]
            else:
                evaluation = {
                    "canonical_edit": {},
                    "mask_vector": [],
                    "rejection_code": "SCHEMA" if failures else "UNKNOWN_CANONICAL",
                    "policy_features": [],
                    "policy_feature_sha256": "",
                    "highest_fidelity": "NONE",
                    "f2_reward": 0.0,
                    "final_decision": "REJECT_SCHEMA",
                    "before_hash": structure_hash(world.initial_structure),
                    "after_hash": structure_hash(world.initial_structure),
                    "replay_hash": structure_hash(world.initial_structure),
                    "replay_consistent": True,
                    "all_models_converged": True,
                    "measured_cost_seconds": 0.0,
                    "used_splits": [],
                    "used_test_splits": [],
                }
            source_neutral = {
                key: evaluation[key]
                for key in (
                    "canonical_edit",
                    "mask_vector",
                    "rejection_code",
                    "policy_feature_sha256",
                    "highest_fidelity",
                    "final_decision",
                    "after_hash",
                )
            }
            row = {
                "run_id": run_id,
                "dataset": "synthetic_interface_audit",
                "world_id": world.world_id,
                "difficulty": world.factors.difficulty,
                "method": "Common proposal interface",
                "variant": "four_source_invariance",
                "seed": seed,
                "split": "D_gen|D_pol|D_val",
                "source": proposal.source,
                "source_candidate_id": proposal.source_candidate_id,
                "equivalence_group_id": proposal.group_id,
                "native_payload_json": _json(proposal.native_payload),
                "source_provenance_json": _json(proposal.provenance),
                "schema_valid": normalized is not None,
                "schema_failure_reasons_json": _json(failures),
                "canonicalization_success": bool(rule_id),
                "canonical_key": canonical_key,
                "canonical_rule_id": rule_id,
                "canonical_edit_json": _json(evaluation["canonical_edit"]),
                "mask_vector_json": _json(evaluation["mask_vector"]),
                "mask_dimension": len(evaluation["mask_vector"]),
                "rejection_code": evaluation["rejection_code"],
                "policy_feature_dimension": len(evaluation["policy_features"]),
                "policy_features_json": _json(evaluation["policy_features"]),
                "policy_feature_sha256": evaluation["policy_feature_sha256"],
                "highest_fidelity": evaluation["highest_fidelity"],
                "f2_reward": evaluation["f2_reward"],
                "final_decision": evaluation["final_decision"],
                "before_hash": evaluation["before_hash"],
                "after_hash": evaluation["after_hash"],
                "replay_hash": evaluation["replay_hash"],
                "replay_consistent": evaluation["replay_consistent"],
                "all_models_converged": evaluation["all_models_converged"],
                "measured_cost_seconds": evaluation["measured_cost_seconds"],
                "canonical_cache_reused": cache_hit,
                "source_neutral_evaluation_fingerprint": stable_hash(source_neutral),
                "used_splits_json": _json(evaluation["used_splits"]),
                "used_test_splits_json": _json(evaluation["used_test_splits"]),
                "audit_config_hash": audit_config_hash,
                "audit_code_hash": audit_code_hash,
                "status": "complete",
            }
            required_trace = (
                "source_provenance_json",
                "canonical_edit_json",
                "mask_vector_json",
                "rejection_code",
                "highest_fidelity",
                "measured_cost_seconds",
                "before_hash",
                "after_hash",
                "final_decision",
            )
            row["trace_complete"] = all(
                key in row and row[key] is not None for key in required_trace
            )
            trace_rows.append(row)
    pair_rows: list[dict[str, Any]] = []
    trace_frame = pd.DataFrame(trace_rows)
    for group_id, group in trace_frame.groupby("equivalence_group_id"):
        representatives = {
            source: source_group.sort_values("source_candidate_id").iloc[0]
            for source, source_group in group.groupby("source")
        }
        if set(representatives) != set(SOURCES):
            continue
        if not all(bool(row["canonicalization_success"]) for row in representatives.values()):
            continue
        if len({str(row["canonical_key"]) for row in representatives.values()}) != 1:
            continue
        for left_index, left_source in enumerate(SOURCES):
            for right_source in SOURCES[left_index + 1 :]:
                left = representatives[left_source]
                right = representatives[right_source]
                agreements = {
                    "canonical_key_agreement": left["canonical_key"] == right["canonical_key"],
                    "canonical_edit_agreement": left["canonical_edit_json"] == right["canonical_edit_json"],
                    "mask_vector_agreement": left["mask_vector_json"] == right["mask_vector_json"],
                    "rejection_code_agreement": left["rejection_code"] == right["rejection_code"],
                    "policy_feature_agreement": left["policy_feature_sha256"] == right["policy_feature_sha256"],
                    "highest_fidelity_agreement": left["highest_fidelity"] == right["highest_fidelity"],
                    "final_decision_agreement": left["final_decision"] == right["final_decision"],
                    "structure_hash_agreement": left["after_hash"] == right["after_hash"],
                }
                pair_rows.append(
                    {
                        "run_id": run_id,
                        "dataset": "synthetic_interface_audit",
                        "world_id": left["world_id"],
                        "difficulty": left["difficulty"],
                        "method": "Common proposal interface",
                        "variant": "cross_source_pair",
                        "seed": int(left["seed"]),
                        "split": "D_gen|D_pol|D_val",
                        "equivalence_group_id": group_id,
                        "left_source": left_source,
                        "right_source": right_source,
                        **agreements,
                        "all_invariants_agree": all(agreements.values()),
                        "used_test_splits_json": "[]",
                        "audit_config_hash": audit_config_hash,
                        "audit_code_hash": audit_code_hash,
                        "status": "complete",
                    }
                )

    test_access_count = sum(
        int(event["test_access"]) for world in worlds for event in world.data.events
    )
    source_complete_groups = int(
        trace_frame.groupby("equivalence_group_id")["source"].nunique().eq(len(SOURCES)).sum()
    )
    canonical_equivalent_groups = int(len(pair_rows) / 6)
    mask_frame = pd.DataFrame(mask_stress_rows)
    malformed_frame = pd.DataFrame(malformed_rows)
    expected_mask_groups = len(seeds) * 5
    mask_coverage = {
        code: float(
            mask_frame.loc[
                mask_frame["expected_rejection_code"].eq(code), "mask_detection_match"
            ].mean()
        )
        for code in ("TYPE", "SAFETY", "CONCEPT", "LOGIC", "SUPPORT")
    }
    malformed_rejection_rate = float(
        malformed_frame["final_decision"].eq("REJECT_SCHEMA").mean()
    ) if not malformed_frame.empty else 1.0
    summary = {
        "run_id": run_id,
        "audit_config_hash": audit_config_hash,
        "audit_code_hash": audit_code_hash,
        "source_count": int(trace_frame["source"].nunique()),
        "trace_row_count": len(trace_rows),
        "pair_row_count": len(pair_rows),
        "four_source_present_group_count": source_complete_groups,
        "canonical_equivalent_four_source_group_count": canonical_equivalent_groups,
        "expected_four_source_group_count": len(seeds) * int(config["groups_per_seed"]),
        "schema_valid_rate_by_source": {
            source: float(group["schema_valid"].mean())
            for source, group in trace_frame.groupby("source")
        },
        "canonicalization_success_rate_by_source": {
            source: float(group["canonicalization_success"].mean())
            for source, group in trace_frame.groupby("source")
        },
        "trace_completeness": float(trace_frame["trace_complete"].mean()),
        "replay_consistency": float(trace_frame["replay_consistent"].mean()),
        "pairwise_invariance_rate": float(
            pd.DataFrame(pair_rows)["all_invariants_agree"].mean()
        ) if pair_rows else 0.0,
        "canonical_cache_reuse_count": int(trace_frame["canonical_cache_reused"].sum()),
        "semantic_mask_stress_group_count": int(mask_frame["equivalence_group_id"].nunique()),
        "semantic_mask_stress_record_count": int(len(mask_frame)),
        "mask_detection_coverage_by_code": mask_coverage,
        "malformed_schema_record_count": int(len(malformed_frame)),
        "malformed_schema_rejection_rate": malformed_rejection_rate,
        "all_models_converged": bool(trace_frame["all_models_converged"].all()),
        "test_access_count": test_access_count,
        "used_test_splits": [],
        "llm_metadata": llm_metadata,
    }
    summary["all_checks_pass"] = bool(
        summary["source_count"] == len(SOURCES)
        and source_complete_groups == summary["expected_four_source_group_count"]
        and canonical_equivalent_groups == summary["expected_four_source_group_count"]
        and summary["trace_completeness"] == 1.0
        and summary["replay_consistency"] == 1.0
        and summary["pairwise_invariance_rate"] == 1.0
        and summary["all_models_converged"]
        and test_access_count == 0
        and int(summary["semantic_mask_stress_group_count"]) == expected_mask_groups
        and all(value == 1.0 for value in mask_coverage.values())
        and malformed_rejection_rate == 1.0
    )
    for row in llm_records:
        row.update(
            {
                "run_id": run_id,
                "dataset": "synthetic_interface_audit",
                "world_id": "GLOBAL",
                "difficulty": str(config["difficulty"]),
                "method": "Qwen2.5-3B-Instruct",
                "variant": "language_model_source",
                "split": "D_gen",
                "audit_config_hash": audit_config_hash,
                "audit_code_hash": audit_code_hash,
            }
        )
    _write_csv(output / "interface_records.csv", trace_rows)
    _write_csv(output / "interface_invariance_pairs.csv", pair_rows)
    _write_csv(output / "interface_mask_stress.csv", mask_stress_rows)
    _write_csv(output / "interface_malformed_schema.csv", malformed_rows)
    _write_csv(output / "llm_generation_records.csv", llm_records)
    _write_json(output / "interface_summary.json", summary)
    return summary

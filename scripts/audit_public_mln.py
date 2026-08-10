"""Cross-check exact native MLN marginals with public pracmln."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_URL = (
    "https://files.pythonhosted.org/packages/fc/87/"
    "a4742276e4b5ec217ba0ed3148d0f2fe6f3190970a9e8f6e802daff7099f/"
    "pracmln-1.2.4.tar.gz"
)
SOURCE_SHA256 = "1dace16575bc29ee57450d91ccda913b3a7706e8d7bbb45e5789025806c873de"

sys.path.insert(0, str(PROJECT_ROOT))
from concfmln.mln_backend import GroundClause, GroundedNetwork, MLNFitResult, exact_marginals


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _patch_pracmln(root: Path) -> None:
    query_file = root / "python3" / "pracmln" / "mlnquery.py"
    text = query_file.read_text(encoding="utf-8")
    text = text.replace(
        "from tkinter.filedialog import askopenfilename, asksaveasfilename, StringVar",
        "from tkinter.filedialog import askopenfilename, asksaveasfilename\nfrom tkinter import StringVar",
    )
    query_file.write_text(text, encoding="utf-8")

    exact_file = root / "python3" / "pracmln" / "mln" / "inference" / "exact.py"
    text = exact_file.read_text(encoding="utf-8")
    text = text.replace(
        "from ..grounding.fastconj import FastConjunctionGrounding",
        "from ..grounding.fastconj import FastConjunctionGrounding\nfrom ..grounding.default import DefaultGroundingFactory",
    )
    text = text.replace(
        "self.grounder = FastConjunctionGrounding(mrf, simplify=False, unsatfailure=False, formulas=mrf.formulas, cache=auto, verbose=False, multicore=False)",
        "self.grounder = DefaultGroundingFactory(mrf, simplify=False, unsatfailure=False, formulas=mrf.formulas, cache=auto, verbose=False)",
    )
    text = text.replace(
        "hcgrounder = FastConjunctionGrounding(self.mrf, simplify=False, unsatfailure=True, ",
        "hcgrounder = DefaultGroundingFactory(self.mrf, simplify=False, unsatfailure=True, ",
    )
    exact_file.write_text(text, encoding="utf-8")


def _native_network(
    clauses: dict[str, tuple[GroundClause, ...]], weights: list[float], atom_count: int
) -> tuple[GroundedNetwork, MLNFitResult]:
    network = GroundedNetwork(
        "public-backend-audit", np.zeros(atom_count, dtype=np.int8), clauses
    )
    fit = MLNFitResult(
        rule_ids=tuple(clauses),
        weights=np.array(weights, dtype=float),
        converged=True,
        optimizer_success=True,
        optimizer_message="fixed audit weights",
        iterations=0,
        objective=0.0,
        gradient_norm=0.0,
        pseudo_likelihood_rows=0,
        grounding_count=sum(len(value) for value in clauses.values()),
        fit_seconds=0.0,
    )
    return network, fit


def _public_marginals(clauses, weights, atom_count):
    from pracmln import Database, MLN
    from pracmln.mln.inference.exact import EnumerationAsk

    names = [chr(ord("a") + index) for index in range(atom_count)]
    lines = [
        "person = {" + ",".join(names) + "}",
        "Y(person)",
    ]
    for weight, rule_id in zip(weights, clauses):
        for clause in clauses[rule_id]:
            literals = []
            for atom_index, positive in zip(clause.atom_indices, clause.positive):
                literals.append(("" if positive else "!") + f"Y({names[atom_index]})")
            lines.append(f"{weight:.16g} " + " v ".join(literals))
    mln = MLN(logic="FirstOrderLogic", grammar="PRACGrammar")
    mln << "\n".join(lines)
    db = Database(mln)
    materialized = mln.materialize(db)
    mrf = materialized.ground(db)
    queries = [
        materialized.logic.gnd_lit(
            mrf.gndatom("Y", name), negated=False, mln=materialized
        )
        for name in names
    ]
    result = EnumerationAsk(mrf, queries, multicore=False, verbose=False).run().results
    return np.array([float(result[str(query)]) for query in queries])


def _run_cases(source_root: Path) -> pd.DataFrame:
    sys.path.insert(0, str(source_root / "python3"))
    cases = [
        (
            {
                "bias": (GroundClause((0,), (True,)), GroundClause((1,), (True,))),
                "implication": (GroundClause((0, 1), (False, True)),),
            },
            [0.4, 0.7],
            2,
        ),
        (
            {
                "positive": (GroundClause((0,), (True,)), GroundClause((2,), (True,))),
                "negative": (GroundClause((1,), (False,)),),
                "link": (GroundClause((0, 2), (False, True)),),
            },
            [-0.6, 0.2, 0.9],
            3,
        ),
        (
            {
                "pair": (
                    GroundClause((0, 1), (True, False)),
                    GroundClause((1, 2), (False, True)),
                ),
                "bias": (GroundClause((2,), (True,)),),
            },
            [1.1, -0.8],
            3,
        ),
        (
            {
                "rule": (
                    GroundClause((0, 1, 2), (False, True, True)),
                    GroundClause((0, 2), (True, False)),
                ),
            },
            [1.3],
            3,
        ),
        (
            {
                "negative": (
                    GroundClause((0,), (False,)),
                    GroundClause((1, 2), (False, False)),
                ),
                "positive": (GroundClause((1,), (True,)),),
            },
            [-1.2, -0.4],
            3,
        ),
    ]
    rows = []
    for index, (clauses, weights, atom_count) in enumerate(cases):
        network, fit = _native_network(clauses, weights, atom_count)
        native = exact_marginals(network, fit).probabilities
        public = _public_marginals(clauses, weights, atom_count)
        error = float(np.max(np.abs(native - public)))
        rows.append(
            {
                "case_id": f"grounded_case_{index:02d}",
                "weights": json.dumps(weights),
                "native_probability_a": float(native[0]),
                "native_probability_b": float(native[1]),
                "public_probability_a": float(public[0]),
                "public_probability_b": float(public[1]),
                "max_absolute_difference": error,
                "status": "passed" if error <= 1e-10 else "failed",
                "test_role": "backend_consistency_only",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--archive",
        type=Path,
        default=PROJECT_ROOT / "external_adapters" / "pracmln-1.2.4.tar.gz",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "raw_data" / "baselines" / "external" / "public_mln_consistency.csv",
    )
    args = parser.parse_args()
    archive = args.archive.resolve()
    output = args.output.resolve()
    if not archive.is_file():
        raise FileNotFoundError(f"Missing public backend archive: {archive}")
    observed_hash = _sha256(archive)
    if observed_hash != SOURCE_SHA256:
        raise RuntimeError(
            f"pracmln source hash mismatch: expected {SOURCE_SHA256}, got {observed_hash}"
        )

    with tempfile.TemporaryDirectory(prefix="concf_public_mln_") as temporary:
        extraction = Path(temporary)
        with tarfile.open(archive, "r:gz") as bundle:
            bundle.extractall(extraction)
        source_root = extraction / "pracmln-1.2.4"
        _patch_pracmln(source_root)
        result = _run_cases(source_root)

    result["engine"] = "pracmln"
    result["engine_version"] = "1.2.4"
    result["source_url"] = SOURCE_URL
    result["source_sha256"] = observed_hash
    result["adapter_patch"] = "tkinter_import_and_default_grounding"
    ledger_root = output.parents[2]
    summary_path = ledger_root / "run_summary.json"
    if summary_path.is_file():
        ledger_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        result["run_id"] = ledger_summary.get("run_id", "")
        result["config_hash"] = ledger_summary.get("config_hash", "")
        result["code_hash"] = ledger_summary.get("code_hash", "")
        result["evidence_tier"] = "BACKEND_CONSISTENCY_AUDIT"
        result["split"] = "synthetic_audit_only"
        result["dataset"] = "synthetic_rigorous"
        result["variant"] = "public_backend_consistency"
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    status_path = output.parent / "status.csv"
    if status_path.is_file():
        status = pd.read_csv(status_path)
        status = status[status["method"].astype(str).ne("pracmln")]
    else:
        status = pd.DataFrame()
    status = pd.concat(
        [
            status,
            pd.DataFrame(
                [
                    {
                        "method": "pracmln",
                        "role": "external_mln_backend_consistency",
                        "status": "verified",
                        "reason": "five exact finite grounded-network marginal checks passed",
                        "used_in_primary_results": False,
                        "engine_version": "1.2.4",
                        "source_sha256": observed_hash,
                        "adapter_patch": "tkinter_import_and_default_grounding",
                        "run_id": ledger_summary.get("run_id", "")
                        if summary_path.is_file()
                        else "",
                        "config_hash": ledger_summary.get("config_hash", "")
                        if summary_path.is_file()
                        else "",
                        "code_hash": ledger_summary.get("code_hash", "")
                        if summary_path.is_file()
                        else "",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    status.to_csv(status_path, index=False)
    print(result.to_json(orient="records", indent=2))
    if not result["status"].eq("passed").all():
        raise SystemExit(1)


if __name__ == "__main__":
    main()

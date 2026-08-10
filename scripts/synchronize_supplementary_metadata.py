"""Regenerate the compact supplementary snapshot metadata from current ledgers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


PAPER_FIGURES = (
    "concf_mln_framework.pdf",
    "fig_admission_backend_matrix.pdf",
    "fig_cross_family_transfer.pdf",
    "fig_efficiency_boundary.pdf",
    "fig_interface_audit.pdf",
    "fig_structure_boundary.pdf",
    "fig_temporal_primary.pdf",
)

SOURCE_ROOTS = (
    "raw_data/audits/interface",
    "raw_data/evidence_upgrade",
    "raw_data/reviewer_extension",
    "raw_data/admission_robustness",
    "raw_data/admission_algorithm_matrix",
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _row_count(path: Path) -> int:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return sum(1 for _ in csv.reader(handle)) - 1


def _write_manifest(snapshot: Path) -> int:
    rows: list[tuple[str, int, str, str]] = []
    manifest = snapshot / "metadata" / "manifest.csv"
    for path in sorted(snapshot.rglob("*")):
        if not path.is_file() or path == manifest:
            continue
        rows.append((path.relative_to(snapshot).as_posix(), path.stat().st_size, _sha256(path), "current"))
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("relative_path", "bytes", "sha256", "status"))
        writer.writerows(rows)
    return len(rows)


def synchronize(*, raw_ledger: Path, supplement: Path, main_figures: Path, tables_dir: Path) -> None:
    snapshot = supplement / "artifact" / "current"
    matrix = _load_json(raw_ledger / "admission_algorithm_matrix" / "run_summary.json")
    robustness = _load_json(raw_ledger / "admission_robustness" / "run_summary.json")
    if not matrix.get("all_checks_pass") or not robustness.get("all_checks_pass"):
        raise ValueError("Refusing to synchronize metadata from an incomplete mechanism ledger")

    missing_figures = [name for name in PAPER_FIGURES if not (main_figures / name).is_file()]
    if missing_figures:
        raise FileNotFoundError("Missing manuscript figures: {}".format(", ".join(missing_figures)))

    source_data_count = sum(1 for path in (snapshot / "figures" / "source_data").glob("*") if path.is_file())
    latest_table_count = sum(1 for path in tables_dir.glob("*.tex") if path.is_file())
    result_rows = _row_count(raw_ledger / "admission_algorithm_matrix" / "results.csv")

    report_path = supplement / "build_report.json"
    report = _load_json(report_path)
    report.update(
        {
            "admission_algorithm_matrix_all_checks_pass": matrix["all_checks_pass"],
            "admission_algorithm_matrix_result_rows": result_rows,
            "all_checks_pass": bool(report.get("all_checks_pass", True) and matrix["all_checks_pass"]),
            "figure_count": len(PAPER_FIGURES),
            "figure_source_data_files": source_data_count,
            "latest_table_count": latest_table_count,
            "source_roots": list(SOURCE_ROOTS),
            "status": "synchronized",
        }
    )
    _write_json(report_path, report)

    generation = _load_json(snapshot / "metadata" / "figure_generation_summary.json")
    generation.update(
        {
            "admission_algorithm_matrix_all_checks_pass": matrix["all_checks_pass"],
            "admission_algorithm_matrix_rows": result_rows,
            "admission_algorithm_matrix_run_id": matrix["run_id"],
            "all_numeric_finite": matrix["checks"]["all_numeric_finite"],
            "figures": list(PAPER_FIGURES),
            "source_data_files": source_data_count,
            "source_roots": list(SOURCE_ROOTS),
            "test_selection_leakage": matrix["used_test_for_selection"],
        }
    )
    _write_json(snapshot / "metadata" / "figure_generation_summary.json", generation)
    _write_json(snapshot / "figures" / "figure_generation_summary.json", generation)

    run_summary = _load_json(snapshot / "metadata" / "run_summary.json")
    run_summary["admission_robustness"] = {
        "all_checks_pass": robustness["all_checks_pass"],
        "compiler_cases": robustness["compiler_case_count"],
        "negative_controls": robustness["surface_negative_control_count"],
        "run_id": robustness["run_id"],
        "surface_variants": robustness["surface_variant_count"],
        "worlds": robustness["world_count"],
    }
    run_summary["admission_algorithm_matrix"] = {
        "algorithms": matrix["algorithm_count"],
        "all_checks_pass": matrix["all_checks_pass"],
        "evaluation_worlds": matrix["evaluation_world_count"],
        "result_rows": result_rows,
        "run_id": matrix["run_id"],
        "training_worlds": matrix["training_world_count"],
        "validation_worlds": matrix["validation_world_count"],
    }
    run_summary.update(
        {
            "all_checks_pass": bool(run_summary.get("all_checks_pass", True) and matrix["all_checks_pass"]),
            "figure_source_data_files": source_data_count,
            "figures": list(PAPER_FIGURES),
            "source_roots": list(SOURCE_ROOTS),
            "status": "synchronized",
            "test_selection_leakage": matrix["used_test_for_selection"],
        }
    )
    _write_json(snapshot / "metadata" / "run_summary.json", run_summary)
    _write_manifest(snapshot)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-ledger", type=Path, default=root / "raw_data")
    parser.add_argument("--supplement", type=Path, required=True)
    parser.add_argument("--main-figures", type=Path, required=True)
    parser.add_argument("--tables-dir", type=Path, required=True)
    args = parser.parse_args()
    synchronize(
        raw_ledger=args.raw_ledger.resolve(),
        supplement=args.supplement.resolve(),
        main_figures=args.main_figures.resolve(),
        tables_dir=args.tables_dir.resolve(),
    )


if __name__ == "__main__":
    main()

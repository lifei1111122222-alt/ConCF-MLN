"""Build the compact current supplementary artifact from authoritative ledgers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _copy(source: Path, destination: Path) -> Path:
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.resolve() == destination.resolve():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return destination


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    parser.add_argument("--auxiliary", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    args = parser.parse_args()

    workspace = args.workspace.resolve()
    raw = workspace / "raw_data"
    artifact = args.artifact.resolve()
    figures = args.figures.resolve()
    auxiliary = args.auxiliary.resolve()
    tables = args.tables.resolve()
    if artifact.exists():
        if artifact.name.lower() != "current" or artifact.parent.name.lower() != "artifact":
            raise ValueError(f"Refusing to replace unexpected artifact path: {artifact}")
        shutil.rmtree(artifact)
    artifact.mkdir(parents=True, exist_ok=True)
    paper_dir = figures.parent
    supplementary_dir = artifact.parent.parent

    interface = _read_json(raw / "audits" / "interface" / "interface_summary.json")
    icews = _read_json(raw / "evidence_upgrade" / "run_summary.json")
    icews_assessment = _read_json(raw / "evidence_upgrade" / "analysis" / "evidence_assessment.json")
    extension = _read_json(raw / "reviewer_extension" / "run_summary.json")
    extension_assessment = _read_json(raw / "reviewer_extension" / "analysis" / "evidence_assessment.json")
    admission = _read_json(raw / "admission_robustness" / "run_summary.json")
    admission_assessment = _read_json(
        raw / "admission_robustness" / "analysis" / "evidence_assessment.json"
    )
    figure_summary = _read_json(auxiliary / "figure_generation_summary.json")

    assert interface["all_checks_pass"] is True
    assert icews["all_checks_pass"] is True
    assert extension["all_checks_pass"] is True
    assert admission["all_checks_pass"] is True
    assert interface["test_access_count"] == 0
    assert icews["future_test_used_for_selection"] is False
    assert extension["future_test_used_for_selection"] is False

    selected: list[tuple[Path, Path]] = [
        (raw / "audits/interface/interface_summary.json", artifact / "ledger/interface/interface_summary.json"),
        (raw / "audits/interface/interface_invariance_pairs.csv", artifact / "ledger/interface/interface_invariance_pairs.csv"),
        (raw / "evidence_upgrade/run_summary.json", artifact / "ledger/evidence_upgrade/run_summary.json"),
        (raw / "evidence_upgrade/analysis/evidence_assessment.json", artifact / "ledger/evidence_upgrade/evidence_assessment.json"),
        (raw / "evidence_upgrade/analysis/efficiency_budget_audit.json", artifact / "ledger/evidence_upgrade/efficiency_budget_audit.json"),
        (raw / "evidence_upgrade/statistics/paired_tests.csv", artifact / "ledger/evidence_upgrade/paired_tests.csv"),
        (raw / "evidence_upgrade/final_results.csv", artifact / "ledger/evidence_upgrade/final_results.csv"),
        (raw / "evidence_upgrade/efficiency/budget_sweep_results.csv", artifact / "ledger/evidence_upgrade/efficiency.csv"),
        (raw / "evidence_upgrade/conditional_removal/results.csv", artifact / "ledger/evidence_upgrade/conditional_removal.csv"),
        (raw / "evidence_upgrade/ablations/synthetic_mask_summary.json", artifact / "ledger/evidence_upgrade/synthetic_mask_summary.json"),
        (raw / "reviewer_extension/run_summary.json", artifact / "ledger/reviewer_extension/run_summary.json"),
        (raw / "reviewer_extension/analysis/evidence_assessment.json", artifact / "ledger/reviewer_extension/evidence_assessment.json"),
        (raw / "reviewer_extension/analysis/efficiency_budget_audit.json", artifact / "ledger/reviewer_extension/efficiency_budget_audit.json"),
        (raw / "reviewer_extension/analysis/reproducibility_contract.json", artifact / "ledger/reviewer_extension/reproducibility_contract.json"),
        (raw / "reviewer_extension/cross_family/final_results.csv", artifact / "ledger/reviewer_extension/final_results.csv"),
        (raw / "reviewer_extension/statistics/paired_task_statistics.csv", artifact / "ledger/reviewer_extension/paired_task_statistics.csv"),
        (raw / "reviewer_extension/analysis/efficiency_summary.csv", artifact / "ledger/reviewer_extension/efficiency_summary.csv"),
        (raw / "reviewer_extension/efficiency/budget_results.csv", artifact / "ledger/reviewer_extension/budget_results.csv"),
        (raw / "reviewer_extension/compiler_stress/summary.json", artifact / "ledger/reviewer_extension/compiler_stress_summary.json"),
        (raw / "reviewer_extension/anyburl/executions.csv", artifact / "ledger/reviewer_extension/anyburl_executions.csv"),
        (raw / "reviewer_extension/anyburl/proposal_summary.csv", artifact / "ledger/reviewer_extension/anyburl_proposal_summary.csv"),
        (raw / "reviewer_extension/structure/metrics.csv", artifact / "ledger/reviewer_extension/structure_metrics.csv"),
        (raw / "reviewer_extension/conditional_removal/summary.csv", artifact / "ledger/reviewer_extension/conditional_removal.csv"),
        (raw / "admission_robustness/run_summary.json", artifact / "ledger/admission_robustness/run_summary.json"),
        (raw / "admission_robustness/config.json", artifact / "ledger/admission_robustness/config.json"),
        (raw / "admission_robustness/analysis/evidence_assessment.json", artifact / "ledger/admission_robustness/evidence_assessment.json"),
        (raw / "admission_robustness/compiler/difficulty_summary.csv", artifact / "ledger/admission_robustness/compiler_difficulty_summary.csv"),
        (raw / "admission_robustness/compiler/failure_taxonomy.csv", artifact / "ledger/admission_robustness/failure_taxonomy.csv"),
        (raw / "admission_robustness/compiler/failure_discrimination_matrix.csv", artifact / "ledger/admission_robustness/failure_discrimination_matrix.csv"),
        (raw / "admission_robustness/canonicalization/summary.csv", artifact / "ledger/admission_robustness/surface_summary.csv"),
        (raw / "admission_robustness/funnels/observed_source_funnel.csv", artifact / "ledger/admission_robustness/observed_source_funnel.csv"),
        (raw / "admission_robustness/funnels/controlled_stress_funnel.csv", artifact / "ledger/admission_robustness/controlled_stress_funnel.csv"),
        (raw / "admission_robustness/ablation/results.csv", artifact / "ledger/admission_robustness/ablation_results.csv"),
        (raw / "admission_robustness/ablation/summary_and_paired_effects.csv", artifact / "ledger/admission_robustness/ablation_paired_effects.csv"),
        (workspace / "config.yaml", artifact / "metadata/config.yaml"),
        (workspace / "experiment_manifest.yaml", artifact / "metadata/experiment_manifest.yaml"),
        (workspace / "configs/reviewer_extension.yaml", artifact / "metadata/reviewer_extension.yaml"),
        (workspace / "configs/admission_robustness.yaml", artifact / "metadata/admission_robustness.yaml"),
        (workspace / "concfmln/admission_robustness.py", artifact / "scripts/admission_robustness.py"),
        (workspace / "scripts/run_admission_robustness.py", artifact / "scripts/run_admission_robustness.py"),
        (workspace / "scripts/generate_latest_paper_material.py", artifact / "scripts/generate_latest_paper_material.py"),
        (workspace / "scripts/sync_supplementary_artifact.py", artifact / "scripts/sync_supplementary_artifact.py"),
        (auxiliary / "figure_generation_summary.json", artifact / "figures/figure_generation_summary.json"),
        (paper_dir / "main.tex", artifact / "manuscript/main.tex"),
        (paper_dir / "refs.bib", artifact / "manuscript/refs.bib"),
        (paper_dir / "main.pdf", artifact / "manuscript/main.pdf"),
        (supplementary_dir / "supplementary.tex", artifact / "manuscript/supplementary.tex"),
        (supplementary_dir / "supplementary.pdf", artifact / "manuscript/supplementary.pdf"),
        (supplementary_dir / "README.md", artifact / "manuscript/README.md"),
    ]

    copied = [_copy(source, destination) for source, destination in selected]
    for source in sorted((auxiliary / "source_data").glob("*.csv")):
        copied.append(_copy(source, artifact / "figures" / "source_data" / source.name))
    for pattern in ("*.svg", "*.png"):
        for source in sorted(auxiliary.glob(pattern)):
            copied.append(_copy(source, artifact / "figures" / source.name))
    for source in sorted(figures.glob("*.pdf")):
        copied.append(_copy(source, artifact / "figures" / "pdf" / source.name))
    for source in sorted(tables.glob("*.tex")):
        copied.append(_copy(source, artifact / "tables" / source.name))

    combined_summary = {
        "status": "synchronized",
        "source_roots": figure_summary["source_roots"],
        "interface": {
            "run_id": interface["run_id"],
            "sources": interface["source_count"],
            "canonical_equivalent_groups": interface["canonical_equivalent_four_source_group_count"],
            "trace_rows": interface["trace_row_count"],
            "pairwise_comparisons": interface["pair_row_count"],
            "invariance_rate": interface["pairwise_invariance_rate"],
            "trace_completeness": interface["trace_completeness"],
            "replay_consistency": interface["replay_consistency"],
        },
        "icews_confirmation": {
            "run_id": icews["run_id"],
            "datasets": icews["dataset_count"],
            "frozen_tasks": icews["frozen_temporal_test_task_count"],
            "nested_seeds": icews["algorithm_seed_count"],
            "primary_rows": icews["primary_final_row_count"],
            "all_checks_pass": icews["all_checks_pass"],
        },
        "cross_family_extension": {
            "run_id": extension["run_id"],
            "datasets": extension["datasets"],
            "frozen_tasks": extension["frozen_test_task_count"],
            "nested_seeds": extension["algorithm_seed_count"],
            "primary_rows": extension["primary_row_count"],
            "all_checks_pass": extension["all_checks_pass"],
        },
        "admission_robustness": {
            "run_id": admission["run_id"],
            "worlds": admission["world_count"],
            "compiler_cases": admission["compiler_case_count"],
            "surface_variants": admission["surface_variant_count"],
            "negative_controls": admission["surface_negative_control_count"],
            "ablation_rows": admission["ablation_result_count"],
            "all_checks_pass": admission["all_checks_pass"],
        },
        "figures": figure_summary["figures"],
        "figure_source_data_files": figure_summary["source_data_files"],
        "test_selection_leakage": False,
        "all_checks_pass": True,
    }
    summary_path = artifact / "metadata" / "run_summary.json"
    _write_json(summary_path, combined_summary)
    copied.append(summary_path)

    combined_assessment = {
        "paper_thesis": extension_assessment["paper_thesis"],
        "recommended_position": extension_assessment["recommended_position"],
        "icews_primary_comparisons": icews_assessment["primary_temporal_comparisons"],
        "cross_family_extension": extension_assessment["new_extension"],
        "admission_robustness": admission_assessment,
        "supported_claims": [
            *icews_assessment["supported_claims"],
            *extension_assessment["supported_claims"],
        ],
        "unsupported_or_bounded_claims": [
            *icews_assessment["unsupported_claims"],
            *extension_assessment["unsupported_claims"],
            *extension_assessment["bounded_or_negative_findings"],
        ],
        "used_test_for_selection": False,
    }
    assessment_path = artifact / "metadata" / "evidence_assessment.json"
    _write_json(assessment_path, combined_assessment)
    copied.append(assessment_path)

    repro_path = artifact / "metadata" / "reproducibility_contract.json"
    copied.append(_copy(raw / "reviewer_extension/analysis/reproducibility_contract.json", repro_path))
    figure_meta_path = artifact / "metadata" / "figure_generation_summary.json"
    copied.append(_copy(auxiliary / "figure_generation_summary.json", figure_meta_path))

    table_summary = {
        "status": "synchronized",
        "source_roots": figure_summary["source_roots"],
        "latest_table_count": len(list(tables.glob("*.tex"))),
        "figure_count": len(figure_summary["figures"]),
        "figure_source_data_files": figure_summary["source_data_files"],
        "all_checks_pass": True,
    }
    table_summary_path = tables.parent / "generation_summary.json"
    _write_json(table_summary_path, table_summary)

    build_report = {
        "status": "synchronized",
        "source_roots": figure_summary["source_roots"],
        "interface_trace_count": interface["trace_row_count"],
        "interface_pair_count": interface["pair_row_count"],
        "icews_primary_result_rows": icews["primary_final_row_count"],
        "cross_family_primary_result_rows": extension["primary_row_count"],
        "admission_robustness_result_rows": admission["ablation_result_count"],
        "figure_count": len(figure_summary["figures"]),
        "figure_source_data_files": figure_summary["source_data_files"],
        "latest_table_count": table_summary["latest_table_count"],
        "main_pdf": "manuscript/main.pdf",
        "supplementary_pdf": "manuscript/supplementary.pdf",
        "full_raw_ledger_embedded": False,
        "all_checks_pass": True,
    }
    build_report_path = artifact.parent.parent / "build_report.json"
    _write_json(build_report_path, build_report)

    protocol = "# Current experiment protocol\n\n"
    protocol += "The compact artifact indexes four independent, manifest-backed roots: the four-source interface audit, the ICEWS14/ICEWS18 confirmation ledger, the GDELT/WIKI reviewer extension, and the difficulty-scaled admission-robustness ledger. Seeds are nested within frozen relation tasks; task means are the inferential units for predictive comparisons.\n\n"
    protocol += "Data roles are disjoint: `D_gen` is used for proposal and support, `D_pol` for policy search and F2 fitting, `D_val` for commitment and robust validation, and frozen ID/OOD roles only for final reporting. The official AnyBURL adapter reads `D_gen` for selection.\n\n"
    protocol += "ConCF-MLN-Core is the default method. Conditional removal is an optional structural-explanation diagnostic that runs only after Core and does not enter Core reward, policy state, memory, proposal feedback, acceptance, or model selection. The evidence supports the bounded formal-admission thesis and does not support universal SOTA, wall-clock acceleration, equal proposal-source quality, or a CR optimization, compactness, or prediction advantage.\n"
    protocol_path = artifact / "metadata" / "protocol.md"
    protocol_path.write_text(protocol, encoding="utf-8")
    copied.append(protocol_path)

    readme = "# Current compact artifact\n\n"
    readme += "`metadata/manifest.csv` is the authoritative inventory for this compact snapshot. The complete raw prediction and access ledgers remain under the workspace `raw_data` directory and are not claimed to be embedded here.\n\n"
    readme += "The snapshot covers the interface audit, ICEWS confirmation, GDELT/WIKI extension, four-level compiler and surface robustness, admission ablation, proposal funnels, official AnyBURL proposal audit, manuscript sources and PDFs, auxiliary figure renders, figure source data, and latest generated tables. The directory is replaced on every synchronization, so every retained file belongs to the current manifest.\n"
    readme_path = artifact / "README.md"
    readme_path.write_text(readme, encoding="utf-8")
    copied.append(readme_path)

    unique_copied = sorted({path.resolve() for path in copied})
    manifest_path = artifact / "metadata" / "manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["relative_path", "bytes", "sha256", "status"])
        writer.writeheader()
        for path in unique_copied:
            writer.writerow(
                {
                    "relative_path": path.relative_to(artifact).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                    "status": "current",
                }
            )

    result = {
        "status": "synchronized",
        "artifact": str(artifact),
        "manifest_entries": len(unique_copied),
        "all_checks_pass": True,
        "full_raw_ledger_embedded": False,
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

import pandas as pd

from concfmln.result_analysis import (
    build_method_summary,
    build_prediction_reuse_audit,
)


def test_method_summary_averages_nested_seeds_within_world() -> None:
    rows = []
    for world_id, values in (("a", (0.2, 0.4)), ("b", (0.6, 0.8))):
        for seed, value in enumerate(values):
            rows.append(
                {
                    "world_id": world_id,
                    "difficulty": "Easy",
                    "method": "Method",
                    "seed": seed,
                    "ood_auprc": value,
                    "ood_log_loss": 1.0 - value,
                    "rule_f1": value,
                    "rule_count": 2.0,
                }
            )
    summary = build_method_summary(pd.DataFrame(rows))
    row = summary[
        summary["difficulty"].eq("Easy")
        & summary["metric"].eq("ood_auprc")
    ].iloc[0]

    assert row["independent_world_count"] == 2
    assert row["nested_seed_row_count"] == 4
    assert row["mean"] == 0.5


def test_duplicate_predictions_require_matching_structure_hashes() -> None:
    final = pd.DataFrame(
        [
            {"world_id": "w", "method": "a", "seed": 1, "structure_hash": "s"},
            {"world_id": "w", "method": "b", "seed": 1, "structure_hash": "s"},
            {"world_id": "w", "method": "c", "seed": 1, "structure_hash": "t"},
        ]
    )
    fingerprints = pd.DataFrame(
        [
            {"world_id": "w", "method": "a", "seed": 1, "prediction_hash": "p"},
            {"world_id": "w", "method": "b", "seed": 1, "prediction_hash": "p"},
            {"world_id": "w", "method": "c", "seed": 1, "prediction_hash": "q"},
        ]
    )
    audit = build_prediction_reuse_audit(final, fingerprints)

    assert audit["same_structure_when_duplicated"].all()

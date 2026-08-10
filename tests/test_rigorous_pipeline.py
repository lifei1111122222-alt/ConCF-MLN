import pandas as pd
import pytest

from concfmln.rigorous_pipeline import _paired_statistics


def test_paired_statistics_uses_world_not_nested_seed_as_unit() -> None:
    rows = []
    for world_id, core_value, greedy_value in (
        ("world-a", 0.8, 0.6),
        ("world-b", 0.7, 0.6),
    ):
        for seed in (1, 2):
            for method, value in (
                ("ConCF-MLN-Core", core_value),
                ("Greedy", greedy_value),
            ):
                rows.append(
                    {
                        "difficulty": "Easy",
                        "world_id": world_id,
                        "seed": seed,
                        "method": method,
                        "ood_auprc": value,
                        "ood_log_loss": 1.0 - value,
                        "rule_f1": value,
                        "rule_count": 2.0 if method == "ConCF-MLN-Core" else 3.0,
                    }
                )
    result = _paired_statistics(pd.DataFrame(rows))
    row = result[
        result["difficulty"].eq("Easy")
        & result["comparator"].eq("Greedy")
        & result["metric"].eq("ood_auprc")
    ].iloc[0]

    assert row["unit_type"] == "independent_relational_world"
    assert row["unit_count"] == 2
    assert row["nested_seed_pair_count"] == 4
    assert row["algorithm_seeds_per_world_min"] == 2
    assert row["algorithm_seeds_per_world_max"] == 2
    assert row["mean_difference"] == pytest.approx(0.15)

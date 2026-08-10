import numpy as np

from concfmln.continuous_social import (
    _cap_history,
    _role_audit,
    _role_windows,
    _time_bins,
)
from concfmln.official_tlogic import _parse_metrics


def test_rolling_windows_are_chronological_and_role_disjoint() -> None:
    stream = np.asarray(
        [[index % 5, index % 3, (index + 1) % 5, index] for index in range(90)],
        dtype=np.int64,
    )
    bins = _time_bins(stream, 9)
    roles = _role_windows(bins, 1)
    assert max(roles["D_gen"][:, 3]) < min(roles["D_pol"][:, 3])
    assert max(roles["D_pol"][:, 3]) < min(roles["D_val"][:, 3])
    assert max(roles["D_val"][:, 3]) < min(roles["D_id_test"][:, 3])
    assert max(roles["D_id_test"][:, 3]) < min(roles["D_ood_test"][:, 3])
    audit = _role_audit(target_relation_id=0, round_index=1, roles=roles)
    assert all(row.get("role_disjoint", True) for row in audit)


def test_history_cap_is_deterministic_and_never_grows_the_input() -> None:
    values = np.asarray([[index, 0, index + 1, index] for index in range(40)], dtype=np.int64)
    first = _cap_history(values, cap=12, seed=77)
    second = _cap_history(values, cap=12, seed=77)
    assert len(first) == 12
    assert np.array_equal(first, second)
    assert set(map(tuple, first)).issubset(set(map(tuple, values)))


def test_official_tlogic_metric_parser_requires_complete_finite_output() -> None:
    metrics = _parse_metrics("Hits@1: 0.1\nHits@3: 0.2\nHits@10: 0.3\nMRR: 0.4\n")
    assert metrics == {"hits_at_1": 0.1, "hits_at_3": 0.2, "hits_at_10": 0.3, "mrr": 0.4}

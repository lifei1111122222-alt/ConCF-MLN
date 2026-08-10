"""Run the paired Greedy/Actor--Critic/Neural-ranker admission matrix."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from concfmln.admission_algorithm_matrix import run_admission_algorithm_matrix


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "admission_algorithm_matrix.yaml",
    )
    parser.add_argument("--ledger", type=Path, default=PROJECT_ROOT / "raw_data")
    args = parser.parse_args()
    summary = run_admission_algorithm_matrix(
        project_root=PROJECT_ROOT,
        config_path=args.config,
        ledger_root=args.ledger,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

"""Run the reviewer-driven temporal and mechanism evidence extension."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from concfmln.evidence_shards import run_sharded_evidence_upgrade


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--ledger", type=Path, default=PROJECT_ROOT / "raw_data")
    parser.add_argument("--max-parallel", type=int, default=4)
    parser.add_argument("--keep-shards", action="store_true")
    args = parser.parse_args()
    summary = run_sharded_evidence_upgrade(
        project_root=PROJECT_ROOT,
        config_path=args.config,
        ledger_root=args.ledger,
        max_parallel=args.max_parallel,
        keep_shards=args.keep_shards,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

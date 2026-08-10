"""Run the bounded public real-task pilot and rebuild the single result ledger."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from concfmln.real_tasks import run_real_task_pilot
from rebuild_all_results import rebuild_ledger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--ledger", type=Path, default=PROJECT_ROOT / "raw_data")
    args = parser.parse_args()
    pilot = run_real_task_pilot(
        project_root=PROJECT_ROOT,
        config_path=args.config.resolve(),
        ledger_root=args.ledger.resolve(),
    )
    rebuilt = rebuild_ledger(args.ledger.resolve())
    print(json.dumps({"real_task_pilot": pilot, "ledger": rebuilt}, ensure_ascii=False, indent=2))
    if not pilot["all_checks_pass"] or not rebuilt["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

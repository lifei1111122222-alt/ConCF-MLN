"""Run the fresh source-invariance audit and update the raw-data manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from concfmln.interface_audit import run_interface_audit
from rebuild_all_results import rebuild_ledger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "interface_audit.yaml")
    parser.add_argument("--ledger", type=Path, default=PROJECT_ROOT / "raw_data")
    args = parser.parse_args()
    ledger = args.ledger.resolve()
    result = run_interface_audit(
        project_root=PROJECT_ROOT,
        config_path=args.config.resolve(),
        output_root=ledger / "audits" / "interface",
    )
    rebuilt = rebuild_ledger(ledger)
    print(json.dumps({"interface_audit": result, "ledger": rebuilt}, ensure_ascii=False, indent=2))
    if not result["all_checks_pass"] or not rebuilt["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

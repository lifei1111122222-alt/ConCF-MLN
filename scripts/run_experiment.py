"""Run the sole current ConCF-MLN experiment protocol."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from concfmln.rigorous_pipeline import run_rigorous_experiment
from rebuild_all_results import rebuild_ledger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--algorithm-seeds", help="Comma-separated seed subset")
    parser.add_argument("--world-count-per-difficulty", type=int)
    parser.add_argument("--train-worlds-per-difficulty", type=int)
    parser.add_argument("--validation-worlds-per-difficulty", type=int)
    parser.add_argument("--test-worlds-per-difficulty", type=int)
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    config = (args.config or project_root / "config.yaml").resolve()
    if args.output_root:
        output = args.output_root.resolve()
    elif args.mode == "full":
        output = project_root / "raw_data"
    else:
        output = project_root / "tmp" / "experiment_smoke"
    overrides = {}
    if args.algorithm_seeds:
        overrides["algorithm_seeds"] = [int(value) for value in args.algorithm_seeds.split(",")]
    for key in (
        "world_count_per_difficulty",
        "train_worlds_per_difficulty",
        "validation_worlds_per_difficulty",
        "test_worlds_per_difficulty",
    ):
        value = getattr(args, key)
        if value is not None:
            overrides[key] = value
    result = run_rigorous_experiment(
        project_root,
        config_path=config,
        output_root=output,
        mode=args.mode,
        overrides=overrides,
    )
    ledger_result = rebuild_ledger(output)
    print(
        json.dumps(
            {"experiment": result, "ledger": ledger_result},
            ensure_ascii=False,
            indent=2,
        )
    )
    if not ledger_result["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

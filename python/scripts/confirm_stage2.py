"""Write a formal-development or locked blind-final confirmation gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PINN_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PINN_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pinn_upqc_stage2.confirmation import write_confirmation_artifact  # noqa: E402
from pinn_upqc_stage2.confirmation import write_final_confirmation_artifact  # noqa: E402


STAGE2_ROOT = PINN_ROOT.parent.resolve()
FORMAL_INPUT = STAGE2_ROOT / "results/formal/formal_scenario_metrics.json"
FORMAL_OUTPUT = STAGE2_ROOT / "results/formal/gate_decision.json"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run registered scenario/config-cluster confirmation statistics"
    )
    parser.add_argument("--phase", choices=("formal", "final"), required=True)
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        if args.phase == "final":
            artifact = write_final_confirmation_artifact()
        else:
            artifact = write_confirmation_artifact(
                FORMAL_INPUT, FORMAL_OUTPUT, phase="formal",
                n_resamples=10_000, bootstrap_seed=20260812,
            )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"confirmation stopped: {exc}", file=sys.stderr)
        return 1
    print(artifact["decision"])
    return 0 if artifact["decision"] == "pass" else 3


if __name__ == "__main__":
    raise SystemExit(main())

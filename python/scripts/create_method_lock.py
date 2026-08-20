"""Create the registered Stage-2 method lock after Gate C passes."""

from __future__ import annotations

import json
import sys
from pathlib import Path


PINN_ROOT = Path(__file__).resolve().parents[1]
STAGE2_ROOT = PINN_ROOT.parent.resolve()
SRC_ROOT = PINN_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pinn_upqc_stage2.lock import MethodLockInputs, create_method_lock  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    if argv:
        raise SystemExit("create_method_lock accepts no path or selection overrides")
    formal_metrics = STAGE2_ROOT / "results" / "formal" / \
        "formal_scenario_metrics.json"
    try:
        selected = json.loads(formal_metrics.read_text(encoding="utf-8"))[
            "selected_nonphysical_baseline"
        ]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        print(f"method lock stopped: invalid canonical formal metrics: {exc}",
              file=sys.stderr)
        return 1
    inputs = MethodLockInputs(
        stage2_root=STAGE2_ROOT,
        development_root=STAGE2_ROOT / "data" / "development",
        development_report=STAGE2_ROOT / "data" / "development" /
        "development_report.json",
        development_design=STAGE2_ROOT / "data" / "development" /
        "development_scenarios.csv",
        formal_model=STAGE2_ROOT.parent / "02_engineering_files" /
        "matlab_system" / "mv_storage_upqc_submission.slx",
        screen_gate=STAGE2_ROOT / "results" / "screen" / "gate_decision.json",
        formal_gate=STAGE2_ROOT / "results" / "formal" / "gate_decision.json",
        formal_runs_root=STAGE2_ROOT / "runs" / "formal",
        config_paths=(
            PINN_ROOT / "configs" / "formal.yaml",
            PINN_ROOT / "configs" / "screen.yaml",
        ),
        code_roots=(PINN_ROOT / "src" / "pinn_upqc_stage2", PINN_ROOT / "scripts"),
        selected_nonphysical_baseline=selected,
    )
    try:
        artifact = create_method_lock(
            inputs, STAGE2_ROOT / "results" / "method_lock.json"
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"method lock stopped: {exc}", file=sys.stderr)
        return 1
    print(artifact["artifact_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

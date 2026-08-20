"""Build the sole production blind-final scenario-metric artifact."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PINN_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PINN_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pinn_upqc_stage2.final_evaluation import build_locked_final_metrics  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        description="Build the fixed production CPU-only blind-final metric artifact"
    )


def main() -> int:
    _parser().parse_args()
    try:
        result = build_locked_final_metrics()
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"blind-final metrics stopped: {exc}", file=sys.stderr)
        return 1
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

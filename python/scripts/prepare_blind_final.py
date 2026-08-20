"""Authorize and publish the one-shot Stage-2 blind-final scenario design."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PINN_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PINN_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pinn_upqc_stage2.blind_final import prepare_blind_final  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    try:
        prepared = prepare_blind_final()
    except (OSError, ValueError) as exc:
        print(f"Blind-final preparation refused: {exc}", file=sys.stderr)
        return 2
    print(f"Blind-final design created once: {prepared.csv_path}")
    print(f"Scenario CSV SHA-256: {prepared.csv_sha256}")
    print(f"Method-lock SHA-256: {prepared.method_lock_sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

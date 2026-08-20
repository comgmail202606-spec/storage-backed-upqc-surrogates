from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_final_metrics_cli_has_no_payload_run_or_device_override() -> None:
    script = Path(__file__).parents[1] / "scripts" / "build_stage2_final_metrics.py"

    completed = subprocess.run(
        [sys.executable, str(script), "--help"],
        check=False, capture_output=True, text=True,
    )

    assert completed.returncode == 0
    assert "--stage2-root" not in completed.stdout
    assert "--input" not in completed.stdout
    assert "--run" not in completed.stdout
    assert "--device" not in completed.stdout
    assert "--calibr" not in completed.stdout


def test_final_metrics_cli_rejects_any_path_or_execution_injection(tmp_path: Path) -> None:
    script = Path(__file__).parents[1] / "scripts" / "build_stage2_final_metrics.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--stage2-root", str(tmp_path)],
        check=False, capture_output=True, text=True,
    )

    assert completed.returncode != 0
    assert "unrecognized arguments" in completed.stderr

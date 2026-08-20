from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_confirmation_cli_stops_nonzero_before_reading_missing_input(
    tmp_path: Path,
) -> None:
    script = Path(__file__).parents[1] / "scripts" / "confirm_stage2.py"

    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--phase",
            "formal",
            "--input",
            str(tmp_path / "missing.json"),
            "--output",
            str(tmp_path / "gate.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert not (tmp_path / "gate.json").exists()


def test_confirmation_cli_final_has_no_path_seed_or_resample_injection() -> None:
    script = Path(__file__).parents[1] / "scripts" / "confirm_stage2.py"

    completed = subprocess.run(
        [sys.executable, str(script), "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0
    assert "--phase" in completed.stdout
    assert "--input" not in completed.stdout
    assert "--output" not in completed.stdout
    assert "--method-lock" not in completed.stdout
    assert "--bootstrap-seed" not in completed.stdout
    assert "--bootstrap-resamples" not in completed.stdout


def test_confirmation_cli_final_rejects_manual_path_argument(tmp_path: Path) -> None:
    script = Path(__file__).parents[1] / "scripts" / "confirm_stage2.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--phase", "final", "--input", str(tmp_path)],
        check=False, capture_output=True, text=True,
    )
    assert completed.returncode != 0
    assert "unrecognized arguments" in completed.stderr

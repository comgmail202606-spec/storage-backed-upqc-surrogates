from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_cli_rejects_injected_paths_without_creating_final_directory(tmp_path: Path) -> None:
    stage2 = tmp_path / "05_stage2_ood"
    development = stage2 / "data" / "development" / "development_scenarios.csv"
    development.parent.mkdir(parents=True)
    development.write_text("missing-valid-design\n", encoding="utf-8")
    script = Path(__file__).parents[1] / "scripts" / "prepare_blind_final.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--method-lock",
            str(stage2 / "results" / "method_lock.json"),
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 2
    assert "unrecognized arguments" in completed.stderr.lower()
    assert not (stage2 / "data" / "final_test").exists()

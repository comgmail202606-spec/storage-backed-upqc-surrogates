from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_stage2_suite.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("evaluate_stage2_suite", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_run_mapping_is_fixed_and_requires_exact_treatment_names(tmp_path: Path) -> None:
    module = _load_script()
    root = tmp_path / "runs"
    values = {
        name: [root / f"{name.lower()}_seed17", root / f"{name.lower()}_seed41"]
        for name in ("B1_ERM", "B3_ERM", "B4_ERM", "M_GDRO")
    }

    parsed = module.validate_run_mapping(values, phase="screen")

    assert tuple(parsed) == ("B1_ERM", "B3_ERM", "B4_ERM", "M_GDRO")
    with pytest.raises(ValueError, match="exactly"):
        module.validate_run_mapping(
            {"B1_ERM": values["B1_ERM"]}, phase="screen"
        )
    values["M_GDRO"] = values["M_GDRO"][:1]
    with pytest.raises(ValueError, match="exactly two"):
        module.validate_run_mapping(values, phase="screen")


def test_screen_cli_requires_explicit_phase_and_exactly_two_seeds(tmp_path: Path) -> None:
    module = _load_script()
    root = tmp_path / "runs"
    values = {
        name: [root / f"{name.lower()}_seed{seed}" for seed in (17, 41, 73, 101, 137)]
        for name in ("B1_ERM", "B3_ERM", "B4_ERM", "M_GDRO")
    }
    with pytest.raises(ValueError, match="screen.*exactly two"):
        module.validate_run_mapping(values, phase="screen")
    with pytest.raises(ValueError, match="phase"):
        module.validate_run_mapping(values, phase="formal")
    assert module._parser().parse_args([
        "--phase", "screen", "--data-dir", "data", "--output-dir", "out",
        "--b1-runs", "a", "b", "--b3-runs", "c", "d",
        "--b4-runs", "e", "f", "--m-gdro-runs", "g", "h",
    ]).phase == "screen"


def test_stop_decision_is_fail_closed_for_shell_automation() -> None:
    module = _load_script()
    assert module.gate_exit_code("pass") == 0
    assert module.gate_exit_code("stop") != 0
    with pytest.raises(ValueError, match="decision"):
        module.gate_exit_code("maybe")

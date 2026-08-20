from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_stage2_suite.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("run_stage2_suite", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_formal_phase_requires_formal_config_and_cannot_write_screen(tmp_path: Path) -> None:
    module = _load_script()
    stage2_root = tmp_path / "05_stage2_ood"
    config_dir = stage2_root / "pinn" / "configs"
    config_dir.mkdir(parents=True)
    formal = {
        "schema": "stage2-formal-config-v1",
        "phase": "formal",
        "data_dir": "../../data/development",
        "output_dir": "../../runs/formal",
    }
    screen = {
        **formal,
        "schema": "stage2-screen-config-v1",
        "phase": "screen",
        "output_dir": "../../runs/screen",
    }

    output = module.resolve_phase_output(
        formal, requested_phase="formal", config_dir=config_dir,
        stage2_root=stage2_root,
    )

    assert output == (stage2_root / "runs" / "formal").resolve()
    with pytest.raises(ValueError, match="phase.*config|config.*phase"):
        module.resolve_phase_output(
            screen, requested_phase="formal", config_dir=config_dir,
            stage2_root=stage2_root,
        )
    with pytest.raises(ValueError, match="schema"):
        module.resolve_phase_output(
            {**formal, "schema": "stage2-screen-config-v1"},
            requested_phase="formal", config_dir=config_dir,
            stage2_root=stage2_root,
        )


def test_smoke_uses_isolated_output_even_with_screen_config(tmp_path: Path) -> None:
    module = _load_script()
    stage2_root = tmp_path / "05_stage2_ood"
    config_dir = stage2_root / "pinn" / "configs"
    config_dir.mkdir(parents=True)
    screen = {
        "schema": "stage2-screen-config-v1",
        "phase": "screen",
        "data_dir": "../../data/development",
        "output_dir": "../../runs/screen",
    }

    output = module.resolve_phase_output(
        screen, requested_phase="smoke", config_dir=config_dir,
        stage2_root=stage2_root,
    )

    assert output == (stage2_root / "runs" / "smoke").resolve()
    assert output != (stage2_root / "runs" / "screen").resolve()


def test_default_config_tracks_requested_training_phase() -> None:
    module = _load_script()
    assert module.default_config_for_phase("screen").name == "screen.yaml"
    assert module.default_config_for_phase("formal").name == "formal.yaml"
    assert module.default_config_for_phase("smoke").name == "screen.yaml"


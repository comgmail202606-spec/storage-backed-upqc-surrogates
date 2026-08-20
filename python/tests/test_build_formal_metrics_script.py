from __future__ import annotations

import importlib.util
from pathlib import Path
import json

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts" / "build_stage2_confirmation_metrics.py"
)
TREATMENTS = ("B1_ERM", "B3_ERM", "B4_ERM", "M_GDRO")


def _load_script():
    spec = importlib.util.spec_from_file_location("build_formal_metrics", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_formal_metric_cli_requires_exact_four_treatments_by_five_runs(
    tmp_path: Path,
) -> None:
    module = _load_script()
    values = {
        treatment: [tmp_path / f"{treatment}_{seed}" for seed in (17, 41, 73, 101, 137)]
        for treatment in TREATMENTS
    }

    parsed = module.validate_run_mapping(values, phase="formal")

    assert tuple(parsed) == TREATMENTS
    assert all(len(paths) == 5 for paths in parsed.values())
    with pytest.raises(ValueError, match="exactly"):
        module.validate_run_mapping({"M_GDRO": values["M_GDRO"]}, phase="formal")
    with pytest.raises(ValueError, match="five"):
        module.validate_run_mapping(
            {**values, "M_GDRO": values["M_GDRO"][:2]}, phase="formal"
        )
    with pytest.raises(ValueError, match="phase"):
        module.validate_run_mapping(values, phase="final")


def test_formal_metric_cli_requires_exact_passing_950_report(tmp_path: Path) -> None:
    module = _load_script()
    report = tmp_path / "development_report.json"
    with pytest.raises(FileNotFoundError, match="required data report"):
        module.verify_development_dataset(tmp_path)
    report.write_text(json.dumps({
        "schema": "stage2-dataset-report-v1",
        "pass": True,
        "success_count": 949,
        "failure_count": 0,
        "problem_count": 0,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="950"):
        module.verify_development_dataset(tmp_path)
    report.write_text(json.dumps({
        "schema": "stage2-dataset-report-v1",
        "pass": True,
        "success_count": 950,
        "failure_count": 0,
        "problem_count": 0,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete|design_count|verified"):
        module.verify_development_dataset(tmp_path)
    report.write_text(json.dumps({
        "schema": "stage2-dataset-report-v1", "pass": True,
        "design_count": 950, "index_count": 950, "success_count": 950,
        "failure_count": 0, "problem_count": 0, "verified_file_count": 950,
        "problems": [],
        "scenario_csv_sha256": "f18d6bfa3a7e3890cabe368877c0843900f97771fff6edbcd18adb02d614946f",
        "expected_model_sha256": "331d022b30cd91b3264851b1fd47d5d2e61a021d3d7fe5257eeb9dc218d59b31",
    }), encoding="utf-8")
    assert module.verify_development_dataset(tmp_path)["success_count"] == 950

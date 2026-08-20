from __future__ import annotations

import pytest

from pinn_upqc_stage2.suite import (
    FORMAL_INIT_SEEDS,
    ORTHOGONAL_ABLATIONS,
    SCREEN_ARMS,
    planned_runs,
)
from pinn_upqc_stage2.train import RequiredDataReport, validate_output_path


def test_screen_matrix_is_four_arms_by_two_fixed_seeds() -> None:
    runs = planned_runs("screen")
    assert len(runs) == 8
    assert {run.model_arm for run in runs} == set(SCREEN_ARMS) == {
        "B1", "B3", "B4", "M"
    }
    assert {(run.model_arm, run.objective) for run in runs} == {
        ("B1", "erm"), ("B3", "erm"), ("B4", "erm"),
        ("M", "group_dro"),
    }
    assert {run.init_seed for run in runs} == {17, 41}
    assert len({run.name for run in runs}) == len(runs)
    assert all(run.sample_seed != run.init_seed for run in runs)
    assert {run.phase for run in runs} == {"screen"}


def test_screen_uses_one_fixed_optimisation_budget() -> None:
    runs = planned_runs("screen")
    budgets = {
        (run.steps, run.batch_size, run.grad_accum_steps,
         run.physics_scenarios, run.physics_grid)
        for run in runs
    }
    assert len(budgets) == 1
    assert next(iter(budgets))[0] > 2


def test_b2_is_only_an_explicit_optional_ablation() -> None:
    default = planned_runs("screen")
    with_b2 = planned_runs("screen", include_b2=True)
    assert not any(run.model_arm == "B2" for run in default)
    assert sum(run.model_arm == "B2" for run in with_b2) == 2
    assert len(with_b2) == len(default) + 2


def test_output_path_is_confined_and_stage1_is_rejected(tmp_path) -> None:
    root = tmp_path / "05_stage2_ood"
    root.mkdir()
    assert validate_output_path(root / "runs" / "screen", root) == \
        (root / "runs" / "screen").resolve()
    with pytest.raises(ValueError, match="Stage-2 root"):
        validate_output_path(tmp_path / "03_pinn" / "runs", root)
    with pytest.raises(ValueError, match="Stage-2 root"):
        validate_output_path(tmp_path / "elsewhere", root)


def test_unknown_suite_phase_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown suite phase"):
        planned_runs("final_after_peeking")


def test_required_data_report_blocks_early_suite_start(tmp_path) -> None:
    report_path = tmp_path / "development_report.json"
    requirement = RequiredDataReport(
        path=report_path, expected_schema="stage2-dataset-report-v1",
        expected_success_count=950,
    )
    with pytest.raises(FileNotFoundError, match="required data report"):
        requirement.verify()
    report_path.write_text(
        '{"schema":"stage2-dataset-report-v1","pass":false,'
        '"success_count":108,"failure_count":0,"problem_count":0}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="has not passed"):
        requirement.verify()
    report_path.write_text(
        '{"schema":"stage2-dataset-report-v1","pass":true,'
        '"success_count":949,"failure_count":0,"problem_count":0}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="950"):
        requirement.verify()
    report_path.write_text(
        '{"schema":"stage2-dataset-report-v1","pass":true,'
        '"success_count":950,"failure_count":0,"problem_count":0}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="complete|design_count|verified"):
        requirement.verify()
    report_path.write_text(
        '{"schema":"stage2-dataset-report-v1","pass":true,'
        '"design_count":950,"index_count":950,"success_count":950,'
        '"failure_count":0,"problem_count":0,"verified_file_count":950,'
        '"problems":[],"scenario_csv_sha256":"f18d6bfa3a7e3890cabe368877c0843900f97771fff6edbcd18adb02d614946f",'
        '"expected_model_sha256":"331d022b30cd91b3264851b1fd47d5d2e61a021d3d7fe5257eeb9dc218d59b31"}',
        encoding="utf-8",
    )
    assert requirement.verify()["success_count"] == 950


def test_formal_matrix_contains_five_seed_orthogonal_risk_ablations() -> None:
    formal = planned_runs("formal")
    ablation = planned_runs("ablation")
    assert {(run.model_arm, run.objective) for run in ablation} == \
        set(ORTHOGONAL_ABLATIONS) == {("M", "erm"), ("B4", "group_dro")}
    assert {run.init_seed for run in ablation} == set(FORMAL_INIT_SEEDS)
    assert len(ablation) == 2 * len(FORMAL_INIT_SEEDS)
    assert set((run.model_arm, run.objective) for run in ablation).issubset(
        {(run.model_arm, run.objective) for run in formal}
    )
    assert len(formal) == 6 * len(FORMAL_INIT_SEEDS)

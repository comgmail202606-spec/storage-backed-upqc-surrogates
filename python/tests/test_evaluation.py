from __future__ import annotations

import json
import dataclasses
import hashlib
from pathlib import Path

import numpy as np
import pytest

from pinn_upqc_stage2.evaluation import (
    EvaluationBatch,
    TreatmentPrediction,
    evaluate_screen_gate,
    load_treatment_prediction_from_runs,
    write_evaluation_outputs,
)
from pinn_upqc_stage2.models import ARM_ARCHITECTURES
from pinn_upqc_stage2.splits import FORMAL_STRATA


TREATMENT_ERRORS = {
    "B1_ERM": {"id": 0.10, "grid": 0.20, "load": 0.20,
               "storage": 0.20, "compound": 0.20},
    "B3_ERM": {"id": 0.10, "grid": 0.18, "load": 0.18,
               "storage": 0.18, "compound": 0.18},
    "B4_ERM": {"id": 0.10, "grid": 0.17, "load": 0.17,
               "storage": 0.17, "compound": 0.17},
    "M_GDRO": {"id": 0.10, "grid": 0.14, "load": 0.14,
                "storage": 0.14, "compound": 0.14},
}


def _batch() -> EvaluationBatch:
    labels: list[str] = []
    ids: list[int] = []
    configs: list[int] = []
    sid = 1001
    config = 101
    for role, count in (("calib", 50), ("dev", 40)):
        for stratum in FORMAL_STRATA:
            for index in range(count):
                labels.append(f"{role}_{stratum}")
                ids.append(sid)
                configs.append(config + index)
                sid += 1
            config += 100
    n = len(ids)
    truth = np.zeros((n, 3, 3), dtype=np.float64)
    return EvaluationBatch(
        scenario_ids=np.asarray(ids),
        config_ids=np.asarray(configs),
        split_labels=np.asarray(labels, dtype=object),
        truth=truth,
        noncalibration_ids={
            "train": tuple(range(1, 401)),
            "val": tuple(range(401, 501)),
            "test": tuple(ids[250:]),
        },
        all_data_sha256="1" * 64,
        selection_data_sha256="2" * 64,
    )


def _predictions(batch: EvaluationBatch) -> dict[str, TreatmentPrediction]:
    treatments: dict[str, TreatmentPrediction] = {}
    architecture = {
        "B1_ERM": ARM_ARCHITECTURES["B1"],
        "B3_ERM": ARM_ARCHITECTURES["B3"],
        "B4_ERM": ARM_ARCHITECTURES["B4"],
        "M_GDRO": ARM_ARCHITECTURES["M"],
    }
    for name, errors in TREATMENT_ERRORS.items():
        mean = np.zeros_like(batch.truth)
        for index, label in enumerate(batch.split_labels):
            stratum = str(label).split("_", 1)[1]
            error = errors[stratum]
            mean[index, :, :] = (0.01, 0.02, error)
        # Two finite members with the requested mean and nonzero epistemic spread.
        members = np.stack((mean - 0.02, mean + 0.02))
        treatments[name] = TreatmentPrediction(
            member_predictions=members,
            seeds=(17, 41),
            architecture=architecture[name],
            output_scale=np.ones(3),
            normalizer_sha256="a" * 64,
            data_sha256="1" * 64,
            selection_data_sha256="2" * 64,
            code_sha256="3" * 64,
            run_manifest_sha256=hashlib.sha256(
                (name + "-manifest").encode()).hexdigest(),
            checkpoint_sha256=hashlib.sha256(
                (name + "-checkpoint").encode()).hexdigest(),
        )
    return treatments


def test_pre_registered_screen_gate_passes_only_from_scenario_level_effects() -> None:
    base = _batch()
    n = len(base.scenario_ids)
    batch = dataclasses.replace(
        base, time_s=np.zeros((n, 3)), event=np.zeros((n, 6)),
        context=np.zeros((n, 5)),
    )

    result = evaluate_screen_gate(batch, _predictions(batch))

    assert result.gate_decision["decision"] == "pass"
    assert result.gate_decision["phase"] == "screen"
    checks = result.gate_decision["checks"]
    assert checks["ood_improvement_vs_b1"]["passed"]
    assert checks["ood_improvement_vs_b3"]["passed"]
    assert checks["ood_strata_vs_b1"]["improved_count"] == 4
    assert checks["ood_strata_vs_b3"]["improved_count"] == 4
    assert checks["soc_coverage"]["n"] == 160
    assert checks["soc_coverage"]["wilson_lower"] >= 0.80
    assert checks["engineering_noninferiority"]["v_pu"][
        "comparison_arm"
    ] == "B1_ERM"
    assert checks["engineering_noninferiority"]["v_dc"][
        "comparison_arm"
    ] == "B1_ERM"
    assert len(result.per_scenario) == 4 * 200
    assert result.stratum_metrics["analysis_unit"] == "scenario"
    assert result.stratum_metrics["config_cluster_summary"]


def test_gate_stops_without_adapting_thresholds_when_ood_gain_is_too_small() -> None:
    batch = _batch()
    predictions = _predictions(batch)
    proposed = predictions["M_GDRO"]
    members = proposed.member_predictions.copy()
    dev_ood = np.array([
        str(label).startswith("dev_") and label != "dev_id"
        for label in batch.split_labels
    ])
    members[:, dev_ood, :, 2] += 0.05
    predictions["M_GDRO"] = dataclasses.replace(
        proposed, member_predictions=members
    )

    result = evaluate_screen_gate(batch, predictions)

    assert result.gate_decision["decision"] == "stop"
    assert not result.gate_decision["checks"]["ood_improvement_vs_b3"]["passed"]
    assert result.gate_decision["thresholds"]["minimum_ood_improvement"] == 0.10


def test_width_comparator_excludes_a_narrow_undercovered_baseline() -> None:
    batch = _batch()
    predictions = _predictions(batch)
    item = predictions["B3_ERM"]
    mean = np.mean(item.member_predictions, axis=0)
    calib_mask = np.asarray([
        str(label).startswith("calib_") for label in batch.split_labels
    ])
    dev_mask = ~calib_mask
    narrow_members = np.stack((mean - 0.02, mean + 0.02))
    # Calibration looks nearly exact, but development has a shifted residual:
    # narrow fitted bands therefore under-cover and must not win on width.
    narrow_members[:, calib_mask] = np.stack(
        (batch.truth[calib_mask] - 1.0e-6,
         batch.truth[calib_mask] + 1.0e-6)
    )
    narrow_members[:, dev_mask] += 0.05
    predictions["B3_ERM"] = dataclasses.replace(
        item, member_predictions=narrow_members
    )

    result = evaluate_screen_gate(batch, predictions)

    width = result.gate_decision["checks"]["soc_interval_width"]
    assert "B3_ERM" not in width["coverage_valid_baselines"]
    assert width["comparison_arm"] != "B3_ERM"


def test_evaluation_rejects_calibration_dev_overlap_and_bad_treatments() -> None:
    batch = _batch()
    predictions = _predictions(batch)
    duplicate_ids = batch.scenario_ids.copy()
    duplicate_ids[-1] = duplicate_ids[0]
    leaking = EvaluationBatch(
        scenario_ids=duplicate_ids,
        config_ids=batch.config_ids,
        split_labels=batch.split_labels,
        truth=batch.truth,
        noncalibration_ids=batch.noncalibration_ids,
        all_data_sha256=batch.all_data_sha256,
        selection_data_sha256=batch.selection_data_sha256,
    )
    with pytest.raises(ValueError, match="overlap|duplicate"):
        evaluate_screen_gate(leaking, predictions)

    wrong_architecture = dict(predictions)
    item = wrong_architecture["M_GDRO"]
    wrong_architecture["M_GDRO"] = dataclasses.replace(
        item, architecture=ARM_ARCHITECTURES["B3"]
    )
    with pytest.raises(ValueError, match="architecture"):
        evaluate_screen_gate(batch, wrong_architecture)

    one_seed = dict(predictions)
    item = one_seed["B4_ERM"]
    one_seed["B4_ERM"] = dataclasses.replace(
        item, member_predictions=item.member_predictions[:1], seeds=(17,)
    )
    with pytest.raises(ValueError, match="exactly two"):
        evaluate_screen_gate(batch, one_seed)

    duplicate_seed = dict(predictions)
    item = duplicate_seed["B1_ERM"]
    duplicate_seed["B1_ERM"] = dataclasses.replace(item, seeds=(17, 17))
    with pytest.raises(ValueError, match="seed"):
        evaluate_screen_gate(batch, duplicate_seed)

    nonfinite = dict(predictions)
    item = nonfinite["B3_ERM"]
    values = item.member_predictions.copy()
    values[0, 0, 0, 0] = np.nan
    nonfinite["B3_ERM"] = dataclasses.replace(item, member_predictions=values)
    with pytest.raises(ValueError, match="finite"):
        evaluate_screen_gate(batch, nonfinite)

    wrong_normalizer = dict(predictions)
    item = wrong_normalizer["B4_ERM"]
    wrong_normalizer["B4_ERM"] = dataclasses.replace(
        item, normalizer_sha256="b" * 64
    )
    with pytest.raises(ValueError, match="identit|provenance|normalizer"):
        evaluate_screen_gate(batch, wrong_normalizer)

    wrong_registered_seeds = dict(predictions)
    item = wrong_registered_seeds["B1_ERM"]
    wrong_registered_seeds["B1_ERM"] = dataclasses.replace(item, seeds=(3, 5))
    with pytest.raises(ValueError, match="registered.*seed"):
        evaluate_screen_gate(batch, wrong_registered_seeds)

    five_member = dict(predictions)
    for name, item in predictions.items():
        five_member[name] = dataclasses.replace(
            item, member_predictions=np.concatenate(
                (item.member_predictions, item.member_predictions[:1] - 0.01,
                 item.member_predictions[:1], item.member_predictions[:1] + 0.01),
                axis=0,
            ),
            seeds=(17, 41, 73, 101, 137),
        )
    with pytest.raises(ValueError, match="screen.*two"):
        evaluate_screen_gate(batch, five_member)


def test_evaluation_rejects_nonindependent_configs_and_provenance_mismatch() -> None:
    batch = _batch()
    predictions = _predictions(batch)
    repeated = batch.config_ids.copy()
    repeated[1] = repeated[0]
    with pytest.raises(ValueError, match="independent configuration"):
        evaluate_screen_gate(dataclasses.replace(batch, config_ids=repeated), predictions)

    for field in ("data_sha256", "selection_data_sha256", "code_sha256",
                  "normalizer_sha256"):
        bad = dict(predictions)
        bad["B4_ERM"] = dataclasses.replace(bad["B4_ERM"], **{field: "f" * 64})
        with pytest.raises(ValueError, match=field.replace("_sha256", "")):
            evaluate_screen_gate(batch, bad)


def test_output_package_contains_only_dev_rows_and_reproducible_hashes(
    tmp_path: Path,
) -> None:
    batch = _batch()
    result = evaluate_screen_gate(batch, _predictions(batch))
    stage2_root = tmp_path / "05_stage2_ood"
    output = stage2_root / "evaluation" / "screen"

    provenance = {
        "phase": "screen", "dataset_sha256": batch.all_data_sha256,
        "design_sha256": batch.design_sha256,
        "cli_args": {"phase": "screen"},
        "treatments": {name: {
            "run_manifest_sha256": item.run_manifest_sha256,
            "checkpoint_sha256": item.checkpoint_sha256,
        } for name, item in _predictions(batch).items()},
    }
    paths = write_evaluation_outputs(
        result, output, policy_root=stage2_root, provenance=provenance,
    )

    assert set(paths) == {
        "per_scenario", "stratum_metrics", "gate_decision", "provenance", "hashes"
    }
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))
    assert set(hashes["sha256"]) == {
        "per_scenario.csv", "stratum_metrics.json", "gate_decision.json",
        "provenance.json",
    }
    assert all(len(value) == 64 for value in hashes["sha256"].values())
    saved = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    assert saved["dataset_sha256"] == "1" * 64
    assert saved["design_sha256"] == "d" * 64
    assert len(saved["provenance_sha256"]) == 64
    header = paths["per_scenario"].read_text(encoding="utf-8").splitlines()[0]
    assert "seed" not in header
    assert "time" not in header

    with pytest.raises(ValueError, match="Stage-2 root"):
        write_evaluation_outputs(
            result, tmp_path / "03_pinn" / "evaluation",
            policy_root=stage2_root, provenance=provenance,
        )


def test_run_loader_strictly_requires_manifest_normalizer_and_seed(
    tmp_path: Path,
) -> None:
    batch = _batch()
    first = tmp_path / "screen_b1_erm_seed17"
    second = tmp_path / "screen_b1_erm_seed41"
    first.mkdir()
    second.mkdir()

    with pytest.raises(ValueError, match="manifest"):
        load_treatment_prediction_from_runs(
            [first, second], batch, expected_arm="B1", expected_objective="erm"
        )

    manifest = {
        "phase": "screen",
        "model_arm": "B1",
        "architecture": ARM_ARCHITECTURES["B1"],
        "risk_objective": "erm", "seeds": {"init": 17},
        "checkpoint_selection_roles": ["id_val"],
        "excluded_from_fit_and_selection_roles": ["calib", "dev"],
        "scenario_ids": {
            "train": list(batch.noncalibration_ids["train"]),
            "validation": list(batch.noncalibration_ids["val"]),
            "held_out": [int(value) for value in batch.scenario_ids],
        },
    }
    for seed, directory in zip((17, 41), (first, second), strict=True):
        manifest["seeds"] = {"init": seed}
        (directory / "run_manifest.json").write_text(json.dumps(manifest))
        (directory / "best.pt").write_bytes(b"not-loaded-before-normalizer-audit")
    with pytest.raises(ValueError, match="identit|provenance|normalizer"):
        load_treatment_prediction_from_runs(
            [first, second], batch, expected_arm="B1", expected_objective="erm"
        )

    manifest["normalizer"] = {"fit_roles": ["id_train"]}
    manifest["seeds"] = {}
    for directory in (first, second):
        (directory / "run_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="seed"):
        load_treatment_prediction_from_runs(
            [first, second], batch, expected_arm="B1", expected_objective="erm"
        )


def test_run_loader_requires_exact_held_out_and_current_dataset_hashes(
    tmp_path: Path,
) -> None:
    batch = _batch()
    first = tmp_path / "seed17"
    second = tmp_path / "seed41"
    for seed, directory in ((17, first), (41, second)):
        directory.mkdir()
        manifest = {
            "phase": "screen", "model_arm": "B1",
            "architecture": ARM_ARCHITECTURES["B1"], "risk_objective": "erm",
            "seeds": {"init": seed}, "checkpoint_selection_roles": ["id_val"],
            "excluded_from_fit_and_selection_roles": ["calib", "dev"],
            "scenario_ids": {
                "train": list(batch.noncalibration_ids["train"]),
                "validation": list(batch.noncalibration_ids["val"]),
                "held_out": [*map(int, batch.scenario_ids), 999999],
            },
            "scenario_identities": {
                "held_out": [{"design_sha256": batch.design_sha256,
                              "sid": int(value)}
                             for value in batch.scenario_ids],
            },
            "normalizer": {
                "event_location": [0] * 6, "event_scale": [1] * 6,
                "context_location": [0] * 5, "context_scale": [1] * 5,
                "output_location": [0] * 3, "output_scale": [1] * 3,
                "fit_roles": ["id_train"],
            },
            "hashes": {
                "data_sha256": batch.all_data_sha256,
                "selection_data_sha256": batch.selection_data_sha256,
                "code_sha256": "3" * 64, "normalizer_sha256": "a" * 64,
            },
        }
        (directory / "run_manifest.json").write_text(json.dumps(manifest))
        (directory / "best.pt").write_bytes(b"not-reached")
    with pytest.raises(ValueError, match="held.out.*exact"):
        load_treatment_prediction_from_runs(
            [first, second], batch, expected_arm="B1", expected_objective="erm",
            expected_phase="screen",
        )


def test_training_checkpoint_loader_end_to_end_uses_production_manifest(
    tmp_path: Path,
) -> None:
    from test_training import _formal_scenarios, _tiny_config
    from pinn_upqc_stage2.train import train_model

    scenarios = _formal_scenarios()
    root = tmp_path / "05_stage2_ood"
    root.mkdir()
    run_dirs = []
    for seed in (17, 41):
        config = _tiny_config(steps=1, init_seed=seed, sample_seed=1000 + seed)
        result = train_model(
            scenarios, config, root / f"seed_{seed}", policy_root=root
        )
        run_dirs.append(result.output_dir)
    held_out = scenarios[-2:]
    batch = EvaluationBatch(
        scenario_ids=np.array([row.sid for row in held_out]),
        config_ids=np.array([row.config_id for row in held_out]),
        split_labels=np.array([row.split for row in held_out], dtype=object),
        truth=np.stack([row.y for row in held_out]),
        noncalibration_ids={"train": (1, 2, 3, 4), "val": (5,),
                            "test": (7,)},
        design_sha256="d" * 64,
        time_s=np.stack([row.t for row in held_out]),
        event=np.stack([row.theta_event for row in held_out]),
        context=np.stack([row.plant_context for row in held_out]),
        all_data_sha256=result.manifest["hashes"]["data_sha256"],
        selection_data_sha256=result.manifest["hashes"]["selection_data_sha256"],
    )
    loaded = load_treatment_prediction_from_runs(
        run_dirs, batch, expected_arm="M", expected_objective="group_dro",
        expected_phase="screen",
    )
    assert loaded.member_predictions.shape == (2, 2, 41, 3)
    assert loaded.seeds == (17, 41)
    assert len(loaded.run_manifest_sha256) == 64
    assert len(loaded.checkpoint_sha256) == 64


def test_production_run_loader_rejects_standalone_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Formal/screen inference may never fall back to legacy model files."""
    base = _batch()
    n = len(base.scenario_ids)
    batch = dataclasses.replace(
        base, time_s=np.zeros((n, 3)), event=np.zeros((n, 6)),
        context=np.zeros((n, 5)),
    )
    run_dirs = [tmp_path / "seed17", tmp_path / "seed41"]
    for directory in run_dirs:
        directory.mkdir()
        (directory / "best.pt").write_bytes(b"standalone")
        (directory / "run_manifest.json").write_text("{}", encoding="utf-8")
    fake = type("LegacyEnsemble", (), {
        "models": (), "architecture": ARM_ARCHITECTURES["B1"],
        "seeds": (17, 41), "training_contract_sha256": "",
    })()
    monkeypatch.setattr("pinn_upqc_stage2.evaluation._manifest", lambda path: {
        "phase": "screen", "model_arm": "B1",
        "architecture": ARM_ARCHITECTURES["B1"], "risk_objective": "erm",
        "seeds": {"init": 17 if Path(path).name.endswith("17") else 41},
        "checkpoint_selection_roles": ["id_val"],
        "excluded_from_fit_and_selection_roles": ["calib", "dev"],
        "scenario_ids": {
            "train": list(batch.noncalibration_ids["train"]),
            "validation": list(batch.noncalibration_ids["val"]),
            "held_out": [int(v) for v in batch.scenario_ids],
        },
        "scenario_identities": {"held_out": [
            {"design_sha256": batch.design_sha256, "sid": int(v)}
            for v in batch.scenario_ids
        ]},
        "hashes": {
            "data_sha256": batch.all_data_sha256,
            "selection_data_sha256": batch.selection_data_sha256,
            "code_sha256": "3" * 64,
            "normalizer_sha256": hashlib.sha256(b"{}").hexdigest(),
        },
        "normalizer": {},
    })
    monkeypatch.setattr(
        "pinn_upqc_stage2.evaluation.load_checkpoint_ensemble",
        lambda *args, **kwargs: fake,
    )
    monkeypatch.setattr(
        "pinn_upqc_stage2.evaluation._normalizer_from_manifest",
        lambda *args, **kwargs: type("N", (), {"to_dict": lambda self: {}})(),
    )
    monkeypatch.setattr("pinn_upqc_stage2.train._code_sha256", lambda: "3" * 64)

    with pytest.raises(ValueError, match="training checkpoint|training contract"):
        load_treatment_prediction_from_runs(
            run_dirs, batch, expected_arm="B1", expected_objective="erm",
        )

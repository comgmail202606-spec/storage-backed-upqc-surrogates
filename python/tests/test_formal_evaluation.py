from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from pinn_upqc_stage2.confirmation import (
    REGISTERED_SEEDS,
    confirmation_data_from_json,
    validate_development_baseline_selection,
    validate_confirmation_data,
)
from pinn_upqc_stage2.evaluation import EvaluationBatch, TreatmentPrediction
from pinn_upqc_stage2.formal_evaluation import (
    FORMAL_METRICS_SCHEMA,
    build_formal_confirmation_payload,
    select_nonphysical_baseline,
    write_formal_metrics_artifacts,
)
from pinn_upqc_stage2.models import ARM_ARCHITECTURES
from pinn_upqc_stage2.physics import E_BESS_J


STRATA = ("id", "grid", "load", "storage", "compound")
TREATMENTS = {
    "B1_ERM": ("B1", 0.40),
    "B3_ERM": ("B3", 0.30),
    "B4_ERM": ("B4", 0.20),
    "M_GDRO": ("M", 0.10),
}


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("ascii")).hexdigest()


def _batch() -> EvaluationBatch:
    labels: list[str] = []
    for role, count in (("calib", 50), ("dev", 40)):
        for stratum in STRATA:
            labels.extend([f"{role}_{stratum}"] * count)
    n = len(labels)
    scenario_ids = np.arange(1, n + 1)
    time = np.asarray([0.00, 0.05, 0.10, 0.15, 0.20])
    truth = np.empty((n, len(time), 3), dtype=np.float64)
    truth[..., 0] = 1.0
    truth[..., 1] = 800.0
    truth[..., 2] = 60.0
    event = np.tile(
        np.asarray([0.60, 0.02, 0.02, 0.00, 0.12, 0.02]), (n, 1)
    )
    context = np.tile(np.asarray([1.0, 1.0, 1.0, 60.0, 1.0]), (n, 1))
    dev_ids = tuple(
        int(sid) for sid, label in zip(scenario_ids, labels, strict=True)
        if label.startswith("dev_")
    )
    return EvaluationBatch(
        scenario_ids=scenario_ids,
        config_ids=scenario_ids.copy(),
        split_labels=np.asarray(labels, dtype=object),
        truth=truth,
        noncalibration_ids={"train": (1001, 1002), "val": (1003,), "test": dev_ids},
        design_sha256="d" * 64,
        all_data_sha256="a" * 64,
        selection_data_sha256="b" * 64,
        time_s=np.broadcast_to(time, (n, len(time))).copy(),
        event=event,
        context=context,
    )


def _predictions(batch: EvaluationBatch) -> dict[str, TreatmentPrediction]:
    predictions: dict[str, TreatmentPrediction] = {}
    member_offsets = np.asarray([-0.02, -0.01, 0.0, 0.01, 0.02])
    for treatment, (arm, slope) in TREATMENTS.items():
        mean = np.asarray(batch.truth).copy()
        mean[..., 0] += slope / 100.0
        mean[..., 1] += slope
        mean[..., 2] += slope * np.asarray(batch.time_s)
        members = np.stack([
            mean + offset for offset in member_offsets
        ])
        manifest_hashes = tuple(
            _digest(f"{treatment}-manifest-{seed}") for seed in REGISTERED_SEEDS
        )
        checkpoint_hashes = tuple(
            _digest(f"{treatment}-checkpoint-{seed}") for seed in REGISTERED_SEEDS
        )
        predictions[treatment] = TreatmentPrediction(
            member_predictions=members,
            seeds=REGISTERED_SEEDS,
            architecture=ARM_ARCHITECTURES[arm],
            output_scale=np.asarray([0.1, 10.0, 1.0]),
            normalizer_sha256="e" * 64,
            data_sha256=batch.all_data_sha256,
            selection_data_sha256=batch.selection_data_sha256,
            code_sha256="c" * 64,
            run_manifest_sha256=hashlib.sha256(
                "".join(manifest_hashes).encode("ascii")
            ).hexdigest(),
            checkpoint_sha256=hashlib.sha256(
                "".join(checkpoint_hashes).encode("ascii")
            ).hexdigest(),
            run_manifest_member_sha256=manifest_hashes,
            checkpoint_member_sha256=checkpoint_hashes,
        )
    return predictions


def test_baseline_selection_uses_equal_weighted_ood_only() -> None:
    strata = np.asarray(["id", "grid", "load", "storage", "compound"])
    selected, scores = select_nonphysical_baseline(
        {
            "B3_ERM": np.asarray([100.0, 1.0, 1.0, 1.0, 1.0]),
            "B4_ERM": np.asarray([0.0, 2.0, 2.0, 2.0, 2.0]),
        },
        strata=strata,
    )

    assert selected == "B3_ERM"
    assert scores == {"B3_ERM": 1.0, "B4_ERM": 2.0}


def test_formal_payload_is_five_seed_scenario_level_and_confirmation_ready() -> None:
    batch = _batch()
    payload = build_formal_confirmation_payload(batch, _predictions(batch))

    assert payload["schema"] == FORMAL_METRICS_SCHEMA
    assert payload["phase"] == "formal"
    assert payload["analysis_unit"] == "scenario"
    assert payload["seed_aggregation"] == \
        "five-member-ensemble-before-scenario-metrics"
    assert payload["time_aggregation"] == "full-trajectory-before-inference"
    assert payload["selected_nonphysical_baseline"] == "B4_ERM"
    assert payload["baseline_selection"]["uses_final_data"] is False
    assert payload["metric_units"]["event_energy_absolute_error"] == "J"
    assert payload["provenance"]["dataset_sha256"] == batch.all_data_sha256
    assert payload["provenance"]["selection_data_sha256"] == \
        batch.selection_data_sha256
    calibrator = payload["provenance"]["calibrators"]["M_GDRO"]
    assert set(calibrator["quantiles"]) == set(STRATA)
    assert all(len(values) == 3 for values in calibrator["quantiles"].values())
    assert len(calibrator["calibration_ids"]) == 250
    assert len(calibrator["calibration_identities"]) == 250
    assert len(calibrator["canonical_sha256"]) == 64

    proposed = payload["treatments"]["M_GDRO"]
    assert proposed["ensemble_seeds"] == list(REGISTERED_SEEDS)
    assert len(proposed["scenario_ids"]) == 200
    assert {stratum: proposed["strata"].count(stratum) for stratum in STRATA} == \
        {stratum: 40 for stratum in STRATA}
    metrics = proposed["metrics"]
    assert set(metrics) == {
        "soc_rmse", "v_pu_rmse", "v_dc_rmse",
        "event_energy_absolute_error", "soc_simultaneous_covered",
        "soc_normalized_width",
    }
    assert np.allclose(metrics["v_pu_rmse"], 0.001)
    assert np.allclose(metrics["v_dc_rmse"], 0.1)
    expected_energy = E_BESS_J / 100.0 * 0.10 * 0.04
    assert np.allclose(metrics["event_energy_absolute_error"], expected_energy)
    assert all(isinstance(value, bool) for value in metrics["soc_simultaneous_covered"])


def test_formal_payload_rejects_wrong_seeds_and_cross_arm_provenance() -> None:
    batch = _batch()
    predictions = _predictions(batch)
    predictions["M_GDRO"] = dataclasses.replace(
        predictions["M_GDRO"], seeds=(17, 41, 73, 101, 999)
    )
    with pytest.raises(ValueError, match="registered.*seeds|seeds.*registered"):
        build_formal_confirmation_payload(batch, predictions)

    predictions = _predictions(batch)
    predictions["B4_ERM"] = dataclasses.replace(
        predictions["B4_ERM"], code_sha256="f" * 64
    )
    with pytest.raises(ValueError, match="identical.*code|code.*provenance"):
        build_formal_confirmation_payload(batch, predictions)


def test_writer_embeds_execution_provenance_and_hashes_confirmation_input(
    tmp_path: Path,
) -> None:
    batch = _batch()
    payload = build_formal_confirmation_payload(batch, _predictions(batch))
    stage2_root = tmp_path / "05_stage2_ood"
    stage2_root.mkdir()

    paths = write_formal_metrics_artifacts(
        payload,
        stage2_root / "results" / "formal",
        policy_root=stage2_root,
        execution_provenance={"device": "cpu", "run_dirs": {"M_GDRO": ["m1"]}},
    )

    data = confirmation_data_from_json(paths["metrics"])
    canonical = validate_confirmation_data(data, strict_final=False)
    assert len(canonical["M_GDRO"].scenario_ids) == 200
    written = json.loads(paths["metrics"].read_text(encoding="utf-8"))
    assert written["provenance"]["execution"] == {
        "device": "cpu", "run_dirs": {"M_GDRO": ["m1"]}
    }
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))
    assert hashes["sha256"][paths["metrics"].name] == \
        hashlib.sha256(paths["metrics"].read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Stage-2 root"):
        write_formal_metrics_artifacts(
            payload, tmp_path / "outside", policy_root=stage2_root,
            execution_provenance={},
        )


def test_formal_confirmation_rejects_tampered_nonphysical_baseline() -> None:
    batch = _batch()
    payload = build_formal_confirmation_payload(batch, _predictions(batch))
    data = confirmation_data_from_json_payload(payload)
    assert validate_development_baseline_selection(data) == "B4_ERM"

    tampered = dataclasses.replace(
        data, selected_nonphysical_baseline="B3_ERM"
    )
    with pytest.raises(ValueError, match="selected nonphysical baseline.*data"):
        validate_development_baseline_selection(tampered)


def confirmation_data_from_json_payload(payload: dict):
    """Round-trip through the real JSON loader without touching production."""
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "metrics.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return confirmation_data_from_json(path)

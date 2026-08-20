"""Build the locked formal-development input for confirmation statistics.

Five trained seeds are first aggregated as one ensemble.  Calibration remains
separate from development evaluation, and every endpoint retains exactly one
value per independent scenario.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .calibration import (
    CALIBRATOR_SCHEMA,
    MondrianCalibrator,
    ScenarioIdentity,
    conformal_bands,
    fit_mondrian_calibrator,
)
from .confirmation import METRICS_SCHEMA, REGISTERED_SEEDS, REQUIRED_METRICS
from .ensemble import aggregate_ensemble
from .evaluation import (
    TREATMENT_SPECS,
    EvaluationBatch,
    TreatmentPrediction,
    _validated_batch,
)
from .metrics import (
    event_energy_errors,
    scenario_normalized_interval_width,
    scenario_rmse,
    simultaneous_trajectory_coverage,
)
from .models import ARM_ARCHITECTURES
from .splits import FORMAL_STRATA, parse_formal_label


FORMAL_METRICS_SCHEMA = METRICS_SCHEMA
OOD_STRATA = tuple(value for value in FORMAL_STRATA if value != "id")
_PROVENANCE_FIELDS = (
    "data_sha256", "selection_data_sha256", "code_sha256", "normalizer_sha256"
)


def _digest(value: object, field: str) -> str:
    token = str(value).strip().lower()
    if len(token) != 64 or any(char not in "0123456789abcdef" for char in token):
        raise ValueError(f"{field} must be a SHA-256 digest")
    return token


def _combined_digest(values: tuple[str, ...], field: str) -> str:
    if len(values) != len(REGISTERED_SEEDS):
        raise ValueError(f"{field} must record exactly five ensemble members")
    canonical = tuple(_digest(value, field) for value in values)
    return hashlib.sha256("".join(canonical).encode("ascii")).hexdigest()


def _validate_formal_predictions(
    predictions: Mapping[str, TreatmentPrediction],
    *,
    expected_shape: tuple[int, int, int],
    batch: EvaluationBatch,
) -> dict[str, str]:
    if set(predictions) != set(TREATMENT_SPECS):
        raise ValueError(
            "formal evaluation requires exactly " + ", ".join(TREATMENT_SPECS)
        )
    shared: dict[str, str] = {}
    reference_scale: np.ndarray | None = None
    for name in TREATMENT_SPECS:
        treatment = predictions[name]
        arm, _ = TREATMENT_SPECS[name]
        if treatment.architecture != ARM_ARCHITECTURES[arm]:
            raise ValueError(f"{name} architecture does not match registered arm")
        members = np.asarray(treatment.member_predictions, dtype=np.float64)
        if members.shape != (len(REGISTERED_SEEDS), *expected_shape):
            raise ValueError(
                f"{name} formal predictions must have five members and shape "
                f"{expected_shape}"
            )
        if not np.isfinite(members).all():
            raise ValueError(f"{name} predictions must be finite")
        seeds = tuple(int(value) for value in treatment.seeds)
        if seeds != REGISTERED_SEEDS:
            raise ValueError(
                f"{name} must use registered ensemble seeds {REGISTERED_SEEDS}"
            )
        scale = np.asarray(treatment.output_scale, dtype=np.float64)
        if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError(f"{name} output_scale must be a positive finite 3-vector")
        if reference_scale is None:
            reference_scale = scale
        elif not np.array_equal(scale, reference_scale):
            raise ValueError("all treatments must use identical output normalization")
        for field in _PROVENANCE_FIELDS:
            digest = _digest(getattr(treatment, field), f"{name} {field}")
            if field in shared and shared[field] != digest:
                raise ValueError(
                    f"all treatments must use identical {field} provenance"
                )
            shared[field] = digest
        member_manifests = tuple(treatment.run_manifest_member_sha256)
        member_checkpoints = tuple(treatment.checkpoint_member_sha256)
        if _combined_digest(member_manifests, f"{name} manifest member hash") != \
                _digest(treatment.run_manifest_sha256, f"{name} manifest hash"):
            raise ValueError(f"{name} aggregate manifest hash is inconsistent")
        if _combined_digest(member_checkpoints, f"{name} checkpoint member hash") != \
                _digest(treatment.checkpoint_sha256, f"{name} checkpoint hash"):
            raise ValueError(f"{name} aggregate checkpoint hash is inconsistent")
    if shared["data_sha256"] != _digest(batch.all_data_sha256, "dataset_sha256"):
        raise ValueError("formal treatment data provenance does not match dataset")
    if shared["selection_data_sha256"] != _digest(
        batch.selection_data_sha256, "selection_data_sha256"
    ):
        raise ValueError("formal treatment selection provenance does not match dataset")
    return shared


def select_nonphysical_baseline(
    soc_rmse: Mapping[str, object], *, strata: object
) -> tuple[str, dict[str, float]]:
    """Select B3/B4 by the locked equal-stratum OOD SOC-RMSE rule."""
    if set(soc_rmse) != {"B3_ERM", "B4_ERM"}:
        raise ValueError("baseline candidates must be exactly B3_ERM and B4_ERM")
    labels = np.asarray(strata, dtype=object)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("strata must contain one label per development scenario")
    labels = np.asarray([str(value).strip() for value in labels], dtype=object)
    if any(not np.any(labels == stratum) for stratum in OOD_STRATA):
        raise ValueError("every OOD stratum is required for baseline selection")
    scores: dict[str, float] = {}
    for name in ("B3_ERM", "B4_ERM"):
        values = np.asarray(soc_rmse[name], dtype=np.float64)
        if values.shape != labels.shape or not np.isfinite(values).all() \
                or np.any(values < 0):
            raise ValueError(f"{name} SOC RMSE must be finite per scenario")
        scores[name] = float(np.mean([
            np.mean(values[labels == stratum]) for stratum in OOD_STRATA
        ]))
    selected = min(scores, key=lambda name: (scores[name], name))
    return selected, scores


def _canonical_object_sha256(value: object) -> str:
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")).hexdigest()


def _calibrator_record(calibrator: MondrianCalibrator) -> dict[str, Any]:
    """Serialize every reusable calibrator value, then content-address it."""
    record: dict[str, Any] = {
        "schema": calibrator.schema,
        "alpha": calibrator.alpha,
        "epsilon": calibrator.epsilon,
        "quantiles": {
            key: np.asarray(calibrator.quantiles[key], dtype=np.float64).tolist()
            for key in sorted(calibrator.quantiles)
        },
        "counts": {key: int(value) for key, value in calibrator.counts.items()},
        "calibration_ids": [int(value) for value in calibrator.calibration_ids],
        "calibration_design_sha256": calibrator.calibration_design_sha256,
        "calibration_ids_sha256": calibrator.calibration_ids_sha256,
        "calibration_identities_sha256": calibrator.calibration_identities_sha256,
        "calibration_identities": [
            {"design_sha256": value.design_sha256, "sid": int(value.sid)}
            for value in calibrator.calibration_identities
        ],
        "calibration_payload_sha256": calibrator.calibration_payload_sha256,
        "noncalibration_ids_sha256": calibrator.noncalibration_ids_sha256,
        "noncalibration_identities_sha256":
            calibrator.noncalibration_identities_sha256,
    }
    record["canonical_sha256"] = _canonical_object_sha256(record)
    return record


def calibrator_from_record(record: Mapping[str, Any]) -> MondrianCalibrator:
    """Restore an authenticated canonical calibrator without any refitting."""
    value = copy.deepcopy(dict(record))
    recorded_canonical = _digest(
        value.pop("canonical_sha256", None), "calibrator canonical_sha256"
    )
    if _canonical_object_sha256(value) != recorded_canonical:
        raise ValueError("calibrator canonical SHA-256 does not match its contents")
    if value.get("schema") != CALIBRATOR_SCHEMA:
        raise ValueError("calibrator record has the wrong schema")
    if value.get("alpha") != 0.10 or value.get("epsilon") != 1.0e-6:
        raise ValueError("calibrator record has the wrong registered policy")
    expected_strata = {"id", "grid", "load", "storage", "compound"}
    quantiles_raw = value.get("quantiles")
    counts_raw = value.get("counts")
    if not isinstance(quantiles_raw, dict) or set(quantiles_raw) != expected_strata:
        raise ValueError("calibrator record requires five stratum quantiles")
    if not isinstance(counts_raw, dict) or counts_raw != {
        key: 50 for key in expected_strata
    }:
        raise ValueError("calibrator record requires 50 calibration scenarios/stratum")
    quantiles: dict[str, np.ndarray] = {}
    for stratum in expected_strata:
        array = np.asarray(quantiles_raw[stratum], dtype=np.float64)
        if array.shape != (3,) or not np.isfinite(array).all() or np.any(array < 0):
            raise ValueError("calibrator quantiles must be finite non-negative 3-vectors")
        array.setflags(write=False)
        quantiles[stratum] = array
    raw_ids = value.get("calibration_ids")
    if not isinstance(raw_ids, list) or len(raw_ids) != 250:
        raise ValueError("calibrator record requires all 250 calibration IDs")
    ids = tuple(int(item) for item in raw_ids)
    if any(item <= 0 for item in ids) or len(set(ids)) != 250:
        raise ValueError("calibrator calibration IDs must be unique positive integers")
    ids_sha256 = hashlib.sha256(json.dumps(
        list(ids), separators=(",", ":")
    ).encode("ascii")).hexdigest()
    if ids_sha256 != _digest(
        value.get("calibration_ids_sha256"), "calibration IDs SHA-256"
    ):
        raise ValueError("calibrator calibration IDs SHA-256 is inconsistent")
    raw_identities = value.get("calibration_identities")
    if not isinstance(raw_identities, list) or len(raw_identities) != 250:
        raise ValueError("calibrator record requires all 250 calibration identities")
    try:
        identities = tuple(
            ScenarioIdentity(item["design_sha256"], item["sid"])
            for item in raw_identities
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("calibrator identities are malformed") from exc
    design = _digest(
        value.get("calibration_design_sha256"), "calibration design SHA-256"
    )
    if tuple(identity.sid for identity in identities) != ids \
            or any(identity.design_sha256 != design for identity in identities) \
            or len(set(identities)) != 250:
        raise ValueError("calibrator IDs and design identities are inconsistent")
    identities_payload = [
        {"design_sha256": item.design_sha256, "sid": item.sid}
        for item in sorted(identities)
    ]
    identities_sha256 = hashlib.sha256(json.dumps(
        identities_payload, sort_keys=True, separators=(",", ":")
    ).encode("ascii")).hexdigest()
    if identities_sha256 != _digest(
        value.get("calibration_identities_sha256"),
        "calibration identities SHA-256",
    ):
        raise ValueError("calibrator calibration identities SHA-256 is inconsistent")
    calibrator = MondrianCalibrator(
        schema=CALIBRATOR_SCHEMA,
        alpha=0.10,
        epsilon=1.0e-6,
        quantiles=quantiles,
        counts={key: 50 for key in expected_strata},
        calibration_ids=ids,
        calibration_ids_sha256=ids_sha256,
        calibration_payload_sha256=_digest(
            value.get("calibration_payload_sha256"), "calibration payload SHA-256"
        ),
        noncalibration_ids_sha256=_digest(
            value.get("noncalibration_ids_sha256"),
            "non-calibration IDs SHA-256",
        ),
        calibration_design_sha256=design,
        calibration_identities=identities,
        calibration_identities_sha256=identities_sha256,
        noncalibration_identities_sha256=_digest(
            value.get("noncalibration_identities_sha256"),
            "non-calibration identities SHA-256",
        ),
    )
    if _calibrator_record(calibrator) != record:
        raise ValueError("calibrator record is not canonical")
    return calibrator


def build_formal_confirmation_payload(
    batch: EvaluationBatch,
    predictions: Mapping[str, TreatmentPrediction],
) -> dict[str, Any]:
    """Convert four five-member treatments into formal scenario endpoints."""
    ids, configs, labels, truth = _validated_batch(batch)
    shared = _validate_formal_predictions(
        predictions, expected_shape=truth.shape, batch=batch
    )
    if batch.time_s is None or batch.event is None or batch.context is None:
        raise ValueError("formal metrics require time, event and context arrays")
    time = np.asarray(batch.time_s, dtype=np.float64)
    event = np.asarray(batch.event, dtype=np.float64)
    context = np.asarray(batch.context, dtype=np.float64)
    if time.shape != truth.shape[:2] or event.shape != (truth.shape[0], 6) \
            or context.shape != (truth.shape[0], 5):
        raise ValueError("formal time/event/context shapes do not match trajectories")

    calib_mask = np.asarray([str(value).startswith("calib_") for value in labels])
    dev_mask = np.asarray([str(value).startswith("dev_") for value in labels])
    dev_strata = np.asarray([
        parse_formal_label(str(value)).stratum for value in labels[dev_mask]
    ], dtype=object)
    external_identities = {
        role: [
            ScenarioIdentity(batch.design_sha256, int(value)) for value in values
        ]
        for role, values in batch.noncalibration_ids.items()
    }
    treatment_payloads: dict[str, Any] = {}
    calibration_records: dict[str, Any] = {}
    candidate_soc: dict[str, np.ndarray] = {}
    for name in TREATMENT_SPECS:
        treatment = predictions[name]
        moments = aggregate_ensemble(treatment.member_predictions)
        calibrator = fit_mondrian_calibrator(
            truth[calib_mask],
            moments.mean[calib_mask],
            moments.epistemic_std[calib_mask],
            scenario_identities=[
                ScenarioIdentity(batch.design_sha256, int(value))
                for value in ids[calib_mask]
            ],
            calibration_design_sha256=batch.design_sha256,
            split_labels=labels[calib_mask],
            alpha=0.10,
            noncalibration_identities=external_identities,
        )
        calibration_records[name] = _calibrator_record(calibrator)
        mean = moments.mean[dev_mask]
        lower, upper = conformal_bands(
            mean,
            moments.epistemic_std[dev_mask],
            strata=dev_strata,
            calibrator=calibrator,
        )
        rmse = scenario_rmse(truth[dev_mask], mean)
        energy = event_energy_errors(
            truth[dev_mask], mean,
            time_s=time[dev_mask], event=event[dev_mask], context=context[dev_mask],
        )
        coverage = simultaneous_trajectory_coverage(
            truth[dev_mask], lower, upper
        ).per_scenario_output[:, 2]
        width = scenario_normalized_interval_width(
            lower, upper, normalization_scale=treatment.output_scale
        )[:, 2]
        metric_arrays: dict[str, np.ndarray] = {
            "soc_rmse": rmse[:, 2],
            "v_pu_rmse": rmse[:, 0],
            "v_dc_rmse": rmse[:, 1],
            "event_energy_absolute_error": energy.absolute_j,
            "soc_simultaneous_covered": coverage,
            "soc_normalized_width": width,
        }
        if set(metric_arrays) != set(REQUIRED_METRICS):
            raise AssertionError("formal metric implementation drift")
        candidate_soc[name] = metric_arrays["soc_rmse"]
        treatment_payloads[name] = {
            "treatment": name,
            "scenario_ids": [int(value) for value in ids[dev_mask]],
            "config_ids": [int(value) for value in configs[dev_mask]],
            "strata": [str(value) for value in dev_strata],
            "ensemble_seeds": list(REGISTERED_SEEDS),
            "metrics": {
                metric: np.asarray(values).tolist()
                for metric, values in metric_arrays.items()
            },
            "run_manifest_sha256": treatment.run_manifest_sha256,
            "checkpoint_sha256": treatment.checkpoint_sha256,
            "run_manifest_member_sha256":
                list(treatment.run_manifest_member_sha256),
            "checkpoint_member_sha256":
                list(treatment.checkpoint_member_sha256),
        }
    selected, selection_scores = select_nonphysical_baseline(
        {name: candidate_soc[name] for name in ("B3_ERM", "B4_ERM")},
        strata=dev_strata,
    )
    return {
        "schema": FORMAL_METRICS_SCHEMA,
        "phase": "formal",
        "analysis_unit": "scenario",
        "seed_aggregation": "five-member-ensemble-before-scenario-metrics",
        "time_aggregation": "full-trajectory-before-inference",
        "selected_nonphysical_baseline": selected,
        "baseline_selection": {
            "rule": "minimum-equal-weighted-four-ood-strata-soc-rmse",
            "candidate_scores": selection_scores,
            "tie_break": "lexicographic-treatment-name",
            "uses_calibration_data": False,
            "uses_final_data": False,
        },
        "metric_units": {
            "soc_rmse": "SOC percentage points",
            "v_pu_rmse": "per unit",
            "v_dc_rmse": "V",
            "event_energy_absolute_error": "J",
            "soc_simultaneous_covered": "boolean whole trajectory",
            "soc_normalized_width": "train-output-scale units",
        },
        "treatments": treatment_payloads,
        "provenance": {
            "dataset_sha256": batch.all_data_sha256,
            "selection_data_sha256": batch.selection_data_sha256,
            "design_sha256": batch.design_sha256,
            "code_sha256": shared["code_sha256"],
            "normalizer_sha256": shared["normalizer_sha256"],
            "calibrators": calibration_records,
        },
    }


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    return (json.dumps(
        value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
    ) + "\n").encode("utf-8")


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def write_formal_metrics_artifacts(
    payload: Mapping[str, Any],
    output_dir: str | Path,
    *,
    policy_root: str | Path,
    execution_provenance: Mapping[str, Any],
) -> dict[str, Path]:
    """Atomically write confirmation input and its external content hash."""
    root = Path(policy_root).resolve()
    output = Path(output_dir).resolve()
    try:
        output.relative_to(root)
    except ValueError as exc:
        raise ValueError("formal metric output must remain inside the Stage-2 root") from exc
    artifact = copy.deepcopy(dict(payload))
    if artifact.get("schema") != FORMAL_METRICS_SCHEMA \
            or artifact.get("phase") != "formal":
        raise ValueError("formal metric payload has the wrong schema or phase")
    provenance = artifact.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("formal metric payload is missing provenance")
    provenance["execution"] = copy.deepcopy(dict(execution_provenance))
    metrics_path = output / "formal_scenario_metrics.json"
    _atomic_bytes(metrics_path, _json_bytes(artifact))
    hashes = {
        "schema": "stage2-formal-metrics-evidence-v1",
        "sha256": {
            metrics_path.name: hashlib.sha256(metrics_path.read_bytes()).hexdigest()
        },
        "size_bytes": {metrics_path.name: metrics_path.stat().st_size},
    }
    hashes_path = output / "formal_scenario_metrics_hashes.json"
    _atomic_bytes(hashes_path, _json_bytes(hashes))
    return {"metrics": metrics_path, "hashes": hashes_path}

"""One-shot, method-locked blind-final inference and scenario metrics.

The public entry points accept paths only.  They authenticate every input from
the Stage-2 tree and never accept precomputed predictions, calibrators or
verifier callbacks.  Small pure helpers remain separately testable.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .blind_final import (
    FINAL_ROW_COUNT,
    FORMAL_MODEL_SHA256,
    STRATA,
)
from .calibration import MondrianCalibrator, conformal_bands
from .confirmation import METRICS_SCHEMA, REGISTERED_SEEDS, REQUIRED_METRICS
from .data import Normalizer, Scenario, load_dataset
from .ensemble import aggregate_ensemble, load_checkpoint_ensemble, predict_ensemble
from .evaluation import TREATMENT_SPECS, TreatmentPrediction, batch_from_scenarios
from .formal_evaluation import (
    _calibrator_record,
    build_formal_confirmation_payload,
    calibrator_from_record,
)
from .lock import verify_method_lock
from .metrics import (
    event_energy_errors,
    scenario_normalized_interval_width,
    scenario_rmse,
    simultaneous_trajectory_coverage,
)
from .models import ARM_ARCHITECTURES
from .suite import planned_runs
from .train import RequiredDataReport, _data_sha256


FINAL_REPORT_SCHEMA = "stage2-dataset-report-v1"
FINAL_METADATA_SCHEMA = "stage2-blind-final-design-v1"
ANALYSIS_CLAIM_SCHEMA = "stage2-blind-final-analysis-claim-v1"
ANALYSIS_RECEIPT_SCHEMA = "stage2-blind-final-analysis-receipt-v1"
FINAL_OUTPUT_RELATIVE = Path("results/final/final_scenario_metrics.json")
FINAL_ANALYSIS_CLAIM_RELATIVE = Path("results/final/final_analysis_claim.json")
FINAL_ANALYSIS_RECEIPT_RELATIVE = Path(
    "results/final/final_analysis_publish_receipt.json"
)
FINAL_DATA_RELATIVE = Path("data/final_test")
FINAL_LOCK_RELATIVE = Path("results/method_lock.json")
FINAL_BOOTSTRAP_SEED = 20260812
FINAL_BOOTSTRAP_RESAMPLES = 10_000
_PRODUCTION_STAGE2_ROOT = Path(__file__).resolve().parents[3]
FINAL_REPORT_PROFILE_CONTRACT = {
    "profile": "final",
    "required_success_count": 250,
    "required_failure_count": 0,
    "required_problem_count": 0,
    "required_count_per_stratum": 50,
    "independent_config_count": 250,
    "independent_event_count": 250,
    "design_metadata_verified": True,
    "generation_claim_verified": True,
    "method_lock_verified": True,
}


@dataclass(frozen=True)
class FinalBatch:
    scenario_ids: np.ndarray
    config_ids: np.ndarray
    event_ids: np.ndarray
    strata: np.ndarray
    truth: np.ndarray
    time_s: np.ndarray
    event: np.ndarray
    context: np.ndarray
    design_sha256: str
    data_sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _digest(value: object, field: str) -> str:
    token = str(value).strip().lower()
    if len(token) != 64 or any(char not in "0123456789abcdef" for char in token):
        raise ValueError(f"{field} must be a SHA-256 digest")
    return token


def _utc_timestamp(value: object, field: str) -> str:
    token = str(value)
    try:
        parsed = datetime.fromisoformat(token)
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError(f"{field} must be an explicit UTC timestamp")
    return token


def _json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid or missing JSON artifact {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"JSON artifact must contain an object: {path}")
    return value


def _inside(path: Path, root: Path, field: str) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"{field} must remain inside the locked Stage-2 root") from exc
    return resolved


def _record(path: Path, root: Path) -> dict[str, Any]:
    actual = _inside(path, root, "artifact")
    if not actual.is_file():
        raise ValueError(f"required artifact is missing: {actual}")
    return {
        "path": actual.relative_to(root).as_posix(),
        "sha256": _sha256(actual),
        "size_bytes": actual.stat().st_size,
    }


def _atomic_json(path: Path, payload: Mapping[str, Any], *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        with path.open("xb") as handle:
            handle.write(json.dumps(
                payload, ensure_ascii=False, sort_keys=True, indent=2,
                allow_nan=False,
            ).encode("utf-8") + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        return
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(json.dumps(
                payload, ensure_ascii=False, sort_keys=True, indent=2,
                allow_nan=False,
            ).encode("utf-8") + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _validate_final_batch(batch: FinalBatch) -> tuple[np.ndarray, ...]:
    truth = np.asarray(batch.truth, dtype=np.float64)
    if truth.ndim != 3 or truth.shape[0] != FINAL_ROW_COUNT or truth.shape[2] != 3 \
            or not np.isfinite(truth).all():
        raise ValueError("final truth must contain exactly 250 finite trajectories")
    n, n_time, _ = truth.shape
    values: list[np.ndarray] = []
    for field in ("scenario_ids", "config_ids", "event_ids"):
        raw = np.asarray(getattr(batch, field))
        if raw.shape != (n,):
            raise ValueError(f"final {field} must contain exactly 250 values")
        converted: list[int] = []
        for item in raw.tolist():
            if isinstance(item, bool):
                raise ValueError(f"final {field} must be positive integers")
            numeric = float(item)
            if not math.isfinite(numeric) or int(numeric) != numeric or numeric <= 0:
                raise ValueError(f"final {field} must be positive integers")
            converted.append(int(numeric))
        array = np.asarray(converted, dtype=np.int64)
        if len(set(array.tolist())) != n:
            raise ValueError(f"final requires 250 independent unique {field}")
        values.append(array)
    if not (np.array_equal(values[0], values[1]) and np.array_equal(values[0], values[2])):
        raise ValueError("final scenario/config/event identities must be exactly paired")
    labels = np.asarray([str(value).strip() for value in batch.strata], dtype=object)
    if labels.shape != (n,) or any(value not in STRATA for value in labels):
        raise ValueError("final strata must be id/grid/load/storage/compound")
    counts = {stratum: int(np.count_nonzero(labels == stratum)) for stratum in STRATA}
    if counts != {stratum: 50 for stratum in STRATA}:
        raise ValueError(f"final requires exactly 50 scenarios per stratum: {counts}")
    time = np.asarray(batch.time_s, dtype=np.float64)
    event = np.asarray(batch.event, dtype=np.float64)
    context = np.asarray(batch.context, dtype=np.float64)
    if time.shape != (n, n_time) or event.shape != (n, 6) or context.shape != (n, 5) \
            or not all(np.isfinite(value).all() for value in (time, event, context)) \
            or np.any(np.diff(time, axis=1) <= 0):
        raise ValueError("final trajectory time/event/context arrays are invalid")
    for field in ("design_sha256", "data_sha256"):
        _digest(getattr(batch, field), f"final {field}")
    return values[0], values[1], labels, truth, time, event, context


def _calibration_semantic_record(calibrator: MondrianCalibrator) -> dict[str, Any]:
    return _calibrator_record(calibrator)


def _validate_predictions(
    predictions: Mapping[str, TreatmentPrediction], shape: tuple[int, int, int]
) -> dict[str, str]:
    if set(predictions) != set(TREATMENT_SPECS):
        raise ValueError("final predictions require exactly the four primary treatments")
    shared: dict[str, str] = {}
    shared_scale: np.ndarray | None = None
    for name, (arm, _) in TREATMENT_SPECS.items():
        treatment = predictions[name]
        if treatment.architecture != ARM_ARCHITECTURES[arm]:
            raise ValueError(f"{name} architecture differs from the registered arm")
        members = np.asarray(treatment.member_predictions, dtype=np.float64)
        if members.shape != (5, *shape) or not np.isfinite(members).all():
            raise ValueError(f"{name} final prediction must contain five finite members")
        if tuple(int(value) for value in treatment.seeds) != REGISTERED_SEEDS:
            raise ValueError(f"{name} must use the registered five seeds")
        scale = np.asarray(treatment.output_scale, dtype=np.float64)
        if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError(f"{name} output scale is invalid")
        if shared_scale is None:
            shared_scale = scale
        elif not np.array_equal(scale, shared_scale):
            raise ValueError("all treatments must share one locked normalizer")
        for field in (
            "normalizer_sha256", "data_sha256", "selection_data_sha256",
            "code_sha256",
        ):
            digest = _digest(getattr(treatment, field), f"{name} {field}")
            if field in shared and shared[field] != digest:
                raise ValueError(f"all treatments must share locked {field}")
            shared[field] = digest
        for label, aggregate, members_raw in (
            ("manifest", treatment.run_manifest_sha256,
             treatment.run_manifest_member_sha256),
            ("checkpoint", treatment.checkpoint_sha256,
             treatment.checkpoint_member_sha256),
        ):
            members_hash = tuple(_digest(value, f"{name} {label} member")
                                 for value in members_raw)
            if len(members_hash) != 5 or hashlib.sha256(
                "".join(members_hash).encode("ascii")
            ).hexdigest() != _digest(aggregate, f"{name} aggregate {label}"):
                raise ValueError(f"{name} {label} provenance is not canonical")
    return shared


def _build_final_payload(
    batch: FinalBatch,
    predictions: Mapping[str, TreatmentPrediction],
    calibrators: Mapping[str, MondrianCalibrator],
    *,
    locked_baseline: str,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Pure endpoint computation; calibrators are applied, never refitted."""
    ids, configs, labels, truth, time, event, context = _validate_final_batch(batch)
    if locked_baseline not in {"B3_ERM", "B4_ERM"}:
        raise ValueError("locked baseline must be B3_ERM or B4_ERM")
    shared = _validate_predictions(predictions, truth.shape)
    if set(calibrators) != set(TREATMENT_SPECS):
        raise ValueError("final metrics require one frozen calibrator per treatment")
    required_provenance = {
        "method_lock", "formal_metrics", "development", "final_dataset",
        "formal_model", "execution",
    }
    if set(provenance) != required_provenance:
        raise ValueError("final provenance is incomplete or contains unregistered fields")
    treatment_payloads: dict[str, Any] = {}
    calibration_records: dict[str, Any] = {}
    for name in TREATMENT_SPECS:
        treatment = predictions[name]
        calibrator = calibrators[name]
        record = _calibration_semantic_record(calibrator)
        # Round-trip verification ensures every provided value is reusable.
        calibrator_from_record(record)
        calibration_records[name] = record
        moments = aggregate_ensemble(treatment.member_predictions)
        lower, upper = conformal_bands(
            moments.mean, moments.epistemic_std, strata=labels,
            calibrator=calibrator,
        )
        rmse = scenario_rmse(truth, moments.mean)
        energy = event_energy_errors(
            truth, moments.mean, time_s=time, event=event, context=context,
        )
        covered = simultaneous_trajectory_coverage(
            truth, lower, upper
        ).per_scenario_output[:, 2]
        width = scenario_normalized_interval_width(
            lower, upper, normalization_scale=treatment.output_scale,
        )[:, 2]
        metric_arrays = {
            "soc_rmse": rmse[:, 2],
            "v_pu_rmse": rmse[:, 0],
            "v_dc_rmse": rmse[:, 1],
            "event_energy_absolute_error": energy.absolute_j,
            "soc_simultaneous_covered": covered,
            "soc_normalized_width": width,
        }
        if set(metric_arrays) != set(REQUIRED_METRICS):
            raise AssertionError("final metric implementation drift")
        treatment_payloads[name] = {
            "treatment": name,
            "scenario_ids": [int(value) for value in ids],
            "config_ids": [int(value) for value in configs],
            "strata": [str(value) for value in labels],
            "ensemble_seeds": list(REGISTERED_SEEDS),
            "metrics": {
                metric: np.asarray(values).tolist()
                for metric, values in metric_arrays.items()
            },
            "run_manifest_sha256": treatment.run_manifest_sha256,
            "checkpoint_sha256": treatment.checkpoint_sha256,
            "run_manifest_member_sha256": list(
                treatment.run_manifest_member_sha256
            ),
            "checkpoint_member_sha256": list(treatment.checkpoint_member_sha256),
        }
    final_provenance = copy.deepcopy(dict(provenance))
    final_provenance["training"] = {
        "data_sha256": shared["data_sha256"],
        "selection_data_sha256": shared["selection_data_sha256"],
        "code_sha256": shared["code_sha256"],
        "normalizer_sha256": shared["normalizer_sha256"],
    }
    final_provenance["calibration"] = {
        "fitted_on": "locked-development-calibration-only",
        "final_recalibration": False,
        "calibrators": calibration_records,
        "canonical_sha256": _canonical_sha256(calibration_records),
    }
    return {
        "schema": METRICS_SCHEMA,
        "phase": "final",
        "analysis_unit": "scenario",
        "seed_aggregation": "five-member-ensemble-before-scenario-metrics",
        "time_aggregation": "full-trajectory-before-inference",
        "selected_nonphysical_baseline": locked_baseline,
        "baseline_selection": {
            "source": "method-lock-development-only",
            "uses_calibration_data": False,
            "uses_final_data": False,
            "reselection_forbidden": True,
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
        "provenance": final_provenance,
    }


def _final_batch_from_scenarios(scenarios: Sequence[Scenario]) -> FinalBatch:
    rows = sorted(scenarios, key=lambda value: value.sid)
    if not rows:
        raise ValueError("final dataset is empty")
    design_hashes = {
        str(row.meta.get("scenario_csv_sha256", "")).strip().lower()
        for row in rows
    }
    if len(design_hashes) != 1:
        raise ValueError("final dataset must share one design SHA-256")
    labels: list[str] = []
    for row in rows:
        token = str(row.split)
        if not token.startswith("final_") or token[6:] not in STRATA:
            raise ValueError("final dataset split labels must be final_<stratum>")
        labels.append(token[6:])
    return FinalBatch(
        scenario_ids=np.asarray([row.sid for row in rows]),
        config_ids=np.asarray([row.config_id for row in rows]),
        event_ids=np.asarray([row.event_id for row in rows]),
        strata=np.asarray(labels, dtype=object),
        truth=np.stack([row.y for row in rows]),
        time_s=np.stack([row.t for row in rows]),
        event=np.stack([row.theta_event for row in rows]),
        context=np.stack([row.plant_context for row in rows]),
        design_sha256=next(iter(design_hashes)),
        data_sha256=_data_sha256(rows),
    )


def _manifest_and_normalizer(run_dir: Path) -> tuple[dict[str, Any], Normalizer]:
    manifest = _json(run_dir / "run_manifest.json")
    raw = manifest.get("normalizer")
    if not isinstance(raw, dict) or raw.get("fit_roles") != ["id_train"]:
        raise ValueError(f"formal run {run_dir} lacks a train-only normalizer")
    normalizer = Normalizer.from_dict({
        key: value for key, value in raw.items() if key != "fit_roles"
    })
    return manifest, normalizer


def _predict_locked_treatment(
    run_dirs: Sequence[Path], final: FinalBatch, *, arm: str, objective: str,
) -> TreatmentPrediction:
    manifests: list[dict[str, Any]] = []
    normalizers: list[Normalizer] = []
    manifest_hashes: list[str] = []
    checkpoint_hashes: list[str] = []
    shared: dict[str, str] = {}
    seeds: list[int] = []
    for run_dir in run_dirs:
        manifest, normalizer = _manifest_and_normalizer(run_dir)
        manifests.append(manifest)
        normalizers.append(normalizer)
        if manifest.get("phase") != "formal" or manifest.get("model_arm") != arm \
                or manifest.get("risk_objective") != objective \
                or manifest.get("architecture") != ARM_ARCHITECTURES[arm]:
            raise ValueError("formal run treatment identity mismatch")
        seed_map = manifest.get("seeds")
        if not isinstance(seed_map, dict) or isinstance(seed_map.get("init"), bool) \
                or not isinstance(seed_map.get("init"), int):
            raise ValueError("formal run has no integer initialization seed")
        seeds.append(int(seed_map["init"]))
        hashes = manifest.get("hashes")
        if not isinstance(hashes, dict):
            raise ValueError("formal run is missing hashes")
        for field in (
            "data_sha256", "selection_data_sha256", "code_sha256",
            "normalizer_sha256",
        ):
            digest = _digest(hashes.get(field), f"formal run {field}")
            if field in shared and shared[field] != digest:
                raise ValueError(f"formal run members disagree on {field}")
            shared[field] = digest
        manifest_hashes.append(_sha256(run_dir / "run_manifest.json"))
        checkpoint_hashes.append(_sha256(run_dir / "best.pt"))
    if tuple(seeds) != REGISTERED_SEEDS:
        raise ValueError("formal treatment run order must match registered seeds")
    normalizer_payloads = [
        _canonical_bytes(value.to_dict()) for value in normalizers
    ]
    if any(value != normalizer_payloads[0] for value in normalizer_payloads[1:]):
        raise ValueError("formal treatment members use different normalizers")
    if hashlib.sha256(normalizer_payloads[0]).hexdigest() != \
            shared["normalizer_sha256"]:
        raise ValueError("formal treatment normalizer hash mismatch")
    ensemble = load_checkpoint_ensemble(
        [path / "best.pt" for path in run_dirs],
        expected_architecture=arm,
        map_location="cpu",
    )
    if ensemble.seeds != REGISTERED_SEEDS or not ensemble.training_contract_sha256:
        raise ValueError("formal ensemble checkpoint contract mismatch")
    normalizer = normalizers[0]
    inference = predict_ensemble(
        ensemble,
        time_s=final.time_s,
        event_norm=normalizer.transform_event(final.event),
        context_norm=normalizer.transform_context(final.context),
        device="cpu",
    )
    return TreatmentPrediction(
        member_predictions=normalizer.inverse_output(inference.member_predictions),
        seeds=REGISTERED_SEEDS,
        architecture=ensemble.architecture,
        output_scale=normalizer.output_scale.copy(),
        normalizer_sha256=shared["normalizer_sha256"],
        data_sha256=shared["data_sha256"],
        selection_data_sha256=shared["selection_data_sha256"],
        code_sha256=shared["code_sha256"],
        run_manifest_sha256=hashlib.sha256(
            "".join(manifest_hashes).encode("ascii")
        ).hexdigest(),
        checkpoint_sha256=hashlib.sha256(
            "".join(checkpoint_hashes).encode("ascii")
        ).hexdigest(),
        run_manifest_member_sha256=tuple(manifest_hashes),
        checkpoint_member_sha256=tuple(checkpoint_hashes),
    )


def _require_report(
    path: Path,
    design_hash: str,
    *,
    metadata_sha256: str,
    generation_claim_sha256: str,
    seed_commit_sha256: str,
    publish_receipt_sha256: str,
    method_lock_sha256: str,
) -> dict[str, Any]:
    report = RequiredDataReport(
        path=path,
        expected_schema=FINAL_REPORT_SCHEMA,
        expected_success_count=FINAL_ROW_COUNT,
    ).verify()
    if _digest(report.get("scenario_csv_sha256"), "final report design hash") != \
            design_hash:
        raise ValueError("final report scenario CSV hash mismatch")
    if _digest(report.get("expected_model_sha256"), "final report model hash") != \
            FORMAL_MODEL_SHA256:
        raise ValueError("final report formal model hash mismatch")
    expected_strata = {f"final_{stratum}" for stratum in STRATA}
    strata = report.get("strata")
    if not isinstance(strata, dict) or set(strata) != expected_strata:
        raise ValueError("final report must contain exactly five final strata")
    for value in strata.values():
        if not isinstance(value, dict) or value.get("design_count") != 50 \
                or value.get("success_count") != 50 \
                or value.get("failure_count") != 0:
            raise ValueError("final report requires 50/50 successes in every stratum")
    # MATLAB final-profile contract: the verifier must explicitly record these
    # fields.  Python refuses analysis until the MATLAB implementation supplies
    # them, preventing accidental use of the generic/development profile.
    expected_contract = {
        **FINAL_REPORT_PROFILE_CONTRACT,
        "final_design_metadata_sha256": metadata_sha256,
        "generation_claim_sha256": generation_claim_sha256,
        "seed_commit_sha256": seed_commit_sha256,
        "publish_receipt_sha256": publish_receipt_sha256,
        "method_lock_artifact_sha256": method_lock_sha256,
        "formal_model_sha256": FORMAL_MODEL_SHA256,
    }
    contract = report.get("final_profile_contract")
    if contract != expected_contract:
        raise ValueError("final report lacks the exact MATLAB final-profile contract")
    return report


def _verify_final_package(root: Path, lock: Mapping[str, Any]) -> tuple[
    FinalBatch, dict[str, Any]
]:
    final_dir = root / FINAL_DATA_RELATIVE
    design = final_dir / "final_scenarios.csv"
    metadata_path = final_dir / "final_design_metadata.json"
    report_path = final_dir / "final_report.json"
    metadata = _json(metadata_path)
    from .blind_final import verify_published_blind_final as verify_blind
    blind_audit = verify_blind(pre_simulation=False)
    if blind_audit.get("schema") != \
            "stage2-blind-final-published-verification-v1" \
            or blind_audit.get("status") != "published" \
            or blind_audit.get("simulation_inventory_verified") is not True:
        raise ValueError("post-simulation blind-final verification failed")
    design_hash = _sha256(design)
    lock_hash = _digest(lock.get("artifact_sha256"), "method lock artifact hash")
    locked_baseline = str(lock.get("policy", {}).get(
        "selected_nonphysical_baseline", ""
    ))
    locked_proposed = str(lock.get("policy", {}).get("proposed_treatment", ""))
    proposed_runs = sorted(
        (
            (int(item["init_seed"]), item["best_checkpoint"]["sha256"])
            for item in lock.get("formal_runs", ())
            if isinstance(item, dict) and item.get("arm") == "M"
            and item.get("objective") == "group_dro"
        ),
        key=lambda value: value[0],
    )
    proposed_checkpoint_hashes = [
        _digest(value, "locked proposed checkpoint")
        for _, value in proposed_runs
    ]
    if [seed for seed, _ in proposed_runs] != list(REGISTERED_SEEDS):
        raise ValueError("method lock lacks the registered proposed five-seed ensemble")
    if metadata.get("schema") != FINAL_METADATA_SCHEMA \
            or metadata.get("row_count") != FINAL_ROW_COUNT \
            or metadata.get("split_counts") != {
                f"final_{stratum}": 50 for stratum in STRATA
            } \
            or metadata.get("unique_config_count") != 250 \
            or metadata.get("unique_event_count") != 250 \
            or metadata.get("no_performance_filtering") is not True \
            or metadata.get("proposed_treatment") != locked_proposed \
            or metadata.get("selected_nonphysical_baseline") != locked_baseline \
            or metadata.get("proposed_checkpoint_sha256") != \
            proposed_checkpoint_hashes \
            or metadata.get("formal_system_voltage_v") != 10_000 \
            or metadata.get("system_frequency_hz") != 50:
        raise ValueError("final design metadata does not satisfy the locked design")
    if _digest(metadata.get("scenario_csv_sha256"), "metadata design hash") != design_hash \
            or _digest(metadata.get("method_lock_sha256"), "metadata lock hash") != lock_hash \
            or _digest(metadata.get("formal_model_sha256"), "metadata model hash") != \
            FORMAL_MODEL_SHA256:
        raise ValueError("final design metadata hash provenance mismatch")
    if _digest(blind_audit.get("scenario_csv_sha256"),
               "published blind-final design") != design_hash \
            or _digest(blind_audit.get("metadata_sha256"),
                       "published blind-final metadata") != _sha256(metadata_path):
        raise ValueError("published blind-final hashes differ from the final design")
    generation_hash = _digest(
        blind_audit.get("generation_claim_sha256"), "generation claim hash"
    )
    seed_hash = _digest(
        blind_audit.get("seed_commit_sha256"), "seed commit hash"
    )
    publish_hash = _digest(
        blind_audit.get("publish_receipt_sha256"), "publish receipt hash"
    )
    report = _require_report(
        report_path,
        design_hash,
        metadata_sha256=_sha256(metadata_path),
        generation_claim_sha256=generation_hash,
        seed_commit_sha256=seed_hash,
        publish_receipt_sha256=publish_hash,
        method_lock_sha256=lock_hash,
    )
    scenarios = load_dataset(
        final_dir, expected_csv_sha256=design_hash, strict=True,
    )
    batch = _final_batch_from_scenarios(scenarios)
    _validate_final_batch(batch)
    records = {
        "design": _record(design, root),
        "metadata": _record(metadata_path, root),
        "blind_audit": {
            "schema": blind_audit["schema"],
            "claim_id": str(blind_audit["claim_id"]),
            "generation_claim_sha256": generation_hash,
            "seed_commit_sha256": seed_hash,
            "publish_receipt_sha256": publish_hash,
            "simulation_inventory_verified": True,
        },
        "report": _record(report_path, root),
        "index": _record(final_dir / "index.csv", root),
        "inventory_sha256": _canonical_sha256([
            _record(row.path, root) for row in sorted(scenarios, key=lambda value: value.sid)
            if row.path is not None
        ]),
        "report_payload_sha256": _canonical_sha256(report),
    }
    return batch, records


def _run_dirs_for_treatment(root: Path, arm: str, objective: str) -> list[Path]:
    specs = [
        spec for spec in planned_runs("formal")
        if spec.model_arm == arm and spec.objective == objective
    ]
    return [root / "runs" / "formal" / spec.name for spec in specs]


def _locked_run_hashes(
    verified_lock: Mapping[str, Any], *, arm: str, objective: str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    specs = [
        spec for spec in planned_runs("formal")
        if spec.model_arm == arm and spec.objective == objective
    ]
    runs = {
        item["name"]: item for item in verified_lock.get("formal_runs", ())
        if isinstance(item, dict)
    }
    try:
        manifests = tuple(
            _digest(runs[spec.name]["manifest"]["sha256"],
                    f"locked {spec.name} manifest")
            for spec in specs
        )
        checkpoints = tuple(
            _digest(runs[spec.name]["best_checkpoint"]["sha256"],
                    f"locked {spec.name} checkpoint")
            for spec in specs
        )
    except (KeyError, TypeError) as exc:
        raise ValueError("method lock formal run inventory is incomplete") from exc
    return manifests, checkpoints


def _verify_live_run_hashes(
    run_dirs: Sequence[Path], *, manifests: Sequence[str],
    checkpoints: Sequence[str],
) -> None:
    if len(run_dirs) != len(manifests) or len(run_dirs) != len(checkpoints):
        raise ValueError("locked run artifact inventory length differs")
    actual_manifests = tuple(_sha256(path / "run_manifest.json") for path in run_dirs)
    actual_checkpoints = tuple(_sha256(path / "best.pt") for path in run_dirs)
    if actual_manifests != tuple(manifests) or actual_checkpoints != tuple(checkpoints):
        raise ValueError("formal inference artifact changed after method-lock verification")


def _verify_final_snapshot_unchanged(
    root: Path, verified_lock: Mapping[str, Any],
    expected_batch: FinalBatch, expected_records: Mapping[str, Any],
) -> None:
    current_batch, current_records = _verify_final_package(root, verified_lock)
    if current_batch.design_sha256 != expected_batch.design_sha256 \
            or current_batch.data_sha256 != expected_batch.data_sha256 \
            or _canonical_bytes(current_records) != _canonical_bytes(expected_records):
        raise ValueError("blind-final dataset or report changed during inference")


def _locked_calibrators(
    verified_lock: Mapping[str, Any],
    *,
    expected_records: Mapping[str, Any],
) -> dict[str, MondrianCalibrator]:
    """Restore only the canonical records embedded in the verified lock."""
    records = verified_lock.get("formal_calibrators")
    if not isinstance(records, dict) or set(records) != set(TREATMENT_SPECS):
        raise ValueError("method lock lacks four canonical formal calibrators")
    if _canonical_bytes(records) != _canonical_bytes(expected_records):
        raise ValueError(
            "method-lock calibrators differ from authenticated formal calibration"
        )
    return {
        name: calibrator_from_record(records[name]) for name in TREATMENT_SPECS
    }


def _recompute_canonical_final_payload(
    stage2_root: Path, verified_lock: Mapping[str, Any]
) -> dict[str, Any]:
    root = stage2_root.resolve()
    if Path(str(verified_lock.get("stage2_root", ""))).resolve() != root:
        raise ValueError("method lock root differs from final Stage-2 root")
    final, final_records = _verify_final_package(root, verified_lock)
    development_scenarios = load_dataset(
        root / "data/development",
        expected_csv_sha256=verified_lock["data"]["design"]["sha256"],
        strict=True,
    )
    development_batch = batch_from_scenarios(development_scenarios)
    predictions: dict[str, TreatmentPrediction] = {}
    development_predictions: dict[str, TreatmentPrediction] = {}
    locked_live_runs: list[tuple[list[Path], tuple[str, ...], tuple[str, ...]]] = []
    for name, (arm, objective) in TREATMENT_SPECS.items():
        run_dirs = _run_dirs_for_treatment(root, arm, objective)
        locked_manifests, locked_checkpoints = _locked_run_hashes(
            verified_lock, arm=arm, objective=objective
        )
        predictions[name] = _predict_locked_treatment(
            run_dirs, final, arm=arm, objective=objective,
        )
        # The established development loader authenticates held-out identities
        # and provides the exact predictions used to freeze calibration.
        from .evaluation import load_treatment_prediction_from_runs
        development_predictions[name] = load_treatment_prediction_from_runs(
            run_dirs, development_batch,
            expected_arm=arm, expected_objective=objective,
            expected_phase="formal", device="cpu",
        )
        if predictions[name].run_manifest_member_sha256 != locked_manifests \
                or predictions[name].checkpoint_member_sha256 != locked_checkpoints:
            raise ValueError(
                f"{name} final inference artifacts differ from the method lock"
            )
        _verify_live_run_hashes(
            run_dirs, manifests=locked_manifests, checkpoints=locked_checkpoints
        )
        locked_live_runs.append((run_dirs, locked_manifests, locked_checkpoints))
    formal_canonical = build_formal_confirmation_payload(
        development_batch, development_predictions
    )
    formal_binding = verified_lock.get("formal_metrics_binding")
    if not isinstance(formal_binding, dict) or \
            formal_binding.get("canonical_semantics_sha256") != \
            _canonical_sha256(formal_canonical):
        raise ValueError("locked formal metrics do not reproduce canonically")
    raw_calibrators = formal_canonical["provenance"]["calibrators"]
    calibrators = _locked_calibrators(
        verified_lock, expected_records=raw_calibrators
    )
    selected = str(verified_lock["policy"]["selected_nonphysical_baseline"])
    formal_runs = {
        item["name"]: item for item in verified_lock.get("formal_runs", ())
        if isinstance(item, dict)
    }
    run_provenance: dict[str, Any] = {}
    for name, (arm, objective) in TREATMENT_SPECS.items():
        specs = [
            spec for spec in planned_runs("formal")
            if spec.model_arm == arm and spec.objective == objective
        ]
        records = [formal_runs[spec.name] for spec in specs]
        run_provenance[name] = {
            "run_names": [spec.name for spec in specs],
            "manifest_sha256": [item["manifest"]["sha256"] for item in records],
            "checkpoint_sha256": [
                item["best_checkpoint"]["sha256"] for item in records
            ],
        }
    provenance = {
        "method_lock": {
            "artifact_sha256": verified_lock["artifact_sha256"],
            "file_sha256": _sha256(root / FINAL_LOCK_RELATIVE),
        },
        "formal_metrics": {
            "canonical_semantics_sha256": formal_binding[
                "canonical_semantics_sha256"
            ],
            "artifact": formal_binding["artifact"],
            "runs": run_provenance,
        },
        "development": {
            "data_sha256": development_batch.all_data_sha256,
            "design_sha256": development_batch.design_sha256,
            "selection_data_sha256": development_batch.selection_data_sha256,
        },
        "final_dataset": {
            **final_records,
            "data_sha256": final.data_sha256,
            "design_sha256": final.design_sha256,
        },
        "formal_model": verified_lock["data"]["formal_model"],
        "execution": {
            "device": "cpu",
            "bootstrap_seed": FINAL_BOOTSTRAP_SEED,
            "bootstrap_resamples": FINAL_BOOTSTRAP_RESAMPLES,
        },
    }
    payload = _build_final_payload(
        final, predictions, calibrators,
        locked_baseline=selected, provenance=provenance,
    )
    for run_dirs, manifests, checkpoints in locked_live_runs:
        _verify_live_run_hashes(
            run_dirs, manifests=manifests, checkpoints=checkpoints
        )
    _verify_final_snapshot_unchanged(
        root, verified_lock, final, final_records
    )
    return payload


def _preflight_final_analysis() -> dict[str, Any]:
    root = _PRODUCTION_STAGE2_ROOT.resolve()
    if root.name != "05_stage2_ood" or not root.is_dir():
        raise ValueError("final analysis requires the production 05_stage2_ood root")
    lock_path = root / FINAL_LOCK_RELATIVE
    lock = verify_method_lock(lock_path)
    if Path(str(lock.get("stage2_root", ""))).resolve() != root:
        raise ValueError("method lock Stage-2 root mismatch")
    if lock.get("formal_gate", {}).get("decision") != "pass" \
            or lock.get("formal_gate", {}).get("phase") != "formal":
        raise ValueError("final analysis requires the locked formal pass")
    final_model = lock.get("data", {}).get("formal_model", {})
    if not isinstance(final_model, dict) or final_model.get("sha256") != \
            FORMAL_MODEL_SHA256:
        raise ValueError("method lock does not retain the formal 10 kV model")
    if lock.get("policy", {}).get("proposed_treatment") != "M_GDRO" \
            or lock.get("policy", {}).get("selected_nonphysical_baseline") not in {
                "B3_ERM", "B4_ERM"
            }:
        raise ValueError("method lock treatment policy is invalid")
    from .blind_final import verify_published_blind_final as verify_blind
    blind_audit = verify_blind(pre_simulation=False)
    if blind_audit.get("simulation_inventory_verified") is not True:
        raise ValueError("blind-final post-simulation inventory is not verified")
    result = dict(lock)
    result["blind_final_verification"] = dict(blind_audit)
    return result


def _analysis_audit(lock: Mapping[str, Any]) -> tuple[str, str, str, str]:
    audit = lock.get("blind_final_verification")
    if not isinstance(audit, Mapping) or \
            audit.get("simulation_inventory_verified") is not True:
        raise ValueError("blind-final post-simulation audit is absent")
    generation_claim_id = str(audit.get("claim_id", ""))
    if len(generation_claim_id) != 32 or any(
        char not in "0123456789abcdef" for char in generation_claim_id
    ):
        raise ValueError("blind-final claim identity is invalid")
    return (
        generation_claim_id,
        _digest(audit.get("generation_claim_sha256"), "generation claim hash"),
        _digest(audit.get("seed_commit_sha256"), "seed commit hash"),
        _digest(audit.get("publish_receipt_sha256"), "publish receipt hash"),
    )


def _validate_analysis_claim(
    payload: Mapping[str, Any], *, output: Path, lock_hash: str,
    audit: tuple[str, str, str, str], claim_id: str,
) -> None:
    expected_keys = {
        "schema", "claim_id", "status", "claimed_utc", "method_lock_sha256",
        "target", "device", "bootstrap_seed", "bootstrap_resamples",
        "generation_claim_sha256", "seed_commit_sha256",
        "publish_receipt_sha256",
    }
    if set(payload) != expected_keys \
            or payload.get("schema") != ANALYSIS_CLAIM_SCHEMA \
            or payload.get("claim_id") != claim_id \
            or len(claim_id) != 32 \
            or any(char not in "0123456789abcdef" for char in claim_id) \
            or payload.get("status") != "claimed" \
            or _digest(payload.get("method_lock_sha256"), "analysis claim lock") != lock_hash \
            or payload.get("target") != str(output.resolve()) \
            or payload.get("device") != "cpu" \
            or payload.get("bootstrap_seed") != FINAL_BOOTSTRAP_SEED \
            or payload.get("bootstrap_resamples") != FINAL_BOOTSTRAP_RESAMPLES \
            or payload.get("generation_claim_sha256") != audit[1] \
            or payload.get("seed_commit_sha256") != audit[2] \
            or payload.get("publish_receipt_sha256") != audit[3]:
        raise ValueError("analysis claim schema or immutable bindings are invalid")
    _utc_timestamp(payload.get("claimed_utc"), "claimed_utc")


def _validate_analysis_receipt(
    payload: Mapping[str, Any], *, output: Path, lock_hash: str,
    audit: tuple[str, str, str, str], claim_hash: str, claim_id: str,
) -> None:
    expected_keys = {
        "schema", "claim_id", "status", "published_utc", "target", "device",
        "bootstrap_seed", "bootstrap_resamples", "method_lock_sha256",
        "generation_claim_sha256", "seed_commit_sha256",
        "publish_receipt_sha256", "analysis_claim_sha256", "metrics_sha256",
        "metrics_canonical_sha256",
    }
    if set(payload) != expected_keys \
            or payload.get("schema") != ANALYSIS_RECEIPT_SCHEMA \
            or payload.get("claim_id") != claim_id \
            or payload.get("status") != "published" \
            or payload.get("target") != str(output.resolve()) \
            or payload.get("device") != "cpu" \
            or payload.get("bootstrap_seed") != FINAL_BOOTSTRAP_SEED \
            or payload.get("bootstrap_resamples") != FINAL_BOOTSTRAP_RESAMPLES \
            or _digest(payload.get("method_lock_sha256"), "analysis receipt lock") != lock_hash \
            or payload.get("generation_claim_sha256") != audit[1] \
            or payload.get("seed_commit_sha256") != audit[2] \
            or payload.get("publish_receipt_sha256") != audit[3] \
            or payload.get("analysis_claim_sha256") != claim_hash \
            or _digest(payload.get("metrics_sha256"), "analysis receipt metrics") != _sha256(output) \
            or not _digest(payload.get("metrics_canonical_sha256"),
                           "analysis receipt canonical metrics"):
        raise ValueError("analysis publish receipt is invalid")
    _utc_timestamp(payload.get("published_utc"), "published_utc")


def build_locked_final_metrics() -> Path:
    """Authenticate and publish the canonical blind-final metric file once."""
    root = _PRODUCTION_STAGE2_ROOT.resolve()
    output = root / FINAL_OUTPUT_RELATIVE
    claim_path = root / FINAL_ANALYSIS_CLAIM_RELATIVE
    receipt_path = root / FINAL_ANALYSIS_RECEIPT_RELATIVE
    if claim_path.exists() or receipt_path.exists() or output.exists():
        raise ValueError(
            "blind-final analysis already has an output, receipt, or one-shot claim"
        )
    lock = _preflight_final_analysis()
    lock_hash = _digest(lock.get("artifact_sha256"), "method lock hash")
    audit = _analysis_audit(lock)
    analysis_claim_id = uuid.uuid4().hex
    claim: dict[str, Any] = {
        "schema": ANALYSIS_CLAIM_SCHEMA,
        "claim_id": analysis_claim_id,
        "status": "claimed",
        "claimed_utc": datetime.now(timezone.utc).isoformat(),
        "method_lock_sha256": lock_hash,
        "target": str(output.resolve()),
        "device": "cpu",
        "bootstrap_seed": FINAL_BOOTSTRAP_SEED,
        "bootstrap_resamples": FINAL_BOOTSTRAP_RESAMPLES,
        "generation_claim_sha256": audit[1],
        "seed_commit_sha256": audit[2],
        "publish_receipt_sha256": audit[3],
    }
    _atomic_json(claim_path, claim, exclusive=True)
    created_output = False
    try:
        payload = _recompute_canonical_final_payload(root, lock)
        output.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, indent=2,
            allow_nan=False,
        ).encode("utf-8") + b"\n"
        with output.open("xb") as handle:
            created_output = True
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        receipt = {
            "schema": ANALYSIS_RECEIPT_SCHEMA,
            "claim_id": analysis_claim_id,
            "status": "published",
            "published_utc": datetime.now(timezone.utc).isoformat(),
            "target": str(output.resolve()),
            "device": "cpu",
            "bootstrap_seed": FINAL_BOOTSTRAP_SEED,
            "bootstrap_resamples": FINAL_BOOTSTRAP_RESAMPLES,
            "method_lock_sha256": lock_hash,
            "generation_claim_sha256": audit[1],
            "seed_commit_sha256": audit[2],
            "publish_receipt_sha256": audit[3],
            "analysis_claim_sha256": _sha256(claim_path),
            "metrics_sha256": _sha256(output),
            "metrics_canonical_sha256": _canonical_sha256(payload),
        }
        _atomic_json(receipt_path, receipt, exclusive=True)
    except Exception:
        if created_output:
            try:
                output.unlink()
            except FileNotFoundError:
                pass
        raise
    return output


def validate_canonical_final_metrics(
    metrics_path: str | Path, method_lock_path: str | Path
) -> dict[str, Any]:
    """Recompute and byte-compare the sole canonical production artifact."""
    source = Path(metrics_path).resolve()
    lock_path = Path(method_lock_path).resolve()
    root = _PRODUCTION_STAGE2_ROOT.resolve()
    expected_source = (root / FINAL_OUTPUT_RELATIVE).resolve()
    expected_lock = (root / FINAL_LOCK_RELATIVE).resolve()
    if source != expected_source or lock_path != expected_lock:
        raise ValueError("final confirmation accepts only canonical production paths")
    lock = _preflight_final_analysis()
    if Path(str(lock.get("stage2_root", ""))).resolve() != root.resolve():
        raise ValueError("method lock Stage-2 root mismatch")
    audit = _analysis_audit(lock)
    claim_path = root / FINAL_ANALYSIS_CLAIM_RELATIVE
    receipt_path = root / FINAL_ANALYSIS_RECEIPT_RELATIVE
    claim = _json(claim_path)
    receipt = _json(receipt_path)
    lock_hash = _digest(lock.get("artifact_sha256"), "method lock hash")
    _validate_analysis_claim(
        claim, output=source, lock_hash=lock_hash, audit=audit,
        claim_id=str(claim.get("claim_id", "")),
    )
    _validate_analysis_receipt(
        receipt, output=source, lock_hash=lock_hash, audit=audit,
        claim_hash=_sha256(claim_path), claim_id=str(claim.get("claim_id", "")),
    )
    actual = _json(source)
    canonical = _recompute_canonical_final_payload(root, lock)
    if _canonical_bytes(actual) != _canonical_bytes(canonical):
        raise ValueError("final metrics do not reproduce canonically; tampering refused")
    if receipt.get("metrics_canonical_sha256") != _canonical_sha256(canonical):
        raise ValueError("final analysis receipt canonical digest mismatch")
    return actual

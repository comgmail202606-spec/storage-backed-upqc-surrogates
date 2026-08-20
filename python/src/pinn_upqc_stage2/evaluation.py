"""Locked Stage-2 development evaluation and continue/stop decision.

The module accepts complete trajectory predictions so tests can inject toy
ensembles without training.  Production helpers separately load strict run
manifests/checkpoints and the train-fitted normalizer.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .calibration import (
    ScenarioIdentity,
    conformal_bands,
    fit_mondrian_calibrator,
)
from .data import Normalizer, Scenario
from .ensemble import (
    aggregate_ensemble,
    load_checkpoint_ensemble,
    predict_ensemble,
)
from .metrics import (
    aggregate_scenarios_by_config,
    scenario_normalized_interval_width,
    scenario_rmse,
    simultaneous_trajectory_coverage,
    wilson_interval,
)
from .models import ARM_ARCHITECTURES
from .splits import FORMAL_STRATA, parse_formal_label, validate_formal_partitions


EVALUATION_SCHEMA = "stage2-development-screen-evaluation-v1"
TREATMENT_SPECS: Mapping[str, tuple[str, str]] = {
    "B1_ERM": ("B1", "erm"),
    "B3_ERM": ("B3", "erm"),
    "B4_ERM": ("B4", "erm"),
    "M_GDRO": ("M", "group_dro"),
}
OOD_STRATA = tuple(value for value in FORMAL_STRATA if value != "id")
SCREEN_THRESHOLDS = {
    "minimum_ood_improvement": 0.10,
    "minimum_improved_ood_strata": 3,
    "maximum_ood_stratum_degradation": 0.10,
    "maximum_id_soc_degradation": 0.05,
    "maximum_voltage_dc_degradation": 0.05,
    "required_ensemble_seeds": [17, 41],
    "minimum_soc_coverage_wilson_lower": 0.80,
    "maximum_width_ratio_to_best_valid_baseline": 1.20,
}


@dataclass(frozen=True)
class EvaluationBatch:
    """Calibration/development trajectories plus the full leakage audit."""

    scenario_ids: np.ndarray
    config_ids: np.ndarray
    split_labels: np.ndarray
    truth: np.ndarray
    noncalibration_ids: Mapping[str, Sequence[int]]
    design_sha256: str = "d" * 64
    all_data_sha256: str = "0" * 64
    selection_data_sha256: str = "0" * 64
    time_s: np.ndarray | None = None
    event: np.ndarray | None = None
    context: np.ndarray | None = None

    def identities(self) -> tuple[ScenarioIdentity, ...]:
        return tuple(
            ScenarioIdentity(self.design_sha256, int(sid))
            for sid in np.asarray(self.scenario_ids).tolist()
        )


@dataclass(frozen=True)
class TreatmentPrediction:
    """Physical-unit predictions with members retained only for epistemic UQ."""

    member_predictions: np.ndarray
    seeds: tuple[int, ...]
    architecture: str
    output_scale: np.ndarray
    normalizer_sha256: str
    data_sha256: str = "0" * 64
    selection_data_sha256: str = "0" * 64
    code_sha256: str = "0" * 64
    run_manifest_sha256: str = "0" * 64
    checkpoint_sha256: str = "0" * 64
    run_manifest_member_sha256: tuple[str, ...] = ()
    checkpoint_member_sha256: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvaluationResult:
    per_scenario: list[dict[str, Any]]
    stratum_metrics: dict[str, Any]
    gate_decision: dict[str, Any]


def _integer_vector(value: object, n: int, name: str, *, unique: bool) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != 1 or len(raw) != n:
        raise ValueError(f"{name} must have one entry per scenario")
    result: list[int] = []
    for item in raw.tolist():
        if isinstance(item, bool):
            raise ValueError(f"{name} must contain positive integers")
        try:
            number = float(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain positive integers") from exc
        integer = int(number)
        if not math.isfinite(number) or number != integer or integer <= 0:
            raise ValueError(f"{name} must contain positive integers")
        result.append(integer)
    if unique and len(set(result)) != len(result):
        raise ValueError(f"duplicate {name[:-1] if name.endswith('s') else name}")
    return np.asarray(result, dtype=np.int64)


def _validated_batch(batch: EvaluationBatch) -> tuple[np.ndarray, ...]:
    truth = np.asarray(batch.truth, dtype=np.float64)
    if truth.ndim != 3 or truth.shape[2] != 3 or any(size <= 0 for size in truth.shape):
        raise ValueError("truth must have shape (scenarios, time, 3)")
    if not np.isfinite(truth).all():
        raise ValueError("truth trajectories must be finite")
    design_hash = str(batch.design_sha256).strip().lower()
    if len(design_hash) != 64 or any(
        character not in "0123456789abcdef" for character in design_hash
    ):
        raise ValueError("design_sha256 must be a 64-character SHA-256 digest")
    for field in ("all_data_sha256", "selection_data_sha256"):
        digest = str(getattr(batch, field)).strip().lower()
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError(f"{field} must be a SHA-256 digest")
    n = truth.shape[0]
    ids = _integer_vector(batch.scenario_ids, n, "scenario_ids", unique=True)
    configs = _integer_vector(batch.config_ids, n, "config_ids", unique=False)
    labels = np.asarray(batch.split_labels, dtype=object)
    if labels.ndim != 1 or len(labels) != n:
        raise ValueError("split_labels must have one entry per scenario")

    counts: dict[str, int] = {}
    config_owner: dict[int, str] = {}
    for config_id, raw_label in zip(configs, labels, strict=True):
        label = str(raw_label).strip()
        parsed = parse_formal_label(label)
        if parsed.role not in {"calib", "test"}:
            raise ValueError("evaluation accepts calibration and development roles only")
        counts[label] = counts.get(label, 0) + 1
        prior = config_owner.get(int(config_id))
        if prior is not None and prior != label:
            raise ValueError(
                f"config_id {int(config_id)} overlaps evaluation labels {prior} and {label}"
            )
        config_owner[int(config_id)] = label
    expected = {
        **{f"calib_{stratum}": 50 for stratum in FORMAL_STRATA},
        **{f"dev_{stratum}": 40 for stratum in FORMAL_STRATA},
    }
    if counts != expected:
        raise ValueError(f"evaluation requires exact 50-calib/40-dev strata; got {counts}")
    for label, count in expected.items():
        mask = np.asarray([str(value) == label for value in labels])
        if len(set(int(value) for value in configs[mask])) != count:
            raise ValueError(
                f"{label} requires one independent configuration per scenario"
            )

    external = batch.noncalibration_ids
    if set(external) != {"train", "val", "test"}:
        raise ValueError("noncalibration_ids must define exactly train, val and test")
    external_sets: dict[str, set[int]] = {}
    for role in ("train", "val", "test"):
        values = list(external[role])
        vector = _integer_vector(values, len(values), f"{role}_ids", unique=True)
        external_sets[role] = set(int(value) for value in vector)
    if external_sets["train"] & external_sets["val"]:
        raise ValueError("train/validation scenario ID overlap")
    dev_ids = set(int(value) for value, label in zip(ids, labels, strict=True)
                  if str(label).startswith("dev_"))
    calib_ids = set(int(value) for value, label in zip(ids, labels, strict=True)
                    if str(label).startswith("calib_"))
    if calib_ids & dev_ids:
        raise ValueError("calibration/development scenario ID overlap")
    if external_sets["test"] != dev_ids:
        raise ValueError("noncalibration test IDs must exactly equal development IDs")
    if calib_ids & set().union(*external_sets.values()):
        raise ValueError("calibration IDs overlap non-calibration IDs")
    if (external_sets["train"] | external_sets["val"]) & dev_ids:
        raise ValueError("development IDs overlap train/validation IDs")
    return ids, configs, labels, truth


def _validate_treatments(
    predictions: Mapping[str, TreatmentPrediction],
    expected_shape: tuple[int, int, int],
    *,
    expected_data_sha256: str,
    expected_selection_data_sha256: str,
    required_member_count: int = 2,
) -> None:
    if set(predictions) != set(TREATMENT_SPECS):
        raise ValueError(
            "screen evaluation requires exactly " + ", ".join(TREATMENT_SPECS)
        )
    shared: dict[str, str] = {}
    for name, treatment in predictions.items():
        arm, _ = TREATMENT_SPECS[name]
        expected_architecture = ARM_ARCHITECTURES[arm]
        if treatment.architecture != expected_architecture:
            raise ValueError(
                f"{name} architecture {treatment.architecture!r} does not match "
                f"{expected_architecture!r}"
            )
        members = np.asarray(treatment.member_predictions, dtype=np.float64)
        if members.ndim != 4 or members.shape[1:] != expected_shape:
            raise ValueError(
                f"{name} predictions must have shape (members,{expected_shape})"
            )
        if members.shape[0] != required_member_count:
            raise ValueError(
                f"{name} screen evaluation requires exactly two ensemble seeds"
            )
        if not np.isfinite(members).all():
            raise ValueError(f"{name} checkpoint predictions must be finite")
        seeds = tuple(treatment.seeds)
        if len(seeds) != members.shape[0] or len(set(seeds)) != len(seeds) \
                or any(isinstance(seed, bool) or not isinstance(seed, (int, np.integer))
                       or int(seed) < 0 for seed in seeds):
            raise ValueError(f"{name} ensemble seed identities are missing or duplicate")
        expected_seeds = (17, 41)
        if tuple(int(seed) for seed in seeds) != expected_seeds:
            raise ValueError(
                f"{name} does not use the registered ensemble seeds {expected_seeds}"
            )
        scale = np.asarray(treatment.output_scale, dtype=np.float64)
        if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError(f"{name} output_scale must be a positive finite 3-vector")
        for field in ("normalizer_sha256", "data_sha256",
                      "selection_data_sha256", "code_sha256"):
            digest = str(getattr(treatment, field)).strip().lower()
            if len(digest) != 64 or any(character not in "0123456789abcdef"
                                        for character in digest):
                raise ValueError(f"{name} {field} is missing or malformed")
            if field in shared and shared[field] != digest:
                raise ValueError(f"all treatments must use identical {field}")
            shared[field] = digest
        for field in ("run_manifest_sha256", "checkpoint_sha256"):
            digest = str(getattr(treatment, field)).strip().lower()
            if len(digest) != 64 or any(character not in "0123456789abcdef"
                                        for character in digest):
                raise ValueError(f"{name} {field} is missing or malformed")
    if shared["data_sha256"] != str(expected_data_sha256).strip().lower():
        raise ValueError("treatment data provenance does not match evaluation data")
    if shared["selection_data_sha256"] != str(
            expected_selection_data_sha256).strip().lower():
        raise ValueError(
            "treatment selection data provenance does not match evaluation data"
        )


def _relative_improvement(candidate: float, baseline: float) -> float:
    if baseline > 0:
        return (baseline - candidate) / baseline
    return 0.0 if candidate == baseline else -1.0


def _stratum_check(
    proposed: Mapping[str, Any], baseline: Mapping[str, Any]
) -> dict[str, Any]:
    changes = {
        stratum: _relative_improvement(
            proposed[stratum]["soc_rmse"], baseline[stratum]["soc_rmse"]
        )
        for stratum in OOD_STRATA
    }
    improved = sum(value > 0.0 for value in changes.values())
    worst_degradation = max(0.0, -min(changes.values()))
    passed = (
        improved >= SCREEN_THRESHOLDS["minimum_improved_ood_strata"]
        and worst_degradation
        <= SCREEN_THRESHOLDS["maximum_ood_stratum_degradation"]
    )
    return {
        "passed": bool(passed),
        "improved_count": int(improved),
        "relative_improvement": changes,
        "worst_degradation": float(worst_degradation),
    }


def evaluate_screen_gate(
    batch: EvaluationBatch,
    predictions: Mapping[str, TreatmentPrediction],
) -> EvaluationResult:
    """Fit Mondrian calibration only on calib and evaluate the fixed dev gate."""
    ids, configs, labels, truth = _validated_batch(batch)
    _validate_treatments(
        predictions, truth.shape,
        expected_data_sha256=batch.all_data_sha256,
        expected_selection_data_sha256=batch.selection_data_sha256,
        required_member_count=2,
    )
    calib_mask = np.asarray([str(label).startswith("calib_") for label in labels])
    dev_mask = ~calib_mask
    dev_labels = labels[dev_mask]
    dev_strata = np.asarray(
        [parse_formal_label(str(label)).stratum for label in dev_labels],
        dtype=object,
    )
    dev_truth = truth[dev_mask]
    dev_ids = ids[dev_mask]
    dev_configs = configs[dev_mask]

    rows: list[dict[str, Any]] = []
    by_treatment: dict[str, Any] = {}
    config_summary: dict[str, Any] = {}
    calibration_provenance: dict[str, Any] = {}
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
            noncalibration_identities={
                role: [
                    ScenarioIdentity(batch.design_sha256, int(value))
                    for value in values
                ]
                for role, values in batch.noncalibration_ids.items()
            },
        )
        calibration_provenance[name] = {
            "schema": calibrator.schema,
            "alpha": calibrator.alpha,
            "epsilon": calibrator.epsilon,
            "calibration_design_sha256": calibrator.calibration_design_sha256,
            "calibration_ids_sha256": calibrator.calibration_ids_sha256,
            "calibration_identities_sha256":
                calibrator.calibration_identities_sha256,
            "calibration_payload_sha256": calibrator.calibration_payload_sha256,
            "noncalibration_identities_sha256":
                calibrator.noncalibration_identities_sha256,
        }
        dev_mean = moments.mean[dev_mask]
        lower, upper = conformal_bands(
            dev_mean,
            moments.epistemic_std[dev_mask],
            strata=dev_strata,
            calibrator=calibrator,
        )
        rmse = scenario_rmse(dev_truth, dev_mean)
        coverage = simultaneous_trajectory_coverage(dev_truth, lower, upper)
        width = scenario_normalized_interval_width(
            lower, upper, normalization_scale=treatment.output_scale
        )
        covered_soc = coverage.per_scenario_output[:, 2]

        treatment_strata: dict[str, Any] = {}
        treatment_configs: dict[str, Any] = {}
        for stratum in FORMAL_STRATA:
            mask = dev_strata == stratum
            successes = int(np.count_nonzero(covered_soc[mask]))
            lower_wilson, upper_wilson = wilson_interval(successes, int(mask.sum()))
            grouped_soc, grouped_ids = aggregate_scenarios_by_config(
                rmse[mask, 2], config_ids=dev_configs[mask]
            )
            treatment_strata[stratum] = {
                "n_scenarios": int(mask.sum()),
                "n_configs": int(len(grouped_ids)),
                "v_pu_rmse": float(np.mean(rmse[mask, 0])),
                "v_dc_rmse": float(np.mean(rmse[mask, 1])),
                "soc_rmse": float(np.mean(rmse[mask, 2])),
                "soc_simultaneous_coverage": successes / int(mask.sum()),
                "soc_coverage_wilson_lower": float(lower_wilson),
                "soc_coverage_wilson_upper": float(upper_wilson),
                "soc_normalized_width": float(np.mean(width[mask, 2])),
                "config_mean_soc_rmse": float(np.mean(grouped_soc)),
            }
            treatment_configs[stratum] = {
                str(int(config_id)): float(value)
                for config_id, value in zip(grouped_ids, grouped_soc, strict=True)
            }
        ood = np.isin(dev_strata, OOD_STRATA)
        successes = int(np.count_nonzero(covered_soc[ood]))
        lower_wilson, upper_wilson = wilson_interval(successes, int(ood.sum()))
        treatment_strata["ood_overall"] = {
            "n_scenarios": int(ood.sum()),
            "v_pu_rmse": float(np.mean(rmse[ood, 0])),
            "v_dc_rmse": float(np.mean(rmse[ood, 1])),
            "soc_rmse": float(np.mean([
                treatment_strata[stratum]["soc_rmse"] for stratum in OOD_STRATA
            ])),
            "soc_simultaneous_coverage": successes / int(ood.sum()),
            "soc_coverage_wilson_lower": float(lower_wilson),
            "soc_coverage_wilson_upper": float(upper_wilson),
            "soc_normalized_width": float(np.mean(width[ood, 2])),
        }
        by_treatment[name] = treatment_strata
        config_summary[name] = treatment_configs
        for index in range(len(dev_ids)):
            rows.append({
                "treatment": name,
                "scenario_id": int(dev_ids[index]),
                "config_id": int(dev_configs[index]),
                "stratum": str(dev_strata[index]),
                "v_pu_rmse": float(rmse[index, 0]),
                "v_dc_rmse": float(rmse[index, 1]),
                "soc_rmse": float(rmse[index, 2]),
                "soc_simultaneous_covered": bool(covered_soc[index]),
                "soc_normalized_width": float(width[index, 2]),
            })

    proposed = by_treatment["M_GDRO"]
    checks: dict[str, Any] = {}
    for baseline_name, suffix in (("B1_ERM", "b1"), ("B3_ERM", "b3")):
        baseline = by_treatment[baseline_name]
        gain = _relative_improvement(
            proposed["ood_overall"]["soc_rmse"],
            baseline["ood_overall"]["soc_rmse"],
        )
        checks[f"ood_improvement_vs_{suffix}"] = {
            "passed": bool(gain >= SCREEN_THRESHOLDS["minimum_ood_improvement"]),
            "relative_improvement": float(gain),
        }
        checks[f"ood_strata_vs_{suffix}"] = _stratum_check(proposed, baseline)

    id_change = -_relative_improvement(
        proposed["id"]["soc_rmse"], by_treatment["B1_ERM"]["id"]["soc_rmse"]
    )
    checks["id_noninferiority"] = {
        "passed": bool(id_change <= SCREEN_THRESHOLDS["maximum_id_soc_degradation"]),
        "relative_degradation": float(id_change),
    }
    baseline_names = ("B1_ERM", "B3_ERM", "B4_ERM")
    engineering: dict[str, Any] = {}
    engineering_pass = True
    for output in ("v_pu", "v_dc"):
        best_accuracy = min(
            baseline_names,
            key=lambda value: by_treatment[value]["ood_overall"][
                f"{output}_rmse"
            ],
        )
        candidate = proposed["ood_overall"][f"{output}_rmse"]
        baseline = by_treatment[best_accuracy]["ood_overall"][f"{output}_rmse"]
        degradation = -_relative_improvement(candidate, baseline)
        passed = degradation <= SCREEN_THRESHOLDS["maximum_voltage_dc_degradation"]
        engineering[output] = {
            "passed": bool(passed),
            "comparison_arm": best_accuracy,
            "relative_degradation": float(degradation),
        }
        engineering_pass = engineering_pass and passed
    engineering["passed"] = bool(engineering_pass)
    checks["engineering_noninferiority"] = engineering

    coverage_metric = proposed["ood_overall"]
    coverage_pass = (
        coverage_metric["soc_coverage_wilson_lower"]
        >= SCREEN_THRESHOLDS["minimum_soc_coverage_wilson_lower"]
    )
    checks["soc_coverage"] = {
        "passed": bool(coverage_pass),
        "n": int(coverage_metric["n_scenarios"]),
        "rate": coverage_metric["soc_simultaneous_coverage"],
        "wilson_lower": coverage_metric["soc_coverage_wilson_lower"],
    }
    valid_width_baselines = [
        name for name in baseline_names
        if by_treatment[name]["ood_overall"]["soc_coverage_wilson_lower"]
        >= SCREEN_THRESHOLDS["minimum_soc_coverage_wilson_lower"]
    ]
    best_width_arm = min(
        valid_width_baselines,
        key=lambda value: by_treatment[value]["ood_overall"]["soc_normalized_width"],
        default=None,
    )
    if best_width_arm is None:
        width_ratio, width_pass = None, False
    else:
        baseline_width = by_treatment[best_width_arm]["ood_overall"][
            "soc_normalized_width"
        ]
        width_ratio = proposed["ood_overall"]["soc_normalized_width"] / baseline_width
        width_pass = (
            width_ratio
            <= SCREEN_THRESHOLDS["maximum_width_ratio_to_best_valid_baseline"]
        )
    checks["soc_interval_width"] = {
        "passed": bool(width_pass),
        "comparison_arm": best_width_arm,
        "ratio": None if width_ratio is None else float(width_ratio),
        "coverage_valid_baselines": valid_width_baselines,
    }
    checks["ensemble_integrity"] = {
        "passed": True,
        "member_counts": {
            name: int(predictions[name].member_predictions.shape[0])
            for name in TREATMENT_SPECS
        },
    }
    decision = "pass" if all(bool(item["passed"]) for item in checks.values()) \
        else "stop"
    gate = {
        "schema": EVALUATION_SCHEMA,
        "phase": "screen",
        "decision": decision,
        "rule": "fixed-screen-gate-no-adaptive-tuning",
        "thresholds": dict(SCREEN_THRESHOLDS),
        "checks": checks,
    }
    metrics = {
        "schema": EVALUATION_SCHEMA,
        "analysis_unit": "scenario",
        "seed_is_not_an_analysis_unit": True,
        "time_point_is_not_an_analysis_unit": True,
        "ood_strata_equal_weighted": True,
        "by_treatment": by_treatment,
        "config_cluster_summary": config_summary,
        "calibration_provenance": calibration_provenance,
    }
    return EvaluationResult(rows, metrics, gate)


def batch_from_scenarios(scenarios: Sequence[Scenario]) -> EvaluationBatch:
    """Create the locked evaluation batch after full formal-partition checks."""
    partitions = validate_formal_partitions(scenarios)
    selected = sorted(
        [row for rows in partitions.values() for row in rows
         if parse_formal_label(row.split).role in {"calib", "test"}],
        key=lambda row: row.sid,
    )
    if not selected:
        raise ValueError("formal dataset contains no calibration/development scenarios")
    lengths = {len(row.t) for row in selected}
    if len(lengths) != 1:
        raise ValueError("all evaluation trajectories must share one point count")
    design_hashes = {
        str(row.meta.get("scenario_csv_sha256", "")).strip().lower()
        for row in scenarios
    }
    if len(design_hashes) != 1:
        raise ValueError("formal dataset must have exactly one design SHA-256")
    design_hash = next(iter(design_hashes))
    if len(design_hash) != 64 or any(
        character not in "0123456789abcdef" for character in design_hash
    ):
        raise ValueError("formal dataset has a malformed design SHA-256")
    # Keep the digest algorithm identical to training without exposing it as a
    # public data-loader concern.
    from .train import _data_sha256
    train_rows = [row for row in scenarios
                  if parse_formal_label(row.split).role == "train"]
    val_rows = [row for row in scenarios
                if parse_formal_label(row.split).role == "val"]
    return EvaluationBatch(
        scenario_ids=np.asarray([row.sid for row in selected]),
        config_ids=np.asarray([row.config_id for row in selected]),
        split_labels=np.asarray([row.split for row in selected], dtype=object),
        truth=np.stack([row.y for row in selected]),
        noncalibration_ids={
            "train": tuple(row.sid for row in scenarios
                           if parse_formal_label(row.split).role == "train"),
            "val": tuple(row.sid for row in scenarios
                         if parse_formal_label(row.split).role == "val"),
            "test": tuple(row.sid for row in selected
                          if parse_formal_label(row.split).role == "test"),
        },
        design_sha256=design_hash,
        all_data_sha256=_data_sha256(list(scenarios)),
        selection_data_sha256=_data_sha256([*train_rows, *val_rows]),
        time_s=np.stack([row.t for row in selected]),
        event=np.stack([row.theta_event for row in selected]),
        context=np.stack([row.plant_context for row in selected]),
    )


def _manifest(path: Path) -> dict[str, Any]:
    manifest_path = path / "run_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"run {path} is missing run_manifest.json")
    try:
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid run manifest {manifest_path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"run manifest {manifest_path} must contain an object")
    return value


def _normalizer_from_manifest(manifest: Mapping[str, Any], path: Path) -> Normalizer:
    raw = manifest.get("normalizer")
    if not isinstance(raw, dict) or raw.get("fit_roles") != ["id_train"]:
        raise ValueError(f"run {path} requires an id_train-fitted normalizer")
    payload = {key: value for key, value in raw.items() if key != "fit_roles"}
    return Normalizer.from_dict(payload)


def load_treatment_prediction_from_runs(
    run_dirs: Sequence[str | Path],
    batch: EvaluationBatch,
    *,
    expected_arm: str,
    expected_objective: str,
    expected_phase: str = "screen",
    device: str = "cpu",
) -> TreatmentPrediction:
    """Load a two/five-seed treatment with strict provenance and infer once."""
    expected_arm = str(expected_arm).upper()
    if expected_arm not in ARM_ARCHITECTURES:
        raise ValueError(f"unknown expected arm {expected_arm!r}")
    paths = tuple(Path(value).resolve() for value in run_dirs)
    if len(paths) not in {2, 5} or len(set(paths)) != len(paths):
        raise ValueError("treatment requires two or five distinct run directories")
    manifests = [_manifest(path) for path in paths]
    seeds: list[int] = []
    evaluation_ids = set(int(value) for value in batch.scenario_ids)
    provenance: dict[str, str] = {}
    manifest_hashes: list[str] = []
    checkpoint_hashes: list[str] = []
    for manifest, path in zip(manifests, paths, strict=True):
        architecture = ARM_ARCHITECTURES[expected_arm]
        if manifest.get("phase") != expected_phase:
            raise ValueError(f"run {path} phase mismatch")
        if manifest.get("model_arm") != expected_arm \
                or manifest.get("architecture") != architecture:
            raise ValueError(f"run {path} architecture/arm mismatch")
        if manifest.get("risk_objective") != expected_objective:
            raise ValueError(f"run {path} risk objective mismatch")
        seed_map = manifest.get("seeds")
        seed = seed_map.get("init") if isinstance(seed_map, dict) else None
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError(f"run {path} is missing an integer init seed")
        seeds.append(int(seed))
        if manifest.get("checkpoint_selection_roles") != ["id_val"]:
            raise ValueError(f"run {path} has an invalid checkpoint-selection role")
        excluded = manifest.get("excluded_from_fit_and_selection_roles")
        if not isinstance(excluded, list) or not {"calib", "dev"}.issubset(excluded):
            raise ValueError(f"run {path} does not exclude calib/dev from selection")
        scenario_ids = manifest.get("scenario_ids")
        if not isinstance(scenario_ids, dict):
            raise ValueError(f"run {path} is missing scenario-ID provenance")
        fitted = set(scenario_ids.get("train", ())) | set(
            scenario_ids.get("validation", ())
        )
        held_out = set(scenario_ids.get("held_out", ()))
        if fitted & evaluation_ids or held_out != evaluation_ids:
            raise ValueError(
                f"run {path} held-out IDs must exactly equal calibration/development IDs"
            )
        identities = manifest.get("scenario_identities")
        if not isinstance(identities, dict):
            raise ValueError(f"run {path} is missing scenario design identities")
        try:
            held_out_identities = {
                ScenarioIdentity(value["design_sha256"], value["sid"])
                for value in identities.get("held_out", ())
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"run {path} has invalid scenario design identities") from exc
        if held_out_identities != set(batch.identities()):
            raise ValueError(
                f"run {path} held-out design identities must exactly match evaluation"
            )
        hashes = manifest.get("hashes")
        if not isinstance(hashes, dict):
            raise ValueError(f"run {path} is missing provenance hashes")
        for field, expected in (
            ("data_sha256", batch.all_data_sha256),
            ("selection_data_sha256", batch.selection_data_sha256),
        ):
            if str(hashes.get(field, "")).lower() != str(expected).lower():
                raise ValueError(f"run {path} {field} does not match evaluation data")
        for field in ("data_sha256", "selection_data_sha256", "code_sha256",
                      "normalizer_sha256"):
            digest = str(hashes.get(field, "")).strip().lower()
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                raise ValueError(f"run {path} has invalid {field}")
            if field in provenance and provenance[field] != digest:
                raise ValueError(f"treatment members have mismatched {field}")
            provenance[field] = digest
        if not (path / "best.pt").is_file():
            raise ValueError(f"run {path} is missing best.pt")
        manifest_hashes.append(hashlib.sha256(
            (path / "run_manifest.json").read_bytes()).hexdigest())
        checkpoint_hashes.append(hashlib.sha256(
            (path / "best.pt").read_bytes()).hexdigest())
    if len(set(seeds)) != len(seeds):
        raise ValueError("treatment run seed identities must be unique")
    normalizers = [_normalizer_from_manifest(value, path)
                   for value, path in zip(manifests, paths, strict=True)]
    from .train import _code_sha256
    current_code_sha = _code_sha256()
    for normalizer, manifest, path in zip(normalizers, manifests, paths, strict=True):
        hashes = manifest["hashes"]
        normalizer_payload = json.dumps(
            normalizer.to_dict(), ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
        if hashlib.sha256(normalizer_payload).hexdigest() != \
                hashes["normalizer_sha256"]:
            raise ValueError(f"run {path} normalizer hash does not match its payload")
        if hashes["code_sha256"] != current_code_sha:
            raise ValueError(f"run {path} code hash does not match evaluation code")
    reference = json.dumps(normalizers[0].to_dict(), sort_keys=True, separators=(",", ":"))
    if any(json.dumps(item.to_dict(), sort_keys=True, separators=(",", ":")) != reference
           for item in normalizers[1:]):
        raise ValueError("treatment runs must use the identical train-fitted normalizer")
    if batch.time_s is None or batch.event is None or batch.context is None:
        raise ValueError("production inference requires time, event and context arrays")
    ensemble = load_checkpoint_ensemble(
        [path / "best.pt" for path in paths],
        expected_architecture=expected_arm,
        map_location=device,
    )
    if not ensemble.training_contract_sha256:
        raise ValueError("production evaluation requires registered training checkpoints")
    if ensemble.seeds != tuple(seeds):
        raise ValueError("checkpoint seeds do not match run manifests")
    if any(
        not parameter.detach().isfinite().all().item()
        for model in ensemble.models for parameter in model.parameters()
    ):
        raise ValueError("ensemble checkpoints must contain only finite parameters")
    normalizer = normalizers[0]
    inference = predict_ensemble(
        ensemble,
        time_s=batch.time_s,
        event_norm=normalizer.transform_event(batch.event),
        context_norm=normalizer.transform_context(batch.context),
        device=device,
    )
    physical = normalizer.inverse_output(inference.member_predictions)
    return TreatmentPrediction(
        member_predictions=physical,
        seeds=tuple(seeds),
        architecture=ensemble.architecture,
        output_scale=normalizer.output_scale.copy(),
        normalizer_sha256=provenance["normalizer_sha256"],
        data_sha256=provenance["data_sha256"],
        selection_data_sha256=provenance["selection_data_sha256"],
        code_sha256=provenance["code_sha256"],
        run_manifest_sha256=hashlib.sha256(
            "".join(manifest_hashes).encode("ascii")).hexdigest(),
        checkpoint_sha256=hashlib.sha256(
            "".join(checkpoint_hashes).encode("ascii")).hexdigest(),
        run_manifest_member_sha256=tuple(manifest_hashes),
        checkpoint_member_sha256=tuple(checkpoint_hashes),
    )


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    return (json.dumps(
        value, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False
    ) + "\n").encode("utf-8")


def write_evaluation_outputs(
    result: EvaluationResult,
    output_dir: str | Path,
    *,
    policy_root: str | Path,
    provenance: Mapping[str, Any],
) -> dict[str, Path]:
    """Write deterministic evidence under Stage 2 and hash every primary file."""
    root = Path(policy_root).resolve()
    output = Path(output_dir).resolve()
    try:
        output.relative_to(root)
    except ValueError as exc:
        raise ValueError("evaluation output must remain inside the Stage-2 root") from exc
    output.mkdir(parents=True, exist_ok=True)
    per_scenario = output / "per_scenario.csv"
    fieldnames = [
        "treatment", "scenario_id", "config_id", "stratum",
        "v_pu_rmse", "v_dc_rmse", "soc_rmse",
        "soc_simultaneous_covered", "soc_normalized_width",
    ]
    with per_scenario.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(
            result.per_scenario,
            key=lambda row: (str(row["treatment"]), int(row["scenario_id"])),
        ))
    metrics_path = output / "stratum_metrics.json"
    gate_path = output / "gate_decision.json"
    metrics_path.write_bytes(_json_bytes(result.stratum_metrics))
    gate_path.write_bytes(_json_bytes(result.gate_decision))
    provenance_payload = dict(provenance)
    canonical = _json_bytes(provenance_payload)
    provenance_payload["provenance_sha256"] = hashlib.sha256(canonical).hexdigest()
    provenance_path = output / "provenance.json"
    provenance_path.write_bytes(_json_bytes(provenance_payload))
    files = (per_scenario, metrics_path, gate_path, provenance_path)
    hashes_payload = {
        "schema": EVALUATION_SCHEMA,
        "sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files
        },
    }
    hashes_path = output / "hashes.json"
    hashes_path.write_bytes(_json_bytes(hashes_payload))
    return {
        "per_scenario": per_scenario,
        "stratum_metrics": metrics_path,
        "gate_decision": gate_path,
        "provenance": provenance_path,
        "hashes": hashes_path,
    }

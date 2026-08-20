"""Cryptographic Stage-2 method lock and blind-test authorization.

The lock is content-addressed and fail-closed.  It records, but never reads or
creates, a blind-final scenario design.  Authorization only proves that the
registered formal-development gate and all 30 five-seed runs remain intact.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import math
import os
import platform
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import yaml

from .confirmation import (
    ALL_STRATA,
    CONFIRMATION_SCHEMA,
    FORMAL_BOOTSTRAP_RESAMPLES,
    FORMAL_BOOTSTRAP_SEED,
    REGISTERED_SEEDS,
    analyze_confirmation,
    confirmation_data_from_json,
    validate_confirmation_data,
)
from .data import Normalizer, load_dataset
from .evaluation import (
    EVALUATION_SCHEMA,
    SCREEN_THRESHOLDS,
    TREATMENT_SPECS,
    batch_from_scenarios,
    evaluate_screen_gate,
    load_treatment_prediction_from_runs,
)
from .formal_evaluation import (
    build_formal_confirmation_payload,
    calibrator_from_record,
)
from .models import ARM_ARCHITECTURES, build_model, count_parameters
from .splits import parse_formal_label, validate_formal_partitions
from .suite import planned_runs
from .train import (
    MANIFEST_SCHEMA,
    TRAIN_CHECKPOINT_SCHEMA,
    _code_sha256,
    _data_sha256,
    _json_sha256,
    _resume_contract,
    _tensor_sha256,
    fit_regime_grouper,
    select_training_roles,
)


METHOD_LOCK_SCHEMA = "stage2-method-lock-v1"
FORMAL_TREATMENTS = (
    ("B1", "erm"),
    ("B3", "erm"),
    ("B4", "erm"),
    ("M", "group_dro"),
    ("M", "erm"),
    ("B4", "group_dro"),
)
FORMAL_STEPS = 12_000
EXPECTED_CONFIG_NAMES = ("formal.yaml", "screen.yaml")
EXPECTED_CODE_DIRS = ("pinn/src/pinn_upqc_stage2", "pinn/scripts")
REQUIRED_PACKAGE_FILES = {
    "__init__.py", "blind_final.py", "calibration.py", "confirmation.py",
    "data.py", "ensemble.py", "evaluation.py", "final_evaluation.py",
    "formal_evaluation.py", "lock.py", "metrics.py", "models.py",
    "physics.py", "schema.py", "splits.py", "suite.py", "train.py",
}
REQUIRED_SCRIPT_FILES = {
    "build_stage2_confirmation_metrics.py", "build_stage2_final_metrics.py",
    "confirm_stage2.py", "create_method_lock.py", "diagnose_loss_scales.py",
    "evaluate_stage2_suite.py", "prepare_blind_final.py",
    "run_stage2_suite.py",
}
REQUIRED_MATLAB_FILES = {
    "matlab/run_stage2_sweep.m",
    "matlab/validate_stage2_final_design.m",
    "matlab/verify_stage2_dataset.m",
    "matlab/upsert_stage2_index.m",
    "matlab/run_stage2_final.ps1",
    "matlab/launch_stage2_final.ps1",
    "matlab/append_stage2_final_attempt.m",
    "matlab/stage2_parameter_map.m",
}
RUN_ARTIFACTS = {
    "best.pt", "last.pt", "run_manifest.json", "train_summary.json",
}
SCREEN_OUTPUT_ARTIFACTS = {
    "gate_decision.json", "hashes.json", "per_scenario.csv",
    "provenance.json", "stratum_metrics.json",
}
METHOD_LOCK_RELATIVE = Path("results/method_lock.json")
METHOD_LOCK_CLAIM_RELATIVE = Path("results/method_lock_creation_claim.json")
METHOD_LOCK_RECEIPT_RELATIVE = Path("results/method_lock_publish_receipt.json")
METHOD_LOCK_TOP_LEVEL_FIELDS = {
    "schema", "status", "created_utc", "stage2_root", "data",
    "screen_gate", "formal_gate", "formal_metrics_binding",
    "formal_calibrators", "formal_runs", "formal_suite_summary",
    "inventories", "policy", "software_provenance", "blind_final",
    "artifact_sha256",
}


@dataclass(frozen=True)
class MethodLockInputs:
    stage2_root: Path
    development_root: Path
    development_report: Path
    development_design: Path
    formal_model: Path
    screen_gate: Path
    formal_gate: Path
    formal_runs_root: Path
    config_paths: tuple[Path, ...]
    code_roots: tuple[Path, ...]
    selected_nonphysical_baseline: str


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest(value: object, field: str) -> str:
    result = str(value).strip().lower()
    if len(result) != 64 or any(char not in "0123456789abcdef" for char in result):
        raise ValueError(f"{field} must be a SHA-256 digest")
    return result


def _json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON artifact {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"JSON artifact {path} must contain an object")
    return value


def _inside(path: Path, root: Path, field: str) -> Path:
    result = path.resolve()
    try:
        result.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"{field} must remain within the Stage-2 root") from exc
    return result


def _record(path: Path, root: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise ValueError(f"required file is missing: {resolved}")
    relative = resolved.relative_to(root.resolve()).as_posix()
    return {
        "path": relative,
        "sha256": _sha256(resolved),
        "size_bytes": resolved.stat().st_size,
    }


def _tree_records(roots: Iterable[Path], root: Path) -> list[dict[str, Any]]:
    files: dict[Path, dict[str, Any]] = {}
    for raw in roots:
        path = _inside(Path(raw), root, "lock inventory path")
        if path.is_file():
            files[path] = _record(path, root)
        elif path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file() and "__pycache__" not in child.parts \
                        and child.suffix not in {".pyc", ".tmp"}:
                    files[child.resolve()] = _record(child, root)
        else:
            raise ValueError(f"lock inventory path does not exist: {path}")
    return [files[path] for path in sorted(files, key=lambda item: item.as_posix())]


def _exact_keys(value: Mapping[str, Any], expected: set[str], field: str) -> None:
    if set(value) != expected:
        raise ValueError(f"{field} has missing or unexpected fields")


def _required_path(path: Path, root: Path, relative: str, field: str) -> Path:
    result = _inside(path, root, field)
    expected = (root / relative).resolve()
    if result != expected:
        raise ValueError(f"{field} must use the fixed Stage-2 path {relative}")
    return result


def _expected_code_files(root: Path) -> set[Path]:
    package = (root / EXPECTED_CODE_DIRS[0]).resolve()
    scripts = (root / EXPECTED_CODE_DIRS[1]).resolve()
    if not package.is_dir() or not scripts.is_dir():
        raise ValueError("required Stage-2 software directories are missing")
    package_names = {path.name for path in package.glob("*.py")}
    script_names = {path.name for path in scripts.glob("*.py")}
    if not REQUIRED_PACKAGE_FILES.issubset(package_names) \
            or not REQUIRED_SCRIPT_FILES.issubset(script_names):
        raise ValueError("required registered Stage-2 software is missing")
    result = {
        *(path.resolve() for path in package.glob("*.py")),
        *(path.resolve() for path in scripts.glob("*.py")),
    }
    for relative in REQUIRED_MATLAB_FILES:
        path = (root / relative).resolve()
        if not path.is_file():
            raise ValueError(f"required registered software is missing: {relative}")
        result.add(path)
    return result


def _verify_inventories(inputs: MethodLockInputs, root: Path) -> tuple[
    list[dict[str, Any]], list[dict[str, Any]]
]:
    configs = _tree_records(inputs.config_paths, root)
    expected_configs = {
        (root / "pinn" / "configs" / name).resolve()
        for name in EXPECTED_CONFIG_NAMES
    }
    actual_configs = {
        (root / item["path"]).resolve() for item in configs
    }
    if actual_configs != expected_configs:
        raise ValueError("config inventory must contain exactly screen.yaml and formal.yaml")
    code_roots = tuple(inputs.code_roots) + tuple(
        root / relative for relative in REQUIRED_MATLAB_FILES
    )
    code = _tree_records(code_roots, root)
    actual_code = {(root / item["path"]).resolve() for item in code}
    expected_code = _expected_code_files(root)
    if actual_code != expected_code:
        raise ValueError("code inventory must exactly cover Stage-2 package and scripts")
    return configs, code


def _verify_data(inputs: MethodLockInputs, root: Path) -> dict[str, Any]:
    development = _required_path(
        inputs.development_root, root, "data/development", "development root"
    )
    report_path = _required_path(
        inputs.development_report, root,
        "data/development/development_report.json", "development report",
    )
    report = _json(report_path)
    if report.get("schema") != "stage2-dataset-report-v1":
        raise ValueError("development report has the wrong schema")
    exact = {
        "design_count": 950,
        "index_count": 950,
        "success_count": 950,
        "failure_count": 0,
        "verified_file_count": 950,
        "problem_count": 0,
    }
    if report.get("pass") is not True or any(
        report.get(field) != expected for field, expected in exact.items()
    ) or report.get("problems") not in ([], None):
        raise ValueError("development report must prove exact 950/950, zero failures/problems")
    design = _required_path(
        inputs.development_design, root,
        "data/development/development_scenarios.csv", "development design",
    )
    design_hash = _sha256(design)
    if _digest(report.get("scenario_csv_sha256"), "scenario_csv_sha256") != design_hash:
        raise ValueError("development design hash does not match data report")
    model = Path(inputs.formal_model).resolve()
    if not model.is_file():
        raise ValueError("formal Simulink model is missing")
    model_hash = _sha256(model)
    if _digest(report.get("expected_model_sha256"), "expected_model_sha256") \
            != model_hash:
        raise ValueError("formal model hash does not match development report")
    mats = sorted(development.glob("scenario_*.mat"))
    if len(mats) != 950:
        raise ValueError("development inventory must contain exactly 950 MAT files")
    # Do not trust report counts alone.  The same strict loader used by
    # training revalidates design/index/MAT schema and every provenance link.
    scenarios = load_dataset(development, expected_csv_sha256=design_hash, strict=True)
    if len(scenarios) != 950:
        raise ValueError("strict Stage-2 dataset must contain exactly 950 scenarios")
    partitions = validate_formal_partitions(scenarios)
    expected_counts = {
        "id_train": 400, "id_val": 100,
        **{f"calib_{value}": 50 for value in ALL_STRATA},
        **{f"dev_{value}": 40 for value in ALL_STRATA},
    }
    counts = {label: len(rows) for label, rows in partitions.items()}
    if counts != expected_counts:
        raise ValueError(f"development partition counts differ from protocol: {counts}")
    records = [_record(path, root) for path in mats]
    roles = select_training_roles(scenarios)
    return {
        "report": _record(report_path, root),
        "design": _record(design, root),
        "formal_model": {
            "path": str(model), "sha256": model_hash,
            "size_bytes": model.stat().st_size,
        },
        "trajectory_count": len(records),
        "trajectory_inventory_sha256": _canonical_hash(records),
        "trajectories": records,
        "report_summary": exact,
        "data_sha256": _data_sha256(scenarios),
        "selection_data_sha256": _data_sha256([*roles.train, *roles.validation]),
        "partition_counts": expected_counts,
    }


def _verified_gate_evidence(gate: Mapping[str, Any], gate_path: Path) -> list[dict[str, Any]]:
    evidence = gate.get("evidence")
    if not isinstance(evidence, dict) or not isinstance(evidence.get("files"), list) \
            or not evidence["files"]:
        raise ValueError("formal gate must record non-empty evaluation evidence hashes")
    result: list[dict[str, Any]] = []
    for item in evidence["files"]:
        if not isinstance(item, dict):
            raise ValueError("formal gate evidence entry must be an object")
        path = Path(str(item.get("path", ""))).resolve()
        if not path.is_file():
            raise ValueError("formal gate evaluation evidence file is missing")
        expected = _digest(item.get("sha256"), "formal gate evidence sha256")
        actual = _sha256(path)
        if expected != actual:
            raise ValueError("formal gate evidence hash has changed")
        if item.get("size_bytes") != path.stat().st_size:
            raise ValueError("formal gate evidence size has changed")
        result.append({"path": str(path), "sha256": actual,
                       "size_bytes": path.stat().st_size})
    return result


def _screen_treatment_provenance(
    run_dirs: Sequence[Path], prediction: Any,
) -> dict[str, Any]:
    """Return the exact public provenance emitted by the screen evaluator."""
    return {
        "run_dirs": [str(Path(value).resolve()) for value in run_dirs],
        "run_manifest_sha256": prediction.run_manifest_sha256,
        "checkpoint_sha256": prediction.checkpoint_sha256,
        "run_manifest_member_sha256":
            list(prediction.run_manifest_member_sha256),
        "checkpoint_member_sha256":
            list(prediction.checkpoint_member_sha256),
        "data_sha256": prediction.data_sha256,
        "selection_data_sha256": prediction.selection_data_sha256,
        "code_sha256": prediction.code_sha256,
        "normalizer_sha256": prediction.normalizer_sha256,
    }


def _validate_screen_treatment_provenance(
    actual: Mapping[str, Any], expected: Mapping[str, Any],
) -> None:
    if dict(actual) != dict(expected):
        raise ValueError(
            "screen treatment provenance differs from loaded run members"
        )


def _evaluation_json_hash(value: Mapping[str, Any]) -> str:
    """Hash JSON exactly as evaluation.write_evaluation_outputs does."""
    raw = (json.dumps(
        value, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False,
    ) + "\n").encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _screen_gate(path: Path, root: Path) -> dict[str, Any]:
    path = _required_path(
        path, root, "results/screen/gate_decision.json", "screen gate"
    )
    gate = _json(path)
    if gate.get("schema") != EVALUATION_SCHEMA or gate.get("decision") != "pass":
        raise ValueError("screen gate must be a passing registered development gate")
    if gate.get("phase") != "screen" \
            or gate.get("rule") != "fixed-screen-gate-no-adaptive-tuning" \
            or gate.get("thresholds") != SCREEN_THRESHOLDS:
        raise ValueError("screen gate phase must be screen")
    checks = gate.get("checks")
    if not isinstance(checks, dict) or not checks \
            or any(not isinstance(value, dict) or value.get("passed") is not True
                   for value in checks.values()):
        raise ValueError("screen gate requires every registered check to pass")
    counts = checks.get("ensemble_integrity", {}).get("member_counts")
    if not isinstance(counts, dict) or set(counts) != set(TREATMENT_SPECS) \
            or any(value != 2 for value in counts.values()):
        raise ValueError("screen gate must use exactly two registered seeds")
    output = path.parent
    actual_names = {item.name for item in output.iterdir() if item.is_file()}
    if actual_names != SCREEN_OUTPUT_ARTIFACTS \
            or any(item.is_dir() for item in output.iterdir()):
        raise ValueError("screen evidence bundle has missing or extra artifacts")
    metrics_path = output / "stratum_metrics.json"
    provenance_path = output / "provenance.json"
    rows_path = output / "per_scenario.csv"
    hashes_path = output / "hashes.json"
    metrics = _json(metrics_path)
    provenance = _json(provenance_path)
    hashes = _json(hashes_path)
    _exact_keys(hashes, {"schema", "sha256"}, "screen hash manifest")
    if hashes.get("schema") != EVALUATION_SCHEMA \
            or set(hashes.get("sha256", {})) != \
            SCREEN_OUTPUT_ARTIFACTS - {"hashes.json"}:
        raise ValueError("screen evidence hash manifest is incomplete")
    for filename, digest in hashes["sha256"].items():
        artifact = output / filename
        if _digest(digest, f"screen {filename} hash") != _sha256(artifact):
            raise ValueError("screen evidence artifact hash mismatch")
    scenarios = load_dataset(
        root / "data/development",
        expected_csv_sha256=_sha256(
            root / "data/development/development_scenarios.csv"
        ),
        strict=True,
    )
    if len(scenarios) != 950:
        raise ValueError("screen evidence requires strict 950-scenario development data")
    batch = batch_from_scenarios(scenarios)
    mapping: dict[str, tuple[Path, ...]] = {}
    treatment_provenance = provenance.get("treatments")
    cli_args = provenance.get("cli_args")
    if not isinstance(cli_args, dict) or cli_args != {
        "phase": "screen",
        "data_dir": str((root / "data/development").resolve()),
        "output_dir": str(output.resolve()),
        "device": "cpu",
    }:
        raise ValueError("screen execution must use the fixed CPU paths")
    if provenance.get("phase") != "screen" \
            or provenance.get("dataset_sha256") != batch.all_data_sha256 \
            or provenance.get("selection_data_sha256") != batch.selection_data_sha256 \
            or provenance.get("design_sha256") != batch.design_sha256 \
            or not isinstance(treatment_provenance, dict) \
            or set(treatment_provenance) != set(TREATMENT_SPECS):
        raise ValueError("screen execution/data provenance is not fixed")
    for name, (arm, objective) in TREATMENT_SPECS.items():
        expected_specs = [
            spec for spec in planned_runs("screen")
            if spec.model_arm == arm and spec.objective == objective
        ]
        expected_paths = tuple(
            (root / "runs/screen" / spec.name).resolve()
            for spec in expected_specs
        )
        item = treatment_provenance[name]
        if not isinstance(item, dict) \
                or item.get("run_dirs") != [str(value) for value in expected_paths]:
            raise ValueError("screen provenance does not use fixed registered runs")
        mapping[name] = expected_paths
    predictions = {
        name: load_treatment_prediction_from_runs(
            mapping[name], batch, expected_arm=arm,
            expected_objective=objective, expected_phase="screen", device="cpu",
        )
        for name, (arm, objective) in TREATMENT_SPECS.items()
    }
    for name in TREATMENT_SPECS:
        expected_item = _screen_treatment_provenance(
            mapping[name], predictions[name]
        )
        _validate_screen_treatment_provenance(
            treatment_provenance[name], expected_item
        )
    _exact_keys(provenance, {
        "phase", "dataset_sha256", "selection_data_sha256", "design_sha256",
        "cli_args", "treatments", "provenance_sha256",
    }, "screen provenance")
    unsigned_provenance = {
        key: value for key, value in provenance.items()
        if key != "provenance_sha256"
    }
    if _digest(provenance.get("provenance_sha256"),
               "screen provenance hash") != \
            _evaluation_json_hash(unsigned_provenance):
        raise ValueError("screen provenance self-hash mismatch")
    canonical = evaluate_screen_gate(batch, predictions)
    if canonical.gate_decision != gate or canonical.stratum_metrics != metrics:
        raise ValueError("screen checks/metrics do not reproduce from fixed runs")
    buffer = io.StringIO(newline="")
    fieldnames = [
        "treatment", "scenario_id", "config_id", "stratum", "v_pu_rmse",
        "v_dc_rmse", "soc_rmse", "soc_simultaneous_covered",
        "soc_normalized_width",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(
        canonical.per_scenario,
        key=lambda row: (str(row["treatment"]), int(row["scenario_id"])),
    ))
    if rows_path.read_text(encoding="utf-8") != buffer.getvalue():
        raise ValueError("screen scenario rows do not reproduce from fixed runs")
    _exact_keys(gate, {
        "schema", "phase", "decision", "rule", "thresholds", "checks",
    }, "screen gate")
    _exact_keys(metrics, {
        "schema", "analysis_unit", "seed_is_not_an_analysis_unit",
        "time_point_is_not_an_analysis_unit", "ood_strata_equal_weighted",
        "by_treatment", "config_cluster_summary", "calibration_provenance",
    }, "screen metrics")
    return {
        "artifact": _record(path, root), "member_count": 2,
        "decision": "pass", "phase": "screen",
        "evidence": [_record(output / name, root)
                     for name in sorted(SCREEN_OUTPUT_ARTIFACTS)],
        "canonical_semantics_sha256": _canonical_hash({
            "gate": canonical.gate_decision,
            "metrics": canonical.stratum_metrics,
            "rows_sha256": _sha256(rows_path),
        }),
    }


def _formal_gate(path: Path, root: Path,
                 selected_nonphysical_baseline: str) -> dict[str, Any]:
    path = _required_path(
        path, root, "results/formal/gate_decision.json", "formal gate"
    )
    gate = _json(path)
    if gate.get("schema") != CONFIRMATION_SCHEMA or gate.get("phase") != "formal":
        raise ValueError("formal gate must have confirmation schema and formal phase")
    if gate.get("decision") != "pass" or gate.get("rule") != \
            "locked-formal-development-confirmation":
        raise ValueError("formal gate must be a fixed passing five-seed decision")
    seeds = tuple(gate.get("registered_ensemble_seeds", ()))
    if seeds != REGISTERED_SEEDS:
        raise ValueError("formal gate must use all five registered ensemble seeds")
    if gate.get("selected_nonphysical_baseline") != selected_nonphysical_baseline:
        raise ValueError("formal gate nonphysical baseline differs from method-lock choice")
    primary = gate.get("primary_family")
    if not isinstance(primary, dict) or primary.get("passed") is not True \
            or primary.get("holm_fwer") != 0.05:
        raise ValueError("formal primary Holm family did not pass")
    expected_names = {
        "M_GDRO_vs_B1_ERM",
        f"M_GDRO_vs_{selected_nonphysical_baseline}",
    }
    comparisons = primary.get("comparisons")
    if not isinstance(comparisons, dict) or set(comparisons) != expected_names:
        raise ValueError("formal primary comparisons are incomplete")
    for item in comparisons.values():
        if not isinstance(item, dict) or item.get("passed") is not True \
                or float(item.get("relative_improvement", -math.inf)) < 0.15 \
                or float(item.get("holm_adjusted_ci_upper", math.inf)) >= 0 \
                or float(item.get("holm_adjusted_p_value", math.inf)) > 0.05:
            raise ValueError("formal 15%/Holm/cluster-bootstrap primary gate failed")
    if gate.get("stratum_robustness", {}).get("passed") is not True \
            or gate.get("id_noninferiority", {}).get("passed") is not True:
        raise ValueError("formal stratum robustness or ID noninferiority failed")
    uncertainty = gate.get("uncertainty_gate", {})
    coverage = uncertainty.get("coverage", {})
    width = uncertainty.get("width", {})
    ratio = width.get("ratio")
    if ratio is None:
        reduction = float(width.get("relative_reduction", -math.inf))
        ratio = 1.0 - reduction
    if uncertainty.get("passed") is not True or coverage.get("passed") is not True \
            or float(coverage.get("wilson_lower", -math.inf)) < 0.85 \
            or width.get("passed") is not True or float(ratio) > 0.90:
        raise ValueError("formal UQ gate must satisfy coverage .85 and width ratio <=.90")
    audit = gate.get("analysis_audit")
    expected_audit = {
        "analysis_unit": "scenario", "cluster_unit": "config",
        "seed_is_not_an_analysis_unit": True,
        "time_point_is_not_an_analysis_unit": True,
        "ood_strata_equal_weighted": True,
        "p_value_method":
            "paired-config-cluster-sign-flip-randomization-one-sided",
    }
    if not isinstance(audit, dict) or set(audit) != {
        *expected_audit, "bootstrap_resamples", "bootstrap_seed",
    } or any(audit.get(key) != value for key, value in expected_audit.items()) \
            or audit.get("bootstrap_resamples") != FORMAL_BOOTSTRAP_RESAMPLES \
            or audit.get("bootstrap_seed") != FORMAL_BOOTSTRAP_SEED:
        raise ValueError("formal gate analysis audit permits pseudo-replication")
    evidence = _verified_gate_evidence(gate, path)
    if len(evidence) != 1:
        raise ValueError("formal gate must bind exactly one canonical metrics artifact")
    expected_metrics = (root / "results/formal/formal_scenario_metrics.json").resolve()
    if Path(evidence[0]["path"]).resolve() != expected_metrics:
        raise ValueError("formal gate evidence must use results/formal canonical metrics")
    metrics_payload = _json(expected_metrics)
    if metrics_payload.get("schema") != "stage2-final-scenario-metrics-v1" \
            or metrics_payload.get("phase") != "formal":
        raise ValueError("formal metrics have the wrong schema or phase")
    provenance = metrics_payload.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("formal metrics require complete provenance")
    data = confirmation_data_from_json(expected_metrics)
    canonical = validate_confirmation_data(data, strict_final=False)
    reference = canonical["M_GDRO"]
    counts = {
        stratum: int(np.count_nonzero(reference.strata == stratum))
        for stratum in ALL_STRATA
    }
    if counts != {stratum: 40 for stratum in ALL_STRATA}:
        raise ValueError("formal metrics require exactly 40 scenarios per stratum")
    recomputed = analyze_confirmation(
        data, n_resamples=FORMAL_BOOTSTRAP_RESAMPLES,
        bootstrap_seed=FORMAL_BOOTSTRAP_SEED, strict_final=False, phase="formal",
    )
    recomputed["evidence"] = gate.get("evidence")
    if _canonical_bytes(recomputed) != _canonical_bytes(gate):
        raise ValueError("formal gate does not equal fixed-seed confirmation recomputation")
    return {
        "artifact": _record(path, root), "member_count": 5,
        "decision": "pass", "phase": "formal",
        "evidence": evidence,
    }


def _bind_formal_metrics_to_runs(root: Path, data_audit: Mapping[str, Any],
                                 runs: Sequence[Mapping[str, Any]],
                                 selected: str) -> dict[str, Any]:
    metrics_path = root / "results/formal/formal_scenario_metrics.json"
    payload = _json(metrics_path)
    if payload.get("schema") != "stage2-final-scenario-metrics-v1" \
            or payload.get("phase") != "formal" \
            or payload.get("analysis_unit") != "scenario" \
            or payload.get("seed_aggregation") != \
            "five-member-ensemble-before-scenario-metrics" \
            or payload.get("time_aggregation") != "full-trajectory-before-inference" \
            or payload.get("selected_nonphysical_baseline") != selected:
        raise ValueError("formal metrics identity/selection semantics are not registered")
    selection = payload.get("baseline_selection")
    expected_selection = {
        "rule": "minimum-equal-weighted-four-ood-strata-soc-rmse",
        "tie_break": "lexicographic-treatment-name",
        "uses_calibration_data": False,
        "uses_final_data": False,
    }
    if not isinstance(selection, dict) or any(
        selection.get(key) != value for key, value in expected_selection.items()
    ) or set(selection.get("candidate_scores", ())) != {"B3_ERM", "B4_ERM"}:
        raise ValueError("formal metrics baseline selection rule is not fixed")
    provenance = payload.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("formal metrics provenance is missing")
    shared = runs[0]
    expected_top = {
        "dataset_sha256": data_audit["data_sha256"],
        "selection_data_sha256": data_audit["selection_data_sha256"],
        "design_sha256": data_audit["design"]["sha256"],
        "code_sha256": shared["code_sha256"],
        "normalizer_sha256": shared["normalizer_sha256"],
    }
    if any(provenance.get(key) != value for key, value in expected_top.items()):
        raise ValueError("formal metrics data/design/code/normalizer provenance mismatch")
    execution = provenance.get("execution")
    if not isinstance(execution, Mapping):
        raise ValueError("formal metrics require fixed execution provenance")
    development_report = _json(root / "data/development/development_report.json")
    _validate_formal_execution(execution, root, development_report)
    treatments = payload.get("treatments")
    if not isinstance(treatments, dict) or set(treatments) != set(TREATMENT_SPECS):
        raise ValueError("formal metrics require exactly four primary treatments")
    run_map = {item["name"]: item for item in runs}
    for treatment, (arm, objective) in TREATMENT_SPECS.items():
        item = treatments[treatment]
        if not isinstance(item, dict) or item.get("treatment") != treatment \
                or item.get("ensemble_seeds") != list(REGISTERED_SEEDS):
            raise ValueError("formal metrics treatment/seeds are not registered")
        specs = [spec for spec in planned_runs("formal")
                 if spec.model_arm == arm and spec.objective == objective]
        manifests = tuple(
            run_map[spec.name]["manifest"]["sha256"] for spec in specs
        )
        checkpoints = tuple(
            run_map[spec.name]["best_checkpoint"]["sha256"] for spec in specs
        )
        if item.get("run_manifest_member_sha256") != list(manifests) \
                or item.get("checkpoint_member_sha256") != list(checkpoints) \
                or item.get("run_manifest_sha256") != \
                hashlib.sha256("".join(manifests).encode("ascii")).hexdigest() \
                or item.get("checkpoint_sha256") != \
                hashlib.sha256("".join(checkpoints).encode("ascii")).hexdigest():
            raise ValueError("formal metrics are not bound to actual five-seed runs")
    calibrators = _extract_formal_calibrators(payload)
    for treatment, calibrator in calibrators.items():
        if not isinstance(calibrator, dict) \
                or calibrator.get("schema") != "stage2-mondrian-conformal-v1" \
                or calibrator.get("alpha") != 0.10 \
                or calibrator.get("epsilon") != 1.0e-6 \
                or calibrator.get("counts") != {value: 50 for value in ALL_STRATA} \
                or calibrator.get("calibration_design_sha256") != \
                data_audit["design"]["sha256"]:
            raise ValueError(f"formal metrics {treatment} calibrator provenance mismatch")
        for field in (
            "calibration_ids_sha256", "calibration_identities_sha256",
            "calibration_payload_sha256", "noncalibration_identities_sha256",
        ):
            _digest(calibrator.get(field), f"formal calibrator {field}")
    scenarios = load_dataset(
        root / "data/development",
        expected_csv_sha256=data_audit["design"]["sha256"], strict=True,
    )
    batch = batch_from_scenarios(scenarios)
    predictions = {}
    for treatment, (arm, objective) in TREATMENT_SPECS.items():
        specs = [spec for spec in planned_runs("formal")
                 if spec.model_arm == arm and spec.objective == objective]
        predictions[treatment] = load_treatment_prediction_from_runs(
            [root / "runs/formal" / spec.name for spec in specs], batch,
            expected_arm=arm, expected_objective=objective,
            expected_phase="formal", device="cpu",
        )
    canonical = build_formal_confirmation_payload(batch, predictions)
    # Execution details are deliberately excluded from prediction semantics,
    # but every canonical endpoint, calibrator and provenance digest must be
    # byte-for-byte reproducible from the locked data and checkpoints.
    actual_semantic = copy.deepcopy(payload)
    canonical_semantic = copy.deepcopy(canonical)
    actual_semantic.get("provenance", {}).pop("execution", None)
    canonical_semantic.get("provenance", {}).pop("execution", None)
    if _canonical_bytes(actual_semantic) != _canonical_bytes(canonical_semantic):
        raise ValueError("formal metrics do not reproduce from actual checkpoints/data")
    return {
        "artifact": _record(metrics_path, root), "provenance": expected_top,
        "canonical_semantics_sha256": _canonical_hash(canonical_semantic),
        "calibrators_sha256": _canonical_hash(calibrators),
    }


def _checkpoint(path: Path, manifest: Mapping[str, Any], expected_arm: str,
                expected_resume: str, *, expected_kind: str) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"run is missing selected checkpoint {path.name}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # corruption is converted to a fail-closed audit error
        raise ValueError(f"invalid checkpoint {path}") from exc
    if not isinstance(payload, dict) or payload.get("schema") != TRAIN_CHECKPOINT_SCHEMA:
        raise ValueError("selected checkpoint has the wrong schema")
    if payload.get("architecture") != ARM_ARCHITECTURES[expected_arm]:
        raise ValueError("selected checkpoint architecture mismatch")
    if _digest(payload.get("resume_fingerprint"), "checkpoint resume_fingerprint") \
            != expected_resume:
        raise ValueError("checkpoint resume fingerprint differs from manifest")
    state = payload.get("state_dict")
    if not isinstance(state, dict) or not state:
        raise ValueError("selected checkpoint state_dict is missing")
    model = build_model(expected_arm)
    try:
        model.load_state_dict(state, strict=True)
    except Exception as exc:
        raise ValueError("selected checkpoint state_dict is incompatible") from exc
    if any(not value.detach().isfinite().all().item() for value in state.values()):
        raise ValueError("selected checkpoint parameters must be finite")
    actual_state_hash = _tensor_sha256(state)
    if _digest(payload.get("state_dict_sha256"), "checkpoint state_dict hash") \
            != actual_state_hash:
        raise ValueError("checkpoint state_dict hash does not match its payload")
    step = payload.get("step")
    if isinstance(step, bool) or not isinstance(step, int) or step <= 0:
        raise ValueError("checkpoint step must be a positive integer")
    best_step = payload.get("best_step")
    best_value = payload.get("best_value")
    if isinstance(best_step, bool) or not isinstance(best_step, int) or best_step <= 0 \
            or not isinstance(best_value, (int, float)) \
            or not math.isfinite(float(best_value)):
        raise ValueError("selected checkpoint has invalid selection metadata")
    if expected_kind == "best" and step != best_step:
        raise ValueError("best checkpoint step must exactly equal best_step")
    if expected_kind == "last" and step != FORMAL_STEPS:
        raise ValueError("last checkpoint step must equal the formal 12000-step budget")
    return {
        "filename": path.name, "sha256": _sha256(path),
        "size_bytes": path.stat().st_size, "best_step": int(best_step),
        "best_value": float(best_value),
        "selection_metric": "id_val_normalised_mse",
        "step": int(step), "state_dict_sha256": actual_state_hash,
    }


def _require_distinct_best_states(runs: Sequence[Mapping[str, Any]]) -> None:
    """Reject duplicated learned members within any five-seed treatment."""
    by_treatment: dict[str, list[str]] = {}
    for run in runs:
        treatment = str(run.get("treatment", ""))
        checkpoint = run.get("best_checkpoint")
        if not isinstance(checkpoint, Mapping):
            raise ValueError("formal best checkpoint record is missing")
        state_hash = _digest(
            checkpoint.get("state_dict_sha256"), "best checkpoint state hash"
        )
        by_treatment.setdefault(treatment, []).append(state_hash)
    for treatment, values in by_treatment.items():
        if len(values) > 1 and len(set(values)) != len(values):
            raise ValueError(
                f"{treatment} five-seed best checkpoint states must be distinct"
            )


def _validate_runtime_records(
    environment: Mapping[str, Any], gpu: Mapping[str, Any], *, expected_device: str,
) -> None:
    """Bind run environment records to the exact current CPU/CUDA runtime."""
    expected_environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pid_threads": torch.get_num_threads(),
    }
    if dict(environment) != expected_environment:
        raise ValueError("formal environment record differs from current runtime")
    if expected_device == "cpu":
        expected_gpu = {
            "device": "cpu", "cuda_available": torch.cuda.is_available(),
        }
    elif expected_device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("recorded CUDA training runtime is unavailable")
        device = torch.device("cuda")
        properties = torch.cuda.get_device_properties(device)
        expected_gpu = {
            "name": properties.name,
            "total_memory_bytes": int(properties.total_memory),
            "capability": list(torch.cuda.get_device_capability(device)),
            "cuda_runtime": torch.version.cuda,
        }
    else:
        raise ValueError("runtime device must be exactly cpu or cuda")
    if dict(gpu) != expected_gpu:
        raise ValueError("formal CPU/GPU runtime record differs from current runtime")


def _expected_formal_execution(
    root: Path, development_report: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "phase": "formal", "device": "cpu",
        "data_dir": str((root / "data/development").resolve()),
        "development_report": copy.deepcopy(dict(development_report)),
        "output_dir": str((root / "results/formal").resolve()),
        "run_dirs": {
            name: [
                str((root / "runs/formal" / spec.name).resolve())
                for spec in planned_runs("formal")
                if spec.model_arm == arm and spec.objective == objective
            ]
            for name, (arm, objective) in TREATMENT_SPECS.items()
        },
    }


def _validate_formal_execution(
    execution: Mapping[str, Any], root: Path,
    development_report: Mapping[str, Any],
) -> None:
    if dict(execution) != _expected_formal_execution(root, development_report):
        raise ValueError("formal execution provenance must use fixed CPU paths and runs")


def _extract_formal_calibrators(
    formal_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    provenance = formal_metrics.get("provenance")
    records = provenance.get("calibrators") if isinstance(provenance, Mapping) \
        else None
    if not isinstance(records, dict) or set(records) != set(TREATMENT_SPECS):
        raise ValueError("formal metrics require four canonical calibrators")
    for name in TREATMENT_SPECS:
        calibrator_from_record(records[name])
    return copy.deepcopy(records)


def _manifest_semantic_records(
    train_rows: Sequence[Any], validation_rows: Sequence[Any],
    held_out_rows: Sequence[Any], *, design_sha256: str, model_arm: str,
) -> dict[str, Any]:
    roles = {
        "train": list(train_rows), "validation": list(validation_rows),
        "held_out": list(held_out_rows),
    }
    return {
        "scenario_ids": {
            role: [int(row.sid) for row in rows] for role, rows in roles.items()
        },
        "scenario_identities": {
            role: [
                {"design_sha256": design_sha256, "sid": int(row.sid)}
                for row in rows
            ] for role, rows in roles.items()
        },
        "config_ids": {
            role: sorted({int(row.config_id) for row in rows})
            for role, rows in roles.items()
        },
        "event_ids": {
            role: sorted({int(row.event_id) for row in rows})
            for role, rows in roles.items()
        },
        "regime_grouper": fit_regime_grouper(train_rows).to_dict(),
        "parameters": count_parameters(build_model(model_arm)),
    }


def _validate_manifest_semantic_records(
    manifest: Mapping[str, Any], expected: Mapping[str, Any],
) -> None:
    if any(manifest.get(field) != value for field, value in expected.items()):
        raise ValueError("formal manifest semantic records differ from actual data")


def _formal_runs(inputs: MethodLockInputs, root: Path,
                 data_audit: Mapping[str, Any]) -> list[dict[str, Any]]:
    formal_root = _required_path(
        inputs.formal_runs_root, root, "runs/formal", "formal runs root"
    )
    specs = planned_runs("formal")
    if len(specs) != 30 or {
        (spec.model_arm, spec.objective) for spec in specs
    } != set(FORMAL_TREATMENTS):
        raise ValueError("registered formal run matrix must remain six treatments x five seeds")
    expected_names = {spec.name for spec in specs}
    actual_names = {path.name for path in formal_root.iterdir() if path.is_dir()}
    if actual_names != expected_names:
        raise ValueError("formal run inventory differs from the registered 30-run matrix")
    root_files = {path.name for path in formal_root.iterdir() if path.is_file()}
    if root_files != {"suite_summary.json"}:
        raise ValueError("formal run root must contain exactly suite_summary.json")
    try:
        suite_summary = json.loads(
            (formal_root / "suite_summary.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("formal suite_summary.json is invalid") from exc
    if not isinstance(suite_summary, list) or len(suite_summary) != 30:
        raise ValueError("formal suite summary must contain exactly 30 entries")
    results: list[dict[str, Any]] = []
    shared_provenance: dict[str, str] | None = None
    treatment_contracts: dict[tuple[str, str], str] = {}
    scenarios = load_dataset(
        root / "data/development",
        expected_csv_sha256=data_audit["design"]["sha256"], strict=True,
    )
    roles = select_training_roles(scenarios)
    normalizer_actual = Normalizer.fit(roles.train)
    expected_code_sha = _code_sha256()
    formal_config_path = root / "pinn/configs/formal.yaml"
    with formal_config_path.open(encoding="utf-8") as handle:
        registered_base = yaml.safe_load(handle)
    if not isinstance(registered_base, dict):
        raise ValueError("formal config must contain a mapping")
    expected_environment: dict[str, Any] | None = None
    expected_gpu: dict[str, Any] | None = None
    for spec in specs:
        run_dir = formal_root / spec.name
        actual_files = {path.name for path in run_dir.iterdir() if path.is_file()}
        actual_subdirs = [path.name for path in run_dir.iterdir() if path.is_dir()]
        if actual_files != RUN_ARTIFACTS or actual_subdirs:
            raise ValueError(f"formal run inventory has extra/missing artifacts: {spec.name}")
        manifest_path = run_dir / "run_manifest.json"
        manifest = _json(manifest_path)
        if manifest.get("schema") != MANIFEST_SCHEMA \
                or manifest.get("phase") != "formal" \
                or manifest.get("study") != _method_policy(
                    "B3_ERM")["study"] \
                or manifest.get("model_arm") != spec.model_arm \
                or manifest.get("architecture") != ARM_ARCHITECTURES[spec.model_arm] \
                or manifest.get("risk_objective") != spec.objective:
            raise ValueError(f"formal manifest identity mismatch for {spec.name}")
        seeds = manifest.get("seeds")
        expected_seeds = {
            "init": spec.init_seed, "sample": spec.sample_seed,
            "physics": spec.physics_seed,
        }
        if seeds != expected_seeds:
            raise ValueError(f"formal manifest seeds differ for {spec.name}")
        if manifest.get("checkpoint_selection_roles") != ["id_val"] \
                or set(manifest.get("excluded_from_fit_and_selection_roles", ())) \
                != {"calib", "dev"}:
            raise ValueError("formal checkpoint selection roles are not locked")
        normalizer = manifest.get("normalizer")
        if not isinstance(normalizer, dict) or normalizer.get("fit_roles") != ["id_train"]:
            raise ValueError("formal normalizer is not fit exclusively on id_train")
        config = manifest.get("config")
        hashes = manifest.get("hashes")
        if not isinstance(config, dict) or not isinstance(hashes, dict):
            raise ValueError("formal manifest config/hash provenance is missing")
        if _canonical_hash(config) != _digest(hashes.get("config_sha256"),
                                               "manifest config_sha256"):
            raise ValueError("formal manifest config hash mismatch")
        expected_config = copy.deepcopy(registered_base)
        expected_config.update({
            "model_arm": spec.model_arm, "phase": "formal",
            "objective": spec.objective,
            "seeds": expected_seeds,
        })
        expected_config["train"].update({
            "steps": spec.steps, "batch_size": spec.batch_size,
            "grad_accum_steps": spec.grad_accum_steps,
            "physics_scenarios": spec.physics_scenarios,
            "physics_grid": spec.physics_grid,
        })
        if config != expected_config or spec.steps != FORMAL_STEPS \
                or config.get("phase") != "formal" \
                or config.get("train", {}).get("steps") != FORMAL_STEPS \
                or config.get("train", {}).get("patience") != 0:
            raise ValueError("formal config/budget must equal the registered 12000-step protocol")
        expected_semantics = _manifest_semantic_records(
            roles.train, roles.validation, roles.held_out,
            design_sha256=data_audit["design"]["sha256"],
            model_arm=spec.model_arm,
        )
        _validate_manifest_semantic_records(manifest, expected_semantics)
        provenance = {
            key: _digest(hashes.get(key), key)
            for key in (
                "data_sha256", "selection_data_sha256", "code_sha256",
                "normalizer_sha256",
            )
        }
        if provenance["data_sha256"] != data_audit["data_sha256"] \
                or provenance["selection_data_sha256"] != \
                data_audit["selection_data_sha256"] \
                or provenance["code_sha256"] != expected_code_sha:
            raise ValueError("formal data/selection/code provenance is not actual")
        normalizer = manifest.get("normalizer")
        normalizer_payload = {key: value for key, value in normalizer.items()
                              if key != "fit_roles"}
        try:
            parsed_normalizer = Normalizer.from_dict(normalizer_payload)
        except Exception as exc:
            raise ValueError("formal normalizer payload is invalid") from exc
        if parsed_normalizer.to_dict() != normalizer_actual.to_dict() \
                or provenance["normalizer_sha256"] != \
                _json_sha256(normalizer_actual.to_dict()):
            raise ValueError("formal normalizer does not match actual id_train data")
        if _json_sha256(manifest.get("environment")) != \
                _digest(hashes.get("environment_sha256"), "environment_sha256") \
                or _json_sha256(manifest.get("gpu")) != \
                _digest(hashes.get("gpu_sha256"), "gpu_sha256"):
            raise ValueError("formal environment/GPU hashes do not match payloads")
        environment_record = manifest.get("environment")
        gpu_record = manifest.get("gpu")
        if not isinstance(environment_record, dict) or not isinstance(gpu_record, dict):
            raise ValueError("formal environment/GPU records must be objects")
        training_device = "cuda" if "name" in gpu_record else "cpu"
        _validate_runtime_records(
            environment_record, gpu_record, expected_device=training_device
        )
        if expected_environment is None:
            expected_environment = copy.deepcopy(environment_record)
            expected_gpu = copy.deepcopy(gpu_record)
        elif environment_record != expected_environment or gpu_record != expected_gpu:
            raise ValueError("formal runs do not share one environment/GPU runtime")
        expected_resume = _json_sha256(_resume_contract(
            config, data_sha256=data_audit["selection_data_sha256"],
            code_sha256=expected_code_sha, normalizer=normalizer_actual,
        ))
        if _digest(hashes.get("resume_fingerprint"), "resume_fingerprint") \
                != expected_resume:
            raise ValueError("formal resume fingerprint does not match actual contract")
        if shared_provenance is None:
            shared_provenance = provenance
        elif provenance != shared_provenance:
            raise ValueError("formal runs do not share data/code/normalizer provenance")
        seed_free = copy.deepcopy(config)
        seed_free.pop("seeds", None)
        contract = _canonical_hash({
            "model_arm": spec.model_arm, "objective": spec.objective,
            "config": seed_free, **provenance,
        })
        key = (spec.model_arm, spec.objective)
        prior = treatment_contracts.get(key)
        if prior is not None and prior != contract:
            raise ValueError("five seeds within a treatment do not share one training contract")
        treatment_contracts[key] = contract
        resume = expected_resume
        best = _checkpoint(
            run_dir / "best.pt", manifest, spec.model_arm, resume,
            expected_kind="best",
        )
        last_path = run_dir / "last.pt"
        last = _checkpoint(
            last_path, manifest, spec.model_arm, resume, expected_kind="last"
        )
        if last["step"] != FORMAL_STEPS or last["best_step"] != best["best_step"] \
                or not math.isclose(last["best_value"], best["best_value"],
                                    rel_tol=0.0, abs_tol=0.0):
            raise ValueError("formal last checkpoint must prove complete 12000-step training")
        summary_path = run_dir / "train_summary.json"
        summary = _json(summary_path)
        if summary.get("checkpoint_metric") != "id_val_normalised_mse" \
                or summary.get("best_step") != best["best_step"] \
                or not isinstance(summary.get("completed_step"), int) \
                or summary["completed_step"] != FORMAL_STEPS \
                or not math.isclose(float(summary.get("best_validation_loss", math.nan)),
                                    best["best_value"], rel_tol=0.0, abs_tol=0.0):
            raise ValueError("formal run summary/checkpoint selection mismatch")
        results.append({
            "name": spec.name, "treatment": f"{spec.model_arm}_{spec.objective}",
            "arm": spec.model_arm, "objective": spec.objective,
            "init_seed": spec.init_seed, "sample_seed": spec.sample_seed,
            "physics_seed": spec.physics_seed,
            "training_contract_sha256": contract,
            "manifest": _record(manifest_path, root), "best_checkpoint": best,
            "last_checkpoint": _record(last_path, root),
            "last_checkpoint_state_dict_sha256": last["state_dict_sha256"],
            "train_summary": _record(summary_path, root),
            "environment_sha256": _digest(hashes.get("environment_sha256"),
                                                   "environment_sha256"),
            "gpu_sha256": _digest(hashes.get("gpu_sha256"), "gpu_sha256"),
            "data_sha256": provenance["data_sha256"],
            "selection_data_sha256": provenance["selection_data_sha256"],
            "code_sha256": provenance["code_sha256"],
            "normalizer_sha256": provenance["normalizer_sha256"],
        })
    _require_distinct_best_states(results)
    summary_by_name = {
        item.get("name"): item for item in suite_summary if isinstance(item, dict)
    }
    if set(summary_by_name) != expected_names or len(summary_by_name) != 30:
        raise ValueError("formal suite summary identities differ from registered matrix")
    for item in results:
        summary_item = summary_by_name[item["name"]]
        if summary_item.get("model_arm") != item["arm"] \
                or summary_item.get("objective") != item["objective"] \
                or summary_item.get("best_step") != item["best_checkpoint"]["best_step"] \
                or not math.isclose(
                    float(summary_item.get("best_validation_loss", math.nan)),
                    item["best_checkpoint"]["best_value"], rel_tol=0.0, abs_tol=0.0,
                ) or summary_item.get("model_state_sha256") != \
                item["last_checkpoint_state_dict_sha256"]:
            raise ValueError("formal suite summary differs from run checkpoints")
    return results


def _method_policy(selected: str) -> dict[str, Any]:
    return {
        "study": "unified-fixed-condition-engineering-closure-and-multicontext-ood-uq",
        "proposed_treatment": "M_GDRO",
        "registered_seeds": list(REGISTERED_SEEDS),
        "checkpoint_selection": "minimum id_val normalised MSE",
        "selected_nonphysical_baseline": selected,
        "calibration_policy": {
            "method": "scenario-level Mondrian split conformal",
            "alpha": 0.10,
            "score": "max_t |truth-ensemble_mean|/(ensemble_std+epsilon)",
            "strata": ["id", "grid", "load", "storage", "compound"],
            "primary_coverage": "simultaneous whole-SOC-trajectory",
        },
        "primary_endpoints": [
            "equal-four-OOD-stratum scenario SOC RMSE",
            "90% simultaneous whole-SOC-trajectory coverage",
            "normalised SOC interval width",
        ],
        "statistical_plan": {
            "analysis_unit": "scenario", "cluster_unit": "plant config",
            "bootstrap_role": (
                "paired configuration-clustered OOD-stratified confidence "
                "intervals only"
            ),
            "bootstrap_resamples": 10_000,
            "p_value_method":
                "paired-config-cluster-sign-flip-randomization-one-sided",
            "primary_multiplicity": "Holm FWER 0.05",
            "key_secondary_gate": "primary family before within-family Holm",
            "exploratory_multiplicity": "BH FDR 0.05",
            "minimum_primary_improvement": 0.15,
            "primary_ci_requirement": "Holm-adjusted upper bound < 0",
            "minimum_improved_ood_strata": 3,
            "maximum_ood_stratum_degradation": 0.10,
            "id_noninferiority_margin": 0.05,
            "coverage_wilson_lower": 0.85,
            "minimum_interval_width_reduction": 0.10,
        },
        "bootstrap_resamples": 10_000,
        "post_lock_rule": "one blind final test; no tuning after unblinding",
        "stage1_evidence_boundary": {
            "engineering_23_of_23_retained": True,
            "historical_pinn_dc_link_capacitance_f": 0.12,
            "formal_slx_and_stage2_dc_link_capacitance_f": 1.2,
            "historical_closure_role": "motivation-diagnostic-only",
            "excluded_from_confirmatory_physics_and_b0_comparisons": True,
        },
    }


def _artifact_hash(payload: Mapping[str, Any]) -> str:
    value = copy.deepcopy(dict(payload))
    value.pop("artifact_sha256", None)
    return _canonical_hash(value)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _exclusive_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    try:
        descriptor = os.open(path, flags, 0o600)
    except FileExistsError as exc:
        raise ValueError(f"one-shot artifact already exists: {path}") from exc
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(json.dumps(
            payload, ensure_ascii=False, sort_keys=True, indent=2,
            allow_nan=False,
        ).encode("utf-8") + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def _publish_method_lock_once(root: Path, payload: Mapping[str, Any]) -> Path:
    """Acquire an external claim, then create the immutable production lock once."""
    root = Path(root).resolve()
    path = root / METHOD_LOCK_RELATIVE
    claim_path = root / METHOD_LOCK_CLAIM_RELATIVE
    receipt_path = root / METHOD_LOCK_RECEIPT_RELATIVE
    if path.exists() or claim_path.exists() or receipt_path.exists():
        raise ValueError("method-lock one-shot artifact or claim already exists")
    claim = {
        "schema": "stage2-method-lock-creation-claim-v2",
        "status": "claimed",
        "method_lock_artifact_sha256": _digest(
            payload.get("artifact_sha256"), "method lock artifact hash"
        ),
        "target": str(path),
    }
    _exclusive_json(claim_path, claim)
    try:
        _exclusive_json(path, payload)
        receipt = {
            "schema": "stage2-method-lock-publish-receipt-v1",
            "status": "published",
            "method_lock_artifact_sha256": claim[
                "method_lock_artifact_sha256"
            ],
            "method_lock_file_sha256": _sha256(path),
            "method_lock_size_bytes": path.stat().st_size,
            "creation_claim_sha256": _sha256(claim_path),
            "target": str(path),
        }
        _exclusive_json(receipt_path, receipt)
    except Exception:
        # The external claim is intentionally retained.  A failed first attempt
        # is never silently retried or overwritten.
        raise
    return path


def create_method_lock(inputs: MethodLockInputs, output_path: str | Path) -> dict[str, Any]:
    """Audit every registered input, then atomically write one immutable lock."""
    root = Path(inputs.stage2_root).resolve()
    output = Path(output_path).resolve()
    expected_output = (root / METHOD_LOCK_RELATIVE).resolve()
    if output != expected_output:
        raise ValueError("method lock output must use fixed results/method_lock.json")
    if output.exists() or (root / METHOD_LOCK_CLAIM_RELATIVE).exists() \
            or (root / METHOD_LOCK_RECEIPT_RELATIVE).exists():
        raise ValueError("method-lock one-shot artifact or claim already exists")
    if inputs.selected_nonphysical_baseline not in {"B3_ERM", "B4_ERM"}:
        raise ValueError("selected nonphysical baseline must be B3_ERM or B4_ERM")
    data = _verify_data(inputs, root)
    screen = _screen_gate(inputs.screen_gate, root)
    formal = _formal_gate(
        inputs.formal_gate, root, inputs.selected_nonphysical_baseline
    )
    runs = _formal_runs(inputs, root, data)
    metrics_binding = _bind_formal_metrics_to_runs(
        root, data, runs, inputs.selected_nonphysical_baseline
    )
    metrics_payload = _json(root / "results/formal/formal_scenario_metrics.json")
    formal_calibrators = _extract_formal_calibrators(metrics_payload)
    configs, code = _verify_inventories(inputs, root)
    if not configs or not code:
        raise ValueError("method lock requires non-empty config and code inventories")
    policy = _method_policy(inputs.selected_nonphysical_baseline)
    payload: dict[str, Any] = {
        "schema": METHOD_LOCK_SCHEMA,
        "status": "locked",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "stage2_root": str(root),
        "data": data,
        "screen_gate": screen,
        "formal_gate": formal,
        "formal_metrics_binding": metrics_binding,
        "formal_calibrators": formal_calibrators,
        "formal_runs": runs,
        "formal_suite_summary": _record(
            root / "runs/formal/suite_summary.json", root
        ),
        "inventories": {"configs": configs, "code": code},
        "policy": policy,
        "software_provenance": {
            "python": sys.version, "platform": platform.platform(),
            "torch": torch.__version__, "numpy": np.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "blind_final": {
            "design_or_data_in_lock": False,
            "generator_created_by_lock": False,
            "authorization_condition": "formal five-seed development gate pass",
        },
    }
    payload["artifact_sha256"] = _artifact_hash(payload)
    _publish_method_lock_once(root, payload)
    return payload


def _verify_record(record: Mapping[str, Any], root: Path) -> None:
    path_token = str(record.get("path", ""))
    path = Path(path_token)
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"locked inventory file is missing: {path_token}")
    if _sha256(path) != _digest(record.get("sha256"), "inventory sha256"):
        raise ValueError(f"locked inventory hash changed: {path_token}")
    if path.stat().st_size != record.get("size_bytes"):
        raise ValueError(f"locked inventory size changed: {path_token}")


def verify_method_lock(path: str | Path) -> dict[str, Any]:
    """Rehash the lock and every referenced artifact before blind authorization."""
    lock_path = Path(path).resolve()
    payload = _json(lock_path)
    _exact_keys(payload, METHOD_LOCK_TOP_LEVEL_FIELDS, "method lock")
    if payload.get("schema") != METHOD_LOCK_SCHEMA or payload.get("status") != "locked":
        raise ValueError("invalid method lock schema/status")
    try:
        created = datetime.fromisoformat(str(payload.get("created_utc", "")))
    except ValueError as exc:
        raise ValueError("method lock created_utc is invalid") from exc
    if created.tzinfo is None or created.utcoffset() != timezone.utc.utcoffset(created):
        raise ValueError("method lock created_utc must be timezone-aware UTC")
    if payload.get("artifact_sha256") != _artifact_hash(payload):
        raise ValueError("method lock artifact hash has changed")
    root = Path(str(payload.get("stage2_root", ""))).resolve()
    if not root.is_dir():
        raise ValueError("locked Stage-2 root is missing")
    if lock_path != (root / METHOD_LOCK_RELATIVE).resolve():
        raise ValueError("method lock must use fixed results/method_lock.json")
    claim_path = root / METHOD_LOCK_CLAIM_RELATIVE
    claim = _json(claim_path)
    receipt_path = root / METHOD_LOCK_RECEIPT_RELATIVE
    receipt = _json(receipt_path)
    if set(claim) != {
        "schema", "status", "method_lock_artifact_sha256", "target",
    } or claim.get("schema") != "stage2-method-lock-creation-claim-v2" \
            or claim.get("status") != "claimed" \
            or claim.get("method_lock_artifact_sha256") != payload["artifact_sha256"] \
            or Path(str(claim.get("target", ""))).resolve() != lock_path \
            or set(receipt) != {
                "schema", "status", "method_lock_artifact_sha256",
                "method_lock_file_sha256", "method_lock_size_bytes",
                "creation_claim_sha256", "target",
            } or receipt.get("schema") != "stage2-method-lock-publish-receipt-v1" \
            or receipt.get("status") != "published" \
            or receipt.get("method_lock_artifact_sha256") != payload["artifact_sha256"] \
            or _digest(receipt.get("method_lock_file_sha256"), "lock receipt file hash") \
            != _sha256(lock_path) \
            or receipt.get("method_lock_size_bytes") != lock_path.stat().st_size \
            or _digest(receipt.get("creation_claim_sha256"), "lock claim hash") \
            != _sha256(claim_path) \
            or Path(str(receipt.get("target", ""))).resolve() != lock_path:
        raise ValueError("method-lock external creation claim is invalid")
    records: list[Mapping[str, Any]] = []
    data = payload.get("data", {})
    for key in ("report", "design"):
        records.append(data[key])
    records.extend(data.get("trajectories", ()))
    records.append(payload["screen_gate"]["artifact"])
    records.extend(payload["screen_gate"].get("evidence", ()))
    records.append(payload["formal_gate"]["artifact"])
    records.extend(payload["formal_gate"].get("evidence", ()))
    records.append(payload["formal_metrics_binding"]["artifact"])
    records.append(payload["formal_suite_summary"])
    for run in payload.get("formal_runs", ()):
        records.extend((run["manifest"], run["last_checkpoint"], run["train_summary"]))
        best_path = root / run["manifest"]["path"]
        best_path = best_path.parent / run["best_checkpoint"]["filename"]
        records.append({
            "path": best_path.relative_to(root).as_posix(),
            "sha256": run["best_checkpoint"]["sha256"],
            "size_bytes": run["best_checkpoint"]["size_bytes"],
        })
    records.extend(payload.get("inventories", {}).get("configs", ()))
    records.extend(payload.get("inventories", {}).get("code", ()))
    for record in records:
        _verify_record(record, root)
    model = payload.get("data", {}).get("formal_model", {})
    model_path = Path(str(model.get("path", ""))).resolve()
    if not model_path.is_file() or _sha256(model_path) != model.get("sha256") \
            or model_path.stat().st_size != model.get("size_bytes"):
        raise ValueError("formal model hash or size has changed")
    if len(payload.get("formal_runs", ())) != 30 \
            or payload.get("formal_gate", {}).get("member_count") != 5:
        raise ValueError("method lock no longer proves 30 formal five-seed runs")
    trajectories = payload.get("data", {}).get("trajectories", ())
    if len(trajectories) != 950 \
            or payload.get("data", {}).get("trajectory_count") != 950 \
            or payload.get("data", {}).get("trajectory_inventory_sha256") \
            != _canonical_hash(trajectories):
        raise ValueError("method lock data inventory must contain exactly 950 files")
    if payload.get("formal_gate", {}).get("decision") != "pass" \
            or payload.get("formal_gate", {}).get("phase") != "formal":
        raise ValueError("method lock formal gate is not a passing formal gate")
    policy = payload.get("policy")
    selected = policy.get("selected_nonphysical_baseline") \
        if isinstance(policy, dict) else None
    if policy != _method_policy(str(selected)):
        raise ValueError("method lock policy semantics differ from registered M_GDRO policy")
    metrics_payload = _json(root / "results/formal/formal_scenario_metrics.json")
    expected_calibrators = _extract_formal_calibrators(metrics_payload)
    if payload.get("formal_calibrators") != expected_calibrators \
            or payload.get("formal_metrics_binding", {}).get("calibrators_sha256") \
            != _canonical_hash(expected_calibrators):
        raise ValueError("method lock canonical calibrators differ from formal evidence")
    expected_names = {spec.name for spec in planned_runs("formal")}
    runs = payload.get("formal_runs")
    if not isinstance(runs, list) or {item.get("name") for item in runs} != expected_names \
            or len({item.get("name") for item in runs}) != 30:
        raise ValueError("method lock formal run matrix is not the exact unique 6x5 policy")
    # Re-run the full semantic audit from the currently hashed source artifacts;
    # a malicious editor cannot make a forged lock valid by recalculating only
    # its top-level self hash.
    inputs = MethodLockInputs(
        stage2_root=root,
        development_root=root / "data/development",
        development_report=root / "data/development/development_report.json",
        development_design=root / "data/development/development_scenarios.csv",
        formal_model=model_path,
        screen_gate=root / "results/screen/gate_decision.json",
        formal_gate=root / "results/formal/gate_decision.json",
        formal_runs_root=root / "runs/formal",
        config_paths=tuple(root / "pinn/configs" / name
                           for name in EXPECTED_CONFIG_NAMES),
        code_roots=tuple(root / value for value in EXPECTED_CODE_DIRS),
        selected_nonphysical_baseline=str(selected),
    )
    semantic_data = _verify_data(inputs, root)
    semantic_screen = _screen_gate(inputs.screen_gate, root)
    semantic_formal = _formal_gate(inputs.formal_gate, root, str(selected))
    semantic_runs = _formal_runs(inputs, root, semantic_data)
    semantic_metrics = _bind_formal_metrics_to_runs(
        root, semantic_data, semantic_runs, str(selected)
    )
    semantic_configs, semantic_code = _verify_inventories(inputs, root)
    for field, actual in (
        ("data", semantic_data), ("screen_gate", semantic_screen),
        ("formal_gate", semantic_formal), ("formal_runs", semantic_runs),
        ("formal_metrics_binding", semantic_metrics),
    ):
        if payload.get(field) != actual:
            raise ValueError(f"method lock {field} differs from semantic revalidation")
    if payload.get("formal_suite_summary") != _record(
        root / "runs/formal/suite_summary.json", root
    ):
        raise ValueError("method lock formal suite summary differs from semantic inventory")
    if payload.get("inventories") != {
        "configs": semantic_configs, "code": semantic_code,
    }:
        raise ValueError("method lock inventories differ from exact semantic inventory")
    expected_software = {
        "python": sys.version, "platform": platform.platform(),
        "torch": torch.__version__, "numpy": np.__version__,
        "cuda_runtime": torch.version.cuda,
    }
    if payload.get("software_provenance") != expected_software:
        raise ValueError("method lock software provenance differs from current runtime")
    return payload


def authorize_blind_final(path: str | Path) -> dict[str, Any]:
    """Authorize only the fixed, empty pre-generation production state."""
    payload = verify_method_lock(path)
    root = Path(str(payload["stage2_root"])).resolve()
    directory = (root / "data/final_test").resolve()
    audit_paths = (
        root / "data/final_test_generation_claim.json",
        root / "data/final_test_seed_commit.json",
        root / "data/final_test_publish_receipt.json",
    )
    if directory.exists() or any(item.exists() for item in audit_paths):
        raise ValueError("blind final production target is not empty or is already claimed")
    return {
        "schema": "stage2-blind-final-authorization-v1",
        "authorization": "method-locked-formal-pass",
        "method_lock_sha256": payload["artifact_sha256"],
        "may_generate_blind_final_once": True,
        "generator_or_design_created": False,
    }


def verify_published_blind_final(
    path: str | Path, *, pre_simulation: bool = False,
) -> dict[str, Any]:
    """Authenticate the append-only claim/seed/receipt chain and current lock."""
    payload = verify_method_lock(path)
    root = Path(str(payload["stage2_root"])).resolve()
    directory = root / "data/final_test"
    claim_path = root / "data/final_test_generation_claim.json"
    seed_path = root / "data/final_test_seed_commit.json"
    receipt_path = root / "data/final_test_publish_receipt.json"
    if not directory.is_dir() or any(
        not item.is_file() for item in (claim_path, seed_path, receipt_path)
    ):
        raise ValueError("published blind-final artifacts are missing")
    claim = _json(claim_path)
    seed = _json(seed_path)
    receipt = _json(receipt_path)
    lock_hash = payload["artifact_sha256"]
    snapshot = claim.get("authorization_snapshot")
    claim_id = claim.get("claim_id")
    claim_hash = _sha256(claim_path)
    seed_hash = _sha256(seed_path)
    if set(claim) != {
        "schema", "claim_id", "status", "claimed_utc", "target",
        "authorization_snapshot",
    } or set(seed) != {
        "schema", "claim_id", "committed_utc", "seed_hex", "seed_source",
        "authorization_snapshot_sha256", "generation_claim_sha256",
    } or set(receipt) != {
        "schema", "claim_id", "status", "published_utc", "target",
        "scenario_csv_sha256", "metadata_sha256", "method_lock_sha256",
        "development_design_sha256", "formal_model_sha256",
        "proposed_treatment", "selected_nonphysical_baseline",
        "proposed_checkpoint_sha256", "post_lock_rule",
        "generation_claim_sha256", "seed_commit_sha256",
    } or claim.get("schema") != "stage2-blind-final-generation-claim-v1" \
            or claim.get("status") != "claimed" \
            or not isinstance(snapshot, dict) \
            or _digest(snapshot.get("method_lock_artifact_sha256"),
                       "published snapshot lock hash") != lock_hash \
            or seed.get("schema") != "stage2-blind-final-seed-commit-v1" \
            or seed.get("claim_id") != claim_id \
            or seed.get("authorization_snapshot_sha256") != \
            _canonical_hash(snapshot) \
            or _digest(seed.get("generation_claim_sha256"),
                       "seed generation claim hash") != claim_hash \
            or receipt.get("schema") != \
            "stage2-blind-final-publish-receipt-v1" \
            or receipt.get("status") != "published" \
            or receipt.get("claim_id") != claim_id \
            or _digest(receipt.get("method_lock_sha256"),
                       "published receipt lock hash") != lock_hash \
            or _digest(receipt.get("generation_claim_sha256"),
                       "receipt generation claim hash") != claim_hash \
            or _digest(receipt.get("seed_commit_sha256"),
                       "receipt seed commit hash") != seed_hash:
        raise ValueError(
            "published blind-final claim/seed/receipt chain contract is invalid"
        )
    # The blind module owns exact CSV schema, deterministic seed rebuild,
    # development snapshot, metadata, receipt and path-redirection checks.
    from .blind_final import verify_published_blind_final as verify_blind
    verified = verify_blind(pre_simulation=pre_simulation)
    if verified.get("status") != "published" \
            or verified.get("scenario_csv_sha256") != \
            receipt.get("scenario_csv_sha256") \
            or verified.get("metadata_sha256") != receipt.get("metadata_sha256") \
            or verified.get("publish_receipt_sha256") != _sha256(receipt_path):
        raise ValueError("published blind-final receipt verification mismatch")
    if verified.get("generation_claim_sha256") != claim_hash \
            or verified.get("seed_commit_sha256") != seed_hash:
        raise ValueError("published blind-final immutable audit hash mismatch")
    return {
        "schema": "stage2-blind-final-published-verification-v1",
        "status": "published", "method_lock_sha256": lock_hash,
        "scenario_csv_sha256": verified["scenario_csv_sha256"],
        "metadata_sha256": verified["metadata_sha256"],
        "claim_id": claim_id,
        "generation_claim_sha256": claim_hash,
        "seed_commit_sha256": seed_hash,
        "publish_receipt_sha256": _sha256(receipt_path),
        "simulation_inventory_verified":
            verified.get("simulation_inventory_verified") is True,
    }

"""Strict loading and train-only normalisation for Stage-2 trajectories."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import scipy.io

from .schema import (
    COMBINED_INPUT_DIM,
    CONTEXT_DIM,
    EVENT_DIM,
    FROZEN_STAGE1_MODEL_SHA256,
    OUTPUT_DIM,
    REQUIRED_META_FIELDS,
    REQUIRED_PARAMETER_FIELDS,
    REQUIRED_TOP_LEVEL_FIELDS,
    TRAJECTORY_SCHEMA,
    SchemaError,
    validate_sha256,
)

DEFAULT_N_POINTS = 4001
TIME_START_S = 0.0
TIME_END_S = 0.2
NORMALIZER_SCHEMA = "stage2-normalizer-v1"
_SCENARIO_NAME = re.compile(r"^scenario_(\d+)\.mat$")


def _mat_to_python(value: Any) -> Any:
    """Convert scipy MATLAB structs into plain immutable-friendly values."""
    if hasattr(value, "_fieldnames"):
        return {
            field: _mat_to_python(getattr(value, field))
            for field in value._fieldnames
        }
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return _mat_to_python(value.item())
        if value.dtype == object:
            return [_mat_to_python(item) for item in value.ravel()]
        return value
    if isinstance(value, np.generic):
        return value.item()
    return value


def _required_mapping(value: Any, name: str) -> dict[str, Any]:
    converted = _mat_to_python(value)
    if not isinstance(converted, dict):
        raise SchemaError(f"{name} must be a MATLAB struct")
    return converted


def _finite_vector(value: Any, length: int | None, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64).ravel()
    if length is not None and result.shape != (length,):
        raise SchemaError(f"{name} must have shape ({length},), got {result.shape}")
    if not np.isfinite(result).all():
        raise SchemaError(f"{name} values must all be finite")
    return result


def _positive_int(value: Any, name: str) -> int:
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"{name} must be a positive integer") from exc
    integer = int(numeric)
    if not math.isfinite(numeric) or numeric != integer or integer <= 0:
        raise SchemaError(f"{name} must be a positive integer")
    return integer


def _validate_parameters(parameters: Mapping[str, Any],
                         context: np.ndarray) -> dict[str, float]:
    missing = [name for name in REQUIRED_PARAMETER_FIELDS if name not in parameters]
    if missing:
        raise SchemaError(
            "actual_parameter_values missing fields: " + ", ".join(missing)
        )
    try:
        actual = {
            name: float(parameters[name]) for name in REQUIRED_PARAMETER_FIELDS
        }
    except (TypeError, ValueError) as exc:
        raise SchemaError("actual_parameter_values must be numeric") from exc
    if not np.isfinite(list(actual.values())).all():
        raise SchemaError("actual_parameter_values must all be finite")

    expected = {
        "critical_load_active_power_w": 2.0e6 * context[0],
        "critical_load_inductive_power_var": 0.65e6 * context[1],
        "grid_source_resistance_ohm": 0.08 * context[2],
        "grid_source_inductance_h": 0.35e-3 * context[2],
        "battery_initial_soc_pct": context[3],
        "dc_link_capacitance_f": 1.2 * context[4],
    }
    for field, wanted in expected.items():
        if not np.isclose(actual[field], wanted, rtol=1e-10, atol=1e-12):
            raise SchemaError(
                f"{field}={actual[field]!r} does not match plant_context "
                f"value {wanted!r}"
            )
    return actual


@dataclass(frozen=True)
class Scenario:
    """One independent Simulink scenario with separated event and context."""

    sid: int
    split: str
    config_id: int
    event_id: int
    t: np.ndarray
    v_pu: np.ndarray
    v_dc: np.ndarray
    soc: np.ndarray
    theta_event: np.ndarray
    plant_context: np.ndarray
    meta: Mapping[str, Any]
    path: Path | None = None

    @property
    def y(self) -> np.ndarray:
        return np.column_stack((self.v_pu, self.v_dc, self.soc))

    @property
    def combined_input(self) -> np.ndarray:
        return np.concatenate((self.theta_event, self.plant_context))

    @property
    def soc0(self) -> float:
        """Declared scenario initial SOC, not a fixed nominal constant."""
        return float(self.plant_context[3])


def load_scenario(
    path: str | Path,
    *,
    expected_n_points: int | None = DEFAULT_N_POINTS,
    expected_csv_sha256: str | None = None,
) -> Scenario:
    """Load one MAT file and reject any schema or provenance ambiguity."""
    path = Path(path)
    raw = scipy.io.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    missing = [name for name in REQUIRED_TOP_LEVEL_FIELDS if name not in raw]
    if missing:
        raise SchemaError("missing required field(s): " + ", ".join(missing))

    if expected_n_points is not None:
        expected_n_points = _positive_int(expected_n_points, "expected_n_points")
    t = _finite_vector(raw["t"], expected_n_points, "t")
    n_points = len(t)
    v_pu = _finite_vector(raw["v_pu"], n_points, "v_pu")
    v_dc = _finite_vector(raw["v_dc"], n_points, "v_dc")
    soc = _finite_vector(raw["soc"], n_points, "soc")
    theta = _finite_vector(raw["theta_event"], EVENT_DIM, "theta_event")
    context = _finite_vector(raw["plant_context"], CONTEXT_DIM, "plant_context")
    combined = _finite_vector(
        raw["input_combined"], COMBINED_INPUT_DIM, "input_combined"
    )
    if not np.array_equal(combined, np.concatenate((theta, context))):
        raise SchemaError(
            "input_combined must exactly equal theta_event followed by plant_context"
        )
    if len(t) > 1 and not np.all(np.diff(t) > 0):
        raise SchemaError("t must be strictly increasing")
    if not np.isclose(t[0], TIME_START_S, atol=1e-10):
        raise SchemaError(f"t must start at {TIME_START_S} s")
    if not np.isclose(t[-1], TIME_END_S, atol=1e-10):
        raise SchemaError(f"t must end at {TIME_END_S} s")

    meta = _required_mapping(raw["meta"], "meta")
    meta_missing = [name for name in REQUIRED_META_FIELDS if name not in meta]
    if meta_missing:
        raise SchemaError("meta missing fields: " + ", ".join(meta_missing))
    sid = _positive_int(meta["id"], "meta.id")
    config_id = _positive_int(meta["config_id"], "meta.config_id")
    event_id = _positive_int(meta["event_id"], "meta.event_id")
    split = str(meta["split"]).strip()
    if not split:
        raise SchemaError("meta.split must be non-empty")
    if str(meta["schema"]).strip() != TRAJECTORY_SCHEMA:
        raise SchemaError(
            f"meta.schema must be {TRAJECTORY_SCHEMA!r}, got {meta['schema']!r}"
        )

    before = validate_sha256(meta["model_sha256_before"],
                             "meta.model_sha256_before")
    after = validate_sha256(meta["model_sha256_after"],
                            "meta.model_sha256_after")
    if before != FROZEN_STAGE1_MODEL_SHA256 or after != before:
        raise SchemaError(
            "model hash does not match the frozen Stage-1 model before and after"
        )
    csv_hash = validate_sha256(meta["scenario_csv_sha256"],
                               "meta.scenario_csv_sha256")
    if expected_csv_sha256 is not None:
        wanted_hash = validate_sha256(expected_csv_sha256,
                                      "expected CSV hash")
        if csv_hash != wanted_hash:
            raise SchemaError(
                f"CSV hash mismatch: file has {csv_hash}, expected {wanted_hash}"
            )

    parameters = _required_mapping(meta["actual_parameter_values"],
                                   "actual_parameter_values")
    meta = dict(meta)
    meta["actual_parameter_values"] = _validate_parameters(parameters, context)
    meta["model_sha256_before"] = before
    meta["model_sha256_after"] = after
    meta["scenario_csv_sha256"] = csv_hash

    name_match = _SCENARIO_NAME.fullmatch(path.name)
    if name_match is not None and int(name_match.group(1)) != sid:
        raise SchemaError(
            f"filename scenario ID {int(name_match.group(1))} != meta.id {sid}"
        )

    return Scenario(
        sid=sid,
        split=split,
        config_id=config_id,
        event_id=event_id,
        t=t,
        v_pu=v_pu,
        v_dc=v_dc,
        soc=soc,
        theta_event=theta,
        plant_context=context,
        meta=meta,
        path=path.resolve(),
    )


def load_dataset(
    directory: str | Path,
    *,
    expected_n_points: int | None = DEFAULT_N_POINTS,
    expected_csv_sha256: str | None = None,
    strict: bool = True,
) -> list[Scenario]:
    """Load successful files with exact index/design/provenance accounting.

    Production loading is strict by default.  ``strict=False`` exists only
    for isolated test fixtures that do not model an on-disk sweep package.
    """
    directory = Path(directory)
    index_path = directory / "index.csv"
    if strict and not index_path.is_file():
        raise SchemaError(f"strict dataset requires index.csv under {directory}")

    design_candidates = [
        directory / name for name in (
            "pilot_scenarios.csv", "development_scenarios.csv",
            "final_scenarios.csv", "scenarios.csv"
        ) if (directory / name).is_file()
    ]
    if strict and len(design_candidates) != 1:
        raise SchemaError(
            "strict dataset requires exactly one design CSV named "
            "pilot_scenarios.csv, development_scenarios.csv, "
            "final_scenarios.csv or scenarios.csv"
        )
    actual_csv_hash: str | None = expected_csv_sha256
    design_rows: dict[int, dict[str, str]] = {}
    if strict:
        actual_csv_hash = hashlib.sha256(design_candidates[0].read_bytes()).hexdigest()
        if expected_csv_sha256 is not None:
            expected = validate_sha256(expected_csv_sha256, "expected CSV hash")
            if actual_csv_hash != expected:
                raise SchemaError(
                    f"CSV hash mismatch: design has {actual_csv_hash}, expected {expected}"
                )
        with design_candidates[0].open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                sid = _positive_int(row.get("id"), "design.id")
                if sid in design_rows:
                    raise SchemaError(f"duplicate scenario ID {sid} in design CSV")
                design_rows[sid] = row

    status: dict[int, str] = {}
    if index_path.is_file():
        with index_path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                sid = _positive_int(row.get("id"), "index.id")
                if sid in status:
                    raise SchemaError(f"duplicate scenario ID {sid} in index.csv")
                state = str(row.get("status", "")).strip().lower()
                if strict and state not in {"ok", "fail"}:
                    raise SchemaError(
                        f"index status for scenario {sid} must be 'ok' or 'fail'"
                    )
                if strict:
                    try:
                        n_points = int(row.get("n_points", ""))
                    except (TypeError, ValueError) as exc:
                        raise SchemaError(
                            f"index n_points for scenario {sid} must be an integer"
                        ) from exc
                    message = str(row.get("message", "")).strip()
                    if state == "ok" and n_points <= 0:
                        raise SchemaError(
                            f"ok scenario {sid} must have positive n_points"
                        )
                    if state == "fail" and (n_points != 0 or not message):
                        raise SchemaError(
                            f"failed scenario {sid} requires n_points=0 and a message"
                        )
                status[sid] = state

    if strict and set(design_rows) != set(status):
        raise SchemaError(
            f"design IDs {sorted(design_rows)} must exactly equal index IDs "
            f"{sorted(status)}"
        )

    paths = sorted(directory.glob("scenario_*.mat"))
    mat_ids = {
        int(match.group(1)) for path in paths
        if (match := _SCENARIO_NAME.fullmatch(path.name)) is not None
    }
    if strict:
        ok_ids = {sid for sid, state in status.items() if state == "ok"}
        failed_ids = {sid for sid, state in status.items() if state == "fail"}
        if ok_ids != mat_ids:
            raise SchemaError(
                f"ok index IDs {sorted(ok_ids)} must exactly equal MAT IDs "
                f"{sorted(mat_ids)}"
            )
        if failed_ids & mat_ids:
            raise SchemaError("failed index IDs must not have MAT files")

    scenarios: list[Scenario] = []
    for path in paths:
        name_match = _SCENARIO_NAME.fullmatch(path.name)
        if name_match is None:
            continue
        sid = int(name_match.group(1))
        if status and status.get(sid) != "ok":
            continue
        scenario = load_scenario(
            path,
            expected_n_points=expected_n_points,
            expected_csv_sha256=actual_csv_hash,
        )
        if strict:
            design = design_rows[sid]
            if scenario.split != str(design.get("split", "")).strip():
                raise SchemaError(
                    f"scenario {sid} metadata split {scenario.split!r} does not "
                    f"match design split {design.get('split')!r}"
                )
            for field, actual in (("config_id", scenario.config_id),
                                  ("event_id", scenario.event_id)):
                wanted = _positive_int(design.get(field), f"design.{field}")
                if actual != wanted:
                    raise SchemaError(
                        f"scenario {sid} metadata {field} {actual} does not "
                        f"match design {field} {wanted}"
                    )
        if actual_csv_hash is None:
            actual_csv_hash = str(scenario.meta["scenario_csv_sha256"])
        scenarios.append(scenario)
    if not scenarios:
        raise FileNotFoundError(f"no valid scenario_*.mat files under {directory}")
    ids = [scenario.sid for scenario in scenarios]
    if len(ids) != len(set(ids)):
        raise SchemaError("duplicate scenario ID across MAT files")
    return scenarios


def dataset_initial_targets(scenarios: Iterable[Scenario]) -> np.ndarray:
    """Return the complete recorded ``y[0]`` for every scenario.

    The declared ``soc0`` context remains an input/parameter.  The initial
    target is always the actual post-warm-up recorded trajectory sample.
    """
    rows = [np.asarray(scenario.y[0], dtype=np.float64) for scenario in scenarios]
    if not rows:
        raise ValueError("cannot build initial targets from no scenarios")
    result = np.stack(rows)
    if result.shape[1] != OUTPUT_DIM or not np.isfinite(result).all():
        raise ValueError("initial targets must be finite output 3-vectors")
    return result


def dataset_initial_target(scenarios: Iterable[Scenario]) -> np.ndarray:
    """Compatibility name returning the per-scenario target matrix.

    Unlike Stage 1, this intentionally does not collapse distinct plant
    contexts into one shared vector.  Callers receive shape ``(S, 3)``.
    """
    return dataset_initial_targets(scenarios)


def _location_scale(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    location = np.mean(values, axis=0, dtype=np.float64)
    scale = np.std(values, axis=0, dtype=np.float64)
    scale = np.where(scale > np.finfo(np.float64).eps, scale, 1.0)
    return location, scale


def _checked_stat(value: Any, length: int, name: str,
                  *, positive: bool = False) -> np.ndarray:
    array = _finite_vector(value, length, name)
    if positive and np.any(array <= 0):
        raise ValueError(f"{name} must be positive")
    return array


@dataclass(frozen=True)
class Normalizer:
    """Normalisation fitted exclusively on scenarios labelled ``train``."""

    event_location: np.ndarray
    event_scale: np.ndarray
    context_location: np.ndarray
    context_scale: np.ndarray
    output_location: np.ndarray
    output_scale: np.ndarray

    @classmethod
    def fit(cls, scenarios: Iterable[Scenario]) -> "Normalizer":
        scenarios = list(scenarios)
        if not scenarios:
            raise ValueError("cannot fit a normalizer without train scenarios")
        # Import locally to avoid a module cycle (splits operates on Scenario).
        from .splits import parse_formal_label

        invalid: list[str] = []
        for scenario in scenarios:
            try:
                role = parse_formal_label(scenario.split).role
            except ValueError:
                role = "invalid"
            if role != "train":
                invalid.append(scenario.split)
        invalid = sorted(set(invalid))
        if invalid:
            raise ValueError(
                "Normalizer.fit accepts formal role=train scenarios only; got "
                + ", ".join(invalid)
            )
        event_location, event_scale = _location_scale(
            np.stack([scenario.theta_event for scenario in scenarios])
        )
        context_location, context_scale = _location_scale(
            np.stack([scenario.plant_context for scenario in scenarios])
        )
        output_location, output_scale = _location_scale(
            np.concatenate([scenario.y for scenario in scenarios], axis=0)
        )
        return cls(event_location, event_scale, context_location,
                   context_scale, output_location, output_scale)

    def _transform(self, value: Any, location: np.ndarray,
                   scale: np.ndarray, name: str) -> np.ndarray:
        array = np.asarray(value, dtype=np.float64)
        if array.shape[-1:] != (len(location),):
            raise ValueError(
                f"{name} last dimension must be {len(location)}, got {array.shape}"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"{name} must be finite")
        return (array - location) / scale

    def _inverse(self, value: Any, location: np.ndarray,
                 scale: np.ndarray, name: str) -> np.ndarray:
        array = np.asarray(value, dtype=np.float64)
        if array.shape[-1:] != (len(location),):
            raise ValueError(
                f"{name} last dimension must be {len(location)}, got {array.shape}"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"{name} must be finite")
        return array * scale + location

    def transform_event(self, value: Any) -> np.ndarray:
        return self._transform(value, self.event_location,
                               self.event_scale, "event")

    def inverse_event(self, value: Any) -> np.ndarray:
        return self._inverse(value, self.event_location,
                             self.event_scale, "event")

    def transform_context(self, value: Any) -> np.ndarray:
        return self._transform(value, self.context_location,
                               self.context_scale, "context")

    def inverse_context(self, value: Any) -> np.ndarray:
        return self._inverse(value, self.context_location,
                             self.context_scale, "context")

    def transform_output(self, value: Any) -> np.ndarray:
        return self._transform(value, self.output_location,
                               self.output_scale, "output")

    def inverse_output(self, value: Any) -> np.ndarray:
        return self._inverse(value, self.output_location,
                             self.output_scale, "output")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": NORMALIZER_SCHEMA,
            "event_location": self.event_location.tolist(),
            "event_scale": self.event_scale.tolist(),
            "context_location": self.context_location.tolist(),
            "context_scale": self.context_scale.tolist(),
            "output_location": self.output_location.tolist(),
            "output_scale": self.output_scale.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Normalizer":
        if payload.get("schema") != NORMALIZER_SCHEMA:
            raise ValueError(f"normalizer schema must be {NORMALIZER_SCHEMA!r}")
        return cls(
            _checked_stat(payload.get("event_location"), EVENT_DIM,
                          "event_location"),
            _checked_stat(payload.get("event_scale"), EVENT_DIM,
                          "event_scale", positive=True),
            _checked_stat(payload.get("context_location"), CONTEXT_DIM,
                          "context_location"),
            _checked_stat(payload.get("context_scale"), CONTEXT_DIM,
                          "context_scale", positive=True),
            _checked_stat(payload.get("output_location"), OUTPUT_DIM,
                          "output_location"),
            _checked_stat(payload.get("output_scale"), OUTPUT_DIM,
                          "output_scale", positive=True),
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "Normalizer":
        with Path(path).open(encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError("normalizer JSON must contain an object")
        return cls.from_dict(payload)

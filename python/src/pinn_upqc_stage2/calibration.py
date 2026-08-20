"""Scenario-level Mondrian split conformal trajectory calibration."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .splits import FORMAL_STRATA, parse_formal_label


CALIBRATOR_SCHEMA = "stage2-mondrian-conformal-v1"


def _sha256(value: object, field: str) -> str:
    digest = str(value).strip().lower()
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError(f"{field} must be a 64-character SHA-256 digest")
    return digest


@dataclass(frozen=True, order=True)
class ScenarioIdentity:
    """Globally meaningful scenario identity: design bytes plus row ID."""

    design_sha256: str
    sid: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "design_sha256", _sha256(self.design_sha256, "design_sha256")
        )
        if isinstance(self.sid, bool) or not isinstance(self.sid, (int, np.integer)) \
                or int(self.sid) <= 0:
            raise ValueError("sid must be a positive integer")
        object.__setattr__(self, "sid", int(self.sid))


def _trajectory_triplet(
    truth: object, mean: object, epistemic_std: object
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arrays = tuple(
        np.asarray(value, dtype=np.float64)
        for value in (truth, mean, epistemic_std)
    )
    if arrays[0].ndim != 3:
        raise ValueError("trajectories must have axes (scenarios, time, outputs)")
    if arrays[1].shape != arrays[0].shape or arrays[2].shape != arrays[0].shape:
        raise ValueError("truth, mean and epistemic_std shapes must match")
    if any(size <= 0 for size in arrays[0].shape):
        raise ValueError("scenario, time and output dimensions must be non-empty")
    if not all(np.isfinite(value).all() for value in arrays):
        raise ValueError("truth, mean and epistemic_std must all be finite")
    if np.any(arrays[2] < 0):
        raise ValueError("epistemic_std must be non-negative")
    return arrays


def normalized_trajectory_scores(
    truth: object,
    mean: object,
    epistemic_std: object,
    *,
    epsilon: float = 1.0e-6,
) -> np.ndarray:
    """Return one maximum-over-time score per scenario and output."""
    truth_a, mean_a, std_a = _trajectory_triplet(truth, mean, epistemic_std)
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    return np.max(np.abs(truth_a - mean_a) / (std_a + epsilon), axis=1)


def finite_sample_quantile(scores: object, *, alpha: float) -> float:
    """Finite-sample split-conformal quantile using a clipped ceiling rank."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("scores must be a one-dimensional scenario array")
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("scores must be non-empty and finite")
    if not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    rank = math.ceil((values.size + 1) * (1.0 - alpha))
    rank = min(max(rank, 1), int(values.size))
    return float(np.sort(values, kind="stable")[rank - 1])


@dataclass(frozen=True)
class MondrianCalibrator:
    """Immutable calibration identity and stratum/output quantiles."""

    schema: str
    alpha: float
    epsilon: float
    quantiles: Mapping[str, np.ndarray]
    counts: Mapping[str, int]
    calibration_ids: tuple[int, ...]
    calibration_ids_sha256: str
    calibration_payload_sha256: str
    noncalibration_ids_sha256: str
    calibration_design_sha256: str
    calibration_identities: tuple[ScenarioIdentity, ...]
    calibration_identities_sha256: str
    noncalibration_identities_sha256: str


def _scenario_ids(values: Sequence[object], expected: int) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 1 or len(raw) != expected:
        raise ValueError("scenario_ids must have one entry per scenario")
    ids: list[int] = []
    for value in raw.tolist():
        if isinstance(value, bool):
            raise ValueError("scenario IDs must be positive integers")
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("scenario IDs must be positive integers") from exc
        integer = int(numeric)
        if not math.isfinite(numeric) or numeric != integer or integer <= 0:
            raise ValueError("scenario IDs must be positive integers")
        ids.append(integer)
    result = np.asarray(ids, dtype=np.int64)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate scenario ID in calibration data")
    return result


def _calibration_strata(labels: Sequence[object], expected: int) -> np.ndarray:
    raw = np.asarray(labels, dtype=object)
    if raw.ndim != 1 or len(raw) != expected:
        raise ValueError("split_labels must have one entry per scenario")
    strata: list[str] = []
    for label in raw.tolist():
        try:
            parsed = parse_formal_label(str(label))
        except ValueError as exc:
            raise ValueError(
                f"split label {label!r} is not a formal calibration role"
            ) from exc
        if parsed.role != "calib":
            raise ValueError(
                f"split label {label!r} is not a calibration role"
            )
        strata.append(parsed.stratum)
    return np.asarray(strata, dtype=object)


def _external_ids(noncalibration_ids: Mapping[str, Sequence[object]] | None) -> set[int]:
    if noncalibration_ids is None:
        raise ValueError(
            "noncalibration_ids is required for the train/val/test leakage audit"
        )
    allowed = {"train", "val", "test"}
    if set(noncalibration_ids) != allowed:
        raise ValueError(
            "noncalibration_ids must define exactly train, val and test"
        )
    collected: set[int] = set()
    for role, values in noncalibration_ids.items():
        seen_role: set[int] = set()
        for value in values:
            if isinstance(value, bool):
                raise ValueError(f"{role} IDs must be positive integers")
            try:
                numeric = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{role} IDs must be positive integers") from exc
            integer = int(numeric)
            if not math.isfinite(numeric) or numeric != integer or integer <= 0:
                raise ValueError(f"{role} IDs must be positive integers")
            if integer in seen_role:
                raise ValueError(f"duplicate scenario ID {integer} in {role} IDs")
            if integer in collected:
                raise ValueError(
                    f"scenario ID {integer} appears in multiple non-calibration roles"
                )
            seen_role.add(integer)
            collected.add(integer)
    return collected


def _scenario_identities(
    values: Sequence[ScenarioIdentity | tuple[str, int]],
    expected: int,
    design_sha256: str,
) -> tuple[ScenarioIdentity, ...]:
    if len(values) != expected:
        raise ValueError("scenario_identities must have one entry per scenario")
    result: list[ScenarioIdentity] = []
    for value in values:
        if isinstance(value, ScenarioIdentity):
            identity = value
        elif isinstance(value, tuple) and len(value) == 2:
            identity = ScenarioIdentity(value[0], value[1])
        else:
            raise ValueError(
                "scenario_identities entries must be ScenarioIdentity or "
                "(design_sha256, sid) tuples"
            )
        if identity.design_sha256 != design_sha256:
            raise ValueError(
                "every calibration identity must match the calibration design hash"
            )
        result.append(identity)
    if len(set(result)) != len(result):
        raise ValueError("duplicate scenario identity in calibration data")
    return tuple(result)


def _external_identities(
    values: Mapping[
        str, Sequence[ScenarioIdentity | tuple[str, int]]
    ] | None,
) -> set[ScenarioIdentity]:
    if values is None or set(values) != {"train", "val", "test"}:
        raise ValueError(
            "noncalibration_identities must define exactly train, val and test"
        )
    collected: set[ScenarioIdentity] = set()
    for role, entries in values.items():
        seen: set[ScenarioIdentity] = set()
        for entry in entries:
            if isinstance(entry, ScenarioIdentity):
                identity = entry
            elif isinstance(entry, tuple) and len(entry) == 2:
                identity = ScenarioIdentity(entry[0], entry[1])
            else:
                raise ValueError(
                    f"{role} identities must be ScenarioIdentity values"
                )
            if identity in seen:
                raise ValueError(f"duplicate scenario identity in {role}")
            if identity in collected:
                raise ValueError(
                    f"scenario identity {identity} appears in multiple roles"
                )
            seen.add(identity)
            collected.add(identity)
    return collected


def _hash_identities(identities: Sequence[ScenarioIdentity]) -> str:
    payload = [
        {"design_sha256": value.design_sha256, "sid": value.sid}
        for value in sorted(identities)
    ]
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":")
    ).encode("ascii")).hexdigest()


def _minimum_stratum_size(alpha: float) -> int:
    # At least this many scenarios are needed to resolve the target tail with
    # the finite-sample ceiling rule (nine for alpha=0.10).
    return max(1, math.ceil(1.0 / alpha - 1.0e-12) - 1)


def _hash_ids(ids: np.ndarray) -> str:
    payload = json.dumps(
        [int(value) for value in ids], separators=(",", ":")
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _hash_payload(
    ids: np.ndarray,
    strata: np.ndarray,
    truth: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    *,
    alpha: float,
    epsilon: float,
) -> str:
    digest = hashlib.sha256()
    metadata = {
        "schema": CALIBRATOR_SCHEMA,
        "alpha": float(alpha),
        "epsilon": float(epsilon),
        "ids": [int(value) for value in ids],
        "strata": [str(value) for value in strata],
    }
    digest.update(json.dumps(
        metadata, sort_keys=True, separators=(",", ":")
    ).encode("utf-8"))
    for array in (truth, mean, std):
        canonical = np.ascontiguousarray(array, dtype="<f8")
        digest.update(json.dumps(canonical.shape).encode("ascii"))
        digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


def fit_mondrian_calibrator(
    truth: object,
    mean: object,
    epistemic_std: object,
    *,
    scenario_identities: Sequence[
        ScenarioIdentity | tuple[str, int]
    ] | None = None,
    calibration_design_sha256: str | None = None,
    scenario_ids: Sequence[object] | None = None,
    split_labels: Sequence[object],
    alpha: float = 0.10,
    epsilon: float = 1.0e-6,
    noncalibration_identities: Mapping[
        str, Sequence[ScenarioIdentity | tuple[str, int]]
    ] | None = None,
    noncalibration_ids: Mapping[str, Sequence[object]] | None = None,
    strict: bool = True,
) -> MondrianCalibrator:
    """Fit required ID/grid/load/storage/compound calibration strata only."""
    truth_a, mean_a, std_a = _trajectory_triplet(truth, mean, epistemic_std)
    if not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")

    if strict:
        if scenario_identities is None:
            raise ValueError("production calibration requires scenario_identities")
        if calibration_design_sha256 is None:
            raise ValueError("calibration_design_sha256 is required")
        design_hash = _sha256(
            calibration_design_sha256, "calibration_design_sha256"
        )
        identities = _scenario_identities(
            scenario_identities, truth_a.shape[0], design_hash
        )
        external_identities = _external_identities(noncalibration_identities)
        overlap_identities = set(identities) & external_identities
        if overlap_identities:
            raise ValueError(
                "calibration identities overlap non-calibration identities"
            )
        ids = np.asarray([identity.sid for identity in identities], dtype=np.int64)
        if scenario_ids is not None:
            legacy_ids = _scenario_ids(scenario_ids, truth_a.shape[0])
            if not np.array_equal(ids, legacy_ids):
                raise ValueError("scenario_ids do not match scenario_identities")
        external_ids: set[int] = set()
    else:
        if scenario_ids is None:
            raise ValueError("scenario_ids are required when strict=False")
        ids = _scenario_ids(scenario_ids, truth_a.shape[0])
        external_ids = _external_ids(noncalibration_ids)
        overlap = set(int(value) for value in ids) & external_ids
        if overlap:
            raise ValueError(
                "calibration IDs overlap non-calibration IDs: "
                + ", ".join(str(value) for value in sorted(overlap))
            )
        design_hash = "0" * 64
        identities = tuple(ScenarioIdentity(design_hash, int(sid)) for sid in ids)
        external_identities = {
            ScenarioIdentity(design_hash, int(sid)) for sid in external_ids
        }
    strata = _calibration_strata(split_labels, truth_a.shape[0])

    order = np.argsort(ids, kind="stable")
    ids = ids[order]
    identities = tuple(identities[index] for index in order)
    strata = strata[order]
    truth_a = truth_a[order]
    mean_a = mean_a[order]
    std_a = std_a[order]
    scores = normalized_trajectory_scores(
        truth_a, mean_a, std_a, epsilon=epsilon
    )

    quantiles: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    minimum = _minimum_stratum_size(alpha)
    for stratum in FORMAL_STRATA:
        mask = strata == stratum
        count = int(np.count_nonzero(mask))
        if count == 0:
            raise ValueError(f"missing required calibration stratum {stratum!r}")
        if count < minimum:
            raise ValueError(
                f"calibration stratum {stratum!r} requires at least "
                f"{minimum} scenarios for alpha={alpha:g}; got {count}"
            )
        q = np.asarray(
            [finite_sample_quantile(scores[mask, output], alpha=alpha)
             for output in range(scores.shape[1])],
            dtype=np.float64,
        )
        q.setflags(write=False)
        quantiles[stratum] = q
        counts[stratum] = count

    return MondrianCalibrator(
        schema=CALIBRATOR_SCHEMA,
        alpha=float(alpha),
        epsilon=float(epsilon),
        quantiles=quantiles,
        counts=counts,
        calibration_ids=tuple(int(value) for value in ids),
        calibration_ids_sha256=_hash_ids(ids),
        calibration_payload_sha256=_hash_payload(
            ids, strata, truth_a, mean_a, std_a,
            alpha=alpha, epsilon=epsilon,
        ),
        noncalibration_ids_sha256=hashlib.sha256(
            json.dumps(sorted(external_ids), separators=(",", ":")).encode("ascii")
        ).hexdigest(),
        calibration_design_sha256=design_hash,
        calibration_identities=identities,
        calibration_identities_sha256=_hash_identities(identities),
        noncalibration_identities_sha256=_hash_identities(
            tuple(external_identities)
        ),
    )


def _band_stratum(label: object) -> str:
    token = str(label).strip()
    if token in FORMAL_STRATA:
        return token
    for prefix in ("calib_", "dev_", "final_"):
        if token.startswith(prefix) and token[len(prefix):] in FORMAL_STRATA:
            return token[len(prefix):]
    raise ValueError(f"unknown conformal stratum label {label!r}")


def conformal_bands(
    mean: object,
    epistemic_std: object,
    *,
    strata: Sequence[object],
    calibrator: MondrianCalibrator,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply ``mean ± q_stratum * (std + epsilon)`` per scenario/output."""
    mean_a = np.asarray(mean, dtype=np.float64)
    std_a = np.asarray(epistemic_std, dtype=np.float64)
    if mean_a.ndim != 3 or std_a.shape != mean_a.shape:
        raise ValueError("mean and epistemic_std must share (scenario,time,output)")
    if not np.isfinite(mean_a).all() or not np.isfinite(std_a).all():
        raise ValueError("mean and epistemic_std must be finite")
    if np.any(std_a < 0):
        raise ValueError("epistemic_std must be non-negative")
    if calibrator.schema != CALIBRATOR_SCHEMA:
        raise ValueError("unsupported conformal calibrator schema")
    labels = list(strata)
    if len(labels) != mean_a.shape[0]:
        raise ValueError("strata must have one label per scenario")

    q_rows: list[np.ndarray] = []
    for label in labels:
        stratum = _band_stratum(label)
        q = np.asarray(calibrator.quantiles.get(stratum), dtype=np.float64)
        if q.shape != (mean_a.shape[2],) or not np.isfinite(q).all():
            raise ValueError(
                f"calibrator quantile for {stratum!r} must match output count"
            )
        q_rows.append(q)
    q_all = np.stack(q_rows)[:, None, :]
    half_width = q_all * (std_a + calibrator.epsilon)
    return mean_a - half_width, mean_a + half_width

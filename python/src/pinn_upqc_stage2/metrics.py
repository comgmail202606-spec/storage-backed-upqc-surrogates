"""Scenario/configuration-level Stage-2 accuracy and UQ metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Sequence

import numpy as np

from .physics import E_BESS_J, P_CRITICAL_BASE_W, V_BAND_HI, V_BAND_LO
from .schema import CONTEXT_DIM, EVENT_DIM


def _matching_trajectories(*values: object) -> tuple[np.ndarray, ...]:
    arrays = tuple(np.asarray(value, dtype=np.float64) for value in values)
    if not arrays or arrays[0].ndim != 3:
        raise ValueError("trajectories must have axes (scenarios, time, outputs)")
    if any(array.shape != arrays[0].shape for array in arrays[1:]):
        raise ValueError("trajectory shapes must match")
    if any(size <= 0 for size in arrays[0].shape):
        raise ValueError("scenario, time and output dimensions must be non-empty")
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError("trajectories must be finite")
    return arrays


def scenario_rmse(truth: object, prediction: object) -> np.ndarray:
    """Full-trajectory RMSE, retaining one row per independent scenario."""
    truth_a, pred_a = _matching_trajectories(truth, prediction)
    return np.sqrt(np.mean(np.square(pred_a - truth_a), axis=1))


@dataclass(frozen=True)
class EventEnergyErrors:
    """Battery-energy errors from summed event-window SOC changes.

    For each scenario, battery event energy is
    ``E_BESS_J / 100 * sum_k(SOC(t_k_start)-SOC(t_k_end))``.
    The optional normalized error denominator is the variable-load missing
    energy ``2 MW * p_scale * sum_k((1-r_k) * duration_k)``.
    """

    truth_battery_energy_j: np.ndarray
    predicted_battery_energy_j: np.ndarray
    absolute_j: np.ndarray
    absolute_kwh: np.ndarray
    normalized_by_missing_load_energy: np.ndarray


def _time_grids(time_s: object, n_scenarios: int, n_time: int) -> np.ndarray:
    time = np.asarray(time_s, dtype=np.float64)
    if time.ndim == 1:
        if time.shape != (n_time,):
            raise ValueError("shared time_s length must match trajectory time axis")
        time = np.broadcast_to(time, (n_scenarios, n_time))
    elif time.shape != (n_scenarios, n_time):
        raise ValueError("time_s must have shape (time,) or (scenarios,time)")
    if not np.isfinite(time).all() or np.any(np.diff(time, axis=1) <= 0):
        raise ValueError("every time grid must be finite and strictly increasing")
    return time


def _event_soc_energy_j(
    soc: np.ndarray, time: np.ndarray, event: np.ndarray
) -> np.ndarray:
    result = np.empty(soc.shape[0], dtype=np.float64)
    for index in range(soc.shape[0]):
        r_sag, t_sag, duration_sag, r_int, t_int, duration_int = event[index]
        del r_sag, r_int
        intervals = (
            (t_sag, t_sag + duration_sag),
            (t_int, t_int + duration_int),
        )
        intervals = tuple(sorted(intervals))
        if intervals[0][1] > intervals[1][0] + 1.0e-12:
            raise ValueError("event windows must not overlap")
        if intervals[0][0] < time[index, 0] - 1.0e-12 or \
                intervals[-1][1] > time[index, -1] + 1.0e-12:
            raise ValueError("event windows must lie inside the trajectory time grid")
        delta_soc = 0.0
        for start, end in intervals:
            start_soc = np.interp(start, time[index], soc[index])
            end_soc = np.interp(end, time[index], soc[index])
            delta_soc += start_soc - end_soc
        result[index] = E_BESS_J / 100.0 * delta_soc
    return result


def event_energy_errors(
    truth: object,
    prediction: object,
    *,
    time_s: object,
    event: object,
    context: object,
) -> EventEnergyErrors:
    """Evaluate event-energy error with scenario-specific active load scale."""
    truth_a, pred_a = _matching_trajectories(truth, prediction)
    if truth_a.shape[2] < 3:
        raise ValueError("trajectories must include SOC as output channel 2")
    n_scenarios, n_time, _ = truth_a.shape
    event_a = np.asarray(event, dtype=np.float64)
    context_a = np.asarray(context, dtype=np.float64)
    if event_a.shape != (n_scenarios, EVENT_DIM):
        raise ValueError(f"event must have shape ({n_scenarios}, {EVENT_DIM})")
    if context_a.shape != (n_scenarios, CONTEXT_DIM):
        raise ValueError(f"context must have shape ({n_scenarios}, {CONTEXT_DIM})")
    if not np.isfinite(event_a).all() or not np.isfinite(context_a).all():
        raise ValueError("event and context must be finite")
    if np.any(event_a[:, [2, 5]] <= 0):
        raise ValueError("event durations must be positive")
    if np.any((event_a[:, [0, 3]] < 0) | (event_a[:, [0, 3]] > 1)):
        raise ValueError("event retained-voltage ratios must lie in [0,1]")
    if np.any(context_a[:, 0] <= 0):
        raise ValueError("active-load p_scale must be positive")
    time = _time_grids(time_s, n_scenarios, n_time)

    truth_energy = _event_soc_energy_j(truth_a[..., 2], time, event_a)
    pred_energy = _event_soc_energy_j(pred_a[..., 2], time, event_a)
    absolute = np.abs(pred_energy - truth_energy)
    missing_fraction_seconds = (
        (1.0 - event_a[:, 0]) * event_a[:, 2]
        + (1.0 - event_a[:, 3]) * event_a[:, 5]
    )
    reference = P_CRITICAL_BASE_W * context_a[:, 0] * missing_fraction_seconds
    normalized = np.divide(
        absolute,
        reference,
        out=np.full_like(absolute, np.nan),
        where=reference > 0,
    )
    return EventEnergyErrors(
        truth_battery_energy_j=truth_energy,
        predicted_battery_energy_j=pred_energy,
        absolute_j=absolute,
        absolute_kwh=absolute / 3.6e6,
        normalized_by_missing_load_energy=normalized,
    )


@dataclass(frozen=True)
class SimultaneousCoverage:
    per_scenario_output: np.ndarray
    rate_by_output: np.ndarray
    n_scenarios: int


def simultaneous_trajectory_coverage(
    truth: object, lower: object, upper: object
) -> SimultaneousCoverage:
    """Whole-trajectory coverage with scenarios as the Bernoulli units."""
    truth_a, lower_a, upper_a = _matching_trajectories(truth, lower, upper)
    if np.any(lower_a > upper_a):
        raise ValueError("lower interval endpoints cannot exceed upper endpoints")
    covered = np.all((truth_a >= lower_a) & (truth_a <= upper_a), axis=1)
    return SimultaneousCoverage(
        per_scenario_output=covered,
        rate_by_output=np.mean(covered, axis=0),
        n_scenarios=int(covered.shape[0]),
    )


def scenario_normalized_interval_width(
    lower: object,
    upper: object,
    *,
    normalization_scale: object,
) -> np.ndarray:
    """Mean trajectory width per scenario/output, divided by train scale."""
    lower_a, upper_a = _matching_trajectories(lower, upper)
    if np.any(lower_a > upper_a):
        raise ValueError("lower interval endpoints cannot exceed upper endpoints")
    scale = np.asarray(normalization_scale, dtype=np.float64)
    if scale.shape != (lower_a.shape[2],) or not np.isfinite(scale).all() \
            or np.any(scale <= 0):
        raise ValueError("normalization_scale must be a positive output vector")
    return np.mean((upper_a - lower_a) / scale[None, None, :], axis=1)


def wilson_interval(
    successes: int,
    total: int,
    *,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Wilson interval for scenario-level Bernoulli coverage counts."""
    if isinstance(total, bool) or not isinstance(total, (int, np.integer)) \
            or int(total) <= 0:
        raise ValueError("scenario total must be a positive integer")
    if isinstance(successes, bool) or not isinstance(successes, (int, np.integer)) \
            or not 0 <= int(successes) <= int(total):
        raise ValueError("scenario successes must be between zero and total")
    if not math.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between zero and one")
    n = float(total)
    p = float(successes) / n
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denominator
    half = z / denominator * math.sqrt(
        p * (1.0 - p) / n + z * z / (4.0 * n * n)
    )
    return max(0.0, center - half), min(1.0, center + half)


@dataclass(frozen=True)
class VoltageSafetyClassification:
    true_safe: np.ndarray
    predicted_safe: np.ndarray
    false_safe: np.ndarray
    false_safe_count: int
    false_safe_rate: float
    n_scenarios: int


def voltage_safety_classification(
    truth_voltage: object,
    predicted_voltage: object,
    *,
    evaluation_mask: object,
    lower_pu: float = V_BAND_LO,
    upper_pu: float = V_BAND_HI,
) -> VoltageSafetyClassification:
    """Classify false-safe voltage claims once per independent scenario."""
    truth = np.asarray(truth_voltage, dtype=np.float64)
    prediction = np.asarray(predicted_voltage, dtype=np.float64)
    mask = np.asarray(evaluation_mask)
    if truth.ndim != 2 or prediction.shape != truth.shape or mask.shape != truth.shape:
        raise ValueError("voltage and mask must share (scenarios,time) shape")
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError("voltage trajectories must be finite")
    if mask.dtype.kind != "b":
        raise ValueError("evaluation_mask must be boolean")
    if np.any(np.sum(mask, axis=1) == 0):
        raise ValueError("each scenario needs at least one evaluated voltage sample")
    if not math.isfinite(lower_pu) or not math.isfinite(upper_pu) \
            or lower_pu >= upper_pu:
        raise ValueError("voltage safety bounds must be finite and ordered")
    true_in_band = (~mask) | ((truth >= lower_pu) & (truth <= upper_pu))
    pred_in_band = (~mask) | (
        (prediction >= lower_pu) & (prediction <= upper_pu)
    )
    true_safe = np.all(true_in_band, axis=1)
    predicted_safe = np.all(pred_in_band, axis=1)
    false_safe = predicted_safe & ~true_safe
    n = int(truth.shape[0])
    count = int(np.count_nonzero(false_safe))
    return VoltageSafetyClassification(
        true_safe=true_safe,
        predicted_safe=predicted_safe,
        false_safe=false_safe,
        false_safe_count=count,
        false_safe_rate=count / n,
        n_scenarios=n,
    )


def aggregate_scenarios_by_config(
    scenario_values: object,
    *,
    config_ids: Sequence[object],
) -> tuple[np.ndarray, np.ndarray]:
    """Average repeated scenarios within each plant configuration."""
    values = np.asarray(scenario_values, dtype=np.float64)
    if values.ndim < 1 or values.shape[0] == 0 or not np.isfinite(values).all():
        raise ValueError("scenario_values must be a non-empty finite scenario array")
    ids = np.asarray(config_ids)
    if ids.ndim != 1 or len(ids) != values.shape[0]:
        raise ValueError("config_ids must have one entry per scenario")
    canonical: list[int] = []
    for value in ids.tolist():
        if isinstance(value, bool):
            raise ValueError("config IDs must be positive integers")
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("config IDs must be positive integers") from exc
        integer = int(numeric)
        if not math.isfinite(numeric) or numeric != integer or integer <= 0:
            raise ValueError("config IDs must be positive integers")
        canonical.append(integer)
    ids_a = np.asarray(canonical, dtype=np.int64)
    unique = np.unique(ids_a)
    grouped = np.stack([np.mean(values[ids_a == value], axis=0)
                        for value in unique])
    return grouped, unique


@dataclass(frozen=True)
class WorstStratum:
    worst: str
    means: dict[str, float]


def worst_stratum(values: object, *, strata: Sequence[object]) -> WorstStratum:
    """Return the largest mean error across named scenario/config strata."""
    errors = np.asarray(values, dtype=np.float64)
    labels = np.asarray(strata, dtype=object)
    if errors.ndim != 1 or errors.size == 0 or not np.isfinite(errors).all():
        raise ValueError("values must be a non-empty finite one-dimensional array")
    if labels.ndim != 1 or len(labels) != len(errors):
        raise ValueError("strata must have one label per scenario/configuration")
    tokens = np.asarray([str(value).strip() for value in labels], dtype=object)
    if any(not value for value in tokens):
        raise ValueError("stratum labels must be non-empty")
    means = {
        str(label): float(np.mean(errors[tokens == label]))
        for label in sorted(set(tokens.tolist()))
    }
    worst = max(means, key=lambda label: (means[label], label))
    return WorstStratum(worst=worst, means=means)

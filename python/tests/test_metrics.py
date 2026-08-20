from __future__ import annotations

import math

import numpy as np
import pytest

from pinn_upqc_stage2.metrics import (
    aggregate_scenarios_by_config,
    event_energy_errors,
    scenario_normalized_interval_width,
    scenario_rmse,
    simultaneous_trajectory_coverage,
    voltage_safety_classification,
    wilson_interval,
    worst_stratum,
)
from pinn_upqc_stage2.physics import E_BESS_J, P_CRITICAL_BASE_W


def test_rmse_returns_one_value_per_scenario_and_channel() -> None:
    truth = np.zeros((2, 2, 3))
    pred = np.zeros_like(truth)
    pred[0, :, 0] = [3.0, 4.0]
    pred[1, :, 2] = [1.0, -1.0]

    result = scenario_rmse(truth, pred)

    np.testing.assert_allclose(result[0, 0], math.sqrt(12.5))
    np.testing.assert_allclose(result[1, 2], 1.0)
    assert result.shape == (2, 3)


def test_soc_event_energy_error_and_variable_load_normalization_are_explicit() -> None:
    truth = np.zeros((1, 3, 3))
    pred = np.zeros_like(truth)
    truth[0, :, 2] = [80.0, 79.9, 79.8]
    pred[0, :, 2] = [80.0, 79.9, 79.81]
    context = np.array([[1.25, 1.0, 1.0, 80.0, 1.0]])
    time_s = np.array([0.0, 0.1, 0.2])
    event = np.array([[0.5, 0.0, 0.1, 0.0, 0.1, 0.1]])

    result = event_energy_errors(
        truth, pred, time_s=time_s, event=event, context=context
    )

    expected_j = E_BESS_J / 100.0 * 0.01
    expected_reference_j = P_CRITICAL_BASE_W * 1.25 * (
        (1.0 - 0.5) * 0.1 + (1.0 - 0.0) * 0.1
    )
    np.testing.assert_allclose(result.absolute_j, [expected_j])
    np.testing.assert_allclose(result.absolute_kwh, [expected_j / 3.6e6])
    np.testing.assert_allclose(
        result.normalized_by_missing_load_energy,
        [expected_j / expected_reference_j],
    )


def test_simultaneous_coverage_and_width_use_scenarios_not_time_as_n() -> None:
    truth = np.array(
        [
            [[0.0, 0.0], [1.0, 1.0]],
            [[0.0, 0.0], [2.0, 1.0]],
        ]
    )
    lower = np.zeros_like(truth)
    upper = np.ones_like(truth)

    coverage = simultaneous_trajectory_coverage(truth, lower, upper)
    assert coverage.per_scenario_output.tolist() == [[True, True], [False, True]]
    np.testing.assert_allclose(coverage.rate_by_output, [0.5, 1.0])
    assert coverage.n_scenarios == 2

    width = scenario_normalized_interval_width(
        lower, upper, normalization_scale=np.array([2.0, 4.0])
    )
    np.testing.assert_allclose(width, [[0.5, 0.25], [0.5, 0.25]])


def test_wilson_interval_matches_known_binomial_result() -> None:
    interval = wilson_interval(successes=90, total=100, confidence=0.95)
    np.testing.assert_allclose(interval, (0.82563, 0.94477), atol=1e-4)
    with pytest.raises(ValueError, match="scenario total"):
        wilson_interval(1, 0)


def test_false_safe_voltage_is_classified_once_per_scenario() -> None:
    truth = np.array([[1.0, 0.89, 1.0], [1.0, 1.0, 1.0]])
    pred = np.array([[1.0, 0.95, 1.0], [1.0, 1.11, 1.0]])
    evaluated = np.array([[False, True, True], [False, True, True]])

    result = voltage_safety_classification(truth, pred, evaluation_mask=evaluated)

    assert result.true_safe.tolist() == [False, True]
    assert result.predicted_safe.tolist() == [True, False]
    assert result.false_safe.tolist() == [True, False]
    assert result.false_safe_count == 1
    assert result.false_safe_rate == 0.5


def test_config_aggregation_and_worst_stratum_do_not_pseudoreplicate() -> None:
    scenario_values = np.array([1.0, 3.0, 10.0, 14.0])
    config_values, config_ids = aggregate_scenarios_by_config(
        scenario_values, config_ids=[1, 1, 2, 2]
    )
    np.testing.assert_allclose(config_values, [2.0, 12.0])
    assert config_ids.tolist() == [1, 2]

    result = worst_stratum(
        values=[1.0, 3.0, 8.0, 12.0],
        strata=["grid", "grid", "load", "load"],
    )
    assert result.worst == "load"
    assert result.means == {"grid": 2.0, "load": 10.0}

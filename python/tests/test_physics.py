from __future__ import annotations

import pytest
import torch

from pinn_upqc_stage2 import physics


def _events(n: int) -> torch.Tensor:
    event = torch.tensor([0.5, 0.03, 0.04, 0.0, 0.12, 0.04])
    return event.repeat(n, 1)


def _contexts(n: int) -> torch.Tensor:
    return torch.tensor([1.0, 1.0, 1.0, 80.0, 1.0]).repeat(n, 1)


def test_source_support_and_band_match_the_10kv_event_contract() -> None:
    t = torch.tensor([0.0, 0.031, 0.033, 0.071, 0.121, 0.123, 0.161])
    event = _events(len(t))
    source = physics.source_pu(t, event).squeeze(1)
    torch.testing.assert_close(
        source, torch.tensor([1.0, 0.5, 0.5, 1.0, 0.0, 0.0, 1.0])
    )
    active = physics.support_active(t, event).squeeze(1)
    assert active.tolist() == [False, False, True, False, False, True, False]

    y = torch.column_stack((torch.full_like(t, 0.89),
                            torch.full_like(t, 2000.0),
                            torch.full_like(t, 80.0)))
    residuals = physics.physics_residuals(y, t, event)
    assert residuals["band"].shape == (len(t), 1)
    assert residuals["band"][2].item() == pytest.approx(0.01)
    assert residuals["band"][0].item() == 0.0
    assert residuals["src"][0].item() == pytest.approx(0.09)


def test_load_power_is_scenario_specific() -> None:
    t = torch.tensor([0.14, 0.14])
    event = _events(2)
    context = _contexts(2)
    context[:, 0] = torch.tensor([0.75, 1.25])
    p = physics.injected_power(torch.ones(2, 1), t, event, context)
    torch.testing.assert_close(p.squeeze(1), torch.tensor([1.5e6, 2.5e6]))


def test_integral_capacitor_term_uses_validated_1p2_f_mapping() -> None:
    t = torch.tensor([[0.0, 0.1]], dtype=torch.float64)
    event = torch.tensor([[1.0, 0.03, 0.04, 1.0, 0.12, 0.04]],
                         dtype=torch.float64)
    context = torch.tensor([[1.0, 1.0, 1.0, 80.0, 1.0]],
                           dtype=torch.float64)
    y0 = torch.tensor([[1.0, 2000.0, 80.0]], dtype=torch.float64)
    y = y0[:, None, :].repeat(1, 2, 1)
    y[:, 1, 1] = 2010.0
    p_xch = torch.zeros(1, 2, 1, dtype=torch.float64)

    residual = physics.integral_energy_residual(
        y, p_xch, t, event, context, y0
    )

    expected_j = -0.5 * 1.2 * (2010.0**2 - 2000.0**2)
    assert residual[0, 1, 0].item() == pytest.approx(
        expected_j / physics.E_NORM_J, rel=1e-12
    )


def test_integral_residual_is_contextual_finite_and_differentiable() -> None:
    batch, grid = 2, 5
    t = torch.linspace(0.0, 0.2, grid).repeat(batch, 1)
    event = _events(batch)
    context = _contexts(batch).requires_grad_()
    context.data[:, 0] = torch.tensor([0.75, 1.25])
    context.data[:, 4] = torch.tensor([0.9, 1.1])
    y0 = torch.tensor([[1.0, 2000.0, 60.0],
                       [1.0, 1990.0, 94.0]])
    y = y0[:, None, :].repeat(1, grid, 1).clone().requires_grad_()
    p_xch = torch.zeros(batch, grid, 1, requires_grad=True)

    residual = physics.integral_energy_residual(
        y, p_xch, t, event, context, y0
    )

    assert residual.shape == (batch, grid, 1)
    assert torch.isfinite(residual).all()
    residual.square().mean().backward()
    assert y.grad is not None and torch.isfinite(y.grad).all()
    assert p_xch.grad is not None and torch.isfinite(p_xch.grad).all()
    assert context.grad is not None and torch.isfinite(context.grad).all()


def test_initial_condition_requires_each_recorded_scenario_target() -> None:
    predicted = torch.tensor([[1.0, 2000.0, 59.9],
                              [0.99, 1990.0, 93.8]])
    target = torch.tensor([[1.0, 2000.0, 60.0],
                           [1.0, 1990.0, 94.0]])
    scale = torch.tensor([1.0, 2000.0, 80.0])

    residual = physics.initial_condition_residual(predicted, target, scale)

    torch.testing.assert_close(residual[0], torch.tensor([0.0, 0.0, -0.00125]))
    assert residual.shape == (2, 3)
    with pytest.raises(TypeError):
        physics.initial_condition_residual(predicted)  # type: ignore[call-arg]

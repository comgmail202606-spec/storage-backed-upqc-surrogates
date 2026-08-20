"""Variable-context physics residuals for the fixed 10 kV Stage-2 system.

The validated Simulink mapping is authoritative: nominal critical active load
is 2 MW and nominal DC-link capacitance is **1.2 F**.  Every residual receives
physical (not normalised) event/context tensors and an explicit recorded
scenario initial target.
"""

from __future__ import annotations

import torch

from .schema import CONTEXT_DIM, EVENT_DIM, OUTPUT_DIM


V_LL_V = 10.0e3
F_NOM_HZ = 50.0
P_CRITICAL_BASE_W = 2.0e6
C_DC_BASE_F = 1.2
Q_BATT_AH = 720.0
V_BATT_NOM_V = 2000.0
E_BESS_J = Q_BATT_AH * 3600.0 * V_BATT_NOM_V
V_BAND_LO = 0.90
V_BAND_HI = 1.10
T_SETTLE_S = 2.0e-3
SOURCE_SLACK_PU = 0.02
INTERRUPTION_THRESHOLD_PU = 0.20
E_NORM_J = P_CRITICAL_BASE_W * 0.1
P_XCH_SCALE_W = P_CRITICAL_BASE_W
Y_REFERENCE_SCALE = torch.tensor([1.0, 2000.0, 80.0])


def _check_event(event: torch.Tensor, batch: int) -> None:
    if event.ndim != 2 or event.shape != (batch, EVENT_DIM):
        raise ValueError(
            f"event must have shape ({batch}, {EVENT_DIM}), got {tuple(event.shape)}"
        )


def _check_context(context: torch.Tensor, batch: int) -> None:
    if context.ndim != 2 or context.shape != (batch, CONTEXT_DIM):
        raise ValueError(
            f"context must have shape ({batch}, {CONTEXT_DIM}), "
            f"got {tuple(context.shape)}"
        )


def source_pu(t_s: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """Exact piecewise-constant source magnitude used by the disturbance blocks."""
    t = t_s.reshape(-1, 1)
    _check_event(event, t.shape[0])
    r_sag, t_sag, duration_sag = event[:, 0:1], event[:, 1:2], event[:, 2:3]
    r_int, t_int, duration_int = event[:, 3:4], event[:, 4:5], event[:, 5:6]
    voltage = torch.ones_like(t)
    voltage = torch.where(
        (t >= t_sag) & (t < t_sag + duration_sag), r_sag, voltage
    )
    return torch.where(
        (t >= t_int) & (t < t_int + duration_int), r_int, voltage
    )


def support_active(t_s: torch.Tensor, event: torch.Tensor,
                   *, settle_s: float = T_SETTLE_S) -> torch.Tensor:
    """Whether converter support is assessed after settling inside either event."""
    t = t_s.reshape(-1, 1)
    _check_event(event, t.shape[0])
    in_sag = ((t >= event[:, 1:2] + settle_s)
              & (t < event[:, 1:2] + event[:, 2:3]))
    in_int = ((t >= event[:, 4:5] + settle_s)
              & (t < event[:, 4:5] + event[:, 5:6]))
    return in_sag | in_int


def critical_active_power_w(context: torch.Tensor) -> torch.Tensor:
    """Scenario-specific critical active load from the validated block map."""
    _check_context(context, context.shape[0])
    return P_CRITICAL_BASE_W * context[:, 0:1]


def dc_link_capacitance_f(context: torch.Tensor) -> torch.Tensor:
    """Scenario-specific capacitance; nominal context maps to exactly 1.2 F."""
    _check_context(context, context.shape[0])
    return C_DC_BASE_F * context[:, 4:5]


def injected_power(v_pu: torch.Tensor, t_s: torch.Tensor,
                   event: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
    """Ideal support power using each scenario's active-load scale."""
    t = t_s.reshape(-1, 1)
    batch = t.shape[0]
    if v_pu.shape != (batch, 1):
        raise ValueError(f"v_pu must have shape ({batch}, 1)")
    _check_event(event, batch)
    _check_context(context, batch)
    source = source_pu(t, event)
    p_load = critical_active_power_w(context) * v_pu.square()
    interruption = source <= INTERRUPTION_THRESHOLD_PU
    missing_fraction = (
        1.0 - source / v_pu.clamp_min(1.0e-3)
    ).clamp_min(0.0)
    support = torch.where(interruption, p_load, missing_fraction * p_load)
    in_any_event = (
        ((t >= event[:, 1:2]) & (t < event[:, 1:2] + event[:, 2:3]))
        | ((t >= event[:, 4:5]) & (t < event[:, 4:5] + event[:, 5:6]))
    )
    return torch.where(in_any_event, support, torch.zeros_like(support))


def _cumulative_trapezoid(values: torch.Tensor,
                          t_s: torch.Tensor) -> torch.Tensor:
    if values.ndim != 3 or values.shape[-1] != 1:
        raise ValueError("values must have shape (B, K, 1)")
    if t_s.ndim != 2 or t_s.shape != values.shape[:2]:
        raise ValueError("t must have shape (B, K) matching values")
    dt = (t_s[:, 1:] - t_s[:, :-1]).unsqueeze(-1)
    if torch.any(dt < 0):
        raise ValueError("time grids must be non-decreasing")
    areas = 0.5 * (values[:, 1:] + values[:, :-1]) * dt
    return torch.cat(
        (torch.zeros_like(values[:, :1]), torch.cumsum(areas, dim=1)), dim=1
    )


def integral_energy_residual(
    y: torch.Tensor,
    p_xch: torch.Tensor,
    t_s: torch.Tensor,
    event: torch.Tensor,
    context: torch.Tensor,
    recorded_y0: torch.Tensor,
) -> torch.Tensor:
    """Scenario-specific integrated battery/DC-link energy residual.

    ``recorded_y0`` has shape ``(B, 3)`` and is deliberately mandatory.  This
    prevents a variable-SOC experiment from falling back to a nominal 80 %
    constant or anchoring the balance to an untrained network prediction.
    """
    if y.ndim != 3 or y.shape[-1] != OUTPUT_DIM:
        raise ValueError("y must have shape (B, K, 3)")
    batch, n_grid, _ = y.shape
    if p_xch.shape != (batch, n_grid, 1):
        raise ValueError(f"p_xch must have shape ({batch}, {n_grid}, 1)")
    if t_s.shape != (batch, n_grid):
        raise ValueError(f"t must have shape ({batch}, {n_grid})")
    _check_event(event, batch)
    _check_context(context, batch)
    if recorded_y0.shape != (batch, OUTPUT_DIM):
        raise ValueError(f"recorded_y0 must have shape ({batch}, {OUTPUT_DIM})")

    event_flat = event.repeat_interleave(n_grid, dim=0)
    context_flat = context.repeat_interleave(n_grid, dim=0)
    p_injected = injected_power(
        y[..., 0:1].reshape(batch * n_grid, 1),
        t_s.reshape(batch * n_grid),
        event_flat,
        context_flat,
    ).reshape(batch, n_grid, 1)

    soc0 = recorded_y0[:, 2:3, None].transpose(1, 2)
    v_dc0 = recorded_y0[:, 1:2, None].transpose(1, 2)
    e_battery = E_BESS_J / 100.0 * (soc0 - y[..., 2:3])
    e_flow = _cumulative_trapezoid(p_injected + p_xch, t_s)
    capacitance = dc_link_capacitance_f(context).reshape(batch, 1, 1)
    e_capacitor = 0.5 * capacitance * (y[..., 1:2].square() - v_dc0.square())
    return (e_battery - e_flow - e_capacitor) / E_NORM_J


def physics_residuals(y: torch.Tensor, t_s: torch.Tensor,
                      event: torch.Tensor) -> dict[str, torch.Tensor]:
    """10 kV source and supported-voltage inequalities on scattered samples."""
    if y.ndim != 2 or y.shape[1] != OUTPUT_DIM:
        raise ValueError("y must have shape (B, 3)")
    batch = y.shape[0]
    if t_s.reshape(-1).shape[0] != batch:
        raise ValueError("t and y batch dimensions must match")
    _check_event(event, batch)
    voltage = y[:, 0:1]
    active = support_active(t_s, event)
    band = torch.where(
        active,
        torch.relu(V_BAND_LO - voltage) + torch.relu(voltage - V_BAND_HI),
        torch.zeros_like(voltage),
    )
    source = torch.relu(source_pu(t_s, event) - voltage - SOURCE_SLACK_PU)
    return {"band": band, "src": source}


def initial_condition_residual(
    predicted_y0: torch.Tensor,
    recorded_y0: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Match each scenario to its complete recorded post-warm-up initial state."""
    if predicted_y0.ndim != 2 or predicted_y0.shape[1] != OUTPUT_DIM:
        raise ValueError("predicted_y0 must have shape (B, 3)")
    if recorded_y0.shape != predicted_y0.shape:
        raise ValueError("recorded_y0 must match predicted_y0 shape")
    scale = torch.as_tensor(
        scale, device=predicted_y0.device, dtype=predicted_y0.dtype
    )
    if scale.shape != (OUTPUT_DIM,) or torch.any(scale <= 0):
        raise ValueError("scale must be a positive 3-vector")
    return (predicted_y0 - recorded_y0.to(
        device=predicted_y0.device, dtype=predicted_y0.dtype
    )) / scale

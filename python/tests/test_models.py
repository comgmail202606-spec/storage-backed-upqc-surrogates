from __future__ import annotations

import copy

import pytest
import torch

from pinn_upqc_stage2.models import (
    ARM_ARCHITECTURES,
    build_model,
    count_parameters,
    load_model_checkpoint,
    save_model_checkpoint,
)


ALL_ARMS = ("B1", "B2", "B3", "B4", "M")
CLOSURE_ARMS = ("B1", "B4", "M")


@pytest.mark.parametrize("arm", ALL_ARMS)
def test_factory_forward_backward_contract(arm: str) -> None:
    model = build_model(arm)
    n = 7
    t = torch.linspace(0.0, 0.2, n, requires_grad=True)
    event = torch.randn(n, 6, requires_grad=True)
    context = torch.randn(n, 5, requires_grad=True)

    y = model(t, event, context)

    assert model.architecture == ARM_ARCHITECTURES[arm]
    assert y.shape == (n, 3)
    assert torch.isfinite(y).all()
    y.square().mean().backward()
    assert t.grad is not None and torch.isfinite(t.grad).all()
    assert event.grad is not None and torch.isfinite(event.grad).all()
    assert context.grad is not None and torch.isfinite(context.grad).all()


@pytest.mark.parametrize("arm", ALL_ARMS)
def test_all_arms_cuda_smoke_when_available(arm: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available in this environment")
    model = build_model(arm).cuda()
    t = torch.linspace(0.0, 0.2, 4, device="cuda", requires_grad=True)
    event = torch.zeros(4, 6, device="cuda", requires_grad=True)
    context = torch.zeros(4, 5, device="cuda", requires_grad=True)
    loss = model(t, event, context).square().mean()
    if model.has_closure:
        _, p_xch = model.forward_closure(t, event, context)
        assert p_xch.shape == (4, 1)
        assert torch.isfinite(p_xch).all()
        loss = loss + (p_xch / 2.0e6).square().mean()
    loss.backward()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


@pytest.mark.parametrize("arm", CLOSURE_ARMS)
def test_closure_arms_return_finite_exchange_power(arm: str) -> None:
    model = build_model(arm)
    t = torch.linspace(0.0, 0.2, 9, requires_grad=True)
    event = torch.randn(9, 6, requires_grad=True)
    context = torch.randn(9, 5, requires_grad=True)

    y, p_xch = model.forward_closure(t, event, context)

    assert y.shape == (9, 3)
    assert p_xch.shape == (9, 1)
    assert torch.isfinite(p_xch).all()
    p_xch.mean().backward()
    assert t.grad is not None and torch.isfinite(t.grad).all()
    assert event.grad is not None and torch.isfinite(event.grad).all()
    assert context.grad is not None and torch.isfinite(context.grad).all()


@pytest.mark.parametrize("arm", ("B2", "B3"))
def test_data_only_arms_reject_closure_calls(arm: str) -> None:
    model = build_model(arm)
    with pytest.raises(RuntimeError, match="does not have a closure"):
        model.forward_closure(torch.zeros(2), torch.zeros(2, 6),
                              torch.zeros(2, 5))


def test_deeponet_and_regime_gated_architecture_is_explicit() -> None:
    for arm in ("B3", "B4", "M"):
        model = build_model(arm)
        assert model.branch_input_dim == 11
        assert model.trunk_uses_fourier is True

    proposed = build_model("M")
    assert proposed.n_closure_experts >= 3
    assert proposed.closure_max_frequency_hz <= 200.0
    weights = proposed.closure_weights(torch.randn(8, 5))
    assert weights.shape == (8, proposed.n_closure_experts)
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(8))
    assert (weights >= 0).all()


def test_backbone_budgets_are_matched_and_totals_are_recordable() -> None:
    models = {arm: build_model(arm) for arm in ALL_ARMS}
    assert models["B1"].backbone_parameter_count == \
        models["B2"].backbone_parameter_count
    assert models["B3"].backbone_parameter_count == \
        models["B4"].backbone_parameter_count == \
        models["M"].backbone_parameter_count

    conditional = models["B1"].backbone_parameter_count
    deeponet = models["B3"].backbone_parameter_count
    assert abs(conditional - deeponet) / max(conditional, deeponet) <= 0.10
    totals = {arm: count_parameters(model) for arm, model in models.items()}
    assert all(40_000 <= count <= 100_000 for count in totals.values())


def test_strict_checkpoint_roundtrip_and_wrong_architecture_rejection(
    tmp_path,
) -> None:
    torch.manual_seed(14)
    model = build_model("M")
    t = torch.linspace(0.0, 0.2, 5)
    event = torch.randn(5, 6)
    context = torch.randn(5, 5)
    expected = model(t, event, context).detach()
    path = tmp_path / "model.pt"

    save_model_checkpoint(path, model, extra={"seed": 14})
    restored, extra = load_model_checkpoint(
        path, expected_architecture="rc_ricno"
    )

    torch.testing.assert_close(restored(t, event, context), expected)
    assert extra == {"seed": 14}
    with pytest.raises(ValueError, match="architecture"):
        load_model_checkpoint(path, expected_architecture="deeponet_data")

    payload = torch.load(path, map_location="cpu", weights_only=False)
    tampered = copy.deepcopy(payload)
    tampered["architecture"] = "deeponet_data"
    with pytest.raises(RuntimeError):
        load_model_checkpoint(tampered)


def test_unknown_architecture_and_bad_input_dimensions_are_rejected() -> None:
    with pytest.raises(ValueError, match="unknown architecture"):
        build_model("transformer_guess")
    model = build_model("B1")
    with pytest.raises(ValueError, match="event_norm"):
        model(torch.zeros(3), torch.zeros(3, 5), torch.zeros(3, 5))
    with pytest.raises(ValueError, match="context_norm"):
        model(torch.zeros(3), torch.zeros(3, 6), torch.zeros(3, 4))

"""Stage-2 surrogate model families with one strict public contract.

All models receive event and plant context as separate tensors.  The separation
is kept at the API boundary even for the conditional-field baselines so that a
training caller cannot silently omit or reorder the five plant variables.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from .schema import CONTEXT_DIM, EVENT_DIM, OUTPUT_DIM


P_XCH_SCALE_W = 2.0e6
CHECKPOINT_SCHEMA = "stage2-model-checkpoint-v1"
ARM_ARCHITECTURES = {
    "B1": "conditional_closure",
    "B2": "conditional_data",
    "B3": "deeponet_data",
    "B4": "deeponet_static_closure",
    "M": "rc_ricno",
}
_ARCHITECTURE_ARMS = {value: key for key, value in ARM_ARCHITECTURES.items()}


class FourierTimeFeatures(nn.Module):
    """Fixed Fourier features for time measured in seconds."""

    def __init__(self, n_frequencies: int, max_frequency_hz: float,
                 *, t_end_s: float = 0.2) -> None:
        super().__init__()
        if n_frequencies <= 0 or max_frequency_hz <= 0 or t_end_s <= 0:
            raise ValueError("Fourier feature settings must be positive")
        frequencies = torch.logspace(
            0.0, math.log10(float(max_frequency_hz)), n_frequencies
        )
        self.register_buffer("frequencies_hz", frequencies)
        self.t_end_s = float(t_end_s)
        self.out_dim = 1 + 2 * n_frequencies

    def forward(self, t_s: torch.Tensor) -> torch.Tensor:
        t_s = t_s.reshape(-1, 1)
        angle = 2.0 * math.pi * t_s * self.frequencies_hz.to(
            device=t_s.device, dtype=t_s.dtype
        )
        return torch.cat(
            (t_s / self.t_end_s, torch.sin(angle), torch.cos(angle)), dim=-1
        )


def _mlp(dimensions: list[int], *, final_activation: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    for index, (d_in, d_out) in enumerate(zip(dimensions[:-1], dimensions[1:])):
        layers.append(nn.Linear(d_in, d_out))
        if index < len(dimensions) - 2 or final_activation:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


def count_parameters(module: nn.Module) -> int:
    """Count trainable parameters, including a closure head when present."""
    return sum(parameter.numel() for parameter in module.parameters()
               if parameter.requires_grad)


class ConditionalFieldBackbone(nn.Module):
    """Matched continuous conditional field used by B1 and B2."""

    def __init__(self) -> None:
        super().__init__()
        self.time_features = FourierTimeFeatures(32, 1024.0)
        combined_dim = EVENT_DIM + CONTEXT_DIM
        self.network = _mlp(
            [self.time_features.out_dim + combined_dim, 128, 128, 128,
             OUTPUT_DIM]
        )

    def forward(self, t_s: torch.Tensor, event_norm: torch.Tensor,
                context_norm: torch.Tensor) -> torch.Tensor:
        features = torch.cat(
            (self.time_features(t_s), event_norm, context_norm), dim=-1
        )
        return self.network(features)


class DeepONetBackbone(nn.Module):
    """Context DeepONet with a joint event/context branch and Fourier trunk."""

    latent_dim = 48

    def __init__(self) -> None:
        super().__init__()
        self.time_features = FourierTimeFeatures(32, 1024.0)
        branch_dim = EVENT_DIM + CONTEXT_DIM
        product_dim = OUTPUT_DIM * self.latent_dim
        self.branch = _mlp([branch_dim, 80, 80, product_dim])
        self.trunk = _mlp([self.time_features.out_dim, 80, 80, product_dim])
        self.output_bias = nn.Parameter(torch.zeros(OUTPUT_DIM))

    def forward(self, t_s: torch.Tensor, event_norm: torch.Tensor,
                context_norm: torch.Tensor) -> torch.Tensor:
        branch_input = torch.cat((event_norm, context_norm), dim=-1)
        batch = branch_input.shape[0]
        branch = self.branch(branch_input).reshape(
            batch, OUTPUT_DIM, self.latent_dim
        )
        trunk = self.trunk(self.time_features(t_s)).reshape(
            batch, OUTPUT_DIM, self.latent_dim
        )
        return (branch * trunk).sum(dim=-1) / math.sqrt(self.latent_dim) \
            + self.output_bias


class StaticClosureHead(nn.Module):
    """One low-bandwidth exchange-power head for the static baselines."""

    max_frequency_hz = 200.0

    def __init__(self) -> None:
        super().__init__()
        self.time_features = FourierTimeFeatures(8, self.max_frequency_hz)
        input_dim = self.time_features.out_dim + EVENT_DIM + CONTEXT_DIM
        self.network = _mlp([input_dim, 64, 32, 1])

    def forward(self, t_s: torch.Tensor, event_norm: torch.Tensor,
                context_norm: torch.Tensor) -> torch.Tensor:
        features = torch.cat(
            (self.time_features(t_s), event_norm, context_norm), dim=-1
        )
        return self.network(features) * P_XCH_SCALE_W


class RegimeGatedClosureHead(nn.Module):
    """Low-bandwidth experts mixed only by the plant-context regime."""

    max_frequency_hz = 200.0

    def __init__(self, n_experts: int = 3) -> None:
        super().__init__()
        if n_experts < 3:
            raise ValueError("the regime-gated closure requires at least 3 experts")
        self.n_experts = int(n_experts)
        self.time_features = FourierTimeFeatures(8, self.max_frequency_hz)
        expert_input_dim = self.time_features.out_dim + EVENT_DIM
        self.experts = nn.ModuleList(
            [_mlp([expert_input_dim, 48, 24, 1]) for _ in range(n_experts)]
        )
        self.gate = _mlp([CONTEXT_DIM, 16, n_experts])

    def weights(self, context_norm: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.gate(context_norm), dim=-1)

    def forward(self, t_s: torch.Tensor, event_norm: torch.Tensor,
                context_norm: torch.Tensor) -> torch.Tensor:
        expert_input = torch.cat((self.time_features(t_s), event_norm), dim=-1)
        expert_outputs = torch.cat(
            [expert(expert_input) for expert in self.experts], dim=-1
        )
        mixed = (self.weights(context_norm) * expert_outputs).sum(
            dim=-1, keepdim=True
        )
        return mixed * P_XCH_SCALE_W


class Stage2Surrogate(nn.Module):
    """Uniform wrapper around every pre-registered Stage-2 model arm."""

    def __init__(self, arm: str, architecture: str) -> None:
        super().__init__()
        self.arm = arm
        self.architecture = architecture
        self.branch_input_dim = EVENT_DIM + CONTEXT_DIM
        self.trunk_uses_fourier = True
        self.model_config: dict[str, Any] = {}

        if architecture.startswith("conditional_"):
            self.backbone = ConditionalFieldBackbone()
        else:
            self.backbone = DeepONetBackbone()

        if architecture in {"conditional_closure", "deeponet_static_closure"}:
            self.closure_head: nn.Module | None = StaticClosureHead()
        elif architecture == "rc_ricno":
            self.closure_head = RegimeGatedClosureHead(n_experts=3)
        else:
            self.closure_head = None

    @property
    def has_closure(self) -> bool:
        return self.closure_head is not None

    @property
    def backbone_parameter_count(self) -> int:
        return count_parameters(self.backbone)

    @property
    def n_closure_experts(self) -> int:
        if isinstance(self.closure_head, RegimeGatedClosureHead):
            return self.closure_head.n_experts
        return 1 if self.closure_head is not None else 0

    @property
    def closure_max_frequency_hz(self) -> float:
        if self.closure_head is None:
            return 0.0
        return float(self.closure_head.max_frequency_hz)

    def closure_weights(self, context_norm: torch.Tensor) -> torch.Tensor:
        if not isinstance(self.closure_head, RegimeGatedClosureHead):
            raise RuntimeError("this architecture does not have a gated closure")
        self._validate_context(context_norm, context_norm.shape[0])
        return self.closure_head.weights(context_norm)

    @staticmethod
    def _validate_event(event_norm: torch.Tensor, batch: int) -> None:
        if event_norm.ndim != 2 or event_norm.shape != (batch, EVENT_DIM):
            raise ValueError(
                f"event_norm must have shape ({batch}, {EVENT_DIM}), "
                f"got {tuple(event_norm.shape)}"
            )

    @staticmethod
    def _validate_context(context_norm: torch.Tensor, batch: int) -> None:
        if context_norm.ndim != 2 or context_norm.shape != (batch, CONTEXT_DIM):
            raise ValueError(
                f"context_norm must have shape ({batch}, {CONTEXT_DIM}), "
                f"got {tuple(context_norm.shape)}"
            )

    def _validated_inputs(
        self, t_s: torch.Tensor, event_norm: torch.Tensor,
        context_norm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if t_s.ndim not in {1, 2} or (t_s.ndim == 2 and t_s.shape[1] != 1):
            raise ValueError("t must have shape (B,) or (B, 1)")
        batch = t_s.shape[0]
        self._validate_event(event_norm, batch)
        self._validate_context(context_norm, batch)
        if not (torch.is_floating_point(t_s)
                and torch.is_floating_point(event_norm)
                and torch.is_floating_point(context_norm)):
            raise ValueError("t, event_norm and context_norm must be floating tensors")
        return t_s.reshape(-1), event_norm, context_norm

    def forward(self, t_s: torch.Tensor, event_norm: torch.Tensor,
                context_norm: torch.Tensor) -> torch.Tensor:
        t_s, event_norm, context_norm = self._validated_inputs(
            t_s, event_norm, context_norm
        )
        return self.backbone(t_s, event_norm, context_norm)

    def forward_closure(
        self, t_s: torch.Tensor, event_norm: torch.Tensor,
        context_norm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.closure_head is None:
            raise RuntimeError(f"architecture {self.architecture!r} does not have a closure")
        t_s, event_norm, context_norm = self._validated_inputs(
            t_s, event_norm, context_norm
        )
        y_norm = self.backbone(t_s, event_norm, context_norm)
        p_xch = self.closure_head(t_s, event_norm, context_norm)
        return y_norm, p_xch


def _canonical_architecture(name: str) -> tuple[str, str]:
    token = str(name).strip()
    upper = token.upper()
    if upper in ARM_ARCHITECTURES:
        return upper, ARM_ARCHITECTURES[upper]
    architecture = token.lower()
    if architecture in _ARCHITECTURE_ARMS:
        return _ARCHITECTURE_ARMS[architecture], architecture
    choices = ", ".join((*ARM_ARCHITECTURES, *_ARCHITECTURE_ARMS))
    raise ValueError(f"unknown architecture {name!r}; expected one of {choices}")


def build_model(name: str, **config: Any) -> Stage2Surrogate:
    """Build one pre-registered model; arbitrary architecture invention is rejected."""
    arm, architecture = _canonical_architecture(name)
    if config:
        unknown = ", ".join(sorted(config))
        raise ValueError(f"unsupported model configuration field(s): {unknown}")
    return Stage2Surrogate(arm=arm, architecture=architecture)


def save_model_checkpoint(
    path: str | Path, model: Stage2Surrogate,
    *, extra: Mapping[str, Any] | None = None,
) -> None:
    """Save the architecture identity required for strict reconstruction."""
    if not isinstance(model, Stage2Surrogate):
        raise TypeError("model must be a Stage2Surrogate")
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "architecture": model.architecture,
        "model_config": dict(model.model_config),
        "state_dict": model.state_dict(),
        "extra": dict(extra or {}),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_model_checkpoint(
    source: str | Path | Mapping[str, Any],
    *, expected_architecture: str | None = None,
    map_location: str | torch.device = "cpu",
) -> tuple[Stage2Surrogate, dict[str, Any]]:
    """Strictly reconstruct a checkpoint and reject architecture mismatch."""
    if isinstance(source, Mapping):
        payload = dict(source)
    else:
        payload = torch.load(
            Path(source), map_location=map_location, weights_only=False
        )
    if not isinstance(payload, dict) or payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError(f"checkpoint schema must be {CHECKPOINT_SCHEMA!r}")
    architecture = str(payload.get("architecture", ""))
    _, canonical = _canonical_architecture(architecture)
    if expected_architecture is not None:
        _, expected = _canonical_architecture(expected_architecture)
        if canonical != expected:
            raise ValueError(
                f"checkpoint architecture {canonical!r} != expected architecture "
                f"{expected!r}"
            )
    config = payload.get("model_config", {})
    if not isinstance(config, dict):
        raise ValueError("model_config must be a mapping")
    model = build_model(canonical, **config)
    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, Mapping):
        raise ValueError("checkpoint state_dict must be a mapping")
    model.load_state_dict(state_dict, strict=True)
    extra = payload.get("extra", {})
    if not isinstance(extra, dict):
        raise ValueError("checkpoint extra must be a mapping")
    return model, dict(extra)

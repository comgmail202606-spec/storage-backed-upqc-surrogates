"""Leakage-proof Stage-2 training with ERM and regime-aware group DRO.

Only ``id_train`` is sampled for optimisation and only ``id_val`` may select a
checkpoint.  Calibration and development-test scenarios are held out even
when the caller supplies a combined, already validated formal dataset.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import platform
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from . import physics
from .data import Normalizer, Scenario
from .models import ARM_ARCHITECTURES, Stage2Surrogate, build_model, count_parameters
from .splits import parse_formal_label, validate_formal_partitions

DEVELOPMENT_DESIGN_SHA256 = (
    "f18d6bfa3a7e3890cabe368877c0843900f97771fff6edbcd18adb02d614946f"
)


TRAIN_CHECKPOINT_SCHEMA = "stage2-training-checkpoint-v1"
MANIFEST_SCHEMA = "stage2-training-manifest-v1"


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _json_sha256(value: Any) -> str:
    return _sha256_bytes(_canonical_json(value))


def _tensor_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(_canonical_json(list(tensor.shape)))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _code_sha256() -> str:
    digest = hashlib.sha256()
    package = Path(__file__).resolve().parent
    pinn_root = package.parents[1]
    paths = [*package.glob("*.py"), *(pinn_root / "scripts").glob("*.py")]
    for path in sorted(paths):
        digest.update(path.relative_to(pinn_root).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _scenario_payload(scenario: Scenario) -> dict[str, Any]:
    arrays = {}
    for name, value in (
        ("t", scenario.t), ("v_pu", scenario.v_pu),
        ("v_dc", scenario.v_dc), ("soc", scenario.soc),
        ("event", scenario.theta_event), ("context", scenario.plant_context),
    ):
        array = np.asarray(value, dtype=np.float64)
        arrays[name] = _sha256_bytes(array.tobytes())
    return {
        "sid": int(scenario.sid), "split": scenario.split,
        "config_id": int(scenario.config_id),
        "event_id": int(scenario.event_id), "arrays": arrays,
    }


def _data_sha256(scenarios: Sequence[Scenario]) -> str:
    return _json_sha256([
        _scenario_payload(scenario)
        for scenario in sorted(scenarios, key=lambda item: item.sid)
    ])


def _scenario_identity(scenario: Scenario) -> dict[str, Any]:
    design = str(scenario.meta.get("scenario_csv_sha256", "")).strip().lower()
    if len(design) != 64 or any(char not in "0123456789abcdef" for char in design):
        raise ValueError("every formal scenario requires a design SHA-256 identity")
    return {"design_sha256": design, "sid": int(scenario.sid)}


@dataclass(frozen=True)
class TrainingRoles:
    train: list[Scenario]
    validation: list[Scenario]
    held_out: list[Scenario]


def select_training_roles(scenarios: Sequence[Scenario]) -> TrainingRoles:
    """Validate detailed labels, then expose only the two legal fit roles."""
    partitions = validate_formal_partitions(list(scenarios))
    train = sorted(partitions.get("id_train", []), key=lambda row: row.sid)
    validation = sorted(partitions.get("id_val", []), key=lambda row: row.sid)
    held_out = sorted(
        [row for label, rows in partitions.items()
         if parse_formal_label(label).role in {"calib", "test"}
         for row in rows],
        key=lambda row: row.sid,
    )
    if not train:
        raise ValueError("formal training requires at least one id_train scenario")
    if not validation:
        raise ValueError("checkpoint selection requires at least one id_val scenario")
    return TrainingRoles(train, validation, held_out)


@dataclass(frozen=True)
class RegimeGrouper:
    """Train-fitted central plus low/high group for each of five context axes."""

    lower: np.ndarray
    upper: np.ndarray
    scale: np.ndarray
    active_raw_groups: np.ndarray

    @property
    def n_groups(self) -> int:
        return int(self.active_raw_groups.size)

    def assign(self, contexts: np.ndarray) -> np.ndarray:
        contexts = np.asarray(contexts, dtype=np.float64)
        if contexts.ndim != 2 or contexts.shape[1] != self.lower.size:
            raise ValueError(f"contexts must have shape (N, {self.lower.size})")
        low = (self.lower - contexts) / self.scale
        high = (contexts - self.upper) / self.scale
        violations = np.stack((low, high), axis=-1).reshape(len(contexts), -1)
        winner = np.argmax(violations, axis=1)
        magnitude = violations[np.arange(len(contexts)), winner]
        raw = np.where(magnitude > 0.0, winner + 1, 0).astype(np.int64)
        lookup = {int(group): index
                  for index, group in enumerate(self.active_raw_groups)}
        try:
            return np.array([lookup[int(group)] for group in raw], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(
                f"context maps to raw regime {int(exc.args[0])}, which had no "
                "id_train member when groups were fitted"
            ) from exc

    def to_dict(self) -> dict[str, Any]:
        return {
            "lower": self.lower.tolist(), "upper": self.upper.tolist(),
            "scale": self.scale.tolist(), "n_groups": self.n_groups,
            "active_raw_groups": self.active_raw_groups.tolist(),
            "fit_roles": ["id_train"],
        }


def fit_regime_grouper(scenarios: Sequence[Scenario]) -> RegimeGrouper:
    """Fit deterministic 25/75% train-context cut points, never OOD cut points."""
    if not scenarios or any(row.split != "id_train" for row in scenarios):
        raise ValueError("regime groups must be fitted exclusively on id_train")
    contexts = np.stack([row.plant_context for row in scenarios])
    lower, upper = np.quantile(contexts, [0.25, 0.75], axis=0)
    scale = np.std(contexts, axis=0)
    scale = np.where(scale > np.finfo(np.float64).eps, scale, 1.0)
    provisional = RegimeGrouper(
        lower=lower, upper=upper, scale=scale,
        active_raw_groups=np.arange(1 + 2 * contexts.shape[1], dtype=np.int64),
    )
    active = np.unique(provisional.assign(contexts))
    # ``active`` currently equals raw IDs because provisional mapping is identity.
    return RegimeGrouper(
        lower=lower, upper=upper, scale=scale, active_raw_groups=active
    )


class GroupDROCVaR:
    """Exponentiated group reweighting with within-group empirical CVaR."""

    def __init__(self, n_groups: int, *, eta: float = 0.05,
                 max_weight_ratio: float = 5.0,
                 cvar_fraction: float = 0.5) -> None:
        if n_groups <= 0 or eta < 0 or max_weight_ratio < 1:
            raise ValueError("invalid group-DRO settings")
        if not 0 < cvar_fraction <= 1:
            raise ValueError("cvar_fraction must lie in (0, 1]")
        self.n_groups = int(n_groups)
        self.eta = float(eta)
        self.max_weight_ratio = float(max_weight_ratio)
        self.cvar_fraction = float(cvar_fraction)
        self.log_weights = torch.zeros(self.n_groups, dtype=torch.float64)
        self.update_count = 0

    @property
    def weights(self) -> torch.Tensor:
        return torch.softmax(self.log_weights, dim=0)

    def objective(
        self, losses: torch.Tensor, groups: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if losses.ndim != 1 or groups.shape != losses.shape:
            raise ValueError("losses and groups must be same-length vectors")
        if groups.dtype != torch.long:
            groups = groups.long()
        present = set(int(value) for value in torch.unique(groups).tolist())
        expected = set(range(self.n_groups))
        if present != expected:
            raise ValueError(
                f"group-DRO step must cover all fitted groups; missing "
                f"{sorted(expected - present)}, unexpected {sorted(present - expected)}"
            )
        group_losses: list[torch.Tensor] = []
        for group in range(self.n_groups):
            values = losses[groups == group]
            count = max(1, math.ceil(self.cvar_fraction * values.numel()))
            group_losses.append(torch.topk(values, count).values.mean())
        stacked = torch.stack(group_losses)
        weights = self.weights.to(device=losses.device, dtype=losses.dtype)
        objective = torch.sum(weights * stacked)
        return objective, stacked

    def update_weights(self, group_losses: torch.Tensor) -> None:
        """Perform exactly one detached exponentiated update after a step."""
        if group_losses.shape != (self.n_groups,) \
                or not torch.isfinite(group_losses).all():
            raise ValueError("group_losses must be one finite value per fitted group")
        with torch.no_grad():
            detached = group_losses.detach().double().cpu()
            # Scale-free update protects against unit-dependent loss magnitudes.
            scale = detached.abs().mean().clamp_min(1.0e-12)
            self.log_weights += self.eta * detached / scale
            maximum_span = math.log(self.max_weight_ratio)
            minimum = torch.max(self.log_weights) - maximum_span
            self.log_weights.clamp_(min=float(minimum))
            self.log_weights -= torch.mean(self.log_weights)
            self.update_count += 1

    def state_dict(self) -> dict[str, Any]:
        return {
            "n_groups": self.n_groups, "eta": self.eta,
            "max_weight_ratio": self.max_weight_ratio,
            "cvar_fraction": self.cvar_fraction,
            "log_weights": self.log_weights.clone(),
            "update_count": self.update_count,
        }

    def load_state_dict(self, payload: Mapping[str, Any]) -> None:
        for name in ("n_groups", "eta", "max_weight_ratio", "cvar_fraction"):
            if payload.get(name) != getattr(self, name):
                raise ValueError(f"group-DRO state mismatch for {name}")
        value = torch.as_tensor(payload.get("log_weights"), dtype=torch.float64)
        if value.shape != (self.n_groups,) or not torch.isfinite(value).all():
            raise ValueError("invalid group-DRO log_weights")
        self.log_weights = value.clone()
        update_count = int(payload.get("update_count", 0))
        if update_count < 0:
            raise ValueError("invalid group-DRO update_count")
        self.update_count = update_count


def aggregate_objective(
    objective: str, per_sample_losses: torch.Tensor, groups: torch.Tensor,
    robustifier: GroupDROCVaR | None = None,
) -> torch.Tensor:
    """Aggregate losses independently of the selected model architecture."""
    objective = str(objective).lower()
    if objective == "erm":
        return per_sample_losses.mean()
    if objective == "group_dro":
        if robustifier is None:
            raise ValueError("group_dro requires a GroupDROCVaR robustifier")
        value, _ = robustifier.objective(per_sample_losses, groups)
        return value
    raise ValueError("objective must be 'erm' or 'group_dro'")


def aggregate_accumulated_objective(
    objective: str,
    per_sample_batches: Sequence[torch.Tensor],
    group_batches: Sequence[torch.Tensor],
    robustifier: GroupDROCVaR | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Aggregate a complete optimiser step independent of microbatch partition."""
    if not per_sample_batches or len(per_sample_batches) != len(group_batches):
        raise ValueError("loss/group microbatch lists must be non-empty and aligned")
    losses = torch.cat(list(per_sample_batches))
    groups = torch.cat(list(group_batches))
    if objective == "erm":
        return losses.mean(), None
    if objective == "group_dro":
        if robustifier is None:
            raise ValueError("group_dro requires a GroupDROCVaR robustifier")
        return robustifier.objective(losses, groups)
    raise ValueError("objective must be 'erm' or 'group_dro'")


def robust_energy_loss(residual: torch.Tensor, *, beta: float = 1.0
                       ) -> torch.Tensor:
    """Equal-scenario Huber loss for the dimensionless energy residual."""
    if residual.ndim != 3 or residual.shape[-1] != 1:
        raise ValueError("energy residual must have shape (B, K, 1)")
    if beta <= 0 or not torch.isfinite(residual).all():
        raise ValueError("energy residual must be finite and beta positive")
    absolute = residual.abs()
    pointwise = torch.where(
        absolute < beta,
        0.5 * residual.square() / beta,
        absolute - 0.5 * beta,
    )
    return pointwise.reshape(residual.shape[0], -1).mean(dim=1).mean()


class ScenarioBalancedSampler:
    """Uniform-over-config sampler with explicit event-window oversampling."""

    def __init__(self, scenarios: Sequence[Scenario], normalizer: Normalizer,
                 *, seed: int, grouper: RegimeGrouper | None = None) -> None:
        if not scenarios or any(row.split != "id_train" for row in scenarios):
            raise ValueError("sampler accepts id_train scenarios only")
        self.scenarios = sorted(scenarios, key=lambda row: row.sid)
        self.normalizer = normalizer
        self.rng = np.random.default_rng(int(seed))
        self.grouper = grouper
        self.by_config: dict[int, list[Scenario]] = {}
        for scenario in self.scenarios:
            self.by_config.setdefault(int(scenario.config_id), []).append(scenario)
        self.config_ids = np.array(sorted(self.by_config), dtype=np.int64)

    def state_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.rng.bit_generator.state)

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.rng.bit_generator.state = copy.deepcopy(dict(state))

    def _balanced_configs(self, size: int) -> np.ndarray:
        if size <= 0:
            raise ValueError("batch size must be positive")
        repeats = math.ceil(size / len(self.config_ids))
        values = np.tile(self.config_ids, repeats)[:size].copy()
        self.rng.shuffle(values)
        return values

    def _group_balanced_configs(self, size: int) -> np.ndarray:
        if self.grouper is None:
            raise ValueError("group-balanced sampling requires a RegimeGrouper")
        if size < self.grouper.n_groups:
            raise ValueError(
                f"batch size {size} cannot cover {self.grouper.n_groups} groups"
            )
        config_context = np.stack([
            self.by_config[int(config_id)][0].plant_context
            for config_id in self.config_ids
        ])
        config_groups = self.grouper.assign(config_context)
        by_group = {
            group: self.config_ids[config_groups == group]
            for group in range(self.grouper.n_groups)
        }
        if any(values.size == 0 for values in by_group.values()):
            raise ValueError("every fitted group must contain an id_train config")
        group_sequence = np.tile(
            np.arange(self.grouper.n_groups),
            math.ceil(size / self.grouper.n_groups),
        )[:size]
        self.rng.shuffle(group_sequence)
        return np.array([
            by_group[int(group)][
                int(self.rng.integers(0, len(by_group[int(group)])))
            ]
            for group in group_sequence
        ], dtype=np.int64)

    @staticmethod
    def _event_indices(scenario: Scenario) -> np.ndarray:
        t, event = scenario.t, scenario.theta_event
        mask = (((t >= event[1]) & (t < event[1] + event[2]))
                | ((t >= event[4]) & (t < event[4] + event[5])))
        return np.flatnonzero(mask)

    def _choose_scenarios(self, size: int, *, group_balanced: bool = False
                          ) -> list[Scenario]:
        config_choices = self._group_balanced_configs(size) if group_balanced \
            else self._balanced_configs(size)
        selected: list[Scenario | None] = [None] * size
        for config_id in self.config_ids:
            positions = np.flatnonzero(config_choices == config_id)
            options = self.by_config[int(config_id)]
            scenario_choices = np.tile(
                np.arange(len(options), dtype=np.int64),
                math.ceil(len(positions) / len(options)),
            )[:len(positions)]
            self.rng.shuffle(scenario_choices)
            for position, scenario_index in zip(
                positions, scenario_choices, strict=True
            ):
                selected[int(position)] = options[int(scenario_index)]
        if any(row is None for row in selected):
            raise RuntimeError("internal balanced-sampling assignment failure")
        return [row for row in selected if row is not None]

    def sample_data(self, size: int, *, event_fraction: float,
                    group_balanced: bool = False) -> dict[str, np.ndarray]:
        if not 0 <= event_fraction <= 1:
            raise ValueError("event_fraction must lie in [0, 1]")
        selected = self._choose_scenarios(size, group_balanced=group_balanced)
        event_flags = np.zeros(size, dtype=bool)
        event_flags[:round(size * event_fraction)] = True
        self.rng.shuffle(event_flags)
        time_indices: list[int] = []
        for scenario, event_flag in zip(selected, event_flags, strict=True):
            event_indices = self._event_indices(scenario)
            if event_flag:
                candidates = event_indices
            else:
                candidates = np.setdiff1d(
                    np.arange(len(scenario.t)), event_indices, assume_unique=True
                )
            if candidates.size == 0:
                candidates = np.arange(len(scenario.t))
            time_indices.append(int(candidates[int(self.rng.integers(candidates.size))]))
        event = np.stack([row.theta_event for row in selected])
        context = np.stack([row.plant_context for row in selected])
        y = np.stack([row.y[index] for row, index in zip(selected, time_indices,
                                                          strict=True)])
        return {
            "t": np.array([row.t[index] for row, index in zip(
                selected, time_indices, strict=True)], dtype=np.float32),
            "event_norm": self.normalizer.transform_event(event).astype(np.float32),
            "context_norm": self.normalizer.transform_context(context).astype(np.float32),
            "y_norm": self.normalizer.transform_output(y).astype(np.float32),
            "event_physical": event.astype(np.float32),
            "context_physical": context.astype(np.float32),
            "recorded_y0": np.stack([row.y[0] for row in selected]).astype(np.float32),
            "config_id": np.array([row.config_id for row in selected], dtype=np.int64),
            "scenario_id": np.array([row.sid for row in selected], dtype=np.int64),
        }

    def sample_grid(self, n_scenarios: int, n_grid: int) -> dict[str, np.ndarray]:
        if n_grid < 2:
            raise ValueError("physics grid requires at least two points")
        selected = self._choose_scenarios(n_scenarios)
        event = np.stack([row.theta_event for row in selected])
        context = np.stack([row.plant_context for row in selected])
        t = np.linspace(0.0, 0.2, n_grid, dtype=np.float32)
        return {
            "t": np.repeat(t[None, :], n_scenarios, axis=0),
            "event_norm": self.normalizer.transform_event(event).astype(np.float32),
            "context_norm": self.normalizer.transform_context(context).astype(np.float32),
            "event_physical": event.astype(np.float32),
            "context_physical": context.astype(np.float32),
            "recorded_y0": np.stack([row.y[0] for row in selected]).astype(np.float32),
            "config_id": np.array([row.config_id for row in selected], dtype=np.int64),
        }


def validate_output_path(path: str | Path, stage2_root: str | Path) -> Path:
    """Constrain every run artifact to the isolated Stage-2 tree."""
    output = Path(path).resolve()
    root = Path(stage2_root).resolve()
    try:
        output.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"output path must remain under Stage-2 root {root}") from exc
    if output == root:
        raise ValueError("output path must be a child of the Stage-2 root")
    if "03_pinn" in {part.lower() for part in output.parts}:
        raise ValueError("output path must not write into 03_pinn")
    return output


@dataclass(frozen=True)
class RequiredDataReport:
    """Machine-readable gate that must pass before a production suite starts."""

    path: Path
    expected_schema: str
    expected_success_count: int

    def verify(self) -> dict[str, Any]:
        path = Path(self.path)
        if not path.is_file():
            raise FileNotFoundError(f"required data report is missing: {path}")
        with path.open(encoding="utf-8") as handle:
            report = json.load(handle)
        if not isinstance(report, dict) or report.get("schema") != self.expected_schema:
            raise ValueError("required data report has the wrong schema")
        if report.get("pass") is not True:
            raise ValueError("required data report has not passed")
        success = report.get("success_count")
        if success != self.expected_success_count:
            raise ValueError(
                f"required data report needs {self.expected_success_count} successful "
                f"scenarios, got {success}"
            )
        required_exact = {
            "design_count": self.expected_success_count,
            "index_count": self.expected_success_count,
            "verified_file_count": self.expected_success_count,
            "failure_count": 0,
            "problem_count": 0,
        }
        for field, expected in required_exact.items():
            if report.get(field) != expected:
                raise ValueError(
                    f"required data report is incomplete or has invalid {field}"
                )
        if report.get("problems") != []:
            raise ValueError("required data report contains failures or problems")
        for field in ("scenario_csv_sha256", "expected_model_sha256"):
            digest = str(report.get(field, "")).strip().lower()
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(f"required data report has invalid {field}")
        if self.expected_success_count == 950:
            from .schema import FROZEN_STAGE1_MODEL_SHA256
            if str(report["scenario_csv_sha256"]).lower() != \
                    DEVELOPMENT_DESIGN_SHA256:
                raise ValueError("required data report has the wrong development design")
            if str(report["expected_model_sha256"]).lower() != \
                    FROZEN_STAGE1_MODEL_SHA256:
                raise ValueError("required data report has the wrong frozen model")
        return report


def linear_warmup_factor(step: int, *, total_steps: int,
                         fraction: float) -> float:
    """Pre-registered linear factor for physics curriculum."""
    if total_steps <= 0 or step <= 0 or not 0.30 <= fraction <= 1.0:
        raise ValueError("warmup requires positive steps and fraction >= 0.30")
    warmup_steps = max(1, math.ceil(total_steps * fraction))
    return min(1.0, step / warmup_steps)


def _set_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _to_tensor(array: np.ndarray, device: torch.device,
               dtype: torch.dtype | None = None) -> torch.Tensor:
    return torch.as_tensor(array, device=device, dtype=dtype)


def _denormalise_output(y_norm: torch.Tensor,
                        normalizer: Normalizer) -> torch.Tensor:
    location = torch.as_tensor(normalizer.output_location,
                               device=y_norm.device, dtype=y_norm.dtype)
    scale = torch.as_tensor(normalizer.output_scale,
                            device=y_norm.device, dtype=y_norm.dtype)
    return y_norm * scale + location


def _physics_loss(
    model: Stage2Surrogate, batch: Mapping[str, np.ndarray],
    normalizer: Normalizer, device: torch.device,
    weights: Mapping[str, float], *, energy_factor: float,
) -> torch.Tensor:
    batch_size, n_grid = batch["t"].shape
    t_grid = _to_tensor(batch["t"], device, torch.float32)
    event_norm = _to_tensor(batch["event_norm"], device, torch.float32)
    context_norm = _to_tensor(batch["context_norm"], device, torch.float32)
    event = _to_tensor(batch["event_physical"], device, torch.float32)
    context = _to_tensor(batch["context_physical"], device, torch.float32)
    recorded_y0 = _to_tensor(batch["recorded_y0"], device, torch.float32)
    flat_t = t_grid.reshape(-1)
    flat_event_norm = event_norm.repeat_interleave(n_grid, dim=0)
    flat_context_norm = context_norm.repeat_interleave(n_grid, dim=0)
    # Physical outputs carry MW/J-scale values that exceed float16's finite
    # range.  The forward pass itself must therefore run outside AMP; casting
    # an already-overflowed closure output to float32 would preserve ``inf``.
    with torch.amp.autocast(device_type=device.type, enabled=False):
        if model.has_closure:
            y_norm, p_xch = model.forward_closure(
                flat_t, flat_event_norm, flat_context_norm
            )
        else:
            y_norm = model(flat_t, flat_event_norm, flat_context_norm)
            p_xch = torch.zeros(
                batch_size * n_grid, 1, device=device, dtype=y_norm.dtype
            )
        y = _denormalise_output(y_norm, normalizer).reshape(
            batch_size, n_grid, 3
        )
        p_xch = p_xch.reshape(batch_size, n_grid, 1)
        output_scale = torch.as_tensor(
            normalizer.output_scale, device=device, dtype=y.dtype
        ).clamp_min(1.0e-6)
        initial = physics.initial_condition_residual(
            y[:, 0, :], recorded_y0, output_scale
        )
        total = float(weights.get("initial", 0.0)) * initial.square().mean()
        if model.has_closure:
            residual_energy = physics.integral_energy_residual(
                y, p_xch, t_grid, event, context, recorded_y0
            )
            event_flat = event.repeat_interleave(n_grid, dim=0)
            inequalities = physics.physics_residuals(
                y.reshape(-1, 3), flat_t, event_flat
            )
            total = (
                total
                + energy_factor * float(weights.get("energy", 0.0))
                * robust_energy_loss(residual_energy, beta=1.0)
                + float(weights.get("closure", 0.0))
                * (p_xch / physics.P_XCH_SCALE_W).square().mean()
                + float(weights.get("band", 0.0))
                * inequalities["band"].square().mean()
                + float(weights.get("source", 0.0))
                * inequalities["src"].square().mean()
            )
    return total


@torch.no_grad()
def _validation_loss(model: Stage2Surrogate, scenarios: Sequence[Scenario],
                     normalizer: Normalizer, device: torch.device) -> float:
    model.eval()
    scenario_losses = []
    for scenario in scenarios:
        t = _to_tensor(scenario.t.astype(np.float32), device)
        event = np.repeat(scenario.theta_event[None, :], len(t), axis=0)
        context = np.repeat(scenario.plant_context[None, :], len(t), axis=0)
        event_norm = _to_tensor(
            normalizer.transform_event(event).astype(np.float32), device
        )
        context_norm = _to_tensor(
            normalizer.transform_context(context).astype(np.float32), device
        )
        target = _to_tensor(
            normalizer.transform_output(scenario.y).astype(np.float32), device
        )
        prediction = model(t, event_norm, context_norm)
        scenario_losses.append(float((prediction - target).square().mean().cpu()))
    model.train()
    return float(np.mean(scenario_losses))


def _resume_contract(config: Mapping[str, Any], *, data_sha256: str,
                     code_sha256: str, normalizer: Normalizer) -> dict[str, Any]:
    contract = copy.deepcopy(dict(config))
    train = dict(contract.get("train", {}))
    train.pop("steps", None)  # A verified checkpoint may extend its target step.
    train.pop("patience", None)
    contract["train"] = train
    return {
        "config": contract, "selection_data_sha256": data_sha256,
        "code_sha256": code_sha256, "normalizer": normalizer.to_dict(),
    }


def _environment_record(device: torch.device) -> tuple[dict[str, Any], dict[str, Any]]:
    environment = {
        "python": sys.version, "platform": platform.platform(),
        "torch": torch.__version__, "numpy": np.__version__,
        "pid_threads": torch.get_num_threads(),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        gpu = {
            "name": properties.name,
            "total_memory_bytes": int(properties.total_memory),
            "capability": list(torch.cuda.get_device_capability(device)),
            "cuda_runtime": torch.version.cuda,
        }
    else:
        gpu = {"device": "cpu", "cuda_available": torch.cuda.is_available()}
    return environment, gpu


def _save_training_checkpoint(
    path: Path, *, model: Stage2Surrogate, optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler, step: int, best_value: float,
    best_step: int, resume_fingerprint: str,
    data_sampler: ScenarioBalancedSampler,
    physics_sampler: ScenarioBalancedSampler,
    robustifier: GroupDROCVaR | None,
) -> None:
    state_dict = model.state_dict()
    payload = {
        "schema": TRAIN_CHECKPOINT_SCHEMA,
        "architecture": model.architecture,
        "state_dict": state_dict,
        "state_dict_sha256": _tensor_sha256(state_dict),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(), "step": int(step),
        "best_value": float(best_value), "best_step": int(best_step),
        "resume_fingerprint": resume_fingerprint,
        "data_sampler": data_sampler.state_dict(),
        "physics_sampler": physics_sampler.state_dict(),
        "robustifier": robustifier.state_dict() if robustifier else None,
        "rng": {
            "python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        },
    }
    torch.save(payload, path)


def _load_training_checkpoint(
    path: Path, *, model: Stage2Surrogate, optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler, expected_fingerprint: str,
    data_sampler: ScenarioBalancedSampler,
    physics_sampler: ScenarioBalancedSampler,
    robustifier: GroupDROCVaR | None,
) -> tuple[int, float, int]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("schema") != TRAIN_CHECKPOINT_SCHEMA:
        raise ValueError("invalid training checkpoint schema")
    if payload.get("architecture") != model.architecture:
        raise ValueError("resume architecture mismatch")
    if payload.get("resume_fingerprint") != expected_fingerprint:
        raise ValueError("resume fingerprint mismatch")
    model.load_state_dict(payload["state_dict"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    scaler.load_state_dict(payload["scaler"])
    data_sampler.load_state_dict(payload["data_sampler"])
    physics_sampler.load_state_dict(payload["physics_sampler"])
    if robustifier is None:
        if payload.get("robustifier") is not None:
            raise ValueError("resume robustifier mismatch")
    else:
        if payload.get("robustifier") is None:
            raise ValueError("resume robustifier mismatch")
        robustifier.load_state_dict(payload["robustifier"])
    rng = payload["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if torch.cuda.is_available() and rng["cuda"]:
        torch.cuda.set_rng_state_all(rng["cuda"])
    return int(payload["step"]), float(payload["best_value"]), int(payload["best_step"])


@dataclass(frozen=True)
class TrainResult:
    output_dir: Path
    best_checkpoint: Path
    last_checkpoint: Path
    best_step: int
    best_validation_loss: float
    model_state_sha256: str
    manifest: dict[str, Any]


def train_model(
    scenarios: Sequence[Scenario], config: Mapping[str, Any],
    output_dir: str | Path, *, policy_root: str | Path,
    resume_from: str | Path | None = None,
) -> TrainResult:
    """Train one arm; intended for both synthetic smoke tests and formal runs."""
    cfg = copy.deepcopy(dict(config))
    phase = str(cfg.get("phase", "")).strip().lower()
    if phase not in {"smoke", "screen", "formal", "ablation"}:
        raise ValueError("phase must be smoke, screen, formal or ablation")
    model_arm = str(cfg.get("model_arm", "")).upper()
    if model_arm not in ARM_ARCHITECTURES:
        raise ValueError(f"model_arm must be one of {sorted(ARM_ARCHITECTURES)}")
    objective = str(cfg.get("objective", "")).lower()
    if objective not in {"erm", "group_dro"}:
        raise ValueError("objective must be 'erm' or 'group_dro'")
    train_cfg = dict(cfg.get("train", {}))
    if phase == "formal" and int(train_cfg.get("patience", 0)) > 0:
        raise ValueError(
            "formal training forbids early stopping; patience must be 0"
        )
    roles = select_training_roles(scenarios)
    output = validate_output_path(output_dir, policy_root)
    output.mkdir(parents=True, exist_ok=True)
    seeds = dict(cfg.get("seeds", {}))
    init_seed = int(seeds["init"])
    sample_seed = int(seeds["sample"])
    physics_seed = int(seeds.get("physics", sample_seed + 1000))
    if len({init_seed, sample_seed, physics_seed}) != 3:
        raise ValueError("init, sample and physics seeds must be distinct")
    _set_determinism(init_seed)

    device_name = str(train_cfg.get("device", "auto"))
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    amp_enabled = bool(train_cfg.get("amp", True)) and device.type == "cuda"

    normalizer = Normalizer.fit(roles.train)
    grouper = fit_regime_grouper(roles.train)
    data_sampler = ScenarioBalancedSampler(
        roles.train, normalizer, seed=sample_seed, grouper=grouper
    )
    physics_sampler = ScenarioBalancedSampler(
        roles.train, normalizer, seed=physics_seed
    )
    model = build_model(model_arm).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(train_cfg.get("lr", 1.0e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1.0e-5)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    robustifier = None
    if objective == "group_dro":
        robustifier = GroupDROCVaR(
            grouper.n_groups,
            eta=float(train_cfg.get("group_eta", 0.05)),
            max_weight_ratio=float(train_cfg.get("group_weight_cap", 5.0)),
            cvar_fraction=float(train_cfg.get("cvar_fraction", 0.5)),
        )

    code_sha = _code_sha256()
    selection_data_sha = _data_sha256([*roles.train, *roles.validation])
    all_data_sha = _data_sha256(list(scenarios))
    resume_contract = _resume_contract(
        cfg, data_sha256=selection_data_sha, code_sha256=code_sha,
        normalizer=normalizer,
    )
    resume_fingerprint = _json_sha256(resume_contract)
    environment, gpu = _environment_record(device)
    config_sha = _json_sha256(cfg)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "phase": phase,
        "study": "unified-fixed-condition-engineering-closure-and-multicontext-ood-uq",
        "model_arm": model_arm, "architecture": model.architecture,
        "risk_objective": objective,
        "parameters": count_parameters(model),
        "seeds": {"init": init_seed, "sample": sample_seed,
                  "physics": physics_seed},
        "checkpoint_selection_roles": ["id_val"],
        "excluded_from_fit_and_selection_roles": ["calib", "dev"],
        "scenario_ids": {
            "train": [row.sid for row in roles.train],
            "validation": [row.sid for row in roles.validation],
            "held_out": [row.sid for row in roles.held_out],
        },
        "scenario_identities": {
            "train": [_scenario_identity(row) for row in roles.train],
            "validation": [_scenario_identity(row) for row in roles.validation],
            "held_out": [_scenario_identity(row) for row in roles.held_out],
        },
        "config_ids": {
            "train": sorted({row.config_id for row in roles.train}),
            "validation": sorted({row.config_id for row in roles.validation}),
            "held_out": sorted({row.config_id for row in roles.held_out}),
        },
        "event_ids": {
            "train": sorted({row.event_id for row in roles.train}),
            "validation": sorted({row.event_id for row in roles.validation}),
            "held_out": sorted({row.event_id for row in roles.held_out}),
        },
        "normalizer": {**normalizer.to_dict(), "fit_roles": ["id_train"]},
        "regime_grouper": grouper.to_dict(),
        "config": cfg, "environment": environment, "gpu": gpu,
        "hashes": {
            "data_sha256": all_data_sha, "selection_data_sha256": selection_data_sha,
            "code_sha256": code_sha, "config_sha256": config_sha,
            "environment_sha256": _json_sha256(environment),
            "gpu_sha256": _json_sha256(gpu),
            "normalizer_sha256": _json_sha256(normalizer.to_dict()),
            "resume_fingerprint": resume_fingerprint,
        },
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    start_step, best_value, best_step = 0, float("inf"), 0
    if resume_from is not None:
        start_step, best_value, best_step = _load_training_checkpoint(
            Path(resume_from), model=model, optimizer=optimizer, scaler=scaler,
            expected_fingerprint=resume_fingerprint, data_sampler=data_sampler,
            physics_sampler=physics_sampler, robustifier=robustifier,
        )
    total_steps = int(train_cfg["steps"])
    if start_step > total_steps:
        raise ValueError("resume checkpoint is beyond target steps")
    accumulation = int(train_cfg.get("grad_accum_steps", 1))
    if accumulation <= 0:
        raise ValueError("grad_accum_steps must be positive")
    batch_size = int(train_cfg.get("batch_size", 1024))
    event_fraction = float(train_cfg.get("event_fraction", 0.6))
    validation_every = int(train_cfg.get("val_every", 100))
    patience = int(train_cfg.get("patience", total_steps + 1))
    loss_weights = dict(cfg.get("loss", {}))
    no_improvement = 0
    best_path, last_path = output / "best.pt", output / "last.pt"

    if start_step == total_steps:
        if not best_path.is_file() or not last_path.is_file():
            raise ValueError("completed resume requires both best.pt and last.pt")
        return TrainResult(
            output_dir=output, best_checkpoint=best_path,
            last_checkpoint=last_path, best_step=best_step,
            best_validation_loss=best_value,
            model_state_sha256=_tensor_sha256(model.state_dict()),
            manifest=manifest,
        )

    model.train()
    for step in range(start_step + 1, total_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_losses: list[torch.Tensor] = []
        step_groups: list[torch.Tensor] = []
        step_physics: list[torch.Tensor] = []
        for _ in range(accumulation):
            batch = data_sampler.sample_data(
                batch_size, event_fraction=event_fraction,
                group_balanced=(objective == "group_dro"),
            )
            t = _to_tensor(batch["t"], device, torch.float32)
            event_norm = _to_tensor(batch["event_norm"], device, torch.float32)
            context_norm = _to_tensor(batch["context_norm"], device, torch.float32)
            target = _to_tensor(batch["y_norm"], device, torch.float32)
            group_ids = grouper.assign(batch["context_physical"])
            groups = _to_tensor(group_ids, device, torch.long)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                prediction = model(t, event_norm, context_norm)
                per_sample = (prediction - target).square().mean(dim=1)
                step_losses.append(per_sample)
                step_groups.append(groups)
                physics_batch = physics_sampler.sample_grid(
                    int(train_cfg.get("physics_scenarios", 8)),
                    int(train_cfg.get("physics_grid", 33)),
                )
                warmup = linear_warmup_factor(
                    step, total_steps=total_steps,
                    fraction=float(train_cfg.get("energy_warmup_fraction", 0.30)),
                )
                step_physics.append(_physics_loss(
                    model, physics_batch, normalizer, device, loss_weights,
                    energy_factor=warmup,
                ))
        data_objective, detached_group_losses = aggregate_accumulated_objective(
            objective, step_losses, step_groups, robustifier
        )
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            loss = float(loss_weights.get("data", 1.0)) * data_objective
            if step_physics:
                physics_objective = torch.stack(step_physics).mean()
                loss = loss + physics_objective
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(train_cfg.get("grad_clip", 1.0))
        )
        scaler.step(optimizer)
        scaler.update()
        if robustifier is not None:
            assert detached_group_losses is not None
            robustifier.update_weights(detached_group_losses)

        should_validate = step % validation_every == 0 or step == total_steps
        if should_validate:
            value = _validation_loss(model, roles.validation, normalizer, device)
            if value < best_value:
                best_value, best_step, no_improvement = value, step, 0
                _save_training_checkpoint(
                    best_path, model=model, optimizer=optimizer, scaler=scaler,
                    step=step, best_value=best_value, best_step=best_step,
                    resume_fingerprint=resume_fingerprint,
                    data_sampler=data_sampler, physics_sampler=physics_sampler,
                    robustifier=robustifier,
                )
            else:
                no_improvement += 1
        # Persist resumable state at the already pre-registered validation
        # boundary (and the final step).  Rewriting the full optimiser/RNG
        # payload on every formal step adds substantial I/O without changing
        # optimisation or checkpoint selection semantics.
        if should_validate:
            _save_training_checkpoint(
                last_path, model=model, optimizer=optimizer, scaler=scaler,
                step=step, best_value=best_value, best_step=best_step,
                resume_fingerprint=resume_fingerprint,
                data_sampler=data_sampler, physics_sampler=physics_sampler,
                robustifier=robustifier,
            )
        if should_validate and patience > 0 and no_improvement >= patience:
            break

    summary = {
        "best_step": best_step, "best_validation_loss": best_value,
        "completed_step": step, "checkpoint_metric": "id_val_normalised_mse",
    }
    (output / "train_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return TrainResult(
        output_dir=output, best_checkpoint=best_path,
        last_checkpoint=last_path, best_step=best_step,
        best_validation_loss=best_value,
        model_state_sha256=_tensor_sha256(model.state_dict()),
        manifest=manifest,
    )

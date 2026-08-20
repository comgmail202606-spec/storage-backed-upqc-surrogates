"""Strict checkpoint ensembles and scenario-trajectory aggregation."""

from __future__ import annotations

from dataclasses import dataclass
import copy
import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .models import Stage2Surrogate, load_model_checkpoint
from .models import build_model
from .data import Normalizer
from .schema import CONTEXT_DIM, EVENT_DIM


TRAIN_CHECKPOINT_SCHEMA = "stage2-training-checkpoint-v1"


@dataclass(frozen=True)
class EnsemblePrediction:
    """Deep-ensemble moments with members as the only uncertainty axis."""

    mean: np.ndarray
    epistemic_std: np.ndarray
    n_members: int


@dataclass(frozen=True)
class CheckpointEnsemble:
    """Models proven to share one registered architecture and unique seeds."""

    models: tuple[Stage2Surrogate, ...]
    architecture: str
    seeds: tuple[int, ...]
    checkpoint_paths: tuple[Path, ...]
    training_contract_sha256: str = ""


@dataclass(frozen=True)
class EnsembleInference:
    """Member trajectories plus their scenario-preserving moments."""

    member_predictions: np.ndarray
    moments: EnsemblePrediction


def aggregate_ensemble(member_predictions: object) -> EnsemblePrediction:
    """Aggregate ``(members, scenarios, time, outputs)`` predictions.

    Epistemic spread is the unbiased sample standard deviation (``ddof=1``).
    The function intentionally preserves scenario and trajectory axes; it does
    not expose time points as independent statistical observations.
    """
    predictions = np.asarray(member_predictions, dtype=np.float64)
    if predictions.ndim != 4:
        raise ValueError(
            "member_predictions must have axes "
            "(members, scenarios, time, outputs)"
        )
    if predictions.shape[0] < 2:
        raise ValueError("an epistemic ensemble requires at least two members")
    if any(size <= 0 for size in predictions.shape[1:]):
        raise ValueError("scenario, time and output dimensions must be non-empty")
    if not np.isfinite(predictions).all():
        raise ValueError("member predictions must all be finite")
    return EnsemblePrediction(
        mean=np.mean(predictions, axis=0, dtype=np.float64),
        epistemic_std=np.std(predictions, axis=0, ddof=1, dtype=np.float64),
        n_members=int(predictions.shape[0]),
    )


def _checkpoint_seed(extra: dict, path: Path) -> int:
    seed = extra.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"checkpoint {path} must record an integer seed")
    if int(seed) < 0:
        raise ValueError(f"checkpoint {path} seed must be non-negative")
    return int(seed)


@dataclass(frozen=True)
class _LoadedMember:
    model: Stage2Surrogate
    seed: int
    training_contract_sha256: str | None


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _required_digest(value: object, field: str) -> str:
    digest = str(value).strip().lower()
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError(f"{field} must be a SHA-256 digest")
    return digest


def _tensor_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name]
        if not isinstance(tensor, torch.Tensor):
            raise ValueError("checkpoint state_dict values must be tensors")
        canonical = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(canonical.dtype).encode("ascii"))
        digest.update(json.dumps(
            list(canonical.shape), separators=(",", ":"), allow_nan=False,
        ).encode("utf-8"))
        digest.update(canonical.numpy().tobytes())
    return digest.hexdigest()


def _manifest_normalizer(manifest: dict, path: Path) -> dict:
    raw = manifest.get("normalizer")
    if not isinstance(raw, dict) or raw.get("fit_roles") != ["id_train"]:
        raise ValueError(
            f"training manifest {path} requires an id_train-fitted normalizer"
        )
    payload = {key: value for key, value in raw.items() if key != "fit_roles"}
    try:
        canonical = Normalizer.from_dict(payload).to_dict()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid normalizer in training manifest {path}") from exc
    hashes = manifest.get("hashes")
    if not isinstance(hashes, dict):
        raise ValueError(f"training manifest {path} must record hashes")
    recorded = _required_digest(
        hashes.get("normalizer_sha256"), "normalizer_sha256"
    )
    if _canonical_sha256(canonical) != recorded:
        raise ValueError(f"manifest normalizer_sha256 mismatch for {path}")
    return canonical


def _recomputed_resume_fingerprint(
    manifest: dict, path: Path, *, normalizer: dict
) -> str:
    config = copy.deepcopy(manifest["config"])
    train = dict(config.get("train", {}))
    train.pop("steps", None)
    train.pop("patience", None)
    config["train"] = train
    hashes = manifest["hashes"]
    return _canonical_sha256({
        "config": config,
        "selection_data_sha256": _required_digest(
            hashes.get("selection_data_sha256"), "selection_data_sha256"
        ),
        "code_sha256": _required_digest(
            hashes.get("code_sha256"), "code_sha256"
        ),
        "normalizer": normalizer,
    })


def _training_contract(
    manifest: dict, path: Path, *, normalizer: dict
) -> str:
    hashes = manifest.get("hashes")
    if not isinstance(hashes, dict):
        raise ValueError(f"training manifest {path} must record hashes")
    config = manifest.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"training manifest {path} must record config")
    recorded_config_hash = _required_digest(
        hashes.get("config_sha256"), "manifest config_sha256"
    )
    if _canonical_sha256(config) != recorded_config_hash:
        raise ValueError(f"manifest config_sha256 mismatch for {path}")
    seed_free_config = copy.deepcopy(config)
    seed_free_config.pop("seeds", None)
    return _canonical_sha256({
        "arm": manifest.get("arm"),
        "architecture": manifest.get("architecture"),
        "objective_and_hyperparameters": seed_free_config,
        "selection_data_sha256": _required_digest(
            hashes.get("selection_data_sha256"), "selection_data_sha256"
        ),
        "code_sha256": _required_digest(
            hashes.get("code_sha256"), "code_sha256"
        ),
        "normalizer_sha256": _required_digest(
            hashes.get("normalizer_sha256"), "normalizer_sha256"
        ),
    })


def _load_member(
    path: Path,
    *,
    expected_architecture: str | None,
    map_location: str | torch.device,
) -> _LoadedMember:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"checkpoint {path} must contain a mapping")
    if payload.get("schema") != TRAIN_CHECKPOINT_SCHEMA:
        model, extra = load_model_checkpoint(
            payload,
            expected_architecture=expected_architecture,
            map_location=map_location,
        )
        return _LoadedMember(model, _checkpoint_seed(extra, path), None)

    architecture = str(payload.get("architecture", ""))
    model = build_model(architecture)
    if expected_architecture is not None:
        expected = build_model(expected_architecture).architecture
        if model.architecture != expected:
            raise ValueError(
                f"checkpoint architecture {model.architecture!r} != expected "
                f"architecture {expected!r}"
            )
    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError(f"training checkpoint {path} state_dict must be a mapping")
    recorded_state_hash = _required_digest(
        payload.get("state_dict_sha256"), "checkpoint state_dict_sha256"
    )
    if _tensor_sha256(state_dict) != recorded_state_hash:
        raise ValueError(f"checkpoint state_dict_sha256 mismatch for {path}")
    model.load_state_dict(state_dict, strict=True)

    manifest_path = path.parent / "run_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(
            f"training checkpoint {path} requires sibling run_manifest.json"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid training manifest {manifest_path}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"training manifest {manifest_path} must be a mapping")
    if manifest.get("architecture") != model.architecture:
        raise ValueError(
            f"manifest architecture does not match checkpoint {path}"
        )
    seeds = manifest.get("seeds")
    if not isinstance(seeds, dict):
        raise ValueError(f"training manifest {manifest_path} must record seeds")
    hashes = manifest.get("hashes")
    if not isinstance(hashes, dict):
        raise ValueError(f"training manifest {manifest_path} must record hashes")
    normalizer = _manifest_normalizer(manifest, manifest_path)
    checkpoint_resume = _required_digest(
        payload.get("resume_fingerprint"), "checkpoint resume_fingerprint"
    )
    manifest_resume = _required_digest(
        hashes.get("resume_fingerprint"), "manifest resume_fingerprint"
    )
    if checkpoint_resume != manifest_resume:
        raise ValueError(
            f"checkpoint resume fingerprint does not match manifest for {path}"
        )
    recomputed_resume = _recomputed_resume_fingerprint(
        manifest, manifest_path, normalizer=normalizer
    )
    if manifest_resume != recomputed_resume:
        raise ValueError(
            f"manifest resume fingerprint does not match recomputed contract "
            f"for {path}"
        )
    return _LoadedMember(
        model,
        _checkpoint_seed({"seed": seeds.get("init")}, path),
        _training_contract(manifest, manifest_path, normalizer=normalizer),
    )


def load_checkpoint_ensemble(
    checkpoint_paths: Sequence[str | Path],
    *,
    expected_architecture: str | None = None,
    map_location: str | torch.device = "cpu",
) -> CheckpointEnsemble:
    """Strictly load same-architecture checkpoints with unique seed identity."""
    paths = tuple(Path(path).resolve() for path in checkpoint_paths)
    if len(paths) < 2:
        raise ValueError("a checkpoint ensemble requires at least two members")
    if len(paths) != len(set(paths)):
        raise ValueError("duplicate checkpoint path in ensemble")

    models: list[Stage2Surrogate] = []
    seeds: list[int] = []
    architecture: str | None = None
    contract: str | None = None
    checkpoint_kinds: set[str] = set()
    for path in paths:
        loaded = _load_member(
            path,
            expected_architecture=expected_architecture,
            map_location=map_location,
        )
        model, seed = loaded.model, loaded.seed
        kind = "training" if loaded.training_contract_sha256 else "model"
        checkpoint_kinds.add(kind)
        if loaded.training_contract_sha256 is not None:
            if contract is None:
                contract = loaded.training_contract_sha256
            elif loaded.training_contract_sha256 != contract:
                raise ValueError(
                    "ensemble members do not share one training contract"
                )
        if architecture is None:
            architecture = model.architecture
        elif model.architecture != architecture:
            raise ValueError(
                "all ensemble checkpoints must have the same architecture; "
                f"got {architecture!r} and {model.architecture!r}"
            )
        if seed in seeds:
            raise ValueError(f"duplicate ensemble seed {seed}")
        model.eval()
        models.append(model)
        seeds.append(seed)

    if len(checkpoint_kinds) != 1:
        raise ValueError("cannot mix training and standalone model checkpoints")

    assert architecture is not None
    return CheckpointEnsemble(
        models=tuple(models),
        architecture=architecture,
        seeds=tuple(seeds),
        checkpoint_paths=paths,
        training_contract_sha256=contract or "",
    )


def predict_ensemble(
    ensemble: CheckpointEnsemble,
    *,
    time_s: object,
    event_norm: object,
    context_norm: object,
    device: str | torch.device = "cpu",
    max_points_per_batch: int = 65536,
) -> EnsembleInference:
    """Infer complete trajectories without flattening statistical scenarios."""
    time = np.asarray(time_s, dtype=np.float32)
    event = np.asarray(event_norm, dtype=np.float32)
    context = np.asarray(context_norm, dtype=np.float32)
    if event.ndim != 2 or event.shape[1] != EVENT_DIM:
        raise ValueError(f"event_norm must have shape (scenarios, {EVENT_DIM})")
    if context.ndim != 2 or context.shape != (event.shape[0], CONTEXT_DIM):
        raise ValueError(
            f"context_norm must have shape (scenarios, {CONTEXT_DIM})"
        )
    if time.ndim == 1:
        if time.size == 0:
            raise ValueError("time_s must be non-empty")
        time = np.broadcast_to(time, (event.shape[0], time.size))
    elif time.ndim != 2 or time.shape[0] != event.shape[0]:
        raise ValueError("time_s must have shape (time,) or (scenarios,time)")
    if time.shape[1] == 0:
        raise ValueError("time_s must be non-empty")
    if not all(np.isfinite(value).all() for value in (time, event, context)):
        raise ValueError("inference inputs must all be finite")
    if np.any(np.diff(time, axis=1) <= 0):
        raise ValueError("every inference time grid must be strictly increasing")
    if len(ensemble.models) < 2 or len(ensemble.models) != len(ensemble.seeds):
        raise ValueError("ensemble must contain at least two identified members")
    if len(set(ensemble.seeds)) != len(ensemble.seeds):
        raise ValueError("ensemble seed identities must be unique")
    if any(model.architecture != ensemble.architecture
           for model in ensemble.models):
        raise ValueError("ensemble models must match the declared architecture")
    if isinstance(max_points_per_batch, bool) or not isinstance(
        max_points_per_batch, (int, np.integer)
    ) or int(max_points_per_batch) <= 0:
        raise ValueError("max_points_per_batch must be a positive integer")

    target_device = torch.device(device)
    n_scenarios, n_time = time.shape
    # ``broadcast_to`` creates a read-only view for a shared 1-D time grid.
    # Own the flat buffer before handing it to torch.
    flat_time_np = np.array(
        time.reshape(-1), dtype=np.float32, order="C", copy=True
    )
    flat_event_np = np.repeat(event, n_time, axis=0)
    flat_context_np = np.repeat(context, n_time, axis=0)
    total_points = flat_time_np.shape[0]
    predictions: list[np.ndarray] = []
    with torch.inference_mode():
        for model in ensemble.models:
            model.to(target_device).eval()
            chunks: list[np.ndarray] = []
            for start in range(0, total_points, int(max_points_per_batch)):
                stop = min(start + int(max_points_per_batch), total_points)
                value = model(
                    torch.as_tensor(flat_time_np[start:stop], device=target_device),
                    torch.as_tensor(flat_event_np[start:stop], device=target_device),
                    torch.as_tensor(flat_context_np[start:stop], device=target_device),
                )
                chunks.append(value.detach().cpu().numpy())
            flat_prediction = np.concatenate(chunks, axis=0)
            predictions.append(
                flat_prediction.reshape(n_scenarios, n_time, -1)
            )
    stacked = np.stack(predictions).astype(np.float64, copy=False)
    return EnsembleInference(
        member_predictions=stacked,
        moments=aggregate_ensemble(stacked),
    )

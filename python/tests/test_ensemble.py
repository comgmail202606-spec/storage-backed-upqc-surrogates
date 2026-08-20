from __future__ import annotations

import hashlib
import json
import copy

import numpy as np
import pytest
import torch

from pinn_upqc_stage2.ensemble import (
    CheckpointEnsemble,
    aggregate_ensemble,
    load_checkpoint_ensemble,
    predict_ensemble,
)
from pinn_upqc_stage2.models import build_model, save_model_checkpoint


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _tensor_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(
            list(tensor.shape), separators=(",", ":")
        ).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _normalizer_payload() -> dict[str, object]:
    return {
        "schema": "stage2-normalizer-v1",
        "event_location": [0.0] * 6,
        "event_scale": [1.0] * 6,
        "context_location": [0.0] * 5,
        "context_scale": [1.0] * 5,
        "output_location": [0.0] * 3,
        "output_scale": [1.0] * 3,
    }


def _resume_fingerprint(manifest: dict) -> str:
    config = copy.deepcopy(manifest["config"])
    train = dict(config.get("train", {}))
    train.pop("steps", None)
    train.pop("patience", None)
    config["train"] = train
    normalizer = {
        key: value for key, value in manifest["normalizer"].items()
        if key != "fit_roles"
    }
    return _canonical_sha256({
        "config": config,
        "selection_data_sha256": manifest["hashes"]["selection_data_sha256"],
        "code_sha256": manifest["hashes"]["code_sha256"],
        "normalizer": normalizer,
    })


def _refresh_manifest_contract(manifest: dict, checkpoint: dict) -> None:
    manifest["hashes"]["config_sha256"] = _canonical_sha256(
        manifest["config"]
    )
    normalizer = {
        key: value for key, value in manifest["normalizer"].items()
        if key != "fit_roles"
    }
    manifest["hashes"]["normalizer_sha256"] = _canonical_sha256(normalizer)
    resume = _resume_fingerprint(manifest)
    manifest["hashes"]["resume_fingerprint"] = resume
    checkpoint["resume_fingerprint"] = resume


def _write_training_member(tmp_path, seed: int, *, mutate=None):
    run = tmp_path / f"seed_{seed}"
    run.mkdir()
    model = build_model("M")
    config = {
        "arm": "M",
        "seeds": {"init": seed, "sample": 1000 + seed,
                  "physics": 2000 + seed},
        "train": {"steps": 1500, "lr": 1.0e-3, "group_eta": 0.05},
        "loss": {"data": 1.0, "energy": 1.0e-3},
    }
    normalizer = _normalizer_payload()
    manifest = {
        "arm": "M",
        "architecture": model.architecture,
        "seeds": {"init": seed, "sample": 1000 + seed,
                  "physics": 2000 + seed},
        "config": config,
        "normalizer": {**normalizer, "fit_roles": ["id_train"]},
        "hashes": {
            "selection_data_sha256": "1" * 64,
            "code_sha256": "2" * 64,
        },
    }
    checkpoint = {
        "schema": "stage2-training-checkpoint-v1",
        "architecture": model.architecture,
        "state_dict": model.state_dict(),
        "state_dict_sha256": _tensor_sha256(model.state_dict()),
    }
    _refresh_manifest_contract(manifest, checkpoint)
    if mutate is not None:
        mutate(manifest, checkpoint)
    path = run / "best.pt"
    torch.save(checkpoint, path)
    (run / "run_manifest.json").write_text(
        json.dumps(manifest, sort_keys=True), encoding="utf-8"
    )
    return path


def test_ensemble_mean_and_unbiased_epistemic_std_are_hand_calculated() -> None:
    member_a = np.zeros((2, 2, 3), dtype=np.float64)
    member_b = np.full((2, 2, 3), 2.0, dtype=np.float64)

    result = aggregate_ensemble(np.stack((member_a, member_b)))

    np.testing.assert_allclose(result.mean, 1.0)
    np.testing.assert_allclose(result.epistemic_std, np.sqrt(2.0))
    assert result.n_members == 2
    assert result.mean.shape == (2, 2, 3)


def test_ensemble_requires_two_finite_members_and_scenario_trajectory_shape() -> None:
    with pytest.raises(ValueError, match="at least two"):
        aggregate_ensemble(np.zeros((1, 2, 2, 3)))
    with pytest.raises(ValueError, match="members, scenarios, time, outputs"):
        aggregate_ensemble(np.zeros((2, 4, 3)))
    bad = np.zeros((2, 1, 2, 3))
    bad[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        aggregate_ensemble(bad)


def test_ensemble_inference_preserves_scenario_and_time_axes() -> None:
    models = [build_model("B3"), build_model("B3")]
    for index, model in enumerate(models):
        for parameter in model.parameters():
            parameter.data.zero_()
        model.backbone.output_bias.data.copy_(
            torch.tensor([1.0 + 2.0 * index, 2.0 + 2.0 * index,
                          3.0 + 2.0 * index])
        )
        model.eval()
    ensemble = CheckpointEnsemble(
        models=tuple(models), architecture="deeponet_data", seeds=(1, 2),
        checkpoint_paths=(tmp_path := __import__("pathlib").Path("a.pt"),
                          tmp_path.with_name("b.pt")),
    )

    result = predict_ensemble(
        ensemble,
        time_s=np.array([0.0, 0.1, 0.2]),
        event_norm=np.zeros((2, 6)),
        context_norm=np.zeros((2, 5)),
    )

    assert result.member_predictions.shape == (2, 2, 3, 3)
    np.testing.assert_allclose(result.moments.mean[0, 0], [2.0, 3.0, 4.0])
    np.testing.assert_allclose(result.moments.epistemic_std, np.sqrt(2.0))


def test_ensemble_inference_chunks_formal_trajectory_points() -> None:
    models = [build_model("B3"), build_model("B3")]
    observed_batch_sizes: list[int] = []
    for model in models:
        original_forward = model.forward

        def tracked_forward(t, event, context, *, _forward=original_forward):
            observed_batch_sizes.append(int(t.shape[0]))
            return _forward(t, event, context)

        model.forward = tracked_forward
    ensemble = CheckpointEnsemble(
        models=tuple(models), architecture="deeponet_data", seeds=(1, 2),
        checkpoint_paths=(__import__("pathlib").Path("a.pt"),
                          __import__("pathlib").Path("b.pt")),
    )

    result = predict_ensemble(
        ensemble,
        time_s=np.linspace(0.0, 0.2, 11),
        event_norm=np.zeros((3, 6)),
        context_norm=np.zeros((3, 5)),
        max_points_per_batch=7,
    )

    assert result.member_predictions.shape == (2, 3, 11, 3)
    assert observed_batch_sizes
    assert max(observed_batch_sizes) <= 7


def test_chunked_inference_matches_single_batch_and_preserves_order() -> None:
    torch.manual_seed(123)
    rng = np.random.default_rng(456)
    models = (build_model("M"), build_model("M"))
    ensemble = CheckpointEnsemble(
        models=models, architecture="rc_ricno", seeds=(17, 41),
        checkpoint_paths=(__import__("pathlib").Path("a.pt"),
                          __import__("pathlib").Path("b.pt")),
    )
    time = np.stack((
        np.linspace(0.0, 0.2, 13),
        np.linspace(0.001, 0.199, 13),
        np.linspace(0.003, 0.197, 13),
    ))
    event = rng.normal(size=(3, 6))
    context = rng.normal(size=(3, 5))

    whole = predict_ensemble(
        ensemble, time_s=time, event_norm=event, context_norm=context,
        max_points_per_batch=1000,
    )
    chunked = predict_ensemble(
        ensemble, time_s=time, event_norm=event, context_norm=context,
        max_points_per_batch=7,
    )
    per_scenario = np.stack([
        predict_ensemble(
            ensemble, time_s=time[index], event_norm=event[index:index + 1],
            context_norm=context[index:index + 1], max_points_per_batch=5,
        ).member_predictions[:, 0]
        for index in range(3)
    ], axis=1)

    assert chunked.member_predictions.shape == (2, 3, 13, 3)
    np.testing.assert_allclose(
        chunked.member_predictions, whole.member_predictions,
        rtol=2.0e-6, atol=1.0e-7,
    )
    np.testing.assert_allclose(chunked.moments.mean, whole.moments.mean,
                               rtol=2.0e-6, atol=1.0e-7)
    np.testing.assert_allclose(
        chunked.moments.epistemic_std, whole.moments.epistemic_std,
        rtol=2.0e-6, atol=1.0e-7,
    )
    np.testing.assert_allclose(
        chunked.member_predictions, per_scenario,
        rtol=2.0e-6, atol=1.0e-7,
    )


def test_inference_rejects_empty_two_dimensional_time_axis() -> None:
    ensemble = CheckpointEnsemble(
        models=(build_model("B3"), build_model("B3")),
        architecture="deeponet_data", seeds=(1, 2),
        checkpoint_paths=(__import__("pathlib").Path("a.pt"),
                          __import__("pathlib").Path("b.pt")),
    )
    with pytest.raises(ValueError, match="time_s must be non-empty"):
        predict_ensemble(
            ensemble, time_s=np.empty((2, 0)),
            event_norm=np.zeros((2, 6)), context_norm=np.zeros((2, 5)),
        )


def test_checkpoint_ensemble_strictly_requires_one_architecture(tmp_path) -> None:
    b3_a = tmp_path / "b3_a.pt"
    b3_b = tmp_path / "b3_b.pt"
    b4 = tmp_path / "b4.pt"
    save_model_checkpoint(b3_a, build_model("B3"), extra={"seed": 11})
    save_model_checkpoint(b3_b, build_model("B3"), extra={"seed": 22})
    save_model_checkpoint(b4, build_model("B4"), extra={"seed": 33})

    loaded = load_checkpoint_ensemble([b3_a, b3_b], expected_architecture="B3")
    assert loaded.architecture == "deeponet_data"
    assert loaded.seeds == (11, 22)
    assert len(loaded.models) == 2
    assert all(not model.training for model in loaded.models)

    with pytest.raises(ValueError, match="architecture"):
        load_checkpoint_ensemble([b3_a, b4])


def test_checkpoint_ensemble_rejects_duplicate_seed_identity(tmp_path) -> None:
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    save_model_checkpoint(first, build_model("B3"), extra={"seed": 7})
    save_model_checkpoint(second, build_model("B3"), extra={"seed": 7})
    with pytest.raises(ValueError, match="duplicate ensemble seed"):
        load_checkpoint_ensemble([first, second])


def test_training_checkpoint_ensemble_uses_manifest_seed(tmp_path) -> None:
    paths = [_write_training_member(tmp_path, seed) for seed in (17, 41)]

    loaded = load_checkpoint_ensemble(paths, expected_architecture="M")
    assert loaded.seeds == (17, 41)
    assert len(loaded.training_contract_sha256) == 64


def test_training_checkpoint_requires_matching_manifest_architecture(tmp_path) -> None:
    first = _write_training_member(tmp_path, 1)
    second = _write_training_member(
        tmp_path, 2,
        mutate=lambda manifest, _: manifest.update(
            architecture="deeponet_data"
        ),
    )

    with pytest.raises(ValueError, match="manifest architecture"):
        load_checkpoint_ensemble([first, second])


def test_training_checkpoint_must_match_its_own_resume_fingerprint(tmp_path) -> None:
    first = _write_training_member(tmp_path, 1)
    second = _write_training_member(
        tmp_path, 2,
        mutate=lambda _, checkpoint: checkpoint.update(
            resume_fingerprint="f" * 64
        ),
    )
    with pytest.raises(ValueError, match="resume fingerprint"):
        load_checkpoint_ensemble([first, second])


def test_training_checkpoint_rejects_replaced_state_dict(tmp_path) -> None:
    first = _write_training_member(tmp_path, 1)

    def replace_state(_, checkpoint):
        checkpoint["state_dict"] = {
            name: torch.zeros_like(value)
            for name, value in checkpoint["state_dict"].items()
        }

    second = _write_training_member(tmp_path, 2, mutate=replace_state)
    with pytest.raises(ValueError, match="state_dict_sha256"):
        load_checkpoint_ensemble([first, second])


def test_training_checkpoint_recomputes_actual_normalizer_hash(tmp_path) -> None:
    first = _write_training_member(tmp_path, 1)

    def replace_normalizer(manifest, _):
        manifest["normalizer"]["output_scale"] = [2.0, 3.0, 4.0]

    second = _write_training_member(tmp_path, 2, mutate=replace_normalizer)
    with pytest.raises(ValueError, match="normalizer_sha256"):
        load_checkpoint_ensemble([first, second])


def test_training_checkpoint_recomputes_resume_contract(tmp_path) -> None:
    first = _write_training_member(tmp_path, 1)

    def forge_declared_resume(manifest, checkpoint):
        manifest["hashes"]["resume_fingerprint"] = "f" * 64
        checkpoint["resume_fingerprint"] = "f" * 64

    second = _write_training_member(tmp_path, 2, mutate=forge_declared_resume)
    with pytest.raises(ValueError, match="resume fingerprint"):
        load_checkpoint_ensemble([first, second])


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("selection_data_sha256", "a" * 64),
        ("code_sha256", "b" * 64),
        ("normalizer_sha256", "c" * 64),
    ],
)
def test_training_ensemble_rejects_mixed_data_code_or_normalizer(
    tmp_path, field, replacement
) -> None:
    first = _write_training_member(tmp_path, 1)

    def mutate(manifest, checkpoint):
        manifest["hashes"][field] = replacement
        if field != "normalizer_sha256":
            resume = _resume_fingerprint(manifest)
            manifest["hashes"]["resume_fingerprint"] = resume
            checkpoint["resume_fingerprint"] = resume

    second = _write_training_member(tmp_path, 2, mutate=mutate)
    expected = "normalizer_sha256" if field == "normalizer_sha256" \
        else "training contract"
    with pytest.raises(ValueError, match=expected):
        load_checkpoint_ensemble([first, second])


def test_training_ensemble_rejects_mixed_seed_free_hyperparameters(tmp_path) -> None:
    first = _write_training_member(tmp_path, 1)

    def mutate(manifest, _):
        manifest["config"]["train"]["lr"] = 2.0e-3
        _refresh_manifest_contract(manifest, _)

    second = _write_training_member(tmp_path, 2, mutate=mutate)
    with pytest.raises(ValueError, match="training contract"):
        load_checkpoint_ensemble([first, second])


def test_training_ensemble_rejects_tampered_manifest_config_hash(tmp_path) -> None:
    first = _write_training_member(tmp_path, 1)

    def mutate(manifest, checkpoint):
        manifest["config"]["train"]["lr"] = 2.0e-3
        resume = _resume_fingerprint(manifest)
        manifest["hashes"]["resume_fingerprint"] = resume
        checkpoint["resume_fingerprint"] = resume

    second = _write_training_member(tmp_path, 2, mutate=mutate)
    with pytest.raises(ValueError, match="config_sha256"):
        load_checkpoint_ensemble([first, second])


def test_training_ensemble_rejects_mixed_objective_or_arm(tmp_path) -> None:
    first = _write_training_member(tmp_path, 1)

    def mutate(manifest, _):
        manifest["arm"] = "B4"

    second = _write_training_member(tmp_path, 2, mutate=mutate)
    with pytest.raises(ValueError, match="training contract"):
        load_checkpoint_ensemble([first, second])

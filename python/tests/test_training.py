from __future__ import annotations

from dataclasses import replace
import json
from unittest.mock import patch

import numpy as np
import pytest
import torch

import pinn_upqc_stage2.train as training_module
from pinn_upqc_stage2.data import Normalizer, Scenario
from pinn_upqc_stage2.train import (
    GroupDROCVaR,
    ScenarioBalancedSampler,
    aggregate_accumulated_objective,
    aggregate_objective,
    fit_regime_grouper,
    linear_warmup_factor,
    robust_energy_loss,
    select_training_roles,
    train_model,
)


def _scenario(sid: int, split: str, config_id: int, event_id: int,
              *, p_scale: float = 1.0, soc0: float = 80.0,
              zgrid_scale: float = 1.0) -> Scenario:
    t = np.linspace(0.0, 0.2, 41)
    theta = np.array([0.55, 0.03, 0.04, 0.0, 0.12, 0.04])
    context = np.array([p_scale, 1.0, zgrid_scale, soc0, 1.0])
    event = ((t >= theta[1]) & (t < theta[1] + theta[2])) | \
            ((t >= theta[4]) & (t < theta[4] + theta[5]))
    v_pu = 1.0 - event.astype(float) * (0.01 + 0.005 * p_scale)
    v_dc = 2000.0 - 2.0 * event.astype(float) * p_scale
    soc = soc0 - 0.002 * p_scale * t
    return Scenario(
        sid=sid, split=split, config_id=config_id, event_id=event_id,
        t=t, v_pu=v_pu, v_dc=v_dc, soc=soc,
        theta_event=theta, plant_context=context,
        meta={"scenario_csv_sha256": "d" * 64}, path=None,
    )


def _formal_scenarios() -> list[Scenario]:
    return [
        _scenario(1, "id_train", 1, 1, p_scale=0.75, soc0=60.0),
        _scenario(2, "id_train", 1, 2, p_scale=0.75, soc0=60.0),
        _scenario(3, "id_train", 2, 3, p_scale=1.00, soc0=80.0),
        _scenario(4, "id_train", 3, 4, p_scale=1.25, soc0=94.0,
                  zgrid_scale=1.4),
        _scenario(5, "id_val", 4, 5),
        _scenario(6, "calib_grid", 5, 6, zgrid_scale=1.6),
        _scenario(7, "dev_grid", 6, 7, zgrid_scale=1.7),
    ]


def test_only_id_train_and_id_val_can_reach_fit_or_checkpoint_selection() -> None:
    roles = select_training_roles(_formal_scenarios())
    assert [scenario.sid for scenario in roles.train] == [1, 2, 3, 4]
    assert [scenario.sid for scenario in roles.validation] == [5]
    assert [scenario.sid for scenario in roles.held_out] == [6, 7]
    assert all(scenario.split == "id_train" for scenario in roles.train)
    assert all(scenario.split == "id_val" for scenario in roles.validation)


def test_sampler_is_deterministic_config_balanced_and_event_oversampled() -> None:
    train = select_training_roles(_formal_scenarios()).train
    normalizer = Normalizer.fit(train)
    sampler_a = ScenarioBalancedSampler(train, normalizer, seed=901)
    sampler_b = ScenarioBalancedSampler(train, normalizer, seed=901)
    batch_a = sampler_a.sample_data(600, event_fraction=0.8)
    batch_b = sampler_b.sample_data(600, event_fraction=0.8)
    for key in ("t", "event_norm", "context_norm", "y_norm", "config_id",
                "scenario_id", "recorded_y0"):
        np.testing.assert_array_equal(batch_a[key], batch_b[key])

    config_counts = np.unique(batch_a["config_id"], return_counts=True)[1]
    assert config_counts.max() - config_counts.min() < 0.20 * config_counts.mean()
    config_one_ids = batch_a["scenario_id"][batch_a["config_id"] == 1]
    scenario_counts = np.unique(config_one_ids, return_counts=True)[1]
    assert scenario_counts.max() - scenario_counts.min() <= 1
    event = batch_a["event_physical"]
    t = batch_a["t"]
    in_event = ((t >= event[:, 1]) & (t < event[:, 1] + event[:, 2])) | \
               ((t >= event[:, 4]) & (t < event[:, 4] + event[:, 5]))
    assert in_event.mean() >= 0.75

    # Initial targets must be the distinct recorded y[0], never nominal SOC.
    assert set(np.round(batch_a["recorded_y0"][:, 2], 6)) == {60.0, 80.0, 94.0}


def test_regime_groups_are_fitted_on_train_context_only_and_deterministic() -> None:
    train = select_training_roles(_formal_scenarios()).train
    grouper_a = fit_regime_grouper(train)
    grouper_b = fit_regime_grouper(list(reversed(train)))
    np.testing.assert_allclose(grouper_a.lower, grouper_b.lower)
    np.testing.assert_allclose(grouper_a.upper, grouper_b.upper)
    contexts = np.stack([scenario.plant_context for scenario in train])
    np.testing.assert_array_equal(grouper_a.assign(contexts),
                                  grouper_b.assign(contexts))
    assigned = grouper_a.assign(contexts)
    assert set(assigned) == set(range(grouper_a.n_groups))
    assert grouper_a.n_groups <= 11


def test_erm_is_plain_mean_and_m_uses_group_cvar_with_capped_weights() -> None:
    losses = torch.tensor([1.0, 3.0, 2.0, 8.0])
    groups = torch.tensor([0, 0, 1, 1])
    torch.testing.assert_close(
        aggregate_objective("erm", losses, groups), losses.mean()
    )
    robustifier = GroupDROCVaR(
        n_groups=2, eta=0.5, max_weight_ratio=2.0, cvar_fraction=0.5
    )
    objective, group_losses = robustifier.objective(losses, groups)
    robustifier.update_weights(group_losses)
    # Worst half of each group is 3 and 8; initial uniform weights -> 5.5.
    assert objective.item() == pytest.approx(5.5)
    assert robustifier.weights.max() / robustifier.weights.min() <= 2.0 + 1e-6
    with pytest.raises(ValueError, match="requires"):
        aggregate_objective("group_dro", losses, groups, None)
    with pytest.raises(ValueError, match="objective"):
        aggregate_objective("risk_magic", losses, groups, robustifier)


def test_model_architecture_and_risk_objective_are_orthogonal() -> None:
    losses = torch.tensor([1.0, 3.0, 2.0, 8.0])
    groups = torch.tensor([0, 0, 1, 1])
    for model_arm in ("B4", "M"):
        erm = aggregate_objective("erm", losses, groups)
        robust = aggregate_objective(
            "group_dro", losses, groups,
            GroupDROCVaR(2, eta=0.1, cvar_fraction=0.5),
        )
        assert erm.item() == pytest.approx(3.5), model_arm
        assert robust.item() == pytest.approx(5.5), model_arm


def test_accumulated_objective_is_microbatch_partition_invariant() -> None:
    losses = torch.tensor([1.0, 3.0, 2.0, 8.0])
    groups = torch.tensor([0, 0, 1, 1])
    one = GroupDROCVaR(2, eta=0.1, cvar_fraction=0.5)
    two = GroupDROCVaR(2, eta=0.1, cvar_fraction=0.5)
    value_one, group_one = aggregate_accumulated_objective(
        "group_dro", [losses], [groups], one
    )
    value_two, group_two = aggregate_accumulated_objective(
        "group_dro", [losses[:2], losses[2:]],
        [groups[:2], groups[2:]], two
    )
    torch.testing.assert_close(value_one, value_two)
    torch.testing.assert_close(group_one, group_two)


def test_energy_loss_is_equal_scenario_huber_not_outlier_squared() -> None:
    residual = torch.tensor([[[0.0], [2.0]], [[0.0], [100.0]]])
    # scenario means are 0.75 and 49.75; equal-scenario mean = 25.25
    assert robust_energy_loss(residual, beta=1.0).item() == pytest.approx(25.25)


def test_physics_energy_path_is_float32_and_finite_inside_amp() -> None:
    """MW-scale closure/energy arithmetic must never execute in float16."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = select_training_roles(_formal_scenarios()).train
    normalizer = Normalizer.fit(train)
    batch = ScenarioBalancedSampler(train, normalizer, seed=2017).sample_grid(2, 5)
    model = training_module.build_model("B1").to(device)
    weights = {
        "initial": 0.1,
        "energy": 1.0e-5,
        "closure": 1.0e-4,
        "band": 1.0e-3,
        "source": 1.0e-3,
    }
    observed: dict[str, object] = {}
    integral_energy_residual = training_module.physics.integral_energy_residual

    def record_energy_inputs(*args: torch.Tensor) -> torch.Tensor:
        observed["input_dtypes"] = tuple(value.dtype for value in args)
        residual = integral_energy_residual(*args)
        observed["residual_dtype"] = residual.dtype
        observed["residual_finite"] = bool(torch.isfinite(residual).all())
        return residual

    with patch.object(
        training_module.physics,
        "integral_energy_residual",
        record_energy_inputs,
    ):
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16):
            loss = training_module._physics_loss(
                model, batch, normalizer, device, weights, energy_factor=1.0
            )

    assert observed["input_dtypes"] == (torch.float32,) * 6
    assert observed["residual_dtype"] == torch.float32
    assert observed["residual_finite"] is True
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)


def test_group_dro_updates_exactly_once_per_optimizer_step() -> None:
    losses = torch.tensor([1.0, 3.0, 2.0, 8.0])
    groups = torch.tensor([0, 0, 1, 1])
    full = GroupDROCVaR(2, eta=0.5, max_weight_ratio=2.0,
                        cvar_fraction=0.5)
    accumulated = GroupDROCVaR(2, eta=0.5, max_weight_ratio=2.0,
                               cvar_fraction=0.5)

    full_objective, full_group_losses = full.objective(losses, groups)
    full.update_weights(full_group_losses)
    micro_losses = torch.cat((losses[:2], losses[2:]))
    micro_groups = torch.cat((groups[:2], groups[2:]))
    accumulated_objective, accumulated_group_losses = accumulated.objective(
        micro_losses, micro_groups
    )
    accumulated.update_weights(accumulated_group_losses)

    torch.testing.assert_close(full_objective, accumulated_objective)
    torch.testing.assert_close(full.weights, accumulated.weights)
    assert full.update_count == accumulated.update_count == 1


def test_group_dro_rejects_a_step_with_any_fitted_group_missing() -> None:
    robustifier = GroupDROCVaR(3)
    with pytest.raises(ValueError, match="cover all fitted groups"):
        robustifier.objective(
            torch.tensor([1.0, 2.0]), torch.tensor([0, 2])
        )


def test_group_balanced_step_covers_every_observed_train_group() -> None:
    train = select_training_roles(_formal_scenarios()).train
    normalizer = Normalizer.fit(train)
    grouper = fit_regime_grouper(train)
    sampler = ScenarioBalancedSampler(train, normalizer, seed=901,
                                      grouper=grouper)
    batch = sampler.sample_data(22, event_fraction=0.8,
                                group_balanced=True)
    groups = grouper.assign(batch["context_physical"])
    assert set(groups) == set(range(grouper.n_groups))


def test_energy_warmup_is_linear_for_at_least_first_30_percent() -> None:
    assert linear_warmup_factor(1, total_steps=100, fraction=0.30) == \
        pytest.approx(1 / 30)
    assert linear_warmup_factor(15, total_steps=100, fraction=0.30) == \
        pytest.approx(0.5)
    assert linear_warmup_factor(30, total_steps=100, fraction=0.30) == 1.0
    assert linear_warmup_factor(100, total_steps=100, fraction=0.30) == 1.0


def _tiny_config(*, steps: int, init_seed: int = 17,
                 sample_seed: int = 117) -> dict:
    return {
        "phase": "screen",
        "model_arm": "M",
        "objective": "group_dro",
        "seeds": {"init": init_seed, "sample": sample_seed},
        "train": {
            "steps": steps,
            "batch_size": 8,
            "grad_accum_steps": 2,
            "event_fraction": 0.75,
            "lr": 5.0e-4,
            "weight_decay": 0.0,
            "val_every": 1,
            "patience": 20,
            "amp": False,
            "device": "cpu",
            "physics_scenarios": 2,
            "physics_grid": 5,
            "group_eta": 0.1,
            "group_weight_cap": 3.0,
            "cvar_fraction": 0.5,
            "grad_clip": 1.0,
            "energy_warmup_fraction": 0.30,
        },
        "loss": {
            "data": 1.0,
            "initial": 0.1,
            "energy": 1.0e-3,
            "closure": 1.0e-4,
            "band": 1.0e-3,
            "source": 1.0e-3,
        },
    }


def test_tiny_training_is_deterministic_and_manifest_excludes_held_out(tmp_path) -> None:
    scenarios = _formal_scenarios()
    root_a = tmp_path / "a" / "05_stage2_ood"
    root_b = tmp_path / "b" / "05_stage2_ood"
    root_a.mkdir(parents=True)
    root_b.mkdir(parents=True)
    cfg = _tiny_config(steps=2)

    result_a = train_model(scenarios, cfg, root_a / "run", policy_root=root_a)
    result_b = train_model(scenarios, cfg, root_b / "run", policy_root=root_b)

    assert result_a.model_state_sha256 == result_b.model_state_sha256
    assert result_a.best_step == result_b.best_step
    manifest = result_a.manifest
    assert manifest["phase"] == "screen"
    assert set(manifest["scenario_identities"]) == {
        "train", "validation", "held_out"
    }
    assert manifest["scenario_identities"]["train"][0] == {
        "design_sha256": "d" * 64, "sid": 1,
    }
    checkpoint = torch.load(
        result_a.best_checkpoint, map_location="cpu", weights_only=False
    )
    assert len(checkpoint["state_dict_sha256"]) == 64
    assert checkpoint["resume_fingerprint"] == \
        manifest["hashes"]["resume_fingerprint"]
    assert manifest["scenario_ids"]["train"] == [1, 2, 3, 4]
    assert manifest["scenario_ids"]["validation"] == [5]
    assert manifest["scenario_ids"]["held_out"] == [6, 7]
    assert manifest["checkpoint_selection_roles"] == ["id_val"]
    assert manifest["normalizer"]["fit_roles"] == ["id_train"]
    for key in ("data_sha256", "code_sha256", "config_sha256",
                "environment_sha256", "gpu_sha256"):
        assert len(manifest["hashes"][key]) == 64


def test_strict_resume_matches_uninterrupted_and_rejects_mismatch(tmp_path) -> None:
    scenarios = _formal_scenarios()
    root = tmp_path / "05_stage2_ood"
    root.mkdir()
    full = train_model(
        scenarios, _tiny_config(steps=3), root / "full", policy_root=root
    )
    partial = train_model(
        scenarios, _tiny_config(steps=1), root / "resume", policy_root=root
    )
    resumed = train_model(
        scenarios, _tiny_config(steps=3), root / "resume", policy_root=root,
        resume_from=partial.last_checkpoint,
    )
    assert resumed.model_state_sha256 == full.model_state_sha256
    completed = train_model(
        scenarios, _tiny_config(steps=3), root / "resume", policy_root=root,
        resume_from=resumed.last_checkpoint,
    )
    assert completed.model_state_sha256 == resumed.model_state_sha256

    bad = _tiny_config(steps=3, sample_seed=999)
    with pytest.raises(ValueError, match="resume fingerprint"):
        train_model(
            scenarios, bad, root / "bad", policy_root=root,
            resume_from=partial.last_checkpoint,
        )

    changed = list(scenarios)
    changed[0] = replace(changed[0], plant_context=np.array(
        [0.76, 1.0, 1.0, 60.0, 1.0]
    ))
    with pytest.raises(ValueError, match="resume fingerprint"):
        train_model(
            changed, _tiny_config(steps=3), root / "bad_data",
            policy_root=root, resume_from=partial.last_checkpoint,
        )


def test_last_checkpoint_is_written_only_at_validation_boundaries(tmp_path) -> None:
    """Formal runs must not rewrite a large resume checkpoint every step."""
    root = tmp_path / "05_stage2_ood"
    root.mkdir()
    config = _tiny_config(steps=5)
    config["train"]["val_every"] = 2
    written_last_steps: list[int] = []
    original = training_module._save_training_checkpoint

    def recording_save(path, **kwargs):
        if path.name == "last.pt":
            written_last_steps.append(int(kwargs["step"]))
        return original(path, **kwargs)

    with patch.object(training_module, "_save_training_checkpoint", recording_save):
        train_model(_formal_scenarios(), config, root / "run", policy_root=root)

    assert written_last_steps == [2, 4, 5]


def test_formal_training_rejects_early_stopping_budget(tmp_path) -> None:
    """All registered formal arms must complete the same 12,000 steps."""
    root = tmp_path / "05_stage2_ood"
    root.mkdir()
    config = _tiny_config(steps=12_000)
    config["phase"] = "formal"
    config["train"]["val_every"] = 100
    config["train"]["patience"] = 15
    with pytest.raises(ValueError, match="formal.*early|patience.*formal"):
        train_model(
            _formal_scenarios(), config, root / "formal",
            policy_root=root,
        )


def test_zero_patience_disables_early_stopping(tmp_path) -> None:
    """The formal patience sentinel 0 must run the complete step budget."""
    root = tmp_path / "05_stage2_ood"
    root.mkdir()
    config = _tiny_config(steps=3)
    config["phase"] = "formal"
    config["train"]["val_every"] = 1
    config["train"]["patience"] = 0

    result = train_model(
        _formal_scenarios(), config, root / "formal_no_early_stop",
        policy_root=root,
    )

    summary = json.loads(
        (result.output_dir / "train_summary.json").read_text(encoding="utf-8")
    )
    assert summary["completed_step"] == 3


def test_tiny_amp_training_checkpoint_smoke_on_cuda(tmp_path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    root = tmp_path / "05_stage2_ood"
    root.mkdir()
    config = _tiny_config(steps=1)
    config["train"]["device"] = "cuda"
    config["train"]["amp"] = True
    config["train"]["batch_size"] = 4

    result = train_model(
        _formal_scenarios(), config, root / "cuda_smoke", policy_root=root
    )

    assert result.best_checkpoint.is_file()
    assert result.last_checkpoint.is_file()
    assert result.manifest["environment"]["torch"] == torch.__version__
    assert result.manifest["gpu"]["total_memory_bytes"] > 0


def test_manifest_records_architecture_and_risk_objective_separately(tmp_path) -> None:
    root = tmp_path / "05_stage2_ood"
    root.mkdir()
    config = _tiny_config(steps=1)
    config["model_arm"] = "B4"
    config["objective"] = "group_dro"

    result = train_model(
        _formal_scenarios(), config, root / "b4_gdro", policy_root=root
    )

    assert result.manifest["model_arm"] == "B4"
    assert result.manifest["architecture"] == "deeponet_static_closure"
    assert result.manifest["risk_objective"] == "group_dro"

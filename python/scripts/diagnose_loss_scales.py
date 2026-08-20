"""Diagnose initial loss scales on available id_train data only.

This is a pre-training engineering diagnostic, not model selection.  It reads
strict Stage-2 MAT files individually so a still-running sweep need not have a
merged index.  Calibration and development-test labels are rejected.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml


PINN_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PINN_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pinn_upqc_stage2 import physics  # noqa: E402
from pinn_upqc_stage2.data import Normalizer, load_scenario  # noqa: E402
from pinn_upqc_stage2.models import build_model  # noqa: E402
from pinn_upqc_stage2.train import robust_energy_loss  # noqa: E402


def diagnose(data_dir: Path, *, max_scenarios: int, seed: int,
             configured_weight: float) -> dict:
    paths = sorted(data_dir.glob("scenario_*.mat"))[:max_scenarios]
    scenarios = [load_scenario(path) for path in paths]
    scenarios = [scenario for scenario in scenarios
                 if scenario.split == "id_train"]
    if not scenarios:
        raise ValueError("no strict id_train scenario is currently available")
    if any(scenario.split != "id_train" for scenario in scenarios):
        raise ValueError("loss-scale diagnosis may use id_train only")
    normalizer = Normalizer.fit(scenarios)
    torch.manual_seed(seed)
    model = build_model("M").cpu().eval()
    data_losses = []
    energy_losses = []
    for scenario in scenarios:
        index = np.linspace(0, len(scenario.t) - 1, 65).round().astype(int)
        t = torch.tensor(scenario.t[index], dtype=torch.float32)
        event = np.repeat(scenario.theta_event[None, :], len(index), axis=0)
        context = np.repeat(scenario.plant_context[None, :], len(index), axis=0)
        event_norm = torch.tensor(
            normalizer.transform_event(event), dtype=torch.float32
        )
        context_norm = torch.tensor(
            normalizer.transform_context(context), dtype=torch.float32
        )
        target = torch.tensor(
            normalizer.transform_output(scenario.y[index]), dtype=torch.float32
        )
        prediction, p_xch = model.forward_closure(t, event_norm, context_norm)
        data_losses.append(float((prediction - target).square().mean().detach()))
        y_location = torch.tensor(normalizer.output_location, dtype=torch.float32)
        y_scale = torch.tensor(normalizer.output_scale, dtype=torch.float32)
        y = (prediction * y_scale + y_location).unsqueeze(0)
        residual = physics.integral_energy_residual(
            y, p_xch.unsqueeze(0), t.unsqueeze(0),
            torch.tensor(scenario.theta_event[None, :], dtype=torch.float32),
            torch.tensor(scenario.plant_context[None, :], dtype=torch.float32),
            torch.tensor(scenario.y[0][None, :], dtype=torch.float32),
        )
        energy_losses.append(float(robust_energy_loss(residual).detach()))
    data_median = float(np.median(data_losses))
    energy_median = float(np.median(energy_losses))
    max_weight = 10.0 * data_median / max(energy_median, np.finfo(float).tiny)
    recommendation = min(configured_weight, max_weight)
    return {
        "schema": "stage2-loss-scale-diagnostic-v1",
        "selection_role": "none_pretraining_diagnostic",
        "data_roles": ["id_train"],
        "forbidden_roles": ["id_val", "calib", "dev"],
        "scenario_ids": [scenario.sid for scenario in scenarios],
        "n_scenarios": len(scenarios), "initialisation_seed": seed,
        "data_loss_median": data_median,
        "energy_huber_loss_median": energy_median,
        "configured_energy_weight": configured_weight,
        "maximum_weight_for_10x_initial_ratio": max_weight,
        "fixed_recommended_energy_weight": recommendation,
        "weighted_energy_to_data_ratio": recommendation * energy_median
        / max(data_median, np.finfo(float).tiny),
        "warmup_fraction": 0.30,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--config", default=str(PINN_ROOT / "configs" / "screen.yaml"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-scenarios", type=int, default=80)
    parser.add_argument("--seed", type=int, default=2605)
    args = parser.parse_args()
    with Path(args.config).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    result = diagnose(
        Path(args.data_dir), max_scenarios=args.max_scenarios, seed=args.seed,
        configured_weight=float(config["loss"]["energy"]),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

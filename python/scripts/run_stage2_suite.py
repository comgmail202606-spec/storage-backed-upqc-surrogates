"""Launch the pre-registered Stage-2 smoke or short screening suite."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import yaml


PINN_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PINN_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pinn_upqc_stage2.data import load_dataset  # noqa: E402
from pinn_upqc_stage2.suite import planned_runs  # noqa: E402
from pinn_upqc_stage2.train import (  # noqa: E402
    RequiredDataReport,
    train_model,
    validate_output_path,
)


def load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("suite config must contain a mapping")
    return config


def default_config_for_phase(phase: str) -> Path:
    """Choose a phase-labelled config; smoke is an isolated screen dry-run."""
    token = str(phase).strip().lower()
    if token in {"smoke", "screen"}:
        return PINN_ROOT / "configs" / "screen.yaml"
    if token == "formal":
        return PINN_ROOT / "configs" / "formal.yaml"
    return PINN_ROOT / "configs" / f"{token}.yaml"


def resolve_phase_output(
    config: dict,
    *,
    requested_phase: str,
    config_dir: str | Path,
    stage2_root: str | Path,
) -> Path:
    """Fail closed on phase/config mismatch and isolate every run phase."""
    phase = str(requested_phase).strip().lower()
    root = Path(stage2_root).resolve()
    if phase == "smoke":
        if config.get("phase") not in {"screen", "formal"}:
            raise ValueError("smoke requires a registered screen or formal config phase")
        return validate_output_path(root / "runs" / "smoke", root)
    if config.get("phase") != phase:
        raise ValueError(
            f"requested phase {phase!r} does not match config phase "
            f"{config.get('phase')!r}"
        )
    expected_schema = f"stage2-{phase}-config-v1"
    if config.get("schema") != expected_schema:
        raise ValueError(f"{phase} config schema must be {expected_schema!r}")
    output = validate_output_path(
        Path(config_dir) / str(config.get("output_dir", "")), root
    )
    expected_output = (root / "runs" / phase).resolve()
    if output != expected_output:
        raise ValueError(
            f"{phase} output_dir must resolve to the isolated {expected_output}"
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument(
        "--phase", choices=("smoke", "screen", "formal", "ablation"),
        default="screen",
    )
    parser.add_argument("--include-b2", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    source = Path(args.config or default_config_for_phase(args.phase)).resolve()
    config = load_config(source)
    stage2_root = PINN_ROOT.parent.resolve()
    data_dir = (source.parent / config["data_dir"]).resolve()
    output_root = resolve_phase_output(
        config, requested_phase=args.phase, config_dir=source.parent,
        stage2_root=stage2_root,
    )
    if args.phase != "smoke":
        RequiredDataReport(
            path=data_dir / "development_report.json",
            expected_schema="stage2-dataset-report-v1",
            expected_success_count=950,
        ).verify()
    scenarios = load_dataset(data_dir)
    include_b2 = bool(config.get("include_b2", False) or args.include_b2)
    results = []
    for run in planned_runs(args.phase, include_b2=include_b2):
        run_config = copy.deepcopy(config)
        run_config["model_arm"] = run.model_arm
        run_config["phase"] = run.phase
        run_config["objective"] = run.objective
        run_config["seeds"] = {
            "init": run.init_seed, "sample": run.sample_seed,
            "physics": run.physics_seed,
        }
        run_config["train"].update({
            "steps": run.steps, "batch_size": run.batch_size,
            "grad_accum_steps": run.grad_accum_steps,
            "physics_scenarios": run.physics_scenarios,
            "physics_grid": run.physics_grid,
        })
        run_dir = output_root / run.name
        resume = run_dir / "last.pt" if args.resume and (run_dir / "last.pt").is_file() else None
        result = train_model(
            scenarios, run_config, run_dir, policy_root=stage2_root,
            resume_from=resume,
        )
        results.append({
            "name": run.name, "model_arm": run.model_arm,
            "objective": run.objective, "best_step": result.best_step,
            "best_validation_loss": result.best_validation_loss,
            "model_state_sha256": result.model_state_sha256,
        })
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "suite_summary.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

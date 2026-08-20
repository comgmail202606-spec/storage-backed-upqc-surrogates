"""Evaluate the locked Stage-2 screen suite without tuning any model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Mapping, Sequence


PINN_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PINN_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pinn_upqc_stage2.data import load_dataset  # noqa: E402
from pinn_upqc_stage2.evaluation import (  # noqa: E402
    TREATMENT_SPECS,
    batch_from_scenarios,
    evaluate_screen_gate,
    load_treatment_prediction_from_runs,
    write_evaluation_outputs,
)
from pinn_upqc_stage2.train import validate_output_path  # noqa: E402


def validate_run_mapping(
    values: Mapping[str, Sequence[str | Path]],
    *,
    phase: str,
) -> dict[str, tuple[Path, ...]]:
    """Reject missing, extra or post-result-selected comparison arms."""
    if set(values) != set(TREATMENT_SPECS):
        raise ValueError(
            "run mapping must define exactly " + ", ".join(TREATMENT_SPECS)
        )
    if phase != "screen":
        raise ValueError("this entry point requires phase='screen'")
    result: dict[str, tuple[Path, ...]] = {}
    for name in TREATMENT_SPECS:
        paths = tuple(Path(value).resolve() for value in values[name])
        if len(paths) != 2 or len(set(paths)) != len(paths):
            raise ValueError(
                f"{name} screen evaluation requires exactly two distinct run directories"
            )
        result[name] = paths
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the pre-registered, non-adaptive Stage-2 development gate"
    )
    parser.add_argument("--phase", choices=("screen",), required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--b1-runs", nargs="+", required=True)
    parser.add_argument("--b3-runs", nargs="+", required=True)
    parser.add_argument("--b4-runs", nargs="+", required=True)
    parser.add_argument("--m-gdro-runs", nargs="+", required=True)
    return parser


def gate_exit_code(decision: str) -> int:
    if decision == "pass":
        return 0
    if decision == "stop":
        return 2
    raise ValueError("unknown gate decision")


def main() -> None:
    args = _parser().parse_args()
    stage2_root = PINN_ROOT.parent.resolve()
    data_dir = Path(args.data_dir).resolve()
    output = validate_output_path(Path(args.output_dir), stage2_root)
    run_mapping = validate_run_mapping({
        "B1_ERM": args.b1_runs,
        "B3_ERM": args.b3_runs,
        "B4_ERM": args.b4_runs,
        "M_GDRO": args.m_gdro_runs,
    }, phase=args.phase)
    scenarios = load_dataset(data_dir)
    batch = batch_from_scenarios(scenarios)
    predictions = {}
    for name, paths in run_mapping.items():
        arm, objective = TREATMENT_SPECS[name]
        predictions[name] = load_treatment_prediction_from_runs(
            paths, batch, expected_arm=arm,
            expected_objective=objective, expected_phase=args.phase,
            device=args.device,
        )
    result = evaluate_screen_gate(batch, predictions)
    provenance = {
        "phase": args.phase,
        "dataset_sha256": batch.all_data_sha256,
        "selection_data_sha256": batch.selection_data_sha256,
        "design_sha256": batch.design_sha256,
        "cli_args": {key: value for key, value in vars(args).items()
                     if key not in {"b1_runs", "b3_runs", "b4_runs", "m_gdro_runs"}},
        "treatments": {
            name: {
                "run_dirs": [str(path) for path in run_mapping[name]],
                "run_manifest_sha256": prediction.run_manifest_sha256,
                "checkpoint_sha256": prediction.checkpoint_sha256,
                "run_manifest_member_sha256":
                    list(prediction.run_manifest_member_sha256),
                "checkpoint_member_sha256":
                    list(prediction.checkpoint_member_sha256),
                "data_sha256": prediction.data_sha256,
                "selection_data_sha256": prediction.selection_data_sha256,
                "code_sha256": prediction.code_sha256,
                "normalizer_sha256": prediction.normalizer_sha256,
            }
            for name, prediction in predictions.items()
        },
    }
    write_evaluation_outputs(
        result, output, policy_root=stage2_root, provenance=provenance
    )
    print(result.gate_decision["decision"])
    raise SystemExit(gate_exit_code(result.gate_decision["decision"]))


if __name__ == "__main__":
    main()

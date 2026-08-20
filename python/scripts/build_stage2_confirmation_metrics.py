"""Build the formal five-seed scenario endpoint artifact without tuning."""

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
    load_treatment_prediction_from_runs,
)
from pinn_upqc_stage2.formal_evaluation import (  # noqa: E402
    build_formal_confirmation_payload,
    write_formal_metrics_artifacts,
)
from pinn_upqc_stage2.train import RequiredDataReport, validate_output_path  # noqa: E402


def validate_run_mapping(
    values: Mapping[str, Sequence[str | Path]], *, phase: str
) -> dict[str, tuple[Path, ...]]:
    if phase != "formal":
        raise ValueError("this entry point requires phase='formal'")
    if set(values) != set(TREATMENT_SPECS):
        raise ValueError(
            "formal run mapping must define exactly " + ", ".join(TREATMENT_SPECS)
        )
    result: dict[str, tuple[Path, ...]] = {}
    for name in TREATMENT_SPECS:
        paths = tuple(Path(value).resolve() for value in values[name])
        if len(paths) != 5 or len(set(paths)) != 5:
            raise ValueError(
                f"{name} formal evaluation requires exactly five distinct run directories"
            )
        result[name] = paths
    return result


def verify_development_dataset(data_dir: str | Path) -> dict:
    """Require the independent exact-development verifier before inference."""
    report_path = Path(data_dir).resolve() / "development_report.json"
    return RequiredDataReport(
        path=report_path,
        expected_schema="stage2-dataset-report-v1",
        expected_success_count=950,
    ).verify()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build locked formal-development confirmation endpoints"
    )
    parser.add_argument("--phase", choices=("formal",), required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--b1-runs", nargs="+", required=True)
    parser.add_argument("--b3-runs", nargs="+", required=True)
    parser.add_argument("--b4-runs", nargs="+", required=True)
    parser.add_argument("--m-gdro-runs", nargs="+", required=True)
    return parser


def main() -> None:
    args = _parser().parse_args()
    stage2_root = PINN_ROOT.parent.resolve()
    output = validate_output_path(Path(args.output_dir), stage2_root)
    expected_output = (stage2_root / "results" / "formal").resolve()
    if output != expected_output:
        raise ValueError(f"formal metrics output must be {expected_output}")
    if args.device != "cpu":
        raise ValueError("formal metrics inference is fixed to cpu")
    mapping = validate_run_mapping({
        "B1_ERM": args.b1_runs,
        "B3_ERM": args.b3_runs,
        "B4_ERM": args.b4_runs,
        "M_GDRO": args.m_gdro_runs,
    }, phase=args.phase)
    data_dir = Path(args.data_dir).resolve()
    report = verify_development_dataset(data_dir)
    scenarios = load_dataset(data_dir)
    batch = batch_from_scenarios(scenarios)
    predictions = {}
    for name, paths in mapping.items():
        arm, objective = TREATMENT_SPECS[name]
        predictions[name] = load_treatment_prediction_from_runs(
            paths,
            batch,
            expected_arm=arm,
            expected_objective=objective,
            expected_phase="formal",
            device=args.device,
        )
    payload = build_formal_confirmation_payload(batch, predictions)
    paths = write_formal_metrics_artifacts(
        payload,
        output,
        policy_root=stage2_root,
        execution_provenance={
            "phase": args.phase,
            "device": args.device,
            "data_dir": str(Path(args.data_dir).resolve()),
            "development_report": report,
            "output_dir": str(output),
            "run_dirs": {
                name: [str(path) for path in run_paths]
                for name, run_paths in mapping.items()
            },
        },
    )
    print(paths["metrics"])


if __name__ == "__main__":
    main()

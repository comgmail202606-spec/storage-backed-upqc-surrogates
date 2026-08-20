"""Build a neutral, deterministic set of frozen public result tables."""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
from collections import Counter
from pathlib import Path
from typing import Any


DERIVED_TABLES = (
    "backbone_closure_by_stratum.csv",
    "boundary_diagnostics.csv",
    "context_support.csv",
    "data_role_counts.csv",
    "engineering_envelope.csv",
    "multiendpoint_paired_effects.csv",
)
COMPLETE_TABLE = "per_scenario_all_models.csv"
EXPECTED_MODEL_COUNTS = {"B1": 200, "B2": 200, "B3": 200, "B4": 200, "M": 200}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checked_file(root: Path, relative: Path) -> Path:
    root = root.resolve()
    path = (root / relative).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Result source escapes its root: {relative}") from exc
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"Required frozen result is missing: {relative.as_posix()}")
    return path


def _validate_complete_table(path: Path) -> None:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "treatment_code" not in rows[0]:
        raise ValueError("Complete per-scenario table lacks treatment_code")
    counts = Counter(row["treatment_code"] for row in rows)
    if dict(sorted(counts.items())) != EXPECTED_MODEL_COUNTS:
        raise ValueError(f"Incomplete model coverage: {dict(sorted(counts.items()))}")


def build_public_tables(results_root: Path, output_root: Path) -> list[dict[str, Any]]:
    """Copy and verify the complete frozen table set from a public results tree."""
    results_root = results_root.resolve()
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    sources = [
        (_checked_file(results_root, Path("derived") / name), name)
        for name in DERIVED_TABLES
    ]
    complete = _checked_file(
        results_root,
        Path("stage2") / "tables" / COMPLETE_TABLE,
    )
    _validate_complete_table(complete)
    sources.append((complete, COMPLETE_TABLE))

    rows: list[dict[str, Any]] = []
    for source, name in sorted(sources, key=lambda item: item[1]):
        destination = (output_root / name).resolve()
        try:
            destination.relative_to(output_root)
        except ValueError as exc:
            raise ValueError(f"Result destination escapes its root: {name}") from exc
        shutil.copy2(source, destination)
        source_hash = sha256(source)
        if destination.stat().st_size != source.stat().st_size or sha256(destination) != source_hash:
            raise RuntimeError(f"Frozen result copy verification failed: {name}")
        rows.append({"path": name, "bytes": destination.stat().st_size, "sha256": source_hash})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    rows = build_public_tables(args.results_root, args.output_root)
    for row in rows:
        print(f"{row['sha256']}  {row['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

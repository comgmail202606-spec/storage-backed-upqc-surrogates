"""Capture a minimal, machine-neutral reproducibility environment record."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


PACKAGE_DISTRIBUTIONS = (
    "numpy",
    "scipy",
    "torch",
    "PyYAML",
    "pandas",
    "matplotlib",
    "pytest",
)


def capture_environment(python_executable: Path) -> dict[str, Any]:
    """Query only portable runtime facts; omit paths, hostnames and device names."""
    python_executable = python_executable.resolve()
    if not python_executable.is_file():
        raise FileNotFoundError(f"Python runtime is unavailable: {python_executable.name}")
    query = (
        "import importlib.metadata as m,json,platform;"
        f"names={PACKAGE_DISTRIBUTIONS!r};"
        "packages={n:m.version(n) for n in names};"
        "import torch;"
        "print(json.dumps({'implementation':platform.python_implementation(),"
        "'version':platform.python_version(),'packages':packages,"
        "'cuda_available':bool(torch.cuda.is_available()),"
        "'cuda_runtime':torch.version.cuda},sort_keys=True))"
    )
    completed = subprocess.run(
        [str(python_executable), "-I", "-c", query],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    python_record = json.loads(completed.stdout)
    return {
        "schema": "public-environment-v1",
        "python": python_record,
        "matlab": {
            "release": "R2022b",
            "required_products": [
                "MATLAB",
                "Simulink",
                "Simscape Electrical (Specialized Power Systems)",
            ],
        },
    }

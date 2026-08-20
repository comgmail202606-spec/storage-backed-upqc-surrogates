from __future__ import annotations

from pathlib import Path
import csv
import hashlib

import numpy as np
import scipy.io


MODEL_HASH = "331d022b30cd91b3264851b1fd47d5d2e61a021d3d7fe5257eeb9dc218d59b31"
CSV_HASH = "b01c14299c76d688af621adc4e99a120bede62e0f6bd3f3008fa6af4b39c5db6"


def valid_mat_payload(*, sid: int = 1, config_id: int = 1,
                      event_id: int = 1, soc0: float = 60.0,
                      n: int = 5) -> dict:
    theta = np.array([0.55, 0.03, 0.04, 0.0, 0.12, 0.04], dtype=float)
    context = np.array([1.0, 1.0, 1.0, soc0, 1.0], dtype=float)
    t = np.linspace(0.0, 0.2, n)
    return {
        "t": t,
        "v_pu": np.linspace(1.0, 0.98, n),
        "v_dc": np.linspace(800.0, 799.0, n),
        "soc": np.linspace(soc0 - 0.01, soc0 - 0.02, n),
        "theta_event": theta,
        "plant_context": context,
        "input_combined": np.concatenate([theta, context]),
        "meta": {
            "id": sid,
            "split": "pilot",
            "config_id": config_id,
            "event_id": event_id,
            "schema": "stage2-trajectory-v1",
            "model_sha256_before": MODEL_HASH,
            "model_sha256_after": MODEL_HASH,
            "scenario_csv_sha256": CSV_HASH,
            "actual_parameter_values": {
                "critical_load_active_power_w": 2.0e6,
                "critical_load_inductive_power_var": 0.65e6,
                "grid_source_resistance_ohm": 0.08,
                "grid_source_inductance_h": 0.35e-3,
                "battery_initial_soc_pct": soc0,
                "dc_link_capacitance_f": 1.2,
            },
        },
    }


def write_valid_mat(directory: Path, **kwargs) -> Path:
    payload = valid_mat_payload(**kwargs)
    path = directory / f"scenario_{int(payload['meta']['id']):04d}.mat"
    scipy.io.savemat(path, payload, long_field_names=True)
    return path


def write_strict_dataset(directory: Path, rows: list[dict],
                         design_name: str = "scenarios.csv") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    design_path = directory / design_name
    fieldnames = ["id", "split", "config_id", "event_id"]
    with design_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fieldnames} for row in rows)
    csv_hash = hashlib.sha256(design_path.read_bytes()).hexdigest()
    index_fields = [*fieldnames, "status", "n_points", "message"]
    with (directory / "index.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=index_fields)
        writer.writeheader()
        for row in rows:
            status = row.get("status", "ok")
            writer.writerow({**row, "status": status,
                             "n_points": 5 if status == "ok" else 0,
                             "message": "" if status == "ok" else "solver"})
    for row in rows:
        if row.get("status", "ok") != "ok":
            continue
        payload = valid_mat_payload(
            sid=row["id"], config_id=row["config_id"],
            event_id=row["event_id"], soc0=row.get("soc0", 60.0), n=5,
        )
        payload["meta"]["split"] = row["split"]
        payload["meta"]["scenario_csv_sha256"] = csv_hash
        scipy.io.savemat(directory / f"scenario_{row['id']:04d}.mat", payload,
                         long_field_names=True)
    return directory

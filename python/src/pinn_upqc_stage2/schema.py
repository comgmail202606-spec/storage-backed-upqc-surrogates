"""Immutable Stage-2 trajectory schema and provenance constants."""

from __future__ import annotations

import re

EVENT_FIELDS = (
    "r_sag",
    "t_sag",
    "T_sag",
    "r_int",
    "t_int",
    "T_int",
)
CONTEXT_FIELDS = (
    "p_scale",
    "q_scale",
    "zgrid_scale",
    "soc0",
    "cdc_scale",
)
OUTPUT_FIELDS = ("v_pu", "v_dc", "soc")

EVENT_DIM = len(EVENT_FIELDS)
CONTEXT_DIM = len(CONTEXT_FIELDS)
OUTPUT_DIM = len(OUTPUT_FIELDS)
COMBINED_INPUT_DIM = EVENT_DIM + CONTEXT_DIM

TRAJECTORY_SCHEMA = "stage2-trajectory-v1"
FROZEN_STAGE1_MODEL_SHA256 = (
    "331d022b30cd91b3264851b1fd47d5d2e61a021d3d7fe5257eeb9dc218d59b31"
)

REQUIRED_TOP_LEVEL_FIELDS = (
    "t",
    *OUTPUT_FIELDS,
    "theta_event",
    "plant_context",
    "input_combined",
    "meta",
)
REQUIRED_META_FIELDS = (
    "id",
    "split",
    "config_id",
    "event_id",
    "schema",
    "model_sha256_before",
    "model_sha256_after",
    "scenario_csv_sha256",
    "actual_parameter_values",
)
REQUIRED_PARAMETER_FIELDS = (
    "critical_load_active_power_w",
    "critical_load_inductive_power_var",
    "grid_source_resistance_ohm",
    "grid_source_inductance_h",
    "battery_initial_soc_pct",
    "dc_link_capacitance_f",
)

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class SchemaError(ValueError):
    """A trajectory cannot satisfy the immutable Stage-2 data contract."""


def validate_sha256(value: object, field: str) -> str:
    """Return a canonical digest or reject malformed provenance."""
    digest = str(value).strip().lower()
    if not SHA256_RE.fullmatch(digest):
        raise SchemaError(f"{field} must be a 64-character SHA-256 digest")
    return digest


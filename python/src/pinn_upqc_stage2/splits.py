"""Deterministic, leakage-proof configuration-level partitions."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import numpy as np

from .data import Scenario

REQUIRED_SPLITS = ("train", "val", "calib", "test")
FORMAL_STRATA = ("id", "grid", "load", "storage", "compound")


@dataclass(frozen=True)
class FormalLabel:
    label: str
    role: str
    stratum: str


def parse_formal_label(label: str) -> FormalLabel:
    """Map one detailed design label to an unambiguous role and stratum."""
    label = str(label).strip()
    if label == "id_train":
        return FormalLabel(label, "train", "id")
    if label == "id_val":
        return FormalLabel(label, "val", "id")
    for prefix, role in (("calib_", "calib"), ("dev_", "test")):
        if label.startswith(prefix):
            stratum = label[len(prefix):]
            if stratum in FORMAL_STRATA:
                return FormalLabel(label, role, stratum)
    raise ValueError(f"unknown or ambiguous formal split label: {label!r}")


def _validate_ratios(ratios: Mapping[str, float]) -> np.ndarray:
    if set(ratios) != set(REQUIRED_SPLITS):
        raise ValueError(
            "ratios must define exactly train, val, calib and test"
        )
    values = np.array([ratios[name] for name in REQUIRED_SPLITS],
                      dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("ratios must be finite and positive")
    if not math.isclose(float(values.sum()), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("ratios must sum to 1")
    return values


def _allocation(n_groups: int, ratios: np.ndarray) -> np.ndarray:
    exact = ratios * n_groups
    counts = np.floor(exact).astype(int)
    remainder = n_groups - int(counts.sum())
    # Stable largest-remainder rule: fraction first, declared split order second.
    order = np.argsort(-(exact - counts), kind="stable")
    counts[order[:remainder]] += 1
    if n_groups >= len(ratios) and np.any(counts == 0):
        for empty in np.flatnonzero(counts == 0):
            donor = int(np.argmax(counts))
            if counts[donor] <= 1:
                raise ValueError("not enough configuration groups for all splits")
            counts[donor] -= 1
            counts[empty] += 1
    return counts


def split_by_config(
    scenarios: Sequence[Scenario],
    *,
    ratios: Mapping[str, float],
    seed: int,
) -> dict[str, list[Scenario]]:
    """Legacy generic grouping utility for exploratory/non-formal fixtures.

    Formal pre-assigned design labels must instead use
    :func:`validate_formal_partitions`; they are never randomly reassigned.
    """
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be an explicit non-negative integer")
    if not scenarios:
        raise ValueError("cannot split no scenarios")
    values = _validate_ratios(ratios)
    ids = [scenario.sid for scenario in scenarios]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate scenario ID in input")

    grouped: dict[int, list[Scenario]] = defaultdict(list)
    for scenario in scenarios:
        grouped[scenario.config_id].append(scenario)
    config_ids = np.array(sorted(grouped), dtype=np.int64)
    counts = _allocation(len(config_ids), values)
    shuffled = np.random.default_rng(int(seed)).permutation(config_ids)

    result: dict[str, list[Scenario]] = {name: [] for name in REQUIRED_SPLITS}
    start = 0
    for name, count in zip(REQUIRED_SPLITS, counts, strict=True):
        assigned = set(int(x) for x in shuffled[start:start + count])
        start += count
        rows = [scenario for config_id in sorted(assigned)
                for scenario in sorted(grouped[config_id], key=lambda x: x.sid)]
        result[name] = [replace(scenario, split=name) for scenario in rows]
    validate_disjoint_splits(result)
    return result


def validate_disjoint_splits(
    partitions: Mapping[str, Sequence[Scenario]],
) -> None:
    """Reject scenario/config leakage and event leakage across formal roles."""
    sid_owner: dict[int, str] = {}
    config_owner: dict[int, str] = {}
    event_role: dict[int, str] = {}
    for name, scenarios in partitions.items():
        try:
            partition_role = parse_formal_label(name).role
        except ValueError:
            partition_role = name
        for scenario in scenarios:
            prior_sid = sid_owner.get(scenario.sid)
            if prior_sid is not None:
                raise ValueError(
                    f"scenario ID {scenario.sid} appears in {prior_sid} and {name}"
                )
            sid_owner[scenario.sid] = name
            prior_config = config_owner.get(scenario.config_id)
            if prior_config is not None and prior_config != name:
                raise ValueError(
                    f"config_id {scenario.config_id} appears in "
                    f"{prior_config} and {name}"
                )
            config_owner[scenario.config_id] = name
            scenario_role = partition_role
            prior_event_role = event_role.get(scenario.event_id)
            if prior_event_role is not None and prior_event_role != scenario_role:
                raise ValueError(
                    f"event_id {scenario.event_id} appears in roles "
                    f"{prior_event_role} and {scenario_role}"
                )
            event_role[scenario.event_id] = scenario_role


def validate_formal_partitions(
    data: Mapping[str, Sequence[Scenario]] | Sequence[Scenario],
) -> dict[str, list[Scenario]]:
    """Validate an already assigned formal design without random re-splitting."""
    if isinstance(data, Mapping):
        partitions = {str(label): list(rows) for label, rows in data.items()}
        for label, rows in partitions.items():
            parse_formal_label(label)
            for row in rows:
                if row.split != label:
                    raise ValueError(
                        f"scenario {row.sid} detailed label {row.split!r} "
                        f"does not match partition key {label!r}"
                    )
    else:
        partitions: dict[str, list[Scenario]] = {}
        for row in data:
            parse_formal_label(row.split)
            partitions.setdefault(row.split, []).append(row)
    if not partitions:
        raise ValueError("formal partitions must not be empty")
    validate_disjoint_splits(partitions)
    return partitions

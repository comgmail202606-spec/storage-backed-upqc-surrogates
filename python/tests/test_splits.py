from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from conftest import write_valid_mat
from pinn_upqc_stage2.data import Normalizer, load_scenario
from pinn_upqc_stage2.splits import (
    parse_formal_label,
    split_by_config,
    validate_disjoint_splits,
    validate_formal_partitions,
)


RATIOS = {"train": 0.5, "val": 1 / 6, "calib": 1 / 6, "test": 1 / 6}


def _scenarios(tmp_path):
    result = []
    sid = 1
    for config_id in range(1, 13):
        for event_id in (1, 2):
            path = write_valid_mat(
                tmp_path, sid=sid, config_id=config_id,
                event_id=config_id * 10 + event_id,
                soc0=60 + config_id,
            )
            result.append(load_scenario(path, expected_n_points=5))
            sid += 1
    return result


def _assignment(parts):
    return {s.sid: name for name, rows in parts.items() for s in rows}


def test_split_is_deterministic_order_invariant_and_groups_configs(tmp_path):
    scenarios = _scenarios(tmp_path)
    first = split_by_config(scenarios, ratios=RATIOS, seed=20260812)
    second = split_by_config(list(reversed(scenarios)), ratios=RATIOS,
                             seed=20260812)
    assert _assignment(first) == _assignment(second)
    assert set(first) == {"train", "val", "calib", "test"}

    # Legacy generic splitting is a utility only; formal data uses the
    # detailed labels and validate_formal_partitions below.
    for config_id in range(1, 13):
        labels = {
            name for name, rows in first.items()
            if any(s.config_id == config_id for s in rows)
        }
        assert len(labels) == 1
    assert sum(map(len, first.values())) == len(scenarios)
    assert all(s.split == name for name, rows in first.items() for s in rows)


def test_split_requires_explicit_valid_seed_and_ratios(tmp_path):
    scenarios = _scenarios(tmp_path)
    with pytest.raises(TypeError):
        split_by_config(scenarios, ratios=RATIOS)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="ratios"):
        split_by_config(scenarios,
                        ratios={"train": 0.8, "val": 0.1,
                                "calib": 0.1, "test": 0.1}, seed=1)
    with pytest.raises(ValueError, match="seed"):
        split_by_config(scenarios, ratios=RATIOS, seed=-1)


def test_duplicate_scenario_ids_are_rejected(tmp_path):
    scenarios = _scenarios(tmp_path)
    duplicate = replace(scenarios[-1], sid=scenarios[0].sid)
    with pytest.raises(ValueError, match="scenario ID"):
        split_by_config(scenarios[:-1] + [duplicate], ratios=RATIOS, seed=1)


def test_validator_detects_scenario_and_config_leakage(tmp_path):
    scenarios = _scenarios(tmp_path)
    sc = scenarios[0]
    with pytest.raises(ValueError, match="scenario ID"):
        validate_disjoint_splits({"train": [replace(sc, split="train")],
                                  "test": [replace(sc, split="test")]})

    same_config = scenarios[1]
    with pytest.raises(ValueError, match="config_id"):
        validate_disjoint_splits({
            "train": [replace(sc, split="train")],
            "test": [replace(same_config, split="test")],
        })


@pytest.mark.parametrize(
    ("label", "role", "stratum"),
    [
        ("id_train", "train", "id"),
        ("id_val", "val", "id"),
        ("calib_id", "calib", "id"),
        ("calib_grid", "calib", "grid"),
        ("calib_load", "calib", "load"),
        ("calib_storage", "calib", "storage"),
        ("calib_compound", "calib", "compound"),
        ("dev_id", "test", "id"),
        ("dev_grid", "test", "grid"),
        ("dev_load", "test", "load"),
        ("dev_storage", "test", "storage"),
        ("dev_compound", "test", "compound"),
    ],
)
def test_formal_label_has_explicit_role_and_stratum(label, role, stratum):
    parsed = parse_formal_label(label)
    assert parsed.role == role and parsed.stratum == stratum


@pytest.mark.parametrize("label", ["train", "pilot", "dev", "calib", "weird"])
def test_unknown_or_ambiguous_formal_labels_are_rejected(label):
    with pytest.raises(ValueError, match="formal split label"):
        parse_formal_label(label)


def test_normalizer_accepts_only_parsed_formal_train_role(tmp_path):
    scenarios = _scenarios(tmp_path)
    train = replace(scenarios[0], split="id_train")
    Normalizer.fit([train])
    for label in ("id_val", "calib_grid", "dev_load"):
        with pytest.raises(ValueError, match="role=train"):
            Normalizer.fit([replace(scenarios[0], split=label)])


def test_disjoint_validator_rejects_event_id_across_roles(tmp_path):
    scenarios = _scenarios(tmp_path)
    train = replace(scenarios[0], split="id_train", config_id=101, event_id=77)
    val = replace(scenarios[1], split="id_val", config_id=202,
                  event_id=77, sid=999)
    with pytest.raises(ValueError, match="event_id"):
        validate_disjoint_splits({"id_train": [train], "id_val": [val]})


def test_validate_formal_partitions_preserves_detailed_labels(tmp_path):
    scenarios = _scenarios(tmp_path)
    labels = ["id_train", "id_val", "calib_grid", "dev_load"]
    selected = [replace(scenarios[i], split=label,
                        config_id=100+i, event_id=200+i, sid=300+i)
                for i, label in enumerate(labels)]
    partitions = validate_formal_partitions(selected)
    assert list(partitions) == labels
    assert [row.split for rows in partitions.values() for row in rows] == labels


def test_validate_formal_partitions_rejects_split_key_mismatch(tmp_path):
    scenario = replace(_scenarios(tmp_path)[0], split="id_train")
    with pytest.raises(ValueError, match="detailed label"):
        validate_formal_partitions({"id_val": [scenario]})

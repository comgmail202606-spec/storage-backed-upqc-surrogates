from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import scipy.io

from conftest import (
    CSV_HASH,
    MODEL_HASH,
    valid_mat_payload,
    write_strict_dataset,
    write_valid_mat,
)
from pinn_upqc_stage2.data import (
    Normalizer,
    dataset_initial_target,
    dataset_initial_targets,
    load_dataset,
    load_scenario,
)
from pinn_upqc_stage2.schema import (
    CONTEXT_FIELDS,
    EVENT_FIELDS,
    FROZEN_STAGE1_MODEL_SHA256,
    SchemaError,
)


def _save(path, payload):
    scipy.io.savemat(path, payload, long_field_names=True)


def test_event_and_context_contract_is_explicit_and_separate():
    assert EVENT_FIELDS == (
        "r_sag", "t_sag", "T_sag", "r_int", "t_int", "T_int"
    )
    assert CONTEXT_FIELDS == (
        "p_scale", "q_scale", "zgrid_scale", "soc0", "cdc_scale"
    )
    assert set(EVENT_FIELDS).isdisjoint(CONTEXT_FIELDS)
    assert FROZEN_STAGE1_MODEL_SHA256 == MODEL_HASH


def test_loads_strict_scenario_and_preserves_separation(tmp_path):
    path = write_valid_mat(tmp_path, soc0=60.0)
    sc = load_scenario(
        path, expected_n_points=5, expected_csv_sha256=CSV_HASH
    )
    assert sc.sid == 1 and sc.config_id == 1 and sc.event_id == 1
    assert sc.theta_event.shape == (6,)
    assert sc.plant_context.shape == (5,)
    assert sc.t.shape == sc.v_pu.shape == sc.v_dc.shape == sc.soc.shape == (5,)
    np.testing.assert_allclose(sc.combined_input,
                               np.r_[sc.theta_event, sc.plant_context])
    assert sc.meta["schema"] == "stage2-trajectory-v1"
    assert sc.soc0 == 60.0


@pytest.mark.parametrize("missing", [
    "t", "v_pu", "v_dc", "soc", "theta_event", "plant_context",
    "input_combined", "meta",
])
def test_missing_required_top_level_field_is_rejected(tmp_path, missing):
    payload = valid_mat_payload()
    del payload[missing]
    path = tmp_path / "scenario_0001.mat"
    _save(path, payload)
    with pytest.raises(SchemaError, match=missing):
        load_scenario(path, expected_n_points=5)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("theta_event", np.ones(5), "theta_event"),
        ("plant_context", np.ones(6), "plant_context"),
        ("v_dc", np.ones(4), "v_dc"),
        ("input_combined", np.ones(11), "input_combined"),
    ],
)
def test_shape_and_combined_input_mismatches_are_rejected(
    tmp_path, field, value, match
):
    payload = valid_mat_payload()
    payload[field] = value
    path = tmp_path / "scenario_0001.mat"
    _save(path, payload)
    with pytest.raises(SchemaError, match=match):
        load_scenario(path, expected_n_points=5)


@pytest.mark.parametrize("field", ["t", "v_pu", "v_dc", "soc",
                                    "theta_event", "plant_context"])
def test_nonfinite_values_are_rejected(tmp_path, field):
    payload = valid_mat_payload()
    value = np.asarray(payload[field], dtype=float).copy().ravel()
    value[0] = np.nan
    payload[field] = value
    path = tmp_path / "scenario_0001.mat"
    _save(path, payload)
    with pytest.raises(SchemaError, match="finite"):
        load_scenario(path, expected_n_points=5)


def test_hashes_are_strictly_verified(tmp_path):
    payload = valid_mat_payload()
    payload["meta"]["model_sha256_after"] = "f" * 64
    path = tmp_path / "scenario_0001.mat"
    _save(path, payload)
    with pytest.raises(SchemaError, match="model hash"):
        load_scenario(path, expected_n_points=5)

    path = write_valid_mat(tmp_path)
    with pytest.raises(SchemaError, match="CSV hash"):
        load_scenario(path, expected_n_points=5,
                      expected_csv_sha256="a" * 64)


def test_metadata_parameter_values_must_match_context(tmp_path):
    payload = valid_mat_payload(soc0=60.0)
    payload["meta"]["actual_parameter_values"]["battery_initial_soc_pct"] = 80.0
    path = tmp_path / "scenario_0001.mat"
    _save(path, payload)
    with pytest.raises(SchemaError, match="battery_initial_soc_pct"):
        load_scenario(path, expected_n_points=5)


def test_filename_and_metadata_id_must_match(tmp_path):
    payload = valid_mat_payload(sid=9)
    path = tmp_path / "scenario_0001.mat"
    _save(path, payload)
    with pytest.raises(SchemaError, match="filename"):
        load_scenario(path, expected_n_points=5)


def test_normalizer_is_train_only_constant_safe_and_serializable(tmp_path):
    a = load_scenario(write_valid_mat(tmp_path, sid=1, config_id=1, soc0=60),
                      expected_n_points=5)
    b = load_scenario(write_valid_mat(tmp_path, sid=2, config_id=2, soc0=94),
                      expected_n_points=5)
    train = [replace(a, split="id_train"), replace(b, split="id_train")]
    norm = Normalizer.fit(train)

    assert np.isfinite(norm.event_scale).all()
    assert np.all(norm.event_scale > 0)
    # All event dimensions are constant in this toy set and therefore map to 0.
    np.testing.assert_allclose(norm.transform_event(a.theta_event), 0.0)
    restored = norm.inverse_output(norm.transform_output(a.y))
    np.testing.assert_allclose(restored, a.y)

    json_path = tmp_path / "normalizer.json"
    norm.save(json_path)
    loaded = Normalizer.load(json_path)
    assert loaded.to_dict() == norm.to_dict()
    np.testing.assert_allclose(
        loaded.inverse_context(loaded.transform_context(b.plant_context)),
        b.plant_context,
    )

    with pytest.raises(ValueError, match="train"):
        Normalizer.fit([replace(a, split="id_val")])


def test_initial_targets_are_each_recorded_y0_not_context_soc0(tmp_path):
    a = load_scenario(write_valid_mat(tmp_path, sid=1, config_id=1, soc0=60),
                      expected_n_points=5)
    b = load_scenario(write_valid_mat(tmp_path, sid=2, config_id=2, soc0=94),
                      expected_n_points=5)
    a.soc[0] = 59.75
    b.soc[0] = 93.5
    targets = dataset_initial_targets([a, b])
    assert targets.shape == (2, 3)
    np.testing.assert_allclose(targets, np.stack([a.y[0], b.y[0]]))
    np.testing.assert_allclose(targets[:, 2], [59.75, 93.5])
    assert not np.any(targets[:, 2] == 80.0)
    np.testing.assert_allclose(dataset_initial_target([a, b]), targets)


def test_load_dataset_strict_requires_index_design_and_real_csv_hash(tmp_path):
    write_valid_mat(tmp_path)
    with pytest.raises(SchemaError, match="index.csv"):
        load_dataset(tmp_path, expected_n_points=5)

    (tmp_path / "index.csv").write_text(
        "id,split,status,n_points,message\n1,pilot,ok,5,\n",
        encoding="utf-8",
    )
    with pytest.raises(SchemaError, match="design CSV"):
        load_dataset(tmp_path, expected_n_points=5)


def test_load_dataset_strict_accepts_the_registered_final_design_name(tmp_path):
    rows = [{"id": 1, "split": "final_id", "config_id": 1, "event_id": 1}]
    write_strict_dataset(tmp_path, rows, design_name="final_scenarios.csv")

    loaded = load_dataset(tmp_path, expected_n_points=5)

    assert [row.sid for row in loaded] == [1]
    assert loaded[0].split == "final_id"


def test_load_dataset_strict_rejects_index_mat_set_and_status_contract(tmp_path):
    rows = [
        {"id": 1, "split": "id_train", "config_id": 1, "event_id": 1},
        {"id": 2, "split": "id_val", "config_id": 2, "event_id": 2},
    ]
    write_strict_dataset(tmp_path, rows)
    (tmp_path / "scenario_0002.mat").unlink()
    with pytest.raises(SchemaError, match="ok index IDs.*MAT IDs"):
        load_dataset(tmp_path, expected_n_points=5)

    write_strict_dataset(tmp_path, rows)
    (tmp_path / "scenario_9999.mat").write_bytes(
        (tmp_path / "scenario_0001.mat").read_bytes()
    )
    with pytest.raises(SchemaError, match="ok index IDs.*MAT IDs"):
        load_dataset(tmp_path, expected_n_points=5)

    write_strict_dataset(tmp_path, [
        {"id": 1, "split": "id_train", "config_id": 1,
         "event_id": 1, "status": "maybe"},
    ])
    with pytest.raises(SchemaError, match="status"):
        load_dataset(tmp_path, expected_n_points=5)


def test_load_dataset_strict_rejects_bad_fail_accounting(tmp_path):
    rows = [
        {"id": 1, "split": "id_train", "config_id": 1, "event_id": 1},
        {"id": 2, "split": "id_val", "config_id": 2,
         "event_id": 2, "status": "fail"},
    ]
    write_strict_dataset(tmp_path, rows)
    index = (tmp_path / "index.csv").read_text(encoding="utf-8")
    (tmp_path / "index.csv").write_text(
        index.replace("fail,0,solver", "fail,5,"), encoding="utf-8"
    )
    with pytest.raises(SchemaError, match="failed.*n_points.*message"):
        load_dataset(tmp_path, expected_n_points=5)


def test_load_dataset_strict_requires_index_and_design_same_ids(tmp_path):
    rows = [{"id": 1, "split": "id_train", "config_id": 1, "event_id": 1}]
    write_strict_dataset(tmp_path, rows)
    with (tmp_path / "index.csv").open("a", encoding="utf-8") as handle:
        handle.write("2,id_val,2,2,fail,0,solver\n")
    with pytest.raises(SchemaError, match="design IDs.*index IDs"):
        load_dataset(tmp_path, expected_n_points=5)


def test_load_dataset_strict_requires_mat_metadata_match_design_row(tmp_path):
    rows = [{"id": 1, "split": "id_train", "config_id": 1, "event_id": 1}]
    write_strict_dataset(tmp_path, rows)
    path = tmp_path / "scenario_0001.mat"
    payload = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)
    meta = payload["meta"]
    meta.split = "id_val"
    serializable = {key: value for key, value in payload.items()
                    if not key.startswith("__")}
    _save(path, serializable)
    with pytest.raises(SchemaError, match="design split"):
        load_dataset(tmp_path, expected_n_points=5)


def test_load_dataset_strict_hashes_actual_unique_design_csv(tmp_path):
    rows = [{"id": 1, "split": "id_train", "config_id": 1, "event_id": 1}]
    write_strict_dataset(tmp_path, rows)
    assert len(load_dataset(tmp_path, expected_n_points=5)) == 1
    with (tmp_path / "scenarios.csv").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(SchemaError, match="CSV hash"):
        load_dataset(tmp_path, expected_n_points=5)

    write_strict_dataset(tmp_path, rows)
    (tmp_path / "development_scenarios.csv").write_text(
        (tmp_path / "scenarios.csv").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    with pytest.raises(SchemaError, match="exactly one design CSV"):
        load_dataset(tmp_path, expected_n_points=5)


def test_load_dataset_non_strict_is_explicit_fixture_escape_hatch(tmp_path):
    write_valid_mat(tmp_path)
    rows = load_dataset(tmp_path, expected_n_points=5, strict=False)
    assert [row.sid for row in rows] == [1]


def test_real_24_file_pilot_satisfies_frozen_schema():
    pilot = Path(__file__).resolve().parents[2] / "data" / "pilot"
    if not (pilot / "pilot_report.json").exists():
        pytest.skip("real Stage-2 pilot artifact is not present")
    rows = load_dataset(pilot)
    assert len(rows) == 24
    assert len({row.config_id for row in rows}) == 12
    assert len({row.event_id for row in rows}) == 2
    assert {len(row.t) for row in rows} == {4001}
    assert {row.soc0 for row in rows} == {60.0, 80.0, 94.0}
    assert len({row.meta["model_sha256_before"] for row in rows}) == 1
    assert len({row.meta["scenario_csv_sha256"] for row in rows}) == 1

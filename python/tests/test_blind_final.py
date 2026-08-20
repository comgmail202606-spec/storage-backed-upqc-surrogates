from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from pinn_upqc_stage2 import blind_final


LOCK_HASH = "a" * 64
MODEL_HASH = "331d022b30cd91b3264851b1fd47d5d2e61a021d3d7fe5257eeb9dc218d59b31"


def _fake_lock(stage2: Path) -> dict[str, object]:
    design = stage2 / "data" / "development" / "development_scenarios.csv"
    return {
        "schema": "stage2-method-lock-v1",
        "status": "locked",
        "artifact_sha256": LOCK_HASH,
        "stage2_root": str(stage2.resolve()),
        "data": {
            "formal_model": {"sha256": MODEL_HASH},
            "design": {
                "path": "data/development/development_scenarios.csv",
                "sha256": hashlib.sha256(design.read_bytes()).hexdigest(),
                "size_bytes": design.stat().st_size,
            },
        },
        "formal_gate": {
            "phase": "formal",
            "decision": "pass",
            "selected_nonphysical_baseline": "B3_ERM",
        },
        "policy": {
            "post_lock_rule": "one blind final test; no tuning after unblinding",
            "proposed_treatment": "M_GDRO",
            "selected_nonphysical_baseline": "B3_ERM",
        },
        "formal_runs": [
            {
                "arm": "M",
                "objective": "group_dro",
                "init_seed": seed,
                "best_checkpoint": {"sha256": f"{seed:064x}"},
            }
            for seed in (17, 41, 73, 101, 137)
        ],
    }


def _development_csv(stage2: Path) -> Path:
    path = stage2 / "data" / "development" / "development_scenarios.csv"
    path.parent.mkdir(parents=True)
    path.write_text(
        "id,split,config_id,event_id,p_scale,q_scale,zgrid_scale,soc0,cdc_scale,"
        "r_sag,t_sag,T_sag,r_int,t_int,T_int\n"
        "1,id_train,1,1,1,1,1,80,1,0.5,0.03,0.03,0,0.08,0.02\n",
        encoding="utf-8",
    )
    return path


def _install_private_test_environment(
    monkeypatch: pytest.MonkeyPatch,
    stage2: Path,
    seed_source,
    *,
    lock: dict[str, object] | None = None,
) -> None:
    (stage2 / "results").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(blind_final, "_PRODUCTION_STAGE2_ROOT", stage2)
    monkeypatch.setattr(
        blind_final,
        "_VERIFY_METHOD_LOCK",
        lambda _: lock if lock is not None else _fake_lock(stage2),
    )
    monkeypatch.setattr(blind_final, "_SEED_SOURCE", seed_source)
    monkeypatch.setattr(
        blind_final, "_READ_DEVELOPMENT", blind_final._read_development,
    )


def test_preparation_rejects_nonempty_target_before_requesting_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage2 = tmp_path / "05_stage2_ood"
    development = _development_csv(stage2)
    final_dir = stage2 / "data" / "final_test"
    final_dir.mkdir(parents=True)
    (final_dir / "old-result.mat").write_bytes(b"must not overwrite")
    requested = False

    def seed_source(_: int) -> bytes:
        nonlocal requested
        requested = True
        return b"x" * 32

    _install_private_test_environment(monkeypatch, stage2, seed_source)

    with pytest.raises(ValueError, match="empty|exists"):
        blind_final.prepare_blind_final()

    assert requested is False
    assert (final_dir / "old-result.mat").read_bytes() == b"must not overwrite"


def test_preparation_writes_one_atomic_auditable_250_scenario_design(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage2 = tmp_path / "05_stage2_ood"
    development = _development_csv(stage2)
    final_dir = stage2 / "data" / "final_test"

    _install_private_test_environment(
        monkeypatch, stage2, lambda _: bytes(range(32))
    )
    result = blind_final.prepare_blind_final()

    csv_path = final_dir / "final_scenarios.csv"
    manifest_path = final_dir / "final_design_metadata.json"
    assert result.csv_path == csv_path
    assert result.metadata_path == manifest_path
    assert sorted(path.name for path in final_dir.iterdir()) == [
        "final_design_metadata.json",
        "final_scenarios.csv",
    ]
    assert not list(final_dir.parent.glob(".final_test.*"))

    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 250
    assert list(rows[0]) == list(blind_final.CSV_COLUMNS)
    assert {row["split"] for row in rows} == {
        "final_id", "final_grid", "final_load", "final_storage", "final_compound"
    }
    assert {
        name: sum(row["split"] == name for row in rows)
        for name in sorted({row["split"] for row in rows})
    } == {
        "final_compound": 50,
        "final_grid": 50,
        "final_id": 50,
        "final_load": 50,
        "final_storage": 50,
    }
    assert len({row["id"] for row in rows}) == 250
    assert len({row["config_id"] for row in rows}) == 250
    assert len({row["event_id"] for row in rows}) == 250
    assert all(int(row["id"]) > 1 for row in rows)
    assert all(int(row["config_id"]) > 1 for row in rows)
    assert all(int(row["event_id"]) > 1 for row in rows)

    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert metadata["schema"] == "stage2-blind-final-design-v1"
    assert metadata["method_lock_sha256"] == LOCK_HASH
    assert metadata["formal_model_sha256"] == MODEL_HASH
    assert metadata["proposed_treatment"] == "M_GDRO"
    assert metadata["selected_nonphysical_baseline"] == "B3_ERM"
    assert metadata["proposed_checkpoint_sha256"] == [
        f"{seed:064x}" for seed in (17, 41, 73, 101, 137)
    ]
    assert metadata["row_count"] == 250
    assert metadata["unique_config_count"] == 250
    assert metadata["unique_event_count"] == 250
    assert metadata["scenario_csv_sha256"] == hashlib.sha256(
        csv_path.read_bytes()
    ).hexdigest()
    assert metadata["seed_source"] == "system-secure-random-after-method-lock"
    assert metadata["seed_hex"] == bytes(range(32)).hex()
    assert metadata["no_performance_filtering"] is True
    assert metadata["formal_system_voltage_v"] == 10_000
    claim = json.loads((final_dir.parent / "final_test_generation_claim.json").read_text(
        encoding="utf-8"
    ))
    seed_commit = json.loads((final_dir.parent / "final_test_seed_commit.json").read_text(
        encoding="utf-8"
    ))
    receipt = json.loads((final_dir.parent / "final_test_publish_receipt.json").read_text(
        encoding="utf-8"
    ))
    assert claim["status"] == "claimed"
    assert seed_commit["claim_id"] == claim["claim_id"]
    assert receipt["status"] == "published"
    assert receipt["method_lock_sha256"] == LOCK_HASH
    assert receipt["scenario_csv_sha256"] == metadata["scenario_csv_sha256"]


def test_fixed_seed_is_reproducible_but_production_refuses_second_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    a = blind_final.design_blind_final(seed=12345, forbidden_ids={1, 2, 3})
    b = blind_final.design_blind_final(seed=12345, forbidden_ids={1, 2, 3})
    assert a == b

    stage2 = tmp_path / "05_stage2_ood"
    development = _development_csv(stage2)
    final_dir = stage2 / "data" / "final_test"
    _install_private_test_environment(monkeypatch, stage2, lambda _: b"1" * 32)
    blind_final.prepare_blind_final()
    with pytest.raises(ValueError, match="exists|once"):
        blind_final.prepare_blind_final()


@pytest.mark.parametrize("stratum", ["id", "grid", "load", "storage", "compound"])
def test_each_registered_stratum_obeys_context_and_event_ranges(stratum: str) -> None:
    rows = [row for row in blind_final.design_blind_final(seed=77, forbidden_ids=set())
            if row["split"] == f"final_{stratum}"]
    assert len(rows) == 50
    for row in rows:
        assert 0.15 <= row["r_sag"] <= 0.90
        assert 0.025 <= row["t_sag"] <= 0.050
        assert 0.025 <= row["T_sag"] <= 0.060
        assert row["r_int"] == 0.0
        assert 0.020 <= row["T_int"] <= 0.040
        assert row["t_sag"] + row["T_sag"] + 0.010 <= row["t_int"]
        assert row["t_int"] + row["T_int"] <= 0.190
        blind_final.validate_context_row(row, stratum)


def test_design_rejects_any_development_vector_collision(monkeypatch: pytest.MonkeyPatch) -> None:
    real = blind_final._make_contexts

    def duplicate(*args, **kwargs):
        result = real(*args, **kwargs)
        result[0] = np.array([1.0, 1.0, 1.0, 80.0, 1.0])
        return result

    monkeypatch.setattr(blind_final, "_make_contexts", duplicate)
    with pytest.raises(ValueError, match="development.*context"):
        blind_final.design_blind_final(
            seed=9,
            forbidden_ids=set(),
            forbidden_contexts={(1.0, 1.0, 1.0, 80.0, 1.0)},
        )


def test_lock_root_and_production_path_are_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage2 = tmp_path / "05_stage2_ood"
    _development_csv(stage2)
    _install_private_test_environment(monkeypatch, stage2, lambda _: b"2" * 32)
    _, lock_path, development, final, claim = blind_final._production_paths()
    assert lock_path == stage2 / "results" / "method_lock.json"
    assert development == stage2 / "data" / "development" / "development_scenarios.csv"
    assert final == stage2 / "data" / "final_test"
    assert claim == stage2 / "data" / "final_test_generation_claim.json"


def test_locked_development_design_cannot_be_substituted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage2 = tmp_path / "05_stage2_ood"
    development = _development_csv(stage2)
    lock = _fake_lock(stage2)
    development.write_text(development.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    requested = False

    def seed_source(_: int) -> bytes:
        nonlocal requested
        requested = True
        return b"z" * 32

    _install_private_test_environment(
        monkeypatch, stage2, seed_source, lock=lock
    )

    with pytest.raises(ValueError, match="development.*hash|locked.*design"):
        blind_final.prepare_blind_final()
    assert requested is False


def test_existing_claim_blocks_seed_and_interrupted_attempt_stays_auditable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage2 = tmp_path / "05_stage2_ood"
    development = _development_csv(stage2)
    final_dir = stage2 / "data" / "final_test"

    _install_private_test_environment(monkeypatch, stage2, lambda _: b"q" * 32)

    monkeypatch.setattr(
        blind_final,
        "_write_csv",
        lambda *_: (_ for _ in ()).throw(OSError("injected disk failure")),
    )
    with pytest.raises(OSError, match="injected"):
        blind_final.prepare_blind_final()
    claim_path = final_dir.parent / "final_test_generation_claim.json"
    claim = json.loads(claim_path.read_text(encoding="utf-8"))
    assert claim["status"] in {"claimed", "failed"}
    seed_commit = json.loads((final_dir.parent / "final_test_seed_commit.json").read_text(
        encoding="utf-8"
    ))
    assert seed_commit["seed_hex"] == (b"q" * 32).hex()
    assert not final_dir.exists()

    requested = False
    def second_seed(_: int) -> bytes:
        nonlocal requested
        requested = True
        return b"r" * 32

    monkeypatch.setattr(blind_final, "_SEED_SOURCE", second_seed)

    # Recovery resumes the same committed seed; it never draws a replacement.
    monkeypatch.setattr(blind_final, "_write_csv", blind_final.__dict__["_write_csv"])
    with pytest.raises(OSError, match="injected"):
        blind_final.prepare_blind_final()
    assert requested is False


def test_partial_claim_write_is_removed_and_never_requests_a_design(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage2 = tmp_path / "05_stage2_ood"
    development = _development_csv(stage2)
    claim_path = stage2 / "data" / "final_test_generation_claim.json"
    claim_path.parent.mkdir(parents=True, exist_ok=True)
    claim_path.write_text("{partial", encoding="utf-8")
    requested = False

    def seed_source(_: int) -> bytes:
        nonlocal requested
        requested = True
        return b"s" * 32

    _install_private_test_environment(monkeypatch, stage2, seed_source)
    with pytest.raises(ValueError, match="claim|once"):
        blind_final.prepare_blind_final()
    assert claim_path.read_text(encoding="utf-8") == "{partial"
    assert requested is False
    assert not (stage2 / "data" / "final_test").exists()

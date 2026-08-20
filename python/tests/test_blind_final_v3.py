from __future__ import annotations

import csv
import hashlib
import json
import threading
import time
from pathlib import Path

import pytest

from pinn_upqc_stage2 import blind_final


LOCK_HASH = "a" * 64
MODEL_HASH = "331d022b30cd91b3264851b1fd47d5d2e61a021d3d7fe5257eeb9dc218d59b31"


def _development_csv(stage2: Path) -> Path:
    path = stage2 / "data" / "development" / "development_scenarios.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    specifications = (
        ("id_train", 100, 4, "id"),
        ("id_val", 25, 4, "id"),
        ("calib_id", 50, 1, "id"),
        ("calib_grid", 50, 1, "grid"),
        ("calib_load", 50, 1, "load"),
        ("calib_storage", 50, 1, "storage"),
        ("calib_compound", 50, 1, "compound"),
        ("dev_id", 40, 1, "id"),
        ("dev_grid", 40, 1, "grid"),
        ("dev_load", 40, 1, "load"),
        ("dev_storage", 40, 1, "storage"),
        ("dev_compound", 40, 1, "compound"),
    )
    rows: list[dict[str, object]] = []
    scenario_id = 1
    config_id = 1
    for split, config_count, repeats, stratum in specifications:
        for local_config in range(config_count):
            fraction = (config_id % 97 + 0.5) / 98.0
            p = 0.85 + 0.30 * fraction
            q = 1.15 - 0.30 * fraction
            grid = 0.80 + 0.40 * fraction
            soc = 70.0 + 20.0 * fraction
            cdc = 0.95 + 0.10 * fraction
            if stratum in {"load", "compound"}:
                p = 0.65 + 0.13 * fraction
                q = 1.22 + 0.13 * fraction
            if stratum in {"grid", "compound"}:
                grid = 0.55 + 0.15 * fraction
            if stratum in {"storage", "compound"}:
                soc = 55.0 + 10.0 * fraction
                cdc = 1.08 + 0.04 * fraction
            for _ in range(repeats):
                event_fraction = (scenario_id - 0.5) / 950.0
                t_sag = 0.025 + 0.010 * event_fraction
                duration = 0.025 + 0.010 * event_fraction
                t_int = t_sag + duration + 0.020
                rows.append({
                    "id": scenario_id,
                    "split": split,
                    "config_id": config_id,
                    "event_id": scenario_id,
                    "p_scale": p,
                    "q_scale": q,
                    "zgrid_scale": grid,
                    "soc0": soc,
                    "cdc_scale": cdc,
                    "r_sag": 0.15 + 0.70 * event_fraction,
                    "t_sag": t_sag,
                    "T_sag": duration,
                    "r_int": 0.0,
                    "t_int": t_int,
                    "T_int": 0.020 + 0.010 * event_fraction,
                })
                scenario_id += 1
            config_id += 1
    assert len(rows) == 950 and config_id == 576
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=blind_final.CSV_COLUMNS,
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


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


def _install(monkeypatch: pytest.MonkeyPatch, stage2: Path, seed_source) -> None:
    _development_csv(stage2)
    lock = _fake_lock(stage2)
    lock_path = stage2 / "results" / "method_lock.json"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(lock, sort_keys=True), encoding="utf-8")
    monkeypatch.setattr(blind_final, "_PRODUCTION_STAGE2_ROOT", stage2)
    monkeypatch.setattr(blind_final, "_VERIFY_METHOD_LOCK", lambda _: lock)
    monkeypatch.setattr(blind_final, "_SEED_SOURCE", seed_source)


def test_published_verification_rebuilds_every_csv_field_from_persisted_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage2 = tmp_path / "05_stage2_ood"
    _install(monkeypatch, stage2, lambda size: b"d" * size)
    blind_final.prepare_blind_final()
    final = stage2 / "data" / "final_test"
    csv_path = final / "final_scenarios.csv"
    metadata_path = final / "final_design_metadata.json"
    claim_path = stage2 / "data" / "final_test_generation_claim.json"
    rows = list(csv.DictReader(csv_path.open(newline="", encoding="utf-8")))
    rows[0]["p_scale"] = str(float(rows[0]["p_scale"]) + 0.001)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=blind_final.CSV_COLUMNS,
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["scenario_csv_sha256"] = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    metadata_path.write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")
    claim = json.loads(claim_path.read_text(encoding="utf-8"))
    claim["scenario_csv_sha256"] = metadata["scenario_csv_sha256"]
    claim["metadata_sha256"] = hashlib.sha256(metadata_path.read_bytes()).hexdigest()
    claim_path.write_text(json.dumps(claim, sort_keys=True), encoding="utf-8")

    with pytest.raises(ValueError, match="rebuild|determin|scenario|receipt|claim"):
        blind_final.verify_published_blind_final()


def test_post_claim_development_tamper_is_rejected_before_seed_draw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage2 = tmp_path / "05_stage2_ood"
    calls = 0

    def seed_source(size: int) -> bytes:
        nonlocal calls
        calls += 1
        return b"s" * size

    _install(monkeypatch, stage2, seed_source)

    def tamper() -> None:
        development = stage2 / "data" / "development" / "development_scenarios.csv"
        development.write_text(development.read_text(encoding="utf-8") + "\n",
                               encoding="utf-8")

    monkeypatch.setattr(blind_final, "_AFTER_CLAIM_PERSISTED", tamper, raising=False)
    with pytest.raises(ValueError, match="development|authorization|snapshot"):
        blind_final.prepare_blind_final()
    assert calls == 0
    assert not (stage2 / "data" / "final_test_publish_receipt.json").exists()


def test_post_claim_target_takeover_is_rejected_before_seed_draw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage2 = tmp_path / "05_stage2_ood"
    calls = 0

    def seed_source(size: int) -> bytes:
        nonlocal calls
        calls += 1
        return b"t" * size

    _install(monkeypatch, stage2, seed_source)

    def take_target() -> None:
        target = stage2 / "data" / "final_test"
        target.mkdir()
        (target / "attacker.txt").write_text("do not overwrite", encoding="utf-8")

    monkeypatch.setattr(blind_final, "_AFTER_CLAIM_PERSISTED", take_target,
                        raising=False)
    with pytest.raises(ValueError, match="target|directory|exists|takeover"):
        blind_final.prepare_blind_final()
    assert calls == 0
    assert (stage2 / "data" / "final_test" / "attacker.txt").read_text(
        encoding="utf-8") == "do not overwrite"


def test_claim_state_is_append_only_and_never_updated_in_place(tmp_path: Path) -> None:
    claim_path = tmp_path / "claim.json"
    claim = {"claim_id": "winner", "status": "claimed"}
    claim_path.write_text(json.dumps(claim), encoding="utf-8")
    before = claim_path.read_bytes()
    with pytest.raises(ValueError, match="append|immutable|update"):
        blind_final._update_claim_owned(
            claim_path, "winner", {**claim, "status": "published"}
        )
    assert claim_path.read_bytes() == before


@pytest.mark.parametrize(
    ("hook_name", "expected_final"),
    [
        ("_AFTER_CLAIM_PERSISTED", False),
        ("_AFTER_SEED_PERSISTED", False),
        ("_BEFORE_FINAL_RENAME", False),
        ("_AFTER_FINAL_RENAME", True),
    ],
)
def test_each_crash_boundary_recovers_same_claim_and_seed_without_redraw(
    hook_name: str, expected_final: bool, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage2 = tmp_path / "05_stage2_ood"
    calls = 0

    def seed_source(size: int) -> bytes:
        nonlocal calls
        calls += 1
        return b"r" * size

    _install(monkeypatch, stage2, seed_source)

    def crash() -> None:
        raise OSError(f"crash at {hook_name}")

    monkeypatch.setattr(blind_final, hook_name, crash, raising=False)
    with pytest.raises(OSError, match="crash at"):
        blind_final.prepare_blind_final()
    assert (stage2 / "data" / "final_test").exists() is expected_final
    monkeypatch.setattr(blind_final, hook_name, lambda: None, raising=False)
    prepared = blind_final.prepare_blind_final()
    assert prepared.csv_path.is_file()
    expected_calls = 1 if hook_name != "_AFTER_CLAIM_PERSISTED" else 1
    assert calls == expected_calls
    published = blind_final.verify_published_blind_final()
    assert published["status"] == "published"
    assert json.loads(
        (stage2 / "data" / "final_test_seed_commit.json").read_text(
            encoding="utf-8"
        )
    )["seed_hex"] == (b"r" * 32).hex()


def test_success_uses_three_distinct_immutable_audit_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage2 = tmp_path / "05_stage2_ood"
    _install(monkeypatch, stage2, lambda size: b"a" * size)
    blind_final.prepare_blind_final()
    claim = json.loads((stage2 / "data" / "final_test_generation_claim.json").read_text(
        encoding="utf-8"
    ))
    seed = json.loads((stage2 / "data" / "final_test_seed_commit.json").read_text(
        encoding="utf-8"
    ))
    receipt = json.loads((stage2 / "data" / "final_test_publish_receipt.json").read_text(
        encoding="utf-8"
    ))
    assert claim["status"] == "claimed"
    assert "seed_hex" not in claim and "scenario_csv_sha256" not in claim
    assert seed["claim_id"] == claim["claim_id"]
    assert receipt["claim_id"] == claim["claim_id"]
    assert receipt["status"] == "published"


def test_published_verification_rejects_changed_lock_or_development_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage2 = tmp_path / "05_stage2_ood"
    _install(monkeypatch, stage2, lambda size: b"v" * size)
    blind_final.prepare_blind_final()
    development = stage2 / "data" / "development" / "development_scenarios.csv"
    development.write_text(development.read_text(encoding="utf-8") + "\n",
                           encoding="utf-8")
    with pytest.raises(ValueError, match="development|authorization|snapshot|lock"):
        blind_final.verify_published_blind_final()


def test_pre_sim_design_verifier_rejects_any_added_simulation_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage2 = tmp_path / "05_stage2_ood"
    _install(monkeypatch, stage2, lambda size: b"b" * size)
    blind_final.prepare_blind_final()
    final = stage2 / "data" / "final_test"
    (final / "index.csv").write_text("id,status\n", encoding="utf-8")
    with pytest.raises(ValueError, match="pre-simulation|inventory"):
        blind_final.verify_published_blind_final(pre_simulation=True)


def test_post_sim_design_verifier_rejects_placeholder_mat_and_empty_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage2 = tmp_path / "05_stage2_ood"
    _install(monkeypatch, stage2, lambda size: b"c" * size)
    blind_final.prepare_blind_final()
    final = stage2 / "data" / "final_test"
    for sid in range(951, 1201):
        (final / f"scenario_{sid:04d}.mat").write_bytes(b"MAT")
    (final / "index.csv").write_text("id,status\n", encoding="utf-8")
    report = {
        "schema": "stage2-dataset-report-v1",
        "pass": True,
        "success_count": 250,
        "failure_count": 0,
        "problem_count": 0,
        "scenario_csv_sha256": hashlib.sha256(
            (final / "final_scenarios.csv").read_bytes()
        ).hexdigest(),
        "final_profile_contract": {
            "generation_claim_sha256": hashlib.sha256(
                (stage2 / "data" / "final_test_generation_claim.json").read_bytes()
            ).hexdigest(),
            "seed_commit_sha256": hashlib.sha256(
                (stage2 / "data" / "final_test_seed_commit.json").read_bytes()
            ).hexdigest(),
            "publish_receipt_sha256": hashlib.sha256(
                (stage2 / "data" / "final_test_publish_receipt.json").read_bytes()
            ).hexdigest(),
        },
    }
    (final / "final_report.json").write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="dataset|index|MAT"):
        blind_final.verify_published_blind_final(pre_simulation=False)
    (final / "notes.txt").write_text("unregistered", encoding="utf-8")
    with pytest.raises(ValueError, match="simulation inventory"):
        blind_final.verify_published_blind_final(pre_simulation=False)


def test_os_lock_prevents_seed_commit_race_and_second_draw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage2 = tmp_path / "05_stage2_ood"
    _install(monkeypatch, stage2, lambda size: b"x" * size)
    entered = threading.Event()
    release = threading.Event()
    outcomes: list[object] = []
    real_seed = blind_final._SEED_SOURCE
    calls = 0
    def held_seed(size: int) -> bytes:
        nonlocal calls
        calls += 1
        entered.set()
        assert release.wait(5)
        return real_seed(size)
    monkeypatch.setattr(blind_final, "_SEED_SOURCE", held_seed)

    def runner() -> None:
        try:
            outcomes.append(blind_final.prepare_blind_final())
        except Exception as exc:
            outcomes.append(exc)

    first = threading.Thread(target=runner)
    second = threading.Thread(target=runner)
    first.start()
    assert entered.wait(5)
    second.start()
    second.join(timeout=5)
    release.set()
    first.join(timeout=10)
    assert not first.is_alive() and not second.is_alive()
    assert sum(isinstance(item, blind_final.PreparedBlindFinal) for item in outcomes) == 1
    assert sum(isinstance(item, ValueError) for item in outcomes) == 1
    assert calls == 1
    assert (stage2 / "data" / "final_test_seed_commit.json").is_file()

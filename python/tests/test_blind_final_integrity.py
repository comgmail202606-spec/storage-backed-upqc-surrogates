from __future__ import annotations

import hashlib
import inspect
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from pinn_upqc_stage2 import blind_final


LOCK_HASH = "a" * 64
MODEL_HASH = "331d022b30cd91b3264851b1fd47d5d2e61a021d3d7fe5257eeb9dc218d59b31"


def _development_csv(stage2: Path) -> Path:
    path = stage2 / "data" / "development" / "development_scenarios.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "id,split,config_id,event_id,p_scale,q_scale,zgrid_scale,soc0,cdc_scale,"
        "r_sag,t_sag,T_sag,r_int,t_int,T_int\n"
        "1,id_train,1,1,1,1,1,80,1,0.5,0.03,0.03,0,0.08,0.02\n",
        encoding="utf-8",
    )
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


def _install_private_test_environment(
    monkeypatch: pytest.MonkeyPatch,
    stage2: Path,
    seed_source,
) -> None:
    _development_csv(stage2)
    (stage2 / "results").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(blind_final, "_PRODUCTION_STAGE2_ROOT", stage2, raising=False)
    monkeypatch.setattr(
        blind_final,
        "_VERIFY_METHOD_LOCK",
        lambda path: _fake_lock(stage2),
        raising=False,
    )
    monkeypatch.setattr(blind_final, "_SEED_SOURCE", seed_source, raising=False)
    monkeypatch.setattr(
        blind_final, "_READ_DEVELOPMENT", blind_final._read_development,
        raising=False,
    )


def test_production_entrypoint_accepts_no_trusted_paths_or_callbacks() -> None:
    assert list(inspect.signature(blind_final.prepare_blind_final).parameters) == []


def test_concurrent_loser_never_draws_seed_or_changes_winner_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage2 = tmp_path / "05_stage2_ood"
    seed_entered = threading.Event()
    release_seed = threading.Event()
    calls = 0
    calls_lock = threading.Lock()

    def seed_source(size: int) -> bytes:
        nonlocal calls
        with calls_lock:
            calls += 1
        seed_entered.set()
        assert release_seed.wait(5)
        return b"w" * size

    _install_private_test_environment(monkeypatch, stage2, seed_source)
    with ThreadPoolExecutor(max_workers=2) as pool:
        winner = pool.submit(blind_final.prepare_blind_final)
        assert seed_entered.wait(5)
        loser = pool.submit(blind_final.prepare_blind_final)
        with pytest.raises(ValueError, match="claim|one-shot|once"):
            loser.result(timeout=5)
        release_seed.set()
        winner.result(timeout=10)

    claim_path = stage2 / "data" / "final_test_generation_claim.json"
    claim = json.loads(claim_path.read_text(encoding="utf-8"))
    assert calls == 1
    assert claim["status"] == "claimed"
    assert json.loads((stage2 / "data" / "final_test_publish_receipt.json").read_text(
        encoding="utf-8"
    ))["status"] == "published"
    assert isinstance(claim["claim_id"], str) and len(claim["claim_id"]) >= 32


def test_true_claim_race_has_one_winner_and_one_seed_draw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage2 = tmp_path / "05_stage2_ood"
    calls = 0
    calls_lock = threading.Lock()

    def seed_source(size: int) -> bytes:
        nonlocal calls
        with calls_lock:
            calls += 1
        return b"c" * size

    _install_private_test_environment(monkeypatch, stage2, seed_source)
    real_authorization = blind_final._authorization_state
    both_authorized = threading.Barrier(2)

    def race_authorization():
        state = real_authorization()
        both_authorized.wait(timeout=5)
        return state

    monkeypatch.setattr(blind_final, "_authorization_state", race_authorization)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(blind_final.prepare_blind_final) for _ in range(2)]
        outcomes: list[object] = []
        for future in futures:
            try:
                outcomes.append(future.result(timeout=10))
            except Exception as exc:  # inspect both concurrent outcomes below
                outcomes.append(exc)

    assert sum(isinstance(item, blind_final.PreparedBlindFinal) for item in outcomes) == 1
    losers = [item for item in outcomes if isinstance(item, Exception)]
    assert len(losers) == 1
    assert "claim" in str(losers[0]).lower()
    assert calls == 1
    claim = json.loads(
        (stage2 / "data" / "final_test_generation_claim.json").read_text(
            encoding="utf-8"
        )
    )
    assert claim["status"] == "claimed"
    assert json.loads((stage2 / "data" / "final_test_publish_receipt.json").read_text(
        encoding="utf-8"
    ))["status"] == "published"


def test_failure_after_seed_persistence_is_auditable_and_never_redraws_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage2 = tmp_path / "05_stage2_ood"
    calls = 0

    def seed_source(size: int) -> bytes:
        nonlocal calls
        calls += 1
        return b"s" * size

    _install_private_test_environment(monkeypatch, stage2, seed_source)

    def fail_after_seed() -> None:
        raise OSError("injected failure after durable seed")

    monkeypatch.setattr(
        blind_final, "_AFTER_SEED_PERSISTED", fail_after_seed, raising=False
    )
    with pytest.raises(OSError, match="durable seed"):
        blind_final.prepare_blind_final()

    claim_path = stage2 / "data" / "final_test_generation_claim.json"
    claim = json.loads(claim_path.read_text(encoding="utf-8"))
    assert claim["status"] == "claimed"
    assert json.loads((stage2 / "data" / "final_test_seed_commit.json").read_text(
        encoding="utf-8"
    ))["seed_hex"] == (b"s" * 32).hex()
    assert not (stage2 / "data" / "final_test").exists()

    monkeypatch.setattr(blind_final, "_AFTER_SEED_PERSISTED", lambda: None)
    blind_final.prepare_blind_final()
    assert calls == 1


def test_owner_only_claim_update_cannot_overwrite_another_claim(
    tmp_path: Path,
) -> None:
    claim_path = tmp_path / "claim.json"
    original = {
        "schema": "stage2-blind-final-generation-claim-v1",
        "claim_id": "winner",
        "status": "claimed",
    }
    claim_path.write_text(json.dumps(original), encoding="utf-8")
    before = claim_path.read_bytes()

    with pytest.raises(ValueError, match="immutable|append"):
        blind_final._update_claim_owned(
            claim_path, "loser", {**original, "claim_id": "loser", "status": "failed"}
        )

    assert claim_path.read_bytes() == before


def test_generation_authorization_and_published_verification_are_disjoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage2 = tmp_path / "05_stage2_ood"
    _install_private_test_environment(monkeypatch, stage2, lambda size: b"p" * size)
    authorization = blind_final.authorize_blind_final_generation()
    assert authorization["may_generate_blind_final_once"] is True

    blind_final.prepare_blind_final()
    with pytest.raises(ValueError, match="exists|claim|one-shot|once"):
        blind_final.authorize_blind_final_generation()
    published = blind_final.verify_published_blind_final()
    assert published["status"] == "published"


def test_reparse_component_is_rejected_before_claim_or_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage2 = tmp_path / "05_stage2_ood"
    calls = 0

    def seed_source(size: int) -> bytes:
        nonlocal calls
        calls += 1
        return b"r" * size

    _install_private_test_environment(monkeypatch, stage2, seed_source)
    monkeypatch.setattr(
        blind_final,
        "_path_component_is_reparse",
        lambda path: path.name == "data",
        raising=False,
    )
    with pytest.raises(ValueError, match="reparse|symlink"):
        blind_final.prepare_blind_final()
    assert calls == 0
    assert not (stage2 / "data" / "final_test_generation_claim.json").exists()

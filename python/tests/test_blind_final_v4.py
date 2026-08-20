from __future__ import annotations

import ast
import hashlib
import inspect
import json
import os
import subprocess
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import pytest

from pinn_upqc_stage2 import blind_final


def _utc(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    assert result.tzinfo is not None and result.utcoffset() == timezone.utc.utcoffset(result)
    return result


def test_recovery_is_os_lock_based_and_has_no_process_local_claim_escape() -> None:
    source = inspect.getsource(blind_final.prepare_blind_final)
    assert "_recoverable_claims" not in source
    tree = ast.parse(source)
    assert not any(
        isinstance(node, ast.ExceptHandler) and node.type is not None
        and isinstance(node.type, ast.Name) and node.type.id == "Exception"
        for node in ast.walk(tree)
    )
    assert hasattr(blind_final, "_exclusive_run_lock")


def test_three_record_hash_chain_and_timestamps_are_exact(
    prepared_blind_final: tuple[Path, object],
) -> None:
    stage2, _ = prepared_blind_final
    data = stage2 / "data"
    claim_path = data / "final_test_generation_claim.json"
    seed_path = data / "final_test_seed_commit.json"
    receipt_path = data / "final_test_publish_receipt.json"
    claim = json.loads(claim_path.read_text(encoding="utf-8"))
    seed = json.loads(seed_path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    claim_hash = hashlib.sha256(claim_path.read_bytes()).hexdigest()
    seed_hash = hashlib.sha256(seed_path.read_bytes()).hexdigest()
    assert seed["generation_claim_sha256"] == claim_hash
    assert receipt["generation_claim_sha256"] == claim_hash
    assert receipt["seed_commit_sha256"] == seed_hash
    assert _utc(claim["claimed_utc"]) <= _utc(seed["committed_utc"]) <= _utc(
        receipt["published_utc"]
    )


def test_post_simulation_does_not_accept_placeholder_mat_and_empty_index(
    prepared_blind_final: tuple[Path, object],
) -> None:
    stage2, _ = prepared_blind_final
    final = stage2 / "data" / "final_test"
    for sid in range(951, 1201):
        (final / f"scenario_{sid:04d}.mat").write_bytes(b"MAT")
    (final / "index.csv").write_text("id,status\n", encoding="utf-8")
    (final / "final_report.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises((ValueError, OSError), match="MAT|index|dataset|report|inventory"):
        blind_final.verify_published_blind_final(pre_simulation=False)


def test_publish_directory_is_noreplace_when_target_appears(
    private_blind_environment: tuple[Path, object], monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage2, _ = private_blind_environment
    target = stage2 / "data" / "final_test"

    def takeover() -> None:
        target.mkdir()
        (target / "attacker.txt").write_text("owned", encoding="utf-8")

    monkeypatch.setattr(blind_final, "_BEFORE_FINAL_RENAME", takeover)
    with pytest.raises((FileExistsError, ValueError), match="target|publish|exists|claimed"):
        blind_final.prepare_blind_final()
    assert (target / "attacker.txt").read_text(encoding="utf-8") == "owned"


def test_subprocess_crash_releases_lock_and_reuses_committed_seed(
    private_blind_environment: tuple[Path, object],
) -> None:
    stage2, _ = private_blind_environment
    package = Path(blind_final.__file__).resolve().parents[1]
    marker = stage2 / "seed_calls.txt"
    script = textwrap.dedent(
        f"""
        import json, os, sys
        from pathlib import Path
        sys.path.insert(0, {str(package)!r})
        from pinn_upqc_stage2 import blind_final as b
        root=Path({str(stage2)!r})
        lock=json.loads((root/'results/method_lock.json').read_text())
        b._PRODUCTION_STAGE2_ROOT=root
        b._VERIFY_METHOD_LOCK=lambda _: lock
        b._READ_DEVELOPMENT=b._read_development
        def seed(n):
            with (root/'seed_calls.txt').open('a') as h: h.write('draw\\n')
            return b'k'*n
        b._SEED_SOURCE=seed
        b._AFTER_SEED_PERSISTED=lambda: os._exit(91)
        b.prepare_blind_final()
        """
    )
    crashed = subprocess.run([sys.executable, "-c", script], check=False)
    assert crashed.returncode == 91
    assert marker.read_text(encoding="utf-8").splitlines() == ["draw"]
    # A fresh process can recover because the kernel released the crashed lock.
    recovery = script.replace(
        "b._AFTER_SEED_PERSISTED=lambda: os._exit(91)",
        "b._AFTER_SEED_PERSISTED=lambda: None",
    )
    completed = subprocess.run([sys.executable, "-c", recovery], check=False)
    assert completed.returncode == 0
    assert marker.read_text(encoding="utf-8").splitlines() == ["draw"]


def test_two_real_processes_have_one_active_winner_and_one_seed_draw(
    private_blind_environment: tuple[Path, object],
) -> None:
    stage2, _ = private_blind_environment
    package = Path(blind_final.__file__).resolve().parents[1]
    marker = stage2 / "seed_calls.txt"
    release = stage2 / "release.txt"
    script = textwrap.dedent(
        f"""
        import json, sys, time
        from pathlib import Path
        sys.path.insert(0, {str(package)!r})
        from pinn_upqc_stage2 import blind_final as b
        root=Path({str(stage2)!r}); lock=json.loads((root/'results/method_lock.json').read_text())
        b._PRODUCTION_STAGE2_ROOT=root; b._VERIFY_METHOD_LOCK=lambda _: lock
        b._READ_DEVELOPMENT=b._read_development
        def seed(n):
            with (root/'seed_calls.txt').open('a') as h: h.write('draw\\n')
            while not (root/'release.txt').exists(): time.sleep(.01)
            return b'z'*n
        b._SEED_SOURCE=seed
        try: b.prepare_blind_final()
        except ValueError: raise SystemExit(42)
        """
    )
    first = subprocess.Popen([sys.executable, "-c", script])
    for _ in range(500):
        if marker.exists():
            break
        import time
        time.sleep(.01)
    assert marker.exists()
    second = subprocess.run([sys.executable, "-c", script], check=False, timeout=10)
    release.write_text("go", encoding="utf-8")
    assert first.wait(timeout=15) == 0
    assert second.returncode == 42
    assert marker.read_text(encoding="utf-8").splitlines() == ["draw"]


@pytest.fixture
def private_blind_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, object]:
    # The private helper deliberately opts into a one-row development fixture;
    # the production public path never contains a reduced-design exception.
    from test_blind_final import _development_csv, _fake_lock

    stage2 = tmp_path / "05_stage2_ood"
    _development_csv(stage2)
    lock = _fake_lock(stage2)
    lock_path = stage2 / "results" / "method_lock.json"
    lock_path.parent.mkdir(parents=True)
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    monkeypatch.setattr(blind_final, "_PRODUCTION_STAGE2_ROOT", stage2)
    monkeypatch.setattr(blind_final, "_VERIFY_METHOD_LOCK", lambda _: lock)
    monkeypatch.setattr(blind_final, "_SEED_SOURCE", lambda size: b"v" * size)
    monkeypatch.setattr(
        blind_final, "_READ_DEVELOPMENT", blind_final._read_development,
        raising=False,
    )
    return stage2, lock


@pytest.fixture
def prepared_blind_final(private_blind_environment):
    stage2, lock = private_blind_environment
    blind_final.prepare_blind_final()
    return stage2, lock

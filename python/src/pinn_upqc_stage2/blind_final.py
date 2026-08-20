"""One-shot, post-lock design for the Stage-2 blind final simulation set.

This module prepares inputs only.  It never launches MATLAB, reads outcomes,
or filters scenarios.  Production randomness is requested only after the
method lock, development design and empty target have all been authenticated.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import secrets
import shutil
import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .data import load_dataset
from .lock import verify_method_lock


CSV_COLUMNS = (
    "id", "split", "config_id", "event_id",
    "p_scale", "q_scale", "zgrid_scale", "soc0", "cdc_scale",
    "r_sag", "t_sag", "T_sag", "r_int", "t_int", "T_int",
)
STRATA = ("id", "grid", "load", "storage", "compound")
FINAL_COUNT_PER_STRATUM = 50
FINAL_ROW_COUNT = 250
FORMAL_MODEL_SHA256 = (
    "331d022b30cd91b3264851b1fd47d5d2e61a021d3d7fe5257eeb9dc218d59b31"
)

# Production entrypoints deliberately take no paths, verifier callbacks or
# trusted payloads.  Tests may replace these private bindings only.
_PRODUCTION_STAGE2_ROOT = Path(__file__).resolve().parents[3]
_VERIFY_METHOD_LOCK = verify_method_lock
_READ_DEVELOPMENT = None
_SEED_SOURCE: Callable[[int], bytes] = secrets.token_bytes
_AFTER_CLAIM_PERSISTED: Callable[[], None] = lambda: None
_AFTER_SEED_PERSISTED: Callable[[], None] = lambda: None
_BEFORE_FINAL_RENAME: Callable[[], None] = lambda: None
_AFTER_FINAL_RENAME: Callable[[], None] = lambda: None

CLAIM_SCHEMA = "stage2-blind-final-generation-claim-v1"
SEED_COMMIT_SCHEMA = "stage2-blind-final-seed-commit-v1"
PUBLISH_RECEIPT_SCHEMA = "stage2-blind-final-publish-receipt-v1"
METADATA_SCHEMA = "stage2-blind-final-design-v1"
DESIGN_ALGORITHM = "numpy-pcg64-lhs-independent-context-event-v1"
RUN_LOCK_NAME = ".final_test_generation.lock"


@dataclass(frozen=True)
class PreparedBlindFinal:
    csv_path: Path
    metadata_path: Path
    csv_sha256: str
    method_lock_sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest(value: object, field: str) -> str:
    token = str(value).strip().lower()
    if len(token) != 64 or any(char not in "0123456789abcdef" for char in token):
        raise ValueError(f"{field} must be a SHA-256 digest")
    return token


def _lhs(generator: np.random.Generator, n: int, dimensions: int) -> np.ndarray:
    result = np.empty((n, dimensions), dtype=np.float64)
    for column in range(dimensions):
        permutation = generator.permutation(n)
        result[:, column] = (permutation + generator.random(n)) / n
    return result


def _outer(values: np.ndarray, low: tuple[float, float],
           high: tuple[float, float]) -> np.ndarray:
    answer = np.empty_like(values)
    lower = values < 0.5
    answer[lower] = low[0] + values[lower] * 2.0 * (low[1] - low[0])
    answer[~lower] = high[0] + (values[~lower] - 0.5) * 2.0 * (
        high[1] - high[0]
    )
    return answer


def _make_contexts(generator: np.random.Generator, n: int,
                   stratum: str) -> np.ndarray:
    values = _lhs(generator, n, 5)
    low = np.asarray((0.85, 0.85, 0.80, 70.0, 0.95))
    high = np.asarray((1.15, 1.15, 1.20, 90.0, 1.05))
    contexts = low + values * (high - low)
    if stratum in {"load", "compound"}:
        contexts[:, 0] = _outer(values[:, 0], (0.65, 0.78), (1.22, 1.35))
        contexts[:, 1] = _outer(values[:, 1], (0.65, 0.78), (1.22, 1.35))
    if stratum in {"grid", "compound"}:
        contexts[:, 2] = _outer(values[:, 2], (0.55, 0.70), (1.50, 1.80))
    if stratum in {"storage", "compound"}:
        contexts[:, 3] = _outer(values[:, 3], (55.0, 65.0), (92.0, 95.0))
        contexts[:, 4] = _outer(values[:, 4], (0.88, 0.92), (1.08, 1.12))
    return contexts


def _make_events(generator: np.random.Generator, n: int) -> np.ndarray:
    values = _lhs(generator, n, 5)
    r_sag = 0.15 + 0.75 * values[:, 0]
    t_sag = 0.025 + 0.025 * values[:, 1]
    duration_sag = 0.025 + 0.035 * values[:, 2]
    duration_interruption = 0.020 + 0.020 * values[:, 3]
    maximum_gap = 0.190 - (
        t_sag + duration_sag + duration_interruption
    )
    gap = 0.010 + values[:, 4] * (maximum_gap - 0.010)
    t_interruption = t_sag + duration_sag + gap
    return np.column_stack((
        r_sag,
        t_sag,
        duration_sag,
        np.zeros(n, dtype=np.float64),
        t_interruption,
        duration_interruption,
    ))


def _inside(value: float, low: float, high: float) -> bool:
    return low <= float(value) <= high


def _in_outer(value: float, low: tuple[float, float],
              high: tuple[float, float]) -> bool:
    return _inside(value, *low) or _inside(value, *high)


def validate_context_row(row: Mapping[str, object], stratum: str) -> None:
    """Check the registered five-context support for one final scenario."""
    if stratum not in STRATA:
        raise ValueError("unknown blind-final stratum")
    p, q, grid, soc, cdc = (
        float(row["p_scale"]), float(row["q_scale"]),
        float(row["zgrid_scale"]), float(row["soc0"]),
        float(row["cdc_scale"]),
    )
    load_ood = _in_outer(p, (0.65, 0.78), (1.22, 1.35)) and _in_outer(
        q, (0.65, 0.78), (1.22, 1.35)
    )
    grid_ood = _in_outer(grid, (0.55, 0.70), (1.50, 1.80))
    storage_ood = _in_outer(soc, (55.0, 65.0), (92.0, 95.0)) and _in_outer(
        cdc, (0.88, 0.92), (1.08, 1.12)
    )
    load_id = _inside(p, 0.85, 1.15) and _inside(q, 0.85, 1.15)
    grid_id = _inside(grid, 0.80, 1.20)
    storage_id = _inside(soc, 70.0, 90.0) and _inside(cdc, 0.95, 1.05)
    expected = {
        "id": load_id and grid_id and storage_id,
        "grid": load_id and grid_ood and storage_id,
        "load": load_ood and grid_id and storage_id,
        "storage": load_id and grid_id and storage_ood,
        "compound": load_ood and grid_ood and storage_ood,
    }[stratum]
    if not expected:
        raise ValueError(f"context row violates the registered {stratum} range")


def _tuple(values: Iterable[object]) -> tuple[float, ...]:
    return tuple(float(value) for value in values)


def design_blind_final(
    *,
    seed: int,
    forbidden_ids: set[int],
    forbidden_contexts: set[tuple[float, ...]] | None = None,
    forbidden_events: set[tuple[float, ...]] | None = None,
) -> list[dict[str, object]]:
    """Create the result-independent 250-row design from an already drawn seed."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    forbidden_contexts = forbidden_contexts or set()
    forbidden_events = forbidden_events or set()
    generator = np.random.default_rng(int(seed))
    maximum_forbidden = max(forbidden_ids, default=0)
    first_id = maximum_forbidden + 1
    rows: list[dict[str, object]] = []
    for stratum_index, stratum in enumerate(STRATA):
        contexts = _make_contexts(generator, FINAL_COUNT_PER_STRATUM, stratum)
        events = _make_events(generator, FINAL_COUNT_PER_STRATUM)
        for local_index, (context, event) in enumerate(
            zip(contexts, events, strict=True)
        ):
            offset = stratum_index * FINAL_COUNT_PER_STRATUM + local_index
            identity = first_id + offset
            context_key = _tuple(context)
            event_key = _tuple(event)
            if context_key in forbidden_contexts:
                raise ValueError("blind-final context collides with development context")
            if event_key in forbidden_events:
                raise ValueError("blind-final event collides with development event")
            row: dict[str, object] = {
                "id": identity,
                "split": f"final_{stratum}",
                "config_id": identity,
                "event_id": identity,
                **dict(zip(CSV_COLUMNS[4:9], context, strict=True)),
                **dict(zip(CSV_COLUMNS[9:], event, strict=True)),
            }
            validate_context_row(row, stratum)
            rows.append(row)
    if len(rows) != FINAL_ROW_COUNT:
        raise RuntimeError("internal blind-final row-count error")
    if any(len({int(row[key]) for row in rows}) != FINAL_ROW_COUNT
           for key in ("id", "config_id", "event_id")):
        raise RuntimeError("blind-final identities are not unique")
    if len({_tuple(row[key] for key in CSV_COLUMNS[4:9]) for row in rows}) \
            != FINAL_ROW_COUNT:
        raise RuntimeError("blind-final context vectors are not unique")
    if len({_tuple(row[key] for key in CSV_COLUMNS[9:]) for row in rows}) \
            != FINAL_ROW_COUNT:
        raise RuntimeError("blind-final event vectors are not unique")
    return rows


def _read_development(path: Path) -> tuple[set[int], set[tuple[float, ...]],
                                           set[tuple[float, ...]]]:
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != list(CSV_COLUMNS):
                raise ValueError("development design must use the exact 15-column schema")
            rows = list(reader)
    except OSError as exc:
        raise ValueError("development design is missing or unreadable") from exc
    if not rows:
        raise ValueError("development design must not be empty")
    ids = {
        int(row[field]) for row in rows for field in ("id", "config_id", "event_id")
    }
    contexts = {
        _tuple(row[field] for field in CSV_COLUMNS[4:9]) for row in rows
    }
    events = {_tuple(row[field] for field in CSV_COLUMNS[9:]) for row in rows}
    return ids, contexts, events


def _read_development_strict(
    path: Path,
) -> tuple[set[int], set[tuple[float, ...]], set[tuple[float, ...]]]:
    """Parse and authenticate the fixed 950-row development design contract."""
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != list(CSV_COLUMNS):
                raise ValueError("development design must use the exact 15-column schema")
            rows = list(reader)
    except OSError as exc:
        raise ValueError("development design is missing or unreadable") from exc
    if len(rows) != 950:
        raise ValueError("development design must contain exactly 950 rows")
    expected = {
        "id_train": 400, "id_val": 100,
        "calib_id": 50, "calib_grid": 50, "calib_load": 50,
        "calib_storage": 50, "calib_compound": 50,
        "dev_id": 40, "dev_grid": 40, "dev_load": 40,
        "dev_storage": 40, "dev_compound": 40,
    }
    actual = {name: 0 for name in expected}
    for row in rows:
        split = row.get("split", "")
        if split not in actual:
            raise ValueError("development design contains an unregistered split")
        actual[split] += 1
    if actual != expected:
        raise ValueError("development split counts differ from the registered design")
    parsed: list[tuple[int, int, int, tuple[float, ...], tuple[float, ...]]] = []
    for row in rows:
        try:
            ids = tuple(int(row[field]) for field in ("id", "config_id", "event_id"))
            numeric = tuple(float(row[field]) for field in CSV_COLUMNS[4:])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("development design contains an invalid numeric field") from exc
        if min(ids) < 1 or any(not math.isfinite(value) for value in numeric):
            raise ValueError("development design contains invalid identities or values")
        parsed.append((ids[0], ids[1], ids[2], numeric[:5], numeric[5:]))
    if len({item[0] for item in parsed}) != len(parsed):
        raise ValueError("development scenario identities must be unique")
    if len({item[2] for item in parsed}) != len(parsed):
        raise ValueError("development event identities must be unique")
    if len({item[4] for item in parsed}) != len(parsed):
        raise ValueError("development event vectors must be unique")
    if len({item[1] for item in parsed}) != 575:
        raise ValueError("development design must contain 575 independent configs")
    return (
        {value for item in parsed for value in item[:3]},
        {item[3] for item in parsed},
        {item[4] for item in parsed},
    )


def _development_vectors(
    path: Path,
) -> tuple[set[int], set[tuple[float, ...]], set[tuple[float, ...]]]:
    reader = _READ_DEVELOPMENT or _read_development_strict
    return reader(path)


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in CSV_COLUMNS})
        handle.flush()
        os.fsync(handle.fileno())


def _write_json(path: Path, payload: Mapping[str, object], *, exclusive: bool = False) -> None:
    mode = "xb" if exclusive else "wb"
    with path.open(mode) as handle:
        handle.write(json.dumps(
            payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False,
        ).encode("utf-8") + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    """Best-effort parent durability; Windows does not expose directory fsync."""
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_json_create(path: Path, payload: Mapping[str, object]) -> None:
    """Durably publish one canonical JSON record without replacing a winner."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        _write_json(temporary, payload, exclusive=True)
        try:
            os.link(temporary, path)
        except FileExistsError:
            raise
        except OSError:
            # Windows hard links are supported on the production NTFS volume.
            # Refuse weaker replacement semantics on filesystems without them.
            if path.exists():
                raise FileExistsError(path)
            raise
        _fsync_directory(path.parent)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


@contextmanager
def _exclusive_run_lock(stage2: Path):
    """Hold a non-blocking OS lock for the complete generation/recovery flow."""
    path = stage2 / "data" / RUN_LOCK_NAME
    _assert_safe_path(path, stage2)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            try:
                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"0")
                    handle.flush()
                    os.fsync(handle.fileno())
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise ValueError(
                    "blind-final one-shot claim is active in another process"
                ) from exc
        else:
            import fcntl
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise ValueError(
                    "blind-final one-shot claim is active in another process"
                ) from exc
        yield
    finally:
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        handle.close()


def _validate_lock(
    lock: Mapping[str, Any], stage2: Path, development: Path,
) -> tuple[str, str, str, str, list[str]]:
    if lock.get("schema") != "stage2-method-lock-v1" or lock.get("status") != "locked":
        raise ValueError("blind final requires a valid locked method artifact")
    try:
        lock_root = Path(str(lock["stage2_root"])).resolve()
        formal_gate = lock["formal_gate"]
        data = lock["data"]
        model = data["formal_model"]
        locked_design = data["design"]
        policy = lock["policy"]
        formal_runs = lock["formal_runs"]
    except (KeyError, TypeError) as exc:
        raise ValueError("method lock is missing blind-final authorization evidence") from exc
    if lock_root != stage2.resolve():
        raise ValueError("method lock Stage-2 root does not match production target")
    if not isinstance(formal_gate, Mapping) or formal_gate.get("phase") != "formal" \
            or formal_gate.get("decision") != "pass":
        raise ValueError("blind final requires a passing formal gate")
    if not isinstance(model, Mapping):
        raise ValueError("method lock formal model record is missing")
    model_hash = _digest(model.get("sha256"), "formal model sha256")
    if model_hash != FORMAL_MODEL_SHA256:
        raise ValueError("method lock does not retain the formal 10 kV model hash")
    if not isinstance(locked_design, Mapping) or _sha256(development) != _digest(
        locked_design.get("sha256"), "locked development design sha256"
    ):
        raise ValueError("development design hash differs from the locked design")
    if not isinstance(policy, Mapping):
        raise ValueError("method lock policy is missing")
    proposed = str(policy.get("proposed_treatment", ""))
    baseline = str(policy.get("selected_nonphysical_baseline", ""))
    if proposed != "M_GDRO" or baseline not in {"B3_ERM", "B4_ERM"}:
        raise ValueError("locked proposed treatment or selected baseline is invalid")
    if formal_gate.get("selected_nonphysical_baseline") != baseline:
        raise ValueError("selected baseline differs between lock policy and formal evidence")
    proposed_checkpoints: list[tuple[int, str]] = []
    if not isinstance(formal_runs, list):
        raise ValueError("method lock formal run inventory is missing")
    for run in formal_runs:
        if isinstance(run, Mapping) and run.get("arm") == "M" \
                and run.get("objective") == "group_dro":
            checkpoint = run.get("best_checkpoint")
            if not isinstance(checkpoint, Mapping):
                raise ValueError("proposed checkpoint inventory is incomplete")
            proposed_checkpoints.append((
                int(run.get("init_seed")),
                _digest(checkpoint.get("sha256"), "proposed checkpoint sha256"),
            ))
    proposed_checkpoints.sort()
    if [seed for seed, _ in proposed_checkpoints] != [17, 41, 73, 101, 137]:
        raise ValueError("locked proposed ensemble must contain five registered seeds")
    return (
        _digest(lock.get("artifact_sha256"), "method lock sha256"),
        model_hash,
        proposed,
        baseline,
        [digest for _, digest in proposed_checkpoints],
    )


def _path_component_is_reparse(path: Path) -> bool:
    """Return whether an existing component redirects filesystem traversal."""
    if path.is_symlink():
        return True
    try:
        attributes = path.lstat().st_file_attributes
    except (AttributeError, OSError):
        return False
    return bool(attributes & 0x400)  # FILE_ATTRIBUTE_REPARSE_POINT


def _assert_safe_path(path: Path, root: Path) -> None:
    """Reject path redirection in every existing component and root escape."""
    raw_path = Path(os.path.abspath(path))
    raw_root = Path(os.path.abspath(root))
    try:
        raw_path.relative_to(raw_root)
    except ValueError as exc:
        raise ValueError("blind-final path escapes the fixed Stage-2 root") from exc
    current = Path(raw_path.anchor)
    for component in raw_path.parts[1:]:
        current = current / component
        if current.exists() or current.is_symlink():
            if _path_component_is_reparse(current):
                raise ValueError("blind-final path contains a symlink or reparse point")


def _production_paths() -> tuple[Path, Path, Path, Path, Path]:
    stage2 = Path(os.path.abspath(_PRODUCTION_STAGE2_ROOT))
    lock_path = stage2 / "results" / "method_lock.json"
    development = stage2 / "data" / "development" / "development_scenarios.csv"
    final = stage2 / "data" / "final_test"
    claim_path = stage2 / "data" / "final_test_generation_claim.json"
    for path in (stage2, lock_path, development, final, claim_path):
        _assert_safe_path(path, stage2)
    return stage2, lock_path, development, final, claim_path


def _audit_paths(stage2: Path) -> tuple[Path, Path, Path]:
    data = stage2 / "data"
    paths = (
        data / "final_test_generation_claim.json",
        data / "final_test_seed_commit.json",
        data / "final_test_publish_receipt.json",
    )
    for path in paths:
        _assert_safe_path(path, stage2)
    return paths


def _acquire_claim(path: Path, claim: Mapping[str, object]) -> None:
    """Acquire a complete, durable claim without exposing partial canonical JSON."""
    try:
        _atomic_json_create(path, claim)
    except FileExistsError as exc:
        raise ValueError("blind-final one-shot claim already exists") from exc


def _update_claim_owned(
    path: Path, claim_id: str, payload: Mapping[str, object],
) -> None:
    """Reject claim mutation: production audit state is append-only."""
    del path, claim_id, payload
    raise ValueError("generation claim is immutable; append a seed commit or receipt")


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is missing, corrupt, or unreadable") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _capture_authorization(
    stage2: Path, lock_path: Path, development: Path,
) -> tuple[dict[str, Any], dict[str, object], tuple[
    set[int], set[tuple[float, ...]], set[tuple[float, ...]],
]]:
    lock = _VERIFY_METHOD_LOCK(lock_path)
    lock_hash, model_hash, proposed, baseline, checkpoints = _validate_lock(
        lock, stage2, development
    )
    forbidden = _development_vectors(development)
    snapshot: dict[str, object] = {
        "method_lock_artifact_sha256": lock_hash,
        "method_lock_file_sha256": _sha256(lock_path) if lock_path.is_file() else lock_hash,
        "development_design_sha256": _sha256(development),
        "development_design_size_bytes": development.stat().st_size,
        "formal_model_sha256": model_hash,
        "proposed_treatment": proposed,
        "selected_nonphysical_baseline": baseline,
        "proposed_checkpoint_sha256": checkpoints,
        "post_lock_rule": "one blind final test; no tuning after unblinding",
        "formal_system_voltage_v": 10_000,
        "system_frequency_hz": 50,
    }
    return dict(lock), snapshot, forbidden


def _verify_snapshot(
    expected: Mapping[str, object], stage2: Path, lock_path: Path,
    development: Path,
) -> tuple[dict[str, Any], tuple[
    set[int], set[tuple[float, ...]], set[tuple[float, ...]],
]]:
    lock, actual, forbidden = _capture_authorization(stage2, lock_path, development)
    if dict(expected) != actual:
        raise ValueError("method-lock/development authorization snapshot changed")
    return lock, forbidden


def _claim_snapshot(claim: Mapping[str, Any]) -> dict[str, object]:
    snapshot = claim.get("authorization_snapshot")
    if not isinstance(snapshot, dict):
        raise ValueError("generation claim lacks its authorization snapshot")
    return dict(snapshot)


def _validate_claim(claim: Mapping[str, Any], final: Path) -> tuple[str, dict[str, object]]:
    if set(claim) != {
        "schema", "claim_id", "status", "claimed_utc", "target",
        "authorization_snapshot",
    } or claim.get("schema") != CLAIM_SCHEMA or claim.get("status") != "claimed":
        raise ValueError("generation claim schema is invalid")
    claim_id = str(claim.get("claim_id", ""))
    if len(claim_id) != 32 or any(char not in "0123456789abcdef" for char in claim_id):
        raise ValueError("generation claim identity is invalid")
    if Path(str(claim.get("target", ""))).resolve() != final.resolve():
        raise ValueError("generation claim target is invalid")
    _parse_utc(claim.get("claimed_utc"), "claimed_utc")
    return claim_id, _claim_snapshot(claim)


def _validate_seed_commit(
    payload: Mapping[str, Any], claim_id: str, snapshot: Mapping[str, object],
) -> bytes:
    if set(payload) != {
        "schema", "claim_id", "committed_utc", "seed_hex",
        "seed_source", "authorization_snapshot_sha256",
        "generation_claim_sha256",
    } or payload.get("schema") != SEED_COMMIT_SCHEMA \
            or payload.get("claim_id") != claim_id \
            or payload.get("seed_source") != "system-secure-random-after-method-lock" \
            or payload.get("authorization_snapshot_sha256") != _canonical_sha256(snapshot):
        raise ValueError("blind-final seed commit is invalid")
    _digest(payload.get("generation_claim_sha256"), "generation claim sha256")
    _parse_utc(payload.get("committed_utc"), "committed_utc")
    token = payload.get("seed_hex")
    if not isinstance(token, str) or len(token) != 64:
        raise ValueError("blind-final seed commit has an invalid seed")
    try:
        seed = bytes.fromhex(token)
    except ValueError as exc:
        raise ValueError("blind-final seed commit has an invalid seed") from exc
    if len(seed) != 32:
        raise ValueError("blind-final seed commit has an invalid seed")
    return seed


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")).hexdigest()


def _parse_utc(value: object, field: str) -> datetime:
    if not isinstance(value, str) or not value.endswith("+00:00"):
        raise ValueError(f"{field} must be an ISO-8601 UTC timestamp")
    try:
        result = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO-8601 UTC timestamp") from exc
    if result.tzinfo is None or result.utcoffset() != timezone.utc.utcoffset(result):
        raise ValueError(f"{field} must be an ISO-8601 UTC timestamp")
    return result


def _authorization_state() -> tuple[
    Path, Path, Path, dict[str, Any], str, str, str, str, list[str],
    set[int], set[tuple[float, ...]], set[tuple[float, ...]],
]:
    stage2, lock_path, development, final, claim_path = _production_paths()
    _, seed_path, receipt_path = _audit_paths(stage2)
    if final.exists():
        raise ValueError("blind-final production directory already exists")
    if claim_path.exists() or seed_path.exists() or receipt_path.exists():
        raise ValueError("blind-final one-shot claim already exists")
    lock, snapshot, forbidden = _capture_authorization(
        stage2, lock_path, development
    )
    return (
        final, claim_path, development, lock,
        str(snapshot["method_lock_artifact_sha256"]),
        str(snapshot["formal_model_sha256"]),
        str(snapshot["proposed_treatment"]),
        str(snapshot["selected_nonphysical_baseline"]),
        list(snapshot["proposed_checkpoint_sha256"]), *forbidden,
    )


def authorize_blind_final_generation() -> dict[str, object]:
    """Authorize the pre-generation state; published-state checks are separate."""
    state = _authorization_state()
    return {
        "schema": "stage2-blind-final-generation-authorization-v1",
        "method_lock_sha256": state[4],
        "may_generate_blind_final_once": True,
        "production_final_absent": True,
        "generation_claim_absent": True,
    }


def _parse_published_csv(path: Path) -> list[dict[str, object]]:
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != list(CSV_COLUMNS):
                raise ValueError("published scenario CSV schema is invalid")
            source = list(reader)
    except OSError as exc:
        raise ValueError("published scenario CSV is missing or unreadable") from exc
    if len(source) != FINAL_ROW_COUNT:
        raise ValueError("published scenario CSV must contain exactly 250 rows")
    rows: list[dict[str, object]] = []
    for raw in source:
        try:
            row: dict[str, object] = {
                "id": int(raw["id"]), "split": raw["split"],
                "config_id": int(raw["config_id"]),
                "event_id": int(raw["event_id"]),
            }
            row.update({key: float(raw[key]) for key in CSV_COLUMNS[4:]})
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("published scenario CSV has an invalid typed field") from exc
        if any(not math.isfinite(float(row[key])) for key in CSV_COLUMNS[4:]):
            raise ValueError("published scenario CSV contains a non-finite field")
        split = str(row["split"])
        if not split.startswith("final_") or split[6:] not in STRATA:
            raise ValueError("published scenario CSV has an invalid split")
        validate_context_row(row, split[6:])
        rows.append(row)
    return rows


def _rows_match_exactly(
    actual: Sequence[Mapping[str, object]], expected: Sequence[Mapping[str, object]],
) -> bool:
    if len(actual) != len(expected):
        return False
    for left, right in zip(actual, expected, strict=True):
        for key in CSV_COLUMNS:
            if key in CSV_COLUMNS[:4]:
                if left[key] != right[key]:
                    return False
            elif float(left[key]).hex() != float(right[key]).hex():
                return False
    return True


def _expected_metadata(
    *, created_utc: str, csv_hash: str, development_hash: str,
    lock_hash: str, model_hash: str, proposed: str, baseline: str,
    checkpoints: Sequence[str], seed_hex: str,
) -> dict[str, object]:
    return {
        "schema": METADATA_SCHEMA,
        "created_utc": created_utc,
        "row_count": FINAL_ROW_COUNT,
        "split_counts": {
            f"final_{stratum}": FINAL_COUNT_PER_STRATUM for stratum in STRATA
        },
        "unique_config_count": FINAL_ROW_COUNT,
        "unique_event_count": FINAL_ROW_COUNT,
        "scenario_csv_sha256": csv_hash,
        "development_design_sha256": development_hash,
        "method_lock_sha256": lock_hash,
        "formal_model_sha256": model_hash,
        "proposed_treatment": proposed,
        "selected_nonphysical_baseline": baseline,
        "proposed_checkpoint_sha256": list(checkpoints),
        "formal_system_voltage_v": 10_000,
        "system_frequency_hz": 50,
        "seed_hex": seed_hex,
        "seed_source": "system-secure-random-after-method-lock",
        "design_algorithm": DESIGN_ALGORITHM,
        "config_policy": "250 independent configs; 50 per stratum",
        "event_policy": "250 independent event IDs and vectors",
        "no_performance_filtering": True,
        "warmup_s": 2.0,
        "record_duration_s": 0.2,
        "sample_step_s": 5.0e-5,
        "matlab_contract": {
            "runner": "run_stage2_sweep(final_scenarios.csv, final_test)",
            "verifier_profile": "final",
            "required_success_count": 250,
            "required_failure_count": 0,
            "retain_engineering_noncompliance": True,
        },
    }


def _validate_receipt(
    receipt: Mapping[str, Any], *, claim_id: str, snapshot: Mapping[str, object],
    csv_path: Path, metadata_path: Path, claim_path: Path, seed_path: Path,
) -> None:
    if set(receipt) != {
        "schema", "claim_id", "status", "published_utc", "target",
        "scenario_csv_sha256", "metadata_sha256", "method_lock_sha256",
        "development_design_sha256", "formal_model_sha256",
        "proposed_treatment", "selected_nonphysical_baseline",
        "proposed_checkpoint_sha256", "post_lock_rule",
        "generation_claim_sha256", "seed_commit_sha256",
    } or receipt.get("schema") != PUBLISH_RECEIPT_SCHEMA \
            or receipt.get("claim_id") != claim_id \
            or receipt.get("status") != "published" \
            or Path(str(receipt.get("target", ""))).resolve() != csv_path.parent.resolve() \
            or receipt.get("scenario_csv_sha256") != _sha256(csv_path) \
            or receipt.get("metadata_sha256") != _sha256(metadata_path) \
            or receipt.get("generation_claim_sha256") != _sha256(claim_path) \
            or receipt.get("seed_commit_sha256") != _sha256(seed_path) \
            or receipt.get("method_lock_sha256") != snapshot["method_lock_artifact_sha256"] \
            or receipt.get("development_design_sha256") != snapshot["development_design_sha256"] \
            or receipt.get("formal_model_sha256") != snapshot["formal_model_sha256"] \
            or receipt.get("proposed_treatment") != snapshot["proposed_treatment"] \
            or receipt.get("selected_nonphysical_baseline") != snapshot["selected_nonphysical_baseline"] \
            or receipt.get("proposed_checkpoint_sha256") != snapshot["proposed_checkpoint_sha256"] \
            or receipt.get("post_lock_rule") != snapshot["post_lock_rule"]:
        raise ValueError("blind-final publish receipt is invalid or inconsistent")
    claimed = _parse_utc(
        _read_json_object(claim_path, "generation claim").get("claimed_utc"),
        "claimed_utc",
    )
    committed = _parse_utc(
        _read_json_object(seed_path, "seed commit").get("committed_utc"),
        "committed_utc",
    )
    published = _parse_utc(receipt.get("published_utc"), "published_utc")
    if not claimed <= committed <= published:
        raise ValueError("blind-final audit timestamps are out of order")


def verify_published_blind_final(*, pre_simulation: bool = True) -> dict[str, object]:
    """Rebuild and authenticate every field of an already published design."""
    stage2, lock_path, development, final, claim_path = _production_paths()
    _, seed_path, receipt_path = _audit_paths(stage2)
    if not final.is_dir():
        raise ValueError("published blind-final directory is missing")
    entries = list(final.iterdir())
    for entry in entries:
        _assert_safe_path(entry, stage2)
        if _path_component_is_reparse(entry):
            raise ValueError("blind-final inventory contains a reparse point")
        entry.lstat()
    names = {path.name for path in entries}
    design_names = {"final_scenarios.csv", "final_design_metadata.json"}
    if pre_simulation:
        if names != design_names:
            raise ValueError("pre-simulation blind-final inventory is invalid")
    else:
        expected_mat = {f"scenario_{sid:04d}.mat" for sid in range(951, 1201)}
        expected = design_names | expected_mat | {"index.csv", "final_report.json"}
        if names != expected:
            raise ValueError("post-simulation inventory is invalid")
    claim = _read_json_object(claim_path, "generation claim")
    claim_id, snapshot = _validate_claim(claim, final)
    _, forbidden = _verify_snapshot(snapshot, stage2, lock_path, development)
    seed_payload = _read_json_object(seed_path, "seed commit")
    seed_bytes = _validate_seed_commit(seed_payload, claim_id, snapshot)
    if seed_payload.get("generation_claim_sha256") != _sha256(claim_path):
        raise ValueError("seed commit is not bound to the generation claim")
    receipt = _read_json_object(receipt_path, "publish receipt")
    csv_path = final / "final_scenarios.csv"
    metadata_path = final / "final_design_metadata.json"
    _assert_safe_path(csv_path, _PRODUCTION_STAGE2_ROOT)
    _assert_safe_path(metadata_path, _PRODUCTION_STAGE2_ROOT)
    _validate_receipt(
        receipt, claim_id=claim_id, snapshot=snapshot,
        csv_path=csv_path, metadata_path=metadata_path,
        claim_path=claim_path, seed_path=seed_path,
    )
    actual_rows = _parse_published_csv(csv_path)
    expected_rows = design_blind_final(
        seed=int.from_bytes(seed_bytes, "big", signed=False),
        forbidden_ids=forbidden[0], forbidden_contexts=forbidden[1],
        forbidden_events=forbidden[2],
    )
    if not _rows_match_exactly(actual_rows, expected_rows):
        raise ValueError("published scenario CSV differs from deterministic seed rebuild")
    metadata = _read_json_object(metadata_path, "blind-final metadata")
    if set(metadata) != set(_expected_metadata(
        created_utc=str(metadata.get("created_utc", "")),
        csv_hash=_sha256(csv_path),
        development_hash=str(snapshot["development_design_sha256"]),
        lock_hash=str(snapshot["method_lock_artifact_sha256"]),
        model_hash=str(snapshot["formal_model_sha256"]),
        proposed=str(snapshot["proposed_treatment"]),
        baseline=str(snapshot["selected_nonphysical_baseline"]),
        checkpoints=list(snapshot["proposed_checkpoint_sha256"]),
        seed_hex=seed_bytes.hex(),
    )):
        raise ValueError("blind-final metadata schema is invalid")
    expected_metadata = _expected_metadata(
        created_utc=str(metadata.get("created_utc", "")),
        csv_hash=_sha256(csv_path),
        development_hash=str(snapshot["development_design_sha256"]),
        lock_hash=str(snapshot["method_lock_artifact_sha256"]),
        model_hash=str(snapshot["formal_model_sha256"]),
        proposed=str(snapshot["proposed_treatment"]),
        baseline=str(snapshot["selected_nonphysical_baseline"]),
        checkpoints=list(snapshot["proposed_checkpoint_sha256"]),
        seed_hex=seed_bytes.hex(),
    )
    if metadata != expected_metadata:
        raise ValueError("blind-final metadata differs from authenticated policy")
    if not pre_simulation:
        report = _read_json_object(final / "final_report.json", "final report")
        contract = report.get("final_profile_contract")
        if report.get("schema") != "stage2-dataset-report-v1" \
                or report.get("pass") is not True \
                or report.get("success_count") != 250 \
                or report.get("failure_count") != 0 \
                or report.get("problem_count") != 0 \
                or report.get("scenario_csv_sha256") != _sha256(csv_path) \
                or not isinstance(contract, dict) \
                or contract.get("generation_claim_sha256") != _sha256(claim_path) \
                or contract.get("seed_commit_sha256") != _sha256(seed_path) \
                or contract.get("publish_receipt_sha256") != _sha256(receipt_path):
            raise ValueError("final report does not bind all blind-final audit records")
        try:
            scenarios = load_dataset(
                final, expected_n_points=4001,
                expected_csv_sha256=_sha256(csv_path), strict=True,
            )
        except Exception as exc:
            raise ValueError("strict post-simulation final dataset validation failed") from exc
        if len(scenarios) != FINAL_ROW_COUNT \
                or {scenario.sid for scenario in scenarios} != set(range(951, 1201)) \
                or any(scenario.split != f"final_{scenario.split[6:]}"
                       for scenario in scenarios):
            raise ValueError("strict final dataset identity contract failed")
    return {
        "schema": "stage2-blind-final-published-verification-v1",
        "status": "published",
        "claim_id": claim_id,
        "scenario_csv_sha256": receipt["scenario_csv_sha256"],
        "metadata_sha256": receipt["metadata_sha256"],
        "generation_claim_sha256": _sha256(claim_path),
        "seed_commit_sha256": _sha256(seed_path),
        "publish_receipt_sha256": _sha256(receipt_path),
        "simulation_inventory_verified": not pre_simulation,
    }


def prepare_blind_final() -> PreparedBlindFinal:
    """Authenticate, claim once, durably seed once, and recoverably publish."""
    stage2, lock_path, development, final, claim_path = _production_paths()
    claim_path, seed_path, receipt_path = _audit_paths(stage2)
    parent = final.parent
    parent.mkdir(parents=True, exist_ok=True)
    with _exclusive_run_lock(stage2):
        if receipt_path.exists():
            raise ValueError("blind-final one-shot claim was already published once")

        if not claim_path.exists():
            if final.exists() or seed_path.exists():
                raise ValueError("blind-final target/state exists without a claim")
            _lock, snapshot, _forbidden = _capture_authorization(
                stage2, lock_path, development
            )
            claim_id = uuid.uuid4().hex
            claim: dict[str, object] = {
                "schema": CLAIM_SCHEMA,
                "claim_id": claim_id,
                "status": "claimed",
                "claimed_utc": datetime.now(timezone.utc).isoformat(),
                "target": str(final),
                "authorization_snapshot": snapshot,
            }
            _acquire_claim(claim_path, claim)
        else:
            claim = _read_json_object(claim_path, "generation claim")
            claim_id, snapshot = _validate_claim(claim, final)

        _AFTER_CLAIM_PERSISTED()
        claim = _read_json_object(claim_path, "generation claim")
        claim_id, snapshot = _validate_claim(claim, final)
        # Re-authenticate the real lock and complete development design after
        # exclusive claim ownership, before the sole secure-random draw.
        _, forbidden = _verify_snapshot(
            snapshot, stage2, lock_path, development
        )
        if final.exists() and not seed_path.exists():
            raise ValueError("blind-final target takeover occurred before seed commit")

        if seed_path.exists():
            seed_payload = _read_json_object(seed_path, "seed commit")
            seed_bytes = _validate_seed_commit(seed_payload, claim_id, snapshot)
        else:
            if final.exists():
                raise ValueError("blind-final target exists before seed commit")
            seed_bytes = _SEED_SOURCE(32)
            if not isinstance(seed_bytes, bytes) or len(seed_bytes) != 32:
                raise ValueError("secure seed source must return exactly 32 bytes")
            seed_payload = {
                "schema": SEED_COMMIT_SCHEMA,
                "claim_id": claim_id,
                "committed_utc": datetime.now(timezone.utc).isoformat(),
                "seed_hex": seed_bytes.hex(),
                "seed_source": "system-secure-random-after-method-lock",
                "authorization_snapshot_sha256": _canonical_sha256(snapshot),
                "generation_claim_sha256": _sha256(claim_path),
            }
            _atomic_json_create(seed_path, seed_payload)

        _AFTER_SEED_PERSISTED()
        # Every continuation revalidates the same pre-seed snapshot; a changed
        # policy, checkpoint inventory, model, or development design is fatal.
        _, forbidden = _verify_snapshot(
            snapshot, stage2, lock_path, development
        )
        rows = design_blind_final(
            seed=int.from_bytes(seed_bytes, byteorder="big", signed=False),
            forbidden_ids=forbidden[0],
            forbidden_contexts=forbidden[1],
            forbidden_events=forbidden[2],
        )

        if final.exists():
            # Crash recovery after rename and before receipt: never rewrite the
            # published directory.  Authenticate it against the committed seed.
            csv_path = final / "final_scenarios.csv"
            metadata_path = final / "final_design_metadata.json"
            actual_rows = _parse_published_csv(csv_path)
            if not _rows_match_exactly(actual_rows, rows):
                raise ValueError("existing final target differs from deterministic recovery")
            metadata = _read_json_object(metadata_path, "blind-final metadata")
            expected = _expected_metadata(
                created_utc=str(metadata.get("created_utc", "")),
                csv_hash=_sha256(csv_path),
                development_hash=str(snapshot["development_design_sha256"]),
                lock_hash=str(snapshot["method_lock_artifact_sha256"]),
                model_hash=str(snapshot["formal_model_sha256"]),
                proposed=str(snapshot["proposed_treatment"]),
                baseline=str(snapshot["selected_nonphysical_baseline"]),
                checkpoints=list(snapshot["proposed_checkpoint_sha256"]),
                seed_hex=seed_bytes.hex(),
            )
            if metadata != expected:
                raise ValueError("existing final metadata differs from recovery snapshot")
        else:
            temporary = Path(tempfile.mkdtemp(prefix=".final_test.", dir=parent))
            try:
                csv_path = temporary / "final_scenarios.csv"
                metadata_path = temporary / "final_design_metadata.json"
                _write_csv(csv_path, rows)
                csv_hash = _sha256(csv_path)
                metadata = _expected_metadata(
                    created_utc=datetime.now(timezone.utc).isoformat(),
                    csv_hash=csv_hash,
                    development_hash=str(snapshot["development_design_sha256"]),
                    lock_hash=str(snapshot["method_lock_artifact_sha256"]),
                    model_hash=str(snapshot["formal_model_sha256"]),
                    proposed=str(snapshot["proposed_treatment"]),
                    baseline=str(snapshot["selected_nonphysical_baseline"]),
                    checkpoints=list(snapshot["proposed_checkpoint_sha256"]),
                    seed_hex=seed_bytes.hex(),
                )
                _write_json(metadata_path, metadata)
                # The final pre-publication check is byte-for-byte tied to the
                # pre-seed authorization snapshot.
                _, _ = _verify_snapshot(snapshot, stage2, lock_path, development)
                if final.exists():
                    raise ValueError("blind-final target was claimed before publish")
                _BEFORE_FINAL_RENAME()
                if final.exists():
                    raise ValueError("blind-final target was claimed before publish")
                try:
                    os.mkdir(final)
                except FileExistsError as exc:
                    raise ValueError("blind-final target was claimed before publish") from exc
                try:
                    for child in temporary.iterdir():
                        os.replace(child, final / child.name)
                    _fsync_directory(final)
                    _fsync_directory(parent)
                except BaseException:
                    try:
                        final.rmdir()
                    except OSError:
                        pass
                    raise
                temporary.rmdir()
                temporary = None
                _AFTER_FINAL_RENAME()
            finally:
                if temporary is not None and temporary.exists():
                    for child in temporary.iterdir():
                        child.unlink()
                    temporary.rmdir()

        csv_path = final / "final_scenarios.csv"
        metadata_path = final / "final_design_metadata.json"
        receipt = {
            "schema": PUBLISH_RECEIPT_SCHEMA,
            "claim_id": claim_id,
            "status": "published",
            "published_utc": datetime.now(timezone.utc).isoformat(),
            "target": str(final),
            "scenario_csv_sha256": _sha256(csv_path),
            "metadata_sha256": _sha256(metadata_path),
            "method_lock_sha256": snapshot["method_lock_artifact_sha256"],
            "development_design_sha256": snapshot["development_design_sha256"],
            "formal_model_sha256": snapshot["formal_model_sha256"],
            "proposed_treatment": snapshot["proposed_treatment"],
            "selected_nonphysical_baseline": snapshot["selected_nonphysical_baseline"],
            "proposed_checkpoint_sha256": snapshot["proposed_checkpoint_sha256"],
            "post_lock_rule": snapshot["post_lock_rule"],
            "generation_claim_sha256": _sha256(claim_path),
            "seed_commit_sha256": _sha256(seed_path),
        }
        _atomic_json_create(receipt_path, receipt)
        verified = verify_published_blind_final()
        return PreparedBlindFinal(
            csv_path=csv_path,
            metadata_path=metadata_path,
            csv_sha256=str(verified["scenario_csv_sha256"]),
            method_lock_sha256=str(snapshot["method_lock_artifact_sha256"]),
        )

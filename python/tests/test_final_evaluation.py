from __future__ import annotations

import copy
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pinn_upqc_stage2.calibration import MondrianCalibrator, ScenarioIdentity
from pinn_upqc_stage2.confirmation import REGISTERED_SEEDS
from pinn_upqc_stage2.evaluation import TreatmentPrediction
from pinn_upqc_stage2.final_evaluation import (
    ANALYSIS_CLAIM_SCHEMA,
    ANALYSIS_RECEIPT_SCHEMA,
    FINAL_ANALYSIS_CLAIM_RELATIVE,
    FINAL_ANALYSIS_RECEIPT_RELATIVE,
    FINAL_REPORT_PROFILE_CONTRACT,
    FinalBatch,
    _build_final_payload,
    build_locked_final_metrics,
    validate_canonical_final_metrics,
)
from pinn_upqc_stage2.models import ARM_ARCHITECTURES


STRATA = ("id", "grid", "load", "storage", "compound")
TREATMENTS = {
    "B1_ERM": ("B1", 0.30),
    "B3_ERM": ("B3", 0.25),
    "B4_ERM": ("B4", 0.10),
    "M_GDRO": ("M", 0.08),
}


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _final_batch() -> FinalBatch:
    labels = np.repeat(np.asarray(STRATA, dtype=object), 50)
    ids = np.arange(1001, 1251)
    time = np.asarray([0.0, 0.05, 0.10, 0.15, 0.20])
    truth = np.empty((250, 5, 3), dtype=np.float64)
    truth[..., 0] = 1.0
    truth[..., 1] = 800.0
    truth[..., 2] = 75.0
    return FinalBatch(
        scenario_ids=ids,
        config_ids=ids.copy(),
        event_ids=ids.copy(),
        strata=labels,
        truth=truth,
        time_s=np.broadcast_to(time, (250, 5)).copy(),
        event=np.tile(np.asarray([0.6, 0.02, 0.03, 0.0, 0.12, 0.02]), (250, 1)),
        context=np.tile(np.asarray([1.0, 1.0, 1.0, 75.0, 1.0]), (250, 1)),
        design_sha256="d" * 64,
        data_sha256="f" * 64,
    )


def _calibrator(name: str) -> MondrianCalibrator:
    design = "a" * 64
    identities = tuple(ScenarioIdentity(design, sid) for sid in range(1, 251))
    ids = tuple(range(1, 251))
    ids_sha = hashlib.sha256(json.dumps(
        list(ids), separators=(",", ":")
    ).encode("ascii")).hexdigest()
    identities_sha = hashlib.sha256(json.dumps(
        [{"design_sha256": item.design_sha256, "sid": item.sid}
         for item in identities],
        sort_keys=True, separators=(",", ":"),
    ).encode("ascii")).hexdigest()
    return MondrianCalibrator(
        schema="stage2-mondrian-conformal-v1",
        alpha=0.10,
        epsilon=1.0e-6,
        quantiles={stratum: np.asarray([1.0, 1.0, 1.0]) for stratum in STRATA},
        counts={stratum: 50 for stratum in STRATA},
        calibration_ids=ids,
        calibration_ids_sha256=ids_sha,
        calibration_payload_sha256=_digest(f"{name}-payload"),
        noncalibration_ids_sha256=_digest(f"{name}-noncal-ids"),
        calibration_design_sha256=design,
        calibration_identities=identities,
        calibration_identities_sha256=identities_sha,
        noncalibration_identities_sha256=_digest(f"{name}-noncal-identities"),
    )


def _predictions(batch: FinalBatch) -> dict[str, TreatmentPrediction]:
    predictions = {}
    offsets = np.asarray([-0.02, -0.01, 0.0, 0.01, 0.02])
    for name, (arm, error) in TREATMENTS.items():
        mean = batch.truth.copy()
        mean[..., 0] += error / 100.0
        mean[..., 1] += error
        mean[..., 2] += error * batch.time_s
        members = np.stack([mean + value for value in offsets])
        manifests = tuple(_digest(f"{name}-manifest-{seed}") for seed in REGISTERED_SEEDS)
        checkpoints = tuple(_digest(f"{name}-checkpoint-{seed}") for seed in REGISTERED_SEEDS)
        predictions[name] = TreatmentPrediction(
            member_predictions=members,
            seeds=REGISTERED_SEEDS,
            architecture=ARM_ARCHITECTURES[arm],
            output_scale=np.asarray([0.1, 10.0, 1.0]),
            normalizer_sha256="e" * 64,
            data_sha256="a" * 64,
            selection_data_sha256="b" * 64,
            code_sha256="c" * 64,
            run_manifest_sha256=hashlib.sha256("".join(manifests).encode()).hexdigest(),
            checkpoint_sha256=hashlib.sha256("".join(checkpoints).encode()).hexdigest(),
            run_manifest_member_sha256=manifests,
            checkpoint_member_sha256=checkpoints,
        )
    return predictions


def _provenance() -> dict:
    return {
        "method_lock": {"artifact_sha256": "1" * 64, "file_sha256": "2" * 64},
        "formal_metrics": {"canonical_semantics_sha256": "3" * 64},
        "development": {"data_sha256": "a" * 64, "design_sha256": "a" * 64},
        "final_dataset": {
            "data_sha256": "f" * 64,
            "design_sha256": "d" * 64,
            "inventory_sha256": "4" * 64,
        },
        "formal_model": {"sha256": "5" * 64},
        "execution": {
            "device": "cpu",
            "bootstrap_seed": 20260812,
            "bootstrap_resamples": 10_000,
        },
    }


def _payload() -> dict:
    batch = _final_batch()
    return _build_final_payload(
        batch,
        _predictions(batch),
        {name: _calibrator(name) for name in TREATMENTS},
        locked_baseline="B3_ERM",
        provenance=_provenance(),
    )


def test_final_payload_reuses_locked_baseline_and_frozen_calibrators() -> None:
    payload = _payload()

    assert payload["phase"] == "final"
    assert payload["selected_nonphysical_baseline"] == "B3_ERM"
    assert payload["baseline_selection"] == {
        "source": "method-lock-development-only",
        "uses_calibration_data": False,
        "uses_final_data": False,
        "reselection_forbidden": True,
    }
    assert payload["provenance"]["calibration"]["fitted_on"] == \
        "locked-development-calibration-only"
    assert payload["provenance"]["calibration"]["final_recalibration"] is False
    assert len(payload["provenance"]["calibration"]["calibrators"][
        "M_GDRO"
    ]["calibration_ids"]) == 250
    assert all(
        len(item["scenario_ids"]) == 250
        for item in payload["treatments"].values()
    )


def test_final_payload_binds_all_four_locked_member_inventories() -> None:
    payload = _payload()

    for name, item in payload["treatments"].items():
        assert len(item["run_manifest_member_sha256"]) == 5
        assert len(item["checkpoint_member_sha256"]) == 5
        assert item["run_manifest_sha256"] == hashlib.sha256(
            "".join(item["run_manifest_member_sha256"]).encode("ascii")
        ).hexdigest()
        assert item["checkpoint_sha256"] == hashlib.sha256(
            "".join(item["checkpoint_member_sha256"]).encode("ascii")
        ).hexdigest()
        assert name in TREATMENTS


def test_final_payload_rejects_wrong_members_and_unpaired_identity() -> None:
    batch = _final_batch()
    predictions = _predictions(batch)
    predictions["M_GDRO"] = TreatmentPrediction(
        **{**predictions["M_GDRO"].__dict__, "seeds": (17, 41, 73, 101, 999)}
    )
    with pytest.raises(ValueError, match="registered.*seeds|seeds.*registered"):
        _build_final_payload(
            batch, predictions, {name: _calibrator(name) for name in TREATMENTS},
            locked_baseline="B3_ERM", provenance=_provenance(),
        )

    broken = copy.deepcopy(batch)
    object.__setattr__(broken, "config_ids", np.r_[batch.config_ids[:-1], batch.config_ids[0]])
    with pytest.raises(ValueError, match="independent|config"):
        _build_final_payload(
            broken, _predictions(broken),
            {name: _calibrator(name) for name in TREATMENTS},
            locked_baseline="B3_ERM", provenance=_provenance(),
        )


def test_production_entry_has_no_trusted_payload_or_verifier_injection() -> None:
    assert tuple(inspect.signature(build_locked_final_metrics).parameters) == ()
    assert tuple(inspect.signature(validate_canonical_final_metrics).parameters) == (
        "metrics_path", "method_lock_path",
    )


def test_canonical_validator_rejects_handwritten_or_tampered_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "05_stage2_ood"
    metrics = root / "results" / "final" / "final_scenario_metrics.json"
    lock = root / "results" / "method_lock.json"
    metrics.parent.mkdir(parents=True)
    lock.write_text("{}\n", encoding="utf-8")
    expected = _payload()
    tampered = copy.deepcopy(expected)
    tampered["treatments"]["M_GDRO"]["metrics"]["soc_rmse"][0] = 0.0
    metrics.write_text(json.dumps(tampered), encoding="utf-8")

    monkeypatch.setattr(
        "pinn_upqc_stage2.final_evaluation._recompute_canonical_final_payload",
        lambda stage2_root, verified_lock: expected,
    )
    monkeypatch.setattr(
        "pinn_upqc_stage2.final_evaluation.verify_method_lock",
        lambda path: {"stage2_root": str(root), "artifact_sha256": "1" * 64},
    )
    claim = root / "results" / "final" / "final_analysis_claim.json"
    claim.write_text(json.dumps({
        "schema": "stage2-blind-final-analysis-claim-v1",
        "status": "published",
        "method_lock_sha256": "1" * 64,
        "metrics_sha256": hashlib.sha256(metrics.read_bytes()).hexdigest(),
        "metrics_canonical_sha256": hashlib.sha256(json.dumps(
            expected, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")).hexdigest(),
    }), encoding="utf-8")

    with pytest.raises(ValueError, match="canonical|reproduce|tamper"):
        validate_canonical_final_metrics(metrics, lock)


def test_builder_claims_once_and_appends_immutable_publish_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "05_stage2_ood"
    (root / "results" / "final").mkdir(parents=True)
    monkeypatch.setattr(
        "pinn_upqc_stage2.final_evaluation._PRODUCTION_STAGE2_ROOT", root,
    )
    monkeypatch.setattr(
        "pinn_upqc_stage2.final_evaluation._preflight_final_analysis",
        lambda: {
            "artifact_sha256": "1" * 64,
            "blind_final_verification": {
                "claim_id": "a" * 32,
                "generation_claim_sha256": "2" * 64,
                "seed_commit_sha256": "3" * 64,
                "publish_receipt_sha256": "4" * 64,
                "simulation_inventory_verified": True,
            },
        },
    )
    monkeypatch.setattr(
        "pinn_upqc_stage2.final_evaluation._recompute_canonical_final_payload",
        lambda stage2_root, verified_lock: _payload(),
    )

    result = build_locked_final_metrics()

    metrics = root / "results" / "final" / "final_scenario_metrics.json"
    claim = root / FINAL_ANALYSIS_CLAIM_RELATIVE
    receipt = root / FINAL_ANALYSIS_RECEIPT_RELATIVE
    assert result == metrics
    assert metrics.is_file()
    claim_payload = json.loads(claim.read_text(encoding="utf-8"))
    receipt_payload = json.loads(receipt.read_text(encoding="utf-8"))
    assert set(claim_payload) == {
        "schema", "claim_id", "status", "claimed_utc", "method_lock_sha256",
        "target", "device", "bootstrap_seed", "bootstrap_resamples",
        "generation_claim_sha256", "seed_commit_sha256",
        "publish_receipt_sha256",
    }
    assert claim_payload["schema"] == ANALYSIS_CLAIM_SCHEMA
    assert len(claim_payload["claim_id"]) == 32
    assert all(char in "0123456789abcdef" for char in claim_payload["claim_id"])
    assert claim_payload["claim_id"] != "a" * 32
    assert claim_payload["status"] == "claimed"
    assert claim_payload["target"] == str(metrics.resolve())
    assert claim_payload["device"] == "cpu"
    assert claim_payload["bootstrap_seed"] == 20260812
    assert claim_payload["bootstrap_resamples"] == 10_000
    assert claim_payload["generation_claim_sha256"] == "2" * 64
    assert claim_payload["seed_commit_sha256"] == "3" * 64
    assert claim_payload["publish_receipt_sha256"] == "4" * 64
    assert receipt_payload["schema"] == ANALYSIS_RECEIPT_SCHEMA
    assert receipt_payload["claim_id"] == claim_payload["claim_id"]
    assert receipt_payload["generation_claim_sha256"] == "2" * 64
    assert receipt_payload["seed_commit_sha256"] == "3" * 64
    assert receipt_payload["publish_receipt_sha256"] == "4" * 64
    original_claim = claim.read_bytes()
    original = metrics.read_bytes()
    with pytest.raises(ValueError, match="already|one-shot|claim"):
        build_locked_final_metrics()
    assert metrics.read_bytes() == original
    assert claim.read_bytes() == original_claim


def test_failed_analysis_claim_blocks_retry_without_mutating_claim_or_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "05_stage2_ood"
    (root / "results" / "final").mkdir(parents=True)
    monkeypatch.setattr(
        "pinn_upqc_stage2.final_evaluation._PRODUCTION_STAGE2_ROOT", root,
    )
    monkeypatch.setattr(
        "pinn_upqc_stage2.final_evaluation._preflight_final_analysis",
        lambda: {
            "artifact_sha256": "1" * 64,
            "blind_final_verification": {
                "claim_id": "a" * 32,
                "generation_claim_sha256": "2" * 64,
                "seed_commit_sha256": "3" * 64,
                "publish_receipt_sha256": "4" * 64,
                "simulation_inventory_verified": True,
            },
        },
    )
    monkeypatch.setattr(
        "pinn_upqc_stage2.final_evaluation._recompute_canonical_final_payload",
        lambda stage2_root, verified_lock: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    with pytest.raises(RuntimeError, match="boom"):
        build_locked_final_metrics()

    claim = root / FINAL_ANALYSIS_CLAIM_RELATIVE
    assert json.loads(claim.read_text(encoding="utf-8"))["status"] == "claimed"
    assert not (root / FINAL_ANALYSIS_RECEIPT_RELATIVE).exists()
    assert not (root / "results" / "final" / "final_scenario_metrics.json").exists()
    with pytest.raises(ValueError, match="already|one-shot|claim"):
        build_locked_final_metrics()


def test_failure_never_deletes_preexisting_attacker_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "05_stage2_ood"
    output = root / "results/final/final_scenario_metrics.json"
    output.parent.mkdir(parents=True)
    output.write_bytes(b"attacker-owned")
    monkeypatch.setattr(
        "pinn_upqc_stage2.final_evaluation._PRODUCTION_STAGE2_ROOT", root,
    )

    with pytest.raises(ValueError, match="already|output"):
        build_locked_final_metrics()

    assert output.read_bytes() == b"attacker-owned"
    assert not (root / FINAL_ANALYSIS_CLAIM_RELATIVE).exists()
    assert not (root / FINAL_ANALYSIS_RECEIPT_RELATIVE).exists()


def test_locked_calibrators_must_come_from_verified_method_lock() -> None:
    from pinn_upqc_stage2.final_evaluation import _locked_calibrators

    records = {
        name: __import__(
            "pinn_upqc_stage2.formal_evaluation", fromlist=["_calibrator_record"]
        )._calibrator_record(_calibrator(name))
        for name in TREATMENTS
    }
    lock = {"formal_calibrators": records}

    restored = _locked_calibrators(lock, expected_records=records)

    assert set(restored) == set(TREATMENTS)
    assert restored["M_GDRO"].calibration_ids == tuple(range(1, 251))
    broken = copy.deepcopy(lock)
    broken["formal_calibrators"]["M_GDRO"]["quantiles"]["id"][0] += 1.0
    with pytest.raises(ValueError, match="calibrator|canonical|lock"):
        _locked_calibrators(broken, expected_records=records)


def test_matlab_final_report_interface_contract_is_exact_and_hash_bound() -> None:
    assert FINAL_REPORT_PROFILE_CONTRACT == {
        "profile": "final",
        "required_success_count": 250,
        "required_failure_count": 0,
        "required_problem_count": 0,
        "required_count_per_stratum": 50,
        "independent_config_count": 250,
        "independent_event_count": 250,
        "design_metadata_verified": True,
        "generation_claim_verified": True,
        "method_lock_verified": True,
    }


def test_final_package_uses_post_sim_blind_verifier_and_binds_three_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pinn_upqc_stage2 import final_evaluation
    root = tmp_path / "05_stage2_ood"
    final = root / "data/final_test"
    final.mkdir(parents=True)
    design = final / "final_scenarios.csv"
    metadata = final / "final_design_metadata.json"
    report = final / "final_report.json"
    for path, contents in (
        (design, b"design"), (metadata, b"{}"), (report, b"{}"),
    ):
        path.write_bytes(contents)
    audit = {
        "schema": "stage2-blind-final-published-verification-v1",
        "status": "published", "claim_id": "a" * 32,
        "scenario_csv_sha256": hashlib.sha256(design.read_bytes()).hexdigest(),
        "metadata_sha256": hashlib.sha256(metadata.read_bytes()).hexdigest(),
        "generation_claim_sha256": "2" * 64,
        "seed_commit_sha256": "3" * 64,
        "publish_receipt_sha256": "4" * 64,
        "simulation_inventory_verified": True,
    }
    called: dict[str, object] = {}

    def post(*, pre_simulation: bool) -> dict:
        called["pre_simulation"] = pre_simulation
        return audit

    monkeypatch.setattr(
        "pinn_upqc_stage2.blind_final.verify_published_blind_final", post,
    )
    monkeypatch.setattr(final_evaluation, "_json", lambda path: (
        {"schema": final_evaluation.FINAL_METADATA_SCHEMA, "row_count": 250,
         "split_counts": {f"final_{s}": 50 for s in STRATA},
         "unique_config_count": 250, "unique_event_count": 250,
         "no_performance_filtering": True, "proposed_treatment": "M_GDRO",
         "selected_nonphysical_baseline": "B3_ERM",
         "proposed_checkpoint_sha256": ["9" * 64] * 5,
         "formal_system_voltage_v": 10000, "system_frequency_hz": 50,
         "scenario_csv_sha256": audit["scenario_csv_sha256"],
         "method_lock_sha256": "1" * 64,
         "formal_model_sha256": final_evaluation.FORMAL_MODEL_SHA256}
        if path == metadata else {}
    ))
    monkeypatch.setattr(final_evaluation, "_require_report", lambda *args, **kwargs: (
        called.update({"report_kwargs": kwargs}) or {}
    ))
    monkeypatch.setattr(final_evaluation, "load_dataset", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        final_evaluation, "_final_batch_from_scenarios", lambda rows: _final_batch(),
    )
    monkeypatch.setattr(final_evaluation, "_record", lambda path, root: {
        "path": Path(path).name, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "size_bytes": Path(path).stat().st_size,
    })
    lock = {
        "artifact_sha256": "1" * 64,
        "policy": {"selected_nonphysical_baseline": "B3_ERM",
                   "proposed_treatment": "M_GDRO"},
        "formal_runs": [{"arm": "M", "objective": "group_dro", "init_seed": seed,
                         "best_checkpoint": {"sha256": "9" * 64}}
                        for seed in REGISTERED_SEEDS],
    }
    (final / "index.csv").write_bytes(b"index")

    _, records = final_evaluation._verify_final_package(root, lock)

    assert called["pre_simulation"] is False
    kwargs = called["report_kwargs"]
    assert kwargs["generation_claim_sha256"] == "2" * 64
    assert kwargs["seed_commit_sha256"] == "3" * 64
    assert kwargs["publish_receipt_sha256"] == "4" * 64
    assert records["blind_audit"]["generation_claim_sha256"] == "2" * 64
    assert records["blind_audit"]["seed_commit_sha256"] == "3" * 64
    assert records["blind_audit"]["publish_receipt_sha256"] == "4" * 64


def _recompute_attack_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, dict, FinalBatch, dict]:
    from pinn_upqc_stage2 import final_evaluation
    from pinn_upqc_stage2.evaluation import TREATMENT_SPECS
    from pinn_upqc_stage2.suite import planned_runs

    root = tmp_path / "05_stage2_ood"
    lock_path = root / "results/method_lock.json"
    lock_path.parent.mkdir(parents=True)
    lock_path.write_text("{}\n", encoding="utf-8")
    lock_runs = []
    for spec in planned_runs("formal"):
        if (spec.model_arm, spec.objective) not in set(TREATMENT_SPECS.values()):
            continue
        run_dir = root / "runs/formal" / spec.name
        run_dir.mkdir(parents=True)
        manifest = run_dir / "run_manifest.json"
        checkpoint = run_dir / "best.pt"
        manifest.write_bytes(f"manifest:{spec.name}".encode())
        checkpoint.write_bytes(f"checkpoint:{spec.name}".encode())
        lock_runs.append({
            "name": spec.name,
            "arm": spec.model_arm,
            "objective": spec.objective,
            "init_seed": spec.init_seed,
            "manifest": {"sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()},
            "best_checkpoint": {
                "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            },
        })
    formal_payload = {"provenance": {"calibrators": {}}}
    lock = {
        "stage2_root": str(root),
        "artifact_sha256": "1" * 64,
        "data": {
            "design": {"sha256": "2" * 64},
            "formal_model": {"sha256": "3" * 64},
        },
        "formal_runs": lock_runs,
        "formal_metrics_binding": {
            "canonical_semantics_sha256": final_evaluation._canonical_sha256(
                formal_payload
            ),
            "artifact": {"sha256": "4" * 64},
        },
        "policy": {"selected_nonphysical_baseline": "B3_ERM"},
    }
    batch = _final_batch()
    final_records = {
        "report": {"sha256": "5" * 64},
        "inventory_sha256": "6" * 64,
    }
    development_batch = SimpleNamespace(
        all_data_sha256="7" * 64,
        design_sha256="2" * 64,
        selection_data_sha256="8" * 64,
    )
    monkeypatch.setattr(final_evaluation, "load_dataset", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        final_evaluation, "batch_from_scenarios", lambda scenarios: development_batch,
    )
    monkeypatch.setattr(
        "pinn_upqc_stage2.evaluation.load_treatment_prediction_from_runs",
        lambda *args, **kwargs: object(),
    )
    monkeypatch.setattr(
        final_evaluation, "build_formal_confirmation_payload",
        lambda *args, **kwargs: formal_payload,
    )
    monkeypatch.setattr(final_evaluation, "_locked_calibrators", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        final_evaluation, "_build_final_payload", lambda *args, **kwargs: {"ok": True},
    )
    return root, lock, batch, final_records


@pytest.mark.parametrize("artifact_name", ["run_manifest.json", "best.pt"])
def test_recompute_rejects_run_artifact_replaced_during_treatment_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, artifact_name: str,
) -> None:
    from pinn_upqc_stage2 import final_evaluation
    from pinn_upqc_stage2.evaluation import TREATMENT_SPECS
    from pinn_upqc_stage2.suite import planned_runs

    root, lock, batch, final_records = _recompute_attack_fixture(
        tmp_path, monkeypatch
    )
    monkeypatch.setattr(
        final_evaluation, "_verify_final_package",
        lambda *args, **kwargs: (batch, final_records),
    )
    lock_by_name = {item["name"]: item for item in lock["formal_runs"]}
    mutated = False

    def predict(run_dirs, final, *, arm, objective):
        nonlocal mutated
        del final
        specs = [
            spec for spec in planned_runs("formal")
            if spec.model_arm == arm and spec.objective == objective
        ]
        manifests = tuple(lock_by_name[spec.name]["manifest"]["sha256"] for spec in specs)
        checkpoints = tuple(
            lock_by_name[spec.name]["best_checkpoint"]["sha256"] for spec in specs
        )
        if not mutated:
            (Path(run_dirs[0]) / artifact_name).write_bytes(b"attacker replacement")
            mutated = True
        return SimpleNamespace(
            run_manifest_member_sha256=manifests,
            checkpoint_member_sha256=checkpoints,
        )

    monkeypatch.setattr(final_evaluation, "_predict_locked_treatment", predict)

    with pytest.raises(ValueError, match="manifest|checkpoint|artifact|method lock|changed"):
        final_evaluation._recompute_canonical_final_payload(root, lock)
    assert not (root / "results/final/final_scenario_metrics.json").exists()
    assert not (root / FINAL_ANALYSIS_RECEIPT_RELATIVE).exists()


def test_recompute_rechecks_all_prior_treatments_before_payload_return(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pinn_upqc_stage2 import final_evaluation
    from pinn_upqc_stage2.suite import planned_runs

    root, lock, batch, final_records = _recompute_attack_fixture(
        tmp_path, monkeypatch
    )
    monkeypatch.setattr(
        final_evaluation, "_verify_final_package",
        lambda *args, **kwargs: (batch, final_records),
    )
    lock_by_name = {item["name"]: item for item in lock["formal_runs"]}
    first_treatment_run: Path | None = None
    calls = 0

    def predict(run_dirs, final, *, arm, objective):
        nonlocal first_treatment_run, calls
        del final
        calls += 1
        specs = [
            spec for spec in planned_runs("formal")
            if spec.model_arm == arm and spec.objective == objective
        ]
        if calls == 1:
            first_treatment_run = Path(run_dirs[0])
        elif calls == 2 and first_treatment_run is not None:
            # The first treatment already passed its immediate post-inference
            # check; only the final all-treatment audit can catch this swap.
            (first_treatment_run / "best.pt").write_bytes(b"late replacement")
        return SimpleNamespace(
            run_manifest_member_sha256=tuple(
                lock_by_name[spec.name]["manifest"]["sha256"] for spec in specs
            ),
            checkpoint_member_sha256=tuple(
                lock_by_name[spec.name]["best_checkpoint"]["sha256"] for spec in specs
            ),
        )

    monkeypatch.setattr(final_evaluation, "_predict_locked_treatment", predict)

    with pytest.raises(ValueError, match="artifact|method lock|changed"):
        final_evaluation._recompute_canonical_final_payload(root, lock)
    assert not (root / "results/final/final_scenario_metrics.json").exists()
    assert not (root / FINAL_ANALYSIS_RECEIPT_RELATIVE).exists()


def test_recompute_rejects_final_report_or_mat_replaced_after_initial_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pinn_upqc_stage2 import final_evaluation
    from pinn_upqc_stage2.suite import planned_runs

    root, lock, batch, final_records = _recompute_attack_fixture(
        tmp_path, monkeypatch
    )
    audits = 0

    def verify_final(*args, **kwargs):
        nonlocal audits
        audits += 1
        if audits == 1:
            return batch, copy.deepcopy(final_records)
        changed_batch = copy.deepcopy(batch)
        object.__setattr__(changed_batch, "data_sha256", "9" * 64)
        changed_records = copy.deepcopy(final_records)
        changed_records["report"]["sha256"] = "a" * 64
        return changed_batch, changed_records

    monkeypatch.setattr(final_evaluation, "_verify_final_package", verify_final)
    lock_by_name = {item["name"]: item for item in lock["formal_runs"]}

    def predict(run_dirs, final, *, arm, objective):
        del run_dirs, final
        specs = [
            spec for spec in planned_runs("formal")
            if spec.model_arm == arm and spec.objective == objective
        ]
        return SimpleNamespace(
            run_manifest_member_sha256=tuple(
                lock_by_name[spec.name]["manifest"]["sha256"] for spec in specs
            ),
            checkpoint_member_sha256=tuple(
                lock_by_name[spec.name]["best_checkpoint"]["sha256"] for spec in specs
            ),
        )

    monkeypatch.setattr(final_evaluation, "_predict_locked_treatment", predict)

    with pytest.raises(ValueError, match="final|report|trajectory|dataset|changed"):
        final_evaluation._recompute_canonical_final_payload(root, lock)
    assert audits == 2
    assert not (root / "results/final/final_scenario_metrics.json").exists()
    assert not (root / FINAL_ANALYSIS_RECEIPT_RELATIVE).exists()

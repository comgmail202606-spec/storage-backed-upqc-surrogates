from __future__ import annotations

import copy
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path

import pytest
import torch

from pinn_upqc_stage2.confirmation import REGISTERED_SEEDS
import pinn_upqc_stage2.lock as lock_module
from pinn_upqc_stage2.lock import (
    FORMAL_STEPS,
    METHOD_LOCK_SCHEMA,
    _artifact_hash,
    _bind_formal_metrics_to_runs,
    _checkpoint,
    _formal_gate,
    _method_policy,
    _screen_gate,
    authorize_blind_final,
    verify_method_lock,
)
from pinn_upqc_stage2.models import build_model
from pinn_upqc_stage2.train import TRAIN_CHECKPOINT_SCHEMA, _tensor_sha256
from pinn_upqc_stage2.formal_evaluation import _calibrator_record
from pinn_upqc_stage2.calibration import MondrianCalibrator, ScenarioIdentity
from pinn_upqc_stage2.evaluation import TreatmentPrediction


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_checkpoint_rejects_forged_state_hash_and_records_complete_step(
    tmp_path: Path,
) -> None:
    model = build_model("B1")
    state = model.state_dict()
    resume = "a" * 64
    payload = {
        "schema": TRAIN_CHECKPOINT_SCHEMA,
        "architecture": model.architecture,
        "state_dict": state,
        "state_dict_sha256": "0" * 64,
        "step": FORMAL_STEPS,
        "best_step": FORMAL_STEPS - 100,
        "best_value": 0.01,
        "resume_fingerprint": resume,
    }
    path = tmp_path / "best.pt"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="state_dict.*hash"):
        _checkpoint(path, {}, "B1", resume, expected_kind="best")
    payload["state_dict_sha256"] = _tensor_sha256(state)
    torch.save(payload, path)
    with pytest.raises(ValueError, match="best.*step|step.*best"):
        _checkpoint(path, {}, "B1", resume, expected_kind="best")

    payload["best_step"] = FORMAL_STEPS
    torch.save(payload, path)
    assert _checkpoint(path, {}, "B1", resume, expected_kind="best")["step"] == \
        FORMAL_STEPS


def test_five_best_checkpoints_must_have_distinct_learned_states() -> None:
    records = [
        {"treatment": "M_group_dro", "best_checkpoint": {
            "state_dict_sha256": value * 64,
        }}
        for value in "abcde"
    ]
    lock_module._require_distinct_best_states(records)
    records[-1]["best_checkpoint"]["state_dict_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="distinct"):
        lock_module._require_distinct_best_states(records)


def test_screen_gate_requires_fixed_path_phase_rule_thresholds_and_treatments(
    tmp_path: Path,
) -> None:
    root = tmp_path / "05_stage2_ood"
    wrong = root / "arbitrary" / "gate.json"
    _write_json(wrong, {})
    with pytest.raises(ValueError, match="fixed Stage-2 path"):
        _screen_gate(wrong, root)


def test_screen_gate_rejects_a_handwritten_pass_without_canonical_bundle(
    tmp_path: Path,
) -> None:
    root = tmp_path / "05_stage2_ood"
    gate = root / "results" / "screen" / "gate_decision.json"
    checks = {
        "ensemble_integrity": {
            "passed": True,
            "member_counts": {name: 2 for name in (
                "B1_ERM", "B3_ERM", "B4_ERM", "M_GDRO"
            )},
        },
    }
    _write_json(gate, {
        "schema": "stage2-development-screen-evaluation-v1",
        "phase": "screen", "decision": "pass",
        "rule": "fixed-screen-gate-no-adaptive-tuning",
        "thresholds": lock_module.SCREEN_THRESHOLDS,
        "checks": checks,
    })
    with pytest.raises(ValueError, match="screen.*(?:bundle|evidence|artifact|run)"):
        _screen_gate(gate, root)


def test_screen_provenance_must_bind_every_loaded_member_hash() -> None:
    digest = lambda character: character * 64
    prediction = TreatmentPrediction(
        member_predictions=lock_module.np.zeros((2, 1, 1, 3)),
        seeds=(17, 41), architecture="plain_mlp",
        output_scale=lock_module.np.ones(3),
        normalizer_sha256=digest("1"), data_sha256=digest("2"),
        selection_data_sha256=digest("3"), code_sha256=digest("4"),
        run_manifest_sha256=digest("5"), checkpoint_sha256=digest("6"),
        run_manifest_member_sha256=(digest("7"), digest("8")),
        checkpoint_member_sha256=(digest("9"), digest("a")),
    )
    expected = lock_module._screen_treatment_provenance(
        (Path("one").resolve(), Path("two").resolve()), prediction
    )
    lock_module._validate_screen_treatment_provenance(
        copy.deepcopy(expected), expected
    )
    forged = copy.deepcopy(expected)
    forged["checkpoint_member_sha256"][1] = digest("b")
    forged["unexpected"] = "accepted-by-hash-only-review"
    with pytest.raises(ValueError, match="screen.*provenance"):
        lock_module._validate_screen_treatment_provenance(forged, expected)


def test_formal_gate_requires_fixed_results_evidence_before_semantics(
    tmp_path: Path,
) -> None:
    root = tmp_path / "05_stage2_ood"
    gate = root / "results" / "formal" / "gate_decision.json"
    _write_json(gate, {
        "schema": "stage2-confirmation-statistics-v1", "phase": "formal",
        "decision": "pass", "rule": "locked-formal-development-confirmation",
        "registered_ensemble_seeds": list(REGISTERED_SEEDS),
        "selected_nonphysical_baseline": "B3_ERM",
        "primary_family": {"passed": True, "holm_fwer": 0.05,
                           "comparisons": {}},
        "evidence": {"files": []},
    })
    with pytest.raises(ValueError, match="evidence|comparisons"):
        _formal_gate(gate, root, "B3_ERM")


def test_metrics_binding_rejects_forged_top_level_provenance_before_inference(
    tmp_path: Path,
) -> None:
    root = tmp_path / "05_stage2_ood"
    metrics = root / "results" / "formal" / "formal_scenario_metrics.json"
    _write_json(metrics, {
        "schema": "stage2-final-scenario-metrics-v1", "phase": "formal",
        "analysis_unit": "scenario",
        "seed_aggregation": "five-member-ensemble-before-scenario-metrics",
        "time_aggregation": "full-trajectory-before-inference",
        "selected_nonphysical_baseline": "B3_ERM",
        "baseline_selection": {
            "rule": "minimum-equal-weighted-four-ood-strata-soc-rmse",
            "candidate_scores": {"B3_ERM": 1.0, "B4_ERM": 2.0},
            "tie_break": "lexicographic-treatment-name",
            "uses_calibration_data": False, "uses_final_data": False,
        },
        "provenance": {
            "dataset_sha256": "f" * 64,
            "selection_data_sha256": "b" * 64,
            "design_sha256": "d" * 64,
            "code_sha256": "c" * 64, "normalizer_sha256": "n" * 64,
        },
        "treatments": {},
    })
    data = {
        "data_sha256": "a" * 64, "selection_data_sha256": "b" * 64,
        "design": {"sha256": "d" * 64},
    }
    runs = [{"code_sha256": "c" * 64, "normalizer_sha256": "n" * 64}]
    with pytest.raises(ValueError, match="provenance mismatch"):
        _bind_formal_metrics_to_runs(root, data, runs, "B3_ERM")


def test_method_policy_is_fixed_to_m_gdro_and_no_fallback() -> None:
    policy = _method_policy("B4_ERM")
    assert policy["proposed_treatment"] == "M_GDRO"
    assert policy["registered_seeds"] == list(REGISTERED_SEEDS)
    assert "fallback" not in json.dumps(policy).lower()
    assert policy["statistical_plan"]["p_value_method"] == \
        "paired-config-cluster-sign-flip-randomization-one-sided"
    assert policy["statistical_plan"]["bootstrap_role"] == \
        "paired configuration-clustered OOD-stratified confidence intervals only"


def test_verify_rejects_rehashed_lock_with_forged_policy(tmp_path: Path) -> None:
    root = tmp_path / "05_stage2_ood"
    root.mkdir()
    lock = root / "method_lock.json"
    payload = {
        "schema": METHOD_LOCK_SCHEMA, "status": "locked",
        "stage2_root": str(root), "policy": _method_policy("B3_ERM"),
    }
    payload["policy"]["proposed_treatment"] = "B3_ERM"
    payload["artifact_sha256"] = _artifact_hash(payload)
    _write_json(lock, payload)
    with pytest.raises((ValueError, KeyError)):
        verify_method_lock(lock)


def test_authorization_has_no_path_override_and_checks_fixed_pre_generation_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "05_stage2_ood"
    root.mkdir()
    monkeypatch.setattr(
        "pinn_upqc_stage2.lock.verify_method_lock",
        lambda _path: {"stage2_root": str(root), "artifact_sha256": "a" * 64},
    )
    final_dir = root / "data" / "final_test"
    assert authorize_blind_final("lock.json")[
        "may_generate_blind_final_once"
    ] is True
    assert "final_dir" not in inspect.signature(authorize_blind_final).parameters
    final_dir.mkdir(parents=True)
    for name in (
        "final_test_generation_claim.json", "final_test_seed_commit.json",
        "final_test_publish_receipt.json",
    ):
        if final_dir.exists():
            final_dir.rmdir()
        artifact = root / "data" / name
        _write_json(artifact, {"status": "attacker"})
        with pytest.raises(ValueError, match="empty|claimed"):
            authorize_blind_final("lock.json")
        artifact.unlink()


def test_post_publication_verifier_binds_claim_lock_csv_and_metadata_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "05_stage2_ood"
    final = root / "data" / "final_test"
    final.mkdir(parents=True)
    csv_path = final / "final_scenarios.csv"
    metadata_path = final / "final_design_metadata.json"
    csv_path.write_text("id\n1\n", encoding="utf-8")
    lock_hash = "a" * 64
    _write_json(metadata_path, {
        "schema": "stage2-blind-final-design-v1",
        "row_count": 250,
        "method_lock_sha256": lock_hash,
        "scenario_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    })
    claim = root / "data" / "final_test_generation_claim.json"
    seed_commit = root / "data" / "final_test_seed_commit.json"
    receipt = root / "data" / "final_test_publish_receipt.json"
    claim_id = "1" * 32
    snapshot = {"method_lock_artifact_sha256": lock_hash}
    _write_json(claim, {
        "schema": "stage2-blind-final-generation-claim-v1",
        "claim_id": claim_id, "status": "claimed", "claimed_utc": "2026-08-12T00:00:00+00:00",
        "target": str(final), "authorization_snapshot": snapshot,
    })
    _write_json(seed_commit, {
        "schema": "stage2-blind-final-seed-commit-v1", "claim_id": claim_id,
        "committed_utc": "2026-08-12T00:00:01+00:00", "seed_hex": "2" * 64,
        "seed_source": "system-secure-random-after-method-lock",
        "authorization_snapshot_sha256": lock_module._canonical_hash(snapshot),
        "generation_claim_sha256": hashlib.sha256(claim.read_bytes()).hexdigest(),
    })
    _write_json(receipt, {
        "schema": "stage2-blind-final-publish-receipt-v1",
        "claim_id": claim_id, "status": "published",
        "published_utc": "2026-08-12T00:00:02+00:00",
        "target": str(final),
        "method_lock_sha256": lock_hash,
        "development_design_sha256": "d" * 64,
        "formal_model_sha256": "e" * 64,
        "proposed_treatment": "M_GDRO",
        "selected_nonphysical_baseline": "B3_ERM",
        "proposed_checkpoint_sha256": ["f" * 64] * 5,
        "post_lock_rule": "one blind final test; no tuning after unblinding",
        "scenario_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "metadata_sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
        "generation_claim_sha256": hashlib.sha256(claim.read_bytes()).hexdigest(),
        "seed_commit_sha256": hashlib.sha256(seed_commit.read_bytes()).hexdigest(),
    })
    receipt_payload = json.loads(receipt.read_text(encoding="utf-8"))
    monkeypatch.setattr(
        lock_module, "verify_method_lock",
        lambda _path: {"stage2_root": str(root), "artifact_sha256": lock_hash},
    )
    monkeypatch.setattr(
        "pinn_upqc_stage2.blind_final.verify_published_blind_final",
        lambda *, pre_simulation: {
            "status": "published",
            "claim_id": claim_id,
            "scenario_csv_sha256": receipt_payload["scenario_csv_sha256"],
            "metadata_sha256": receipt_payload["metadata_sha256"],
            "generation_claim_sha256": hashlib.sha256(
                claim.read_bytes()
            ).hexdigest(),
            "seed_commit_sha256": hashlib.sha256(
                seed_commit.read_bytes()
            ).hexdigest(),
            "publish_receipt_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest(),
            "simulation_inventory_verified": True,
        },
    )
    result = lock_module.verify_published_blind_final(
        "lock.json", pre_simulation=False
    )
    assert result["status"] == "published"
    assert result["claim_id"] == claim_id
    assert result["generation_claim_sha256"] == hashlib.sha256(
        claim.read_bytes()
    ).hexdigest()
    assert result["simulation_inventory_verified"] is True
    seed_payload = json.loads(seed_commit.read_text(encoding="utf-8"))
    seed_payload["generation_claim_sha256"] = "b" * 64
    _write_json(seed_commit, seed_payload)
    with pytest.raises(ValueError, match="claim|seed|chain"):
        lock_module.verify_published_blind_final(
            "lock.json", pre_simulation=False
        )
    seed_payload["generation_claim_sha256"] = hashlib.sha256(
        claim.read_bytes()
    ).hexdigest()
    _write_json(seed_commit, seed_payload)
    receipt_payload["unexpected"] = "must-not-be-accepted"
    _write_json(receipt, receipt_payload)
    with pytest.raises(ValueError, match="receipt|chain"):
        lock_module.verify_published_blind_final(
            "lock.json", pre_simulation=False
        )
    receipt_payload.pop("unexpected")
    receipt_payload["seed_commit_sha256"] = "c" * 64
    _write_json(receipt, receipt_payload)
    with pytest.raises(ValueError, match="receipt|seed|chain"):
        lock_module.verify_published_blind_final(
            "lock.json", pre_simulation=False
        )
    receipt_payload["seed_commit_sha256"] = hashlib.sha256(
        seed_commit.read_bytes()
    ).hexdigest()
    receipt_payload["method_lock_sha256"] = "b" * 64
    _write_json(receipt, receipt_payload)
    with pytest.raises(ValueError, match="lock|receipt"):
        lock_module.verify_published_blind_final("lock.json", pre_simulation=False)


def test_lock_publication_is_fixed_one_shot_and_claim_binds_first_bytes(
    tmp_path: Path,
) -> None:
    root = tmp_path / "05_stage2_ood"
    root.mkdir()
    payload = {"artifact_sha256": "a" * 64, "schema": METHOD_LOCK_SCHEMA}
    path = lock_module._publish_method_lock_once(root, payload)
    original = path.read_bytes()
    claim = root / "results" / "method_lock_creation_claim.json"
    receipt = root / "results" / "method_lock_publish_receipt.json"
    claim_payload = json.loads(claim.read_text(encoding="utf-8"))
    receipt_payload = json.loads(receipt.read_text(encoding="utf-8"))
    assert claim_payload["method_lock_artifact_sha256"] == "a" * 64
    assert "method_lock_file_sha256" not in claim_payload
    assert receipt_payload["method_lock_file_sha256"] == \
        hashlib.sha256(original).hexdigest()
    with pytest.raises(ValueError, match="already exists|one-shot"):
        lock_module._publish_method_lock_once(
            root, {"artifact_sha256": "b" * 64, "schema": METHOD_LOCK_SCHEMA}
        )
    assert path.read_bytes() == original


def test_lock_publication_claim_is_append_only_and_binds_external_receipt(
    tmp_path: Path,
) -> None:
    root = tmp_path / "05_stage2_ood"
    root.mkdir()
    payload = {"artifact_sha256": "a" * 64, "schema": METHOD_LOCK_SCHEMA}
    path = lock_module._publish_method_lock_once(root, payload)
    claim_path = root / "results" / "method_lock_creation_claim.json"
    receipt_path = root / "results" / "method_lock_publish_receipt.json"
    claim = json.loads(claim_path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert claim == {
        "schema": "stage2-method-lock-creation-claim-v2",
        "status": "claimed",
        "method_lock_artifact_sha256": "a" * 64,
        "target": str(path),
    }
    assert receipt["status"] == "published"
    assert receipt["creation_claim_sha256"] == hashlib.sha256(
        claim_path.read_bytes()
    ).hexdigest()
    before = claim_path.read_bytes()
    with pytest.raises(ValueError, match="already exists|one-shot"):
        lock_module._publish_method_lock_once(root, payload)
    assert claim_path.read_bytes() == before


def test_code_inventory_refuses_missing_registered_blind_and_matlab_software(
    tmp_path: Path,
) -> None:
    root = tmp_path / "05_stage2_ood"
    package = root / "pinn" / "src" / "pinn_upqc_stage2"
    scripts = root / "pinn" / "scripts"
    package.mkdir(parents=True)
    scripts.mkdir(parents=True)
    (package / "lock.py").write_text("# incomplete\n", encoding="utf-8")
    with pytest.raises(ValueError, match="required.*software|missing"):
        lock_module._expected_code_files(root)


@pytest.mark.parametrize("missing", [
    "matlab/run_stage2_sweep.m",
    "matlab/validate_stage2_final_design.m",
    "matlab/verify_stage2_dataset.m",
    "matlab/upsert_stage2_index.m",
    "matlab/run_stage2_final.ps1",
    "matlab/launch_stage2_final.ps1",
    "matlab/append_stage2_final_attempt.m",
    "matlab/stage2_parameter_map.m",
])
def test_registered_matlab_inventory_requires_every_final_production_file(
    tmp_path: Path, missing: str,
) -> None:
    root = tmp_path / "05_stage2_ood"
    package = root / "pinn/src/pinn_upqc_stage2"
    scripts = root / "pinn/scripts"
    package.mkdir(parents=True)
    scripts.mkdir(parents=True)
    for name in lock_module.REQUIRED_PACKAGE_FILES:
        (package / name).write_text("# registered\n", encoding="utf-8")
    for name in lock_module.REQUIRED_SCRIPT_FILES:
        (scripts / name).write_text("# registered\n", encoding="utf-8")
    required = {
        "matlab/run_stage2_sweep.m",
        "matlab/validate_stage2_final_design.m",
        "matlab/verify_stage2_dataset.m",
        "matlab/upsert_stage2_index.m",
        "matlab/run_stage2_final.ps1",
        "matlab/launch_stage2_final.ps1",
        "matlab/append_stage2_final_attempt.m",
        "matlab/stage2_parameter_map.m",
    }
    for relative in required - {missing}:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("% registered\n", encoding="utf-8")

    with pytest.raises(ValueError, match="required registered software"):
        lock_module._expected_code_files(root)


def test_registered_matlab_inventory_is_exactly_the_eight_production_files(
    tmp_path: Path,
) -> None:
    root = tmp_path / "05_stage2_ood"
    package = root / "pinn/src/pinn_upqc_stage2"
    scripts = root / "pinn/scripts"
    package.mkdir(parents=True)
    scripts.mkdir(parents=True)
    for name in lock_module.REQUIRED_PACKAGE_FILES:
        (package / name).write_text("# registered\n", encoding="utf-8")
    for name in lock_module.REQUIRED_SCRIPT_FILES:
        (scripts / name).write_text("# registered\n", encoding="utf-8")
    expected = {
        "matlab/run_stage2_sweep.m",
        "matlab/validate_stage2_final_design.m",
        "matlab/verify_stage2_dataset.m",
        "matlab/upsert_stage2_index.m",
        "matlab/run_stage2_final.ps1",
        "matlab/launch_stage2_final.ps1",
        "matlab/append_stage2_final_attempt.m",
        "matlab/stage2_parameter_map.m",
    }
    for relative in expected:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("% registered\n", encoding="utf-8")

    actual = lock_module._expected_code_files(root)

    matlab = {
        path.relative_to(root).as_posix()
        for path in actual if path.suffix in {".m", ".ps1"}
    }
    assert matlab == expected


def test_runtime_records_and_manifest_semantics_are_rebuilt_not_hash_only() -> None:
    environment = {
        "python": lock_module.sys.version,
        "platform": lock_module.platform.platform(),
        "torch": torch.__version__, "numpy": lock_module.np.__version__,
        "pid_threads": torch.get_num_threads(),
    }
    gpu = {"device": "cpu", "cuda_available": torch.cuda.is_available()}
    lock_module._validate_runtime_records(environment, gpu, expected_device="cpu")
    forged = dict(environment)
    forged["torch"] = "forged"
    with pytest.raises(ValueError, match="environment|runtime"):
        lock_module._validate_runtime_records(forged, gpu, expected_device="cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime unavailable")
def test_cuda_training_runtime_record_is_exact_and_typed() -> None:
    device = torch.device("cuda")
    properties = torch.cuda.get_device_properties(device)
    environment = {
        "python": lock_module.sys.version,
        "platform": lock_module.platform.platform(),
        "torch": torch.__version__, "numpy": lock_module.np.__version__,
        "pid_threads": torch.get_num_threads(),
    }
    gpu = {
        "name": properties.name,
        "total_memory_bytes": int(properties.total_memory),
        "capability": list(torch.cuda.get_device_capability(device)),
        "cuda_runtime": torch.version.cuda,
    }
    lock_module._validate_runtime_records(
        environment, gpu, expected_device="cuda"
    )
    gpu["total_memory_bytes"] = str(gpu["total_memory_bytes"])
    with pytest.raises(ValueError, match="GPU|runtime"):
        lock_module._validate_runtime_records(
            environment, gpu, expected_device="cuda"
        )


def test_manifest_semantics_rebuild_ids_events_context_groups_and_parameter_count() -> None:
    scenarios = [
        type("S", (), {
            "sid": sid, "config_id": config, "event_id": event,
            "plant_context": lock_module.np.array(context),
            "split": "id_train", "meta": {"scenario_csv_sha256": "d" * 64},
        })()
        for sid, config, event, context in (
            (1, 11, 21, [0.7, 0.8, 0.9, 55.0, 0.8]),
            (2, 12, 22, [0.9, 1.0, 1.1, 65.0, 1.0]),
            (3, 13, 23, [1.1, 1.2, 1.3, 75.0, 1.2]),
            (4, 14, 24, [1.3, 1.4, 1.5, 85.0, 1.4]),
        )
    ]
    expected = lock_module._manifest_semantic_records(
        scenarios, scenarios[:1], scenarios[1:2],
        design_sha256="d" * 64, model_arm="B1",
    )
    forged = copy.deepcopy(expected)
    forged["event_ids"]["train"] = [999]
    with pytest.raises(ValueError, match="manifest.*semantic"):
        lock_module._validate_manifest_semantic_records(forged, expected)


def test_formal_execution_requires_cpu_and_exact_fixed_run_paths(tmp_path: Path) -> None:
    root = tmp_path / "05_stage2_ood"
    report = {"pass": True}
    execution = lock_module._expected_formal_execution(root, report)
    lock_module._validate_formal_execution(execution, root, report)
    forged = copy.deepcopy(execution)
    forged["device"] = "cuda"
    with pytest.raises(ValueError, match="CPU|cpu"):
        lock_module._validate_formal_execution(forged, root, report)


def test_complete_calibrators_are_copied_to_lock_and_content_addressed() -> None:
    ids = tuple(range(1, 251))
    identities = tuple(ScenarioIdentity("d" * 64, value) for value in ids)
    calibrator = MondrianCalibrator(
        schema="stage2-mondrian-conformal-v1", alpha=0.10, epsilon=1.0e-6,
        quantiles={key: lock_module.np.array([1.0, 2.0, 3.0])
                   for key in lock_module.ALL_STRATA},
        counts={key: 50 for key in lock_module.ALL_STRATA},
        calibration_ids=ids,
        calibration_ids_sha256=hashlib.sha256(
            json.dumps(list(ids), separators=(",", ":")).encode("ascii")
        ).hexdigest(),
        calibration_payload_sha256="a" * 64,
        noncalibration_ids_sha256="b" * 64,
        calibration_design_sha256="d" * 64,
        calibration_identities=identities,
        calibration_identities_sha256=hashlib.sha256(json.dumps(
            [{"design_sha256": "d" * 64, "sid": value} for value in ids],
            sort_keys=True, separators=(",", ":")
        ).encode("ascii")).hexdigest(),
        noncalibration_identities_sha256="c" * 64,
    )
    record = _calibrator_record(calibrator)
    records = {name: copy.deepcopy(record) for name in (
        "B1_ERM", "B3_ERM", "B4_ERM", "M_GDRO"
    )}
    payload = {"provenance": {"calibrators": records}}
    assert lock_module._extract_formal_calibrators(payload) == records
    bad = copy.deepcopy(payload)
    bad["provenance"]["calibrators"].pop("B1_ERM")
    with pytest.raises(ValueError, match="calibrator"):
        lock_module._extract_formal_calibrators(bad)


def test_create_method_lock_cli_uses_only_fixed_inventory_paths() -> None:
    script = Path(__file__).parents[1] / "scripts" / "create_method_lock.py"
    spec = importlib.util.spec_from_file_location("create_method_lock_script", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.STAGE2_ROOT == module.PINN_ROOT.parent.resolve()
    with pytest.raises(SystemExit):
        module.main(["--output", "attacker.json"])

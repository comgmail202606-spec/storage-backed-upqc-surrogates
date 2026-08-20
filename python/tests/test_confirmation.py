from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from pinn_upqc_stage2.confirmation import (
    ConfirmationData,
    TreatmentMetrics,
    analyze_confirmation,
    benjamini_hochberg,
    holm_adjust,
    stratified_paired_cluster_bootstrap,
    paired_cluster_sign_flip_p_value,
    validate_confirmation_data,
    write_confirmation_artifact,
)


SEEDS = (17, 41, 73, 101, 137)
STRATA = ("id", "grid", "load", "storage", "compound")


def _treatment(
    name: str,
    scenario_ids: np.ndarray,
    config_ids: np.ndarray,
    strata: np.ndarray,
    *,
    soc: float,
    width: float,
    coverage: float = 1.0,
) -> TreatmentMetrics:
    n = len(scenario_ids)
    covered = np.zeros(n, dtype=bool)
    covered[: round(n * coverage)] = True
    metrics = {
        "soc_rmse": np.full(n, soc),
        "v_pu_rmse": np.full(n, 0.01 if name == "M_GDRO" else 0.011),
        "v_dc_rmse": np.full(n, 0.02 if name == "M_GDRO" else 0.022),
        "event_energy_absolute_error": np.full(
            n, 8.0 if name == "M_GDRO" else 10.0
        ),
        "soc_simultaneous_covered": covered,
        "soc_normalized_width": np.full(n, width),
    }
    return TreatmentMetrics(
        treatment=name,
        scenario_ids=scenario_ids,
        config_ids=config_ids,
        strata=strata,
        metrics=metrics,
        ensemble_seeds=SEEDS,
    )


def _confirmation_data(*, scenarios_per_stratum: int = 50) -> ConfirmationData:
    scenario_ids: list[int] = []
    config_ids: list[int] = []
    labels: list[str] = []
    sid = 1
    config = 100
    for stratum in STRATA:
        for index in range(scenarios_per_stratum):
            scenario_ids.append(sid)
            # Exactly two event scenarios per plant configuration in strict mode.
            config_ids.append(config + index // 2)
            labels.append(stratum)
            sid += 1
        config += 100
    ids = np.asarray(scenario_ids)
    configs = np.asarray(config_ids)
    strata = np.asarray(labels, dtype=object)
    return ConfirmationData(
        schema="stage2-final-scenario-metrics-v1",
        analysis_unit="scenario",
        seed_aggregation="five-member-ensemble-before-scenario-metrics",
        time_aggregation="full-trajectory-before-inference",
        selected_nonphysical_baseline="B3_ERM",
        treatments={
            "B1_ERM": _treatment(
                "B1_ERM", ids, configs, strata, soc=1.0, width=0.90
            ),
            "B3_ERM": _treatment(
                "B3_ERM", ids, configs, strata, soc=0.95, width=0.80
            ),
            "B4_ERM": _treatment(
                "B4_ERM", ids, configs, strata, soc=0.98, width=0.85
            ),
            "M_GDRO": _treatment(
                "M_GDRO", ids, configs, strata, soc=0.80, width=0.70
            ),
        },
    )


def test_holm_and_bh_match_hand_calculated_monotone_adjustments() -> None:
    p_values = {"a": 0.01, "b": 0.04, "c": 0.03}

    assert holm_adjust(p_values) == pytest.approx(
        {"a": 0.03, "b": 0.06, "c": 0.06}
    )
    assert benjamini_hochberg(p_values) == pytest.approx(
        {"a": 0.03, "b": 0.04, "c": 0.04}
    )


def test_cluster_bootstrap_keeps_pairing_and_strata_and_has_exact_constant_ci() -> None:
    candidate = np.asarray([0.8, 0.8, 0.7, 0.7, 0.6, 0.6, 0.5, 0.5])
    baseline = candidate + 0.2
    configs = np.asarray([1, 1, 2, 2, 3, 3, 4, 4])
    strata = np.asarray(["grid"] * 4 + ["load"] * 4, dtype=object)

    result = stratified_paired_cluster_bootstrap(
        candidate,
        baseline,
        config_ids=configs,
        strata=strata,
        included_strata=("grid", "load"),
        n_resamples=250,
        rng=np.random.default_rng(7),
    )

    assert result.estimate == pytest.approx(-0.2)
    assert result.ci_lower == pytest.approx(-0.2)
    assert result.ci_upper == pytest.approx(-0.2)
    assert result.n_clusters == 4
    assert result.n_scenarios == 8


def test_cluster_bootstrap_resamples_clusters_but_preserves_scenario_weighting() -> None:
    class FixedDraw:
        @staticmethod
        def integers(low: int, high: int, size: int) -> np.ndarray:
            del low, high
            assert size == 2
            return np.asarray([0, 1])

    # Config 1 contains three scenarios and config 2 one scenario.  Drawing
    # each cluster once must retain all four scenario observations: mean=-1,
    # not the config-mean average -2.
    result = stratified_paired_cluster_bootstrap(
        np.asarray([0.0, 0.0, 0.0, -4.0]),
        np.zeros(4),
        config_ids=np.asarray([1, 1, 1, 2]),
        strata=np.asarray(["grid"] * 4, dtype=object),
        included_strata=("grid",),
        n_resamples=1,
        rng=FixedDraw(),  # type: ignore[arg-type]
    )

    assert result.estimate == pytest.approx(-1.0)
    assert result.ci_lower == pytest.approx(-1.0)
    assert result.ci_upper == pytest.approx(-1.0)


def test_cluster_sign_flip_strong_constant_negative_effect_has_mc_floor() -> None:
    p_value = paired_cluster_sign_flip_p_value(
        np.full(40, -0.25),
        config_ids=np.arange(1, 41),
        strata=np.repeat(STRATA[1:], 10),
        included_strata=STRATA[1:], n_resamples=10_000,
        rng=np.random.default_rng(17),
    )

    assert p_value == pytest.approx(1 / 10_001)


def test_cluster_sign_flip_zero_effect_is_one() -> None:
    p_value = paired_cluster_sign_flip_p_value(
        np.zeros(40),
        config_ids=np.arange(1, 41),
        strata=np.repeat(STRATA[1:], 10),
        included_strata=STRATA[1:], n_resamples=10_000,
        rng=np.random.default_rng(17),
    )

    assert p_value == 1.0


def test_cluster_sign_flip_symmetric_near_zero_is_not_spuriously_tiny() -> None:
    effects = np.tile(np.asarray([-0.1, 0.1]), 20)
    first = paired_cluster_sign_flip_p_value(
        effects,
        config_ids=np.arange(1, 41),
        strata=np.repeat(STRATA[1:], 10),
        included_strata=STRATA[1:], n_resamples=10_000,
        rng=np.random.default_rng(73),
    )
    second = paired_cluster_sign_flip_p_value(
        effects,
        config_ids=np.arange(1, 41),
        strata=np.repeat(STRATA[1:], 10),
        included_strata=STRATA[1:], n_resamples=10_000,
        rng=np.random.default_rng(73),
    )

    assert first == second
    assert first > 0.25


@pytest.mark.parametrize("break_kind", ["pseudoreplication", "unpaired", "stratum_leak"])
def test_confirmation_rejects_pseudoreplication_unpaired_and_cross_stratum_config(
    break_kind: str,
) -> None:
    data = _confirmation_data(scenarios_per_stratum=4)
    treatments = dict(data.treatments)
    original = treatments["M_GDRO"]
    ids = original.scenario_ids.copy()
    configs = original.config_ids.copy()
    strata = original.strata.copy()
    metrics = dict(original.metrics)
    if break_kind == "pseudoreplication":
        metrics["soc_rmse"] = np.repeat(metrics["soc_rmse"][:, None], 5, axis=1)
    elif break_kind == "unpaired":
        ids[-1] = 99999
    else:
        # Reuse an ID-owned plant configuration in a grid scenario.
        configs[4] = configs[0]
    treatments["M_GDRO"] = TreatmentMetrics(
        original.treatment,
        ids,
        configs,
        strata,
        metrics,
        original.ensemble_seeds,
    )
    broken = ConfirmationData(
        data.schema,
        data.analysis_unit,
        data.seed_aggregation,
        data.time_aggregation,
        data.selected_nonphysical_baseline,
        treatments,
    )

    with pytest.raises(ValueError, match="one value per scenario|paired|strat"):
        validate_confirmation_data(broken, strict_final=False)


def test_confirmatory_gate_passes_all_registered_primary_requirements() -> None:
    result = analyze_confirmation(
        _confirmation_data(), n_resamples=10_000, bootstrap_seed=20260812
    )

    assert result["decision"] == "pass"
    assert result["primary_family"]["holm_fwer"] == 0.05
    assert set(result["primary_family"]["comparisons"]) == {
        "M_GDRO_vs_B1_ERM",
        "M_GDRO_vs_B3_ERM",
    }
    assert all(
        item["relative_improvement"] >= 0.15
        and item["holm_adjusted_ci_upper"] < 0
        for item in result["primary_family"]["comparisons"].values()
    )
    assert result["stratum_robustness"]["passed"]
    assert result["id_noninferiority"]["passed"]
    assert result["uncertainty_gate"]["coverage"]["wilson_lower"] >= 0.85
    assert result["uncertainty_gate"]["width"]["relative_reduction"] >= 0.10
    assert result["key_secondary_family"]["gate_open"]
    assert result["analysis_audit"] == {
        "analysis_unit": "scenario",
        "cluster_unit": "config",
        "seed_is_not_an_analysis_unit": True,
        "time_point_is_not_an_analysis_unit": True,
        "ood_strata_equal_weighted": True,
        "p_value_method":
            "paired-config-cluster-sign-flip-randomization-one-sided",
        "bootstrap_resamples": 10_000,
        "bootstrap_seed": 20260812,
        }


def test_failed_primary_gate_closes_secondary_testing_without_tuning() -> None:
    data = _confirmation_data()
    treatments = dict(data.treatments)
    old = treatments["M_GDRO"]
    metrics = dict(old.metrics)
    metrics["soc_rmse"] = np.full(len(old.scenario_ids), 0.96)
    treatments["M_GDRO"] = TreatmentMetrics(
        old.treatment,
        old.scenario_ids,
        old.config_ids,
        old.strata,
        metrics,
        old.ensemble_seeds,
    )
    broken = ConfirmationData(
        data.schema,
        data.analysis_unit,
        data.seed_aggregation,
        data.time_aggregation,
        data.selected_nonphysical_baseline,
        treatments,
    )

    result = analyze_confirmation(
        broken, n_resamples=10_000, bootstrap_seed=20260812
    )

    assert result["decision"] == "stop"
    assert not result["key_secondary_family"]["gate_open"]
    assert result["key_secondary_family"]["tests"] == {}


def test_uq_failure_closes_key_secondary_family_and_b4_can_be_width_comparator() -> None:
    data = _confirmation_data()
    treatments = dict(data.treatments)
    b4 = treatments["B4_ERM"]
    b4_metrics = dict(b4.metrics)
    b4_metrics["soc_normalized_width"] = np.full(len(b4.scenario_ids), 0.75)
    treatments["B4_ERM"] = TreatmentMetrics(
        b4.treatment, b4.scenario_ids, b4.config_ids, b4.strata,
        b4_metrics, b4.ensemble_seeds,
    )
    candidate = treatments["M_GDRO"]
    candidate_metrics = dict(candidate.metrics)
    candidate_metrics["soc_normalized_width"] = np.full(
        len(candidate.scenario_ids), 0.70
    )
    treatments["M_GDRO"] = TreatmentMetrics(
        candidate.treatment, candidate.scenario_ids, candidate.config_ids,
        candidate.strata, candidate_metrics, candidate.ensemble_seeds,
    )
    input_data = ConfirmationData(
        data.schema, data.analysis_unit, data.seed_aggregation,
        data.time_aggregation, data.selected_nonphysical_baseline, treatments,
    )

    result = analyze_confirmation(
        input_data, n_resamples=10_000, bootstrap_seed=20260812
    )

    width = result["uncertainty_gate"]["width"]
    assert width["comparison_arm"] == "B4_ERM"
    assert not width["passed"]
    assert not result["key_secondary_family"]["gate_open"]
    assert result["key_secondary_family"]["tests"] == {}


def test_id_noninferiority_uses_cluster_bootstrap_ci_not_only_point_estimate() -> None:
    data = _confirmation_data()
    treatments = dict(data.treatments)
    candidate = treatments["M_GDRO"]
    metrics = dict(candidate.metrics)
    soc = metrics["soc_rmse"].copy()
    id_positions = np.flatnonzero(candidate.strata == "id")
    id_configs = np.unique(candidate.config_ids[id_positions])
    for index, config in enumerate(id_configs):
        value = 0.50 if index < len(id_configs) // 2 else 1.50
        soc[(candidate.config_ids == config) & (candidate.strata == "id")] = value
    metrics["soc_rmse"] = soc
    treatments["M_GDRO"] = TreatmentMetrics(
        candidate.treatment, candidate.scenario_ids, candidate.config_ids,
        candidate.strata, metrics, candidate.ensemble_seeds,
    )
    input_data = ConfirmationData(
        data.schema, data.analysis_unit, data.seed_aggregation,
        data.time_aggregation, data.selected_nonphysical_baseline, treatments,
    )

    result = analyze_confirmation(
        input_data, n_resamples=10_000, bootstrap_seed=20260812
    )

    assert result["id_noninferiority"]["relative_degradation"] < 0.05
    assert result["id_noninferiority"]["ci_upper"] > \
        result["id_noninferiority"]["absolute_margin"]
    assert not result["id_noninferiority"]["passed"]


def _json_payload(data: ConfirmationData) -> dict:
    return {
        "schema": data.schema,
        "phase": "formal",
        "analysis_unit": data.analysis_unit,
        "seed_aggregation": data.seed_aggregation,
        "time_aggregation": data.time_aggregation,
        "selected_nonphysical_baseline": data.selected_nonphysical_baseline,
        "treatments": {
            name: {
                "treatment": item.treatment,
                "scenario_ids": item.scenario_ids.tolist(),
                "config_ids": item.config_ids.tolist(),
                "strata": item.strata.tolist(),
                "metrics": {
                    key: value.tolist() for key, value in item.metrics.items()
                },
                "ensemble_seeds": list(item.ensemble_seeds),
            }
            for name, item in data.treatments.items()
        },
        "provenance": {"fixture": "formal-confirmation-test"},
    }


def test_formal_artifact_hashes_its_input_and_enforces_40_scenarios_per_stratum(
    tmp_path: Path,
) -> None:
    source = tmp_path / "formal_scenario_metrics.json"
    source.write_text(
        json.dumps(_json_payload(_confirmation_data(scenarios_per_stratum=40))),
        encoding="utf-8",
    )
    output = tmp_path / "formal_gate.json"

    artifact = write_confirmation_artifact(
        source,
        output,
        phase="formal",
        n_resamples=10_000,
        bootstrap_seed=20260812,
    )

    assert output.is_file()
    assert artifact["phase"] == "formal"
    assert artifact["decision"] == "pass"
    evidence = artifact["evidence"]["files"]
    assert evidence == [{
        "path": str(source.resolve()),
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "size_bytes": source.stat().st_size,
    }]

    wrong_count = tmp_path / "wrong_count.json"
    wrong_count.write_text(
        json.dumps(_json_payload(_confirmation_data(scenarios_per_stratum=50))),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="40 scenarios/stratum"):
        write_confirmation_artifact(
            wrong_count, output, phase="formal", n_resamples=10_000
        )


def test_final_artifact_entry_refuses_to_run_without_existing_method_lock(
    tmp_path: Path,
) -> None:
    source = tmp_path / "final_scenario_metrics.json"
    source.write_text(
        json.dumps(_json_payload(_confirmation_data())), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="existing method lock"):
        write_confirmation_artifact(
            source,
            tmp_path / "final_gate.json",
            phase="final",
            n_resamples=10_000,
        )


def test_public_final_confirmation_has_no_path_or_statistics_injection() -> None:
    assert tuple(inspect.signature(write_confirmation_artifact).parameters) == (
        "input_path", "output_path", "phase", "method_lock_path",
        "n_resamples", "bootstrap_seed",
    )
    from pinn_upqc_stage2.confirmation import write_final_confirmation_artifact
    assert tuple(inspect.signature(write_final_confirmation_artifact).parameters) == ()


def test_public_final_confirmation_uses_only_canonical_metrics_and_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pinn_upqc_stage2 import confirmation
    root = tmp_path / "05_stage2_ood"
    source = root / "results/final/final_scenario_metrics.json"
    output = root / "results/final/gate_decision.json"
    lock = root / "results/method_lock.json"
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps({"phase": "final"}), encoding="utf-8")
    lock.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(confirmation, "_PRODUCTION_STAGE2_ROOT", root)
    called: dict[str, object] = {}

    def validate(metrics_path: Path, method_lock_path: Path) -> dict:
        called["metrics"] = Path(metrics_path).resolve()
        called["lock"] = Path(method_lock_path).resolve()
        return _json_payload(_confirmation_data()) | {"phase": "final"}

    monkeypatch.setattr(
        "pinn_upqc_stage2.final_evaluation.validate_canonical_final_metrics",
        validate,
    )
    monkeypatch.setattr(
        confirmation, "write_confirmation_artifact",
        lambda input_path, output_path, **kwargs: (
            called.update({"input": Path(input_path).resolve(),
                           "output": Path(output_path).resolve(), **kwargs})
            or {"decision": "pass"}
        ),
    )

    result = confirmation.write_final_confirmation_artifact()

    assert result == {"decision": "pass"}
    assert called["input"] == source.resolve()
    assert called["output"] == output.resolve()
    assert called["phase"] == "final"
    assert called["method_lock_path"] == lock.resolve()
    assert called["n_resamples"] == 10_000
    assert called["bootstrap_seed"] == 20260812


def test_final_artifact_uses_post_publication_verification_not_generation_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pinn_upqc_stage2 import confirmation
    root = tmp_path / "05_stage2_ood"
    source = root / "results/final/final_scenario_metrics.json"
    output = root / "results/final/gate_decision.json"
    lock = root / "results/method_lock.json"
    source.parent.mkdir(parents=True)
    source.write_text("{}\n", encoding="utf-8")
    lock.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(confirmation, "_PRODUCTION_STAGE2_ROOT", root)
    called = {"published": False}

    def published(_path: object, *, pre_simulation: bool) -> dict[str, object]:
        assert pre_simulation is False
        called["published"] = True
        return {"status": "published"}

    monkeypatch.setattr(
        "pinn_upqc_stage2.lock.verify_published_blind_final", published
    )
    monkeypatch.setattr(
        "pinn_upqc_stage2.lock.authorize_blind_final",
        lambda _path: (_ for _ in ()).throw(AssertionError("pre-generation called")),
    )
    with pytest.raises(ValueError):
        write_confirmation_artifact(
            source, output, phase="final", method_lock_path=lock
        )
    assert called["published"] is True


def test_final_confirmation_consumes_only_validated_memory_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pinn_upqc_stage2 import confirmation
    root = tmp_path / "05_stage2_ood"
    source = root / "results/final/final_scenario_metrics.json"
    output = root / "results/final/gate_decision.json"
    lock = root / "results/method_lock.json"
    source.parent.mkdir(parents=True)
    lock.write_text("{}\n", encoding="utf-8")
    stop_payload = _json_payload(_confirmation_data()) | {"phase": "final"}
    stop_payload["treatments"]["M_GDRO"]["metrics"]["soc_rmse"] = \
        [0.96] * 250
    stop_bytes = (json.dumps(stop_payload, sort_keys=True) + "\n").encode()
    source.write_bytes(stop_bytes)
    pass_payload = _json_payload(_confirmation_data()) | {"phase": "final"}
    monkeypatch.setattr(confirmation, "_PRODUCTION_STAGE2_ROOT", root)
    monkeypatch.setattr(
        "pinn_upqc_stage2.lock.verify_published_blind_final",
        lambda _path, *, pre_simulation: {"status": "published"},
    )

    def validate(_metrics: Path, _lock: Path) -> dict:
        source.write_text(json.dumps(pass_payload), encoding="utf-8")
        return stop_payload

    monkeypatch.setattr(
        "pinn_upqc_stage2.final_evaluation.validate_canonical_final_metrics",
        validate,
    )

    result = write_confirmation_artifact(
        source, output, phase="final", method_lock_path=lock,
    )

    assert result["decision"] == "stop"
    assert result["evidence"]["files"] == [{
        "path": str(source.resolve()),
        "sha256": hashlib.sha256(stop_bytes).hexdigest(),
        "size_bytes": len(stop_bytes),
    }]


def test_formal_artifact_rejects_missing_phase_and_provenance(tmp_path: Path) -> None:
    payload = _json_payload(_confirmation_data(scenarios_per_stratum=40))
    payload.pop("phase")
    source = tmp_path / "formal_scenario_metrics.json"
    source.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="phase.*formal|formal.*phase"):
        write_confirmation_artifact(
            source, tmp_path / "gate.json", phase="formal",
            n_resamples=10_000, bootstrap_seed=20260812,
        )

    payload["phase"] = "formal"
    payload.pop("provenance")
    source.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        write_confirmation_artifact(
            source, tmp_path / "gate.json", phase="formal",
            n_resamples=10_000, bootstrap_seed=20260812,
        )


def test_final_entry_verifies_lock_before_parsing_unblinded_metrics(
    tmp_path: Path,
) -> None:
    source = tmp_path / "malformed_final_metrics.json"
    source.write_text("not-json", encoding="utf-8")

    with pytest.raises(ValueError, match="existing method lock"):
        write_confirmation_artifact(
            source,
            tmp_path / "final_gate.json",
            phase="final",
            n_resamples=10_000,
        )

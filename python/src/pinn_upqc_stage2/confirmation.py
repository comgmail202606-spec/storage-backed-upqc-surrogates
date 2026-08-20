"""Pre-registered Stage-2 blind confirmation statistics.

Inputs are already ensemble-aggregated, scenario-level endpoint vectors.  The
module never accepts seed or time axes as inferential replicates.  Repeated
events are retained within a plant-configuration cluster and bootstrap
resampling is stratified over the four OOD regimes.
"""

from __future__ import annotations

import json
import hashlib
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .metrics import wilson_interval


CONFIRMATION_SCHEMA = "stage2-confirmation-statistics-v1"
METRICS_SCHEMA = "stage2-final-scenario-metrics-v1"
REGISTERED_SEEDS = (17, 41, 73, 101, 137)
FORMAL_BOOTSTRAP_SEED = 20260812
FORMAL_BOOTSTRAP_RESAMPLES = 10_000
_PRODUCTION_STAGE2_ROOT = Path(__file__).resolve().parents[3]
FINAL_METRICS_RELATIVE = Path("results/final/final_scenario_metrics.json")
FINAL_GATE_RELATIVE = Path("results/final/gate_decision.json")
FINAL_LOCK_RELATIVE = Path("results/method_lock.json")
ALL_STRATA = ("id", "grid", "load", "storage", "compound")
OOD_STRATA = ("grid", "load", "storage", "compound")
REQUIRED_METRICS = (
    "soc_rmse",
    "v_pu_rmse",
    "v_dc_rmse",
    "event_energy_absolute_error",
    "soc_simultaneous_covered",
    "soc_normalized_width",
)


@dataclass(frozen=True)
class TreatmentMetrics:
    treatment: str
    scenario_ids: np.ndarray
    config_ids: np.ndarray
    strata: np.ndarray
    metrics: Mapping[str, np.ndarray]
    ensemble_seeds: tuple[int, ...]


@dataclass(frozen=True)
class ConfirmationData:
    schema: str
    analysis_unit: str
    seed_aggregation: str
    time_aggregation: str
    selected_nonphysical_baseline: str
    treatments: Mapping[str, TreatmentMetrics]
    phase: str = ""
    provenance: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float
    ci_lower: float
    ci_upper: float
    p_value_less: float
    n_scenarios: int
    n_clusters: int
    n_resamples: int


def _finite_p_values(values: Mapping[str, float]) -> dict[str, float]:
    result: dict[str, float] = {}
    for name, raw in values.items():
        value = float(raw)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("p-values must be finite values in [0,1]")
        result[str(name)] = value
    if not result:
        raise ValueError("at least one p-value is required")
    return result


def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values, returned in input-key order."""
    values = _finite_p_values(p_values)
    ranked = sorted(values, key=lambda name: (values[name], name))
    adjusted: dict[str, float] = {}
    running = 0.0
    count = len(ranked)
    for rank, name in enumerate(ranked):
        running = max(running, (count - rank) * values[name])
        adjusted[name] = min(1.0, running)
    return {name: adjusted[name] for name in values}


def benjamini_hochberg(p_values: Mapping[str, float]) -> dict[str, float]:
    """Benjamini-Hochberg adjusted p-values, returned in input-key order."""
    values = _finite_p_values(p_values)
    ranked = sorted(values, key=lambda name: (values[name], name))
    adjusted: dict[str, float] = {}
    running = 1.0
    count = len(ranked)
    for rank in range(count, 0, -1):
        name = ranked[rank - 1]
        running = min(running, values[name] * count / rank)
        adjusted[name] = min(1.0, running)
    return {name: adjusted[name] for name in values}


def _one_dimensional_finite(value: object, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain one finite value per scenario")
    return array


def _positive_ids(value: object, n: int, name: str, *, unique: bool) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != 1 or len(raw) != n:
        raise ValueError(f"{name} must contain one value per scenario")
    result: list[int] = []
    for item in raw.tolist():
        if isinstance(item, bool):
            raise ValueError(f"{name} must contain positive integers")
        try:
            number = float(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain positive integers") from exc
        integer = int(number)
        if not math.isfinite(number) or integer != number or integer <= 0:
            raise ValueError(f"{name} must contain positive integers")
        result.append(integer)
    if unique and len(set(result)) != len(result):
        raise ValueError(f"duplicate {name}")
    return np.asarray(result, dtype=np.int64)


def validate_confirmation_data(
    data: ConfirmationData, *, strict_final: bool = True
) -> dict[str, TreatmentMetrics]:
    """Fail closed unless treatment rows are paired scenario-for-scenario."""
    if data.schema != METRICS_SCHEMA:
        raise ValueError(f"confirmation data schema must be {METRICS_SCHEMA!r}")
    if data.analysis_unit != "scenario":
        raise ValueError("analysis_unit must be scenario; pseudo-replication is forbidden")
    if data.seed_aggregation != "five-member-ensemble-before-scenario-metrics":
        raise ValueError("seed ensemble must be aggregated before scenario metrics")
    if data.time_aggregation != "full-trajectory-before-inference":
        raise ValueError("time must be aggregated within full trajectories")
    baseline = str(data.selected_nonphysical_baseline)
    if baseline not in {"B3_ERM", "B4_ERM"}:
        raise ValueError("selected nonphysical baseline must be B3_ERM or B4_ERM")
    required = {"M_GDRO", "B1_ERM", "B3_ERM", "B4_ERM"}
    if set(data.treatments) != required:
        raise ValueError(f"treatments must define exactly {sorted(required)}")

    canonical: dict[str, TreatmentMetrics] = {}
    reference: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    for treatment in ("M_GDRO", "B1_ERM", "B3_ERM", "B4_ERM"):
        item = data.treatments[treatment]
        if item.treatment != treatment:
            raise ValueError("treatment key and recorded treatment are not paired")
        if tuple(item.ensemble_seeds) != REGISTERED_SEEDS:
            raise ValueError("every metric must use the registered five-seed ensemble")
        n = len(np.asarray(item.scenario_ids))
        ids = _positive_ids(item.scenario_ids, n, "scenario_ids", unique=True)
        configs = _positive_ids(item.config_ids, n, "config_ids", unique=False)
        labels = np.asarray(item.strata, dtype=object)
        if labels.ndim != 1 or len(labels) != n:
            raise ValueError("strata must contain one value per scenario")
        labels = np.asarray([str(value).strip() for value in labels], dtype=object)
        if any(value not in ALL_STRATA for value in labels):
            raise ValueError("unknown confirmation stratum")
        config_owner: dict[int, str] = {}
        for config, stratum in zip(configs, labels, strict=True):
            prior = config_owner.get(int(config))
            if prior is not None and prior != stratum:
                raise ValueError("plant config cannot leak across strata")
            config_owner[int(config)] = str(stratum)
        metrics: dict[str, np.ndarray] = {}
        if set(item.metrics) != set(REQUIRED_METRICS):
            raise ValueError(f"metrics must define exactly {list(REQUIRED_METRICS)}")
        for name in REQUIRED_METRICS:
            array = np.asarray(item.metrics[name])
            if array.ndim != 1 or len(array) != n:
                raise ValueError(f"{name} must contain one value per scenario")
            if name == "soc_simultaneous_covered":
                if array.dtype.kind != "b":
                    raise ValueError("coverage must be one boolean per scenario")
                metrics[name] = array.astype(bool, copy=False)
            else:
                metrics[name] = _one_dimensional_finite(array, name)
                if np.any(metrics[name] < 0):
                    raise ValueError(f"{name} cannot be negative")
        if strict_final:
            counts = {value: int(np.count_nonzero(labels == value)) for value in ALL_STRATA}
            if counts != {value: 50 for value in ALL_STRATA}:
                raise ValueError(f"blind confirmation requires 50 scenarios/stratum: {counts}")
            unique_configs = {
                value: len(set(configs[labels == value].tolist())) for value in ALL_STRATA
            }
            if any(count < 25 for count in unique_configs.values()):
                raise ValueError("blind confirmation requires >=25 configs per stratum")
        if reference is None:
            reference = ids, configs, labels
        elif not (
            np.array_equal(ids, reference[0])
            and np.array_equal(configs, reference[1])
            and np.array_equal(labels, reference[2])
        ):
            raise ValueError("treatment metrics are not paired scenario-for-scenario")
        canonical[treatment] = TreatmentMetrics(
            treatment, ids, configs, labels, metrics, tuple(item.ensemble_seeds)
        )
    return canonical


def validate_development_baseline_selection(data: ConfirmationData) -> str:
    """Recompute the registered B3/B4 choice from four OOD development strata."""
    values = validate_confirmation_data(data, strict_final=False)
    scores: dict[str, float] = {}
    for name in ("B3_ERM", "B4_ERM"):
        treatment = values[name]
        scores[name] = _equal_stratum_mean(
            treatment.metrics["soc_rmse"], treatment.strata, OOD_STRATA
        )
    expected = min(scores, key=lambda name: (scores[name], name))
    if data.selected_nonphysical_baseline != expected:
        raise ValueError(
            "selected nonphysical baseline does not match development data"
        )
    return expected


def _equal_stratum_mean(values: np.ndarray, labels: np.ndarray,
                        strata: Sequence[str]) -> float:
    return float(np.mean([np.mean(values[labels == stratum]) for stratum in strata]))


def _paired_cluster_effects(
    difference: np.ndarray, configs: np.ndarray, labels: np.ndarray,
    selected: Sequence[str],
) -> dict[str, np.ndarray]:
    config_owner: dict[int, str] = {}
    for config, stratum in zip(configs, labels, strict=True):
        prior = config_owner.get(int(config))
        if prior is not None and prior != stratum:
            raise ValueError("plant config cannot leak across analysis strata")
        config_owner[int(config)] = str(stratum)
    return {
        stratum: np.asarray([
            np.mean(difference[(labels == stratum) & (configs == config)])
            for config in np.unique(configs[labels == stratum])
        ], dtype=np.float64)
        for stratum in selected
    }


def paired_cluster_sign_flip_p_value(
    difference: object,
    *,
    config_ids: object,
    strata: object,
    included_strata: Sequence[str] = OOD_STRATA,
    n_resamples: int = 10_000,
    rng: np.random.Generator | None = None,
) -> float:
    """One-sided paired config-cluster randomization p-value."""
    if isinstance(n_resamples, bool) or int(n_resamples) < 1:
        raise ValueError("n_resamples must be a positive integer")
    effects = _one_dimensional_finite(difference, "paired difference")
    configs = _positive_ids(config_ids, len(effects), "config_ids", unique=False)
    labels = np.asarray(strata, dtype=object)
    if labels.ndim != 1 or len(labels) != len(effects):
        raise ValueError("strata must contain one value per paired scenario")
    labels = np.asarray([str(value) for value in labels], dtype=object)
    selected = tuple(str(value) for value in included_strata)
    if not selected or len(set(selected)) != len(selected) \
            or any(not np.any(labels == stratum) for stratum in selected):
        raise ValueError("included_strata must be unique, non-empty, and observed")
    clusters = _paired_cluster_effects(effects, configs, labels, selected)
    observed = float(np.mean([np.mean(clusters[stratum]) for stratum in selected]))
    generator = rng or np.random.default_rng(0)
    count = 0
    for _ in range(int(n_resamples)):
        null_strata = []
        for stratum in selected:
            values = clusters[stratum]
            signs = 2 * generator.integers(0, 2, size=len(values)) - 1
            null_strata.append(float(np.mean(values * signs)))
        if float(np.mean(null_strata)) <= observed:
            count += 1
    return (1.0 + count) / (int(n_resamples) + 1.0)


def stratified_paired_cluster_bootstrap(
    candidate: object,
    baseline: object,
    *,
    config_ids: object,
    strata: object,
    included_strata: Sequence[str] = OOD_STRATA,
    n_resamples: int = 10_000,
    rng: np.random.Generator | None = None,
) -> BootstrapResult:
    """Bootstrap a paired candidate-minus-baseline endpoint by plant config."""
    if isinstance(n_resamples, bool) or int(n_resamples) < 1:
        raise ValueError("n_resamples must be a positive integer")
    a = _one_dimensional_finite(candidate, "candidate")
    b = _one_dimensional_finite(baseline, "baseline")
    if b.shape != a.shape:
        raise ValueError("paired candidate and baseline shapes must match")
    configs = _positive_ids(config_ids, len(a), "config_ids", unique=False)
    labels = np.asarray(strata, dtype=object)
    if labels.ndim != 1 or len(labels) != len(a):
        raise ValueError("strata must contain one value per paired scenario")
    labels = np.asarray([str(value) for value in labels], dtype=object)
    selected = tuple(str(value) for value in included_strata)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("included_strata must be unique and non-empty")
    if any(not np.any(labels == stratum) for stratum in selected):
        raise ValueError("every included stratum must contain paired scenarios")
    difference = a - b
    estimate = _equal_stratum_mean(difference, labels, selected)
    generator = rng or np.random.default_rng(0)
    cluster_means = _paired_cluster_effects(
        difference, configs, labels, selected
    )
    cluster_values: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for stratum in selected:
        mask = labels == stratum
        unique = np.unique(configs[mask])
        means = cluster_means[stratum]
        counts = np.asarray([
            np.count_nonzero(mask & (configs == config)) for config in unique
        ], dtype=np.int64)
        cluster_values[stratum] = means, counts
    draws = np.empty(int(n_resamples), dtype=np.float64)
    for index in range(int(n_resamples)):
        values = []
        for stratum in selected:
            means, counts = cluster_values[stratum]
            sampled = generator.integers(0, len(means), size=len(means))
            values.append(float(np.average(means[sampled], weights=counts[sampled])))
        draws[index] = float(np.mean(values))
    lower, upper = np.quantile(draws, (0.025, 0.975), method="linear")
    p_value = paired_cluster_sign_flip_p_value(
        difference, config_ids=configs, strata=labels,
        included_strata=selected, n_resamples=int(n_resamples), rng=generator,
    )
    mask = np.isin(labels, selected)
    return BootstrapResult(
        estimate=estimate,
        ci_lower=float(lower),
        ci_upper=float(upper),
        p_value_less=p_value,
        n_scenarios=int(np.count_nonzero(mask)),
        n_clusters=sum(len(value[0]) for value in cluster_values.values()),
        n_resamples=int(n_resamples),
    )


def _primary_comparison(
    candidate: TreatmentMetrics,
    baseline: TreatmentMetrics,
    *,
    n_resamples: int,
    seed: int,
) -> tuple[dict[str, Any], BootstrapResult]:
    labels = candidate.strata
    candidate_soc = candidate.metrics["soc_rmse"]
    baseline_soc = baseline.metrics["soc_rmse"]
    candidate_mean = _equal_stratum_mean(candidate_soc, labels, OOD_STRATA)
    baseline_mean = _equal_stratum_mean(baseline_soc, labels, OOD_STRATA)
    result = stratified_paired_cluster_bootstrap(
        candidate_soc,
        baseline_soc,
        config_ids=candidate.config_ids,
        strata=labels,
        included_strata=OOD_STRATA,
        n_resamples=n_resamples,
        rng=np.random.default_rng(seed),
    )
    relative = (baseline_mean - candidate_mean) / baseline_mean \
        if baseline_mean > 0 else 0.0
    return {
        "candidate_equal_stratum_soc_rmse": candidate_mean,
        "baseline_equal_stratum_soc_rmse": baseline_mean,
        "difference": result.estimate,
        "relative_improvement": float(relative),
        "ci_lower": result.ci_lower,
        "ci_upper": result.ci_upper,
        "raw_p_value": result.p_value_less,
        "n_scenarios": result.n_scenarios,
        "n_config_clusters": result.n_clusters,
    }, result


def _stratum_robustness(candidate: TreatmentMetrics,
                         comparisons: Sequence[TreatmentMetrics]) -> dict[str, Any]:
    detail: dict[str, dict[str, float]] = {}
    passed = True
    for baseline in comparisons:
        gains: dict[str, float] = {}
        for stratum in OOD_STRATA:
            mask = candidate.strata == stratum
            proposed = float(np.mean(candidate.metrics["soc_rmse"][mask]))
            reference = float(np.mean(baseline.metrics["soc_rmse"][mask]))
            gains[stratum] = (reference - proposed) / reference if reference > 0 else 0.0
        detail[baseline.treatment] = gains
        improved = sum(value > 0 for value in gains.values())
        passed = passed and improved >= 3 and min(gains.values()) >= -0.10
    return {"passed": bool(passed), "comparisons": detail}


def _id_noninferiority(candidate: TreatmentMetrics,
                       baseline: TreatmentMetrics, *, n_resamples: int,
                       seed: int) -> dict[str, Any]:
    mask = candidate.strata == "id"
    proposed = float(np.mean(candidate.metrics["soc_rmse"][mask]))
    reference = float(np.mean(baseline.metrics["soc_rmse"][mask]))
    degradation = (proposed - reference) / reference if reference > 0 else math.inf
    difference = candidate.metrics["soc_rmse"] - baseline.metrics["soc_rmse"]
    clusters = np.unique(candidate.config_ids[mask])
    cluster_differences = np.asarray([
        np.mean(difference[mask & (candidate.config_ids == config)])
        for config in clusters
    ])
    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples, dtype=np.float64)
    for index in range(n_resamples):
        sampled = rng.integers(0, len(clusters), len(clusters))
        draws[index] = float(np.mean(cluster_differences[sampled]))
    ci_upper = float(np.quantile(draws, 0.95, method="linear"))
    absolute_margin = 0.05 * reference
    return {
        "passed": bool(ci_upper <= absolute_margin),
        "relative_degradation": float(degradation),
        "difference": float(np.mean(difference[mask])),
        "ci_upper": ci_upper,
        "absolute_margin": float(absolute_margin),
        "margin": 0.05,
    }


def analyze_confirmation(
    data: ConfirmationData,
    *,
    n_resamples: int = 10_000,
    bootstrap_seed: int = 20260812,
    strict_final: bool = True,
    phase: str = "final",
) -> dict[str, Any]:
    """Apply the locked Q2 success gate to one final scenario-metric table."""
    if int(n_resamples) < 10_000:
        raise ValueError("confirmatory bootstrap requires at least 10000 resamples")
    phase_token = str(phase).strip().lower()
    if phase_token not in {"formal", "final"}:
        raise ValueError("confirmation phase must be formal or final")
    values = validate_confirmation_data(data, strict_final=strict_final)
    if phase_token == "formal":
        validate_development_baseline_selection(data)
    proposed = values["M_GDRO"]
    baselines = [values["B1_ERM"], values[data.selected_nonphysical_baseline]]
    primary: dict[str, dict[str, Any]] = {}
    raw_p: dict[str, float] = {}
    for offset, baseline in enumerate(baselines):
        name = f"M_GDRO_vs_{baseline.treatment}"
        item, result = _primary_comparison(
            proposed,
            baseline,
            n_resamples=int(n_resamples),
            seed=int(bootstrap_seed) + offset,
        )
        primary[name] = item
        raw_p[name] = result.p_value_less
    holm = holm_adjust(raw_p)
    ordered = sorted(primary, key=lambda name: (raw_p[name], name))
    for name, item in primary.items():
        item["holm_adjusted_p_value"] = holm[name]
        # Holm-compatible one-sided percentile upper bound.  The most
        # significant of two hypotheses uses alpha/2; the second uses alpha.
        rank = ordered.index(name)
        alpha = 0.05 / (len(primary) - rank)
        baseline = baselines[list(primary).index(name)]
        # Recreate the registered percentile bound at confidence 1-alpha.
        # The public result carries 95% CI; an extra deterministic bootstrap is
        # used here solely for the family-adjusted one-sided upper bound.
        candidate_values = proposed.metrics["soc_rmse"]
        baseline_values = baseline.metrics["soc_rmse"]
        differences = candidate_values - baseline_values
        rng_bound = np.random.default_rng(int(bootstrap_seed) + 200 + rank)
        clusters_by_stratum: dict[str, np.ndarray] = {}
        for stratum in OOD_STRATA:
            mask = proposed.strata == stratum
            clusters = np.unique(proposed.config_ids[mask])
            clusters_by_stratum[stratum] = np.asarray([
                np.mean(differences[mask & (proposed.config_ids == config)])
                for config in clusters
            ])
        family_draws = np.empty(int(n_resamples), dtype=np.float64)
        for draw_index in range(int(n_resamples)):
            stratum_draws = []
            for stratum in OOD_STRATA:
                clusters = clusters_by_stratum[stratum]
                sampled = rng_bound.integers(0, len(clusters), len(clusters))
                stratum_draws.append(float(np.mean(clusters[sampled])))
            family_draws[draw_index] = float(np.mean(stratum_draws))
        item["holm_adjusted_ci_upper"] = float(
            np.quantile(family_draws, 1.0 - alpha, method="linear")
        )
        item["passed"] = bool(
            item["relative_improvement"] >= 0.15
            and item["holm_adjusted_ci_upper"] < 0
            and holm[name] <= 0.05
        )
        item["holm_local_alpha"] = alpha
    primary_pass = all(item["passed"] for item in primary.values())
    robustness = _stratum_robustness(proposed, baselines)
    noninferiority = _id_noninferiority(
        proposed, values["B1_ERM"], n_resamples=int(n_resamples),
        seed=int(bootstrap_seed) + 50,
    )

    ood = np.isin(proposed.strata, OOD_STRATA)
    successes = int(np.count_nonzero(
        proposed.metrics["soc_simultaneous_covered"][ood]
    ))
    total = int(np.count_nonzero(ood))
    lower, upper = wilson_interval(successes, total)
    coverage_pass = lower >= 0.85
    valid_baselines: list[TreatmentMetrics] = []
    width_baselines = [
        values["B1_ERM"], values["B3_ERM"], values["B4_ERM"]
    ]
    for baseline in width_baselines:
        count = int(np.count_nonzero(
            baseline.metrics["soc_simultaneous_covered"][ood]
        ))
        baseline_lower, _ = wilson_interval(count, total)
        if baseline_lower >= 0.85:
            valid_baselines.append(baseline)
    if valid_baselines:
        strongest = min(
            valid_baselines,
            key=lambda value: float(np.mean(value.metrics["soc_normalized_width"][ood])),
        )
        proposed_width = float(np.mean(proposed.metrics["soc_normalized_width"][ood]))
        baseline_width = float(np.mean(strongest.metrics["soc_normalized_width"][ood]))
        reduction = (baseline_width - proposed_width) / baseline_width
        width_pass = reduction >= 0.10
        comparison = strongest.treatment
    else:
        proposed_width = float(np.mean(proposed.metrics["soc_normalized_width"][ood]))
        baseline_width, reduction, width_pass, comparison = math.nan, math.nan, False, None
    uncertainty = {
        "passed": bool(coverage_pass and width_pass),
        "coverage": {
            "passed": bool(coverage_pass), "successes": successes, "n": total,
            "rate": successes / total, "wilson_lower": float(lower),
            "wilson_upper": float(upper), "required_lower": 0.85,
        },
        "width": {
            "passed": bool(width_pass), "comparison_arm": comparison,
            "proposed": proposed_width, "baseline": baseline_width,
            "relative_reduction": float(reduction), "required_reduction": 0.10,
        },
    }
    key_gate = bool(
        primary_pass and robustness["passed"] and noninferiority["passed"]
        and uncertainty["passed"]
    )
    key_tests: dict[str, Any] = {}
    if key_gate:
        key_raw: dict[str, float] = {}
        for baseline in baselines:
            for metric in ("event_energy_absolute_error", "v_pu_rmse", "v_dc_rmse"):
                name = f"{metric}_M_GDRO_vs_{baseline.treatment}"
                result = stratified_paired_cluster_bootstrap(
                    proposed.metrics[metric], baseline.metrics[metric],
                    config_ids=proposed.config_ids, strata=proposed.strata,
                    included_strata=OOD_STRATA, n_resamples=int(n_resamples),
                    rng=np.random.default_rng(int(bootstrap_seed) + len(key_raw) + 10),
                )
                key_tests[name] = {
                    "difference": result.estimate, "ci_lower": result.ci_lower,
                    "ci_upper": result.ci_upper, "raw_p_value": result.p_value_less,
                }
                key_raw[name] = result.p_value_less
        adjusted = holm_adjust(key_raw)
        for name in key_tests:
            key_tests[name]["holm_adjusted_p_value"] = adjusted[name]
    all_pass = bool(
        primary_pass and robustness["passed"] and noninferiority["passed"]
        and uncertainty["passed"]
    )
    return {
        "schema": CONFIRMATION_SCHEMA,
        "phase": phase_token,
        "decision": "pass" if all_pass else "stop",
        "rule": (
            "locked-formal-development-confirmation"
            if phase_token == "formal"
            else "locked-blind-confirmation-no-post-unblinding-tuning"
        ),
        "registered_ensemble_seeds": list(REGISTERED_SEEDS),
        "selected_nonphysical_baseline": data.selected_nonphysical_baseline,
        "primary_family": {
            "passed": bool(primary_pass), "holm_fwer": 0.05,
            "comparisons": primary,
        },
        "stratum_robustness": robustness,
        "id_noninferiority": noninferiority,
        "uncertainty_gate": uncertainty,
        "key_secondary_family": {
            "gate_open": key_gate, "holm_fwer": 0.05, "tests": key_tests,
        },
        "exploratory_policy": {"method": "benjamini-hochberg", "fdr": 0.05},
        "analysis_audit": {
            "analysis_unit": "scenario", "cluster_unit": "config",
            "seed_is_not_an_analysis_unit": True,
            "time_point_is_not_an_analysis_unit": True,
            "ood_strata_equal_weighted": True,
            "p_value_method":
                "paired-config-cluster-sign-flip-randomization-one-sided",
            "bootstrap_resamples": int(n_resamples),
            "bootstrap_seed": int(bootstrap_seed),
        },
    }


def _confirmation_data_from_payload(payload: Mapping[str, Any]) -> ConfirmationData:
    """Parse an already authenticated scenario-metric payload in memory."""
    if not isinstance(payload, dict) or not isinstance(payload.get("treatments"), dict):
        raise ValueError("confirmation input JSON must contain treatments")
    treatments: dict[str, TreatmentMetrics] = {}
    for name, raw in payload["treatments"].items():
        if not isinstance(raw, dict) or not isinstance(raw.get("metrics"), dict):
            raise ValueError("each treatment must contain scenario metrics")
        treatments[name] = TreatmentMetrics(
            treatment=str(raw.get("treatment", name)),
            scenario_ids=np.asarray(raw.get("scenario_ids")),
            config_ids=np.asarray(raw.get("config_ids")),
            strata=np.asarray(raw.get("strata"), dtype=object),
            metrics={key: np.asarray(value) for key, value in raw["metrics"].items()},
            ensemble_seeds=tuple(raw.get("ensemble_seeds", ())),
        )
    return ConfirmationData(
        schema=str(payload.get("schema", "")),
        analysis_unit=str(payload.get("analysis_unit", "")),
        seed_aggregation=str(payload.get("seed_aggregation", "")),
        time_aggregation=str(payload.get("time_aggregation", "")),
        selected_nonphysical_baseline=str(
            payload.get("selected_nonphysical_baseline", "")
        ),
        treatments=treatments,
        phase=str(payload.get("phase", "")),
        provenance=(payload.get("provenance")
                    if isinstance(payload.get("provenance"), dict) else None),
    )


def confirmation_data_from_json(path: str | Path) -> ConfirmationData:
    """Load an explicit scenario-metric artifact without interpreting raw arrays."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return _confirmation_data_from_payload(payload)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(json.dumps(
                payload, indent=2, sort_keys=True, ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8") + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def write_confirmation_artifact(
    input_path: str | Path,
    output_path: str | Path,
    *,
    phase: str,
    method_lock_path: str | Path | None = None,
    n_resamples: int = 10_000,
    bootstrap_seed: int = FORMAL_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Analyze one registered metric file and content-address its evidence.

    Formal development uses exactly 40 scenarios in each stratum.  Final
    confirmation first verifies an existing method lock and then requires the
    pre-registered 50 per stratum.  This function cannot create final designs.
    """
    phase_token = str(phase).strip().lower()
    if phase_token not in {"formal", "final"}:
        raise ValueError("confirmation phase must be formal or final")
    if phase_token == "final":
        if method_lock_path is None:
            raise ValueError("final confirmation requires an existing method lock")
        root = _PRODUCTION_STAGE2_ROOT.resolve()
        source = Path(input_path).resolve()
        output = Path(output_path).resolve()
        lock_path = Path(method_lock_path).resolve()
        if source != (root / FINAL_METRICS_RELATIVE).resolve() \
                or output != (root / FINAL_GATE_RELATIVE).resolve() \
                or lock_path != (root / FINAL_LOCK_RELATIVE).resolve():
            raise ValueError("final confirmation accepts only canonical production paths")
        if int(n_resamples) != FORMAL_BOOTSTRAP_RESAMPLES \
                or int(bootstrap_seed) != FORMAL_BOOTSTRAP_SEED:
            raise ValueError("final confirmation uses the fixed registered bootstrap")
        # Local imports avoid cycles and authenticate both immutable evidence
        # chains before any statistical parsing.
        from .lock import verify_published_blind_final
        verify_published_blind_final(lock_path, pre_simulation=False)
        try:
            validated_bytes = source.read_bytes()
            captured_payload = json.loads(validated_bytes.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("confirmation input artifact is invalid") from exc
        from .final_evaluation import validate_canonical_final_metrics
        canonical_payload = validate_canonical_final_metrics(source, lock_path)
        if captured_payload != canonical_payload:
            raise ValueError(
                "validated final metrics differ from the captured evidence snapshot"
            )
        strict_final = True
    else:
        strict_final = False
    source = Path(input_path).resolve()
    if not source.is_file():
        raise ValueError("confirmation input artifact is missing")
    if phase_token == "final":
        data = _confirmation_data_from_payload(canonical_payload)
        if canonical_payload.get("phase") != "final" or data.phase != "final":
            raise ValueError("final confirmation input phase must be final")
    else:
        data = confirmation_data_from_json(source)
    if phase_token == "formal":
        if data.phase != "formal":
            raise ValueError("formal confirmation input phase must be formal")
        if int(n_resamples) != FORMAL_BOOTSTRAP_RESAMPLES \
                or int(bootstrap_seed) != FORMAL_BOOTSTRAP_SEED:
            raise ValueError("formal confirmation uses the fixed registered bootstrap")
        if not isinstance(data.provenance, Mapping):
            raise ValueError("formal confirmation input requires complete provenance")
        canonical = validate_confirmation_data(data, strict_final=False)
        reference = canonical["M_GDRO"]
        counts = {
            stratum: int(np.count_nonzero(reference.strata == stratum))
            for stratum in ALL_STRATA
        }
        if counts != {stratum: 40 for stratum in ALL_STRATA}:
            raise ValueError(
                f"formal development requires exactly 40 scenarios/stratum: {counts}"
            )
    result = analyze_confirmation(
        data,
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
        strict_final=strict_final,
        phase=phase_token,
    )
    if phase_token == "final":
        evidence_sha256 = hashlib.sha256(validated_bytes).hexdigest()
        evidence_size = len(validated_bytes)
    else:
        evidence_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
        evidence_size = source.stat().st_size
    result["evidence"] = {
        "files": [{
            "path": str(source),
            "sha256": evidence_sha256,
            "size_bytes": evidence_size,
        }]
    }
    target = Path(output_path).resolve()
    if phase_token == "final":
        try:
            with target.open("xb") as handle:
                handle.write(json.dumps(
                    result, indent=2, sort_keys=True, ensure_ascii=False,
                    allow_nan=False,
                ).encode("utf-8") + b"\n")
                handle.flush()
                os.fsync(handle.fileno())
        except FileExistsError as exc:
            raise ValueError("final confirmation output already exists") from exc
    else:
        _atomic_json(target, result)
    return result


def write_final_confirmation_artifact() -> dict[str, Any]:
    """Confirm the sole canonical production blind-final artifact.

    Paths and statistical constants are deliberately not parameters: final
    confirmation is a one-shot registered operation over the production tree.
    """
    root = _PRODUCTION_STAGE2_ROOT.resolve()
    source = (root / FINAL_METRICS_RELATIVE).resolve()
    output = (root / FINAL_GATE_RELATIVE).resolve()
    lock = (root / FINAL_LOCK_RELATIVE).resolve()
    if output.exists():
        raise ValueError("final confirmation output already exists")
    return write_confirmation_artifact(
        source, output, phase="final", method_lock_path=lock,
        n_resamples=FORMAL_BOOTSTRAP_RESAMPLES,
        bootstrap_seed=FORMAL_BOOTSTRAP_SEED,
    )

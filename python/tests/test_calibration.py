from __future__ import annotations

import numpy as np
import pytest

from pinn_upqc_stage2.calibration import (
    ScenarioIdentity,
    conformal_bands,
    finite_sample_quantile,
    fit_mondrian_calibrator,
    normalized_trajectory_scores,
)
from pinn_upqc_stage2.splits import FORMAL_STRATA


def test_normalized_score_is_maximum_over_time_per_scenario_and_output() -> None:
    truth = np.array([[[0.0, 0.0], [2.0, 4.0]]])
    mean = np.array([[[0.0, 1.0], [1.0, 2.0]]])
    std = np.array([[[1.0, 1.0], [0.5, 1.0]]])

    scores = normalized_trajectory_scores(truth, mean, std, epsilon=0.5)

    np.testing.assert_allclose(scores, [[1.0, 4.0 / 3.0]])
    assert scores.shape == (1, 2)


def test_finite_sample_quantile_uses_ceiling_rank_and_clips_to_n() -> None:
    scores = np.array([3.0, 1.0, 2.0])
    assert finite_sample_quantile(scores, alpha=0.5) == 2.0
    # ceil((2 + 1) * 0.9) = 3, clipped to n=2.
    assert finite_sample_quantile(np.array([1.0, 2.0]), alpha=0.1) == 2.0
    with pytest.raises(ValueError, match="one-dimensional"):
        finite_sample_quantile(np.ones((2, 2)), alpha=0.1)


def _complete_calibration_fixture() -> tuple[np.ndarray, ...]:
    labels: list[str] = []
    for stratum in FORMAL_STRATA:
        labels.extend([f"calib_{stratum}"] * 9)
    n = len(labels)
    truth = np.zeros((n, 2, 3), dtype=np.float64)
    mean = np.zeros_like(truth)
    std = np.ones_like(truth)
    for index, stratum in enumerate(FORMAL_STRATA, start=1):
        sl = slice((index - 1) * 9, index * 9)
        truth[sl, :, :] = float(index)
    ids = np.arange(1001, 1001 + n)
    return truth, mean, std, ids, np.asarray(labels, dtype=object)


DESIGN_HASH = "d" * 64


def _identities(ids, design_sha256=DESIGN_HASH):
    return [ScenarioIdentity(design_sha256, int(sid)) for sid in ids]


def _external_identities():
    return {
        "train": _identities([1, 2]),
        "val": _identities([3]),
        "test": _identities([4]),
    }


def test_mondrian_fit_records_ids_hash_and_applies_exact_stratum_bands() -> None:
    truth, mean, std, ids, labels = _complete_calibration_fixture()

    calibrator = fit_mondrian_calibrator(
        truth,
        mean,
        std,
        scenario_identities=_identities(ids),
        calibration_design_sha256=DESIGN_HASH,
        split_labels=labels,
        alpha=0.1,
        epsilon=0.25,
        noncalibration_identities=_external_identities(),
    )

    assert calibrator.calibration_ids == tuple(int(value) for value in ids)
    assert calibrator.calibration_design_sha256 == DESIGN_HASH
    assert calibrator.calibration_identities == tuple(_identities(ids))
    assert len(calibrator.calibration_identities_sha256) == 64
    assert len(calibrator.calibration_ids_sha256) == 64
    assert len(calibrator.calibration_payload_sha256) == 64
    for index, stratum in enumerate(FORMAL_STRATA, start=1):
        np.testing.assert_allclose(
            calibrator.quantiles[stratum],
            np.full(3, index / 1.25),
        )

    test_mean = np.zeros((2, 2, 3))
    test_std = np.ones_like(test_mean)
    lower, upper = conformal_bands(
        test_mean,
        test_std,
        strata=["grid", "dev_storage"],
        calibrator=calibrator,
    )
    np.testing.assert_allclose(upper[0], (2.0 / 1.25) * 1.25)
    np.testing.assert_allclose(lower[0], -upper[0])
    np.testing.assert_allclose(upper[1], (4.0 / 1.25) * 1.25)


def test_calibrator_rejects_wrong_roles_duplicates_and_external_leakage() -> None:
    truth, mean, std, ids, labels = _complete_calibration_fixture()

    wrong_role = labels.copy()
    wrong_role[0] = "id_train"
    with pytest.raises(ValueError, match="calibration role"):
        fit_mondrian_calibrator(
            truth, mean, std, scenario_ids=ids, split_labels=wrong_role,
            noncalibration_ids={"train": [], "val": [], "test": []},
            strict=False,
        )

    duplicate = ids.copy()
    duplicate[-1] = duplicate[0]
    with pytest.raises(ValueError, match="duplicate scenario ID"):
        fit_mondrian_calibrator(
            truth, mean, std, scenario_ids=duplicate, split_labels=labels,
            noncalibration_ids={"train": [], "val": [], "test": []},
            strict=False,
        )

    with pytest.raises(ValueError, match="non-calibration IDs"):
        fit_mondrian_calibrator(
            truth,
            mean,
            std,
            scenario_ids=ids,
            split_labels=labels,
            noncalibration_ids={"train": [ids[0]], "val": [], "test": []},
            strict=False,
        )


def test_calibrator_rejects_missing_or_too_small_strata() -> None:
    truth, mean, std, ids, labels = _complete_calibration_fixture()
    keep = labels != "calib_compound"
    with pytest.raises(ValueError, match="required calibration stratum"):
        fit_mondrian_calibrator(
            truth[keep], mean[keep], std[keep],
            scenario_ids=ids[keep], split_labels=labels[keep],
            noncalibration_ids={"train": [], "val": [], "test": []},
            strict=False,
        )

    # Keep every stratum, but leave only eight ID cases: alpha=.1 needs nine.
    keep = np.ones(len(labels), dtype=bool)
    keep[0] = False
    with pytest.raises(ValueError, match="at least 9"):
        fit_mondrian_calibrator(
            truth[keep], mean[keep], std[keep],
            scenario_ids=ids[keep], split_labels=labels[keep],
            noncalibration_ids={"train": [], "val": [], "test": []},
            strict=False,
        )


def test_calibrator_requires_full_noncalibration_id_audit() -> None:
    truth, mean, std, ids, labels = _complete_calibration_fixture()
    with pytest.raises(ValueError, match="required.*leakage audit"):
        fit_mondrian_calibrator(
            truth, mean, std, scenario_ids=ids, split_labels=labels,
            noncalibration_ids=None,
            strict=False,
        )
    with pytest.raises(ValueError, match="exactly train, val and test"):
        fit_mondrian_calibrator(
            truth, mean, std, scenario_ids=ids, split_labels=labels,
            noncalibration_ids={"train": [], "val": []},
            strict=False,
        )


def test_production_calibration_rejects_legacy_integer_ids() -> None:
    truth, mean, std, ids, labels = _complete_calibration_fixture()
    with pytest.raises(ValueError, match="scenario_identities"):
        fit_mondrian_calibrator(
            truth, mean, std, scenario_ids=ids, split_labels=labels,
            noncalibration_ids={"train": [], "val": [], "test": []},
        )


def test_calibration_identity_rejects_mixed_or_malformed_design_hashes() -> None:
    truth, mean, std, ids, labels = _complete_calibration_fixture()
    mixed = _identities(ids)
    mixed[-1] = ScenarioIdentity("e" * 64, int(ids[-1]))
    with pytest.raises(ValueError, match="calibration design hash"):
        fit_mondrian_calibrator(
            truth, mean, std,
            scenario_identities=mixed,
            calibration_design_sha256=DESIGN_HASH,
            split_labels=labels,
            noncalibration_identities=_external_identities(),
        )
    with pytest.raises(ValueError, match="SHA-256"):
        fit_mondrian_calibrator(
            truth, mean, std,
            scenario_identities=_identities(ids),
            calibration_design_sha256="not-a-hash",
            split_labels=labels,
            noncalibration_identities=_external_identities(),
        )


def test_same_numeric_id_in_another_design_is_not_the_same_identity() -> None:
    truth, mean, std, ids, labels = _complete_calibration_fixture()
    external = _external_identities()
    external["test"] = [ScenarioIdentity("e" * 64, int(ids[0]))]
    calibrator = fit_mondrian_calibrator(
        truth, mean, std,
        scenario_identities=_identities(ids),
        calibration_design_sha256=DESIGN_HASH,
        split_labels=labels,
        noncalibration_identities=external,
    )
    assert calibrator.calibration_ids[0] == int(ids[0])


def test_exact_cross_role_scenario_identity_leakage_is_rejected() -> None:
    truth, mean, std, ids, labels = _complete_calibration_fixture()
    external = _external_identities()
    external["test"] = [ScenarioIdentity(DESIGN_HASH, int(ids[0]))]
    with pytest.raises(ValueError, match="non-calibration identities"):
        fit_mondrian_calibrator(
            truth, mean, std,
            scenario_identities=_identities(ids),
            calibration_design_sha256=DESIGN_HASH,
            split_labels=labels,
            noncalibration_identities=external,
        )

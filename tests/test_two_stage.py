"""Two-stage residual-GP experiment: unit tests and integrity of its exported results."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gpr_calibration.two_stage import evaluation as ev
from gpr_calibration.two_stage import models as md
from gpr_calibration.two_stage.config import (
    MODEL_A,
    MODEL_B,
    MODEL_C,
    SIGMA_RATIO_EDGES,
    VARIANCE_FLOOR_W_MIN,
    checkpoint_directory,
    results_directory,
)
from gpr_calibration.two_stage.data import two_stage_split

ZI_SOURCE_SHA256 = "5c8d5dab0fafa5c1d4a7dadd79e87652d5af7616fcc05c876836e29fe1c1dd8d"  # e902c52 heteroscedastic/zero_injection.py
GP1_DAYS = [4, 10, 17, 23, 29, 35, 41, 48, 54, 60, 341, 347, 354, 360, 366]
RESIDUAL_DAYS = [1, 7, 13, 20, 26, 32, 38, 44, 51, 57, 338, 344, 350, 357, 363]


def test_zero_injection_module_is_byte_identical_to_e902c52():
    path = Path(__file__).resolve().parents[1] / "src" / "gpr_calibration" / "two_stage" / "zero_injection.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ZI_SOURCE_SHA256


def test_split_partitions_the_original_training_days():
    split = two_stage_split("winter")
    assert split["gp1_days"] == GP1_DAYS
    assert split["residual_days"] == RESIDUAL_DAYS
    assert len(split["test_days"]) == 61
    assert not set(GP1_DAYS) & set(RESIDUAL_DAYS)
    assert not (set(GP1_DAYS) | set(RESIDUAL_DAYS)) & set(split["test_days"])
    assert sorted(GP1_DAYS + RESIDUAL_DAYS) == sorted(split["original_training_days"])
    for days in (GP1_DAYS, RESIDUAL_DAYS):
        assert sum(d <= 60 for d in days) == 10 and sum(d >= 336 for d in days) == 5


def test_residual_targets_and_safeguard():
    y = np.array([[1.0, 2.0], [3.0, 4.0]])
    mu = np.array([[0.5, 2.0], [3.5, 1.0]])
    z = md.residual_frame(y, mu, pd.RangeIndex(2), ["bus_1_vm_pu", "bus_2_vm_pu"])
    assert list(z.columns) == ["bus_1_vm_pu_sq_error", "bus_2_vm_pu_sq_error"]
    assert np.array_equal(z.to_numpy(), (y - mu) ** 2)
    floor = np.array([1e-12, 2e-12])
    m2 = np.array([[-1.0, 5e-12], [0.0, 1e-13]])
    var, active = md.safeguarded_variance(m2, floor)
    assert np.array_equal(active, [[True, False], [True, True]])
    assert np.array_equal(var, [[1e-12, 5e-12], [1e-12, 2e-12]])
    assert (var > 0).all()


def test_variance_floor_definition():
    class Dummy:
        y_train_std_ = np.array([2e-3, 4e-3])

    assert np.allclose(md.variance_floor(Dummy()), VARIANCE_FLOOR_W_MIN * np.array([4e-6, 16e-6]), rtol=0, atol=0)


def _brute_force_pairs(mu, sd, e, days, delta):
    edges = np.asarray(SIGMA_RATIO_EDGES[1:-1])
    out = {s: np.zeros((6, len(SIGMA_RATIO_EDGES) - 1)) for s in ("all_pairs", "cross_day_pairs")}
    n = len(mu)
    for a in range(n):
        for b in range(a + 1, n):
            if abs(mu[a] - mu[b]) > delta or sd[a] == sd[b]:
                continue
            hi, lo = (a, b) if sd[a] > sd[b] else (b, a)
            k = int(np.searchsorted(edges, sd[hi] / sd[lo], side="right"))
            conc = float(abs(e[hi]) > abs(e[lo])) + 0.5 * float(abs(e[hi]) == abs(e[lo]))
            vals = [1, sd[hi] ** 2, sd[lo] ** 2, e[hi] ** 2, e[lo] ** 2, conc]
            for subset in ("all_pairs", "cross_day_pairs"):
                if subset == "cross_day_pairs" and days[a] == days[b]:
                    continue
                out[subset][:, k] += vals
    return out


def test_matched_pairs_match_brute_force():
    rng = np.random.default_rng(3)
    n = 300
    mu = np.round(rng.normal(size=n), 2)  # ties in the mean on purpose
    sd = np.exp(rng.normal(scale=0.5, size=n))
    e = rng.normal(size=n) * sd
    days = rng.integers(0, 5, size=n)
    fast = ev.matched_pair_sums(mu, sd, e, days, 0.05, chunk_pairs=97)
    slow = _brute_force_pairs(mu, sd, e, days, 0.05)
    for subset in fast:
        assert np.allclose(fast[subset], slow[subset], rtol=1e-12, atol=1e-12)
        assert fast[subset][0].sum() > 0


def test_informative_sigma_is_recognized_and_constant_sigma_is_not():
    rng = np.random.default_rng(5)
    n, buses = 4000, 2
    layout = {"target_buses": [1, 2], "measured_buses": [2], "bus_names": {1: "b1", 2: "b2"}}
    sd_true = np.exp(rng.normal(scale=0.6, size=(n, buses)))
    y = rng.normal(size=(n, buses)) * sd_true
    mu = np.zeros_like(y)
    days = np.repeat(np.arange(40), n // 40)
    preds = {"informative": (mu, sd_true), "constant": (mu, np.ones_like(y) * np.sqrt((sd_true ** 2).mean(axis=0)))}
    _, summary = ev.calibration_curves(preds, y, layout)
    within = summary[(summary["curve"] == "within_bus") & (summary["scope"] == "all_buses")].set_index("model")
    assert within.loc["informative", "ence"] < 0.1
    assert within.loc["informative", "rmse_top_over_bottom_bin"] > 3
    k = 1200  # all pairs are "matched" (mu = 0): keep the pair count small
    small = {name: (m[:k], s[:k]) for name, (m, s) in preds.items()}
    _, pooled = ev.matched_analysis(small, y[:k], days[:k], layout, np.array([1e-9, 1e-9]))
    overall = pooled[(pooled["scope"] == "all_buses") & (pooled["subset"] == "all_pairs")
                     & (pooled["sigma_ratio_stratum"] == "overall")].set_index("model")
    assert overall.loc["informative", "concordance"] > 0.6
    assert overall.loc["constant", "n_pairs"] == 0  # equal sigma: no ordered pairs


def test_bootstrap_observed_row_equals_direct_difference():
    rng = np.random.default_rng(1)
    n = 96 * 6
    layout = {"target_buses": [1, 2, 3], "measured_buses": [3], "bus_names": {1: "a", 2: "b", 3: "c"}}
    y = rng.normal(size=(n, 3))
    mu = np.zeros_like(y)
    preds = {MODEL_A: (mu, np.full_like(y, 1.2)), MODEL_B: (mu, np.full_like(y, 0.8)), MODEL_C: (mu, np.ones_like(y))}
    days = np.repeat(np.arange(6), 96)
    boot = ev.bootstrap_differences(preds, y, days, layout, n_rep=50)
    row = boot[(boot["scope"] == "all_buses") & (boot["comparison"] == "C-B") & (boot["metric"] == "nlpd")].iloc[0]
    from gpr_calibration.scoring import gaussian_nlpd

    direct = gaussian_nlpd(y, mu, np.ones_like(y)).mean() - gaussian_nlpd(y, mu, np.full_like(y, 0.8)).mean()
    assert np.isclose(row["difference"], direct, rtol=1e-12)


# ---------------------------------------------------------------------------
# Exported results (skipped until the test stage has run)
# ---------------------------------------------------------------------------

OUT = results_directory()
HAVE_RESULTS = (OUT / "manifest.json").exists()
results_only = pytest.mark.skipif(not HAVE_RESULTS, reason="two-stage test stage has not been run")


@pytest.fixture(scope="module")
def exported():
    with open(OUT / "frozen_record.json", encoding="utf-8") as file:
        frozen = json.load(file)
    npz = np.load(OUT / "predictions" / "test_predictions.npz")
    return frozen, {k: npz[k] for k in npz.files}


@results_only
def test_frozen_checkpoints_unchanged(exported):
    frozen, _ = exported
    for files in frozen["checkpoints"].values():
        for info in files.values():
            assert md.file_sha256(checkpoint_directory() / info["file"]) == info["sha256"]


@results_only
def test_exported_split_has_no_leakage(exported):
    frozen, arrays = exported
    split = frozen["split"]
    assert set(np.unique(arrays["day"]).tolist()) == set(split["test_days"])
    assert not set(split["test_days"]) & (set(split["gp1_days"]) | set(split["residual_days"]))
    dev = np.load(OUT / "predictions" / "development_arrays.npz")
    assert set(np.unique(dev["residual_days_day"]).tolist()) == set(split["residual_days"])
    assert set(np.unique(dev["gp1_days_day"]).tolist()) == set(split["gp1_days"])


@results_only
def test_exported_means_and_variances(exported):
    frozen, a = exported
    assert a["bus_order"].tolist() == frozen["bus_order"]
    assert np.isfinite(a["mean_B_C"]).all() and np.isfinite(a["mean_A"]).all()
    for key in ("var_A", "var_B", "var_C"):
        assert np.isfinite(a[key]).all() and (a[key] > 0).all()
    floor = np.asarray(frozen["variance_floor"]["v_floor_pu2"])
    assert np.array_equal(a["variance_floor"], floor)
    assert (a["var_C"] >= floor[None, :]).all()
    assert np.array_equal(a["var_C"], np.where(a["gp2_mean"] < floor[None, :], floor[None, :], a["gp2_mean"]))
    assert np.array_equal(a["floor_active_C"], a["gp2_mean"] < floor[None, :])
    long = pd.read_parquet(OUT / "predictions" / "test_predictions.parquet", columns=["mean_B_C", "std_B", "std_C"])
    assert np.array_equal(long["mean_B_C"].to_numpy(), a["mean_B_C"].ravel())
    assert np.array_equal(long["std_C"].to_numpy(), np.sqrt(a["var_C"]).ravel())


@results_only
def test_known_zero_columns_are_zero_in_every_training_matrix():
    from gpr_calibration.models.per_output_noise import PerOutputNoiseDSSEGaussianProcess

    with open(OUT / "frozen_record.json", encoding="utf-8") as file:
        frozen = json.load(file)
    zi_cols = [i for i, c in enumerate(frozen["input_columns"]) if c.startswith("zi_bus_")]
    assert len(zi_cols) == 8
    for gp in ("gp1", "model_a", "gp2"):
        model = PerOutputNoiseDSSEGaussianProcess.load(checkpoint_directory() / frozen["checkpoints"][gp]["per_output"]["file"])
        assert (model.model.train_x.numpy()[:, zi_cols] == 0.0).all()
        assert np.array_equal(model.scaler.scale_[zi_cols], np.ones(8))

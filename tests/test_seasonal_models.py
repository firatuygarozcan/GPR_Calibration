"""Four-season experiment: variance decomposition, units, positivity, replacement of w, mean/latent
preservation, seasonal selection, zero-injection consistency, reproducibility and unchanged earlier results."""

import json
import math
import subprocess

import numpy as np
import pandas as pd
import pytest

from gpr_calibration.config import REPO_ROOT, RESULTS_ROOT
from gpr_calibration.heteroscedastic import variance_model as vm
from gpr_calibration.heteroscedastic.seasonal import evaluation_phase as ep
from gpr_calibration.heteroscedastic.seasonal import frozen, inference, paths, protocol
from gpr_calibration.heteroscedastic.seasonal import selection as sel

CONFIGS = ("B_heteroscedastic", "C_constant_refit", "D1_cv_best")


def _record(season):
    path = paths.development_directory(season) / "frozen_models.json"
    if not path.exists():
        pytest.skip(f"{season}: development phase not run")
    return json.loads(path.read_text(encoding="utf-8"))


def _development_arrays(season):
    directory = paths.development_directory(season)
    pred = pd.read_parquet(directory / "variance_model_day_predictions.parquet")
    feats = pd.read_parquet(directory / "variance_model_day_features.parquet").set_index("simbench_step")
    wide = {c: pred.pivot(index="simbench_step", columns="bus", values=c) for c in
            ("y_true", "mean", "v_lat", "w0", "w_B", "w_C", "w_D1")}
    steps = wide["mean"].index
    feats = feats.loc[steps]
    return ({k: v.to_numpy(float) for k, v in wide.items()}, feats.reset_index(drop=True),
            feats["day_of_year"].to_numpy(int))


# ---------------------------------------------------------------------------
# model-level properties (synthetic)
# ---------------------------------------------------------------------------

def test_anchored_model_without_slope_reproduces_w0_exactly():
    """B replaces w0 by w0 * exp(eta); with eta = 0 the predictive variance is exactly v_lat + w0 (not v_lat + 2 w0)."""
    rng = np.random.default_rng(0)
    T, B = 200, 4
    v_lat, w0 = rng.uniform(1e-10, 1e-9, (T, B)), rng.uniform(1e-8, 2e-8, B)
    e = rng.normal(0, np.sqrt(v_lat + w0))
    operating = pd.DataFrame({"v_mean": rng.normal(1.02, 0.002, T)})
    Z = vm.feature_tensor(("v_mean",), operating, v_lat)
    model = vm.ResidualVarianceModel(vm.VarianceSpec(("v_mean",), "shared", math.inf, lam_shared=1e12)).fit(e, v_lat, w0, Z)
    w = model.residual_variance(w0, Z)
    np.testing.assert_allclose(w, np.broadcast_to(w0, (T, B)), rtol=1e-8)


def test_frozen_reconstruction_is_positive_beyond_the_development_range():
    for season in protocol.SEASONS:
        record = _record(season)
        w0 = np.asarray(record["gp"]["w0_physical"], float)
        for name in CONFIGS:
            m = record["models"][name]
            T = 50
            operating = pd.DataFrame({f: np.linspace(-1e3, 1e3, T) for f in protocol.CANDIDATE_FEATURES[:5]})
            v_lat = np.full((T, w0.size), 1e-300)
            w, log_m, clipped = frozen.residual_variance(m, w0, operating, v_lat)
            assert np.isfinite(w).all() and (w > 0).all()
            if m["feature_transform"] is not None:
                # clipping bounds the multiplier to the development range
                assert np.ptp(log_m[:3], axis=0).max() < 1e-12 and np.ptp(log_m[-3:], axis=0).max() < 1e-12


@pytest.mark.parametrize("season", protocol.SEASONS)
def test_units_and_normalization_of_the_residual_variance(season):
    gp = _record(season)["gp"]
    noise = np.asarray(gp["hyperparameters"]["noise_levels"], float)
    s = np.asarray(gp["y_train_std"], float)
    np.testing.assert_allclose(gp["w0_physical"], noise * s ** 2, rtol=1e-12)
    w0 = np.asarray(gp["w0_physical"])
    # |V| residual SDs of a few 1e-4 p.u.: physical units, not the normalized scale
    assert 1e-5 < np.sqrt(w0).min() and np.sqrt(w0).max() < 1e-2
    assert gp["decomposition_max_relative_deviation"] < 1e-9


@pytest.mark.parametrize("season", protocol.SEASONS)
def test_frozen_parameters_reproduce_the_development_residual_variances(season):
    """Replacement of w and reproducibility: w(x) rebuilt from the committed parameters equals the stored
    development w_B, w_C, w_D1 and equals w0 * exp(eta) (never w0 + something)."""
    record = _record(season)
    arrays, feats, _ = _development_arrays(season)
    w0 = np.asarray(record["gp"]["w0_physical"], float)
    np.testing.assert_allclose(arrays["w0"][0], w0, rtol=1e-12)
    for name, column in zip(CONFIGS, ("w_B", "w_C", "w_D1")):
        w, log_m, _ = frozen.residual_variance(record["models"][name], w0, feats, arrays["v_lat"])
        np.testing.assert_allclose(w, arrays[column], rtol=1e-10)
        np.testing.assert_allclose(w, w0[None, :] * np.exp(log_m), rtol=1e-12)
        assert np.isfinite(w).all() and (w > 0).all()


@pytest.mark.parametrize("season", protocol.SEASONS)
def test_refit_on_the_development_data_reproduces_the_frozen_parameters(season):
    record = _record(season)
    arrays, feats, _ = _development_arrays(season)
    e = arrays["y_true"] - arrays["mean"]
    w0 = np.asarray(record["gp"]["w0_physical"], float)
    for name in CONFIGS:
        m = record["models"][name]
        spec = frozen.spec_from_record(m["spec"])
        Z = vm.feature_tensor(spec.features, feats, arrays["v_lat"])
        refit = vm.ResidualVarianceModel(spec).fit(e, arrays["v_lat"], w0, Z)
        np.testing.assert_allclose(refit.c, m["intercept_c"], atol=1e-9)
        if m["gamma"]:
            np.testing.assert_allclose(refit.gamma, m["gamma"], atol=1e-9)


@pytest.mark.parametrize("season", protocol.SEASONS)
def test_constant_control_is_the_direct_constant(season):
    spec = _record(season)["models"]["C_constant_refit"]["spec"]
    assert spec["structure"] == "constant" and spec["features"] == [] and float(spec["lam_int"]) == 0.0


# ---------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("season", protocol.SEASONS)
def test_selection_rule_reproduces_B_and_D1_from_the_season_class_table(season):
    record = _record(season)
    classes = pd.read_csv(paths.development_directory(season) / "selection" / "classes.csv")
    cv = pd.read_csv(paths.development_directory(season) / "selection" / "cv_per_day.csv")
    cv = cv[cv["table"] == "class"]
    per_day = {label: g.set_index("held_out_day")["nlpd"].to_dict() for label, g in cv.groupby("label")}
    best = classes.loc[classes["cv_nlpd"].idxmin()]
    assert best["label"] == record["selection_summary"]["D1_label"]
    within = []
    for _, r in classes.iterrows():
        diff, se, _ = sel._paired(per_day[r["label"]], per_day[best["label"]])
        within.append(r["label"] == best["label"] or diff <= protocol.ONE_SE_MULTIPLIER * se)
    candidates = classes[np.array(within)].copy()
    candidates["structure_rank"] = candidates["structure"].map(protocol.STRUCTURE_RANK)
    candidates["anchoring_rank"] = candidates["treatment"].map(protocol.ANCHORING_RANK)
    candidates["n_features"] = candidates["features"].map(lambda f: len(eval(f)))  # stored tuple repr
    chosen = candidates.sort_values(["structure_rank", "n_features", "anchoring_rank", "cv_nlpd", "label"]).iloc[0]
    assert chosen["label"] == record["selection_summary"]["B_label"]
    assert chosen["label"] == record["models"]["B_heteroscedastic"]["spec"]["label"]


@pytest.mark.parametrize("season", protocol.SEASONS)
def test_every_class_is_at_its_cv_optimal_penalty_on_the_full_path(season):
    directory = paths.development_directory(season) / "selection"
    paths_table = pd.read_csv(directory / "penalty_paths.csv")
    classes = pd.read_csv(directory / "classes.csv")
    assert len(classes) == len(paths_table.groupby(["features", "structure", "treatment"]))
    for _, r in classes.sample(min(40, len(classes)), random_state=0).iterrows():
        g = paths_table[(paths_table["features"] == r["features"]) & (paths_table["structure"] == r["structure"]) &
                        (paths_table["treatment"] == r["treatment"])]
        assert len(g) == len(protocol.SLOPE_PENALTY_PATH)
        assert math.isclose(r["cv_nlpd"], g["cv_nlpd"].min())
    assert set(classes["features"].map(lambda f: tuple(eval(f)))) == set(protocol.FEATURE_SETS)


def test_each_season_is_selected_on_its_own_development_days():
    seen = {}
    for season in protocol.SEASONS:
        record = _record(season)
        cv = pd.read_csv(paths.development_directory(season) / "selection" / "cv_per_day.csv")
        assert set(cv["held_out_day"]) == set(record["variance_model_days"])
        seen[season] = set(record["variance_model_days"])
    for a in protocol.SEASONS:
        for b in protocol.SEASONS:
            if a != b:
                assert not seen[a] & seen[b]


# ---------------------------------------------------------------------------
# zero-injection treatment
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("season", protocol.SEASONS)
def test_zero_injection_treatment_is_identical_in_every_season(season):
    record = _record(season)
    assert record["zero_injection_buses"] == [2, 15, 18, 38]
    zi = json.loads((paths.development_directory(season) / "zero_injection_development.json").read_text())
    assert zi["passed"] is True and zi["buses"] == [2, 15, 18, 38]
    columns = record["gp"]["input_columns"]
    zi_check = record["gp"]["scaler_check"]
    assert zi_check, "scaler check on the zero columns missing"
    assert len(columns) == len(set(columns))


# ---------------------------------------------------------------------------
# inference helpers
# ---------------------------------------------------------------------------

def test_hac_variance_reduces_to_iid_without_lags_and_grows_with_positive_autocorrelation():
    rng = np.random.default_rng(1)
    d = rng.normal(size=400)
    assert math.isclose(inference.hac_variance_of_mean(d, 0), d.var() / d.size)
    x = np.zeros(400)
    for t in range(1, 400):
        x[t] = 0.8 * x[t - 1] + rng.normal()
    assert inference.hac_variance_of_mean(x, 6) > 2 * inference.hac_variance_of_mean(x, 0)
    assert protocol.hac_lag(61) == 3 and protocol.block_length(61) == 4


def test_holm_adjustment():
    np.testing.assert_allclose(inference.holm([0.01, 0.04, 0.03, 0.2]), [0.04, 0.09, 0.09, 0.2])


def test_block_bootstrap_ratio_matches_the_pooled_mean():
    sums, counts = np.array([1.0, 2.0, 0.0, 3.0]), np.array([1, 2, 0, 3])
    res = inference.stratum_test(sums, counts)
    assert math.isclose(res["mean_difference"], 1.0) and res["ci95_low"] == res["ci95_high"] == 1.0


def test_strata_use_frozen_thresholds():
    conditions = pd.DataFrame({"true_total_load_mw": [0.1, 0.2, 0.3], "true_min_vm_pu": [0.98, 0.99, 1.0],
                               "true_pv_generation_mw": [0.0, 0.01, 0.05], "reverse_flow_trafo": [False, False, True],
                               "reverse_flow_aggregated": [False, True, True]})
    thresholds = {"load_tertile_bounds_mw": [0.15, 0.25], "min_voltage_tertile_bounds_pu": [0.985, 0.995],
                  "pv_zero_threshold_mw": 1e-9, "pv_high_threshold_mw": 0.02}
    labels = ep.strata(conditions, thresholds, np.array([1, 7, 13]))
    assert labels["load_level"].tolist() == ["low", "medium", "high"]
    assert labels["min_voltage_level"].tolist() == ["low", "medium", "high"]
    assert labels["pv_level"].tolist() == ["zero", "low", "high"]
    assert labels["reverse_flow_trafo"].tolist() == ["no", "no", "yes"]
    assert labels["time_of_day"].tolist() == ["00-06", "06-12", "12-18"]


# ---------------------------------------------------------------------------
# evaluation outputs (present after the single evaluation run)
# ---------------------------------------------------------------------------

def _summary(season):
    path = paths.evaluation_directory(season) / "summary.json"
    if not path.exists():
        pytest.skip("evaluation not run")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("season", protocol.SEASONS)
def test_evaluation_checks_and_preservation(season):
    summary = _summary(season)
    assert all(summary["checks"].values()), summary["checks"]
    assert all(summary["gp_reproduction"]["checks"].values())
    assert summary["decomposition_max_relative_deviation"] < 1e-9
    assert summary["zero_injection_test_check"]["passed"] is True
    record = _record(season)
    pred = pd.read_parquet(paths.evaluation_directory(season) / "test_predictions.parquet",
                           columns=["bus", "w_A", "w_D2", "w_B", "v_lat"])
    w0 = dict(zip(record["bus_order"], record["gp"]["w0_physical"]))
    np.testing.assert_allclose(pred["w_A"], pred["bus"].map(w0), rtol=1e-6)  # float32 storage
    ratio = (pred["v_lat"] + pred["w_D2"]).mean() / (pred["v_lat"] + pred["w_A"]).mean()
    assert abs(ratio - 1) < 1e-5
    np.testing.assert_allclose(pred["w_D2"] / pred["w_B"], summary["kappa_D2"], rtol=1e-5)
    assert set(pd.unique(pd.read_parquet(paths.evaluation_directory(season) / "test_predictions.parquet",
                                         columns=["day_of_year"])["day_of_year"])) == set(summary["days"])


# ---------------------------------------------------------------------------
# earlier results are unchanged
# ---------------------------------------------------------------------------

def test_earlier_results_are_unchanged():
    if subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "f970cf7"], capture_output=True).returncode != 0:
        pytest.skip("history not available")
    for rel in ("results/heteroscedastic", "results/winter", "src/gpr_calibration/heteroscedastic/selection.py",
                "src/gpr_calibration/heteroscedastic/variance_model.py", "src/gpr_calibration/pipeline.py"):
        diff = subprocess.run(["git", "-C", str(REPO_ROOT), "diff", "--quiet", "f970cf7", "--", rel])
        assert diff.returncode == 0, f"{rel} differs from the winter experiment commit"
    assert (RESULTS_ROOT / "heteroscedastic" / "winter" / "dashboard.html").exists()

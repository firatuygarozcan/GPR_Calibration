"""Heteroscedasticity experiment: zero-injection treatment, variance model, protocol and exported results."""

import ast
import json
import math
from pathlib import Path

import numpy as np
import pandapower as pp
import pandas as pd
import pytest
import scipy.optimize
from sklearn.preprocessing import StandardScaler

from gpr_calibration.config import NETWORK, RESULTS_ROOT
from gpr_calibration.heteroscedastic import variance_model as vm
from gpr_calibration.heteroscedastic import zero_injection as zi
from gpr_calibration.network import experiment_layout, get_reference_buses, load_network
from gpr_calibration.timeline import calibration_split

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "gpr_calibration" / "heteroscedastic"
OUT = RESULTS_ROOT / "heteroscedastic" / "winter"
A0, A, B, C = "A0_homoscedastic_original_inputs", "A_homoscedastic", "B_heteroscedastic", "C_constant_refit"


# ---------------------------------------------------------------------------
# zero-injection identification and input treatment
# ---------------------------------------------------------------------------

def toy_network():
    net = pp.create_empty_network()
    b = [pp.create_bus(net, vn_kv=0.4, name=f"bus{i}") for i in range(7)]
    pp.create_ext_grid(net, b[0])
    for i, j in ((0, 1), (1, 2), (2, 3), (2, 4), (4, 6)):
        pp.create_line(net, b[i], b[j], length_km=0.1, std_type="NAYY 4x50 SE")
    pp.create_load(net, b[1], p_mw=0.01)
    pp.create_sgen(net, b[3], p_mw=0.005)
    pp.create_load(net, b[4], p_mw=0.01, in_service=False)  # out of service: bus 4 injects nothing
    pp.create_switch(net, b[1], b[5], et="b", closed=True)  # bus 5 is fused with the loaded bus 1
    pp.create_load(net, b[6], p_mw=0.002)
    return net


def test_zero_injection_identification_on_a_toy_network():
    net = toy_network()
    buses, table = zi.identify_zero_injection_buses(net, reference_buses=[0])
    assert buses == [2, 4]
    reasons = table.set_index("bus")["not_zi_reasons"]
    assert "reference bus" in reasons[0]
    assert "fused" in reasons[5]
    assert "in-service injecting" in reasons[3]


def test_zero_injection_buses_of_the_experiment_network():
    net = load_network(NETWORK)
    buses, _ = zi.identify_zero_injection_buses(net, get_reference_buses(net))
    assert buses == [2, 15, 18, 38]
    layout = experiment_layout(net)
    assert set(buses) <= set(layout["target_buses"])
    names = {b: str(net.bus.at[b, "name"]) for b in buses}
    assert names == {2: "LV4.101 Bus 35", 15: "LV4.101 Bus 32", 18: "LV4.101 Bus 28", 38: "LV4.101 Bus 39"}


def toy_inputs():
    rng = np.random.default_rng(0)
    cols = ["bus_2_p_mw", "bus_2_q_mvar", "bus_2_vm_pu", "bus_5_p_mw", "bus_5_q_mvar", "bus_5_vm_pu"]
    clean = pd.DataFrame(rng.normal(size=(20, 6)), columns=cols)
    clean[["bus_2_p_mw", "bus_2_q_mvar"]] = 0.0
    noisy = clean + rng.normal(scale=1e-3, size=clean.shape)
    return noisy, clean


def test_zero_injection_inputs_replace_noise_by_exact_zeros():
    noisy, clean = toy_inputs()
    X, roles = zi.apply_zero_injection_inputs(noisy, clean, zi_buses=[2, 7], measured_buses=[2, 5])
    assert "bus_2_p_mw" not in X.columns and "bus_2_q_mvar" not in X.columns
    assert "bus_2_vm_pu" in X.columns  # no voltage information is added or removed
    for bus in (2, 7):  # measured and unmeasured ZI bus
        for q in ("p_mw", "q_mvar"):
            assert (X[zi.zi_column(bus, q)] == 0.0).all()
    assert zi.check_zero_injection_inputs(X, [2, 7])
    known = roles[roles["role"] == "known_zero_injection"]
    assert len(known) == 4 and not known["noisy"].any()
    assert set(roles.loc[roles["role"] == "physical_measurement", "column"]) == {
        "bus_2_vm_pu", "bus_5_p_mw", "bus_5_q_mvar", "bus_5_vm_pu"}
    np.testing.assert_array_equal(X["bus_5_p_mw"], noisy["bus_5_p_mw"])  # other inputs untouched


def test_zero_injection_inputs_refuse_a_bus_with_nonzero_clean_injection():
    noisy, clean = toy_inputs()
    with pytest.raises(RuntimeError):
        zi.apply_zero_injection_inputs(noisy, clean, zi_buses=[5], measured_buses=[2, 5])


def test_scaler_keeps_known_zeros_exactly_zero_and_rbf_ignores_them():
    noisy, clean = toy_inputs()
    X, _ = zi.apply_zero_injection_inputs(noisy, clean, zi_buses=[2, 7], measured_buses=[2, 5])
    scaler = StandardScaler().fit(X.to_numpy())
    zi.check_scaler_on_zero_columns(scaler, list(X.columns), [2, 7])
    S = scaler.transform(X.to_numpy())
    zero_cols = [i for i, c in enumerate(X.columns) if c.startswith(zi.ZI_PREFIX)]
    assert (S[:, zero_cols] == 0.0).all()
    keep = [i for i in range(S.shape[1]) if i not in zero_cols]

    def sqdist(M):
        return ((M[:, None, :] - M[None, :, :]) ** 2).sum(-1)

    np.testing.assert_array_equal(sqdist(S), sqdist(S[:, keep]))  # isotropic RBF kernel unchanged


# ---------------------------------------------------------------------------
# residual-variance model
# ---------------------------------------------------------------------------

def synthetic(T=600, nb=4, slope=0.5, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=T)
    w0 = rng.uniform(0.5, 2.0, nb)
    v_lat = rng.uniform(0.0, 0.3, (T, nb)) * w0[None, :]
    w_true = w0[None, :] * np.exp(slope * x[:, None])
    e = rng.normal(size=(T, nb)) * np.sqrt(v_lat + w_true)
    Z = np.repeat(x[:, None, None], nb, axis=1)
    return e, v_lat, w0, Z, w_true


@pytest.mark.parametrize("spec", [
    vm.VarianceSpec(("v_mean",), "partial", 0.3, 0.01, 0.2),
    vm.VarianceSpec(("v_mean",), "independent", 0.0, 0.0, 0.05),
    vm.VarianceSpec(("v_mean",), "shared", math.inf, 0.1, 0.0),
    vm.VarianceSpec((), "constant", 0.0),
])
def test_objective_gradient_matches_finite_differences(spec):
    e, v_lat, w0, Z, _ = synthetic(T=120)
    Zk = Z[:, :, :len(spec.features)]
    objective, sizes, _ = vm.ResidualVarianceModel(spec).objective_function(e, v_lat, w0, Zk)
    n = sum(sizes.values())
    theta = np.random.default_rng(3).normal(scale=0.3, size=n)
    _, grad = objective(theta)
    numeric = scipy.optimize.approx_fprime(theta, lambda t: objective(t)[0], 1e-7)
    np.testing.assert_allclose(grad, numeric, rtol=1e-4, atol=1e-8)


def test_objective_is_the_gaussian_nll_including_the_latent_variance():
    e, v_lat, w0, Z, _ = synthetic(T=80)
    spec = vm.VarianceSpec(("v_mean",), "independent", 0.0, 0.0, 0.0)
    model = vm.ResidualVarianceModel(spec)
    objective, sizes, (nb, k) = model.objective_function(e, v_lat, w0, Z)
    offsets = []
    for seed in range(3):
        theta = np.random.default_rng(seed).normal(scale=0.4, size=sum(sizes.values()))
        c, gamma, delta = model._unpack(theta, nb, k)
        eta = c[None, :] + np.einsum("tbk,bk->tb", model.transform.transform(Z, clip=False), gamma[None, :] + delta)
        nll = vm.nlpd_terms(e ** 2, v_lat + w0[None, :] * np.exp(eta)).mean()
        offsets.append(nll - objective(theta)[0])
    # constant offset 0.5*log(2*pi) + 0.5*mean(log w0): the latent variance is inside the likelihood, not added later
    np.testing.assert_allclose(offsets, 0.5 * math.log(2 * math.pi) + 0.5 * np.log(w0).mean(), atol=1e-12)


def test_direct_constant_model_is_the_maximum_likelihood_level():
    rng = np.random.default_rng(5)
    T, nb = 4000, 3
    w0 = np.array([1.0, 2.0, 0.5])
    e = rng.normal(size=(T, nb)) * np.sqrt(1.7 * w0)[None, :]
    v_lat = np.zeros((T, nb))
    model = vm.ResidualVarianceModel(vm.VarianceSpec((), "constant", 0.0)).fit(e, v_lat, w0, np.zeros((T, nb, 0)))
    np.testing.assert_allclose(np.exp(model.c), (e ** 2).mean(axis=0) / w0, rtol=1e-6)


def test_anchoring_interpolates_between_direct_and_fixed_level():
    rng = np.random.default_rng(6)
    T, nb = 2000, 3
    w0 = np.ones(nb)
    e = rng.normal(size=(T, nb)) * math.sqrt(2.0)
    v_lat, Z0 = np.zeros((T, nb)), np.zeros((T, nb, 0))
    levels = []
    for lam in (0.0, 0.1, 1.0, 10.0):
        model = vm.ResidualVarianceModel(vm.VarianceSpec((), "constant", lam)).fit(e, v_lat, w0, Z0)
        levels.append(np.abs(model.c).mean())
    assert all(a > b for a, b in zip(levels, levels[1:]))  # stronger anchoring -> closer to w0
    fixed = vm.ResidualVarianceModel(vm.VarianceSpec((), "constant", math.inf)).fit(e, v_lat, w0, Z0)
    np.testing.assert_array_equal(fixed.residual_variance(w0, Z0[:5]), np.broadcast_to(w0, (5, nb)))  # = config A


def test_slope_is_recovered_and_variances_stay_positive():
    e, v_lat, w0, Z, _ = synthetic(T=6000, slope=0.6)
    model = vm.ResidualVarianceModel(vm.VarianceSpec(("v_mean",), "shared", math.inf, 1e-4)).fit(e, v_lat, w0, Z)
    slope_raw = model.gamma[0] / model.transform.scale[0]
    assert abs(slope_raw - 0.6) < 0.06
    extreme = np.full((3, len(w0), 1), 1e3)
    w = model.residual_variance(w0, extreme)
    assert np.isfinite(w).all() and (w > 0).all()
    # clipping: beyond the training range the multiplier stays at its boundary value
    edge = np.full((1, len(w0), 1), model.transform.high[0, 0])
    np.testing.assert_allclose(w[:1], model.residual_variance(w0, edge))
    unclipped = model.residual_variance(w0, extreme, clip=False)
    assert (unclipped > w).all()


def test_residual_variance_replaces_the_constant_noise():
    """w_i(x) is the *whole* residual variance: total = v_lat + w_i(x), never v_lat + w_i + w_i(x)."""
    e, v_lat, w0, Z, _ = synthetic(T=300)
    model = vm.ResidualVarianceModel(vm.VarianceSpec(("v_mean",), "shared", math.inf, 0.1)).fit(e, v_lat, w0, Z)
    w = model.residual_variance(w0, Z)
    assert np.isclose(np.exp(np.mean(np.log(w / w0[None, :]))), 1.0, atol=0.2)
    zero_feature = np.broadcast_to(model.transform.center[None], Z.shape)
    np.testing.assert_allclose(model.residual_variance(w0, zero_feature), np.broadcast_to(w0, Z.shape[:2]))


# ---------------------------------------------------------------------------
# code-level isolation from the pilot's calibration layers
# ---------------------------------------------------------------------------

def test_package_does_not_use_calibration_or_covariance():
    banned = {"calibration", "covariance", "gpr_calibration.calibration", "gpr_calibration.covariance"}
    for path in PACKAGE.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = (node.module or "")
                names = {a.name for a in node.names}
                assert module not in banned, path.name
                if module in ("", "gpr_calibration") or node.level >= 2:
                    assert not (names & {"calibration", "covariance"}), path.name
            elif isinstance(node, ast.Import):
                assert not ({a.name for a in node.names} & banned), path.name


# ---------------------------------------------------------------------------
# exported results (skipped until the experiment has been run)
# ---------------------------------------------------------------------------

results = pytest.mark.skipif(not (OUT / "manifest.json").exists(), reason="heteroscedastic results not exported")


def _json(name):
    with open(OUT / name, encoding="utf-8") as file:
        return json.load(file)


@results
def test_split_is_the_pilot_split():
    split = calibration_split("winter")
    days = pd.read_csv(OUT / "split" / "days.csv")
    for role, key in (("gp_training", "training_days"), ("variance_model_development", "calibration_days"),
                      ("independent_test", "test_days")):
        assert sorted(days.loc[days["role_in_this_experiment"] == role, "day_of_year"]) == sorted(split[key])
    assert len(split["training_days"]) == 25 and len(split["calibration_days"]) == 5 and len(split["test_days"]) == 61


@results
def test_selection_used_only_the_variance_model_days():
    split = calibration_split("winter")
    frozen = _json("selection/frozen_specification.json")
    assert frozen["frozen_before_test_evaluation"] is True
    assert frozen["variance_model_days"] == sorted(split["calibration_days"])
    for name in ("cv_per_day.csv", "cv_per_day_original_gp.csv"):
        held_out = set(pd.read_csv(OUT / "selection" / name)["held_out_day"])
        assert held_out == set(split["calibration_days"])
    curve = pd.read_csv(OUT / "variance_model" / "learning_curve.csv")
    used = {int(d) for s in curve["training_days"].astype(str) for d in s.replace(";", " ").replace(",", " ").split()}
    assert used | set(curve["scored_day"]) <= set(split["calibration_days"])
    manifest = _json("manifest.json")
    assert manifest["frozen_specification"]["sha256_16"] == frozen["sha256_16"]
    assert manifest["frozen_specification"]["B"] == frozen["B"]


@results
def test_zero_injection_inputs_are_exact():
    verification = _json("zero_injection/verification.json")
    assert verification["powerflow_check"]["passed"]
    assert [b["bus"] for b in verification["zero_injection_buses"]] == [2, 15, 18, 38]
    scaler = pd.read_csv(OUT / "inputs" / "scaler_known_zero_columns.csv")
    assert len(scaler) == 8
    assert (scaler["scaler_mean"] == 0).all() and (scaler["scaler_var"] == 0).all()
    assert (scaler["scaler_scale"] == 1).all() and (scaler["scaled_value"] == 0).all()
    dims = _json("inputs/input_dimensionality.json")
    assert dims["original_inputs"]["n_columns"] == 39
    assert dims["zi_inputs"]["n_columns"] == 43 and dims["zi_inputs"]["effective_rbf_dimension"] == 35


@results
def test_configurations_share_mean_and_latent_variance():
    pred = pd.read_parquet(OUT / "predictions" / "test_predictions.parquet")
    assert len(pred) == 61 * 96 * 43
    nb = 43
    w_a = pred["w_A"].to_numpy().reshape(-1, nb)
    w_c = pred["w_C"].to_numpy().reshape(-1, nb)
    assert (w_a == w_a[:1]).all() and (w_c == w_c[:1]).all()  # homoscedastic over time
    assert (pred[["w_A", "w_B", "w_C", "v_latent"]].to_numpy() > 0).all()
    noise = pd.read_csv(OUT / "models" / "per_output_noise.csv")
    w0 = noise[noise["gp_variant"] == "zi_inputs"].set_index("bus")["w_physical_pu2"]
    np.testing.assert_allclose(w_a[0], w0.loc[pred["bus"].iloc[:nb]].to_numpy(), rtol=1e-12)
    pooled = pd.read_csv(OUT / "metrics" / "pooled_metrics.csv")
    part = pooled[(pooled["dataset"] == "test") & (pooled["scope"] == "all_predicted_buses")].set_index("configuration")
    for cfg in (B, C):  # identical means -> identical point-error metrics
        for col in ("mae", "rmse", "bias"):
            assert part.loc[cfg, col] == part.loc[A, col]
    # predictive sd = sqrt(v_lat + w): reproduce the pooled NLPD of B from the exported components
    sd = np.sqrt(pred["v_latent"] + pred["w_B"])
    nlpd = vm.nlpd_terms((pred["y_true"] - pred["mean"]) ** 2, sd ** 2).mean()
    assert abs(nlpd - part.loc[B, "nlpd"]) < 1e-9


@results
def test_original_input_gp_reproduces_the_pilot():
    rep = _json("models/pilot_reproduction.json")
    assert rep["max_abs_mean_difference_pu"] < 1e-9
    assert rep["max_relative_std_difference"] < 1e-6


@results
def test_dashboard_is_self_contained():
    path = OUT / "dashboard.html"
    if not path.exists():
        pytest.skip("dashboard not built")
    html = path.read_text(encoding="utf-8")
    assert "<script src=" not in html and "<link " not in html
    assert html.count("http") == html.count("http://www.w3.org/2000/svg")

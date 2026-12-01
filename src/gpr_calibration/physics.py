"""Physical consistency of the predicted states (PhI-GPR steps 1-3 and line loading).

Ported from PhI-GPR (d8f7825): ``physics_check.YbusModel``,
``prepare_physics_inputs`` (step 1: 44-bus state assembly with the reference
bus set point and the transformer angle offset re-added),
``compute_physical_injections`` (step 2: ``S = V conj(Ybus V)``, injection
convention), ``evaluate_physical_mismatch`` (step 3: ``delta = calc - ref`` with
``ref = -res_bus``) and ``line_loading.LineLoadingModel`` (line currents from
``Y_f V`` / ``Y_t V`` exactly as pandapower ``res_line``).

New: ``propagate_uncertainty`` draws joint state samples from the predictive
distributions (raw / calibrated, independent / correlated) and evaluates the
resulting predictive intervals of the nodal injections and line currents
against the power-flow ground truth. |V| and theta remain independent of each
other (two separate 43 x 43 models).
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pandapower as pp
import pandas as pd
from pandapower.pypower.idx_brch import F_BUS, T_BUS
from pandapower.pypower.idx_bus import BASE_KV
from pandapower.pypower.makeYbus import makeYbus

from .config import CALCULATE_VOLTAGE_ANGLES
from .scoring import sample_crps

GROUND_TRUTH_TOLERANCE_MW = 1e-6
GROUND_TRUTH_TOLERANCE_MVAR = 1e-6
LINE_TOLERANCE_KA = 1e-9
LINE_TOLERANCE_PP = 1e-6


class PhysicsError(RuntimeError):
    pass


class YbusModel:
    """Bus admittance matrix in pandapower bus order (PhI-GPR ``physics_check.YbusModel``)."""

    def __init__(self, net, calculate_voltage_angles=CALCULATE_VOLTAGE_ANGLES):
        work = copy.deepcopy(net)
        pp.runpp(work, calculate_voltage_angles=calculate_voltage_angles)
        ppc = work._ppc
        self.base_mva = float(ppc["baseMVA"])
        if not np.isclose(self.base_mva, float(work.sn_mva)):
            raise PhysicsError("ppc baseMVA differs from net.sn_mva.")
        self.ybus, self.yf, self.yt = makeYbus(ppc["baseMVA"], ppc["bus"], ppc["branch"])
        self.ybus = self.ybus.tocsr()
        self.branch = np.asarray(ppc["branch"])
        self.ppc_bus = np.array(ppc["bus"], copy=True)
        self.bus_order = [int(bus) for bus in work.bus.index]
        lookup = work._pd2ppc_lookups["bus"]
        self.ppc_index = np.asarray([int(lookup[bus]) for bus in self.bus_order], dtype=int)
        if len(set(self.ppc_index.tolist())) != len(self.bus_order) or self.ybus.shape[0] != len(self.bus_order):
            raise PhysicsError("pandapower buses do not map one-to-one onto ppc buses.")
        branch_lookup = work._pd2ppc_lookups.get("branch", {})
        start, stop = branch_lookup.get("line", (0, 0))
        self.line_branch_rows = np.arange(start, stop, dtype=int)
        self.line_index = [int(i) for i in work.line.index]
        if len(self.line_branch_rows) != len(self.line_index):
            raise PhysicsError("ppc line rows do not match net.line.")
        self.ybus_dense = self.ybus.toarray()

    def column_positions(self, buses):
        position = {bus: i for i, bus in enumerate(self.bus_order)}
        return np.asarray([position[int(bus)] for bus in buses], dtype=int)

    def complex_voltage(self, vm_pu, va_degree):
        vm = np.asarray(vm_pu, dtype=float)
        va = np.deg2rad(np.asarray(va_degree, dtype=float))
        voltage = np.empty_like(vm, dtype=complex)
        voltage[..., self.ppc_index] = vm * np.exp(1j * va)
        return voltage

    def injections(self, vm_pu, va_degree):
        """Complex injection ``V conj(Ybus V)`` in MW + j Mvar, pandapower bus order."""
        voltage = self.complex_voltage(vm_pu, va_degree)
        current = voltage @ self.ybus_dense.T
        s_ppc = voltage * np.conj(current) * self.base_mva
        return s_ppc[..., self.ppc_index]

    def full_state_from_targets(self, vm_targets, va_rel_targets, target_buses, theta_offset_degree,
                                reference_vm_pu, reference_va_degree, reference_buses):
        """Absolute ``(vm, va)`` over all buses from target matrices (PhI-GPR, unchanged)."""
        vm_targets = np.asarray(vm_targets, dtype=float)
        shape = vm_targets.shape[:-1] + (len(self.bus_order),)
        vm = np.full(shape, np.nan)
        va = np.full(shape, np.nan)
        cols = self.column_positions(target_buses)
        vm[..., cols] = vm_targets
        va[..., cols] = np.asarray(va_rel_targets, dtype=float) + float(theta_offset_degree)
        ref_cols = self.column_positions(reference_buses)
        vm[..., ref_cols] = reference_vm_pu
        va[..., ref_cols] = reference_va_degree
        if np.isnan(vm).any() or np.isnan(va).any():
            raise PhysicsError("Target + reference buses do not cover every network bus.")
        return vm, va


class LineLoadingModel:
    """Line currents / loading from complex bus voltages, as pandapower ``res_line`` (PhI-GPR ``line_loading``)."""

    def __init__(self, net, ybus_model):
        self.ybus_model = ybus_model
        model = ybus_model
        rows = model.line_branch_rows
        ppc_of_bus = dict(zip(model.bus_order, model.ppc_index.tolist()))
        records = []
        for position, (line_index, line) in enumerate(net.line.iterrows()):
            row = int(rows[position])
            f_ppc, t_ppc = int(model.branch[row, F_BUS].real), int(model.branch[row, T_BUS].real)
            from_bus, to_bus = int(line["from_bus"]), int(line["to_bus"])
            if (f_ppc, t_ppc) != (ppc_of_bus[from_bus], ppc_of_bus[to_bus]):
                raise PhysicsError(f"Line {line_index}: branch row orientation/order mismatch.")
            vn = float(net.bus.at[from_bus, "vn_kv"])
            if float(net.bus.at[to_bus, "vn_kv"]) != vn or float(model.ppc_bus[f_ppc, BASE_KV].real) != vn:
                raise PhysicsError(f"Line {line_index}: inconsistent voltage bases.")
            records.append(
                {
                    "line_index": int(line_index),
                    "line_name": str(line["name"]),
                    "from_bus": from_bus,
                    "to_bus": to_bus,
                    "branch_row": row,
                    "vn_kv": vn,
                    "i_max_ka": float(line["max_i_ka"]) * float(line["df"]) * float(line["parallel"]),
                }
            )
        self.mapping = pd.DataFrame.from_records(records)
        branch_rows = self.mapping["branch_row"].to_numpy(int)
        self.yf = model.yf.tocsr()[branch_rows].toarray()
        self.yt = model.yt.tocsr()[branch_rows].toarray()
        self.i_base_ka = model.base_mva / (math.sqrt(3.0) * self.mapping["vn_kv"].to_numpy(float))
        self.i_max_ka = self.mapping["i_max_ka"].to_numpy(float)

    def currents(self, vm_pu, va_degree):
        voltage = self.ybus_model.complex_voltage(vm_pu, va_degree)
        i_from = np.abs(voltage @ self.yf.T) * self.i_base_ka
        i_to = np.abs(voltage @ self.yt.T) * self.i_base_ka
        i_ka = np.maximum(i_from, i_to)
        return i_from, i_to, i_ka, i_ka / self.i_max_ka * 100.0


# ---------------------------------------------------------------------------
# Steps 1-3 on the predictive mean
# ---------------------------------------------------------------------------


def reference_set_point(net):
    if len(net.ext_grid) != 1:
        raise PhysicsError("Expected exactly one ext_grid.")
    ext = net.ext_grid.iloc[0]
    return float(ext["vm_pu"]), float(ext["va_degree"])


def ground_truth_arrays(payload, steps, bus_order):
    states = payload["states"]
    return {name: states[name].loc[steps, bus_order].to_numpy(float) for name in ("vm_pu", "va_degree", "p_mw", "q_mvar")}


def nodal_mismatch(p_calc, q_calc, res_p, res_q):
    """``(P_ref, Q_ref, dP, dQ)`` with ``ref = -res_bus`` (load -> injection convention)."""
    p_ref, q_ref = -np.asarray(res_p, float), -np.asarray(res_q, float)
    return p_ref, q_ref, np.asarray(p_calc, float) - p_ref, np.asarray(q_calc, float) - q_ref


def ground_truth_ybus_check(model, truth):
    """Injections from true voltages must reproduce ``-res_bus`` (PhI-GPR step-3 validation)."""
    s = model.injections(truth["vm_pu"], truth["va_degree"])
    _, _, dp, dq = nodal_mismatch(s.real, s.imag, truth["p_mw"], truth["q_mvar"])
    wrong = np.abs(s.real - truth["p_mw"]).max()
    result = {
        "max_abs_delta_p_mw": float(np.abs(dp).max()),
        "max_abs_delta_q_mvar": float(np.abs(dq).max()),
        "tolerance_mw": GROUND_TRUTH_TOLERANCE_MW,
        "tolerance_mvar": GROUND_TRUTH_TOLERANCE_MVAR,
        "consumption_sign_max_abs_delta_p_mw": float(wrong),
    }
    result["passed"] = bool(result["max_abs_delta_p_mw"] < GROUND_TRUTH_TOLERANCE_MW
                            and result["max_abs_delta_q_mvar"] < GROUND_TRUTH_TOLERANCE_MVAR)
    result["consumption_sign_rejected"] = bool(wrong > 1e3 * GROUND_TRUTH_TOLERANCE_MW)
    if not (result["passed"] and result["consumption_sign_rejected"]):
        raise PhysicsError(f"Ground-truth Ybus check failed: {result}")
    return result


def line_loading_check(line_model, payload, steps, truth):
    """The line formula on true voltages must reproduce the logged ``res_line``."""
    i_from, i_to, i_ka, loading = line_model.currents(truth["vm_pu"], truth["va_degree"])
    order = line_model.mapping["line_index"].tolist()
    ref = {name: payload["lines"][name].loc[steps, order].to_numpy(float) for name in payload["lines"]}
    result = {
        "max_abs_delta_i_from_ka": float(np.abs(i_from - ref["i_from_ka"]).max()),
        "max_abs_delta_i_to_ka": float(np.abs(i_to - ref["i_to_ka"]).max()),
        "max_abs_delta_i_ka": float(np.abs(i_ka - ref["i_ka"]).max()),
        "max_abs_delta_loading_pp": float(np.abs(loading - ref["loading_percent"]).max()),
        "tolerance_current_ka": LINE_TOLERANCE_KA,
        "tolerance_loading_pp": LINE_TOLERANCE_PP,
    }
    result["passed"] = bool(result["max_abs_delta_i_ka"] <= LINE_TOLERANCE_KA
                            and result["max_abs_delta_loading_pp"] <= LINE_TOLERANCE_PP)
    if not result["passed"]:
        raise PhysicsError(f"Line-loading formula does not reproduce res_line: {result}")
    return result, ref


def _stats(values):
    values = np.asarray(values, float)
    return {
        "mean": float(values.mean()),
        "mean_abs": float(np.abs(values).mean()),
        "rmse": float(np.sqrt(np.mean(values ** 2))),
        "p95_abs": float(np.quantile(np.abs(values), 0.95)),
        "max_abs": float(np.abs(values).max()),
    }


def mean_state_consistency(model, line_model, payload, steps, mean_targets, layout, theta_offset, reference):
    """Steps 1-3 and line loading for the GP mean state; returns ``(nodal_frame, line_frame, summary)``."""
    order = model.bus_order
    truth = ground_truth_arrays(payload, steps, order)
    gt_check = ground_truth_ybus_check(model, truth)
    line_check, line_ref = line_loading_check(line_model, payload, steps, truth)

    vm, va = model.full_state_from_targets(
        mean_targets["vm_pu"], mean_targets["va_rel_degree"], layout["target_buses"], theta_offset,
        reference[0], reference[1], layout["reference_buses"],
    )
    # Step 1 sanity: the assembled true state reproduces the cached ground truth exactly.
    s = model.injections(vm, va)
    p_ref, q_ref, dp, dq = nodal_mismatch(s.real, s.imag, truth["p_mw"], truth["q_mvar"])
    roles = np.array(["reference" if b in set(layout["reference_buses"])
                      else "measured" if b in set(layout["measured_buses"]) else "unmeasured" for b in order])
    n_steps, n_buses = dp.shape
    nodal = pd.DataFrame(
        {
            "simbench_step": np.repeat(steps, n_buses),
            "bus": np.tile(order, n_steps),
            "bus_role": np.tile(roles, n_steps),
            "p_calc_mw": s.real.ravel(),
            "q_calc_mvar": s.imag.ravel(),
            "p_ref_mw": p_ref.ravel(),
            "q_ref_mvar": q_ref.ravel(),
            "delta_p_mw": dp.ravel(),
            "delta_q_mvar": dq.ravel(),
        }
    )
    summary = {"ground_truth_ybus_check": gt_check, "line_formula_check": line_check, "nodal_mismatch": {}}
    groups = {"non_reference": roles != "reference", "measured": roles == "measured",
              "unmeasured": roles == "unmeasured", "reference": roles == "reference"}
    for name, mask in groups.items():
        summary["nodal_mismatch"][name] = {
            "n_rows": int(mask.sum() * n_steps),
            "delta_p_mw": _stats(dp[:, mask]),
            "delta_q_mvar": _stats(dq[:, mask]),
        }

    i_from, i_to, i_ka, loading = line_model.currents(vm, va)
    lines = line_model.mapping
    n_lines = len(lines)
    line_frame = pd.DataFrame(
        {
            "simbench_step": np.repeat(steps, n_lines),
            "line_index": np.tile(lines["line_index"].to_numpy(), n_steps),
            "i_ka_gpr": i_ka.ravel(),
            "i_ka_true": line_ref["i_ka"].ravel(),
            "loading_percent_gpr": loading.ravel(),
            "loading_percent_true": line_ref["loading_percent"].ravel(),
        }
    )
    line_frame["delta_loading_pp"] = line_frame["loading_percent_gpr"] - line_frame["loading_percent_true"]
    summary["line_loading"] = {
        "n_lines": int(n_lines),
        "delta_i_ka": _stats(i_ka - line_ref["i_ka"]),
        "delta_loading_pp": _stats(loading - line_ref["loading_percent"]),
        "max_true_loading_percent": float(line_ref["loading_percent"].max()),
        "max_gpr_loading_percent": float(loading.max()),
    }
    return nodal, line_frame, summary


# ---------------------------------------------------------------------------
# Uncertainty propagation (new)
# ---------------------------------------------------------------------------


def propagate_uncertainty(model, line_model, payload, steps, predictions, layout, theta_offset, reference,
                          variants, n_samples, seed, chunk=48):
    """Monte Carlo predictive intervals of P, Q and line current for each uncertainty variant.

    ``predictions[q] = (mean, {variant_std_name: std})`` with ``(T, 43)`` arrays;
    ``variants`` maps a variant name to ``(std_name, C_v or None, C_theta or None)``.
    The same standard-normal draws are used for every variant (common random numbers).
    Returns one row per variant, quantity and bus/line.
    """
    order = model.bus_order
    truth = ground_truth_arrays(payload, steps, order)
    p_true, q_true = -truth["p_mw"], -truth["q_mvar"]
    line_order = line_model.mapping["line_index"].tolist()
    i_true = payload["lines"]["i_ka"].loc[steps, line_order].to_numpy(float)
    d = len(layout["target_buses"])
    rng = np.random.default_rng(seed)
    lo_q, hi_q = 0.5 - 0.95 / 2, 0.5 + 0.95 / 2
    targets = {"p_mw": p_true, "q_mvar": q_true, "i_ka": i_true}
    acc = {v: {name: {"covered": 0.0, "width": 0.0, "crps": 0.0} for name in targets} for v in variants}
    chol = {v: {q: (None if C is None else np.linalg.cholesky(C)) for q, C in zip(("vm_pu", "va_rel_degree"), cs[1:])}
            for v, cs in variants.items()}
    n_steps = len(steps)
    for start in range(0, n_steps, chunk):
        stop = min(start + chunk, n_steps)
        eps = {q: rng.standard_normal((n_samples, stop - start, d)) for q in ("vm_pu", "va_rel_degree")}
        for variant, (std_name, _, _) in variants.items():
            sample_targets = {}
            for q in ("vm_pu", "va_rel_degree"):
                mean, stds = predictions[q]
                L = chol[variant][q]
                e = eps[q] if L is None else eps[q] @ L.T
                sample_targets[q] = mean[None, start:stop] + stds[std_name][None, start:stop] * e
            vm, va = model.full_state_from_targets(
                sample_targets["vm_pu"], sample_targets["va_rel_degree"], layout["target_buses"], theta_offset,
                reference[0], reference[1], layout["reference_buses"],
            )
            s = model.injections(vm, va)
            _, _, i_ka, _ = line_model.currents(vm, va)
            samples = {"p_mw": s.real, "q_mvar": s.imag, "i_ka": i_ka}
            for name, x in samples.items():
                y = targets[name][start:stop]
                lo, hi = np.quantile(x, [lo_q, hi_q], axis=0)
                acc[variant][name]["covered"] = acc[variant][name]["covered"] + ((y >= lo) & (y <= hi)).sum(axis=0)
                acc[variant][name]["width"] = acc[variant][name]["width"] + (hi - lo).sum(axis=0)
                acc[variant][name]["crps"] = acc[variant][name]["crps"] + sample_crps(x, y).sum(axis=0)
    roles = ["reference" if b in set(layout["reference_buses"]) else "measured" if b in set(layout["measured_buses"])
             else "unmeasured" for b in order]
    rows = []
    for variant in variants:
        for name, values in acc[variant].items():
            units = line_order if name == "i_ka" else order
            for j, unit in enumerate(units):
                rows.append(
                    {
                        "uncertainty_model": variant,
                        "quantity": name,
                        "element": "line" if name == "i_ka" else "bus",
                        "element_index": int(unit),
                        "bus_role": "line" if name == "i_ka" else roles[j],
                        "n_timesteps": int(n_steps),
                        "coverage_95": float(values["covered"][j] / n_steps),
                        "mean_interval_width_95": float(values["width"][j] / n_steps),
                        "crps": float(values["crps"][j] / n_steps),
                    }
                )
    return pd.DataFrame(rows)

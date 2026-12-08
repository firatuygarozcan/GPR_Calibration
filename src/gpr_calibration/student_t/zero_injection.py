"""Zero-injection (ZI) buses: identification, verification and input treatment.

Identification (topology and connected elements only, never instantaneous
values). A bus is a true zero-injection bus if

* it is not a reference (slack) bus,
* no *in-service* bus element that can inject or absorb power is connected
  to it (load, sgen, gen, storage, shunt, motor, asymmetric load/sgen, ward,
  xward, svc, ssc, vsc, ext_grid, dcline terminal), and
* no closed bus-bus switch fuses it with a bus that has such an element.

Lines and transformers are branches: their series and shunt (charging,
magnetizing) admittances are part of ``Ybus`` and do not create a nodal
injection. The transformer LV busbar without loads is therefore a ZI bus in
the bus-injection model ``S_i = V_i conj((Ybus V)_i)``.

Verification against the clean AC power flow of the season (not used for
identification): ``res_bus.p_mw`` and ``res_bus.q_mvar`` must be exactly zero
at every timestep, the injection recomputed from the solved voltages with
``Ybus`` must vanish to power-flow tolerance, and no other bus may have
identically zero P and Q.

Input treatment. The measurement noise of the original experiment is drawn
first, unchanged (same seeds, same column order, so every physical
measurement keeps its noise realization). Then

* the P and Q columns of *measured* ZI buses are replaced by exact zeros and
  renamed ``zi_bus_<b>_p_mw`` / ``zi_bus_<b>_q_mvar`` (in the original
  experiment these columns held pure measurement noise, std 1e-6 MW/Mvar,
  around an exact zero); their |V| measurements are kept, noisy;
* exact-zero columns ``zi_bus_<b>_p_mw`` / ``zi_bus_<b>_q_mvar`` are added
  for *unmeasured* ZI buses (no |V| is added: no new physical measurement).

Normalization. The GP's ``StandardScaler`` maps a constant zero column to
mean 0, variance 0, scale 1 (``sklearn`` replaces a zero scale by 1), i.e.
the scaled column is exactly 0 for every row. No artificial noise is added.
A constant column contributes nothing to the squared distances of the
isotropic RBF kernel, so for this GP the known-zero information is
available but cannot change the fitted function; the operative difference
to the original inputs is the removal of the four noise-only columns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

INJECTING_ELEMENT_TABLES = (
    "load", "sgen", "gen", "storage", "shunt", "motor", "asymmetric_load", "asymmetric_sgen",
    "ward", "xward", "svc", "ssc", "vsc", "ext_grid",
)
BRANCH_TABLES = ("line", "trafo", "trafo3w", "impedance", "tcsc")
ZI_PREFIX = "zi_bus_"
POWERFLOW_INJECTION_TOLERANCE_MVA = 1e-6


def zi_column(bus, quantity):
    return f"{ZI_PREFIX}{int(bus)}_{quantity}"


def _in_service(frame):
    if "in_service" not in frame.columns:
        return pd.Series(True, index=frame.index)
    return frame["in_service"].fillna(False).astype(bool)


def _fused_groups(net):
    """Union-find over closed bus-bus switches (buses electrically fused into one node)."""
    parent = {int(b): int(b) for b in net.bus.index}

    def find(b):
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        return b

    if "switch" in net and len(net.switch):
        sw = net.switch[(net.switch["et"] == "b") & net.switch["closed"].astype(bool)]
        for _, row in sw.iterrows():
            a, b = find(int(row["bus"])), find(int(row["element"]))
            if a != b:
                parent[a] = b
    return {b: find(b) for b in parent}


def bus_element_inventory(net):
    """One row per bus: connected in-service / out-of-service injecting elements and branch degree."""
    rows = {int(b): {"in_service_elements": [], "out_of_service_elements": [], "branch_degree": 0}
            for b in net.bus.index}
    for table in INJECTING_ELEMENT_TABLES:
        if table not in net or not len(net[table]):
            continue
        frame = net[table]
        active = _in_service(frame)
        for idx, row in frame.iterrows():
            key = "in_service_elements" if bool(active.loc[idx]) else "out_of_service_elements"
            name = row.get("name")
            rows[int(row["bus"])][key].append(f"{table}:{idx}:{name}")
    if "dcline" in net and len(net.dcline):
        for idx, row in net.dcline[_in_service(net.dcline)].iterrows():
            for col in ("from_bus", "to_bus"):
                rows[int(row[col])]["in_service_elements"].append(f"dcline:{idx}")
    for table, ends in (("line", ("from_bus", "to_bus")), ("trafo", ("hv_bus", "lv_bus")),
                        ("trafo3w", ("hv_bus", "mv_bus", "lv_bus")), ("impedance", ("from_bus", "to_bus"))):
        if table not in net or not len(net[table]):
            continue
        for _, row in net[table][_in_service(net[table])].iterrows():
            for col in ends:
                rows[int(row[col])]["branch_degree"] += 1
    return rows


def identify_zero_injection_buses(net, reference_buses):
    """Topology/element based ZI identification; returns (sorted bus list, per-bus evidence table)."""
    inventory = bus_element_inventory(net)
    fused = _fused_groups(net)
    group_has_element = {}
    for bus, info in inventory.items():
        group_has_element[fused[bus]] = group_has_element.get(fused[bus], False) or bool(info["in_service_elements"])
    references = set(int(b) for b in reference_buses)
    records = []
    for bus in sorted(inventory):
        info = inventory[bus]
        reasons = []
        if bus in references:
            reasons.append("reference bus")
        if info["in_service_elements"]:
            reasons.append("connected in-service injecting element(s)")
        if group_has_element[fused[bus]] and not info["in_service_elements"]:
            reasons.append("fused by a closed bus-bus switch with a bus that has injecting elements")
        if info["branch_degree"] == 0 and bus not in references:
            reasons.append("isolated (no in-service branch)")
        trafo_terminals = []
        if "trafo" in net and len(net.trafo):
            for idx, row in net.trafo[_in_service(net.trafo)].iterrows():
                if int(row["lv_bus"]) == bus:
                    trafo_terminals.append(f"trafo:{idx} LV terminal")
                if int(row["hv_bus"]) == bus:
                    trafo_terminals.append(f"trafo:{idx} HV terminal")
        records.append({
            "bus": bus,
            "simbench_name": str(net.bus.at[bus, "name"]),
            "is_reference": bus in references,
            "in_service_injecting_elements": ";".join(info["in_service_elements"]),
            "out_of_service_injecting_elements": ";".join(info["out_of_service_elements"]),
            "branch_degree": int(info["branch_degree"]),
            "transformer_terminal": ";".join(trafo_terminals),
            "fused_group": int(fused[bus]),
            "is_zero_injection": not reasons,
            "not_zi_reasons": ";".join(reasons),
        })
    table = pd.DataFrame(records)
    return table.loc[table["is_zero_injection"], "bus"].astype(int).tolist(), table


def verify_against_powerflow(payload, zi_buses, ybus_model=None, tolerance=POWERFLOW_INJECTION_TOLERANCE_MVA):
    """Check the identified ZI buses against the clean season power flow.

    Returns a dict with per-bus maxima and a negative control (buses with
    identically zero P and Q in the power flow must be exactly the ZI buses).
    """
    p = payload["states"]["p_mw"]
    q = payload["states"]["q_mvar"]
    per_bus = []
    for bus in zi_buses:
        per_bus.append({
            "bus": int(bus),
            "max_abs_res_bus_p_mw": float(np.abs(p[bus]).max()),
            "max_abs_res_bus_q_mvar": float(np.abs(q[bus]).max()),
            "n_timesteps": int(len(p)),
        })
    identically_zero = [int(b) for b in p.columns if (p[b] == 0).all() and (q[b] == 0).all()]
    instantaneous = {int(b): int(((p[b] == 0) & (q[b] == 0)).sum()) for b in p.columns}
    instantaneous_non_zi = {b: n for b, n in instantaneous.items() if n > 0 and b not in set(zi_buses)}
    result = {
        "n_timesteps": int(len(p)),
        "per_bus": per_bus,
        "buses_with_identically_zero_pq_in_powerflow": identically_zero,
        "non_zi_buses_with_some_instantaneous_zero_pq": instantaneous_non_zi,
        "min_abs_p_over_non_zi_non_reference_buses": None,
    }
    if ybus_model is not None:
        vm = payload["states"]["vm_pu"][ybus_model.bus_order].to_numpy(float)
        va = payload["states"]["va_degree"][ybus_model.bus_order].to_numpy(float)
        s = ybus_model.injections(vm, va)
        cols = ybus_model.column_positions(zi_buses)
        for k, row in enumerate(per_bus):
            row["max_abs_ybus_injection_p_mw"] = float(np.abs(s[:, cols[k]].real).max())
            row["max_abs_ybus_injection_q_mvar"] = float(np.abs(s[:, cols[k]].imag).max())
        result["ybus_tolerance_mva"] = tolerance
    passed = all(r["max_abs_res_bus_p_mw"] == 0.0 and r["max_abs_res_bus_q_mvar"] == 0.0 for r in per_bus)
    if ybus_model is not None:
        passed = passed and all(max(r["max_abs_ybus_injection_p_mw"], r["max_abs_ybus_injection_q_mvar"]) <= tolerance
                                for r in per_bus)
    passed = passed and sorted(identically_zero) == sorted(int(b) for b in zi_buses)
    result["passed"] = bool(passed)
    return result


def apply_zero_injection_inputs(X, X_clean, zi_buses, measured_buses):
    """Noisy original inputs -> ZI-treated inputs (see module docstring).

    Returns ``(X_zi, roles)``; ``roles`` lists every column with its bus, quantity
    and whether it is a noisy physical measurement or known zero-injection information.
    """
    measured = set(int(b) for b in measured_buses)
    zi = sorted(int(b) for b in zi_buses)
    replaced = []
    for bus in zi:
        if bus in measured:
            for quantity in ("p_mw", "q_mvar"):
                column = f"bus_{bus}_{quantity}"
                if column not in X.columns:
                    raise RuntimeError(f"Measured ZI bus {bus} has no column {column}.")
                if not (X_clean[column].to_numpy(float) == 0.0).all():
                    raise RuntimeError(f"Clean {column} is not exactly zero; bus {bus} is not zero-injection.")
                replaced.append(column)
    X_zi = X.drop(columns=replaced).copy()
    for bus in zi:
        for quantity in ("p_mw", "q_mvar"):
            X_zi[zi_column(bus, quantity)] = 0.0
    roles = []
    for column in X_zi.columns:
        if column.startswith(ZI_PREFIX):
            bus = int(column[len(ZI_PREFIX):].split("_")[0])
            quantity = column[len(ZI_PREFIX):].split("_", 1)[1]
            roles.append({"column": column, "bus": bus, "quantity": quantity,
                          "role": "known_zero_injection", "noisy": False,
                          "bus_has_physical_sensor": bus in measured,
                          "replaces_original_column": f"bus_{bus}_{quantity}" if bus in measured else ""})
        else:
            parts = column.split("_")
            roles.append({"column": column, "bus": int(parts[1]), "quantity": "_".join(parts[2:]),
                          "role": "physical_measurement", "noisy": True, "bus_has_physical_sensor": True,
                          "replaces_original_column": ""})
    return X_zi, pd.DataFrame(roles)


def check_zero_injection_inputs(X_zi, zi_buses):
    """ZI columns must be exactly zero (no noise) in every row."""
    for bus in zi_buses:
        for quantity in ("p_mw", "q_mvar"):
            values = X_zi[zi_column(bus, quantity)].to_numpy(float)
            if not (values == 0.0).all():
                raise RuntimeError(f"Known ZI input {zi_column(bus, quantity)} is not exactly zero.")
    return True


def check_scaler_on_zero_columns(scaler, columns, zi_buses):
    """StandardScaler must map every known-zero column to exactly 0 (mean 0, scale 1)."""
    position = {c: i for i, c in enumerate(columns)}
    out = []
    for bus in zi_buses:
        for quantity in ("p_mw", "q_mvar"):
            i = position[zi_column(bus, quantity)]
            mean, var, scale = float(scaler.mean_[i]), float(scaler.var_[i]), float(scaler.scale_[i])
            if mean != 0.0 or var != 0.0 or scale != 1.0:
                raise RuntimeError(f"Unexpected scaler state for {zi_column(bus, quantity)}: {mean}, {var}, {scale}.")
            out.append({"column": zi_column(bus, quantity), "scaler_mean": mean, "scaler_var": var,
                        "scaler_scale": scale, "scaled_value": 0.0})
    return pd.DataFrame(out)

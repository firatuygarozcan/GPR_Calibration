"""SimBench network, bus identity and sensor placement.

Ported from PhI-GPR ``seasonal/dsse.py`` (d8f7825); the function bodies are
unchanged. The pandapower bus index is the numerical key, the exact SimBench
bus name is the stable identity.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import simbench as sb

from .config import SENSOR_RATIO, SENSOR_SEED

_SIMBENCH_BUS_NUMBER_RE = re.compile(r"\bBus\s+(\d+)\s*$", re.IGNORECASE)
BUS_IDENTITY_SCHEMA_VERSION = "simbench_exact_name_v1"


def load_network(network_code):
    net = sb.get_simbench_net(network_code)
    validate_simbench_bus_identity(net)
    net["_masterarbeit_simbench_code"] = str(network_code)
    return net


def validate_simbench_bus_identity(net):
    """Return ``internal_bus -> exact SimBench name``; missing/duplicate names raise."""
    if "name" not in net.bus.columns:
        raise RuntimeError("Loaded SimBench network has no net.bus['name'] column.")
    mapping = {}
    for bus in net.bus.index:
        bus = int(bus)
        value = net.bus.at[bus, "name"]
        if pd.isna(value) or not str(value).strip():
            raise RuntimeError(f"SimBench bus {bus} has no valid name.")
        mapping[bus] = str(value).strip()
    names = list(mapping.values())
    duplicated = sorted({name for name in names if names.count(name) > 1})
    if duplicated:
        raise RuntimeError("SimBench bus names are not unique: " + ", ".join(duplicated[:10]))
    return mapping


def bus_identity_records(net):
    names = validate_simbench_bus_identity(net)
    records = []
    for bus in net.bus.index:
        bus = int(bus)
        name = names[bus]
        match = _SIMBENCH_BUS_NUMBER_RE.search(name)
        records.append(
            {
                "internal_bus": bus,
                "simbench_bus_number": int(match.group(1)) if match else None,
                "simbench_name": name,
                "bus_label": name,
            }
        )
    return records


def attach_bus_identity_columns(frame, identity_records, bus_column="bus"):
    """Add SimBench identity columns without changing the internal bus index column."""
    result = frame.copy()
    if result.empty or bus_column not in result.columns:
        return result
    mapping = {int(row["internal_bus"]): row for row in identity_records}
    buses = result[bus_column].astype(int)
    result["bus_label"] = buses.map(
        lambda bus: mapping.get(int(bus), {}).get("bus_label", f"Internal bus {int(bus)}")
    )
    result["simbench_name"] = buses.map(lambda bus: mapping.get(int(bus), {}).get("simbench_name"))
    result["simbench_bus_number"] = buses.map(lambda bus: mapping.get(int(bus), {}).get("simbench_bus_number"))
    return result


def get_reference_buses(net):
    if len(net.ext_grid) == 0:
        raise ValueError("Network has no ext_grid/reference bus.")
    return list(dict.fromkeys(int(bus) for bus in net.ext_grid.bus))


def select_measured_buses(net, ratio=SENSOR_RATIO, seed=SENSOR_SEED):
    """Deterministic sensor placement; reference buses are never sensors (PhI-GPR, unchanged)."""
    buses = [int(bus) for bus in net.bus.index]
    references = set(get_reference_buses(net))
    non_reference = [bus for bus in buses if bus not in references]

    n_measured = max(1, int(len(buses) * ratio))
    n_measured = min(n_measured, len(non_reference))

    rng = np.random.default_rng(seed)
    selected = list(rng.choice(buses, size=n_measured, replace=False))
    for ref in [bus for bus in selected if bus in references]:
        selected.remove(ref)
        candidates = [bus for bus in non_reference if bus not in selected]
        selected.append(int(rng.choice(candidates)))
    return sorted(int(bus) for bus in selected)


def experiment_layout(net):
    """Bus lists shared by every stage, in pandapower order."""
    all_buses = [int(bus) for bus in net.bus.index]
    reference_buses = get_reference_buses(net)
    measured_buses = select_measured_buses(net)
    target_buses = [bus for bus in all_buses if bus not in set(reference_buses)]
    unmeasured_buses = [bus for bus in target_buses if bus not in set(measured_buses)]
    identity = bus_identity_records(net)
    return {
        "all_buses": all_buses,
        "reference_buses": reference_buses,
        "measured_buses": measured_buses,
        "target_buses": target_buses,
        "unmeasured_buses": unmeasured_buses,
        "identity": identity,
        "bus_names": {int(row["internal_bus"]): row["simbench_name"] for row in identity},
    }


def network_lines(net, target_buses):
    """In-service lines whose both ends are prediction targets (PhI-GPR ``network_lines``)."""
    targets = set(int(b) for b in target_buses)
    lines = []
    for index, row in net.line.iterrows():
        if not bool(row.get("in_service", True)):
            continue
        a, b = int(row["from_bus"]), int(row["to_bus"])
        if a in targets and b in targets:
            lines.append((int(index), a, b, str(row.get("name"))))
    return lines

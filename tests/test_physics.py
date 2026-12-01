"""Ported physics: Ybus injections and line currents reproduce a pandapower power flow."""

import copy

import numpy as np
import pandapower as pp
import pytest

from gpr_calibration.config import NETWORK
from gpr_calibration.network import load_network
from gpr_calibration.physics import LineLoadingModel, YbusModel, nodal_mismatch


@pytest.fixture(scope="module")
def solved():
    net = load_network(NETWORK)
    work = copy.deepcopy(net)
    pp.runpp(work, calculate_voltage_angles=True)
    return net, work


def test_injections_reproduce_res_bus(solved):
    net, work = solved
    model = YbusModel(net)
    vm = work.res_bus.loc[model.bus_order, "vm_pu"].to_numpy()[None]
    va = work.res_bus.loc[model.bus_order, "va_degree"].to_numpy()[None]
    s = model.injections(vm, va)
    p = work.res_bus.loc[model.bus_order, "p_mw"].to_numpy()[None]
    q = work.res_bus.loc[model.bus_order, "q_mvar"].to_numpy()[None]
    _, _, dp, dq = nodal_mismatch(s.real, s.imag, p, q)
    assert np.abs(dp).max() < 1e-6 and np.abs(dq).max() < 1e-6
    assert np.abs(s.real - p).max() > 1e-3  # the load-convention sign would fail


def test_line_currents_reproduce_res_line(solved):
    net, work = solved
    model = YbusModel(net)
    lines = LineLoadingModel(net, model)
    vm = work.res_bus.loc[model.bus_order, "vm_pu"].to_numpy()[None]
    va = work.res_bus.loc[model.bus_order, "va_degree"].to_numpy()[None]
    _, _, i_ka, loading = lines.currents(vm, va)
    order = lines.mapping["line_index"].tolist()
    np.testing.assert_allclose(i_ka[0], work.res_line.loc[order, "i_ka"].to_numpy(), rtol=0, atol=1e-9)
    np.testing.assert_allclose(loading[0], work.res_line.loc[order, "loading_percent"].to_numpy(), rtol=0, atol=1e-6)


def test_state_assembly_sets_reference_and_offset(solved):
    net, _ = solved
    model = YbusModel(net)
    targets = [b for b in model.bus_order if b != 0]
    vm, va = model.full_state_from_targets(np.ones((2, len(targets))), np.zeros((2, len(targets))), targets,
                                           -150.0, 1.025, 0.0, [0])
    assert vm[0, model.column_positions([0])[0]] == 1.025
    assert va[0, model.column_positions([targets[0]])[0]] == -150.0

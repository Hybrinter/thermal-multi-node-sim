"""Tests of tcs.cases.energy on a hand-made network."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from tcs.cases.energy import (
    boundary_inflow,
    link_flows,
    max_rate,
    mode_energy,
    mount_stats,
    series_imbalance,
    steady_imbalance,
    time_mean,
)
from tcs.network import compile_network, cond_flows_c, link_conductances
from tcs.types import (
    SIGMA_W_PER_M2_K4,
    BoolArray,
    Conductor,
    FloatArray,
    Network,
    Node,
    RadLink,
    SwitchSense,
    ThermalSwitch,
)

NET = Network(
    (Node("a", 100.0, False, 300.0), Node("s", 0.0, True, 250.0)),
    (Conductor("c", "a", "s", 2.0, None),),
    (RadLink("r", "a", "s", 0.1),),
)


def test_flows_and_balance() -> None:
    """Flows a to the boundary, the steady balance and an exact linear history."""
    temps = np.array([[300.0, 250.0], [310.0, 250.0]])
    q_c, q_r = link_flows(NET, temps, np.zeros((2, 0), dtype=bool))
    assert np.allclose(q_c[:, 0], [100.0, 120.0])
    assert np.allclose(boundary_inflow(NET, q_c, q_r), q_c[:, 0] + q_r[:, 0])
    load = float(q_c[0, 0] + q_r[0, 0])
    assert steady_imbalance(NET, temps[0], np.array([load, 0.0]), ()) < 1e-12
    t = np.array([0.0, 10.0])
    loads = np.array([[load, 0.0], [load, 0.0]])
    value = series_imbalance(NET, t, temps, loads, q_c, q_r)
    e_b = float(np.sum(q_c + q_r, axis=1).mean() * 10.0)
    stored = 100.0 * 10.0
    expected = abs(load * 10.0 - e_b - stored) / max(load * 10.0, e_b, stored)
    assert np.isclose(value, expected)


def test_cooldown_without_load_balances() -> None:
    """A radiating node cooling to a cold sink with zero load has an imbalance far below 1e-3."""
    net = Network((Node("n", 1000.0, False, 293.15), Node("s", 0.0, True, 3.0)), (),
                  (RadLink("r", "n", "s", 0.01),))  # fmt: skip
    t = np.linspace(0.0, 36000.0, 601)
    sol = solve_ivp(
        lambda _t, y: [-SIGMA_W_PER_M2_K4 * 0.01 * (y[0] ** 4 - 3.0**4) / 1000.0],
        (0.0, 36000.0), [293.15], t_eval=t, rtol=1e-11, atol=1e-9,
    )  # fmt: skip
    temps = np.column_stack([sol.y[0], np.full(t.size, 3.0)])
    q_c, q_r = link_flows(net, temps, np.zeros((t.size, 0), dtype=bool))
    value = series_imbalance(net, t, temps, np.zeros_like(temps), q_c, q_r)
    assert temps[-1, 0] < 250.0
    assert value < 1e-4


def _link_flows_per_row(
    net: Network, temps: FloatArray, states: BoolArray
) -> tuple[FloatArray, FloatArray]:
    """Reference: the former link_flows, one cond_flows_c call per time row."""
    cn = compile_network(net)
    sw = states.reshape(temps.shape[0], -1)
    q_c = np.zeros((temps.shape[0], len(net.conductors)))
    for combo in {tuple(bool(x) for x in row) for row in sw}:
        rows = np.flatnonzero(np.all(sw == np.array(combo, dtype=np.bool_), axis=1))
        g, q_max = link_conductances(cn, combo)
        for i in rows:
            q_c[i] = cond_flows_c(cn, temps[i], g, q_max)
    q_r = (
        SIGMA_W_PER_M2_K4 * cn.rad_af[None, :] * (temps[:, cn.rad_a] ** 4 - temps[:, cn.rad_b] ** 4)
    )
    return q_c, q_r


def _switch_net() -> Network:
    """Three nodes, a plain conductor and two switches with small power limits."""
    sw1 = ThermalSwitch(3.0, 0.1, 280.0, 270.0, SwitchSense.COLDER_END, 40.0, True)
    sw2 = ThermalSwitch(5.0, 0.0, 300.0, 290.0, SwitchSense.NODE_A, 25.0, False)
    return Network(
        (Node("a", 100.0, False, 300.0), Node("b", 50.0, False, 280.0), Node("s", 0, True, 250.0)),
        (
            Conductor("ab", "a", "b", 0.5, None),
            Conductor("w1", "a", "s", 0.0, sw1),
            Conductor("w2", "b", "s", 0.0, sw2),
        ),
        (RadLink("r", "a", "s", 0.1), RadLink("rb", "b", "s", 0.05)),
    )


def test_link_flows_vectorised_equals_per_row() -> None:
    """link_flows is array_equal to one cond_flows_c call per row, with and without switches."""
    rng = np.random.default_rng(4)
    temps = np.column_stack(
        [rng.uniform(150.0, 450.0, 500), rng.uniform(150.0, 450.0, 500), np.full(500, 250.0)]
    )
    net = _switch_net()
    states = rng.random((500, 2)) < 0.5
    plain = Network(net.nodes, (net.conductors[0],), net.rad_links)
    for case_net, case_states in ((net, states), (plain, np.zeros((500, 0), dtype=bool))):
        q_c, q_r = link_flows(case_net, temps, case_states)
        ref_c, ref_r = _link_flows_per_row(case_net, temps, case_states)
        assert np.array_equal(q_c, ref_c)
        assert np.array_equal(q_r, ref_r)
    q_c, _ = link_flows(net, temps, states)
    assert np.any(np.abs(q_c[:, 1]) > 30.0)
    assert np.all(np.abs(q_c[:, 1]) < 40.0 + 1e-9)


def test_statistics() -> None:
    """Trapezoid mean over uneven steps, rate per minute, mount stats."""
    t = np.array([0.0, 1.0, 3.0])
    v = np.array([[0.0], [2.0], [2.0]])
    assert np.isclose(time_mean(t, v)[0], (1.0 + 4.0) / 3.0)
    assert np.isclose(max_rate(t, v)[0], 120.0)
    stats = mount_stats(t, np.array([[1.0], [3.0], [3.0]]), (0,))
    assert stats is not None and np.isclose(stats[1], 3.0)
    assert mount_stats(t, np.zeros((3, 1)), ()) is None


def test_mount_stats_of_legs_sum_first() -> None:
    """Two legs: the flows are summed at each time, then the mean and the largest value
    are taken of the sum (the largest is not the sum of the per-leg maxima)."""
    t = np.array([0.0, 1.0, 3.0])
    q_c = np.array([[9.0, 1.0, 0.0], [0.5, 7.0, 4.0], [3.0, 3.0, 4.0]])
    stats = mount_stats(t, q_c, (0, 1))
    assert stats is not None
    total = q_c[:, 0] + q_c[:, 1]  # 10.0, 7.5, 6.0
    assert stats[1] == 10.0 and stats[1] < float(np.max(q_c[:, 0]) + np.max(q_c[:, 1]))
    assert np.isclose(stats[0], (0.5 * (10.0 + 7.5) * 1.0 + 0.5 * (7.5 + 6.0) * 2.0) / 3.0)
    assert np.isclose(stats[0], time_mean(t, total[:, None])[0])
    one = mount_stats(t, q_c, (2,))
    assert one == (float(time_mean(t, q_c[:, 2:3])[0]), 4.0)


def test_mode_energy_holds_the_power_over_each_step() -> None:
    """``mode_energy``: the power of the mode of each step times its length, summed over
    uneven steps, diffusion nodes only; row 0 does not count. In ``series_imbalance`` it
    counts as input energy: a constant load written as mode energy gives the same E1."""
    net = Network(
        (Node("a", 100.0, False, 300.0), Node("b", 50.0, False, 300.0),
         Node("s", 0.0, True, 250.0)),
        (Conductor("ab", "a", "b", 1.0, None),), (),
    )  # fmt: skip
    power = np.array([[1.0, 2.0, 100.0], [10.0, 0.0, 100.0], [0.0, 0.5, 100.0]])
    t = np.array([0.0, 1.0, 3.0, 7.0])
    mode = np.array([2, 0, 2, 1])
    assert mode_energy(net, power, t, mode) == 1.0 * 3.0 + 2.0 * 0.5 + 4.0 * 10.0
    assert mode_energy(net, power, t, np.array([1, 0, 2, 1])) == 44.0
    assert mode_energy(net, power, t[:1], mode[:1]) == 0.0
    trapezoid = float(np.trapezoid(power[mode] @ [1.0, 1.0, 0.0], t))
    assert trapezoid != 44.0
    temps = np.array([[300.0, 250.0], [310.0, 250.0]])
    q_c, q_r = link_flows(NET, temps, np.zeros((2, 0), dtype=bool))
    t2 = np.array([0.0, 10.0])
    load = 120.0
    loads = np.array([[load, 0.0], [load, 0.0]])
    plain = series_imbalance(NET, t2, temps, loads, q_c, q_r)
    held = series_imbalance(NET, t2, temps, np.zeros_like(loads), q_c, q_r, load * 10.0)
    assert held == pytest.approx(plain, rel=1e-12)
    assert series_imbalance(NET, t2, temps, np.zeros_like(loads), q_c, q_r) != pytest.approx(plain)

"""Tests of tcs.cases.assemble: networks, loads, absorption per life, sides, constant power."""

import dataclasses
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tcs.cases.assemble import (
    Assembler,
    EnvSetup,
    controller_of,
    periodic_interp,
    periodic_mean,
)
from tcs.cases.envload import ViewStore
from tcs.cases.point import Point
from tcs.cases.schedule import node_power
from tcs.control import WHEN_ALWAYS, WHEN_ECLIPSE, WHEN_SUNLIT
from tcs.inputs.graph_schema import LimitName
from tcs.orbit import eclipse_fraction
from tcs.types import Life, c_to_k

Bench = tuple[Path, Path, Path]


def test_chain_network_and_loads(chain_setup: EnvSetup, chain_points: dict[str, Point]) -> None:
    """Nodes, conductors and the loads of the chain bench: the constant schedule ``on``
    puts its 10 W on node a at every sample; the scheme ``day_night`` leaves the power to
    the solver, and a has no surface, so its loads are zero."""
    asm = Assembler(chain_setup, ViewStore())
    prob = asm.problem(chain_points["st_0"], True)
    net = prob.network
    assert net.node_names() == ("a", "b", "sink", "space")
    assert [c.name for c in net.conductors] == ["ab", "mount"]
    assert net.rad_links == ()
    assert prob.mount_indices == (1,)
    assert prob.mode == "on" and prob.control is None
    assert abs(prob.mean_loads_w[0] - 10.0) < 1e-9
    assert prob.schedule is not None and prob.schedule.period_s == prob.period_s
    assert bool(np.all(prob.schedule.q_w[:, 0] == 10.0))
    assert prob.outputs == (0, 1)
    ctrl = asm.problem(chain_points["orb_0"], True)
    assert ctrl.mode is None and ctrl.control is not None
    assert ctrl.control.mode_names == ("on", "off")
    assert ctrl.schedule is not None and not np.any(ctrl.schedule.q_w[:, 0])


def test_conductor_of_another_pose_is_left_out(
    chain_setup: EnvSetup, chain_points: dict[str, Point]
) -> None:
    """A conductor with poses is in the network of those poses only."""
    graph = chain_setup.graph
    point = chain_points["st_0"]
    assert point.pose == "p"
    for poses, names in ((("p",), ["ab", "mount"]), (("other",), ["mount"])):
        conductors = tuple(dataclasses.replace(c, poses=poses) for c in graph.conductors)
        setup = dataclasses.replace(
            chain_setup, graph=dataclasses.replace(graph, conductors=conductors)
        )
        net = Assembler(setup, ViewStore()).network(point)
        assert [c.name for c in net.conductors] == names


def test_boundary_temperature_follows_the_side(
    chain_setup: EnvSetup, chain_points: dict[str, Point]
) -> None:
    """The sink is at its high value for a high flux set and its low value for a low one."""
    asm = Assembler(chain_setup, ViewStore())
    high = chain_points["st_0"]
    low = dataclasses.replace(high, flux="bench_low")
    sink_high = asm.network(high).nodes[2]
    sink_low = asm.network(low).nodes[2]
    assert sink_high.boundary and sink_low.boundary
    assert sink_high.temp_k == pytest.approx(293.15, abs=1e-12)
    assert sink_low.temp_k == pytest.approx(273.15, abs=1e-12)
    installed_low = dataclasses.replace(high, flux="low_olr")
    assert asm.network(installed_low).nodes[2].temp_k == pytest.approx(273.15)


def test_plate_absorbs_in_ratio_of_absorptances(
    plate_setup: EnvSetup, plate_points: dict[str, Point]
) -> None:
    """A sunlit plate at bol and eol absorbs in the ratio of the absorptances."""
    asm = Assembler(plate_setup, ViewStore())
    point = plate_points["st_90"]
    bol = asm.problem(point, False)
    eol = asm.problem(dataclasses.replace(point, life=Life.EOL), False)
    assert abs(eol.mean_loads_w[0] / bol.mean_loads_w[0] - 0.16 / 0.15) < 1e-12
    expected = 0.15 * 1414.0 * 0.01
    assert abs(bol.mean_loads_w[0] - expected) < 1e-9 * expected
    assert bol.network.rad_links == eol.network.rad_links
    assert bol.e3_error < 1e-12


def test_absorptions_by_life(
    plate_setup: EnvSetup,
    plate_points: dict[str, Point],
    corner_setup: EnvSetup,
    corner_points: dict[str, Point],
) -> None:
    """A finish that ages absorbs differently at bol and eol; one that does not, equally."""
    asm = Assembler(plate_setup, ViewStore())
    point = plate_points["st_90"]
    sol_bol, ir_bol = asm.absorptions(point)
    sol_eol, ir_eol = asm.absorptions(dataclasses.replace(point, life=Life.EOL))
    assert not np.array_equal(sol_bol.to_nodes, sol_eol.to_nodes)
    assert np.array_equal(ir_bol.to_nodes, ir_eol.to_nodes)
    grey = Assembler(corner_setup, ViewStore())
    cpoint = corner_points["st_60"]
    a_bol = grey.absorptions(cpoint)[0]
    a_eol = grey.absorptions(dataclasses.replace(cpoint, life=Life.EOL))[0]
    assert np.array_equal(a_bol.to_nodes, a_eol.to_nodes)
    assert np.array_equal(a_bol.lost, a_eol.lost)


def test_flux_bands_need_no_schedule(
    corner_setup: EnvSetup, corner_points: dict[str, Point]
) -> None:
    """flux_bands works without a schedule or scheme and equals the bands of the point
    with one."""
    asm = Assembler(corner_setup, ViewStore())
    point = corner_points["st_60"]
    bare = dataclasses.replace(point, schedule=None, control=None)
    a = asm.flux_bands(point)
    b = asm.flux_bands(bare)
    for x, y in zip(a[:4], b[:4], strict=True):
        assert np.array_equal(x, y)
    with pytest.raises(ValueError):
        asm.problem(bare, False)


def test_steady_problem_adds_mode_power(
    corner_setup: EnvSetup, corner_points: dict[str, Point]
) -> None:
    """steady_problem: environment loads plus the constant power of the mode, no schedule."""
    asm = Assembler(corner_setup, ViewStore())
    point = dataclasses.replace(corner_points["st_60"], schedule=None, control=None)
    _, solar, albedo, earth_ir, e3 = asm.flux_bands(point)
    env_loads = np.max(solar + albedo + earth_ir, axis=0)
    on = asm.steady_problem(point, env_loads, "on", e3)
    off = asm.steady_problem(point, env_loads, "off", e3)
    power = node_power(corner_setup.graph, "on", asm.names)
    assert power[0] == 2.0
    np.testing.assert_allclose(on.mean_loads_w, env_loads + power, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(off.mean_loads_w, env_loads, rtol=0.0, atol=0.0)
    assert on.schedule is None and on.mode == "on" and off.mode == "off"
    assert on.control is None and on.e3_error == e3
    assert on.network.node_names() == asm.network(corner_points["st_60"]).node_names()
    with pytest.raises(ValueError):
        asm.steady_problem(point, env_loads[:1], "on", e3)


def test_incident_cache_holds_a_hot_bound(
    corner_setup: EnvSetup, corner_points: dict[str, Point]
) -> None:
    """11 betas for 3 flux sets stay in the incident cache."""
    asm = Assembler(corner_setup, ViewStore())
    base = corner_points["st_60"]
    first = asm.incident(base)
    for flux in ("high_albedo", "high_combined", "high_olr"):
        for beta in np.linspace(-75.0, 75.0, 11):
            asm.incident(dataclasses.replace(base, flux=flux, beta_deg=float(beta)))
    assert asm.incident(base) is first


def test_periodic_helpers() -> None:
    """Periodic interpolation wraps; the mean of a sawtooth is exact."""
    t = np.array([0.0, 1.0, 2.0, 3.0])
    v = np.array([[0.0], [1.0], [2.0], [3.0]])
    out = periodic_interp(t, v, 4.0, np.array([3.5, 4.5, -0.5]))
    assert np.allclose(out[:, 0], [1.5, 0.5, 1.5])
    assert math.isclose(float(periodic_mean(t, v, 4.0)[0]), 1.5)


def test_bench_writer_round_trip(
    tmp_path: Path,
    bench_writer: Callable[[Path, dict[str, Any], dict[str, Any], dict[str, Any]], Bench],
    chain_dicts: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    """The bench writer writes three files from the chain dictionaries."""
    paths = bench_writer(tmp_path / "w", *chain_dicts)
    assert all(p.exists() for p in paths)


def test_compiled_control_arrays(control_setup: EnvSetup) -> None:
    """``compiled_control`` of the control bench against hand values: modes in
    ``ControlDef.modes()`` order (not the order of the power row), power rows in network
    order with a zero row for ``off``, trip and reset of each sensed node from its own
    limit."""
    asm = Assembler(control_setup, ViewStore())
    assert asm.names == ("a", "b", "sink", "space")
    c = asm.compiled_control("two_rules")
    c.check(4)
    assert c.mode_names == ("low", "off", "on")
    np.testing.assert_array_equal(
        c.mode_power_w, [[2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [10.0, 0.0, 0.0, 0.0]]
    )
    assert (c.default_sunlit, c.default_eclipse) == (0, 1)
    assert c.rule_ids == ("a_hot", "cold")
    assert c.rule_start.tolist() == [0, 1, 3] and c.sense_node.tolist() == [0, 0, 1]
    want_trip = [c_to_k(70.0 - 5.0), c_to_k(0.0 + 2.0), c_to_k(-10.0 + 2.0)]
    want_reset = [c_to_k(70.0 - 8.0), c_to_k(0.0 + 5.0), c_to_k(-10.0 + 5.0)]
    np.testing.assert_allclose(c.trip_k, want_trip, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(c.reset_k, want_reset, rtol=0.0, atol=1e-12)
    assert c.rule_hot.tolist() == [True, False]
    assert c.rule_when.tolist() == [WHEN_SUNLIT, WHEN_ECLIPSE]
    assert c.rule_mode.tolist() == [1, 2]
    latch = asm.compiled_control("latch")
    assert latch.mode_names == ("on", "low") and latch.rule_when.tolist() == [WHEN_ALWAYS]
    assert latch.trip_k == pytest.approx([c_to_k(50.0)]) and latch.rule_mode.tolist() == [1]
    steady = asm.compiled_control("steady")
    assert steady.mode_names == ("on",) and steady.n_rules == 0
    assert steady.rule_start.tolist() == [0] and steady.sense_node.size == 0
    np.testing.assert_array_equal(steady.mode_power_w, [[10.0, 0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="'nothing'"):
        asm.compiled_control("nothing")
    graph = control_setup.graph
    scheme = graph.controls["latch"]
    rule = dataclasses.replace(scheme.rules[0], sense=("b",), limit=LimitName.HOT_SURVIVAL)
    bad = dataclasses.replace(scheme, rules=(rule,))
    setup = dataclasses.replace(
        control_setup, graph=dataclasses.replace(graph, controls={"latch": bad})
    )
    with pytest.raises(ValueError, match="hot_survival_c"):
        Assembler(setup, ViewStore()).compiled_control("latch")


def test_controlled_problem_holds_environment_loads_only(
    corner_control_setup: EnvSetup, make_point: Callable[..., Point]
) -> None:
    """A point with a control scheme: no mode, the scheme in arrays, the period, and a
    schedule of the environment loads on the flux grid, equal to the schedule ``off`` of
    the same point; its bands have zero power. A constant schedule keeps the flux grid
    too, and its bands hold the power of its mode at every time."""
    asm = Assembler(corner_control_setup, ViewStore())
    off_point = make_point(corner_control_setup, 60.0, "off")
    on_point = make_point(corner_control_setup, 60.0, "on")
    point = make_point(corner_control_setup, 60.0, None, control="steady")
    assert point.schedule is None and point.control == "steady"
    ctrl, off = asm.problem(point, True), asm.problem(off_point, True)
    assert ctrl.mode is None and off.mode == "off" and off.control is None
    assert ctrl.control is not None and ctrl.control.mode_names == ("on",)
    np.testing.assert_array_equal(ctrl.control.mode_power_w, [[2.0, 0.0, 0.0]])
    assert ctrl.period_s == off.period_s
    assert ctrl.schedule is not None and off.schedule is not None
    assert ctrl.schedule.period_s == ctrl.period_s
    inc = asm.incident(point).incident
    np.testing.assert_array_equal(ctrl.schedule.t_s, inc.t_s)
    np.testing.assert_array_equal(off.schedule.t_s, inc.t_s)
    np.testing.assert_allclose(ctrl.schedule.q_w, off.schedule.q_w, rtol=1e-12, atol=1e-12)
    assert float(np.ptp(ctrl.schedule.q_w[:, 0])) > 0.1
    np.testing.assert_allclose(ctrl.mean_loads_w, off.mean_loads_w, rtol=1e-12, atol=1e-12)
    assert asm.problem(point, False).schedule is None
    on = asm.problem(on_point, True)
    assert on.schedule is not None
    np.testing.assert_array_equal(on.schedule.t_s, inc.t_s)
    wall_on = np.tile([2.0, 0.0, 0.0], (inc.t_s.size, 1))  # np.ndarray[float64, (T, 3)]
    np.testing.assert_allclose(on.schedule.q_w - off.schedule.q_w, wall_on, rtol=0, atol=1e-12)
    period = ctrl.period_s
    t = np.linspace(0.0, period, 37)
    bands, plain = asm.bands_at(point, t), asm.bands_at(off_point, t)
    assert bands.power.shape == (37, 3) and not np.any(bands.power)
    for x, y in ((bands.solar, plain.solar), (bands.albedo, plain.albedo),
                 (bands.earth_ir, plain.earth_ir)):  # fmt: skip
        np.testing.assert_array_equal(x, y)
    assert float(np.max(bands.solar)) > 0.0
    np.testing.assert_array_equal(asm.bands_at(on_point, t).power, np.tile(wall_on[0], (37, 1)))


def test_controller_of_follows_the_eclipse(
    control_setup: EnvSetup, control_points_of: Callable[[EnvSetup], dict[str, Point]]
) -> None:
    """No scheme, no controller; with a scheme the sunlit flag is that of the orbit: at
    beta 0 sunlit at noon, in eclipse at midnight, for the eclipse fraction of the orbit;
    at beta 75 (above the 70 deg of 410 km) never in eclipse."""
    asm = Assembler(control_setup, ViewStore())
    points = control_points_of(control_setup)
    assert controller_of(asm.problem(points["on"], False)) is None
    prob = asm.problem(points["latch"], False)
    ctl = controller_of(prob)
    assert ctl is not None and ctl.control.mode_names == ("on", "low")
    n = 100_000
    t = np.arange(n) * prob.period_s / n
    flag = ctl.sunlit(t)
    assert flag[0] and not flag[n // 2]
    lit = 1.0 - eclipse_fraction(0.0, prob.altitude_m)
    assert 0.55 < lit < 0.7
    assert abs(float(np.mean(flag)) - lit) <= 2.0 / n
    assert bool(np.all(ctl.sunlit(t + 3.0 * prob.period_s) == flag))
    high = asm.problem(dataclasses.replace(points["latch"], beta_deg=75.0), False)
    high_ctl = controller_of(high)
    assert high_ctl is not None and bool(np.all(high_ctl.sunlit(t)))

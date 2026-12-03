"""Tests of tcs.cases.repeating: repeating orbits against steady states."""

import dataclasses
from collections.abc import Callable

import numpy as np
import pytest

from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.envload import ViewStore
from tcs.cases.point import Point
from tcs.cases.repeating import repeating_orbit
from tcs.control import NO_RULE
from tcs.orbit import eclipse_fraction
from tcs.settings import Configs
from tcs.types import c_to_k
from tests.cases.conftest import CONTROL_LOW_W, LATCH_RESET_K, LATCH_TRIP_K


def test_conduction_orbit_mean_equals_steady(
    chain_setup: EnvSetup, chain_points: dict[str, Point], configs: Configs
) -> None:
    """Conduction only: the time mean of the orbit is the steady state of the mean loads."""
    prob = Assembler(chain_setup, ViewStore()).problem(chain_points["orb_0"], True)
    rep = repeating_orbit(prob, configs)
    series = rep.series
    assert rep.converged and series.converged and series.cycle_error_k is not None
    assert rep.orbits == series.orbits >= 2
    tol = configs.orbit.tol_k
    assert np.all(np.abs(series.t_mean_k[:2] - rep.branches[0].temps_k[:2]) < tol)
    assert series.imbalance < 1e-3
    assert series.t_s[0] == 0.0 and abs(series.t_s[-1] - prob.plan.period_s) < 1e-9
    assert np.array_equal(rep.t_max_k, np.max(series.temps_k, axis=0))
    assert np.array_equal(rep.t_min_k, np.min(series.temps_k, axis=0))
    assert rep.t_max_k[0] - rep.t_min_k[0] > 5.0


def test_energy_balance_of_a_radiating_orbit(
    plate_setup: EnvSetup, make_point: Callable[..., Point], configs: Configs
) -> None:
    """A radiating plate in a repeating orbit balances its energy (rule E1)."""
    point = make_point(plate_setup, 45.0, "off")
    rep = repeating_orbit(Assembler(plate_setup, ViewStore()).problem(point, True), configs)
    assert rep.converged
    assert rep.series.imbalance < 1e-3
    assert rep.series.t_mean_k[0] < rep.branches[0].temps_k[0]
    assert rep.t_max_k[0] - rep.t_min_k[0] > 20.0


def _tight(configs: Configs, settle_tol_k: float, residual_tol_w: float) -> Configs:
    """Configs with a tighter settle tolerance of the controlled orbit and Newton residual."""
    return dataclasses.replace(
        configs,
        orbit=dataclasses.replace(configs.orbit, settle_tol_k=settle_tol_k, max_orbits=400),
        integrator=dataclasses.replace(configs.integrator, residual_tol_w=residual_tol_w),
    )


def test_no_rule_scheme_equals_the_constant_schedule(
    control_setup: EnvSetup,
    control_points_of: Callable[[EnvSetup], dict[str, Point]],
    configs: Configs,
) -> None:
    """Scheme ``steady`` (``on`` in sunlight and eclipse, no rule) gives the orbit of the
    constant schedule ``on``: the closed form a = 20 C + 10 W (1/0.25 + 1/0.5) W/K, b =
    20 C + 10 W / 0.25 W/K. With settle_tol_k 1e-9 K and a Newton residual of 1e-12 W the
    two agree to 2e-10 K (series) and 4e-10 K (peaks); with the installed residual
    (1e-6 W) only to about 3e-6 K, the Newton tolerance of a step."""
    asm = Assembler(control_setup, ViewStore())
    points = control_points_of(control_setup)
    tight = _tight(configs, 1e-9, 1e-12)
    rep = repeating_orbit(asm.problem(points["steady"], True), tight)
    on = repeating_orbit(asm.problem(points["on"], True), tight)
    c = rep.controlled
    assert c is not None and on.controlled is None
    assert rep.converged and c.settled and rep.orbits >= 2 * configs.orbit.settle_orbits
    assert np.array_equal(rep.series.t_s, on.series.t_s)
    assert np.max(np.abs(rep.series.temps_k - on.series.temps_k)) <= 1e-9
    assert np.max(np.abs(rep.t_max_k - on.t_max_k)) <= 1e-9
    assert np.max(np.abs(rep.t_min_k - on.t_min_k)) <= 1e-9
    assert rep.t_max_k[:2] == pytest.approx([c_to_k(80.0), c_to_k(60.0)], abs=1e-9)
    assert c.share.tolist() == [1.0] and c.switches_per_orbit == 0.0
    assert not np.any(c.orbit_switches) and np.all(c.orbit_share == 1.0)
    assert rep.series.mode is not None and rep.series.rule is not None
    assert not np.any(rep.series.mode) and np.all(rep.series.rule == NO_RULE)
    np.testing.assert_allclose(rep.branches[0].temps_k, on.branches[0].temps_k, atol=1e-9)


def test_day_night_scheme_follows_the_eclipse(
    control_setup: EnvSetup,
    control_points_of: Callable[[EnvSetup], dict[str, Point]],
    configs: Configs,
) -> None:
    """Scheme ``day_night`` (``on`` in sunlight, ``off`` in eclipse): two mode changes per
    orbit, the share of ``on`` is the sunlit fraction to a step, no rule commands."""
    prob = Assembler(control_setup, ViewStore()).problem(
        control_points_of(control_setup)["day_night"], True
    )
    rep = repeating_orbit(prob, configs)
    c = rep.controlled
    assert c is not None and rep.converged
    assert prob.control is not None and prob.control.mode_names == ("on", "off")
    lit = 1.0 - eclipse_fraction(0.0, prob.altitude_m)
    assert abs(c.share[0] - lit) <= 2.0 * configs.orbit.dt_s / prob.period_s
    assert c.switches_per_orbit == 2.0 and c.orbit_switches[-1] == 2
    assert rep.series.rule is not None and np.all(rep.series.rule == NO_RULE)
    assert rep.series.imbalance < 1e-6


def test_latch_scheme_settles_on_its_thresholds(
    control_setup: EnvSetup,
    control_points_of: Callable[[EnvSetup], dict[str, Point]],
    configs: Configs,
) -> None:
    """Scheme ``latch`` (``on`` 10 W, ``low`` 2 W when a passes 50 C, back below 48 C):
    it settles; the peaks of a lie within one step of the trip and reset temperatures; the
    mode shares of the last orbit recounted from ``series.mode`` lie in the settle window
    and within the share tolerance of the mean; the peaks envelop the series; E1 closes
    (2e-8); branch 0 is the closed-form steady state of the mean power applied."""
    prob = Assembler(control_setup, ViewStore()).problem(
        control_points_of(control_setup)["latch"], True
    )
    rep = repeating_orbit(prob, configs)
    c, series, control = rep.controlled, rep.series, prob.control
    assert c is not None and control is not None
    assert series.mode is not None and series.rule is not None
    assert rep.converged and c.settled and series.converged
    assert float(np.max(c.gap_k)) <= configs.orbit.settle_tol_k
    assert c.gap_share <= configs.orbit.settle_duty_tol
    assert rep.orbits == c.result.orbits_run >= 2 * configs.orbit.settle_orbits
    trip, reset = c_to_k(70.0 + LATCH_TRIP_K), c_to_k(70.0 + LATCH_RESET_K)
    a = series.temps_k[:, 0]
    step = np.diff(a)
    assert trip <= rep.t_max_k[0] <= trip + float(np.max(step))
    assert reset + float(np.min(step)) <= rep.t_min_k[0] <= reset
    assert np.all(rep.t_max_k >= np.max(series.temps_k, axis=0))
    assert np.all(rep.t_min_k <= np.min(series.temps_k, axis=0))
    h = np.diff(series.t_s)
    recount = np.bincount(series.mode[1:], weights=h, minlength=2) / series.t_s[-1]
    np.testing.assert_allclose(recount, c.orbit_share[-1], rtol=0.0, atol=1e-12)
    assert np.all(c.share_min - 1e-12 <= recount) and np.all(recount <= c.share_max + 1e-12)
    assert c.window_orbits == configs.orbit.settle_orbits
    assert np.max(np.abs(recount - c.share)) <= configs.orbit.settle_duty_tol
    assert c.share.sum() == pytest.approx(1.0, abs=1e-12)
    assert 0.2 < c.share[1] < 0.8 and c.switches_per_orbit >= 6.0
    assert np.array_equal(series.rule == 0, series.mode == 1)
    assert np.all(series.rule[series.mode == 0] == NO_RULE)
    assert series.imbalance < 1e-6
    p = float(c.share @ control.mode_power_w[:, 0])
    assert p == pytest.approx(10.0 * c.share[0] + CONTROL_LOW_W * c.share[1], abs=1e-12)
    want = [c_to_k(20.0 + p / 0.25 + p / 0.5), c_to_k(20.0 + p / 0.25)]
    assert rep.branches[0].converged
    np.testing.assert_allclose(rep.branches[0].temps_k[:2], want, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(series.t_mean_k[:2], want, rtol=0.0, atol=0.1)


def test_controlled_orbit_without_enough_orbits_is_returned_unsettled(
    control_setup: EnvSetup,
    control_points_of: Callable[[EnvSetup], dict[str, Point]],
    configs: Configs,
) -> None:
    """With max_orbits below twice settle_orbits the stop test cannot be made: the orbit
    comes back with converged False and the gaps infinite, without an exception."""
    prob = Assembler(control_setup, ViewStore()).problem(
        control_points_of(control_setup)["latch"], True
    )
    short = dataclasses.replace(configs, orbit=dataclasses.replace(configs.orbit, max_orbits=5))
    assert short.orbit.max_orbits < 2 * short.orbit.settle_orbits
    rep = repeating_orbit(prob, short)
    c = rep.controlled
    assert c is not None and not rep.converged and not c.settled
    assert rep.orbits == 5 and not rep.series.converged
    assert bool(np.all(np.isinf(c.gap_k))) and np.isinf(c.gap_share)
    assert c.orbit_share.shape == (5, 2)
    assert np.all(rep.t_max_k >= rep.t_min_k)

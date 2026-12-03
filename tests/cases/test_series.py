"""Tests of tcs.cases.series: statistics of a solver result."""

import dataclasses
from collections.abc import Callable

import numpy as np

from tcs.cases.assemble import Assembler, EnvSetup, controller_of
from tcs.cases.envload import ViewStore
from tcs.cases.point import Point
from tcs.cases.series import make_series
from tcs.settings import Configs
from tcs.solve import solve_transient
from tcs.types import c_to_k
from tests.cases.conftest import wave_problem


def test_series_of_a_transient(
    chain_setup: EnvSetup, chain_points: dict[str, Point], configs: Configs
) -> None:
    """Rate, mean and the mount flow of a short transient."""
    prob = Assembler(chain_setup, ViewStore()).problem(chain_points["st_0"], True)
    assert prob.schedule is not None
    res = solve_transient(
        prob.network, prob.schedule, np.full(4, 293.15), 600.0, 60.0, configs.integrator
    )
    series = make_series(prob, res, False)
    assert series.cycle_error_k is None and series.switch_on.shape == (len(res.t_s), 0)
    assert abs(series.rate_k_per_min[0] - 0.6) < 0.02
    assert series.q_mount_w is not None and series.q_mount_w[1] < 1.0
    assert series.imbalance < 1e-3


def test_series_of_a_controlled_transient(
    control_setup: EnvSetup,
    control_points_of: Callable[[EnvSetup], dict[str, Point]],
    configs: Configs,
) -> None:
    """Two orbits of the latch scheme from 20 C: the series keeps the modes and rules of
    the solver; E1 with the mode energy (3e-7) is as small as that of an uncontrolled
    power that changes over the orbit (``wave_problem``) over the same time, and without
    it about 1."""
    asm = Assembler(control_setup, ViewStore())
    points = control_points_of(control_setup)
    prob = asm.problem(points["latch"], True)
    plain = wave_problem(control_setup)
    assert prob.schedule is not None and plain.schedule is not None
    start = np.full(4, c_to_k(40.0))
    end = 2.0 * prob.period_s
    controller = controller_of(prob)
    res = solve_transient(prob.network, prob.schedule, start, end, 15.0, configs.integrator,
                          controller)  # fmt: skip
    ref = solve_transient(plain.network, plain.schedule, start, end, 15.0, configs.integrator)
    series = make_series(prob, res, False)
    assert series.mode is res.mode and series.rule is res.rule and series.mode is not None
    assert int(np.count_nonzero(np.diff(series.mode[1:]))) >= 4
    uncontrolled = make_series(plain, ref, False).imbalance
    assert series.imbalance < 1e-6 and uncontrolled < 1e-5
    without = make_series(dataclasses.replace(prob, control=None), res, False)
    assert without.mode is res.mode and without.imbalance > 0.5
    assert make_series(plain, ref, False).mode is None

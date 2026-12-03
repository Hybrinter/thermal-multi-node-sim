"""Solve 2: the repeating orbit of one problem and its orbit-mean state (spec 3.2).

Non-obvious behaviour:
    - The steady branches of the orbit-mean loads are solved first. Branch 0 is the
      orbit-mean state. The repeating orbit starts from it when it converged, else from
      the default start of ``solve_cyclic`` (the steady state of the mean loads, or the
      node defaults), so the mean state is not solved twice.
    - The orbits use ``configs.orbit`` (``dt_s``, ``tol_k``, ``max_orbits``) and the steady
      and integrator settings. An ``until_settled`` transient uses the same ``dt_s`` and
      the same period grid, so its orbits are bit-identical to these from the same start.
    - The peaks are the largest and the smallest value of each node over every output
      row of the last orbit, row 0 (the start of that orbit) included.
    - With a control scheme (``problem.control``) the orbit is solved by
      ``solve.solve_cyclic_controlled`` from two starts (``orbit.settle_orbits``,
      ``settle_tol_k``, ``settle_duty_tol``, ``max_orbits``). The peaks are then the
      envelope of the settle window of both runs; ``converged`` says the stop test was
      met; ``series`` is the last orbit of the hot-start run. The orbit-mean state is
      solved after the orbit, with the mean power the scheme applied (the mode shares
      times the mode powers) added to the mean environment loads.
    - The start-to-end drift of one orbit means nothing for a controlled orbit (a latch
      pattern need not repeat orbit by orbit), so its ``series.cycle_error_k`` is the
      largest temperature gap of the bracket over the diffusion nodes
      (``bracket_gap_k``: ``max(gap_k)``), None when that is not finite.

Classes: RepeatingOrbit. Functions: repeating_orbit, bracket_gap_k.

Satisfies: spec 3.2; closed-loop duty plan, "Solver".
"""

import dataclasses
from dataclasses import dataclass

import numpy as np

from ..settings import Configs
from ..solve import ControlledOrbit, solve_cyclic, solve_cyclic_controlled
from ..types import FloatArray
from .assemble import Problem, controller_of
from .series import Series, make_series
from .steady import SteadyBranch, steady_branches


@dataclass(frozen=True, slots=True, eq=False)
class RepeatingOrbit:
    """The repeating orbit of one problem.

    Inputs (fields):
        branches (tuple[SteadyBranch, ...]): steady branches of the orbit-mean loads;
            branch 0 is the orbit-mean state.
        series (Series): the last orbit, ``t_s`` from orbit noon (0 to the period).
        t_max_k, t_min_k (FloatArray (N,)): peaks of each node over the last orbit, K.
        orbits (int): orbits integrated (with a control scheme: of each of the two
            runs).
        converged (bool): the repeat estimate is below ``orbit.tol_k``; with a control
            scheme, the stop test of the two runs was met.
        controlled (ControlledOrbit | None): with a control scheme, the mode shares,
            the mode changes and what is left of the stop test.
    """

    branches: tuple[SteadyBranch, ...]
    series: Series
    t_max_k: FloatArray  # np.ndarray[float64, (N,)]
    t_min_k: FloatArray  # np.ndarray[float64, (N,)]
    orbits: int
    converged: bool
    controlled: ControlledOrbit | None = None


def repeating_orbit(problem: Problem, configs: Configs) -> RepeatingOrbit:
    """Repeating orbit and orbit-mean state of one problem.

    Inputs: problem (Problem): with its periodic schedule; configs (Configs): ``orbit``,
        ``steady`` and ``integrator`` are used.
    Outputs: RepeatingOrbit.
    Notes: raises ValueError without a schedule; a solver failure (RuntimeError)
        propagates.
    """
    if problem.schedule is None:
        raise ValueError("internal: a repeating orbit needs the load schedule")
    controller = controller_of(problem)
    if controller is not None:
        return _controlled_orbit(problem, configs)
    branches = steady_branches(problem, configs.steady)
    start = branches[0].temps_k if branches[0].converged else None
    orbit = configs.orbit
    res = solve_cyclic(
        problem.network,
        problem.schedule,
        orbit.dt_s,
        orbit.tol_k,
        orbit.max_orbits,
        configs.steady,
        configs.integrator,
        start,
    )
    series = make_series(problem, res, True)
    return RepeatingOrbit(
        branches=branches,
        series=series,
        t_max_k=np.max(res.temps_k, axis=0),
        t_min_k=np.min(res.temps_k, axis=0),
        orbits=res.orbits_run,
        converged=res.converged,
    )


def bracket_gap_k(problem: Problem, found: ControlledOrbit) -> float | None:
    """The cycle error of a controlled orbit: the largest temperature gap of the bracket.

    Inputs: problem (Problem); found (ControlledOrbit).
    Outputs: float | None: the largest ``gap_k`` over the diffusion nodes, K; None when
        it is not finite (fewer than 2 K orbits were run) or there is no diffusion node.
    """
    free = np.array([not n.boundary for n in problem.network.nodes], dtype=np.bool_)  # (N,)
    gaps = found.gap_k[free]  # np.ndarray[float64, (n,)]
    if gaps.size == 0:
        return None
    largest = float(np.max(gaps))
    return largest if np.isfinite(largest) else None


def _controlled_orbit(problem: Problem, configs: Configs) -> RepeatingOrbit:
    """Repeating orbit of a problem with a control scheme (module notes).

    Inputs: problem (Problem): with its schedule and ``control``; configs (Configs).
    Outputs: RepeatingOrbit with ``controlled`` set.
    """
    controller = controller_of(problem)
    assert controller is not None and problem.schedule is not None
    orbit = configs.orbit
    found = solve_cyclic_controlled(
        problem.network,
        problem.schedule,
        controller,
        orbit.dt_s,
        orbit.settle_orbits,
        orbit.settle_tol_k,
        orbit.settle_duty_tol,
        orbit.max_orbits,
        configs.steady,
        configs.integrator,
    )
    mean_power = found.share @ controller.control.mode_power_w  # np.ndarray[float64, (N,)]
    mean_problem = dataclasses.replace(problem, mean_loads_w=problem.mean_loads_w + mean_power)
    series = dataclasses.replace(
        make_series(problem, found.result, True), cycle_error_k=bracket_gap_k(problem, found)
    )
    return RepeatingOrbit(
        branches=steady_branches(mean_problem, configs.steady),
        series=series,
        t_max_k=found.t_max_k,
        t_min_k=found.t_min_k,
        orbits=found.result.orbits_run,
        converged=found.settled,
        controlled=found,
    )

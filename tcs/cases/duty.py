"""The achieved duty of a controlled case: summary values, the rows of ``duty.csv`` and
the events of ``modes.csv`` (closed-loop duty plan, "Outputs").

The duty is the share of time in the sunlit default mode of the scheme
(``mode_names[default_sunlit]``).

Non-obvious behaviour:
    - Orbit case: ``duty`` is the mean share over the settle window of both bracket runs
      (``ControlledOrbit.share``), ``duty_min`` / ``duty_max`` the smallest and largest
      share of one orbit among them, ``switches_per_orbit`` their mean mode changes per
      orbit, ``mode_share`` the mean share of every mode. The rows of ``duty.csv`` are
      the last ``window_orbits`` orbits of the hot-start run, the only run whose
      per-orbit shares are kept, numbered as orbits of that run; their mean share
      differs from ``duty`` by half the difference between the two runs (at most
      ``settle_duty_tol / 2`` when settled), and ``duty_min`` / ``duty_max`` may lie
      outside them. The events are those of the last orbit (``series``), numbered as
      that orbit of the hot-start run, times within the orbit. Its first step is
      compared with the last step of the orbit before it in that run
      (``ControlledOrbit.step_before``), not with its own last step: a latch that runs
      free of the orbit does not end an orbit in the mode it started it. So the events
      of the orbit are as many as ``orbit_switches`` counted for it. A run of one orbit
      has no step before: its first step is the start of the run and is no change.
    - Transient: ``duty``, ``switches_per_orbit`` and ``mode_share`` are those of the
      last whole orbit of the run, ``duty_min`` / ``duty_max`` over every whole orbit; a
      last part orbit is left out of these, and a run without a whole orbit has None.
      ``duty.csv`` has every orbit of the run, a last part orbit too (its shares are of
      the part run), and the events are every mode change of the run, times from its
      start.
    - ``duty_of_sunlit`` is ``duty`` divided by the sunlit share of the orbit
      (``mode_events.sunlit_share`` on the time grid of the last orbit, or of the last
      whole orbit of a transient): the share of the time in sunlight spent in the
      sunlit default mode. It exceeds 1 only when a scheme commands that mode in
      eclipse; None when the orbit has no sunlight or there is no duty.
    - ``sunlit_fraction`` of a ``duty.csv`` row uses the same flag on the grid of that
      orbit (for an orbit case the grid of the last orbit, the same for every orbit).
    - A case without a control scheme (and a bound) has no duty: ``duty_of`` gives None.

Classes: DutyOrbit, DutyResult. Functions: duty_of.

Satisfies: closed-loop duty plan, "Outputs" (``summary.csv``, ``duty.csv``,
``modes.csv``, ``run.json``).
"""

from dataclasses import dataclass

import numpy as np

from ..types import FloatArray, IntArray
from .assemble import controller_of
from .mode_events import ModeEvent, mode_events, sunlit_share
from .solve_case import CaseSolution, OrbitSolution, TransientSolution


@dataclass(frozen=True, slots=True)
class DutyOrbit:
    """One row of ``duty.csv``.

    Inputs (fields): orbit (int): 1-based; sunlit_fraction (float); switches (int): mode
        changes in the orbit; shares (tuple[float, ...]): share of every mode, in
        ``mode_names`` order.
    """

    orbit: int
    sunlit_fraction: float
    switches: int
    shares: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class DutyResult:
    """The duty outputs of one controlled case (module notes).

    Inputs (fields):
        control (str): id of the scheme; mode_names (tuple[str, ...]); default_sunlit
            (int): index of the sunlit default mode;
        duty, duty_min, duty_max, duty_of_sunlit, switches_per_orbit (float | None);
        mode_share (tuple[float, ...] | None): mean share of every mode;
        orbits (tuple[DutyOrbit, ...]): the rows of ``duty.csv``;
        events (tuple[ModeEvent, ...]): the rows of ``modes.csv``.
    """

    control: str
    mode_names: tuple[str, ...]
    default_sunlit: int
    duty: float | None
    duty_min: float | None
    duty_max: float | None
    duty_of_sunlit: float | None
    switches_per_orbit: float | None
    mode_share: tuple[float, ...] | None
    orbits: tuple[DutyOrbit, ...]
    events: tuple[ModeEvent, ...]


def _of_sunlit(duty: float | None, sunlit: float | None) -> float | None:
    """``duty / sunlit``; None without a duty or without sunlight. Outputs: float | None."""
    if duty is None or sunlit is None or not sunlit > 0.0:
        return None
    return duty / sunlit


def _rows(
    shares: FloatArray, switches: IntArray, sunlit: FloatArray, first: int
) -> tuple[DutyOrbit, ...]:
    """Rows of ``duty.csv``.

    Inputs: shares (FloatArray (O, M)); switches (IntArray (O,)); sunlit (FloatArray
        (O,)); first (int): number of the first orbit.
    Outputs: tuple[DutyOrbit, ...].
    """
    return tuple(
        DutyOrbit(first + o, float(sunlit[o]), int(switches[o]), tuple(float(v) for v in shares[o]))
        for o in range(shares.shape[0])
    )


def _orbit_duty(solution: OrbitSolution, control_id: str) -> DutyResult | None:
    """Duty of a controlled repeating orbit (module notes). Outputs: DutyResult | None."""
    found = solution.result.controlled
    control = solution.problem.control
    controller = controller_of(solution.problem)
    series = solution.result.series
    if found is None or control is None or controller is None:
        return None
    s = control.default_sunlit
    sunlit = sunlit_share(controller.sunlit, series.t_s)
    w = min(found.window_orbits, found.orbit_share.shape[0])
    o = found.orbit_share.shape[0]
    rows = _rows(found.orbit_share[o - w :], found.orbit_switches[o - w :],
                 np.full(w, sunlit), o - w + 1)  # fmt: skip
    events: list[ModeEvent] = []
    if series.mode is not None and series.rule is not None and series.mode.size > 1:
        events = mode_events(series.t_s, series.temps_k, series.mode, series.rule, control,
                             found.step_before, found.result.orbits_run)  # fmt: skip
    duty = float(found.share[s])
    return DutyResult(
        control=control_id,
        mode_names=control.mode_names,
        default_sunlit=s,
        duty=duty,
        duty_min=float(found.share_min[s]),
        duty_max=float(found.share_max[s]),
        duty_of_sunlit=_of_sunlit(duty, sunlit),
        switches_per_orbit=float(found.switches_per_orbit),
        mode_share=tuple(float(v) for v in found.share),
        orbits=rows,
        events=tuple(events),
    )


def _transient_duty(solution: TransientSolution, control_id: str) -> DutyResult | None:
    """Duty of a controlled transient (module notes). Outputs: DutyResult | None."""
    run = solution.run
    control = solution.problem.control
    shares, switches, sunlit = run.orbit_share, run.orbit_switches, run.orbit_sunlit
    if control is None or shares is None or switches is None or sunlit is None:
        return None
    s = control.default_sunlit
    whole = shares.shape[0] - (1 if run.last_is_partial else 0)
    duty = duty_min = duty_max = per_orbit = None
    mode_share: tuple[float, ...] | None = None
    of_sunlit = None
    if whole > 0:
        duty = float(shares[whole - 1, s])
        duty_min = float(np.min(shares[:whole, s]))
        duty_max = float(np.max(shares[:whole, s]))
        per_orbit = float(switches[whole - 1])
        mode_share = tuple(float(v) for v in shares[whole - 1])
        of_sunlit = _of_sunlit(duty, float(sunlit[whole - 1]))
    return DutyResult(
        control=control_id,
        mode_names=control.mode_names,
        default_sunlit=s,
        duty=duty,
        duty_min=duty_min,
        duty_max=duty_max,
        duty_of_sunlit=of_sunlit,
        switches_per_orbit=per_orbit,
        mode_share=mode_share,
        orbits=_rows(shares, switches, sunlit, 1),
        events=run.mode_events or (),
    )


def duty_of(solution: CaseSolution) -> DutyResult | None:
    """The duty outputs of a case (module notes).

    Inputs: solution (CaseSolution). Outputs: DutyResult | None: None for a case
        without a control scheme, a bound or a failed case.
    """
    if isinstance(solution, OrbitSolution | TransientSolution):
        control_id = solution.point.control
        if control_id is None or solution.problem.control is None:
            return None
        if isinstance(solution, OrbitSolution):
            return _orbit_duty(solution, control_id)
        return _transient_duty(solution, control_id)
    return None

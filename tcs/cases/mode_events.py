"""Mode changes of a controlled history as event records, and the sunlit share of a time
grid (closed-loop duty outputs: ``modes.csv``, ``duty.csv``).

``mode_events`` is the one place that turns recorded modes into events. The repeating
orbit calls it on the last orbit (``duty.duty_of``) and a transient calls it on every
segment while it steps (``settle._Run.add``), so a transient without its full history
gives the same events as with it.

Non-obvious behaviour:
    - Row i >= 1 of ``mode`` / ``rule`` is the step from row i - 1 to row i. A change is
      a step whose mode differs from the mode of the step before; its time is the start
      of that step (``t_s[i - 1]``) and the temperatures that count are those at the
      start of the step (row i - 1), the ones the controller decided from.
    - The first step of a segment is compared with ``before`` (the mode and rule of the
      step before it). ``before`` None (the start of a run) gives no event for the first
      step, as ``solve.mode_changes`` counts no change there. A repeating orbit passes
      the last step of the orbit before it in the same run
      (``ControlledOrbit.step_before``), not its own last step: a latch that runs free
      of the orbit does not end an orbit in the mode it started it.
    - Node of an event: when a rule commands the new mode, the sensed node of that rule
      that is furthest past its trip temperature (``temp - trip`` for a hot rule,
      ``trip - temp`` for a cold one, the largest; on a tie the first sensed node). When
      the new mode is a default mode and the step before was commanded by a rule, the
      sensed node of THAT rule closest to its reset temperature (``temp - reset`` for a
      hot rule, ``reset - temp`` for a cold one, the largest), the node that came back
      last. A change between two default modes (eclipse entry or exit) has no node.
      The distances are signed and not checked: a rule latched earlier can start to
      command only when its ``when`` matches, and a rule can stop commanding while still
      latched.
    - ``sunlit_share`` weighs the sunlit flag at the middle of every step (the flag the
      controller decides with) by the step length, so a no-rule scheme with the
      sunlit mode in sunlight has a share of time in that mode equal to it.

Classes: ModeEvent. Functions: mode_events, sunlit_share.

Satisfies: closed-loop duty plan, "Outputs".
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..control import NO_RULE, CompiledControl
from ..types import BoolArray, FloatArray, IntArray

NO_NODE: int = -1


@dataclass(frozen=True, slots=True)
class ModeEvent:
    """One mode change.

    Inputs (fields):
        orbit (int): 1-based orbit of the change (of the run, or of the hot-start run of
            a repeating orbit).
        t_s (float): start of the first step in the new mode, s (time within the orbit,
            or from the start of a run).
        mode (int): index of the new mode in ``CompiledControl.mode_names``.
        rule (int): index of the rule that commands the new mode, ``NO_RULE`` (-1) for a
            default mode.
        node (int): network index of the node of the event (module notes), ``NO_NODE``
            (-1) when there is none.
        temp_k (float): temperature of that node at the start of the step, K; NaN
            without a node.
    """

    orbit: int
    t_s: float
    mode: int
    rule: int
    node: int
    temp_k: float


def _rule_node(
    control: CompiledControl, rule: int, temps_k: FloatArray, trip: bool
) -> tuple[int, float]:
    """The node of a rule for an event (module notes).

    Inputs: control (CompiledControl); rule (int): rule index; temps_k (FloatArray (N,)):
        temperatures at the start of the step, K; trip (bool): True for the trip (the
        rule commands the new mode), False for the release.
    Outputs: tuple (node index, its temperature in K).
    """
    lo, hi = int(control.rule_start[rule]), int(control.rule_start[rule + 1])
    nodes = control.sense_node[lo:hi]  # np.ndarray[int64, (k,)]
    temps = temps_k[nodes]  # np.ndarray[float64, (k,)]
    ref = control.trip_k[lo:hi] if trip else control.reset_k[lo:hi]  # (k,)
    sign = 1.0 if bool(control.rule_hot[rule]) else -1.0
    best = int(np.argmax(sign * (temps - ref)))
    return int(nodes[best]), float(temps[best])


def mode_events(
    t_s: FloatArray,
    temps_k: FloatArray,
    mode: IntArray,
    rule: IntArray,
    control: CompiledControl,
    before: tuple[int, int] | None,
    orbit: int,
    offset_s: float = 0.0,
) -> list[ModeEvent]:
    """The mode changes of one segment as events (module notes).

    Inputs:
        t_s (FloatArray (S + 1,)): times of the rows, s.
        temps_k (FloatArray (S + 1, N)): temperatures of the rows, K.
        mode, rule (IntArray (S + 1,)): mode and rule of the step ending at each row;
            row 0 is not read.
        control (CompiledControl): the scheme.
        before (tuple[int, int] | None): mode and rule of the step before step 1; None
            at the start of a run.
        orbit (int): 1-based orbit number written on every event.
        offset_s (float): added to every time (start of the segment in a run), s.
    Outputs: list[ModeEvent] in time order.
    """
    out: list[ModeEvent] = []
    if mode.size < 2:
        return out
    prev_mode = int(mode[1]) if before is None else before[0]
    prev_rule = int(rule[1]) if before is None else before[1]
    changed = np.flatnonzero(mode[1:] != np.concatenate(([prev_mode], mode[1:-1]))) + 1
    for i in changed.tolist():
        new_rule = int(rule[i])
        old_rule = prev_rule if i == 1 else int(rule[i - 1])
        node, temp = NO_NODE, float("nan")
        if new_rule != NO_RULE:
            node, temp = _rule_node(control, new_rule, temps_k[i - 1], True)
        elif old_rule != NO_RULE:
            node, temp = _rule_node(control, old_rule, temps_k[i - 1], False)
        out.append(
            ModeEvent(orbit, offset_s + float(t_s[i - 1]), int(mode[i]), new_rule, node, temp)
        )
    return out


def sunlit_share(sunlit: Callable[[FloatArray], BoolArray], t_s: FloatArray) -> float:
    """Share of a time grid that is sunlit, the flag taken at the middle of every step.

    Inputs: sunlit (Callable[[FloatArray], BoolArray]): the sunlit flag of the
        controller (``Controller.sunlit``); t_s (FloatArray (S + 1,)): the grid, s.
    Outputs: float in [0, 1]; 0 for a grid without a step.
    """
    if t_s.size < 2:
        return 0.0
    h = np.diff(t_s)  # np.ndarray[float64, (S,)]
    mid = 0.5 * (t_s[:-1] + t_s[1:])  # np.ndarray[float64, (S,)]
    flag = np.asarray(sunlit(mid), dtype=np.bool_)  # np.ndarray[bool, (S,)]
    return float(np.sum(h[flag]) / float(t_s[-1] - t_s[0]))

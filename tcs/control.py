"""Power-mode control: latch rules that choose the power mode of every time step from the
node temperatures (closed-loop duty).

A control scheme has two default modes (sunlit and eclipse) and an ordered list of latch
rules. ``decide`` is the one place that turns temperatures into a mode; the Python steps
of ``tcs.solve`` and the compiled kernel ``tcs.solve_kernel`` both call it.

Non-obvious behaviour:
    - A rule senses one or more nodes. A hot rule latches when ANY sensed node is at or
      above its trip temperature and releases when EVERY sensed node is at or below its
      reset temperature. A cold rule mirrors this (at or below the trip, at or above the
      reset). Each sensed node has its own two temperatures.
    - Every latch is updated at every decision, also when the rule's ``when`` does not
      match: ``when`` only gates whether a latched rule commands the mode.
    - Rules are in priority order. The first latched rule whose ``when`` matches gives
      the mode; with none, the default mode of the sunlit flag holds.
    - ``decide`` changes ``latched`` in place and is idempotent: a second call with the
      same temperatures gives the same latches and the same mode, as long as the trip of
      a rule lies beyond its reset (validated on the inputs).
    - The solver decides once per step of its time grid, from the temperatures at the
      start of the step and the sunlit flag at the middle of the step. The power of the
      chosen mode is added to the loads of that whole step.
    - ``empty_control`` is the control of a problem without a scheme: one mode with zero
      power and no rule. The solver does not call ``decide`` for it.

Classes: CompiledControl, Controller. Functions: empty_control, decide.

Satisfies: closed-loop duty plan, "Solver".
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import accel
from .types import BoolArray, FloatArray, IntArray

WHEN_ALWAYS: int = 0
WHEN_SUNLIT: int = 1
WHEN_ECLIPSE: int = 2
NO_RULE: int = -1


@dataclass(frozen=True, slots=True, eq=False)
class CompiledControl:
    """One control scheme in arrays, in the node order of a network.

    Inputs (fields):
        mode_names (tuple[str, ...]): the M modes the scheme can command.
        mode_power_w (FloatArray (M, N)): power of every node in every mode, W.
        default_sunlit, default_eclipse (int): mode index without a commanding rule.
        rule_ids (tuple[str, ...]): the R rules in priority order.
        rule_start (IntArray (R + 1,)): rule r senses entries ``rule_start[r]`` to
            ``rule_start[r + 1] - 1`` of the three sense arrays.
        sense_node (IntArray (K,)): node index of each sensed node.
        trip_k, reset_k (FloatArray (K,)): trip and reset temperature of each, K.
        rule_hot (BoolArray (R,)): True for a rule that trips upward.
        rule_when (IntArray (R,)): ``WHEN_ALWAYS``, ``WHEN_SUNLIT`` or ``WHEN_ECLIPSE``.
        rule_mode (IntArray (R,)): mode index a latched rule commands.
    """

    mode_names: tuple[str, ...]
    mode_power_w: FloatArray  # np.ndarray[float64, (M, N)]
    default_sunlit: int
    default_eclipse: int
    rule_ids: tuple[str, ...]
    rule_start: IntArray  # np.ndarray[int64, (R + 1,)]
    sense_node: IntArray  # np.ndarray[int64, (K,)]
    trip_k: FloatArray  # np.ndarray[float64, (K,)]
    reset_k: FloatArray  # np.ndarray[float64, (K,)]
    rule_hot: BoolArray  # np.ndarray[bool, (R,)]
    rule_when: IntArray  # np.ndarray[int64, (R,)]
    rule_mode: IntArray  # np.ndarray[int64, (R,)]

    @property
    def n_modes(self) -> int:
        """Number of modes. Outputs: int."""
        return len(self.mode_names)

    @property
    def n_rules(self) -> int:
        """Number of rules. Outputs: int."""
        return len(self.rule_ids)

    def check(self, n_nodes: int) -> None:
        """Raise ValueError when the arrays do not fit each other or a network.

        Inputs: n_nodes (int): N of the network. Outputs: None.
        """
        m, r, k = self.n_modes, self.n_rules, int(self.sense_node.size)
        if m < 1 or self.mode_power_w.shape != (m, n_nodes):
            raise ValueError(f"mode_power_w must have shape ({m}, {n_nodes})")
        if not (0 <= self.default_sunlit < m and 0 <= self.default_eclipse < m):
            raise ValueError("a default mode index is out of range")
        if self.rule_start.shape != (r + 1,) or int(self.rule_start[0]) != 0:
            raise ValueError("rule_start must have R + 1 entries and start at 0")
        if int(self.rule_start[-1]) != k or np.any(np.diff(self.rule_start) < 1):
            raise ValueError("every rule must sense at least one node")
        if self.trip_k.shape != (k,) or self.reset_k.shape != (k,):
            raise ValueError("trip_k and reset_k must have one entry per sensed node")
        if k and not (0 <= int(self.sense_node.min()) and int(self.sense_node.max()) < n_nodes):
            raise ValueError("a sensed node index is out of range")
        for name, arr in (("rule_hot", self.rule_hot), ("rule_when", self.rule_when),
                          ("rule_mode", self.rule_mode)):  # fmt: skip
            if arr.shape != (r,):
                raise ValueError(f"{name} must have one entry per rule")
        if r and not (0 <= int(self.rule_mode.min()) and int(self.rule_mode.max()) < m):
            raise ValueError("a rule mode index is out of range")


@dataclass(frozen=True, slots=True, eq=False)
class Controller:
    """A control scheme and the sunlit flag it needs.

    Inputs (fields):
        control (CompiledControl).
        sunlit (Callable[[FloatArray], BoolArray]): sunlit flag at times in s on the time
            axis of the load schedule (any value; a periodic caller wraps them).
    """

    control: CompiledControl
    sunlit: Callable[[FloatArray], BoolArray]


def empty_control(n_nodes: int) -> CompiledControl:
    """The control of a problem without a scheme: one zero-power mode, no rule.

    Inputs: n_nodes (int). Outputs: CompiledControl.
    """
    return CompiledControl(
        mode_names=("",),
        mode_power_w=np.zeros((1, n_nodes)),
        default_sunlit=0,
        default_eclipse=0,
        rule_ids=(),
        rule_start=np.zeros(1, dtype=np.int64),
        sense_node=np.zeros(0, dtype=np.int64),
        trip_k=np.zeros(0),
        reset_k=np.zeros(0),
        rule_hot=np.zeros(0, dtype=np.bool_),
        rule_when=np.zeros(0, dtype=np.int64),
        rule_mode=np.zeros(0, dtype=np.int64),
    )


@accel.jit
def decide(
    temps: FloatArray,
    sunlit: bool,
    latched: BoolArray,
    rule_start: IntArray,
    sense_node: IntArray,
    trip_k: FloatArray,
    reset_k: FloatArray,
    rule_hot: BoolArray,
    rule_when: IntArray,
    rule_mode: IntArray,
    default_sunlit: int,
    default_eclipse: int,
) -> tuple[int, int]:
    """Update every latch and give the mode of the next step.

    Inputs:
        temps (FloatArray (N,)): temperatures at the start of the step, K.
        sunlit (bool): the sunlit flag of the step.
        latched (BoolArray (R,)): latch of every rule; updated in place.
        rule_start, sense_node, trip_k, reset_k, rule_hot, rule_when, rule_mode,
            default_sunlit, default_eclipse: the fields of ``CompiledControl``.
    Outputs: tuple (mode (int), rule (int)): the mode index and the index of the rule
        that commands it, ``NO_RULE`` (-1) for a default mode.
    Notes: see the module notes. Compiled with Numba when it is available; the same
        source runs as Python otherwise.
    """
    n_rules = rule_mode.shape[0]
    for r in range(n_rules):
        any_trip = False
        all_reset = True
        for k in range(rule_start[r], rule_start[r + 1]):
            t = temps[sense_node[k]]
            if rule_hot[r]:
                if t >= trip_k[k]:
                    any_trip = True
                if not t <= reset_k[k]:
                    all_reset = False
            else:
                if t <= trip_k[k]:
                    any_trip = True
                if not t >= reset_k[k]:
                    all_reset = False
        if latched[r]:
            if all_reset:
                latched[r] = False
        elif any_trip:
            latched[r] = True
    for r in range(n_rules):
        if latched[r]:
            when = rule_when[r]
            if when == 0 or (when == 1 and sunlit) or (when == 2 and not sunlit):
                return int(rule_mode[r]), r
    if sunlit:
        return default_sunlit, -1
    return default_eclipse, -1

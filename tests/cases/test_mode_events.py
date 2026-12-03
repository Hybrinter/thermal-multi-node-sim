"""Tests of tcs.cases.mode_events on hand-made arrays: the time, mode, rule, node and
temperature of every change, the first step against the step before it, the start of a
run, cold rules, and the sunlit share of a grid."""

import math

import numpy as np

from tcs.cases.mode_events import NO_NODE, ModeEvent, mode_events, sunlit_share
from tcs.control import NO_RULE, CompiledControl

# modes: 0 day (sunlit default), 1 night (eclipse default), 2 low (hot rule 0), 3 heat (cold
# rule 1). Rule 0 senses nodes 0 and 1 (trip 50 / 52, reset 45 / 47); rule 1 senses node 2
# (trip 10, reset 15).
CONTROL = CompiledControl(
    mode_names=("day", "night", "low", "heat"),
    mode_power_w=np.zeros((4, 3)),
    default_sunlit=0,
    default_eclipse=1,
    rule_ids=("hot", "cold"),
    rule_start=np.array([0, 2, 3], dtype=np.int64),
    sense_node=np.array([0, 1, 2], dtype=np.int64),
    trip_k=np.array([50.0, 52.0, 10.0]),
    reset_k=np.array([45.0, 47.0, 15.0]),
    rule_hot=np.array([True, False]),
    rule_when=np.zeros(2, dtype=np.int64),
    rule_mode=np.array([2, 3], dtype=np.int64),
)

T = np.arange(8, dtype=np.float64) * 10.0  # (8,): rows 0..7, steps 1..7
#            row:  0   1   2   3   4   5   6   7
MODE = np.array([0, 0, 2, 2, 0, 1, 3, 1], dtype=np.int64)
RULE = np.array([-1, -1, 0, 0, -1, -1, 1, -1], dtype=np.int64)
TEMPS = np.array([
    [40.0, 40.0, 20.0],  # 0
    [51.0, 53.5, 20.0],  # 1: start of step 2 -> rule 0 trips; node 1 is 1.5 past, node 0 1.0
    [49.0, 50.0, 20.0],  # 2
    [44.0, 46.5, 20.0],  # 3: start of step 4 -> released; node 1 is 0.5 below, node 0 1.0
    [44.0, 46.0, 20.0],  # 4: start of step 5 -> eclipse entry, no rule
    [44.0, 46.0, 9.0],   # 5: start of step 6 -> cold rule trips at node 2 (1 K past)
    [44.0, 46.0, 16.0],  # 6: start of step 7 -> cold rule released at node 2 (16 >= 15)
    [44.0, 46.0, 16.0],  # 7
])  # fmt: skip


def test_trip_release_and_default_changes() -> None:
    """Each change at the start of its first step, with the node of the rule furthest
    past its trip, or the node that came back to its reset last, or no node."""
    events = mode_events(T, TEMPS, MODE, RULE, CONTROL, None, 3, 100.0)
    assert math.isnan(events[2].temp_k)
    assert [e if e.node != NO_NODE else (e.orbit, e.t_s, e.mode, e.rule) for e in events] == [
        ModeEvent(3, 110.0, 2, 0, 1, 53.5),
        ModeEvent(3, 130.0, 0, NO_RULE, 1, 46.5),
        (3, 140.0, 1, NO_RULE),
        ModeEvent(3, 150.0, 3, 1, 2, 9.0),
        ModeEvent(3, 160.0, 1, NO_RULE, 2, 16.0),
    ]


def test_start_of_a_run_and_step_before() -> None:
    """Without ``before`` the first step is no change; with ``before`` (the last step of the
    segment before) the first step is compared with it."""
    mode = np.array([1, 1, 1, 0, 0], dtype=np.int64)
    rule = np.full(5, NO_RULE, dtype=np.int64)
    temps = np.full((5, 3), 30.0)
    t = np.arange(5, dtype=np.float64)
    assert [e.t_s for e in mode_events(t, temps, mode, rule, CONTROL, None, 1)] == [2.0]
    after_day = mode_events(t, temps, mode, rule, CONTROL, (0, NO_RULE), 1)
    assert [(e.t_s, e.mode) for e in after_day] == [(0.0, 1), (2.0, 0)]
    assert [e.t_s for e in mode_events(t, temps, mode, rule, CONTROL, (1, NO_RULE), 1)] == [2.0]
    # a release at the first step: the step before was commanded by the hot rule
    latched = np.array([0, 0, 0, 2, 2], dtype=np.int64)
    by_rule = np.array([-1, -1, -1, 0, 0], dtype=np.int64)
    temps[0, :2] = (44.0, 46.75)
    first = mode_events(t, temps, latched, by_rule, CONTROL, (2, 0), 4)[0]
    assert first == ModeEvent(4, 0.0, 0, NO_RULE, 1, 46.75)
    assert mode_events(t[:1], temps[:1], mode[:1], rule[:1], CONTROL, None, 1) == []


def test_sunlit_share() -> None:
    """The flag at the middle of every step, weighed by the step length."""
    t = np.array([0.0, 1.0, 3.0, 6.0])
    calls: list[np.ndarray] = []

    def flag(mid: np.ndarray) -> np.ndarray:
        """Sunlit before t = 2."""
        calls.append(mid)
        return mid < 2.0

    assert sunlit_share(flag, t) == 1.0 / 6.0
    assert np.array_equal(calls[0], [0.5, 2.0, 4.5])
    assert sunlit_share(flag, t[:1]) == 0.0

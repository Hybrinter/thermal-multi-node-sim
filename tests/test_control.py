"""Tests of the power-mode control: ``tcs.control.decide`` and the controlled solvers of
``tcs.solve`` on small bench networks.

The benches are one node with a heater thermostat (closed-form cycle), a radiating pair
for the comparison of the two kernel sets, and a fast node with a slow mass behind it for
the bracket of ``solve_cyclic_controlled``.
"""

import dataclasses
import math
from collections.abc import Callable, Sequence

import numpy as np
import pytest

from tcs import accel, solve
from tcs.control import (
    NO_RULE,
    WHEN_ALWAYS,
    WHEN_ECLIPSE,
    WHEN_SUNLIT,
    CompiledControl,
    Controller,
    decide,
    empty_control,
)
from tcs.network import CompiledNetwork
from tcs.settings import Configs, IntegratorConfig
from tcs.solve import (
    BRACKET_OFFSET_K,
    OrbitStepper,
    mode_shares,
    solve_cyclic_controlled,
    solve_transient,
)
from tcs.types import (
    BoolArray,
    Conductor,
    FloatArray,
    LoadSchedule,
    Network,
    Node,
    RadLink,
    TransientResult,
)

Sense = tuple[int, float, float]
"""(node index, trip temperature K, reset temperature K) of one sensed node."""
Rule = tuple[str, bool, Sequence[Sense], int, str]
"""(id, hot, sensed nodes, when, mode name) of one rule."""


def _control(
    powers: dict[str, list[float]], defaults: tuple[str, str], rules: Sequence[Rule]
) -> CompiledControl:
    """A control scheme from mode powers, the two default modes and the rules."""
    names = tuple(powers)
    senses = [s for rule in rules for s in rule[2]]
    starts = np.cumsum([0, *(len(rule[2]) for rule in rules)])
    return CompiledControl(
        mode_names=names,
        mode_power_w=np.array([powers[name] for name in names], dtype=np.float64),
        default_sunlit=names.index(defaults[0]),
        default_eclipse=names.index(defaults[1]),
        rule_ids=tuple(rule[0] for rule in rules),
        rule_start=np.asarray(starts, dtype=np.int64),
        sense_node=np.array([s[0] for s in senses], dtype=np.int64),
        trip_k=np.array([s[1] for s in senses], dtype=np.float64),
        reset_k=np.array([s[2] for s in senses], dtype=np.float64),
        rule_hot=np.array([rule[1] for rule in rules], dtype=np.bool_),
        rule_when=np.array([rule[3] for rule in rules], dtype=np.int64),
        rule_mode=np.array([names.index(rule[4]) for rule in rules], dtype=np.int64),
    )


def _always_sunlit(t_s: FloatArray) -> BoolArray:
    """Sunlit at every time."""
    return np.ones(np.shape(t_s), dtype=np.bool_)


def _decide(c: CompiledControl, temps: list[float], sunlit: bool, latched: BoolArray) -> str:
    """Mode name and rule id ``mode/rule`` of one decision; ``latched`` is updated."""
    mode, rule = decide(
        np.array(temps), sunlit, latched, c.rule_start, c.sense_node, c.trip_k, c.reset_k,
        c.rule_hot, c.rule_when, c.rule_mode, c.default_sunlit, c.default_eclipse,
    )  # fmt: skip
    return f"{c.mode_names[mode]}/{'-' if rule == NO_RULE else c.rule_ids[rule]}"


TWO_RULES = _control(
    {"imaging": [5.0, 0.0], "idle": [1.0, 0.0], "warm": [3.0, 0.0]},
    ("imaging", "idle"),
    [
        ("hot", True, [(0, 316.0, 313.0)], WHEN_ALWAYS, "idle"),
        ("cold", False, [(0, 255.0, 258.0), (1, 255.0, 258.0)], WHEN_ECLIPSE, "warm"),
    ],
)


def test_hot_rule_latches_with_hysteresis() -> None:
    """A hot rule trips at its trip temperature and holds until the reset temperature."""
    latched = np.zeros(2, dtype=np.bool_)
    assert _decide(TWO_RULES, [315.9, 300.0], True, latched) == "imaging/-"
    assert _decide(TWO_RULES, [316.0, 300.0], True, latched) == "idle/hot"
    assert _decide(TWO_RULES, [314.0, 300.0], True, latched) == "idle/hot"
    assert _decide(TWO_RULES, [313.1, 300.0], False, latched) == "idle/hot"
    assert _decide(TWO_RULES, [313.0, 300.0], True, latched) == "imaging/-"
    assert _decide(TWO_RULES, [315.0, 300.0], False, latched) == "idle/-"
    assert not latched.any()


def test_cold_rule_any_trips_all_reset_and_when_gates() -> None:
    """A cold rule trips on any sensed node, releases when all are back, and commands only
    when its ``when`` matches; its latch is updated in sunlight too."""
    latched = np.zeros(2, dtype=np.bool_)
    assert _decide(TWO_RULES, [270.0, 255.0], False, latched) == "warm/cold"
    assert _decide(TWO_RULES, [270.0, 257.9], False, latched) == "warm/cold"
    assert _decide(TWO_RULES, [270.0, 257.9], True, latched) == "imaging/-"
    assert latched.tolist() == [False, True]
    assert _decide(TWO_RULES, [257.0, 258.0], False, latched) == "warm/cold"
    assert _decide(TWO_RULES, [258.0, 258.0], True, latched) == "imaging/-"
    assert not latched.any()
    assert _decide(TWO_RULES, [258.0, 258.0], False, latched) == "idle/-"


def test_rules_are_in_priority_order_and_decide_is_idempotent() -> None:
    """With both rules latched the first one commands; a repeated call changes nothing."""
    latched = np.array([True, False])
    temps = [314.0, 250.0]
    first = _decide(TWO_RULES, temps, False, latched)
    state = latched.copy()
    assert first == "idle/hot" and state.tolist() == [True, True]
    assert _decide(TWO_RULES, temps, False, latched) == first
    assert np.array_equal(latched, state)
    latched[0] = False
    assert _decide(TWO_RULES, temps, False, latched) == "warm/cold"


def test_sunlit_rule_and_empty_control() -> None:
    """``WHEN_SUNLIT`` gates the other way; the empty control has one mode and no rule."""
    c = _control(
        {"a": [0.0], "b": [1.0]}, ("a", "a"), [("r", True, [(0, 300.0, 290.0)], WHEN_SUNLIT, "b")]
    )
    latched = np.zeros(1, dtype=np.bool_)
    assert _decide(c, [301.0], False, latched) == "a/-"
    assert _decide(c, [295.0], True, latched) == "b/r"
    empty = empty_control(3)
    empty.check(3)
    assert empty.n_modes == 1 and empty.n_rules == 0
    assert _decide(empty, [300.0, 300.0, 300.0], True, np.zeros(0, dtype=np.bool_)) == "/-"


def test_check_rejects_arrays_that_do_not_fit() -> None:
    """``check`` names a control that does not fit the network or itself."""
    TWO_RULES.check(2)
    with pytest.raises(ValueError, match="mode_power_w"):
        TWO_RULES.check(3)
    with pytest.raises(ValueError, match="sensed node index"):
        dataclasses.replace(TWO_RULES, sense_node=np.array([0, 0, 5])).check(2)
    with pytest.raises(ValueError, match="at least one node"):
        dataclasses.replace(TWO_RULES, rule_start=np.array([0, 0, 3])).check(2)
    with pytest.raises(ValueError, match="rule mode index"):
        dataclasses.replace(TWO_RULES, rule_mode=np.array([1, 7])).check(2)


C_J_PER_K = 200.0
G_W_PER_K = 0.2
T_SINK_K = 280.0
P_HEAT_W = 4.0
T_LOW_K, T_HIGH_K = 287.0, 291.0
TAU_S = C_J_PER_K / G_W_PER_K
T_ON_END_K = T_SINK_K + P_HEAT_W / G_W_PER_K


def _heater() -> tuple[Network, LoadSchedule, Controller]:
    """One node tied to a sink, with a heater that a cold rule turns on."""
    net = Network(
        (Node("cam", C_J_PER_K, False, 295.0), Node("sink", 0.0, True, T_SINK_K)),
        (Conductor("link", "cam", "sink", G_W_PER_K, None),),
        (),
    )
    control = _control(
        {"off": [0.0, 0.0], "heat": [P_HEAT_W, 0.0]},
        ("off", "off"),
        [("cold", False, [(0, T_LOW_K, T_HIGH_K)], WHEN_ALWAYS, "heat")],
    )
    schedule = LoadSchedule(np.array([0.0]), np.zeros((1, 2)), None)
    return net, schedule, Controller(control, _always_sunlit)


def _phases(res: TransientResult) -> list[tuple[int, float, float]]:
    """(mode, start time, end time) of every run of equal modes, first and last left out."""
    assert res.mode is not None
    modes = res.mode[1:]
    edges = np.flatnonzero(modes[1:] != modes[:-1]) + 1
    bounds = [0, *edges.tolist(), modes.size]
    runs = [(int(modes[a]), float(res.t_s[a]), float(res.t_s[b])) for a, b in
            zip(bounds[:-1], bounds[1:], strict=True)]  # fmt: skip
    return runs[1:-1]


def test_heater_thermostat_follows_the_closed_form_cycle(kernel: str, configs: Configs) -> None:
    """The on and off times and the turning temperatures of a one-node thermostat equal
    the closed form of an RC node to within one time step."""
    net, schedule, controller = _heater()
    dt = 1.0
    start = np.array([295.0, T_SINK_K])
    res = solve_transient(net, schedule, start, 6000.0, dt, configs.integrator, controller)
    t_on = TAU_S * math.log((T_ON_END_K - T_LOW_K) / (T_ON_END_K - T_HIGH_K))
    t_off = TAU_S * math.log((T_HIGH_K - T_SINK_K) / (T_LOW_K - T_SINK_K))
    phases = _phases(res)
    assert len(phases) >= 10
    for mode, t0, t1 in phases:
        expected = t_on if mode == 1 else t_off
        assert expected <= (t1 - t0) <= expected + 2.5 * dt, (mode, t0, t1)
    assert res.rule is not None and res.mode is not None
    assert np.array_equal(res.rule == 0, res.mode == 1)
    settled = res.temps_k[res.t_s > phases[0][1], 0]
    rise = (T_ON_END_K - T_HIGH_K) / TAU_S * dt
    fall = (T_LOW_K - T_SINK_K) / TAU_S * dt
    assert T_HIGH_K <= settled.max() <= T_HIGH_K + 1.05 * rise
    assert T_LOW_K - 1.05 * fall <= settled.min() <= T_LOW_K


@pytest.mark.parametrize("split", [False, True])
def test_no_rule_scheme_equals_the_constant_load(
    kernel: str, split: bool, configs: Configs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scheme without rules whose two defaults are one mode gives the temperatures of
    that mode's power written into the schedule, to round-off. With ``split`` the steps
    are long and Newton gets one iteration, so steps are cut in half: the plain run then
    takes the power of a half step from the schedule and the ruled run from the mode, and
    a half step without the mode power would show."""
    net = Network(
        (Node("a", 300.0, False, 290.0), Node("b", 900.0, False, 290.0),
         Node("sink", 0.0, True, 250.0)),
        (Conductor("ab", "a", "b", 0.4, None),),
        (RadLink("b_sink", "b", "sink", 0.02), RadLink("a_sink", "a", "sink", 0.004)),
    )  # fmt: skip
    ts = np.arange(0.0, 5400.0, 60.0)
    q = np.zeros((ts.size, 3))
    q[:, 1] = 4.0 * (1.0 + np.sin(2.0 * math.pi * ts / 5400.0))
    power = np.array([6.0, 1.5, 0.0])
    control = _control({"x": power.tolist(), "y": [0.0, 0.0, 0.0]}, ("x", "x"), [])
    start = np.array([290.0, 290.0, 250.0])
    cfg = configs.integrator
    dt = 15.0
    if split:
        cfg = dataclasses.replace(cfg, max_iterations_per_step=1)
        dt = 60.0
    halves: list[float] = []
    real = solve._advance

    def counted(
        cn: CompiledNetwork, schedule: LoadSchedule, temps_n: FloatArray, hist: solve._History,
        t0: float, t1: float, loads_new: FloatArray, depth: int, cfg: IntegratorConfig,
    ) -> FloatArray:  # fmt: skip
        """Record a half step and run the real _advance."""
        if depth > 0:
            halves.append(t1)
        return real(cn, schedule, temps_n, hist, t0, t1, loads_new, depth, cfg)

    monkeypatch.setattr(solve, "_advance", counted)
    plain = solve_transient(net, LoadSchedule(ts, q + power, 5400.0), start, 10800.0, dt, cfg)
    n_plain = len(halves)
    ruled = solve_transient(
        net, LoadSchedule(ts, q, 5400.0), start, 10800.0, dt, cfg,
        Controller(control, _always_sunlit),
    )  # fmt: skip
    assert plain.mode is None and ruled.mode is not None
    assert not ruled.mode.any()
    assert np.max(np.abs(plain.temps_k - ruled.temps_k)) <= 1.0e-11
    assert (n_plain > 20) == split and len(halves) == 2 * n_plain


def _radiating_pair() -> tuple[Network, LoadSchedule, Controller, FloatArray]:
    """A camera with a hot rule and a plate that radiates to space, on a periodic load."""
    net = Network(
        (Node("cam", 60.0, False, 290.0), Node("plate", 900.0, False, 290.0),
         Node("space", 0.0, True, 3.0)),
        (Conductor("mount", "cam", "plate", 0.15, None),),
        (RadLink("plate_space", "plate", "space", 0.03),
         RadLink("cam_space", "cam", "space", 0.002)),
    )  # fmt: skip
    ts = np.arange(0.0, 5400.0, 60.0)
    q = np.zeros((ts.size, 3))
    q[:, 1] = 6.0 * (1.0 + np.sin(2.0 * math.pi * ts / 5400.0))
    control = _control(
        {"imaging": [5.0, 3.0, 0.0], "idle": [0.0, 1.0, 0.0]},
        ("imaging", "idle"),
        [("hot", True, [(0, 318.0, 315.0)], WHEN_ALWAYS, "idle")],
    )

    def sunlit(t_s: FloatArray) -> BoolArray:
        """Sunlit except for the last third of the period."""
        out: BoolArray = np.mod(t_s, 5400.0) < 3600.0
        return out

    return (
        net,
        LoadSchedule(ts, q, 5400.0),
        Controller(control, sunlit),
        np.array([290.0, 290.0, 3.0]),
    )


def _run_both(
    run: Callable[[], TransientResult], monkeypatch: pytest.MonkeyPatch
) -> tuple[TransientResult, TransientResult, list[float]]:
    """Run on the Python steps, then on the kernel; also the end times of the steps the
    kernel handed back."""
    if not accel.numba_available():
        pytest.skip(f"Numba is not available: {accel.fallback_reason()}")
    accel.set_disabled(True)
    try:
        ref = run()
    finally:
        accel.set_disabled(False)
    backs: list[float] = []
    real = solve._advance

    def wrapped(
        cn: CompiledNetwork, schedule: LoadSchedule, temps_n: FloatArray, hist: solve._History,
        t0: float, t1: float, loads_new: FloatArray, depth: int, cfg: IntegratorConfig,
    ) -> FloatArray:  # fmt: skip
        """Record a hand-back and run the real _advance."""
        if depth == 0:
            backs.append(t1)
        return real(cn, schedule, temps_n, hist, t0, t1, loads_new, depth, cfg)

    monkeypatch.setattr(solve, "_advance", wrapped)
    return ref, run(), backs


def test_kernel_and_python_steps_choose_the_same_modes(
    configs: Configs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three orbits of a thermostat with eclipse: the same mode at every step and
    temperatures to round-off, without a hand-back."""
    net, schedule, controller, start = _radiating_pair()

    def run() -> TransientResult:
        """Three periods of controlled transient."""
        return solve_transient(net, schedule, start, 16200.0, 10.0, configs.integrator, controller)

    ref, new, backs = _run_both(run, monkeypatch)
    assert backs == []
    assert ref.mode is not None and new.mode is not None
    assert np.array_equal(ref.mode, new.mode) and np.array_equal(ref.rule, new.rule)
    assert np.max(np.abs(ref.temps_k - new.temps_k)) <= 1.0e-10
    switches = int(np.count_nonzero(ref.mode[1:] != ref.mode[:-1]))
    assert switches >= 8 and set(ref.mode.tolist()) == {0, 1}


def test_handed_back_step_keeps_the_mode_the_kernel_chose(
    configs: Configs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With one Newton iteration a step the kernel cannot finish goes to Python: its mode
    is decided once, the half steps use that mode's power, and both paths still agree."""
    net, schedule, controller, start = _radiating_pair()
    tight = dataclasses.replace(configs.integrator, max_iterations_per_step=1)

    def run() -> TransientResult:
        """Two periods of controlled transient with long steps."""
        return solve_transient(net, schedule, start, 10800.0, 60.0, tight, controller)

    ref, new, backs = _run_both(run, monkeypatch)
    assert backs
    assert ref.mode is not None and new.mode is not None
    assert np.array_equal(ref.mode, new.mode)
    assert np.max(np.abs(ref.temps_k - new.temps_k)) <= 1.0e-10
    changed = np.flatnonzero(new.mode[2:] != new.mode[1:-1]) + 2
    assert set(new.t_s[changed].tolist()) & set(backs)


def test_mode_change_restarts_with_backward_euler(
    configs: Configs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The step that starts a new mode has no BDF2 history; every other step has one."""
    net, schedule, controller = _heater()
    no_history: list[bool] = []
    real = solve._try_step

    def recorded(
        cn: CompiledNetwork, temps_n: FloatArray, hist: solve._History, h: float,
        loads_new: FloatArray, allow_bdf2: bool, cfg: IntegratorConfig,
    ) -> FloatArray | None:  # fmt: skip
        """Record whether the step has a history and run the real step."""
        no_history.append(hist.temps_prev is None)
        return real(cn, temps_n, hist, h, loads_new, allow_bdf2, cfg)

    monkeypatch.setattr(solve, "_try_step", recorded)
    accel.set_disabled(True)
    try:
        res = solve_transient(
            net, schedule, np.array([295.0, T_SINK_K]), 3000.0, 5.0, configs.integrator,
            controller,
        )  # fmt: skip
    finally:
        accel.set_disabled(False)
    assert res.mode is not None
    modes = res.mode[1:]
    expected = np.append(True, modes[1:] != modes[:-1])
    assert len(no_history) == modes.size
    assert np.array_equal(np.array(no_history), expected)
    assert int(expected.sum()) >= 4


PERIOD_S = 5400.0


def _slow_bench(c_cam: float = 150.0) -> tuple[Network, LoadSchedule, Controller]:
    """A camera of capacitance ``c_cam`` with a hot rule and a heavy mass behind it whose
    time constant is about eight periods. The sinusoidal load ties the latch cycle to the
    period: every settled orbit is the same."""
    net = Network(
        (Node("cam", c_cam, False, 290.0), Node("mass", 6000.0, False, 290.0),
         Node("sink", 0.0, True, 270.0)),
        (Conductor("cam_sink", "cam", "sink", 0.25, None),
         Conductor("cam_mass", "cam", "mass", 0.05, None),
         Conductor("mass_sink", "mass", "sink", 0.09, None)),
        (),
    )  # fmt: skip
    ts = np.arange(0.0, PERIOD_S, 60.0)
    q = np.zeros((ts.size, 3))
    q[:, 0] = 3.0 * (1.0 + np.sin(2.0 * math.pi * ts / PERIOD_S))
    control = _control(
        {"on": [6.0, 0.0, 0.0], "idle": [0.5, 0.0, 0.0]},
        ("on", "on"),
        [("hot", True, [(0, 300.0, 297.0)], WHEN_ALWAYS, "idle")],
    )
    return net, LoadSchedule(ts, q, PERIOD_S), Controller(control, _always_sunlit)


def test_bracket_finds_the_orbit_that_a_repeat_test_would_miss(configs: Configs) -> None:
    """``solve_cyclic_controlled`` on the slow bench: it settles, a long run from a third
    start ends in the same peaks and mode shares, and on that run a plain "the peaks of
    the slow node repeat" test would have stopped several tolerances from them."""
    net, schedule, controller = _slow_bench()
    k, tol_k, tol_share, dt = 3, 0.05, 0.01, 5.0
    out = solve_cyclic_controlled(
        net, schedule, controller, dt, k, tol_k, tol_share, 300, configs.steady,
        configs.integrator,
    )  # fmt: skip
    assert out.settled and out.result.converged
    assert float(np.max(out.gap_k)) <= tol_k and out.gap_share <= tol_share
    assert out.result.orbits_run >= 2 * k
    assert out.orbit_share.shape == (out.result.orbits_run, 2)
    assert np.allclose(out.orbit_share.sum(axis=1), 1.0)
    assert np.all(out.share_min <= out.share) and np.all(out.share <= out.share_max)
    assert 0.05 < out.share[1] < 0.95 and out.switches_per_orbit > 10.0
    assert out.result.mode is not None
    assert mode_shares(
        solve.OrbitSegment(out.result.t_s, out.result.temps_k, out.result.switch_on,
                           out.result.mode, out.result.rule), 2,
    ) == pytest.approx(out.orbit_share[-1])  # fmt: skip

    stepper = OrbitStepper(
        net, schedule, np.array([280.0, 280.0, 270.0]), dt, configs.integrator, controller
    )
    maxs, mins, shares = [], [], []
    for _ in range(150):
        seg = stepper.step()
        maxs.append(seg.temps_k.max(axis=0))
        mins.append(seg.temps_k.min(axis=0))
        shares.append(mode_shares(seg, 2))
    long_max = np.max(np.array(maxs[-k:]), axis=0)
    long_min = np.min(np.array(mins[-k:]), axis=0)
    assert np.max(np.abs(long_max - out.t_max_k)) <= 2.0 * tol_k
    assert np.max(np.abs(long_min - out.t_min_k)) <= 2.0 * tol_k
    assert np.max(np.abs(np.mean(shares[-30:], axis=0) - out.share)) <= tol_share

    mass = np.array(maxs)[:, 1]
    steps = np.abs(np.diff(mass))
    naive = next(n for n in range(k, steps.size) if np.all(steps[n - k : n] < tol_k))
    assert naive < 100
    assert abs(mass[naive] - long_max[1]) > 3.0 * tol_k


def test_free_running_latch_cycle_is_averaged_over_more_orbits(configs: Configs) -> None:
    """With flat loads the latch cycle (here about half a period) is not tied to the
    period: the mode share of one orbit keeps changing by several times the tolerance,
    and three orbits in a row can have the same share that is far from the long-run
    mean. The stop test takes a longer window, and the result is the long-run mean."""
    net, schedule, controller = _slow_bench(730.0)
    flat = LoadSchedule(schedule.t_s, np.zeros_like(schedule.q_w) + [3.0, 0.0, 0.0], PERIOD_S)
    k, tol_share = 3, 0.005
    out = solve_cyclic_controlled(
        net, flat, controller, 5.0, k, 0.05, tol_share, 300, configs.steady, configs.integrator
    )
    assert out.settled and out.gap_share <= tol_share
    assert out.window_orbits > k and out.window_orbits % k == 0
    assert out.result.orbits_run >= 2 * out.window_orbits
    assert out.result.orbits_run < 150
    stepper = OrbitStepper(
        net, flat, np.array([280.0, 280.0, 270.0]), 5.0, configs.integrator, controller
    )
    segments = [stepper.step() for _ in range(300)][-150:]
    shares = np.array([mode_shares(seg, 2) for seg in segments])
    idle = shares[:, 1]
    assert np.ptp(idle) > 10.0 * tol_share
    same = [i for i in range(idle.size - k + 1) if np.ptp(idle[i : i + k]) < 1.0e-12]
    assert same and abs(idle[same[0]] - idle.mean()) > 2.0 * tol_share
    assert np.max(np.abs(shares.mean(axis=0) - out.share)) <= tol_share
    long_max = np.max([seg.temps_k.max(axis=0) for seg in segments], axis=0)
    assert np.max(np.abs(long_max - out.t_max_k)) <= 0.05


def test_mode_bins_divide_a_step_by_time(kernel: str, configs: Configs) -> None:
    """The parts of ``mode_bins`` add up to ``mode_shares``, and a step that crosses the
    edge of a part is divided between the two parts."""
    net, schedule, controller, start = _radiating_pair()
    seg = OrbitStepper(net, schedule, start, 10.0, configs.integrator, controller).step()
    bins = solve.mode_bins(seg, 2, 7)
    assert bins.shape == (7, 2)
    assert np.allclose(bins.sum(axis=0), mode_shares(seg, 2), atol=1.0e-12)
    assert np.allclose(bins.sum(axis=1), 1.0 / 7.0, atol=1.0e-12)
    hand = solve.OrbitSegment(
        np.array([0.0, 4.0, 10.0]), np.zeros((3, 1)), np.zeros((3, 0), dtype=np.bool_),
        np.array([1, 1, 0]), np.array([0, 0, -1]),
    )  # fmt: skip
    assert np.allclose(solve.mode_bins(hand, 2, 2), [[0.1, 0.4], [0.5, 0.0]])
    assert solve.mode_changes(hand, None) == 1 and solve.mode_changes(hand, 0) == 2


def test_pattern_tied_to_the_orbit_needs_no_averaging(configs: Configs) -> None:
    """A slow latch cycle that the periodic load ties to the orbit repeats every orbit, so
    the window stays at the settle window."""
    net, schedule, controller = _slow_bench(1100.0)
    out = solve_cyclic_controlled(
        net, schedule, controller, 5.0, 3, 0.05, 0.005, 300, configs.steady, configs.integrator
    )
    assert out.settled and out.window_orbits == 3
    assert out.switches_per_orbit == 2.0
    assert float(np.max(out.share_max - out.share_min)) <= 0.005


def test_bracket_starts_differ_on_every_free_node(configs: Configs) -> None:
    """The two starts are 2 x BRACKET_OFFSET_K apart also on a node that no mode powers,
    and a run that cannot settle in the orbits allowed says so with its gaps."""
    net, schedule, controller = _slow_bench()
    out = solve_cyclic_controlled(
        net, schedule, controller, 5.0, 1, 1.0e-6, 1.0e-9, 2, configs.steady, configs.integrator
    )
    assert not out.settled and out.result.orbits_run == 2 and out.window_orbits == 1
    assert out.gap_k[1] > BRACKET_OFFSET_K and out.gap_k[2] == 0.0
    assert math.isfinite(out.gap_share)
    assert np.all(out.t_max_k >= out.t_min_k)
    short = solve_cyclic_controlled(
        net, schedule, controller, 5.0, 3, 0.05, 0.01, 2, configs.steady, configs.integrator
    )
    assert not short.settled and short.window_orbits == 2
    assert math.isinf(short.gap_share) and bool(np.all(np.isinf(short.gap_k)))
    assert short.orbit_share.shape == (2, 2)
    with pytest.raises(ValueError, match="at least 1"):
        solve_cyclic_controlled(
            net, schedule, controller, 5.0, 0, 0.05, 0.01, 5, configs.steady, configs.integrator
        )
    flat = LoadSchedule(np.array([0.0]), np.zeros((1, 3)), None)
    with pytest.raises(ValueError, match="periodic"):
        solve_cyclic_controlled(
            net, flat, controller, 5.0, 3, 0.05, 0.01, 50, configs.steady, configs.integrator
        )


def test_orbit_stepper_carries_latches_across_orbits(kernel: str, configs: Configs) -> None:
    """Two orbits by ``OrbitStepper`` equal one transient of two periods: the latches,
    the last mode and the BDF2 history cross the orbit boundary."""
    net, schedule, controller, start = _radiating_pair()
    cfg = configs.integrator
    whole = solve_transient(net, schedule, start, 2.0 * PERIOD_S, 10.0, cfg, controller)
    stepper = OrbitStepper(net, schedule, start, 10.0, cfg, controller)
    first, second = stepper.step(), stepper.step()
    assert first.mode is not None and second.mode is not None and whole.mode is not None
    n = first.t_s.size
    assert np.array_equal(whole.mode[1:n], first.mode[1:])
    assert np.array_equal(whole.mode[n:], second.mode[1:])
    assert np.max(np.abs(whole.temps_k[n - 1 :] - second.temps_k)) <= 1.0e-10
    assert stepper.orbits_done == 2

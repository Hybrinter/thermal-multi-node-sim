"""Tests of the control rules of tcs.cases.checks (E9 to E12, B1 with a control scheme) and
of ``settle.switch_on_min_k``, on real controlled solves of the chain bench.

Benches: the chain of ``conftest`` with more power modes on node a (``on`` 10 W, ``idle``
7.8 W, ``boost`` 15 W, ``half`` 12 W; a sits 6 K per W above the sink) and seven control
schemes, each with one rule sensing a:
    - ``duty``: boost, a hot rule (trip 68 C, reset 65 C) commands off; it cycles.
    - ``stuck``: boost, a hot rule (trip 50 C, reset 45 C) commands idle (46.8 C): latched
      for good.
    - ``weak``: boost, a hot rule (trip 68 C, reset 65 C) commands half (72 C, above the
      70 C hot operating limit).
    - ``warmup``: off, a cold rule (trip -5 C, reset 5 C) commands on.
    - ``gentle``: off, a cold rule (trip 2 C, reset 8 C) commands on.
    - ``spike``: on, a hot rule (trip 68 C, reset 65 C) commands boost; it never trips.
    - ``calm``: on, a hot rule (trip 68 C, reset 65 C) commands idle; it never trips.
The warm bench has the chain environment (sink 0 C for ``bench_low``); the cold bench has
the sink at -30 C, so a cools below its 0 C cold operating limit when off.
"""

import copy
import json
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import pytest

from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.checks import case_findings, rule_b1
from tcs.cases.envload import ViewStore
from tcs.cases.settle import switch_on_min_k
from tcs.cases.solve_case import (
    BoundSolution,
    CaseSolution,
    OrbitSolution,
    TransientSolution,
    solve_case,
)
from tcs.inputs.case_schema import CaseDef, resolve_cases
from tcs.inputs.load import cases_from_text
from tcs.settings import Configs
from tcs.types import Finding, Severity, k_to_c
from tests.cases.conftest import CHAIN_ENV, CHAIN_GRAPH, T, setup_of, study_dict, write_bench

SRC = "t.json"
PLACE: dict[str, Any] = {"environment": "bench", "pose": "p", "attitude": "XVV_POS"}
ORBIT: dict[str, Any] = {"kind": "orbit", "beta_deg": 0.0, "flux": "bench_low", "life": "bol"}


def _rule(rid: str, limit: str, trip: float, reset: float, mode: str) -> dict[str, Any]:
    """A rule sensing node a."""
    return {"id": rid, "sense": ["a"], "limit": limit, "trip_offset_k": trip,
            "reset_offset_k": reset, "mode": mode}  # fmt: skip


def _scheme(default: str, rule: dict[str, Any]) -> dict[str, Any]:
    """A control scheme with one default mode in sunlight and eclipse and one rule."""
    return {"default": {"sunlit": default, "eclipse": default}, "tag": T, "rules": [rule]}


def _graph() -> dict[str, Any]:
    """The chain graph with the bench modes and control schemes (module notes)."""
    graph = copy.deepcopy(CHAIN_GRAPH)
    graph["power"] = [
        {"node": "a", "w": {"on": 10.0, "idle": 7.8, "boost": 15.0, "half": 12.0}, "tag": T}
    ]
    hot, cold = "hot_operating_c", "cold_operating_c"
    graph["controls"] = {
        "duty": _scheme("boost", _rule("a_hot", hot, -2.0, -5.0, "off")),
        "stuck": _scheme("boost", _rule("a_hot", hot, -20.0, -25.0, "idle")),
        "weak": _scheme("boost", _rule("a_hot", hot, -2.0, -5.0, "half")),
        "warmup": _scheme("off", _rule("a_cold", cold, -5.0, 5.0, "on")),
        "gentle": _scheme("off", _rule("a_cold", cold, 2.0, 8.0, "on")),
        "spike": _scheme("on", _rule("a_hot", hot, -2.0, -5.0, "boost")),
        "calm": _scheme("on", _rule("a_hot", hot, -2.0, -5.0, "idle")),
    }
    return graph


def _env(sink_c: float | None) -> dict[str, Any]:
    """The chain environment, with the sink at ``sink_c`` on both sides when given."""
    env = copy.deepcopy(CHAIN_ENV)
    if sink_c is not None:
        env["nodes"][0]["temp_c"] = {"high": sink_c, "low": sink_c, "tag": T}
    return env


class Benches(NamedTuple):
    """The warm and the cold bench."""

    warm: EnvSetup
    cold: EnvSetup


@pytest.fixture(scope="module")
def benches(tmp_path_factory: pytest.TempPathFactory, configs: Configs) -> Benches:
    """Both benches, written and traced once per module."""
    root = tmp_path_factory.mktemp("control")
    warm = write_bench(root / "warm", _graph(), _env(None), study_dict())
    cold = write_bench(root / "cold", _graph(), _env(-30.0), study_dict())
    return Benches(setup_of(warm, configs), setup_of(cold, configs))


def _cases(*cases: dict[str, Any]) -> dict[str, CaseDef]:
    """Resolved cases by id of a case file made of the given entries."""
    entries = [{"title": "t", **c} for c in cases]
    text = json.dumps({"schema": "tcs-cases/1", "name": "t", "cases": entries})
    loaded = cases_from_text(text, SRC)
    assert loaded.value is not None, loaded.findings
    return {c.id: c for c in resolve_cases(loaded.value)}


def _solve(setup: EnvSetup, configs: Configs, *cases: dict[str, Any]) -> dict[str, CaseSolution]:
    """Solve the given case entries in file order."""
    asm = Assembler(setup, ViewStore())
    out: dict[str, CaseSolution] = {}
    for cid, case in _cases(*cases).items():
        out[cid] = solve_case(asm, case, configs, out, None)
    return out


def _orbit_case(control: str, cid: str = "o") -> dict[str, Any]:
    """An orbit case of the bench with a control scheme."""
    return {**PLACE, **ORBIT, "id": cid, "control": control}


def _check(setup: EnvSetup, sols: dict[str, CaseSolution], configs: Configs) -> list[Finding]:
    """case_findings of a bench."""
    return case_findings(sols, setup.graph, {setup.env.name: setup.env}, setup.study, configs, SRC)


def _of(found: list[Finding], rule: str) -> list[Finding]:
    """The findings of one rule."""
    return [f for f in found if f.rule == rule]


def _orbit(sol: CaseSolution) -> OrbitSolution:
    """Narrow to an orbit solution."""
    assert isinstance(sol, OrbitSolution)
    return sol


def _transient(sol: CaseSolution) -> TransientSolution:
    """Narrow to a transient solution."""
    assert isinstance(sol, TransientSolution)
    return sol


def _bound(sol: CaseSolution) -> BoundSolution:
    """Narrow to a bound solution."""
    assert isinstance(sol, BoundSolution)
    return sol


# --- switch_on_min_k -------------------------------------------------------------------

# modes: 0 off, 1 a and c on, 2 a, b and c on (c at more power); node d never powered
POWER = np.array([[0.0, 0.0, 0.0, 0.0], [5.0, 0.0, 1.0, 0.0], [5.0, 2.0, 3.0, 0.0]])
TEMPS = np.array([[10.0, 20.0, 30.0, 40.0], [11.0, 21.0, 31.0, 41.0], [12.0, 22.0, 32.0, 42.0],
                  [13.0, 23.0, 33.0, 43.0], [14.0, 24.0, 34.0, 44.0]])  # fmt: skip
MODES = np.array([1, 1, 0, 2, 1], dtype=np.int64)  # steps: 1, 0, 2, 1 (row 0 repeats row 1)


def test_switch_on_min_k_from_an_unpowered_start() -> None:
    """The first step switches on every node it powers; d is never on; c from 1 W to 3 W is
    not a switch-on, but from 0 W it is."""
    got = switch_on_min_k(TEMPS, MODES, POWER, None)
    # a: step 1 (row 0, 10) and step 3 (row 2, 12); b: step 3 (row 2, 22); c: steps 1 and 3
    np.testing.assert_array_equal(got, [10.0, 22.0, 30.0, np.inf])


def test_switch_on_min_k_with_the_mode_before() -> None:
    """A powered mode before the first step: step 1 is no switch-on for what it powered."""
    np.testing.assert_array_equal(
        switch_on_min_k(TEMPS, MODES, POWER, 1), [12.0, 22.0, 32.0, np.inf]
    )
    np.testing.assert_array_equal(
        switch_on_min_k(TEMPS, MODES, POWER, 2), [12.0, 22.0, 32.0, np.inf]
    )
    np.testing.assert_array_equal(
        switch_on_min_k(TEMPS, MODES, POWER, 0), [10.0, 22.0, 30.0, np.inf]
    )


def test_switch_on_min_k_more_power_is_no_switch_on() -> None:
    """From mode 1 to mode 2 only b goes from 0 W; a stays at 5 W and c goes 1 W to 3 W."""
    modes = np.array([1, 1, 2], dtype=np.int64)
    got = switch_on_min_k(TEMPS[:3], modes, POWER, 1)
    np.testing.assert_array_equal(got, [np.inf, 21.0, np.inf, np.inf])


def test_switch_on_min_k_without_a_step() -> None:
    """One row has no step: every node is inf."""
    got = switch_on_min_k(TEMPS[:1], MODES[:1], POWER, None)
    assert got.shape == (4,) and bool(np.all(np.isinf(got)))


def test_switch_on_min_k_split_equals_whole() -> None:
    """Two parts with the mode carried over give the whole; cuts on a switch-on included."""
    rng = np.random.default_rng(3)
    temps = rng.normal(0.0, 10.0, (60, 4))
    modes = rng.integers(0, 3, 60).astype(np.int64)
    modes[0] = modes[1]
    whole = switch_on_min_k(temps, modes, POWER, None)
    for cut in range(1, 59):
        first = switch_on_min_k(temps[: cut + 1], modes[: cut + 1], POWER, None)
        second = switch_on_min_k(temps[cut:], modes[cut:], POWER, int(modes[cut]))
        np.testing.assert_array_equal(np.minimum(first, second), whole)


# --- E9 ----------------------------------------------------------------------------------


def test_e9_silent_when_settled(benches: Benches, configs: Configs) -> None:
    """A controlled orbit that settles gives no E9 and no E2."""
    sols = _solve(benches.warm, configs, _orbit_case("duty"))
    assert _orbit(sols["o"]).result.controlled is not None
    found = _check(benches.warm, sols, configs)
    assert _of(found, "E9") == [] and _of(found, "E2") == []


def test_e9_run_too_short_to_test(benches: Benches, configs: Configs) -> None:
    """max_orbits below twice settle_orbits: the message says too short, no inf."""
    short = replace(configs, orbit=replace(configs.orbit, max_orbits=1))
    sols = _solve(benches.warm, short, _orbit_case("duty"))
    found = _check(benches.warm, sols, short)
    e9 = _of(found, "E9")
    assert [(f.severity, f.obj) for f in e9] == [(Severity.WARN, f"{SRC}:cases[o]")]
    msg = e9[0].message
    assert "too short" in msg and "inf" not in msg
    assert "after 1 orbits" in msg and "orbit.max_orbits 1" in msg
    assert f"({2 * configs.orbit.settle_orbits} orbits)" in msg
    assert _of(found, "E2") == []


def test_e9_lists_the_gaps(benches: Benches, configs: Configs) -> None:
    """A tolerance that cannot be met: the window, the duty gap and node a with its gap;
    the boundary nodes are not listed."""
    orbit = replace(configs.orbit, max_orbits=6, settle_tol_k=1e-9)
    tight = replace(configs, orbit=orbit)
    sols = _solve(benches.warm, tight, _orbit_case("duty"))
    controlled = _orbit(sols["o"]).result.controlled
    assert controlled is not None and not controlled.settled
    assert bool(np.all(np.isfinite(controlled.gap_k)))
    e9 = _of(_check(benches.warm, sols, tight), "E9")
    assert len(e9) == 1
    msg = e9[0].message
    assert f"window {controlled.window_orbits} orbits" in msg
    assert f"duty gap {controlled.gap_share:.3g}" in msg
    assert f"orbit.settle_duty_tol {orbit.settle_duty_tol:g}" in msg
    assert f"a {float(controlled.gap_k[0]):.3g} K" in msg
    assert "sink" not in msg and "space" not in msg and "inf" not in msg


def test_e9_infinite_gaps_by_replace(benches: Benches, configs: Configs) -> None:
    """An unsettled record with infinite gaps (edited) gives the too-short message."""
    sols = _solve(benches.warm, configs, _orbit_case("duty"))
    o = _orbit(sols["o"])
    controlled = o.result.controlled
    assert controlled is not None
    bad = replace(controlled, settled=False, gap_k=np.full_like(controlled.gap_k, np.inf),
                  gap_share=float("inf"))  # fmt: skip
    sols["o"] = replace(o, result=replace(o.result, controlled=bad, converged=False))
    e9 = _of(_check(benches.warm, sols, configs), "E9")
    assert len(e9) == 1 and "too short" in e9[0].message and "inf" not in e9[0].message


# --- E10 ---------------------------------------------------------------------------------


def test_e10_hot_rule_cannot_hold(benches: Benches, configs: Configs) -> None:
    """The half mode holds a at 72 C, above its 70 C limit: E10 on the orbit and on a
    transient from its end; the cycling scheme stays below and is silent."""
    tr = {"id": "t", "kind": "transient", "like": "w", "start": {"end_of": "w"},
          "duration_orbits": 1}  # fmt: skip
    sols = _solve(benches.warm, configs, _orbit_case("weak", "w"), tr, _orbit_case("duty"))
    e10 = _of(_check(benches.warm, sols, configs), "E10")
    assert [(f.severity, f.obj) for f in e10] == [(Severity.WARN, f"{SRC}:cases[w]"),
                                                 (Severity.WARN, f"{SRC}:cases[t]")]  # fmt: skip
    msg = e10[0].message
    assert "node 'a'" in msg and "largest temperature 72.0" in msg and "above" in msg
    assert "hot_operating_c 70.00 C" in msg and "rule 'a_hot'" in msg
    assert "could not hold it" in msg


def test_e10_cold_rule_cannot_hold(benches: Benches, configs: Configs) -> None:
    """A cold rule that trips below its limit lets a fall below it; one that trips above
    holds it."""
    sols = _solve(benches.cold, configs, _orbit_case("warmup"), _orbit_case("gentle", "g"))
    e10 = _of(_check(benches.cold, sols, configs), "E10")
    assert [f.obj for f in e10] == [f"{SRC}:cases[o]"]
    msg = e10[0].message
    assert "smallest temperature -5.0" in msg and "below cold_operating_c 0.00 C" in msg
    assert "rule 'a_cold'" in msg


# --- E11 ---------------------------------------------------------------------------------


def test_e11_orbit(benches: Benches, configs: Configs) -> None:
    """The cold rule switches a on at about -5 C (E11, the lowest temperature named); the
    gentle rule at about 2 C (silent). The switch-on named is one inside the last orbit,
    not at its first step."""
    sols = _solve(benches.cold, configs, _orbit_case("warmup"), _orbit_case("gentle", "g"))
    e11 = _of(_check(benches.cold, sols, configs), "E11")
    assert [(f.severity, f.obj) for f in e11] == [(Severity.INFO, f"{SRC}:cases[o]")]
    msg = e11[0].message
    assert "node 'a'" in msg and "switched on at -5.0" in msg and "in the last orbit" in msg
    assert "cold_operating_c 0.00 C" in msg
    o = _orbit(sols["o"])
    series, control = o.result.series, o.problem.control
    assert series.mode is not None and control is not None
    inside = switch_on_min_k(series.temps_k[1:], series.mode[1:], control.mode_power_w,
                             int(series.mode[1]))  # fmt: skip
    assert k_to_c(float(inside[0])) == pytest.approx(-5.0, abs=0.1)


def test_e11_transient_start_is_a_switch_on(benches: Benches, configs: Configs) -> None:
    """A run that starts at -20 C in a powered default switches a on at -20 C; from 20 C
    it does not fire."""
    cold = {"id": "t", "kind": "transient", "like": "o", "start": {"uniform_c": -20.0},
            "duration_orbits": 1}  # fmt: skip
    warm = {**cold, "id": "u", "start": {"uniform_c": 20.0}}
    sols = _solve(benches.warm, configs, _orbit_case("duty"), cold, warm)
    e11 = _of(_check(benches.warm, sols, configs), "E11")
    assert [(f.severity, f.obj) for f in e11] == [(Severity.INFO, f"{SRC}:cases[t]")]
    assert "switched on at -20.00 C in the run" in e11[0].message
    on_min = _transient(sols["t"]).run.on_min_k
    assert on_min is not None and on_min[0] == pytest.approx(253.15)
    assert bool(np.all(np.isinf(on_min[1:])))


def test_e11_transient_accumulates_over_segments(benches: Benches, configs: Configs) -> None:
    """The running minimum over whole and part orbits equals the helper on the history."""
    period = _orbit(_solve(benches.cold, configs, _orbit_case("warmup"))["o"]).problem.period_s
    tr = {"id": "t", "kind": "transient", "like": "o", "start": {"uniform_c": 10.0},
          "duration_h": 2.5 * period / 3600.0, "history": True}  # fmt: skip
    sols = _solve(benches.cold, configs, _orbit_case("warmup"), tr)
    t = _transient(sols["t"])
    run, control = t.run, t.problem.control
    assert run.orbits_run == 2 and run.last_is_partial
    assert run.history is not None and run.history.mode is not None and control is not None
    assert run.on_min_k is not None
    expected = switch_on_min_k(run.history.temps_k, run.history.mode, control.mode_power_w, None)
    np.testing.assert_array_equal(run.on_min_k, expected)
    assert np.isfinite(run.on_min_k[0])
    hist = run.history
    assert hist.mode is not None
    cut = int(np.searchsorted(hist.t_s, 2.0 * period))  # the part orbit switches a on too
    later = switch_on_min_k(hist.temps_k[cut:], hist.mode[cut:], control.mode_power_w,
                            int(hist.mode[cut]))  # fmt: skip
    assert np.isfinite(later[0])
    # idle from the first step to the end: only the start switches a on, so a segment
    # start in idle (colder than the start) must not count
    hot = {**tr, "start": {"uniform_c": 100.0}}
    t = _transient(_solve(benches.warm, configs, _orbit_case("stuck"), hot)["t"])
    assert t.run.history is not None and t.run.history.mode is not None
    assert bool(np.all(t.run.history.mode == t.run.history.mode[0]))
    assert t.run.on_min_k is not None and t.run.on_min_k[0] == pytest.approx(373.15)
    second = int(np.searchsorted(t.run.history.t_s, period))  # start of the second orbit
    assert float(t.run.history.temps_k[second, 0]) < 373.15 - 5.0
    plain = {"id": "p", "kind": "transient", "like": "o", "start": {"uniform_c": 10.0},
             "duration_orbits": 1}  # fmt: skip
    sols = _solve(benches.warm, configs, {**PLACE, **ORBIT, "id": "o", "schedule": "off"}, plain)
    assert _transient(sols["p"]).run.on_min_k is None


# --- E12 ---------------------------------------------------------------------------------


def test_e12_rule_never_releases(benches: Benches, configs: Configs) -> None:
    """Idle holds a at 46.8 C, above the 45 C reset: E12 names the rule, the mode and the
    closest approach; the cycling scheme is silent."""
    sols = _solve(benches.warm, configs, _orbit_case("stuck"), _orbit_case("duty", "d"))
    o = _orbit(sols["o"])
    assert o.result.series.rule is not None and bool(np.all(o.result.series.rule == 0))
    e12 = _of(_check(benches.warm, sols, configs), "E12")
    assert [(f.severity, f.obj) for f in e12] == [(Severity.WARN, f"{SRC}:cases[o]")]
    msg = e12[0].message
    assert "rule 'a_hot'" in msg and "mode 'idle'" in msg and "never released" in msg
    assert "a down to 46.80 C against reset 45.00 C" in msg


# --- B1 ----------------------------------------------------------------------------------


def _hot_bound(mode: str) -> dict[str, Any]:
    """A hot bound case of the bench in a mode."""
    return {**PLACE, "id": f"hot_{mode}", "kind": "bound_hot", "mode": mode,
            "beta_search_deg": [0.0, 30.0]}  # fmt: skip


def test_b1_controlled_orbit_is_compared(benches: Benches, configs: Configs) -> None:
    """A bound in boost dominates every mode of the scheme (boost, off): compared (no
    skip, an ERROR when the bound is lowered); a bound in on gives the INFO naming the
    scheme."""
    setup = benches.warm
    sols = _solve(setup, configs, _hot_bound("boost"), _hot_bound("on"), _orbit_case("duty"))
    b1 = _of(_check(setup, sols, configs), "B1")
    assert [(f.severity, f.obj) for f in b1] == [(Severity.INFO, f"{SRC}:cases[o]")]
    assert "'hot_on'" in b1[0].message and "schedule 'None'" not in b1[0].message
    assert "mode 'on' is below that of mode 'boost' of control scheme 'duty'" in b1[0].message
    boost = _bound(sols["hot_boost"])
    peak = _orbit(sols["o"]).result.t_max_k
    solves = tuple(
        replace(s, branches=(replace(s.branches[0], temps_k=peak - 1.0), *s.branches[1:]))
        for s in boost.solves
    )
    low = replace(boost, solves=solves)
    found = rule_b1(low, sols["o"], setup.graph, setup.study, configs, SRC)
    assert found and all(f.severity is Severity.ERROR for f in found)
    assert any("node 'a'" in f.message and "'hot_boost'" in f.message for f in found)


def test_b1_compares_the_rule_modes_of_the_scheme(benches: Benches, configs: Configs) -> None:
    """A bound in half (12 W) dominates the default on (10 W) of both schemes: against
    spike its rule mode boost (15 W) is above it, the INFO names boost and spike; against
    calm its rule mode idle (7.8 W) is below it, so it is compared (an ERROR when the bound
    is lowered)."""
    setup = benches.warm
    sols = _solve(setup, configs, _hot_bound("half"), _orbit_case("spike", "s"),
                  _orbit_case("calm", "c"))  # fmt: skip
    b1 = _of(_check(setup, sols, configs), "B1")
    assert [(f.severity, f.obj) for f in b1] == [(Severity.INFO, f"{SRC}:cases[s]")]
    assert "'hot_half'" in b1[0].message
    assert "mode 'half' is below that of mode 'boost' of control scheme 'spike'" in b1[0].message
    half = _bound(sols["hot_half"])
    peak = _orbit(sols["c"]).result.t_max_k
    solves = tuple(
        replace(s, branches=(replace(s.branches[0], temps_k=peak - 1.0), *s.branches[1:]))
        for s in half.solves
    )
    low = replace(half, solves=solves)
    found = rule_b1(low, sols["c"], setup.graph, setup.study, configs, SRC)
    assert found and all(f.severity is Severity.ERROR for f in found)
    assert any("node 'a'" in f.message and "'hot_half'" in f.message for f in found)
    skipped = rule_b1(low, sols["s"], setup.graph, setup.study, configs, SRC)
    assert [f.severity for f in skipped] == [Severity.INFO]


def test_b1_cold_bound_against_a_controlled_orbit(benches: Benches, configs: Configs) -> None:
    """A cold bound in off is below every mode of the scheme: compared and silent."""
    setup = benches.warm
    cold = {**PLACE, "id": "cold", "kind": "bound_cold", "mode": "off"}
    sols = _solve(setup, configs, cold, _orbit_case("duty"))
    assert _of(_check(setup, sols, configs), "B1") == []

"""Power of a floating environment node (``power_w``): every place power enters a problem.

Bench: the control graph (a: 10 W ``on``, 2 W ``low``; b; a-b 0.5 W/K) on the tray
environment (mount b to the diffusion node ``tray`` 0.25 W/K, tray to the boundary
``sink`` 0.5 W/K; sink 20 C high, 0 C low) with ``power_w`` on ``tray``: 6 W high, 2 W
low. Every surface is dead (absorptance and emittance 0) or absent, so there is no
environmental load and no radiation: all power leaves through tray-sink and the steady
state is by hand. Mode ``off``: T_tray = T_sink + P_env / 0.5 and a, b at T_tray. Mode
``on``: T_tray = T_sink + (P_env + 10) / 0.5, T_b = T_tray + 10 / 0.25,
T_a = T_b + 10 / 0.5. Network order: a, b, sink, tray, space.

Sites covered (``schedule.env_power`` through ``Assembler``): ``problem`` with a
schedule (load schedule and orbit-mean loads), ``problem`` with a control scheme (every
mode row), ``steady_problem`` (bounds), ``bands_at`` (heat-flow power rows), and in
``checks`` the B1 comparison (``Problem.env_power_w``). Then every case kind is solved:
hot and cold bound, orbit with a schedule (orbit-mean branch and repeating orbit),
orbit with the latch scheme, a transient with a schedule and one with a scheme; the
result rules give no E1 and the temperatures are the hand values.
"""

import copy
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.checks import case_findings, rule_b1
from tcs.cases.energy import link_flows
from tcs.cases.envload import ViewStore
from tcs.cases.flows import case_flows, node_balance
from tcs.cases.solve_case import (
    BoundSolution,
    CaseSolution,
    OrbitSolution,
    TransientSolution,
    solve_case,
)
from tcs.cases.steady import steady_branches
from tcs.geometry.place import place
from tcs.inputs.case_schema import CaseDef, resolve_cases
from tcs.inputs.load import cases_from_text
from tcs.report.flow_rows import FlowKind
from tcs.resolve.records import node_records
from tcs.resolve.resolved import _node
from tcs.settings import Configs
from tcs.types import Severity
from tests.cases.conftest import (
    HIGH,
    LOW,
    T,
    control_graph,
    point_of,
    setup_of,
    study_dict,
    tray_env,
    write_bench,
)

SRC = "t.json"
P_HIGH, P_LOW = 6.0, 2.0
A, B, SINK, TRAY = 0, 1, 2, 3
G_SINK = 0.5
T_HIGH, T_LOW = 293.15, 273.15
PLACE: dict[str, Any] = {"environment": "bench", "pose": "p", "attitude": "XVV_POS"}


def power_env(power: dict[str, Any] | None = None) -> dict[str, Any]:
    """The tray environment with power_w on tray (6 W high, 2 W low by default)."""
    env = tray_env()
    tray = env["nodes"][1]
    assert tray["id"] == "tray"
    tray["power_w"] = power or {"high": P_HIGH, "low": P_LOW, "tag": T}
    return env


def _setup(folder: Path, configs: Configs, env: dict[str, Any]) -> EnvSetup:
    """EnvSetup of the control graph on an environment."""
    return setup_of(write_bench(folder, control_graph(), env, study_dict()), configs)


@pytest.fixture(scope="module")
def power_setup(tmp_path_factory: pytest.TempPathFactory, configs: Configs) -> EnvSetup:
    """The bench with power on tray."""
    return _setup(tmp_path_factory.mktemp("power"), configs, power_env())


def test_side_selection(power_setup: EnvSetup) -> None:
    """The side of the flux set picks the power, as it picks the boundary temperature."""
    asm = Assembler(power_setup, ViewStore())
    assert asm.names == ("a", "b", "sink", "tray", "space")
    high, low = point_of(power_setup, 0.0, "off", HIGH), point_of(power_setup, 0.0, "off", LOW)
    np.testing.assert_array_equal(asm.env_power(high), [0.0, 0.0, 0.0, P_HIGH, 0.0])
    np.testing.assert_array_equal(asm.env_power(low), [0.0, 0.0, 0.0, P_LOW, 0.0])
    assert asm.network(high).nodes[SINK].temp_k == pytest.approx(T_HIGH)
    assert asm.network(low).nodes[SINK].temp_k == pytest.approx(T_LOW)


def test_every_assembly_site(power_setup: EnvSetup) -> None:
    """The power is in the load schedule and mean loads (schedule), in every mode row
    (control scheme; ``compiled_control`` alone holds the graph power only), in
    ``steady_problem`` and in the power of ``bands_at``; ``env_power_w`` carries it."""
    asm = Assembler(power_setup, ViewStore())
    point = point_of(power_setup, 0.0, "on", HIGH)
    prob = asm.problem(point, True)
    assert prob.schedule is not None
    np.testing.assert_array_equal(prob.schedule.q_w[:, TRAY], P_HIGH)
    np.testing.assert_array_equal(prob.schedule.q_w[:, A], 10.0)
    assert prob.mean_loads_w[TRAY] == pytest.approx(P_HIGH)
    assert prob.env_power_w is not None and prob.env_power_w[TRAY] == P_HIGH
    latch = point_of(power_setup, 0.0, None, LOW, control="latch")
    controlled = asm.problem(latch, True)
    assert controlled.control is not None and controlled.schedule is not None
    np.testing.assert_array_equal(controlled.control.mode_power_w[:, TRAY], P_LOW)
    np.testing.assert_array_equal(controlled.schedule.q_w[:, TRAY], 0.0)
    np.testing.assert_array_equal(asm.compiled_control("latch").mode_power_w[:, TRAY], 0.0)
    steady = asm.steady_problem(point, np.zeros(5), "off", 0.0)
    np.testing.assert_array_equal(steady.mean_loads_w, [0.0, 0.0, 0.0, P_HIGH, 0.0])
    bands = asm.bands_at(point, np.array([0.0, 100.0]))
    np.testing.assert_array_equal(bands.power[:, TRAY], P_HIGH)
    np.testing.assert_array_equal(asm.bands_at(latch, np.array([0.0])).power, 0.0)


@pytest.mark.parametrize(("flux", "sink", "p_env"), [(HIGH, T_HIGH, P_HIGH), (LOW, T_LOW, P_LOW)])
def test_steady_rise_by_hand(
    power_setup: EnvSetup, configs: Configs, flux: str, sink: float, p_env: float
) -> None:
    """Steady state of the two modes against the hand values (module notes)."""
    asm = Assembler(power_setup, ViewStore())
    point = point_of(power_setup, 0.0, "off", flux)
    (off,) = steady_branches(asm.steady_problem(point, np.zeros(5), "off", 0.0), configs.steady)
    np.testing.assert_allclose(off.temps_k[[A, B, TRAY]], sink + p_env / G_SINK, atol=1e-6)
    (on,) = steady_branches(asm.steady_problem(point, np.zeros(5), "on", 0.0), configs.steady)
    tray = sink + (p_env + 10.0) / G_SINK
    assert on.temps_k[TRAY] == pytest.approx(tray, abs=1e-6)
    assert on.temps_k[B] == pytest.approx(tray + 10.0 / 0.25, abs=1e-6)
    assert on.temps_k[A] == pytest.approx(tray + 10.0 / 0.25 + 10.0 / 0.5, abs=1e-6)


def _cases(*cases: dict[str, Any]) -> dict[str, CaseDef]:
    """Resolved cases by id."""
    import json

    entries = [{"title": "t", **c} for c in cases]
    text = json.dumps({"schema": "tcs-cases/1", "name": "t", "cases": entries})
    loaded = cases_from_text(text, SRC)
    assert loaded.value is not None, loaded.findings
    return {c.id: c for c in resolve_cases(loaded.value)}


CASES: tuple[dict[str, Any], ...] = (
    {**PLACE, "id": "hot", "kind": "bound_hot", "mode": "on", "beta_deg": 0.0},
    {**PLACE, "id": "cold", "kind": "bound_cold", "mode": "off"},
    {**PLACE, "id": "o_on", "kind": "orbit", "beta_deg": 0.0, "flux": HIGH, "schedule": "on",
     "life": "bol"},
    {**PLACE, "id": "o_latch", "kind": "orbit", "beta_deg": 0.0, "flux": LOW, "control": "latch",
     "life": "bol"},
    {**PLACE, "id": "t_off", "kind": "transient", "beta_deg": 0.0, "flux": LOW,
     "schedule": "off", "life": "bol", "start": {"uniform_c": 20.0}, "duration_h": 96.0},
    {**PLACE, "id": "t_steady", "kind": "transient", "beta_deg": 0.0, "flux": LOW,
     "control": "steady", "life": "bol", "start": {"uniform_c": 20.0}, "duration_h": 96.0},
)  # fmt: skip


def _solve(setup: EnvSetup, configs: Configs) -> dict[str, CaseSolution]:
    """Solve CASES in file order."""
    asm = Assembler(setup, ViewStore())
    out: dict[str, CaseSolution] = {}
    for cid, case in _cases(*CASES).items():
        out[cid] = solve_case(asm, case, configs, out, None)
    return out


@pytest.fixture(scope="module")
def solved(power_setup: EnvSetup, configs: Configs) -> dict[str, CaseSolution]:
    """Every case kind solved on the power bench."""
    return _solve(power_setup, configs)


def test_every_case_kind_sees_the_power(
    power_setup: EnvSetup, configs: Configs, solved: dict[str, CaseSolution]
) -> None:
    """Bounds, orbit-mean branch, repeating orbit, both transients: the hand values; no
    E1 (or any ERROR) from the result rules, so the ledger holds the power."""
    hot, cold = solved["hot"], solved["cold"]
    assert isinstance(hot, BoundSolution) and isinstance(cold, BoundSolution)
    for s in hot.solves:
        assert s.branches[0].temps_k[TRAY] == pytest.approx(T_HIGH + 16.0 / G_SINK, abs=1e-6)
    for s in cold.solves:
        np.testing.assert_allclose(s.branches[0].temps_k[[A, B, TRAY]], T_LOW + 4.0, atol=1e-6)
    o_on = solved["o_on"]
    assert isinstance(o_on, OrbitSolution)
    assert o_on.result.branches[0].temps_k[TRAY] == pytest.approx(T_HIGH + 32.0, abs=1e-6)
    assert o_on.result.series.temps_k[-1, TRAY] == pytest.approx(T_HIGH + 32.0, abs=1e-3)
    t_off = solved["t_off"]
    assert isinstance(t_off, TransientSolution)
    np.testing.assert_allclose(t_off.run.final_k[[A, B, TRAY]], T_LOW + 4.0, atol=0.05)
    t_steady = solved["t_steady"]  # scheme "steady": a at 10 W always, through the controller
    assert isinstance(t_steady, TransientSolution)
    assert t_steady.problem.control is not None
    assert t_steady.run.final_k[TRAY] == pytest.approx(T_LOW + 12.0 / G_SINK, abs=0.05)
    found = case_findings(
        solved, power_setup.graph, {"bench": power_setup.env}, power_setup.study, configs, SRC
    )
    assert [f for f in found if f.severity is Severity.ERROR] == []
    imbalances = [
        o_on.result.series.imbalance,
        t_off.run.totals.imbalance,
        t_steady.run.totals.imbalance,
    ]
    assert max(imbalances) < configs.checks.energy_imbalance_max


def test_latch_orbit_balance(solved: dict[str, CaseSolution]) -> None:
    """The latch orbit: the mean flow tray -> sink is the mean power of a plus the 2 W
    of tray, less the heat stored over the last orbit (the controller applied the power
    of tray in every step, whatever the mode)."""
    sol = solved["o_latch"]
    assert isinstance(sol, OrbitSolution) and sol.problem.control is not None
    series, net = sol.result.series, sol.problem.network
    assert series.mode is not None
    q_c, _ = link_flows(net, series.temps_k, series.switch_on)
    k = [c.name for c in net.conductors].index("tray_sink")
    dt = np.diff(series.t_s)
    span = float(series.t_s[-1] - series.t_s[0])
    q_out = float(dt @ (0.5 * (q_c[1:, k] + q_c[:-1, k]))) / span
    held = sol.problem.control.mode_power_w[series.mode[1:]]  # (S, N)
    p_in = float(dt @ held[:, A]) / span + P_LOW
    caps = np.array([n.capacitance_j_per_k for n in net.nodes])
    stored = float(caps[[A, B, TRAY]] @ (series.temps_k[-1] - series.temps_k[0])[[A, B, TRAY]])
    assert q_out == pytest.approx(p_in - stored / span, abs=1e-2)
    assert sol.result.series.imbalance < 1e-3


def test_heatflow_power_rows(power_setup: EnvSetup, solved: dict[str, CaseSolution]) -> None:
    """flows.csv rows: tray has a power row of its side in a bound, an orbit with a
    schedule and a controlled orbit; the node balance of tray closes."""
    asm = Assembler(power_setup, ViewStore())
    expected = {"hot": P_HIGH, "o_on": P_HIGH, "o_latch": P_LOW}
    for cid, p in expected.items():
        for flows in case_flows(asm, solved[cid], None):
            rows = [r for r in flows.rows if r.kind is FlowKind.POWER and r.a == "tray"]
            assert [r.mean_w for r in rows] == [pytest.approx(p, abs=1e-12)], cid
            assert node_balance(flows)["tray"] < 1e-3, cid


def test_b1_compares_the_environment_power(
    power_setup: EnvSetup, configs: Configs, solved: dict[str, CaseSolution]
) -> None:
    """A hot bound whose tray power is below that of the case is not compared (INFO);
    at the real values the condition holds and gives nothing about it."""
    hot, orbit = solved["hot"], solved["o_on"]
    assert isinstance(hot, BoundSolution)
    graph, study = power_setup.graph, power_setup.study
    found = rule_b1(hot, orbit, graph, study, configs, SRC)
    assert not any("environment power" in f.message for f in found)
    weak = replace(
        hot,
        solves=tuple(
            replace(s, problem=replace(s.problem, env_power_w=np.zeros(5))) for s in hot.solves
        ),
    )
    found = rule_b1(weak, orbit, graph, study, configs, SRC)
    assert [(f.rule, f.severity) for f in found] == [("B1", Severity.INFO)]
    assert "node 'tray' the environment power of the bound (0 W)" in found[0].message


def test_resolved_record(power_setup: EnvSetup) -> None:
    """The resolved node of tray has power_w per side; nodes without it keep {}."""
    placed = place(power_setup.graph, power_setup.env, "p")
    records = {r.id: _node(r) for r in node_records(power_setup.graph, power_setup.env, placed)}
    assert records["tray"]["power_w"] == {"high": P_HIGH, "low": P_LOW}
    assert records["sink"]["power_w"] == {}
    assert "near_exchange" not in records["tray"]


def test_without_power_nothing_changes(
    tmp_path: Path, configs: Configs, power_setup: EnvSetup
) -> None:
    """Without power_w the problems are those of before: env_power is zero and the
    loads equal the graph power exactly."""
    setup = _setup(tmp_path / "plain", configs, copy.deepcopy(tray_env()))
    asm = Assembler(setup, ViewStore())
    point = point_of(setup, 0.0, "on", HIGH)
    np.testing.assert_array_equal(asm.env_power(point), 0.0)
    prob = asm.problem(point, False)
    np.testing.assert_allclose(prob.mean_loads_w, [10.0, 0.0, 0.0, 0.0, 0.0], atol=1e-12)
    latch = asm.problem(point_of(setup, 0.0, None, LOW, control="latch"), False)
    assert latch.control is not None
    np.testing.assert_array_equal(
        latch.control.mode_power_w, asm.compiled_control("latch").mode_power_w
    )

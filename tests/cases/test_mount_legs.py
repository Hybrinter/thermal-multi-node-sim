"""Mount legs: graph conductors whose end ``b`` is ``mount``. Network, resolved records,
validation and the mount flow (the sum of the legs) on the chain bench.

``legs``: the chain graph without ``mount.node`` and with two legs, ``leg_b`` (b to the
mount, 0.1 W/K) and ``leg_a`` (a to the mount, 0.15 W/K), on the chain environment (mount
to the 20 C sink, 0.25 W/K, which the legs replace). With 10 W on a, steady state by
hand: with x = T_a - T_s and y = T_b - T_s, ``0.5 (x - y) = 0.1 y`` and ``10 = 0.5 (x -
y) + 0.15 x`` give y = 10 / 0.28 and x = 1.2 y; the legs carry 0.1 y + 0.15 x = 10 W.
"""

import contextlib
import copy
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.energy import link_flows
from tcs.cases.envload import ViewStore
from tcs.cases.heatflow_cmd import HeatflowRequest, execute_heatflow
from tcs.cases.repeating import repeating_orbit
from tcs.cases.run_cmd import RunRequest, execute_run
from tcs.cases.steady import steady_branches
from tcs.inputs.load import load_inputs
from tcs.inputs.validate import validate_all
from tcs.report.tables import read_summary, summary_path
from tcs.resolve.records import conductor_records
from tcs.settings import Configs
from tcs.types import Finding, Severity
from tests.cases.conftest import (
    CHAIN_ENV,
    CHAIN_GRAPH,
    Bench,
    T,
    point_of,
    setup_of,
    study_dict,
    wave_problem,
    write_bench,
    write_case_file,
    write_run_bench,
)

Y_K = 10.0 / 0.28
X_K = 1.2 * Y_K


def legs_graph() -> dict[str, Any]:
    """The chain graph with two mount legs instead of ``mount.node``."""
    graph = copy.deepcopy(CHAIN_GRAPH)
    del graph["mount"]
    graph["conductors"] += [
        {"id": "leg_b", "a": "b", "b": "mount", "parts": [{"g_w_per_k": 0.1, "tag": T}]},
        {"id": "leg_a", "a": "a", "b": "mount", "parts": [{"g_w_per_k": 0.15, "tag": T}]},
    ]
    return graph


def no_mount_env() -> dict[str, Any]:
    """The chain environment without a mount."""
    env = copy.deepcopy(CHAIN_ENV)
    del env["mount"]
    return env


def _bench(folder: Path, graph: dict[str, Any], env: dict[str, Any]) -> Bench:
    """Write a bench."""
    return write_bench(folder, graph, env, study_dict())


def _findings(bench: Bench) -> list[Finding]:
    """Every static finding of a bench (no P2: no INPUTS.md sections)."""
    inputs = load_inputs(bench[0], [bench[1]], bench[2])
    return list(validate_all(inputs, None).findings)


def _errors(bench: Bench) -> list[tuple[str, str]]:
    """(rule, object) of the ERROR findings of a bench."""
    return [(f.rule, f.obj) for f in _findings(bench) if f.severity is Severity.ERROR]


@pytest.fixture
def legs_setup(tmp_path: Path, configs: Configs) -> EnvSetup:
    """EnvSetup of the legs bench."""
    return setup_of(_bench(tmp_path / "in", legs_graph(), copy.deepcopy(CHAIN_ENV)), configs)


def test_legacy_mount_is_one_conductor(chain_setup: EnvSetup) -> None:
    """A graph with ``mount.node``: one ``mount`` conductor after the graph's, as before."""
    asm = Assembler(chain_setup, ViewStore())
    prob = asm.problem(point_of(chain_setup, 0.0, "on"), False)
    assert [(c.name, c.node_a, c.node_b) for c in prob.network.conductors] == [
        ("ab", "a", "b"),
        ("mount", "b", "sink"),
    ]
    assert prob.mount_indices == (1,) and prob.network.conductors[1].g_w_per_k == 0.25
    assert [c.id for c in conductor_records(chain_setup.graph, chain_setup.env, "p")] == [
        "ab",
        "mount",
    ]


def test_legs_replace_the_mount(legs_setup: EnvSetup) -> None:
    """Two legs: two conductors to the environment's mount.to with their own conductance,
    no ``mount`` conductor; the resolved records mark them."""
    prob = Assembler(legs_setup, ViewStore()).problem(point_of(legs_setup, 0.0, "on"), False)
    assert [(c.name, c.node_a, c.node_b, c.g_w_per_k) for c in prob.network.conductors] == [
        ("ab", "a", "b", 0.5),
        ("leg_b", "b", "sink", 0.1),
        ("leg_a", "a", "sink", 0.15),
    ]
    assert prob.mount_indices == (1, 2)
    records = conductor_records(legs_setup.graph, legs_setup.env, "p")
    assert [(r.id, r.b, r.mount) for r in records] == [
        ("ab", "b", False),
        ("leg_b", "sink", True),
        ("leg_a", "sink", True),
    ]


def test_legs_steady_state_by_hand(legs_setup: EnvSetup, configs: Configs) -> None:
    """Steady state of the legs bench: temperatures and q_mount = the sum of the legs."""
    prob = Assembler(legs_setup, ViewStore()).problem(point_of(legs_setup, 0.0, "on"), False)
    (br,) = steady_branches(prob, configs.steady)
    sink = 293.15
    assert br.converged
    assert br.temps_k[0] == pytest.approx(sink + X_K, abs=1e-6)
    assert br.temps_k[1] == pytest.approx(sink + Y_K, abs=1e-6)
    assert br.q_mount_w == pytest.approx(0.1 * Y_K + 0.15 * X_K, abs=1e-6)
    assert br.q_mount_w == pytest.approx(10.0, abs=1e-6)


def test_legs_orbit_max_of_the_sum(legs_setup: EnvSetup, configs: Configs) -> None:
    """Repeating orbit with a cosine power on a: q_mount is (mean, max) of the summed leg
    flows. The mean is the mean power, 5 W (energy balance over a closed orbit); the
    largest value is that of the sum, below the sum of the per-leg maxima."""
    prob = wave_problem(legs_setup)
    assert prob.mount_indices == (1, 2)
    rep = repeating_orbit(prob, configs)
    series = rep.series
    q_c, _ = link_flows(prob.network, series.temps_k, series.switch_on)
    leg_b = 0.1 * (series.temps_k[:, 1] - 293.15)
    leg_a = 0.15 * (series.temps_k[:, 0] - 293.15)
    np.testing.assert_allclose(q_c[:, 1], leg_b, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(q_c[:, 2], leg_a, rtol=1e-12, atol=1e-12)
    assert series.q_mount_w is not None
    mean, largest = series.q_mount_w
    assert largest == pytest.approx(float(np.max(leg_a + leg_b)), rel=1e-12)
    assert largest < float(np.max(leg_a) + np.max(leg_b)) - 1e-3
    assert mean == pytest.approx(5.0, rel=1e-3)


def test_legs_dropped_without_an_environment_mount(tmp_path: Path, configs: Configs) -> None:
    """An environment without a mount: the legs are left out (adiabatic), no mount
    indices (so q_mount is None; this bench then has no boundary path, so no solve)."""
    setup = setup_of(_bench(tmp_path / "in", legs_graph(), no_mount_env()), configs)
    prob = Assembler(setup, ViewStore()).problem(point_of(setup, 0.0, "on"), False)
    assert [c.name for c in prob.network.conductors] == ["ab"] and prob.mount_indices == ()
    assert [r.id for r in conductor_records(setup.graph, setup.env, "p")] == ["ab"]


def test_legs_validation_info(tmp_path: Path) -> None:
    """Legs on an environment with a mount: no ERROR, one T5 INFO on the environment."""
    found = _findings(_bench(tmp_path / "in", legs_graph(), copy.deepcopy(CHAIN_ENV)))
    assert not [f for f in found if f.severity is Severity.ERROR]
    assert [(f.rule, f.obj) for f in found if f.rule == "T5"] == [
        ("T5", "bench.json:mount.g_w_per_k")
    ]


def test_mount_as_end_a_is_rejected(tmp_path: Path) -> None:
    """``mount`` as end a: S4 on that end."""
    graph = legs_graph()
    graph["conductors"][1]["a"], graph["conductors"][1]["b"] = "mount", "b"
    errors = _errors(_bench(tmp_path / "in", graph, copy.deepcopy(CHAIN_ENV)))
    assert ("S4", "chain.json:conductors[leg_b].a") in errors


def test_mount_node_and_legs_are_exclusive(tmp_path: Path) -> None:
    """``mount.node`` together with a leg: S4 on ``mount.node``."""
    graph = legs_graph()
    graph["mount"] = {"node": "b"}
    errors = _errors(_bench(tmp_path / "in", graph, copy.deepcopy(CHAIN_ENV)))
    assert errors == [("S4", "chain.json:mount.node")]


def test_no_mount_node_and_no_leg(tmp_path: Path) -> None:
    """An environment mount and a graph with neither node nor legs: the old S4."""
    graph = copy.deepcopy(CHAIN_GRAPH)
    graph["mount"] = {}
    errors = _errors(_bench(tmp_path / "in", graph, copy.deepcopy(CHAIN_ENV)))
    assert errors == [("S4", "bench.json:mount")]


def joint_graph() -> dict[str, Any]:
    """The chain graph whose node b is bolted to the mount by a joint of two bolts."""
    graph = copy.deepcopy(CHAIN_GRAPH)
    del graph["mount"]
    graph["materials"]["steel"] = {"cp_j_per_kg_k": 500.0, "tag": T}
    graph["fasteners"] = {"m4": {"material": "steel", "mass_kg": 0.002, "tag": T}}
    graph["joints"] = [
        {
            "id": "bd", "fastener": "m4", "tag": T,
            "head": [{"g_w_per_k": 0.2, "tag": T}],
            "thread": [{"g_w_per_k": 0.3, "tag": T}],
            "contact": [{"g_w_per_k": 0.05, "tag": T}],
            "bolts": [{"at_m": [0.02, 0.02, 0.1], "a": "b", "b": "mount"},
                      {"at_m": [0.08, 0.08, 0.1], "a": "b", "b": "mount"}],
        }
    ]  # fmt: skip
    return graph


def test_joint_into_the_mount_end_to_end(tmp_path: Path, configs: Configs) -> None:
    """Bolts that thread into ``mount``: the threads and the contact are legs; check has
    no ERROR; the steady state carries the 10 W through them, and the mount conductance
    of b is two bolts (head and thread in series) plus a contact of two."""
    bench = _bench(tmp_path / "in", joint_graph(), copy.deepcopy(CHAIN_ENV))
    found = _findings(bench)
    assert not [f for f in found if f.severity is Severity.ERROR], found
    assert ("T4", "chain.json:joints[bd]") in [(f.rule, f.obj) for f in found]
    setup = setup_of(bench, configs)
    prob = Assembler(setup, ViewStore()).problem(point_of(setup, 0.0, "on"), False)
    names = [c.name for c in prob.network.conductors]
    assert names == ["ab", "bd_1_head", "bd_1_thread", "bd_2_head", "bd_2_thread", "bd_contact_1"]
    assert [names[i] for i in prob.mount_indices] == ["bd_1_thread", "bd_2_thread", "bd_contact_1"]
    assert prob.network.conductors[-1].g_w_per_k == pytest.approx(0.1, rel=1e-14)
    (br,) = steady_branches(prob, configs.steady)
    assert br.converged and br.q_mount_w == pytest.approx(10.0, abs=1e-6)
    g_mount = 2.0 / (1.0 / 0.2 + 1.0 / 0.3) + 0.1
    assert br.temps_k[1] == pytest.approx(293.15 + 10.0 / g_mount, abs=1e-6)
    assert br.temps_k[0] == pytest.approx(293.15 + 10.0 / g_mount + 10.0 / 0.5, abs=1e-6)


def test_joint_into_the_mount_run_and_heatflow(tmp_path: Path) -> None:
    """The whole ``run`` (resolve, view page, tables, charts) and ``heatflow`` on the
    joint bench: exit 0; the resolved file has the legs to the sink with ``"mount":
    true`` and the bolt nodes with ``at_m``; the summary has q_mount of the bound."""
    bench = write_run_bench(tmp_path / "tool", joint_graph(), copy.deepcopy(CHAIN_ENV),
                            study_dict())  # fmt: skip
    place = {"environment": "bench", "pose": "p", "attitude": "XVV_POS"}
    cases = write_case_file(tmp_path / "cases", "legs", [
        {**place, "id": "hot", "kind": "bound_hot", "mode": "on", "beta_deg": 0.0},
        {**place, "id": "o", "kind": "orbit", "beta_deg": 0.0, "flux": "bench_low",
         "control": "day_night", "life": "bol"},
    ])  # fmt: skip
    out = tmp_path / "runs"
    req = RunRequest(bench.graph, cases, bench.study, bench.configs, out, 1, False,
                     bench.root / "cache", bench.root, True)  # fmt: skip
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        assert execute_run(req) == 0, buffer.getvalue()
    run_dir = out / "chain" / "legs"
    hot = [r for r in read_summary(summary_path(run_dir)) if r.case == "hot"]
    assert hot and hot[0].q_mount_max_w == pytest.approx(10.0, abs=1e-3)
    (resolved,) = (out / "chain").rglob("resolved/p.json")
    data = json.loads(resolved.read_text("utf-8"))
    legs = [(c["id"], c["b"]) for c in data["conductors"] if c.get("mount")]
    assert legs == [("bd_1_thread", "sink"), ("bd_2_thread", "sink"), ("bd_contact_1", "sink")]
    assert [n["id"] for n in data["nodes"] if "at_m" in n] == ["bd_1", "bd_2"]
    assert (out / "chain" / "view.html").is_file()
    hf = HeatflowRequest(bench.graph, cases, bench.study, "o", None, bench.configs,
                         tmp_path / "hf", 1, False, bench.root / "cache", bench.root)  # fmt: skip
    with contextlib.redirect_stdout(buffer):
        assert execute_heatflow(hf) == 0, buffer.getvalue()

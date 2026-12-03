"""Regression of the repeating orbit (spec section 9): at the three stored points of
tests/data/regression_baseline.json the repeating orbit gives the stored temperatures to
1e-6 K, with the same number of orbits. The first point runs the control scheme
``latch``: its envelope peaks, time mean and orbit-mean state are compared to
``orbit.settle_tol_k``, its mode shares to ``orbit.settle_duty_tol`` and its switches per
orbit to one. tests/data/make_regression.py wrote the file with the solver that
reproduced the results of commit 7cb12bc on the first baseline.

The points are rebuilt as in tests/cases/test_regression_loads.py: one flux set with the
explicit values of the stored point, the pose traced with the stored reduced settings.
"""

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.envload import ViewStore
from tcs.cases.point import Point
from tcs.cases.repeating import repeating_orbit
from tcs.geometry.cache import GeometryResult, GeometrySettings
from tcs.geometry.place import PlacedGeometry, place
from tcs.inputs.env_schema import Environment
from tcs.inputs.graph_schema import Graph
from tcs.inputs.load import load_environment, load_graph, load_study
from tcs.inputs.study_schema import FluxSet, Study
from tcs.settings import Configs
from tcs.types import Attitude, Life, Side
from tests.geometry.serial import geometry_of

ROOT = Path(__file__).resolve().parents[1]
DATA: dict[str, Any] = json.loads(
    (ROOT / "tests" / "data" / "regression_baseline.json").read_text("utf-8")
)
POINTS: list[dict[str, Any]] = DATA["points"]
TOL_K = 1e-6
FLUX_ID = "regression"

Traced = tuple[Graph, Environment, Study, tuple[PlacedGeometry, GeometryResult]]


@pytest.fixture(scope="module")
def traced() -> dict[tuple[str, str], Traced]:
    """Installed inputs and the traced geometry of every (environment, pose) of the points."""
    g = DATA["geometry"]
    settings = GeometrySettings(g["rays_per_surface"], g["ray_seed"],
                                g["visibility_directions"], g["visibility_points_per_surface"],
                                g["chunk_rays"])  # fmt: skip
    graph = load_graph(ROOT / "graphs" / "baseline.json").value
    study = load_study(ROOT / "study.json").value
    assert graph is not None and study is not None
    out: dict[tuple[str, str], Traced] = {}
    for p in POINTS:
        key = (p["environment"], p["pose"])
        if key in out:
            continue
        env = load_environment(ROOT / "environments" / f"{p['environment']}.json").value
        assert env is not None
        placed = place(graph, env, p["pose"])
        out[key] = (graph, env, study, (placed, geometry_of(placed.kernel(), settings)))
    return out


def _study(study: Study, p: dict[str, Any]) -> Study:
    """The study with one flux set holding the explicit values of a stored point."""
    first = next(iter(study.flux_sets.values()))
    fs = FluxSet(FLUX_ID, Side[p["side"].upper()], p["albedo"], p["olr_w_per_m2"],
                 p["solar_w_per_m2"], first.prov)  # fmt: skip
    return dataclasses.replace(study, flux_sets={FLUX_ID: fs})


def _point(p: dict[str, Any]) -> Point:
    """The Point of a stored point."""
    attitude = None if p["attitude"] is None else Attitude[p["attitude"]]
    return Point(p["environment"], p["pose"], attitude, p["orientation_index"],
                 float(p["beta_deg"]), FLUX_ID, p["schedule"], p["control"],
                 Life[p["life"].upper()])  # fmt: skip


@pytest.mark.parametrize("index", range(len(POINTS)))
def test_repeating_orbit_equals_stored_orbit(
    index: int, traced: dict[tuple[str, str], Traced], configs: Configs
) -> None:
    """Peaks, time mean and orbit-mean state equal the stored values to 1e-6 K, with the
    same number of orbits. A controlled point: to ``orbit.settle_tol_k``, the mode shares
    to ``orbit.settle_duty_tol``, the switches per orbit to one, the same stop test and
    at least twice ``orbit.settle_orbits`` orbits."""
    p = POINTS[index]
    numerics = DATA["numerics"]
    orbit = configs.orbit
    assert orbit.dt_s == numerics["cyclic_dt_s"]
    assert orbit.tol_k == numerics["cyclic_tol_k"]
    assert orbit.max_orbits == numerics["cyclic_max_orbits"]
    assert orbit.settle_orbits == numerics["settle_orbits"]
    assert orbit.settle_tol_k == numerics["settle_tol_k"]
    assert orbit.settle_duty_tol == numerics["settle_duty_tol"]
    graph, env, study, geometry = traced[(p["environment"], p["pose"])]
    setup = EnvSetup(graph, env, _study(study, p), configs, {p["pose"]: geometry})
    asm = Assembler(setup, ViewStore())
    order = [asm.index[name] for name in p["node_names"]]
    problem = asm.problem(_point(p), True)
    for node, temp in p["boundary_temps_k"].items():
        assert problem.network.nodes[asm.index[node]].temp_k == pytest.approx(temp, abs=1e-12)
    rep = repeating_orbit(problem, configs)
    assert rep.converged == p["converged"]
    tol = TOL_K
    if p["control"] is None:
        assert rep.controlled is None and rep.orbits == p["orbits"]
    else:
        c, control = rep.controlled, problem.control
        assert c is not None and control is not None
        assert c.settled == p["settled"] and rep.orbits >= 2 * orbit.settle_orbits
        assert list(control.mode_names) == p["mode_names"]
        share = float(np.max(np.abs(c.share - np.array(p["share"]))))
        assert share <= orbit.settle_duty_tol, f"share: largest difference {share:.3e}"
        assert abs(c.switches_per_orbit - p["switches_per_orbit"]) <= 1.0
        tol = orbit.settle_tol_k
    worst = 0.0
    pairs = (
        (rep.t_max_k, "t_max_k"),
        (rep.t_min_k, "t_min_k"),
        (rep.series.t_mean_k, "t_mean_k"),
        (rep.branches[0].temps_k, "orbit_mean_state_k"),
    )
    for got_all, key in pairs:
        got = np.asarray(got_all)[order]
        want = np.array(p[key])
        diff = float(np.max(np.abs(got - want)))
        worst = max(worst, diff)
        assert diff <= tol, f"{key}: largest difference {diff:.3e} K"
    print(f"point {index}: largest difference {worst:.3e} K")

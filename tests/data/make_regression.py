"""Write tests/data/regression_baseline.json: the loads and the repeating orbit of the
installed baseline graph at three points, for tests/test_regression.py and
tests/cases/test_regression_loads.py.

Run from the repository root, and only with a solver that is known to be right:

    uv run python -m tests.data.make_regression <commit>

Non-obvious behaviour:
    - The file is the reference of the two regression tests. Writing it with a changed
      solver makes those tests pass on whatever the change gives; write it before a
      solver change, or when the change of the numbers is the reviewed intent.
    - Each point has one explicit flux set (side, solar, albedo, OLR), so a change of
      study.json does not move the reference.
    - The first point runs the control scheme ``latch`` of the graph; it also stores the
      mode names, the achieved mode shares, the switches per orbit and the stop test. Its
      peaks are those of the bracket envelope. The other two run a constant schedule.
    - The pose is traced with the reduced settings of ``GEOMETRY`` in this thread; the
      result does not depend on the worker count.

Functions: build, main (and the helper _controlled).
"""

import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from tcs.cases.assemble import Assembler, EnvSetup, Problem
from tcs.cases.envload import ViewStore
from tcs.cases.point import Point
from tcs.cases.repeating import RepeatingOrbit, repeating_orbit
from tcs.geometry.cache import GeometrySettings
from tcs.geometry.place import place
from tcs.inputs.load import load_environment, load_graph, load_study
from tcs.inputs.load_config import DEFAULT_CONFIG_DIR, load_configs
from tcs.inputs.study_schema import FluxSet
from tcs.types import Attitude, Life, Side
from tests.geometry.serial import geometry_of

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tests" / "data" / "regression_baseline.json"
GEOMETRY = {
    "rays_per_surface": 20000,
    "ray_seed": 20261125,
    "visibility_directions": 500,
    "visibility_points_per_surface": 144,
    "chunk_rays": 8192,
}
FLUX_ID = "regression"
STRIDE = 60
HOT = {"side": "high", "solar_w_per_m2": 1414.0, "albedo": 0.31, "olr_w_per_m2": 274.0}
COLD = {"side": "low", "solar_w_per_m2": 1322.0, "albedo": 0.16, "olr_w_per_m2": 200.0}
SPECS: tuple[dict[str, Any], ...] = (
    {"environment": "on_facility", "pose": "operating", "attitude": "XVV_POS",
     "orientation_index": None, **HOT, "schedule": None, "control": "latch", "beta_deg": 75.0,
     "life": "eol"},
    {"environment": "on_facility", "pose": "stowed", "attitude": "XVV_POS",
     "orientation_index": None, **COLD, "schedule": "idle", "control": None, "beta_deg": 0.0,
     "life": "bol"},
    {"environment": "transfer", "pose": "stowed", "attitude": None,
     "orientation_index": 0, **COLD, "schedule": "off", "control": None, "beta_deg": 0.0,
     "life": "bol"},
)  # fmt: skip


def _bands(arrays: tuple[np.ndarray, ...], peak: bool) -> dict[str, list[float]]:
    """One number per node and band. Inputs: arrays (solar, albedo, earth_ir, each (T, N));
    peak (bool): the largest value over the orbit, else the mean. Outputs: dict band -> list."""
    names = ("solar", "albedo", "earth_ir")
    reduce = np.max if peak else np.mean
    return {name: reduce(a, axis=0).tolist() for name, a in zip(names, arrays, strict=True)}


def _controlled(rep: RepeatingOrbit, problem: Problem) -> dict[str, Any]:
    """The outputs of a controlled orbit, none for an orbit without a control scheme.

    Inputs: rep (RepeatingOrbit); problem (Problem): its problem.
    Outputs: dict: mode names, the achieved share of each mode (M,) over the settle window,
        the mean switch count per orbit and the stop test; empty without a control scheme.
    """
    c, control = rep.controlled, problem.control
    if c is None or control is None:
        return {}
    return {
        "mode_names": list(control.mode_names),
        "share": c.share.tolist(),
        "switches_per_orbit": float(c.switches_per_orbit),
        "settled": c.settled,
    }


def build(commit: str) -> dict[str, Any]:
    """The content of the regression file.

    Inputs: commit (str): the commit of the code that runs, recorded in the file.
    Outputs: dict: the JSON object.
    Notes: raises AssertionError when an installed input does not load.
    """
    graph = load_graph(ROOT / "graphs" / "baseline.json").value
    study = load_study(ROOT / "study.json").value
    configs = load_configs(DEFAULT_CONFIG_DIR).value
    assert graph is not None and study is not None and configs is not None
    settings = GeometrySettings(*GEOMETRY.values())
    first = next(iter(study.flux_sets.values()))
    points: list[dict[str, Any]] = []
    for spec in SPECS:
        env = load_environment(ROOT / "environments" / f"{spec['environment']}.json").value
        assert env is not None
        placed = place(graph, env, spec["pose"])
        geometry = (placed, geometry_of(placed.kernel(), settings))
        flux = FluxSet(FLUX_ID, Side[spec["side"].upper()], spec["albedo"],
                       spec["olr_w_per_m2"], spec["solar_w_per_m2"], first.prov)  # fmt: skip
        one_flux = dataclasses.replace(study, flux_sets={FLUX_ID: flux})
        asm = Assembler(EnvSetup(graph, env, one_flux, configs, {spec["pose"]: geometry}),
                        ViewStore())  # fmt: skip
        attitude = None if spec["attitude"] is None else Attitude[spec["attitude"]]
        point = Point(spec["environment"], spec["pose"], attitude, spec["orientation_index"],
                      spec["beta_deg"], FLUX_ID, spec["schedule"], spec["control"],
                      Life[spec["life"].upper()])  # fmt: skip
        t_s, solar, albedo, earth_ir, _ = asm.flux_bands(point)
        problem = asm.problem(point, True)
        rep = repeating_orbit(problem, configs)
        nodes = problem.network.nodes
        points.append({
            **spec,
            "boundary_temps_k": {n.name: n.temp_k for n in nodes
                                 if n.boundary and n.name != "space"},
            "orbits": rep.orbits,
            "converged": rep.converged,
            "cycle_error_k": rep.series.cycle_error_k,
            "e3_error": problem.e3_error,
            "t_max_k": rep.t_max_k.tolist(),
            "t_min_k": rep.t_min_k.tolist(),
            "t_mean_k": np.asarray(rep.series.t_mean_k).tolist(),
            "orbit_mean_state_k": np.asarray(rep.branches[0].temps_k).tolist(),
            "orbit_mean_loads_w": np.asarray(problem.mean_loads_w).tolist(),
            "band_mean_w": _bands((solar, albedo, earth_ir), False),
            "band_max_w": _bands((solar, albedo, earth_ir), True),
            "sample_stride": STRIDE,
            "sample_t_s": t_s[::STRIDE].tolist(),
            "sample_solar_w": solar[::STRIDE].tolist(),
            "sample_albedo_w": albedo[::STRIDE].tolist(),
            "sample_earth_ir_w": earth_ir[::STRIDE].tolist(),
            "node_names": list(asm.names),
            **_controlled(rep, problem),
        })  # fmt: skip
    return {
        "description": (
            f"Results of the solver, loads and trace code of commit {commit} on "
            "graphs/baseline.json (the CAD geometry of INPUTS 13) with a reduced trace, "
            "written by tests/data/make_regression.py. That code gave the results of commit "
            "7cb12bc on the first baseline to 1e-6 K (regression_silver_teflon.json, removed "
            "with that baseline). The first point runs the latch control scheme of the graph "
            "(peaks of the bracket envelope, mode shares and switches per orbit); the others "
            "a constant schedule. Temperatures in K, loads in W, node order of node_names. "
            "Used by the regression tests (spec section 9)."
        ),
        "commit": commit,
        "geometry": GEOMETRY,
        "numerics": {
            "flux_steps_per_orbit": configs.loads.flux_steps_per_orbit,
            "cyclic_dt_s": configs.orbit.dt_s,
            "cyclic_tol_k": configs.orbit.tol_k,
            "cyclic_max_orbits": configs.orbit.max_orbits,
            "settle_orbits": configs.orbit.settle_orbits,
            "settle_tol_k": configs.orbit.settle_tol_k,
            "settle_duty_tol": configs.orbit.settle_duty_tol,
        },
        "altitude_m": study.orbit.altitude_m,
        "albedo_sza_correction": study.orbit.albedo_sza_correction,
        "space_temp_k": study.space_temp_k,
        "points": points,
    }


def main(argv: list[str]) -> int:
    """Write the file. Inputs: argv (list[str]): the commit. Outputs: exit code (int)."""
    if len(argv) != 1:
        print("usage: python -m tests.data.make_regression <commit>")
        return 2
    data = build(argv[0])
    OUT.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")
    for p in data["points"]:
        power = p["schedule"] or p["control"]
        print(f"{p['environment']} {p['pose']} {power}: {p['orbits']} orbits, "
              f"converged {p['converged']}, max {max(p['t_max_k']) - 273.15:.2f} C")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

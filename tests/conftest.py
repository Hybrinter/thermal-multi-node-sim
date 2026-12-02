"""Shared fixtures for every test: the installed configuration files and the kernel choice.

The thread variables are set here because the tests import ``tcs`` directly and
``thermal.py`` (which sets them for the command line) never runs under pytest.
"""

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import dataclasses  # noqa: E402
import json  # noqa: E402
from collections.abc import Iterator  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from tcs import accel  # noqa: E402
from tcs.geometry.cache import GeometryResult, GeometrySettings  # noqa: E402
from tcs.geometry.place import PlacedGeometry, place  # noqa: E402
from tcs.inputs.env_schema import Environment  # noqa: E402
from tcs.inputs.graph_schema import Graph  # noqa: E402
from tcs.inputs.load import load_environment, load_graph, load_study  # noqa: E402
from tcs.inputs.load_config import DEFAULT_CONFIG_DIR, load_configs  # noqa: E402
from tcs.inputs.study_schema import Study  # noqa: E402
from tcs.settings import Configs  # noqa: E402
from tests.geometry.serial import geometry_of  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REGRESSION_DATA = ROOT / "tests" / "data" / "regression_silver_teflon.json"

RegressionTraced = tuple[Graph, Environment, Study, tuple[PlacedGeometry, GeometryResult]]


@pytest.fixture(scope="session")
def configs() -> Configs:
    """The settings of the installed configs/ folder, loaded without findings."""
    loaded = load_configs(DEFAULT_CONFIG_DIR)
    assert loaded.findings == ()
    assert loaded.value is not None
    return loaded.value


@pytest.fixture(params=["compiled", "numpy"])
def kernel(request: pytest.FixtureRequest) -> Iterator[str]:
    """The kernel set of the test: compiled (skipped without Numba) or the numpy fallback."""
    name: str = request.param
    if name == "compiled":
        if not accel.numba_available():
            pytest.skip(f"Numba is not available: {accel.fallback_reason()}")
        yield name
        return
    accel.set_disabled(True)
    try:
        yield name
    finally:
        accel.set_disabled(False)


def _freeze(value: object) -> None:
    """Make every numpy array reachable through frozen dataclasses and tuples read-only."""
    if isinstance(value, np.ndarray):
        value.setflags(write=False)
    elif isinstance(value, tuple):
        for item in value:
            _freeze(item)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for f in dataclasses.fields(value):
            _freeze(getattr(value, f.name))


@pytest.fixture(scope="session")
def regression_traced() -> dict[tuple[str, str], RegressionTraced]:
    """Installed inputs and the traced geometry of every (environment, pose) of the points of
    tests/data/regression_silver_teflon.json, at its stored settings; shared read-only by the
    repeating-orbit and loads regressions (the placed geometry and trace arrays are frozen)."""
    data = json.loads(REGRESSION_DATA.read_text("utf-8"))
    g = data["geometry"]
    settings = GeometrySettings(g["rays_per_surface"], g["ray_seed"],
                                g["visibility_directions"], g["visibility_points_per_surface"],
                                g["chunk_rays"])  # fmt: skip
    graph = load_graph(ROOT / "graphs" / "baseline.json").value
    study = load_study(ROOT / "study.json").value
    assert graph is not None and study is not None
    out: dict[tuple[str, str], RegressionTraced] = {}
    for p in data["points"]:
        key = (p["environment"], p["pose"])
        if key in out:
            continue
        env = load_environment(ROOT / "environments" / f"{p['environment']}.json").value
        assert env is not None
        placed = place(graph, env, p["pose"])
        geometry = (placed, geometry_of(placed.kernel(), settings))
        _freeze(geometry)
        out[key] = (graph, env, study, geometry)
    return out

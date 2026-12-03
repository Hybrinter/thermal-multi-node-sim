"""Tests of tcs.cases.schedule: the mode of a schedule, the power of a mode and the
sunlit flag."""

from pathlib import Path

import numpy as np
import pytest

from tcs.cases.schedule import node_power, schedule_mode, sunlit_at
from tcs.env import eclipse_fraction, sun_directions
from tcs.inputs.load import load_graph, load_study

ROOT = Path(__file__).resolve().parents[2]
STUDY = load_study(ROOT / "study.json").value
GRAPH = load_graph(ROOT / "graphs" / "baseline.json").value


def test_schedule_mode() -> None:
    """A schedule gives its one mode; an unknown schedule raises."""
    assert STUDY is not None
    assert schedule_mode(STUDY, "idle") == "idle"
    assert schedule_mode(STUDY, "cameras_on") == "cameras_on"
    with pytest.raises(ValueError, match="'imaging' is not in study.json"):
        schedule_mode(STUDY, "imaging")


def test_node_power_sums_the_power_rows() -> None:
    """The power of a mode summed over the nodes is the stated total of the graph; a mode
    the graph does not list (``off``) gives 0 W on every node; a node outside the names
    is left out."""
    assert GRAPH is not None and GRAPH.totals is not None
    names = tuple(n.id for n in GRAPH.nodes)
    for mode, total in GRAPH.totals.power_w.items():
        assert abs(float(np.sum(node_power(GRAPH, mode, names))) - total) < 1e-6
    assert not np.any(node_power(GRAPH, "off", names))
    jetson = node_power(GRAPH, "imaging", ("jetson", "space"))
    assert jetson.tolist() == [25.0, 0.0]


def test_sunlit_share_is_one_minus_the_eclipse_fraction() -> None:
    """Over a fine grid the sunlit share is ``1 - eclipse_fraction`` to the grid step; at
    beta 75 (no eclipse at 410 km) the orbit is sunlit throughout."""
    n = 100000
    for beta in (0.0, 45.0):
        t, period, _, _ = sun_directions(beta, 410000.0, 360)
        grid = np.arange(n) * period / n
        share = float(np.mean(sunlit_at(beta, 410000.0, period, grid)))
        assert abs(share - (1.0 - eclipse_fraction(beta, 410000.0))) < 2.0 / n
    t, period, _, _ = sun_directions(75.0, 410000.0, 360)
    assert bool(np.all(sunlit_at(75.0, 410000.0, period, t)))


def test_sunlit_matches_the_kept_grid() -> None:
    """sunlit_at repeats the umbra test of env.sun_directions."""
    t, period, _, sunlit = sun_directions(10.0, 410000.0, 360)
    assert np.array_equal(sunlit_at(10.0, 410000.0, period, t), sunlit)

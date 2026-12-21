"""Node ``at_m`` and bolt nodes in the resolved records (site frame, written only when
set), and ``diff`` step 1 on fasteners and joints."""

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from tcs.geometry.place import place, site_point
from tcs.inputs.env_schema import Environment
from tcs.inputs.fmt import format_json
from tcs.inputs.load import environment_from_text, graph_from_text
from tcs.inputs.load_json import parse_json
from tcs.resolve.diff import ChangeKind
from tcs.resolve.diff_records import compare_records
from tcs.resolve.records import node_records
from tcs.resolve.resolved import Checks, FileRef, Resolved, resolved_json
from tests.inputs.test_joints import GRAPH

ROOT = Path(__file__).resolve().parents[2]
ENV: dict[str, Any] = {
    "schema": "tcs-env/1", "name": "e", "description": "d", "frame": "f",
    "attitude": {"kind": "station"}, "placement": {"origin_m": [0.0, 0.0, 1.0]},
    "finishes": {}, "nodes": [], "conductors": [], "sky": [],
}  # fmt: skip


def _env() -> Environment:
    """The environment ``e``: no nodes, the payload 1 m up."""
    env = environment_from_text(format_json(ENV), "e.json").value
    assert env is not None
    return env


def _at(pose: str) -> dict[str, tuple[float, float, float] | None]:
    """``at_m`` of every resolved node of the joint graph in a pose."""
    graph = graph_from_text(format_json(copy.deepcopy(GRAPH)), "jg.json").value
    assert graph is not None
    env = _env()
    return {n.id: n.at_m for n in node_records(graph, env, place(graph, env, pose))}


def test_at_m_moves_with_the_group_and_the_placement() -> None:
    """Pose q turns group ``arm`` 90 deg about +z: the plate's point and the bolts in that
    group turn, the port's bolt does not; the placement lifts all by 1 m."""
    plain, turned = _at("p"), _at("q")
    assert plain["port"] is None
    assert plain["plate"] == pytest.approx((0.1, 0.0, 1.0), abs=1e-12)
    assert turned["plate"] == pytest.approx((0.0, 0.1, 1.0), abs=1e-12)
    assert turned["kp_1"] == pytest.approx((-0.01, 0.01, 1.0), abs=1e-12)
    assert turned["kp_3"] == plain["kp_3"] == pytest.approx((0.05, 0.09, 0.99), abs=1e-12)


def test_site_point_raises_for_an_unknown_pose() -> None:
    """``site_point`` of a pose the graph lacks is a ValueError."""
    graph = graph_from_text(format_json(copy.deepcopy(GRAPH)), "jg.json").value
    assert graph is not None
    with pytest.raises(ValueError, match="pose 'x'"):
        site_point(graph, _env(), "x", "plate", (0.0, 0.0, 0.0))


def test_at_m_written_only_when_set() -> None:
    """The resolved text has ``at_m`` (after ``group``) on the nodes that have it only."""
    graph = graph_from_text(format_json(copy.deepcopy(GRAPH)), "jg.json").value
    assert graph is not None
    env = _env()
    nodes = tuple(node_records(graph, env, place(graph, env, "q")))
    res = Resolved(
        FileRef("jg", "0" * 64), FileRef("e", "1" * 64), "q", {}, {}, {}, nodes, (), (), (),
        (), (), Checks(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    )  # fmt: skip
    data = json.loads(resolved_json(res))
    by_id = {n["id"]: n for n in data["nodes"]}
    assert "at_m" not in by_id["port"]
    assert list(by_id["plate"])[:5] == ["id", "kind", "origin", "group", "at_m"]
    assert by_id["plate"]["at_m"] == [0.0, 0.1, 1.0]
    assert by_id["kp_2"]["label"] == "kp bolt 2" and by_id["kp_2"]["mass_kg"] == 0.002


def _raw() -> dict[str, Any]:
    """The joint graph as parsed JSON."""
    value, error = parse_json(format_json(copy.deepcopy(GRAPH)))
    assert error is None and isinstance(value, dict)
    return value


def test_diff_reports_a_changed_joint() -> None:
    """A moved bolt and a changed head part are fields of the joint; a changed fastener
    mass is an item of ``fasteners``; nothing shows as nodes or conductors."""
    a, b = _raw(), _raw()
    joint = b["joints"][0]
    joint["bolts"][1]["at_m"] = [0.08, 0.01, 0.0]
    joint["head"][0]["g_w_per_k"] = 0.6
    b["fasteners"]["m4"]["mass_kg"] = 0.0025
    groups = {g.title: g for g in compare_records(a, b)}
    assert [t for t, g in groups.items() if g.items] == ["fasteners", "joints"]
    (item,) = groups["joints"].items
    assert item.kind is ChangeKind.CHANGED and item.item == "kp"
    assert [(f.name, f.a, f.b) for f in item.fields] == [
        ("head[0].g_w_per_k", "0.5", "0.6"),
        ("bolts[1].at_m", "[0.09, 0.01, 0.0]", "[0.08, 0.01, 0.0]"),
    ]
    assert groups["fasteners"].items[0].item == "m4"
    del b["joints"]
    removed = {g.title: g for g in compare_records(a, b)}["joints"].items
    assert [(i.kind, i.item) for i in removed] == [(ChangeKind.REMOVED, "kp")]


def test_diff_of_a_graph_without_joints_has_no_joint_groups() -> None:
    """Graphs without ``fasteners`` and ``joints`` give the groups they gave before."""
    base, _ = parse_json((ROOT / "graphs" / "baseline.json").read_text(encoding="utf-8"))
    titles = [g.title for g in compare_records(base, base)]
    assert "joints" not in titles and "fasteners" not in titles
    assert titles[-1] == "conductor parts"

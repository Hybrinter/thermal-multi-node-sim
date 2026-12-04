"""The written triangle (``"shape": "tri"``): reading, fmt, derived values, rules G1 and
G2 with the path the author wrote, placement as a payload and as a near surface, the
resolved record and the cache key."""

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tcs.geometry.cache import GeometrySettings, canonical_text, geometry_key
from tcs.geometry.checks import shape_g1, static_checks
from tcs.geometry.place import SurfaceKind, kernel_shape, place
from tcs.geometry.shapes import ShapeKind as KernelKind
from tcs.geometry.shapes import Surface, make_rect, make_tri
from tcs.geometry.trace import TraceSettings
from tcs.inputs.derive import shape_area_m2, shape_bounds_m
from tcs.inputs.env_schema import Environment
from tcs.inputs.fmt import format_json, format_text, is_canonical
from tcs.inputs.graph_schema import Graph
from tcs.inputs.load import environment_from_text, graph_from_text
from tcs.inputs.load_graph import read_surface
from tcs.inputs.load_reader import Sink
from tcs.inputs.shape_schema import ShapeKind, Triangle
from tcs.report.html_view_data import written_shape
from tcs.resolve.records import shape_record, shape_word, surface_geometry
from tests.geometry.serial import trace_of

ROOT = Path(__file__).resolve().parents[2]
RAW_GRAPH: dict[str, Any] = json.loads((ROOT / "graphs" / "baseline.json").read_text("utf-8"))
RAW_ENV: dict[str, Any] = json.loads(
    (ROOT / "environments" / "on_facility.json").read_text("utf-8")
)
POSES = ("operating", "stowed")
TRI: dict[str, Any] = {"id": "t", "shape": "tri", "corner_m": [0, 0, 0],
                       "edge_u_m": [0.2, 0, 0], "edge_v_m": [0.05, 0.1, 0],
                       "finish": "f"}  # fmt: skip


def _load(graph_raw: dict[str, Any], env_raw: dict[str, Any]) -> tuple[Graph, Environment]:
    """Load raw example JSON through fmt, as the files are read."""
    graph = graph_from_text(format_json(graph_raw), "baseline.json").value
    env = environment_from_text(format_json(env_raw), "on_facility.json").value
    assert graph is not None and env is not None
    return graph, env


def _node(raw: dict[str, Any], node: str) -> dict[str, Any]:
    """A node record of a raw file."""
    out: dict[str, Any] = next(x for x in raw["nodes"] if x["id"] == node)
    return out


def _surface(raw: dict[str, Any], node: str, sid: str) -> dict[str, Any]:
    """A surface record of a raw file."""
    out: dict[str, Any] = next(s for s in _node(raw, node)["surfaces"] if s["id"] == sid)
    return out


def _tri_rec(
    sid: str, c: list[float], u: list[float], v: list[float], **extra: object
) -> dict[str, Any]:
    """A written triangle surface."""
    rec: dict[str, Any] = {"id": sid, "shape": "tri", "corner_m": c, "edge_u_m": u, "edge_v_m": v}
    rec.update({"finish": "silver_teflon_10mil", "tag": "ASSUMED", **extra})
    return rec


# ---------- reading and fmt ----------


def test_read_a_triangle() -> None:
    """``"shape": "tri"`` reads as a Triangle with the three vectors as written."""
    sink = Sink("g.json")
    s = read_surface(sink, TRI, "s")
    assert sink.findings == []
    assert isinstance(s.shape, Triangle) and s.shape.kind is ShapeKind.TRIANGLE
    assert s.shape.edge_v_m == (0.05, 0.1, 0.0)


def test_triangle_keys_follow_form() -> None:
    """A triangle does not take a radius; a missing edge is reported at its path."""
    sink = Sink("g.json")
    read_surface(sink, {**TRI, "radius_m": 0.1}, "s")
    assert [f.obj for f in sink.findings] == ["g.json:s.radius_m"]
    sink = Sink("g.json")
    read_surface(sink, {k: v for k, v in TRI.items() if k != "edge_v_m"}, "s")
    assert [(f.rule, f.obj) for f in sink.findings] == [("S2", "g.json:s.edge_v_m")]


def test_unknown_shape_word_names_tri() -> None:
    """An unknown shape word is S2 and the message lists the five forms."""
    sink = Sink("g.json")
    read_surface(sink, {**TRI, "shape": "triangle"}, "s")
    shape = [f for f in sink.findings if f.obj == "g.json:s.shape"]
    assert len(shape) == 1 and shape[0].rule == "S2" and "'tri'" in shape[0].message


def test_fmt_round_trip() -> None:
    """A graph with a triangle formats canonically and losslessly."""
    g = copy.deepcopy(RAW_GRAPH)
    _node(g, "kick_stbd_rest")["surfaces"].append(
        _tri_rec("stbd_tri", [0.3, -0.05, 0.0], [0.0, 0.1, 0.0], [0.0, 0.03, 0.1])
    )
    text = format_text(json.dumps(g))
    assert is_canonical(text) and format_text(text) == text
    assert json.loads(text) == g
    line = next(x for x in text.splitlines() if '"stbd_tri"' in x)
    assert '"shape": "tri", "corner_m": [0.3, -0.05, 0.0]' in line


def test_area_and_bounds() -> None:
    """Area is half |u x v|; the box spans the three vertices."""
    t = Triangle((1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (-0.5, 1.0, 3.0))
    cx = (0.0 * 3.0 - 0.0 * 1.0, 0.0 * -0.5 - 2.0 * 3.0, 2.0 * 1.0 - 0.0 * -0.5)
    assert shape_area_m2(t) == pytest.approx(0.5 * math.sqrt(sum(c * c for c in cx)))
    assert shape_bounds_m(t) == ((0.5, 0.0, 0.0), (3.0, 1.0, 3.0))


# ---------- rules G1 and G2 ----------


@pytest.mark.parametrize(
    ("u", "v", "word"),
    [
        ((0.1, 0.0, 0.0), (0.0, 0.0, 0.0), "non-zero"),
        ((0.1, 0.0, 0.0), (-0.3, 0.0, 0.0), "parallel"),
        ((0.1, 0.0, 0.0), (0.2, 1e-9, 0.0), "parallel"),
        ((math.nan, 0.0, 0.0), (0.0, 0.1, 0.0), "finite"),
        ((0.1, 0.0, 0.0), (0.0, math.inf, 0.0), "finite"),
    ],
)
def test_g1_degenerate_triangle(u: tuple[float, ...], v: tuple[float, ...], word: str) -> None:
    """A zero edge, parallel edges or a non-finite number fail G1."""
    problem = shape_g1(Triangle((0.0, 0.0, 0.0), (u[0], u[1], u[2]), (v[0], v[1], v[2])))
    assert problem is not None and word in problem


def test_g1_finding_names_the_written_surface() -> None:
    """A degenerate triangle in the graph is one G1 ERROR at its surface."""
    g = copy.deepcopy(RAW_GRAPH)
    surfs = _node(g, "kick_stbd_rest")["surfaces"]
    surfs.append(_tri_rec("flat_tri", [0.3, 0, 0], [0.1, 0, 0], [0.2, 0, 0]))
    graph, env = _load(g, RAW_ENV)
    found = static_checks(graph, env, POSES)
    assert [(f.rule, f.obj) for f in found] == [
        ("G1", "baseline.json:nodes[kick_stbd_rest].surfaces[flat_tri]")
    ]
    assert "parallel" in found[0].message


def test_g2_triangle_as_a_hole() -> None:
    """A triangle named in ``masked_by`` is G2 on the masked surface."""
    g = copy.deepcopy(RAW_GRAPH)
    y = 0.068625
    _node(g, "kick_stbd_rest")["surfaces"].append(
        _tri_rec("stbd_tri", [0.0, y, 0.15], [0.03, 0.0, 0.0], [0.0, 0.0, 0.03])
    )
    _surface(g, "kick_stbd_rest", "stbd_outer")["masked_by"].append("stbd_tri")
    graph, env = _load(g, RAW_ENV)
    found = static_checks(graph, env, POSES)
    assert {f.rule for f in found} == {"G2"} and len(found) == 1
    assert found[0].obj == "baseline.json:nodes[kick_stbd_rest].surfaces[stbd_outer]"
    assert "'stbd_tri' is a triangle" in found[0].message


def _holed(center: list[float]) -> dict[str, Any]:
    """The example with a triangle plate (facing +x) that has a disc plug as a hole."""
    g = copy.deepcopy(RAW_GRAPH)
    plate = _tri_rec("tri_plate", [0.3, -0.05, 0.0], [0, 0.1, 0], [0, 0, 0.1],
                     masked_by=["tri_plug"])  # fmt: skip
    plug = {"id": "tri_plug", "shape": "disc", "center_m": center, "normal": "-x",
            "radius_m": 0.01, "finish": "silver_teflon_10mil", "tag": "ASSUMED"}  # fmt: skip
    _node(g, "kick_stbd_rest")["surfaces"] += [plate, plug]
    return g


def test_hole_in_a_triangle() -> None:
    """A disc inside a triangle is a valid hole: no finding; the placed triangle carries
    it and the resolved record lists it."""
    graph, env = _load(_holed([0.3, -0.02, 0.02]), RAW_ENV)
    assert static_checks(graph, env, POSES) == []
    placed = place(graph, env, "stowed")
    s = placed.surfaces[placed.index("tri_plate")].surface
    assert s.shape.kind is KernelKind.TRI and len(s.holes) == 1
    rec = surface_geometry(s)
    assert rec["shape"] == "tri" and isinstance(rec["holes"], list)
    assert [h["shape"] for h in rec["holes"] if isinstance(h, dict)] == ["disc"]


def test_hole_outside_a_triangle_is_g2() -> None:
    """A disc beyond the long edge of the triangle is G2."""
    graph, env = _load(_holed([0.3, 0.04, 0.04]), RAW_ENV)
    found = static_checks(graph, env, POSES)
    assert {f.rule for f in found} == {"G2"}
    assert found[0].obj == "baseline.json:nodes[kick_stbd_rest].surfaces[tri_plate]"


# ---------- placement, records, cache ----------


def test_kernel_shape_and_poses() -> None:
    """The kernel triangle keeps the written vectors; a pose turns it with its node."""
    t = kernel_shape(Triangle((0.1, 0.2, 0.3), (0.2, 0.0, 0.0), (0.0, 0.1, 0.1)))
    assert t.kind is KernelKind.TRI and np.allclose(t.edge_v, [0, 0.1, 0.1])
    g = copy.deepcopy(RAW_GRAPH)
    _node(g, "swir_camera")["surfaces"].append(
        _tri_rec("cam_tri", [0.0, 0.0, 0.3], [0.02, 0, 0], [0, 0.02, 0])
    )
    graph, env = _load(g, RAW_ENV)
    a = place(graph, env, "operating").surfaces
    b = place(graph, env, "stowed").surfaces
    ia = next(i for i, p in enumerate(a) if p.surface.id == "cam_tri")
    ta, tb = a[ia].surface.shape, b[ia].surface.shape
    assert ta.kind is KernelKind.TRI and tb.kind is KernelKind.TRI
    assert abs(float(ta.edge_u @ tb.edge_u)) < 1e-12  # turned 90 deg about y with its group
    assert np.isclose(np.linalg.norm(tb.edge_u), 0.02) and np.allclose(ta.edge_v, tb.edge_v)


def test_resolved_record_and_view_record() -> None:
    """The resolved record is ``shape: tri`` with the placed vectors at 1e-9 m; the page
    record keeps the written form."""
    t = make_tri(np.array([1.0, 2.0, 3.0]), np.array([0.5, 0, 0]), np.array([0, 0.25, 0.1]))
    assert shape_word(t) == "tri"
    want = {"shape": "tri", "corner_m": [1.0, 2.0, 3.0], "edge_u_m": [0.5, 0.0, 0.0],
            "edge_v_m": [0.0, 0.25, 0.1]}  # fmt: skip
    assert shape_record(t) == want
    w = written_shape(Triangle((1.0, 2.0, 3.0), (0.5, 0.0, 0.0), (0.0, 0.25, 0.1)))
    assert w["form"] == "tri" and w["edge_v_m"] == [0.0, 0.25, 0.1]


def test_cache_key_of_a_triangle() -> None:
    """A triangle has its own text; it differs from the rectangle on the same vectors and
    moves with a vertex."""
    c, u, v = np.zeros(3), np.array([0.1, 0, 0]), np.array([0, 0.2, 0])
    settings = GeometrySettings(1000, 1, 100)
    tri = (Surface("s", make_tri(c, u, v)),)
    text = canonical_text(tri, settings)
    assert "TRI;0,0,0;100000000,0,0;0,200000000,0" in text
    assert geometry_key(tri, settings) != geometry_key(
        (Surface("s", make_rect(c, u, v)),), settings
    )
    moved = (Surface("s", make_tri(c, u, v + np.array([1e-6, 0, 0]))),)
    assert geometry_key(tri, settings) != geometry_key(moved, settings)


# ---------- a triangle as an environment near surface ----------


def _split_underside(env_raw: dict[str, Any], exchange: bool) -> dict[str, Any]:
    """The environment with ``facility_underside`` written as two triangles."""
    e = copy.deepcopy(env_raw)
    node = _node(e, "neighbours")
    old = _surface(e, "neighbours", "facility_underside")
    (x0, x1), (y0, y1), z = old["x_m"], old["y_m"], old["z_m"]
    keep = {k: old[k] for k in ("finish", "tag") if k in old}
    a = {"id": "under_a", "shape": "tri", "corner_m": [x0, y0, z], "edge_u_m": [x1 - x0, 0, 0],
         "edge_v_m": [0, y1 - y0, 0], **keep}  # fmt: skip
    b = {"id": "under_b", "shape": "tri", "corner_m": [x1, y1, z], "edge_u_m": [x0 - x1, 0, 0],
         "edge_v_m": [0, y0 - y1, 0], **keep}  # fmt: skip
    node["surfaces"] = [a, b]
    if exchange:
        node["near_exchange"] = True
    return e


def test_near_triangles_add_to_the_rectangle() -> None:
    """Two near triangles that tile the facility underside: no static finding, placed as
    near triangles, and in every payload row their columns add to the rectangle's."""
    graph, env = _load(RAW_GRAPH, RAW_ENV)
    graph2, env2 = _load(RAW_GRAPH, _split_underside(RAW_ENV, False))
    assert static_checks(graph2, env2, POSES) == []
    p1, p2 = place(graph, env, "operating"), place(graph2, env2, "operating")
    ia, ib = p2.index("under_a"), p2.index("under_b")
    assert p2.surfaces[ia].kind is SurfaceKind.NEAR and p2.surfaces[ia].surface.receive_only
    assert p2.surfaces[ia].surface.shape.kind is KernelKind.TRI
    settings = TraceSettings(rays_per_surface=4000, seed=3)
    r1, r2 = trace_of(p1.kernel(), settings), trace_of(p2.kernel(), settings)
    i_rect = p1.index("facility_underside")
    payload = [i for i, p in enumerate(p1.surfaces) if p.kind is SurfaceKind.PAYLOAD]
    assert payload == [i for i, p in enumerate(p2.surfaces) if p.kind is SurfaceKind.PAYLOAD]
    split = r2.raw[payload, ia] + r2.raw[payload, ib]
    assert np.allclose(split, r1.raw[payload, i_rect], rtol=0.0, atol=1e-12)
    assert float(split.max()) > 0.0


def test_near_exchange_triangles_trace_their_rows() -> None:
    """With ``near_exchange`` the near triangles emit; their rows close."""
    graph, env = _load(RAW_GRAPH, _split_underside(RAW_ENV, True))
    placed = place(graph, env, "operating")
    ia = placed.index("under_a")
    assert not placed.surfaces[ia].surface.receive_only
    r = trace_of(placed.kernel(), TraceSettings(rays_per_surface=4000, seed=3))
    assert r.raw[ia].sum() + r.back_hit[ia] == pytest.approx(1.0)  # back hits are not in raw
    assert r.final[ia].sum() == pytest.approx(1.0)
    assert r.row_sum_error < 1e-9 and r.reciprocity_error < 1e-9

"""Tests of the triangle shape in the geometry core: the numpy reference against closed
forms and against rectangles it tiles, the compiled kernels against numpy on the shared
diagonal, vertices and outer edges, sampling, map points, holes, overlap and the map
against the trace (rule G7).

Tolerances of Monte Carlo values are 5 standard errors, ``5 sqrt(F (1 - F) / n)``.
"""

import math

import numpy as np
import pytest

from tcs import accel
from tcs.geometry import kernels
from tcs.geometry.cache import GeometrySettings
from tcs.geometry.checks import sky_agreement
from tcs.geometry.holes import hole_problem, inside_flat
from tcs.geometry.overlap import corner_points, grid_points, overlap_area
from tcs.geometry.packed import KIND_TRI, pack_scene
from tcs.geometry.place import PlacedGeometry, PlacedSurface, SurfaceKind
from tcs.geometry.raycast import build_scene, cast
from tcs.geometry.sampling import (
    flux_facets,
    sample_starts,
    sample_uniform,
    tri_cells,
    visibility_points,
)
from tcs.geometry.shapes import (
    Surface,
    Tri,
    make_disc,
    make_rect,
    make_tri,
    shape_area,
    shape_center,
    shape_normal,
    shape_problem,
    shape_size,
    surface_area,
)
from tcs.geometry.trace import TraceSettings
from tcs.geometry.transform import rotation_about_axis, transform_surface
from tcs.geometry.visibility import DirectionLookup, emitter_corners, map_escaped_fraction
from tcs.radiation import parallel_rect_view_factor
from tests.geometry import ray_scenes
from tests.geometry.serial import geometry_of, trace_of, visibility_of

N = 50_000
SET = TraceSettings(rays_per_surface=N, seed=17)
Z = np.array([0.0, 0.0, 1.0])
NEEDS_NUMBA = pytest.mark.skipif(
    not accel.numba_available(), reason=f"Numba is not available: {accel.fallback_reason()}"
)


def _tol(f: float, n: int = N) -> float:
    """Five Monte Carlo standard errors."""
    return 5.0 * math.sqrt(max(f * (1.0 - f), 1e-12) / n)


def _tri(c: tuple[float, ...], u: tuple[float, ...], v: tuple[float, ...]) -> Tri:
    """Triangle from tuples."""
    return make_tri(np.array(c, dtype=float), np.array(u, dtype=float), np.array(v, dtype=float))


def _fan(p: tuple[float, float]) -> tuple[Surface, ...]:
    """Four triangles from the point p of the unit square to its sides, facing +z; with p
    near an edge they are obtuse and their edges are not perpendicular."""
    corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    out = []
    for k in range(4):
        a, b = corners[k], corners[(k + 1) % 4]
        u = (a[0] - p[0], a[1] - p[1], 0.0)
        v = (b[0] - p[0], b[1] - p[1], 0.0)
        out.append(Surface(f"f{k}", _tri((p[0], p[1], 0.0), u, v)))
    return tuple(out)


def _target() -> Surface:
    """Unit square 0.5 above the unit square, facing down."""
    return Surface("tgt", make_rect(np.array([0, 0, 0.5]), np.array([0, 1.0, 0]), np.eye(3)[0]))


def _square() -> Surface:
    """Unit square at z = 0, facing up."""
    return Surface("sq", make_rect(np.zeros(3), np.eye(3)[0], np.eye(3)[1]))


def _diagonal_pair() -> tuple[Surface, ...]:
    """Two triangles tiling the unit square across the diagonal from (1, 0) to (0, 1)."""
    return (
        Surface("t_lo", _tri((0, 0, 0), (1, 0, 0), (0, 1, 0))),
        Surface("t_hi", _tri((1, 1, 0), (-1, 0, 0), (0, -1, 0))),
    )


def _tetrahedron() -> tuple[Surface, ...]:
    """The four inward faces of the tetrahedron (0, 0, 0), e_x, e_y, e_z."""
    return (
        Surface("abc", _tri((0, 0, 0), (1, 0, 0), (0, 1, 0))),
        Surface("abd", _tri((0, 0, 0), (0, 0, 1), (1, 0, 0))),
        Surface("acd", _tri((0, 0, 0), (0, 1, 0), (0, 0, 1))),
        Surface("bcd", _tri((1, 0, 0), (-1, 0, 1), (-1, 1, 0))),
    )


def _turned(surfs: tuple[Surface, ...]) -> tuple[Surface, ...]:
    """The scene turned about a skew axis and moved."""
    rot = rotation_about_axis(np.array([0.3, -1.0, 0.8]), 1.9)
    return tuple(transform_surface(s, rot, np.array([2.0, -3.0, 0.7])) for s in surfs)


# ---------- the shape ----------


def test_shape_conventions() -> None:
    """Normal along u x v (unit), area |u x v| / 2, centroid, longest side; skew edges."""
    t = _tri((1, 2, 3), (2, 0, 0), (1.5, 1, 0))
    assert np.allclose(shape_normal(t), Z)
    assert shape_area(t) == pytest.approx(1.0)
    assert np.allclose(shape_center(t), [1 + 3.5 / 3, 2 + 1 / 3, 3])
    assert shape_size(t) == pytest.approx(2.0)
    flipped = _tri((1, 2, 3), (1.5, 1, 0), (2, 0, 0))
    assert np.allclose(shape_normal(flipped), -Z)


@pytest.mark.parametrize(
    ("u", "v", "word"),
    [
        ((1, 0, 0), (0, 0, 0), "non-zero"),
        ((1, 0, 0), (2, 0, 0), "parallel"),
        ((1, 0, 0), (1, 1e-8, 0), "parallel"),
        ((1, 0, math.nan), (0, 1, 0), "finite"),
        ((1, 0, 0), (0, math.inf, 0), "finite"),
    ],
)
def test_degenerate_triangles_are_refused(
    u: tuple[float, ...], v: tuple[float, ...], word: str
) -> None:
    """A zero edge, (nearly) parallel edges and non-finite numbers raise ValueError."""
    with pytest.raises(ValueError, match=word):
        _tri((0, 0, 0), u, v)


def test_inside_test_and_strict_inside() -> None:
    """Vertices and edges are inside (with slack), not strictly inside; outside is out."""
    t = _tri((0, 0, 0), (2, 0, 0), (0.5, 1, 0))
    pts = np.array(
        [[0, 0, 0], [2, 0, 0], [0.5, 1, 0], [1, 0, 0], [1.25, 0.5, 0], [0.8, 0.3, 0],
         [2.01, 0, 0], [1.3, 0.5, 0], [-0.01, 0, 0]],
        dtype=float,
    )  # fmt: skip
    assert inside_flat(t, pts, strict=False).tolist() == [True] * 6 + [False] * 3
    assert inside_flat(t, pts, strict=True).tolist() == [False] * 5 + [True] + [False] * 3


# ---------- sampling and map points ----------


def test_sample_uniform_fold() -> None:
    """``(r0, r1)`` with ``r0 + r1 > 1`` maps to ``(1 - r0, 1 - r1)``; points lie in the
    triangle; the mean is the centroid; normals are the unit u x v."""
    t = _tri((0.5, -1, 2), (0.0, 2.0, 0.0), (1.0, 0.5, 0.0))
    p, n = sample_uniform(t, np.array([[0.7, 0.6], [0.2, 0.3]]))
    assert np.allclose(p[0], t.corner + 0.3 * t.edge_u + 0.4 * t.edge_v)
    assert np.allclose(p[1], t.corner + 0.2 * t.edge_u + 0.3 * t.edge_v)
    assert np.allclose(n, shape_normal(t))
    r = np.random.default_rng(5).random((200_000, 2))
    p, _ = sample_uniform(t, r)
    assert np.all(inside_flat(t, p, strict=False))
    assert np.allclose(p.mean(axis=0), shape_center(t), atol=5e-3)


def test_starts_skip_a_hole_in_a_triangle() -> None:
    """Ray starts of a triangle with a disc hole avoid the hole."""
    t = _tri((0, 0, 0), (1, 0, 0), (0, 1, 0))
    hole = make_disc(np.array([0.25, 0.25, 0.0]), Z, 0.1)
    p, _ = sample_starts(Surface("t", t, holes=(hole,)), 5000, np.random.default_rng(1))
    assert np.all(np.linalg.norm(p - hole.center, axis=1) > 0.1 - 1e-12)


@pytest.mark.parametrize("n", [1, 2, 6, 12])
def test_tri_cells_are_centroids_of_congruent_cells(n: int) -> None:
    """n^2 points, strictly inside, mean at the centroid, no point repeated."""
    a, b = tri_cells(n)
    assert a.shape == (n * n,) and b.shape == (n * n,)
    assert np.all((a > 0) & (b > 0) & (a + b < 1))
    assert a.mean() == pytest.approx(1 / 3) and b.mean() == pytest.approx(1 / 3)
    assert len({(round(x, 12), round(y, 12)) for x, y in zip(a, b, strict=True)}) == n * n


def test_visibility_points_and_facets_of_a_triangle() -> None:
    """36 k^2 points, one facet with the triangle normal; the corners are the vertices."""
    t = _tri((0, 0, 0), (1, 0, 0), (0.3, 0.8, 0.2))
    s = Surface("t", t)
    for k in (1, 2):
        pts = visibility_points(s, k)
        assert pts.points.shape == (36 * k * k, 3)
        assert np.all(inside_flat(t, pts.points, strict=True))
        assert np.allclose(pts.points.mean(axis=0), shape_center(t))
    normals, shares = flux_facets(s)
    assert np.allclose(normals, shape_normal(t)[None, :]) and np.allclose(shares, [1.0])
    c = emitter_corners(s)
    assert np.allclose(c, [t.corner, t.corner + t.edge_u, t.corner + t.edge_v])


def test_map_of_a_shadowed_triangle(kernel: str) -> None:
    """A plate over the part x < 0.5 of a triangle: toward the zenith a quarter of the
    triangle sees out (the map points give exactly 9 of 36)."""
    t = Surface("t", _tri((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    lid = Surface("lid", make_rect(np.array([-0.5, -0.5, 0.5]), np.eye(3)[1] * 2, np.eye(3)[0]))
    vm = visibility_of((t, lid), 2000)
    zenith = int(DirectionLookup(vm.directions).nearest(Z[None, :])[0])
    assert vm.vis[0, zenith] == pytest.approx(0.25)


# ---------- numpy reference against closed forms ----------


@pytest.mark.parametrize("tiles", ["diagonal", "fan"])
def test_tiles_add_to_the_rectangle(kernel: str, tiles: str) -> None:
    """Triangles tiling the square: in the row of the facing plate their columns add, ray
    for ray, to the column of the square; the square's factor is the closed form."""
    parts = _diagonal_pair() if tiles == "diagonal" else _fan((0.45, 0.08))
    whole = trace_of((_target(), _square()), SET)
    split = trace_of((_target(), *parts), SET)
    n_t = len(parts)
    assert split.raw[0, 1 : 1 + n_t].sum() == pytest.approx(whole.raw[0, 1], abs=1e-12)
    assert split.raw[0, -1] == pytest.approx(whole.raw[0, -1], abs=1e-12)
    f = parallel_rect_view_factor(1.0, 1.0, 0.5)
    assert abs(whole.raw[0, 1] - f) < _tol(f)
    area = sum(surface_area(p) for p in parts)
    assert area == pytest.approx(1.0)
    back = sum(surface_area(p) * split.raw[1 + k, 0] for k, p in enumerate(parts))
    assert abs(back - f) < 2 * _tol(f)


def test_tiles_add_in_a_turned_pose(kernel: str) -> None:
    """The fan and the square turned and moved: the columns still add."""
    whole = trace_of(_turned((_target(), _square())), SET)
    split = trace_of(_turned((_target(), *_fan((0.3, 0.6)))), SET)
    assert split.raw[0, 1:5].sum() == pytest.approx(whole.raw[0, 1], abs=1e-12)


def test_tetrahedron_rows_close_and_are_reciprocal(kernel: str) -> None:
    """Inside a closed tetrahedron no ray escapes or strikes a back; reciprocity holds
    between triangles to Monte Carlo accuracy (raw) and exactly after the closure."""
    surfs = _tetrahedron()
    r = trace_of(surfs, SET)
    assert np.all(r.raw[:, -1] == 0.0) and np.all(r.back_hit == 0.0)
    assert np.allclose(r.raw.sum(axis=1), 1.0, atol=1e-12)
    areas = np.array([surface_area(s) for s in surfs])
    for i in range(4):
        for j in range(4):
            if i != j:
                f = r.raw[i, j]
                assert abs(areas[i] * f - areas[j] * r.raw[j, i]) < 2 * areas[i] * _tol(f)
    assert r.row_sum_error < 1e-12 and r.reciprocity_error < 1e-12


def test_triangle_and_rectangle_reciprocity(kernel: str) -> None:
    """A skew triangle above a plate: A_t F_tp = A_p F_pt to Monte Carlo accuracy."""
    plate = _square()
    skew = Surface("skew", _tri((0.2, 0.1, 0.6), (0.3, 0.7, 0.1), (0.9, -0.05, 0.2)))
    assert shape_normal(skew.shape)[2] < 0
    r = trace_of((plate, skew), SET)
    a_p, a_t = surface_area(plate), surface_area(skew)
    f_pt, f_tp = r.raw[0, 1], r.raw[1, 0]
    assert abs(a_p * f_pt - a_t * f_tp) < 2 * a_p * _tol(f_pt)


def test_triangle_hole_lets_rays_through() -> None:
    """A ray through a disc hole of a triangle misses it; beside the hole it strikes it."""
    surfs = ray_scenes.tri_tiles()
    scene = build_scene(surfs)
    p = np.array([[0.7, 0.7, 0.4], [0.5, 0.9, 0.4]])
    d = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    hit, front = cast(scene, p, d, -1)
    assert hit.tolist() == [-1, 1] and bool(front[1])


def test_shared_diagonal_neither_leaks_nor_double_counts() -> None:
    """Rays onto the shared diagonal, the vertices and the outer edges strike a tile (the
    lower index on the diagonal); rays just outside miss."""
    surfs = _diagonal_pair()
    scene = build_scene(surfs)
    xy = [(0.5, 0.5), (0.25, 0.75), (0.1, 0.9), (1, 0), (0, 1), (0, 0), (1, 1), (0.5, 0), (1, 0.5)]
    p = np.array([(x, y, 0.3) for x, y in xy] + [(1.0 + 1e-9, 0.5, 0.3), (0.5, -1e-9, 0.3)])
    d = np.tile([0.0, 0.0, -1.0], (p.shape[0], 1))
    hit, _ = cast(scene, p, d, -1)
    assert hit.tolist() == [0, 0, 0, 0, 0, 0, 1, 0, 1, -1, -1]


# ---------- compiled kernels against numpy ----------


def _cast_with_stats(
    surfs: tuple[Surface, ...], p: np.ndarray, d: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``kernels.cast_rays`` with the kernel's stats (rays redone on the exact path)."""
    packed = pack_scene(build_scene(surfs))
    m, n_s = p.shape[0], len(surfs)
    hit = np.full(m, -1, dtype=np.int64)
    front = np.zeros(m, dtype=np.bool_)
    key = np.zeros(m)
    stats = np.zeros(2, dtype=np.int64)
    no_dirs, no_uni = np.zeros((0, 3)), np.zeros((0, 2))
    pts = np.ascontiguousarray(p, dtype=np.float64)
    kernels.trace_rays(
        pts, pts, no_dirs, no_uni, np.zeros((m, 2)), np.ascontiguousarray(d, dtype=np.float64),
        np.arange(n_s, dtype=np.int64), -1,
        packed.kind, packed.first, packed.vec, packed.hi, packed.lo, packed.sc,
        packed.self_hit, packed.inner, packed.hole_start, packed.hole_kind,
        packed.hole_vec, packed.hole_hi, packed.hole_lo, packed.hole_sc, packed.t_min,
        np.zeros(n_s + 1, dtype=np.int64), np.zeros(n_s, dtype=np.int64),
        hit, front, key, no_dirs, stats,
    )  # fmt: skip
    return hit, front, stats


def test_packed_kind_and_reciprocal_basis() -> None:
    """A triangle packs as KIND_TRI with its normal and the reciprocal basis of u, v."""
    surfs = ray_scenes.tri_tiles()
    packed = pack_scene(build_scene(surfs))
    assert packed.kind.tolist() == [KIND_TRI, KIND_TRI, 0, KIND_TRI, KIND_TRI]
    t = surfs[3].shape
    assert isinstance(t, Tri)
    scene = build_scene(surfs)
    k = int(np.flatnonzero(scene.tri_idx == 3)[0])
    us, vs = scene.tri_us[k], scene.tri_vs[k]
    assert np.allclose([us @ t.edge_u, us @ t.edge_v, vs @ t.edge_u, vs @ t.edge_v], [1, 0, 0, 1])


@NEEDS_NUMBA
def test_edge_rays_use_the_exact_path_and_equal_numpy() -> None:
    """Rays onto the shared diagonal, the vertices, the outer edges and the hole rim:
    the compiled kernel redoes them on the exact path and gives cast's hits."""
    surfs, p, d = ray_scenes.tri_edge_rays()
    hit, front = cast(build_scene(surfs), p, d, -1)
    k_hit, k_front, stats = _cast_with_stats(surfs, p, d)
    assert np.array_equal(hit, k_hit) and np.array_equal(front, k_front)
    assert stats[0] > 0
    # the diagonal, vertex and outer-edge rays alone (no hole rim, no in-plane ray)
    _, _, edge_stats = _cast_with_stats(surfs, p[:28], d[:28])
    assert edge_stats[0] > 0
    assert np.all(hit[0:12] >= 0)  # onto the diagonal from above and from below


@NEEDS_NUMBA
def test_turned_edge_rays_equal_numpy() -> None:
    """The edge rays of the turned scene (moved with it) give cast's hits."""
    surfs, p, d = ray_scenes.tri_edge_rays()
    rot = rotation_about_axis(np.array([0.3, -1.0, 0.8]), 1.9)
    shift = np.array([2.0, -3.0, 0.7])
    t_surfs = tuple(transform_surface(s, rot, shift) for s in surfs)
    t_p, t_d = p @ rot.T + shift, d @ rot.T
    hit, front = cast(build_scene(t_surfs), t_p, t_d, -1)
    k_hit, k_front, _ = _cast_with_stats(t_surfs, t_p, t_d)
    assert np.array_equal(hit, k_hit) and np.array_equal(front, k_front)


@NEEDS_NUMBA
def test_visibility_on_the_diagonal_equals_numpy() -> None:
    """The map kernel's escapes from points on and beside the shared diagonal (upward,
    under a plate made of two triangles) equal those of cast."""
    lid = (
        Surface("l0", _tri((0, 0, 0.5), (0, 1, 0), (1, 0, 0))),
        Surface("l1", _tri((1, 1, 0.5), (0, -1, 0), (-1, 0, 0))),
    )
    floor = Surface("floor", make_rect(np.array([-1, -1, 0.0]), np.eye(3)[0] * 3, np.eye(3)[1] * 3))
    surfs = (floor, *lid)
    packed = pack_scene(build_scene(surfs))
    pts = np.array([[x, 1 - x, 0.0] for x in np.linspace(0, 1, 11)] + [[1.0, 1.0, 0.0]])
    dirs = np.array([[0, 0, 1.0], [0.1, 0.1, 1.0], [-0.2, 0.3, 1.0]])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    every = np.arange(3, dtype=np.int64)
    esc = kernels.cast_any(packed, pts, dirs, every, 0, kernels.NO_CORNERS)
    rep_p, rep_d = np.repeat(pts, 3, axis=0), np.tile(dirs, (pts.shape[0], 1))
    hit, _ = cast(build_scene(surfs), rep_p, rep_d, 0)
    assert np.array_equal(esc, (hit < 0).reshape(esc.shape))
    assert not np.any(esc[:, 0])


# ---------- holes and overlap ----------


def test_holes_in_a_triangle_and_a_triangle_as_a_hole() -> None:
    """A disc or rectangle inside a triangle is a valid hole; one that crosses an edge
    or leaves the plane is not; a triangle is never a hole."""
    t = _tri((0, 0, 0), (1, 0, 0), (0, 1, 0))
    assert hole_problem(t, make_disc(np.array([0.25, 0.25, 0]), Z, 0.1)) is None
    inner = make_rect(np.array([0.1, 0.1, 0]), np.eye(3)[0] * 0.3, np.eye(3)[1] * 0.3)
    assert hole_problem(t, inner) is None
    crossing = make_disc(np.array([0.45, 0.45, 0]), Z, 0.1)
    assert hole_problem(t, crossing) is not None
    lifted = make_disc(np.array([0.25, 0.25, 0.01]), Z, 0.1)
    assert hole_problem(t, lifted) is not None
    plate = make_rect(np.zeros(3), np.eye(3)[0], np.eye(3)[1])
    problem = hole_problem(plate, _tri((0.1, 0.1, 0), (0.2, 0, 0), (0, 0.2, 0)))
    assert problem is not None and "triangle" in problem


def test_overlap_of_triangles() -> None:
    """Tiles that share the diagonal do not overlap; a triangle on a plate overlaps it by
    the triangle's area (to the grid)."""
    a, b = _diagonal_pair()
    assert overlap_area(a, b) == 0.0
    small = Surface("s", _tri((0.1, 0.1, 0), (0.6, 0, 0), (0.2, 0.5, 0)))
    got = overlap_area(_square(), small)
    assert got == pytest.approx(surface_area(small), rel=0.02)
    pts, cell = grid_points(small.shape)
    assert pts.shape == (48 * 48, 3) and cell == pytest.approx(surface_area(small) / 48**2)
    assert corner_points(small.shape).shape == (3, 3)
    assert shape_problem(small.shape) is None


# ---------- the map against the trace (rule G7) ----------


def _placed(surfs: tuple[Surface, ...], near: set[str]) -> PlacedGeometry:
    """Placed surfaces, the ids in ``near`` as near surfaces."""
    return PlacedGeometry(
        "p",
        tuple(
            PlacedSurface(
                s, s.id, SurfaceKind.NEAR if s.id in near else SurfaceKind.PAYLOAD, "grey", s.id
            )
            for s in surfs
        ),
    )


def test_map_agrees_with_the_trace(kernel: str) -> None:
    """Triangle payload surfaces, a triangle near surface (receive only) and a rectangle:
    the map's escaped fraction agrees with the trace's within the G7 tolerance."""
    hole = make_disc(np.array([0.7, 0.7, 0.0]), Z, 0.1)
    near = Surface(
        "near_tri", _tri((-0.5, 1.2, 0.9), (2.0, 0.0, 0.0), (0.5, -1.5, 0.0)), receive_only=True
    )
    surfs = (
        Surface("t_lo", _tri((0, 0, 0), (1, 0, 0), (0, 1, 0))),
        Surface("t_hi", _tri((1, 1, 0), (-1, 0, 0), (0, -1, 0)), holes=(hole,)),
        Surface("wall", _tri((0, 0, 0), (0, 0, 0.6), (1, 0, 0))),
        Surface("skew", _tri((1.4, 0.1, 0.1), (0.25, -0.3, 0.5), (-0.3, 1.2, 0.2))),
        near,
    )
    assert shape_normal(near.shape)[2] < 0
    placed = _placed(surfs, {"near_tri"})
    geo = geometry_of(placed.kernel(), GeometrySettings(40_000, 3, 2000))
    assert sky_agreement(placed, geo) < 0.01  # measured 0.0028 (36 points, 2000 directions)
    esc_map = map_escaped_fraction(geo.visibility)
    assert np.all(esc_map[:4] < 1.0) and np.all(esc_map[:4] > 0.0)
    assert geo.trace.final[0, 4] > 0.01

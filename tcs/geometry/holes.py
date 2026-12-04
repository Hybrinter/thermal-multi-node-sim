"""In-plane point tests and the hole fit test (rule G2).

Functions
---------
inside_flat
    Whether points in the plane of a rectangle, triangle or disc lie inside it. Hole
    tests are strict (a point on the hole edge is not inside); surface tests include the
    edge with a 1e-12 relative slack. So on the rim of a part set into a hole both the
    part and the plate can be struck, and the ray never slips through a gap.
in_any_hole
    Strict test against all holes of a surface.
hole_problem
    Why a hole does not fit its surface (a triangle or cylinder hole, a cylinder parent,
    not coplanar, not inside), or None.
"""

import math

import numpy as np

from ..types import BoolArray, FloatArray
from .shapes import (
    PlaneShape,
    Shape,
    ShapeKind,
    Surface,
    perpendicular_basis,
    shape_center,
    shape_normal,
    shape_size,
    tri_reciprocal,
)

_PLANE_TOL_REL: float = 1e-9


def inside_flat(shape: PlaneShape, points: FloatArray, strict: bool) -> BoolArray:
    """Test whether points (assumed in the plane of the shape) lie inside it.

    Inputs: shape (Rect, Tri or Disc); points (FloatArray, (M, 3)), m; strict (bool),
    True to exclude the boundary (hole test), False to include it with a slack of 1e-12
    relative.
    Outputs: BoolArray, shape (M,).
    Notes: the out-of-plane component is ignored, so callers pass points in the plane.
    A triangle uses its reciprocal coordinates (``shapes.tri_reciprocal``): inside is
    ``a >= 0``, ``b >= 0``, ``a + b <= 1`` (with the slack), strictly inside all three
    strict. Holes are never triangles; the triangle form serves the owner tests (rule
    G2) and the overlap grid (rule G3).
    """
    slack = 1e-12
    if shape.kind is ShapeKind.RECT:
        rel = points - shape.corner  # np.ndarray[float64, (M, 3)]
        su = rel @ shape.edge_u / float(np.dot(shape.edge_u, shape.edge_u))  # (M,)
        sv = rel @ shape.edge_v / float(np.dot(shape.edge_v, shape.edge_v))  # (M,)
        if strict:
            out: BoolArray = (su > 0.0) & (su < 1.0) & (sv > 0.0) & (sv < 1.0)
        else:
            out = (su >= -slack) & (su <= 1.0 + slack) & (sv >= -slack) & (sv <= 1.0 + slack)
        return out
    if shape.kind is ShapeKind.TRI:
        us, vs = tri_reciprocal(shape)
        rel = points - shape.corner  # np.ndarray[float64, (M, 3)]
        a = rel @ us  # np.ndarray[float64, (M,)]
        b = rel @ vs  # np.ndarray[float64, (M,)]
        if strict:
            out = (a > 0.0) & (b > 0.0) & (a + b < 1.0)
        else:
            out = (a >= -slack) & (b >= -slack) & (a + b <= 1.0 + slack)
        return out
    if shape.kind is not ShapeKind.DISC:
        raise ValueError(f"shape kind {shape.kind} is not flat")
    rel = points - shape.center  # np.ndarray[float64, (M, 3)]
    along = rel @ shape.normal  # np.ndarray[float64, (M,)]
    r2 = np.sum(rel * rel, axis=1) - along * along  # np.ndarray[float64, (M,)]
    if strict:
        inside: BoolArray = r2 < shape.radius_m**2
    else:
        inside = r2 <= shape.radius_m**2 * (1.0 + 2.0 * slack)
    return inside


def in_any_hole(surface: Surface, points: FloatArray) -> BoolArray:
    """Test whether points of a surface fall strictly inside one of its holes.

    Inputs: surface (Surface); points (FloatArray, (M, 3)) in the surface plane, m.
    Outputs: BoolArray, shape (M,).
    """
    out = np.zeros(points.shape[0], dtype=np.bool_)  # np.ndarray[bool, (M,)]
    for h in surface.holes:
        out |= inside_flat(h, points, strict=True)
    return out


def hole_problem(shape: Shape, hole: Shape) -> str | None:
    """Describe why a hole does not fit its shape (rule G2), or return None.

    Inputs: shape (Shape), the parent; hole (Shape).
    Outputs: str or None.
    Notes: the parent must be flat (a rectangle, a triangle or a disc); the hole must be
    a rectangle or a disc, lie in the parent's plane (distance and normal to 1e-9
    relative to the parent size; either facing works) and inside it (rectangle corners,
    or the hole disc's rim sampled at 64 points, inside the parent with the 1e-12 edge
    slack). Overlap between holes is not tested here.
    """
    if shape.kind is ShapeKind.CYLINDER:
        return "holes in a cylinder are not supported"
    if hole.kind is ShapeKind.CYLINDER:
        return "the hole is a cylinder; a hole must be a rectangle or a disc"
    if hole.kind is ShapeKind.TRI:
        return "the hole is a triangle; a hole must be a rectangle or a disc"
    n_parent = shape_normal(shape)
    n_hole = shape_normal(hole)
    tol = _PLANE_TOL_REL * max(shape_size(shape), 1e-12)
    offset = float(np.dot(shape_center(hole) - shape_center(shape), n_parent))
    if abs(abs(float(np.dot(n_parent, n_hole))) - 1.0) > 1e-9 or abs(offset) > tol:
        return "hole is not in the plane of its surface"
    if hole.kind is ShapeKind.RECT:
        c, u, v = hole.corner, hole.edge_u, hole.edge_v
        rim = np.array([c, c + u, c + v, c + u + v])  # np.ndarray[float64, (4, 3)]
    elif hole.kind is ShapeKind.DISC:
        e1, e2 = perpendicular_basis(hole.normal)
        ang = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)  # np.ndarray[float64, (64,)]
        rim = hole.center + hole.radius_m * (
            np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2
        )  # np.ndarray[float64, (64, 3)]
    else:
        raise ValueError(f"unknown shape kind {hole.kind}")
    if not bool(np.all(inside_flat(shape, rim, strict=False))):
        return "hole is not inside its surface"
    return None

"""Shapes of the geometry kernel: rectangle, triangle, disc, cylinder; surfaces with holes.

Every surface is one-sided: it emits and receives on the side its normal points to and is
opaque from both sides. All lengths are metres, every vector is a float64 3-vector.

Classes
-------
ShapeKind, CylinderSide
    Enums. Each shape class carries its kind as a ``Literal`` field, so ``if s.kind is
    ShapeKind.RECT`` narrows the ``Shape`` union for mypy (no isinstance dispatch).
Rect
    Corner plus two perpendicular edge vectors; the normal is ``edge_u x edge_v``.
Tri
    Corner plus two edge vectors (any angle between them): the triangle with vertices
    ``corner``, ``corner + edge_u``, ``corner + edge_v``; the normal is ``edge_u x edge_v``.
Disc
    Centre, unit normal, radius.
Cylinder
    Curved surface only. ``center`` is the middle of the axis, ``axis`` a unit vector,
    ``side`` OUT (a barrel, normal points away from the axis) or IN (a bore, normal points
    toward the axis).
Surface
    Id, shape, holes (coplanar rectangles or discs inside a rectangle, triangle or disc)
    and the ``receive_only`` flag (near surfaces of an environment cast no rays, unless
    their node sets ``near_exchange``). A triangle is never a hole (rule G2).

Type aliases
------------
Shape (every kind), PlaneShape (the flat kinds: Rect, Tri, Disc) and FlatShape (the kinds
a hole can have: Rect, Disc).

Functions
---------
axis_vector, unit_vector, perpendicular_basis
    Direction helpers; ``perpendicular_basis`` is deterministic for a given normal.
make_rect, make_tri, make_disc, make_cylinder
    Constructors that copy and normalise; they raise ValueError on degenerate input.
shape_problem
    The G1 test as a message (None when the shape is well formed).
tri_reciprocal
    The reciprocal edge vectors of a triangle (its in-plane coordinates).
shape_area, surface_area, holes_area, shape_normal, shape_center, shape_size
    Measures. ``surface_area`` is the shape area minus the hole areas.
make_axis_rect
    A rectangle in the aligned file form: an axis-name normal, one coordinate a number
    (the plane) and two spans; edges are ordered so that ``edge_u x edge_v`` is the normal.

Rigid moves are in ``transform.py``; in-plane point tests and the hole test G2 in
``holes.py``.
"""

import enum
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..types import FloatArray

_PERP_TOL: float = 1e-9
TRI_MIN_SINE: float = 1e-6
"""Smallest sine of the angle between the edges of a triangle (rule G1); a smaller one
means the edges are (nearly) parallel and the triangle has (nearly) no area."""
_AXES: dict[str, tuple[float, float, float]] = {
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
}


class ShapeKind(enum.Enum):
    """Kind of a shape."""

    RECT = "RECT"
    DISC = "DISC"
    CYLINDER = "CYLINDER"
    TRI = "TRI"


class CylinderSide(enum.Enum):
    """Which side of a cylinder's curved surface emits: OUT (barrel) or IN (bore)."""

    OUT = "OUT"
    IN = "IN"


@dataclass(frozen=True, slots=True, eq=False)
class Rect:
    """Flat rectangle.

    Fields: corner (FloatArray, (3,)), m; edge_u, edge_v (FloatArray, (3,)), perpendicular
    edges from the corner, m; kind (always RECT).
    Notes: the emitting side is the side of ``edge_u x edge_v``.
    """

    corner: FloatArray  # np.ndarray[float64, (3,)]
    edge_u: FloatArray  # np.ndarray[float64, (3,)]
    edge_v: FloatArray  # np.ndarray[float64, (3,)]
    kind: Literal[ShapeKind.RECT] = ShapeKind.RECT


@dataclass(frozen=True, slots=True, eq=False)
class Tri:
    """Flat triangle.

    Fields: corner (FloatArray, (3,)), m; edge_u, edge_v (FloatArray, (3,)), the two
    edges from the corner, at any angle (not parallel), m; kind (always TRI).
    Notes: the vertices are ``corner``, ``corner + edge_u`` and ``corner + edge_v``; the
    emitting side is the side of ``edge_u x edge_v``. The area is ``|edge_u x edge_v| / 2``.
    """

    corner: FloatArray  # np.ndarray[float64, (3,)]
    edge_u: FloatArray  # np.ndarray[float64, (3,)]
    edge_v: FloatArray  # np.ndarray[float64, (3,)]
    kind: Literal[ShapeKind.TRI] = ShapeKind.TRI


@dataclass(frozen=True, slots=True, eq=False)
class Disc:
    """Flat disc.

    Fields: center (FloatArray, (3,)), m; normal (FloatArray, (3,)), unit, emitting side;
    radius_m (float); kind (always DISC).
    """

    center: FloatArray  # np.ndarray[float64, (3,)]
    normal: FloatArray  # np.ndarray[float64, (3,)]
    radius_m: float
    kind: Literal[ShapeKind.DISC] = ShapeKind.DISC


@dataclass(frozen=True, slots=True, eq=False)
class Cylinder:
    """Curved surface of a finite circular cylinder (no end caps).

    Fields: center (FloatArray, (3,)), middle of the axis, m; axis (FloatArray, (3,)),
    unit; radius_m, length_m (float); side (CylinderSide); kind (always CYLINDER).
    """

    center: FloatArray  # np.ndarray[float64, (3,)]
    axis: FloatArray  # np.ndarray[float64, (3,)]
    radius_m: float
    length_m: float
    side: CylinderSide
    kind: Literal[ShapeKind.CYLINDER] = ShapeKind.CYLINDER


Shape = Rect | Tri | Disc | Cylinder
PlaneShape = Rect | Tri | Disc
FlatShape = Rect | Disc


@dataclass(frozen=True, slots=True, eq=False)
class Surface:
    """One radiating surface of a placed geometry.

    Fields: id (str), unique; shape (Shape); holes (tuple[FlatShape, ...]), coplanar
    rectangles or discs inside a flat shape (rectangle, triangle or disc), empty for a
    cylinder; receive_only (bool),
    True for near surfaces of an environment, which cast no rays (False for those of a
    node with ``near_exchange``: they are traced like payload surfaces).
    """

    id: str
    shape: Shape
    holes: tuple[FlatShape, ...] = ()
    receive_only: bool = False


def unit_vector(value: FloatArray | tuple[float, float, float], label: str) -> FloatArray:
    """Return a finite unit float64 copy of a 3-vector.

    Inputs: value (FloatArray or 3-tuple), the vector; label (str), name for messages.
    Outputs: FloatArray, shape (3,), unit length.
    Notes: raises ValueError for a wrong shape, a non-finite entry or a zero vector.
    """
    out = np.array(value, dtype=np.float64).reshape(-1)  # np.ndarray[float64, (3,)]
    norm = float(np.linalg.norm(out)) if out.shape == (3,) else 0.0
    if out.shape != (3,) or not bool(np.all(np.isfinite(out))) or norm <= 0.0:
        raise ValueError(f"{label}: give a finite non-zero 3-vector")
    return out / norm


def axis_vector(name: str) -> FloatArray:
    """Return the unit vector of an axis name.

    Inputs: name (str), one of ``+x -x +y -y +z -z``.
    Outputs: FloatArray, shape (3,).
    Notes: raises ValueError naming the accepted values for anything else.
    """
    if name not in _AXES:
        raise ValueError(f"axis name {name!r}: use one of {', '.join(_AXES)}")
    return np.array(_AXES[name], dtype=np.float64)


def perpendicular_basis(normal: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return two unit vectors that complete ``normal`` to a right-handed basis.

    Inputs: normal (FloatArray, (3,)), unit vector.
    Outputs: (e1, e2), each FloatArray (3,), with ``e1 x e2 = normal``.
    Notes: deterministic: e1 is +x projected onto the plane, or +y when the normal is
    within about 25 deg of the x axis.
    """
    seed = np.array([0.0, 1.0, 0.0] if abs(normal[0]) > 0.9 else [1.0, 0.0, 0.0])
    e1 = seed - float(np.dot(seed, normal)) * normal  # np.ndarray[float64, (3,)]
    e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.cross(normal, e1)  # np.ndarray[float64, (3,)]
    return e1, e2


def make_rect(corner: FloatArray, edge_u: FloatArray, edge_v: FloatArray) -> Rect:
    """Build a rectangle from a corner and two edges.

    Inputs: corner, edge_u, edge_v (FloatArray, (3,)), m.
    Outputs: Rect (arrays copied as float64).
    Notes: raises ValueError for zero or non-perpendicular edges (relative 1e-9).
    """
    rect = Rect(
        corner=np.array(corner, dtype=np.float64).reshape(3),
        edge_u=np.array(edge_u, dtype=np.float64).reshape(3),
        edge_v=np.array(edge_v, dtype=np.float64).reshape(3),
    )
    problem = shape_problem(rect)
    if problem is not None:
        raise ValueError(f"rectangle: {problem}")
    return rect


def make_tri(corner: FloatArray, edge_u: FloatArray, edge_v: FloatArray) -> Tri:
    """Build a triangle from a corner and two edges.

    Inputs: corner, edge_u, edge_v (FloatArray, (3,)), m.
    Outputs: Tri (arrays copied as float64).
    Notes: raises ValueError for non-finite numbers, a zero edge or (nearly) parallel
    edges (see ``shape_problem``).
    """
    tri = Tri(
        corner=np.array(corner, dtype=np.float64).reshape(3),
        edge_u=np.array(edge_u, dtype=np.float64).reshape(3),
        edge_v=np.array(edge_v, dtype=np.float64).reshape(3),
    )
    problem = shape_problem(tri)
    if problem is not None:
        raise ValueError(f"triangle: {problem}")
    return tri


def tri_reciprocal(tri: Tri) -> tuple[FloatArray, FloatArray]:
    """Return the reciprocal edge vectors of a triangle.

    Inputs: tri (Tri).
    Outputs: (us, vs), each FloatArray (3,), 1/m: in the plane of the triangle with
    ``us . edge_u = vs . edge_v = 1`` and ``us . edge_v = vs . edge_u = 0``, so a point p
    of the plane has the coordinates ``a = (p - corner) . us`` and ``b = (p - corner) .
    vs`` and lies inside when ``a >= 0``, ``b >= 0`` and ``a + b <= 1``.
    Notes: ``us = (edge_v x n) / |edge_u x edge_v|``, ``vs = (n x edge_u) / |edge_u x
    edge_v|`` with the unit normal n. ``raycast.build_scene`` uses the same formulas on
    its triangle block (row-wise, so the last bit may differ); the kernels take theirs
    from the scene, not from here.
    """
    w = np.cross(tri.edge_u, tri.edge_v)  # np.ndarray[float64, (3,)]
    area2 = float(np.linalg.norm(w))
    n = w / area2  # np.ndarray[float64, (3,)]
    us: FloatArray = np.cross(tri.edge_v, n) / area2
    vs: FloatArray = np.cross(n, tri.edge_u) / area2
    return us, vs


def make_axis_rect(
    normal: str,
    x_m: float | tuple[float, float],
    y_m: float | tuple[float, float],
    z_m: float | tuple[float, float],
) -> Rect:
    """Build an axis-aligned rectangle from the aligned file form.

    Inputs: normal (str), axis name such as ``"-y"``; x_m, y_m, z_m (float or
    (lo, hi)), m: the coordinate along the normal axis is a number, the other two spans.
    Outputs: Rect with ``edge_u x edge_v`` along ``normal``.
    Notes: raises ValueError if the plane coordinate is a span, a span is not a number
    pair with lo < hi, or the normal is not an axis name.
    """
    k = int(np.argmax(np.abs(axis_vector(normal))))
    coords = (x_m, y_m, z_m)
    plane = coords[k]
    i, j = (k + 1) % 3, (k + 2) % 3
    span_i, span_j = coords[i], coords[j]
    if not isinstance(plane, float | int) or isinstance(span_i, float | int):
        raise ValueError(f"rectangle with normal {normal}: give one plane value and two spans")
    if isinstance(span_j, float | int) or not (span_i[0] < span_i[1] and span_j[0] < span_j[1]):
        raise ValueError(f"rectangle with normal {normal}: spans must be ordered (lo, hi)")
    e = np.eye(3)
    corner = float(plane) * e[k] + span_i[0] * e[i] + span_j[0] * e[j]
    u = (span_i[1] - span_i[0]) * e[i]
    v = (span_j[1] - span_j[0]) * e[j]
    if normal.startswith("-"):
        u, v = v, u
    return make_rect(corner, u, v)


def make_disc(center: FloatArray, normal: FloatArray, radius_m: float) -> Disc:
    """Build a disc.

    Inputs: center (FloatArray, (3,)), m; normal (FloatArray, (3,)), any length;
    radius_m (float), > 0.
    Outputs: Disc with a unit normal.
    Notes: raises ValueError for a zero normal or a radius that is not positive.
    """
    if not radius_m > 0.0:
        raise ValueError("disc: radius must be positive")
    return Disc(
        center=np.array(center, dtype=np.float64).reshape(3),
        normal=unit_vector(normal, "disc normal"),
        radius_m=float(radius_m),
    )


def make_cylinder(
    center: FloatArray, axis: FloatArray, radius_m: float, length_m: float, side: CylinderSide
) -> Cylinder:
    """Build the curved surface of a cylinder.

    Inputs: center (FloatArray, (3,)), middle of the axis, m; axis (FloatArray, (3,)),
    any length; radius_m, length_m (float), > 0; side (CylinderSide).
    Outputs: Cylinder with a unit axis.
    Notes: raises ValueError for a zero axis or a non-positive radius or length.
    """
    if not (radius_m > 0.0 and length_m > 0.0):
        raise ValueError("cylinder: radius and length must be positive")
    return Cylinder(
        center=np.array(center, dtype=np.float64).reshape(3),
        axis=unit_vector(axis, "cylinder axis"),
        radius_m=float(radius_m),
        length_m=float(length_m),
        side=side,
    )


def shape_problem(shape: Shape) -> str | None:
    """Describe what is wrong with a shape (rule G1), or return None.

    Inputs: shape (Shape).
    Outputs: str or None.
    Notes: rectangle: finite, non-zero, perpendicular edges (relative 1e-9). Triangle:
    finite corner and edges, non-zero edges, and ``|u x v| > TRI_MIN_SINE |u| |v|`` (the
    edges are not parallel, so the triangle has an area). Disc and cylinder: positive
    radius (and length), unit normal or axis to 1e-9.
    """
    if shape.kind is ShapeKind.RECT:
        nu = float(np.linalg.norm(shape.edge_u))
        nv = float(np.linalg.norm(shape.edge_v))
        if not (math.isfinite(nu) and math.isfinite(nv)) or nu <= 0.0 or nv <= 0.0:
            return "edges must be finite and non-zero"
        if abs(float(np.dot(shape.edge_u, shape.edge_v))) > _PERP_TOL * nu * nv:
            return "edges must be perpendicular"
        return None
    if shape.kind is ShapeKind.TRI:
        nu = float(np.linalg.norm(shape.edge_u))
        nv = float(np.linalg.norm(shape.edge_v))
        finite = bool(np.all(np.isfinite(shape.corner))) and math.isfinite(nu * nv)
        if not finite or nu <= 0.0 or nv <= 0.0:
            return "the corner and the edges must be finite and the edges non-zero"
        cross = float(np.linalg.norm(np.cross(shape.edge_u, shape.edge_v)))
        if not cross > TRI_MIN_SINE * nu * nv:
            return "the edges are parallel or nearly so; the triangle has no area"
        return None
    sizes: tuple[float, ...]
    if shape.kind is ShapeKind.DISC:
        direction, sizes = shape.normal, (shape.radius_m,)
    elif shape.kind is ShapeKind.CYLINDER:
        direction, sizes = shape.axis, (shape.radius_m, shape.length_m)
    else:
        raise ValueError(f"unknown shape kind {shape.kind}")
    if not all(math.isfinite(s) and s > 0.0 for s in sizes):
        return "radius and length must be positive"
    if abs(float(np.linalg.norm(direction)) - 1.0) > 1e-9:
        return "normal or axis must be a unit vector"
    return None


def shape_normal(shape: PlaneShape) -> FloatArray:
    """Return the unit normal of a flat shape.

    Inputs: shape (Rect, Tri or Disc).
    Outputs: FloatArray, shape (3,).
    """
    if shape.kind is ShapeKind.RECT or shape.kind is ShapeKind.TRI:
        n = np.cross(shape.edge_u, shape.edge_v)  # np.ndarray[float64, (3,)]
        out: FloatArray = n / float(np.linalg.norm(n))
        return out
    if shape.kind is ShapeKind.DISC:
        return shape.normal
    raise ValueError(f"shape kind {shape.kind} has no normal")


def shape_center(shape: Shape) -> FloatArray:
    """Return the centre of a shape (rectangle centre, triangle centroid, disc centre,
    middle of the axis).

    Inputs: shape (Shape).
    Outputs: FloatArray, shape (3,), m.
    """
    if shape.kind is ShapeKind.RECT:
        out: FloatArray = shape.corner + 0.5 * (shape.edge_u + shape.edge_v)
        return out
    if shape.kind is ShapeKind.TRI:
        out = shape.corner + (shape.edge_u + shape.edge_v) / 3.0
        return out
    if shape.kind is ShapeKind.DISC or shape.kind is ShapeKind.CYLINDER:
        return shape.center
    raise ValueError(f"unknown shape kind {shape.kind}")


def shape_size(shape: Shape) -> float:
    """Return the largest extent of a shape (diagonal, longest side or diameter), m.

    Inputs: shape (Shape).
    Outputs: float.
    Notes: used for the distance tolerance of the ray caster and for rules G4 and K4.
    """
    if shape.kind is ShapeKind.RECT:
        return float(np.linalg.norm(shape.edge_u + shape.edge_v))
    if shape.kind is ShapeKind.TRI:
        u, v = shape.edge_u, shape.edge_v
        return max(float(np.linalg.norm(u)), float(np.linalg.norm(v)), float(np.linalg.norm(v - u)))
    if shape.kind is ShapeKind.DISC:
        return 2.0 * shape.radius_m
    if shape.kind is ShapeKind.CYLINDER:
        return math.hypot(2.0 * shape.radius_m, shape.length_m)
    raise ValueError(f"unknown shape kind {shape.kind}")


def shape_area(shape: Shape) -> float:
    """Return the area of a shape without holes, m^2.

    Inputs: shape (Shape).
    Outputs: float.
    """
    if shape.kind is ShapeKind.RECT:
        return float(np.linalg.norm(np.cross(shape.edge_u, shape.edge_v)))
    if shape.kind is ShapeKind.TRI:
        return 0.5 * float(np.linalg.norm(np.cross(shape.edge_u, shape.edge_v)))
    if shape.kind is ShapeKind.DISC:
        return math.pi * shape.radius_m**2
    if shape.kind is ShapeKind.CYLINDER:
        return 2.0 * math.pi * shape.radius_m * shape.length_m
    raise ValueError(f"unknown shape kind {shape.kind}")


def holes_area(surface: Surface) -> float:
    """Return the summed area of the holes of a surface, m^2.

    Inputs: surface (Surface).
    Outputs: float.
    Notes: holes are assumed not to overlap (rule G2 checks that).
    """
    return float(sum(shape_area(h) for h in surface.holes))


def surface_area(surface: Surface) -> float:
    """Return the area of a surface: shape area minus hole areas, m^2.

    Inputs: surface (Surface).
    Outputs: float.
    """
    return shape_area(surface.shape) - holes_area(surface)

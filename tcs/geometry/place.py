"""Placement: a loaded graph, an environment and a pose -> the placed geometry in the site
frame (spec 5.6 step 1).

Order of the moves of a payload surface: the pose moves of its node's group, in the order
written (each a right-handed turn about its axis through its pivot, both in the body
frame, so a later move turns about a fixed body-frame pivot), then the environment's
placement (its rotations in order, each about its pivot, then the shift to ``origin_m``).
Near surfaces of the environment are already in the site frame and are not moved.

Receive-only. A near surface is receive-only (no rays start on it; ``Surface.receive_only``)
unless its node sets ``near_exchange``: then it is placed with ``receive_only`` False and
its row is traced and closed like a payload row, so it exchanges with every surface,
near surfaces of other nodes included. Its kind stays ``NEAR`` (an environment surface,
``origin`` near in the resolved graph); ``receive_only`` alone says whether it emits.
A file without ``near_exchange`` places exactly as before, so its cache keys are unchanged.

Holes. ``masked_by`` names surfaces (or ``mount_footprint``) whose placed shapes become the
holes of the surface: a payload masking surface moves with its own node; the mount
footprint moves with the placement only (it belongs to no group); a near masking surface
does not move. A footprint is an aligned rectangle whose emitting side is the positive
axis of its plane (the hole test accepts either facing).

Classes
-------
SurfaceKind
    PAYLOAD (a surface of the graph) or NEAR (a surface of the environment; receive only
    unless its node sets ``near_exchange``).
PlacedSurface
    The kernel ``Surface`` with its node, kind, finish id and the object id used in
    findings.
PlacedGeometry
    The placed surfaces of one graph, environment and pose; ``kernel()`` gives the tuple
    the trace and the visibility map take.

Functions
---------
kernel_shape, footprint_rect
    Written shapes to kernel shapes; raise ValueError for a shape that rule G1 rejects.
pose_moves, placement_move
    The rigid moves ``x -> R x + t`` of every payload node and of the placement.
site_point
    A body-frame point of a node (``at_m``) in the site frame.
place
    The whole placement; raises ValueError for anything rules G1 and G2 report (run them
    first).
kernel_regions
    Sky regions of an environment as kernel regions (station axes, radians).

Satisfies: spec 5.4 (placement, frame rule), 5.5 (holes), 5.6 step 1.
"""

import enum
import math
from dataclasses import dataclass

import numpy as np

from ..inputs.env_schema import Environment, Placement, SkyCap
from ..inputs.graph_schema import Footprint, Graph, Rotation
from ..inputs.graph_schema import Surface as WrittenSurface
from ..inputs.shape_schema import (
    AlignedRect,
    Coord,
    Cylinder,
    CylinderSide,
    Disc,
    Shape,
    TiltedRect,
    Triangle,
    Vec3,
)
from ..types import FloatArray
from .shapes import CylinderSide as KernelSide
from .shapes import (
    FlatShape,
    ShapeKind,
    Surface,
    make_axis_rect,
    make_cylinder,
    make_disc,
    make_rect,
    make_tri,
)
from .shapes import Shape as KernelShape
from .sky import SkyRegion, make_cap, make_patch
from .transform import rotation_about_axis, transform_shape, translation_for_pivot

FOOTPRINT_ID = "mount_footprint"

Move = tuple[FloatArray, FloatArray]
"""A rigid move ``x -> R x + t``: (R (3, 3), t (3,))."""


class SurfaceKind(enum.Enum):
    """Payload surface (of the graph) or near surface (of the environment).

    Notes: the kind says where a surface comes from, not whether it emits: a near
    surface of a node with ``near_exchange`` emits (``Surface.receive_only`` False).
    """

    PAYLOAD = "PAYLOAD"
    NEAR = "NEAR"


@dataclass(frozen=True, slots=True, eq=False)
class PlacedSurface:
    """One placed surface.

    Fields: surface (Surface): kernel surface in the site frame; node (str); kind
    (SurfaceKind); finish (str): finish id (of the graph for a payload surface, of the
    environment for a near surface); obj (str): ``<file>:nodes[<node>].surfaces[<id>]``
    for findings.
    """

    surface: Surface
    node: str
    kind: SurfaceKind
    finish: str
    obj: str


@dataclass(frozen=True, slots=True, eq=False)
class PlacedGeometry:
    """The placed geometry of one graph, environment and pose.

    Fields: pose (str); surfaces (tuple[PlacedSurface, ...]): payload surfaces in graph
    order, then near surfaces in environment order.
    """

    pose: str
    surfaces: tuple[PlacedSurface, ...]

    def kernel(self) -> tuple[Surface, ...]:
        """Kernel surfaces in order. Outputs: tuple[Surface, ...]."""
        return tuple(p.surface for p in self.surfaces)

    def index(self, surface_id: str) -> int:
        """Position of a surface. Inputs: surface_id (str). Outputs: int; ValueError if absent."""
        for i, p in enumerate(self.surfaces):
            if p.surface.id == surface_id:
                return i
        raise ValueError(f"surface '{surface_id}' is not in the placed geometry")


def _vec(values: tuple[float, float, float]) -> FloatArray:
    """Float64 array of a 3-tuple. Inputs: values. Outputs: FloatArray (3,)."""
    return np.array(values, dtype=np.float64)


def kernel_shape(shape: Shape) -> KernelShape:
    """Turn a written shape into a kernel shape (body or site frame, as written).

    Inputs: shape (Shape): the written form.
    Outputs: kernel Shape (Rect, Tri, Disc or Cylinder).
    Notes: raises ValueError for anything rule G1 rejects (degenerate sizes, an aligned
    rectangle without an axis-name normal, unordered spans, a zero vector). A written
    normal or axis vector is normalised here; G1 reports one that is not unit length.
    """
    if isinstance(shape, AlignedRect):
        if shape.normal.axis is None or not shape.normal.axis.startswith(("+", "-")):
            raise ValueError("an aligned rectangle needs a signed axis name as its normal")
        return make_axis_rect(shape.normal.axis, shape.x_m, shape.y_m, shape.z_m)
    if isinstance(shape, TiltedRect):
        return make_rect(_vec(shape.corner_m), _vec(shape.edge_u_m), _vec(shape.edge_v_m))
    if isinstance(shape, Triangle):
        return make_tri(_vec(shape.corner_m), _vec(shape.edge_u_m), _vec(shape.edge_v_m))
    if isinstance(shape, Disc):
        return make_disc(_vec(shape.center_m), _vec(shape.normal.vector), shape.radius_m)
    if isinstance(shape, Cylinder):
        side = KernelSide.OUT if shape.side is CylinderSide.OUT else KernelSide.IN
        return make_cylinder(
            _vec(shape.center_m), _vec(shape.axis.vector), shape.radius_m, shape.length_m, side
        )
    raise ValueError(f"unknown shape {shape!r}")


def footprint_rect(footprint: Footprint) -> FlatShape:
    """The mount footprint as a kernel rectangle in the body frame.

    Inputs: footprint (Footprint): one coordinate a number (the plane), two spans.
    Outputs: Rect facing the positive axis of its plane.
    Notes: raises ValueError when not exactly one coordinate is a number.
    """
    coords: tuple[Coord, Coord, Coord] = (footprint.x_m, footprint.y_m, footprint.z_m)
    planes = [k for k, c in enumerate(coords) if not isinstance(c, tuple)]
    if len(planes) != 1:
        raise ValueError("mount footprint: give one plane value and two spans")
    return make_axis_rect("+" + "xyz"[planes[0]], coords[0], coords[1], coords[2])


def _rotation_move(rot: Rotation) -> Move:
    """Rigid move of one written rotation about its pivot.

    Inputs: rot (Rotation). Outputs: Move.
    """
    r = rotation_about_axis(_vec(rot.axis.vector), math.radians(rot.angle_deg))
    return r, translation_for_pivot(r, _vec(rot.pivot_m))


def _then(first: Move, second: Move) -> Move:
    """Composition: apply ``first``, then ``second``. Inputs: first, second. Outputs: Move."""
    r1, t1 = first
    r2, t2 = second
    out_t: FloatArray = r2 @ t1 + t2
    out_r: FloatArray = r2 @ r1
    return out_r, out_t


def identity_move() -> Move:
    """The identity move. Outputs: Move."""
    return np.eye(3), np.zeros(3)


def placement_move(placement: Placement) -> Move:
    """The body-to-site move of an environment placement.

    Inputs: placement (Placement). Outputs: Move: the rotations in order, then the shift.
    """
    move = identity_move()
    for rot in placement.rotate:
        move = _then(move, _rotation_move(rot))
    r, t = move
    return r, t + _vec(placement.origin_m)


def pose_moves(graph: Graph, pose_id: str) -> dict[str, Move]:
    """Body-frame move of every payload node in a pose.

    Inputs: graph (Graph); pose_id (str): a key of ``graph.poses``.
    Outputs: dict[str, Move] by node id (identity for nodes no move names).
    Notes: raises ValueError for an unknown pose.
    """
    if pose_id not in graph.poses:
        raise ValueError(f"pose '{pose_id}' is not defined in the graph; add it to 'poses'")
    moves = {node.id: identity_move() for node in graph.nodes}
    for rot in graph.poses[pose_id].moves:
        step = _rotation_move(rot)
        for node in graph.nodes:
            if node.group is not None and node.group == rot.group:
                moves[node.id] = _then(moves[node.id], step)
    return moves


def site_point(graph: Graph, env: Environment, pose_id: str, node_id: str, point: Vec3) -> Vec3:
    """A body-frame point of a payload node in the site frame.

    Inputs: graph (Graph); env (Environment); pose_id (str); node_id (str): a node of the
        graph; point (Vec3): body frame, m (``at_m`` of a node).
    Outputs: Vec3: the point moved like the node's surfaces (the pose moves of its group,
        then the placement), m.
    Notes: raises ValueError for an unknown pose, KeyError for an unknown node.
    """
    r, t = _then(pose_moves(graph, pose_id)[node_id], placement_move(env.placement))
    moved = r @ _vec(point) + t  # np.ndarray[float64, (3,)]
    return float(moved[0]), float(moved[1]), float(moved[2])


def _move(shape: KernelShape, move: Move) -> KernelShape:
    """Apply a move to a kernel shape. Inputs: shape; move. Outputs: kernel Shape."""
    return transform_shape(shape, move[0], move[1])


def _flat(shape: KernelShape, owner: str, hole: str) -> FlatShape:
    """Narrow a hole shape to a flat shape.

    Inputs: shape; owner (str), hole (str): ids for the message. Outputs: FlatShape.
    Notes: raises ValueError for a cylinder or a triangle (rule G2 reports both).
    """
    if shape.kind is ShapeKind.CYLINDER:
        raise ValueError(f"surface '{owner}': hole '{hole}' is a cylinder; holes must be flat")
    if shape.kind is ShapeKind.TRI:
        raise ValueError(
            f"surface '{owner}': hole '{hole}' is a triangle; a hole must be a rectangle or a disc"
        )
    if shape.kind is ShapeKind.RECT or shape.kind is ShapeKind.DISC:
        return shape
    raise ValueError(f"unknown shape kind {shape.kind}")


def placed_shapes(graph: Graph, env: Environment, pose_id: str) -> dict[str, KernelShape]:
    """Site-frame shape of every surface id and of the mount footprint.

    Inputs: graph (Graph); env (Environment); pose_id (str).
    Outputs: dict[str, kernel Shape]: payload surfaces, near surfaces and
    ``mount_footprint`` (when the graph has one).
    Notes: raises ValueError for a shape that G1 rejects.
    """
    site = placement_move(env.placement)
    moves = pose_moves(graph, pose_id)
    shapes: dict[str, KernelShape] = {}
    for node in graph.nodes:
        full = _then(moves[node.id], site)
        for s in node.surfaces:
            shapes[s.id] = _move(kernel_shape(s.shape), full)
    if graph.mount is not None and graph.mount.footprint is not None:
        shapes[FOOTPRINT_ID] = _move(footprint_rect(graph.mount.footprint), site)
    for env_node in env.nodes:
        for s in env_node.surfaces:
            shapes[s.id] = kernel_shape(s.shape)
    return shapes


def _surface(
    written: WrittenSurface, shapes: dict[str, KernelShape], receive_only: bool
) -> Surface:
    """Kernel surface with holes.

    Inputs: written; shapes; receive_only (bool): no rays start on it. Outputs: Surface.
    """
    holes: list[FlatShape] = []
    for hole in written.masked_by:
        if hole not in shapes:
            raise ValueError(f"surface '{written.id}': hole '{hole}' does not exist")
        holes.append(_flat(shapes[hole], written.id, hole))
    return Surface(written.id, shapes[written.id], tuple(holes), receive_only)


def place(graph: Graph, env: Environment, pose_id: str) -> PlacedGeometry:
    """Place a graph in an environment in one pose (site frame).

    Inputs: graph (Graph); env (Environment); pose_id (str).
    Outputs: PlacedGeometry: payload surfaces (emitting) then near surfaces (receive only,
        or emitting when their node sets ``near_exchange``).
    Notes: raises ValueError for anything G1 or G2 reports; it does not check that holes
    fit (rule G2 does).
    """
    shapes = placed_shapes(graph, env, pose_id)
    out: list[PlacedSurface] = []
    for node in graph.nodes:
        for s in node.surfaces:
            obj = f"{graph.source}:nodes[{node.id}].surfaces[{s.id}]"
            out.append(
                PlacedSurface(
                    _surface(s, shapes, False), node.id, SurfaceKind.PAYLOAD, s.finish, obj
                )
            )
    for env_node in env.nodes:
        receive_only = not env_node.near_exchange
        for s in env_node.surfaces:
            obj = f"{env.source}:nodes[{env_node.id}].surfaces[{s.id}]"
            out.append(
                PlacedSurface(
                    _surface(s, shapes, receive_only), env_node.id, SurfaceKind.NEAR, s.finish, obj
                )
            )
    return PlacedGeometry(pose_id, tuple(out))


def kernel_regions(env: Environment) -> tuple[SkyRegion, ...]:
    """Sky regions of an environment as kernel regions (station axes, radians).

    Inputs: env (Environment). Outputs: tuple[SkyRegion, ...] in file order.
    Notes: raises ValueError for a zero ``toward`` vector (rule K1 reports it first).
    """
    out: list[SkyRegion] = []
    for region in env.sky:
        shape = region.region
        if isinstance(shape, SkyCap):
            out.append(make_cap(_vec(shape.toward.vector), math.radians(shape.half_angle_deg)))
        else:
            az = (math.radians(shape.az_deg[0]), math.radians(shape.az_deg[1]))
            el = (math.radians(shape.el_deg[0]), math.radians(shape.el_deg[1]))
            out.append(make_patch(az, el))
    return tuple(out)

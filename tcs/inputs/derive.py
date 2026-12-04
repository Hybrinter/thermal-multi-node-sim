"""Numbers derived from the records of a graph: masses, heat capacities, conductances,
power per mode and surface areas.

Non-obvious behaviour:
    - A ``size_m`` mass item weighs density x the product of its three sizes.
    - A part conducts ``count`` x (``g_w_per_k`` or k A / L); the parts of a conductor
      are in series: ``1 / sum(1 / g_i)``. A switched conductor has no single value
      (``conductor_g_w_per_k`` returns None).
    - Areas need no ray trace: aligned rectangle = product of its two spans; tilted
      rectangle = ``|u x v|``; disc = pi r^2; cylinder = 2 pi r L. ``net_area_m2``
      subtracts the areas of the ``masked_by`` holes (holes are not checked here; rule
      G2 does that later).
    - Functions assume a validated graph; a missing material or value raises ValueError
      naming the object (``shape_bounds_m`` never raises: rule J2 uses it before G1).

Satisfies: spec 5.3 (heat capacity from mass items; conductance from parts).
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

from .graph_schema import (
    ConductorDef,
    ConductorPart,
    Footprint,
    Graph,
    GraphNode,
    MassItem,
    Material,
    Surface,
)
from .shape_schema import AlignedRect, Coord, Cylinder, Disc, Shape, TiltedRect, Triangle


@dataclass(slots=True, frozen=True)
class GraphTotals:
    """Sums over a graph.

    Inputs: mass_kg (float); c_j_per_k (float); power_w (dict[str, float]): watts per
        mode in first-use order.
    """

    mass_kg: float
    c_j_per_k: float
    power_w: dict[str, float]


def _material(materials: Mapping[str, Material], mid: str, where: str) -> Material:
    """Look up a material. Inputs: materials; mid; where (object text). Outputs: Material."""
    if mid not in materials:
        raise ValueError(f"{where}: material '{mid}' is not defined; add it to 'materials'")
    return materials[mid]


def item_mass_kg(item: MassItem, materials: Mapping[str, Material]) -> float:
    """Mass of one item.

    Inputs: item (MassItem); materials (Mapping[str, Material]).
    Outputs: float, kg: ``mass_kg``, or density x volume for ``size_m``.
    """
    if item.mass_kg is not None:
        return item.mass_kg
    material = _material(materials, item.material, f"mass item '{item.what}'")
    if item.size_m is None or material.rho_kg_per_m3 is None:
        raise ValueError(f"mass item '{item.what}': needs size_m and a material density")
    return material.rho_kg_per_m3 * math.prod(item.size_m)


def node_mass_kg(node: GraphNode, materials: Mapping[str, Material]) -> float:
    """Mass of a node. Inputs: node; materials. Outputs: float, kg."""
    return sum(item_mass_kg(item, materials) for item in node.mass)


def node_heat_capacity_j_per_k(node: GraphNode, materials: Mapping[str, Material]) -> float:
    """Heat capacity of a node: sum of mass x specific heat.

    Inputs: node (GraphNode); materials (Mapping[str, Material]). Outputs: float, J/K.
    """
    total = 0.0
    for item in node.mass:
        material = _material(materials, item.material, f"node '{node.id}'")
        total += item_mass_kg(item, materials) * material.cp_j_per_kg_k
    return total


def part_g_w_per_k(part: ConductorPart, materials: Mapping[str, Material]) -> float:
    """Conductance of one part including ``count``.

    Inputs: part (ConductorPart); materials (Mapping[str, Material]).
    Outputs: float, W/K: count x (g, or k A / L of a bar).
    """
    if part.g_w_per_k is not None:
        return part.count * part.g_w_per_k
    where = f"part '{part.what}'"
    material = _material(materials, part.material or "", where)
    if material.k_w_per_m_k is None or part.section_m is None or part.length_m is None:
        raise ValueError(f"{where}: a bar needs a material conductivity, section_m and length_m")
    area = part.section_m[0] * part.section_m[1]
    return part.count * material.k_w_per_m_k * area / part.length_m


def parts_g_w_per_k(cond: ConductorDef, materials: Mapping[str, Material]) -> tuple[float, ...]:
    """Conductance of each part of a conductor.

    Inputs: cond (ConductorDef); materials. Outputs: tuple[float, ...], W/K.
    """
    return tuple(part_g_w_per_k(part, materials) for part in cond.parts)


def conductor_g_w_per_k(cond: ConductorDef, materials: Mapping[str, Material]) -> float | None:
    """Series conductance of a conductor.

    Inputs: cond (ConductorDef); materials (Mapping[str, Material]).
    Outputs: float | None: W/K; None for a switched conductor; 0.0 if a part has zero
    conductance.
    """
    if cond.switch is not None:
        return None
    values = parts_g_w_per_k(cond, materials)
    if any(value <= 0.0 for value in values):
        return 0.0
    return 1.0 / sum(1.0 / value for value in values)


def mode_power_w(graph: Graph) -> dict[str, float]:
    """Total power per mode. Inputs: graph (Graph). Outputs: dict[str, float], W."""
    totals: dict[str, float] = {}
    for row in graph.power:
        for mode, watts in row.w.items():
            totals[mode] = totals.get(mode, 0.0) + watts
    return totals


def graph_totals(graph: Graph) -> GraphTotals:
    """Total mass, heat capacity and power per mode of a graph.

    Inputs: graph (Graph). Outputs: GraphTotals.
    """
    mass = sum(node_mass_kg(node, graph.materials) for node in graph.nodes)
    capacity = sum(node_heat_capacity_j_per_k(node, graph.materials) for node in graph.nodes)
    return GraphTotals(mass, capacity, mode_power_w(graph))


def _span(value: Coord) -> float:
    """Length of a span, 0 for a plane value. Inputs: value (Coord). Outputs: float."""
    if isinstance(value, tuple):
        return value[1] - value[0]
    return 0.0


def aligned_spans_m(x_m: Coord, y_m: Coord, z_m: Coord) -> tuple[float, ...]:
    """Span lengths of an aligned rectangle or footprint.

    Inputs: x_m, y_m, z_m (Coord). Outputs: tuple[float, ...]: the lengths of the
    coordinates written as spans, in x, y, z order.
    """
    return tuple(_span(c) for c in (x_m, y_m, z_m) if isinstance(c, tuple))


def _cross(u: tuple[float, float, float], v: tuple[float, float, float]) -> float:
    """Norm of u x v. Inputs: u, v (Vec3). Outputs: float."""
    cx = u[1] * v[2] - u[2] * v[1]
    cy = u[2] * v[0] - u[0] * v[2]
    cz = u[0] * v[1] - u[1] * v[0]
    return math.sqrt(cx * cx + cy * cy + cz * cz)


def shape_area_m2(shape: Shape) -> float:
    """Area of a shape without holes.

    Inputs: shape (Shape). Outputs: float, m^2.
    """
    if isinstance(shape, AlignedRect):
        return math.prod(aligned_spans_m(shape.x_m, shape.y_m, shape.z_m))
    if isinstance(shape, TiltedRect):
        return _cross(shape.edge_u_m, shape.edge_v_m)
    if isinstance(shape, Triangle):
        return 0.5 * _cross(shape.edge_u_m, shape.edge_v_m)
    if isinstance(shape, Disc):
        return math.pi * shape.radius_m**2
    if isinstance(shape, Cylinder):
        return 2.0 * math.pi * shape.radius_m * shape.length_m
    raise ValueError(f"unknown shape {shape!r}")


def _coord_bounds(value: Coord) -> tuple[float, float]:
    """Low and high value of a plane value or span. Inputs: value. Outputs: (lo, hi)."""
    if isinstance(value, tuple):
        return min(value), max(value)
    return value, value


def _unit(v: tuple[float, float, float]) -> tuple[float, float, float] | None:
    """Unit vector, None for a zero vector. Inputs: v (Vec3). Outputs: Vec3 | None."""
    norm = math.sqrt(sum(c * c for c in v))
    return None if norm == 0.0 else (v[0] / norm, v[1] / norm, v[2] / norm)


def shape_bounds_m(shape: Shape) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Axis-aligned bounding box of a written shape, in the frame it is written in.

    Inputs: shape (Shape). Outputs: (low corner, high corner), m.
    Notes: never raises for a known shape. A disc or cylinder with a zero normal or axis
    gets the radius on every axis (rule G1 reports the shape).
    """
    if isinstance(shape, AlignedRect):
        spans = [_coord_bounds(c) for c in (shape.x_m, shape.y_m, shape.z_m)]
        return (spans[0][0], spans[1][0], spans[2][0]), (spans[0][1], spans[1][1], spans[2][1])
    if isinstance(shape, TiltedRect):
        c, u, v = shape.corner_m, shape.edge_u_m, shape.edge_v_m
        pts = [(c[k], c[k] + u[k], c[k] + v[k], c[k] + u[k] + v[k]) for k in range(3)]
        return (min(pts[0]), min(pts[1]), min(pts[2])), (max(pts[0]), max(pts[1]), max(pts[2]))
    if isinstance(shape, Triangle):
        c, u, v = shape.corner_m, shape.edge_u_m, shape.edge_v_m
        vert = [(c[k], c[k] + u[k], c[k] + v[k]) for k in range(3)]
        low = (min(vert[0]), min(vert[1]), min(vert[2]))
        return low, (max(vert[0]), max(vert[1]), max(vert[2]))
    if isinstance(shape, Disc):
        n, half = _unit(shape.normal.vector), 0.0
    elif isinstance(shape, Cylinder):
        n, half = _unit(shape.axis.vector), abs(0.5 * shape.length_m)
    else:
        raise ValueError(f"unknown shape {shape!r}")
    center, r = shape.center_m, abs(shape.radius_m)
    if n is None:
        ext = [r + half] * 3
    else:
        ext = [abs(n[k]) * half + r * math.sqrt(max(0.0, 1.0 - n[k] ** 2)) for k in range(3)]
    low = (center[0] - ext[0], center[1] - ext[1], center[2] - ext[2])
    return low, (center[0] + ext[0], center[1] + ext[1], center[2] + ext[2])


def footprint_area_m2(footprint: Footprint) -> float:
    """Area of the mount footprint. Inputs: footprint. Outputs: float, m^2."""
    return math.prod(aligned_spans_m(footprint.x_m, footprint.y_m, footprint.z_m))


def net_area_m2(surface: Surface, hole_areas_m2: Mapping[str, float]) -> float:
    """Area of a surface minus its holes.

    Inputs: surface (Surface); hole_areas_m2 (Mapping[str, float]): area of every
        surface id (and ``mount_footprint``) that may be a hole.
    Outputs: float, m^2. A hole id that is not in the map counts as zero.
    """
    holes = sum(hole_areas_m2.get(hole, 0.0) for hole in surface.masked_by)
    return shape_area_m2(surface.shape) - holes

"""Static rules on the fasteners and joints of a graph as written: J1, J2, T4 per joint,
and S3, S4, S5 of their records.

``expand_joints`` has already turned every bolt into a node and conductors (records with
``origin`` set). Those records are checked here once, on what the author wrote, so a bad
part of ``head`` is one finding, not one per bolt.

Non-obvious behaviour:
    - J1 (ERROR): an unknown fastener; an empty ``head``, ``thread``, ``contact`` (when
      written) or ``bolts``; a bolt whose ``a`` or ``b`` is no written node (``b`` may be
      ``mount``: the bolt threads into the mount, a mount leg); ``a`` equal to ``b``;
      ``a`` equal to ``mount``.
    - J2 (WARN): ``at_m`` of a bolt more than ``J2_TOL_M`` outside the bounding box of
      the surfaces of node ``a`` (both in the body frame as written). Skipped when ``a``
      has no surfaces.
    - The parts of ``head``, ``thread`` and ``contact`` get the S4 and S5 of conductor
      parts at ``joints[J].head[i]`` and so on; a fastener S4 (material), S5 (mass above
      0) and, through ``graph_prov``, S6. ``poses`` of a joint as on a conductor.
    - T4 (INFO) once per joint: its bolts have no surfaces.
    - Rule J3 (a generated id equal to a written id) is in ``validate_graph``, which
      holds the id namespace.

Functions: check_joints, check_poses.

Satisfies: work package A (joints and fasteners).
"""

from collections.abc import Sequence

from .derive import shape_bounds_m
from .graph_schema import MOUNT, Graph, Joint
from .validate_common import Out, check_id, check_parts, check_unique

J2_TOL_M = 0.005


def check_poses(out: Out, path: str, poses: Sequence[str], graph: Graph) -> None:
    """S4 and S5 of a ``poses`` list (conductor or joint).

    Inputs: out; path (str): path of the list; poses; graph. Outputs: None.
    """
    if not poses:
        out.add("S5", path, "poses is empty; name at least one pose or leave the key out.")
    seen: set[str] = set()
    for pose in poses:
        if pose in seen:
            out.add("S5", path, f"pose '{pose}' is named twice; name each pose once.")
        seen.add(pose)
        if pose not in graph.poses:
            out.add("S4", path, f"pose '{pose}' is not in 'poses'; correct the name.")


def _outside_m(point: tuple[float, float, float], node: str, graph: Graph) -> float | None:
    """Distance of a point outside the bounding box of a node's surfaces.

    Inputs: point (Vec3); node (str); graph. Outputs: float, m (0 inside); None when the
        node has no surfaces or does not exist.
    """
    found = next((n for n in graph.nodes if n.id == node), None)
    if found is None or not found.surfaces:
        return None
    boxes = [shape_bounds_m(s.shape) for s in found.surfaces]
    low = [min(b[0][k] for b in boxes) for k in range(3)]
    high = [max(b[1][k] for b in boxes) for k in range(3)]
    return max(max(low[k] - point[k], point[k] - high[k], 0.0) for k in range(3))


def _check_bolts(out: Out, base: str, joint: Joint, written: set[str], graph: Graph) -> None:
    """J1 and J2 of the bolts of one joint.

    Inputs: out; base (str): ``joints[<id>]``; joint; written (set[str]): written node
        ids; graph. Outputs: None.
    """
    if not joint.bolts:
        out.add("J1", f"{base}.bolts", "the joint has no bolts; add at least one.")
    for i, bolt in enumerate(joint.bolts):
        path = f"{base}.bolts[{i}]"
        if bolt.a == MOUNT:
            out.add("J1", f"{path}.a", "'mount' can only be end 'b' (the bolt threads into it).")
        elif bolt.a not in written:
            out.add("J1", f"{path}.a", f"node '{bolt.a}' does not exist; correct the name.")
        if bolt.b != MOUNT and bolt.b not in written:
            out.add("J1", f"{path}.b", f"node '{bolt.b}' does not exist; correct the name.")
        if bolt.a == bolt.b:
            out.add("J1", path, "'a' and 'b' are the same node; a bolt joins two nodes.")
        outside = _outside_m(bolt.at_m, bolt.a, graph)
        if outside is not None and outside > J2_TOL_M:
            out.add(
                "J2",
                f"{path}.at_m",
                f"the bolt is {outside * 1000.0:.1f} mm outside the surfaces of "
                f"'{bolt.a}'; check at_m or the node.",
            )


def check_joints(out: Out, graph: Graph) -> None:
    """Rules on the fasteners and joints of a graph (see the module notes).

    Inputs: out (Out); graph (Graph): after ``expand_joints``. Outputs: None.
    """
    for fid, fastener in graph.fasteners.items():
        path = f"fasteners.{fid}"
        check_id(out, path, fid, "fastener id")
        if fastener.material not in graph.materials:
            out.add(
                "S4",
                f"{path}.material",
                f"material '{fastener.material}' is not defined; add it to 'materials' "
                "or correct the name.",
            )
        if fastener.mass_kg <= 0.0:
            out.add("S5", f"{path}.mass_kg", "mass_kg must be above 0.")
    written = {node.id for node in graph.nodes if node.origin is None}
    entries: list[tuple[str, str]] = []
    for joint in graph.joints:
        base = f"joints[{joint.id}]"
        check_id(out, base, joint.id, "joint id")
        entries.append((joint.id, base))
        if joint.fastener not in graph.fasteners:
            out.add(
                "J1",
                f"{base}.fastener",
                f"fastener '{joint.fastener}' is not in 'fasteners'; add it or correct the name.",
            )
        lists = [("head", joint.head), ("thread", joint.thread)]
        if joint.contact is not None:
            lists.append(("contact", joint.contact))
        for key, parts in lists:
            if not parts:
                out.add(
                    "J1",
                    f"{base}.{key}",
                    f"'{key}' is empty; give at least one part"
                    + (" or leave the key out." if key == "contact" else "."),
                )
            check_parts(out, f"{base}.{key}", parts, graph.materials)
        _check_bolts(out, base, joint, written, graph)
        if joint.poses is not None:
            check_poses(out, f"{base}.poses", joint.poses, graph)
        if joint.bolts and joint.head and joint.thread:
            out.add(
                "T4",
                base,
                "the bolts of the joint have no surface; they exchange heat by conduction only.",
            )
    check_unique(out, entries, "joint id")

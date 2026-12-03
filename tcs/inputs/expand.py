"""Bolted joints of a graph -> ordinary nodes and conductors (``expand_joints``).

A joint (``joints`` of a graph file) names a fastener of the ``fasteners`` table, the series
parts of the head leg, the thread leg and, optionally, the plate-to-plate contact of one
bolt, and its bolts (``at_m``, ``a``: the node the head bears on, ``b``: the node it
threads into). ``expand_joints`` runs right after the reader and before validation, so
validation, derive, the Assembler, resolve and ``diff`` step 2 see only nodes and
conductors.

For bolt n (from 1, in file order) of joint J it makes:
    - node ``J_n``: label ``"J bolt n"``, the group of node ``a``, ``at_m`` of the bolt,
      one mass item from the fastener (``what`` = the fastener id, its material and
      ``mass_kg``), no surfaces, no limits;
    - conductor ``J_n_head`` from ``a`` to ``J_n`` with the ``head`` parts;
    - conductor ``J_n_thread`` from ``J_n`` to ``b`` with the ``thread`` parts.
With ``contact``, one conductor ``J_contact_k`` (k from 1) per distinct ordered pair
(a, b) of the joint's bolts, in order of first use, from ``a`` to ``b``: the contact parts
with ``count`` multiplied by the number of bolts of that pair. A series chain with every
part conductance times N conducts N times the chain (``1 / sum(1 / (N g_i)) = N / sum(1 /
g_i)``), so this is exactly N chains in parallel and needs no other field.

Non-obvious behaviour:
    - Generated nodes come after the written nodes, generated conductors after the
      written conductors: per joint in file order, head and thread of each bolt in bolt
      order, then the contacts of the joint. The result is deterministic.
    - Every generated record keeps provenance: the node and the conductors carry the
      joint's tag/src/note, the mass item the fastener's, the parts their own. ``origin``
      holds the path of what the author wrote (``joints[J].bolts[i]`` with the 0-based
      index the loader uses in its own paths, or ``joints[J]`` for a contact), so a
      finding on a generated record points there.
    - The joint's ``poses`` is copied to all of its conductors.
    - Never raises: an unknown fastener gives a node without mass items, unknown nodes
      stay as written; rule J1 reports them. A joint with an empty ``head`` or
      ``thread`` makes nothing (J1), an empty ``contact`` no contact (J1).
    - A graph without joints is returned unchanged (the same object).

Functions: expand_joints, bolt_node_id.

Satisfies: work package A (joints and fasteners).
"""

from dataclasses import replace

from .graph_schema import ConductorDef, Graph, GraphNode, Joint, MassItem


def bolt_node_id(joint_id: str, n: int) -> str:
    """Id of the node of bolt n of a joint. Inputs: joint_id (str); n (int), from 1.

    Outputs: str: ``<joint>_<n>``.
    """
    return f"{joint_id}_{n}"


def bolt_origin(joint_id: str, index: int) -> str:
    """Path of a written bolt. Inputs: joint_id (str); index (int), from 0.

    Outputs: str: ``joints[<joint>].bolts[<index>]``.
    """
    return f"joints[{joint_id}].bolts[{index}]"


def _expand(
    joint: Joint, graph: Graph, groups: dict[str, str | None]
) -> tuple[list[GraphNode], list[ConductorDef]]:
    """Nodes and conductors of one joint (see the module notes).

    Inputs: joint (Joint); graph (Graph): for the fastener table; groups (dict[str,
        str | None]): group by written node id.
    Outputs: (nodes, conductors) of the joint.
    """
    if not joint.head or not joint.thread:
        return [], []
    fastener = graph.fasteners.get(joint.fastener)
    mass: tuple[MassItem, ...] = ()
    if fastener is not None:
        mass = (MassItem(fastener.id, fastener.material, fastener.mass_kg, None, fastener.prov),)
    nodes: list[GraphNode] = []
    conds: list[ConductorDef] = []
    pairs: dict[tuple[str, str], int] = {}
    for index, bolt in enumerate(joint.bolts):
        n = index + 1
        nid = bolt_node_id(joint.id, n)
        origin = bolt_origin(joint.id, index)
        label = f"{joint.id} bolt {n}"
        group = groups.get(bolt.a)
        nodes.append(
            GraphNode(nid, label, group, None, mass, None, (), joint.prov, bolt.at_m, origin)
        )
        for leg, a, b, parts in (
            ("head", bolt.a, nid, joint.head),
            ("thread", nid, bolt.b, joint.thread),
        ):
            conds.append(
                ConductorDef(f"{nid}_{leg}", a, b, parts, None, joint.prov, joint.poses, origin)
            )
        pairs[(bolt.a, bolt.b)] = pairs.get((bolt.a, bolt.b), 0) + 1
    if joint.contact:
        base = f"joints[{joint.id}]"
        for k, ((a, b), count) in enumerate(pairs.items(), start=1):
            parts = tuple(replace(p, count=p.count * count) for p in joint.contact)
            cid = f"{joint.id}_contact_{k}"
            conds.append(ConductorDef(cid, a, b, parts, None, joint.prov, joint.poses, base))
    return nodes, conds


def expand_joints(graph: Graph) -> Graph:
    """Expand every joint of a graph into nodes and conductors (see the module notes).

    Inputs: graph (Graph): as read. Outputs: Graph: the same object when it has no
        joints; else a copy with the generated nodes and conductors appended (``joints``
        and ``fasteners`` kept).
    """
    if not graph.joints:
        return graph
    groups = {node.id: node.group for node in graph.nodes}
    nodes = list(graph.nodes)
    conds = list(graph.conductors)
    for joint in graph.joints:
        more_nodes, more_conds = _expand(joint, graph, groups)
        nodes += more_nodes
        conds += more_conds
    return replace(graph, nodes=tuple(nodes), conductors=tuple(conds))

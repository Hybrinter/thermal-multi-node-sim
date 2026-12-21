"""Node ``at_m``, the ``fasteners`` table and ``joints``: reading, expansion into nodes and
conductors, the rules J1-J3 and their neighbours, ``fmt`` layout and provenance.

The graph ``jg`` is small: a plate (group ``arm``) and a port, one joint ``kp`` of three
M4 bolts (two from plate into port, one from port into plate) with head, thread and a
two-part contact.
"""

import copy
import json
from typing import Any

import pytest

from tcs.inputs.derive import conductor_g_w_per_k, graph_totals
from tcs.inputs.expand import expand_joints
from tcs.inputs.fmt import format_json, format_text, is_canonical
from tcs.inputs.graph_schema import Graph
from tcs.inputs.load import graph_from_text
from tcs.inputs.validate import validate_graph
from tcs.inputs.validate_tables import provenance_table
from tcs.types import Finding, Severity

T = "ASSUMED"
PLATE = {"id": "ps", "normal": "+z", "x_m": [0.0, 0.1], "y_m": [0.0, 0.1], "z_m": 0.0,
         "finish": "f", "tag": T}  # fmt: skip
PORT = {"id": "qs", "normal": "-z", "x_m": [0.0, 0.1], "y_m": [0.0, 0.1], "z_m": -0.01,
        "finish": "f", "tag": T}  # fmt: skip
JOINT: dict[str, Any] = {
    "id": "kp", "fastener": "m4",
    "head": [{"what": "head", "g_w_per_k": 0.5, "tag": T}],
    "thread": [{"what": "thread", "g_w_per_k": 1.0, "tag": T}],
    "contact": [{"g_w_per_k": 0.2, "tag": T}, {"material": "al", "section_m": [0.01, 0.01],
                                               "length_m": 0.01, "tag": T}],
    "bolts": [{"at_m": [0.01, 0.01, 0.0], "a": "plate", "b": "port"},
              {"at_m": [0.09, 0.01, 0.0], "a": "plate", "b": "port"},
              {"at_m": [0.05, 0.09, -0.01], "a": "port", "b": "plate"}],
    "tag": T, "note": "three M4",
}  # fmt: skip
GRAPH: dict[str, Any] = {
    "schema": "tcs-graph/1", "name": "jg", "description": "d", "frame": "body",
    "totals": {"mass_kg": 0.156, "tag": T},
    "materials": {"al": {"cp_j_per_kg_k": 900.0, "k_w_per_m_k": 167.0, "tag": T},
                  "ss304": {"cp_j_per_kg_k": 500.0, "tag": T}},
    "finishes": {"f": {"absorptance": 0.3, "emittance": 0.8, "tag": T}},
    "poses": {"p": {}, "q": {"group": "arm", "axis": "+z", "angle_deg": 90.0}},
    "power": [],
    "nodes": [
        {"id": "plate", "group": "arm", "at_m": [0.1, 0.0, 0.0],
         "mass": [{"material": "al", "mass_kg": 0.1, "tag": T}], "surfaces": [PLATE]},
        {"id": "port", "mass": [{"material": "al", "mass_kg": 0.05, "tag": T}],
         "surfaces": [PORT]},
    ],
    "conductors": [],
    "fasteners": {"m4": {"material": "ss304", "mass_kg": 0.002, "tag": "DERIVED",
                         "src": "M4x12 A2 with washer"}},
    "joints": [JOINT],
}  # fmt: skip


def raw_graph() -> dict[str, Any]:
    """A fresh copy of the graph ``jg``."""
    return copy.deepcopy(GRAPH)


def load(raw: dict[str, Any]) -> tuple[Graph | None, tuple[Finding, ...]]:
    """Format, load and expand a raw graph."""
    loaded = graph_from_text(format_json(raw), "jg.json")
    return loaded.value, loaded.findings


def loaded(raw: dict[str, Any]) -> Graph:
    """The loaded graph of a raw graph that loads without loader findings."""
    graph, findings = load(raw)
    assert graph is not None and findings == (), findings
    return graph


def found(raw: dict[str, Any]) -> list[tuple[str, Severity, str]]:
    """(rule, severity, object) of the graph rules, without the T4 of the joint."""
    out = validate_graph(loaded(raw))
    return [(f.rule, f.severity, f.obj) for f in out if f.rule != "T4" or "joints" not in f.obj]


def test_at_m_is_read_and_left_out_when_absent() -> None:
    """``at_m`` of a node is a tuple of floats; a node without it has None."""
    graph = loaded(raw_graph())
    nodes = {n.id: n for n in graph.nodes}
    assert nodes["plate"].at_m == (0.1, 0.0, 0.0) and nodes["port"].at_m is None


@pytest.mark.parametrize(
    "text",
    ['"at_m": [0.1, 0.0]', '"at_m": "here"', '"at_m": [0.1, 0.0, 1e999]', '"at_m": [1, 2, true]'],
)
def test_bad_at_m_is_s2(text: str) -> None:
    """Not 3 finite numbers: S2 on the key of the node."""
    raw = format_json(raw_graph()).replace('"at_m": [0.1, 0.0, 0.0]', text)
    result = graph_from_text(raw, "jg.json")
    assert result.value is None
    assert [(f.rule, f.obj) for f in result.findings if f.rule == "S2"] == [
        ("S2", "jg.json:nodes[plate].at_m")
    ]


def test_expansion_ids_order_and_counts() -> None:
    """One node per bolt after the written nodes; head and thread per bolt, then one
    contact per distinct ordered (a, b) pair."""
    graph = loaded(raw_graph())
    assert [n.id for n in graph.nodes] == ["plate", "port", "kp_1", "kp_2", "kp_3"]
    assert [(c.id, c.a, c.b) for c in graph.conductors] == [
        ("kp_1_head", "plate", "kp_1"), ("kp_1_thread", "kp_1", "port"),
        ("kp_2_head", "plate", "kp_2"), ("kp_2_thread", "kp_2", "port"),
        ("kp_3_head", "port", "kp_3"), ("kp_3_thread", "kp_3", "plate"),
        ("kp_contact_1", "plate", "port"), ("kp_contact_2", "port", "plate"),
    ]  # fmt: skip
    assert loaded(raw_graph()) == graph
    bolt = graph.nodes[2]
    assert bolt.label == "kp bolt 1" and bolt.at_m == (0.01, 0.01, 0.0)
    assert bolt.surfaces == () and bolt.limits is None and bolt.prov.note == "three M4"
    (item,) = bolt.mass
    assert (item.what, item.material, item.mass_kg, item.prov.tag) == (
        "m4",
        "ss304",
        0.002,
        "DERIVED",
    )
    assert [c.origin for c in graph.conductors[:3]] == ["joints[kp].bolts[0]"] * 2 + [
        "joints[kp].bolts[1]"
    ]
    assert graph.conductors[-1].origin == "joints[kp]"
    assert len(graph.joints) == 1 and set(graph.fasteners) == {"m4"}


def test_bolt_takes_the_group_of_node_a() -> None:
    """The bolt node is in the group of the node its head bears on."""
    groups = {n.id: n.group for n in loaded(raw_graph()).nodes}
    assert groups["kp_1"] == groups["kp_2"] == "arm" and groups["kp_3"] is None


def test_contact_multiplier_is_n_parallel_chains() -> None:
    """Two bolts plate -> port: the contact conducts exactly twice one chain."""
    graph = loaded(raw_graph())
    conds = {c.id: c for c in graph.conductors}
    one = 1.0 / (1.0 / 0.2 + 1.0 / (167.0 * 1e-4 / 0.01))
    two = conductor_g_w_per_k(conds["kp_contact_1"], graph.materials)
    single = conductor_g_w_per_k(conds["kp_contact_2"], graph.materials)
    assert two == pytest.approx(2.0 * one, rel=1e-14)
    assert single == pytest.approx(one, rel=1e-14)
    assert [p.count for p in conds["kp_contact_1"].parts] == [2, 2]


def test_no_contact_and_poses_copied() -> None:
    """Without ``contact`` there is no contact conductor; ``poses`` of the joint is on
    every conductor it makes."""
    raw = raw_graph()
    del raw["joints"][0]["contact"]
    raw["joints"][0]["poses"] = ["q"]
    graph = loaded(raw)
    assert [c.id for c in graph.conductors][-1] == "kp_3_thread"
    assert all(c.poses == ("q",) for c in graph.conductors)


def test_graph_without_joints_is_unchanged() -> None:
    """``expand_joints`` returns the graph itself when it has no joints."""
    raw = raw_graph()
    del raw["joints"], raw["fasteners"]
    graph = loaded(raw)
    assert expand_joints(graph) is graph
    assert [n.id for n in graph.nodes] == ["plate", "port"] and graph.conductors == ()


def test_clean_graph_has_one_t4_per_joint() -> None:
    """The graph has no finding but the T4 of the joint (not one per bolt node); the two
    contacts of the joint (bolts both ways between plate and port) are no S7 pair."""
    findings = validate_graph(loaded(raw_graph()))
    assert [(f.rule, f.obj) for f in findings] == [("T4", "jg.json:joints[kp]")]


def test_m1_counts_the_bolts() -> None:
    """The stated total holds the three bolts; without them it is 4 percent off."""
    assert graph_totals(loaded(raw_graph())).mass_kg == pytest.approx(0.156)
    raw = raw_graph()
    raw["totals"]["mass_kg"] = 0.15
    assert found(raw) == [("M1", Severity.WARN, "jg.json:totals.mass_kg")]


@pytest.mark.parametrize(
    ("path", "value", "obj"),
    [
        (("fastener",), "m5", "joints[kp].fastener"),
        (("bolts", 0, "a"), "nope", "joints[kp].bolts[0].a"),
        (("bolts", 1, "b"), "nope", "joints[kp].bolts[1].b"),
        (("bolts", 0, "a"), "mount", "joints[kp].bolts[0].a"),
        (("bolts", 2, "b"), "port", "joints[kp].bolts[2]"),
        (("head",), [], "joints[kp].head"),
        (("thread",), [], "joints[kp].thread"),
        (("contact",), [], "joints[kp].contact"),
    ],
)
def test_j1(path: tuple[str | int, ...], value: str | list[Any], obj: str) -> None:
    """Each J1 case is one ERROR at the path of what the author wrote."""
    raw = raw_graph()
    target: Any = raw["joints"][0]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    j1 = [(rule, sev, o) for rule, sev, o in found(raw) if rule == "J1"]
    assert j1 == [("J1", Severity.ERROR, f"jg.json:{obj}")]


def test_j1_no_bolts() -> None:
    """An empty bolt list is J1 and makes nothing."""
    raw = raw_graph()
    raw["joints"][0]["bolts"] = []
    graph = loaded(raw)
    assert [n.id for n in graph.nodes] == ["plate", "port"] and graph.conductors == ()
    j1 = [f for f in found(raw) if f[0] == "J1"]
    assert j1 == [("J1", Severity.ERROR, "jg.json:joints[kp].bolts")]


def test_j2_bolt_outside_its_node() -> None:
    """A bolt 6 mm beyond the plate is J2; 4 mm is within the tolerance."""
    raw = raw_graph()
    raw["joints"][0]["bolts"][0]["at_m"] = [0.106, 0.01, 0.0]
    assert found(raw) == [("J2", Severity.WARN, "jg.json:joints[kp].bolts[0].at_m")]
    raw["joints"][0]["bolts"][0]["at_m"] = [0.104, 0.01, 0.0]
    assert found(raw) == []


def test_j2_skipped_without_surfaces() -> None:
    """Node a without surfaces: no J2."""
    raw = raw_graph()
    raw["nodes"][0]["surfaces"] = []
    raw["joints"][0]["bolts"][0]["at_m"] = [5.0, 5.0, 5.0]
    assert not [f for f in found(raw) if f[0] == "J2"]


def test_j3_generated_id_taken() -> None:
    """A written node with the id of a bolt node: J3 at the bolt, no S3."""
    raw = raw_graph()
    raw["nodes"].append({"id": "kp_2", "mass": [{"material": "al", "mass_kg": 0.004, "tag": T}],
                         "surfaces": [dict(PORT, id="extra", z_m=-0.05)]})  # fmt: skip
    raw["totals"]["mass_kg"] = 0.16
    assert found(raw) == [("J3", Severity.ERROR, "jg.json:joints[kp].bolts[1]")]


def test_fastener_rules() -> None:
    """A fastener needs a known material (S4), a positive mass (S5) and a tag (S6)."""
    raw = raw_graph()
    raw["fasteners"]["m4"] = {"material": "steel", "mass_kg": 0.0}
    del raw["totals"]
    assert sorted(found(raw)) == [
        ("S4", Severity.ERROR, "jg.json:fasteners.m4.material"),
        ("S5", Severity.ERROR, "jg.json:fasteners.m4.mass_kg"),
        ("S6", Severity.ERROR, "jg.json:fasteners.m4"),
    ]


def test_part_findings_once_per_joint() -> None:
    """A bad head part is one S5 at ``joints[kp].head[0]``, not one per bolt; a missing
    part tag one S6."""
    raw = raw_graph()
    raw["joints"][0]["head"][0]["count"] = 0
    del raw["joints"][0]["thread"][0]["tag"]
    assert found(raw) == [
        ("S5", Severity.ERROR, "jg.json:joints[kp].head[0].count"),
        ("S6", Severity.ERROR, "jg.json:joints[kp].thread[0]"),
    ]


def test_generated_conductor_finding_points_at_the_joint() -> None:
    """S7 of a generated contact above 100 W/K is reported at the joint."""
    raw = raw_graph()
    raw["joints"][0]["contact"] = [{"g_w_per_k": 80.0, "tag": T}]
    assert found(raw) == [("S7", Severity.WARN, "jg.json:joints[kp]")]


def test_joint_poses_checked_once() -> None:
    """An unknown pose of a joint is one S4 at the joint's ``poses``."""
    raw = raw_graph()
    raw["joints"][0]["poses"] = ["nope"]
    assert found(raw) == [("S4", Severity.ERROR, "jg.json:joints[kp].poses")]


def test_joint_id_rules() -> None:
    """A badly formed joint id is S3."""
    raw = raw_graph()
    raw["joints"][0]["id"] = "KP"
    assert ("S3", Severity.ERROR, "jg.json:joints[KP]") in found(raw)


def test_provenance_lists_a_joint_once() -> None:
    """P1 lists the joint and its parts, never the bolt nodes or their conductors."""
    table = provenance_table(loaded(raw_graph()), (), None)
    objs = [row.obj for row in table.assumed_open]
    assert "jg.json:joints[kp]" in objs and "jg.json:joints[kp].head[0]" in objs
    assert not [o for o in objs if "kp_" in o]
    assert table.counts["DERIVED"] == 1


def test_fmt_layout_of_joints() -> None:
    """Fasteners and joints come last, one record per line; a joint expands its lists
    one item per line, one bolt per line; ``at_m`` follows ``group``."""
    text = format_json(raw_graph())
    assert format_text(text) == text and is_canonical(text)
    lines = text.splitlines()
    keys = [line[3:].split('"')[0] for line in lines if line.startswith('  "')]
    assert keys[-3:] == ["conductors", "fasteners", "joints"]
    assert '    {"id": "plate", "group": "arm", "at_m": [0.1, 0.0, 0.0],' in lines
    start = lines.index('  "joints": [')
    assert lines[start + 1 : start + 4] == [
        '    {"id": "kp", "fastener": "m4", "tag": "ASSUMED", "note": "three M4",',
        '     "head": [',
        '       {"what": "head", "g_w_per_k": 0.5, "tag": "ASSUMED"}',
    ]
    assert '       {"a": "plate", "b": "port", "at_m": [0.01, 0.01, 0.0]},' in lines
    assert lines[start - 2] == (
        '    "m4": {"material": "ss304", "mass_kg": 0.002, "tag": "DERIVED", '
        '"src": "M4x12 A2 with washer"}'
    )
    reordered = json.loads(text)
    reordered["joints"][0] = dict(reversed(list(reordered["joints"][0].items())))
    assert format_json(reordered) == text


def test_unknown_joint_key_is_s2() -> None:
    """A key a joint does not know is S2."""
    raw = raw_graph()
    raw["joints"][0]["washer"] = True
    graph, findings = load(raw)
    assert graph is None
    assert [(f.rule, f.obj) for f in findings] == [("S2", "jg.json:joints[kp].washer")]

"""Tests of ``diff`` step 1: records of two graph files."""

import copy
import json
from pathlib import Path

from tcs.inputs.load_json import Json, parse_json
from tcs.resolve.diff import ChangeKind, Group
from tcs.resolve.diff_records import compare_records, list_keys

BASELINE = Path(__file__).resolve().parents[2] / "graphs" / "baseline.json"


def _graph() -> dict[str, Json]:
    """A small graph as parsed JSON."""
    return {
        "schema": "tcs-graph/1",
        "name": "small",
        "materials": {"al": {"cp_j_per_kg_k": 896.0, "tag": "GIVEN"}},
        "finishes": {
            "white": {"absorptance": {"bol": 0.2, "eol": 0.3}, "emittance": 0.85, "tag": "GIVEN"}
        },
        "poses": {"operating": {}},
        "power": [{"node": "box", "w": {"imaging": 5.0}, "tag": "GIVEN"}],
        "mount": {"node": "box", "footprint": {"id": "mount_footprint", "z_m": 0.0}},
        "nodes": [
            {
                "id": "box",
                "label": "Box",
                "mass": [
                    {"what": "bolt", "material": "al", "mass_kg": 0.01},
                    {"what": "bolt", "material": "al", "mass_kg": 0.02},
                    {"material": "al", "mass_kg": 0.5},
                ],
                "limits": {"hot_survival_c": 70.0},
                "surfaces": [
                    {
                        "id": "top",
                        "normal": "+z",
                        "x_m": [0.0, 0.1],
                        "finish": "white",
                        "tag": "GIVEN",
                    }
                ],
            },
            {"id": "lid", "label": "Lid", "mass": [], "surfaces": []},
        ],
        "conductors": [
            {"id": "c1", "a": "box", "b": "lid", "parts": [{"what": "screw", "g_w_per_k": 1}]}
        ],
    }


def _groups(a: Json, b: Json) -> dict[str, Group]:
    """Groups by title."""
    return {g.title: g for g in compare_records(a, b)}


def _changed(a: Json, b: Json) -> dict[str, list[str]]:
    """Group title -> item names of every non-empty group."""
    return {t: [i.item for i in g.items] for t, g in _groups(a, b).items() if g.items}


def test_identical_graphs_give_no_change() -> None:
    """Same graph: every group present and empty."""
    groups = compare_records(_graph(), _graph())
    assert [g.title for g in groups][:3] == ["graph", "materials", "finishes"]
    assert all(not g.items for g in groups)


def test_int_equals_float() -> None:
    """1 and 1.0 are the same number."""
    b = _graph()
    b["conductors"] = json.loads(
        json.dumps(b["conductors"]).replace('"g_w_per_k": 1', '"g_w_per_k": 1.0')
    )
    assert _changed(_graph(), b) == {}


def test_field_changes_with_both_values() -> None:
    """A changed mass item, nested power and limits are reported field by field."""
    a = _graph()
    b = copy.deepcopy(a)
    nodes = b["nodes"]
    assert isinstance(nodes, list) and isinstance(nodes[0], dict)
    box = nodes[0]
    mass = box["mass"]
    assert isinstance(mass, list) and isinstance(mass[1], dict)
    mass[1]["mass_kg"] = 0.03
    box["limits"] = {"hot_survival_c": 60.0}
    b["power"] = [{"node": "box", "w": {"imaging": 6.0}, "tag": "GIVEN"}]
    groups = _groups(a, b)
    item = groups["mass items"].items[0]
    assert item.item == "box/bolt#2" and item.kind is ChangeKind.CHANGED
    assert (item.fields[0].name, item.fields[0].a, item.fields[0].b) == ("mass_kg", "0.02", "0.03")
    assert groups["power"].items[0].fields[0].name == "w.imaging"
    assert groups["limits"].items[0].fields[0].name == "hot_survival_c"
    assert set(_changed(a, b)) == {"mass items", "power", "limits"}


def test_added_removed_and_moved_surface() -> None:
    """A node removed, a conductor added, a surface moved to another node."""
    a = _graph()
    b = copy.deepcopy(a)
    nodes = b["nodes"]
    assert isinstance(nodes, list) and isinstance(nodes[0], dict) and isinstance(nodes[1], dict)
    nodes[1]["surfaces"] = nodes[0]["surfaces"]
    nodes[0]["surfaces"] = []
    conductors = b["conductors"]
    assert isinstance(conductors, list)
    conductors.append({"id": "c2", "a": "lid", "b": "box", "parts": []})
    groups = _groups(a, b)
    surface = groups["surfaces"].items[0]
    assert surface.item == "top" and surface.fields[0].name == "node"
    assert (surface.fields[0].a, surface.fields[0].b) == ('"box"', '"lid"')
    added = groups["conductors"].items[0]
    assert added.kind is ChangeKind.ADDED and added.item == "c2" and '"a": "lid"' in added.detail
    b2 = copy.deepcopy(a)
    nodes2 = b2["nodes"]
    assert isinstance(nodes2, list)
    nodes2.pop()
    removed = _groups(a, b2)["nodes"].items[0]
    assert removed.kind is ChangeKind.REMOVED and removed.item == "lid"


def test_list_keys_names() -> None:
    """Repeated and missing ``what`` get stable names."""
    items: list[dict[str, Json]] = [{"what": "x"}, {"what": "x"}, {}, {"what": "y"}]
    assert list_keys(items, "n") == ["n/x", "n/x#2", "n/#3", "n/y"]


def test_baseline_edited_copy_reports_exactly_the_edits(edited_graph: Path) -> None:
    """End to end: name, one mass, one conductor part and one surface size, nothing else."""
    a, _ = parse_json(BASELINE.read_text(encoding="utf-8"))
    b, _ = parse_json(edited_graph.read_text(encoding="utf-8"))
    groups = _groups(a, b)
    found = {
        (t, i.item, f.name, f.a, f.b) for t, g in groups.items() for i in g.items for f in i.fields
    }
    assert found == {
        ("graph", "graph", "name", '"baseline"', '"edited"'),
        ("mass items", "vis_camera/camera", "mass_kg", "0.065", "0.08"),
        ("conductor parts", "eps_kick/4 x M3", "g_w_per_k", "1.0", "1.5"),
        ("surfaces", "shield_outer", "z_m", "[0.0457, 0.1411]", "[0.05, 0.1411]"),
    }
    assert all(i.kind is ChangeKind.CHANGED for g in groups.values() for i in g.items)


def test_finish_absorptance_per_life_and_min_temp() -> None:
    """A finish reports its life absorptance and a new minimum temperature; a surface its
    new finish."""
    a = _graph()
    b = copy.deepcopy(a)
    b["finishes"] = {
        "white": {
            "absorptance": {"bol": 0.2, "eol": 0.35},
            "emittance": 0.85,
            "min_temp_c": -60.0,
            "tag": "GIVEN",
        },
        "black": {"absorptance": 0.95, "emittance": 0.88, "tag": "GIVEN"},
    }
    nodes = b["nodes"]
    assert isinstance(nodes, list) and isinstance(nodes[0], dict)
    surfaces = nodes[0]["surfaces"]
    assert isinstance(surfaces, list) and isinstance(surfaces[0], dict)
    surfaces[0]["finish"] = "black"
    groups = _groups(a, b)
    white, black = groups["finishes"].items
    assert white.item == "white" and white.kind is ChangeKind.CHANGED
    found = {(f.name, f.a, f.b) for f in white.fields}
    assert found == {("absorptance.eol", "0.3", "0.35"), ("min_temp_c", "(absent)", "-60.0")}
    assert black.kind is ChangeKind.ADDED and black.item == "black"
    surface = groups["surfaces"].items[0]
    assert [(f.name, f.a, f.b) for f in surface.fields] == [("finish", '"white"', '"black"')]


def _controlled() -> dict[str, Json]:
    """The small graph with two control schemes, the first with one rule."""
    graph = _graph()
    graph["controls"] = {
        "latch": {
            "default": {"sunlit": "imaging", "eclipse": "off"},
            "tag": "ASSUMED",
            "rules": [
                {
                    "id": "hot",
                    "mode": "off",
                    "sense": ["box"],
                    "limit": "hot_survival_c",
                    "trip_offset_k": -2.0,
                    "reset_offset_k": -5.0,
                }
            ],
        },
        "plain": {"default": {"sunlit": "imaging", "eclipse": "imaging"}, "tag": "ASSUMED"},
    }
    return graph


def _latch_rules(graph: dict[str, Json]) -> list[Json]:
    """The rule list of the latch scheme."""
    controls = graph["controls"]
    assert isinstance(controls, dict) and isinstance(controls["latch"], dict)
    rules = controls["latch"]["rules"]
    assert isinstance(rules, list)
    return rules


def test_controls_group_after_power() -> None:
    """Schemes form their own group between power and mount; unchanged schemes give
    nothing."""
    titles = [g.title for g in compare_records(_controlled(), _controlled())]
    assert titles[titles.index("power") : titles.index("power") + 3] == [
        "power",
        "controls",
        "mount",
    ]
    assert _changed(_controlled(), _controlled()) == {}


def test_controls_changed_trip_offset() -> None:
    """A changed trip offset is one field of the scheme, by rule position."""
    b = _controlled()
    rule = _latch_rules(b)[0]
    assert isinstance(rule, dict)
    rule["trip_offset_k"] = -1.5
    assert _changed(_controlled(), b) == {"controls": ["latch"]}
    item = _groups(_controlled(), b)["controls"].items[0]
    assert item.kind is ChangeKind.CHANGED
    assert [(f.name, f.a, f.b) for f in item.fields] == [("rules[0].trip_offset_k", "-2.0", "-1.5")]


def test_controls_added_rule_and_default() -> None:
    """An added rule shows its fields as new; a changed default is a field of the scheme."""
    b = _controlled()
    _latch_rules(b).append({"id": "cold", "mode": "imaging", "limit": "cold_operating_c"})
    controls = b["controls"]
    assert isinstance(controls, dict) and isinstance(controls["plain"], dict)
    controls["plain"]["default"] = {"sunlit": "imaging", "eclipse": "off"}
    groups = _groups(_controlled(), b)
    assert _changed(_controlled(), b) == {"controls": ["latch", "plain"]}
    latch, plain = groups["controls"].items
    assert {(f.name, f.a, f.b) for f in latch.fields} == {
        ("rules[1].id", "(absent)", '"cold"'),
        ("rules[1].mode", "(absent)", '"imaging"'),
        ("rules[1].limit", "(absent)", '"cold_operating_c"'),
    }
    assert [(f.name, f.a, f.b) for f in plain.fields] == [("default.eclipse", '"imaging"', '"off"')]


def test_controls_added_and_removed_scheme() -> None:
    """A removed scheme and an added one are whole items of the controls group."""
    b = _controlled()
    controls = b["controls"]
    assert isinstance(controls, dict)
    controls["night"] = controls.pop("latch")
    items = _groups(_controlled(), b)["controls"].items
    assert [(i.kind, i.item) for i in items] == [
        (ChangeKind.REMOVED, "latch"),
        (ChangeKind.ADDED, "night"),
    ]
    assert '"trip_offset_k": -2.0' in items[0].detail
    assert set(_changed(_controlled(), b)) == {"controls"}


def test_baseline_without_its_scheme() -> None:
    """End to end: removing the controls of the example graph is one removed scheme and
    no change of the graph group."""
    a, _ = parse_json(BASELINE.read_text(encoding="utf-8"))
    b = copy.deepcopy(a)
    assert isinstance(b, dict)
    del b["controls"]
    assert _changed(a, b) == {"controls": ["latch"]}
    assert _groups(a, b)["controls"].items[0].kind is ChangeKind.REMOVED

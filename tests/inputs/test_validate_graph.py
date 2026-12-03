"""One mutation of the example per graph rule; each must give exactly that rule."""

import copy
from collections.abc import Callable
from typing import Any

import pytest

from tcs.inputs.validate import ValidationReport
from tcs.types import Finding, Severity

Mutate = Callable[[Any], list[Finding]]
Node = Callable[[dict[str, Any], str], dict[str, Any]]
Item = Callable[[list[dict[str, Any]], str], dict[str, Any]]
Run = Callable[[Any], ValidationReport]


def rules(findings: list[Finding]) -> set[str]:
    """Rule ids of a list of findings."""
    return {f.rule for f in findings}


def test_s3_bad_surface_id(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """An id that breaks the pattern is S3."""
    surface = get_node(example["graph"], "kick_stbd_rest")["surfaces"][1]
    surface["id"] = "Stbd_Inner"
    found = new_findings(example)
    assert rules(found) == {"S3"}
    assert found[0].obj.endswith("surfaces[Stbd_Inner]")


def test_s3_reserved_id(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """A reserved name is S3."""
    get_node(example["graph"], "kick_stbd_rest")["surfaces"][1]["id"] = "space"
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [
        ("S3", "baseline.json:nodes[kick_stbd_rest].surfaces[space]")
    ]


def test_s3_duplicate_id(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """A surface named like a node is S3 (one namespace); the later use in the file is
    reported: node plate comes after the surfaces of kick_stbd_rest."""
    get_node(example["graph"], "kick_stbd_rest")["surfaces"][1]["id"] = "plate"
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("S3", "baseline.json:nodes[plate]")]
    assert "used twice" in found[0].message


def test_s4_conductor_end(example: dict[str, Any], new_findings: Mutate, get_item: Item) -> None:
    """A conductor end that is no node is S4."""
    get_item(example["graph"]["conductors"], "shield_plate")["b"] = "nowhere"
    found = new_findings(example)
    assert rules(found) == {"S4"}
    assert found[0].obj == "baseline.json:conductors[shield_plate].b"


def test_s4_material(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """A mass item naming an unknown material is S4."""
    get_node(example["graph"], "eps")["mass"][0]["material"] = "unobtainium"
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("S4", "baseline.json:nodes[eps].mass[0].material")]


def test_s4_masked_by(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """A hole that is no payload surface is S4."""
    get_node(example["graph"], "kick_stbd_rest")["surfaces"][0]["masked_by"] = ["motor_outr"]
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [
        ("S4", "baseline.json:nodes[kick_stbd_rest].surfaces[stbd_outer].masked_by")
    ]


def test_s4_conductor_pose(example: dict[str, Any], new_findings: Mutate, get_item: Item) -> None:
    """A conductor pose that is no pose of the graph is S4."""
    get_item(example["graph"]["conductors"], "lock_vis")["poses"] = ["stowd"]
    found = new_findings(example)
    assert [(f.rule, f.severity, f.obj) for f in found] == [
        ("S4", Severity.ERROR, "baseline.json:conductors[lock_vis].poses")
    ]
    assert "'stowd'" in found[0].message


def test_s5_conductor_poses(example: dict[str, Any], new_findings: Mutate, get_item: Item) -> None:
    """An empty pose list of a conductor is S5, and so is a pose named twice."""
    lock = get_item(example["graph"]["conductors"], "lock_swir")
    lock["poses"] = []
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("S5", "baseline.json:conductors[lock_swir].poses")]
    assert "empty" in found[0].message
    lock["poses"] = ["stowed", "stowed"]
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("S5", "baseline.json:conductors[lock_swir].poses")]
    assert "twice" in found[0].message


def test_conductor_of_one_pose_counts_for_the_topology(
    example: dict[str, Any], new_findings: Mutate
) -> None:
    """T4 counts a conductor of any pose: without the C-mount the SWIR lens is still tied
    by its launch-lock contact, which exists when stowed only."""
    conductors = example["graph"]["conductors"]
    example["graph"]["conductors"] = [c for c in conductors if c["id"] != "swir_cmount"]
    assert new_findings(example) == []


def test_s5_finish_range(example: dict[str, Any], new_findings: Mutate) -> None:
    """An emittance above 1 is S5."""
    example["graph"]["finishes"]["stainless_bare"]["emittance"] = 1.2
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [
        ("S5", "baseline.json:finishes.stainless_bare.emittance")
    ]


def test_s5_absorptance_range(example: dict[str, Any], new_findings: Mutate) -> None:
    """An end-of-life absorptance above 1 is S5 on that life."""
    example["graph"]["finishes"]["silver_teflon_10mil"]["absorptance"]["eol"] = 1.1
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [
        ("S5", "baseline.json:finishes.silver_teflon_10mil.absorptance.eol")
    ]


def test_s5_absorptance_map_one_life(example: dict[str, Any], new_findings: Mutate) -> None:
    """An absorptance map with only bol is S5."""
    del example["graph"]["finishes"]["silver_teflon_10mil"]["absorptance"]["eol"]
    found = new_findings(example)
    assert [(f.rule, f.severity, f.obj) for f in found] == [
        ("S5", Severity.ERROR, "baseline.json:finishes.silver_teflon_10mil.absorptance.eol")
    ]


def test_s2_absorptance_map_unknown_key(example: dict[str, Any], new_findings: Mutate) -> None:
    """An absorptance map with a key other than bol and eol is S2."""
    example["graph"]["finishes"]["silver_teflon_10mil"]["absorptance"]["mid"] = 0.09
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [
        ("S2", "baseline.json:finishes.silver_teflon_10mil.absorptance.mid")
    ]


def test_s5_min_temp(example: dict[str, Any], new_findings: Mutate) -> None:
    """A minimum temperature at or below absolute zero is S5."""
    example["graph"]["finishes"]["silver_teflon_10mil"]["min_temp_c"] = -300.0
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [
        ("S5", "baseline.json:finishes.silver_teflon_10mil.min_temp_c")
    ]


def test_s2_payload_surface_without_finish(
    example: dict[str, Any], new_findings: Mutate, get_node: Node
) -> None:
    """A payload surface without a finish is an S2 ERROR."""
    del get_node(example["graph"], "kick_stbd_rest")["surfaces"][0]["finish"]
    found = new_findings(example)
    assert [(f.rule, f.severity, f.obj) for f in found] == [
        ("S2", Severity.ERROR, "baseline.json:nodes[kick_stbd_rest].surfaces[stbd_outer].finish")
    ]


def test_s4_unknown_finish(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """A payload surface naming a finish the graph does not have is S4."""
    get_node(example["graph"], "kick_stbd_rest")["surfaces"][0]["finish"] = "az93"
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [
        ("S4", "baseline.json:nodes[kick_stbd_rest].surfaces[stbd_outer].finish")
    ]


def test_s5_limits_order(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """Limits out of order are S5."""
    get_node(example["graph"], "vis_camera")["limits"]["cold_operating_c"] = 50.0
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("S5", "baseline.json:nodes[vis_camera].limits")]


def test_s6_missing_tag(example: dict[str, Any], new_findings: Mutate) -> None:
    """A material without a tag is S6."""
    del example["graph"]["materials"]["motor"]["tag"]
    found = new_findings(example)
    assert rules(found) == {"S6"}
    assert found[0].severity is Severity.ERROR


def test_s6_bad_tag(example: dict[str, Any], new_findings: Mutate, get_item: Item) -> None:
    """A tag outside the list is S6."""
    get_item(example["graph"]["conductors"], "epoxy_vis")["parts"][0]["tag"] = "MAYBE"
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [
        ("S6", "baseline.json:conductors[epoxy_vis].parts[0].tag")
    ]


def test_s7_large_conductance(
    example: dict[str, Any], new_findings: Mutate, get_item: Item
) -> None:
    """A conductance above 100 W/K is S7."""
    get_item(example["graph"]["conductors"], "eps_kick")["parts"][0]["g_w_per_k"] = 500.0
    found = new_findings(example)
    assert rules(found) == {"S7"}
    assert found[0].severity is Severity.WARN


def test_s7_parallel_pair(example: dict[str, Any], new_findings: Mutate) -> None:
    """Two conductors between one pair of nodes are S7."""
    extra = {"id": "eps_kick_2", "a": "kick_stbd_rest", "b": "eps",
             "parts": [{"g_w_per_k": 1.0, "tag": "ASSUMED"}]}  # fmt: skip
    example["graph"]["conductors"].append(extra)
    found = new_findings(example)
    assert [(f.rule, f.severity, f.obj) for f in found] == [
        ("S7", Severity.WARN, "baseline.json:conductors[eps_kick_2]")
    ]


def test_t2_no_mass(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """A node without mass items is T2."""
    get_node(example["graph"], "swir_camera")["mass"] = []
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("T2", "baseline.json:nodes[swir_camera]")]


def test_t4_no_surface(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """A node without surfaces is T4 INFO."""
    get_node(example["graph"], "vis_lens_barrel")["surfaces"] = []
    found = new_findings(example)
    assert rules(found) == {"T4"}
    assert found[0].severity is Severity.INFO


def test_t4_radiation_only(example: dict[str, Any], new_findings: Mutate) -> None:
    """A node tied by radiation only is T4 INFO."""
    conductors = example["graph"]["conductors"]
    example["graph"]["conductors"] = [c for c in conductors if c["id"] != "vis_front_barrel"]
    found = new_findings(example)
    assert [(f.rule, f.severity, f.obj) for f in found] == [
        ("T4", Severity.INFO, "baseline.json:nodes[vis_lens_front]")
    ]


def test_m1_mass_total(example: dict[str, Any], new_findings: Mutate) -> None:
    """Masses that miss the stated total are M1."""
    example["graph"]["totals"]["mass_kg"] = 7.0
    found = new_findings(example)
    assert [(f.rule, f.severity, f.obj) for f in found] == [
        ("M1", Severity.WARN, "baseline.json:totals.mass_kg")
    ]


def test_m2_power_total(example: dict[str, Any], new_findings: Mutate) -> None:
    """Power rows that miss the stated total are M2."""
    example["graph"]["totals"]["power_w"]["imaging"] = 60.0
    found = new_findings(example)
    assert [(f.rule, f.severity, f.obj) for f in found] == [
        ("M2", Severity.WARN, "baseline.json:totals.power_w.imaging")
    ]


def test_m3_plate_size(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """A resized plate whose surfaces were not resized is M3."""
    get_node(example["graph"], "backstop")["mass"][0]["size_m"] = [0.2226, 0.1905, 0.015875]
    example["graph"]["totals"]["mass_kg"] = 7.2681003 + 0.1 * 0.1905 * 0.015875 * 2700.0
    found = new_findings(example)
    assert [(f.rule, f.severity, f.obj) for f in found] == [
        ("M3", Severity.WARN, "baseline.json:nodes[backstop].mass[0].size_m")
    ]


def test_o3_unused_finish(example: dict[str, Any], new_findings: Mutate) -> None:
    """A finish that no surface uses is O3 INFO."""
    black = {"absorptance": 0.95, "emittance": 0.9, "tag": "ASSUMED"}
    example["graph"]["finishes"]["black_paint"] = black
    found = new_findings(example)
    assert [(f.rule, f.severity, f.obj) for f in found] == [
        ("O3", Severity.INFO, "baseline.json:finishes.black_paint")
    ]


def _latch(example: dict[str, Any]) -> dict[str, Any]:
    """The raw latch scheme of the example graph."""
    found: dict[str, Any] = example["graph"]["controls"]["latch"]
    return found


def _rule(example: dict[str, Any], rule_id: str) -> dict[str, Any]:
    """A raw rule of the latch scheme."""
    found: dict[str, Any] = next(r for r in _latch(example)["rules"] if r["id"] == rule_id)
    return found


LATCH = "baseline.json:controls.latch"


def test_controls_baseline_is_clean(example: dict[str, Any], run: Run) -> None:
    """The installed scheme gives no finding, and a second scheme may reuse its rule ids."""
    assert [f for f in run(example).findings if ":controls" in f.obj] == []
    controls = example["graph"]["controls"]
    controls["night"] = copy.deepcopy(controls["latch"])
    assert [f for f in run(example).findings if ":controls" in f.obj] == []


@pytest.mark.parametrize(("scheme_id", "word"), [("Latch", "must match"), ("mount", "reserved")])
def test_s3_control_id(
    example: dict[str, Any], new_findings: Mutate, scheme_id: str, word: str
) -> None:
    """A scheme id that breaks the pattern or is reserved is S3."""
    controls = example["graph"]["controls"]
    controls[scheme_id] = controls.pop("latch")
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("S3", f"baseline.json:controls.{scheme_id}")]
    assert word in found[0].message


def test_s3_rule_id(example: dict[str, Any], new_findings: Mutate) -> None:
    """A rule id that breaks the pattern is S3 at the rule."""
    _rule(example, "cold")["id"] = "Cold"
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("S3", f"{LATCH}.rules[Cold]")]


def test_s3_duplicate_rule_id(example: dict[str, Any], new_findings: Mutate) -> None:
    """A rule id used twice in one scheme is S3, reported once."""
    _rule(example, "cold")["id"] = "vis_hot"
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("S3", f"{LATCH}.rules[vis_hot]")]
    assert "used twice" in found[0].message


@pytest.mark.parametrize("mode", ["off", "cameras_on", "heater"])
def test_rule_mode_off_or_power_mode(
    example: dict[str, Any], new_findings: Mutate, mode: str
) -> None:
    """A rule may command off or any mode of a power row."""
    _rule(example, "vis_hot")["mode"] = mode
    assert new_findings(example) == []


def test_s4_rule_mode(example: dict[str, Any], new_findings: Mutate) -> None:
    """A rule mode in no power row is S4."""
    _rule(example, "vis_hot")["mode"] = "sleep"
    found = new_findings(example)
    assert [(f.rule, f.severity, f.obj) for f in found] == [
        ("S4", Severity.ERROR, f"{LATCH}.rules[vis_hot].mode")
    ]
    assert "'sleep'" in found[0].message


@pytest.mark.parametrize("part", ["sunlit", "eclipse"])
def test_s4_default_mode(example: dict[str, Any], new_findings: Mutate, part: str) -> None:
    """A default mode in no power row is S4 at that default; off is allowed."""
    default = _latch(example)["default"]
    default[part] = "sleep"
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("S4", f"{LATCH}.default.{part}")]
    default[part] = "off"
    assert new_findings(example) == []


def test_s4_sense_unknown_node(example: dict[str, Any], new_findings: Mutate) -> None:
    """A sensed node that does not exist is S4."""
    _rule(example, "cold")["sense"].append("vis_lens_rear")
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("S4", f"{LATCH}.rules[cold].sense")]
    assert "'vis_lens_rear'" in found[0].message


@pytest.mark.parametrize("node_id", ["eps", "vis_lens_front"])
def test_s4_sense_node_without_limit(
    example: dict[str, Any], new_findings: Mutate, node_id: str
) -> None:
    """A sensed node without the rule's limit is S4: eps has no limits, the front lens
    no hot operating limit."""
    _rule(example, "vis_hot")["sense"] = ["vis_camera", node_id]
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("S4", f"{LATCH}.rules[vis_hot].sense")]
    assert f"'{node_id}'" in found[0].message and "hot_operating_c" in found[0].message


def test_s5_sense_empty_or_twice(example: dict[str, Any], new_findings: Mutate) -> None:
    """An empty sense list is S5, and so is a node named twice."""
    rule = _rule(example, "vis_hot")
    rule["sense"] = []
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("S5", f"{LATCH}.rules[vis_hot].sense")]
    assert "empty" in found[0].message
    rule["sense"] = ["vis_camera", "vis_camera"]
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("S5", f"{LATCH}.rules[vis_hot].sense")]
    assert "twice" in found[0].message


@pytest.mark.parametrize(
    ("rule_id", "shift", "word"),
    [
        ("vis_hot", 0.0, "below"),
        ("vis_hot", 1.0, "below"),
        ("cold", 0.0, "above"),
        ("cold", -1.0, "above"),
    ],
)
def test_s5_offset_order(
    example: dict[str, Any], new_findings: Mutate, rule_id: str, shift: float, word: str
) -> None:
    """A hot rule resets below its trip, a cold rule above it; equal offsets are S5 on
    both sides, as is a reset past the trip."""
    rule = _rule(example, rule_id)
    rule["reset_offset_k"] = rule["trip_offset_k"] + shift
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("S5", f"{LATCH}.rules[{rule_id}].reset_offset_k")]
    assert word in found[0].message


@pytest.mark.parametrize(
    ("limit", "node_id", "trip", "reset"),
    [
        ("hot_survival_c", "vis_camera", -1.0, -1.001),
        ("cold_operating_c", "vis_camera", 1.0, 1.001),
    ],
)
def test_offset_order_by_limit_side(
    example: dict[str, Any],
    new_findings: Mutate,
    limit: str,
    node_id: str,
    trip: float,
    reset: float,
) -> None:
    """The side of the limit, not its kind, sets the order: a survival limit is hot like
    the operating one and an operating limit is cold like the survival one."""
    rule = _rule(example, "vis_hot")
    rule.update(limit=limit, sense=[node_id], trip_offset_k=trip, reset_offset_k=reset)
    assert new_findings(example) == []


def test_s6_control_tag(example: dict[str, Any], new_findings: Mutate) -> None:
    """A scheme needs a tag."""
    del _latch(example)["tag"]
    found = new_findings(example)
    assert [(f.rule, f.severity, f.obj) for f in found] == [("S6", Severity.ERROR, LATCH)]

"""Graph reader: the four surface forms, finishes, poses, conductor parts and control
schemes."""

from typing import Any

import pytest

from tcs.inputs.graph_schema import ControlDef, ControlRule, LimitName, Provenance, RuleWhen
from tcs.inputs.load_graph import read_finishes, read_graph, read_surface
from tcs.inputs.load_json import Json
from tcs.inputs.load_reader import Fields, Sink
from tcs.inputs.shape_schema import AlignedRect, Cylinder, CylinderSide, Disc, ShapeKind, TiltedRect
from tcs.types import SwitchSense


def test_surface_forms() -> None:
    """Each written form maps onto its shape class."""
    sink = Sink("g.json")
    rect = read_surface(sink, {"id": "a", "normal": "-y", "x_m": [0, 1], "y_m": 0.5,
                               "z_m": [0, 2], "finish": "f", "tag": "GIVEN"}, "s")  # fmt: skip
    tilted = read_surface(sink, {"id": "b", "shape": "rect", "corner_m": [0, 0, 0],
                                 "edge_u_m": [1, 0, 0], "edge_v_m": [0, 1, 0],
                                 "finish": "f"}, "s")  # fmt: skip
    disc = read_surface(sink, {"id": "c", "shape": "disc", "center_m": [0, 0, 0],
                               "normal": [0, 0, 1], "radius_m": 0.1,
                               "finish": "f"}, "s")  # fmt: skip
    cyl = read_surface(sink, {"id": "d", "shape": "cylinder", "center_m": [0, 0, 0],
                              "axis": "+x", "radius_m": 0.1, "length_m": 0.2,
                              "side": "in", "finish": "f"}, "s")  # fmt: skip
    assert sink.findings == []
    assert isinstance(rect.shape, AlignedRect) and rect.shape.y_m == 0.5
    assert rect.shape.x_m == (0.0, 1.0) and rect.shape.normal.axis == "-y"
    assert isinstance(tilted.shape, TiltedRect) and tilted.shape.kind is ShapeKind.TILTED_RECT
    assert isinstance(disc.shape, Disc) and disc.shape.normal.axis is None
    assert isinstance(cyl.shape, Cylinder) and cyl.shape.side is CylinderSide.IN
    assert rect.finish == "f"


def test_shape_keys_follow_form() -> None:
    """A disc does not take rectangle keys."""
    sink = Sink("g.json")
    read_surface(sink, {"id": "c", "shape": "disc", "center_m": [0, 0, 0], "normal": "+z",
                        "radius_m": 0.1, "x_m": [0, 1], "finish": "f"}, "s")  # fmt: skip
    assert [f.obj for f in sink.findings] == ["g.json:s.x_m"]


def test_poses_and_parts(example: dict[str, Any]) -> None:
    """A single-rotation pose is one move; bar parts keep their fields; count defaults."""
    example["graph"]["conductors"][0]["parts"] = []
    example["graph"]["conductors"][0]["switch"] = {
        "g_on_w_per_k": 0.37, "g_off_w_per_k": 0.016, "on_above_c": 2.0, "off_below_c": -2.0,
        "sense": "a", "q_max_w": None, "starts_on": False, "tag": "ASSUMED"}  # fmt: skip
    sink = Sink("baseline.json")
    graph = read_graph(sink, example["graph"])
    assert sink.findings == []
    assert graph.poses["operating"].moves == ()
    stowed = graph.poses["stowed"].moves
    assert len(stowed) == 1 and stowed[0].group == "imaging" and stowed[0].angle_deg == 90.0
    switch = graph.conductors[0].switch
    assert switch is not None and switch.sense is SwitchSense.NODE_A
    assert switch.to_thermal_switch().q_max_w == float("inf")
    bar = [c for c in graph.conductors if c.id == "backstop_port"][0].parts[1]
    assert bar.material == "al6061" and bar.section_m == (0.015875, 0.1905) and bar.count == 1


def test_conductor_poses(example: dict[str, Any]) -> None:
    """poses of a conductor is a tuple of pose ids; without the key the conductor is in
    every pose."""
    sink = Sink("baseline.json")
    graph = read_graph(sink, example["graph"])
    assert sink.findings == []
    conds = {c.id: c for c in graph.conductors}
    lock = conds["lock_vis"]
    assert lock.poses == ("stowed",)
    assert lock.in_pose("stowed") and not lock.in_pose("operating")
    always = conds["vis_cmount"]
    assert always.poses is None and always.in_pose("operating") and always.in_pose("stowed")
    assert [c.id for c in graph.conductors if c.poses is not None] == ["lock_vis", "lock_swir"]


def test_conductor_poses_must_be_a_list(example: dict[str, Any]) -> None:
    """poses written as one text is an S2 of the reader."""
    example["graph"]["conductors"][0]["poses"] = "stowed"
    sink = Sink("baseline.json")
    read_graph(sink, example["graph"])
    assert [(f.rule, f.obj) for f in sink.findings] == [
        ("S2", "baseline.json:conductors[vis_front_barrel].poses")
    ]


def test_part_needs_one_form() -> None:
    """A part with neither g nor a bar is S2."""
    sink = Sink("g.json")
    raw = {"id": "c", "a": "x", "b": "y", "parts": [{"what": "nothing", "tag": "GIVEN"}]}
    read_graph(sink, {"schema": "tcs-graph/1", "name": "g", "description": "", "frame": "",
                      "materials": {}, "nodes": [], "conductors": [raw]})  # fmt: skip
    assert {f.rule for f in sink.findings} == {"S2"}
    assert sink.failed


def test_surface_needs_finish() -> None:
    """A surface without finish is S2."""
    sink = Sink("g.json")
    read_surface(sink, {"id": "a", "normal": "-y", "x_m": [0, 1], "y_m": 0.5,
                        "z_m": [0, 2]}, "s")  # fmt: skip
    assert [(f.rule, f.obj) for f in sink.findings] == [("S2", "g.json:s.finish")]
    assert sink.failed


def _finishes(raw: dict[str, Any]) -> tuple[Sink, dict[str, Any]]:
    """Read a finishes map from a raw object holding it."""
    sink = Sink("g.json")
    f = Fields(sink, {"finishes": raw}, "")
    found: dict[str, Any] = dict(read_finishes(f))
    return sink, found


def test_absorptance_number_and_map() -> None:
    """A number gives two equal lives; a map gives bol and eol; min_temp_c is kelvin."""
    sink, found = _finishes({
        "glass": {"absorptance": 0.9, "emittance": 0.84, "tag": "GIVEN"},
        "tape": {"absorptance": {"bol": 0.08, "eol": 0.1}, "emittance": 0.81,
                 "min_temp_c": -40.0, "tag": "GIVEN"},
    })  # fmt: skip
    assert sink.findings == []
    glass, tape = found["glass"], found["tape"]
    assert glass.absorptance_bol == glass.absorptance_eol == 0.9 and glass.min_temp_k is None
    assert (tape.absorptance_bol, tape.absorptance_eol) == (0.08, 0.1)
    assert tape.min_temp_k == pytest.approx(233.15)


def test_absorptance_map_with_one_life_is_s5() -> None:
    """A map without eol is S5 and does not stop the load."""
    sink, _found = _finishes({"tape": {"absorptance": {"bol": 0.08}, "emittance": 0.81}})
    assert [(f.rule, f.obj) for f in sink.findings] == [
        ("S5", "g.json:finishes.tape.absorptance.eol")
    ]
    assert not sink.failed


def test_absorptance_map_with_unknown_key_is_s2() -> None:
    """A map key other than bol and eol is S2."""
    sink, _found = _finishes(
        {"tape": {"absorptance": {"bol": 0.08, "eol": 0.1, "mid": 0.09}, "emittance": 0.81}}
    )
    assert [(f.rule, f.obj) for f in sink.findings] == [
        ("S2", "g.json:finishes.tape.absorptance.mid")
    ]


def _small_graph(controls: Json = None) -> dict[str, Any]:
    """A graph file without nodes; ``controls`` is written when given."""
    raw: dict[str, Any] = {"schema": "tcs-graph/1", "name": "g", "description": "", "frame": "",
                           "materials": {}, "nodes": []}  # fmt: skip
    if controls is not None:
        raw["controls"] = controls
    return raw


def _scheme() -> dict[str, Any]:
    """A scheme with a hot rule that names every key and a cold rule without ``when``."""
    return {
        "default": {"sunlit": "imaging", "eclipse": "idle"},
        "rules": [
            {"id": "hot", "mode": "off", "sense": ["a", "b"], "limit": "hot_survival_c",
             "trip_offset_k": -1.0, "reset_offset_k": -4, "when": "sunlit"},
            {"id": "cold", "mode": "heater", "sense": ["a"], "limit": "cold_operating_c",
             "trip_offset_k": 2.0, "reset_offset_k": 5.0},
        ],
        "tag": "ASSUMED", "src": "s", "note": "n",
    }  # fmt: skip


def _read_controls(controls: Json) -> tuple[Sink, dict[str, ControlDef]]:
    """Read a small graph holding these control schemes."""
    sink = Sink("g.json")
    graph = read_graph(sink, _small_graph(controls))
    return sink, graph.controls


def test_control_scheme_fields() -> None:
    """A scheme reads every field; a rule without when commands always; offsets are floats."""
    sink, controls = _read_controls({"latch": _scheme()})
    assert sink.findings == []
    assert controls == {
        "latch": ControlDef(
            "latch",
            "imaging",
            "idle",
            (
                ControlRule("hot", ("a", "b"), LimitName.HOT_SURVIVAL, -1.0, -4.0, "off",
                            RuleWhen.SUNLIT),
                ControlRule("cold", ("a",), LimitName.COLD_OPERATING, 2.0, 5.0, "heater",
                            RuleWhen.ALWAYS),
            ),
            Provenance("ASSUMED", "s", "n"),
        )
    }  # fmt: skip
    assert isinstance(controls["latch"].rules[0].reset_offset_k, float)


@pytest.mark.parametrize(("word", "when"), [(w.value.lower(), w) for w in RuleWhen])
def test_control_rule_when_words(word: str, when: RuleWhen) -> None:
    """The file writes when in lower case."""
    scheme = _scheme()
    scheme["rules"][0]["when"] = word
    sink, controls = _read_controls({"latch": scheme})
    assert sink.findings == [] and controls["latch"].rules[0].when is when


@pytest.mark.parametrize("name", list(LimitName))
def test_control_rule_limit_names(name: LimitName) -> None:
    """Each limit key of a node is a limit name of a rule."""
    scheme = _scheme()
    scheme["rules"][0]["limit"] = name.value
    sink, controls = _read_controls({"latch": scheme})
    assert sink.findings == [] and controls["latch"].rules[0].limit is name


def test_control_without_rules() -> None:
    """rules may be left out: the scheme follows its defaults."""
    scheme = _scheme()
    del scheme["rules"]
    sink, controls = _read_controls({"plain": scheme})
    assert sink.findings == []
    assert controls["plain"].rules == ()
    assert controls["plain"].modes() == ("imaging", "idle")


def test_graph_without_controls() -> None:
    """A graph without controls loads with no scheme."""
    sink, controls = _read_controls(None)
    assert sink.findings == [] and controls == {}


def test_baseline_latch_scheme(example: dict[str, Any]) -> None:
    """The installed graph has the latch scheme with a hot and an eclipse cold rule."""
    sink = Sink("baseline.json")
    graph = read_graph(sink, example["graph"])
    assert sink.findings == []
    latch = graph.controls["latch"]
    assert (latch.id, latch.default_sunlit, latch.default_eclipse) == ("latch", "imaging", "idle")
    assert [(r.id, r.mode, r.limit, r.when) for r in latch.rules] == [
        ("vis_hot", "idle", LimitName.HOT_OPERATING, RuleWhen.ALWAYS),
        ("cold", "cameras_on", LimitName.COLD_SURVIVAL, RuleWhen.ECLIPSE),
    ]


def _without(raw: dict[str, Any], key: str) -> dict[str, Any]:
    """A copy of a raw object without one key."""
    return {k: v for k, v in raw.items() if k != key}


def _rule_with(key: str, value: Json) -> dict[str, Any]:
    """The scheme with one key of its first rule set (``None`` removes the key)."""
    scheme = _scheme()
    rule = scheme["rules"][0]
    scheme["rules"][0] = _without(rule, key) if value is None else {**rule, key: value}
    return scheme


@pytest.mark.parametrize(
    ("scheme", "paths"),
    [
        ({**_scheme(), "default": {"sunlit": "imaging"}}, ["default.eclipse"]),
        ({**_scheme(), "default": {"eclipse": "idle"}}, ["default.sunlit"]),
        ({**_scheme(), "default": {"sunlit": "imaging", "eclipse": "idle", "night": "off"}},
         ["default.night"]),
        ({**_scheme(), "default": {"sunlit": 1, "eclipse": "idle"}}, ["default.sunlit"]),
        ({**_scheme(), "rules": {"hot": {}}}, ["rules"]),
        ({**_scheme(), "mode": "idle"}, ["mode"]),
        (_rule_with("limit", "hot_c"), ["rules[hot].limit"]),
        (_rule_with("limit", "HOT_OPERATING"), ["rules[hot].limit"]),
        (_rule_with("limit", None), ["rules[hot].limit"]),
        (_rule_with("when", "night"), ["rules[hot].when"]),
        (_rule_with("when", "SUNLIT"), ["rules[hot].when"]),
        (_rule_with("hold_s", 10.0), ["rules[hot].hold_s"]),
        (_rule_with("sense", "a"), ["rules[hot].sense"]),
        (_rule_with("sense", [1]), ["rules[hot].sense"]),
        (_rule_with("sense", None), ["rules[hot].sense"]),
        (_rule_with("trip_offset_k", "2"), ["rules[hot].trip_offset_k"]),
        (_rule_with("reset_offset_k", True), ["rules[hot].reset_offset_k"]),
        (_rule_with("reset_offset_k", None), ["rules[hot].reset_offset_k"]),
        (_rule_with("mode", None), ["rules[hot].mode"]),
        (_rule_with("id", None), ["rules[0].id"]),
    ],
)  # fmt: skip
def test_control_s2(scheme: dict[str, Any], paths: list[str]) -> None:
    """A missing key, an unknown key or word and a wrong type in a scheme are S2."""
    sink, _controls = _read_controls({"latch": scheme})
    assert [(f.rule, f.obj) for f in sink.findings] == [
        ("S2", f"g.json:controls.latch.{path}") for path in paths
    ]
    assert sink.failed


@pytest.mark.parametrize("default", [None, "idle"])
def test_control_needs_default_object(default: str | None) -> None:
    """A scheme without a default object is one S2 on default; its two modes are not
    reported again."""
    scheme = _scheme() if default is None else {**_scheme(), "default": default}
    if default is None:
        del scheme["default"]
    sink, _controls = _read_controls({"latch": scheme})
    assert [(f.rule, f.obj) for f in sink.findings] == [("S2", "g.json:controls.latch.default")]
    assert sink.failed


def test_controls_must_be_an_object() -> None:
    """controls written as a list is S2."""
    sink, controls = _read_controls([_scheme()])
    assert [(f.rule, f.obj) for f in sink.findings] == [("S2", "g.json:controls")]
    assert controls == {}

"""The optional environment-node keys ``power_w`` and ``near_exchange``: loading, the rules
T6, T7, S2, S4, S5, S6 on them, and their place in the canonical layout (``fmt``).

Mutations of the installed ``worksite.json``: ``tray`` is a diffusion node with two
surfaces, ``station`` a boundary node without surfaces.
"""

import json
from collections.abc import Callable
from typing import Any

from tcs.inputs.fmt import format_json, format_text
from tcs.inputs.load import environment_from_text
from tcs.inputs.validate_env import validate_env
from tcs.types import Finding, Severity, Side

Mutate = Callable[[Any], list[Finding]]
Node = Callable[[dict[str, Any], str], dict[str, Any]]

POWER: dict[str, Any] = {"high": 60.0, "low": 20.0, "tag": "ASSUMED", "note": "electronics"}


def _found(found: list[Finding]) -> list[tuple[str, Severity, str]]:
    """(rule, severity, object) of findings, sorted."""
    return sorted((f.rule, f.severity, f.obj) for f in found)


def test_power_and_flag_load(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """power_w on a diffusion node and near_exchange on a node with surfaces: no finding;
    the loader keeps both (W per side, the flag)."""
    tray = get_node(example["envs"]["worksite"], "tray")
    tray["power_w"] = dict(POWER)
    tray["near_exchange"] = True
    assert new_findings(example) == []
    loaded = environment_from_text(format_json(example["envs"]["worksite"]), "worksite.json")
    assert loaded.value is not None
    node = next(n for n in loaded.value.nodes if n.id == "tray")
    assert node.power is not None and node.power.w == {Side.HIGH: 60.0, Side.LOW: 20.0}
    assert node.power.prov.tag == "ASSUMED" and node.near_exchange is True
    station = next(n for n in loaded.value.nodes if n.id == "station")
    assert station.power is None and station.near_exchange is False


def test_t6_power_on_a_boundary_node(
    example: dict[str, Any], new_findings: Mutate, get_node: Node
) -> None:
    """power_w on a boundary node is T6 (ERROR) at the key, not an unknown key."""
    get_node(example["envs"]["worksite"], "station")["power_w"] = dict(POWER)
    found = new_findings(example)
    assert _found(found) == [("T6", Severity.ERROR, "worksite.json:nodes[station].power_w")]


def test_s5_negative_power(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """A negative power is S5 at the side that holds it."""
    get_node(example["envs"]["worksite"], "tray")["power_w"] = {**POWER, "low": -1.0}
    found = new_findings(example)
    assert _found(found) == [("S5", Severity.ERROR, "worksite.json:nodes[tray].power_w.low")]


def test_s5_infinite_power() -> None:
    """1e999 parses to infinity: S5 at that side (fmt cannot write it, so the text is
    loaded as written)."""
    raw = json.loads(format_text((_worksite_text())))
    tray = next(n for n in raw["nodes"] if n["id"] == "tray")
    tray["power_w"] = {"high": 0.0, "low": 0.0, "tag": "ASSUMED"}
    text = format_json(raw).replace('"high": 0.0, "low": 0.0', '"high": 1e999, "low": 0.0')
    loaded = environment_from_text(text, "worksite.json")
    assert loaded.value is not None
    assert [f.rule for f in loaded.findings] == ["S8"]  # 1e999 is not canonical text
    found = [f for f in validate_env(loaded.value) if f.rule == "S5"]
    assert _found(found) == [("S5", Severity.ERROR, "worksite.json:nodes[tray].power_w.high")]


def test_s4_power_without_a_side(
    example: dict[str, Any], new_findings: Mutate, get_node: Node
) -> None:
    """power_w without the low side is S4 naming the side; another key is S4 at it."""
    get_node(example["envs"]["worksite"], "tray")["power_w"] = {
        "high": 60.0, "cold": 20.0, "tag": "ASSUMED",
    }  # fmt: skip
    found = new_findings(example)
    assert _found(found) == [
        ("S4", Severity.ERROR, "worksite.json:nodes[tray].power_w"),
        ("S4", Severity.ERROR, "worksite.json:nodes[tray].power_w.cold"),
    ]
    assert any("'low'" in f.message for f in found)


def test_s6_power_needs_a_tag(
    example: dict[str, Any], new_findings: Mutate, get_node: Node
) -> None:
    """power_w is a physical input: its tag is required (S6)."""
    get_node(example["envs"]["worksite"], "tray")["power_w"] = {"high": 60.0, "low": 20.0}
    found = new_findings(example)
    assert _found(found) == [("S6", Severity.ERROR, "worksite.json:nodes[tray].power_w")]


def test_s2_power_and_flag_types(
    example: dict[str, Any], new_findings: Mutate, get_node: Node
) -> None:
    """power_w that is not an object, near_exchange that is not true/false: S2."""
    tray = get_node(example["envs"]["worksite"], "tray")
    tray["power_w"] = 60.0
    tray["near_exchange"] = "yes"
    found = new_findings(example)
    assert _found(found) == [
        ("S2", Severity.ERROR, "worksite.json:nodes[tray].near_exchange"),
        ("S2", Severity.ERROR, "worksite.json:nodes[tray].power_w"),
    ]


def test_t7_flag_without_surfaces(
    example: dict[str, Any], new_findings: Mutate, get_node: Node
) -> None:
    """near_exchange on a node without surfaces has no effect: T7 (INFO) at the key."""
    get_node(example["envs"]["worksite"], "station")["near_exchange"] = True
    found = new_findings(example)
    assert _found(found) == [("T7", Severity.INFO, "worksite.json:nodes[station].near_exchange")]


def test_false_flag_is_no_finding(
    example: dict[str, Any], new_findings: Mutate, get_node: Node
) -> None:
    """near_exchange false, even on a node without surfaces, gives nothing."""
    get_node(example["envs"]["worksite"], "station")["near_exchange"] = False
    assert new_findings(example) == []


def _worksite_text() -> str:
    """The installed worksite.json text."""
    from tests.inputs.conftest import ROOT

    return (ROOT / "environments" / "worksite.json").read_text(encoding="utf-8")


def test_fmt_places_the_keys(example: dict[str, Any], get_node: Node) -> None:
    """fmt writes power_w and near_exchange after the node's numbers and before its
    provenance and surfaces, whatever order they were written in; a second pass changes
    nothing; inside power_w the order is high, low, provenance."""
    env = example["envs"]["worksite"]
    tray = get_node(env, "tray")
    tray["near_exchange"] = True
    tray["power_w"] = {"note": "n", "tag": "ASSUMED", "low": 20.0, "high": 60.0}
    moved = {k: tray[k] for k in ("near_exchange", "power_w")}
    rest = {k: v for k, v in tray.items() if k not in moved}
    env["nodes"][env["nodes"].index(tray)] = {**moved, **rest}
    text = format_json(env)
    assert format_text(text) == text
    line = next(ln for ln in text.splitlines() if '"id": "tray"' in ln)
    keys = list(json.loads(line.strip().rstrip(",") + "}"))
    assert keys == [
        "id", "label", "kind", "view_xy", "heat_capacity_j_per_k", "power_w", "near_exchange",
        "tag", "note",
    ]  # fmt: skip
    assert text.splitlines()[text.splitlines().index(line) + 1].strip() == '"surfaces": ['
    assert '"power_w": {"high": 60.0, "low": 20.0, "tag": "ASSUMED", "note": "n"}' in line


def test_fmt_unchanged_without_the_keys() -> None:
    """The installed worksite.json stays canonical (the new key order changes nothing)."""
    text = _worksite_text().replace("\r\n", "\n")
    assert format_text(text) == text

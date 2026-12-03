"""``near_exchange`` from the environment file to the solve: placement, cache key,
exchange (Gebhart, links, ``sees``) and a steady state.

Bench: the plate graph (one 0.1 m payload plate facing -y at the origin) and an
environment with two diffusion nodes, ``heater`` (plate at z = 2.0 facing +z, power_w
20 W both sides) and ``shade`` (plate at z = 2.5 facing -z), 1 m x 1 m, x 2 to 3, y 0.5
to 1.5, emittance 0.8 and absorptance 0: far from the payload's view, so the two near
plates can exchange only with each other (and space). Each node also has a conductor
to a boundary ``deck`` so the steady state is defined without the exchange.
"""

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.envload import ViewStore
from tcs.cases.steady import steady_branches
from tcs.geometry.cache import GeometrySettings, geometry_key
from tcs.geometry.checks import traced_checks
from tcs.geometry.place import SurfaceKind, place
from tcs.resolve.build import build_resolved
from tcs.settings import Configs
from tests.cases.conftest import HIGH, PLATE_GRAPH, T, point_of, setup_of, study_dict, write_bench

SET = GeometrySettings(2000, 7, 200)


def _plate(sid: str, z: float, up: bool) -> dict[str, Any]:
    """A 1 m x 1 m near plate at height z facing +z (up) or -z."""
    return {"id": sid, "normal": "+z" if up else "-z", "x_m": [2.0, 3.0], "y_m": [0.5, 1.5],
            "z_m": z, "finish": "grey", "tag": T}  # fmt: skip


def two_plates(heater_flag: bool | None, shade_flag: bool | None) -> dict[str, Any]:
    """The environment of the bench; a flag None leaves the key out."""

    def node(nid: str, z: float, up: bool, flag: bool | None) -> dict[str, Any]:
        out: dict[str, Any] = {"id": nid, "kind": "diffusion", "heat_capacity_j_per_k": 1000.0,
                               "tag": T, "surfaces": [_plate(f"{nid}_face", z, up)]}  # fmt: skip
        if flag is not None:
            out["near_exchange"] = flag
        return out

    heater = node("heater", 2.0, True, heater_flag)
    heater["power_w"] = {"high": 20.0, "low": 20.0, "tag": T}
    return {
        "schema": "tcs-env/1", "name": "pair", "description": "d", "frame": "f",
        "attitude": {"kind": "station"},
        "finishes": {"grey": {"absorptance": 0.0, "emittance": 0.8, "tag": T}},
        "nodes": [
            {"id": "deck", "kind": "boundary", "temp_c": {"high": 0.0, "low": 0.0, "tag": T},
             "surfaces": []},
            heater, node("shade", 2.5, False, shade_flag),
        ],
        "conductors": [
            {"id": "h_deck", "a": "heater", "b": "deck", "parts": [{"g_w_per_k": 0.2, "tag": T}]},
            {"id": "s_deck", "a": "shade", "b": "deck", "parts": [{"g_w_per_k": 0.2, "tag": T}]},
        ],
        "sky": [],
    }  # fmt: skip


def _setup(tmp: Path, configs: Configs, env: dict[str, Any]) -> EnvSetup:
    """EnvSetup of the plate graph on an environment."""
    return setup_of(write_bench(tmp, copy.deepcopy(PLATE_GRAPH), env, study_dict()), configs)


@pytest.fixture(scope="module")
def setups(tmp_path_factory: pytest.TempPathFactory, configs: Configs) -> dict[str, EnvSetup]:
    """The bench without the key, with false, with both flags, with one flag."""
    variants = {"none": (None, None), "false": (False, False), "both": (True, True),
                "heater": (True, None)}  # fmt: skip
    return {
        name: _setup(tmp_path_factory.mktemp(name), configs, two_plates(*flags))
        for name, flags in variants.items()
    }


def _key(setup: EnvSetup) -> str:
    """Geometry key of the placed bench."""
    return geometry_key(place(setup.graph, setup.env, "p").kernel(), SET)


def test_placement_and_cache_key(setups: dict[str, EnvSetup]) -> None:
    """The flag clears receive_only of its node's surfaces only (kind stays NEAR); the
    key is that of a file without the key unless a node sets the flag."""
    placed = place(setups["heater"].graph, setups["heater"].env, "p")
    flags = {p.surface.id: (p.kind, p.surface.receive_only) for p in placed.surfaces}
    assert flags == {
        "face": (SurfaceKind.PAYLOAD, False),
        "heater_face": (SurfaceKind.NEAR, False),
        "shade_face": (SurfaceKind.NEAR, True),
    }
    keys = {name: _key(s) for name, s in setups.items()}
    assert keys["false"] == keys["none"]
    assert keys["both"] != keys["none"] and keys["heater"] != keys["none"]
    assert keys["both"] != keys["heater"]


def test_flag_on_a_node_without_surfaces_keeps_the_key(
    tmp_path: Path, configs: Configs, setups: dict[str, EnvSetup]
) -> None:
    """near_exchange on the surfaceless boundary node changes nothing in the scene."""
    env = two_plates(None, None)
    env["nodes"][0]["near_exchange"] = True
    assert _key(_setup(tmp_path, configs, env)) == _key(setups["none"])


def _pair(setup: EnvSetup) -> tuple[float, float]:
    """F heater->shade and F shade->heater of the exchange of the bench."""
    ex = Assembler(setup, ViewStore()).exchange(point_of(setup, 0.0, "off", HIGH))
    h, s = ex.ids.index("heater_face"), ex.ids.index("shade_face")
    return float(ex.f[h, s]), float(ex.f[s, h])


def test_exchange_links_and_steady_state(setups: dict[str, EnvSetup], configs: Configs) -> None:
    """Without the flag the two near plates have a zero factor and no link; with one or
    both flags they have the factor (equal areas: equal both ways), a link, and the
    heater's power warms the shade above its no-exchange temperature."""
    assert _pair(setups["none"]) == (0.0, 0.0)
    temps: dict[str, np.ndarray] = {}
    for name in ("none", "both", "heater"):
        setup = setups[name]
        asm = Assembler(setup, ViewStore())
        point = point_of(setup, 0.0, "off", HIGH)
        links = {link.name for link in asm.links(point)}
        assert ("rad:heater:shade" in links) is (name != "none"), name
        (br,) = steady_branches(asm.problem(point, False), configs.steady)
        assert br.converged and br.imbalance < 1e-6
        temps[name] = br.temps_k
    f_both, f_one = _pair(setups["both"]), _pair(setups["heater"])
    assert f_both[0] == pytest.approx(f_both[1], rel=1e-12)
    assert f_one[0] == pytest.approx(f_one[1], rel=1e-12)
    assert f_both[0] > 0.1 and f_one[0] > 0.1
    names = Assembler(setups["none"], ViewStore()).names
    shade = names.index("shade")
    assert temps["both"][shade] > temps["none"][shade] + 1.0
    assert temps["heater"][shade] > temps["none"][shade] + 1.0


def test_resolved_sees_and_flag(setups: dict[str, EnvSetup]) -> None:
    """The resolved graph: the shade appears in what the flagged heater plate sees (and
    the reverse, by reciprocity); the node record carries near_exchange only when set."""
    for name, expect in (("none", False), ("heater", True)):
        setup = setups[name]
        placed, geo = setup.geometry["p"]
        cfg = setup.configs
        res = build_resolved(setup.graph, setup.env, setup.study, placed, geo, ("", ""),
                             cfg.geometry, cfg.loads, ViewStore()).resolved  # fmt: skip
        surfaces = {s.id: dict(s.sees) for s in res.surfaces}
        assert ("shade_face" in surfaces["heater_face"]) is expect, name
        assert ("heater_face" in surfaces["shade_face"]) is expect, name
        flags = {n.id: n.near_exchange for n in res.nodes}
        assert flags["heater"] is expect and flags["shade"] is False


def test_traced_checks(setups: dict[str, EnvSetup]) -> None:
    """K5 still names the near plates the payload does not see; for a flagged plate it
    says the plate exchanges with the other near surfaces. The flagged plate's row is
    tested by G5 and G7 (map against trace), which hold here."""
    for name, words in (("none", "space and the sky for"), ("heater", "other near surfaces")):
        setup = setups[name]
        found = traced_checks(setup.env, [setup.geometry["p"]], 0.001, 0.01, 0.01)
        k5 = {f.obj.split("surfaces[")[1].rstrip("]"): f.message for f in found if f.rule == "K5"}
        assert set(k5) == {"heater_face", "shade_face"}, found
        assert words in k5["heater_face"], name
        assert "space and the sky for" in k5["shade_face"]
        assert not [f for f in found if f.rule in ("G5", "G6", "G7")], found

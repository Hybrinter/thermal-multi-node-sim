"""Builds graphs/v3.json: the v3 assemblies chained on graphs/v2.json.

The chain is the assembly-1 graph (design/v3_drafts/a1_plates/build_v3_a1.py, `build_graph()`)
followed by the transforms of the other assemblies in the fixed order of CHAIN, each an
`apply(graph)` that replaces only the records of its own assembly, followed by the
integrator's fixes (`integration_fixes`) for what no single assembly owns. `totals.mass_kg` is
recomputed once at the end from the mass items of the nodes and the screws of the joints, so
the order of the transforms cannot change it.

Every keyword argument of an assembly's apply() is written out in CHAIN with the value of the
design graph (the owner's decisions of 2026-12-03 where they bind it), so that a changed
default in a builder cannot change the chain silently.

Usage (from the repository root):
    python design/v3_drafts/integration/build_v3.py [case file ...]
The script writes graphs/v3.json in the canonical format of `thermal.py fmt` and prints the
counts and the mass reconciliation that the hand-over quotes. (The draft output of this
script before the final graph, design/v3_drafts/integration/v3_chain.json, is gone: graphs/v3.json
is the same graph under the name v3.) Every case file named on the
command line is searched for the ids that the chain removed.

`build_graph()` reads graphs/v2.json (through assembly 1) and the build scripts, writes nothing
and prints nothing, and returns a fresh dict on every call.
"""

import copy
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRAFTS = HERE.parent
ROOT = HERE.parents[2]

# ------------------------------------------------------------------------------- the chain
A1 = "a1_plates/build_v3_a1.py"  # build_graph() -> the assembly-1 graph
# (assembly, script under design/v3_drafts, keyword arguments of its apply)
CHAIN = [
    # controller "one": the PCB contacts the lid (owner); "two" is a sensitivity run only
    ("a2", "a2_motor/build_a2.py", {"controller": "one"}),
    # camera_face "anodized": the nominal finish of the cameras' own mating faces
    ("a3", "a3_imaging/build_a3.py", {"camera_face": "anodized"}),
    ("a4", "a4_housing/build_a4.py", {}),
    # nominal liner, the CAD shield, the lock bare on the plate with area contact (owner)
    ("a5", "a5_lock/build_a5.py", {"pad": "nom", "shield": "cad", "lock_joint": "bare",
                                   "area": "nom"}),
]

# the deck holes under the mounting plate (assembly 1, joint plate_deck: site x 0, +/-50.8,
# +/-101.6 mm; body y of the rows from build_v3_a1.DECK_ROWS)
DECK_HOLE_X = [-0.1016, -0.0508, 0.0, 0.0508, 0.1016]
MIN_BOLT_GAP = 0.006  # m: two bolts on the plate closer than this cannot both be drilled

RHO_CU = 8960.0  # kg/m3, as assembly 3 uses for the strap block
ROPES = 27  # sockets of the camera end fitting (assembly 3, from the CAD)
ROPE_LEN = 0.125  # m, GIVEN (INPUTS 4)
ROPE_AREA = 2.4e-6  # m2 of copper per rope (assembly 3's value, ASSUMED)


def load(script: str):
    """Import a build script of the drafts folder by its path."""
    path = DRAFTS / script
    name = "v3_chain_" + path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def graph_mass(graph: dict) -> float:
    """Mass of the graph, kg: the mass items of the nodes plus the screws of the joints."""
    total = 0.0
    for node in graph["nodes"]:
        for item in node.get("mass", []):
            if "mass_kg" in item:
                total += item["mass_kg"]
            else:
                a, b, c = item["size_m"]
                total += a * b * c * graph["materials"][item["material"]]["rho_kg_per_m3"]
    for joint in graph.get("joints", []):
        total += graph["fasteners"][joint["fastener"]]["mass_kg"] * len(joint["bolts"])
    return total


# ------------------------------------------------------------------- integrator's fixes
def fix_strap_mass(graph: dict) -> None:
    """Assembly 3 resolves the backstop end of the strap; cut the v2 lump on bstop_y2z1."""
    ids = {n["id"] for n in graph["nodes"]}
    if "a3_strap_block" not in ids:
        return
    ropes_kg = round(ROPES * ROPE_LEN * ROPE_AREA * RHO_CU, 4)
    node = next(n for n in graph["nodes"] if n["id"] == "bstop_y2z1")
    items = [m for m in node["mass"] if m["what"] == "strap copper and the backstop end fitting"]
    if len(items) != 1 or items[0]["mass_kg"] != 0.145:
        raise ValueError("the strap item of bstop_y2z1 is not the 0.145 kg item of assembly 1")
    item = items[0]
    item["what"] = "strap ropes (copper), carried on the backstop"
    item["mass_kg"] = ropes_kg
    item["note"] = (
        "integration fix: v2 and assembly 1 lumped 0.145 kg here for 'strap copper and the "
        "backstop end fitting' (one of the two straps of the baseline, 0.29 kg together, "
        "ASSUMED). Assembly 3 now carries the backstop end as node a3_strap_block (0.110 kg) "
        f"with two M4 screws, so this item is cut to the ropes alone: {ROPES} ropes x 125 mm x "
        f"2.4 mm2 of copper x 8960 kg/m3 = {ropes_kg} kg (assembly 3's estimate, ASSUMED; the "
        "same section gives 27 x 2.4 mm2 x 390 W/m/K / 125 mm = 0.20 W/K, the GIVEN value of "
        "conductor strap_camera). The strap is then 0.168 kg (camera end fitting, CAD) + "
        f"{ropes_kg} kg + 0.110 kg, against 0.168 + 0.145 kg in v2. The ropes have no node; "
        "their mass stays on this zone, where v2 had it")
    hole_note = (
        "integration: assembly 3 puts two M4 locking helical inserts (6 mm = 1.5 d) into the "
        "inner face of this zone (x -79.375) at y -22.55 and +5.45 mm, z 57.5 mm, 6.95 mm "
        "either side of the CAD slot (y -15.6 to -1.5, z 44.9 to 70.1), for the copper end "
        "block of the strap (joint a3_strap_bstop). They clear the hardware of assembly 1: the "
        "foot bolt of joint plate_bstop under this zone ends about 15 mm above the plate (z "
        "below 20 mm), and the bolts of kport_bstop and kstbd_bstop enter the end faces at y "
        "-69.85 and +52.75, 40 mm and more away. The flange of the block (42 x 32 mm, y -29.55 "
        "to +12.45, z 41.5 to 73.5) covers 35 percent of the drawn inner face of this zone and "
        "is not drawn (assembly 3: the block has no surface)")
    node["note"] = (node["note"] + ". " + hole_note) if node.get("note") else hole_note


def bolts_of(graph: dict, joint_id: str) -> list[dict]:
    """The bolts of one joint of the graph."""
    return next(j["bolts"] for j in graph["joints"] if j["id"] == joint_id)


def fix_deck_holes(graph: dict) -> None:
    """Record on plate_deck that two empty deck holes sit under the lock screws of assembly 5."""
    ids = {j["id"] for j in graph["joints"]}
    if "a5_shield_foot" not in ids:
        return
    deck = [(b["at_m"][0], b["at_m"][1]) for b in bolts_of(graph, "plate_deck")]
    lock = [(b["at_m"][0], b["at_m"][1]) for b in bolts_of(graph, "a5_shield_foot")]
    texts = []
    for x, y in lock:
        hx, hy = min(((hx, hy) for hx in DECK_HOLE_X for hy in deck_rows()),
                     key=lambda h: math.hypot(h[0] - x, h[1] - y))
        if (hx, hy) in deck:
            raise ValueError(f"a deck bolt at ({hx}, {hy}) is under a lock screw of assembly 5")
        texts.append(f"lock screw at ({x * 1000:.1f}, {y * 1000:.1f}) mm is "
                     f"{math.hypot(hx - x, hy - y) * 1000:.1f} mm from the empty deck hole "
                     f"({hx * 1000:.1f}, {hy * 1000:.1f}) mm")
    joint = next(j for j in graph["joints"] if j["id"] == "plate_deck")
    joint["note"] += (
        ". Integration (v3 chain): the two forward M4 screws of the launch lock and the "
        "blocking plate (joint a5_shield_foot, assembly 5) go into helical inserts of the "
        "mounting plate over two of the deck holes this joint leaves empty: " + "; ".join(texts)
        + ". The lock screws and these two deck holes coexist only while the deck holes stay "
        "empty: a deck bolt at either place needs the lock screws moved first")


def deck_rows() -> list[float]:
    """Body y of the deck-hole rows under the plate, from the assembly-1 builder."""
    return list(load(A1).DECK_ROWS)


def integration_fixes(graph: dict) -> None:
    """Changes that no single assembly owns; each one is a function named after its subject."""
    fix_strap_mass(graph)
    fix_deck_holes(graph)


def plate_bolt_clearances(graph: dict) -> list[str]:
    """Bolts in the mounting plate closer than 20 mm to a bolt of another joint or to an empty
    deck hole, as lines of text; raises when two bolts are closer than MIN_BOLT_GAP.

    A bolt is in the plate when one of its ends is a plate zone (plate_y*x*). Distances are
    centre to centre in the plane of the plate (x, y).
    """
    found = []
    for joint in graph["joints"]:
        for n, bolt in enumerate(joint["bolts"]):
            if any(str(e).startswith("plate_y") for e in (bolt["a"], bolt["b"])):
                found.append((joint["id"], n, bolt["at_m"][0], bolt["at_m"][1]))
    lines = []
    for i, (ja, na, xa, ya) in enumerate(found):
        for jb, nb, xb, yb in found[i + 1:]:
            if ja == jb:
                continue
            d = math.hypot(xa - xb, ya - yb)
            if d < MIN_BOLT_GAP:
                raise ValueError(f"bolts {ja}[{na}] and {jb}[{nb}] are {d * 1000:.1f} mm apart")
            if d < 0.020:
                lines.append(f"{ja}[{na}] ({xa * 1000:.1f}, {ya * 1000:.1f}) to {jb}[{nb}] "
                             f"({xb * 1000:.1f}, {yb * 1000:.1f}): {d * 1000:.1f} mm")
    deck = {(round(b["at_m"][0], 4), round(b["at_m"][1], 4)) for b in bolts_of(graph, "plate_deck")}
    for hx in DECK_HOLE_X:
        for hy in deck_rows():
            if (round(hx, 4), round(hy, 4)) in deck:
                continue
            for j, n, x, y in found:
                d = math.hypot(hx - x, hy - y)
                if d < 0.020 and j != "plate_deck":
                    lines.append(f"empty deck hole ({hx * 1000:.1f}, {hy * 1000:.1f}) to {j}[{n}] "
                                 f"({x * 1000:.1f}, {y * 1000:.1f}): {d * 1000:.1f} mm")
    return lines


PLAIN_WORDS = {"plate", "backstop"}  # removed v2 ids that are also ordinary words of the notes


def text_mentions(graph: dict, gone: set[str]) -> list[str]:
    """Text fields (notes, labels, descriptions) that name an id in `gone`, for review.

    The ids in PLAIN_WORDS are left out: as words they are in almost every note.
    """
    gone = gone - PLAIN_WORDS
    found = []

    def walk(obj, trail):
        if isinstance(obj, dict):
            for key, val in obj.items():
                if key in TEXT_KEYS and isinstance(val, str):
                    hit = sorted(gone.intersection(WORD.findall(val)))
                    if hit:
                        found.append(f"{trail}/{key}: {', '.join(hit)}")
                else:
                    walk(val, f"{trail}/{key}")
        elif isinstance(obj, list):
            for n, val in enumerate(obj):
                tag = val.get("id", n) if isinstance(val, dict) else n
                walk(val, f"{trail}[{tag}]")

    walk(graph, "")
    return found


# ------------------------------------------------------------------------------- checks
TEXT_KEYS = {"note", "what", "label", "title", "description", "src", "tag", "frame", "id"}
WORD = re.compile(r"[A-Za-z0-9_]+")


def record_ids(graph: dict) -> set[str]:
    """Ids of the nodes, surfaces, conductors and joints of a graph."""
    ids = {n["id"] for n in graph["nodes"]}
    ids |= {s["id"] for n in graph["nodes"] for s in n.get("surfaces", [])}
    ids |= {c["id"] for c in graph["conductors"]}
    ids |= {j["id"] for j in graph.get("joints", [])}
    return ids


def references_to(data, gone: set[str]) -> list[str]:
    """Places outside the text fields where a key or a word of a string is an id in `gone`.

    Works on a graph and on a case file alike. A word is a run of letters, digits and
    underscores, so `camera_mount.t` and `camera_mount` are both found.
    """
    found = []

    def walk(obj, trail):
        if isinstance(obj, dict):
            for key, val in obj.items():
                if gone.intersection(WORD.findall(key)):
                    found.append(f"{trail}/{key} (key)")
                if key in TEXT_KEYS:
                    continue
                walk(val, f"{trail}/{key}")
        elif isinstance(obj, list):
            for n, val in enumerate(obj):
                tag = val.get("id", n) if isinstance(val, dict) else n
                walk(val, f"{trail}[{tag}]")
        elif isinstance(obj, str) and gone.intersection(WORD.findall(obj)):
            found.append(f"{trail} = {obj}")

    walk(data, "")
    return found


def check_chain(graph: dict, gone: set[str]) -> None:
    """Refuse a chain that still names a removed id or that ends a conductor on nothing.

    `gone` holds every id that some step of the chain had and the final graph has not.
    """
    left = references_to(graph, gone)
    if left:
        raise ValueError("the chain still names removed ids: " + "; ".join(left))
    nodes = {n["id"] for n in graph["nodes"]}
    for cond in graph["conductors"]:
        for end in (cond["a"], cond["b"]):
            if end != "mount" and end not in nodes:
                raise ValueError(f"conductor {cond['id']} ends on '{end}', which is not a node")
    for joint in graph["joints"]:
        for bolt in joint["bolts"]:
            for end in (bolt["a"], bolt["b"]):
                if end != "mount" and end not in nodes:
                    raise ValueError(f"joint {joint['id']} ends on '{end}', which is not a node")
    surfaces = {s["id"] for n in graph["nodes"] for s in n.get("surfaces", [])}
    footprint = graph["mount"]["footprint"]["id"]
    for node in graph["nodes"]:
        for surface in node.get("surfaces", []):
            for mask in surface.get("masked_by", []):
                if mask not in surfaces and mask != footprint:
                    raise ValueError(f"surface {surface['id']} is masked by '{mask}', which "
                                     "is not a surface")
    for table in ("nodes", "conductors", "joints"):
        ids = [r["id"] for r in graph[table]]
        twice = sorted({i for i in ids if ids.count(i) > 1})
        if twice:
            raise ValueError(f"{table}: ids written twice: {twice}")


# -------------------------------------------------------------------------------- build
DESCRIPTION = (
    "v3: the high-fidelity model of PACT on its pallet carrier, built by "
    "design/v3_drafts/integration/build_v3.py from graphs/v2.json. Every bolted joint of v2 "
    "that was one lumped conductor is resolved: every bolt is its own node (head leg, thread "
    "leg and its share of the clamped contact), isolators and pads are explicit parts, and "
    "parts are split into zones where bolt or heat-source position matters. Assemblies, in "
    "the order applied (design/v3_drafts/): 1 a1_plates (mounting plate, kickplates and "
    "backstop in zones, their bolted joints, the nine #8-32 deck bolts on G10 washers and the "
    "gap-radiation mount legs to the Alodine carrier deck); 2 a2_motor (motor housing, its "
    "lid, the stator of the XRT-U-60 stage, the XD-C controller); 3 a3_imaging (camera "
    "fixture by part, cameras, lenses, copper end fitting, stage rotor, strap end block on "
    "the backstop); 4 a4_housing (the radiator plate in zones with its walls, the Jetson "
    "carrier, module clamp and EPS board bolted into it, isolated feet; sloped end walls as "
    "a rectangle and a triangle per face); 5 a5_lock (launch lock and lens blocking plate); "
    "then the integrator's fixes (the strap mass, the deck holes under the lock screws). "
    "Owner decisions of 2026-12-03 held here: the motor controller PCB contacts the lid (one "
    "node, two clamp screws and face contact; a two-board model is an option of the "
    "assembly-2 builder for a sensitivity run); the lengthened motor-housing lid with its "
    "foot screws; the camera seats on the fixture are plain 6061-T6; the launch lock CAD is "
    "under revision and both lenses are modelled in contact with it; the lock screws are "
    "what fits the lock's holes (M4), with area contact on the plate; the radiative plate "
    "keeps its walls, there is no separate EPS housing, and the Jetson carrier and the EPS "
    "board bolt straight into the radiative plate; nine deck bolts; the payload is on its "
    "pallet carrier in every environment (on_spirit_n1, transfer_pc, worksite_pc); sloped "
    "walls use the triangle shape. The lens survival limit stays -20 C and nothing is "
    "optimised toward it. Values without a source are tagged ASSUMED and their notes give "
    "the reason and the arithmetic")

def removed_ids(graph: dict, seen: set[str]) -> set[str]:
    """The ids in `seen` (every id some step of the chain had) that `graph` no longer has."""
    return seen - record_ids(graph)


def build_steps() -> tuple[dict, list[tuple[str, float]], set[str]]:
    """The chained graph, the mass after each step (label, kg) and the ids removed on the way."""
    v2 = json.loads((ROOT / "graphs" / "v2.json").read_text(encoding="utf-8"))
    seen = record_ids(v2)
    graph = load(A1).build_graph()
    seen |= record_ids(graph)
    steps = [("a1 (graphs/v2.json with assembly 1)", graph_mass(graph))]
    for label, script, kwargs in CHAIN:
        graph = load(script).apply(graph, **kwargs)
        seen |= record_ids(graph)
        steps.append((label, graph_mass(graph)))
    integration_fixes(graph)
    steps.append(("integration fixes", graph_mass(graph)))

    total = steps[-1][1]
    graph["totals"]["mass_kg"] = round(total, 3)
    graph["totals"]["note"] += (
        f". v3 chain: {total:.3f} kg, recomputed once after all transforms from the mass items "
        "of the nodes and the screws of the joints (the sums quoted above by the single "
        "assemblies are theirs on the assembly-1 graph alone); the strap item on zone "
        "bstop_y2z1 is cut to the ropes (integration fix fix_strap_mass), so the copper end "
        "block of assembly 3 is counted once")
    graph["name"] = "v3"
    graph["description"] = DESCRIPTION
    gone = removed_ids(graph, seen)
    check_chain(graph, gone)
    return graph, steps, gone


def build_graph() -> dict:
    """The chained v3 graph as a new dict (see the module notes)."""
    return build_steps()[0]


# ---------------------------------------------------------------------------------- main
def canonical(graph: dict) -> str:
    """The graph as text in the canonical format of `thermal.py fmt`."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from tcs.inputs.fmt import format_text
    return format_text(json.dumps(graph, indent=1) + "\n")


def counts(graph: dict) -> dict:
    """Written nodes, bolts, surfaces, conductors and joints of a graph."""
    return {
        "nodes": len(graph["nodes"]),
        "bolts": sum(len(j["bolts"]) for j in graph.get("joints", [])),
        "surfaces": sum(len(n.get("surfaces", [])) for n in graph["nodes"]),
        "conductors": len(graph["conductors"]),
        "joints": len(graph.get("joints", [])),
    }


def main() -> None:
    graph, steps, gone = build_steps()
    out = ROOT / "graphs" / "v3.json"
    out.write_text(canonical(graph), encoding="utf-8", newline="\n")
    print(f"wrote {out}")
    print("counts:", counts(graph), f"mass {graph['totals']['mass_kg']} kg")
    print(f"ids removed on the way ({len(gone)}), none named outside the text fields:")
    print("  " + ", ".join(sorted(gone)))
    for cases in sys.argv[1:]:
        data = json.loads(Path(cases).read_text(encoding="utf-8"))
        left = references_to(data, gone)
        print(f"  {cases}: " + ("; ".join(left) if left else "names none of them"))
    mentions = text_mentions(graph, gone)
    print(f"text fields that name a removed id ({len(mentions)}), for review:")
    for line in mentions:
        print("  " + line)
    lines = plate_bolt_clearances(graph)
    print(f"bolts in the mounting plate within 20 mm of another joint's bolt or an empty deck "
          f"hole ({len(lines)}; none closer than {MIN_BOLT_GAP * 1000:g} mm between bolts):")
    for line in lines:
        print("  " + line)
    print("mass after each step, kg (step, mass, change):")
    last = None
    for label, mass in steps:
        change = "" if last is None else f"  {mass - last:+.4f}"
        print(f"  {label:38s} {mass:.4f}{change}")
        last = mass
    a1 = load(A1).build_graph()
    for label, script, kwargs in CHAIN:
        alone = load(script).apply(copy.deepcopy(a1), **kwargs)
        print(f"  {label} alone on a1: {counts(alone)} mass {graph_mass(alone):.4f}")


if __name__ == "__main__":
    main()

"""Builds design/v3_drafts/a3_imaging/v3_a3.json from the assembly-1 graph (assembly 3 of v3).

Assembly 3 is the imaging head: the camera fixture, the two cameras, the two lenses, the
copper end fitting, the rotor of the rotation stage and the thermal strap to the backstop.
`apply(graph)` takes the assembly-1 graph (or that graph after other assemblies' transforms)
and returns it with only this assembly's records changed:

    - node camera_mount (fixture and rotor, one lump in v2) is replaced by the four bolted
      bodies of the fixture (a3_fix_floor, a3_fix_wall_rotor, a3_fix_wall_mid,
      a3_fix_wall_far) and the rotor (a3_rotor);
    - the lumped conductors vis_camera_mount, swir_camera_mount and mount_end_fitting are
      replaced by joints with every screw as a node (a3_vis_cam, a3_swir_cam, a3_endfit),
      the fixture's own screws (a3_floor_walls) and the rotor screws (a3_rotor_wall,
      a3_rotor_tab, a3_rotor_m2p5) are added;
    - the strap gets its backstop end: node a3_strap_block and joint a3_strap_bstop;
    - the lenses, the cameras and the end fitting keep their v2 ids, masses, limits, power and
      surfaces; the hand-tightened and bonded links (C-mount threads, pads, front element,
      bearing, strap rope) keep their v2 values, with notes from the CAD.

Usage (from the repository root):
    python design/v3_drafts/a3_imaging/build_a3.py
    python thermal.py fmt design/v3_drafts/a3_imaging/v3_a3.json
The script prints the per-joint table that the hand-over quotes.

Every number that is not a v2 value is computed here, so the arithmetic in the notes of the
graph file is the arithmetic that ran. Lengths in metres unless a name ends in _mm.
Dimensions tagged "CAD" were read from the owner's STEP files (not in the repository).
"""

import copy
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# ----------------------------------------------------------------------------- constants
K_AL = 167.0  # W/m/K, 6061 (INPUTS 8.4)
K_SS = 14.4  # W/m/K, 304 / 18-8 (INPUTS 8.4); taken for 316 as well (ASSUMED)
K_CU = 390.0  # W/m/K, copper (INPUTS 8.4)

# contact conductances per unit area, W/m^2/K (ASSUMED; the values of assembly 1)
H_AL_AL = 7000.0  # bare Al on Al (or Cu on Al) in the clamped zone (range 3000 to 20000)
H_STEEL = 5000.0  # steel on Al, Cu or steel under a head (range 3000 to 10000)
H_THREAD = 5000.0  # loaded thread flanks
H_INDIUM = 5000.0  # indium foil over the whole faying face (range 2000 to 10000)

# anodize film of a bought part against a bare fixture face (research/pc_mount_and_deck.md 3)
K_OXIDE = 0.7  # W/m/K
T_OXIDE = 12.7e-6  # m
HARD_OXIDE = 3.0e9  # Pa
SPREAD_OXIDE = 3.5  # spreading in the film, middle of the 2 to 5 of the research note
NUT = 0.2  # nut factor

# The fixture is the owner's part; the cameras' own mating faces are the makers'.
SRC_OWNER = "owner 2026-12-03"
OWNER_SEAT = ("Fixture side of the seat: bare 6061-T6, finish GIVEN for now (owner 2026-12-03: "
              "\"I don't think we're going to be anodizing the camera seats, just regular "
              "6061-t6 for that part.\"). ")
# camera_face of build_joints and apply: the finish of the bought part's own mating face
CAMERA_FACES = {"anodized": 1.0, "painted": 0.3, "bare": None}  # factor on the film part

SILVER = "silver_teflon_10mil"
SRC_FIX = "CAD: imaging+thermalendfitting.STEP"
SRC_BOLT = "research/pc_mount_and_deck.md 3"

# screws of the head, as drawn in the CAD (sizes in mm; torque ASSUMED, N m)
SCREWS = {
    "m1p6": {"name": "M1.6", "d": 1.6, "as": 1.27, "dp": 1.373, "head": 3.0, "torque": 0.10},
    "m2": {"name": "M2", "d": 2.0, "as": 2.07, "dp": 1.740, "head": 3.8, "torque": 0.20},
    "m2p5": {"name": "M2.5", "d": 2.5, "as": 3.39, "dp": 2.208, "head": 5.0, "torque": 0.40},
    "n2": {"name": "#2-56", "d": 2.184, "as": 2.39, "dp": 1.890, "head": 3.56, "torque": 0.25},
}
SCREWS["m2p5s"] = dict(SCREWS["m2p5"], head=4.5)  # M2.5 socket head (the pan head is 5.0)

# head box of v2 (body frame, operating pose), metres
X_TOP, X_FLOOR = 0.009175, 0.052575  # outer face of the end fitting, outer face of the floor
Y_PORT, Y_STBD = -0.044088, 0.041462
Z_REAR, Z_FRONT = 0.055262, 0.095262
# planes of the fixture bodies from the CAD (x = 1105.564 - Y, y = X - 36.100, z = Z + 137.514)
X_FLOOR_TOP = 0.046575  # floor plate 6 mm
X_WALL_TOP = 0.0156  # top of the middle and far walls, underside of the end fitting
Y_W1 = -0.037738  # inner face of the rotor wall (6.35 mm)
Y_MID = (-0.008638, 0.005862)  # middle wall (14.5 mm)
Y_FAR = 0.031462  # inner face of the far wall (10 mm)
Y_ROTOR_FACE = -0.047263  # rotor face; the 3.175 mm flange plate lies between it and Y_PORT
Y_CUT_REAR = -0.007  # see rear_front_pieces


def r(v: float, n: int = 9) -> float:
    """Round and drop a negative zero."""
    return round(v, n) + 0.0


def g6(v: float) -> float:
    """A conductance to 4 significant digits."""
    return float(f"{v:.4g}")


def gpart(what, g, tag, note, src=None):
    part = {"what": what, "g_w_per_k": g6(g), "tag": tag}
    if src:
        part["src"] = src
    part["note"] = note
    return part


def series(parts) -> float:
    """Conductance of parts in series (every part of this file is a g_w_per_k part)."""
    return 1.0 / sum(1.0 / (p["g_w_per_k"] * p.get("count", 1)) for p in parts)


def annulus_mm2(outer: float, inner: float) -> float:
    return math.pi / 4.0 * (outer**2 - inner**2)


# ------------------------------------------------------------------------ parts of a bolt
def preload_n(s) -> float:
    return s["torque"] / (NUT * s["d"] * 1e-3)


def head_part(s, hole, seat, kind="socket head"):
    area = annulus_mm2(s["head"], hole)
    return gpart(f"contact, {kind} on {seat}", H_STEEL * area * 1e-6, "ASSUMED",
                 f"h {H_STEEL:g} W/m2/K (ASSUMED; 3000 to 10000) x {area:.2f} mm2 (annulus "
                 f"{s['head']:g} / {hole:g} mm; no washer in the CAD)", SRC_BOLT)


def shank_part(s, what, length_mm, basis):
    half = length_mm / 2.0
    return gpart(f"{s['name']} shank, {what}", K_SS * s["as"] * 1e-6 / (half * 1e-3), "DERIVED",
                 f"k A / L: {K_SS:g} W/m/K x {s['as']:g} mm2 (stress area) / {half:.3f} mm: half "
                 f"of the conduction length {length_mm:.3f} mm = {basis}")


def thread_part(s, engage_mm, into):
    area = math.pi * s["dp"] * engage_mm
    return gpart(f"thread contact, screw to {into}", H_THREAD * area * 1e-6, "ASSUMED",
                 f"h {H_THREAD:g} W/m2/K (ASSUMED, loaded flanks) x {area:.2f} mm2 (cylinder at "
                 f"the {s['dp']:g} mm pitch diameter over the {engage_mm:.3g} mm engagement of "
                 "the CAD)")


def zone_mm2(s, hole, clip_mm2=0.0) -> float:
    return annulus_mm2(2.5 * s["d"], hole) - clip_mm2


def zone_part(s, hole, pair, h=H_AL_AL, clip_mm2=0.0, extra=""):
    area = zone_mm2(s, hole, clip_mm2)
    force = preload_n(s)
    return gpart(f"contact in the clamped zone around the screw, {pair}", h * area * 1e-6,
                 "ASSUMED",
                 f"h {h:g} W/m2/K (ASSUMED) x {area:.2f} mm2 (annulus {2.5 * s['d']:.3g} mm = "
                 f"2.5 d outside, {hole:g} mm hole inside"
                 + (f", less {clip_mm2:.2f} mm2 cut off by the edge of the face" if clip_mm2
                    else "")
                 + f"); {s['torque']:g} N m (ASSUMED) and nut factor {NUT:g} give {force:.0f} N "
                 f"and {force / area:.0f} MPa in the zone. The face outside the zone is taken "
                 "as not in contact" + extra, SRC_BOLT)


def film_parts(s, whose, camera_face):
    """The film on the bought part's own mating face: a list of one part, or none if bare."""
    factor = CAMERA_FACES[camera_face]
    if factor is None:
        return []
    force = preload_n(s)
    real = force / HARD_OXIDE
    g = K_OXIDE * real / T_OXIDE * SPREAD_OXIDE * factor
    bracket = "" if factor == 1.0 else f" x {factor:g} (BRACKET CASE '{camera_face}', not nominal)"
    return [gpart(f"anodize film of {whose} in the clamped zone", g, "ASSUMED",
                  f"k A_r / t x spreading: {K_OXIDE:g} W/m/K x {real * 1e6:.3f} mm2 (real "
                  f"contact area = {force:.0f} N / {HARD_OXIDE / 1e9:g} GPa oxide hardness) / "
                  f"{T_OXIDE * 1e6:g} um x {SPREAD_OXIDE:g} (spreading in the film, 2 to 5)"
                  f"{bracket}. This is the one film of the seat and it is on the maker's face "
                  f"({whose}); the fixture face against it is bare (owner 2026-12-03), which "
                  "is the pairing of the research note (one face anodized, the other bare; "
                  "oxide hardness whatever the counterface). The finish of the bought part's "
                  "mating face is not published (ASSUMED anodized, as its housing): a bare "
                  "face leaves this part out, a paint film is worse (range of this part about "
                  "0.3 to 3 times; the top of it also covers a real contact area set by the "
                  "softer bare 6061-T6 face, about 1 GPa)", SRC_BOLT)]


def constr_part(what, k, radius_mm):
    return gpart(what, 4.0 * k * radius_mm * 1e-3, "DERIVED",
                 f"4 k a = 4 x {k:g} W/m/K x {radius_mm:.4g} mm: constriction from the contact "
                 "zone into the part (disc on a half space)")


# --------------------------------------------------------------------------------- joints
def build_joints(camera_face: str = "anodized"):
    """The joints of the assembly; camera_face is a key of CAMERA_FACES (nominal: anodized)."""
    joints = []
    face_note = ("Camera side of the seat: the maker's own face, finish not published; taken "
                 "as anodized (ASSUMED; owner question), which is the film part of the contact "
                 "list and most of its resistance. ")
    if camera_face != "anodized":
        face_note = f"BRACKET CASE, camera face {camera_face}: not the nominal graph. "
    m16, m2, m25, n2 = SCREWS["m1p6"], SCREWS["m2"], SCREWS["m2p5"], SCREWS["n2"]
    no_iso = ("No isolator: every path of the head should carry camera heat to the end "
              "fitting and the strap. Strength not analysed. ")

    # visible camera on the floor plate: 4 x M2 x 6 from below
    under, engage = 6.0 - 2.5, 2.91
    length = under + engage / 2
    joints.append({
        "id": "a3_vis_cam", "fastener": "m2x6_shcs_a3", "tag": "ASSUMED",
        "src": SRC_FIX + "; " + SRC_OWNER,
        "note": "Visible camera on the floor plate of the fixture: 4 x M2 x 6 socket head "
                "(316, as drawn in the CAD) from outside through the 6 mm floor (counterbore "
                "4.4 x 2.5 mm, hole 2.4 mm) into the M2 holes of the camera base (JAI pattern "
                "12 x 22 mm, read from the camera STEP: the fixture's four holes match it; the "
                "camera's three M3 holes are not used). The camera base lies on the bare floor; "
                "no pad between them in the CAD. Replaces the v2 conductor vis_camera_mount "
                "(0.4 W/K). " + OWNER_SEAT + face_note + no_iso
                + "Bolts at the CAD holes: the CAD bay is centred at y "
                "-23.19 mm, the v2 camera surface at y -21.57 mm (surfaces kept as v2)",
        "head": [head_part(m2, 2.4, "the floor of the counterbore"),
                 shank_part(m2, "head to bolt node", length,
                            f"{under:g} floor under the head + {engage / 2:.3f} (half of the "
                            f"{engage:g} mm engagement)")],
        "thread": [shank_part(m2, "bolt node to the middle of the engagement", length,
                              "the other half"),
                   thread_part(m2, engage, "the tapped hole of the camera housing")],
        "contact": [constr_part("constriction into the 6 mm floor plate", K_AL, 2.5),
                    zone_part(m2, 2.4, "camera base on the bare floor"),
                    *film_parts(m2, "the camera base", camera_face)],
        "bolts": [{"at_m": [X_FLOOR_TOP, y, z], "a": "a3_fix_floor", "b": "vis_camera"}
                  for y in (-0.02914, -0.01714) for z in (0.064264, 0.086264)],
    })

    # SWIR camera on the middle wall: 2 x #2-56 through the wall into the C-mount adapter
    under, engage = 10.566, 2.13
    length = under + engage / 2
    clip = 0.89  # the 5.46 mm zone runs 0.44 mm over the edge of the 7.2 mm adapter face
    joints.append({
        "id": "a3_swir_cam", "fastener": "n2x1_2_shcs_a3", "tag": "ASSUMED",
        "src": SRC_FIX + "; " + SRC_OWNER,
        "note": "SWIR camera on the middle wall of the fixture: 2 x #2-56 x 1/2 in socket "
                "head (316, the screw of the CAD; the fixture has two holes 15 mm apart, the "
                "CAD draws one screw) from the visible bay through the 14.5 mm wall "
                "(counterbore 4.76 x 2.18 mm, hole 2.59 mm) into the two tapped holes in the "
                "side of the camera's C-mount adapter plate (28.6 x 28.6 x 7.2 mm, read from "
                "the camera STEP: the only holes of the camera at 15 mm). The side face of the "
                "adapter lies in a 1.75 mm pocket of the wall; the adapter clears the floor by "
                "0.25 mm and the far wall by 0.5 mm, so this face is the only seat. The node "
                "swir_camera is the core with its adapter plate (one lump, as v2). Replaces the "
                "v2 conductor swir_camera_mount (0.4 W/K). " + OWNER_SEAT + face_note + no_iso,
        "head": [head_part(n2, 2.59, "the floor of the counterbore"),
                 shank_part(n2, "head to bolt node", length,
                            f"{under:g} wall under the head + {engage / 2:.3f} (half of the "
                            f"{engage:g} mm engagement)")],
        "thread": [shank_part(n2, "bolt node to the middle of the engagement", length,
                              "the other half"),
                   thread_part(n2, engage, "the tapped hole of the adapter plate")],
        "contact": [constr_part("constriction into the 14.5 mm middle wall", K_AL,
                                2.5 * n2["d"] / 2),
                    zone_part(n2, 2.59, "adapter side face on the bare pocket of the wall",
                              clip_mm2=clip),
                    *film_parts(n2, "the adapter plate", camera_face)],
        "bolts": [{"at_m": [x, 0.004112, 0.087764], "a": "a3_fix_wall_mid", "b": "swir_camera"}
                  for x in (0.039524, 0.024524)],
    })

    # copper end fitting on the middle and far walls: 4 x M2.5 x 10 pan head
    grip, engage = 6.4, 3.6
    length = grip + engage / 2
    joints.append({
        "id": "a3_endfit", "fastener": "m2p5x10_pan_a3", "tag": "ASSUMED", "src": SRC_FIX,
        "note": "Copper end fitting (79.2 x 40 x 6.4 mm) on the tops of the middle wall and "
                "the far wall: 4 x M2.5 x 10 pan head Torx (18-8, as drawn in the CAD) through "
                "2.55 mm holes of the copper into the walls, two per wall, engagement 3.6 mm "
                "= 1.4 d. The CAD names these 2.55 mm holes 'Tap Drill for M2.5 Helicoil', so "
                "the walls carry helical inserts (taken as locking, 1.5 d = 3.75 mm, in the "
                "4.4 mm deep holes; ASSUMED length). The fitting does not rest on the rotor "
                "wall. The CAD has 4 "
                "screws; INPUTS 13.3 says 5 (v2: 5 x 0.16 W/K). Replaces the v2 conductor "
                "mount_end_fitting (0.8 W/K). Faying faces bare copper on bare aluminium (no "
                "film in this joint; the owner's statement of 2026-12-03 on the camera seats "
                "is read as the whole fixture being plain 6061-T6). "
                + no_iso + "at_m is the middle of the grip in the copper",
        "head": [head_part(m25, 2.55, "the outer face of the copper", "pan head"),
                 shank_part(m25, "head to bolt node", length,
                            f"{grip:g} copper + {engage / 2:g} (half of the {engage:g} mm "
                            "engagement)")],
        "thread": [shank_part(m25, "bolt node to the middle of the engagement", length,
                              "the other half"),
                   thread_part(m25, engage, "the helical insert"),
                   gpart("thread contact, helical insert (18-8) to the wall",
                         H_THREAD * math.pi * 3.08 * 3.75 * 1e-6, "ASSUMED",
                         f"h {H_THREAD:g} W/m2/K (ASSUMED) x {math.pi * 3.08 * 3.75:.1f} mm2 "
                         "(cylinder at the 3.08 mm major diameter of the insert thread over "
                         "3.75 mm = 1.5 d); the wire of the insert itself is neglected")],
        "contact": [constr_part("constriction into the 6.4 mm copper plate", K_CU,
                                2.5 * m25["d"] / 2),
                    zone_part(m25, 2.55, "copper on the bare top of the wall"),
                    constr_part("constriction into the wall", K_AL, 2.5 * m25["d"] / 2)],
        "bolts": [{"at_m": [r((X_TOP + X_WALL_TOP) / 2), y, z], "a": "end_fitting", "b": wall}
                  for y, wall in ((-0.00231, "a3_fix_wall_mid"), (0.03734, "a3_fix_wall_far"))
                  for z in (0.059664, 0.080664)],
    })

    # the fixture itself: floor plate to the three walls, 2 x M1.6 x 8 each
    under, engage = 6.0 - 1.6, 3.6
    length = under + engage / 2
    joints.append({
        "id": "a3_floor_walls", "fastener": "m1p6x8_shcs_a3", "tag": "ASSUMED", "src": SRC_FIX,
        "note": "The fixture is four bolted bodies in the CAD (one part file with separate "
                "bodies, coincident faces at the floor top and six screws in the assembly): "
                "floor plate 85.55 x 40 x 6 mm and three cross walls. Each wall is held by 2 x "
                "M1.6 x 8 socket head (316) from outside through the floor (counterbore 3.2 x "
                "1.6 mm, hole 1.8 mm) into the foot of the wall, engagement 3.6 mm. The CAD "
                "draws the holes in the walls at 1.8 mm; they are taken as tapped M1.6 "
                "(ASSUMED). Faying faces bare aluminium (no film in this joint; the owner's "
                "statement of 2026-12-03 on the camera seats is read as the whole fixture "
                "being plain 6061-T6). v2 had the fixture as one node, so "
                "these joints have no v2 conductor. If the fixture is machined from one piece "
                "instead, these three joints become solid metal (owner question). " + no_iso,
        "head": [head_part(m16, 1.8, "the floor of the counterbore"),
                 shank_part(m16, "head to bolt node", length,
                            f"{under:g} floor under the head + {engage / 2:g} (half of the "
                            f"{engage:g} mm engagement)")],
        "thread": [shank_part(m16, "bolt node to the middle of the engagement", length,
                              "the other half"),
                   thread_part(m16, engage, "the tapped hole in the foot of the wall")],
        "contact": [constr_part("constriction into the 6 mm floor plate", K_AL, 2.0),
                    zone_part(m16, 1.8, "floor top on the foot of the wall"),
                    constr_part("constriction into the wall", K_AL, 2.0)],
        "bolts": [{"at_m": [X_FLOOR_TOP, y, z], "a": "a3_fix_floor", "b": wall}
                  for y, wall, zs in (
                      (-0.04091, "a3_fix_wall_rotor", (0.059764, 0.090764)),
                      (-0.00247, "a3_fix_wall_mid", (0.059764, 0.085264)),
                      (0.03718, "a3_fix_wall_far", (0.059764, 0.090764)))
                  for z in zs],
    })

    # rotor wall and flange plate on the rotor: 2 x M1.6 x 8 through the wall
    grip, engage = 2.35 + 3.175, 8.0 - 2.35 - 3.175
    length = grip + engage / 2
    rotor_common = ("The head hangs on the rotor of the XRT-U-60 stage by four M1.6 screws on "
                    "the rotor's own pattern (4 x M1.6 at 30.4 x 20 mm about the axis, read "
                    "from the stage STEP; the fixture holes match it and put the axis in the "
                    "front face of the fixture, x 30.275, z 95.262, as v2). A 3.175 mm "
                    "aluminium flange plate lies between the rotor wall and the rotor face; it "
                    "is lumped with the wall in node a3_fix_wall_rotor. A fifth hole of the "
                    "fixture (3.1 mm, counterbore 5.5 x 2.5, named 'CBORE for M2.5 SHCS' in "
                    "the CAD) matches one of the rotor's eight M2.5 holes on the 50 mm circle; "
                    "the CAD assembly has no screw in it. It is taken as fitted (joint "
                    "a3_rotor_m2p5; owner question). v2 had fixture and rotor as one node, so "
                    "this joint has "
                    "no v2 conductor; it is in series with the bearing (motor_path, 0.02 W/K), "
                    "which governs. Faces bare aluminium on bare stainless (no film; fixture "
                    "plain 6061-T6 as read from the owner's statement of 2026-12-03). No "
                    "isolator: the bearing already is one. Strength of "
                    "these small screws under launch loads not analysed. ")
    rotor_constr = gpart("constriction into the stainless rotor flange", 4 * K_SS * 2.0e-3,
                         "DERIVED", f"4 k a = 4 x {K_SS:g} W/m/K x 2 mm (stainless 304 / 316 by "
                         "the stage data sheet; the rotor flange is 5 mm thick)")
    steel_zone = zone_part(m16, 2.0, "flange plate on the rotor face", h=H_STEEL)
    joints.append({
        "id": "a3_rotor_wall", "fastener": "m1p6x8_shcs_a3", "tag": "ASSUMED",
        "src": SRC_FIX + "; XRT-U-60.step",
        "note": rotor_common + "This joint: the two screws below the axis (z 80.06), M1.6 x 8 "
                "from inside the visible bay through the 6.35 mm rotor wall (counterbore 3.5 x "
                "4 mm, hole 2.0 mm) and the flange plate into the rotor, engagement 2.475 mm",
        "head": [head_part(m16, 2.0, "the floor of the counterbore"),
                 shank_part(m16, "head to bolt node", length,
                            f"2.35 wall under the head + 3.175 flange plate + {engage / 2:.4g} "
                            f"(half of the {engage:g} mm engagement)")],
        "thread": [shank_part(m16, "bolt node to the middle of the engagement", length,
                              "the other half"),
                   thread_part(m16, engage, "the tapped hole of the rotor")],
        "contact": [constr_part("constriction into the rotor wall", K_AL, 2.0),
                    zone_part(m16, 2.0, "rotor wall on the flange plate"),
                    steel_zone, rotor_constr],
        "bolts": [{"at_m": [x, Y_ROTOR_FACE, 0.080064], "a": "a3_fix_wall_rotor",
                   "b": "a3_rotor"} for x in (0.040274, 0.020274)],
    })
    grip, engage = 3.175 - 1.6, 6.0 - (3.175 - 1.6)
    length = grip + engage / 2
    strip = K_AL * 0.0223 * 0.003175 / 0.0304
    joints.append({
        "id": "a3_rotor_tab", "fastener": "m1p6x6_shcs_a3", "tag": "ASSUMED",
        "src": SRC_FIX + "; XRT-U-60.step",
        "note": rotor_common + "This joint: the two screws above the axis (z 110.46), M1.6 x 6 "
                "through the round tab of the flange plate only (counterbore 3.5 x 1.6 mm, hole "
                "1.8 mm), engagement 4.425 mm. The tab stands 17 mm in front of the fixture and "
                "is not drawn, so rule J2 reports these two bolts",
        "head": [head_part(m16, 1.8, "the floor of the counterbore in the flange plate"),
                 shank_part(m16, "head to bolt node", length,
                            f"1.575 flange plate under the head + {engage / 2:.4g} (half of the "
                            f"{engage:g} mm engagement)")],
        "thread": [shank_part(m16, "bolt node to the middle of the engagement", length,
                              "the other half"),
                   thread_part(m16, engage, "the tapped hole of the rotor")],
        "contact": [gpart("flange plate, tab screw to the clamped zone of the wall screw",
                          strip, "DERIVED",
                          f"k t w / L: {K_AL:g} W/m/K x 3.175 mm x 22.3 mm (half of the 44.6 "
                          "mm plate per screw) / 30.4 mm (distance between the two screw "
                          "rows); the contact of the plate with the wall is taken as that of "
                          "joint a3_rotor_wall (plate and wall are one node)"),
                    zone_part(m16, 1.8, "flange plate on the rotor face", h=H_STEEL),
                    rotor_constr],
        "bolts": [{"at_m": [x, Y_ROTOR_FACE, 0.110464], "a": "a3_fix_wall_rotor",
                   "b": "a3_rotor"} for x in (0.040274, 0.020274)],
    })

    m25s = SCREWS["m2p5s"]
    grip, engage = (6.35 - 2.5) + 3.175, 10.0 - (6.35 - 2.5) - 3.175
    length = grip + engage / 2
    joints.append({
        "id": "a3_rotor_m2p5", "fastener": "m2p5x10_shcs_a3", "tag": "ASSUMED",
        "src": SRC_FIX + "; XRT-U-60.step",
        "note": rotor_common + "This joint: the screw of the fifth hole, 25 mm below the axis "
                "(z 70.26): M2.5 x 10 socket head (length ASSUMED: the rotor hole is 4.2 mm "
                "deep) from inside the visible bay through the rotor wall (3.85 mm under the "
                "head) and the flange plate into the rotor, engagement 2.975 mm",
        "head": [head_part(m25s, 3.1, "the floor of the counterbore"),
                 shank_part(m25s, "head to bolt node", length,
                            f"3.85 wall under the head + 3.175 flange plate + {engage / 2:.4g} "
                            f"(half of the {engage:g} mm engagement)")],
        "thread": [shank_part(m25s, "bolt node to the middle of the engagement", length,
                              "the other half"),
                   thread_part(m25s, engage, "the tapped hole of the rotor")],
        "contact": [constr_part("constriction into the rotor wall", K_AL, 3.125),
                    zone_part(m25s, 3.1, "rotor wall on the flange plate"),
                    zone_part(m25s, 3.1, "flange plate on the rotor face", h=H_STEEL),
                    gpart("constriction into the stainless rotor flange",
                          4 * K_SS * 3.125e-3, "DERIVED",
                          f"4 k a = 4 x {K_SS:g} W/m/K x 3.125 mm")],
        "bolts": [{"at_m": [0.030275, Y_ROTOR_FACE, 0.070262], "a": "a3_fix_wall_rotor",
                   "b": "a3_rotor"}],
    })

    # backstop end of the strap: copper block with indium, 2 x M4 x 12
    m4_as, m4_engage = 8.78, 6.0
    a_washer, a_head = annulus_mm2(8.0, 4.3), annulus_mm2(7.0, 4.5)
    grip = 0.8 + 5.0 + 0.1
    half = (grip + m4_engage / 2) / 2
    a_thread, a_insert = math.pi * 3.545 * m4_engage, math.pi * 4.9 * m4_engage
    a_face = 42.0 * 32.0 - 14.1 * 25.2 - 2 * math.pi / 4 * 4.5**2
    joints.append({
        "id": "a3_strap_bstop", "fastener": "m4x12_shcs_a3", "tag": "ASSUMED",
        "src": "INPUTS 4, 13.3; CAD: kickloads_plate.STEP (slot)",
        "note": "Backstop end of the camera strap (design of v3 assembly 3; the strap and its "
                "backstop fitting are not in the CAD). The back wall of the CAD has a slot 14.1 "
                "x 25.2 mm through its 15.875 mm (y -15.6 to -1.5, z 44.9 to 70.1): a block of "
                "27 ropes in 3 rows of 9 at the 2.75 mm pitch of the camera end fitting is 14 x "
                "25 mm, so the slot is taken as the seat of the strap's end block. Design: a "
                "copper end block with a stem 14 x 25 mm in the slot (sliding fit, no contact "
                "counted) and a flange 42 x 32 x 5 mm on the inner face of the backstop, 0.1 mm "
                "indium foil under the flange (owner: indium at the strap ends), held by 2 x M4 "
                "x 12 socket head (A2-70) with flat washers into locking helical inserts (6 mm "
                "= 1.5 d) in the backstop, 14 mm either side of the slot centre (7 mm = "
                "1.7 d from the slot edge). Flange 5 mm: stiff enough to spread 2 x 2.5 kN over "
                "the foil (5 MPa mean, above the 2 to 3 MPa at which indium flows). No "
                "isolator: this is the heat path of the cameras. The 0.2 W/K rating of "
                "strap_camera already includes the end interfaces with indium (INPUTS 4), so "
                "this joint counts the backstop interface a second time: the foil alone ("
                f"{H_INDIUM * a_face * 1e-6:.2f} W/K) in series lowers the strap from 0.200 to "
                f"{1 / (1 / 0.2 + 1 / (H_INDIUM * a_face * 1e-6)):.3f} W/K (4 percent); with "
                "the spreading in the backstop, which no rating includes, the strap path is "
                "0.186 W/K. Not removed from the rating: the rating is GIVEN end to end",
        "head": [
            gpart("contact, washer on the copper flange", H_STEEL * a_washer * 1e-6, "ASSUMED",
                  f"h {H_STEEL:g} W/m2/K (ASSUMED) x {a_washer:.1f} mm2 (washer 8 / 4.3)",
                  SRC_BOLT),
            gpart("18-8 flat washer 8 / 4.3 x 0.8, through the thickness",
                  K_SS * a_washer * 1e-6 / 0.8e-3, "DERIVED",
                  f"k A / t: {K_SS:g} W/m/K x {a_washer:.1f} mm2 / 0.8 mm"),
            gpart("contact, socket head on the washer", H_STEEL * a_head * 1e-6, "ASSUMED",
                  f"h {H_STEEL:g} W/m2/K (ASSUMED) x {a_head:.1f} mm2 (annulus 7 / 4.5)",
                  SRC_BOLT),
            gpart("M4 shank, head to bolt node", K_SS * m4_as * 1e-6 / (half * 1e-3), "DERIVED",
                  f"k A / L: {K_SS:g} W/m/K x {m4_as:g} mm2 / {half:.3g} mm (half of 0.8 washer "
                  "+ 5 flange + 0.1 foil + 3, half of the engagement)"),
        ],
        "thread": [
            gpart("M4 shank, bolt node to the middle of the thread engagement",
                  K_SS * m4_as * 1e-6 / (half * 1e-3), "DERIVED",
                  f"k A / L: {K_SS:g} W/m/K x {m4_as:g} mm2 / {half:.3g} mm (the other half)"),
            gpart("thread contact, screw to helical insert", H_THREAD * a_thread * 1e-6,
                  "ASSUMED", f"h {H_THREAD:g} W/m2/K (ASSUMED) x {a_thread:.1f} mm2 (cylinder at "
                  "the 3.545 mm pitch diameter over 6 mm), as assembly 1"),
            gpart("thread contact, helical insert (18-8, locking) to the backstop",
                  H_THREAD * a_insert * 1e-6, "ASSUMED",
                  f"h {H_THREAD:g} W/m2/K (ASSUMED) x {a_insert:.1f} mm2 (cylinder at the 4.9 mm "
                  "pitch diameter of the insert over 6 mm), as assembly 1"),
        ],
        "contact": [
            gpart("indium foil between the copper flange and the backstop, share of one bolt",
                  H_INDIUM * a_face / 2 * 1e-6, "ASSUMED",
                  f"h {H_INDIUM:g} W/m2/K (ASSUMED; 2000 to 10000 for a foil filler over the "
                  f"whole faying face) x {a_face / 2:.0f} mm2: half of the faying face "
                  f"{a_face:.0f} mm2 = flange 42 x 32 less the slot 14.1 x 25.2 and two 4.5 mm "
                  "holes. Backstop face bare under the foil (no tape, no anodize)",
                  "research/conduction_network.md 2"),
            gpart("backstop, flange footprint to the centre of the zone, share of one bolt",
                  K_AL * 0.021 * 0.015875 / 0.02, "DERIVED",
                  f"k t w / L: {K_AL:g} W/m/K x 15.875 mm x 21 mm (half of the flange) / 20 mm "
                  "(ASSUMED mean path from the footprint, centre y -8.55 z 57.5, into the zone "
                  "40.9 x 95.25 mm, centre y -8.55 z 52.4)"),
        ],
        "bolts": [{"at_m": [-0.079375, y, 0.0575], "a": "a3_strap_block", "b": "bstop_y2z1"}
                  for y in (-0.02255, 0.00545)],
    })
    return joints


FASTENERS = {
    "m2x6_shcs_a3": {"material": "a4_316_a3", "mass_kg": 0.00033, "tag": "ASSUMED",
                     "note": "M2 x 6 socket head, 316 (the screw of the CAD assembly); about "
                             "0.33 g from the nominal volume"},
    "n2x1_2_shcs_a3": {"material": "a4_316_a3", "mass_kg": 0.00055, "tag": "ASSUMED",
                       "note": "#2-56 x 1/2 in socket head, 316 (the screw of the CAD "
                               "assembly); about 0.55 g"},
    "m2p5x10_pan_a3": {"material": "a2_70", "mass_kg": 0.00058, "tag": "ASSUMED",
                       "note": "M2.5 x 10 pan head Torx, 18-8 (the screw of the CAD assembly); "
                               "about 0.58 g"},
    "m1p6x8_shcs_a3": {"material": "a4_316_a3", "mass_kg": 0.00022, "tag": "ASSUMED",
                       "note": "M1.6 x 8 socket head, 316 (the screw of the CAD assembly); "
                               "about 0.22 g"},
    "m1p6x6_shcs_a3": {"material": "a4_316_a3", "mass_kg": 0.00019, "tag": "ASSUMED",
                       "note": "M1.6 x 6 socket head, 316 (the screw of the CAD assembly); "
                               "about 0.19 g"},
    "m2p5x10_shcs_a3": {"material": "a4_316_a3", "mass_kg": 0.00062, "tag": "ASSUMED",
                        "note": "M2.5 x 10 socket head, 316 (not in the CAD assembly; the "
                                "fixture and the rotor have its hole); about 0.62 g"},
    "m4x12_shcs_a3": {"material": "a2_70", "mass_kg": 0.002, "tag": "ASSUMED",
                      "note": "M4 x 12 socket head ISO 4762, A2-70, with one flat washer; about "
                              "2 g; into a locking helical insert"},
}
MATERIALS = {
    "a4_316_a3": {"cp_j_per_kg_k": 500.0, "k_w_per_m_k": K_SS, "rho_kg_per_m3": 8000.0,
                  "tag": "ASSUMED", "src": "INPUTS 8.4",
                  "note": "316 (A4) stainless screws of the imaging head, the grade of the "
                          "screws in the CAD assembly; k taken as the VERIFIED 304 value 14.4 "
                          "W/m/K of INPUTS 8.4 (316 is within about 10 percent); cp and density "
                          "ASSUMED"},
}


# ---------------------------------------------------------------------------------- nodes
def rect(sid, normal, x, y, z, note):
    out = {"id": sid, "normal": normal}
    for key, val in (("x_m", x), ("y_m", y), ("z_m", z)):
        out[key] = [r(val[0]), r(val[1])] if isinstance(val, (list, tuple)) else r(val)
    out.update({"finish": SILVER, "tag": "DERIVED", "src": "INPUTS 13.2", "note": note})
    return out


def rear_front_pieces():
    """The v2 faces mount_rear and mount_front cut along y into one piece per body."""
    owners = ["a3_fix_wall_rotor", "a3_fix_floor", "a3_fix_wall_mid", "a3_fix_floor",
              "a3_fix_wall_far"]
    names = ["wall_rotor", "bay_vis", "wall_mid", "bay_swir", "wall_far"]
    what = ["end of the rotor wall", "open end of the visible bay, drawn closed as in v2",
            "end of the middle wall", "open end of the SWIR bay, drawn closed as in v2",
            "end of the far wall"]
    out = {}
    for face, normal, z, first_cut, masks in (
            ("rear", "-z", Z_REAR, Y_CUT_REAR, {1: ["vis_cam_rear"], 3: ["swir_cam_rear"]}),
            ("front", "+z", Z_FRONT, Y_MID[0], {})):
        lines = [Y_PORT, Y_W1, first_cut, Y_MID[1], Y_FAR, Y_STBD]
        for n in range(5):
            note = f"piece of the v2 surface mount_{face} (same plane and outline): {what[n]}"
            if face == "rear" and n in (1, 2):
                note += ("; cut at y -7.0 mm, not at the wall face -8.638 mm, because the v2 "
                         "camera face vis_cam_rear reaches y -7.067 mm (the v2 camera is 1.6 "
                         "mm off the centre of the CAD bay)")
            if face == "front":
                note += "; the lens rear discs stand 1 mm in front of it"
            s = rect(f"a3_{face}_{names[n]}", normal, (X_TOP, X_FLOOR),
                     (lines[n], lines[n + 1]), z, note)
            if n in masks:
                s = {**{k: s[k] for k in ("id", "normal", "x_m", "y_m", "z_m")},
                     "masked_by": masks[n],
                     **{k: s[k] for k in ("finish", "tag", "src", "note")}}
            out.setdefault(owners[n], []).append(s)
    return out


def fixture_nodes(old, bolt_mass_head):
    """The five nodes that replace camera_mount. old: the v2 node; returns a list of nodes."""
    surf = {s["id"]: s for s in old["surfaces"]}
    assert set(surf) == {"mount_floor", "mount_end_stbd", "mount_end_port", "mount_rear",
                         "mount_front", "rotor_face"}, sorted(surf)
    items = {m["what"]: m for m in old["mass"]}
    fixture_kg = items["imaging mounting fixture"]["mass_kg"]
    rotor_item = items["stage rotor, 30 percent of the 0.489 kg stage"]
    lump_kg = items["19 screws of the head"]["mass_kg"]
    pieces = rear_front_pieces()

    flange_mm3 = 3.175 * (44.6 * 45.75 + math.pi * 22.3**2 / 2)
    vol = {
        "a3_fix_floor": 85.55 * 40.0 * 6.0,
        "a3_fix_wall_rotor": 6.35 * 38.6 * 40.0 + flange_mm3,
        "a3_fix_wall_mid": 14.5 * 30.975 * 40.0 - 1.75 * 29.1 * 10.16,
        "a3_fix_wall_far": 10.0 * 30.975 * 40.0 - 1.75 * 29.1 * 10.16,
    }
    total = sum(vol.values())
    what = {
        "a3_fix_floor": "floor plate 85.55 x 40 x 6",
        "a3_fix_wall_rotor": "rotor wall 6.35 x 38.6 x 40 and flange plate 3.175 x 44.6 x 68 "
                             "with a round end",
        "a3_fix_wall_mid": "middle wall 14.5 x 30.975 x 40 less the camera pocket",
        "a3_fix_wall_far": "far wall 10 x 30.975 x 40 less the camera pocket",
    }

    def mass(nid):
        return [{"what": what[nid], "material": "al6061",
                 "mass_kg": r(fixture_kg * vol[nid] / total, 6), "tag": "DERIVED",
                 "src": SRC_FIX + "; INPUTS 13.2",
                 "note": f"share {vol[nid] / 1000:.2f} of {total / 1000:.2f} cm3 (body volumes "
                         "without holes and chamfers) of the CAD mass of the fixture, "
                         f"{fixture_kg} kg in 6061-T6 (the volumes x 2700 kg/m3 give "
                         f"{total * 2.7e-6:.4f} kg)"}]

    def mark(sid, text):
        s = copy.deepcopy(surf[sid])
        s["note"] = (s["note"] + ". " if s.get("note") else "") + "v3 assembly 3: " + text
        return s

    floor_mass = mass("a3_fix_floor")
    floor_mass.append({
        "what": "remaining small hardware of the head", "material": "fasteners",
        "mass_kg": r(lump_kg - bolt_mass_head, 6), "tag": "ASSUMED",
        "note": f"v2 lumped {lump_kg} kg for the 19 screws of the head on camera_mount; the 21 "
                f"screws of the joints of this assembly are now nodes ({bolt_mass_head:.5f} "
                "kg; the CAD assembly draws 19 of them) and are taken out; the rest "
                "(connectors, harness clips) stays here"})
    common = {"group": "imaging"}
    return [
        {"id": "a3_fix_floor", "label": "Camera fixture, floor plate (seat of the visible "
         "camera)", **common, "view_xy": [6, 3], "at_m": [0.049575, -0.001313, 0.075262],
         "mass": floor_mass,
         "surfaces": [mark("mount_floor", "outer face of the floor plate, on node a3_fix_floor")]
         + pieces["a3_fix_floor"]},
        {"id": "a3_fix_wall_rotor", "label": "Camera fixture, rotor wall and flange plate "
         "(rotor end)", **common, "view_xy": [4, 3], "at_m": [0.027275, -0.042501, 0.075262],
         "mass": mass("a3_fix_wall_rotor"),
         "surfaces": [mark("mount_end_port", "outer face of the rotor wall; the 3.175 mm "
                           "flange plate that lies on it and its round tab (to z 112) are not "
                           "drawn")] + pieces["a3_fix_wall_rotor"]},
        {"id": "a3_fix_wall_mid", "label": "Camera fixture, middle wall (seat of the SWIR "
         "camera, end fitting)", **common, "view_xy": [6, 2],
         "at_m": [0.031088, -0.001388, 0.075262], "mass": mass("a3_fix_wall_mid"),
         "surfaces": pieces["a3_fix_wall_mid"]},
        {"id": "a3_fix_wall_far", "label": "Camera fixture, far wall (end fitting)", **common,
         "view_xy": [8, 3], "at_m": [0.031088, 0.036462, 0.075262],
         "mass": mass("a3_fix_wall_far"),
         "surfaces": [mark("mount_end_stbd", "outer face of the far wall (with the ends of the "
                           "floor plate and of the end fitting, as drawn in v2)")]
         + pieces["a3_fix_wall_far"]},
        {"id": "a3_rotor", "label": "Rotation stage rotor (Xeryon XRT-U-60)", **common,
         "view_xy": [3, 3], "at_m": [0.030275, -0.049763, 0.095262],
         "mass": [dict(rotor_item, note="as v2 (ASSUMED share of the stage; the stator is node "
                       "motor_stator). The rotor of the stage STEP (flange 65 x 5, hub and "
                       "hollow shaft 32.3 / 25.4 x 27) has 25.2 cm3: 0.20 kg if solid "
                       "stainless. Not changed here, because the stator share belongs to "
                       "another assembly (owner question)")],
         "surfaces": [mark("rotor_face", "on node a3_rotor; the flange plate of the fixture "
                           "covers its middle and is not drawn")]},
    ]


def strap_block_node():
    stem, flange = 14.0 * 25.0 * 15.875, 42.0 * 32.0 * 5.0
    return {
        "id": "a3_strap_block", "label": "Camera strap, copper end block on the backstop",
        "group": "structure", "view_xy": [9, 5], "at_m": [-0.076875, -0.00855, 0.0575],
        "mass": [{"what": "end block: stem 14 x 25 x 15.875 in the slot, flange 42 x 32 x 5",
                  "material": "copper", "mass_kg": r((stem + flange) * 8.96e-6, 4),
                  "tag": "ASSUMED",
                  "note": f"{(stem + flange) / 1000:.2f} cm3 x 8960 kg/m3; design of v3 "
                          "assembly 3 (see joint a3_strap_bstop). The 0.145 kg item 'strap "
                          "copper and the backstop end fitting' of zone bstop_y2z1 (assembly 1, "
                          "not edited here) is cut to the ropes alone (27 ropes x 125 mm x "
                          "about 2.4 mm2 of copper: 0.07 kg) by the integrator's fix "
                          "fix_strap_mass in design/v3_drafts/integration/build_v3.py, so in "
                          "the v3 chain this block is counted once (on the assembly-1 graph "
                          "alone the item is not cut)"}],
        "surfaces": [],
    }


AT_M = {
    "vis_lens_front": [0.032075, -0.021567, 0.175362],
    "vis_lens_barrel": [0.032075, -0.021567, 0.135812],
    "swir_lens": [0.032175, 0.018633, 0.120862],
    "vis_camera": [0.032075, -0.021567, 0.075262],
    "swir_camera": [0.032175, 0.018633, 0.075262],
    "end_fitting": [0.012388, 0.001862, 0.075262],
}

COND_NOTES = {
    "vis_front_barrel": "v3 assembly 3: kept as v2. The lens STEP is an outer envelope without "
                        "the glass and its seats, so the CAD does not resolve this link",
    "vis_cmount": "v3 assembly 3: kept at the v2 value (INPUTS 8A.3: 0.03 / 0.15 / 0.5 W/K). "
                  "A hand-tightened 1-32 UN thread, not a bolted joint: no screw node. From the "
                  "CAD: lens thread 2.8 mm long (3.5 turns, loaded flanks about 137 mm2 at the "
                  "24.9 mm pitch diameter), seat a rim 0.3 mm wide at radius 13.2 to 13.5 mm on "
                  "the camera's lens mount (25 mm2). 0.15 W/K is h = 930 W/m2/K on these 162 "
                  "mm2; h 500 to 2000 gives 0.08 to 0.32 W/K. The seating torque of the lens is "
                  "not known, so the value stays ASSUMED",
    "swir_cmount": "v3 assembly 3: kept at the v2 value (INPUTS 8A.3: 0.03 / 0.15 / 0.5 W/K). "
                   "A hand-tightened 1-32 UN thread into the nose of the camera's C-mount "
                   "adapter plate, which is part of node swir_camera. From the CAD: lens thread "
                   "2.9 mm long (3.65 turns, loaded flanks about 142 mm2), seat a ring radius "
                   "13.4 to 14.3 mm on the nose (81 mm2). 0.15 W/K is h = 670 W/m2/K on these "
                   "223 mm2; h 500 to 2000 gives 0.11 to 0.45 W/K. The seating torque is not "
                   "known, so the value stays ASSUMED. From the adapter the path to the fixture "
                   "is joint a3_swir_cam, to the end fitting the pad epoxy_swir",
    "epoxy_vis": "v3 assembly 3: kept as v2 (the pad parts are SolidWorks files, not read). The "
                 "fixture CAD supports the 1.9 mm: the camera (29 mm) on the floor leaves 1.975 "
                 "mm under the end fitting, so a 0.25 mm bond line does not fit this fixture",
    "epoxy_swir": "v3 assembly 3: kept as v2 (the pad parts are SolidWorks files, not read). "
                  "The fixture CAD does not support the 1.9 mm: the core (25.25 mm, centred on "
                  "the 28.6 mm adapter plate) leaves 3.8 mm under the end fitting, the adapter "
                  "plate 2.1 mm. k 1.5 W/m/K over 3.8 mm would give 0.20 W/K (owner question)",
    "motor_path": "v3 assembly 3: end a moved from camera_mount to the rotor node a3_rotor; "
                  "value as v2 (the bearing of the stage is not in its STEP)",
}


def node_mass_kg(node, materials) -> float:
    total = 0.0
    for item in node.get("mass", []):
        if "mass_kg" in item:
            total += item["mass_kg"]
        else:
            a, b, c = item["size_m"]
            total += a * b * c * materials[item["material"]]["rho_kg_per_m3"]
    return total


def graph_mass_kg(graph) -> float:
    total = sum(node_mass_kg(n, graph["materials"]) for n in graph["nodes"])
    for joint in graph.get("joints", []):
        total += graph["fasteners"][joint["fastener"]]["mass_kg"] * len(joint["bolts"])
    return total


# ---------------------------------------------------------------------------------- apply
def apply(graph: dict, camera_face: str = "anodized") -> dict:
    """The graph with the imaging head of v3 assembly 3 (see the module notes).

    Inputs: graph (dict): the assembly-1 graph as read from JSON, with or without the
        transforms of other assemblies; camera_face (str): finish of the cameras' own mating
        faces, a key of CAMERA_FACES. "anodized" is the nominal graph; "bare" and "painted"
        are bracket cases for sensitivity runs and are never written by main().
        Outputs: dict: a deep copy with this assembly's nodes, conductors, joints, fasteners
        and materials replaced or added.
    """
    graph = copy.deepcopy(graph)
    ids = [n["id"] for n in graph["nodes"]]
    for need in ("camera_mount", "end_fitting", "vis_camera", "swir_camera", "vis_lens_barrel",
                 "vis_lens_front", "swir_lens", "motor_stator", "bstop_y2z1"):
        assert need in ids, f"node {need} is not in the graph"
    mass_before = graph_mass_kg(graph)

    joints = build_joints(camera_face)
    head_bolts = sum(FASTENERS[j["fastener"]]["mass_kg"] * len(j["bolts"])
                     for j in joints if j["id"] != "a3_strap_bstop")
    assert sum(len(j["bolts"]) for j in joints if j["id"] != "a3_strap_bstop") == 21

    nodes = []
    for node in graph["nodes"]:
        if node["id"] == "camera_mount":
            nodes += fixture_nodes(node, head_bolts)
            continue
        if node["id"] in AT_M:
            node = {k: v for k, v in node.items() if k != "at_m"}
            keys = list(node)
            at = keys.index("view_xy") + 1 if "view_xy" in keys else len(keys)
            node = {**{k: node[k] for k in keys[:at]}, "at_m": AT_M[node["id"]],
                    **{k: node[k] for k in keys[at:]}}
        nodes.append(node)
        if node["id"] == "end_fitting":
            nodes.append(strap_block_node())
    graph["nodes"] = nodes

    dropped = {"vis_camera_mount", "swir_camera_mount", "mount_end_fitting"}
    conductors = []
    for cond in graph["conductors"]:
        cid = cond["id"]
        if cid in dropped:
            continue
        if cid == "motor_path":
            assert cond["a"] == "camera_mount" and cond["b"] == "motor_stator"
            cond = dict(cond, a="a3_rotor")
        elif cid == "strap_camera":
            assert cond["a"] == "end_fitting" and cond["b"] == "bstop_y2z1"
            cond = dict(cond, b="a3_strap_block")
            cond["note"] = (
                "v3 assembly 3: the strap, from the camera end fitting to its copper end block "
                "on the backstop (node a3_strap_block, joint a3_strap_bstop; assembly 1 had "
                "this end on zone bstop_y2z1). Value GIVEN, end to end with indium at the "
                "ends. Camera end, from the CAD: the end fitting is the strap's own terminal: "
                "27 sockets of 2.5 mm, 10 mm deep, at a pitch of 2.75 mm in its lens-side edge "
                "(z 95.262), so the ropes leave toward the lenses and turn back to the "
                "backstop (straight distance to the block 94 mm operating, 118 mm stowed; rope "
                "length 125 mm GIVEN). 27 ropes in one row is close to the catalogue strap of "
                "26 ropes, 0.25 W/K at 125 mm (INPUTS 4, DERIVED); the GIVEN 0.2 W/K is kept "
                "(owner question). The ropes are not drawn and have no node")
        if cid in COND_NOTES:
            cond = dict(cond)
            cond["note"] = COND_NOTES[cid]
        assert "camera_mount" not in (cond["a"], cond["b"]), f"{cid} still ends on camera_mount"
        conductors.append(cond)
    graph["conductors"] = conductors

    for table, new in (("fasteners", FASTENERS), ("materials", MATERIALS)):
        have = graph.setdefault(table, {})
        for key, record in new.items():
            assert key not in have, f"{table}.{key} exists already"
            have[key] = copy.deepcopy(record)
    have = {j["id"] for j in graph.setdefault("joints", [])}
    assert not have & {j["id"] for j in joints}
    graph["joints"] += joints

    for rule_owner in graph.get("controls", {}).values():
        for rule in rule_owner.get("rules", []):
            assert "camera_mount" not in rule["sense"]
    assert all(row["node"] != "camera_mount" for row in graph["power"])

    mass_after = graph_mass_kg(graph)
    graph["totals"]["mass_kg"] = round(mass_after, 3)
    graph["totals"]["note"] += (
        f". v3 assembly 3: +{mass_after - mass_before:.3f} kg for the copper end block of the "
        "strap on the backstop and its two M4 screws (in the v3 chain the 0.145 kg strap item "
        "on zone bstop_y2z1 is cut to the ropes by the integrator's fix fix_strap_mass of "
        "design/v3_drafts/integration/build_v3.py; on the assembly-1 graph alone it is not); "
        "fixture, rotor and the "
        "0.010 kg of head screws are the v2 masses, redistributed")
    return graph


DESCRIPTION = (
    "DRAFT, v3 assembly 3 of 5 (imaging head: camera fixture, cameras, lenses, copper end "
    "fitting, stage rotor, strap to the backstop), built on the assembly-1 graph by "
    "design/v3_drafts/a3_imaging/build_a3.py. The v2 node camera_mount is replaced by the four "
    "bolted bodies of the fixture as the CAD has them (a3_fix_floor, a3_fix_wall_rotor with "
    "the flange plate, a3_fix_wall_mid, a3_fix_wall_far) and the rotor (a3_rotor). Every screw "
    "of the head is a node, on the hole patterns of the CAD: a3_vis_cam (4 x M2 into the "
    "visible camera), a3_swir_cam (2 x #2-56 into the C-mount adapter of the SWIR camera), "
    "a3_endfit (4 x M2.5, copper end fitting on two walls), a3_floor_walls (6 x M1.6, floor to "
    "walls), a3_rotor_wall, a3_rotor_tab and a3_rotor_m2p5 (4 x M1.6 and 1 x M2.5 into the "
    "rotor). The strap ends on a "
    "copper block with indium on the backstop (a3_strap_block, a3_strap_bstop, 2 x M4). "
    "Lenses, cameras and end fitting keep the v2 ids, limits, power and surfaces; the head "
    "keeps the v2 box outline. Parent description: ")


def main() -> None:
    src = ROOT / "design" / "v3_drafts" / "a1_plates" / "v3_a1.json"
    graph = apply(json.loads(src.read_text(encoding="utf-8")))
    graph["name"] = "v3_a3"
    graph["description"] = DESCRIPTION + graph["description"]
    out = HERE / "v3_a3.json"
    out.write_text(json.dumps(graph, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    print(f"mass {graph_mass_kg(graph):.4f} kg; nodes {len(graph['nodes'])}; surfaces "
          f"{sum(len(n.get('surfaces', [])) for n in graph['nodes'])}; bolts "
          f"{sum(len(j['bolts']) for j in graph['joints'])}")
    report([j for j in graph["joints"] if j["id"].startswith("a3_")])
    print("\nbracket on the finish of the cameras' own mating faces (fixture side bare):")
    for face in CAMERA_FACES:
        report([j for j in build_joints(face) if j["id"] in ("a3_vis_cam", "a3_swir_cam")],
               head=f"camera face {face}")


def report(joints, head: str = "") -> None:
    """Per-joint table: one bolt's branches and the joint total."""
    print(f"\n{head or 'joint'}, bolts, head, thread, bolt path, contact per bolt, per bolt, "
          "total (W/K)")
    for j in joints:
        n = len(j["bolts"])
        head_g, thread, contact = series(j["head"]), series(j["thread"]), series(j["contact"])
        path = 1.0 / (1.0 / head_g + 1.0 / thread)
        film = [p for p in j["contact"] if p["what"].startswith("anodize film")]
        share = (f"   film {1 / film[0]['g_w_per_k'] * contact * 100:.0f} % of the contact "
                 "resistance" if film else "")
        print(f"{j['id']:16s} {n:2d}  {head_g:.5f}  {thread:.5f}  {path:.5f}  {contact:.5f}  "
              f"{path + contact:.5f}  {n * (path + contact):.4f}   bolt share "
              f"{path / (path + contact) * 100:.1f} %{share}")


if __name__ == "__main__":
    main()

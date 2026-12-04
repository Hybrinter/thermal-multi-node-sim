"""Builds design/v3_drafts/a2_motor/v3_a2.json from the assembly-1 graph (assembly 2 of v3).

Assembly 2: the motor housing and its lid, the stator of the Xeryon XRT-U-60 rotation stage
and the Xeryon XD-C controller board. ``apply(graph)`` takes the assembly-1 graph as a dict
and returns a copy in which only the records of this assembly are replaced or added:

    nodes       motor_housing (body without the lid), mh_lid (new), motor_stator,
                motor_controller (the controller, one node with the 5 W and the v2 limits)
    conductors  stator_housing, controller_housing, housing_plate_aft, housing_plate_fwd
                are removed (the joints replace them); mc_face (the face of the board on the
                lid, outside the clamped zones) is added
    joints      mhp_base, mh_stage, mh_lid_foot, mh_lid_top, mc_clamp (added)
    fasteners   m5x16_fh_a2, m3x35_shcs_a2, m3x10_shcs_a2, m3x8_shcs_a2, m2x8_shcs_a2 (added)
    totals      mass_kg recomputed from the graph, one sentence added to the note

Owner's answers of 2026-12-03 that are built in: the controller board is in contact with the
lid ("assume the PCB contacts the lid for now"), and the lengthening of the lid by 10 mm with
its four M3 screws is approved. H_REST is the one number that carries the uncertainty of the
board contact: 100 W/m2/K is the nominal, 0 (only the two clamped zones bear) the low end and
1000 (the whole face bears like a clamped joint) the high end.

The controller model is the argument `controller` of apply():
    "one"  (default, the owner's instruction as written): motor_controller is ONE node, the
           5 W and the limits as v2, in area contact with the lid through joint mc_clamp
           (the maker's two M3) and conductor mc_face. This gives the 5 W the whole benefit
           of the contact of the board with the lid: the favourable end.
    "two"  (sensitivity only): the stack as two boards, motor_controller (upper board with
           the heat sinks and the 5 W) and mc_lower (lower board, on the lid), joined by
           conductor mc_stack. All 5 W behind the stack: the unfavourable end.
Where on the two boards the 5 W is dissipated is not known (not published by the maker).
(Integration, v3 chain: the default was "two" in the draft of this assembly; it was made
"one" by the integrator because the owner's instruction is that the PCB contacts the lid.)

It does not depend on the order of the other assemblies' transforms: it reads nothing but its
own records, the plate zone ids (frozen) and the surface id rotor_face (assembly 3), and it
ends by checking that every record it does not own is unchanged.

Usage (from the repository root):
    python design/v3_drafts/a2_motor/build_a2.py
    python thermal.py fmt design/v3_drafts/a2_motor/v3_a2.json
The script prints the per-joint table that the hand-over quotes.

All numbers that are not v2 values are computed here, so the arithmetic in the notes of the
graph file is the arithmetic that ran. Lengths in metres unless a name ends in _mm. The
dimensions marked CAD are read from the owner's STEP files (motor housing.STEP, XRT-U-60.step,
PCB_assy_XDC (1).stp); the files are not in the repository.
"""

import copy
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# ----------------------------------------------------------------------------- constants
K_AL = 167.0  # W/m/K, 6061 (INPUTS 8.4)
K_A2 = 14.4  # W/m/K, 18-8 (304) stainless (INPUTS 8.4)
RHO_AL = 2700.0
T_PLATE = 0.004762
Z_TOP = 0.004762  # top face of the mounting plate = base of the motor housing

# contact conductances per unit area, W/m^2/K (ASSUMED; the values of assembly 1,
# research/pc_mount_and_deck.md 3, 4)
H_AL_AL = 7000.0  # bare Al on Al inside the clamped zone, about 40 MPa (range 3000 to 20000)
H_STEEL = 5000.0  # steel on Al or steel on steel under a head or washer (range 3000 to 10000)
H_THREAD = 5000.0  # loaded thread flanks, screw to insert and insert to parent
H_POLY = 1000.0  # glass-epoxy laminate on metal (range 300 to 3000)
# The face of the controller board OUTSIDE its two clamped zones, resting dry on the pad of
# the lid in vacuum (ASSUMED, no source: see the note of conductor mc_face). 0 removes the
# conductor (low end: only the clamped zones bear); 1000 is the high end (the whole face
# bears like a clamped laminate joint).
H_REST = 100.0
K_Z_BOARD = 0.3  # W/m/K, glass-epoxy laminate through its thickness, vias not counted

SILVER = "silver_teflon_10mil"
SRC_OWNER = "owner 2026-12-03"
SRC_CAD = "INPUTS 13.2"
SRC_BOLT = "research/pc_mount_and_deck.md 3"
SRC_HOUSING = "CAD motor housing.STEP; INPUTS 13.2"
SRC_STAGE = "CAD XRT-U-60.step; INPUTS 13.4"
SRC_BOARD = "CAD PCB_assy_XDC (1).stp; INPUTS 13.4"

# ---------------------------------------------------------------- screws (ISO, A2-70)
# per size: nominal d, stress area, clearance hole, pitch diameter of the screw thread,
# major diameter of the helical-insert thread (d + 1.299 P), insert length 1.5 d,
# head (bearing) diameter, washer outer / inner / thickness (ISO 7092)
SCREW = {
    "m5": dict(d=0.005, a_s=14.2e-6, hole=0.0055, pitch_d=0.00448, insert_d=0.00604,
               engage=0.0075),
    "m3": dict(d=0.003, a_s=5.03e-6, hole=0.0034, pitch_d=0.002675, insert_d=0.00365,
               engage=0.0045, head_d=0.0055, w_od=0.006, w_id=0.0032, w_t=0.0005),
    "m2": dict(d=0.002, a_s=2.07e-6, hole=0.0024, pitch_d=0.00174, insert_d=0.00252,
               engage=0.003, head_d=0.0038, w_od=0.0045, w_id=0.0022, w_t=0.0003),
}


def zone_area(size: str) -> float:
    """Annulus of the clamped contact zone: 2.5 d outside, the clearance hole inside."""
    s = SCREW[size]
    return math.pi / 4 * ((2.5 * s["d"]) ** 2 - s["hole"] ** 2)


# ------------------------------------------------------------------- geometry (body frame)
# motor housing, CAD: block 95 x 42 x 135. Body from the part frame of the STEP file, in mm:
# x = x_cad + 30.275, y = y_cad - 89.263, z = z_cad + 72.262 (the 71 mm bore of the rotor at
# z_cad 23.0 lands on the gimbal axis z 95.262)
HX = (-0.017225, 0.077775)
HY = (-0.089263, -0.047263)
HZ = (0.004762, 0.139762)
X_AXIS, Z_AXIS = 0.030275, 0.095262  # gimbal (stage) axis, parallel to y
Y_PORT_OUT, Y_PORT_IN = -0.0762, -0.06985  # faces of the port kickplate
Y_LID_SEAT = HY[0] + 0.0035  # floor of the lid groove = base plane of the stage
Z_POCKET_FLOOR = 0.072262 - 0.01475  # top of the solid lower block, 57.512
T_LID = 0.0035
LID_W = 0.0871  # width of the lid at its seat (CAD groove)
LID_W_OPEN = 0.0821  # width between the lips of the groove (CAD), the visible face
LID_FOOT = 0.010  # approved design change: the lid and its groove run 10 mm further down
LID_Z = (Z_POCKET_FLOOR - LID_FOOT, HZ[1])  # 47.512 to 139.762
LID_X = (X_AXIS - LID_W_OPEN / 2, X_AXIS + LID_W_OPEN / 2)
Z_LID_C = (LID_Z[0] + LID_Z[1]) / 2
T_WALL = 0.00675  # side walls and top wall of the pocket (CAD)
D_WALL = 0.0385  # depth of a wall behind the lid seat, y_cad 3.5 to 42

# bolt positions
BASE_Y = HY[0] + 0.021  # CAD bores at y_cad 21.0
BASE_X = [X_AXIS - 0.0254, X_AXIS + 0.0254]  # CAD bores at x_cad +/-25.4
STAGE_XZ = [(X_AXIS + dx, Z_AXIS + dz) for dz in (-0.030, 0.030) for dx in (-0.022, 0.022)]
Z_FOOT_ROW = Z_POCKET_FLOOR - LID_FOOT / 2  # 52.512
FOOT_X = [X_AXIS + dx for dx in (-0.036, -0.012, 0.012, 0.036)]
Z_TOP_ROW = HZ[1] - T_WALL / 2  # middle of the 6.75 mm top wall, 136.387
TOP_X = [X_AXIS + dx for dx in (-0.028, 0.0, 0.028)]
# controller: 50 x 50 x 27.5 stack of two boards, centred on the stage axis (ASSUMED). The
# drawn box is the v2 box, 1 mm off the lid face (INPUTS 13.5); it is cut in two at the
# bottom face of the upper board.
MC_X = (0.0053, 0.0553)  # as v2
MC_Y = (-0.117763, -0.090263)  # as v2
MC_Z = (Z_AXIS - 0.025, Z_AXIS + 0.025)
T_BOARD = 0.0016
PAD_H = 0.003  # pad of the lid under the lower board
Y_BOARD = HY[0] - PAD_H  # solder side of the lower board = top of the pad
Y_UPPER = Y_BOARD - 0.014  # bottom face of the upper board (CAD: 12.4 mm between the boards)
MC_HOLE = [(X_AXIS - 0.021, Z_AXIS + 0.021), (X_AXIS + 0.021, Z_AXIS - 0.021)]
KT_BOARD = 385.0 * 91e-6 + 0.3 * 0.0015  # W/K, in-plane sheet conductance of the board
ZONE_D = 0.0075  # clamped zone of an M3, 2.5 d
BOARD_FACE = 0.049 * 0.050  # lower board (CAD)
RELIEF = 110e-6  # relief slots of the pad under the four groups of lead ends
OPEN_HOLES = 18e-6  # two 3.05 mm and two 1.5 mm holes of the board that hold nothing
A_NET = BOARD_FACE - RELIEF - OPEN_HOLES  # face of the board that has pad under it
A_REST = A_NET - 2 * math.pi / 4 * ZONE_D**2  # the same without the two clamped zones


def r(v: float, n: int = 9) -> float:
    """Round and drop a negative zero."""
    return round(v, n) + 0.0


def g6(v: float) -> float:
    """A conductance to 4 significant digits."""
    return float(f"{v:.4g}")


def mm(v: float) -> str:
    """Metres as a millimetre text."""
    return f"{v * 1000:.6g}"


def mm2(v: float) -> str:
    """Square metres as a square-millimetre text."""
    return f"{v * 1e6:.1f}"


def rect(sid, normal, x, y, z, finish, tag, src=None, note=None, masked_by=None):
    out = {"id": sid, "normal": normal}
    for key, val in (("x_m", x), ("y_m", y), ("z_m", z)):
        out[key] = [r(val[0]), r(val[1])] if isinstance(val, (list, tuple)) else r(val)
    if masked_by:
        out["masked_by"] = list(masked_by)
    out["finish"] = finish
    out["tag"] = tag
    if src:
        out["src"] = src
    if note:
        out["note"] = note
    return out


def bar(what, w, t, length, note=None):
    part = {"what": what, "material": "al6061", "section_m": [r(w), r(t)], "length_m": r(length),
            "tag": "DERIVED"}
    if note:
        part["note"] = note
    return part


def gpart(what, g, tag, note, src=None):
    part = {"what": what, "g_w_per_k": g6(g), "tag": tag}
    if src:
        part["src"] = src
    part["note"] = note
    return part


def series(parts) -> float:
    """Conductance of parts in series (bars computed with k of 6061)."""
    total = 0.0
    for p in parts:
        if "g_w_per_k" in p:
            g = p["g_w_per_k"]
        else:
            g = K_AL * p["section_m"][0] * p["section_m"][1] / p["length_m"]
        total += 1.0 / (g * p.get("count", 1))
    return 1.0 / total


# ------------------------------------------------------------------------ joint parts
def zone_part(size, what, torque, extra=""):
    s = SCREW[size]
    area = zone_area(size)
    force = torque / (0.2 * s["d"])
    return gpart(what, H_AL_AL * area, "ASSUMED",
                 f"h {H_AL_AL:g} W/m2/K (ASSUMED; 3000 / 7000 / 20000 in the research note) x "
                 f"{mm2(area)} mm2 (annulus {mm(2.5 * s['d'])} mm = 2.5 d outside, "
                 f"{mm(s['hole'])} mm clearance hole inside); {torque:g} N m and nut factor 0.2 "
                 f"give {force / 1000:.2f} kN and {force / area / 1e6:.0f} MPa in the zone "
                 "(ASSUMED). Faying faces bare or conversion coated, no tape, no anodize. The "
                 "face outside the zone is taken as not in contact" + extra, SRC_BOLT)


def half_space(what, radius, tag="DERIVED", extra=""):
    return gpart(what, 4 * K_AL * radius, tag,
                 f"4 k a = 4 x 167 W/m/K x {mm(radius)} mm: constriction from the "
                 f"{mm(2 * radius)} mm contact zone into a thick part (disc on a half space)"
                 + extra)


def sheet_constr(what, thick, pitch, sides, radius):
    """2-D constriction in a sheet from a contact zone into a strip one pitch wide."""
    g = sides * math.pi * K_AL * thick / math.log(1.0 / math.sin(math.pi * radius / pitch))
    side = ("both sides of the bolt line" if sides == 2
            else "one side (the bolt line is at the edge)")
    return gpart(what, g, "DERIVED",
                 f"in-plane constriction in the {mm(thick)} mm sheet from the "
                 f"{mm(2 * radius)} mm zone into a strip one bolt share wide: G = {sides} pi k t "
                 f"/ ln(1 / sin(pi a / p)), a {mm(radius)} mm, p {mm(pitch)} mm, {side}")


def shank(size, what, half, why):
    s = SCREW[size]
    return gpart(what, K_A2 * s["a_s"] / half, "DERIVED",
                 f"k A / L: 14.4 W/m/K x {s['a_s'] * 1e6:.3g} mm2 ({size.upper()} stress area) / "
                 f"{mm(half)} mm ({why})")


def thread_leg(size, half, why, parent):
    s = SCREW[size]
    a_thread = math.pi * s["pitch_d"] * s["engage"]
    a_insert = math.pi * s["insert_d"] * s["engage"]
    return [
        shank(size, f"{size.upper()} shank, bolt node to the middle of the thread engagement",
              half, why),
        gpart("thread contact, screw to helical insert", H_THREAD * a_thread, "ASSUMED",
              f"h {H_THREAD:g} W/m2/K (ASSUMED, loaded flanks) x {mm2(a_thread)} mm2 (cylinder "
              f"at the {mm(s['pitch_d'])} mm pitch diameter over the {mm(s['engage'])} mm = "
              "1.5 d engagement)"),
        gpart(f"thread contact, helical insert (18-8, locking) to {parent}",
              H_THREAD * a_insert, "ASSUMED",
              f"h {H_THREAD:g} W/m2/K (ASSUMED) x {mm2(a_insert)} mm2 (cylinder at the "
              f"{mm(s['insert_d'])} mm major diameter of the insert thread over "
              f"{mm(s['engage'])} mm); the wire of the insert itself is neglected"),
    ]


def washer_head(size, seat, h_seat, half, why, seat_note=""):
    """Socket head on an 18-8 flat washer on a seat, then the shank to the bolt node."""
    s = SCREW[size]
    a_w = math.pi / 4 * (s["w_od"] ** 2 - s["w_id"] ** 2)
    a_h = math.pi / 4 * (s["head_d"] ** 2 - s["hole"] ** 2)
    return [
        gpart(f"contact, washer on {seat}", h_seat * a_w, "ASSUMED",
              f"h {h_seat:g} W/m2/K (ASSUMED{seat_note}) x {mm2(a_w)} mm2 (washer "
              f"{mm(s['w_od'])} / {mm(s['w_id'])})", SRC_BOLT),
        gpart(f"18-8 flat washer {mm(s['w_od'])} / {mm(s['w_id'])} x {mm(s['w_t'])}, through "
              "the thickness", K_A2 * a_w / s["w_t"], "DERIVED",
              f"k A / t: 14.4 W/m/K x {mm2(a_w)} mm2 / {mm(s['w_t'])} mm"),
        gpart("contact, socket head on the washer", H_STEEL * a_h, "ASSUMED",
              f"h {H_STEEL:g} W/m2/K (ASSUMED) x {mm2(a_h)} mm2 (annulus {mm(s['head_d'])} / "
              f"{mm(s['hole'])})", SRC_BOLT),
        shank(size, f"{size.upper()} shank, head to bolt node", half, why),
    ]


# ------------------------------------------------------------------------------ joints
def joint_base():
    """Motor housing to mounting plate: 2 x M5 at the two CAD bores."""
    s = SCREW["m5"]
    r_head, r_hole = 0.0056, s["hole"] / 2
    a_cone = math.pi * (r_head**2 - r_hole**2) / math.sin(math.radians(45))
    cone_mid = (r_head - r_hole) / 2  # middle of the 90 deg seat above the plate bottom
    half = ((T_PLATE - cone_mid) + s["engage"] / 2) / 2
    why = (f"half of the conduction length {mm(2 * half)} mm from the middle of the head seat "
           f"to the middle of the {mm(s['engage'])} mm engagement")
    block_len = Z_FOOT_ROW - Z_TOP
    return {
        "id": "mhp_base", "fastener": "m5x16_fh_a2", "tag": "ASSUMED",
        "src": SRC_HOUSING,
        "note": "Motor housing on the mounting plate; replaces the conductors housing_plate_aft "
                "and housing_plate_fwd. Bolt pattern from the CAD: two bores of 5.41 mm in the "
                "base of the housing, 50.8 mm apart on the centre line of the 42 mm foot "
                f"(x {mm(BASE_X[0])} and {mm(BASE_X[1])}, y {mm(BASE_Y)}), blind from the base, "
                "51.5 mm deep; the CAD plate has no holes for them. Because the bores are blind "
                "from below, the screw comes from under the plate: M5 x 16 flat head (ISO 10642, "
                "A2-70) through a countersunk 5.5 mm hole of the 4.762 mm plate (head 2.85 mm "
                "deep, flush: 1.6 mm separates the plate from the deck) into a locking helical "
                "insert (7.5 mm = 1.5 d) in the housing block. ASSUMED: the thread (5.41 mm is "
                "the tap drill of 1/4-28 UNF and close to the 5.2 mm drill of an M5 insert; v2 "
                "called the bolts M5; the owner asks for metric), and that there are only these "
                "two bolts. No isolator (decision of this assembly): the stage and its controller "
                "put up to 10 W into the housing, whose own taped area is small (0.03 m2), and "
                "the plate is the path to the radiating structure and the deck; an isolated "
                "joint (about 0.03 W/K per bolt) would hold the housing tens of kelvin above the "
                "plate. Faying faces bare or conversion coated, 95 x 42 mm, of which only the "
                "two clamped zones are counted. Kick loads and the stiffness of a 135 mm tall "
                "housing on two bolts are not analysed (question for the owner)",
        "head": [
            gpart("contact, 90 deg countersunk head on its seat in the plate", H_STEEL * a_cone,
                  "ASSUMED",
                  f"h {H_STEEL:g} W/m2/K (ASSUMED, steel on aluminium; 3000 to 10000 in the "
                  f"research note) x {mm2(a_cone)} mm2 (cone between 5.5 and 11.2 mm)",
                  SRC_BOLT),
            shank("m5", "M5 shank, head seat to bolt node", half, why),
        ],
        "thread": thread_leg("m5", half, "the other half", "the housing block"),
        "contact": [
            sheet_constr("constriction in the mounting plate", T_PLATE, 0.0508, 2,
                         1.25 * s["d"]),
            zone_part("m5", "bare Al-Al contact in the clamped zone around the bolt", 4.0),
            half_space("constriction into the solid lower block of the housing", 1.25 * s["d"]),
            bar("lower block of the housing, base to the level of the lid foot row, half of "
                "the 95 x 42 mm section per bolt", 0.0475, 0.042, block_len,
                f"k A / L: 47.5 x 42 mm over {mm(block_len)} mm (z {mm(Z_TOP)} to "
                f"{mm(Z_FOOT_ROW)}); the node motor_housing is taken at the level where the "
                "lid foot row enters the block"),
        ],
        "bolts": [{"at_m": [r(x), r(BASE_Y), Z_TOP],
                   "a": "plate_y1x2" if x < 0.0381 else "plate_y1x3", "b": "motor_housing"}
                  for x in BASE_X],
    }


def joint_stage():
    """Stage stator to the lid: 4 x M3 on the maker's 60 x 44 mm pattern."""
    s = SCREW["m3"]
    a_h = math.pi / 4 * (s["head_d"] ** 2 - s["hole"] ** 2)
    grip = 0.0305
    half = (grip + s["engage"] / 2) / 2
    why = (f"half of the conduction length {mm(2 * half)} mm = 30.5 mm of stator under the "
           "head + half of the 4.5 mm engagement")
    return {
        "id": "mh_stage", "fastener": "m3x35_shcs_a2", "tag": "ASSUMED", "src": SRC_STAGE,
        "note": "Stator of the XRT-U-60 on the lid of the motor housing; replaces the conductor "
                "stator_housing. The maker's pattern (CAD of the stage): four 3.4 mm through "
                "holes at (+/-30, +/-22) mm from the axis, each with a 6.5 mm counterbore 3.2 mm "
                "deep on the rotor side, each in a corner foot of the base (9.4 x 16.4 mm, "
                "143 mm2 net); the 0.5 mm cover plate lies between the feet. So the screws go in "
                "from the rotor side, through 30.5 mm of the stator, into whatever the base "
                "stands on. What it stands on is DERIVED: the lid. Evidence: lid seat at y_cad "
                "3.5 + 38.6 mm stage = 42.1 against the 42.0 mm depth of the housing (INPUTS "
                "13.2 has the rotor face flush at y -47.263); the 34 mm stator leaves 1.5 mm to "
                "the 3 mm front wall, so it does not touch it; the 4 mm cable hole of the "
                "housing wall is 3.0 mm above the lid seat at axis height and the cable leaves "
                "the stage 3.4 mm above its base. That match also turns the pattern: 60 mm "
                "along z, 44 mm along x. M3 x 35 socket head (ISO 4762, A2-70), no washer (the "
                "counterbore is the maker's seat), into a locking helical insert (4.5 mm = "
                "1.5 d) of the lid. The 3.5 mm lid is thinner than 1.5 d: four bosses 8 mm in "
                "diameter and 1.5 mm high on its outer face give 5.0 mm (design change of the "
                "lid, ASSUMED). No isolator: the stage dissipates up to 5 W and this is its "
                "only conduction path. Stage housing bare aluminium (maker), lid seat bare. "
                "Access: the heads are at radius 37.2 mm, behind the edge of the 71 mm bore "
                "(35.5 mm), so they cannot be reached with the lid in the housing (question "
                "for the owner). Bolt at_m is on the faying plane (the lid seat)",
        "head": [
            gpart("contact, socket head on the floor of the maker's counterbore",
                  H_STEEL * a_h, "ASSUMED",
                  f"h {H_STEEL:g} W/m2/K (ASSUMED, steel on aluminium) x {mm2(a_h)} mm2 (annulus "
                  "5.5 / 3.4)", SRC_BOLT),
            shank("m3", "M3 shank, head to bolt node", half, why),
        ],
        "thread": thread_leg("m3", half, "the other half", "the lid"),
        "contact": [
            half_space("constriction in the stator body above the foot", 1.25 * s["d"],
                       "ASSUMED",
                       "; the alloy of the stage housing is not published, k of 6061 ASSUMED"),
            zone_part("m3", "bare Al-Al contact, corner foot of the stage on the lid seat", 0.85,
                      ". The whole foot (143 mm2) may bear, at 10 MPa: with h in proportion to "
                      "the pressure that gives 0.25 W/K as well, so the zone value is kept"),
            sheet_constr("constriction in the lid", T_LID, 0.044, 2, 1.25 * s["d"]),
        ],
        "bolts": [{"at_m": [r(x), r(Y_LID_SEAT), r(z)], "a": "motor_stator", "b": "mh_lid"}
                  for x, z in STAGE_XZ],
    }


LID_COMMON = (
    "The lid in the CAD is a slide-in plate: the housing has a groove 3.5 mm deep, 82.1 mm "
    "wide between its lips and 87.1 mm at the seat (quarter-round r 2.5), open at the top "
    "face, and no screw holes. The seats on offer are two side ledges 2.8 mm wide (too "
    "narrow for a screw), the edge of the 6.75 mm top wall, and nothing at the bottom: the "
    "groove ends at the pocket floor. The stage stands on the lid and the controller board is "
    "on it, so up to 10 W enters the lid and the lid joint is the main heat path of the "
    "assembly. Contact along the lips and the side ledges (sliding fit, no clamp load) is not "
    "counted. ")


def joint_lid_foot():
    """Lid to the solid lower block: 4 x M3 through the lengthened foot of the lid."""
    s = SCREW["m3"]
    grip = s["w_t"] + T_LID
    half = (grip + s["engage"] / 2) / 2
    why = (f"half of the conduction length {mm(2 * half)} mm = 0.5 washer + 3.5 lid + half of "
           "the 4.5 mm engagement")
    share = LID_W / len(FOOT_X)
    length = Z_LID_C - Z_FOOT_ROW
    return {
        "id": "mh_lid_foot", "fastener": "m3x10_shcs_a2", "tag": "ASSUMED",
        "src": f"{SRC_HOUSING}; {SRC_OWNER}",
        "note": LID_COMMON + "Design change approved by the owner 2026-12-03 (\"Motor housing "
                "lid adjustment is good with me\"): the lengthening of the lid and a row of "
                "four M3 screws through its foot. The tag stays ASSUMED because the positions "
                "in the row, the screw length, the washers, the inserts and every contact "
                "conductance below are still the choice of this assembly, not the owner's. "
                "The lid and its groove run 10 mm further down, over the face of the solid "
                f"lower block (lid z {mm(LID_Z[0])} to {mm(LID_Z[1])} instead of "
                f"{mm(Z_POCKET_FLOOR)} to {mm(LID_Z[1])}), and four M3 x 10 socket heads (ISO "
                "4762, A2-70) with flat washers go through the lid foot into locking helical "
                f"inserts (4.5 mm = 1.5 d) in the block: row at z {mm(Z_FOOT_ROW)}, x "
                + ", ".join(mm(x) for x in FOOT_X) + " (pitch 24 mm = 8 d, 5 mm = 1.7 d from the "
                "lid edge and from the pocket). Reason: the block is the only place with "
                "material for 1.5 d inserts next to the lid, and it is the part that is bolted "
                "to the plate, so the heat of the stage does not have to run through the thin "
                "pocket walls. Four screws because each adds about 0.12 W/K and the 3.5 mm lid "
                "sheet behind them limits the row at about 1.2 W/K. No isolator. Faying faces "
                "bare or conversion coated",
        "head": washer_head("m3", "the outer face of the lid", H_STEEL, half, why),
        "thread": thread_leg("m3", half, "the other half", "the housing block"),
        "contact": [
            bar("lid, centre to the foot row, one screw share wide", share, T_LID, length,
                f"k t w / L: {mm(share)} mm (87.1 / 4) x 3.5 mm over {mm(length)} mm (z "
                f"{mm(Z_LID_C)} to {mm(Z_FOOT_ROW)}); the lid is one node at its centre"),
            sheet_constr("constriction in the lid", T_LID, 0.024, 1, 1.25 * s["d"]),
            zone_part("m3", "bare Al-Al contact in the clamped zone around the screw", 0.85),
            half_space("constriction into the solid lower block of the housing", 1.25 * s["d"]),
        ],
        "bolts": [{"at_m": [r(x), HY[0], r(Z_FOOT_ROW)], "a": "mh_lid", "b": "motor_housing"}
                  for x in FOOT_X],
    }


def joint_lid_top():
    """Lid to the top wall of the pocket: 3 x M2."""
    s = SCREW["m2"]
    grip = s["w_t"] + T_LID
    half = (grip + s["engage"] / 2) / 2
    why = (f"half of the conduction length {mm(2 * half)} mm = 0.3 washer + 3.5 lid + half of "
           "the 3 mm engagement")
    share = LID_W / len(TOP_X)
    length = Z_TOP_ROW - Z_LID_C
    wall_len = Z_TOP_ROW - Z_POCKET_FLOOR
    lateral = sum(abs(abs(x - X_AXIS) - 0.044125) for x in TOP_X) / len(TOP_X)
    return {
        "id": "mh_lid_top", "fastener": "m2x8_shcs_a2", "tag": "ASSUMED", "src": SRC_HOUSING,
        "note": LID_COMMON + "This joint holds the top of the lid: three M2 x 8 socket heads "
                "(ISO 4762, A2-70) with flat washers through the lid into locking helical "
                f"inserts (3 mm = 1.5 d) in the edge of the top wall: row at z {mm(Z_TOP_ROW)} "
                "(the middle of the 6.75 mm wall), x " + ", ".join(mm(x) for x in TOP_X)
                + " (pitch 28 mm). M2, not M3: the edge distance in the 6.75 mm wall is 3.4 mm "
                "= 1.7 d for M2 and 1.1 d for M3 (assembly 1 refused an M4 insert in 6.35 mm "
                "for the same reason). Pattern invented: ASSUMED. The heat of this row has to "
                "run through the top wall and down the two side walls to the block, and that "
                "series path is in the contact list (the housing body is one node at the "
                "block). The 3 mm front wall with the 71 mm bore is not counted. No isolator",
        "head": washer_head("m2", "the outer face of the lid", H_STEEL, half, why),
        "thread": thread_leg("m2", half, "the other half", "the top wall of the housing"),
        "contact": [
            bar("lid, centre to the top row, one screw share wide", share, T_LID, length,
                f"k t w / L: {mm(share)} mm (87.1 / 3) x 3.5 mm over {mm(length)} mm (z "
                f"{mm(Z_LID_C)} to {mm(Z_TOP_ROW)})"),
            sheet_constr("constriction in the lid", T_LID, 0.028, 1, 1.25 * s["d"]),
            zone_part("m2", "bare Al-Al contact in the clamped zone around the screw", 0.25),
            half_space("constriction into the top wall of the housing", 1.25 * s["d"]),
            bar("top wall, screw to the side wall", T_WALL, D_WALL, lateral,
                f"k A / L: 6.75 x 38.5 mm (the wall behind the lid seat) over {mm(lateral)} mm, "
                "the mean distance of the three screws to the nearer side wall (x +/-44.1 from "
                "the axis)"),
            bar("side walls of the pocket, top row down to the block, 2/3 of one wall per screw",
                T_WALL * 2 / 3, D_WALL, wall_len,
                f"k A / L: two walls of 6.75 x 38.5 mm shared by three screws (4.5 x 38.5 mm "
                f"per screw) over {mm(wall_len)} mm (z {mm(Z_TOP_ROW)} to {mm(Z_POCKET_FLOOR)}, "
                "the top of the block); both walls together "
                f"{K_AL * 2 * T_WALL * D_WALL / wall_len:.2f} W/K"),
        ],
        "bolts": [{"at_m": [r(x), HY[0], r(Z_TOP_ROW)], "a": "mh_lid", "b": "motor_housing"}
                  for x in TOP_X],
    }


BOARD_COMMON = (
    "The controller (XD-C) in the CAD is a stack of two boards. The lower board, 49 x 50 x "
    "1.6 mm, carries the connectors, a 10 x 12.5 mm capacitor and a 9 x 13 x 11 mm block; "
    "its underside is the solder side: no part bodies, only the ends of through-hole leads "
    "in four small groups, up to 1.85 mm long. The upper board, 50 x 45 x 1.6 mm, carries "
    "the three 14 x 14 mm heat sinks; it is 12.4 mm above the lower board and has its own "
    "two 3.2 mm holes, which are not above the holes of the lower board. So only the lower "
    "board can touch the lid. ")

CONTROLLER_MODELS = ("one", "two")
ONE_NODE = (
    "In this graph the controller is ONE node, motor_controller, with the 5 W and the limits "
    "of v2 (the owner's instruction as written, 2026-12-03: the PCB contacts the lid): the "
    "two boards are taken at one temperature, so the 5 W gets the whole benefit of the "
    "contact of the lower board with the lid, the favourable end. Where on the two boards "
    "the 5 W is dissipated is not known (the maker does not publish it; the heat sinks on "
    "the upper board suggest there). The other end is the two-board model of "
    "design/v3_drafts/a2_motor/build_a2.py (apply(graph, controller=\"two\"), for a "
    "sensitivity run): all 5 W in the upper board, which reaches the lower board only "
    "through two spacers, a 4-pin connector and radiation (about 0.064 W/K). ")


def board_text(controller: str) -> str:
    """The sentence that says which controller model a record belongs to."""
    if controller == "one":
        return ONE_NODE
    return ("Two-board model (sensitivity run, not the default): the 5 W is taken in the "
            "upper board motor_controller, the lower board is mc_lower. ")


def board_node(controller: str) -> str:
    """The node of the board that lies on the lid."""
    return "motor_controller" if controller == "one" else "mc_lower"


def joint_clamp(controller: str = "one"):
    """Lower controller board clamped on the pad of the lid: 2 x M3 at the maker's holes."""
    s = SCREW["m3"]
    grip = s["w_t"] + T_BOARD
    half = (grip + s["engage"] / 2) / 2
    why = (f"half of the conduction length {mm(2 * half)} mm = 0.5 washer + 1.6 board + half "
           "of the 4.5 mm engagement")
    head = washer_head("m3", "the top face of the lower board", H_POLY, half, why,
                       ", laminate or solder mask on metal; 300 / 1000 / 3000")
    thread = thread_leg("m3", half, "the other half", "the pad of the lid")
    a_zone = math.pi / 4 * (ZONE_D**2 - 0.0032**2)
    force = 0.85 / (0.2 * s["d"])
    contact = [
        gpart("contact, solder side of the lower board on the pad, clamped zone",
              H_POLY * a_zone, "ASSUMED",
              f"h {H_POLY:g} W/m2/K (ASSUMED, laminate or solder mask on aluminium; 300 / 1000 "
              f"/ 3000) x {mm2(a_zone)} mm2 (annulus {mm(ZONE_D)} mm = 2.5 d outside, 3.2 mm "
              f"hole inside); 0.85 N m gives {force / 1000:.2f} kN and "
              f"{force / a_zone / 1e6:.0f} MPa in the zone if the laminate takes it (the "
              "torque for a screw on a board is not set: ASSUMED)",
              "research/pc_mount_and_deck.md 4"),
        half_space("constriction into the pad and the lid under it", ZONE_D / 2),
    ]
    # in-plane spreading of the board to one corner hole, in series with BOTH branches (the
    # head and the pad sit on the two faces of the same hole). A joint has no common series
    # part, so the spreading conductance is divided between the two branches in proportion
    # to their conductances; the sum of the two branches is then exactly spreading in series
    # with (bolt path parallel to contact).
    g_spread = (math.pi / 2) * KT_BOARD / math.log(0.0297 / (ZONE_D / 2))
    g_bolt = 1.0 / (1.0 / series(head) + 1.0 / series(thread))
    g_cont = series(contact)
    text = ("in-plane spreading of the board to one corner hole: (pi / 2) k t / ln(R / r) = "
            f"1.571 x {KT_BOARD:.4f} W/K / ln(29.7 / {mm(ZONE_D / 2)}) = {g_spread:.4f} W/K "
            "(quarter plane; R from the hole to the middle of the board, r the clamped zone). "
            "k t ASSUMED: 91 um of copper in all (two 35 um planes at 90 percent and two outer "
            "layers at 40 percent) in 1.6 mm of laminate; the stack-up is not published, range "
            "0.01 to 0.07 W/K. It is in series with both the bolt path and the zone contact, "
            "so it is divided between them in proportion to their conductances "
            f"({g_bolt:.4f} and {g_cont:.4f} W/K): this part is the share of ")
    head = [gpart("lower board, in-plane spreading to the hole (share of the bolt path)",
                  g_spread * g_bolt / (g_bolt + g_cont), "ASSUMED", text + "the bolt path")] + head
    contact = [gpart("lower board, in-plane spreading to the hole (share of the zone contact)",
                     g_spread * g_cont / (g_bolt + g_cont), "ASSUMED",
                     text + "the zone contact")] + contact
    return {
        "id": "mc_clamp", "fastener": "m3x8_shcs_a2", "tag": "ASSUMED",
        "src": f"{SRC_BOARD}; {SRC_OWNER}",
        "note": "The two screws that clamp the controller on the lid; with conductor mc_face "
                "(the rest of the board face) it replaces the conductor controller_housing "
                "(v2: 4 x M3 standoffs, 0.5 W/K). GIVEN by the owner 2026-12-03: \"The Motor "
                "controller board is connected to the lid, assume the PCB contacts the lid for "
                "now\". Everything else here is ASSUMED. " + BOARD_COMMON
                + board_text(controller) + "The maker's holes "
                "(CAD): the lower board has two 3.2 mm holes on one diagonal, 42 x 42 mm apart "
                "(3.6 and 4.0 mm from the corners), not four; its two 3.05 mm and two 1.5 mm "
                "holes in a line along one edge hold nothing in the CAD (the footprint of a "
                "connector that is not fitted, ASSUMED). What the board lies on (design of "
                f"this assembly, ASSUMED): a flat pad {mm(PAD_H)} mm high machined on the "
                "outer face of the lid under the whole board, with relief slots under the four "
                "groups of lead ends, bare or conversion coated. A pad and not the plain lid "
                "face because (1) the 3.5 mm lid is thinner than the 4.5 mm insert of an M3 "
                "and the stage stands directly behind it: pad and lid give 6.5 mm, (2) the "
                "slots for the 1.85 mm lead ends then do not thin the lid. It replaces the two "
                "7 x 3 mm standoff bosses of the first draft, so the board has not moved. "
                "M3 x 8 socket head with a flat washer on the top face of the board, into a "
                "locking helical insert. No isolator. Only the clamped zone of each screw is "
                "in this joint (the screw loads the laminate around the hole, and a 1.6 mm "
                "board cannot carry that load across its face). The bare solder side on bare "
                "aluminium is an electrical risk that this model does not settle (question "
                "for the owner; an insulating film of 25 um would change these numbers "
                "little). Which diagonal the holes are on, which way the board is turned and "
                "its position on the lid are ASSUMED (centred on the stage axis). Bolt at_m is "
                "on the faying plane (the top of the pad)",
        "head": head, "thread": thread, "contact": contact,
        "bolts": [{"at_m": [r(x), r(Y_BOARD), r(z)], "a": board_node(controller), "b": "mh_lid"}
                  for x, z in MC_HOLE],
    }


JOINTS = [joint_base, joint_stage, joint_lid_foot, joint_lid_top]  # and joint_clamp(controller)


# ---------------------------------------------------------------------- plain conductors
def face_conductor(controller: str = "one"):
    """Face of the lower board resting on the pad of the lid, outside the clamped zones."""
    through = K_Z_BOARD * A_REST / T_BOARD
    high = 1.0 / (1.0 / through + 1.0 / (1000.0 * A_REST))
    return {
        "id": "mc_face", "a": board_node(controller), "b": "mh_lid", "tag": "GIVEN",
        "src": SRC_OWNER,
        "note": "GIVEN is the fact of contact only: \"The Motor controller board is connected "
                "to the lid, assume the PCB contacts the lid for now\" (owner 2026-12-03). "
                "Every number in the parts is ASSUMED. " + board_text(controller)
                + "What touches: the solder side of the "
                "lower board on the pad of the lid (joint mc_clamp says why a pad). Area: 49 x "
                f"50 mm = {mm2(BOARD_FACE)} mm2, less {mm2(RELIEF)} mm2 of relief slots (four "
                "groups of lead ends with 1 mm clearance: 2.5 x 5.4, 13.6 x 5.2 at the edge, "
                f"2.5 x 6.2 and two round pockets of 2.6 mm), less {mm2(OPEN_HOLES)} mm2 of "
                f"open holes, less the two clamped zones of {mm(ZONE_D)} mm that are in joint "
                f"mc_clamp: {mm2(A_REST)} mm2. If it were the component side that faced the "
                "lid, nothing but the tallest parts could touch; the CAD shows the solder side "
                "is free, so that side is taken. This conductor and joint mc_clamp are two "
                "paths between the same two nodes (rule S7 warns): a joint has one contact "
                "list per bolt, and this face belongs to no bolt. The range of this conductor "
                f"is 0 (H_REST 0: it does not exist) to {high:.3f} W/K (H_REST 1000)",
        "parts": [
            gpart("lower board through its thickness, over the resting face", through,
                  "ASSUMED",
                  f"k A / t: {K_Z_BOARD:g} W/m/K (laminate across the glass, ASSUMED; the "
                  "copper planes spread the heat in the plane, the vias are not counted and "
                  f"would raise it) x {mm2(A_REST)} mm2 / {mm(T_BOARD)} mm. This part caps the "
                  "conductor: it is why the high end of the contact gains little"),
            gpart("contact, solder side of the lower board resting on the pad", H_REST * A_REST,
                  "ASSUMED",
                  f"h {H_REST:g} W/m2/K x {mm2(A_REST)} mm2. ASSUMED, a judgment and not a "
                  "measured or handbook value: a tenth of the clamped laminate value (1000). "
                  "Reasoning: the two screws load only the zones around them; the rest of the "
                  "face is held at no nominal gap and carries no load. In vacuum there is no "
                  "gas in the gap, so heat crosses only where the two faces really touch "
                  "(radiation across the gap is about 0.5 W/m2/K). How much touches depends on "
                  "the bow of the board (the usual limit is 0.75 percent, 0.4 mm over this "
                  "diagonal) against the flatness of the pad, and nobody has measured it. "
                  "Bracket by physics: low 0 (the board bows off the pad between the screws, "
                  "only the clamped zones bear: joint mc_clamp alone), high 1000 (the whole "
                  "face bears like a clamped joint, which would take more screws or a "
                  "compliant sheet under the board; neither is assumed). If contact "
                  "conductance goes with pressure, as taken for the foot of the stage, a face "
                  "without load adds nothing and the low end is the truthful one"),
            gpart(f"pad of the lid, through its {mm(PAD_H)} mm", K_AL * A_REST / PAD_H,
                  "DERIVED",
                  f"k A / L: 167 W/m/K x {mm2(A_REST)} mm2 / {mm(PAD_H)} mm; the lid is one "
                  "node and the board is at its middle, so no spreading in the lid is added"),
        ],
    }


def stack_conductor():
    """Upper board (heat sinks, 5 W) to the lower board: spacers, pins and radiation."""
    a_pin = 4 * 0.00045**2
    g_pin = 110.0 * a_pin / 0.0124
    a_spacer = math.pi / 4 * (0.006**2 - 0.0025**2)
    g_bulk = 50.0 * a_spacer / 0.0124
    g_spread = math.pi * KT_BOARD / math.log(0.020 / 0.003)
    g_spacer = 1.0 / (2.0 / g_spread + 1.0 / g_bulk)
    a_rad = 0.050 * 0.0449
    h_rad = 4 * 5.670e-8 * 320.0**3 / (2 / 0.85 - 1)
    g_rad = h_rad * a_rad
    total = 2 * g_spacer + g_pin + g_rad
    high = 2.0 / (1.0 / g_spread + 1.0 / (110.0 * a_spacer / 0.0124)) + g_pin + g_rad
    return {
        "id": "mc_stack", "a": "motor_controller", "b": "mc_lower", "tag": "ASSUMED",
        "src": SRC_BOARD,
        "note": BOARD_COMMON + "Why the stack is two nodes: the 5 W is taken in the upper "
                "board (ASSUMED: the heat sinks mark the parts that dissipate; the split "
                "between the boards is not published, question for the owner), and the upper "
                "board does not touch the lid. As one node the model would give the heat-sunk "
                "board the whole benefit of the contact of the lower one. What joins the "
                "boards in the CAD: one 4-pin connector (pins 0.45 mm square at 1.27 mm). The "
                "CAD draws nothing in the two 3.2 mm holes of the upper board; something must "
                "hold it, and the lower board has no hole under them, so two spacers soldered "
                "on the lower board are ASSUMED. The three paths are in parallel and a "
                "conductor is a series list, so their sum is one part",
        "parts": [
            gpart("two spacers, the 4-pin connector and radiation between the boards, in "
                  "parallel", total, "ASSUMED",
                  f"sum of three: (1) two spacers, {2 * g_spacer:.4f} W/K: each a steel sleeve "
                  f"6 / 2.5 mm x 12.4 mm (50 W/m/K x {mm2(a_spacer)} mm2 / 12.4 mm = "
                  f"{g_bulk:.4f} W/K) in series with the in-plane spreading of each board to "
                  f"its foot (pi k t / ln(R / r) = 3.142 x {KT_BOARD:.4f} / ln(20 / 3) = "
                  f"{g_spread:.4f} W/K, half plane: the holes are 3 mm from an edge), "
                  f"{g_spacer:.4f} W/K each; the boards, not the sleeve, set it. (2) four "
                  f"pins, {g_pin:.4f} W/K: brass 110 W/m/K x {mm2(a_pin)} mm2 / 12.4 mm. (3) "
                  f"radiation between the facing boards, {g_rad:.4f} W/K: 4 sigma T^3 at 320 K "
                  f"= 7.43 W/m2/K x 0.739 (two faces of emittance 0.85) x {mm2(a_rad)} mm2, "
                  "linearised. Range of the sum: "
                  f"{g_pin + g_rad:.3f} W/K with plastic spacers to {high:.3f} W/K with brass "
                  "spacers and twice the copper in the boards"),
        ],
    }


def added_conductors(controller: str) -> set[str]:
    """Ids of the conductors this assembly adds under a controller model."""
    return {"mc_face", "mc_stack"} if controller == "two" else {"mc_face"}


def owned_nodes(controller: str) -> set[str]:
    """Ids of the nodes this assembly writes under a controller model."""
    base = {"motor_housing", "motor_stator", "motor_controller", "mh_lid"}
    return base | {"mc_lower"} if controller == "two" else base

FASTENERS = {
    "m5x16_fh_a2": {"material": "a2_70", "mass_kg": 0.0026, "tag": "ASSUMED",
                    "note": "assembly 2: M5 x 16 countersunk socket screw ISO 10642, A2-70 "
                            "(18-8); about 2.6 g; into a locking helical insert"},
    "m3x35_shcs_a2": {"material": "a2_70", "mass_kg": 0.0021, "tag": "ASSUMED",
                      "note": "assembly 2: M3 x 35 socket head ISO 4762, A2-70, no washer "
                              "(stage on the lid); about 2.1 g"},
    "m3x10_shcs_a2": {"material": "a2_70", "mass_kg": 0.0009, "tag": "ASSUMED",
                      "note": "assembly 2: M3 x 10 socket head ISO 4762, A2-70, with one flat "
                              "washer 6 / 3.2 x 0.5 (lid foot: 0.5 + 3.5 mm under the head, 6 mm "
                              "in the block); about 0.9 g"},
    "m3x8_shcs_a2": {"material": "a2_70", "mass_kg": 0.0008, "tag": "ASSUMED",
                     "note": "assembly 2: M3 x 8 socket head ISO 4762, A2-70, with one flat "
                             "washer 6 / 3.2 x 0.5 (board on the pad of the lid: 0.5 + 1.6 mm "
                             "under the head, 5.9 mm in the 6.5 mm of pad and lid); about 0.8 g"},
    "m2x8_shcs_a2": {"material": "a2_70", "mass_kg": 0.0003, "tag": "ASSUMED",
                     "note": "assembly 2: M2 x 8 socket head ISO 4762, A2-70, with one flat "
                             "washer 4.5 / 2.2 x 0.3; about 0.3 g"},
}

REMOVED_CONDUCTORS = {"stator_housing", "controller_housing", "housing_plate_aft",
                      "housing_plate_fwd"}
M_FOOT = LID_W * LID_FOOT * T_LID * RHO_AL  # the 10 mm lid foot, taken out of the block
M_BOSS = 4 * math.pi / 4 * 0.008**2 * 0.0015 * RHO_AL  # bosses for the stage inserts
M_PAD = A_NET * PAD_H * RHO_AL  # pad under the controller board
M_BOARD = 0.04  # the two-board stack (v2, ASSUMED), half to each board


# ------------------------------------------------------------------------------- nodes
def housing_node(old: dict) -> dict:
    node = copy.deepcopy(old)
    node["label"] = "Motor housing body (lower block and pocket walls, without the lid)"
    node["at_m"] = [X_AXIS, r(BASE_Y), r((Z_TOP + Z_POCKET_FLOOR) / 2)]
    node["mass"] = [{
        "what": "motor housing 95 x 135 x 42, less the groove for the lid foot",
        "material": "al6061", "mass_kg": r(0.7562 - M_FOOT, 4), "tag": "DERIVED",
        "src": SRC_CAD,
        "note": f"CAD mass 0.7562 kg at 2700 kg/m3 (v2) less {M_FOOT:.4f} kg: the lid groove "
                "runs 10 mm further down (87.1 x 10 x 3.5 mm, the design change of joint "
                "mh_lid_foot, approved by the owner 2026-12-03). One node: the lower block is "
                "solid (95 x 42 x 52.7 mm, 12.6 W/K "
                "along z) and the pocket walls above it carry only the heat of the top lid row "
                "(their 1.10 W/K is in series in joint mh_lid_top); the walls radiate at the "
                "temperature of the block (accepted, a few kelvin)"}]
    for surface in node["surfaces"]:
        if surface["id"] == "mh_outer":
            surface["masked_by"] = ["mh_lid_outer"]
            surface["note"] = ("outer face of the housing around the lid (the lid face is the "
                               "hole mh_lid_outer); v2 drew housing and lid as one face")
    return node


def lid_node() -> dict:
    return {
        "id": "mh_lid",
        "label": "Lid of the motor housing (carries the stage and the controller board)",
        "group": "structure",
        "view_xy": [1, 3],
        "at_m": [X_AXIS, r(HY[0] + T_LID / 2), r(Z_LID_C)],
        "mass": [
            {"what": "lid 87.1 x 82.3 x 3.5", "material": "al6061", "mass_kg": 0.0648,
             "tag": "DERIVED", "src": SRC_CAD,
             "note": "CAD mass of v2 (lid.SLDPRT, not readable here; the plain plate would be "
                     "0.0677 kg, so it has openings that are not known)"},
            {"what": "lid foot 87.1 x 10 x 3.5", "material": "al6061",
             "mass_kg": r(M_FOOT, 4), "tag": "DERIVED", "src": SRC_OWNER,
             "note": "the foot over the block, taken out of the housing (joint mh_lid_foot): "
                     "design change approved by the owner 2026-12-03; 87.1 x 10 x 3.5 mm at "
                     "2700 kg/m3"},
            {"what": "four bosses and the pad under the controller board", "material": "al6061",
             "mass_kg": r(M_BOSS + M_PAD, 4), "tag": "ASSUMED",
             "note": "design of this assembly, not yet seen by the owner: four bosses 8 x 1.5 "
                     f"mm for the inserts of the stage screws ({M_BOSS:.4f} kg) and the pad "
                     f"under the controller board, {mm2(A_NET)} mm2 x {mm(PAD_H)} mm "
                     f"({M_PAD:.4f} kg; joint mc_clamp). The pad is taken solid; a lighter one "
                     "is not designed here"},
        ],
        "surfaces": [
            rect("mh_lid_outer", "-y", LID_X, HY[0], LID_Z, SILVER, "DERIVED", SRC_HOUSING,
                 "outer face of the lid between the lips of the groove (82.1 mm wide), flush "
                 "with the housing face as in v2; lengthened 10 mm down (joint mh_lid_foot); "
                 "the bosses, the pad under the controller board, screw heads and washers are "
                 "not drawn; the controller stands in front of it"),
        ],
    }


def stator_node(old: dict) -> dict:
    node = copy.deepcopy(old)
    out = {}
    for key, val in node.items():
        out[key] = val
        if key == "view_xy":
            out["at_m"] = [X_AXIS, r(Y_LID_SEAT + 0.017), Z_AXIS]
    return out


def controller_one(old: dict) -> list[dict]:
    """The v2 controller node kept as one node (id, mass, limits, finishes), moved onto the lid."""
    old = copy.deepcopy(old)
    assert {s["id"] for s in old["surfaces"]} == {"mc_xm", "mc_xp", "mc_ym", "mc_yp", "mc_zm",
                                                  "mc_zp"}
    assert abs(sum(m["mass_kg"] for m in old["mass"]) - M_BOARD) < 1e-9
    node = {}
    for key, val in old.items():
        node[key] = val
        if key == "view_xy":
            node["at_m"] = [r((MC_X[0] + MC_X[1]) / 2), r((MC_Y[0] + MC_Y[1]) / 2), Z_AXIS]
    node["label"] = "Stage controller (Xeryon XD-C), both boards, on the pad of the lid"
    node["note"] = ("v3 assembly 2: " + BOARD_COMMON + ONE_NODE + "In contact with the lid "
                    "through joint mc_clamp (the maker's two M3) and conductor mc_face (the rest "
                    "of the board face); the v2 standoffs (conductor controller_housing) are "
                    "gone. at_m is the middle of the drawn 50 x 50 x 27.5 box")
    for surface in node["surfaces"]:
        if isinstance(surface["z_m"], list):
            surface["z_m"] = [r(MC_Z[0]), r(MC_Z[1])]
        else:
            surface["z_m"] = r(MC_Z[0] if surface["normal"] == "-z" else MC_Z[1])
        if surface["id"] == "mc_ym":
            surface["note"] = (
                "outer face of the stack: the upper board with its three heat sinks, drawn "
                "flat. 50 x 50 x 27.5 stack on the lid. v3 assembly 2: moved from z 43 to 93 "
                "(v2, position ASSUMED) to z 70.262 to 120.262, centred on the stage axis: the "
                "CAD puts the lid at z 57.5 to 139.8, so at the v2 position the board hung 14.5 "
                "mm below the lid and one of its two mounting holes was over the housing block. "
                "Position still ASSUMED (the CAD part has one mate)")
        elif surface["id"] == "mc_yp":
            surface["note"] = (
                "solder side of the lower board. Drawn 1 mm off the lid face, the convention of "
                "INPUTS 13.5 (two faces in one plane cannot be drawn); in the design it lies on "
                "the 3 mm pad of the lid (joint mc_clamp, conductor mc_face), which is not "
                "drawn. The drawn pair exchanges about 0.01 W/K by radiation, which stands for "
                "nothing real and is small beside the contact")
    return [node]


def controller_nodes(old: dict) -> list[dict]:
    """The v2 controller node as two: the upper board (keeps the id and the 5 W) and the lower.

    Used by apply(graph, controller="two") only, for a sensitivity run.
    """
    old = copy.deepcopy(old)
    x_mid = r((MC_X[0] + MC_X[1]) / 2)
    side_ids = {"mc_xm", "mc_xp", "mc_zm", "mc_zp"}
    assert {s["id"] for s in old["surfaces"]} == side_ids | {"mc_ym", "mc_yp"}
    assert abs(sum(m["mass_kg"] for m in old["mass"]) - M_BOARD) < 1e-9
    stack_note = ("stack mass not published (0.04 kg ASSUMED in v2); the split between the two "
                  "boards is ASSUMED equal")

    upper = {}
    for key, val in old.items():
        upper[key] = val
        if key == "view_xy":
            upper["at_m"] = [x_mid, r(Y_UPPER - T_BOARD / 2), Z_AXIS]
    upper["label"] = "Stage controller (Xeryon XD-C), upper board with the three heat sinks"
    upper["mass"] = [{"what": "upper board with three heat sinks, half of the two-board stack",
                      "material": "electronics", "mass_kg": M_BOARD / 2, "tag": "ASSUMED",
                      "note": stack_note}]
    lower = {
        "id": "mc_lower",
        "label": "Stage controller (Xeryon XD-C), lower board, on the pad of the lid",
        "group": old["group"],
        "view_xy": [0, 4],
        "at_m": [x_mid, r(Y_BOARD - T_BOARD / 2), Z_AXIS],
        "mass": [{"what": "lower board with its connectors, half of the two-board stack",
                  "material": "electronics", "mass_kg": M_BOARD / 2, "tag": "ASSUMED",
                  "note": stack_note}],
        "limits": dict(old["limits"]),
        "surfaces": [],
    }
    lower["limits"]["note"] = (old["limits"]["note"] + "; the range is for the controller, so "
                               "it is put on both of its boards; this board has no power in "
                               "the model (the 5 W is taken in the upper board, ASSUMED)")

    upper["surfaces"] = []
    for surface in old["surfaces"]:
        if isinstance(surface["z_m"], list):
            surface["z_m"] = [r(MC_Z[0]), r(MC_Z[1])]
        else:
            surface["z_m"] = r(MC_Z[0] if surface["normal"] == "-z" else MC_Z[1])
        if surface["id"] == "mc_ym":
            surface["note"] = (
                "outer face of the stack: the upper board with its three heat sinks, drawn "
                "flat. 50 x 50 x 27.5 stack on the lid. v3 assembly 2: moved from z 43 to 93 "
                "(v2, position ASSUMED) to z 70.262 to 120.262, centred on the stage axis: the "
                "CAD puts the lid at z 57.5 to 139.8, so at the v2 position the board hung 14.5 "
                "mm below the lid and one of its two mounting holes was over the housing block. "
                "Position still ASSUMED (the CAD part has one mate). Not moved again when the "
                "lower board was put in contact with the lid: the pad is as high as the "
                "standoff bosses of the first draft")
            upper["surfaces"].append(surface)
        elif surface["id"] == "mc_yp":
            surface["id"] = "mcl_yp"
            surface["note"] = (
                "solder side of the lower board. Drawn 1 mm off the lid face, the convention of "
                "INPUTS 13.5 (two faces in one plane cannot be drawn); in the design it lies on "
                "the pad of the lid (joint mc_clamp, conductor mc_face). The drawn pair "
                "exchanges about 0.01 W/K by radiation, which stands for nothing real: small "
                "beside the contact at nominal, a third of the clamped zones alone")
            lower["surfaces"].append(surface)
        else:
            assert surface["y_m"] == [r(MC_Y[0]), r(MC_Y[1])], surface["id"]
            low = copy.deepcopy(surface)
            low["id"] = "mcl_" + surface["id"][3:]
            low["y_m"] = [r(Y_UPPER), r(MC_Y[1])]
            surface["y_m"] = [r(MC_Y[0]), r(Y_UPPER)]
            if surface["id"] == "mc_xm":
                surface["note"] = (f"side of the v2 box from the bottom face of the upper board "
                                   f"(y {mm(Y_UPPER)}) outward: the upper board and its heat "
                                   "sinks; the same for mc_xp, mc_zm and mc_zp")
                low["note"] = ("side of the v2 box between the lid and the bottom face of the "
                               f"upper board (y {mm(Y_UPPER)}): the lower board, its tall "
                               "parts and the pad; the same for mcl_xp, mcl_zm and mcl_zp")
            upper["surfaces"].append(surface)
            lower["surfaces"].append(low)
    return [upper, lower]


# ------------------------------------------------------------------------------- apply
def graph_mass(graph: dict) -> float:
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


def apply(graph: dict, controller: str = "one") -> dict:
    """The assembly-1 graph (or one with other assemblies applied) with assembly 2 replaced.

    controller: "one" (default: the controller is one node in contact with the lid) or "two"
    (the two-board model, a sensitivity run); see the module notes.
    """
    if controller not in CONTROLLER_MODELS:
        raise ValueError(f"controller: one of {CONTROLLER_MODELS}")
    added = added_conductors(controller)
    owned = owned_nodes(controller)
    before = copy.deepcopy(graph)
    out = copy.deepcopy(graph)

    ids = {n["id"] for n in out["nodes"]}
    for needed in ("motor_housing", "motor_stator", "motor_controller", "plate_y1x2",
                   "plate_y1x3"):
        if needed not in ids:
            raise ValueError(f"node {needed} is not in the graph")
    if "mh_lid" in ids:
        raise ValueError("assembly 2 is already applied")
    if "a2_70" not in out["materials"]:
        raise ValueError("material a2_70 (assembly 1) is not in the graph")

    nodes = []
    for node in out["nodes"]:
        if node["id"] == "motor_housing":
            nodes += [housing_node(node), lid_node()]
        elif node["id"] == "motor_stator":
            nodes.append(stator_node(node))
        elif node["id"] == "motor_controller":
            nodes += controller_one(node) if controller == "one" else controller_nodes(node)
        else:
            nodes.append(node)
    out["nodes"] = nodes

    found = {c["id"] for c in out["conductors"]} & REMOVED_CONDUCTORS
    if found != REMOVED_CONDUCTORS:
        raise ValueError(f"conductors missing: {sorted(REMOVED_CONDUCTORS - found)}")
    if {c["id"] for c in out["conductors"]} & added:
        raise ValueError("a conductor of assembly 2 exists already")
    out["conductors"] = [c for c in out["conductors"] if c["id"] not in REMOVED_CONDUCTORS]
    # H_REST 0 is the low end of the board contact: the face conductor does not exist
    if H_REST != 0:
        out["conductors"].append(face_conductor(controller))
    if controller == "two":
        out["conductors"].append(stack_conductor())

    fasteners = out.setdefault("fasteners", {})
    for fid, fastener in FASTENERS.items():
        if fid in fasteners:
            raise ValueError(f"fastener {fid} exists already")
        fasteners[fid] = copy.deepcopy(fastener)
    joints = out.setdefault("joints", [])
    taken = {j["id"] for j in joints}
    new_joints = [make() for make in JOINTS] + [joint_clamp(controller)]
    for joint in new_joints:
        if joint["id"] in taken:
            raise ValueError(f"joint {joint['id']} exists already")
    joints += new_joints

    bolt_mass = sum(FASTENERS[j["fastener"]]["mass_kg"] * len(j["bolts"]) for j in new_joints)
    total = graph_mass(out)
    out["totals"]["mass_kg"] = round(total, 3)
    out["totals"]["note"] += (
        f". v3 assembly 2: + {M_BOSS + M_PAD:.4f} kg for four bosses and the pad under the "
        "controller board on the lid of the motor housing and "
        f"+ {bolt_mass:.4f} kg for the {sum(len(j['bolts']) for j in new_joints)} screws of its "
        "joints (the v2 nodes of this assembly held no lump of fasteners to take them from)")

    # every record that is not of this assembly must be unchanged
    for key in before:
        if key in ("nodes", "conductors", "joints", "fasteners", "totals"):
            continue
        assert out[key] == before[key], key
    assert [n for n in out["nodes"] if n["id"] not in owned] == \
        [n for n in before["nodes"] if n["id"] not in owned]
    assert [c for c in out["conductors"] if c["id"] not in added] == \
        [c for c in before["conductors"] if c["id"] not in REMOVED_CONDUCTORS]
    assert out["joints"][:len(before.get("joints", []))] == before.get("joints", [])
    assert all(out["fasteners"][k] == v for k, v in before.get("fasteners", {}).items())
    assert {k: v for k, v in out["totals"].items() if k not in ("mass_kg", "note")} == \
        {k: v for k, v in before["totals"].items() if k not in ("mass_kg", "note")}
    return out


# ---------------------------------------------------------------------------------- main
def main() -> None:
    source = ROOT / "design" / "v3_drafts" / "a1_plates" / "v3_a1.json"
    graph = apply(json.loads(source.read_text(encoding="utf-8")))
    graph["name"] = "v3_a2"
    graph["description"] = (
        "DRAFT, v3 assembly 2 (motor housing, its lid, the stator of the XRT-U-60 stage and the "
        "XD-C controller), applied to the assembly-1 graph by "
        "design/v3_drafts/a2_motor/build_a2.py. The housing is two nodes: motor_housing (the "
        "body) and mh_lid (the lid, which carries the stage and the controller). The "
        "controller is one node, motor_controller (5 W, limits as v2), in contact with the lid "
        "(owner 2026-12-03); the two-board model is an option of apply() for a sensitivity "
        "run. Every screw is a "
        "node: joints mhp_base (2 x M5 at the CAD bores, housing to plate zones plate_y1x2 and "
        "plate_y1x3, bare), mh_stage (4 x M3, the maker's pattern, stator to lid), mh_lid_foot "
        "(4 x M3, lid to the housing block, the lengthened lid approved by the owner "
        "2026-12-03), mh_lid_top (3 x M2, lid to the top wall) and mc_clamp (2 x M3 at the two "
        "holes of the lower board, board to lid); conductor mc_face is the rest of the board "
        "face on the lid. The v2 conductors "
        "stator_housing, controller_housing, housing_plate_aft and housing_plate_fwd are "
        "replaced by these. The controller box is moved up onto the CAD lid. Parent "
        "description: " + graph["description"])
    out = HERE / "v3_a2.json"
    out.write_text(json.dumps(graph, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    print(f"mass {graph_mass(graph):.4f} kg; lid foot {M_FOOT:.4f} kg; bosses {M_BOSS:.4f} kg; "
          f"board pad {M_PAD:.4f} kg")
    report(graph)


def report(graph: dict) -> None:
    """Per-joint table: one bolt's branches and the joint total, beside the v2 conductor."""
    v2_base = 2 * series([{"g_w_per_k": 0.6}, {"section_m": [0.0475, 0.042], "length_m": 0.0675}])
    v2 = {"mhp_base": ("housing_plate_aft + housing_plate_fwd", v2_base),
          "mh_stage": ("stator_housing", 1.0),
          "mh_lid_foot": ("none (lid lumped in motor_housing)", None),
          "mh_lid_top": ("none (lid lumped in motor_housing)", None),
          "mc_clamp": ("controller_housing", 0.5)}
    totals = {}
    print("\njoint, bolts, head, thread, bolt path, contact per bolt, per bolt, total (W/K), v2")
    for j in graph["joints"]:
        if j["id"] not in v2:
            continue
        n = len(j["bolts"])
        head, thread, contact = series(j["head"]), series(j["thread"]), series(j["contact"])
        path = 1.0 / (1.0 / head + 1.0 / thread)
        totals[j["id"]] = n * (path + contact)
        name, old = v2[j["id"]]
        ratio = "" if old is None else f" = {old:.4f} W/K, ratio {totals[j['id']] / old:.3f}"
        print(f"{j['id']:12s} {n:2d}  {head:.5f}  {thread:.5f}  {path:.5f}  {contact:.5f}  "
              f"{path + contact:.5f}  {totals[j['id']]:.4f}   v2 {name}{ratio}")
        print(f"   bolt share of the joint {path / (path + contact) * 100:.1f} percent")
    lid = totals["mh_lid_foot"] + totals["mh_lid_top"]
    print(f"lid to housing, both rows: {lid:.4f} W/K")
    chain = 1.0 / (1.0 / totals["mh_stage"] + 1.0 / lid)
    print(f"stator to housing body (stage joint in series with the lid joint): {chain:.4f} W/K"
          "   v2 1.0000 W/K")
    plain = {c["id"]: series(c["parts"]) for c in graph["conductors"]
             if c["id"] in ("mc_face", "mc_stack")}
    for cid, g in plain.items():
        print(f"conductor {cid}: {g:.4f} W/K")
    board = totals["mc_clamp"] + plain.get("mc_face", 0.0)
    print(f"board on the lid to lid (mc_clamp + mc_face): {board:.4f} W/K   v2 0.5000 W/K "
          "(controller_housing, to the housing)")
    if "mc_stack" in plain:
        chain = 1.0 / (1.0 / plain["mc_stack"] + 1.0 / board)
        print(f"two-board model: upper board (5 W) to lid: {chain:.4f} W/K")
    else:
        chain = board
    chain = 1.0 / (1.0 / chain + 1.0 / lid)
    print(f"node with the 5 W to housing body: {chain:.4f} W/K   v2 0.5000 W/K")


if __name__ == "__main__":
    main()

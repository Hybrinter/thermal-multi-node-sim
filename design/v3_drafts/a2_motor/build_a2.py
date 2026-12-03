"""Builds design/v3_drafts/a2_motor/v3_a2.json from the assembly-1 graph (assembly 2 of v3).

Assembly 2: the motor housing and its lid, the stator of the Xeryon XRT-U-60 rotation stage
and the Xeryon XD-C controller board. ``apply(graph)`` takes the assembly-1 graph as a dict
and returns a copy in which only the records of this assembly are replaced or added:

    nodes       motor_housing (body without the lid), mh_lid (new), motor_stator,
                motor_controller
    conductors  stator_housing, controller_housing, housing_plate_aft, housing_plate_fwd
                are removed (the joints replace them)
    joints      mhp_base, mh_stage, mh_lid_foot, mh_lid_top, mc_standoff (added)
    fasteners   m5x16_fh_a2, m3x35_shcs_a2, m3x10_shcs_a2, m3x8_shcs_a2, m2x8_shcs_a2 (added)
    totals      mass_kg recomputed from the graph, one sentence added to the note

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

SILVER = "silver_teflon_10mil"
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
LID_FOOT = 0.010  # design change: the lid and its groove run 10 mm further down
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
# controller board: 50 x 50 x 27.5 stack, centred on the stage axis (ASSUMED)
MC_X = (0.0053, 0.0553)  # as v2
MC_Y = (-0.117763, -0.090263)  # as v2
MC_Z = (Z_AXIS - 0.025, Z_AXIS + 0.025)
BOSS_H = 0.003  # standoff bosses of the lid under the board
BOSS_D = 0.007
MC_HOLE = [(X_AXIS - 0.021, Z_AXIS + 0.021), (X_AXIS + 0.021, Z_AXIS - 0.021)]
KT_BOARD = 385.0 * 91e-6 + 0.3 * 0.0015  # W/K, in-plane sheet conductance of the board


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
        "id": "mh_lid_foot", "fastener": "m3x10_shcs_a2", "tag": "ASSUMED", "src": SRC_HOUSING,
        "note": LID_COMMON + "Design change of this assembly (ASSUMED, question for the owner): "
                "the lid and its groove run 10 mm further down, over the face of the solid "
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


def joint_standoff():
    """Controller board on two standoff bosses of the lid: 2 x M3 at the maker's holes."""
    s = SCREW["m3"]
    grip = s["w_t"] + 0.0016
    half = (grip + s["engage"] / 2) / 2
    why = (f"half of the conduction length {mm(2 * half)} mm = 0.5 washer + 1.6 board + half "
           "of the 4.5 mm engagement")
    head = washer_head("m3", "the top face of the lower board", H_POLY, half, why,
                       ", laminate or solder mask on metal; 300 / 1000 / 3000")
    thread = thread_leg("m3", half, "the other half", "the boss of the lid")
    a_boss = math.pi / 4 * (BOSS_D**2 - 0.0032**2)
    a_bulk = math.pi / 4 * (BOSS_D**2 - 0.0039**2)
    pitch = math.hypot(0.042, 0.042)
    contact = [
        gpart("contact, bottom face of the lower board on the boss", H_POLY * a_boss, "ASSUMED",
              f"h {H_POLY:g} W/m2/K (ASSUMED, laminate or solder mask on aluminium; 300 / 1000 "
              f"/ 3000; a bare plated pad would give 5 times this) x {mm2(a_boss)} mm2 (annulus "
              "7 / 3.2)", "research/pc_mount_and_deck.md 4"),
        gpart("standoff boss of the lid, 7 mm diameter x 3 mm, through its height",
              K_AL * a_bulk / BOSS_H, "DERIVED",
              f"k A / L: 167 W/m/K x {mm2(a_bulk)} mm2 (7 mm outside, 3.9 mm insert hole) / "
              "3 mm"),
        sheet_constr("constriction in the lid under the boss", T_LID, pitch, 2, BOSS_D / 2),
    ]
    # in-plane spreading of the board to one corner hole, in series with BOTH branches (the
    # head and the boss sit on the two faces of the same hole). A joint has no common series
    # part, so the spreading conductance is divided between the two branches in proportion
    # to their conductances; the sum of the two branches is then exactly spreading in series
    # with (bolt path parallel to contact).
    g_spread = (math.pi / 2) * KT_BOARD / math.log(0.0297 / (BOSS_D / 2))
    g_bolt = 1.0 / (1.0 / series(head) + 1.0 / series(thread))
    g_cont = series(contact)
    text = ("in-plane spreading of the board to one corner hole: (pi / 2) k t / ln(R / r) = "
            f"1.571 x {KT_BOARD:.4f} W/K / ln(29.7 / 3.5) = {g_spread:.4f} W/K (quarter plane; R "
            "from the hole to the middle of the board, r the boss). k t ASSUMED: 91 um of "
            "copper in all (two 35 um planes at 90 percent and two outer layers at 40 percent) "
            "in 1.6 mm of laminate; the stack-up is not published, range 0.01 to 0.07 W/K. It "
            "is in series with both the bolt path and the boss contact, so it is divided "
            "between them in proportion to their conductances "
            f"({g_bolt:.4f} and {g_cont:.4f} W/K): this part is the share of ")
    head = [gpart("lower board, in-plane spreading to the hole (share of the bolt path)",
                  g_spread * g_bolt / (g_bolt + g_cont), "ASSUMED", text + "the bolt path")] + head
    contact = [gpart("lower board, in-plane spreading to the hole (share of the boss contact)",
                     g_spread * g_cont / (g_bolt + g_cont), "ASSUMED",
                     text + "the boss contact")] + contact
    y_board = HY[0] - BOSS_H
    return {
        "id": "mc_standoff", "fastener": "m3x8_shcs_a2", "tag": "ASSUMED", "src": SRC_BOARD,
        "note": "Controller board (XD-C) on the lid; replaces the conductor controller_housing "
                "(v2: 4 x M3 standoffs, 0.5 W/K). The maker's holes (CAD of the board): the "
                "lower board, 49 x 50 x 1.6 mm, has two 3.2 mm holes on one diagonal, 42 x 42 "
                "mm apart (3.6 and 4.0 mm from the corners), not four; its two 3.05 mm holes 25 "
                "mm apart on one edge are taken as the jack-screw holes of a D-sub connector "
                "(ASSUMED). The upper board (the three heat sinks) hangs on two 5-pin headers "
                "12.4 mm above. Standoffs: aluminium, as two bosses 7 mm in diameter and 3 mm "
                "high machined on the outer face of the lid (the parts under the board are 1.85 "
                "mm high; v2 drew the stack 1 mm off the lid), each with a locking helical "
                "insert (4.5 mm = 1.5 d in 6.5 mm); M3 x 8 socket head with a flat washer on "
                "the board. Aluminium, not steel or plastic, and no isolator: the board "
                "dissipates 5 W and has no other conduction path. The standoff is not what "
                "limits it: the bottleneck is the in-plane spreading of the board to two corner "
                "holes and the laminate contacts (ASSUMED parts below), so the truthful value "
                "is far below the 0.5 W/K of v2 and the board is cooled mostly by radiation. "
                "The pin headers between the two boards (about 0.03 W/K) are not modelled: the "
                "stack is one node, as in v2. Which diagonal the holes are on and the position "
                "of the board on the lid are ASSUMED (centred on the stage axis)",
        "head": head, "thread": thread, "contact": contact,
        "bolts": [{"at_m": [r(x), r(y_board), r(z)], "a": "motor_controller", "b": "mh_lid"}
                  for x, z in MC_HOLE],
    }


JOINTS = [joint_base, joint_stage, joint_lid_foot, joint_lid_top, joint_standoff]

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
                             "washer 6 / 3.2 x 0.5 (board on its bosses: 0.5 + 1.6 mm under the "
                             "head, 5.9 mm in the 6.5 mm of boss and lid); about 0.8 g"},
    "m2x8_shcs_a2": {"material": "a2_70", "mass_kg": 0.0003, "tag": "ASSUMED",
                     "note": "assembly 2: M2 x 8 socket head ISO 4762, A2-70, with one flat "
                             "washer 4.5 / 2.2 x 0.3; about 0.3 g"},
}

REMOVED_CONDUCTORS = {"stator_housing", "controller_housing", "housing_plate_aft",
                      "housing_plate_fwd"}
OWNED_NODES = {"motor_housing", "motor_stator", "motor_controller", "mh_lid"}
M_FOOT = LID_W * LID_FOOT * T_LID * RHO_AL  # the 10 mm lid foot, taken out of the block
M_BOSS = (4 * math.pi / 4 * 0.008**2 * 0.0015 + 2 * math.pi / 4 * BOSS_D**2 * BOSS_H) * RHO_AL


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
                "runs 10 mm further down (87.1 x 10 x 3.5 mm, design change of joint "
                "mh_lid_foot). One node: the lower block is solid (95 x 42 x 52.7 mm, 12.6 W/K "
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
            {"what": "lid foot 87.1 x 10 x 3.5 and six bosses", "material": "al6061",
             "mass_kg": r(M_FOOT + M_BOSS, 4), "tag": "ASSUMED",
             "note": f"design changes of this assembly: the foot over the block ({M_FOOT:.4f} "
                     "kg, taken out of the housing, joint mh_lid_foot), four bosses 8 x 1.5 mm "
                     "for the inserts of the stage screws and two standoff bosses 7 x 3 mm for "
                     f"the board ({M_BOSS:.4f} kg)"},
        ],
        "surfaces": [
            rect("mh_lid_outer", "-y", LID_X, HY[0], LID_Z, SILVER, "DERIVED", SRC_HOUSING,
                 "outer face of the lid between the lips of the groove (82.1 mm wide), flush "
                 "with the housing face as in v2; lengthened 10 mm down (joint mh_lid_foot); "
                 "the bosses, screw heads and washers are not drawn; the controller board "
                 "stands in front of it"),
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


def controller_node(old: dict) -> dict:
    node = copy.deepcopy(old)
    out = {}
    for key, val in node.items():
        out[key] = val
        if key == "view_xy":
            out["at_m"] = [r((MC_X[0] + MC_X[1]) / 2), r((MC_Y[0] + MC_Y[1]) / 2), Z_AXIS]
    for surface in out["surfaces"]:
        if isinstance(surface["z_m"], list):
            surface["z_m"] = [r(MC_Z[0]), r(MC_Z[1])]
        else:
            surface["z_m"] = r(MC_Z[0] if surface["normal"] == "-z" else MC_Z[1])
        if surface["id"] == "mc_ym":
            surface["note"] = (
                "50 x 50 x 27.5 stack on the lid. v3 assembly 2: moved from z 43 to 93 (v2, "
                "position ASSUMED) to z 70.262 to 120.262, centred on the stage axis: the CAD "
                "puts the lid at z 57.5 to 139.8, so at the v2 position the board hung 14.5 mm "
                "below the lid and one of its two mounting holes was over the housing block. "
                "Position still ASSUMED (the CAD part has one mate)")
        if surface["id"] == "mc_yp":
            surface["note"] = ("faces the lid across a 1 mm gap (INPUTS 13.5); the lower board "
                               "is 3 mm off the lid on its standoff bosses and the parts under "
                               "it are 1.85 mm high")
    return out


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


def apply(graph: dict) -> dict:
    """The assembly-1 graph (or one with other assemblies applied) with assembly 2 replaced."""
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
            nodes.append(controller_node(node))
        else:
            nodes.append(node)
    out["nodes"] = nodes

    found = {c["id"] for c in out["conductors"]} & REMOVED_CONDUCTORS
    if found != REMOVED_CONDUCTORS:
        raise ValueError(f"conductors missing: {sorted(REMOVED_CONDUCTORS - found)}")
    out["conductors"] = [c for c in out["conductors"] if c["id"] not in REMOVED_CONDUCTORS]

    fasteners = out.setdefault("fasteners", {})
    for fid, fastener in FASTENERS.items():
        if fid in fasteners:
            raise ValueError(f"fastener {fid} exists already")
        fasteners[fid] = copy.deepcopy(fastener)
    joints = out.setdefault("joints", [])
    taken = {j["id"] for j in joints}
    new_joints = [make() for make in JOINTS]
    for joint in new_joints:
        if joint["id"] in taken:
            raise ValueError(f"joint {joint['id']} exists already")
    joints += new_joints

    bolt_mass = sum(FASTENERS[j["fastener"]]["mass_kg"] * len(j["bolts"]) for j in new_joints)
    total = graph_mass(out)
    out["totals"]["mass_kg"] = round(total, 3)
    out["totals"]["note"] += (
        f". v3 assembly 2: + {M_BOSS:.4f} kg for six bosses on the lid of the motor housing and "
        f"+ {bolt_mass:.4f} kg for the {sum(len(j['bolts']) for j in new_joints)} screws of its "
        "joints (the v2 nodes of this assembly held no lump of fasteners to take them from)")

    # every record that is not of this assembly must be unchanged
    for key in before:
        if key in ("nodes", "conductors", "joints", "fasteners", "totals"):
            continue
        assert out[key] == before[key], key
    assert [n for n in out["nodes"] if n["id"] not in OWNED_NODES] == \
        [n for n in before["nodes"] if n["id"] not in OWNED_NODES]
    assert out["conductors"] == \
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
        "XD-C controller board), applied to the assembly-1 graph by "
        "design/v3_drafts/a2_motor/build_a2.py. The housing is two nodes: motor_housing (the "
        "body) and mh_lid (the lid, which carries the stage and the board). Every screw is a "
        "node: joints mhp_base (2 x M5 at the CAD bores, housing to plate zones plate_y1x2 and "
        "plate_y1x3, bare), mh_stage (4 x M3, the maker's pattern, stator to lid), mh_lid_foot "
        "(4 x M3, lid to the housing block), mh_lid_top (3 x M2, lid to the top wall) and "
        "mc_standoff (2 x M3 at the two holes of the board, board to lid). The v2 conductors "
        "stator_housing, controller_housing, housing_plate_aft and housing_plate_fwd are "
        "replaced by these joints. The controller box is moved up onto the CAD lid. Parent "
        "description: " + graph["description"])
    out = HERE / "v3_a2.json"
    out.write_text(json.dumps(graph, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    print(f"mass {graph_mass(graph):.4f} kg; lid foot {M_FOOT:.4f} kg; bosses {M_BOSS:.4f} kg")
    report(graph)


def report(graph: dict) -> None:
    """Per-joint table: one bolt's branches and the joint total, beside the v2 conductor."""
    v2_base = 2 * series([{"g_w_per_k": 0.6}, {"section_m": [0.0475, 0.042], "length_m": 0.0675}])
    v2 = {"mhp_base": ("housing_plate_aft + housing_plate_fwd", v2_base),
          "mh_stage": ("stator_housing", 1.0),
          "mh_lid_foot": ("none (lid lumped in motor_housing)", None),
          "mh_lid_top": ("none (lid lumped in motor_housing)", None),
          "mc_standoff": ("controller_housing", 0.5)}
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
    chain = 1.0 / (1.0 / totals["mc_standoff"] + 1.0 / lid)
    print(f"controller to housing body: {chain:.4f} W/K   v2 0.5000 W/K")


if __name__ == "__main__":
    main()

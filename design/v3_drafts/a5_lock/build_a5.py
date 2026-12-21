"""v3 assembly 5: the launch lock and the lens blocking plate (shield).

`apply(graph)` takes the assembly-1 graph (design/v3_drafts/a1_plates/v3_a1.json, as a dict) and
returns it with only this assembly replaced or added:

    nodes       launch_lock (kept id, block of the lock), shield (kept id), a5_lock_base (new:
                the foot of the lock on the plate, i.e. the rim of its walls and the rear tab),
                a5_lock_flange (new: the forward flange of the lock, the middle layer of the
                stack under the two forward screws)
    conductors  lock_vis, lock_swir (kept ids, a/b and poses; parts resolved: barrel on the foam
                liner of the saddle); lock_plate and shield_plate removed; new a5_lock_wall,
                a5_lock_flange_web, a5_shield_flange and the contacts on the mounting plate
                a5_base_plate_y1x3 / _y2x3 / _y3x3 and a5_flange_plate_y1x3 / _y2x3 / _y3x3
                (clamped zone of a screw where there is one, in parallel with the area contact
                of the face around it)
    joints      a5_lock_tab (1 x M4, rear tab of the lock into the plate), a5_shield_foot (2 x M4
                through the foot of the blocking plate and the forward flange of the lock into
                the plate); head and thread legs only, the contacts are the conductors above
    fasteners   m4x8_shcs_a5, m4x10_shcs_a5
    materials   a5_liner_foam
    totals      mass_kg raised by the mass of the three screws

Owner, 2026-12-03: the lock stands on the mounting plate with area contact and is bolted with
whatever fits its own holes (5.0 mm in the CAD); the plate holes will be drawn to suit. The CAD
of the lock is under revision: both lenses are modelled in contact with the liner as intended.

It touches nothing else and does not depend on the order in which the transforms of the other
assemblies run. The keyword arguments select the variants of the sensitivity runs; the defaults
are the design values and give v3_a5.json.

Usage (from the repository root):
    python design/v3_drafts/a5_lock/build_a5.py
    python thermal.py fmt design/v3_drafts/a5_lock/v3_a5.json
The script prints the per-joint table that the hand-over quotes.

Every number that is not a v2 value is computed here, so the arithmetic in the notes of the
graph file is the arithmetic that ran. Lengths in metres unless a name ends in _mm. Dimensions
marked CAD were read from the owner's STEP files (lensmount_v7.3, frontplateshield,
kickloads_plate, step_15521, step_23224); the files themselves are not in the repository.
"""

import copy
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# ------------------------------------------------------------------------------ constants
K_AL = 167.0  # W/m/K, 6061 (INPUTS 8.4)
K_A2 = 14.4  # W/m/K, 18-8 stainless (INPUTS 8.4)

# contact conductances per unit area, W/m^2/K: the values of assembly 1 (all ASSUMED)
H_AL_AL = 7000.0  # bare Al on Al inside the clamped zone (3000 / 7000 / 20000)
H_STEEL = 5000.0  # steel on Al or steel under a head or washer (3000 to 10000)
H_THREAD = 5000.0  # loaded thread flanks
# bare Al on Al outside the clamped zones, not clamped: the area contact of the lock on the
# plate (owner, 2026-12-03). research/conduction_network.md 2 gives 200 / 1000 / 3000 W/m2/K
# for a bolted bare face in vacuum as a whole, bolts included; the zones are counted on their
# own here, so the rest of the face takes the low value. Bracket: none / nom / high.
H_AREA = {"none": 0.0, "nom": 200.0, "high": 3000.0}

SRC_BOLT = "research/pc_mount_and_deck.md 3"
SRC_AREA = "research/conduction_network.md 2"
SRC_CAD = "INPUTS 13.2"
SILVER = "silver_teflon_10mil"

# M4 (ISO 4762, A2-70) through the 5.0 mm holes of the CAD lock into a locking helical insert
# in the 4.762 mm plate, 1 d = 4 mm long (1.5 d = 6 mm does not fit the plate)
M4_D = 0.004
M4_AS = 8.78e-6  # stress area
ZONE_D = 0.010  # clamped contact zone, 2.5 d (research/pc_mount_and_deck.md 3)
HOLE = 0.005  # holes of the lock tabs and of the foot of the blocking plate (CAD)
ENGAGE = 0.004  # 1 d insert
A_ZONE = math.pi / 4 * (ZONE_D**2 - HOLE**2)
A_ZONE_DISC = math.pi / 4 * ZONE_D**2  # what one zone takes out of the area contact
G_ZONE = H_AL_AL * A_ZONE
A_THREAD = math.pi * 0.003545 * ENGAGE  # cylinder at the pitch diameter of the screw
A_INSERT = math.pi * 0.0049 * ENGAGE  # cylinder at the pitch diameter of the insert
A_HEAD = math.pi / 4 * (0.007**2 - 0.0043**2)  # socket head 7 on the washer bore 4.3
A_SEAT = math.pi / 4 * (0.009**2 - HOLE**2)  # washer 9 on the part around the 5.0 hole
A_WASHER = math.pi / 4 * (0.009**2 - 0.0043**2)  # ISO 7089 washer 9 / 4.3 x 0.8
T_WASHER = 0.0008

# mounting plate (assembly 1, frozen)
T_PLATE = 0.004762
Z_TOP = 0.004762
PX = [-0.1143, -0.0381, 0.0381, 0.1143]  # zone lines of assembly 1 (copied, not edited)
PY = [-0.127, -0.047263, 0.0254, 0.1016, 0.1778, 0.254]

# launch lock (CAD lensmount_v7.3 at the v2 position: half turn, block x 62.7 to 94.1)
LOCK_X = (0.0627, 0.0941)
LOCK_Y_UNCUT = (-0.0507, 0.0481)  # the 98.8 mm CAD block; v2 draws it cut back to -46.263
T_SHELL = 0.003  # walls, tabs and flange of the CAD part
FLANGE_W = 0.015  # forward flange 98.8 x 15 x 3 with two holes
PERIMETER = 0.2516  # wall section of v2: 251.6 mm around the block
L_WALL = 0.033  # block centre to base, as v2
TAB_BODY_W = 0.0288  # rear tab, straight width (38.8 at the root with its fillets)
TAB_L = 0.01427  # rear tab, from the rear wall to its end (CAD)
BOLT_REAR = (0.05593, -0.0013)  # rear tab hole: 6.77 mm behind the block, mid length
BOLT_FWD = [(0.1016, -0.0407), (0.1016, 0.0381)]  # flange holes: 7.5 mm ahead, pitch 78.8
D_REAR = 0.00677
D_FWD = 0.0075
CORNER = 0.005**2 * (1 - math.pi / 4)  # what one r 5 corner of the flange takes off

# faces of the lock that stand on the mounting plate (CAD, one plane): (x span, y span)
RIM_OUT = (LOCK_X, LOCK_Y_UNCUT)  # the block; its walls are 3 mm, the inside is hollow
RIM_IN = ((LOCK_X[0] + T_SHELL, LOCK_X[1] - T_SHELL),
          (LOCK_Y_UNCUT[0] + T_SHELL, LOCK_Y_UNCUT[1] - T_SHELL))
TAB_FACE = ((LOCK_X[0] - TAB_L, LOCK_X[0]),
            (BOLT_REAR[1] - TAB_BODY_W / 2, BOLT_REAR[1] + TAB_BODY_W / 2))
FLANGE_FACE = ((LOCK_X[1], LOCK_X[1] + FLANGE_W), LOCK_Y_UNCUT)

# saddles and liner (CAD lensmount_v7.3, body "FoamPadding") and the lens sections on them
T_LINER = 0.004
VIS_R = 0.021  # liner bore; the 42 mm section of the Edmund 15-521
VIS_ARC_DEG = 108.5  # between the end vertices of the r 21 face
VIS_LEN = 0.0269  # exposed r 21 section inside the 29.4 mm liner
SWIR_R = 0.018  # liner bore; the 35.8 mm barrel of the Edmund 23-224
SWIR_ARC_DEG = 99.3
SWIR_LEN = 0.0153  # barrel length at r 17.9 over the liner (two lands)

# pad bracket: foam conductivity W/m/K, liner thickness m, share of the arc in contact,
# h barrel-to-liner W/m2/K
PADS = {
    "low": (0.03, 0.004, 0.5, 30.0),
    "nom": (0.06, 0.004, 1.0, 100.0),
    "high": (0.25, 0.003, 1.0, 500.0),
}
H_BOND = 1000.0  # liner bonded into its pocket (adhesive), ASSUMED

# lens blocking plate (CAD frontplateshield): 98.8 wide, 96 high, 2 thick, foot 20 deep
T_SHIELD = 0.002
SHIELD_W = 0.0988
SHIELD_H = 0.096
FOOT_CAD = 0.020
FOOT = 0.0175  # trimmed 2.5 mm to clear the lock block
D_FOOT = 0.010  # foot holes: 10 mm from the inner face of the plate
SHIELD_X = 0.1126  # mid-plane: holes at x 101.6, inner face 10 mm ahead, 2 mm plate
SHIELD_Y = LOCK_Y_UNCUT
SHIELD_Z0 = Z_TOP + T_SHELL  # the foot lies on the forward flange of the lock
SHIELD_SHAPES = {  # (x, y span, z span) of the two drawn faces
    "cad": (SHIELD_X, SHIELD_Y, (SHIELD_Z0, SHIELD_Z0 + SHIELD_H)),
    "tall": (SHIELD_X, SHIELD_Y, (SHIELD_Z0, 0.1205)),
    "v2": (0.1123, (-0.0529, 0.0459), (0.0457, 0.1411)),
}

MASS_M4X8 = 0.0015
MASS_M4X10 = 0.0017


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


def gpart(what, g, tag, note, src=None, count=None):
    part = {"what": what, "g_w_per_k": g6(g)}
    if count:
        part["count"] = count
    part["tag"] = tag
    if src:
        part["src"] = src
    part["note"] = note
    return part


def bar(what, material, w, t, length, tag, note, count=None):
    part = {"what": what, "material": material, "section_m": [r(w), r(t)], "length_m": r(length)}
    if count:
        part["count"] = count
    part["tag"] = tag
    part["note"] = note
    return part


def series(parts, materials) -> float:
    """Conductance of parts in series."""
    total = 0.0
    for p in parts:
        if "g_w_per_k" in p:
            g = p["g_w_per_k"]
        else:
            k = materials[p["material"]]["k_w_per_m_k"]
            g = k * p["section_m"][0] * p["section_m"][1] / p["length_m"]
        total += 1.0 / (g * p.get("count", 1))
    return 1.0 / total


def index_of(lines, v):
    for n in range(len(lines) - 1):
        if lines[n] < v < lines[n + 1]:
            return n + 1
    raise ValueError(f"{v} is on a zone line or outside {lines}")


def plate_zone_at(x, y):
    return f"plate_y{index_of(PY, y)}x{index_of(PX, x)}"


def rect(sid, normal, x, y, z, finish, tag, src, note):
    out = {"id": sid, "normal": normal}
    for key, val in (("x_m", x), ("y_m", y), ("z_m", z)):
        out[key] = [r(val[0]), r(val[1])] if isinstance(val, (list, tuple)) else r(val)
    out.update({"finish": finish, "tag": tag, "src": src, "note": note})
    return out


# ---------------------------------------------------------------------------- joint parts
def circle_to_line(thick: float, dist: float) -> float:
    """Sheet conductance from a straight isothermal line to a 10 mm zone `dist` away."""
    return K_AL * thick * 2 * math.pi / math.acosh(dist / (ZONE_D / 2))


def face_area(face) -> float:
    xs, ys = face
    return (xs[1] - xs[0]) * (ys[1] - ys[0])


def face_in_row(face, row: int) -> float:
    """Area of a face (x span, y span) of the lock inside plate row `row` of column x3."""
    xs, ys = face
    if not (PX[2] <= xs[0] and xs[1] <= PX[3]):
        raise ValueError("the lock is not inside plate column x3")
    return (xs[1] - xs[0]) * max(0.0, min(ys[1], PY[row]) - max(ys[0], PY[row - 1]))


def base_areas() -> dict:
    """Per plate row: (rim of the walls, rear tab less its clamped zone), m2, not clamped."""
    out = {}
    for row in range(1, len(PY)):
        rim = face_in_row(RIM_OUT, row) - face_in_row(RIM_IN, row)
        tab = face_in_row(TAB_FACE, row)
        if tab:
            if abs(tab - face_area(TAB_FACE)) > 1e-12:
                raise ValueError("the rear tab lies on a zone line")
            tab -= A_ZONE_DISC
        if rim or tab:
            out[row] = (rim, tab)
    return out


def flange_areas() -> dict:
    """Per plate row: face of the forward flange less corners and clamped zones, m2."""
    rows = [row for row in range(1, len(PY)) if face_in_row(FLANGE_FACE, row) > 0]
    out = {}
    for row in rows:
        face = face_in_row(FLANGE_FACE, row)
        if row == rows[0]:
            face -= CORNER
        if row == rows[-1]:
            face -= CORNER
        face -= A_ZONE_DISC * sum(1 for _, y in BOLT_FWD if index_of(PY, y) == row)
        out[row] = face
    return out


def zone_part(what):
    """The clamped faying zone of one M4 screw, bare."""
    return gpart(what, G_ZONE, "ASSUMED",
                 f"h {H_AL_AL:g} W/m2/K (ASSUMED; 3000 / 7000 / 20000 in the research note) x "
                 f"{mm2(A_ZONE)} mm2 (annulus 10 mm = 2.5 d outside, the 5.0 mm hole of the CAD "
                 "part inside); 2.0 N m and nut factor 0.2 give 2.5 kN and 42 MPa in the zone "
                 "(ASSUMED). Faying faces bare or conversion coated", SRC_BOLT)


def plate_constriction(pitch, sides, why):
    a = ZONE_D / 2
    g = sides * math.pi * K_AL * T_PLATE / math.log(1.0 / math.sin(math.pi * a / pitch))
    return gpart("constriction in the mounting plate", g, "DERIVED",
                 "in-plane constriction in the 4.762 mm plate from the 10 mm zone into a strip "
                 f"one bolt share wide: G = {'2 ' if sides == 2 else ''}pi k t / ln(1 / sin(pi a "
                 f"/ p)), a 5 mm, p {mm(pitch)} mm ({why})")


def half_flange_part():
    g = K_AL * A_ZONE / (T_SHELL / 2)
    return gpart("forward flange of the lock under the zone, half of its 3 mm thickness", g,
                 "DERIVED", f"k A / L: 167 W/m/K x {mm2(A_ZONE)} mm2 / 1.5 mm")


def head_leg(shank_half, seat):
    return [
        gpart(f"contact, washer on {seat}", H_STEEL * A_SEAT, "ASSUMED",
              f"h {H_STEEL:g} W/m2/K (ASSUMED; 3000 to 10000) x {mm2(A_SEAT)} mm2 (washer 9 mm "
              "around the 5.0 mm hole)", SRC_BOLT),
        gpart("18-8 flat washer 9 / 4.3 x 0.8 (ISO 7089), through the thickness",
              K_A2 * A_WASHER / T_WASHER, "DERIVED",
              f"k A / t: 14.4 W/m/K x {mm2(A_WASHER)} mm2 / 0.8 mm"),
        gpart("contact, socket head on the washer", H_STEEL * A_HEAD, "ASSUMED",
              f"h {H_STEEL:g} W/m2/K (ASSUMED) x {mm2(A_HEAD)} mm2 (annulus 7 / 4.3)", SRC_BOLT),
        gpart("M4 shank, head to bolt node", K_A2 * M4_AS / shank_half, "DERIVED",
              f"k A / L: 14.4 W/m/K x 8.78 mm2 (M4 stress area) / {mm(shank_half)} mm (half of "
              "the conduction length from under the head to the middle of the engagement)"),
    ]


def thread_leg(shank_half):
    return [
        gpart("M4 shank, bolt node to the middle of the thread engagement",
              K_A2 * M4_AS / shank_half, "DERIVED",
              f"k A / L: 14.4 W/m/K x 8.78 mm2 / {mm(shank_half)} mm (the other half)"),
        gpart("thread contact, screw to helical insert", H_THREAD * A_THREAD, "ASSUMED",
              f"h {H_THREAD:g} W/m2/K (ASSUMED, loaded flanks) x {mm2(A_THREAD)} mm2 (cylinder at "
              "the 3.545 mm pitch diameter over the 4 mm = 1 d engagement)"),
        gpart("thread contact, helical insert (18-8, locking) to the mounting plate",
              H_THREAD * A_INSERT, "ASSUMED",
              f"h {H_THREAD:g} W/m2/K (ASSUMED) x {mm2(A_INSERT)} mm2 (cylinder at the 4.9 mm "
              "pitch diameter of the insert over 4 mm); the wire of the insert itself is "
              "neglected"),
    ]


# ------------------------------------------------------------------------- lock to lenses
def pad_parts(lens, radius, arc_deg, length, level):
    """Series parts of one lens barrel resting in its saddle (stowed pose only)."""
    k, thick, share, h_pad = PADS[level]
    arc = math.radians(arc_deg) * share
    a_in = radius * arc * length
    a_mid = (radius + T_LINER / 2) * arc * length
    a_out = (radius + T_LINER) * arc * length
    span = f"{arc_deg:g} deg" if share == 1.0 else f"{share:g} x {arc_deg:g} deg"
    level_text = {
        "low": "LOW end of the bracket (sensitivity, not the design value): an open-cell foam "
               "without its gas in vacuum, the barrel bedded on half of the arc, light touch",
        "nom": "design value: a microcellular urethane or silicone foam (0.05 to 0.09 W/m/K in "
               "air), full arc in contact, light preload from the stage",
        "high": "HIGH end of the bracket (sensitivity, not the design value): a solid "
                "elastomer pad in place of the foam (or the foam crushed solid), compressed "
                "from 4 to 3 mm",
    }[level]
    return [
        gpart(f"contact, {lens} (black anodize) on the liner bore", h_pad * a_in, "ASSUMED",
              f"h {h_pad:g} W/m2/K (ASSUMED; 30 / 100 / 500: a compliant liner under the light "
              f"load of the stowed head) x {mm2(a_in)} mm2 = r {mm(radius)} mm x {span} x "
              f"{mm(length)} mm of barrel on the liner. Preload is not defined: the stage "
              "holds the head in the saddles, no clamp is in the CAD"),
        bar(f"liner of the saddle (CAD body FoamPadding), {mm(thick)} mm through the thickness",
            "a5_liner_foam", (radius + T_LINER / 2) * arc, length, thick, "ASSUMED",
            f"k A / t with A = {mm2(a_mid)} mm2 at the mean radius {mm(radius + T_LINER / 2)} "
            f"mm ({span} x {mm(length)} mm). This is the {level_text}. Bracket of k: 0.03 / "
            "0.06 / 0.25 W/m/K (material a5_liner_foam)"),
        gpart("bond, liner in its pocket of the saddle block", H_BOND * a_out, "ASSUMED",
              f"h {H_BOND:g} W/m2/K (ASSUMED, adhesive bond) x {mm2(a_out)} mm2 at r "
              f"{mm(radius + T_LINER)} mm; the aluminium of the block behind it (above 10 W/K) "
              "is neglected"),
    ]


def pad_conductor(cid, a, lens, radius, arc_deg, length, level, v2_parts):
    notes = {
        "lock_vis": "v3 assembly 5: the barrel of the visible lens rests in the r 21 saddle of "
                    "the launch lock when stowed (owner, INPUTS 13.3); the conductor exists "
                    "only in pose stowed, as in v2. Resolved from the CAD of the lock: the "
                    "liner is a 4 mm body named FoamPadding, bore r 21 over an arc of 108.5 deg, "
                    "29.4 mm long; the 42 mm section of the lens (28.7 mm long, 26.9 mm of it "
                    "not under the 50 mm hood) lies in it. v2 had 0.05 W/K for a solid liner of "
                    "0.25 W/m/K. The saddles of the CAD do not line up with the stowed lenses "
                    "(see lock_swir): CAD under revision (owner, 2026-12-03), contact modelled "
                    "as intended",
        "lock_swir": "v3 assembly 5: the barrel of the SWIR lens rests in the r 18 saddle of "
                     "the launch lock when stowed; pose stowed only, as in v2. From the CAD: "
                     "liner 4 mm, bore r 18 over 99.3 deg; the front 16.8 mm of the 35.8 mm "
                     "barrel are over the liner (15.3 mm of lands). v2 had 0.03 W/K. In the CAD "
                     "the two saddle axes are 45.8 mm apart and the lens axes 40.2 mm, and the "
                     "saddles are 11.7 mm below the lens axes: CAD under revision (owner, "
                     "2026-12-03), contact modelled as intended, both lenses seated in the liner",
    }
    if level == "v2":
        parts = copy.deepcopy(v2_parts)
    elif level == "open":
        parts = [gpart("SENSITIVITY: no contact (barrel clear of the liner)", 1e-6, "ASSUMED",
                       "lower bound of the bracket only; the owner's lock holds both lenses")]
    else:
        parts = pad_parts(lens, radius, arc_deg, length, level)
    return {"id": cid, "a": a, "b": "launch_lock", "poses": ["stowed"], "note": notes[cid],
            "parts": parts}


# --------------------------------------------------------------------------------- nodes
def base_kg() -> float:
    """Mass of node a5_lock_base: the bottom 3 mm of the walls and the rear tab."""
    face = face_area(RIM_OUT) - face_area(RIM_IN) + face_area(TAB_FACE) - math.pi / 4 * HOLE**2
    return face * T_SHELL * 2700.0


def lock_node(old):
    node = copy.deepcopy(old)
    flange_kg = SHIELD_W * FLANGE_W * T_SHELL * 2700.0
    node["at_m"] = [r((LOCK_X[0] + LOCK_X[1]) / 2), 0.0009185, 0.038381]
    node["mass"] = [{
        "what": "saddle block and 3 mm walls: the v2 lock (0.23 kg) less its forward flange "
                "and its foot",
        "material": "al6061", "mass_kg": r(0.23 - flange_kg - base_kg(), 6), "tag": "ASSUMED",
        "src": SRC_CAD,
        "note": "v2: CAD volume about 85 cm3 taken as aluminium. v3 assembly 5: "
                f"{flange_kg * 1000:.1f} g of it is now the node a5_lock_flange and "
                f"{base_kg() * 1000:.1f} g the node a5_lock_base. CAD: outer "
                "block 31.4 x 98.8 x 72, hollow from below (cavity 25.4 x 92.8 x 48, walls 3 "
                "mm), top 24 mm solid less the saddle pocket. One node: the walls conduct "
                "about 3.8 W/K from the saddles to the base, the liner 0.02 W/K. The 4 mm "
                "foam liner (about 12 cm3, a few grams) is not counted"}]
    return node


def base_node():
    return {
        "id": "a5_lock_base", "label": "Launch lock, foot on the mounting plate",
        "group": "structure", "view_xy": [8, 8],
        "at_m": [r((LOCK_X[0] + LOCK_X[1]) / 2), r((LOCK_Y_UNCUT[0] + LOCK_Y_UNCUT[1]) / 2),
                 r(Z_TOP + T_SHELL / 2)],
        "mass": [{"what": "bottom 3 mm of the walls (rim 745 mm2) and the rear tab 28.8 x 14.27 "
                          "x 3 with its hole", "material": "al6061", "mass_kg": r(base_kg(), 6),
                  "tag": "DERIVED", "src": SRC_CAD,
                  "note": "CAD lensmount_v7.3; taken out of the 0.23 kg of the v2 lock. A node "
                          "of its own so that the walls of the block (conductor a5_lock_wall) "
                          "are counted once ahead of the three ways into the plate: the rim, "
                          "the rear tab and the forward flange. The block is hollow from "
                          "below, so only the rim of its 3 mm walls stands on the plate. No "
                          "surface: the faces of the lock are on node launch_lock"}],
        "surfaces": [],
    }


def flange_node():
    return {
        "id": "a5_lock_flange", "label": "Launch lock, forward flange under the blocking plate",
        "group": "structure", "view_xy": [9, 7],
        "at_m": [0.1016, r((LOCK_Y_UNCUT[0] + LOCK_Y_UNCUT[1]) / 2), r(Z_TOP + T_SHELL / 2)],
        "mass": [{"what": "flange 98.8 x 15 x 3 with the two forward holes", "material": "al6061",
                  "size_m": [SHIELD_W, FLANGE_W, T_SHELL], "tag": "DERIVED", "src": SRC_CAD,
                  "note": "CAD lensmount_v7.3; taken out of the 0.23 kg of the v2 lock. A node "
                          "of its own because it is the middle layer of the stack under the "
                          "two forward screws (foot of the blocking plate, this flange, "
                          "mounting plate): heat between the blocking plate and the mounting "
                          "plate crosses 3 mm of flange and does not pass the lock block. No "
                          "surface: it lies under the foot of the blocking plate"}],
        "surfaces": [],
    }


def shield_node(old, shape):
    node = copy.deepcopy(old)
    x, ys, zs = SHIELD_SHAPES[shape]
    node["at_m"] = [r(x), r((ys[0] + ys[1]) / 2), r((zs[0] + zs[1]) / 2)]
    plate_kg = SHIELD_W * SHIELD_H * T_SHIELD * 2700.0
    if shape == "cad":
        node["mass"] = [
            {"what": "plate 98.8 x 96 x 2", "material": "al6061",
             "size_m": [SHIELD_W, SHIELD_H, T_SHIELD], "tag": "DERIVED", "src": SRC_CAD,
             "note": "CAD frontplateshield: 98.8 wide, 96.0 high over all, 2.0 thick (v2 wrote "
                     "98.8 x 95.4 x 2)"},
            {"what": "foot 98.8 x 17.5 x 2 at the bottom edge, with two holes 78.8 mm apart",
             "material": "al6061", "mass_kg": r(0.061 - plate_kg, 6), "tag": "DERIVED",
             "src": SRC_CAD,
             "note": "rest of the CAD mass 0.061 kg (v2 value, kept). CAD foot 20 mm; trimmed "
                     "2.5 mm here because it would run into the lock block (ASSUMED)"},
        ]
        why = ("v3 assembly 5: the CAD part standing on the forward flange of the launch lock. "
               "Position from the hole patterns: the foot has two 5 mm holes 78.8 mm apart, 10 "
               "mm from the inner face, the same pitch as the two forward holes of the lock "
               "(x 101.6), and the part is as wide as the lock (98.8). So the plate spans x "
               "111.6 to 113.6 (v2 drew 112.3, ASSUMED), y -50.7 to 48.1, and from z 7.762 "
               "(top of the 3 mm flange) to 103.762. It does NOT cover the stowed lens fronts "
               "to their top (drawn discs reach z 115.0 and 111.0), and in the operating pose "
               "it shades the lens barrels from the ram side less than the v2 drawing did: "
               "question for the owner. v2 drew it floating, z 45.7 to 141.1")
    else:
        node["mass"] = [{"what": "plate and foot", "material": "al6061", "mass_kg": 0.061,
                         "tag": "DERIVED", "src": SRC_CAD,
                         "note": "SENSITIVITY variant of the drawn extent; CAD mass kept"}]
        why = f"SENSITIVITY variant '{shape}' of the drawn extent; not the design value"
    node["surfaces"] = [
        rect("shield_inner", "-x", x, ys, zs, SILVER, "ASSUMED", SRC_CAD,
             why + ". Faces the stowed lens fronts"),
        rect("shield_outer", "+x", x, ys, zs, SILVER, "ASSUMED", SRC_CAD,
             "thin plate: two faces in one plane (the mid-plane of the 2 mm plate); edges and "
             "foot not drawn, as in v2"),
    ]
    return node


# ----------------------------------------------------------------- conductors and joints
AREA_WHY = ("Area contact (owner, 2026-12-03: the lock stands on the plate with area contact "
            "and bolted contact): bare Al on Al, not clamped, in vacuum. The research note "
            "gives 200 / 1000 / 3000 W/m2/K for a bolted bare face as a whole, bolts included; "
            "here the clamped zones are counted on their own at 7000 W/m2/K, so the rest of "
            "the face takes the low value, 200 (ASSUMED). Check on the whole lock: three "
            f"zones 3 x {G_ZONE:.3f} W/K plus 200 W/m2/K on the other "
            "{rest:.0f} mm2 = {total:.2f} W/K of contact, between the two whole-joint values "
            "of the note, 3 bolts x 0.4 = 1.2 W/K and 1000 W/m2/K x {full:.0f} mm2 = "
            "{byarea:.2f} W/K. Bracket: 0 (faces apart outside the zones, the convention of "
            "assembly 1) / 200 / 3000 W/m2/K. Spreading in the plate under the face is "
            "neglected. The footprint is the CAD block, y -50.7 to 48.1 mm (the drawn faces "
            "of the lock stay v2's, cut back to y -46.3); the silver Teflon tape is cut away "
            "under the whole footprint")


def area_why() -> str:
    rest = sum(sum(v) for v in base_areas().values()) + sum(flange_areas().values())
    full = (face_area(RIM_OUT) - face_area(RIM_IN) + face_area(TAB_FACE)
            + face_area(FLANGE_FACE) - 2 * CORNER)
    return AREA_WHY.format(rest=rest * 1e6, total=3 * G_ZONE + 200.0 * rest, full=full * 1e6,
                           byarea=1000.0 * full)


def contact_parts(clamped, count, area, area_text, level, first):
    """Parts of one contact conductor: `count` clamped chains in parallel with an area.

    The parts of a conductor are in series, so two parallel paths become one part whose note
    holds the sum. `clamped` is a list of series parts or None; `area` in m2.
    """
    h = H_AREA[level]
    g_area = h * area
    area_note = (f"h {h:g} W/m2/K (ASSUMED; bracket 0 / 200 / 3000) x {mm2(area)} mm2 "
                 f"({area_text}), not clamped. " + (area_why() if first else
                                                    "Why 200: see a5_base_plate_y2x3"))
    if clamped is None:
        return [gpart("area contact, bare Al on Al", g_area, "ASSUMED", area_note, SRC_AREA)]
    if g_area == 0.0:
        return [dict(p, count=count) if count > 1 else p for p in clamped]
    g_chain = 1.0 / sum(1.0 / p["g_w_per_k"] for p in clamped)
    chain = "; ".join(f"{p['what']} {p['g_w_per_k']:.4g} W/K ({p['note']})" for p in clamped)
    n = f"{count} x " if count > 1 else ""
    return [gpart(
        "clamped zone of the screw in parallel with the area contact around it",
        count * g_chain + g_area, "ASSUMED",
        f"sum of two parallel paths, {n}{g_chain:.4f} + {g_area:.4f} W/K. (1) Clamped zone, "
        f"parts in series: {chain}. (2) Area contact: " + area_note, SRC_BOLT)]


def structure(area):
    """Written conductors and joints of the lock, its flange and the blocking plate."""
    a_base, a_flange = base_areas(), flange_areas()
    a_foot = sum(a_flange.values())  # the foot of the blocking plate covers the flange
    foot_chain = [
        gpart("foot, bend line to the clamped zone", circle_to_line(T_SHIELD, D_FOOT),
              "DERIVED", "G = k t 2 pi / acosh(d / a) = 167 x 0.002 x 2 pi / acosh(10 / 5); "
              "the hole is 10 mm from the inner face of the plate (CAD)"),
        zone_part("bare Al-Al contact, foot on the flange, in the clamped zone"),
        half_flange_part(),
    ]
    conductors = [
        {"id": "a5_lock_wall", "a": "launch_lock", "b": "a5_lock_base",
         "note": "v3 assembly 5: the block of the lock down to its foot on the plate (one "
                 "machined part). Counted once for the rear tab, the rim and the forward "
                 "flange together",
         "parts": [bar("3 mm shell of the block, centre to base", "al6061", PERIMETER, T_SHELL,
                       L_WALL, "DERIVED",
                       "k t w / L of the 3 mm shell: the wall section of v2 (251.6 mm around "
                       "the block) over 33 mm, block centre to base (as v2)")]},
        {"id": "a5_lock_flange_web", "a": "a5_lock_base", "b": "a5_lock_flange",
         "note": "v3 assembly 5: the foot of the lock to its forward flange (one machined "
                 "part), across the line of the forward wall",
         "parts": [gpart("flange, wall line to the clamped zone of a forward screw",
                         circle_to_line(T_SHELL, D_FWD), "DERIVED",
                         "sheet conduction from a straight line to a circle: G = k t 2 pi / "
                         "acosh(d / a) = 167 x 0.003 x 2 pi / acosh(7.5 / 5); d from the wall "
                         "to the hole, a the zone radius; two zones in parallel. The strip to "
                         "the middle of the flange (k t w / L = 167 x 0.003 x 0.0988 / 0.0075 "
                         "= 6.6 W/K), which feeds the area contact, is as large", count=2)]},
        {"id": "a5_shield_flange", "a": "shield", "b": "a5_lock_flange",
         "note": "v3 assembly 5: the foot of the blocking plate on the forward flange of the "
                 "lock, clamped by the two screws of joint a5_shield_foot and lying on it "
                 "over the width of the flange (the same bare Al-Al area contact as under "
                 "the lock). Written as a conductor because this stack has three layers. No "
                 "isolator: the plate should follow the mounting plate, which is warmer "
                 "than the sky it hides",
         "parts": [
             bar("blocking plate, centre to the bend, one screw share wide", "al6061",
                 SHIELD_W / 2, T_SHIELD, SHIELD_H / 2, "DERIVED",
                 "k t w / L: 49.4 mm (98.8 / 2) x 2 mm over 48 mm (half of the 96 mm height)",
                 count=2),
             *contact_parts(foot_chain, 2, a_foot, "foot on the 98.8 x 15 mm flange less its "
                            "two r 5 corners and the two zones", area, False),
         ]},
    ]
    rear_chain = [
        gpart("rim, convergence into the root of the rear tab",
              math.pi * K_AL * T_SHELL / math.log(1.0 / math.sin(
                  math.pi * (TAB_BODY_W / 2) / PERIMETER)), "DERIVED",
              "strip constriction in the 3 mm wall: G = pi k t / ln(1 / sin(pi a / p)), a "
              "14.4 mm (half of the straight width of the tab), p 251.6 mm (one tab on the "
              "perimeter)"),
        gpart("tab, wall line to the clamped zone", circle_to_line(T_SHELL, D_REAR), "DERIVED",
              "G = k t 2 pi / acosh(d / a) = 167 x 0.003 x 2 pi / acosh(6.77 / 5)"),
        zone_part("contact, tab on the mounting plate, in the clamped zone"),
        plate_constriction(0.0762, 2, "the 76.2 mm width of the plate zone; both sides"),
    ]
    rear_row = index_of(PY, BOLT_REAR[1])
    for row, (rim, tab) in a_base.items():
        zone = f"plate_y{row}x3"
        text = f"rim of the 3 mm walls {mm2(rim)} mm2"
        if tab:
            text += f" + rear tab 28.8 x 14.27 mm less its zone {mm2(tab)} mm2"
        conductors.append({
            "id": f"a5_base_{zone}", "a": "a5_lock_base", "b": zone,
            "note": "v3 assembly 5: the foot of the launch lock on the mounting plate, the "
                    f"part of it over plate row y{row}"
                    + (": the rear tab with its screw at x "
                       f"{mm(BOLT_REAR[0])}, y {mm(BOLT_REAR[1])} (joint a5_lock_tab) and the "
                       "rim of the walls. The contact of that screw is written here and not in "
                       "the joint, so that it stands beside the area contact of the same pair"
                       if row == rear_row else ": rim of the walls, area contact only"),
            "parts": contact_parts(rear_chain if row == rear_row else None, 1, rim + tab, text,
                                   area, row == rear_row)})
    fwd_rows = {index_of(PY, y): (x, y) for x, y in BOLT_FWD}
    for row, face in a_flange.items():
        zone = f"plate_y{row}x3"
        chain = None
        note = ("v3 assembly 5: the forward flange of the lock on the mounting plate, the part "
                f"of it over plate row y{row}")
        if row in fwd_rows:
            x, y = fwd_rows[row]
            chain = [
                half_flange_part(),
                zone_part("contact, flange on the mounting plate, in the clamped zone"),
                plate_constriction(0.0788, 1, "the pitch of the two screws; one side only: "
                                   "the screw line is 12.7 mm from the plate edge"),
            ]
            note += f": the screw at x {mm(x)}, y {mm(y)} (joint a5_shield_foot) and the face"
        else:
            note += ": area contact only"
        conductors.append({"id": f"a5_flange_{zone}", "a": "a5_lock_flange", "b": zone,
                           "note": note,
                           "parts": contact_parts(chain, 1, face, "flange face 15 mm wide over "
                                                  "this row, less a corner or a zone where "
                                                  "there is one", area, False)})
    conductors = [c for c in conductors
                  if not (len(c["parts"]) == 1 and c["parts"][0].get("g_w_per_k") == 0.0)]

    common = ("ISO 4762 socket head, A2-70 (18-8), with an ISO 7089 flat washer 9 / 4.3 x 0.8, "
              "from above through the 5.0 mm hole of the CAD part into a locking helical "
              "insert in the 4.762 mm mounting plate. Screw size from the holes of the lock "
              "(owner, 2026-12-03): M4 is the metric screw that passes 5.0 mm; the hole is "
              "0.2 mm wider than the coarse series of ISO 273 (4.8 mm), M5 does not pass "
              "(5.3 mm fine). An inch #10 would be a close fit (4.98 mm): question for the "
              "owner. Thread in the plate, ASSUMED: a 1 d insert (4 mm) instead of the 1.5 d "
              "of the owner's rule, because 6 mm does not fit 4.762 mm; the other ways are a "
              "local boss under the plate (the 1.6 mm gap leaves 0.36 mm) or a through bolt "
              "with a nut let into the plate bottom. The screw ends 0.56 mm above the plate "
              "bottom. The plate holes are drawn to suit the lock (owner): the CAD plate has "
              "3.45 mm holes at (101.6, +/-38.1), one under a forward screw and one 2.6 mm "
              "from the other. The carrier deck has holes at the same two places; assembly 1 "
              "leaves them without deck bolts. Strength under kick and launch loads not "
              "analysed. ")
    half_rear = (T_WASHER + T_SHELL + ENGAGE / 2) / 2
    half_fwd = (T_WASHER + T_SHIELD + T_SHELL + ENGAGE / 2) / 2
    joints = [
        {"id": "a5_lock_tab", "fastener": "m4x8_shcs_a5", "tag": "ASSUMED",
         "note": "Rear tab of the launch lock on the mounting plate: 1 x M4 x 8, " + common
                 + "Bare joint, no isolator: the owner's lock stands on the plate. In the cold "
                 "stowed cases the plate under the lock is colder than the SWIR lens, so the "
                 "lock cannot warm the lens; the liner of the saddle is the isolation. The "
                 "contact under the tab is in conductor a5_base_plate_y2x3, so this joint has "
                 "no contact list",
         "head": head_leg(half_rear, "the rear tab of the lock"),
         "thread": thread_leg(half_rear),
         "bolts": [{"at_m": [BOLT_REAR[0], BOLT_REAR[1], Z_TOP], "a": "a5_lock_base",
                    "b": plate_zone_at(*BOLT_REAR)}]},
        {"id": "a5_shield_foot", "fastener": "m4x10_shcs_a5", "tag": "ASSUMED",
         "note": "Foot of the blocking plate and forward flange of the launch lock on the "
                 "mounting plate: 2 x M4 x 10 through both, " + common + "Stack under the "
                 "head: washer, foot 2 mm, flange 3 mm, plate. The head bears on the foot "
                 "(node shield), the thread is in the plate zone; the two interfaces are the "
                 "conductors a5_shield_flange and a5_flange_plate_y2x3 / _y3x3, so this joint "
                 "has no contact list. Sharing the screws is the reading of the CAD (equal "
                 "hole pitch 78.8 mm, equal hole size 5.0 mm and equal width 98.8 mm of the "
                 "two parts): ASSUMED",
         "head": head_leg(half_fwd, "the foot of the blocking plate"),
         "thread": thread_leg(half_fwd),
         "bolts": [{"at_m": [x, y, Z_TOP], "a": "shield", "b": plate_zone_at(x, y)}
                   for x, y in BOLT_FWD]},
    ]
    return conductors, joints


FASTENERS = {
    "m4x8_shcs_a5": {"material": "a2_70", "mass_kg": MASS_M4X8, "tag": "ASSUMED",
                     "note": "M4 x 8 socket head ISO 4762, A2-70, with one flat washer; about "
                             "1.5 g (on the scale of the M4 screws of assembly 1)"},
    "m4x10_shcs_a5": {"material": "a2_70", "mass_kg": MASS_M4X10, "tag": "ASSUMED",
                      "note": "M4 x 10 socket head ISO 4762, A2-70, with one flat washer; about "
                              "1.7 g"},
}


# --------------------------------------------------------------------------------- apply
def apply(graph: dict, pad: str = "nom", shield: str = "cad", lock_joint: str = "bare",
          area: str = "nom") -> dict:
    """Return the graph with assembly 5 replaced. Defaults are the design values.

    pad: 'nom', 'low', 'high' (bracket of the liner), 'v2' (the v2 parts), 'open' (no contact).
    shield: 'cad' (bolted CAD part), 'tall' (to z 120.5), 'v2' (the v2 drawing).
    lock_joint: 'bare' only. The G10-washer variant of the first draft is gone: the owner's
        lock stands on the plate with area contact (2026-12-03).
    area: 'nom', 'none', 'high' (bracket of the area contact outside the clamped zones).
    """
    if lock_joint != "bare":
        raise ValueError("lock_joint: only 'bare' (the lock stands on the plate, owner)")
    if area not in H_AREA:
        raise ValueError(f"area: one of {sorted(H_AREA)}")
    graph = copy.deepcopy(graph)
    ids = {n["id"] for n in graph["nodes"]}
    for need in ("launch_lock", "shield", "vis_lens_barrel", "swir_lens", "plate_y1x3",
                 "plate_y2x3", "plate_y3x3"):
        if need not in ids:
            raise ValueError(f"node '{need}' is not in the graph")
    if "a5_lock_flange" in ids:
        raise ValueError("assembly 5 is already in the graph")
    if "a2_70" not in graph["materials"]:
        raise ValueError("material 'a2_70' of assembly 1 is not in the graph")

    k_foam = PADS.get(pad, PADS["nom"])[0]
    graph["materials"]["a5_liner_foam"] = {
        "cp_j_per_kg_k": 1500.0, "k_w_per_m_k": k_foam, "tag": "ASSUMED",
        "note": "liner of the launch-lock saddles. The CAD body is named FoamPadding; the "
                "material is not specified (INPUTS 13.3). Taken as a microcellular urethane or "
                "silicone foam: 0.05 to 0.09 W/m/K in air (vendor ranges, ASSUMED, not "
                "researched); bracket 0.03 (open cells without gas in vacuum) / 0.06 / 0.25 "
                "W/m/K (a solid elastomer, the v2 premise). cp ASSUMED; the liner has no mass "
                "item. Outgassing and atomic-oxygen suitability of a foam outside the station "
                "are not checked"}

    nodes = []
    for node in graph["nodes"]:
        if node["id"] == "launch_lock":
            nodes += [lock_node(node), base_node(), flange_node()]
        elif node["id"] == "shield":
            nodes.append(shield_node(node, shield))
        else:
            nodes.append(node)
    graph["nodes"] = nodes

    new_conductors, joints = structure(area)
    conductors = []
    for cond in graph["conductors"]:
        cid = cond["id"]
        if cid in ("lock_plate", "shield_plate"):
            continue
        if cid == "lock_vis":
            cond = pad_conductor(cid, cond["a"], "visible barrel", VIS_R, VIS_ARC_DEG, VIS_LEN,
                                 pad, cond["parts"])
        elif cid == "lock_swir":
            cond = pad_conductor(cid, cond["a"], "SWIR barrel", SWIR_R, SWIR_ARC_DEG, SWIR_LEN,
                                 pad, cond["parts"])
        conductors.append(cond)
    for need in ("lock_vis", "lock_swir"):
        if need not in {c["id"] for c in conductors}:
            raise ValueError(f"conductor '{need}' is not in the graph")
    graph["conductors"] = conductors + new_conductors

    graph.setdefault("fasteners", {}).update(copy.deepcopy(FASTENERS))
    graph.setdefault("joints", [])
    graph["joints"] += joints

    delta = sum(FASTENERS[j["fastener"]]["mass_kg"] * len(j["bolts"]) for j in joints)
    graph["totals"]["mass_kg"] = round(graph["totals"]["mass_kg"] + delta, 4)
    graph["totals"]["note"] += (
        f". v3 assembly 5: + {delta:.4f} kg for the three M4 screws of the launch lock and the "
        "blocking plate (v2 had no fastener mass on these parts, and the fastener lump of "
        "assembly 1 sits on its zones, which are not edited); lock 0.23 kg and blocking plate "
        "0.061 kg as v2")
    return graph


def main() -> None:
    base = json.loads((ROOT / "design" / "v3_drafts" / "a1_plates" / "v3_a1.json")
                      .read_text(encoding="utf-8"))
    graph = apply(base)
    graph["name"] = "v3_a5"
    graph["description"] = (
        "DRAFT, v3 assembly 5 (launch lock and lens blocking plate) on the assembly-1 graph, "
        "built by design/v3_drafts/a5_lock/build_a5.py. The lock is the block (launch_lock), "
        "its foot (a5_lock_base: rim of the walls and rear tab) and its forward flange "
        "(a5_lock_flange); the blocking plate (shield) is the CAD part standing with its foot "
        "on that flange, z 7.8 to 103.8 mm. The lock stands on the mounting plate with area "
        "contact (owner, 2026-12-03) and three M4 screws through its 5.0 mm holes into "
        "helical inserts of the plate: a5_lock_tab (rear tab) and a5_shield_foot (two screws "
        "through foot and flange); the contacts are the conductors a5_base_plate_* and "
        "a5_flange_plate_*. The contacts of the lens barrels in the saddles (lock_vis, "
        "lock_swir, pose stowed only) are resolved as barrel on a 4 mm foam liner; the CAD "
        "of the lock is under revision (owner) and both lenses are modelled seated. "
        "Everything else is assembly 1. Parent description: "
        + base["description"])
    out = HERE / "v3_a5.json"
    out.write_text(json.dumps(graph, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    report(graph, base)


def lock_totals(graph) -> dict:
    """Branch sums of the lock and the blocking plate onto the mounting plate, W/K."""
    mats = graph["materials"]
    g = {c["id"]: series(c["parts"], mats) for c in graph["conductors"]
         if c["id"].startswith("a5_") or c["id"] in ("lock_vis", "lock_swir")}
    path = {}
    for j in graph["joints"]:
        if j["id"].startswith("a5_"):
            head, thread = series(j["head"], mats), series(j["thread"], mats)
            path[j["id"]] = (head, thread, 1.0 / (1.0 / head + 1.0 / thread))
    base = sum(v for k, v in g.items() if k.startswith("a5_base_plate_"))
    flange = sum(v for k, v in g.items() if k.startswith("a5_flange_plate_"))
    web, wall = g["a5_lock_flange_web"], g["a5_lock_wall"]
    foot = base + path["a5_lock_tab"][2]  # everything from the lock foot into the plate
    below = foot + 1.0 / (1.0 / web + 1.0 / flange)
    lock_plate = 1.0 / (1.0 / wall + 1.0 / below)
    via_foot = 1.0 / (1.0 / web + 1.0 / foot)
    shield_plate = (1.0 / (1.0 / g["a5_shield_flange"] + 1.0 / (flange + via_foot))
                    + 2 * path["a5_shield_foot"][2])
    return {"g": g, "path": path, "base": base, "flange": flange, "lock_plate": lock_plate,
            "shield_plate": shield_plate}


def report(graph, base) -> None:
    """Per-joint table: branch sums beside the v2 conductors they replace."""
    mats = graph["materials"]
    old = {c["id"]: c for c in base["conductors"]}
    t = lock_totals(graph)
    for cid, value in t["g"].items():
        print(f"{cid:22s} {value:.5f} W/K")
    for jid, (head, thread, both) in t["path"].items():
        n = len([j for j in graph["joints"] if j["id"] == jid][0]["bolts"])
        print(f"{jid:22s} head {head:.5f} thread {thread:.5f} bolt path {both:.5f} W/K per "
              f"bolt, {n} bolt(s)")
    print("\nunclamped faces, mm2 per plate row (rim, rear tab less zone | flange):")
    a_base, a_flange = base_areas(), flange_areas()
    for row in sorted(set(a_base) | set(a_flange)):
        rim, tab = a_base.get(row, (0.0, 0.0))
        print(f"  y{row}: {rim * 1e6:7.1f} {tab * 1e6:7.1f} | {a_flange.get(row, 0.0) * 1e6:7.1f}")
    print(f"  clamped zone annulus {A_ZONE * 1e6:.1f} mm2, {G_ZONE:.4f} W/K each")
    print(f"  foot of the lock to plate {t['base']:.4f} W/K, flange to plate {t['flange']:.4f} W/K")
    v2_lock = series(old["lock_plate"]["parts"], mats)
    v2_shield = series(old["shield_plate"]["parts"], mats)
    print("\njoint: v3 total / v2 lumped (W/K), change")
    for name, new, was in (
            ("lock to plate (walls, then foot and flange path; shield branch left out)",
             t["lock_plate"], v2_lock),
            ("shield to plate (via the flange, incl. the detour through the foot, + 2 bolts)",
             t["shield_plate"], v2_shield),
            ("lock_vis", t["g"]["lock_vis"], series(old["lock_vis"]["parts"], mats)),
            ("lock_swir", t["g"]["lock_swir"], series(old["lock_swir"]["parts"], mats))):
        print(f"  {name}: {new:.4f} / {was:.4f}  ({(new / was - 1) * 100:+.0f} %)")
    for level in H_AREA:
        v = lock_totals(apply(base, area=level))
        print(f"  area bracket {level:4s} (h {H_AREA[level]:g} W/m2/K): lock to plate "
              f"{v['lock_plate']:.4f}, shield to plate {v['shield_plate']:.4f} W/K")
    for level in ("low", "nom", "high"):
        vis = series(pad_parts("v", VIS_R, VIS_ARC_DEG, VIS_LEN, level),
                     {"a5_liner_foam": {"k_w_per_m_k": PADS[level][0]}})
        swir = series(pad_parts("s", SWIR_R, SWIR_ARC_DEG, SWIR_LEN, level),
                      {"a5_liner_foam": {"k_w_per_m_k": PADS[level][0]}})
        print(f"  pad bracket {level:4s}: lock_vis {vis:.5f}  lock_swir {swir:.5f} W/K")


if __name__ == "__main__":
    main()

"""v3 assembly 5: the launch lock and the lens blocking plate (shield).

`apply(graph)` takes the assembly-1 graph (design/v3_drafts/a1_plates/v3_a1.json, as a dict) and
returns it with only this assembly replaced or added:

    nodes       launch_lock (kept id, block of the lock), shield (kept id), a5_lock_flange (new:
                the forward flange of the lock, the middle layer of the stack under the two
                forward screws)
    conductors  lock_vis, lock_swir (kept ids, a/b and poses; parts resolved: barrel on the foam
                liner of the saddle); lock_plate and shield_plate removed; new a5_lock_flange_web,
                a5_shield_flange, a5_flange_plate_y2x3, a5_flange_plate_y3x3
    joints      a5_lock_tab (1 x M3, rear tab of the lock into the plate), a5_shield_foot (2 x M3
                through the foot of the blocking plate and the forward flange of the lock into
                the plate)
    fasteners   m3x8_shcs_a5, m3x10_shcs_a5
    materials   a5_liner_foam
    totals      mass_kg raised by the mass of the three screws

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
K_G10 = 0.56  # W/m/K, through the thickness (research/coatings_and_passive_options.md 3.5)

# contact conductances per unit area, W/m^2/K: the values of assembly 1 (all ASSUMED)
H_AL_AL = 7000.0  # bare Al on Al inside the clamped zone (3000 / 7000 / 20000)
H_STEEL = 5000.0  # steel on Al or steel under a head or washer (3000 to 10000)
H_THREAD = 5000.0  # loaded thread flanks
H_POLY = 1000.0  # G10 on metal (300 / 1000 / 3000); only in the isolated sensitivity variant

SRC_BOLT = "research/pc_mount_and_deck.md 3"
SRC_CAD = "INPUTS 13.2"
SILVER = "silver_teflon_10mil"

# M3 (ISO 4762, A2-70) into a locking helical insert in the 4.762 mm plate, 1.5 d = 4.5 mm
M3_D = 0.003
M3_AS = 5.03e-6  # stress area
M3_ZONE_D = 0.0075  # clamped contact zone, 2.5 d (research/pc_mount_and_deck.md 3)
M3_HOLE = 0.0034  # clearance hole, ISO 273 medium
M3_ENGAGE = 0.0045
A_ZONE = math.pi / 4 * (M3_ZONE_D**2 - M3_HOLE**2)
G_ZONE = H_AL_AL * A_ZONE
A_THREAD = math.pi * 0.002675 * M3_ENGAGE  # cylinder at the pitch diameter of the screw
A_INSERT = math.pi * 0.00365 * M3_ENGAGE  # cylinder at the 3.65 mm tap diameter of the insert
A_HEAD = math.pi / 4 * (0.0055**2 - M3_HOLE**2)  # socket head 5.5 on the washer
A_WASHER = math.pi / 4 * (0.006**2 - 0.0032**2)  # ISO 7092 washer 6 / 3.2 x 0.5
T_WASHER = 0.0005
T_G10 = 0.0016  # sensitivity variant only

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
HALF_PERIMETER = 0.1258  # half of the v2 wall section 251.6 mm
L_WALL = 0.033  # block centre to base, as v2
TAB_BODY_W = 0.0288  # rear tab, straight width (38.8 at the root with its fillets)
BOLT_REAR = (0.05593, -0.0013)  # rear tab hole: 6.77 mm behind the block, mid length
BOLT_FWD = [(0.1016, -0.0407), (0.1016, 0.0381)]  # flange holes: 7.5 mm ahead, pitch 78.8
D_REAR = 0.00677
D_FWD = 0.0075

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

MASS_M3X8 = 0.0009
MASS_M3X10 = 0.00095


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
    """Sheet conductance from a straight isothermal line to a 7.5 mm zone `dist` away."""
    return K_AL * thick * 2 * math.pi / math.acosh(dist / (M3_ZONE_D / 2))


def zone_part(what, lock_joint):
    """The clamped faying zone of one M3 screw, bare (design) or with a G10 washer."""
    if lock_joint == "g10":
        g = 1.0 / (2.0 / (H_POLY * A_ZONE) + T_G10 / (K_G10 * A_ZONE))
        return gpart(what + " (SENSITIVITY: G10 washer 7.5 / 3.4 x 1.6 between the faces)", g,
                     "ASSUMED",
                     f"two faces at h {H_POLY:g} W/m2/K x {mm2(A_ZONE)} mm2 in series with k A / "
                     f"t = 0.56 W/m/K x {mm2(A_ZONE)} mm2 / 1.6 mm; not the design value",
                     "research/pc_mount_and_deck.md 4")
    return gpart(what, G_ZONE, "ASSUMED",
                 f"h {H_AL_AL:g} W/m2/K (ASSUMED; 3000 / 7000 / 20000 in the research note) x "
                 f"{mm2(A_ZONE)} mm2 (annulus 7.5 mm = 2.5 d outside, 3.4 mm clearance hole "
                 "inside); 1.0 N m and nut factor 0.2 give 1.7 kN and 47 MPa in the zone "
                 "(ASSUMED). Faying faces bare or conversion coated: the silver Teflon tape is "
                 "cut away under the part. The face outside the zone is taken as not in contact",
                 SRC_BOLT)


def plate_constriction(pitch, sides, why):
    a = M3_ZONE_D / 2
    g = sides * math.pi * K_AL * T_PLATE / math.log(1.0 / math.sin(math.pi * a / pitch))
    return gpart("constriction in the mounting plate", g, "DERIVED",
                 "in-plane constriction in the 4.762 mm plate from the 7.5 mm zone into a strip "
                 f"one bolt share wide: G = {'2 ' if sides == 2 else ''}pi k t / ln(1 / sin(pi a "
                 "/ p)), a 3.75 mm, "
                 f"p {mm(pitch)} mm ({why})")


def half_flange_part():
    g = K_AL * A_ZONE / (T_SHELL / 2)
    return gpart("forward flange of the lock under the zone, half of its 3 mm thickness", g,
                 "DERIVED", f"k A / L: 167 W/m/K x {mm2(A_ZONE)} mm2 / 1.5 mm")


def head_leg(shank_half, seat, lock_joint="bare"):
    parts = []
    if lock_joint == "g10":
        g = 1.0 / (2.0 / (H_POLY * A_WASHER) + T_G10 / (K_G10 * A_WASHER))
        parts.append(gpart("SENSITIVITY: G10 shoulder washer 6 / 3.2 x 1.6 under the flat washer",
                           g, "ASSUMED",
                           f"two faces at h {H_POLY:g} W/m2/K x {mm2(A_WASHER)} mm2 in series "
                           f"with 0.56 W/m/K x {mm2(A_WASHER)} mm2 / 1.6 mm; not the design value",
                           "research/pc_mount_and_deck.md 4"))
    else:
        parts.append(gpart(f"contact, washer on {seat}", H_STEEL * A_WASHER, "ASSUMED",
                           f"h {H_STEEL:g} W/m2/K (ASSUMED; 3000 to 10000) x {mm2(A_WASHER)} mm2 "
                           "(washer 6 / 3.2)", SRC_BOLT))
    parts += [
        gpart("18-8 flat washer 6 / 3.2 x 0.5 (ISO 7092), through the thickness",
              K_A2 * A_WASHER / T_WASHER, "DERIVED",
              f"k A / t: 14.4 W/m/K x {mm2(A_WASHER)} mm2 / 0.5 mm"),
        gpart("contact, socket head on the washer", H_STEEL * A_HEAD, "ASSUMED",
              f"h {H_STEEL:g} W/m2/K (ASSUMED) x {mm2(A_HEAD)} mm2 (annulus 5.5 / 3.4)", SRC_BOLT),
        gpart("M3 shank, head to bolt node", K_A2 * M3_AS / shank_half, "DERIVED",
              f"k A / L: 14.4 W/m/K x 5.03 mm2 (M3 stress area) / {mm(shank_half)} mm (half of "
              "the conduction length from under the head to the middle of the engagement)"),
    ]
    return parts


def thread_leg(shank_half):
    return [
        gpart("M3 shank, bolt node to the middle of the thread engagement",
              K_A2 * M3_AS / shank_half, "DERIVED",
              f"k A / L: 14.4 W/m/K x 5.03 mm2 / {mm(shank_half)} mm (the other half)"),
        gpart("thread contact, screw to helical insert", H_THREAD * A_THREAD, "ASSUMED",
              f"h {H_THREAD:g} W/m2/K (ASSUMED, loaded flanks) x {mm2(A_THREAD)} mm2 (cylinder at "
              "the 2.675 mm pitch diameter over the 4.5 mm = 1.5 d engagement)"),
        gpart("thread contact, helical insert (18-8, locking) to the mounting plate",
              H_THREAD * A_INSERT, "ASSUMED",
              f"h {H_THREAD:g} W/m2/K (ASSUMED) x {mm2(A_INSERT)} mm2 (cylinder at the 3.65 mm tap "
              "diameter of the insert over 4.5 mm); the wire of the insert itself is neglected"),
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
                    "0.25 W/m/K",
        "lock_swir": "v3 assembly 5: the barrel of the SWIR lens rests in the r 18 saddle of "
                     "the launch lock when stowed; pose stowed only, as in v2. From the CAD: "
                     "liner 4 mm, bore r 18 over 99.3 deg; the front 16.8 mm of the 35.8 mm "
                     "barrel are over the liner (15.3 mm of lands). v2 had 0.03 W/K. In the CAD "
                     "the two saddle axes are 45.8 mm apart and the lens axes 40.2 mm: the "
                     "saddle is taken as moved under the lens (question for the owner)",
    }
    if level == "v2":
        parts = copy.deepcopy(v2_parts)
    elif level == "open":
        parts = [gpart("SENSITIVITY: no contact (barrel clear of the liner)", 1e-6, "ASSUMED",
                       "not the design value")]
    else:
        parts = pad_parts(lens, radius, arc_deg, length, level)
    return {"id": cid, "a": a, "b": "launch_lock", "poses": ["stowed"], "note": notes[cid],
            "parts": parts}


# --------------------------------------------------------------------------------- nodes
def lock_node(old):
    node = copy.deepcopy(old)
    flange_kg = SHIELD_W * FLANGE_W * T_SHELL * 2700.0
    node["at_m"] = [r((LOCK_X[0] + LOCK_X[1]) / 2), 0.0009185, 0.038381]
    node["mass"] = [{
        "what": "saddle block and 3 mm walls: the v2 lock (0.23 kg) less its forward flange",
        "material": "al6061", "mass_kg": r(0.23 - flange_kg, 6), "tag": "ASSUMED",
        "src": SRC_CAD,
        "note": "v2: CAD volume about 85 cm3 taken as aluminium. v3 assembly 5: "
                f"{flange_kg * 1000:.1f} g of it is now the node a5_lock_flange. CAD: outer "
                "block 31.4 x 98.8 x 72, hollow from below (cavity 25.4 x 92.8 x 48, walls 3 "
                "mm), top 24 mm solid less the saddle pocket. One node: the walls conduct "
                "about 3.8 W/K from the saddles to the base, the liner 0.02 W/K. The 4 mm "
                "foam liner (about 12 cm3, a few grams) is not counted"}]
    return node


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
def structure(lock_joint):
    """Written conductors and joints of the lock, the flange and the blocking plate."""
    wall_note = ("k t w / L of the 3 mm shell: half of the wall section of v2 (251.6 mm around "
                 "the block) over 33 mm, block centre to base (as v2)")
    conductors = [
        {"id": "a5_lock_flange_web", "a": "launch_lock", "b": "a5_lock_flange",
         "note": "v3 assembly 5: the lock block to its forward flange (one machined part)",
         "parts": [
             bar("3 mm shell of the block, forward half, centre to base", "al6061",
                 HALF_PERIMETER, T_SHELL, L_WALL, "DERIVED", wall_note),
             gpart("flange, wall line to the clamped zone of a forward screw",
                   circle_to_line(T_SHELL, D_FWD), "DERIVED",
                   "sheet conduction from a straight line to a circle: G = k t 2 pi / acosh(d / "
                   "a) = 167 x 0.003 x 2 pi / acosh(7.5 / 3.75); d from the wall to the hole, a "
                   "the zone radius; two zones in parallel", count=2),
         ]},
        {"id": "a5_shield_flange", "a": "shield", "b": "a5_lock_flange",
         "note": "v3 assembly 5: the foot of the blocking plate clamped on the forward flange "
                 "of the lock by the two screws of joint a5_shield_foot. Written as a conductor "
                 "because a joint has one contact per (a, b) and this stack has three layers. "
                 "Every part is counted twice: two screws in parallel. No isolator: the plate "
                 "should follow the mounting plate, which is warmer than the sky it hides",
         "parts": [
             bar("blocking plate, centre to the bend, one screw share wide", "al6061",
                 SHIELD_W / 2, T_SHIELD, SHIELD_H / 2, "DERIVED",
                 "k t w / L: 49.4 mm (98.8 / 2) x 2 mm over 48 mm (half of the 96 mm height)",
                 count=2),
             gpart("foot, bend line to the clamped zone", circle_to_line(T_SHIELD, D_FOOT),
                   "DERIVED", "G = k t 2 pi / acosh(d / a) = 167 x 0.002 x 2 pi / acosh(10 / "
                   "3.75); the hole is 10 mm from the inner face of the plate (CAD)", count=2),
             dict(zone_part("bare Al-Al contact, foot on the flange, in the clamped zone",
                            "bare"), count=2),
             dict(half_flange_part(), count=2),
         ]},
    ]
    for x, y in BOLT_FWD:
        zone = plate_zone_at(x, y)
        conductors.append({
            "id": f"a5_flange_{zone}", "a": "a5_lock_flange", "b": zone,
            "note": "v3 assembly 5: the forward flange of the lock clamped on the mounting "
                    f"plate by the screw at x {mm(x)}, y {mm(y)} (joint a5_shield_foot). No "
                    "isolator: see joint a5_lock_tab",
            "parts": [
                half_flange_part(),
                zone_part("contact, flange on the mounting plate, in the clamped zone",
                          lock_joint),
                plate_constriction(0.0788, 1, "the pitch of the two screws; one side only: "
                                   "the screw line is 12.7 mm from the plate edge"),
            ]})

    common = ("ISO 4762 socket head, A2-70 (18-8), with an ISO 7092 flat washer, from above "
              "through a 3.4 mm hole into a locking helical insert in the 4.762 mm mounting "
              "plate (4.5 mm = 1.5 d; the insert takes nearly the full plate thickness and "
              "the screw ends inside the plate, above the 1.6 mm gap to the deck). Why M3 from "
              "above: M4 at 1.5 d (6 mm) fits neither the 4.762 mm plate nor the 3 mm tabs, "
              "and there is no room for a boss under the plate; from above the lock and the "
              "blocking plate come off with the payload on the deck, and no part changes "
              "thickness. The CAD tabs have 5.0 mm holes: to be 3.4 mm. The positions are the "
              "CAD tab holes at the v2 position of the lock; they are not deck bolts (the "
              "deck holes near them stay unused). Strength under kick and launch loads not "
              "analysed. ")
    half_rear = (T_WASHER + T_SHELL + M3_ENGAGE / 2) / 2
    half_fwd = (T_WASHER + T_SHIELD + T_SHELL + M3_ENGAGE / 2) / 2
    a = TAB_BODY_W / (2 * HALF_PERIMETER)
    g_converge = math.pi * K_AL * T_SHELL / math.log(1.0 / math.sin(math.pi * a))
    joints = [
        {"id": "a5_lock_tab", "fastener": "m3x8_shcs_a5", "tag": "ASSUMED",
         "note": "Rear tab of the launch lock on the mounting plate: 1 x M3 x 8, " + common
                 + "Bare joint, no isolator: in the cold stowed cases the plate under the lock "
                 "is 2 to 4 K colder than the SWIR lens (assembly-1 run), so the lock cannot "
                 "warm the lens; the liner of the saddle is the isolation, and a lock on "
                 "isolators would still sit at the temperature of the cavity walls it "
                 "radiates to. A metal-to-metal joint keeps its preload",
         "head": head_leg(half_rear, "the rear tab of the lock", lock_joint),
         "thread": thread_leg(half_rear),
         "contact": [
             bar("3 mm shell of the block, rear half, centre to base", "al6061", HALF_PERIMETER,
                 T_SHELL, L_WALL, "DERIVED", wall_note),
             gpart("rear wall, convergence into the root of the tab", g_converge, "DERIVED",
                   "strip constriction in the 3 mm wall: G = pi k t / ln(1 / sin(pi w / (2 "
                   "W))), w 28.8 mm (straight width of the tab), W 125.8 mm"),
             gpart("tab, wall line to the clamped zone", circle_to_line(T_SHELL, D_REAR),
                   "DERIVED", "G = k t 2 pi / acosh(d / a) = 167 x 0.003 x 2 pi / acosh(6.77 / "
                   "3.75)"),
             zone_part("contact, tab on the mounting plate, in the clamped zone", lock_joint),
             plate_constriction(0.0762, 2, "the 76.2 mm width of the plate zone; both sides"),
         ],
         "bolts": [{"at_m": [BOLT_REAR[0], BOLT_REAR[1], Z_TOP], "a": "launch_lock",
                    "b": plate_zone_at(*BOLT_REAR)}]},
        {"id": "a5_shield_foot", "fastener": "m3x10_shcs_a5", "tag": "ASSUMED",
         "note": "Foot of the blocking plate and forward flange of the launch lock on the "
                 "mounting plate: 2 x M3 x 10 through both, " + common + "Stack under the "
                 "head: washer, foot 2 mm, flange 3 mm, plate. The head bears on the foot "
                 "(node shield), the thread is in the plate zone; the two clamped interfaces "
                 "are the conductors a5_shield_flange and a5_flange_plate_y2x3 / _y3x3, so "
                 "this joint has no contact list. Sharing the screws is the reading of the "
                 "CAD (equal hole pitch 78.8 mm and equal width 98.8 mm of the two parts): "
                 "ASSUMED",
         "head": head_leg(half_fwd, "the foot of the blocking plate"),
         "thread": thread_leg(half_fwd),
         "bolts": [{"at_m": [x, y, Z_TOP], "a": "shield", "b": plate_zone_at(x, y)}
                   for x, y in BOLT_FWD]},
    ]
    return conductors, joints


FASTENERS = {
    "m3x8_shcs_a5": {"material": "a2_70", "mass_kg": MASS_M3X8, "tag": "ASSUMED",
                     "note": "M3 x 8 socket head ISO 4762, A2-70, with one flat washer; about "
                             "0.9 g"},
    "m3x10_shcs_a5": {"material": "a2_70", "mass_kg": MASS_M3X10, "tag": "ASSUMED",
                      "note": "M3 x 10 socket head ISO 4762, A2-70, with one flat washer; about "
                              "0.95 g"},
}


# --------------------------------------------------------------------------------- apply
def apply(graph: dict, pad: str = "nom", shield: str = "cad", lock_joint: str = "bare") -> dict:
    """Return the graph with assembly 5 replaced. Defaults are the design values.

    pad: 'nom', 'low', 'high' (bracket of the liner), 'v2' (the v2 parts), 'open' (no contact).
    shield: 'cad' (bolted CAD part), 'tall' (to z 120.5), 'v2' (the v2 drawing).
    lock_joint: 'bare' or 'g10' (G10 washers between lock and plate; sensitivity only).
    """
    graph = copy.deepcopy(graph)
    ids = {n["id"] for n in graph["nodes"]}
    for need in ("launch_lock", "shield", "vis_lens_barrel", "swir_lens", "plate_y2x3",
                 "plate_y3x3"):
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
            nodes += [lock_node(node), flange_node()]
        elif node["id"] == "shield":
            nodes.append(shield_node(node, shield))
        else:
            nodes.append(node)
    graph["nodes"] = nodes

    new_conductors, joints = structure(lock_joint)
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
        f". v3 assembly 5: + {delta:.4f} kg for the three M3 screws of the launch lock and the "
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
        "built by design/v3_drafts/a5_lock/build_a5.py. The lock is the block (launch_lock) "
        "and its forward flange (a5_lock_flange); the blocking plate (shield) is the CAD part "
        "standing with its foot on that flange, z 7.8 to 103.8 mm. Three M3 screws into "
        "helical inserts of the mounting plate, bare joints: a5_lock_tab (rear tab) and "
        "a5_shield_foot (two screws through foot and flange). The contacts of the lens "
        "barrels in the saddles (lock_vis, lock_swir, pose stowed only) are resolved as "
        "barrel on a 4 mm foam liner. Everything else is assembly 1. Parent description: "
        + base["description"])
    out = HERE / "v3_a5.json"
    out.write_text(json.dumps(graph, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    report(graph, base)


def report(graph, base) -> None:
    """Per-joint table: branch sums beside the v2 conductors they replace."""
    mats = graph["materials"]
    cond = {c["id"]: c for c in graph["conductors"]}
    old = {c["id"]: c for c in base["conductors"]}
    joint = {j["id"]: j for j in graph["joints"] if j["id"].startswith("a5_")}
    g = {cid: series(cond[cid]["parts"], mats) for cid in
         ("a5_lock_flange_web", "a5_shield_flange", "a5_flange_plate_y2x3",
          "a5_flange_plate_y3x3", "lock_vis", "lock_swir")}
    for cid, value in g.items():
        print(f"{cid:22s} {value:.5f} W/K")
    path = {}
    for jid, j in joint.items():
        head, thread = series(j["head"], mats), series(j["thread"], mats)
        path[jid] = 1.0 / (1.0 / head + 1.0 / thread)
        text = f"{jid:22s} head {head:.5f} thread {thread:.5f} bolt path {path[jid]:.5f}"
        if "contact" in j:
            text += f" contact {series(j['contact'], mats):.5f}"
        print(text + f" W/K per bolt, {len(j['bolts'])} bolt(s)")
    rear = series(joint["a5_lock_tab"]["contact"], mats) + path["a5_lock_tab"]
    fl_pl = g["a5_flange_plate_y2x3"] + g["a5_flange_plate_y3x3"]
    lock_plate = rear + 1.0 / (1.0 / g["a5_lock_flange_web"] + 1.0 / fl_pl)
    via_lock = 1.0 / (1.0 / g["a5_lock_flange_web"] + 1.0 / rear)
    shield_plate = (1.0 / (1.0 / g["a5_shield_flange"] + 1.0 / (fl_pl + via_lock))
                    + 2 * path["a5_shield_foot"])
    v2_lock = series(old["lock_plate"]["parts"], mats)
    v2_shield = series(old["shield_plate"]["parts"], mats)
    print("\njoint: v3 total / v2 lumped (W/K), change")
    for name, new, was in (
            ("lock to plate (rear tab + flange path, shield branch left out)", lock_plate, v2_lock),
            ("shield to plate (via the flange, incl. the detour through the block, + 2 bolts)",
             shield_plate, v2_shield),
            ("lock_vis", g["lock_vis"], series(old["lock_vis"]["parts"], mats)),
            ("lock_swir", g["lock_swir"], series(old["lock_swir"]["parts"], mats))):
        print(f"  {name}: {new:.4f} / {was:.4f}  ({(new / was - 1) * 100:+.0f} %)")
    for level in ("low", "nom", "high"):
        vis = series(pad_parts("v", VIS_R, VIS_ARC_DEG, VIS_LEN, level),
                     {"a5_liner_foam": {"k_w_per_m_k": PADS[level][0]}})
        swir = series(pad_parts("s", SWIR_R, SWIR_ARC_DEG, SWIR_LEN, level),
                      {"a5_liner_foam": {"k_w_per_m_k": PADS[level][0]}})
        print(f"  pad bracket {level:4s}: lock_vis {vis:.5f}  lock_swir {swir:.5f} W/K")


if __name__ == "__main__":
    main()

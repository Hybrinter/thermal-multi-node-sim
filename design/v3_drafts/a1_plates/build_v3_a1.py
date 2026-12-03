"""Builds design/v3_drafts/a1_plates/v3_a1.json from graphs/v2.json (assembly 1 of v3).

Assembly 1: the mounting plate, the port kickplate, the starboard kickplate, the backstop and
the mount of the plate on the pallet-carrier deck. The script replaces the five v2 nodes of
these parts (plate, kick_port, kick_stbd_jetson, kick_stbd_rest, backstop) by coarse zones,
writes the in-plane conductors, the fasteners and the joints, the gap-radiation mount legs,
and re-attaches the v2 conductors of the other assemblies. Everything else is v2, unchanged.

Usage (from the repository root):
    python design/v3_drafts/a1_plates/build_v3_a1.py
    python thermal.py fmt design/v3_drafts/a1_plates/v3_a1.json
The script prints the per-joint table (branch sums) that the hand-over quotes.

Step one of the v3 chain: `build_graph()` returns the graph as a dict (it reads graphs/v2.json
only, writes and prints nothing); the transforms of assemblies 2 to 5 take that dict and
replace only their own nodes and conductors. Frozen from this version on: the zone ids
(plate_y{1..5}x{1..3}, kport_*, kstbd_*, bstop_*) and their boundaries, the joint ids and the
order of their bolts, the ids of the re-attached conductors (housing_plate_aft, housing_plate_fwd,
housing_plate_j, housing_plate_e, lock_plate, shield_plate, strap_camera) and the fastener and
material ids.

The finish of the carrier deck is one switch, DECK_FINISH (block "carrier deck finish" below):
"alodine" (owner 2026-12-03, the default) or "clear_anodize" (the earlier reading).

All numbers that are not v2 values are computed here, so the arithmetic in the notes of the
graph file is the arithmetic that ran. Lengths in metres unless a name ends in _mm.
"""

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# ----------------------------------------------------------------------------- constants
K_AL = 167.0  # W/m/K, 6061 (INPUTS 8.4)
K_A2 = 14.4  # W/m/K, 18-8 (304) stainless (INPUTS 8.4)
K_A286 = 13.0  # W/m/K (research/pc_mount_and_deck.md 3)
K_G10 = 0.56  # W/m/K, through the thickness (research/coatings_and_passive_options.md 3.5)
RHO_AL = 2700.0
T_PLATE = 0.004762
Z_TOP = 0.004762  # top face of the mounting plate, foot of the walls
Z_HIGH = 0.195262  # top of the walls
SIGMA = 5.670374e-8

# contact conductances per unit area, W/m^2/K (all ASSUMED, research/pc_mount_and_deck.md 3, 4)
H_AL_AL = 7000.0  # bare Al on Al inside the clamped zone, about 40 MPa (range 3000 to 20000)
H_STEEL = 5000.0  # steel on Al or steel on steel under a head or washer (range 3000 to 10000)
H_THREAD = 5000.0  # loaded thread flanks, screw to insert and insert to parent (ASSUMED)
H_POLY = 1000.0  # G10 on metal (range 300 to 3000)

# M4 (ISO 4762 / ISO 10642, A2-70) into a locking helical insert, 1.5 d = 6 mm
M4_D = 0.004
M4_AS = 8.78e-6  # stress area
M4_ZONE_D = 0.010  # clamped contact zone, 2.5 d (research/pc_mount_and_deck.md 3)
M4_HOLE = 0.0045  # clearance hole
M4_ENGAGE = 0.006
A_ZONE_M4 = math.pi / 4 * (M4_ZONE_D**2 - M4_HOLE**2)
G_ZONE_M4 = H_AL_AL * A_ZONE_M4
G_CONSTR_M4 = 4 * K_AL * (M4_ZONE_D / 2)  # disc on a half space, 4 k a
A_THREAD_M4 = math.pi * 0.003545 * M4_ENGAGE  # cylinder at the pitch diameter of the screw
A_INSERT_M4 = math.pi * 0.0049 * M4_ENGAGE  # cylinder at the pitch diameter of the insert
A_CONE_M4 = math.pi * (0.00448**2 - 0.00225**2) / math.sin(math.radians(45))  # 90 deg seat
A_HEAD_M4 = math.pi / 4 * (0.007**2 - M4_HOLE**2)  # socket head 7 on the washer
A_WASHER_M4 = math.pi / 4 * (0.008**2 - 0.0043**2)  # ISO 7092 washer 8 / 4.3 x 0.8
T_WASHER = 0.0008

# #8-32 UNC A286 socket head into the 18-8 insert of the deck (fixed interface)
N8_D = 0.004166
N8_AS = 9.03e-6
N8_ENGAGE = 1.5 * N8_D
A_G10 = math.pi / 4 * (0.009525**2 - 0.0045**2)  # G10 washer 9.525 / 4.5
T_G10 = 0.0016  # 0.062 in sheet; this is the plate-to-deck gap
A_HEAD_N8 = math.pi / 4 * (0.0069**2 - 0.0044**2)
A_THREAD_N8 = math.pi * 0.00365 * N8_ENGAGE
A_INSERT_N8 = math.pi * 0.0047 * N8_ENGAGE

# ------------------------------------------------------------------ carrier deck finish
# THE ONE SWITCH for the finish of the carrier deck face under the payload. Everything in
# this file that depends on that face reads DECK (the gap-radiation legs, the wording of the
# deck-side contact of the joint plate_deck and of the notes); nothing else holds a deck value.
#   "alodine"        the default. Owner 2026-12-03: "The PC deck is alodized, I got that
#                    confirmed from Aegis". environments/on_spirit_n1.json finishes.alodine:
#                    emittance 0.14 (bracket 0.04 to 0.14).
#   "clear_anodize"  the other reading, research/pc_mount_and_deck.md 1 (Aegis 2026-12-01:
#                    conversion coat first, then "remaining surfaces are anodized"): emittance
#                    0.81 (bracket 0.79 to 0.83). To use it, change the one line DECK_FINISH.
# What does NOT depend on the switch: the bolt path and the washer contact of plate_deck. The
# deck-side contact is G10 on metal (h of the polymer face, research/pc_mount_and_deck.md 4:
# "lower 1 / (1/0.0194 + 2/0.0554)", the same term on both faces, no film term); the anodize
# film term of that note is in its section 3, the bare joint, which is not built here. The
# thread goes into holes that are conversion coated in both readings (Aegis answer 2).
DECK_FINISHES = {
    "alodine": {
        "emittance": 0.14,
        "face": "conversion-coated (Alodine) deck",
        "what": "chromate conversion coat (Alodine, MIL-DTL-5541 Class 3) on 6061-T651",
        "basis": "finish type GIVEN (owner 2026-12-03, confirmed by Aegis); e 0.14 is the "
                 "value of environments/on_spirit_n1.json finishes.alodine (Kauder's Alodyne "
                 "on 6061, bracket 0.04 to 0.14)",
        "film": "the conversion film is below 1 um and adds no measurable resistance "
                "(research/pc_mount_and_deck.md 1)",
        "src": "owner 2026-12-03 (Aegis confirmed); environments/on_spirit_n1.json "
               "finishes.alodine; research/coatings_and_passive_options.md 1.2",
    },
    "clear_anodize": {
        "emittance": 0.81,
        "face": "anodized deck",
        "what": "clear sulfuric anodize (MIL-A-8625 Type II Class 1) on 6061-T651",
        "basis": "finish type as read from Aegis 2026-12-01 (research/pc_mount_and_deck.md 1), "
                 "superseded by the owner's statement of 2026-12-03; e 0.81 is the value of "
                 "environments/on_spirit_n1.json finishes.clear_anodize (bracket 0.79 to 0.83)",
        "film": "a 12.7 um anodize film under the 55.4 mm2 washer face would be about 3 W/K "
                "in series (0.4 percent of the contact) and is not counted",
        "src": "research/pc_mount_and_deck.md 1; environments/on_spirit_n1.json "
               "finishes.clear_anodize",
    },
}
DECK_FINISH = "alodine"  # the other reading: "clear_anodize"

# gap radiation, plate bottom to deck
E_BOTTOM = 0.14  # chemical conversion coat on the plate bottom (ASSUMED finish; owner: free)
T_REF = 293.0
H_BLACK = 4 * SIGMA * T_REF**3  # W/m^2/K between black plates at T_REF
A_FOOT = 0.2286 * 0.381  # m^2, the footprint = the 15 plate zones


def e_gap(e_bottom: float, e_deck: float) -> float:
    """Effective emittance of two parallel plates."""
    return 1.0 / (1.0 / e_bottom + 1.0 / e_deck - 1.0)

# deck holes: body y = site y + 60.34 mm (environments/on_spirit_n1.json placement)
DECK_ROWS = [-0.1143, -0.0381, 0.0381, 0.1143, 0.1905]  # body y of the rows under the plate

SILVER = "silver_teflon_10mil"
SRC_CAD = "INPUTS 13.2"

# ------------------------------------------------------------------------------- zoning
PX = [-0.1143, -0.0381, 0.0381, 0.1143]  # mounting plate, 3 columns along x
PY = [-0.127, -0.047263, 0.0254, 0.1016, 0.1778, 0.254]  # 5 rows along y
KPX = [-0.09525, -0.017225, 0.077775, 0.1143]  # port kickplate: aft leg, bridge, fwd leg
KPZ = [Z_TOP, 0.139762, Z_HIGH]
KSX = [-0.09525, -0.0254, 0.04445, 0.1143]  # starboard kickplate
KSZ = [Z_TOP, 0.096514141, Z_HIGH]
BY = [-0.06985, -0.028983333, 0.011883333, 0.05275]  # backstop
BZ = [Z_TOP, 0.100012, Z_HIGH]
Y_PORT_OUT, Y_PORT_IN = -0.0762, -0.06985
Y_STBD_IN, Y_STBD_OUT = 0.05275, 0.068625
X_BS_OUT, X_BS_IN = -0.09525, -0.079375
T_PORT, T_STBD, T_BS = 0.00635, 0.015875, 0.015875
RAIL_W, RAIL_H = 0.0127, 0.0127  # foot rail of the port kickplate (design change)

KPORT_ZONES = [(1, 1), (1, 2), (2, 2), (3, 2), (3, 1)]  # (x index, z index); x2z1 is the cut-out


def r(v: float, n: int = 9) -> float:
    """Round and drop a negative zero."""
    return round(v, n) + 0.0


def g6(v: float) -> float:
    """A conductance to 4 significant digits."""
    return float(f"{v:.4g}")


def mm(v: float) -> str:
    """Metres as a millimetre text."""
    return f"{v * 1000:.6g}"


def plate_id(j: int, i: int) -> str:
    return f"plate_y{j}x{i}"


def index_of(lines: list[float], v: float) -> int:
    """1-based zone index of a coordinate; raises on a zone line."""
    for n in range(len(lines) - 1):
        if lines[n] < v < lines[n + 1]:
            return n + 1
    raise ValueError(f"{v} is on a zone line or outside {lines}")


def plate_zone_at(x: float, y: float) -> str:
    return plate_id(index_of(PY, y), index_of(PX, x))


def rect(sid, normal, x, y, z, finish, tag, src=None, note=None):
    out = {"id": sid, "normal": normal}
    for key, val in (("x_m", x), ("y_m", y), ("z_m", z)):
        out[key] = [r(val[0]), r(val[1])] if isinstance(val, (list, tuple)) else r(val)
    out["finish"] = finish
    out["tag"] = tag
    if src:
        out["src"] = src
    if note:
        out["note"] = note
    return out


def bar(what, w, t, length, note=None, count=None):
    part = {"what": what, "material": "al6061", "section_m": [r(w), r(t)], "length_m": r(length)}
    if count:
        part["count"] = count
    part["tag"] = "DERIVED"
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


def overlap(a, b):
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    return (lo, hi) if hi - lo > 1e-9 else None


# ------------------------------------------------------------------- mounting plate zones
# exposed regions of the top face in v2: (v2 id, key, x span, y span, finish, tag, note)
PLATE_TOP = [
    ("plate_floor", "floor", (-0.079375, 0.1143), (-0.047263, 0.05275), SILVER, "DERIVED",
     "cavity floor; the launch lock stands 1 mm above it"),
    ("plate_floor_aft", "floor_aft", (-0.079375, -0.017225), (-0.06985, -0.047263), SILVER,
     "DERIVED", None),
    ("plate_floor_fwd", "floor_fwd", (0.077775, 0.1143), (-0.06985, -0.047263), SILVER,
     "DERIVED", None),
    ("plate_margin_stbd", "margin_stbd", (-0.1143, 0.1143), (0.068625, 0.0706), SILVER,
     "DERIVED", "2 mm strip between the starboard kickplate and the inboard wall of the housing"),
    ("plate_housing_floor", "housing_floor", (-0.1143, 0.1143), (0.0706, 0.254), "polished_al",
     "ASSUMED", "floor of the v2 housing, tape stripped, polished (as v2); bolt heads and "
     "washers neglected"),
    ("plate_margin_port", "margin_port", (-0.1143, 0.1143), (-0.127, -0.089263), SILVER,
     "DERIVED", "margin under the stage controller"),
    ("plate_strip_port_aft", "strip_port", (-0.1143, -0.017225), (-0.089263, -0.0762), SILVER,
     "DERIVED", "the 12.7 x 6.35 mm foot rail of the port kickplate stands on this strip and is "
     "not drawn"),
    ("plate_strip_port_fwd", "strip_port", (0.077775, 0.1143), (-0.089263, -0.0762), SILVER,
     "DERIVED", "the 12.7 x 6.35 mm foot rail of the port kickplate stands on this strip and is "
     "not drawn"),
    ("plate_margin_rear", "margin_rear", (-0.1143, -0.09525), (-0.0762, 0.068625), SILVER,
     "DERIVED", None),
]
ROW_WHAT = {
    1: "port margin, foot of the port kickplate, motor housing",
    2: "cavity floor, port side",
    3: "cavity floor, starboard side; foot of the starboard kickplate; inboard strip of the "
       "housing floor",
    4: "housing floor, middle",
    5: "housing floor, outboard",
}
COL_WHAT = {1: "aft (backstop side)", 2: "middle", 3: "forward (ram side)"}


def plate_nodes(lump_per_zone: float):
    nodes = []
    for j in range(1, 6):
        for i in range(1, 4):
            zid = plate_id(j, i)
            xs, ys = (PX[i - 1], PX[i]), (PY[j - 1], PY[j])
            surfaces = []
            for v2id, key, rx, ry, finish, tag, note in PLATE_TOP:
                ox, oy = overlap(xs, rx), overlap(ys, ry)
                if ox and oy:
                    text = f"zone piece of v2 surface {v2id}"
                    if note:
                        text += "; " + note
                    surfaces.append(rect(f"{zid}_{key}", "+z", ox, oy, Z_TOP, finish, tag,
                                         SRC_CAD, text))
            rim = "rim of the 4.762 mm plate, zone piece of v2 surface "
            if i == 3:
                surfaces.append(rect(f"{zid}_rim_xp", "+x", PX[3], ys, (0.0, Z_TOP), SILVER,
                                     "DERIVED", SRC_CAD, rim + "plate_rim_xp"))
            if i == 1:
                surfaces.append(rect(f"{zid}_rim_xm", "-x", PX[0], ys, (0.0, Z_TOP), SILVER,
                                     "DERIVED", SRC_CAD, rim + "plate_rim_xm"))
            if j == 5:
                surfaces.append(rect(f"{zid}_rim_yp", "+y", xs, PY[5], (0.0, Z_TOP), SILVER,
                                     "DERIVED", SRC_CAD, rim + "plate_rim_yp"))
            if j == 1:
                surfaces.append(rect(f"{zid}_rim_ym", "-y", xs, PY[0], (0.0, Z_TOP), SILVER,
                                     "DERIVED", SRC_CAD, rim + "plate_rim_ym"))
            w, d = xs[1] - xs[0], ys[1] - ys[0]
            what = f"plate zone {mm(w)} x {mm(d)} x 4.762"
            if j >= 4:  # the housing-floor surface has the size of the zone (rule M3)
                item = {"what": what, "material": "al6061", "size_m": [r(w), r(d), T_PLATE],
                        "tag": "DERIVED", "src": SRC_CAD}
            else:
                item = {"what": what, "material": "al6061",
                        "mass_kg": r(w * d * T_PLATE * RHO_AL, 6), "tag": "DERIVED",
                        "src": SRC_CAD,
                        "note": f"{mm(w)} x {mm(d)} x 4.762 mm x 2700 kg/m3 (mass_kg, not "
                                "size_m: no single surface of the zone has the zone outline)"}
            nodes.append({
                "id": zid,
                "label": f"Mounting plate zone y{j} x{i}: {ROW_WHAT[j]}; {COL_WHAT[i]}",
                "group": "structure",
                "view_xy": [3 + j, 14 - i],
                "at_m": [r((xs[0] + xs[1]) / 2), r((ys[0] + ys[1]) / 2), r(T_PLATE / 2)],
                "mass": [item, lump_item(lump_per_zone, 15)],
                "surfaces": surfaces,
            })
    return nodes


def lump_item(mass: float, zones: int):
    return {"what": f"1/{zones} of this part's share of harness and remaining fasteners",
            "material": "fasteners", "mass_kg": r(mass, 6), "tag": "ASSUMED",
            "note": "v2 lumped 0.075 kg of fasteners and harness on each of the four parts "
                    "(0.30 kg); the bolts of the joints of this assembly are now nodes, and "
                    "their mass is taken out of the lump; the rest is spread evenly over the "
                    "zones of the part"}


def plate_conductors():
    out = []
    for j in range(1, 6):
        for i in range(1, 3):
            w = PY[j] - PY[j - 1]
            out.append({"id": f"{plate_id(j, i)}_y{j}x{i + 1}", "a": plate_id(j, i),
                        "b": plate_id(j, i + 1),
                        "parts": [bar("plate, zone centre to zone centre along x", w, T_PLATE,
                                      0.0762, "k t w / L of the 4.762 mm plate: width the zone "
                                      f"extent in y {mm(w)} mm, length the centre distance "
                                      "76.2 mm; the walls that stand on the plate are not "
                                      "counted in the section")]})
    for i in range(1, 4):
        for j in range(1, 5):
            length = (PY[j + 1] - PY[j - 1]) / 2
            out.append({"id": f"{plate_id(j, i)}_y{j + 1}x{i}", "a": plate_id(j, i),
                        "b": plate_id(j + 1, i),
                        "parts": [bar("plate, zone centre to zone centre along y", 0.0762,
                                      T_PLATE, length, "k t w / L of the 4.762 mm plate: width "
                                      f"76.2 mm, length the centre distance {mm(length)} mm")]})
    return out


# ------------------------------------------------------------------------- port kickplate
def kport_nodes(lump_per_zone: float):
    nodes = []
    for i, k in KPORT_ZONES:
        zid = f"kport_x{i}z{k}"
        xs, zs = (KPX[i - 1], KPX[i]), (KPZ[k - 1], KPZ[k])
        xin = (max(xs[0], X_BS_IN), xs[1])  # the backstop covers the inner face aft of -79.375
        v2 = {1: "aft", 2: "top", 3: "fwd"}[i]
        s = [
            rect(f"{zid}_outer", "-y", xs, Y_PORT_OUT, zs, SILVER, "DERIVED", SRC_CAD,
                 f"zone piece of v2 surface port_outer_{v2}"),
            rect(f"{zid}_inner", "+y", xin, Y_PORT_IN, zs, SILVER, "DERIVED", SRC_CAD,
                 "zone piece of the v2 inner face of the port kickplate"),
        ]
        if k == 2:
            s.append(rect(f"{zid}_edge_z", "+z", xs, (Y_PORT_OUT, Y_PORT_IN), Z_HIGH, SILVER,
                          "DERIVED", SRC_CAD, "zone piece of v2 surface port_edge_z"))
        if i == 3:
            s.append(rect(f"{zid}_edge_xp", "+x", KPX[3], (Y_PORT_OUT, Y_PORT_IN), zs, SILVER,
                          "DERIVED", SRC_CAD, "zone piece of v2 surface port_edge_xp"))
        if i == 1:
            s.append(rect(f"{zid}_edge_xm", "-x", KPX[0], (Y_PORT_OUT, Y_PORT_IN), zs, SILVER,
                          "DERIVED", SRC_CAD, "zone piece of v2 surface port_edge_xm"))
        w, h = xs[1] - xs[0], zs[1] - zs[0]
        mass = [{"what": f"kickplate zone {mm(w)} x {mm(h)} x 6.35", "material": "al6061",
                 "size_m": [r(w), r(h), T_PORT], "tag": "DERIVED", "src": SRC_CAD}]
        if k == 1:
            mass.append({"what": f"foot rail {mm(w)} x 12.7 x 6.35 added outboard of the web",
                         "material": "al6061",
                         "mass_kg": r(w * RAIL_H * (RAIL_W - T_PORT) * RHO_AL, 6),
                         "tag": "ASSUMED",
                         "note": "design change of v3 assembly 1: the 6.35 mm kickplate is too "
                                 "thin for an M4 helical insert in its bottom edge (STI tap "
                                 "about 5 mm across leaves under 1 mm of wall), so the bottom "
                                 "12.7 mm of each leg is 12.7 mm thick (edge distance 6.35 mm "
                                 "= 1.6 d). Not drawn as a surface"})
        mass.append(lump_item(lump_per_zone, 5))
        where = {(1, 1): "aft leg beside the cut-out", (1, 2): "aft end of the top band",
                 (2, 2): "bridge over the motor-housing cut-out",
                 (3, 2): "forward end of the top band", (3, 1): "forward leg beside the cut-out"}
        nodes.append({
            "id": zid, "label": f"Port kickplate zone x{i} z{k}: {where[(i, k)]}",
            "group": "structure", "view_xy": [i - 1, 13 - k],
            "at_m": [r((xs[0] + xs[1]) / 2), r((Y_PORT_OUT + Y_PORT_IN) / 2),
                     r((zs[0] + zs[1]) / 2)],
            "mass": mass, "surfaces": s,
        })
    return nodes


def kport_conductors():
    cx = [(KPX[n] + KPX[n + 1]) / 2 for n in range(3)]
    cz = [(KPZ[n] + KPZ[n + 1]) / 2 for n in range(2)]
    band = KPZ[2] - KPZ[1]
    note = "k t w / L of the 6.35 mm web, zone centre to zone centre"
    return [
        {"id": "kport_x1z1_x1z2", "a": "kport_x1z1", "b": "kport_x1z2",
         "parts": [bar("aft leg to top band", KPX[1] - KPX[0], T_PORT, cz[1] - cz[0], note)]},
        {"id": "kport_x1z2_x2z2", "a": "kport_x1z2", "b": "kport_x2z2",
         "parts": [bar("top band, aft end to bridge", band, T_PORT, cx[1] - cx[0], note)]},
        {"id": "kport_x2z2_x3z2", "a": "kport_x2z2", "b": "kport_x3z2",
         "parts": [bar("top band, bridge to forward end", band, T_PORT, cx[2] - cx[1], note)]},
        {"id": "kport_x3z2_x3z1", "a": "kport_x3z2", "b": "kport_x3z1",
         "parts": [bar("top band to forward leg", KPX[3] - KPX[2], T_PORT, cz[1] - cz[0], note)]},
    ]


# ----------------------------------------------------------- starboard kickplate, backstop
def wall_nodes(prefix, label, axis, lines_u, lines_z, thick, lump_per_zone, col0, v2ids):
    """Zones of a full rectangular wall: kstbd (axis x) or bstop (axis y)."""
    nodes = []
    for i in range(1, 4):
        for k in range(1, 3):
            us, zs = (lines_u[i - 1], lines_u[i]), (lines_z[k - 1], lines_z[k])
            if prefix == "kstbd":
                zid = f"kstbd_x{i}z{k}"
                uin = (max(us[0], X_BS_IN), us[1])
                low = "stbd_outer_low" if k == 1 else "stbd_outer"
                s = [rect(f"{zid}_outer", "+y", us, Y_STBD_OUT, zs, SILVER, "DERIVED", SRC_CAD,
                          f"zone piece of v2 surface {low}"
                          + ("; faces the inboard wall of the housing across 2 mm" if k == 1
                             else "; sees the sky over the housing")),
                     rect(f"{zid}_inner", "-y", uin, Y_STBD_IN, zs, SILVER, "DERIVED", SRC_CAD,
                          "zone piece of v2 surface stbd_inner")]
                if k == 2:
                    s.append(rect(f"{zid}_edge_z", "+z", us, (Y_STBD_IN, Y_STBD_OUT), Z_HIGH,
                                  SILVER, "DERIVED", SRC_CAD,
                                  "zone piece of v2 surface stbd_edge_z"))
                if i == 3:
                    s.append(rect(f"{zid}_edge_xp", "+x", lines_u[3], (Y_STBD_IN, Y_STBD_OUT),
                                  zs, SILVER, "DERIVED", SRC_CAD,
                                  "zone piece of v2 surface stbd_edge_xp"))
                if i == 1:
                    s.append(rect(f"{zid}_edge_xm", "-x", lines_u[0], (Y_STBD_IN, Y_STBD_OUT),
                                  zs, SILVER, "DERIVED", SRC_CAD,
                                  "zone piece of v2 surface stbd_edge_xm"))
                at = [r((us[0] + us[1]) / 2), r((Y_STBD_IN + Y_STBD_OUT) / 2),
                      r((zs[0] + zs[1]) / 2)]
            else:
                zid = f"bstop_y{i}z{k}"
                s = [rect(f"{zid}_outer", "-x", X_BS_OUT, us, zs, SILVER, "DERIVED", SRC_CAD,
                          "zone piece of v2 surface backstop_outer"),
                     rect(f"{zid}_inner", "+x", X_BS_IN, us, zs, SILVER, "DERIVED", SRC_CAD,
                          "zone piece of v2 surface backstop_inner")]
                if k == 2:
                    s.append(rect(f"{zid}_edge_z", "+z", (X_BS_OUT, X_BS_IN), us, Z_HIGH, SILVER,
                                  "DERIVED", SRC_CAD, "zone piece of v2 surface backstop_edge_z"))
                at = [r((X_BS_OUT + X_BS_IN) / 2), r((us[0] + us[1]) / 2),
                      r((zs[0] + zs[1]) / 2)]
            w, h = us[1] - us[0], zs[1] - zs[0]
            mass = [{"what": f"{label} zone {mm(w)} x {mm(h)} x 15.875", "material": "al6061",
                     "size_m": [r(w), r(h), thick], "tag": "DERIVED", "src": SRC_CAD}]
            if zid == "bstop_y2z1":
                mass.append({"what": "strap copper and the backstop end fitting",
                             "material": "copper", "mass_kg": 0.145, "tag": "ASSUMED",
                             "note": "as v2 (half of the 0.29 kg strap copper of the baseline); "
                                     "on the zone that holds the end fitting (see conductor "
                                     "strap_camera)"})
            mass.append(lump_item(lump_per_zone, 6))
            names = {1: "low", 2: "high"}
            nodes.append({
                "id": zid,
                "label": f"{label} zone {axis}{i} z{k} ({v2ids[i - 1]}, {names[k]})",
                "group": "structure", "view_xy": [col0 + i - 1, 13 - k], "at_m": at,
                "mass": mass, "surfaces": s,
            })
    return nodes


def wall_conductors(prefix, axis, lines_u, lines_z, thick):
    out = []
    zid = lambda i, k: f"{prefix}_{axis}{i}z{k}"  # noqa: E731
    note = "k t w / L of the 15.875 mm plate, zone centre to zone centre"
    for k in range(1, 3):
        for i in range(1, 3):
            out.append({"id": f"{zid(i, k)}_{axis}{i + 1}z{k}", "a": zid(i, k),
                        "b": zid(i + 1, k),
                        "parts": [bar(f"zone to zone along {axis}", lines_z[k] - lines_z[k - 1],
                                      thick, (lines_u[i + 1] - lines_u[i - 1]) / 2, note)]})
    for i in range(1, 4):
        out.append({"id": f"{zid(i, 1)}_{axis}{i}z2", "a": zid(i, 1), "b": zid(i, 2),
                    "parts": [bar("zone to zone along z", lines_u[i] - lines_u[i - 1], thick,
                                  (lines_z[2] - lines_z[0]) / 2, note)]})
    return out


# --------------------------------------------------------------------------------- joints
SRC_BOLT = "research/pc_mount_and_deck.md 3"


def m4_thread_leg(shank_half: float):
    return [
        gpart("M4 shank, bolt node to the middle of the thread engagement",
              K_A2 * M4_AS / shank_half, "DERIVED",
              f"k A / L: 14.4 W/m/K x 8.78 mm2 (M4 stress area) / {mm(shank_half)} mm (half of "
              "the conduction length from the head seat to the middle of the 6 mm engagement)"),
        gpart("thread contact, screw to helical insert", H_THREAD * A_THREAD_M4, "ASSUMED",
              f"h {H_THREAD:g} W/m2/K (ASSUMED, loaded flanks) x {A_THREAD_M4 * 1e6:.1f} mm2 "
              "(cylinder at the 3.545 mm pitch diameter over the 6 mm = 1.5 d engagement)"),
        gpart("thread contact, helical insert (18-8, locking) to the aluminium part",
              H_THREAD * A_INSERT_M4, "ASSUMED",
              f"h {H_THREAD:g} W/m2/K (ASSUMED) x {A_INSERT_M4 * 1e6:.1f} mm2 (cylinder at the "
              "4.9 mm pitch diameter of the insert over 6 mm); the wire of the insert itself is "
              "neglected"),
    ]


def m4_zone_part():
    return gpart("bare Al-Al contact in the clamped zone around the bolt", G_ZONE_M4, "ASSUMED",
                 f"h {H_AL_AL:g} W/m2/K (ASSUMED; 3000 / 7000 / 20000 in the research note) x "
                 f"{A_ZONE_M4 * 1e6:.1f} mm2 (annulus 10 mm = 2.5 d outside, 4.5 mm clearance "
                 "hole inside); 2.0 N m and nut factor 0.2 give 2.5 kN and 40 MPa in the zone "
                 "(ASSUMED). Faying faces bare or conversion coated, no tape, no anodize. The "
                 "foot outside the zone is taken as not in contact", SRC_BOLT)


def m4_constr_part(what):
    return gpart(what, G_CONSTR_M4, "DERIVED",
                 "4 k a = 4 x 167 W/m/K x 5 mm: constriction from the 10 mm contact zone into a "
                 "thick part (disc on a half space)")


def sheet_constr(what, thick, pitch, sides):
    """2-D constriction in a thin sheet from a 10 mm zone into a strip one pitch wide."""
    a = M4_ZONE_D / 2
    g = sides * math.pi * K_AL * thick / math.log(1.0 / math.sin(math.pi * a / pitch))
    side = "both sides of the bolt line" if sides == 2 else "one side (the bolt line is at the edge)"
    return gpart(what, g, "DERIVED",
                 f"in-plane constriction in the {mm(thick)} mm sheet from the 10 mm zone into "
                 f"a strip one bolt share wide: G = {sides} pi k t / ln(1 / sin(pi a / p)), a "
                 f"5 mm, p {mm(pitch)} mm, {side}")


def fh_head_leg(shank_half):
    return [
        gpart("contact, 90 deg countersunk head on its seat in the plate", H_STEEL * A_CONE_M4,
              "ASSUMED",
              f"h {H_STEEL:g} W/m2/K (ASSUMED, steel on aluminium; 3000 to 10000 in the "
              f"research note) x {A_CONE_M4 * 1e6:.1f} mm2 (cone between 4.5 and 8.96 mm)",
              SRC_BOLT),
        gpart("M4 shank, head seat to bolt node", K_A2 * M4_AS / shank_half, "DERIVED",
              f"k A / L: 14.4 W/m/K x 8.78 mm2 / {mm(shank_half)} mm (half of the conduction "
              "length from the middle of the head seat to the middle of the engagement)"),
    ]


def shcs_head_leg(shank_half, seat):
    return [
        gpart(f"contact, washer on {seat}", H_STEEL * A_WASHER_M4, "ASSUMED",
              f"h {H_STEEL:g} W/m2/K (ASSUMED) x {A_WASHER_M4 * 1e6:.1f} mm2 (washer 8 / 4.3)",
              SRC_BOLT),
        gpart("18-8 flat washer 8 / 4.3 x 0.8, through the thickness",
              K_A2 * A_WASHER_M4 / T_WASHER, "DERIVED",
              f"k A / t: 14.4 W/m/K x {A_WASHER_M4 * 1e6:.1f} mm2 / 0.8 mm"),
        gpart("contact, socket head on the washer", H_STEEL * A_HEAD_M4, "ASSUMED",
              f"h {H_STEEL:g} W/m2/K (ASSUMED) x {A_HEAD_M4 * 1e6:.1f} mm2 (annulus 7 / 4.5)",
              SRC_BOLT),
        gpart("M4 shank, head to bolt node", K_A2 * M4_AS / shank_half, "DERIVED",
              f"k A / L: 14.4 W/m/K x 8.78 mm2 / {mm(shank_half)} mm (half of the conduction "
              "length from under the head to the middle of the engagement)"),
    ]


def foot_joint(jid, note, bolts, pitch_plate, strip_w, strip_t, strip_len, wall, constr_what):
    """Plate to a wall: M4 flat head from below through the plate into the wall's bottom edge."""
    half = ((T_PLATE - 0.00124) + M4_ENGAGE / 2) / 2
    contact = [
        sheet_constr("constriction in the mounting plate", T_PLATE, pitch_plate, 2),
        m4_zone_part(),
        m4_constr_part(constr_what),
        bar(f"{wall}, foot to the centre of the zone, one bolt share wide", strip_w, strip_t,
            strip_len, f"k t w / L: the share of one bolt {mm(strip_w)} mm wide, from the "
            f"faying face to the zone centre {mm(strip_len)} mm above it"),
    ]
    return {"id": jid, "fastener": "m4x12_fh", "tag": "ASSUMED", "note": note,
            "head": fh_head_leg(half), "thread": m4_thread_leg(half), "contact": contact,
            "bolts": bolts}


def build_joints(deck: dict):
    """The seven joints; `deck` is one entry of DECK_FINISHES (wording of plate_deck only)."""
    joints = []
    common = ("M4 x 12 flat head (ISO 10642, A2-70) from below through a countersunk 4.5 mm "
              "hole of the 4.762 mm plate into a locking helical insert (6 mm = 1.5 d) in the "
              "bottom edge of the wall. Direction: the plate is thinner than 1.5 d, so the "
              "thread is in the wall and the plate keeps its CAD thickness; the head is flush "
              "because only 1.6 mm separates the plate from the deck. Bolt pattern invented "
              "(the CAD part is one piece): ASSUMED. No isolator: the structure is one "
              "radiator and the strap puts the camera heat into it, so its parts are kept at "
              "one temperature as far as bare joints allow. Kick-load strength not analysed. ")
    # port kickplate, aft leg: x -95.25 to -17.225 drawn, -22.2 in the CAD
    xs = [-0.08525, -0.03225]
    joints.append(foot_joint(
        "plate_kport_aft",
        common + "Aft leg of the port kickplate (78 mm drawn, 73 mm in the CAD): 2 bolts on "
        "the centre line of the 12.7 mm foot rail (y -76.2), 10 mm from each end of the CAD "
        "leg, pitch 53 mm (13 d). Two bolts per leg because the cut-out splits the foot into "
        "two separate legs and one bolt cannot hold a leg against turning",
        [{"at_m": [x, Y_PORT_OUT, Z_TOP], "a": plate_zone_at(x, Y_PORT_OUT), "b": "kport_x1z1"}
         for x in xs],
        (KPX[1] - KPX[0]) / 2, (KPX[1] - KPX[0]) / 2, T_PORT, (KPZ[1] - KPZ[0]) / 2,
        "port kickplate web", "constriction into the 12.7 mm foot rail"))
    xs = [0.091, 0.1063]
    joints.append(foot_joint(
        "plate_kport_fwd",
        common + "Forward leg of the port kickplate (36.5 mm drawn, 31.5 mm in the CAD): 2 "
        "bolts on the centre line of the foot rail, 8 mm (2 d) from each end of the CAD leg, "
        "pitch 15.3 mm (3.8 d)",
        [{"at_m": [x, Y_PORT_OUT, Z_TOP], "a": plate_zone_at(x, Y_PORT_OUT), "b": "kport_x3z1"}
         for x in xs],
        (KPX[3] - KPX[2]) / 2, (KPX[3] - KPX[2]) / 2, T_PORT, (KPZ[1] - KPZ[0]) / 2,
        "port kickplate web", "constriction into the 12.7 mm foot rail"))
    # starboard kickplate: foot 209.55 x 15.875
    xs = [-0.08525, -0.02205, 0.04115, 0.10435]
    yc = (Y_STBD_IN + Y_STBD_OUT) / 2
    joints.append(foot_joint(
        "plate_kstbd",
        common + "Starboard kickplate, foot 209.55 x 15.875: 4 bolts on the centre line (y "
        "60.69, edge distance 7.9 mm = 2 d), 10 mm from each end, pitch 63.2 mm (16 d)",
        [{"at_m": [x, r(yc), Z_TOP], "a": plate_zone_at(x, yc),
          "b": f"kstbd_x{index_of(KSX, x)}z1"} for x in xs],
        0.0632, (KSX[3] - KSX[0]) / 4, T_STBD, (KSZ[1] - KSZ[0]) / 2,
        "starboard kickplate", "constriction into the 15.875 mm wall"))
    # backstop: foot 122.6 x 15.875
    ys = [(BY[n] + BY[n + 1]) / 2 for n in range(3)]
    xc = (X_BS_OUT + X_BS_IN) / 2
    joints.append(foot_joint(
        "plate_bstop",
        common + "Backstop, foot 122.6 x 15.875: 3 bolts on the centre line (x -87.31), one "
        "under the centre of each backstop zone, pitch 40.9 mm (10 d), 20.4 mm from the ends",
        [{"at_m": [r(xc), r(y), Z_TOP], "a": plate_zone_at(xc, y), "b": f"bstop_y{n + 1}z1"}
         for n, y in enumerate(ys)],
        BY[1] - BY[0], BY[1] - BY[0], T_BS, (BZ[1] - BZ[0]) / 2,
        "backstop", "constriction into the 15.875 mm wall"))

    # kickplate to backstop: 4 bolts per side through the kickplate into the backstop end
    zs = [0.024762, 0.073262, 0.121762, 0.170262]
    share = (Z_HIGH - Z_TOP) / 4
    bs_strip = bar("backstop, end face to the centre of its outer zone, one bolt share wide",
                   share, T_BS, (BY[1] - BY[0]) / 2,
                   f"k t w / L: {mm(share)} mm (190.5 / 4) x 15.875 mm over {mm((BY[1] - BY[0]) / 2)} mm")
    kb = ("through the kickplate into a locking helical insert (6 mm = 1.5 d) in the end face of "
          "the 15.875 mm backstop (x -87.31, edge distance 7.9 mm = 2 d). 4 bolts at z 24.8, "
          "73.3, 121.8, 170.3 (pitch 48.5 mm = 12 d; the lowest clears the foot bolts and the "
          "foot rail). Pattern invented: ASSUMED. No isolator (see plate_kstbd). ")
    grip = T_WASHER + T_PORT
    half = (grip + M4_ENGAGE / 2) / 2
    x1 = (KPX[0] + KPX[1]) / 2
    joints.append({
        "id": "kport_bstop", "fastener": "m4x16_shcs", "tag": "ASSUMED",
        "note": "M4 x 16 socket head (ISO 4762, A2-70) with a flat washer on the outer face of "
                "the 6.35 mm port kickplate, " + kb,
        "head": shcs_head_leg(half, "the outer face of the port kickplate"),
        "thread": m4_thread_leg(half),
        "contact": [
            sheet_constr("constriction in the port kickplate web", T_PORT, share, 1),
            bar("port kickplate web, bolt line to the centre of the aft zone, one bolt share "
                "wide", share, T_PORT, x1 - xc,
                f"k t w / L: {mm(share)} mm x 6.35 mm over {mm(x1 - xc)} mm (x -87.31 to "
                f"{mm(x1)})"),
            m4_zone_part(),
            m4_constr_part("constriction into the end of the 15.875 mm backstop"),
            bs_strip,
        ],
        "bolts": [{"at_m": [r(xc), Y_PORT_OUT, z], "a": f"kport_x1z{index_of(KPZ, z)}",
                   "b": f"bstop_y1z{index_of(BZ, z)}"} for z in zs],
    })
    cbore = 0.0045
    grip = T_WASHER + T_STBD - cbore
    half = (grip + M4_ENGAGE / 2) / 2
    x1 = (KSX[0] + KSX[1]) / 2
    joints.append({
        "id": "kstbd_bstop", "fastener": "m4x20_shcs", "tag": "ASSUMED",
        "note": "M4 x 20 socket head (ISO 4762, A2-70) with a flat washer in a counterbore 8.5 "
                "x 4.5 mm of the 15.875 mm starboard kickplate (the heads must be below the "
                "outer face: the inboard wall of the housing is 2 mm away), " + kb,
        "head": shcs_head_leg(half, "the floor of the counterbore"),
        "thread": m4_thread_leg(half),
        "contact": [
            m4_constr_part("constriction into the 15.875 mm starboard kickplate"),
            bar("starboard kickplate, bolt line to the centre of the aft zone, one bolt share "
                "wide", share, T_STBD, x1 - xc,
                f"k t w / L: {mm(share)} mm x 15.875 mm over {mm(x1 - xc)} mm"),
            m4_zone_part(),
            m4_constr_part("constriction into the end of the 15.875 mm backstop"),
            bs_strip,
        ],
        "bolts": [{"at_m": [r(xc), Y_STBD_OUT, z], "a": f"kstbd_x1z{index_of(KSZ, z)}",
                   "b": f"bstop_y3z{index_of(BZ, z)}"} for z in zs],
    })

    # plate to deck: #8-32 A286 with G10 washers, threaded into the deck (the mount)
    stack = T_WASHER + T_G10 + T_PLATE + T_G10
    half = (stack + N8_ENGAGE / 2) / 2
    g_face = H_POLY * A_G10
    g_bulk = K_G10 * A_G10 / T_G10
    face_note = (f"h {H_POLY:g} W/m2/K (ASSUMED; 300 / 1000 / 3000) x {A_G10 * 1e6:.1f} mm2 "
                 "(washer 9.525 / 4.5 mm)")
    bulk_note = f"k A / t: 0.56 W/m/K x {A_G10 * 1e6:.1f} mm2 / 1.6 mm"
    src4 = "research/pc_mount_and_deck.md 4"
    y1, y2, y3, y4, y5 = DECK_ROWS
    holes = [(-0.1016, y1), (0.0, y1), (0.1016, y1), (-0.1016, y2), (-0.1016, y3),
             (-0.1016, y4), (0.1016, y4), (-0.1016, y5), (0.1016, y5)]  # order frozen
    joints.append({
        "id": "plate_deck", "fastener": "n8x5_8_a286", "tag": "ASSUMED",
        "src": "INPUTS 2.4, 13.4; research/pc_mount_and_deck.md 4; " + deck["src"],
        "note": "Mount of the plate on the pallet-carrier deck (fixed interface): #8-32 x 5/8 "
                "A286 socket head from the top of the plate into the 18-8 helical inserts of "
                "the deck (Aegis, INPUTS 2.4 answer 2), isolated by payload hardware (owner "
                "2026-12-01): a G10 shoulder washer 9.525 / 4.5 x 1.6 mm under an 18-8 flat "
                "washer under the head, its sleeve in the 6.4 mm plate hole (no contact "
                "counted), and a G10 washer 9.525 / 4.5 x 1.6 mm between plate and deck. The "
                "1.6 mm washer is what stands between plate and deck: the gap is 1.6 mm (not "
                "drawn; the plate bottom stays at z = 0). Deck face: " + deck["what"] + " ("
                + deck["basis"] + "). No term of this joint depends on the deck finish: the "
                "deck-side contact is G10 on metal, the same polymer-face h as on the plate "
                "side (research/pc_mount_and_deck.md 4, no film term), " + deck["film"] + "; "
                "the bolt path goes head, shank, insert, hole, and the threaded holes are "
                "conversion coated in either reading (Aegis, INPUTS 2.4 answer 2). The deck "
                "finish enters only the gap-radiation legs plate_y*x*_gap. Hole grid DERIVED "
                "from the vendor "
                "STEP and the owner's statement of 2026-12-03 (connection tubes at the "
                "starboard end, s = -1): site x 0, +/-50.8, +/-101.6 mm, site y +206.36, "
                "+130.16, +53.96, -22.24, -98.44, -174.64, -208.29 mm. The graph is designed "
                "for the placement of environments/on_spirit_n1.json: body y = site y + 60.34 "
                "mm, the only offset that puts the 20 base-plate holes of the owner's CAD (body "
                "y +/-38.1, +/-114.3 mm) on the deck rows; the rows under the 381 mm plate are "
                "body y -114.3, -38.1, +38.1, +114.3, +190.5 mm. On environments/"
                "on_facility_v2.json (placement 63.5 mm) the bolts sit 3.16 mm off the real "
                "holes, which changes nothing thermally: a mount leg has no position in the "
                "environment. Which holes are used is ASSUMED: 9 of the 25 under the plate, on "
                "the two edge columns x +/-101.6 next to the walls that stiffen the plate: the "
                "port margin row at y -114.3 (x -101.6, 0, +101.6; 12.7 mm = 3 d from the port "
                "edge, the washer 27 mm outboard of the foot rail of the port kickplate), the "
                "rear margin "
                "behind the backstop (x -101.6 at y -38.1 and +38.1; 12.7 mm from the aft edge, "
                "6.35 mm from the outer face of the backstop, so the 9.525 mm washer clears it "
                "by 1.6 mm; 18.2 and 15.4 mm from the nearest foot bolt of the backstop), and "
                "four in the housing floor (x +/-101.6 at y +114.3 and +190.5; 12.7 mm inside "
                "the end walls of the housing, under the roof at z 80.6 and 52.9 mm). Not "
                "used: the holes under the motor housing, the stage and the imaging head (no "
                "tool access), and (+101.6, -38.1), (+101.6, +38.1), which fall on the hole "
                "tabs of the launch lock (CAD tabs at (101.56, -40.6) and (101.56, +38.2) after "
                "the v2 half turn). The four housing-floor bolts need access inside the "
                "housing (open question). Head and thread legs make the bolt path, the contact "
                "is the washer between plate and deck",
        "head": [
            gpart("contact, plate top to the G10 shoulder washer", g_face, "ASSUMED", face_note,
                  src4),
            gpart("G10 shoulder washer, flange through the thickness", g_bulk, "DERIVED",
                  bulk_note, src4),
            gpart("contact, G10 washer to the 18-8 flat washer", g_face, "ASSUMED", face_note,
                  src4),
            gpart("18-8 flat washer 9.5 / 4.5 x 0.8, through the thickness",
                  K_A2 * A_G10 / T_WASHER, "DERIVED",
                  f"k A / t: 14.4 W/m/K x {A_G10 * 1e6:.1f} mm2 / 0.8 mm"),
            gpart("contact, socket head on the flat washer", H_STEEL * A_HEAD_N8, "ASSUMED",
                  f"h {H_STEEL:g} W/m2/K (ASSUMED; 3000 to 10000) x {A_HEAD_N8 * 1e6:.1f} mm2 "
                  "(annulus 6.9 / 4.4 mm)", SRC_BOLT),
            gpart("#8 shank, head to bolt node", K_A286 * N8_AS / half, "DERIVED",
                  f"k A / L: 13 W/m/K (A286) x 9.03 mm2 / {mm(half)} mm: half of the conduction "
                  f"length {mm(2 * half)} mm = 0.8 washer + 1.6 G10 + 4.762 plate + 1.6 G10 + "
                  f"{mm(N8_ENGAGE / 2)} (half of the 1.5 d engagement)", SRC_BOLT),
        ],
        "thread": [
            gpart("#8 shank, bolt node to the middle of the thread engagement",
                  K_A286 * N8_AS / half, "DERIVED",
                  f"k A / L: 13 W/m/K x 9.03 mm2 / {mm(half)} mm (the other half)", SRC_BOLT),
            gpart("thread contact, A286 screw to the 18-8 insert of the deck",
                  H_THREAD * A_THREAD_N8, "ASSUMED",
                  f"h {H_THREAD:g} W/m2/K (ASSUMED) x {A_THREAD_N8 * 1e6:.1f} mm2 (cylinder at "
                  f"the 3.65 mm pitch diameter over {mm(N8_ENGAGE)} mm = 1.5 d)"),
            gpart("thread contact, insert to the conversion-coated hole of the deck",
                  H_THREAD * A_INSERT_N8, "ASSUMED",
                  f"h {H_THREAD:g} W/m2/K (ASSUMED) x {A_INSERT_N8 * 1e6:.1f} mm2; the holes are "
                  "conversion coated, not anodized (Aegis)"),
        ],
        "contact": [
            gpart("contact, plate bottom to the G10 washer", g_face, "ASSUMED", face_note, src4),
            gpart("G10 washer 9.525 / 4.5 x 1.6 between plate and deck, through the thickness",
                  g_bulk, "DERIVED", bulk_note, src4),
            gpart("contact, G10 washer to the " + deck["face"], g_face, "ASSUMED",
                  face_note + "; the h of the polymer face, the same on either deck finish: "
                  + deck["film"], src4),
        ],
        "bolts": [{"at_m": [x, y, 0.0], "a": plate_zone_at(x, y), "b": "mount"}
                  for x, y in holes],
    })
    return joints


def gap_total(e_bottom: float, e_deck: float) -> float:
    """Gap radiation of the whole footprint, W/K, linearised at T_REF."""
    return e_gap(e_bottom, e_deck) * H_BLACK * A_FOOT


def gap_legs(deck: dict):
    """The 15 gap-radiation mount legs; `deck` is one entry of DECK_FINISHES."""
    e_deck = deck["emittance"]
    e_eff = e_gap(E_BOTTOM, e_deck)
    out = []
    for j in range(1, 6):
        for i in range(1, 4):
            area = (PX[i] - PX[i - 1]) * (PY[j] - PY[j - 1])
            out.append({
                "id": f"{plate_id(j, i)}_gap", "a": plate_id(j, i), "b": "mount",
                "parts": [gpart(
                    "radiation across the 1.6 mm gap, plate bottom to deck",
                    e_eff * H_BLACK * area, "ASSUMED",
                    f"mount leg, linearised: e_eff x 4 sigma T^3 x A = {e_eff:.4f} x "
                    f"{H_BLACK:.3f} W/m2/K x {area * 1e6:.0f} mm2 (the zone; the 15 zones sum "
                    f"to the 228.6 x 381 mm footprint, {gap_total(E_BOTTOM, e_deck):.4f} W/K in "
                    f"all). e_eff = 1 / (1/{E_BOTTOM} + 1/{e_deck} - 1). Deck: {deck['what']}, "
                    f"e {e_deck}; {deck['basis']}. Plate bottom: chemical conversion coat, e "
                    f"{E_BOTTOM} (ASSUMED; the owner leaves this finish free). On this deck "
                    f"the whole footprint gives {gap_total(0.03, e_deck):.3f} to "
                    f"{gap_total(0.05, e_deck):.3f} W/K with a polished bottom (e 0.03 to "
                    f"0.05), {gap_total(E_BOTTOM, e_deck):.3f} W/K as built here and "
                    f"{gap_total(0.80, e_deck):.3f} W/K with an anodized bottom (e 0.80). The "
                    f"value holds for the carrier deck only: environments/on_facility_v2.json "
                    f"(deck e 0.79) and the old transfer and worksite files (payload straight "
                    f"on a tray of e 0.84) face a surface on which this leg would be "
                    f"{e_gap(E_BOTTOM, 0.79) / e_eff:.2f} and {e_gap(E_BOTTOM, 0.84) / e_eff:.2f} "
                    f"times this value; the graph carries one value. T = {T_REF:g} K; a "
                    "conductor is linear, so the value is 0.64 of this at 253 K and 1.28 at "
                    "318 K. Washer areas not subtracted (0.7 percent)",
                    "research/pc_mount_and_deck.md 4; " + deck["src"])]})
    return out


# ---------------------------------------------------------------------------------- build
def build_graph(deck_finish: str = DECK_FINISH) -> dict:
    """The v3_a1 graph as a new dict: graphs/v2.json with assembly 1 replaced.

    Step one of the v3 chain. Reads graphs/v2.json and nothing else, writes nothing and prints
    nothing; every call returns a fresh dict that the caller may change. The dict holds the
    values this script computed, before `thermal.py fmt` (same content as v3_a1.json).
    `deck_finish` names an entry of DECK_FINISHES; the default is the switch DECK_FINISH.
    """
    deck = DECK_FINISHES[deck_finish]
    graph = json.loads((ROOT / "graphs" / "v2.json").read_text(encoding="utf-8"))
    removed = {"plate", "kick_port", "kick_stbd_jetson", "kick_stbd_rest", "backstop"}

    fasteners = {
        "m4x12_fh": {"material": "a2_70", "mass_kg": 0.0013, "tag": "ASSUMED",
                     "note": "M4 x 12 countersunk socket screw ISO 10642, A2-70 (18-8); "
                             "catalogue mass about 1.3 g; into a locking helical insert"},
        "m4x16_shcs": {"material": "a2_70", "mass_kg": 0.0023, "tag": "ASSUMED",
                       "note": "M4 x 16 socket head ISO 4762, A2-70, with one flat washer; "
                               "about 2.3 g"},
        "m4x20_shcs": {"material": "a2_70", "mass_kg": 0.0027, "tag": "ASSUMED",
                       "note": "M4 x 20 socket head ISO 4762, A2-70, with one flat washer; "
                               "about 2.7 g"},
        "n8x5_8_a286": {"material": "a286", "mass_kg": 0.003, "tag": "ASSUMED",
                        "note": "#8-32 x 5/8 in socket head, A286 (Aegis: A286 into 18-8 "
                                "inserts), with its flat washer and two G10 washers; about 3 g"},
    }
    joints = build_joints(deck)
    bolt_mass = sum(fasteners[j["fastener"]]["mass_kg"] * len(j["bolts"]) for j in joints)
    lump_part = (0.30 - bolt_mass) / 4

    new_nodes = (plate_nodes(lump_part / 15) + kport_nodes(lump_part / 5)
                 + wall_nodes("kstbd", "Starboard kickplate", "x", KSX, KSZ, T_STBD,
                              lump_part / 6, 14, ["aft", "middle", "forward"])
                 + wall_nodes("bstop", "Backstop", "y", BY, BZ, T_BS, lump_part / 6, 10,
                              ["port", "centre", "starboard"]))
    nodes = []
    placed = False
    for node in graph["nodes"]:
        if node["id"] in removed:
            if not placed:
                nodes += new_nodes
                placed = True
            continue
        nodes.append(node)
    graph["nodes"] = nodes

    # conductors: drop the v2 lumped joints of this assembly, re-attach the others
    dropped = {"backstop_port", "backstop_stbd", "port_plate", "stbd_plate", "stbd_spread"}
    reattach = {
        "housing_plate_j": ("b", "plate_y4x1",
                            "v3 assembly 1: re-attached from the v2 node plate to the plate "
                            "zone under the centre of the -x housing half (x -57, y 162); the "
                            "four joints stand on the wall feet around it, not redesigned here"),
        "housing_plate_e": ("b", "plate_y4x3",
                            "v3 assembly 1: re-attached from the v2 node plate to the plate "
                            "zone under the centre of the +x housing half (x +57, y 162)"),
        "lock_plate": ("b", "plate_y2x3",
                       "v3 assembly 1: re-attached from the v2 node plate to the plate zone "
                       "under the lock (x 62.7 to 94.1, centre y +0.9). Hole tabs of the CAD "
                       "part after its half turn: (101.6, -40.6) and (56.0, -1.2) on this zone, "
                       "(101.6, +38.2) on plate_y3x3"),
        "shield_plate": ("b", "plate_y2x3",
                         "v3 assembly 1: re-attached from the v2 node plate to the plate zone "
                         "under the centre of the blocking plate (x 112.3, y -52.9 to 45.9)"),
        "strap_camera": ("b", "bstop_y2z1",
                         "v3 assembly 1: re-attached from the v2 node backstop to the centre, "
                         "low zone of the backstop. ASSUMED position: at the slot of the CAD "
                         "back wall (y -15.6 to -1.5, z 44.9 to 70.1), which is opposite the "
                         "camera end fitting; the strap and its backstop fitting are not in "
                         "the CAD"),
    }
    conductors = []
    for cond in graph["conductors"]:
        cid = cond["id"]
        if cid in dropped:
            continue
        if cid == "housing_plate":
            v2bolt, v2bar = cond["parts"]
            for suffix, zone, x in (("aft", "plate_y1x2", 4.9), ("fwd", "plate_y1x3", 55.7)):
                bolt = dict(v2bolt, count=1)
                bolt["note"] = (v2bolt["note"] + f". v3 assembly 1: the v2 conductor "
                                "housing_plate (2 bolts to the node plate) is written as two "
                                f"conductors of one bolt each; this bore is at x {x}, y -68.3 "
                                "(CAD: motor housing bores 25.4 mm either side of the housing "
                                "centre). The sum of the two is the v2 conductance")
                half_bar = dict(v2bar, section_m=[0.0475, 0.042])
                half_bar["what"] = "housing block, centre to base, half of the 95 mm section"
                conductors.append({"id": f"housing_plate_{suffix}", "a": "motor_housing",
                                   "b": zone, "parts": [bolt, half_bar]})
            continue
        if cid in reattach:
            end, zone, note = reattach[cid]
            cond = dict(cond)
            cond[end] = zone
            cond["note"] = note
        conductors.append(cond)
    conductors += plate_conductors() + kport_conductors()
    conductors += wall_conductors("kstbd", "x", KSX, KSZ, T_STBD)
    conductors += wall_conductors("bstop", "y", BY, BZ, T_BS)
    conductors += gap_legs(deck)
    graph["conductors"] = conductors
    graph["fasteners"] = fasteners
    graph["joints"] = joints

    graph["materials"]["a2_70"] = {
        "cp_j_per_kg_k": 500.0, "k_w_per_m_k": K_A2, "rho_kg_per_m3": 8000.0, "tag": "ASSUMED",
        "src": "INPUTS 8.4",
        "note": "18-8 (A2-70) stainless screws of the free joints (owner: metric, 18-8 or 316); "
                "k 14.4 W/m/K is the VERIFIED 304 value of INPUTS 8.4; cp and density ASSUMED"}
    graph["materials"]["a286"] = {
        "cp_j_per_kg_k": 460.0, "k_w_per_m_k": K_A286, "rho_kg_per_m3": 7940.0, "tag": "ASSUMED",
        "src": "research/pc_mount_and_deck.md 3",
        "note": "A286 screws of the deck interface (Aegis); k 13 W/m/K at 20 C VERIFIED in the "
                "research note; cp and density ASSUMED"}

    graph["mount"] = {"footprint": dict(
        graph["mount"]["footprint"],
        note=graph["mount"]["footprint"]["note"] + ". v3 assembly 1: mount.node is removed; "
        "the path to the carrier is the joint plate_deck and the 15 gap-radiation legs "
        "plate_y*x*_gap. The footprint (unchanged) is the hole in the deck or tray")}

    total = 0.0
    for node in graph["nodes"]:
        for item in node["mass"]:
            if "mass_kg" in item:
                total += item["mass_kg"]
            else:
                a, b, c = item["size_m"]
                rho = graph["materials"][item["material"]]["rho_kg_per_m3"]
                total += a * b * c * rho
    total += bolt_mass
    graph["totals"]["mass_kg"] = round(total, 3)
    graph["totals"]["note"] += (
        f". v3 assembly 1: {total:.3f} kg = v2 8.383 kg + 0.025 kg for the foot rail of the "
        f"port kickplate; the {sum(len(j['bolts']) for j in joints)} bolts of the joints "
        f"({bolt_mass:.4f} kg) are taken out of the 0.30 kg lump of fasteners and harness")

    graph["name"] = "v3_a1"
    graph["description"] = (
        "DRAFT, v3 assembly 1 of 5 (mounting plate, port kickplate, starboard kickplate, "
        "backstop, mount on the pallet-carrier deck), built on graphs/v2.json by "
        "design/v3_drafts/a1_plates/build_v3_a1.py. The four parts are separate bolted parts "
        "(owner) and are split into coarse zones: mounting plate 5 rows along y by 3 columns "
        "along x (plate_y1x1 to plate_y5x3; rows from port, columns from aft), port kickplate "
        "5 zones around its cut-out (kport_x1z1, x1z2, x2z2, x3z2, x3z1), starboard kickplate 3 "
        "x 2 (kstbd_x1z1 to kstbd_x3z2), backstop 3 x 2 (bstop_y1z1 to bstop_y3z2). Zones of "
        "one part are tied by in-plane conductors (k t w / L). Every bolt is a node: joints "
        "plate_kport_aft, plate_kport_fwd, plate_kstbd, plate_bstop, kport_bstop, kstbd_bstop "
        "(M4 A2-70 into locking helical inserts, bare faying faces) and plate_deck (9 of the "
        "#8-32 deck holes, A286, G10 washers, threaded into the mount). The graph has no "
        "mount.node: the path to the carrier is plate_deck plus 15 gap-radiation mount legs. "
        "The carrier deck face is taken as " + deck["what"] + " (the switch DECK_FINISH of the "
        "build script; it enters the gap-radiation legs only). "
        "The conductors of the other assemblies are re-attached to zones and otherwise as v2. "
        "Parent description: " + graph["description"])
    return graph


# ---------------------------------------------------------------------------------- main
def main() -> None:
    graph = build_graph()
    out = HERE / "v3_a1.json"
    out.write_text(json.dumps(graph, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    bolt_mass = sum(graph["fasteners"][j["fastener"]]["mass_kg"] * len(j["bolts"])
                    for j in graph["joints"])
    print(f"mass {graph['totals']['mass_kg']:.3f} kg; bolts {bolt_mass:.4f} kg; "
          f"lump per part {(0.30 - bolt_mass) / 4:.5f} kg")
    report(graph)


def report(graph: dict) -> None:
    """Per-joint table: one bolt's branches and the joint total; the mount and its bracket."""
    print("\njoint, bolts, head, thread, bolt path, contact per bolt, per bolt, total (W/K)")
    for j in graph["joints"]:
        n = len(j["bolts"])
        head, thread, contact = series(j["head"]), series(j["thread"]), series(j["contact"])
        path = 1.0 / (1.0 / head + 1.0 / thread)
        print(f"{j['id']:16s} {n:2d}  {head:.5f}  {thread:.5f}  {path:.5f}  {contact:.5f}  "
              f"{path + contact:.5f}  {n * (path + contact):.4f}")
        zone_only = [p for p in j["contact"] if "clamped zone" in p.get("what", "")
                     or "between plate and deck" in p.get("what", "")]
        if zone_only:
            print(f"  contact zone alone {zone_only[0]['g_w_per_k']:.4f} W/K per bolt")
        if j["id"] == "plate_deck":
            gap = sum(c["parts"][0]["g_w_per_k"] for c in graph["conductors"]
                      if c["id"].endswith("_gap"))
            print(f"  mount as written: bolt paths {n * path:.4f} + washer contacts "
                  f"{n * contact:.4f} + gap radiation (15 legs) {gap:.4f} = "
                  f"{n * (path + contact) + gap:.4f} W/K")
            bolts = n * (path + contact)
            print("  plate-bottom bracket (gap radiation, mount total; W/K):")
            for name, deck in DECK_FINISHES.items():
                mark = "  <- DECK_FINISH" if name == DECK_FINISH else ""
                print(f"   deck {name} e {deck['emittance']}:{mark}")
                for label, e in (("polished 0.03", 0.03), ("polished 0.05", 0.05),
                                 (f"conversion coat {E_BOTTOM}", E_BOTTOM),
                                 ("anodized 0.80", 0.80)):
                    g = gap_total(e, deck["emittance"])
                    print(f"     bottom {label:22s} e_eff {e_gap(e, deck['emittance']):.4f}  "
                          f"gap {g:.4f}  mount {bolts + g:.4f}")


if __name__ == "__main__":
    main()

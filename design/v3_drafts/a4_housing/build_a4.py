"""Assembly 4 of v3: the Jetson and EPS enclosure (radiator plate with walls).

Owner (2026-12-03): the Jetson and the EPS are mounted into the radiative plate with the bolts
each board gives access to; the radiative plate keeps its walls; a separate EPS housing does not
exist. This script replaces the v2 nodes housing_jetson, housing_eps and jetson_radiator by

    hsg_roof_y1x1 .. hsg_roof_y3x2   the radiator plate (roof), 3 rows down the slope by 2 columns
    hsg_roof_pad                     the pedestal under the Jetson gap pad (the cooled surface)
    hsg_wall_inb_x1, _x2             inboard wall (next to the starboard kickplate), two zones
    hsg_wall_outb_x1, _x2            outboard wall, two zones
    hsg_wall_end_xm, _xp             the two end walls

keeps jetson, jetson_carrier and eps, and writes the conductors and the bolted joints between
them (every bolt a node). Nothing outside these nodes and their conductors is touched.

Use:
    from build_a4 import apply
    graph = apply(graph)             # graph: the assembly-1 graph as a dict; returns a new dict

or, from the repository root:
    python design/v3_drafts/a4_housing/build_a4.py
    python thermal.py fmt design/v3_drafts/a4_housing/v3_a4.json
which loads design/v3_drafts/a1_plates/v3_a1.json, applies and writes v3_a4.json, and prints the
per-joint table the hand-over quotes.

All numbers that are not v2 values are computed here, so the arithmetic in the notes of the
graph file is the arithmetic that ran. Lengths in metres unless a name ends in _mm. Board and
hole dimensions come from the owner's CAD (EPS PCB.STEP, P3766-P3768SKU4-P3767ENVELOPE.stp);
the CAD and the code that read it are not in the repository.

Changed by the integrator (v3 chain, design/v3_drafts/integration/build_v3.py): the clearances
of the feet in the note of joint hsg_foot are computed from the deck and kickplate bolts of the
graph it is applied to (the first draft quoted the deck rows of an earlier assembly-1 draft),
and each face of the two end walls is one rectangle and one triangle (end_wall_surfaces) in
place of the 12 stair-stepped strips of v2.
"""

import copy
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# ----------------------------------------------------------------------------- constants
K_AL = 167.0  # W/m/K, 6061 (INPUTS 8.4)
K_A2 = 14.4  # W/m/K, 18-8 stainless (INPUTS 8.4)
K_G10 = 0.56  # W/m/K, G10 / FR4 through the thickness (research/coatings_and_passive_options 3.5)
K_PCB = 20.0  # W/m/K, in the plane of a multilayer board (ASSUMED, 10 to 35)
RHO_AL = 2700.0

H_AL_AL = 7000.0  # bare Al on Al in the clamped zone (ASSUMED, 3000 to 20000)
H_STEEL = 5000.0  # steel on Al, steel on steel, metal on a plated board pad (ASSUMED)
H_THREAD = 5000.0  # loaded thread flanks (ASSUMED)
H_POLY = 1000.0  # G10 or another polymer on metal (ASSUMED, 300 to 3000)

SRC_BOLT = "research/pc_mount_and_deck.md 3"
SRC_G10 = "research/pc_mount_and_deck.md 4"
SRC_JET = "CAD P3766-P3768SKU4-P3767ENVELOPE.stp"
SRC_EPS = "CAD EPS PCB.STEP"

# M3 (ISO 4762, A2-70) into a locking helical insert
M3_AS = 5.03e-6  # stress area
M3_ZONE_D = 0.0075  # clamped contact zone, 2.5 d
M3_HOLE = 0.0034
M3_ENGAGE = 0.0045  # 1.5 d
M3_PITCH_D = 0.002675
M3_INSERT_D = 0.00365  # pitch diameter of the insert's outer thread
A_ZONE_M3 = math.pi / 4 * (M3_ZONE_D**2 - M3_HOLE**2)
G_ZONE_M3 = H_AL_AL * A_ZONE_M3
A_HEAD_M3 = math.pi / 4 * (0.0055**2 - M3_HOLE**2)  # socket head 5.5
A_WASHER_M3 = math.pi / 4 * (0.007**2 - M3_HOLE**2)  # ISO 7092 washer 7 / 3.2 x 0.5
T_WASHER_M3 = 0.0005
BOSS = 0.008  # screw boss of a wall panel, 8 x 8 x 8 mm

# G10 washers of the feet: the washer of the plate-to-deck joint of assembly 1
A_G10 = math.pi / 4 * (0.009525**2 - 0.0045**2)
T_G10 = 0.0016

# M2 and M2.5
M2_AS = 2.07e-6
M25_AS = 3.39e-6

# ------------------------------------------------------------------------------ geometry
X_HALF = 0.1143
Y_HIGH = 0.0706  # inboard (high) edge of the roof, plane of the inboard wall
Y_LOW = 0.254  # outboard (low) edge, plane of the outboard wall
Z_TOP = 0.004762  # top face of the mounting plate
Z_ROOF_HIGH = 0.096514141
Z_ROOF_LOW = 0.029762
L_S = 0.195170203  # roof length on the slope
C20 = 0.1834 / L_S
S20 = 0.066752141 / L_S
T_SKIN = 0.004
T_WALL = 0.002
H_INB = Z_ROOF_HIGH - Z_TOP  # 91.75 mm
H_OUTB = Z_ROOF_LOW - Z_TOP  # 25 mm
ROWS = [0.0, 0.075, 0.145, L_S]  # zone lines down the slope, from the high edge
COLS = [-X_HALF, 0.0, X_HALF]

# Jetson (carrier frame of the vendor STEP: x along the 100 mm edge, y along the 79 mm edge,
# origin at one mounting hole, z = 0 the carrier bottom, module side up)
CAR_X0 = -0.10315  # body x = carrier x + CAR_X0
CAR_S0 = 0.06885  # slope coordinate s = carrier y + CAR_S0
CAR_T = 0.00157
CAR_GAP = 0.018  # roof underside to the carrier top face
CAR_D = CAR_GAP + CAR_T / 2  # depth of the drawn board plane
SOC_X = (0.0251, 0.0629)  # SoC region of the module, carrier frame
SOC_Y = (0.02215, 0.06016)
SOC_TOP = 0.01001  # SoC top above the carrier top face
PAD_T = 0.002
PED_W, PED_L = SOC_X[1] - SOC_X[0], SOC_Y[1] - SOC_Y[0]  # 37.8 x 38.0
PED_H = 0.006
A_PED = PED_W * PED_L
CAR_HOLES = [(0.0, 0.0), (0.086, 0.0), (0.0, 0.058), (0.086, 0.058)]
MOD_HOLES = [(0.0224, 0.02691), (0.0656, 0.02691), (0.0224, 0.05571), (0.0656, 0.05571)]

# EPS (board frame of the owner STEP: x along the 101.6 mm edge, y along the 50.8 mm edge,
# components on the +z face). The flat back faces the roof, so body x = EPS_X0 - board x.
EPS_X0 = 0.1046
EPS_S0 = 0.0846
EPS_T = 0.0016
EPS_GAP = 0.002
EPS_D = EPS_GAP + EPS_T / 2
EPS_HOLES = [(0.004, 0.004), (0.004, 0.0468), (0.0976, 0.004), (0.0976, 0.0468)]
EPS_PAD = (0.068, 0.040)  # pad footprint on the back of the board (ASSUMED)
A_EPS_PAD = EPS_PAD[0] * EPS_PAD[1]
BOSS_EPS_D = 0.007

REMOVED = ("jetson_radiator", "housing_jetson", "housing_eps")
KEPT = ("jetson", "jetson_carrier", "eps")
V2_CONDUCTORS = ("jetson_tim", "jrad_spread", "carrier_standoffs", "eps_pad", "roof_halves",
                 "housing_plate_j", "housing_plate_e", "jetson_board")
# conductance of the v2 conductors, W/K (for the per-joint table)
V2_G = {"jetson_tim": 8.0, "jrad_spread": 8.45, "carrier_standoffs": 1.0, "eps_pad": 4.864,
        "roof_halves": 1.1406, "housing_plate_j + housing_plate_e": 0.24, "jetson_board": 0.3}


def r(v: float, n: int = 9) -> float:
    """Round and drop a negative zero."""
    return round(v, n) + 0.0


def g6(v: float) -> float:
    """A conductance to 4 significant digits."""
    return float(f"{v:.4g}")


def mm(v: float) -> str:
    """Metres as a millimetre text."""
    return f"{v * 1000:.5g}"


def roof_pt(x: float, s: float, d: float = 0.0) -> list[float]:
    """Body point at x, s down the slope from the high edge, d below the roof underside."""
    return [r(x), r(Y_HIGH + s * C20 - d * S20), r(Z_ROOF_HIGH - s * S20 - d * C20)]


def tilted(sid, x0, s0, w, ds, d, up, finish, tag, note, src=None):
    """A rectangle parallel to the roof; up: the normal is the roof's outward normal."""
    eu, ev = [r(w), 0.0, 0.0], [0.0, r(ds * C20), r(-ds * S20)]
    if not up:
        eu, ev = ev, eu
    out = {"id": sid, "shape": "rect", "corner_m": roof_pt(x0, s0, d), "edge_u_m": eu,
           "edge_v_m": ev, "finish": finish, "tag": tag}
    if src:
        out["src"] = src
    out["note"] = note
    return out


def index_of(lines, v) -> int:
    for n in range(len(lines) - 1):
        if lines[n] < v < lines[n + 1]:
            return n + 1
    raise ValueError(f"{v} is on a zone line or outside {lines}")


def roof_id(j: int, i: int) -> str:
    return f"hsg_roof_y{j}x{i}"


def roof_zone_at(x: float, s: float) -> str:
    return roof_id(index_of(ROWS, s), index_of(COLS, x))


PX = [-0.1143, -0.0381, 0.0381, 0.1143]  # zone lines of the mounting plate (assembly 1, frozen)
PY = [-0.127, -0.047263, 0.0254, 0.1016, 0.1778, 0.254]


def plate_zone_at(x: float, y: float) -> str:
    return f"plate_y{index_of(PY, y)}x{index_of(PX, x)}"


def bar(what, w, t, length, note, count=None):
    part = {"what": what, "material": "al6061", "section_m": [r(w), r(t)], "length_m": r(length)}
    if count:
        part["count"] = count
    part["tag"] = "DERIVED"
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


def disc_to_mean(r0: float, re: float, thick: float) -> float:
    """Spreading from a disc r0 to the mean of the annulus out to re (the v2 formula)."""
    d = re**2 - r0**2
    shape = re**4 * math.log(re / r0) / d**2 - re**2 / (2 * d) - 0.25
    return 2 * math.pi * K_AL * thick / shape


def mass_of(graph: dict) -> float:
    """Mass of all nodes and of the bolts of all joints, kg."""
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


# ---------------------------------------------------------------------------- roof nodes
ROW_WHAT = {1: "high (inboard) row", 2: "middle row", 3: "low (outboard) row"}
COL_WHAT = {1: "-x column (over the Jetson)", 2: "+x column (over the EPS)"}
VIEW_ROOF = {(1, 1): [13, 3], (2, 1): [13, 4], (3, 1): [13, 5],
             (1, 2): [14, 3], (2, 2): [14, 4], (3, 2): [14, 5]}


def roof_nodes():
    nodes = []
    for i in (1, 2):
        for j in (1, 2, 3):
            zid = roof_id(j, i)
            x0, w = COLS[i - 1], COLS[i] - COLS[i - 1]
            s0, ds = ROWS[j - 1], ROWS[j] - ROWS[j - 1]
            top_note = f"zone piece of v2 surface roof_{'j' if i == 1 else 'e'}_top"
            if (j, i) == (1, 1):
                top_note += (
                    ". The radiator plate (owner 2026-12-03: tilted 20 deg away from the "
                    "kickplates, outward normal (0, sin 20, cos 20), AZ-93 white); 228.6 x "
                    "195.2 mm on the slope and 4 mm thick as v2 (size and thickness ASSUMED "
                    "there). v3 assembly 4: one machined plate, removable (it is the roof of "
                    "the enclosure and carries both boards), drawn as 3 rows down the slope "
                    "(lines at s = 75 and 145 mm from the high edge; the middle row is centred "
                    "on the Jetson pad and the EPS board at s = 110 mm) by 2 columns (line at "
                    "x = 0). Screw heads, washers and the masked spots under them are not drawn")
            surfaces = [
                tilted(f"{zid}_top", x0, s0, w, ds, 0.0, True, "az93", "GIVEN", top_note),
                tilted(f"{zid}_bottom", x0, s0, w, ds, 0.0, False, "az93", "ASSUMED",
                       f"zone piece of v2 surface roof_{'j' if i == 1 else 'e'}_bottom: roof "
                       "underside, AZ-93 as v2 (high emittance toward the boards). Thin plate: "
                       "two faces in one plane. The pedestal, the bosses and the board "
                       "standoffs under it are not drawn"),
            ]
            what = f"roof zone {mm(w)} x {mm(ds)} x 4"
            if (j, i) == (2, 1):
                mass = [{"what": what + " less the 37.8 x 38 patch over the pedestal",
                         "material": "al6061",
                         "mass_kg": r((w * ds - A_PED) * T_SKIN * RHO_AL, 6), "tag": "ASSUMED",
                         "note": f"({mm(w)} x {mm(ds)} - 37.8 x 38.0) mm2 x 4 mm x 2700 kg/m3; "
                                 "the patch is on hsg_roof_pad. Roof thickness 4 mm ASSUMED (as "
                                 "v2)"}]
            else:
                mass = [{"what": what, "material": "al6061", "size_m": [r(w), r(ds), T_SKIN],
                         "tag": "ASSUMED", "note": "roof thickness 4 mm ASSUMED (as v2)"}]
            if (j, i) == (2, 2):
                vol = 4 * math.pi / 4 * BOSS_EPS_D**2 * EPS_GAP
                mass.append({"what": "4 bosses 7 dia x 2 under the EPS mounting holes",
                             "material": "al6061", "mass_kg": r(vol * RHO_AL, 6),
                             "tag": "ASSUMED", "note": "integral with the roof; they set the "
                             "2 mm pad gap (see joint eps_screws)"})
            nodes.append({
                "id": zid,
                "label": f"Radiator plate (roof) zone y{j} x{i}: {ROW_WHAT[j]}, {COL_WHAT[i]}",
                "group": "structure", "view_xy": VIEW_ROOF[(j, i)],
                "at_m": roof_pt(x0 + w / 2, s0 + ds / 2), "mass": mass, "surfaces": surfaces,
            })
    return nodes


def pad_node(limits: dict):
    limits = dict(limits)
    limits["note"] = (limits.get("note", "") + ". v3 assembly 4: moved unchanged from the v2 "
                      "node jetson_radiator to this node, the pedestal face the gap pad sits "
                      "on").lstrip(". ")
    return {
        "id": "hsg_roof_pad",
        "label": "Radiator plate, pedestal under the Jetson gap pad (cooled surface)",
        "group": "structure", "view_xy": [12, 4],
        "at_m": roof_pt(CAR_X0 + sum(SOC_X) / 2, CAR_S0 + sum(SOC_Y) / 2, PED_H / 2),
        "mass": [{
            "what": "pedestal 37.8 x 38 x 6 and the 4 mm roof patch over it",
            "material": "al6061",
            "mass_kg": r(A_PED * (PED_H + T_SKIN) * RHO_AL, 6), "tag": "ASSUMED",
            "src": SRC_JET,
            "note": "v3 assembly 4, replaces the v2 node jetson_radiator (roof patch 69.6 x 45 "
                    "x 4 under a pad as large as the module). CAD: the only raised flat of the "
                    "module is the SoC region, 37.8 x 38.0 mm, its top 10.01 mm above the "
                    "carrier top face; the parts beside it stand 0.75 mm higher, so a pad as "
                    "large as the module outline cannot seat. The pedestal is integral with "
                    f"the roof, {mm(PED_W)} x {mm(PED_L)} mm, {mm(PED_H)} mm high (ASSUMED: "
                    f"carrier gap {mm(CAR_GAP)} mm - SoC height 10.01 mm - pad 2 mm). "
                    f"{mm(PED_W)} x {mm(PED_L)} x {mm(PED_H + T_SKIN)} mm x 2700 kg/m3. Its "
                    "outer face is drawn on hsg_roof_y2x1 (as v2 drew the patch on the roof "
                    "half)"}],
        "limits": limits,
    }


# ---------------------------------------------------------------------------- wall nodes
def boss_item(n_roof: int, n_corner: int, n_foot: int):
    boss = BOSS * (BOSS - T_WALL) * BOSS * RHO_AL
    tab = 0.012 * 0.012 * 0.004 * RHO_AL
    return {"what": f"{n_roof + n_corner} screw bosses 8 x 8 x 8 and {n_foot} foot tab 12 x 12 "
                    "x 4", "material": "al6061",
            "mass_kg": r((n_roof + n_corner) * boss + n_foot * tab, 6), "tag": "ASSUMED",
            "note": "v3 assembly 4: the 2 mm web cannot take a thread, so each screw has a "
                    "local boss machined with the panel (8 mm = 2.7 d wide and deep; 6 mm "
                    "stands inside the web): " + str(n_roof) + " under the roof screws"
                    + (f", {n_corner} at the ends for the corner screws" if n_corner else "")
                    + "; the foot tab is a 12 x 12 x 4 mm lug at the bottom edge, inside. Not "
                    "drawn"}


def wall_nodes(v2_surfaces: dict):
    def take(prefix, first_note):
        out = [copy.deepcopy(s) for sid, s in v2_surfaces.items() if sid.startswith(prefix)]
        if not out:
            raise ValueError(f"no v2 surface starts with {prefix}")
        out[0]["note"] = out[0].get("note", "") + first_note
        return out

    panel = (". v3 assembly 4: the enclosure is bolted panels (ASSUMED; the owner kept the "
             "walls and did not say bolted or one piece), each a machined 6061 plate with a "
             "2 mm web as v2; the v2 surfaces are regrouped on the panel nodes, not redrawn")
    nodes = []
    for i, (v2, col) in enumerate((("j", "-x"), ("e", "+x")), start=1):
        xc = (COLS[i - 1] + COLS[i]) / 2
        nodes.append({
            "id": f"hsg_wall_inb_x{i}",
            "label": f"Enclosure inboard wall, {col} half (faces the starboard kickplate)",
            "group": "structure", "view_xy": [12 + i, 2],
            "at_m": [r(xc), Y_HIGH, r(Z_TOP + H_INB / 2)],
            "mass": [{"what": "inboard wall half 114.3 x 91.8 x 2", "material": "al6061",
                      "size_m": [X_HALF, r(H_INB), T_WALL], "tag": "ASSUMED",
                      "note": "wall thickness 2 mm ASSUMED (as v2)"},
                     boss_item(3, 2, 1)],
            "surfaces": take(f"wall_inb_{v2}_", panel if i == 1 else ""),
        })
    for i, (v2, col) in enumerate((("j", "-x"), ("e", "+x")), start=1):
        xc = (COLS[i - 1] + COLS[i]) / 2
        nodes.append({
            "id": f"hsg_wall_outb_x{i}",
            "label": f"Enclosure outboard wall, {col} half",
            "group": "structure", "view_xy": [12 + i, 6],
            "at_m": [r(xc), Y_LOW, r(Z_TOP + H_OUTB / 2)],
            "mass": [{"what": "outboard wall half 114.3 x 25 x 2", "material": "al6061",
                      "size_m": [X_HALF, r(H_OUTB), T_WALL], "tag": "ASSUMED",
                      "note": "wall thickness 2 mm ASSUMED (as v2)"},
                     boss_item(3, 1, 1)],
            "surfaces": take(f"wall_outb_{v2}_", ""),
        })
    for end, sign, view in (("xm", -1, [12, 5]), ("xp", 1, [15, 5])):
        nodes.append({
            "id": f"hsg_wall_end_{end}",
            "label": f"Enclosure end wall at x = {'-' if sign < 0 else '+'}114.3 mm",
            "group": "structure", "view_xy": view,
            "at_m": [r(sign * X_HALF), r((Y_HIGH + Y_LOW) / 2),
                     r(Z_TOP + (H_INB + H_OUTB) / 4)],
            "mass": [{"what": "end wall, trapezoid 183.4 x (25 to 91.8) x 2",
                      "material": "al6061", "mass_kg": 0.057813325, "tag": "DERIVED",
                      "note": "as v2: true trapezoid area 0.010706 m^2 x 2 mm x 2700 kg/m3; "
                              "the drawn faces (a rectangle and a triangle) have this area"},
                     boss_item(5, 0, 1)],
            "surfaces": end_wall_surfaces(end, sign, v2_surfaces),
        })
    return nodes


def end_wall_surfaces(end: str, sign: int, v2_surfaces: dict) -> list[dict]:
    """The trapezoid end wall at x = sign * 114.3 mm as one rectangle and one triangle per face.

    The rectangle runs from the plate top to the roof's low edge (z Z_TOP to Z_ROOF_LOW) over
    the whole depth y Y_HIGH to Y_LOW; the triangle stands on it with its vertical edge at the
    inboard (high) wall and its sloping edge on the roof line (vertices (Y_HIGH, Z_ROOF_LOW),
    (Y_LOW, Z_ROOF_LOW), (Y_HIGH, Z_ROOF_HIGH)). Finish and tag are those of the v2 strips they
    replace (wall_end_<end>_out_* and wall_end_<end>_in_*), which are checked to agree.
    (Integration, v3 chain: the 12 stair-stepped strips of v2 per face are replaced by this.)
    """
    x = r(sign * X_HALF)
    dy, dz = r(Y_LOW - Y_HIGH), r(Z_ROOF_HIGH - Z_ROOF_LOW)
    rect_area = (Y_LOW - Y_HIGH) * (Z_ROOF_LOW - Z_TOP)
    tri_area = (Y_LOW - Y_HIGH) * (Z_ROOF_HIGH - Z_ROOF_LOW) / 2
    out = []
    for side in ("out", "in"):
        strips = [s for sid, s in v2_surfaces.items() if sid.startswith(f"wall_end_{end}_{side}_")]
        if len(strips) != 12:
            raise ValueError(f"assembly 4: {len(strips)} v2 strips wall_end_{end}_{side}_*")
        finish, tag, normal = strips[0]["finish"], strips[0]["tag"], strips[0]["normal"]
        if any((s["finish"], s["tag"], s["normal"]) != (finish, tag, normal) for s in strips):
            raise ValueError(f"assembly 4: the v2 strips wall_end_{end}_{side}_* differ")
        steps = sum((s["y_m"][1] - s["y_m"][0]) * (s["z_m"][1] - s["z_m"][0]) for s in strips)
        along_y, up = [0.0, dy, 0.0], [0.0, 0.0, dz]
        # u x v is the normal: along_y x up = +x
        u, v = (along_y, up) if normal == "+x" else (up, along_y)
        what = ("outer face, AZ-93 (finish ASSUMED, decision 2026-12-03, not an owner value)"
                if side == "out" else "inner face, AZ-93 (high emittance inside)")
        common = (f"End wall of the enclosure at x {mm(x)} mm (walls: owner 2026-12-03), {what}. "
                  "The trapezoid wall (25 mm high outboard, 91.8 mm inboard) is drawn as this "
                  "rectangle (plate top to the roof's low edge) and a triangle on it up to the "
                  f"roof line: {rect_area:.6f} + {tri_area:.6f} = {rect_area + tri_area:.6f} "
                  f"m^2, the true area (v2 and the first draft of assembly 4: 12 stair-stepped "
                  f"strips per face, {steps:.6f} m^2, which stood up to 5.6 mm above the roof "
                  "line). Rewritten by the integrator with the triangle shape of the tool")
        out.append({"id": f"wall_end_{end}_{side}_rect", "normal": normal, "x_m": x,
                    "y_m": [Y_HIGH, Y_LOW], "z_m": [Z_TOP, Z_ROOF_LOW], "finish": finish,
                    "tag": tag, "note": common})
        out.append({"id": f"wall_end_{end}_{side}_tri", "shape": "tri",
                    "corner_m": [x, Y_HIGH, Z_ROOF_LOW], "edge_u_m": u, "edge_v_m": v,
                    "finish": finish, "tag": tag,
                    "note": f"triangle of the end wall over wall_end_{end}_{side}_rect; see there"})
    return out


# ------------------------------------------------------------------- in-plane conductors
def in_plane_conductors():
    out = []
    for i in (1, 2):
        for j in (1, 2):
            length = (ROWS[j + 1] - ROWS[j - 1]) / 2
            out.append({"id": f"{roof_id(j, i)}_y{j + 1}x{i}", "a": roof_id(j, i),
                        "b": roof_id(j + 1, i),
                        "parts": [bar("roof, zone centre to zone centre down the slope",
                                      X_HALF, T_SKIN, length,
                                      "k t w / L of the 4 mm roof: width 114.3 mm, length the "
                                      f"centre distance {mm(length)} mm; pedestal and walls "
                                      "not counted in the section")]})
    for j in (1, 2, 3):
        ds = ROWS[j] - ROWS[j - 1]
        out.append({"id": f"{roof_id(j, 1)}_y{j}x2", "a": roof_id(j, 1), "b": roof_id(j, 2),
                    "parts": [bar("roof, zone centre to zone centre along x", ds, T_SKIN, X_HALF,
                                  f"k t w / L of the 4 mm roof: width the row {mm(ds)} mm, "
                                  "length 114.3 mm. The three rows sum to the v2 conductor "
                                  "roof_halves (1.14 W/K), which they replace")]})
    for name, height in (("inb", H_INB), ("outb", H_OUTB)):
        out.append({"id": f"hsg_wall_{name}_x1_x2", "a": f"hsg_wall_{name}_x1",
                    "b": f"hsg_wall_{name}_x2",
                    "parts": [bar(f"{name}oard wall, centre of the -x half to centre of the +x "
                                  "half", height, T_WALL, X_HALF,
                                  f"k t w / L of the 2 mm web: {mm(height)} mm high, 114.3 mm "
                                  "between the centres (v2 neglected the walls beside "
                                  "roof_halves)")]})
    return out


# --------------------------------------------------------------------------------- joints
def sheet_constr(what, thick, a, pitch, sides):
    """2-D constriction in a thin sheet from a source of half width a into a strip one pitch wide."""
    g = sides * math.pi * K_AL * thick / math.log(1.0 / math.sin(math.pi * a / pitch))
    side = "both sides of the bolt line" if sides == 2 else "one side (the bolt line is at the edge)"
    return gpart(what, g, "DERIVED",
                 f"in-plane constriction in the {mm(thick)} mm sheet from a source {mm(2 * a)} "
                 f"mm wide into a strip one bolt share wide: G = {'2 ' if sides == 2 else ''}pi "
                 f"k t / ln(1 / sin(pi a / p)), a {mm(a)} mm, p {mm(pitch)} mm, {side}")


def m3_zone_part():
    return gpart("bare Al-Al contact in the clamped zone around the screw", G_ZONE_M3, "ASSUMED",
                 f"h {H_AL_AL:g} W/m2/K (ASSUMED; 3000 / 7000 / 20000 in the research note) x "
                 f"{A_ZONE_M3 * 1e6:.1f} mm2 (annulus 7.5 mm = 2.5 d outside, 3.4 mm hole "
                 "inside); 1.0 N m and nut factor 0.2 give 1.7 kN and 47 MPa in the zone "
                 "(ASSUMED). Faying faces bare or conversion coated, AZ-93 masked. The rest of "
                 "the wall edge is taken as not in contact", SRC_BOLT)


def boss_constr_part(what):
    return gpart(what, 4 * K_AL * M3_ZONE_D / 2, "DERIVED",
                 "4 k a = 4 x 167 W/m/K x 3.75 mm: constriction from the 7.5 mm contact zone "
                 "into the 8 mm boss (disc on a half space; the boss is not much wider than "
                 "the zone, so this is an upper value of a small term)")


def m3_head_leg(shank_half, seat):
    return [
        gpart(f"contact, washer on {seat}", H_STEEL * A_WASHER_M3, "ASSUMED",
              f"h {H_STEEL:g} W/m2/K (ASSUMED) x {A_WASHER_M3 * 1e6:.1f} mm2 (washer 7 / 3.2 on "
              "a 3.4 mm hole)", SRC_BOLT),
        gpart("18-8 flat washer 7 / 3.2 x 0.5, through the thickness",
              K_A2 * A_WASHER_M3 / T_WASHER_M3, "DERIVED",
              f"k A / t: 14.4 W/m/K x {A_WASHER_M3 * 1e6:.1f} mm2 / 0.5 mm"),
        gpart("contact, socket head on the washer", H_STEEL * A_HEAD_M3, "ASSUMED",
              f"h {H_STEEL:g} W/m2/K (ASSUMED) x {A_HEAD_M3 * 1e6:.1f} mm2 (annulus 5.5 / 3.4)",
              SRC_BOLT),
        gpart("M3 shank, head to bolt node", K_A2 * M3_AS / shank_half, "DERIVED",
              f"k A / L: 14.4 W/m/K x 5.03 mm2 (M3 stress area) / {mm(shank_half)} mm (half of "
              "the conduction length from under the head to the middle of the engagement)"),
    ]


def m3_thread_leg(shank_half, engage, into):
    a_thread = math.pi * M3_PITCH_D * engage
    a_insert = math.pi * M3_INSERT_D * engage
    return [
        gpart("M3 shank, bolt node to the middle of the thread engagement",
              K_A2 * M3_AS / shank_half, "DERIVED",
              f"k A / L: 14.4 W/m/K x 5.03 mm2 / {mm(shank_half)} mm (the other half)"),
        gpart("thread contact, screw to helical insert", H_THREAD * a_thread, "ASSUMED",
              f"h {H_THREAD:g} W/m2/K (ASSUMED, loaded flanks) x {a_thread * 1e6:.1f} mm2 "
              f"(cylinder at the 2.675 mm pitch diameter over {mm(engage)} mm)"),
        gpart(f"thread contact, helical insert (18-8, locking) to {into}",
              H_THREAD * a_insert, "ASSUMED",
              f"h {H_THREAD:g} W/m2/K (ASSUMED) x {a_insert * 1e6:.1f} mm2 (cylinder at 3.65 mm "
              f"over {mm(engage)} mm); the wire of the insert itself is neglected"),
    ]


def roof_wall_joint(jid, note, bolts, pitch, skin_len, web_len, wall):
    half = (T_WASHER_M3 + T_SKIN + M3_ENGAGE / 2) / 2
    contact = [
        sheet_constr("constriction in the roof skin", T_SKIN, M3_ZONE_D / 2, pitch, 1),
        bar("roof skin, bolt line to the centre of the roof zone, one bolt share wide", pitch,
            T_SKIN, skin_len,
            f"k t w / L: {mm(pitch)} mm (the pitch) x 4 mm over {mm(skin_len)} mm"),
        m3_zone_part(),
        boss_constr_part("constriction into the boss of the wall"),
        sheet_constr("boss into the 2 mm web of the wall", T_WALL, BOSS / 2, pitch, 1),
        bar(f"{wall} web, top edge to the centre of the panel node, one bolt share wide", pitch,
            T_WALL, web_len,
            f"k t w / L: {mm(pitch)} mm x 2 mm over {mm(web_len)} mm"),
    ]
    return {"id": jid, "fastener": "m3x10_shcs_a4", "tag": "ASSUMED", "src": SRC_BOLT,
            "note": note, "head": m3_head_leg(half, "the roof top (AZ-93 masked under it)"),
            "thread": m3_thread_leg(half, M3_ENGAGE, "the boss of the wall"),
            "contact": contact, "bolts": bolts}


def plate_bolts(graph: dict, joint_id: str) -> list[tuple[float, float]]:
    """Body (x, y) of the bolts of one joint of the graph (empty if the joint is absent)."""
    for joint in graph.get("joints", []):
        if joint["id"] == joint_id:
            return [(b["at_m"][0], b["at_m"][1]) for b in joint["bolts"]]
    return []


def nearest_mm(x: float, y: float, points) -> float:
    """Distance in mm from (x, y) to the nearest of the points, in the plane of the plate."""
    return min(math.hypot(x - px, y - py) for px, py in points) * 1000


def foot_clearance(graph: dict, feet) -> str:
    """Sentence: distances of the feet to the deck bolts and to the starboard kickplate bolts,
    computed from the joints plate_deck and plate_kstbd of the graph this is applied to."""
    deck = plate_bolts(graph, "plate_deck")
    kick = plate_bolts(graph, "plate_kstbd")
    if not deck or not kick:
        raise ValueError("assembly 4: joints plate_deck and plate_kstbd of assembly 1 are needed")
    rows = sorted({round(y * 1000, 2) for _, y in deck})
    parts = [f"({mm(x)}, {mm(y)}): deck bolt {nearest_mm(x, y, deck):.1f} mm, kickplate foot "
             f"bolt {nearest_mm(x, y, kick):.1f} mm" for x, y, _ in feet]
    return ("Clearances, computed from the joints plate_deck and plate_kstbd of the graph this "
            "joint was applied to (deck-bolt rows at body y " + ", ".join(f"{v:g}" for v in rows)
            + " mm), centre to centre in the plane of the plate: " + "; ".join(parts) + ". The "
            "end-wall feet at y 155.56 were placed midway between the deck-bolt rows of an "
            "earlier assembly-1 draft (117.46 and 193.66); they were not moved when the rows "
            "moved to the deck holes. ")


def build_joints(graph: dict):
    joints = []
    common = ("Roof to wall. The roof must come off (it carries both boards, and the four deck "
              "bolts under the enclosure floor are driven from above with it removed), so it "
              "is screwed down from the top: M3 x 10 socket head (ISO 4762, A2-70) with a flat "
              "washer through a 3.4 mm hole of the 4 mm roof into a locking helical insert "
              "(4.5 mm = 1.5 d) in a boss at the top of the wall, screw axis normal to the "
              "roof. Bare faying faces, no isolator and no gasket: the walls are radiator "
              "area too (their outer faces are AZ-93) and are wanted at the roof temperature. "
              "Pattern invented (no CAD of the enclosure): ASSUMED. Contact only in the "
              "clamped zone of each screw; what the thin roof and the 2 mm web allow between "
              "a zone and its node is in the contact list, and that, not the faying contact "
              "alone, limits the joint. ")
    xs = [-0.09525, -0.05715, -0.01905, 0.01905, 0.05715, 0.09525]
    s_in, s_out = 0.004, L_S - 0.004
    joints.append(roof_wall_joint(
        "hsg_roof_inb",
        common + "Inboard (high) edge: 6 screws, 3 per roof zone, pitch 38.1 mm (12.7 d), 4 mm "
        "from the edge, the first 19 mm from each corner",
        [{"at_m": roof_pt(x, s_in), "a": roof_zone_at(x, s_in),
          "b": f"hsg_wall_inb_x{index_of(COLS, x)}"} for x in xs],
        0.0381, ROWS[1] / 2 - s_in, H_INB / 2, "inboard wall"))
    joints.append(roof_wall_joint(
        "hsg_roof_outb",
        common + "Outboard (low) edge: 6 screws, 3 per roof zone, pitch 38.1 mm, 4 mm from the "
        "edge",
        [{"at_m": roof_pt(x, s_out), "a": roof_zone_at(x, s_out),
          "b": f"hsg_wall_outb_x{index_of(COLS, x)}"} for x in xs],
        0.0381, s_out - (ROWS[2] + ROWS[3]) / 2, H_OUTB / 2, "outboard wall"))
    ss = [0.010, 0.0538, 0.0976, 0.1414, 0.1852]
    x_end = X_HALF - 0.004
    joints.append(roof_wall_joint(
        "hsg_roof_end",
        common + "The two sloping edges over the end walls: 5 screws each at s = 10, 53.8, "
        "97.6, 141.4, 185.2 mm from the high edge (pitch 43.8 mm = 14.6 d), 4 mm from the "
        "edge; 2, 2 and 1 land on roof rows 1, 2 and 3. The web length to the panel node is "
        "half of the mean wall height (58.4 mm)",
        [{"at_m": roof_pt(sign * x_end, s), "a": roof_zone_at(sign * x_end, s),
          "b": f"hsg_wall_end_{'xm' if sign < 0 else 'xp'}"} for sign in (-1, 1) for s in ss],
        0.0438, X_HALF / 2 - 0.004, (H_INB + H_OUTB) / 4, "end wall"))

    # corners: through the end wall into the end of the long walls
    half = (T_WASHER_M3 + T_WALL + M3_ENGAGE / 2) / 2
    corner_note = ("Wall to wall at a corner: M3 x 8 socket head (ISO 4762, A2-70) with a flat "
                   "washer through the 2 mm end wall into a locking helical insert (4.5 mm) in "
                   "a boss at the end of the long wall, 4 mm from its outer face. Bare faying "
                   "faces. Pattern invented: ASSUMED. ")
    for name, y, zs, share, height in (
            ("inb", Y_HIGH + 0.004, [Z_TOP + 0.025, Z_TOP + 0.067], H_INB / 2, H_INB),
            ("outb", Y_LOW - 0.004, [Z_TOP + H_OUTB / 2], H_OUTB, H_OUTB)):
        n = len(zs)
        joints.append({
            "id": f"hsg_corner_{name}", "fastener": "m3x8_shcs_a4", "tag": "ASSUMED",
            "src": SRC_BOLT,
            "note": corner_note + f"{name}oard corners: {n} screw{'s' if n > 1 else ''} per "
                    f"corner over the {mm(height)} mm wall height, {2 * n} in all",
            "head": m3_head_leg(half, "the outer face of the end wall"),
            "thread": m3_thread_leg(half, M3_ENGAGE, "the boss of the long wall"),
            "contact": [
                sheet_constr("constriction in the 2 mm end wall", T_WALL, M3_ZONE_D / 2, share,
                             1),
                bar("end wall web, corner to the centre of the panel node, one bolt share wide",
                    share, T_WALL, (Y_LOW - Y_HIGH) / 2 - 0.004,
                    f"k t w / L: {mm(share)} mm x 2 mm over "
                    f"{mm((Y_LOW - Y_HIGH) / 2 - 0.004)} mm"),
                m3_zone_part(),
                boss_constr_part("constriction into the boss of the long wall"),
                sheet_constr("boss into the 2 mm web of the long wall", T_WALL, BOSS / 2, share,
                             1),
                bar("long wall web, its end to the centre of the panel node, one bolt share "
                    "wide", share, T_WALL, X_HALF / 2,
                    f"k t w / L: {mm(share)} mm x 2 mm over 57.15 mm"),
            ],
            "bolts": [{"at_m": [r(sign * X_HALF), r(y), r(z)],
                       "a": f"hsg_wall_end_{'xm' if sign < 0 else 'xp'}",
                       "b": f"hsg_wall_{name}_x{1 if sign < 0 else 2}"}
                      for sign in (-1, 1) for z in zs],
        })

    # feet: the enclosure on the mounting plate, isolated
    tab = 0.004
    engage = 0.012 - (T_WASHER_M3 + T_G10 + tab + T_G10)
    half = (T_WASHER_M3 + T_G10 + tab + T_G10 + engage / 2) / 2
    g_face = H_POLY * A_G10
    g_bulk = K_G10 * A_G10 / T_G10
    face_note = (f"h {H_POLY:g} W/m2/K (ASSUMED; 300 / 1000 / 3000) x {A_G10 * 1e6:.1f} mm2 "
                 "(washer 9.525 / 4.5 mm)")
    bulk_note = f"k A / t: 0.56 W/m/K x {A_G10 * 1e6:.1f} mm2 / 1.6 mm"
    feet = [(-0.05715, Y_HIGH + 0.0045, "hsg_wall_inb_x1"),
            (0.05715, Y_HIGH + 0.0045, "hsg_wall_inb_x2"),
            (-0.05715, Y_LOW - 0.0045, "hsg_wall_outb_x1"),
            (0.05715, Y_LOW - 0.0045, "hsg_wall_outb_x2"),
            (-(X_HALF - 0.0045), 0.15556, "hsg_wall_end_xm"),
            (X_HALF - 0.0045, 0.15556, "hsg_wall_end_xp")]
    joints.append({
        "id": "hsg_foot", "fastener": "m3x12_shcs_g10_a4", "tag": "ASSUMED",
        "src": "research/pc_mount_and_deck.md 4; research/coatings_and_passive_options.md 3.5",
        "note": "Enclosure on the mounting plate, isolated feet (owner: the enclosure stands "
                "on isolated feet; what the isolator is was not said: ASSUMED). Replaces the "
                "v2 conductors housing_plate_j and housing_plate_e (8 joints of 0.03 W/K). "
                "What the isolation is for: the 25 W of the Jetson and the EPS loss are to "
                "leave by the roof and the wall faces, not through the mounting plate into "
                "the imaging structure, whose camera has 2 K of hot margin. Each foot is a 12 "
                "x 12 x 4 mm lug inside the wall at its bottom edge. M3 x 12 socket head (ISO "
                "4762, A2-70) from above (reached with the roof off) through an 18-8 flat "
                "washer, a G10 shoulder washer 9.525 / 4.5 x 1.6 mm whose sleeve fills the 4.8 "
                "mm hole of the lug (no metal contact counted), the lug, and a G10 washer "
                "9.525 / 4.5 x 1.6 mm between lug and plate (the washers of the plate-to-deck "
                f"joint of assembly 1), into a locking helical insert ({mm(engage)} mm = "
                f"{engage / 0.003:.1f} d) in the 4.762 mm mounting plate; the screw ends 0.5 "
                "mm inside the plate. INTERFACE with assembly 1: six M3 inserts in the plate "
                "zones named below. The walls therefore stand 1.6 mm above the plate; the "
                "slit is not drawn (the walls are drawn from the plate top, as v2). 6 feet "
                "(v2 assumed 8): one under the centre of each half of the long walls (x "
                "+/-57.15, 4.5 mm inside the wall face) and one under each end wall at y "
                "155.56. " + foot_clearance(graph, feet) + "The wall and plate metal in series "
                "with a foot (under 2 percent of its "
                "resistance) is neglected. Strength and launch loads not analysed",
        "head": [
            gpart("contact, foot lug to the G10 shoulder washer", g_face, "ASSUMED", face_note,
                  SRC_G10),
            gpart("G10 shoulder washer, flange through the thickness", g_bulk, "DERIVED",
                  bulk_note, SRC_G10),
            gpart("contact, G10 washer to the 18-8 flat washer", g_face, "ASSUMED", face_note,
                  SRC_G10),
            gpart("contact, socket head on the flat washer", H_STEEL * A_HEAD_M3, "ASSUMED",
                  f"h {H_STEEL:g} W/m2/K (ASSUMED) x {A_HEAD_M3 * 1e6:.1f} mm2 (annulus 5.5 / "
                  "3.4); the steel washer itself is neglected", SRC_BOLT),
            gpart("M3 shank, head to bolt node", K_A2 * M3_AS / half, "DERIVED",
                  f"k A / L: 14.4 W/m/K x 5.03 mm2 / {mm(half)} mm: half of the conduction "
                  f"length {mm(2 * half)} mm = 0.5 washer + 1.6 G10 + 4 lug + 1.6 G10 + "
                  f"{mm(engage / 2)} (half of the engagement)"),
        ],
        "thread": m3_thread_leg(half, engage, "the mounting plate"),
        "contact": [
            gpart("contact, foot lug to the G10 washer", g_face, "ASSUMED", face_note, SRC_G10),
            gpart("G10 washer 9.525 / 4.5 x 1.6 between lug and plate, through the thickness",
                  g_bulk, "DERIVED", bulk_note, SRC_G10),
            gpart("contact, G10 washer to the mounting plate", g_face, "ASSUMED", face_note,
                  SRC_G10),
        ],
        "bolts": [{"at_m": [r(x), r(y), Z_TOP], "a": wall, "b": plate_zone_at(x, y)}
                  for x, y, wall in feet],
    })

    # carrier board on four standoffs under the roof
    a_hex = math.sqrt(3) / 2 * 0.0045**2
    a_so = a_hex - math.pi / 4 * 0.0025**2  # body section and end face
    r_so = math.sqrt(a_hex / math.pi)
    so_len = CAR_GAP
    g_half = K_AL * a_so / (so_len / 2)
    r_share = math.sqrt(0.100 * 0.079 / 4 / math.pi)
    g_board = 2 * math.pi * K_PCB * CAR_T / math.log(r_share / r_so)
    joints.append({
        "id": "carrier_standoffs", "fastener": "m2p5_standoff18_a4", "tag": "ASSUMED",
        "src": SRC_JET,
        "note": "Carrier board hung under the roof on its own four mounting holes. Replaces "
                "the v2 conductor carrier_standoffs (4 x 0.25 W/K, 'M3 metal standoffs'). CAD: "
                "the carrier (P3768, 100.0 x 79.0 x 1.57 mm) has four 2.75 mm holes on 86 x 58 "
                "mm, so the screws are M2.5, not M3 (a spare pair of holes 6 mm further along "
                "x is not used). Each 'bolt' of this joint is one aluminium hexagon standoff "
                f"4.5 mm across flats, M2.5 female both ends, {mm(so_len)} mm long, with an "
                "M2.5 x 8 screw from the roof top through a 2.9 mm hole of the roof and an "
                "M2.5 x 6 screw from below through the board. The 18 mm length is set by the "
                "tallest part on the module side of the carrier (USB stack 16.9 mm, CAD); v2 "
                "had 14.2 mm, which the USB stack does not clear. The board is placed with its "
                "long edge along x and its SoC under the centre of the middle roof row: body "
                "x = carrier x - 103.15 mm, s = carrier y + 68.85 mm (ASSUMED placement; the "
                "connectors face the high edge and the outboard side). Head leg: board to the "
                "middle of the standoff; thread leg: middle of the standoff to the roof. The "
                "two steel screws inside the standoff are neglected. Reached from the top of "
                "the removed roof and from below the board",
        "head": [
            gpart("carrier board, in-plane to the pad of the mounting hole", g_board, "ASSUMED",
                  f"2 pi k t / ln(ro / ri): k {K_PCB:g} W/m/K in the plane of the board "
                  f"(ASSUMED, copper planes; 10 to 35), t 1.57 mm, ri {mm(r_so)} mm (the "
                  f"standoff face), ro {mm(r_share)} mm (a quarter of the board)"),
            gpart("contact, board pad to the end face of the standoff", H_STEEL * a_so,
                  "ASSUMED", f"h {H_STEEL:g} W/m2/K (ASSUMED, metal on a plated pad) x "
                  f"{a_so * 1e6:.1f} mm2 (hexagon 4.5 across flats less the 2.5 mm thread)"),
            gpart("standoff, board end to bolt node", g_half, "DERIVED",
                  f"k A / L: 167 W/m/K x {a_so * 1e6:.1f} mm2 / {mm(so_len / 2)} mm (6061 "
                  "ASSUMED; a stainless or brass standoff changes this term only)"),
        ],
        "thread": [
            gpart("standoff, bolt node to the roof end", g_half, "DERIVED",
                  f"k A / L: 167 W/m/K x {a_so * 1e6:.1f} mm2 / {mm(so_len / 2)} mm"),
            gpart("contact, end face of the standoff on the roof underside", H_AL_AL * a_so,
                  "ASSUMED", f"h {H_AL_AL:g} W/m2/K (ASSUMED, bare Al on Al, AZ-93 masked) x "
                  f"{a_so * 1e6:.1f} mm2"),
            gpart("constriction into the 4 mm roof", 4 * K_AL * r_so, "DERIVED",
                  f"4 k a = 4 x 167 W/m/K x {mm(r_so)} mm"),
        ],
        "bolts": [{"at_m": roof_pt(CAR_X0 + x, CAR_S0 + y, CAR_GAP), "a": "jetson_carrier",
                   "b": roof_zone_at(CAR_X0 + x, CAR_S0 + y)} for x, y in CAR_HOLES],
    })

    # module clamp: four M2 screws from the roof into a backplate behind the module
    free = CAR_GAP - (0.00933 - CAR_T) - 0.006  # roof underside to the top of the bushing
    cond = T_SKIN + free + 0.0015
    half = cond / 2
    a_head = math.pi / 4 * (0.0038**2 - 0.0024**2)
    a_thr = math.pi * 0.00174 * 0.003
    a_bush = math.pi / 4 * (0.003**2 - 0.002**2)
    l_bush = 0.0015 + 0.006 + 0.0012 + 0.0014
    joints.append({
        "id": "jetson_clamp", "fastener": "m2x12_shcs_a4", "tag": "ASSUMED", "src": SRC_JET,
        "note": "Module to the roof at the module's four thermal-solution holes (3.2 mm, on "
                "43.2 x 28.8 mm around the SoC; CAD). They are the only holes of the module "
                "that can carry the reaction of the gap pad; without them the pad bends the "
                "module between its connector and its two retention standoffs. The maker's "
                "screws there are M2 shoulder screws on a leaf spring with their heads under "
                "the module and no hole in the carrier below them: they cannot be driven once "
                "the module is seated, and they hold a heat sink, not a roof. Design here "
                "(ASSUMED, not in the CAD): a stainless spring backplate behind the module "
                "with four M2 threaded bushings 3 mm in diameter that come up through the "
                "holes and end 6 mm above the module board; four M2 x 12 socket head screws "
                f"(A2-70) from the roof top through 2.4 mm holes of the roof, {mm(free)} mm "
                "free, 3 mm (1.5 d) in the bushing. The holes are 2.7 mm outside the "
                "pedestal. The pad thickness is set by the carrier standoffs and the "
                "pedestal, the spring gives the pad pressure. The four steel screws carry "
                "0.1 percent of what the pad carries. Head leg: roof to the middle of the "
                "screw; thread leg: screw, bushing, backplate to the module",
        "head": [
            gpart("contact, socket head on the roof top", H_STEEL * a_head, "ASSUMED",
                  f"h {H_STEEL:g} W/m2/K (ASSUMED) x {a_head * 1e6:.2f} mm2 (annulus 3.8 / 2.4)",
                  SRC_BOLT),
            gpart("M2 shank, head to bolt node", K_A2 * M2_AS / half, "DERIVED",
                  f"k A / L: 14.4 W/m/K x 2.07 mm2 (M2 stress area) / {mm(half)} mm: half of "
                  f"{mm(cond)} mm = 4 roof + {mm(free)} free + 1.5 (half of the engagement)"),
        ],
        "thread": [
            gpart("M2 shank, bolt node to the middle of the engagement", K_A2 * M2_AS / half,
                  "DERIVED", f"k A / L: 14.4 W/m/K x 2.07 mm2 / {mm(half)} mm (the other half)"),
            gpart("thread contact, screw to bushing", H_THREAD * a_thr, "ASSUMED",
                  f"h {H_THREAD:g} W/m2/K (ASSUMED) x {a_thr * 1e6:.1f} mm2 (cylinder at the "
                  "1.74 mm pitch diameter over 3 mm)"),
            gpart("bushing, engagement to the backplate", K_A2 * a_bush / l_bush, "DERIVED",
                  f"k A / L: 14.4 W/m/K x {a_bush * 1e6:.2f} mm2 (3 / 2 mm tube) / "
                  f"{mm(l_bush)} mm"),
            gpart("contact, backplate to the underside of the module", H_POLY * 20e-6,
                  "ASSUMED", f"h {H_POLY:g} W/m2/K (ASSUMED: the backplate bears on the board "
                  "through an insulating film) x 20 mm2 per screw (ASSUMED)"),
        ],
        "bolts": [{"at_m": roof_pt(CAR_X0 + x, CAR_S0 + y), "a": roof_zone_at(CAR_X0 + x,
                                                                              CAR_S0 + y),
                   "b": "jetson"} for x, y in MOD_HOLES],
    })

    # EPS board on four bosses of the roof
    a_pad = math.pi / 4 * (0.0052**2 - 0.0032**2)
    a_hd = math.pi / 4 * (0.0055**2 - 0.0032**2)
    engage = 0.006 - EPS_T
    half = (EPS_T + engage / 2) / 2
    a_boss = math.pi / 4 * (BOSS_EPS_D**2 - 0.004**2)
    g_board = 2 * math.pi * K_PCB * EPS_T / math.log(0.025 / 0.0026)
    joints.append({
        "id": "eps_screws", "fastener": "m3x6_shcs_a4", "tag": "ASSUMED", "src": SRC_EPS,
        "note": "EPS board screwed to the roof at its own four mounting holes (v2 neglected "
                "the board screws). CAD: board 101.6 x 50.8 x 1.6 mm, every component on one "
                "face (the tallest 13.5 mm), the other face flat; four 3.2 mm holes with 5.2 "
                "mm pads on 93.6 x 42.8 mm, 4 mm from the edges. Design (ASSUMED): the flat "
                "back faces the roof at 2 mm, on four 7 mm bosses of the roof 2 mm high; M3 "
                "x 6 socket head (A2-70) from the component side through the board into a "
                f"locking helical insert in boss and roof ({mm(engage)} mm = "
                f"{engage / 0.003:.2f} d of the 6 mm of metal). CAD finding: at the two holes "
                "next to the connector blocks (board x = 4 mm) the block is 2.4 mm from the "
                "hole centre and an M3 socket head is 2.75 mm in radius, so those two screws "
                "must be M2.5 (head 4.5 mm) or the blocks relieved (OPEN); all four are "
                "modelled as M3, the difference is under 0.01 W/K. Placement (ASSUMED): body "
                "x = 104.6 mm - board x, s = 84.6 mm + board y, so the board is centred on the "
                "middle roof row, its connectors at the +x end wall, and its outer edge 1.7 "
                "mm clear of the bosses of that wall (v2 centred it 3.35 mm further out). "
                "Contact list: the board on the boss. The head leg does not repeat the "
                "in-plane term of the board, which the contact list carries (the two share "
                "it; the joint is 20 percent of the EPS path, see conductor eps_pad). Driven "
                "from below the removed roof",
        "head": [
            gpart("contact, socket head on the board pad", H_STEEL * a_hd, "ASSUMED",
                  f"h {H_STEEL:g} W/m2/K (ASSUMED, steel on a plated pad) x {a_hd * 1e6:.1f} "
                  "mm2 (annulus 5.5 / 3.2)"),
            gpart("M3 shank, head to bolt node", K_A2 * M3_AS / half, "DERIVED",
                  f"k A / L: 14.4 W/m/K x 5.03 mm2 / {mm(half)} mm (half of 1.6 board + "
                  f"{mm(engage / 2)})"),
        ],
        "thread": m3_thread_leg(half, engage, "the boss of the roof"),
        "contact": [
            gpart("EPS board, in-plane to the pad of the mounting hole", g_board, "ASSUMED",
                  f"2 pi k t / ln(ro / ri): k {K_PCB:g} W/m/K in the plane of the board "
                  "(ASSUMED; 10 to 35), t 1.6 mm, ri 2.6 mm (the pad), ro 25 mm (a quarter of "
                  "the board)"),
            gpart("contact, board pad on the boss", H_STEEL * a_pad, "ASSUMED",
                  f"h {H_STEEL:g} W/m2/K (ASSUMED, plated pad on bare aluminium) x "
                  f"{a_pad * 1e6:.1f} mm2 (annulus 5.2 / 3.2)"),
            gpart("boss 7 dia x 2", K_AL * a_boss / EPS_GAP, "DERIVED",
                  f"k A / L: 167 W/m/K x {a_boss * 1e6:.1f} mm2 (7 mm less the 4 mm insert "
                  "hole) / 2 mm"),
            gpart("constriction into the 4 mm roof", 4 * K_AL * BOSS_EPS_D / 2, "DERIVED",
                  "4 k a = 4 x 167 W/m/K x 3.5 mm"),
        ],
        "bolts": [{"at_m": roof_pt(EPS_X0 - x, EPS_S0 + y, EPS_D), "a": "eps",
                   "b": roof_zone_at(EPS_X0 - x, EPS_S0 + y)} for x, y in EPS_HOLES],
    })
    return joints


FASTENERS = {
    "m3x10_shcs_a4": {"material": "a2_70", "mass_kg": 0.001, "tag": "ASSUMED",
                      "note": "M3 x 10 socket head ISO 4762, A2-70 (18-8), with one flat "
                              "washer; about 1.0 g; into a locking helical insert"},
    "m3x8_shcs_a4": {"material": "a2_70", "mass_kg": 0.0009, "tag": "ASSUMED",
                     "note": "M3 x 8 socket head ISO 4762, A2-70, with one flat washer; about "
                             "0.9 g"},
    "m3x12_shcs_g10_a4": {"material": "a2_70", "mass_kg": 0.0015, "tag": "ASSUMED",
                          "note": "M3 x 12 socket head ISO 4762, A2-70, with its flat washer "
                                  "and two G10 washers 9.525 / 4.5 x 1.6; about 1.5 g"},
    "m2p5_standoff18_a4": {"material": "al6061", "mass_kg": 0.0014, "tag": "ASSUMED",
                           "note": "aluminium hexagon standoff 4.5 mm across flats x 18 mm, "
                                   "M2.5 female both ends (0.7 g), with its two M2.5 screws; "
                                   "about 1.4 g"},
    "m2x12_shcs_a4": {"material": "a2_70", "mass_kg": 0.0007, "tag": "ASSUMED",
                      "note": "M2 x 12 socket head ISO 4762, A2-70, with the M2 bushing it "
                              "threads into; about 0.7 g"},
    "m3x6_shcs_a4": {"material": "a2_70", "mass_kg": 0.0006, "tag": "ASSUMED",
                     "note": "M3 x 6 socket head ISO 4762, A2-70; about 0.6 g"},
}


# ------------------------------------------------------------------------ board surfaces
def carrier_surfaces():
    note = ("v3 assembly 4: the 100.0 x 79.0 x 1.57 mm carrier board (CAD) hangs under the "
            "tilted roof on four M2.5 standoffs, parallel to it, module side toward the roof, "
            f"its top face {mm(CAR_GAP)} mm below the roof underside (v2: 14.2 mm; the USB "
            "stack on that face is 16.9 mm tall in the CAD). Long edge along x, x -107.15 to "
            "-7.15 mm, s 51.85 to 130.85 mm from the high edge, which puts the SoC under the "
            "centre of the middle roof row (ASSUMED placement). Thin plate: two faces in the "
            "mid-plane of the board, component heights and board edges neglected")
    x0, s0 = CAR_X0 - 0.004, CAR_S0 - 0.017
    return [
        tilted("carrier_top", x0, s0, 0.100, 0.079, CAR_D, True, "pcb_conformal", "ASSUMED",
               note, SRC_JET),
        tilted("carrier_bottom", x0, s0, 0.100, 0.079, CAR_D, False, "pcb_conformal", "ASSUMED",
               "underside of the carrier board, faces the enclosure floor; see carrier_top",
               SRC_JET),
    ]


def eps_surfaces():
    note = ("v3 assembly 4: the 101.6 x 50.8 x 1.6 mm EPS board (CAD) is screwed to four "
            "bosses of the roof, parallel to it, its flat back toward the roof at 2 mm and "
            "its components toward the floor (v2: component side toward the roof at 15 mm). "
            "This face is the back of the board. x 3.0 to 104.6 mm, s 84.6 to 135.4 mm "
            "(ASSUMED placement). Thin plate: two faces in the mid-plane of the board. The gap "
            "pad fills 68 x 40 mm of the 2 mm gap; the radiation the tool finds across the "
            "rest of the gap is about 0.03 W/K beside the 0.8 W/K of the pad path")
    x0 = EPS_X0 - 0.1016
    return [
        tilted("eps_top", x0, EPS_S0, 0.1016, 0.0508, EPS_D, True, "pcb_conformal", "ASSUMED",
               note, SRC_EPS),
        tilted("eps_bottom", x0, EPS_S0, 0.1016, 0.0508, EPS_D, False, "pcb_conformal",
               "ASSUMED", "component side of the EPS board, faces the enclosure floor; see "
               "eps_top", SRC_EPS),
    ]


# -------------------------------------------------------------------- written conductors
def board_conductors(v2: dict):
    """The conductors of the boards; v2: the v2 conductors by id."""
    out = []
    tim = copy.deepcopy(v2["jetson_tim"])
    tim["b"] = "hsg_roof_pad"
    tim["parts"][0]["what"] = "2 mm thermal gap pad, SoC to the pedestal of the roof"
    tim["parts"][0]["note"] += (
        ". v3 assembly 4: value unchanged, now from the module to the pedestal hsg_roof_pad. "
        "The pad can only cover the SoC region, 37.8 x 38.0 mm (CAD; v2 assumed the module "
        f"outline 69.6 x 45); 8 W/K over {A_PED * 1e6:.0f} mm2 through 2 mm means an effective "
        f"conductivity of {8.0 * PAD_T / A_PED:.1f} W/m/K including both contacts, the top of "
        "what gap pads reach (OPEN: confirm the pad and its footprint)")
    out.append(tim)

    re = math.sqrt(X_HALF * (ROWS[2] - ROWS[1]) / math.pi)
    r0 = math.sqrt(A_PED / math.pi)
    g_spread = disc_to_mean(r0, re, T_SKIN)
    out.append({
        "id": "jrad_spread", "a": "hsg_roof_pad", "b": "hsg_roof_y2x1",
        "parts": [
            bar("pedestal, pad face to the roof skin", PED_W, PED_L, PED_H,
                f"k A / L: 167 W/m/K x {mm(PED_W)} x {mm(PED_L)} mm over the {mm(PED_H)} mm "
                "height"),
            gpart("in-plane spreading, pedestal footprint to the roof zone around it", g_spread,
                  "DERIVED",
                  "the v2 formula of jrad_spread on the zone: radial spreading in the 4 mm "
                  f"roof (k 167 W/m/K) from a disc of the pedestal area (radius {mm(r0)} mm) "
                  "to the mean of a disc of the area of the zone hsg_roof_y2x1 (114.3 x 70 mm, "
                  f"radius {mm(re)} mm), heat lost evenly over the annulus: R = [re^4 "
                  "ln(re/r0) / D^2 - re^2 / (2 D) - 1/4] / (2 pi k t), D = re^2 - r0^2. v2 "
                  "spread a 69.6 x 45 mm footprint into the whole roof half (8.45 W/K); the "
                  "rest of that spreading is now the in-plane conductors between the roof "
                  "zones", "research/conduction_network.md 6, 7"),
        ],
    })

    r0e = math.sqrt(A_EPS_PAD / math.pi)
    pad = copy.deepcopy(v2["eps_pad"]["parts"][0])
    pad["note"] += (". v3 assembly 4: value unchanged; the pad is now on the flat back of "
                    "the board, 68 x 40 mm, 2 mm thick")
    out.append({
        "id": "eps_pad", "a": "eps", "b": "hsg_roof_y2x2",
        "note": "v3 assembly 4: EPS to the roof zone above it. In v2 the pad sat between the "
                "component side and the roof with the board 15 mm away, which a 2 mm pad "
                "cannot bridge (CAD: parts from 1.8 to 13.5 mm tall on that side, which parts "
                "are hot is not known). Here the flat back of the board faces the roof at 2 "
                "mm and the heat crosses the board first; that term now sets the path. The "
                "four board screws are the joint eps_screws, in parallel (rule S7 reports the "
                "two paths on one node pair)",
        "parts": [
            gpart("EPS board, through the thickness under the pad",
                  K_G10 * A_EPS_PAD / EPS_T, "ASSUMED",
                  f"k A / t: 0.56 W/m/K (plain FR4 / G10 through the thickness; thermal vias "
                  f"under the hot parts would give 3 to 10 times this, OPEN) x "
                  f"{A_EPS_PAD * 1e6:.0f} mm2 / 1.6 mm. Pad footprint 68 x 40 mm ASSUMED: the "
                  "back of the board between the connector end and the far holes, clear of "
                  "the four bosses", SRC_EPS),
            pad,
            gpart("in-plane spreading, EPS pad footprint to the roof zone around it",
                  disc_to_mean(r0e, re, T_SKIN), "DERIVED",
                  "the v2 formula (see conductor jrad_spread) from a disc of the pad area "
                  f"(radius {mm(r0e)} mm) to the mean of a disc of the area of the zone "
                  f"hsg_roof_y2x2 (radius {mm(re)} mm)", "research/conduction_network.md 6, 7"),
        ],
    })

    board = copy.deepcopy(v2["jetson_board"])
    board["parts"][0]["note"] += (
        ". v3 assembly 4: value unchanged, not re-derived. CAD: the module is held on the "
        "carrier by its 260-pin connector and two M2.5 retention standoffs 6.56 mm tall; the "
        "four shoulder screws of the maker's heat sink are replaced by the clamp to the roof "
        "(joint jetson_clamp), so this path is the connector and two standoffs, toward the low "
        "end of the stated range")
    out.append(board)
    return out


# ----------------------------------------------------------------------------------- apply
def apply(graph: dict) -> dict:
    """Return a copy of the graph with assembly 4 (Jetson and EPS enclosure) applied.

    Inputs: graph (dict): a tcs-graph/1 dict that still holds the v2 nodes and conductors of
        this assembly (the assembly-1 graph, with or without other assemblies applied).
    Outputs: dict: a new graph; the input is not changed. Only the nodes, conductors, joints
        and fasteners of this assembly are replaced or added; shared keys are merged.
    """
    g = copy.deepcopy(graph)
    before = mass_of(g)
    by_id = {n["id"]: n for n in g["nodes"]}
    missing = [i for i in REMOVED + KEPT if i not in by_id]
    if missing:
        raise ValueError(f"assembly 4: nodes {missing} are not in the graph")
    v2c = {c["id"]: c for c in g["conductors"] if c["id"] in V2_CONDUCTORS}
    if set(v2c) != set(V2_CONDUCTORS):
        raise ValueError(f"assembly 4: conductors {sorted(set(V2_CONDUCTORS) - set(v2c))} "
                         "are not in the graph")
    for cond in g["conductors"]:
        if cond["id"] not in v2c and (cond["a"] in REMOVED or cond["b"] in REMOVED):
            raise ValueError(f"assembly 4: conductor {cond['id']} of another assembly ends on "
                             "a node this assembly replaces")
    for row in g.get("power", []):
        if row["node"] in REMOVED:
            raise ValueError(f"assembly 4: power row on {row['node']}")

    v2_surfaces = {s["id"]: s for nid in ("housing_jetson", "housing_eps")
                   for s in by_id[nid].get("surfaces", [])}
    new_nodes = roof_nodes() + [pad_node(by_id["jetson_radiator"]["limits"])] \
        + wall_nodes(v2_surfaces)

    # the kept nodes
    by_id["jetson_carrier"]["surfaces"] = carrier_surfaces()
    by_id["eps"]["surfaces"] = eps_surfaces()
    by_id["jetson"]["mass"].append({
        "what": "spring backplate of the module clamp", "material": "a2_70", "mass_kg": 0.004,
        "tag": "ASSUMED", "note": "v3 assembly 4: stainless backplate behind the module with "
        "four M2 bushings (see joint jetson_clamp); about 4 g"})
    by_id["jetson"]["view_xy"] = [12, 3]
    by_id["jetson_carrier"]["view_xy"] = [12, 2]
    by_id["eps"]["view_xy"] = [15, 4]

    nodes, placed = [], False
    for node in g["nodes"]:
        if node["id"] in REMOVED:
            if not placed:
                nodes += new_nodes
                placed = True
            continue
        nodes.append(node)
    g["nodes"] = nodes

    # conductors
    conductors, placed = [], False
    for cond in g["conductors"]:
        if cond["id"] in v2c:
            if not placed:
                conductors += board_conductors(v2c) + in_plane_conductors()
                placed = True
            continue
        conductors.append(cond)
    g["conductors"] = conductors

    # fasteners, joints, materials: merged, never overwritten
    joints = build_joints(g)
    g.setdefault("fasteners", {})
    for fid, fastener in FASTENERS.items():
        if fid in g["fasteners"]:
            raise ValueError(f"assembly 4: fastener id {fid} is taken")
        g["fasteners"][fid] = fastener
    g.setdefault("joints", [])
    taken = {j["id"] for j in g["joints"]}
    for joint in joints:
        if joint["id"] in taken:
            raise ValueError(f"assembly 4: joint id {joint['id']} is taken")
    g["joints"] += joints
    g["materials"].setdefault("a2_70", {
        "cp_j_per_kg_k": 500.0, "k_w_per_m_k": K_A2, "rho_kg_per_m3": 8000.0, "tag": "ASSUMED",
        "src": "INPUTS 8.4", "note": "18-8 (A2-70) stainless screws; as assembly 1"})

    after = mass_of(g)
    bolts = sum(len(j["bolts"]) for j in joints)
    bolt_mass = sum(FASTENERS[j["fastener"]]["mass_kg"] * len(j["bolts"]) for j in joints)
    g["totals"]["mass_kg"] = round(after, 3)
    g["totals"]["note"] += (
        f". v3 assembly 4: {after:.3f} kg = {before:.3f} kg {after - before:+.3f} kg: the "
        f"{bolts} bolts and standoffs of its joints ({bolt_mass:.4f} kg; v2 carried no "
        "fastener mass on the enclosure), the pedestal under the Jetson pad, the screw bosses "
        "and foot lugs of the walls, the EPS bosses and the clamp backplate, less the larger "
        "v2 pad patch")
    g["description"] = (
        "DRAFT, v3 assembly 4 (Jetson and EPS enclosure), applied by "
        "design/v3_drafts/a4_housing/build_a4.py. Owner 2026-12-03: the Jetson and the EPS "
        "are mounted into the radiative plate with the bolts of each board; the plate keeps "
        "its walls; there is no separate EPS housing. The v2 nodes housing_jetson, "
        "housing_eps and jetson_radiator are replaced by the radiator plate in 6 zones "
        "(hsg_roof_y1x1 to hsg_roof_y3x2), its pedestal under the Jetson pad (hsg_roof_pad, "
        "which takes the 80 C limit) and six wall panel nodes (hsg_wall_inb_x1, _x2, "
        "hsg_wall_outb_x1, _x2, hsg_wall_end_xm, _xp); jetson, jetson_carrier and eps keep "
        "their ids, power and limits. Joints, every bolt a node: hsg_roof_inb, hsg_roof_outb, "
        "hsg_roof_end (roof to walls, 22 M3), hsg_corner_inb, hsg_corner_outb (6 M3), "
        "hsg_foot (6 M3 on G10 washers into the mounting plate), carrier_standoffs (4 M2.5 "
        "standoffs), jetson_clamp (4 M2), eps_screws (4 M3). " + g["description"])
    return g


def report(graph: dict) -> None:
    """Per-joint table: one bolt's branches, the joint total and the v2 conductor."""
    mine = {"hsg_roof_inb", "hsg_roof_outb", "hsg_roof_end", "hsg_corner_inb",
            "hsg_corner_outb", "hsg_foot", "carrier_standoffs", "jetson_clamp", "eps_screws"}
    print("\njoint, bolts, head, thread, bolt path, contact per bolt, per bolt, total (W/K)")
    total = {}
    for j in graph["joints"]:
        if j["id"] not in mine:
            continue
        n = len(j["bolts"])
        head, thread = series(j["head"]), series(j["thread"])
        contact = series(j["contact"]) if "contact" in j else 0.0
        path = 1.0 / (1.0 / head + 1.0 / thread)
        total[j["id"]] = n * (path + contact)
        print(f"{j['id']:18s} {n:2d}  {head:.5f}  {thread:.5f}  {path:.5f}  {contact:.5f}  "
              f"{path + contact:.5f}  {n * (path + contact):.4f}")
    cond = {c["id"]: series(c["parts"]) for c in graph["conductors"]}
    rows = [
        ("jetson_tim", cond["jetson_tim"], "jetson_tim"),
        ("jrad_spread", cond["jrad_spread"], "jrad_spread"),
        ("carrier_standoffs (joint)", total["carrier_standoffs"], "carrier_standoffs"),
        ("eps_pad", cond["eps_pad"], "eps_pad"),
        ("eps_pad + eps_screws", cond["eps_pad"] + total["eps_screws"], "eps_pad"),
        ("roof x1 to x2, 3 rows", sum(cond[f"{roof_id(j, 1)}_y{j}x2"] for j in (1, 2, 3)),
         "roof_halves"),
        ("hsg_foot (joint)", total["hsg_foot"], "housing_plate_j + housing_plate_e"),
        ("jetson_board", cond["jetson_board"], "jetson_board"),
    ]
    print("\nv3 conductor or joint, W/K, v2 conductor, W/K, change")
    for name, val, v2 in rows:
        print(f"{name:28s} {val:8.4f}  {v2:34s} {V2_G[v2]:8.4f}  "
              f"{100 * (val / V2_G[v2] - 1):+6.1f} %")
    print("\nconductors written by assembly 4, W/K")
    for c in graph["conductors"]:
        if c["id"].startswith("hsg_") or c["id"] in ("jetson_tim", "jrad_spread", "eps_pad",
                                                     "jetson_board"):
            parts = ", ".join(f"{series([p]):.4g}" for p in c["parts"])
            print(f"  {c['id']:26s} {c['a']:18s} {c['b']:18s} {series(c['parts']):8.4f}  "
                  f"[{parts}]")
    surfaces = sum(len(n.get("surfaces", [])) for n in graph["nodes"])
    bolts = sum(len(j["bolts"]) for j in graph["joints"])
    print(f"\nwritten nodes {len(graph['nodes'])}, bolts {bolts}, surfaces {surfaces}, "
          f"mass {graph['totals']['mass_kg']} kg")


def main() -> None:
    source = ROOT / "design" / "v3_drafts" / "a1_plates" / "v3_a1.json"
    graph = apply(json.loads(source.read_text(encoding="utf-8")))
    graph["name"] = "v3_a4"
    out = HERE / "v3_a4.json"
    out.write_text(json.dumps(graph, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    report(graph)


if __name__ == "__main__":
    main()

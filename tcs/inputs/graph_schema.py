"""Data classes of a graph file (``graphs/<name>.json``, schema ``tcs-graph/1``).

Also holds the records shared with environment files: provenance, surfaces, finishes
and conductors.

Non-obvious behaviour:
    - Every value is SI. Temperatures written in deg C (``*_c``) are stored in kelvin
      (``*_k``); ``max_rate_c_per_min`` is stored as ``max_rate_k_per_s``. Angles keep
      degrees and say so in the field name (``angle_deg``).
    - The shapes of a surface (``Shape``, ``Direction``, ``Coord``) are in
      ``shape_schema``.
    - ``tag`` is kept as the written text (``None`` when absent); rule S6 checks it, so a
      bad tag is a finding, not a load failure.
    - A conductor has either ``parts`` (in series) or a ``switch``; the loader enforces
      that exactly one is present.
    - Every surface names a finish (payload and near surfaces alike). A finish has an
      absorptance per life; a finish that does not age has two equal values.
      ``min_temp_c`` of a finish is stored as ``min_temp_k``.
    - A control scheme (``controls``) chooses the power mode from node temperatures. A
      rule names a limit of its sensed nodes and two offsets in K from it; each sensed
      node uses its own value of that limit. A ``hot_*`` limit makes a rule that trips
      upward, a ``cold_*`` limit one that trips downward (``LimitName.hot``).

Satisfies: spec 5.3, 5.5 (thermal tool redesign); closed-loop duty plan, "Control scheme".
"""

import enum
import math
from dataclasses import dataclass, field

from ..types import Life, SwitchSense, ThermalSwitch
from .shape_schema import Coord, Direction, Shape, Vec3

TAGS: frozenset[str] = frozenset({"GIVEN", "DERIVED", "VERIFIED", "SNIPPET", "ASSUMED", "OPEN"})
MOUNT = "mount"
"""The reserved id a graph conductor names as end ``b`` to make a mount leg."""


@dataclass(slots=True, frozen=True)
class Provenance:
    """Where a value comes from.

    Inputs:
        tag (str | None): one of ``TAGS`` as written, or None when absent.
        src (str | None): source text, for example ``"INPUTS 3.2"``.
        note (str | None): free text; "Waits for Aegis" in it selects the P1 table.
    """

    tag: str | None
    src: str | None
    note: str | None


NO_PROVENANCE = Provenance(None, None, None)


@dataclass(slots=True, frozen=True)
class Surface:
    """One radiating surface, payload or near surface.

    Inputs:
        id (str): unique id.
        shape (Shape): the written form.
        masked_by (tuple[str, ...]): ids of coplanar surfaces (or ``mount_footprint``)
            that are holes in this one.
        finish (str): id of a finish of the same file.
        prov (Provenance): provenance.
    """

    id: str
    shape: Shape
    masked_by: tuple[str, ...]
    finish: str
    prov: Provenance


@dataclass(slots=True, frozen=True)
class Finish:
    """Optical properties of a surface: solar absorptance per life and IR emittance.

    Inputs: id (str); absorptance_bol, absorptance_eol (float): solar absorptance at
        beginning and end of life; emittance (float): hemispherical IR emittance;
        min_temp_k (float | None): lowest allowed temperature (an adhesive rating, for
        example), None when the finish has none; prov (Provenance).
    """

    id: str
    absorptance_bol: float
    absorptance_eol: float
    emittance: float
    min_temp_k: float | None
    prov: Provenance

    def absorptance(self, life: Life) -> float:
        """Solar absorptance at one life.

        Inputs: life (Life). Outputs: float.
        """
        return self.absorptance_bol if life is Life.BOL else self.absorptance_eol


@dataclass(slots=True, frozen=True)
class ConductorPart:
    """One part of a conductor; parts of a conductor are in series.

    Inputs:
        what (str | None): description.
        g_w_per_k (float | None): a conductance, or None for a bar.
        material (str | None), section_m (tuple[float, float] | None),
            length_m (float | None): a bar of conductance k A / L.
        count (int): identical parts in parallel (default 1).
        prov (Provenance): provenance.
    Notes: the loader guarantees either ``g_w_per_k`` or all three bar fields.
    """

    what: str | None
    g_w_per_k: float | None
    material: str | None
    section_m: tuple[float, float] | None
    length_m: float | None
    count: int
    prov: Provenance


@dataclass(slots=True, frozen=True)
class SwitchDef:
    """Switched conductance as written (deg C converted to kelvin).

    Inputs:
        g_on_w_per_k, g_off_w_per_k (float): conductance on and off.
        on_above_k, off_below_k (float): switching temperatures.
        sense (SwitchSense): ``colder_end``, ``a`` or ``b`` in the file.
        q_max_w (float | None): transport limit; None is no limit.
        starts_on (bool): state at the start of a transient.
        prov (Provenance): provenance.
    """

    g_on_w_per_k: float
    g_off_w_per_k: float
    on_above_k: float
    off_below_k: float
    sense: SwitchSense
    q_max_w: float | None
    starts_on: bool
    prov: Provenance

    def to_thermal_switch(self) -> ThermalSwitch:
        """Map onto the kept solver's switch.

        Outputs: ThermalSwitch; ``q_max_w`` None becomes ``math.inf``.
        """
        q_max = math.inf if self.q_max_w is None else self.q_max_w
        return ThermalSwitch(
            g_on_w_per_k=self.g_on_w_per_k,
            g_off_w_per_k=self.g_off_w_per_k,
            t_on_k=self.on_above_k,
            t_off_k=self.off_below_k,
            sense=self.sense,
            q_max_w=q_max,
            initial_on=self.starts_on,
        )


@dataclass(slots=True, frozen=True)
class ConductorDef:
    """A conductor record of a graph or environment file.

    Inputs:
        id, a, b (str): id and end nodes; heat flow is positive from a to b.
        parts (tuple[ConductorPart, ...]): series parts; empty when switched.
        switch (SwitchDef | None): the switch; None for a fixed conductor.
        prov (Provenance): record-level note/src/tag (optional).
        poses (tuple[str, ...] | None): the graph poses in which the conductor exists;
            None (the key left out) is every pose. Graph files only.
        origin (str | None): for a conductor made by ``expand_joints``, the path of the
            record it comes from (``joints[<id>].bolts[<i>]`` or ``joints[<id>]``); None
            for a written conductor.
    Notes: in a graph, ``b`` may be the reserved id ``mount`` (a mount leg; ``is_leg``).
    """

    id: str
    a: str
    b: str
    parts: tuple[ConductorPart, ...]
    switch: SwitchDef | None
    prov: Provenance
    poses: tuple[str, ...] | None = None
    origin: str | None = None

    def in_pose(self, pose: str) -> bool:
        """True when the conductor exists in a pose. Inputs: pose (str). Outputs: bool."""
        return self.poses is None or pose in self.poses

    @property
    def is_leg(self) -> bool:
        """True for a mount leg: end ``b`` is the reserved id ``mount``. Outputs: bool."""
        return self.b == MOUNT


@dataclass(slots=True, frozen=True)
class Material:
    """A material.

    Inputs:
        id (str); cp_j_per_kg_k (float);
        k_w_per_m_k (float | None): needed for bar parts;
        rho_kg_per_m3 (float | None): needed for ``size_m`` mass items;
        prov (Provenance).
    """

    id: str
    cp_j_per_kg_k: float
    k_w_per_m_k: float | None
    rho_kg_per_m3: float | None
    prov: Provenance


@dataclass(slots=True, frozen=True)
class Rotation:
    """One rotation of a pose move or of an environment placement.

    Inputs:
        group (str | None): node group turned (pose moves); None in a placement.
        axis (Direction): rotation axis; right-hand rule.
        pivot_m (Vec3): point on the axis; the origin when not written.
        angle_deg (float): angle.
    """

    group: str | None
    axis: Direction
    pivot_m: Vec3
    angle_deg: float


@dataclass(slots=True, frozen=True)
class Pose:
    """A pose: rotations applied in order to the surfaces as written.

    Inputs: id (str); moves (tuple[Rotation, ...]), empty for "as written";
        prov (Provenance).
    Notes: a pose written with ``group/axis/pivot_m/angle_deg`` at its top level is
    stored as one move.
    """

    id: str
    moves: tuple[Rotation, ...]
    prov: Provenance


@dataclass(slots=True, frozen=True)
class PowerRow:
    """Dissipation of one node per mode.

    Inputs: node (str); w (dict[str, float]): watts per mode name; prov (Provenance).
    """

    node: str
    w: dict[str, float]
    prov: Provenance


class LimitName(enum.Enum):
    """The four temperature limits of a node, by the key of the file."""

    COLD_SURVIVAL = "cold_survival_c"
    COLD_OPERATING = "cold_operating_c"
    HOT_OPERATING = "hot_operating_c"
    HOT_SURVIVAL = "hot_survival_c"

    @property
    def hot(self) -> bool:
        """True for an upper limit. Outputs: bool."""
        return self in (LimitName.HOT_OPERATING, LimitName.HOT_SURVIVAL)


class RuleWhen(enum.Enum):
    """When a latched rule commands its mode (file words in lower case)."""

    ALWAYS = "ALWAYS"
    SUNLIT = "SUNLIT"
    ECLIPSE = "ECLIPSE"


@dataclass(slots=True, frozen=True)
class ControlRule:
    """One latch rule of a control scheme.

    Inputs:
        id (str): unique in the scheme.
        sense (tuple[str, ...]): ids of the nodes whose temperature the rule reads.
        limit (LimitName): the limit of each sensed node the two offsets count from.
        trip_offset_k, reset_offset_k (float): the rule latches when any sensed node
            passes ``limit + trip_offset_k`` and releases when every sensed node is back
            past ``limit + reset_offset_k``, K.
        mode (str): the power mode a latched rule commands (``off`` or a graph mode).
        when (RuleWhen): the part of the orbit in which it commands.
    """

    id: str
    sense: tuple[str, ...]
    limit: LimitName
    trip_offset_k: float
    reset_offset_k: float
    mode: str
    when: RuleWhen


@dataclass(slots=True, frozen=True)
class ControlDef:
    """One control scheme: two default modes and latch rules in priority order.

    Inputs:
        id (str); default_sunlit, default_eclipse (str): the mode without a commanding
            rule, in sunlight and in eclipse; rules (tuple[ControlRule, ...]): the first
            latched rule whose ``when`` matches commands; prov (Provenance).
    """

    id: str
    default_sunlit: str
    default_eclipse: str
    rules: tuple[ControlRule, ...]
    prov: Provenance

    def modes(self) -> tuple[str, ...]:
        """Every mode the scheme can command, each once, defaults first.

        Outputs: tuple[str, ...]: sunlit default, eclipse default, then the rule modes
        in rule order.
        """
        found = [self.default_sunlit, self.default_eclipse, *(r.mode for r in self.rules)]
        return tuple(dict.fromkeys(found))


@dataclass(slots=True, frozen=True)
class Footprint:
    """Area of the mount plane the payload covers (a hole for environment plates).

    Inputs: id (str); x_m, y_m, z_m (Coord): one number, two spans; prov (Provenance).
    """

    id: str
    x_m: Coord
    y_m: Coord
    z_m: Coord
    prov: Provenance


@dataclass(slots=True, frozen=True)
class GraphMount:
    """The payload node that is bolted down, and its footprint.

    Inputs: node (str | None): None when the graph has mount legs instead (or only a
        footprint); footprint (Footprint | None).
    """

    node: str | None
    footprint: Footprint | None


@dataclass(slots=True, frozen=True)
class MassItem:
    """One mass item of a node.

    Inputs:
        what (str | None); material (str);
        mass_kg (float | None) or size_m (Vec3 | None): exactly one is set;
        prov (Provenance).
    """

    what: str | None
    material: str
    mass_kg: float | None
    size_m: Vec3 | None
    prov: Provenance


@dataclass(slots=True, frozen=True)
class Limits:
    """Temperature limits of a node; a limit that does not exist is None.

    Inputs:
        cold_survival_k, cold_operating_k, hot_operating_k, hot_survival_k
            (float | None): limits in kelvin.
        max_rate_k_per_s (float | None): largest allowed rate (file: deg C per minute).
        prov (Provenance).
    """

    cold_survival_k: float | None
    cold_operating_k: float | None
    hot_operating_k: float | None
    hot_survival_k: float | None
    max_rate_k_per_s: float | None
    prov: Provenance

    def value_k(self, name: LimitName) -> float | None:
        """One limit by its name. Inputs: name (LimitName). Outputs: float | None, K."""
        if name is LimitName.COLD_SURVIVAL:
            return self.cold_survival_k
        if name is LimitName.COLD_OPERATING:
            return self.cold_operating_k
        if name is LimitName.HOT_OPERATING:
            return self.hot_operating_k
        return self.hot_survival_k


@dataclass(slots=True, frozen=True)
class GraphNode:
    """A payload node (always a diffusion node).

    Inputs:
        id (str); label (str | None); group (str | None);
        view_xy (tuple[int, int] | None): cell in the graph drawing;
        mass (tuple[MassItem, ...]); limits (Limits | None);
        surfaces (tuple[Surface, ...]); prov (Provenance): optional note/src/tag.
        at_m (Vec3 | None): a point of the node in the body frame (``at_m`` of the
            file); it moves with the node's group like its surfaces. None when not
            written.
        origin (str | None): for a node made by ``expand_joints``, the path of the
            record it comes from (``joints[<id>].bolts[<i>]``); None for a written node.
    """

    id: str
    label: str | None
    group: str | None
    view_xy: tuple[int, int] | None
    mass: tuple[MassItem, ...]
    limits: Limits | None
    surfaces: tuple[Surface, ...]
    prov: Provenance
    at_m: Vec3 | None = None
    origin: str | None = None


@dataclass(slots=True, frozen=True)
class Fastener:
    """One bolt set of the ``fasteners`` table (screw, washers, insert).

    Inputs: id (str); material (str): a material of the graph (its ``cp_j_per_kg_k``
        gives the heat capacity); mass_kg (float): mass of one bolt set; prov (Provenance).
    """

    id: str
    material: str
    mass_kg: float
    prov: Provenance


@dataclass(slots=True, frozen=True)
class Bolt:
    """One bolt of a joint.

    Inputs: at_m (Vec3): position, body frame; a (str): the node the head bears on;
        b (str): the node it threads into (or ``mount``).
    """

    at_m: Vec3
    a: str
    b: str


@dataclass(slots=True, frozen=True)
class Joint:
    """A bolted joint as written; ``expand_joints`` turns it into nodes and conductors.

    Inputs:
        id (str); fastener (str): an id of ``fasteners``;
        head, thread (tuple[ConductorPart, ...]): series parts from ``a`` to the bolt and
            from the bolt to ``b``;
        contact (tuple[ConductorPart, ...] | None): series parts of the plate-to-plate
            path of one bolt; None when written without (no such path);
        bolts (tuple[Bolt, ...]); poses (tuple[str, ...] | None): as on a conductor;
        prov (Provenance).
    """

    id: str
    fastener: str
    head: tuple[ConductorPart, ...]
    thread: tuple[ConductorPart, ...]
    contact: tuple[ConductorPart, ...] | None
    bolts: tuple[Bolt, ...]
    poses: tuple[str, ...] | None
    prov: Provenance


@dataclass(slots=True, frozen=True)
class Totals:
    """Stated totals; not model input, compared with the sums (rules M1, M2).

    Inputs: mass_kg (float | None); power_w (dict[str, float]); prov (Provenance).
    """

    mass_kg: float | None
    power_w: dict[str, float]
    prov: Provenance


@dataclass(slots=True, frozen=True)
class Graph:
    """A whole graph file.

    Inputs:
        source (str): file name the graph was read from (used in finding ids).
        name, description, frame (str): ``name`` must equal the file stem (S9).
        totals (Totals | None); materials, finishes, poses (dict by id);
        power (tuple[PowerRow, ...]); mount (GraphMount | None);
        nodes (tuple[GraphNode, ...]); conductors (tuple[ConductorDef, ...]);
        controls (dict[str, ControlDef]): control schemes by id, empty when the file
        has none.
        fasteners (dict[str, Fastener]): the ``fasteners`` table, empty when absent.
        joints (tuple[Joint, ...]): the joints as written, empty when absent. After
            ``expand_joints`` their bolts are also in ``nodes`` and ``conductors``
            (records with ``origin`` set); the joints stay for reporting.
    """

    source: str
    name: str
    description: str
    frame: str
    totals: Totals | None
    materials: dict[str, Material]
    finishes: dict[str, Finish]
    poses: dict[str, Pose]
    power: tuple[PowerRow, ...]
    mount: GraphMount | None
    nodes: tuple[GraphNode, ...]
    conductors: tuple[ConductorDef, ...]
    controls: dict[str, ControlDef]
    fasteners: dict[str, Fastener] = field(default_factory=dict)
    joints: tuple[Joint, ...] = ()

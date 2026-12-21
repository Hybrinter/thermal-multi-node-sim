"""Point -> ``Network`` and ``LoadSchedule`` (spec 3.1, 3.2; notes R7, R10, R11, R12, R33).

``Assembler`` holds one environment (graph, environment, study, configuration and the
traced geometry of every pose) and builds the solver input of any ``Point``. It reuses
work: the geometry is traced once (``EnvSetup``), the load view once per geometry and
frame (in the ``envload.ViewStore`` given to the constructor, which the resolve and the
heat-flow pages of the command share),
the flux-set-free unit part of the incident loads (``envload.unit_loads``, the one
(cap x time) albedo product) once per (pose, frame, beta) (an LRU of ``UNIT_LRU_SIZE``
entries), the incident loads once per (pose, frame, beta, flux set) (an LRU of
``LRU_SIZE`` entries, scaled from the unit part), the absorption matrices once per (pose,
orientation, life) and the infrared links once per (pose, orientation).

Network (node order): payload nodes in graph order (diffusion, heat capacity from the
mass items), environment nodes in file order (boundary nodes at the temperature of the
side of the point's flux set, diffusion nodes with their heat capacity), then ``space``
(boundary, at ``space_temp_k``). Sky-region nodes are environment boundary nodes; with
``space`` they are the black sinks of the exchange (R7). Conductors: the graph's
(switches mapped to ``ThermalSwitch``), ``mount`` (payload mount node to the environment
node), the environment's. Radiation: ``exchange.ir_links`` of the finish emittances.

Mount legs: a graph conductor with ``b`` = ``mount`` keeps its place and its own
conductance, with end b replaced by the environment's ``mount.to``; in an environment
without a mount it is left out. The one ``mount`` conductor (``mount.node``, the
environment's ``g_w_per_k``) is built only for a graph without legs.
``Problem.mount_indices`` holds the conductor indices of the legs, or of ``mount``.

Loads: per band the incident power per surface (flux x net area) times the absorption
matrix of that band at the point's life (R11), summed into nodes; plus the power of the
schedule's one mode, the same at every time. The load schedule is periodic with the
orbit period and its samples are the flux grid. The steady loads are the orbit mean of
the absorbed loads plus the power of the mode (R12). ``Problem.mode`` is that mode.

Control scheme (a point with ``control``): the power is not known before the solve. The
load schedule holds the environment loads only, on the flux grid; ``Problem.control``
holds the scheme in arrays (the power of every mode, the two default modes and the
rules with their trip and reset temperatures in K); the solver adds the power of the
mode it chooses at every step. ``mean_loads_w`` is then the orbit mean of the environment
loads alone, and ``Problem.mode`` is None.

Environment power (``power_w`` of a diffusion node of the environment,
``schedule.env_power`` at the side of the point's flux set, the side that also picks the
boundary temperatures, ``schedule.flux_side``): a constant load, the same in every mode.
It is added where the mode power is: the load schedule and the steady loads of a point
with a schedule, ``steady_problem``, the ``power`` of ``bands_at`` and, with a control
scheme, every row of ``CompiledControl.mode_power_w`` (so the controller, the energy of
the modes, the bracket runs and the heat-flow power rows all hold it).
``compiled_control`` alone gives the graph power only; ``problem`` adds the environment
power. ``Problem.env_power_w`` keeps the vector for rule B1. An environment without
``power_w`` adds zeros, which leaves every sum bit-for-bit as before.

Constant power (``steady_problem``): the caller gives the environment loads per node and
a graph mode; the problem has no schedule, and ``Problem.mode`` is that mode. A point
without a schedule (a bound case) uses this path; ``flux_bands`` does not need the
schedule either.

LRU size. A hot bound takes 11 betas for 3 flux sets (33 incident entries); ``LRU_SIZE``
64 covers that with room. One entry holds three (T, S) float64 arrays: at 1440 samples and
38 surfaces about 1.3 MB, so a full cache holds about 84 MB. The 3 flux sets of a hot bound
share the 11 unit entries of its betas; ``UNIT_LRU_SIZE`` 12 covers them. One unit entry
holds three (T, F) float64 arrays: at 1440 samples and 40 facets about 1.4 MB, so a full
cache holds about 17 MB.

Frames: a station environment uses ``station_frames(attitude)``; a free one
``free_frames(orientation)``. The exchange depends on the orientation only in a free
environment with sky regions (``build.exchange_for`` per orientation).

Classes: EnvSetup, Problem, Bands, Assembler. Functions: periodic_interp, periodic_mean,
node_names, output_nodes, controller_of.

Satisfies: spec 3.1, 3.2, 4.2, 4.3, notes R7, R10, R11, R12, R33.
"""

from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import partial

import numpy as np

from ..cases.envload import (
    FrameKey,
    Frames,
    LoadView,
    SurfaceLoads,
    UnitLoads,
    ViewStore,
    free_frames,
    scale_loads,
    station_frames,
    unit_loads,
)
from ..control import (
    WHEN_ALWAYS,
    WHEN_ECLIPSE,
    WHEN_SUNLIT,
    CompiledControl,
    Controller,
)
from ..env import orbit_period_s
from ..geometry.cache import GeometryResult
from ..geometry.place import PlacedGeometry, kernel_regions
from ..inputs.derive import conductor_g_w_per_k, node_heat_capacity_j_per_k
from ..inputs.env_schema import Environment, EnvNodeKind
from ..inputs.graph_schema import ConductorDef, Graph, RuleWhen
from ..inputs.study_schema import Study
from ..resolve.build import exchange_for, finish_table
from ..resolve.exchange import (
    SPACE,
    Absorption,
    Exchange,
    absorption,
    gebhart_full,
    ir_links,
    surface_optics,
)
from ..resolve.refloads import flux_params
from ..settings import Configs
from ..types import Conductor, FloatArray, Life, LoadSchedule, Network, Node, RadLink
from .point import Point, is_free
from .schedule import env_power, flux_side, node_power, schedule_mode, sunlit_at

_WHEN: dict[RuleWhen, int] = {
    RuleWhen.ALWAYS: WHEN_ALWAYS,
    RuleWhen.SUNLIT: WHEN_SUNLIT,
    RuleWhen.ECLIPSE: WHEN_ECLIPSE,
}

DEFAULT_START_K: float = 293.15
LRU_SIZE: int = 64
UNIT_LRU_SIZE: int = 12


@dataclass(frozen=True, slots=True, eq=False)
class EnvSetup:
    """One environment ready to assemble.

    Inputs: graph (Graph); env (Environment); study (Study); configs (Configs): every
        numerical setting (the flux samples per orbit come from ``configs.loads``);
        geometry (dict[str, tuple[PlacedGeometry, GeometryResult]]): by pose, every pose
        the points use.
    """

    graph: Graph
    env: Environment
    study: Study
    configs: Configs
    geometry: dict[str, tuple[PlacedGeometry, GeometryResult]]


@dataclass(frozen=True, slots=True, eq=False)
class Problem:
    """Solver input of one point.

    Inputs: network (Network); schedule (LoadSchedule | None): periodic loads, None when
        only the steady state is needed or the power is constant; mean_loads_w
        (FloatArray, (N,)): steady loads (with a control scheme: the environment loads
        alone); mode (str | None): the graph mode of the constant power, None with a
        control scheme; beta_deg, altitude_m (float): for the sunlit flag;
        mount_indices (tuple[int, ...]): conductor indices of the mount (the legs, or
        the one ``mount`` conductor; empty without a mount); outputs (tuple[int,
        ...]): indices of the nodes written to the tables; e3_error (float): largest
        relative bookkeeping error of the two bands (rule E3); period_s (float): orbit
        period; control (CompiledControl | None): the control scheme of the point, in
        network node order; the loads then hold no power; env_power_w (FloatArray (N,)
        | None): the power of the environment nodes (``schedule.env_power`` at the side
        of the point's flux set), already in the loads or in every mode row of
        ``control``; kept apart for rule B1. None is no environment power.
    """

    network: Network
    schedule: LoadSchedule | None
    mean_loads_w: FloatArray  # np.ndarray[float64, (N,)]
    mode: str | None
    beta_deg: float
    altitude_m: float
    mount_indices: tuple[int, ...]
    outputs: tuple[int, ...]
    e3_error: float
    period_s: float
    control: CompiledControl | None = None
    env_power_w: FloatArray | None = None  # np.ndarray[float64, (N,)]


@dataclass(frozen=True, slots=True, eq=False)
class Bands:
    """Absorbed environment loads per surface and power per node at given times.

    Inputs: solar, albedo, earth_ir (FloatArray, (M, S)): W per real surface, the power
        that surface absorbs, ``sum_i P_i to_surfaces[i, j]``: its own incident load
        times its absorptivity plus what it absorbs of the reflections from the other
        surfaces (R11). Summed over the surfaces of a node it is that node's environmental
        load of the band; power (FloatArray, (M, N)), W per network node.
    """

    solar: FloatArray  # np.ndarray[float64, (M, S)]
    albedo: FloatArray  # np.ndarray[float64, (M, S)]
    earth_ir: FloatArray  # np.ndarray[float64, (M, S)]
    power: FloatArray  # np.ndarray[float64, (M, N)]


def periodic_interp(
    grid_t: FloatArray, values: FloatArray, period: float, times: FloatArray
) -> FloatArray:
    """Linear interpolation of a periodic sampled signal.

    Inputs: grid_t (FloatArray, (T,)): from 0, below the period; values (FloatArray,
        (T, N)); period (float); times (FloatArray, (M,)), any values.
    Outputs: FloatArray, (M, N).
    """
    t_ext = np.append(grid_t, period)  # np.ndarray[float64, (T + 1,)]
    v_ext = np.vstack([values, values[:1]])  # np.ndarray[float64, (T + 1, N)]
    tm = np.mod(np.asarray(times, dtype=np.float64), period)  # np.ndarray[float64, (M,)]
    j = np.clip(np.searchsorted(t_ext, tm, side="right") - 1, 0, t_ext.size - 2)
    w = (tm - t_ext[j]) / (t_ext[j + 1] - t_ext[j])  # np.ndarray[float64, (M,)]
    out: FloatArray = v_ext[j] * (1.0 - w)[:, None] + v_ext[j + 1] * w[:, None]
    return out


def periodic_mean(times: FloatArray, values: FloatArray, period: float) -> FloatArray:
    """Mean over one period of a periodic piecewise-linear signal (exact trapezoid).

    Inputs: times (FloatArray, (M,)): from 0, below the period; values (FloatArray,
        (M, N)); period (float). Outputs: FloatArray, (N,).
    """
    dt = np.diff(np.append(times, period))  # np.ndarray[float64, (M,)]
    nxt = np.vstack([values[1:], values[:1]])  # np.ndarray[float64, (M, N)]
    out: FloatArray = np.sum(0.5 * (values + nxt) * dt[:, None], axis=0) / period
    return out


def controller_of(problem: Problem) -> Controller | None:
    """The controller of a problem: its scheme with the sunlit flag of its orbit.

    Inputs: problem (Problem). Outputs: Controller | None: None without a scheme.
    Notes: the sunlit flag is ``schedule.sunlit_at`` at the beta and altitude of the
        problem, on the time axis of the load schedule (s from orbit noon).
    """
    if problem.control is None:
        return None
    sunlit = partial(sunlit_at, problem.beta_deg, problem.altitude_m, problem.period_s)
    return Controller(problem.control, sunlit)


def node_names(graph: Graph, env: Environment) -> tuple[str, ...]:
    """Network node order: payload, environment, ``space``. Outputs: tuple[str, ...]."""
    return (*(n.id for n in graph.nodes), *(n.id for n in env.nodes), SPACE)


def output_nodes(graph: Graph, env: Environment) -> tuple[str, ...]:
    """Nodes written to the tables: payload nodes, then environment diffusion nodes.

    Inputs: graph; env. Outputs: tuple[str, ...].
    """
    diffusion = (n.id for n in env.nodes if n.kind is EnvNodeKind.DIFFUSION)
    return (*(n.id for n in graph.nodes), *diffusion)


class Assembler:
    """Builds the solver input of any point of one environment (see module notes).

    Inputs (constructor): setup (EnvSetup); views (ViewStore): the load views of the
        command, shared with the resolve and other assemblers.
    Notes: mutable caches; use it in one process only (it is never pickled; a pool
        worker builds its own).
    """

    def __init__(self, setup: EnvSetup, views: ViewStore) -> None:
        """Store the setup and empty caches.

        Inputs: setup (EnvSetup); views (ViewStore): the view store to read and fill.
        Outputs: None.
        """
        self.setup = setup
        self.views = views
        self.names = node_names(setup.graph, setup.env)
        self.index = {name: i for i, name in enumerate(self.names)}
        self.regions = kernel_regions(setup.env)
        self.legs = frozenset(c.id for c in setup.graph.conductors if c.is_leg)
        self.finishes = finish_table(setup.graph, setup.env)
        self._exchanges: dict[tuple[str, int | None], Exchange] = {}
        self._absorb: dict[tuple[str, int | None, Life], tuple[Absorption, Absorption]] = {}
        self._links: dict[tuple[str, int | None], tuple[RadLink, ...]] = {}
        self._incident: OrderedDict[tuple[str, FrameKey, float, str], SurfaceLoads] = OrderedDict()
        self._units: OrderedDict[tuple[str, FrameKey, float], UnitLoads] = OrderedDict()
        outs = output_nodes(setup.graph, setup.env)
        self.outputs = tuple(self.index[name] for name in outs)

    def frames(self, point: Point) -> tuple[FrameKey, Frames]:
        """Frame key and frames of a point.

        Inputs: point (Point). Outputs: (FrameKey, Frames).
        Notes: a free environment without an orientation uses orientation 0; a station
            environment without an attitude raises ValueError.
        """
        if is_free(self.setup.env):
            k = point.orientation if point.orientation is not None else 0
            return ("O", k), free_frames(k)
        if point.attitude is None:
            raise ValueError("a station environment needs an attitude for every case.")
        return ("A", point.attitude.value), station_frames(point.attitude)

    def _geo(self, pose: str) -> tuple[PlacedGeometry, GeometryResult]:
        """Placed geometry and trace of a pose. Inputs: pose (str). Outputs: tuple."""
        if pose not in self.setup.geometry:
            raise ValueError(f"pose '{pose}' was not traced; it is not used by any case.")
        return self.setup.geometry[pose]

    def exchange_key(self, point: Point) -> tuple[str, int | None]:
        """Key of the exchange of a point: the pose and, if it matters, the orientation.

        Inputs: point (Point). Outputs: tuple[str, int | None].
        """
        if is_free(self.setup.env) and self.setup.env.sky:
            return point.pose, point.orientation if point.orientation is not None else 0
        return point.pose, None

    def exchange(self, point: Point) -> Exchange:
        """Exchange matrix of a point (cached). Inputs: point (Point). Outputs: Exchange."""
        key = self.exchange_key(point)
        if key not in self._exchanges:
            placed, geo = self._geo(point.pose)
            frames = self.frames(point)[1]
            self._exchanges[key] = exchange_for(placed, geo, self.setup.env, frames)
        return self._exchanges[key]

    def view(self, point: Point) -> LoadView:
        """Load view of a point (from the view store: once per geometry and frame).

        Inputs: point (Point). Outputs: LoadView.
        Notes: keyed by the geometry key of the pose, the frame key, the environment
            name and the altitude (``ViewStore``), so two poses with one geometry share it.
        """
        fkey, frames = self.frames(point)
        geo = self._geo(point.pose)[1]
        altitude = self.setup.study.orbit.altitude_m
        env = self.setup.env.name
        return self.views.view(geo.key, fkey, env, geo.visibility, frames, self.regions, altitude)

    def unit(self, point: Point) -> UnitLoads:
        """Flux-set-free unit part of the incident flux (LRU cache by pose, frame and beta).

        Inputs: point (Point): its flux set, life, schedule and control are not used.
        Outputs: UnitLoads (without ``clear``).
        """
        key = (point.pose, self.frames(point)[0], float(point.beta_deg))
        if key in self._units:
            self._units.move_to_end(key)
            return self._units[key]
        steps = self.setup.configs.loads.flux_steps_per_orbit
        unit = unit_loads(self.view(point), point.beta_deg, steps, False)
        self._units[key] = unit
        if len(self._units) > UNIT_LRU_SIZE:
            self._units.popitem(last=False)
        return unit

    def incident(self, point: Point) -> SurfaceLoads:
        """Incident flux of a point (LRU cache by pose, frame, beta and flux set).

        Inputs: point (Point). Outputs: SurfaceLoads.
        Notes: a miss scales the cached unit part (``unit``) by the flux set; the result
            is bit-for-bit that of ``envload.incident_loads``.
        """
        key = (point.pose, self.frames(point)[0], float(point.beta_deg), point.flux)
        if key in self._incident:
            self._incident.move_to_end(key)
            return self._incident[key]
        study = self.setup.study
        loads = scale_loads(
            self.view(point),
            self.unit(point),
            flux_params(study, point.flux),
            study.orbit.albedo_sza_correction,
        )
        self._incident[key] = loads
        if len(self._incident) > LRU_SIZE:
            self._incident.popitem(last=False)
        return loads

    def _surface_finishes(self, pose: str) -> list[str]:
        """Finish id per placed surface. Inputs: pose (str). Outputs: list[str]."""
        return [p.finish for p in self._geo(pose)[0].surfaces]

    def absorptions(self, point: Point) -> tuple[Absorption, Absorption]:
        """Absorption matrices of the solar and the infrared band at the point's life.

        Inputs: point (Point). Outputs: (solar, infrared) Absorption.
        Notes: cached by pose, orientation (where it matters) and life.
        """
        ekey = self.exchange_key(point)
        key = (ekey[0], ekey[1], point.life)
        if key not in self._absorb:
            ex = self.exchange(point)
            finishes = self._surface_finishes(point.pose)
            alpha, eps = surface_optics(finishes, self.finishes, point.life)
            self._absorb[key] = (absorption(ex, alpha), absorption(ex, eps))
        return self._absorb[key]

    def _emittances(self, point: Point) -> FloatArray:
        """Emittance per placed surface (no life). Inputs: point. Outputs: FloatArray, (S,)."""
        finishes = self._surface_finishes(point.pose)
        return surface_optics(finishes, self.finishes, Life.BOL)[1]

    def links(self, point: Point) -> tuple[RadLink, ...]:
        """Infrared links of a point (cached by pose and orientation; emittance has no life).

        Inputs: point (Point). Outputs: tuple[RadLink, ...].
        """
        key = self.exchange_key(point)
        if key not in self._links:
            self._links[key] = ir_links(self.exchange(point), self._emittances(point))
        return self._links[key]

    def space_factors(self, point: Point) -> FloatArray:
        """``eps_i A_i B[i, space]`` of every real surface (for net flows to space).

        Inputs: point (Point). Outputs: FloatArray, (S,), m^2.
        """
        ex = self.exchange(point)
        eps = self._emittances(point)  # np.ndarray[float64, (S,)]
        b = gebhart_full(ex, eps)  # np.ndarray[float64, (S, S + K)]
        out: FloatArray = eps * ex.areas_m2 * b[:, len(ex.ids)]
        return out

    def env_power(self, point: Point) -> FloatArray:
        """Power of the environment nodes at the side of the point's flux set.

        Inputs: point (Point). Outputs: FloatArray, (N,), W (``schedule.env_power``).
        """
        side = flux_side(self.setup.study, point.flux)
        return env_power(self.setup.env, side, self.names)

    def network(self, point: Point) -> Network:
        """Network of a point (see module notes).

        Inputs: point (Point). Outputs: Network.
        Notes: a boundary node takes its temperature of the side of the point's flux set;
            raises ValueError when it has none.
        """
        graph, env, study = self.setup.graph, self.setup.env, self.setup.study
        side = flux_side(study, point.flux)
        nodes: list[Node] = [
            Node(n.id, node_heat_capacity_j_per_k(n, graph.materials), False, DEFAULT_START_K)
            for n in graph.nodes
        ]
        for e in env.nodes:
            if e.kind is EnvNodeKind.BOUNDARY:
                temps = e.temp.temps_k if e.temp is not None else {}
                if side not in temps:
                    word = side.value.lower()
                    raise ValueError(f"node '{e.id}' has no temperature for side '{word}'.")
                nodes.append(Node(e.id, 0.0, True, temps[side]))
            else:
                cap = e.heat_capacity_j_per_k if e.heat_capacity_j_per_k is not None else 0.0
                nodes.append(Node(e.id, cap, False, DEFAULT_START_K))
        nodes.append(Node(SPACE, 0.0, True, study.space_temp_k))
        conductors: list[Conductor] = []
        for c in graph.conductors:
            if not c.in_pose(point.pose):
                continue
            if not c.is_leg:
                conductors.append(self._conductor(c, graph))
            elif env.mount is not None:
                conductors.append(self._conductor(replace(c, b=env.mount.to), graph))
        mount_node = None if graph.mount is None else graph.mount.node
        if env.mount is not None and mount_node is not None and not self.legs:
            conductors.append(
                Conductor("mount", mount_node, env.mount.to, env.mount.g_w_per_k, None)
            )
        for c in env.conductors:
            conductors.append(self._conductor(c, graph))
        return Network(tuple(nodes), tuple(conductors), self.links(point))

    @staticmethod
    def _conductor(c: ConductorDef, graph: Graph) -> Conductor:
        """One conductor of the network. Inputs: c (ConductorDef); graph. Outputs: Conductor."""
        if c.switch is not None:
            return Conductor(c.id, c.a, c.b, 0.0, c.switch.to_thermal_switch())
        g = conductor_g_w_per_k(c, graph.materials)
        return Conductor(c.id, c.a, c.b, 0.0 if g is None else g, None)

    def _to_network(self, absorb: Absorption) -> FloatArray:
        """0/1 matrix from absorption node order to network order. Outputs: (Nx, N)."""
        out = np.zeros((len(absorb.nodes), len(self.names)), dtype=np.float64)  # (Nx, N)
        for i, name in enumerate(absorb.nodes):
            out[i, self.index[name]] = 1.0
        return out

    def flux_bands(
        self, point: Point
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, float]:
        """Absorbed load per node and band on the flux grid, and the E3 error.

        Inputs: point (Point): its schedule and control are not used.
        Outputs: (t_s (T,), solar (T, N), albedo (T, N), earth_ir (T, N), e3 (float)),
            W per network node; the three bands are kept separate.
        """
        inc = self.incident(point).incident
        areas = self.exchange(point).areas_m2  # np.ndarray[float64, (S,)]
        a_sol, a_ir = self.absorptions(point)
        m_sol, m_ir = self._to_network(a_sol), self._to_network(a_ir)
        p_dir = inc.solar_w_per_m2 * areas  # np.ndarray[float64, (T, S)]
        p_alb = inc.albedo_w_per_m2 * areas  # np.ndarray[float64, (T, S)]
        p_ir = inc.earth_ir_w_per_m2 * areas  # np.ndarray[float64, (T, S)]
        e3 = 0.0
        for power, ab in ((np.mean(p_dir + p_alb, axis=0), a_sol), (np.mean(p_ir, axis=0), a_ir)):
            total = float(np.sum(power))
            ends = float(np.sum(power @ ab.to_nodes) + power @ ab.lost)
            e3 = max(e3, abs(ends - total) / max(abs(total), 1e-300))
        solar = p_dir @ a_sol.to_nodes @ m_sol  # np.ndarray[float64, (T, N)]
        albedo = p_alb @ a_sol.to_nodes @ m_sol  # np.ndarray[float64, (T, N)]
        earth_ir = p_ir @ a_ir.to_nodes @ m_ir  # np.ndarray[float64, (T, N)]
        return inc.t_s, solar, albedo, earth_ir, e3

    def compiled_control(self, control_id: str) -> CompiledControl:
        """A control scheme of the graph in arrays, in network node order.

        Inputs: control_id (str): id of a scheme in ``controls`` of the graph.
        Outputs: CompiledControl: the modes are ``ControlDef.modes()``; the trip and
            reset temperature of each sensed node is its own limit plus the offset.
        Notes: raises ValueError for an unknown scheme or a sensed node that is not in
            the network or has not the limit of its rule (validation reports both). The
            mode power is that of the graph only; ``problem`` adds the environment power
            (``env_power``) to every row.
        """
        graph = self.setup.graph
        scheme = graph.controls.get(control_id)
        if scheme is None:
            raise ValueError(f"control scheme '{control_id}' is not in the graph; add it.")
        modes = scheme.modes()
        limits = {node.id: node.limits for node in graph.nodes}
        starts = [0]
        sense: list[int] = []
        trip: list[float] = []
        reset: list[float] = []
        for rule in scheme.rules:
            for name in rule.sense:
                node_limits = limits.get(name)
                value = None if node_limits is None else node_limits.value_k(rule.limit)
                if value is None or name not in self.index:
                    raise ValueError(
                        f"control scheme '{control_id}', rule '{rule.id}': node '{name}' "
                        f"has no {rule.limit.value}."
                    )
                sense.append(self.index[name])
                trip.append(value + rule.trip_offset_k)
                reset.append(value + rule.reset_offset_k)
            starts.append(len(sense))
        power = [node_power(graph, mode, self.names) for mode in modes]
        control = CompiledControl(
            mode_names=modes,
            mode_power_w=np.array(power, dtype=np.float64),
            default_sunlit=modes.index(scheme.default_sunlit),
            default_eclipse=modes.index(scheme.default_eclipse),
            rule_ids=tuple(rule.id for rule in scheme.rules),
            rule_start=np.array(starts, dtype=np.int64),
            sense_node=np.array(sense, dtype=np.int64),
            trip_k=np.array(trip, dtype=np.float64),
            reset_k=np.array(reset, dtype=np.float64),
            rule_hot=np.array([rule.limit.hot for rule in scheme.rules], dtype=np.bool_),
            rule_when=np.array([_WHEN[rule.when] for rule in scheme.rules], dtype=np.int64),
            rule_mode=np.array([modes.index(rule.mode) for rule in scheme.rules], dtype=np.int64),
        )
        control.check(len(self.names))
        return control

    def mode(self, point: Point) -> str:
        """The mode of the schedule of a point.

        Inputs: point (Point). Outputs: str.
        Notes: raises ValueError for a point without a schedule (use ``steady_problem``;
            a point with a control scheme has no schedule either).
        """
        if point.schedule is None:
            raise ValueError("a point without a schedule has no mode; give a mode.")
        return schedule_mode(self.setup.study, point.schedule)

    def bands_at(self, point: Point, times: FloatArray) -> Bands:
        """Absorbed loads per surface and band, and power, at given times (heat-flow tables).

        Inputs: point (Point); times (FloatArray, (M,)), s from orbit noon.
        Outputs: Bands.
        Notes: the surface loads are mapped from the incident loads on the flux grid and
            then interpolated; interpolation is linear, so their sum per node equals the
            node loads of ``problem`` at the same times to rounding. Needs a schedule or
            a control scheme; ``power`` is the mode power plus the environment power;
            with a scheme it is zero (the caller takes the power from the modes of the
            solution, whose rows hold the environment power).
        """
        inc = self.incident(point).incident
        areas = self.exchange(point).areas_m2  # np.ndarray[float64, (S,)]
        a_sol, a_ir = self.absorptions(point)
        s_sol, s_ir = a_sol.to_surfaces, a_ir.to_surfaces  # np.ndarray[float64, (S, S)]
        period = inc.period_s
        power = np.zeros((np.size(times), len(self.names)), dtype=np.float64)  # (M, N)
        if point.control is None:
            power += node_power(self.setup.graph, self.mode(point), self.names)[None, :]
            power += self.env_power(point)[None, :]
        return Bands(
            periodic_interp(inc.t_s, (inc.solar_w_per_m2 * areas) @ s_sol, period, times),
            periodic_interp(inc.t_s, (inc.albedo_w_per_m2 * areas) @ s_sol, period, times),
            periodic_interp(inc.t_s, (inc.earth_ir_w_per_m2 * areas) @ s_ir, period, times),
            power,
        )

    def _mount_indices(self, network: Network) -> tuple[int, ...]:
        """Conductor indices of the mount: the legs of the graph (those of the point's
        pose, when the environment has a mount), else the one ``mount`` conductor.

        Inputs: network (Network). Outputs: tuple[int, ...]: empty without a mount.
        """
        names = self.legs if self.legs else frozenset({"mount"})
        return tuple(i for i, c in enumerate(network.conductors) if c.name in names)

    def problem(self, point: Point, with_schedule: bool) -> Problem:
        """Solver input of one point with its power schedule.

        Inputs: point (Point): needs a schedule or a control scheme; with_schedule
            (bool): False leaves the periodic schedule out (steady solves only).
        Outputs: Problem. With a control scheme the loads are the environment loads on
            the flux grid and ``control`` is set (module notes).
        """
        t_s, solar, albedo, earth_ir, e3 = self.flux_bands(point)
        period = self.incident(point).incident.period_s
        env_load = solar + albedo + earth_ir  # np.ndarray[float64, (T, N)]
        extra = self.env_power(point)  # np.ndarray[float64, (N,)]
        if point.control is not None:
            control = self.compiled_control(point.control)
            control = replace(control, mode_power_w=control.mode_power_w + extra[None, :])
            network = self.network(point)
            return Problem(
                network=network,
                schedule=LoadSchedule(t_s, env_load, period) if with_schedule else None,
                mean_loads_w=periodic_mean(t_s, env_load, period),
                mode=None,
                beta_deg=point.beta_deg,
                altitude_m=self.setup.study.orbit.altitude_m,
                mount_indices=self._mount_indices(network),
                outputs=self.outputs,
                e3_error=e3,
                period_s=period,
                control=control,
                env_power_w=extra,
            )
        mode = self.mode(point)
        power = node_power(self.setup.graph, mode, self.names) + extra  # np.ndarray[(N,)]
        q = env_load + power[None, :]  # np.ndarray[float64, (T, N)]
        mean = periodic_mean(t_s, q, period)  # np.ndarray[float64, (N,)]
        schedule = LoadSchedule(t_s, q, period) if with_schedule else None
        network = self.network(point)
        return Problem(
            network=network,
            schedule=schedule,
            mean_loads_w=mean,
            mode=mode,
            beta_deg=point.beta_deg,
            altitude_m=self.setup.study.orbit.altitude_m,
            mount_indices=self._mount_indices(network),
            outputs=self.outputs,
            e3_error=e3,
            period_s=period,
            env_power_w=extra,
        )

    def steady_problem(
        self, point: Point, env_loads_w: FloatArray, mode: str, e3_error: float
    ) -> Problem:
        """Solver input of constant environment loads and the constant power of one mode.

        Inputs: point (Point): its schedule and control are not used; env_loads_w
            (FloatArray, (N,)): absorbed environment loads, W, in network node order;
            mode (str): graph power mode (``off`` or a mode the graph does not list gives
            zero power); e3_error (float): E3 error of the bands the loads come from.
        Outputs: Problem: ``schedule`` None, ``mean_loads_w`` = env_loads_w + mode power,
            ``mode`` the given mode.
        Notes: raises ValueError when ``env_loads_w`` is not (N,).
        """
        loads = np.asarray(env_loads_w, dtype=np.float64)  # np.ndarray[float64, (N,)]
        if loads.shape != (len(self.names),):
            raise ValueError(f"env_loads_w has shape {loads.shape}; expected ({len(self.names)},)")
        study = self.setup.study
        period = orbit_period_s(study.orbit.altitude_m)
        extra = self.env_power(point)  # np.ndarray[float64, (N,)]
        mean = loads + node_power(self.setup.graph, mode, self.names) + extra  # (N,)
        network = self.network(point)
        return Problem(
            network=network,
            schedule=None,
            mean_loads_w=mean,
            mode=mode,
            beta_deg=point.beta_deg,
            altitude_m=study.orbit.altitude_m,
            mount_indices=self._mount_indices(network),
            outputs=self.outputs,
            e3_error=e3_error,
            period_s=period,
            env_power_w=extra,
        )

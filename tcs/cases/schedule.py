"""Power of the modes over one orbit: the mode of a schedule, the power of every node in
a mode and the sunlit flag (spec 5.7, 5.8).

Time is seconds from orbit noon (t = 0 of ``FluxHistory``).

Non-obvious behaviour:
    - A schedule of ``study.json`` holds one mode all orbit, so the power of its point is
      the same at every time and its load schedule keeps the flux grid. Power that
      changes over the orbit comes from a control scheme of the graph (``tcs.control``),
      whose controller reads ``sunlit_at``.
    - ``node_power`` gives 0 W for a mode the graph does not list (``off``).
    - ``flux_side`` is the one choice of side: the boundary temperature of an environment
      node (``Assembler.network``) and its power (``env_power``) both take the side of
      the point's flux set. A bound branch, an orbit and a transient each have one flux
      set, so this covers every case kind.
    - ``env_power`` is the power of the environment nodes (``power_w``): constant, the
      same in every mode, and added at every place where ``node_power`` enters a problem
      (``Assembler``: the load schedule, the steady loads, ``bands_at`` and every mode
      row of a control scheme).
    - ``sunlit_at`` repeats the umbra test of ``env.sun_directions`` at any time.

Functions: schedule_mode, node_power, flux_side, env_power, sunlit_at.

Satisfies: spec 5.7 schedules, 5.8.
"""

import math

import numpy as np

from ..env import R_EARTH_M
from ..inputs.env_schema import Environment, EnvNodeKind
from ..inputs.graph_schema import Graph
from ..inputs.study_schema import Study
from ..types import BoolArray, FloatArray, Side


def schedule_mode(study: Study, schedule_id: str) -> str:
    """The mode of a schedule of the study.

    Inputs: study (Study); schedule_id (str).
    Outputs: str. Raises ValueError for an unknown schedule.
    """
    sched = study.schedules.get(schedule_id)
    if sched is None:
        raise ValueError(f"schedule '{schedule_id}' is not in study.json; add it.")
    return sched.mode


def node_power(graph: Graph, mode: str, names: tuple[str, ...]) -> FloatArray:
    """Power of every network node in one mode.

    Inputs: graph; mode (str); names (tuple[str, ...]): network node order.
    Outputs: FloatArray, (N,), W; 0 for a node or mode the graph does not list.
    """
    out = np.zeros(len(names), dtype=np.float64)  # np.ndarray[float64, (N,)]
    index = {name: i for i, name in enumerate(names)}
    for row in graph.power:
        if row.node in index:
            out[index[row.node]] += row.w.get(mode, 0.0)
    return out


def flux_side(study: Study, flux: str) -> Side:
    """The side of a flux set: it picks ``temp_c`` and ``power_w`` of environment nodes.

    Inputs: study (Study); flux (str): flux-set id of a point. Outputs: Side.
    Notes: raises ValueError for a flux set that is not in the study.
    """
    fs = study.flux_sets.get(flux)
    if fs is None:
        raise ValueError(f"flux set '{flux}' is not in study.json; add it.")
    return fs.side


def env_power(env: Environment, side: Side, names: tuple[str, ...]) -> FloatArray:
    """Constant power of every network node from ``power_w`` of the environment nodes.

    Inputs: env (Environment); side (Side): of the point's flux set (``flux_side``);
        names (tuple[str, ...]): network node order.
    Outputs: FloatArray, (N,), W; 0 for a payload node, ``space``, a node without
        ``power_w`` and a boundary node (rule T6 refuses ``power_w`` there; a boundary
        node takes no load in the solve anyway).
    Notes: the value is the same in every mode and does not depend on control.
    """
    out = np.zeros(len(names), dtype=np.float64)  # np.ndarray[float64, (N,)]
    index = {name: i for i, name in enumerate(names)}
    for node in env.nodes:
        if node.power is None or node.kind is not EnvNodeKind.DIFFUSION or node.id not in index:
            continue
        out[index[node.id]] += node.power.w.get(side, 0.0)
    return out


def sunlit_at(beta_deg: float, altitude_m: float, period_s: float, t_s: FloatArray) -> BoolArray:
    """Outside the cylindrical umbra at each time (the test of ``env.sun_directions``).

    Inputs: beta_deg; altitude_m; period_s; t_s (FloatArray, (T,)) from orbit noon.
    Outputs: BoolArray, (T,).
    """
    u = 2.0 * math.pi * np.asarray(t_s, dtype=np.float64) / period_s  # (T,)
    cos_sub = math.cos(math.radians(beta_deg)) * np.cos(u)  # np.ndarray[float64, (T,)]
    perp = (R_EARTH_M + altitude_m) * np.sqrt(np.clip(1.0 - cos_sub**2, 0.0, None))
    out: BoolArray = ~((cos_sub < 0.0) & (perp < R_EARTH_M))
    return out

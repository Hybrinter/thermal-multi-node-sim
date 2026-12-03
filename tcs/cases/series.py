"""A solved history with its statistics: the output of the repeating orbit and the
reference of the per-orbit totals of a transient (spec 3.2, 3.3; notes R14, R24).

Non-obvious behaviour:
    - The loads of the E1 balance are the load schedule at the output times
      (``network.loads_at_times``), the same interpolant the solver integrated.
    - ``t_s``: seconds from orbit noon for a repeating orbit (0 to the period), seconds
      from the start for a transient (which starts at orbit noon).
    - ``tcs.cases.accumulate`` gives the same statistics from the orbits of a run one at
      a time; the two agree to rounding.
    - With a control scheme the load schedule holds no power. The energy of the modes
      (``energy.mode_energy``, power times step length) is added to the E1 balance, and
      ``mode`` and ``rule`` of the solver result are kept.

Classes: Series. Functions: make_series.

Satisfies: spec 3.2, 3.3, notes R14, R24.
"""

from dataclasses import dataclass

from ..network import loads_at_times
from ..types import BoolArray, FloatArray, IntArray, TransientResult
from .assemble import Problem
from .energy import link_flows, max_rate, mode_energy, mount_stats, series_imbalance, time_mean


@dataclass(frozen=True, slots=True, eq=False)
class Series:
    """One solved history.

    Inputs: t_s (FloatArray, (T,)); temps_k (FloatArray, (T, N)); switch_on (BoolArray,
        (T, K)); converged (bool);
        orbits (int): periods run (0 for a transient); cycle_error_k (float | None): the
            drift of the last orbit of a repeating orbit, K, None for a transient; for a
            controlled repeating orbit the largest temperature gap of the bracket
            (``repeating.bracket_gap_k``, set by ``repeating_orbit``);
        imbalance (float): E1; t_mean_k (FloatArray, (N,)); rate_k_per_min (FloatArray,
        (N,)); q_mount_w (tuple[float, float] | None): mean and largest mount flow;
        mode, rule (IntArray, (T,) | None): with a control scheme, the power mode of the
        step ending at each row and the rule that commands it (-1 for a default mode).
    """

    t_s: FloatArray  # np.ndarray[float64, (T,)]
    temps_k: FloatArray  # np.ndarray[float64, (T, N)]
    switch_on: BoolArray  # np.ndarray[bool, (T, K)]
    converged: bool
    orbits: int
    cycle_error_k: float | None
    imbalance: float
    t_mean_k: FloatArray  # np.ndarray[float64, (N,)]
    rate_k_per_min: FloatArray  # np.ndarray[float64, (N,)]
    q_mount_w: tuple[float, float] | None
    mode: IntArray | None = None  # np.ndarray[int64, (T,)]
    rule: IntArray | None = None  # np.ndarray[int64, (T,)]


def make_series(problem: Problem, res: TransientResult, cyclic: bool) -> Series:
    """Statistics of a solver result.

    Inputs: problem (with its schedule); res (TransientResult); cyclic (bool).
    Outputs: Series.
    """
    if problem.schedule is None:
        raise ValueError("internal: a history needs the load schedule")
    net = problem.network
    q_c, q_r = link_flows(net, res.temps_k, res.switch_on)
    loads = loads_at_times(problem.schedule, res.t_s)  # np.ndarray[float64, (T, N)]
    extra = 0.0
    if problem.control is not None and res.mode is not None:
        extra = mode_energy(net, problem.control.mode_power_w, res.t_s, res.mode)
    return Series(
        t_s=res.t_s,
        temps_k=res.temps_k,
        switch_on=res.switch_on,
        converged=res.converged,
        orbits=res.orbits_run,
        cycle_error_k=res.cycle_error_k if cyclic else None,
        imbalance=series_imbalance(net, res.t_s, res.temps_k, loads, q_c, q_r, extra),
        t_mean_k=time_mean(res.t_s, res.temps_k),
        rate_k_per_min=max_rate(res.t_s, res.temps_k),
        q_mount_w=mount_stats(res.t_s, q_c, problem.mount_indices),
        mode=res.mode,
        rule=res.rule,
    )

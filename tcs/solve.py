"""Steady-state, multi-branch steady, transient and cyclic solvers for a lumped network.

All solvers are pure functions of their inputs: no I/O and no global state. They share
one residual and Jacobian routine (``tcs.network.residual_jacobian``) and one damped
Newton loop (``_newton``). ``OrbitStepper`` integrates a periodic schedule one orbit at
a time; ``solve_cyclic`` is built on it.

Non-obvious behavior:
    - Every tolerance and limit of the solvers comes from the configuration:
      ``SteadyConfig`` (``steady.json``) for a steady solve and ``IntegratorConfig``
      (``integrator.json``) for a time step. Only the round-off allowance, the cycle
      floor, the switch limit of the branch search and the guess ceiling are constants.
    - Newton steps are scaled so that no node moves more than ``max_step_k`` (30 K in the
      installed files) per iteration, and each node is kept above half of its previous
      value so temperatures stay positive.
    - The steady starting point is a linearized solve about the mean boundary temperature
      (radiation replaced by its tangent there). It is clipped to
      [0.5 * coldest boundary, max(2 * hottest boundary, 1000 K)] before Newton starts,
      because for a node that only radiates to a 3 K sink the linearized value is far
      too hot and the step limit would make the descent slow.
    - Switch states are fixed inside every nonlinear solve. The transient solver updates
      them only after each accepted step, so a switch changes state at most once per
      threshold crossing.
    - Time integration is variable-step BDF2. A step uses backward Euler instead when
      there is no history (the first step), right after a switch changed state, or when
      the step ratio ``h_n / h_(n-1)`` exceeds ``bdf2_max_step_ratio`` (2 in the installed
      files; variable-step BDF2 loses zero-stability above 1 + sqrt(2)). BDF2 was chosen
      because it is second order at the orbit steps (about 3.9 s apart at 1440 flux
      samples per orbit), it is L-stable for the stiff small nodes, and unlike
      Crank-Nicolson it does not ring after a load step.
    - The time grid lands on every schedule sample where the load has a kink or a step.
      Each interval between such points is split into equal steps no longer than
      ``dt_s``. A step that fails to converge is retried as two backward-Euler half steps,
      up to ``max_split_depth`` levels deep (8 in the installed files); a step that still
      fails raises RuntimeError.
    - Newton convergence is a residual below ``residual_tol_w`` (1e-6 W in the installed
      files) plus a round-off allowance that scales with the size of the balanced terms,
      so implicit steps with a very large ``C / h`` (short load steps on heavy nodes,
      pseudo-boundary nodes) still converge; an implicit step also converges when the
      Newton update is below ``step_tol_k`` (1e-10 K in the installed files).
    - ``OrbitStepper`` and ``solve_cyclic`` carry the BDF2 history and the switch states
      across orbit boundaries, so the returned orbit is a periodic solution of the
      discrete scheme. ``solve_cyclic`` stops on an estimate of the distance to the
      periodic solution (drift times ``rho / (1 - rho)`` with rho the observed per-orbit
      contraction), not on the drift.
    - Compiled time steps. A network without switches is integrated by the compiled
      kernel ``tcs.solve_kernel.integrate_steps`` when ``accel.kernel_name()`` is
      ``"compiled"`` (chosen at call time; the kernel module is imported lazily, so
      importing this module never imports Numba). The kernel makes the same decisions as
      ``_try_step`` and ``_newton``; only its LU solve rounds differently from
      ``numpy.linalg.solve``. A step that the kernel cannot finish (no convergence within
      the iteration limit, a singular matrix, a non-finite update) is made by ``_advance``
      in Python and the kernel continues after it, with the same BDF2 history as if
      Python had made every step. A network with a switch, or a run without Numba, uses
      the Python steps for the whole grid.
    - Control. With a ``Controller`` (``tcs.control``) the power mode of every step of
      the time grid is decided once, before the step, from the temperatures at its start
      and the sunlit flag at its middle. The power of the mode is added to the loads of
      the whole step (also in the half steps of a split), and a change of mode makes the
      step backward Euler. The latches and the last mode carry over between steps and
      orbits like the switch states, and start cleared. The compiled kernel and the
      Python steps call the same ``control.decide``. Without a controller none of this
      runs and the arithmetic is unchanged.
    - ``solve_cyclic_controlled`` finds the repeating orbit of a controlled problem with
      a bracket from two starts, because switching puts a floor under the drift that
      ``solve_cyclic`` extrapolates (see its notes).
    - ``warm_up`` integrates a tiny switch-free network through the compiled kernel, so the
      kernel is compiled (or loaded from the Numba cache) once in the calling process.
      The solve pool calls it before its workers start, so that they load the cached
      kernel and do not all compile it at the same time.

Classes:
    OrbitSegment: one orbit (or a last part orbit) of temperatures and switch states.
    OrbitStepper: integrates a periodic schedule one orbit at a time.
    ControlledOrbit: the repeating orbit of a controlled problem.

Functions:
    solve_steady, solve_steady_branches, solve_transient, solve_cyclic,
    solve_cyclic_controlled, warm_up.

Satisfies: spec 4.4 and 8 (thermal simulation redesign); speed-up spec 8.1 items 1 to 5.
"""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from . import accel
from .control import NO_RULE, CompiledControl, Controller, decide, empty_control
from .network import (
    CompiledNetwork,
    breakpoints,
    compile_network,
    link_conductances,
    loads_at_times,
    residual_jacobian,
    steady_loads,
    update_switches_c,
    validate,
)
from .settings import IntegratorConfig, SteadyConfig
from .types import (
    SIGMA_W_PER_M2_K4,
    BoolArray,
    Conductor,
    FloatArray,
    IntArray,
    LoadSchedule,
    Network,
    Node,
    RadLink,
    SteadyResult,
    TransientResult,
)

_ROUNDOFF_FACTOR = 8.0 * float(np.finfo(np.float64).eps)
_CYCLE_FLOOR_K = 1.0e-12
_MAX_BRANCH_SWITCHES = 4
_GUESS_CEILING_K = 1000.0
BRACKET_OFFSET_K = 5.0
SHARE_BINS = 240
"""Parts of one period in which ``solve_cyclic_controlled`` records the time of every
mode (22.5 s at a period of 90 minutes), the step by which its share windows slide."""
"""Kelvin added to the hot start and taken from the cold start of
``solve_cyclic_controlled``, so that the two starts also differ on a node that no
power mode reaches."""


def _no_latches() -> BoolArray:
    """Latches of a problem without a control scheme. Outputs: BoolArray (0,)."""
    return np.zeros(0, dtype=np.bool_)


@dataclass(slots=True)
class _History:
    """Integrator state carried between steps and between orbits.

    Inputs (fields):
        temps_prev (FloatArray | None): temperatures one step back (N,), or None when the
            next step must be backward Euler.
        h_prev (float): length of the last accepted step, s.
        states (tuple[bool, ...]): current switch states.
        latched (BoolArray (R,)): latch of every control rule; changed in place.
        mode (int): power mode of the last step, -1 before the first.
        power (FloatArray | None): power of the mode of the step being made (N,), W,
            which ``_advance`` adds to the loads of its half steps; None without a
            control scheme.
    """

    temps_prev: FloatArray | None  # np.ndarray[float64, (N,)]
    h_prev: float
    states: tuple[bool, ...]
    latched: BoolArray = field(default_factory=_no_latches)  # np.ndarray[bool, (R,)]
    mode: int = -1
    power: FloatArray | None = None  # np.ndarray[float64, (N,)]


@dataclass(slots=True, frozen=True)
class _StepControl:
    """The control scheme of one time grid and its output rows.

    Inputs (fields):
        control (CompiledControl).
        sunlit (BoolArray (S + 1,)): sunlit flag of the step ending at each row.
        modes, rules (IntArray (S + 1,)): written by the integration: the mode of the
            step ending at each row and the rule that commands it; row 0 repeats row 1.
    """

    control: CompiledControl
    sunlit: BoolArray  # np.ndarray[bool, (S + 1,)]
    modes: IntArray  # np.ndarray[int64, (S + 1,)]
    rules: IntArray  # np.ndarray[int64, (S + 1,)]


def _step_control(controller: Controller | None, grid: FloatArray) -> _StepControl | None:
    """Control of a time grid: the sunlit flag at the middle of every step.

    Inputs: controller (Controller | None); grid (FloatArray (S + 1,)), s.
    Outputs: _StepControl, or None without a controller.
    """
    if controller is None:
        return None
    mid = 0.5 * (grid[:-1] + grid[1:])  # np.ndarray[float64, (S,)]
    sunlit = np.zeros(grid.size, dtype=np.bool_)  # np.ndarray[bool, (S + 1,)]
    sunlit[1:] = np.asarray(controller.sunlit(mid), dtype=np.bool_)
    modes = np.zeros(grid.size, dtype=np.int64)  # np.ndarray[int64, (S + 1,)]
    rules = np.full(grid.size, NO_RULE, dtype=np.int64)  # np.ndarray[int64, (S + 1,)]
    return _StepControl(controller.control, sunlit, modes, rules)


def _decide_step(ctl: _StepControl, temps: FloatArray, hist: _History, i: int) -> None:
    """Decide the mode of step i in Python and put it into the history and the rows.

    Inputs: ctl (_StepControl); temps (FloatArray (N,)), the state before the step;
    hist (_History), updated in place; i (int), the row the step ends at.
    Outputs: None.
    """
    c = ctl.control
    mode, rule = decide(
        temps, bool(ctl.sunlit[i]), hist.latched, c.rule_start, c.sense_node, c.trip_k,
        c.reset_k, c.rule_hot, c.rule_when, c.rule_mode, c.default_sunlit, c.default_eclipse,
    )  # fmt: skip
    ctl.modes[i] = mode
    ctl.rules[i] = rule
    if mode != hist.mode:
        hist.mode = int(mode)
        hist.temps_prev = None
    hist.power = c.mode_power_w[mode]


@dataclass(slots=True, frozen=True)
class _NewtonLimits:
    """Limits of one Newton solve, taken from a SteadyConfig or an IntegratorConfig.

    Inputs (fields):
        residual_tol_w (float): residual tolerance, W.
        step_tol_k (float): update tolerance of a time step, K (unused in a steady solve).
        max_step_k (float): largest change of a node per iteration, K.
        max_iterations (int): iteration limit.
    """

    residual_tol_w: float
    step_tol_k: float
    max_step_k: float
    max_iterations: int


def _steady_limits(cfg: SteadyConfig) -> _NewtonLimits:
    """Newton limits of a steady solve.

    Inputs: cfg (SteadyConfig). Outputs: _NewtonLimits.
    Notes: ``step_tol_k`` is set to 0; the update criterion is never used in a steady
    solve.
    """
    return _NewtonLimits(cfg.residual_tol_w, 0.0, cfg.max_step_k, cfg.max_iterations)


def _step_limits(cfg: IntegratorConfig) -> _NewtonLimits:
    """Newton limits of one implicit time step.

    Inputs: cfg (IntegratorConfig). Outputs: _NewtonLimits.
    """
    return _NewtonLimits(
        cfg.residual_tol_w, cfg.step_tol_k, cfg.max_step_k, cfg.max_iterations_per_step
    )


def _newton(
    cn: CompiledNetwork,
    temps0: FloatArray,
    loads_w: FloatArray,
    states: Sequence[bool],
    cap_over_h: FloatArray | None,
    target_k: FloatArray | None,
    limits: _NewtonLimits,
) -> tuple[FloatArray, float, bool]:
    """Damped Newton solve of the steady or implicit-step equations on diffusion nodes.

    Inputs:
        cn (CompiledNetwork).
        temps0 (FloatArray (N,)): start point; boundary entries must already be set.
        loads_w (FloatArray (N,)): heat loads.
        states (Sequence[bool]): switch states, fixed during the solve.
        cap_over_h (FloatArray (F,) | None): ``C_i / (beta h)`` per diffusion node for an
            implicit step, or None for a steady solve.
        target_k (FloatArray (F,) | None): the history combination ``a1 T_n + a2 T_(n-1)``
            on diffusion nodes; used only with ``cap_over_h``.
        limits (_NewtonLimits): tolerances, step limit and iteration limit.
    Outputs: tuple (temps (FloatArray (N,)), largest absolute equation residual in W,
    converged (bool)).
    Notes: the equations are ``R_f(T) = 0`` (steady) or
    ``R_f(T) - cap_over_h * (T_f - target) = 0`` (step). A node has converged when its
    residual is below ``residual_tol_w + 8 eps * scale_i``, with ``scale_i = |J_ii| |T_i|
    + |load_i|`` the size of the terms being balanced (``J_ii`` includes ``cap_over_h``,
    eps the float64 machine epsilon). For ordinary networks the second term is below
    1e-9 W, so the steady balance is still ``residual_tol_w``; it matters only when
    ``C / h`` is so large that round-off in ``cap_over_h * T`` alone exceeds the
    tolerance. In step mode a regular Newton step whose largest entry is below
    ``step_tol_k`` also ends the solve as converged (the step is applied first); this is
    the fallback when even the scaled residual cannot resolve. The step criterion is not
    used for steady solves, whose Jacobian can be singular. A singular Jacobian falls
    back to least squares.
    """
    g, q_max = link_conductances(cn, states)
    free = cn.free_idx
    temps = temps0.copy()  # np.ndarray[float64, (N,)]
    load_abs = np.abs(loads_w[free])  # np.ndarray[float64, (F,)]
    stepping = cap_over_h is not None and target_k is not None
    worst = math.inf
    for _ in range(limits.max_iterations + 1):
        res, jac = residual_jacobian(cn, temps, loads_w, g, q_max, with_jacobian=True)
        assert jac is not None
        f = res[free]  # (F,)
        jff = jac[np.ix_(free, free)]  # (F, F)
        if cap_over_h is not None and target_k is not None:
            f = f - cap_over_h * (temps[free] - target_k)
            jff = jff - np.diag(cap_over_h)
        worst = float(np.max(np.abs(f))) if f.size else 0.0
        scale = np.abs(np.diag(jff)) * np.abs(temps[free]) + load_abs  # (F,)
        if bool(np.all(np.abs(f) < limits.residual_tol_w + _ROUNDOFF_FACTOR * scale)):
            return temps, worst, True
        regular = True
        try:
            step = np.linalg.solve(jff, -f)  # (F,)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(jff, -f, rcond=None)[0]
            regular = False
        big = float(np.max(np.abs(step)))
        if not math.isfinite(big):
            return temps, worst, False
        if stepping and regular and big < limits.step_tol_k:
            temps[free] = temps[free] + step
            return temps, worst, True
        if big > limits.max_step_k:
            step = step * (limits.max_step_k / big)
        old = temps[free]
        temps[free] = np.maximum(old + step, 0.5 * old)
    return temps, worst, False


def _linear_guess(cn: CompiledNetwork, loads_w: FloatArray, states: Sequence[bool]) -> FloatArray:
    """Linearized steady solve about the mean boundary temperature, clipped to a safe range.

    Inputs: cn (CompiledNetwork); loads_w (FloatArray (N,)); states (Sequence[bool]).
    Outputs: FloatArray (N,), K, boundary entries at their prescribed values.
    Notes: one Newton step from a uniform field at the mean boundary temperature, with the
    soft limit inactive (zero flow there). See the module notes for the clip range.
    """
    t_bnd = cn.node_temp_k[cn.boundary]  # (B,)
    t_mean = float(np.mean(t_bnd))
    uniform = np.full(cn.n, t_mean)  # (N,)
    g, q_max = link_conductances(cn, states)
    res, jac = residual_jacobian(cn, uniform, loads_w, g, q_max, with_jacobian=True)
    assert jac is not None
    free = cn.free_idx
    bnd = np.flatnonzero(cn.boundary)
    rhs = -(res[free] + jac[np.ix_(free, bnd)] @ (t_bnd - t_mean))  # (F,)
    jff = jac[np.ix_(free, free)]  # (F, F)
    try:
        d_free = np.linalg.solve(jff, rhs)
    except np.linalg.LinAlgError:
        d_free = np.linalg.lstsq(jff, rhs, rcond=None)[0]
    guess = cn.node_temp_k.copy()  # np.ndarray[float64, (N,)]
    lo = 0.5 * float(np.min(t_bnd))
    hi = max(2.0 * float(np.max(t_bnd)), _GUESS_CEILING_K)
    guess[free] = np.clip(np.nan_to_num(t_mean + d_free, nan=t_mean), lo, hi)
    return guess


def _check_loads(cn: CompiledNetwork, loads_w: FloatArray) -> FloatArray:
    """Return loads as a float array of shape (N,), raising ValueError otherwise.

    Inputs: cn (CompiledNetwork); loads_w (FloatArray).
    Outputs: FloatArray (N,).
    """
    loads = np.asarray(loads_w, dtype=np.float64)  # (N,)
    if loads.shape != (cn.n,):
        raise ValueError(f"loads must have shape ({cn.n},)")
    return loads


def _steady_compiled(
    cn: CompiledNetwork,
    loads: FloatArray,
    states: tuple[bool, ...],
    guess_k: FloatArray | None,
    cfg: SteadyConfig,
) -> SteadyResult:
    """Steady solve on a compiled network for fixed switch states.

    Inputs: cn (CompiledNetwork); loads (FloatArray (N,)); states (tuple[bool, ...]);
    guess_k (FloatArray (N,) | None); cfg (SteadyConfig).
    Outputs: SteadyResult.
    """
    if guess_k is None:
        start = _linear_guess(cn, loads, states)
    else:
        start = np.asarray(guess_k, dtype=np.float64).copy()
        if start.shape != (cn.n,):
            raise ValueError(f"guess_k must have shape ({cn.n},)")
        start[cn.boundary] = cn.node_temp_k[cn.boundary]
        start = np.maximum(start, 1.0e-3)
    temps, worst, ok = _newton(cn, start, loads, states, None, None, _steady_limits(cfg))
    consistent = update_switches_c(cn, temps, states) == states
    return SteadyResult(
        node_names=cn.names,
        temps_k=temps,
        residual_w=worst,
        converged=ok,
        switch_on=states,
        self_consistent=consistent,
    )


def solve_steady(
    net: Network,
    loads_w: FloatArray,
    cfg: SteadyConfig,
    switch_on: Sequence[bool] | None = None,
    guess_k: FloatArray | None = None,
) -> SteadyResult:
    """Solve for the steady temperatures of a network for fixed switch states.

    Inputs:
        net (Network): validated on entry (ValueError if bad).
        loads_w (FloatArray (N,)): heat loads, W; boundary entries ignored.
        cfg (SteadyConfig): Newton tolerance, step limit and iteration limit.
        switch_on (Sequence[bool] | None): switch states; None means
            ``initial_switch_states``.
        guess_k (FloatArray (N,) | None): start temperatures, K; None means a linearized
            solve about the mean boundary temperature.
    Outputs: SteadyResult. ``converged`` is True when every diffusion-node residual is
    below ``cfg.residual_tol_w`` plus a round-off allowance of ``8 eps`` times the size of
    the balanced terms (below 1e-9 W for ordinary networks; see ``_newton``). ``self_consistent`` is
    True when ``update_switches`` at the solution returns the assumed states.
    Notes: damped Newton with an analytic Jacobian; see the module notes.
    """
    validate(net)
    cn = compile_network(net)
    loads = _check_loads(cn, loads_w)
    states = cn.sw_initial if switch_on is None else tuple(bool(s) for s in switch_on)
    if len(states) != cn.sw_cond.size:
        raise ValueError(f"expected {cn.sw_cond.size} switch states")
    return _steady_compiled(cn, loads, states, guess_k, cfg)


def solve_steady_branches(
    net: Network, loads_w: FloatArray, cfg: SteadyConfig
) -> tuple[SteadyResult, ...]:
    """Solve the steady state for every combination of switch states.

    Inputs: net (Network); loads_w (FloatArray (N,)), W; cfg (SteadyConfig).
    Outputs: tuple[SteadyResult, ...], the converged and self-consistent solutions, in
    the order of ``itertools.product((False, True), repeat=K)``. More than one result
    means the network is multistable; zero results means no consistent steady state
    exists (for example a switch that would chatter).
    Notes: raises ValueError for more than 4 switches.
    """
    validate(net)
    cn = compile_network(net)
    k = int(cn.sw_cond.size)
    if k > _MAX_BRANCH_SWITCHES:
        raise ValueError(f"too many switches for branch enumeration: {k}")
    loads = _check_loads(cn, loads_w)
    found: list[SteadyResult] = []
    for combo in itertools.product((False, True), repeat=k):
        res = _steady_compiled(cn, loads, tuple(combo), None, cfg)
        if res.converged and res.self_consistent:
            found.append(res)
    return tuple(found)


def _time_grid(schedule: LoadSchedule, t_end_s: float, dt_s: float) -> FloatArray:
    """Build the output time grid from 0 to t_end_s.

    Inputs: schedule (LoadSchedule); t_end_s (float), s; dt_s (float), s, largest step.
    Outputs: FloatArray (S + 1,), s, starting at 0 and ending at t_end_s.
    Notes: lands on every kink or step of the load; points closer than 1e-9 s merge.
    """
    if not (t_end_s > 0.0 and dt_s > 0.0):
        raise ValueError("t_end_s and dt_s must be positive")
    knots = np.concatenate([[0.0], breakpoints(schedule, t_end_s), [t_end_s]])  # (B + 2,)
    knots = np.unique(knots)
    keep = np.append(np.diff(knots) > 1.0e-9, True)
    keep[0] = True
    knots = knots[keep]
    knots[-1] = t_end_s
    pieces: list[FloatArray] = [np.array([0.0])]
    for t0, t1 in itertools.pairwise(knots):
        n_sub = max(1, math.ceil((t1 - t0) / dt_s * (1.0 - 1.0e-12)))
        pieces.append(np.linspace(t0, t1, n_sub + 1)[1:])
    return np.concatenate(pieces)


def _try_step(
    cn: CompiledNetwork,
    temps_n: FloatArray,
    hist: _History,
    h: float,
    loads_new: FloatArray,
    allow_bdf2: bool,
    cfg: IntegratorConfig,
) -> FloatArray | None:
    """Attempt one implicit step of length h.

    Inputs: cn (CompiledNetwork); temps_n (FloatArray (N,)), current temperatures;
    hist (_History); h (float), s; loads_new (FloatArray (N,)), loads at the new time;
    allow_bdf2 (bool), False forces backward Euler; cfg (IntegratorConfig).
    Outputs: FloatArray (N,) of new temperatures, or None if Newton did not converge.
    Notes: variable-step BDF2 with ``w = h / h_prev``:
    ``T - (1+w)^2/(1+2w) T_n + w^2/(1+2w) T_(n-1) = h (1+w)/(1+2w) f(T)``.
    """
    free = cn.free_idx
    cap = cn.cap_j_per_k[free]  # (F,)
    prev = hist.temps_prev
    use_bdf2 = allow_bdf2 and prev is not None and h / hist.h_prev <= cfg.bdf2_max_step_ratio
    if use_bdf2 and prev is not None:
        w = h / hist.h_prev
        a1 = (1.0 + w) ** 2 / (1.0 + 2.0 * w)
        a2 = -(w**2) / (1.0 + 2.0 * w)
        beta = (1.0 + w) / (1.0 + 2.0 * w)
        target = a1 * temps_n[free] + a2 * prev[free]  # (F,)
        guess = temps_n.copy()
        guess[free] = np.maximum(
            temps_n[free] + w * (temps_n[free] - prev[free]), 0.5 * temps_n[free]
        )
    else:
        beta = 1.0
        target = temps_n[free].copy()
        guess = temps_n.copy()
    temps, _, ok = _newton(
        cn, guess, loads_new, hist.states, cap / (beta * h), target, _step_limits(cfg)
    )
    return temps if ok else None


def _advance(
    cn: CompiledNetwork,
    schedule: LoadSchedule,
    temps_n: FloatArray,
    hist: _History,
    t0: float,
    t1: float,
    loads_new: FloatArray,
    depth: int,
    cfg: IntegratorConfig,
) -> FloatArray:
    """Advance from t0 to t1, splitting the step in half on Newton failure.

    Inputs: cn (CompiledNetwork); schedule (LoadSchedule); temps_n (FloatArray (N,));
    hist (_History), updated in place; t0, t1 (float), s; loads_new (FloatArray (N,)),
    loads at t1; depth (int), current split depth; cfg (IntegratorConfig).
    Outputs: FloatArray (N,), temperatures at t1.
    Notes: split sub-steps are backward Euler. Switch states are not updated inside a
    split; the caller updates them after the whole step. ``loads_new`` already holds the
    power of the step's mode; the loads of a half step get ``hist.power`` added. Raises
    RuntimeError after ``cfg.max_split_depth`` levels of splitting.
    """
    h = t1 - t0
    new = _try_step(cn, temps_n, hist, h, loads_new, depth == 0, cfg)
    if new is not None:
        hist.temps_prev = temps_n
        hist.h_prev = h
        return new
    if depth >= cfg.max_split_depth:
        raise RuntimeError(f"implicit step did not converge at t = {t1:.6g} s")
    t_mid = 0.5 * (t0 + t1)
    loads_mid = loads_at_times(schedule, np.array([t_mid]))[0]
    if hist.power is not None:
        loads_mid = loads_mid + hist.power
    hist.temps_prev = None
    mid = _advance(cn, schedule, temps_n, hist, t0, t_mid, loads_mid, depth + 1, cfg)
    hist.temps_prev = None
    end = _advance(cn, schedule, mid, hist, t_mid, t1, loads_new, depth + 1, cfg)
    hist.temps_prev = None
    return end


def _integrate(
    cn: CompiledNetwork,
    schedule: LoadSchedule,
    grid: FloatArray,
    loads: FloatArray,
    start_k: FloatArray,
    hist: _History,
    cfg: IntegratorConfig,
    ctl: _StepControl | None = None,
) -> tuple[FloatArray, BoolArray]:
    """Integrate over a precomputed grid.

    Inputs: cn (CompiledNetwork); schedule (LoadSchedule); grid (FloatArray (S + 1,)), s;
    loads (FloatArray (S + 1, N)), loads on the grid; start_k (FloatArray (N,)); hist
    (_History), updated in place; cfg (IntegratorConfig); ctl (_StepControl | None): the
    control scheme of this grid, its ``modes`` and ``rules`` are written.
    Outputs: tuple (temps (FloatArray (S + 1, N)), states (BoolArray (S + 1, K))).
    Notes: switch states are updated after every accepted step; a change forces the next
    step to be backward Euler. A network without switches goes to the compiled kernel
    (``_integrate_compiled``) when ``accel.kernel_name()`` is ``"compiled"``; otherwise,
    and for every network with a switch, each step is made by ``_advance`` here. With a
    control scheme the mode of a step is decided before it (module notes).
    """
    n_out = grid.size
    k = int(cn.sw_cond.size)
    temps_out = np.empty((n_out, cn.n))  # np.ndarray[float64, (S + 1, N)]
    states_out = np.empty((n_out, k), dtype=np.bool_)  # np.ndarray[bool, (S + 1, K)]
    temps = start_k.copy()  # np.ndarray[float64, (N,)]
    temps_out[0] = temps
    states_out[0] = hist.states
    if k == 0 and accel.kernel_name() == accel.KERNEL_COMPILED:
        _integrate_compiled(cn, schedule, grid, loads, temps_out, hist, cfg, ctl)
        _fill_row_zero(ctl)
        return temps_out, states_out
    for i in range(1, n_out):
        t0, t1 = float(grid[i - 1]), float(grid[i])
        loads_new = loads[i]
        if ctl is not None:
            _decide_step(ctl, temps, hist, i)
            loads_new = loads_new + hist.power
        temps = _advance(cn, schedule, temps, hist, t0, t1, loads_new, 0, cfg)
        new_states = update_switches_c(cn, temps, hist.states)
        if new_states != hist.states:
            hist.states = new_states
            hist.temps_prev = None
        temps_out[i] = temps
        states_out[i] = hist.states
    _fill_row_zero(ctl)
    return temps_out, states_out


def _fill_row_zero(ctl: _StepControl | None) -> None:
    """Row 0 of the mode rows repeats row 1. Inputs: ctl. Outputs: None."""
    if ctl is not None and ctl.modes.size > 1:
        ctl.modes[0] = ctl.modes[1]
        ctl.rules[0] = ctl.rules[1]


def _kernel_steps(
    cn: CompiledNetwork,
    grid: FloatArray,
    loads: FloatArray,
    temps_out: FloatArray,
    first: int,
    hist: _History,
    g: FloatArray,
    q_max: FloatArray,
    cfg: IntegratorConfig,
    ctl: _StepControl | None = None,
) -> int:
    """Run the compiled kernel from step ``first`` and write its history back into hist.

    Inputs: cn (CompiledNetwork); grid (FloatArray (S + 1,)), s; loads (FloatArray
    (S + 1, N)), W; temps_out (FloatArray (S + 1, N)), row ``first - 1`` holds the
    current state, rows ``first`` onward are written; first (int), >= 1; hist (_History),
    updated in place; g, q_max (FloatArray (L,)) from ``link_conductances``;
    cfg (IntegratorConfig); ctl (_StepControl | None): the control scheme of the grid.
    Outputs: int, ``S + 1`` when every step was made, else the index of the step the
    kernel handed back (its row is not written; with a control scheme its mode is decided
    and is in ``ctl.modes`` and ``hist.mode``).
    Notes: needs Numba (imports ``tcs.solve_kernel`` lazily). The kernel takes the switch
    states only through ``g`` and ``q_max``, so tests may call this with the conductances
    of an ON switch; production calls it only for networks without switches. After the
    call ``hist.temps_prev`` is a fresh array (never a view into ``temps_out``) or None.
    """
    from . import solve_kernel

    prev = (
        np.zeros(cn.n) if hist.temps_prev is None else np.array(hist.temps_prev, dtype=np.float64)
    )  # np.ndarray[float64, (N,)]
    if ctl is None:
        c = empty_control(cn.n)
        sunlit = np.zeros(grid.size, dtype=np.bool_)  # np.ndarray[bool, (S + 1,)]
        modes = np.zeros(grid.size, dtype=np.int64)  # np.ndarray[int64, (S + 1,)]
        rules = np.zeros(grid.size, dtype=np.int64)  # np.ndarray[int64, (S + 1,)]
    else:
        c, sunlit, modes, rules = ctl.control, ctl.sunlit, ctl.modes, ctl.rules
    stop, has_prev, h_prev, mode = solve_kernel.integrate_steps(
        np.ascontiguousarray(grid, dtype=np.float64),
        np.ascontiguousarray(loads, dtype=np.float64),
        temps_out,
        first,
        cn.free_idx,
        np.ascontiguousarray(cn.cap_j_per_k[cn.free_idx]),
        cn.cond_a,
        cn.cond_b,
        g,
        q_max,
        cn.rad_a,
        cn.rad_b,
        SIGMA_W_PER_M2_K4 * cn.rad_af,
        hist.temps_prev is not None,
        prev,
        float(hist.h_prev),
        float(cfg.residual_tol_w),
        _ROUNDOFF_FACTOR,
        float(cfg.step_tol_k),
        float(cfg.max_step_k),
        int(cfg.max_iterations_per_step),
        float(cfg.bdf2_max_step_ratio),
        ctl is not None,
        np.ascontiguousarray(c.mode_power_w, dtype=np.float64),
        sunlit,
        hist.latched,
        int(hist.mode),
        modes,
        rules,
        c.rule_start,
        c.sense_node,
        c.trip_k,
        c.reset_k,
        c.rule_hot,
        c.rule_when,
        c.rule_mode,
        int(c.default_sunlit),
        int(c.default_eclipse),
    )
    hist.temps_prev = prev if has_prev else None
    hist.h_prev = h_prev
    hist.mode = int(mode)
    return int(stop)


def _integrate_compiled(
    cn: CompiledNetwork,
    schedule: LoadSchedule,
    grid: FloatArray,
    loads: FloatArray,
    temps_out: FloatArray,
    hist: _History,
    cfg: IntegratorConfig,
    ctl: _StepControl | None = None,
) -> None:
    """Fill temps_out with the compiled kernel, handing failed steps to ``_advance``.

    Inputs: cn (CompiledNetwork) without switches; schedule (LoadSchedule); grid
    (FloatArray (S + 1,)), s; loads (FloatArray (S + 1, N)), W; temps_out (FloatArray
    (S + 1, N)), row 0 holds the start, rows 1 onward are written; hist (_History),
    updated in place; cfg (IntegratorConfig); ctl (_StepControl | None).
    Outputs: None.
    Notes: the kernel runs until a step does not converge, has a singular matrix or a
    non-finite update. That step is made by ``_advance`` (splits and least squares, a
    RuntimeError after ``max_split_depth``), from a copy of the previous row so that
    ``hist.temps_prev`` never aliases the output. The kernel then continues after it with
    the history ``_advance`` left. The result equals the Python path up to the round-off
    of the linear solve. With a control scheme the kernel has decided the mode of the
    handed-back step; ``_advance`` makes the step with the power of that mode.
    """
    g, q_max = link_conductances(cn, ())
    n_out = grid.size
    first = 1
    while first < n_out:
        stop = _kernel_steps(cn, grid, loads, temps_out, first, hist, g, q_max, cfg, ctl)
        if stop >= n_out:
            return
        t0, t1 = float(grid[stop - 1]), float(grid[stop])
        temps_n = temps_out[stop - 1].copy()  # np.ndarray[float64, (N,)]
        loads_new = loads[stop]
        if ctl is not None:
            hist.power = ctl.control.mode_power_w[ctl.modes[stop]]
            loads_new = loads_new + hist.power
        temps_out[stop] = _advance(cn, schedule, temps_n, hist, t0, t1, loads_new, 0, cfg)
        first = stop + 1


def _prepare(
    net: Network, schedule: LoadSchedule, start_k: FloatArray
) -> tuple[CompiledNetwork, FloatArray]:
    """Validate inputs and return the compiled network and a checked start vector.

    Inputs: net (Network); schedule (LoadSchedule); start_k (FloatArray (N,)).
    Outputs: tuple (CompiledNetwork, FloatArray (N,)) with boundary entries reset to their
    prescribed temperatures. Raises ValueError on bad shapes or non-positive starts.
    """
    validate(net)
    cn = compile_network(net)
    q = np.asarray(schedule.q_w)
    if q.ndim != 2 or q.shape[1] != cn.n:
        raise ValueError(f"schedule q_w must have {cn.n} columns")
    start = np.asarray(start_k, dtype=np.float64).copy()  # (N,)
    if start.shape != (cn.n,):
        raise ValueError(f"start_k must have shape ({cn.n},)")
    start[cn.boundary] = cn.node_temp_k[cn.boundary]
    if np.any(~(start > 0.0)):
        raise ValueError("start temperatures must be positive")
    return cn, start


def _new_history(cn: CompiledNetwork, dt_s: float, controller: Controller | None) -> _History:
    """Empty integrator history: no previous step, switches at their initial state,
    latches cleared.

    Inputs: cn (CompiledNetwork); dt_s (float), s; controller (Controller | None), its
    control is checked against the network (ValueError when it does not fit).
    Outputs: _History.
    """
    hist = _History(temps_prev=None, h_prev=dt_s, states=cn.sw_initial)
    if controller is not None:
        controller.control.check(cn.n)
        hist.latched = np.zeros(controller.control.n_rules, dtype=np.bool_)
    return hist


def solve_transient(
    net: Network,
    schedule: LoadSchedule,
    start_k: FloatArray,
    t_end_s: float,
    dt_s: float,
    cfg: IntegratorConfig,
    controller: Controller | None = None,
) -> TransientResult:
    """Integrate the network in time from t = 0 to t_end_s.

    Inputs:
        net (Network); schedule (LoadSchedule) with N columns.
        start_k (FloatArray (N,)): initial temperatures, K; boundary entries are replaced
            by the prescribed values.
        t_end_s (float): end time, s. dt_s (float): largest step, s.
        cfg (IntegratorConfig): Newton and BDF2 settings of a time step.
        controller (Controller | None): a control scheme that adds the power of the mode
            it chooses to the loads of every step (module notes).
    Outputs: TransientResult with output at every step (t = 0 included),
    ``converged=True``, ``orbits_run=0``, ``cycle_error_k=0.0``; ``mode`` and ``rule``
    are set with a controller.
    Notes: variable-step BDF2 with backward-Euler restarts (see the module notes).
    Switches start at ``initial_on`` and are updated after each accepted step. Latches
    start cleared.
    """
    cn, start = _prepare(net, schedule, start_k)
    grid = _time_grid(schedule, t_end_s, dt_s)
    loads = loads_at_times(schedule, grid)
    hist = _new_history(cn, dt_s, controller)
    ctl = _step_control(controller, grid)
    temps, states = _integrate(cn, schedule, grid, loads, start, hist, cfg, ctl)
    return TransientResult(
        node_names=cn.names,
        t_s=grid,
        temps_k=temps,
        switch_on=states,
        converged=True,
        orbits_run=0,
        cycle_error_k=0.0,
        mode=None if ctl is None else ctl.modes,
        rule=None if ctl is None else ctl.rules,
    )


def warm_up(cfg: IntegratorConfig) -> bool:
    """Compile (or load from the cache) the time-step kernel in this process.

    Inputs: cfg (IntegratorConfig): the settings the cases will use.
    Outputs: bool: True when the compiled kernel ran; False without Numba (or with the
        test hook set), in which case nothing is integrated.
    Notes: a three-step transient of one node with a conductor and a radiation link to a
        boundary node: the argument types of the kernel are those of every production
        call, with or without a control scheme, so no later call compiles again. One
        direct call of ``decide`` follows, because the Python steps (a network with
        switches) call it outside the kernel.
    """
    if accel.kernel_name() != accel.KERNEL_COMPILED:
        return False
    net = Network(
        (Node("n", 1000.0, False, 300.0), Node("b", 0.0, True, 290.0)),
        (Conductor("nb", "n", "b", 1.0, None),),
        (RadLink("rad:n:b", "n", "b", 0.01),),
    )
    schedule = LoadSchedule(np.array([0.0]), np.array([[1.0, 0.0]]), None)
    solve_transient(net, schedule, np.array([300.0, 290.0]), 30.0, 10.0, cfg)
    c = empty_control(2)
    decide(
        np.array([300.0, 290.0]), True, np.zeros(0, dtype=np.bool_), c.rule_start, c.sense_node,
        c.trip_k, c.reset_k, c.rule_hot, c.rule_when, c.rule_mode, c.default_sunlit,
        c.default_eclipse,
    )  # fmt: skip
    return True


@dataclass(slots=True, frozen=True)
class OrbitSegment:
    """One orbit, or the last part of an orbit, integrated by ``OrbitStepper``.

    Inputs (fields):
        t_s (FloatArray (S + 1,)): s from the start of this orbit; row 0 is 0.
        temps_k (FloatArray (S + 1, N)): temperatures, K; row 0 is the start state.
        switch_on (BoolArray (S + 1, K)): switch states after each step.
        mode, rule (IntArray (S + 1,) | None): with a control scheme, the power mode of
            the step ending at each row and the rule that commands it (-1 for a default
            mode); row 0 repeats row 1. None without a scheme.
    """

    t_s: FloatArray  # np.ndarray[float64, (S + 1,)]
    temps_k: FloatArray  # np.ndarray[float64, (S + 1, N)]
    switch_on: BoolArray  # np.ndarray[bool, (S + 1, K)]
    mode: IntArray | None = None  # np.ndarray[int64, (S + 1,)]
    rule: IntArray | None = None  # np.ndarray[int64, (S + 1,)]


class OrbitStepper:
    """Integrate a periodic schedule one orbit at a time.

    Inputs:
        net (Network): validated and compiled once.
        schedule (LoadSchedule): must have ``period_s`` set (ValueError otherwise).
        start_k (FloatArray (N,)): start temperatures, K; boundary entries are replaced.
        dt_s (float): largest step, s.
        cfg (IntegratorConfig): Newton and BDF2 settings of a time step.
        controller (Controller | None): a control scheme (module notes of ``tcs.solve``).
    Notes:
        - The period grid and its loads are built once. Every ``step`` uses the same
          grid, so the arithmetic of each orbit is the same as in ``solve_cyclic``.
        - The BDF2 history (previous state and step), the switch states, the latches and
          the last power mode carry over from one call to the next, as in one long
          ``solve_transient``. The history starts empty (backward Euler first) with
          ``h_prev = dt_s`` and cleared latches.
        - ``step_to(t_s)`` with ``t_s`` below the period ends the stepper; any further
          ``step`` or ``step_to`` raises ValueError.
    """

    __slots__ = (
        "_cn",
        "_schedule",
        "_dt_s",
        "_cfg",
        "_period",
        "_grid",
        "_loads",
        "_hist",
        "_temps",
        "_orbits",
        "_finished",
        "_controller",
    )

    def __init__(
        self,
        net: Network,
        schedule: LoadSchedule,
        start_k: FloatArray,
        dt_s: float,
        cfg: IntegratorConfig,
        controller: Controller | None = None,
    ) -> None:
        """Validate, compile, and build the period grid and its loads.

        Inputs: see the class docstring. Outputs: None.
        """
        if schedule.period_s is None:
            raise ValueError("OrbitStepper needs a periodic schedule")
        cn, start = _prepare(net, schedule, start_k)
        self._cn = cn
        self._schedule = schedule
        self._dt_s = dt_s
        self._cfg = cfg
        self._period: float = schedule.period_s
        self._grid = _time_grid(schedule, self._period, dt_s)  # np.ndarray[float64, (S + 1,)]
        self._loads = loads_at_times(schedule, self._grid)  # np.ndarray[float64, (S + 1, N)]
        self._hist = _new_history(cn, dt_s, controller)
        self._controller = controller
        self._temps: FloatArray = start  # np.ndarray[float64, (N,)]
        self._orbits = 0
        self._finished = False

    @property
    def period_s(self) -> float:
        """Period of the schedule. Outputs: float, s."""
        return self._period

    @property
    def node_names(self) -> tuple[str, ...]:
        """Node names in column order. Outputs: tuple[str, ...]."""
        return self._cn.names

    @property
    def orbits_done(self) -> int:
        """Whole orbits integrated so far. Outputs: int."""
        return self._orbits

    @property
    def temps_k(self) -> FloatArray:
        """Current state. Outputs: FloatArray (N,), K, a copy."""
        return self._temps.copy()

    def _run(self, grid: FloatArray, loads: FloatArray) -> OrbitSegment:
        """Integrate over a grid from the current state and keep the end state.

        Inputs: grid (FloatArray (S + 1,)), s from the start of the orbit; loads
        (FloatArray (S + 1, N)), W. Outputs: OrbitSegment.
        """
        if self._finished:
            raise ValueError("the stepper ended with a part orbit; it cannot go on")
        ctl = _step_control(self._controller, grid)
        temps, states = _integrate(
            self._cn, self._schedule, grid, loads, self._temps, self._hist, self._cfg, ctl
        )
        self._temps = temps[-1].copy()
        return OrbitSegment(
            t_s=grid.copy(),
            temps_k=temps,
            switch_on=states,
            mode=None if ctl is None else ctl.modes,
            rule=None if ctl is None else ctl.rules,
        )

    def step(self) -> OrbitSegment:
        """Integrate one whole period from the current state.

        Outputs: OrbitSegment with ``t_s`` from 0 to the period.
        """
        segment = self._run(self._grid, self._loads)
        self._orbits += 1
        return segment

    def step_to(self, t_s: float) -> OrbitSegment:
        """Integrate the first ``t_s`` seconds of the next orbit.

        Inputs: t_s (float), s, in (0, period].
        Outputs: OrbitSegment with ``t_s`` from 0 to ``t_s``.
        Notes: the grid lands on the breakpoints of the part; the loads are the schedule
        at those times. ``t_s`` equal to the period counts as a whole orbit and the
        stepper goes on; a shorter part ends it.
        """
        if not 0.0 < t_s <= self._period:
            raise ValueError("t_s must be above 0 and at most the period")
        grid = _time_grid(self._schedule, t_s, self._dt_s)  # np.ndarray[float64, (S + 1,)]
        loads = loads_at_times(self._schedule, grid)  # np.ndarray[float64, (S + 1, N)]
        segment = self._run(grid, loads)
        if t_s < self._period:
            self._finished = True
        else:
            self._orbits += 1
        return segment


def solve_cyclic(
    net: Network,
    schedule: LoadSchedule,
    dt_s: float,
    tol_k: float,
    max_orbits: int,
    steady: SteadyConfig,
    integrator: IntegratorConfig,
    start_k: FloatArray | None = None,
) -> TransientResult:
    """Integrate whole periods until the temperatures repeat.

    Inputs:
        net (Network); schedule (LoadSchedule) with ``period_s`` set.
        dt_s (float): largest step, s. tol_k (float): repeat tolerance, K.
        max_orbits (int): largest number of periods to integrate, >= 1.
        steady (SteadyConfig): settings of the default start solve.
        integrator (IntegratorConfig): Newton and BDF2 settings of a time step.
        start_k (FloatArray (N,) | None): start temperatures; None means the steady
            solution for ``steady_loads(schedule)`` with the initial switch states.
    Outputs: TransientResult for the last period only, ``t_s`` from 0 to ``period_s``.
    ``converged`` is True when the estimated distance of the last period from the true
    periodic solution is below ``tol_k`` (see Notes). ``cycle_error_k`` is the raw drift
    ``d_n``, the largest absolute start-to-end difference over the last period.
    Notes:
        - The orbits are integrated by ``OrbitStepper``.
        - The drift alone understates the error: with a slowest time constant tau the
          drift contracts by ``rho = exp(-P / tau)`` per period, and the remaining
          distance to the periodic state at the end of the period is the geometric tail
          ``d_n rho / (1 - rho)``, about ``d_n tau / P`` for slow nodes; at the start of
          the period it is ``d_n / (1 - rho)``. The solver estimates rho from the drifts
          of successive periods, as the larger of the last two ratios ``d_n / d_(n-1)``
          and ``d_(n-1) / d_(n-2)`` (only the last one after two periods), and stops when
          ``d_n / (1 - rho) < tol_k``. That start-of-period value bounds the whole
          returned period and implies ``d_n < tol_k``. At least two periods are
          therefore run, unless the drift is below 1e-12 K (already periodic to
          round-off). A ratio of 1 or more (no contraction seen yet) never converges.
        - The start state is not extrapolated with rho: with several time constants
          and switch states the extrapolated state can overshoot, and the BDF2 history
          carried across periods would no longer match it.
        - Switch states and the BDF2 history carry over between periods. The repeat
          test uses temperatures only, not switch states.
        - The default start is the steady solution of the mean loads; if that solve
          does not converge the node default temperatures are used instead.
    """
    if schedule.period_s is None:
        raise ValueError("solve_cyclic needs a periodic schedule")
    if max_orbits < 1:
        raise ValueError("max_orbits must be at least 1")
    if start_k is None:
        validate(net)
        cn0 = compile_network(net)
        first = _steady_compiled(cn0, steady_loads(schedule), cn0.sw_initial, None, steady)
        start_k = first.temps_k if first.converged else cn0.node_temp_k
    stepper = OrbitStepper(net, schedule, start_k, dt_s, integrator)
    drifts: list[float] = []
    converged = False
    segment = stepper.step()
    while True:
        drifts.append(float(np.max(np.abs(segment.temps_k[-1] - segment.temps_k[0]))))
        if _cycle_error_estimate(drifts) < tol_k:
            converged = True
            break
        if stepper.orbits_done >= max_orbits:
            break
        segment = stepper.step()
    return TransientResult(
        node_names=stepper.node_names,
        t_s=segment.t_s,
        temps_k=segment.temps_k,
        switch_on=segment.switch_on,
        converged=converged,
        orbits_run=stepper.orbits_done,
        cycle_error_k=drifts[-1],
    )


@dataclass(slots=True, frozen=True)
class ControlledOrbit:
    """The repeating orbit of a controlled problem (``solve_cyclic_controlled``).

    Inputs (fields):
        result (TransientResult): the last orbit of the hot-start run, ``t_s`` from 0 to
            the period, with ``mode`` and ``rule``; ``converged`` is ``settled``,
            ``orbits_run`` the orbits of that run, ``cycle_error_k`` its last drift.
        window_orbits (int): W, the last orbits of each run that the results below are
            taken over: the settle window K, or K times a power of 2 when the pattern
            does not repeat every orbit.
        t_max_k, t_min_k (FloatArray (N,)): the largest and the smallest temperature of
            every node over the last W orbits of both runs, K.
        share (FloatArray (M,)): time share of every mode, the mean of those orbits.
        share_min, share_max (FloatArray (M,)): the smallest and the largest share of
            one orbit among them.
        switches_per_orbit (float): mode changes per orbit, the mean of those orbits.
        settled (bool): the stop test was met.
        gap_k (FloatArray (N,)): the largest remaining difference of the temperature
            test per node, K (infinite when fewer than 2 K orbits were run).
        gap_share (float): the remaining difference of the share test.
        orbit_share (FloatArray (O, M)): share of every mode in every orbit of the
            hot-start run. orbit_switches (IntArray (O,)): its mode changes per orbit.
        step_before (tuple[int, int] | None): mode and rule of the last step of the orbit
            before ``result`` in the hot-start run, the step its first step follows; None
            when that run made one orbit only.
    """

    result: TransientResult
    window_orbits: int
    t_max_k: FloatArray  # np.ndarray[float64, (N,)]
    t_min_k: FloatArray  # np.ndarray[float64, (N,)]
    share: FloatArray  # np.ndarray[float64, (M,)]
    share_min: FloatArray  # np.ndarray[float64, (M,)]
    share_max: FloatArray  # np.ndarray[float64, (M,)]
    switches_per_orbit: float
    settled: bool
    gap_k: FloatArray  # np.ndarray[float64, (N,)]
    gap_share: float
    orbit_share: FloatArray  # np.ndarray[float64, (O, M)]
    orbit_switches: IntArray  # np.ndarray[int64, (O,)]
    step_before: tuple[int, int] | None


def mode_shares(segment: OrbitSegment, n_modes: int) -> FloatArray:
    """Time share of every mode in one segment.

    Inputs: segment (OrbitSegment) with ``mode``; n_modes (int).
    Outputs: FloatArray (M,), the shares add up to 1.
    Notes: the mode of a step holds over the whole step. Raises ValueError without modes.
    """
    if segment.mode is None:
        raise ValueError("the segment has no modes; it was integrated without a controller")
    h = np.diff(segment.t_s)  # np.ndarray[float64, (S,)]
    out: FloatArray = np.bincount(segment.mode[1:], weights=h, minlength=n_modes) / float(
        segment.t_s[-1] - segment.t_s[0]
    )
    return out


def mode_bins(segment: OrbitSegment, n_modes: int, n_bins: int) -> FloatArray:
    """Time of every mode in equal parts of one segment.

    Inputs: segment (OrbitSegment) with ``mode``; n_modes (int); n_bins (int): equal
        parts of the time span of the segment.
    Outputs: FloatArray (n_bins, M): the time of mode m inside part b, as a share of the
        whole span; a column sums to the share of that mode (``mode_shares``).
    Notes: a step that crosses the edge of a part is divided between the two parts by
        time, which is exact because its mode holds over the whole step. Raises
        ValueError without modes.
    """
    if segment.mode is None:
        raise ValueError("the segment has no modes; it was integrated without a controller")
    t = segment.t_s
    span = float(t[-1] - t[0])
    h = np.diff(t)  # np.ndarray[float64, (S,)]
    edges = t[0] + span * np.arange(n_bins + 1) / n_bins  # np.ndarray[float64, (B + 1,)]
    out = np.zeros((n_bins, n_modes), dtype=np.float64)  # np.ndarray[float64, (B, M)]
    for m in range(n_modes):
        spent = np.concatenate(([0.0], np.cumsum(h * (segment.mode[1:] == m))))
        out[:, m] = np.diff(np.interp(edges, t, spent)) / span
    return out


def mode_changes(segment: OrbitSegment, before: int | None) -> int:
    """Mode changes in one segment.

    Inputs: segment (OrbitSegment) with ``mode``; before (int | None): the mode of the
        last step of the segment before, None for the first segment of a run.
    Outputs: int: steps whose mode differs from the step before, the first step
        compared with ``before``.
    Notes: raises ValueError without modes.
    """
    if segment.mode is None:
        raise ValueError("the segment has no modes; it was integrated without a controller")
    modes = segment.mode[1:]
    if modes.size == 0:
        return 0
    changes = int(np.count_nonzero(modes[1:] != modes[:-1]))
    if before is not None and int(modes[0]) != before:
        changes += 1
    return changes


class _BracketRun:
    """One of the two runs of ``solve_cyclic_controlled``: a stepper and its orbit records.

    Inputs (constructor): stepper (OrbitStepper) with a controller; n_modes (int).
    Notes: ``before`` is the mode and rule of the last step of the orbit before
        ``segment`` (None after one orbit); its mode is the one ``mode_changes`` compared
        the first step of ``segment`` with.
    """

    __slots__ = (
        "stepper",
        "n_modes",
        "maxs",
        "mins",
        "shares",
        "bins",
        "switches",
        "segment",
        "before",
        "_last",
    )

    def __init__(self, stepper: OrbitStepper, n_modes: int) -> None:
        """Store the stepper and empty records. Inputs: see the class. Outputs: None."""
        self.stepper = stepper
        self.n_modes = n_modes
        self.maxs: list[FloatArray] = []
        self.mins: list[FloatArray] = []
        self.shares: list[FloatArray] = []
        self.bins: list[FloatArray] = []
        self.switches: list[int] = []
        self.segment: OrbitSegment | None = None
        self.before: tuple[int, int] | None = None
        self._last: int | None = None

    def step(self) -> None:
        """Integrate one orbit and record its peaks, mode shares and mode changes.

        Outputs: None.
        """
        seg = self.stepper.step()
        assert seg.mode is not None
        self.maxs.append(np.max(seg.temps_k, axis=0))
        self.mins.append(np.min(seg.temps_k, axis=0))
        self.bins.append(mode_bins(seg, self.n_modes, SHARE_BINS))
        self.shares.append(np.sum(self.bins[-1], axis=0))
        self.switches.append(mode_changes(seg, self._last))
        if self.segment is not None:
            old = self.segment
            assert old.mode is not None and old.rule is not None
            self.before = (int(old.mode[-1]), int(old.rule[-1]))
        self._last = int(seg.mode[-1])
        self.segment = seg

    def envelope(self, start: int, stop: int | None) -> tuple[FloatArray, FloatArray]:
        """Largest and smallest temperature of the orbits ``[start:stop]`` (negative
        indices).

        Inputs: start (int); stop (int | None). Outputs: tuple (max (N,), min (N,)).
        """
        return (
            np.max(np.array(self.maxs[start:stop]), axis=0),
            np.min(np.array(self.mins[start:stop]), axis=0),
        )


def _bracket_gap(runs: Sequence[_BracketRun], k: int) -> FloatArray:
    """The temperature differences the stop test of ``solve_cyclic_controlled`` compares.

    Inputs: runs (the two runs, each with at least 2 k orbits); k (int), window length.
    Outputs: FloatArray (N,): per node the largest difference of a window peak (largest
    or smallest temperature) between the two runs and between the last two windows of
    each run, K.
    """
    last = [run.envelope(-k, None) for run in runs]
    prev = [run.envelope(-2 * k, -k) for run in runs]
    pairs = [(last[0], last[1]), (last[0], prev[0]), (last[1], prev[1])]
    gap_k = np.zeros_like(last[0][0])  # np.ndarray[float64, (N,)]
    for a, b in pairs:
        gap_k = np.maximum(gap_k, np.maximum(np.abs(a[0] - b[0]), np.abs(a[1] - b[1])))
    return gap_k


def _share_gap(runs: Sequence[_BracketRun], w: int) -> float:
    """The difference the share test of ``solve_cyclic_controlled`` compares.

    Inputs: runs (the two runs, each with at least 2 w orbits); w (int), the orbits the
    shares are averaged over.
    Outputs: float: the larger of (a) the difference of the mean share of a mode over the
    last w orbits between the two runs and (b) in either run, the spread of the mean
    share of a mode over w orbits when the w orbits start at any of the
    ``w SHARE_BINS + 1`` points of the last 2 w orbits that leave room for them.
    Notes: (b) measures the error of the mean. A latch that runs free of the orbit is
    cut at a different point of its cycle by the two ends of a span of w orbits, so
    the mean depends on where the span starts, by as much as it is off the long-run
    mean. A pattern tied to the orbit gives the same mean from every start. The spread
    of whole orbits does not show this: several orbits in a row can hold the same number
    of whole dwells and have the same share while the next one differs.
    """
    n = w * SHARE_BINS
    last: list[FloatArray] = []
    spread = 0.0
    for run in runs:
        bins = np.concatenate(run.bins[-2 * w :])  # np.ndarray[float64, (2 w B, M)]
        total = np.concatenate((np.zeros((1, bins.shape[1])), np.cumsum(bins, axis=0)))
        sliding = (total[n:] - total[:-n]) / w  # np.ndarray[float64, (w B + 1, M)]
        spread = max(spread, float(np.max(np.ptp(sliding, axis=0))))
        last.append(sliding[-1])
    between = float(np.max(np.abs(last[0] - last[1])))
    return max(between, spread)


def solve_cyclic_controlled(
    net: Network,
    schedule: LoadSchedule,
    controller: Controller,
    dt_s: float,
    settle_orbits: int,
    settle_tol_k: float,
    settle_share_tol: float,
    max_orbits: int,
    steady: SteadyConfig,
    integrator: IntegratorConfig,
) -> ControlledOrbit:
    """Integrate whole periods of a controlled problem until its pattern repeats.

    Inputs:
        net (Network); schedule (LoadSchedule) with ``period_s`` set: the loads without
            the power of the modes.
        controller (Controller): the control scheme.
        dt_s (float): largest step, s.
        settle_orbits (int): K, the shortest settle window in orbits, >= 1.
        settle_tol_k (float): tolerance of the window peaks, K.
        settle_share_tol (float): tolerance of the mean mode shares.
        max_orbits (int): largest number of periods of each run, >= 1. Below 2 K the
            stop test cannot be made and the run ends unsettled.
        steady (SteadyConfig): settings of the two start solves.
        integrator (IntegratorConfig): Newton and BDF2 settings of a time step.
    Outputs: ControlledOrbit.
    Notes:
        - Why not the test of ``solve_cyclic``. Switching moves the end state of an
          orbit by a small amount that does not contract, so the drift ratio never
          settles and ``d / (1 - rho)`` is not an estimate. A plain "the peaks repeat"
          test would pass while a slow node is still far from settled, because its drift
          per orbit is small.
        - Bracket. Two runs are integrated side by side. The hot run starts from the
          steady state of the mean loads plus, on every node, the largest power any mode
          gives it, raised by ``BRACKET_OFFSET_K``; the cold run from the same with the
          smallest power, lowered by it. The power the controller applies always lies
          between the two, so a slow node approaches the pattern from above in one run
          and from below in the other, and the offset separates the two starts also on a
          node that no power reaches. A start solve that does not converge is replaced
          by the node default temperatures.
        - Windows. A latch cycle is in general not a whole fraction of the period, so
          the settled pattern repeats only after several orbits, or never exactly: the
          peaks of some nodes and the mode share of one orbit then change from orbit to
          orbit by more than the tolerances while nothing drifts. The stop test is
          therefore made on windows of W = K, 2 K, 4 K, ... orbits (every W with 2 W
          orbits run), and the run stops at the first W that meets both tests below.
        - Temperature test of a window: for every node the largest and the smallest
          temperature over the last W orbits agree to ``settle_tol_k`` between the two
          runs and, in each run, with the W orbits before.
        - Share test of a window: the mean share of every mode over the last W orbits
          agrees to ``settle_share_tol`` between the two runs, and in each run the mean
          over W orbits changes by no more than it when the W orbits start anywhere in
          the last 2 W orbits (``_share_gap``). The two runs can fall into step, so
          their agreement alone does not show that the mean is good; the second part
          does.
        - So a pattern that repeats every orbit stops with W = K, and a latch that runs
          free of the orbit (no eclipse) is compared and averaged over as many orbits as
          its pattern needs. The reported peaks are the envelope of the last W orbits of
          both runs, so they contain what is left of the bracket; the shares are the
          mean over the same orbits. Without a stop, W is the window that came closest
          (the smallest gap in units of its tolerance), and the gaps are those of it.
        - Limits. Two runs that end in different patterns never meet the test;
          ``gap_k`` and ``gap_share`` then show how far apart.
        - Latches start cleared in both runs. Raises ValueError without a period or with
          ``settle_orbits`` or ``max_orbits`` below 1.
    """
    if schedule.period_s is None:
        raise ValueError("solve_cyclic_controlled needs a periodic schedule")
    k = settle_orbits
    if k < 1 or max_orbits < 1:
        raise ValueError("settle_orbits and max_orbits must be at least 1")
    validate(net)
    cn0 = compile_network(net)
    control = controller.control
    control.check(cn0.n)
    base = steady_loads(schedule)  # np.ndarray[float64, (N,)]
    extremes = (
        (BRACKET_OFFSET_K, np.max(control.mode_power_w, axis=0)),
        (-BRACKET_OFFSET_K, np.min(control.mode_power_w, axis=0)),
    )
    runs: list[_BracketRun] = []
    for offset, power in extremes:
        first = _steady_compiled(cn0, base + power, cn0.sw_initial, None, steady)
        start = np.array(first.temps_k if first.converged else cn0.node_temp_k, dtype=np.float64)
        start[cn0.free_idx] = start[cn0.free_idx] + offset
        stepper = OrbitStepper(net, schedule, start, dt_s, integrator, controller)
        runs.append(_BracketRun(stepper, control.n_modes))
    settled = False
    gap_k = np.full(cn0.n, math.inf)  # np.ndarray[float64, (N,)]
    gap_share = math.inf
    w = k
    while not settled:
        for run in runs:
            run.step()
        done = runs[0].stepper.orbits_done
        closest = math.inf
        length = k
        while 2 * length <= done and not settled:
            window_k = _bracket_gap(runs, length)
            window_share = _share_gap(runs, length)
            ratio = max(float(np.max(window_k)) / settle_tol_k, window_share / settle_share_tol)
            if ratio < closest:
                closest, w, gap_k, gap_share = ratio, length, window_k, window_share
            settled = ratio <= 1.0
            length *= 2
        if done >= max_orbits:
            break
    w = min(w, runs[0].stepper.orbits_done)
    hot, cold = runs
    win_hot, win_cold = hot.envelope(-w, None), cold.envelope(-w, None)
    shares = np.array(hot.shares[-w:] + cold.shares[-w:])  # np.ndarray[float64, (2 W, M)]
    segment = hot.segment
    assert segment is not None
    result = TransientResult(
        node_names=hot.stepper.node_names,
        t_s=segment.t_s,
        temps_k=segment.temps_k,
        switch_on=segment.switch_on,
        converged=settled,
        orbits_run=hot.stepper.orbits_done,
        cycle_error_k=float(np.max(np.abs(segment.temps_k[-1] - segment.temps_k[0]))),
        mode=segment.mode,
        rule=segment.rule,
    )
    return ControlledOrbit(
        result=result,
        window_orbits=w,
        t_max_k=np.maximum(win_hot[0], win_cold[0]),
        t_min_k=np.minimum(win_hot[1], win_cold[1]),
        share=np.mean(shares, axis=0),
        share_min=np.min(shares, axis=0),
        share_max=np.max(shares, axis=0),
        switches_per_orbit=float(np.mean(hot.switches[-w:] + cold.switches[-w:])),
        settled=settled,
        gap_k=gap_k,
        gap_share=gap_share,
        orbit_share=np.array(hot.shares),
        orbit_switches=np.array(hot.switches, dtype=np.int64),
        step_before=hot.before,
    )


def _cycle_error_estimate(drifts: Sequence[float]) -> float:
    """Estimate the distance of the latest period from the periodic solution.

    Inputs: drifts (Sequence[float]), K, the largest start-to-end change of each period
    run so far, oldest first.
    Outputs: float, K, the estimated error at the start of the latest period,
    ``d_n / (1 - rho)``; 0.0 when the last drift is below 1e-12 K, and ``math.inf`` when
    it cannot be estimated yet (one period only) or no contraction is seen (``rho >= 1``).
    Notes: with geometric contraction the error at the end of the period is the tail
    ``d_n rho / (1 - rho)`` and the error at its start is that plus ``d_n``. The start
    value is returned because the error decays through the period, so it bounds every
    point of the returned period, and because it is never below the drift itself. rho is
    the larger of the last two drift ratios, which guards against a single lucky ratio
    when the drift is not yet geometric (for example in the first periods after a steady
    start, or while a switch settles).
    """
    if not drifts:
        return math.inf
    last = drifts[-1]
    if last < _CYCLE_FLOOR_K:
        return 0.0
    if len(drifts) < 2:
        return math.inf
    ratios = [
        drifts[i] / drifts[i - 1] if drifts[i - 1] > 0.0 else math.inf
        for i in range(max(1, len(drifts) - 2), len(drifts))
    ]
    rho = max(ratios)
    if not rho < 1.0:
        return math.inf
    return last / (1.0 - rho)

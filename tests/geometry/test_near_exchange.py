"""Trace and closure of near surfaces that are not receive-only (``near_exchange``).

Scene: two 1 m x 2 m plates 0.5 m apart facing each other (``a`` at z = 0 facing +z,
``b`` at z = 0.5 facing -z), the near surfaces of two environment nodes, and a small
payload disc (radius 0.05 m) beside the gap at x = 1.5 facing -x: it sees into the gap but
blocks no path between the plates, so the plate-to-plate factor is the closed form
``parallel_rect_view_factor(1, 2, 0.5)``. Tolerance: five Monte Carlo standard errors at
the ray count, as in ``test_trace.py``.

Cases: both plates receive-only (today's environment surfaces): their mutual factors are
exactly 0. Both emitting: the closed form, reciprocity and unit row sums. Mixed (one
emitting, one receive-only): the emitting plate's factor is traced, the receive-only
plate's row comes from reciprocity, so the pair exchanges; two receive-only plates of
the mixed scene stay at exactly 0.
"""

import math

import numpy as np
import pytest

from tcs.geometry.shapes import Surface, make_disc, make_rect
from tcs.geometry.trace import TraceSettings
from tcs.radiation import parallel_rect_view_factor
from tests.geometry.serial import trace_of

N = 50_000
SET = TraceSettings(rays_per_surface=N, seed=11)
F_AB = parallel_rect_view_factor(1.0, 2.0, 0.5)


def _tol(f: float, n: int = N) -> float:
    """Five Monte Carlo standard errors."""
    return 5.0 * math.sqrt(max(f * (1.0 - f), 1e-12) / n)


def _scene(a_ro: bool, b_ro: bool, c_ro: bool | None = None) -> tuple[Surface, ...]:
    """Payload disc, plate a, plate b, and with c_ro a third 1 m x 1 m plate c beside a
    (z = 0, y 2.2 to 3.2, facing +z): it sees the front of b obliquely."""
    x, y = np.array([1.0, 0.0, 0.0]), np.array([0.0, 2.0, 0.0])
    payload = Surface("p", make_disc(np.array([1.5, 1.0, 0.25]), np.array([-1.0, 0, 0]), 0.05))
    a = Surface("a", make_rect(np.zeros(3), x, y), receive_only=a_ro)
    b = Surface("b", make_rect(np.array([0.0, 0.0, 0.5]), y, x), receive_only=b_ro)
    out = (payload, a, b)
    if c_ro is not None:
        corner, v = np.array([0.0, 2.2, 0.0]), np.array([0.0, 1.0, 0.0])
        c = Surface("c", make_rect(corner, x, v), receive_only=c_ro)
        out = (*out, c)
    return out


def _closed(r: object) -> None:
    """Rows sum to 1 and A_i F_ij = A_j F_ji over every pair of the closed matrix."""
    final, areas = r.final, r.areas_m2  # type: ignore[attr-defined]
    n = len(areas)
    np.testing.assert_allclose(np.sum(final, axis=1), 1.0, atol=1e-12)
    g = areas[:, None] * final[:, :n]
    np.testing.assert_allclose(g, g.T, atol=1e-12)
    assert r.row_sum_error < 1e-12 and r.reciprocity_error < 1e-12  # type: ignore[attr-defined]


def test_receive_only_plates_do_not_exchange(kernel: str) -> None:
    """Both plates receive-only (as without near_exchange): the factor is exactly 0."""
    r = trace_of(_scene(True, True), SET)
    assert r.final[1, 2] == 0.0 and r.final[2, 1] == 0.0
    assert r.raw[1, 2] == 0.0 and r.raw[2, 1] == 0.0
    _closed(r)


def test_emitting_plates_match_the_closed_form(kernel: str) -> None:
    """Both plates emitting: the parallel-plate factor both ways, closed and reciprocal."""
    r = trace_of(_scene(False, False), SET)
    assert abs(r.raw[1, 2] - F_AB) < _tol(F_AB)
    assert abs(r.raw[2, 1] - F_AB) < _tol(F_AB)
    assert abs(r.final[1, 2] - F_AB) < _tol(F_AB)
    assert r.final[1, 2] == pytest.approx(r.final[2, 1], rel=1e-12)  # equal areas
    _closed(r)


@pytest.mark.parametrize(("a_ro", "b_ro"), [(False, True), (True, False)])
def test_mixed_pair_exchanges_through_reciprocity(kernel: str, a_ro: bool, b_ro: bool) -> None:
    """One plate emitting, one receive-only: the emitting row is traced (the closed form),
    the receive-only row is A_e F_er / A_r exactly; nothing changes between payload and
    the emitting plate compared with the all-emitting closure."""
    r = trace_of(_scene(a_ro, b_ro), SET)
    e, ro = (1, 2) if b_ro else (2, 1)
    assert abs(r.final[e, ro] - F_AB) < _tol(F_AB)
    a_e, a_r = r.areas_m2[e], r.areas_m2[ro]
    assert r.final[ro, e] == pytest.approx(a_e * r.final[e, ro] / a_r, rel=1e-12)
    assert r.raw[ro, e] == pytest.approx(a_e * r.raw[e, ro] / a_r, rel=1e-12)
    assert r.final[ro, ro] == 0.0
    _closed(r)


def test_two_receive_only_plates_of_a_mixed_scene(kernel: str) -> None:
    """a emitting, b and c receive-only: b-c stays exactly 0 both ways, a-b exchanges;
    with c emitting the c-b factor is not 0 (so the zero is the rule, not the geometry)."""
    r = trace_of(_scene(False, True, True), SET)
    assert r.final[2, 3] == 0.0 and r.final[3, 2] == 0.0
    assert abs(r.final[1, 2] - F_AB) < _tol(F_AB)
    _closed(r)
    seen = trace_of(_scene(False, True, False), SET)
    assert seen.final[3, 2] > 0.01 and seen.final[2, 3] > 0.0
    _closed(seen)

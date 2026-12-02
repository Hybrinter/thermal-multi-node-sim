"""The limits a chart draws for one node in one regime, and how they look.

``node_limits`` lists every limit of a node with its kind and whether it applies in the
regime; the margins chart draws them as ticks, the history chart as horizontal lines
(``add_limit_lines``) with kind labels beside the axes (``add_kind_labels``).
``limit_legend`` gives the legend entries of both.

Non-obvious behaviour:
    - With the graph copy every limit of the graph node is drawn. Which ones apply comes
      from the limits rule (``limits.applied_kinds``), not from comparing values: a lens
      (survival limits only) has its survival limits applied in the operating regime;
      a node with operating limits only has nothing applied in the survival regime and
      its operating limits are drawn as not applied.
    - Without the graph copy, or for a node that is not in it (an environment node), only
      the limit cells of the summary or margins row are known: they are drawn as applied,
      with the kind of the regime (``limits.regime_kinds``) for the tick height and the
      gid. The kind is then not known for certain (a survival limit can stand in for a
      missing operating limit), so ``kind_known`` is False and the history chart writes
      no kind label for it.
    - Encoding: applied solid in full colour, not applied dashed and faded
      (``style.limit_look``); hot red, cold blue. The kind is the height of a tick in the
      margins chart and a small text label in the history chart.
    - History labels: just outside the right edge of the axes, left-aligned, vertically
      centred on their line, no backing box. Labels that would overlap are moved apart by
      the least total displacement (labels in a cluster are stacked and the cluster is
      centred on its lines); in the stack a survival label is on the outer side (above
      a hot operating label, below a cold one). ``KIND_LABEL_IN`` is the room a label
      needs to the right of the axes. Call after the y range is final.
    - gids: ``limit:<cold|hot>:<survival|operating>`` (history lines; the margins chart
      appends ``:<node>``), ``limit_label:<cold|hot>:<survival|operating>``.

Classes: DrawnLimit. Functions: node_limits, limit_gid, add_limit_lines, add_kind_labels,
limit_legend.

Satisfies: spec 3.4, 6 charts (a) and (b) (thermal tool redesign).
"""

from collections.abc import Sequence
from dataclasses import dataclass

from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

from ..types import k_to_c
from .chart_common import RunView, line_proxy
from .limits import (
    LimitKind,
    Regime,
    all_limits,
    applied_kinds,
    is_hot,
    is_survival,
    kind_word,
    regime_kinds,
)
from .style import INK_2, NOTE_SIZE, limit_color, limit_look

LABEL_GAP_PT = 3.0
LABEL_STEP_PT = NOTE_SIZE * 1.4
KIND_LABEL_IN = 0.65
APPLIED_LABEL = "solid: applied in this regime"
NOT_APPLIED_LABEL = "dashed: not applied in this regime"


@dataclass(slots=True, frozen=True)
class DrawnLimit:
    """One limit as drawn.

    Inputs: kind (LimitKind); value_c (float): deg C; applied (bool): the limit applies
        in the regime of the panel; kind_known (bool): the kind comes from the node's
        limits (False when it is taken from the regime alone).
    """

    kind: LimitKind
    value_c: float
    applied: bool
    kind_known: bool = True


def node_limits(
    view: RunView, node_id: str, regime: Regime, cold_c: float | None, hot_c: float | None
) -> list[DrawnLimit]:
    """Every limit of a node to draw in a regime (see the module docstring).

    Inputs: view (RunView); node_id (str); regime (Regime); cold_c, hot_c (float |
        None): the limit cells of the node's row (deg C), used without the graph node.
    Outputs: list[DrawnLimit]: cold survival, cold operating, hot operating, hot
        survival order with the graph node; cold then hot without it.
    """
    graph_node = None
    if view.graph is not None:
        graph_node = next((node for node in view.graph.nodes if node.id == node_id), None)
    if graph_node is not None:
        applied = applied_kinds(graph_node.limits, regime)
        return [
            DrawnLimit(value.kind, k_to_c(value.value_k), value.kind in applied)
            for value in all_limits(graph_node.limits)
        ]
    cold_kind, hot_kind = regime_kinds(regime)
    out: list[DrawnLimit] = []
    if cold_c is not None:
        out.append(DrawnLimit(cold_kind, cold_c, True, False))
    if hot_c is not None:
        out.append(DrawnLimit(hot_kind, hot_c, True, False))
    return out


def limit_gid(limit: DrawnLimit, node: str | None = None) -> str:
    """gid of a drawn limit. Inputs: limit (DrawnLimit); node (str | None). Outputs: str."""
    side = "hot" if is_hot(limit.kind) else "cold"
    gid = f"limit:{side}:{kind_word(limit.kind)}"
    return gid if node is None else f"{gid}:{node}"


def _stack_rank(kind: LimitKind) -> int:
    """Order of two labels at the same height, bottom first: survival on the outer side."""
    return int(is_survival(kind)) if is_hot(kind) else int(not is_survival(kind))


def add_limit_lines(ax: Axes, limits: Sequence[DrawnLimit]) -> list[Line2D]:
    """Draw limits as horizontal lines (``add_kind_labels`` writes their labels).

    Inputs: ax (Axes); limits (Sequence[DrawnLimit]). Outputs: list[Line2D]: the lines.
    """
    lines: list[Line2D] = []
    for limit in limits:
        style, width, alpha = limit_look(limit.applied, False)
        line = ax.axhline(limit.value_c, color=limit_color(is_hot(limit.kind)), linestyle=style,
                          linewidth=width, alpha=alpha, zorder=2, gid=limit_gid(limit))  # fmt: skip
        lines.append(line)
    return lines


def _spread(wanted: Sequence[float], step: float) -> list[float]:
    """Positions at least ``step`` apart, nearest (least squares) to sorted ``wanted``.

    Notes: a cluster of n labels is a stack of pitch ``step`` whose bottom is the mean of
    ``wanted[i] - i * step``; a cluster that meets the one below merges with it.
    """
    blocks: list[list[float]] = []
    for value in wanted:
        blocks.append([value])
        while len(blocks) > 1:
            below, top = blocks[-2], blocks[-1]
            low = sum(v - i * step for i, v in enumerate(below)) / len(below)
            high = sum(v - i * step for i, v in enumerate(top)) / len(top)
            if low + len(below) * step <= high:
                break
            blocks[-2:] = [below + top]
    out: list[float] = []
    for block in blocks:
        bottom = sum(v - i * step for i, v in enumerate(block)) / len(block)
        out += [bottom + i * step for i in range(len(block))]
    return out


def add_kind_labels(ax: Axes, limits: Sequence[DrawnLimit]) -> None:
    """Write the kind label of each limit just right of the axes (see module docstring).

    Notes: a limit whose kind is not known (``kind_known`` False), or whose line is
    outside the y range, gets no label. Uses the current y range and axes height.

    Inputs: ax (Axes); limits (Sequence[DrawnLimit]). Outputs: None.
    """
    low, high = ax.get_ylim()
    fig = ax.get_figure(root=True)
    assert fig is not None
    height_pt = ax.get_position().height * fig.get_figheight() * 72.0
    shown = [
        ((limit.value_c - low) / (high - low) * height_pt, _stack_rank(limit.kind), limit)
        for limit in limits
        if limit.kind_known and min(low, high) <= limit.value_c <= max(low, high)
    ]
    shown.sort(key=lambda item: (item[0], item[1]))
    placed = _spread([y for y, _, _ in shown], LABEL_STEP_PT)
    blend = blended_transform_factory(ax.transAxes, ax.transData)
    for (y, _, limit), at in zip(shown, placed, strict=True):
        word = kind_word(limit.kind)
        side = "hot" if is_hot(limit.kind) else "cold"
        ax.annotate(
            word, (1.0, limit.value_c), xycoords=blend, xytext=(LABEL_GAP_PT, at - y),
            textcoords="offset points", ha="left", va="center", fontsize=NOTE_SIZE,
            color=INK_2, annotation_clip=False, gid=f"limit_label:{side}:{word}",
        )  # fmt: skip


def _proxy_tick(color: str, size: float) -> Line2D:
    """Vertical tick marker for the legend."""
    proxy = line_proxy(color, "None", 0.0, "|", size)
    proxy.set_markeredgewidth(limit_look(True, True)[1])
    return proxy


def _look_proxy(applied: bool, ticks: bool) -> Line2D:
    """Legend line in the applied or not-applied style."""
    style, width, alpha = limit_look(applied, ticks)
    proxy = line_proxy(INK_2, "-", width)
    proxy.set_linestyle(style)
    proxy.set_alpha(alpha)
    return proxy


def limit_legend(
    limits: Sequence[DrawnLimit], ticks: bool
) -> tuple[list[Artist | tuple[Artist, ...]], list[str]]:
    """Legend entries of the limits drawn on a chart.

    Inputs: limits (Sequence[DrawnLimit]): every limit drawn on the chart; ticks (bool):
        the margins chart (tall and short ticks name the kind).
    Outputs: (handles, labels): cold limit, hot limit; with ``ticks`` the survival (tall
        tick) and operating (short tick) entries; then ``APPLIED_LABEL`` and, when one
        is drawn, ``NOT_APPLIED_LABEL``.
    """
    handles: list[Artist | tuple[Artist, ...]] = []
    labels: list[str] = []
    if not limits:
        return handles, labels
    if ticks:
        handles += [_proxy_tick(limit_color(False), 9.0), _proxy_tick(limit_color(True), 9.0),
                    _proxy_tick(INK_2, 13.0), _proxy_tick(INK_2, 6.0)]  # fmt: skip
        labels += ["cold limit", "hot limit", "survival limit (tall tick)",
                   "operating limit (short tick)"]  # fmt: skip
    else:
        width = limit_look(True, False)[1]
        handles += [line_proxy(limit_color(False), "-", width),
                    line_proxy(limit_color(True), "-", width)]  # fmt: skip
        labels += ["cold limit", "hot limit"]
    handles.append(_look_proxy(True, ticks))
    labels.append(APPLIED_LABEL)
    if any(not limit.applied for limit in limits):
        handles.append(_look_proxy(False, ticks))
        labels.append(NOT_APPLIED_LABEL)
    return handles, labels

"""Chart (b): temperature against time from the ``history.csv`` of one case.

``orbit_figure`` builds the chart; it is written to ``<case dir>/charts/`` as
``HISTORY_CHART`` (``history.png``).

Non-obvious behaviour:
    - x: minutes from orbit noon for an ``orbit`` case (the ``t_s`` column, 0 to the
      period); hours from the start for any other kind (a transient with ``history``).
      The kind comes from the summary rows of the case; a case without summary rows is
      drawn in hours.
    - Title: headline ``Temperature over the repeating orbit`` (an ``orbit`` case) or
      ``Temperature over the run`` (any other kind), then the environment; subtitle lines:
      the run identity and the condition tags of the case (``chart_tags.case_tags``: id,
      regime, beta, flux set, schedule, ...), wrapped.
    - One panel per node (``chart_common.panel_nodes``), one temperature line each; the
      panel title is the node label, wrapped to the panel width.
    - Eclipse (``sunlit`` false) as light grey bands under the grid, for every kind.
    - The mode lane (a case with a control scheme): a thin band along the top edge of
      each panel (``MODE_LANE`` of the axes high) where the ``mode`` column holds a mode
      that is not the sunlit default mode of the scheme, one shade per such mode in the
      mode order of the scheme (``style.mode_shade``) and one legend entry
      ``mode <name>`` per mode drawn. It takes the role of the mode bar of the removed
      fixed imaging window, now drawn from the recorded modes, so a case without a
      scheme (a constant schedule) has no lane, as it had no bar. The scheme is the
      ``control`` of the summary rows of the case, its modes and sunlit default those
      of the graph copy (``ControlDef.modes``, ``default_sunlit``); without the graph
      copy, or a scheme it does not hold, there is no lane.
    - A row of the ``mode`` column is the mode of the step that ends at that row, so a
      lane band runs from the time of the row before its first row to the time of its
      last row (``step_spans``); row 0 is not a step and is not read.
    - Limits: every limit of the node (``chart_limits.node_limits``): applied in the
      regime of the case solid, not applied dashed and faded, each with a small kind
      label (``operating`` / ``survival``) just outside the right edge of the axes
      (``chart_limits.add_kind_labels``); the right margin and the gap between columns
      leave room for it (``KIND_LABEL_IN``). Without the graph copy only
      the limit cells of the summary row of the case and node, as applied and without a
      kind label. A case without summary rows has no known regime: no limits. The
      guideline (``GUIDELINE_LABEL``) only in the survival regime.
    - An ``orbit`` case also gets a dotted line at its orbit-mean state
      (``t_orbit_mean_c``).
    - The y range covers every line of a panel (temperature, limits, orbit-mean state,
      guideline), with a larger pad on top for the mode lane.
    - A band edge is the time of the first sample of a run of equal values and the
      time of the first sample after it (step semantics).
    - gids: ``value``, ``mean_state``, ``eclipse``, ``mode:<name>``, and those of
      ``chart_limits.add_limit_lines`` and ``chart_common.add_guideline``.

Classes: Series. Functions: series_of, true_spans, step_spans, lane_modes, orbit_figure.

Satisfies: spec 6 chart (b) (thermal tool redesign).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..inputs.case_schema import CaseKind
from ..types import BoolArray, FloatArray
from .chart_common import (
    GUIDELINE_LABEL,
    RunView,
    add_guideline,
    add_legend,
    case_rows,
    line_proxy,
    panel_nodes,
    patch_proxy,
)
from .chart_limits import (
    APPLIED_LABEL,
    KIND_LABEL_IN,
    NOT_APPLIED_LABEL,
    DrawnLimit,
    add_kind_labels,
    add_limit_lines,
    limit_legend,
    node_limits,
)
from .chart_tags import case_tags
from .limits import Regime
from .style import (
    ECLIPSE_COLOR,
    GUIDE_WIDTH,
    INK_2,
    LABEL_SIZE,
    MODE_LANE,
    PANEL_TITLE_SIZE,
    PANEL_W_IN,
    TEMP_COLOR,
    VALUE_WIDTH,
    Stat,
    axes_width_in,
    chart_title,
    draw_title,
    guideline_style,
    legend_layout,
    mode_shade,
    new_figure,
    panel_axes,
    panel_grid,
    panel_title,
    run_line,
    stat_linestyle,
    title_height_in,
    wrap_text,
)
from .table_rows import History

HISTORY_CHART = "history.png"
ORBIT_HEADLINE = "Temperature over the repeating orbit"
RUN_HEADLINE = "Temperature over the run"
TOP_PAD = 0.12
BOTTOM_PAD = 0.05
TICK_LABELS_IN = 0.45


@dataclass(slots=True, frozen=True)
class Series:
    """A history table as arrays.

    Inputs: t_s (FloatArray, (T,)); sunlit (BoolArray, (T,)); modes (tuple[str, ...]);
        temps_c (FloatArray, (T, N)): columns in ``History.nodes`` order.
    """

    t_s: FloatArray  # np.ndarray[float64, (T,)]
    sunlit: BoolArray  # np.ndarray[bool, (T,)]
    modes: tuple[str, ...]
    temps_c: FloatArray  # np.ndarray[float64, (T, N)]


def series_of(history: History) -> Series:
    """Arrays of a history table. Inputs: history (History). Outputs: Series."""
    rows = history.rows
    t_s = np.array([row.t_s for row in rows], dtype=np.float64)  # np.ndarray[float64, (T,)]
    sunlit = np.array([row.sunlit for row in rows], dtype=np.bool_)  # np.ndarray[bool, (T,)]
    temps = np.array([row.temps_c for row in rows], dtype=np.float64).reshape(
        len(rows), len(history.nodes)
    )  # np.ndarray[float64, (T, N)]
    return Series(t_s, sunlit, tuple(row.mode for row in rows), temps)


def true_spans(x: FloatArray, mask: BoolArray) -> list[tuple[float, float]]:
    """Intervals where ``mask`` is True, with step semantics.

    Inputs: x (FloatArray, (T,)): increasing; mask (BoolArray, (T,)).
    Outputs: list of (start, end); a run that reaches the last sample ends there.
    """
    spans: list[tuple[float, float]] = []
    count = len(mask)
    i = 0
    while i < count:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < count and mask[j + 1]:
            j += 1
        end = x[j + 1] if j + 1 < count else x[j]
        spans.append((float(x[i]), float(end)))
        i = j + 1
    return spans


def step_spans(x: FloatArray, mask: BoolArray) -> list[tuple[float, float]]:
    """Intervals of the steps where ``mask`` is True; row i >= 1 stands for the step
    from ``x[i - 1]`` to ``x[i]``.

    Inputs: x (FloatArray, (T,)): increasing; mask (BoolArray, (T,)): row 0 is not read.
    Outputs: list of (start, end).
    """
    spans: list[tuple[float, float]] = []
    i = 1
    while i < len(mask):
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(mask) and mask[j + 1]:
            j += 1
        spans.append((float(x[i - 1]), float(x[j])))
        i = j + 1
    return spans


def lane_modes(view: RunView, control: str | None) -> tuple[str, ...]:
    """The modes of the lane: the modes of the scheme other than its sunlit default.

    Inputs: view (RunView); control (str | None): the scheme of the case.
    Outputs: tuple[str, ...] in the mode order of the scheme; empty without a scheme,
        without the graph copy or for a scheme the copy does not hold.
    """
    if control is None or view.graph is None:
        return ()
    scheme = view.graph.controls.get(control)
    if scheme is None:
        return ()
    return tuple(mode for mode in scheme.modes() if mode != scheme.default_sunlit)


def _set_ylim(ax: Axes) -> None:
    """Fit the y range to every line of a panel, with room on top.

    Inputs: ax (Axes). Outputs: None.
    Notes: the top pad (``TOP_PAD`` of the data span, about 10 percent of the axes) is
    larger than the mode lane (``MODE_LANE``, 5 percent), so a line at the top of the
    data is not hidden under the lane. The kind labels are outside the axes and need no
    room.
    """
    values = [float(v) for line in ax.lines for v in np.asarray(line.get_ydata(), dtype=float)]
    if not values:
        return
    low, high = min(values), max(values)
    span = max(high - low, 1.0)
    ax.set_ylim(low - BOTTOM_PAD * span, high + TOP_PAD * span)


def _legend_labels(
    orbit: bool, eclipse: bool, modes: Sequence[str], regime: Regime | None, view: RunView
) -> list[str]:
    """The largest set of legend labels the chart can have, for the legend layout."""
    labels = ["temperature", "orbit-mean state" if orbit else "", "cold limit", "hot limit",
              APPLIED_LABEL, NOT_APPLIED_LABEL]  # fmt: skip
    if eclipse:
        labels.append("eclipse")
    labels += [f"mode {mode}" for mode in modes]
    if regime is Regime.SURVIVAL and view.study is not None and view.study.guideline is not None:
        labels.append(GUIDELINE_LABEL)
    return [label for label in labels if label]


def orbit_figure(view: RunView, case_id: str, history: History) -> Figure | None:
    """Figure of the history of one case.

    Inputs: view (RunView); case_id (str); history (History).
    Outputs: Figure | None: not saved; None when no node gets a panel.
    """
    rows = case_rows(view, case_id)
    first = next(iter(rows.values()), None)
    orbit = first is not None and first.kind is CaseKind.ORBIT
    regime = None if first is None else first.regime
    data = series_of(history)
    x = data.t_s / (60.0 if orbit else 3600.0)  # np.ndarray[float64, (T,)]
    eclipse = true_spans(x, ~data.sunlit)
    lane: list[tuple[str, str, list[tuple[float, float]]]] = []
    for mode in lane_modes(view, None if first is None else first.control):
        mask = np.array([m == mode for m in data.modes], dtype=np.bool_)  # (T,)
        spans = step_spans(x, mask)
        if spans:
            lane.append((mode, mode_shade(len(lane)), spans))
    column = {node: index for index, node in enumerate(history.nodes)}
    panels = panel_nodes(view, history.nodes)
    if not panels:
        return None
    n_rows, n_cols = panel_grid(len(panels))
    width = PANEL_W_IN * n_cols + KIND_LABEL_IN
    gap_in = KIND_LABEL_IN + TICK_LABELS_IN
    axes_w_in = axes_width_in(width, n_cols, right_in=KIND_LABEL_IN, gap_in=gap_in)
    environment = "" if first is None else first.environment
    lines = [run_line(view.graph_name, view.cases_name), case_tags(view, case_id)]
    title = chart_title(ORBIT_HEADLINE if orbit else RUN_HEADLINE, environment, lines, width)
    first_row = max(len(wrap_text(p.label, axes_w_in, PANEL_TITLE_SIZE)) for p in panels[:n_cols])
    legend = _legend_labels(orbit, bool(eclipse), [m for m, _, _ in lane], regime, view)
    columns, legend_h_in = legend_layout(legend, width)
    fig = new_figure(n_rows, n_cols, width_in=width, title_h_in=title_height_in(title, first_row),
                     legend_h_in=legend_h_in, right_in=KIND_LABEL_IN, gap_in=gap_in)  # fmt: skip
    guideline = False
    mean_state = False
    drawn: list[DrawnLimit] = []
    for index, (ax, panel) in enumerate(
        zip(panel_axes(fig, n_rows, n_cols, len(panels)), panels, strict=True)
    ):
        for start, end in eclipse:
            ax.axvspan(start, end, color=ECLIPSE_COLOR, linewidth=0.0, zorder=0, gid="eclipse")
        for mode, shade, spans in lane:
            for start, end in spans:
                ax.axvspan(start, end, ymin=1.0 - MODE_LANE, ymax=1.0, color=shade,
                           linewidth=0.0, zorder=1, gid=f"mode:{mode}")  # fmt: skip
        ax.plot(
            x, data.temps_c[:, column[panel.id]], color=TEMP_COLOR,
            linestyle=stat_linestyle(Stat.VALUE), linewidth=VALUE_WIDTH, zorder=3, gid="value",
        )  # fmt: skip
        row = rows.get(panel.id)
        limits: list[DrawnLimit] = []
        if row is not None:
            limits = node_limits(view, panel.id, row.regime, row.limit_cold_c, row.limit_hot_c)
        add_limit_lines(ax, limits)
        drawn += limits
        if orbit and row is not None and row.t_orbit_mean_c is not None:
            ax.axhline(
                row.t_orbit_mean_c, color=TEMP_COLOR, linewidth=VALUE_WIDTH,
                linestyle=stat_linestyle(Stat.MEAN_STATE), gid="mean_state",
            )  # fmt: skip
            mean_state = True
        if regime is not None:
            guideline = add_guideline(ax, view.study, regime, False) or guideline
        _set_ylim(ax)
        ax.set_xlim(float(x[0]), float(x[-1]))
        add_kind_labels(ax, limits)
        panel_title(ax, panel.label, axes_w_in)
        if index % n_cols == 0:
            ax.set_ylabel("deg C", fontsize=LABEL_SIZE, color=INK_2)
        ax.set_xlabel("minutes from orbit noon" if orbit else "hours from start",
                      fontsize=LABEL_SIZE, color=INK_2)  # fmt: skip
    draw_title(fig, title)
    handles: list[Artist | tuple[Artist, ...]] = [line_proxy(TEMP_COLOR, "-", VALUE_WIDTH)]
    labels = ["temperature"]
    if mean_state:
        handles.append(line_proxy(TEMP_COLOR, stat_linestyle(Stat.MEAN_STATE), VALUE_WIDTH))
        labels.append("orbit-mean state")
    limit_handles, limit_labels = limit_legend(drawn, False)
    handles += limit_handles
    labels += limit_labels
    if eclipse:
        handles.append(patch_proxy(ECLIPSE_COLOR))
        labels.append("eclipse")
    for mode, shade, _ in lane:
        handles.append(patch_proxy(shade))
        labels.append(f"mode {mode}")
    if guideline:
        color, style = guideline_style()
        handles.append(line_proxy(color, style, GUIDE_WIDTH))
        labels.append(GUIDELINE_LABEL)
    add_legend(fig, handles, labels, columns)
    return fig

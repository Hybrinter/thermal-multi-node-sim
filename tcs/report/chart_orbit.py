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
      the run identity, the case line, and the regime with the limits that apply in it.
    - One panel per node (``chart_common.panel_nodes``), one temperature line each; the
      panel title is the node label, wrapped to the panel width.
    - Eclipse (``sunlit`` false) as light grey bands under the grid, for every kind.
    - The mode bar: a dark bar along the top edge of each panel where the ``mode`` column
      equals the ``on_mode`` of the case's schedule (the ``schedule`` of its summary row).
      Only a ``noon_window`` schedule of the study copy has one; without the study copy
      there is no bar.
    - Limits: every limit of the node (``chart_limits.node_limits``): applied in the
      regime of the case solid, not applied dashed and faded, each with a small kind
      label (``operating`` / ``survival``) just outside the right edge of the axes
      (``chart_limits.add_kind_labels``); the right margin and the gap between columns
      leave room for it (``KIND_LABEL_IN``). Without the graph copy only
      the limit cells of the summary row of the case and node, as applied and without a
      kind label. A case without summary rows has no known regime: no limits, no regime
      line. The guideline only in the survival regime.
    - An ``orbit`` case also gets a dotted line at its orbit-mean state
      (``t_orbit_mean_c``).
    - The y range covers every line of a panel (temperature, limits, orbit-mean state,
      guideline), with a larger pad on top for the mode bar.
    - A band edge is the time of the first sample of a run of equal values and the
      time of the first sample after it (step semantics).
    - gids: ``value``, ``mean_state``, ``eclipse``, ``mode``, and those of
      ``chart_limits.add_limit_lines`` and ``chart_common.add_guideline``.

Classes: Series. Functions: series_of, true_spans, orbit_figure.

Satisfies: spec 6 chart (b) (thermal tool redesign).
"""

from dataclasses import dataclass

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..inputs.case_schema import CaseKind
from ..inputs.study_schema import ScheduleKind, Study
from ..types import BoolArray, FloatArray
from .chart_common import (
    RunView,
    add_guideline,
    add_legend,
    case_line,
    case_rows,
    line_proxy,
    panel_nodes,
    patch_proxy,
    regime_sentence,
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
from .limits import Regime
from .style import (
    ECLIPSE_COLOR,
    GUIDE_WIDTH,
    INK_2,
    LABEL_SIZE,
    MODE_COLOR,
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


def _on_mode(study: Study | None, schedule_id: str | None) -> str | None:
    """``on_mode`` of a noon-window schedule of the study copy, else None."""
    if study is None or schedule_id is None:
        return None
    schedule = study.schedules.get(schedule_id)
    if schedule is None or schedule.kind is not ScheduleKind.NOON_WINDOW:
        return None
    return schedule.on_mode


def _set_ylim(ax: Axes) -> None:
    """Fit the y range to every line of a panel, with room for the mode bar.

    Inputs: ax (Axes). Outputs: None.
    Notes: the top pad (``TOP_PAD`` of the data span, about 10 percent of the axes) is
    larger than the mode bar (5 percent), so a line at the top of the data is not hidden
    under the bar. The kind labels are outside the axes and need no room.
    """
    values = [float(v) for line in ax.lines for v in np.asarray(line.get_ydata(), dtype=float)]
    if not values:
        return
    low, high = min(values), max(values)
    span = max(high - low, 1.0)
    ax.set_ylim(low - BOTTOM_PAD * span, high + TOP_PAD * span)


def _legend_labels(
    orbit: bool, eclipse: bool, on_mode: str | None, regime: Regime | None, view: RunView
) -> list[str]:
    """The largest set of legend labels the chart can have, for the legend layout."""
    labels = ["temperature", "orbit-mean state" if orbit else "", "cold limit", "hot limit",
              APPLIED_LABEL, NOT_APPLIED_LABEL]  # fmt: skip
    if eclipse:
        labels.append("eclipse")
    if on_mode is not None:
        labels.append(f"mode {on_mode}")
    if regime is Regime.SURVIVAL and view.study is not None and view.study.guideline is not None:
        labels.append("provider guideline")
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
    on_mode = _on_mode(view.study, None if first is None else first.schedule)
    data = series_of(history)
    x = data.t_s / (60.0 if orbit else 3600.0)  # np.ndarray[float64, (T,)]
    eclipse = true_spans(x, ~data.sunlit)
    imaging: list[tuple[float, float]] = []
    if on_mode is not None:
        mask = np.array([mode == on_mode for mode in data.modes], dtype=np.bool_)  # (T,)
        imaging = true_spans(x, mask)
    column = {node: index for index, node in enumerate(history.nodes)}
    panels = panel_nodes(view, history.nodes)
    if not panels:
        return None
    n_rows, n_cols = panel_grid(len(panels))
    width = PANEL_W_IN * n_cols + KIND_LABEL_IN
    gap_in = KIND_LABEL_IN + TICK_LABELS_IN
    axes_w_in = axes_width_in(width, n_cols, right_in=KIND_LABEL_IN, gap_in=gap_in)
    environment = "" if first is None else first.environment
    lines = [run_line(view.graph_name, view.cases_name), case_line(view, case_id)]
    if regime is not None:
        lines.append(regime_sentence(regime))
    title = chart_title(ORBIT_HEADLINE if orbit else RUN_HEADLINE, environment, lines, width)
    first_row = max(len(wrap_text(p.label, axes_w_in, PANEL_TITLE_SIZE)) for p in panels[:n_cols])
    legend = _legend_labels(orbit, bool(eclipse), on_mode if imaging else None, regime, view)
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
        for start, end in imaging:
            ax.axvspan(start, end, ymin=0.95, ymax=1.0, color=MODE_COLOR, linewidth=0.0, gid="mode")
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
    if imaging:
        handles.append(patch_proxy(MODE_COLOR))
        labels.append(f"mode {on_mode}")
    if guideline:
        color, style = guideline_style()
        handles.append(line_proxy(color, style, GUIDE_WIDTH))
        labels.append("provider guideline")
    add_legend(fig, handles, labels, columns)
    return fig

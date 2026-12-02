"""Chart (c): per-orbit peaks against orbit number from the ``peaks.csv`` of a transient.

``settle_figure`` builds the chart; it is written to ``<case dir>/charts/`` as
``PEAKS_CHART`` (``peaks.png``).

Non-obvious behaviour:
    - Title: headline ``Per-orbit temperature peaks``, then the environment; subtitle
      lines: the run identity and the condition tags of the case
      (``chart_tags.case_tags``). No limit lines.
    - One panel per node (``chart_common.panel_nodes``): the largest (solid) and the
      smallest (dashed) temperature of each orbit, with a mark per orbit. The panel
      title is the node label, wrapped to the panel width.
    - A node of an ``until_settled`` run (``d_max_k``, ``d_min_k`` filled) also gets:
      the two reference peaks as horizontal lines, each ``t_*_c - d_*_k`` of the last
      orbit (the reference is the same for every orbit); a band of plus and minus the
      settle tolerance around each, when the tolerance is known (the configuration copy);
      a vertical mark at the settling orbit of the node (``settle_orbit``).
    - A set-duration run (no distances) gets the peaks only.
    - gids: ``peak:max``, ``peak:min``, ``reference:max``, ``reference:min``,
      ``tolerance:max``, ``tolerance:min``, ``settle``.

Functions: settle_orbit, settle_figure.

Satisfies: spec 3.3, 6 chart (c) (thermal tool redesign).
"""

from collections.abc import Sequence

from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .chart_common import (
    RunView,
    add_legend,
    case_rows,
    line_proxy,
    panel_nodes,
    patch_proxy,
)
from .chart_tags import case_tags
from .style import (
    GUIDE_WIDTH,
    INK_2,
    LABEL_SIZE,
    PANEL_TITLE_SIZE,
    PANEL_W_IN,
    REFERENCE_COLOR,
    TEMP_COLOR,
    TOLERANCE_COLOR,
    VALUE_WIDTH,
    LineStyle,
    Stat,
    axes_width_in,
    chart_title,
    draw_title,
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
from .table_rows import PeakRow

PEAKS_CHART = "peaks.png"
HEADLINE = "Per-orbit temperature peaks"
SETTLE_STYLE: LineStyle = "-."


def settle_orbit(rows: Sequence[PeakRow]) -> int | None:
    """Settling orbit of one node: the first orbit from which ``settled`` stays true.

    Inputs: rows (Sequence[PeakRow]): the rows of one node, any order.
    Outputs: int | None: None when the last orbit is not settled or the run has no
        reference (``settled`` empty).
    """
    ordered = sorted(rows, key=lambda row: row.orbit)
    entry: int | None = None
    for row in reversed(ordered):
        if row.settled is not True:
            break
        entry = row.orbit
    return entry


def _references(rows: Sequence[PeakRow]) -> tuple[float, float] | None:
    """Reference peaks (largest, smallest) of one node, or None without distances."""
    last = max(rows, key=lambda row: row.orbit)
    if last.d_max_k is None or last.d_min_k is None:
        return None
    return last.t_max_c - last.d_max_k, last.t_min_c - last.d_min_k


def _draw_reference(ax: Axes, refs: tuple[float, float], tol_k: float | None) -> None:
    """Reference lines and tolerance bands of one node.

    Inputs: ax (Axes); refs (tuple[float, float]): largest, smallest reference peak,
        deg C; tol_k (float | None): settle tolerance, K. Outputs: None.
    """
    for name, value in (("max", refs[0]), ("min", refs[1])):
        ax.axhline(value, color=REFERENCE_COLOR, linewidth=0.8, linestyle="-",
                   zorder=2, gid=f"reference:{name}")  # fmt: skip
        if tol_k is not None:
            ax.axhspan(value - tol_k, value + tol_k, color=TOLERANCE_COLOR, linewidth=0.0,
                       zorder=1, gid=f"tolerance:{name}")  # fmt: skip


def settle_figure(view: RunView, case_id: str, peaks: Sequence[PeakRow]) -> Figure | None:
    """Figure of the per-orbit peaks of one transient.

    Inputs: view (RunView); case_id (str); peaks (Sequence[PeakRow]): its ``peaks.csv``.
    Outputs: Figure | None: not saved; None when no node gets a panel.
    """
    by_node: dict[str, list[PeakRow]] = {}
    for row in peaks:
        by_node.setdefault(row.node, []).append(row)
    panels = panel_nodes(view, list(by_node))
    if not panels:
        return None
    n_rows, n_cols = panel_grid(len(panels))
    width = PANEL_W_IN * n_cols
    axes_w_in = axes_width_in(width, n_cols)
    first = next(iter(case_rows(view, case_id).values()), None)
    environment = "" if first is None else first.environment
    lines = [run_line(view.graph_name, view.cases_name), case_tags(view, case_id)]
    title = chart_title(HEADLINE, environment, lines, width)
    first_row = max(len(wrap_text(p.label, axes_w_in, PANEL_TITLE_SIZE)) for p in panels[:n_cols])
    tolerance = f"settle tolerance +-{view.settle_tol_k:g} K" if view.settle_tol_k else ""
    columns, legend_h_in = legend_layout(
        ["largest per orbit", "smallest per orbit", "reference peak", tolerance,
         "settling orbit"], width,
    )  # fmt: skip
    fig = new_figure(n_rows, n_cols, width_in=width, title_h_in=title_height_in(title, first_row),
                     legend_h_in=legend_h_in)  # fmt: skip
    referenced = False
    settled = False
    for index, (ax, panel) in enumerate(
        zip(panel_axes(fig, n_rows, n_cols, len(panels)), panels, strict=True)
    ):
        mine = sorted(by_node[panel.id], key=lambda row: row.orbit)
        orbits = [row.orbit for row in mine]
        for name, stat, values in (
            ("max", Stat.MAX, [row.t_max_c for row in mine]),
            ("min", Stat.MIN, [row.t_min_c for row in mine]),
        ):
            ax.plot(orbits, values, color=TEMP_COLOR, linestyle=stat_linestyle(stat),
                    linewidth=VALUE_WIDTH, marker="o", markersize=2.5, zorder=3,
                    gid=f"peak:{name}")  # fmt: skip
        refs = _references(mine)
        if refs is not None:
            referenced = True
            _draw_reference(ax, refs, view.settle_tol_k)
            entry = settle_orbit(mine)
            if entry is not None:
                settled = True
                ax.axvline(entry, color=REFERENCE_COLOR, linestyle=SETTLE_STYLE,
                           linewidth=VALUE_WIDTH, zorder=2, gid="settle")  # fmt: skip
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        panel_title(ax, panel.label, axes_w_in)
        if index % n_cols == 0:
            ax.set_ylabel("deg C", fontsize=LABEL_SIZE, color=INK_2)
        ax.set_xlabel("orbit", fontsize=LABEL_SIZE, color=INK_2)
    draw_title(fig, title)
    handles: list[Artist | tuple[Artist, ...]] = [
        line_proxy(TEMP_COLOR, stat_linestyle(Stat.MAX), VALUE_WIDTH, "o", 2.5),
        line_proxy(TEMP_COLOR, stat_linestyle(Stat.MIN), VALUE_WIDTH, "o", 2.5),
    ]
    labels = ["largest per orbit", "smallest per orbit"]
    if referenced:
        handles.append(line_proxy(REFERENCE_COLOR, "-", GUIDE_WIDTH))
        labels.append("reference peak")
        if view.settle_tol_k is not None:
            handles.append(patch_proxy(TOLERANCE_COLOR))
            labels.append(f"settle tolerance +-{view.settle_tol_k:g} K")
    if settled:
        handles.append(line_proxy(REFERENCE_COLOR, SETTLE_STYLE, VALUE_WIDTH))
        labels.append("settling orbit")
    add_legend(fig, handles, labels, columns)
    return fig

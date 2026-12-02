"""Chart (a): bounds and repeating-orbit range against the limits, one file per environment.

``margins_figure`` builds the chart of one environment from its rows of ``margins.csv``;
``margins_chart_name`` gives its file name ``margins_<environment>.png`` (written into
``tables.run_charts_dir``).

Non-obvious behaviour:
    - One panel per regime that has rows, ``operating`` above ``survival``; a regime
      without rows gets no panel. Each panel title is the condition tag line of the panel
      (``chart_tags.panel_tags``: the regime word, then the betas and flux sets of the
      orbit cases behind the repeating-orbit ranges). Temperature is on the x axis and the
      nodes on the y axis, one row for every node of the regime's rows (with or without
      limits; ``chart_common.panel_nodes`` with ``every``), graph-file order first.
    - At each node: the repeating-orbit range (``peak_min_c`` to ``peak_max_c``) as a
      bar; the hot bound as a right-pointing mark and the cold bound as a left-pointing
      mark; every limit of the node as a vertical tick (``chart_limits.node_limits``):
      tall for a survival limit, short for an operating limit, solid when it applies in
      the regime, dashed and faded when not. An element whose cell is empty is not drawn.
    - Sizes are physical: the bar thickness and the tick half-heights (``TALL_HALF_IN``,
      ``SHORT_HALF_IN``) are in inches, so a tick of one kind has the same length in every
      row and chart whatever the row height; bar, marks and ticks are centred in the row.
      Ticks are drawn above the bound marks (applied above not applied).
    - The guideline (``GUIDELINE_LABEL``) is drawn across the survival panel only.
    - Long labels are wrapped (``LABEL_CHARS`` per line), the row height grows with the
      lines of the longest label, and the left margin is set from the rendered width of
      the labels, so no label is clipped.
    - Legend in columns of two: range and bounds, cold and hot limit, survival (tall
      tick) and operating (short tick), active (solid) and inactive (dashed), then the
      guideline when drawn. The figure is widened when the legend needs it.
    - The x range covers every bar, mark, tick and guideline line with padding.
    - gids: ``range:<node>``, ``bound:hot:<node>``, ``bound:cold:<node>``,
      ``limit:<cold|hot>:<survival|operating>:<node>``, ``guideline:<min|max>``,
      ``panel_title`` (the regime text above each panel).
    - Returns None when no node of the environment is to be drawn.

Functions: margins_chart_name, margins_figure.

Satisfies: spec 3.4, 6 chart (a) (thermal tool redesign).
"""

import textwrap
from collections.abc import Sequence

from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.transforms import blended_transform_factory

from ..types import k_to_c
from .chart_common import (
    GUIDELINE_LABEL,
    PanelNode,
    RunView,
    add_guideline,
    add_legend,
    line_proxy,
    panel_nodes,
    patch_proxy,
)
from .chart_limits import DrawnLimit, limit_gid, limit_legend, node_limits
from .chart_tags import panel_tags
from .limits import Regime, is_hot, is_survival
from .style import (
    BOUND_COLOR,
    GUIDE_WIDTH,
    INK_2,
    LABEL_SIZE,
    LEFT_IN,
    PANEL_TITLE_SIZE,
    RANGE_COLOR,
    SURFACE,
    chart_title,
    draw_title,
    guideline_style,
    legend_height_in,
    limit_color,
    limit_look,
    new_figure,
    run_line,
    style_axes,
    text_width_in,
    title_height_in,
    wrap_text,
)
from .table_rows import MarginRow

HEADLINE = "Temperature range vs. limits"
WIDTH_IN = 8.0
MIN_PLOT_IN = 4.5
ROW_H_IN = 0.34
LABEL_LINE_IN = LABEL_SIZE * 1.2 / 72.0
LABEL_CHARS = 40
BAR_IN = 0.1
TALL_HALF_IN = 0.136
SHORT_HALF_IN = 0.085
GAP_IN = 0.95
MARK_SIZE = 7.0
LEGEND_MARK_SIZE = 5.5


def margins_chart_name(environment: str) -> str:
    """File name of a margins chart. Inputs: environment (str). Outputs: str."""
    return f"margins_{environment}.png"


def _label(text: str) -> str:
    """A node label wrapped to ``LABEL_CHARS`` per line."""
    return "\n".join(textwrap.wrap(text, LABEL_CHARS) or [text])


def _draw_node(
    ax: Axes, y: float, node: str, row: MarginRow, limits: Sequence[DrawnLimit], row_h_in: float
) -> list[float]:
    """Draw the range, the bounds and the limits of one node at height ``y``.

    Inputs: ax (Axes); y (float); node (str); row (MarginRow); limits
        (Sequence[DrawnLimit]); row_h_in (float): height of one row, inch.
    Outputs: list[float]: every x value drawn (deg C).
    """
    xs: list[float] = []
    if row.peak_min_c is not None and row.peak_max_c is not None:
        bar = ax.barh(
            y, row.peak_max_c - row.peak_min_c, left=row.peak_min_c, height=BAR_IN / row_h_in,
            color=RANGE_COLOR, linewidth=0.0, zorder=2,
        )  # fmt: skip
        bar.patches[0].set_gid(f"range:{node}")
        xs += [row.peak_min_c, row.peak_max_c]
    for limit in limits:
        half = (TALL_HALF_IN if is_survival(limit.kind) else SHORT_HALF_IN) / row_h_in
        style, width, alpha = limit_look(limit.applied, True)
        ax.plot(
            [limit.value_c, limit.value_c], [y - half, y + half],
            color=limit_color(is_hot(limit.kind)), linestyle=style, linewidth=width,
            alpha=alpha, solid_capstyle="butt", dash_capstyle="butt",
            zorder=5 if limit.applied else 4.5,
            gid=limit_gid(limit, node),
        )  # fmt: skip
        xs.append(limit.value_c)
    marks = (("cold", row.bound_cold_c, "<"), ("hot", row.bound_hot_c, ">"))
    for name, value, marker in marks:
        if value is not None:
            ax.plot(
                [value], [y], linestyle="None", marker=marker, markersize=MARK_SIZE,
                color=BOUND_COLOR, markeredgecolor=SURFACE, markeredgewidth=0.6, zorder=4,
                gid=f"bound:{name}:{node}",
            )  # fmt: skip
            xs.append(value)
    return xs


def _draw_panel(
    ax: Axes,
    view: RunView,
    regime: Regime,
    nodes: Sequence[PanelNode],
    rows: dict[str, MarginRow],
    row_h_in: float,
) -> tuple[bool, list[DrawnLimit]]:
    """Draw one regime panel.

    Inputs: ax (Axes); view (RunView); regime (Regime); nodes (Sequence[PanelNode]):
        in drawing order; rows (dict[str, MarginRow]): by node; row_h_in (float).
    Outputs: (guideline drawn, every limit drawn).
    """
    style_axes(ax, "x")
    drawn: list[DrawnLimit] = []
    xs: list[float] = []
    for index, node in enumerate(nodes):
        row = rows[node.id]
        limits = node_limits(view, node.id, regime, row.limit_cold_c, row.limit_hot_c)
        drawn += limits
        xs += _draw_node(ax, float(index), node.id, row, limits, row_h_in)
    ax.set_yticks(range(len(nodes)), [_label(node.label) for node in nodes],
                  fontsize=LABEL_SIZE, color=INK_2)  # fmt: skip
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(len(nodes) - 0.5, -0.5)
    ax.set_xlabel("deg C", fontsize=LABEL_SIZE, color=INK_2)
    guideline = add_guideline(ax, view.study, regime, True)
    if guideline and view.study is not None and view.study.guideline is not None:
        xs += [k_to_c(view.study.guideline.min_k), k_to_c(view.study.guideline.max_k)]
    if xs:
        low, high = min(xs), max(xs)
        pad = 0.04 * max(high - low, 1.0) + 1.0
        ax.set_xlim(low - pad, high + pad)
    return guideline, drawn


def _panel_title(fig: Figure, ax: Axes, text: str, axes_h_in: float) -> None:
    """Regime text above a panel, left-aligned at the left figure margin."""
    width = fig.get_figwidth() - 2.0 * LEFT_IN
    blend = blended_transform_factory(fig.transFigure, ax.transAxes)
    ax.text(LEFT_IN / fig.get_figwidth(), 1.0 + 0.08 / axes_h_in,
            "\n".join(wrap_text(text, width, PANEL_TITLE_SIZE)), transform=blend, ha="left",
            va="bottom", fontsize=PANEL_TITLE_SIZE, color=INK_2, gid="panel_title")  # fmt: skip


def margins_figure(view: RunView, environment: str, rows: Sequence[MarginRow]) -> Figure | None:
    """Figure of the margins of one environment.

    Inputs: view (RunView); environment (str); rows (Sequence[MarginRow]): the rows of
        ``margins.csv`` of that environment (other rows are ignored).
    Outputs: Figure | None: not saved; None when no node is to be drawn.
    """
    panels: list[tuple[Regime, list[PanelNode], dict[str, MarginRow]]] = []
    for regime in (Regime.OPERATING, Regime.SURVIVAL):
        mine = {r.node: r for r in rows if r.environment == environment and r.regime is regime}
        nodes = panel_nodes(view, list(mine), every=True)
        if nodes:
            panels.append((regime, nodes, mine))
    if not panels:
        return None
    lines = max(_label(node.label).count("\n") + 1 for _, nodes, _ in panels for node in nodes)
    row_h_in = max(ROW_H_IN, lines * LABEL_LINE_IN + 0.12)
    counts = [len(nodes) for _, nodes, _ in panels]
    mean_h_in = row_h_in * sum(counts) / len(counts)
    # new_figure's panel height includes the gaps; add them so that a row is row_h_in tall
    slot_h_in = mean_h_in + GAP_IN * (1.0 - 1.0 / len(panels))
    title = chart_title(HEADLINE, environment, [run_line(view.graph_name, view.cases_name)],
                        WIDTH_IN)  # fmt: skip
    fig = new_figure(
        len(panels), 1, width_in=WIDTH_IN, panel_h_in=slot_h_in, hspace=GAP_IN / mean_h_in,
        title_h_in=title_height_in(title, 1), legend_h_in=legend_height_in(2),
    )  # fmt: skip
    grid = fig.add_gridspec(len(panels), 1, height_ratios=counts)
    guideline = False
    drawn: list[DrawnLimit] = []
    axes: list[Axes] = []
    for index, (regime, nodes, mine) in enumerate(panels):
        ax = fig.add_subplot(grid[index, 0])
        found, limits = _draw_panel(ax, view, regime, nodes, mine, row_h_in)
        guideline = found or guideline
        drawn += limits
        axes.append(ax)
    handles, labels, columns = _legend_entries(drawn, guideline)
    add_legend(fig, handles, labels, columns)
    legend_in = fig.legends[0].get_window_extent().width / fig.dpi
    labels_in = text_width_in(fig, [t for ax in axes for t in ax.get_yticklabels()])
    left_in = LEFT_IN + labels_in + 0.1
    fig.set_figwidth(max(WIDTH_IN, left_in + MIN_PLOT_IN, legend_in + 2.0 * LEFT_IN))
    fig.subplots_adjust(left=left_in / fig.get_figwidth())
    for ax, (regime, nodes, _) in zip(axes, panels, strict=True):
        _panel_title(fig, ax, panel_tags(view, environment, regime), row_h_in * len(nodes))
    draw_title(fig, title)
    return fig


def _legend_entries(
    drawn: Sequence[DrawnLimit], guideline: bool
) -> tuple[list[Artist | tuple[Artist, ...]], list[str], int]:
    """Legend entries in groups of two, one group per column (a blank pads a group).

    Inputs: drawn (Sequence[DrawnLimit]); guideline (bool).
    Outputs: (handles, labels, columns): in the column-major order of the legend.
    """
    limit_handles, limit_labels = limit_legend(drawn, True)
    entries: list[tuple[Artist | tuple[Artist, ...], str]] = [
        (patch_proxy(RANGE_COLOR), "repeating-orbit range"),
        ((line_proxy(BOUND_COLOR, "None", 0.0, "<", LEGEND_MARK_SIZE),
          line_proxy(BOUND_COLOR, "None", 0.0, ">", LEGEND_MARK_SIZE)), "cold / hot bound"),
        *zip(limit_handles, limit_labels, strict=True),
    ]  # fmt: skip
    groups = [entries[i : i + 2] for i in range(0, len(entries), 2)]
    if guideline:
        color, style = guideline_style()
        groups.append([(line_proxy(color, style, GUIDE_WIDTH), GUIDELINE_LABEL)])
    handles: list[Artist | tuple[Artist, ...]] = []
    labels: list[str] = []
    for group in groups:
        group += [(line_proxy(SURFACE, "None", 0.0), "")] * (2 - len(group))
        handles += [handle for handle, _ in group]
        labels += [label for _, label in group]
    return handles, labels, len(groups)

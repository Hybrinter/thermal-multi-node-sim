"""Shared look of every chart (spec 6): colours by role, line styles, sizes, titles, saving.

Non-obvious behaviour:
    - Charts are drawn on ``matplotlib.figure.Figure`` objects with an Agg canvas, never
      through ``pyplot``: no global figure registry, nothing to leak, and a figure is
      freed when the last reference goes. ``matplotlib.use("Agg")`` is still called so a
      caller that does import ``pyplot`` gets the non-interactive backend.
    - ``save_figure`` removes the ``Software`` entry from the PNG metadata (it carries the
      matplotlib version); Agg writes no creation time. Same figure, same bytes.
    - Palette (checked for colour-vision deficiency as a set): primary ink for headlines
      and data, secondary ink for every other text and for the mode bar and the
      repeating-orbit range. The mode lane of a history chart takes its shades from
      ``MODE_SHADES`` (secondary ink, primary ink, the light axis grey: greys only, so
      they stay apart from the limit colours and above the lighter eclipse band), one
      per mode drawn in the order of the scheme (``mode_shade``); a band is
      ``MODE_LANE`` of the axes high. Temperature data is always neutral (temperature line and
      bound marks primary ink, range bar secondary ink); colour is kept for the limits,
      hot red and cold blue, and for the settling reference (green, with a light wash of
      the same hue as its tolerance band). The guideline (legend ``Aegis guidelines``)
      is grey dash-dot.
    - Limits (``limit_look``): a limit applied in the regime is solid in full colour; a
      limit of the node that is not applied is dashed, thinner and faded. Margins ticks
      are heavier than history lines; the tick dash is short so that a short operating
      tick still shows at least three dashes.
    - Value lines: largest temperature solid, smallest dashed, orbit-mean state dotted.
    - Titles (``chart_title``, ``draw_title``): a headline in primary ink and subtitle
      lines in secondary ink, both left-aligned at the left figure margin. Every line is
      wrapped to the figure width; ``title_height_in`` gives the room to reserve above
      the panels for the wrapped lines. The headline is the figure's ``suptitle`` (gid
      ``headline``); the subtitle is a figure text with gid ``subtitle``.
    - Layout: fixed margins (no ``tight_layout``); the title and legend heights are
      computed from their line counts, and a chart may move its left margin after
      measuring its labels (``text_width_in``). A chart can ask for a right margin and a
      gap between columns in inches (room for labels beside an axes).
    - Every artist a test needs to find carries a ``gid``; the gids are listed in each
      chart module.

Classes: Stat, ChartTitle. Functions: stat_linestyle, mode_shade, limit_color, limit_look,
guideline_style, panel_grid, default_left, axes_width_in, new_figure, style_axes,
panel_axes, wrap_text, panel_title, run_line, chart_title, title_height_in, draw_title,
legend_layout, legend_height_in, text_width_in, save_figure.

Satisfies: spec 6 charts (thermal tool redesign).
"""

import enum
import math
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text

matplotlib.use("Agg")

LineStyle = Literal["-", "--", "-.", ":"]
DashStyle = tuple[float, tuple[float, float]]

DPI = 150
PANEL_W_IN = 4.2
PANEL_H_IN = 2.9
TITLE_H_IN = 0.8
LEGEND_H_IN = 0.5
MAX_COLUMNS = 3
LEFT_IN = 0.15
RIGHT = 0.98
WSPACE = 0.25
Y_ROOM_IN = 0.7

INK = "#191919"
INK_2 = "#666666"
SURFACE = "#ffffff"
TEMP_COLOR = INK
BOUND_COLOR = INK
RANGE_COLOR = INK_2
HOT_COLOR = "#ec4647"
COLD_COLOR = "#257de0"
REFERENCE_COLOR = "#00b894"
TOLERANCE_COLOR = "#bfede4"
GUIDELINE_COLOR = "#8c8c8c"
ECLIPSE_COLOR = "#eeeeee"
MODE_COLOR = INK_2
GRID_COLOR = "#e7e7e7"
AXIS_COLOR = "#c2c2c2"
MODE_SHADES: tuple[str, ...] = (MODE_COLOR, INK, AXIS_COLOR)
MODE_LANE = 0.05

LIMIT_WIDTH = 1.4
FADED_WIDTH = 1.0
TICK_WIDTH = 2.0
FADED_TICK_WIDTH = 1.3
FADED_ALPHA = 0.65
DASH: DashStyle = (0.0, (4.0, 2.5))
TICK_DASH: DashStyle = (0.0, (1.5, 1.0))
VALUE_WIDTH = 1.3
GUIDE_WIDTH = 1.0
GRID_WIDTH = 0.6

HEADLINE_SIZE = 11.0
SUBTITLE_SIZE = 8.5
PANEL_TITLE_SIZE = 8.5
LABEL_SIZE = 8.0
NOTE_SIZE = 6.5
LINE_SPACING = 1.3
CHAR_EM = 0.58
TITLE_TOP_IN = 0.12
TITLE_GAP_IN = 0.14


class Stat(enum.Enum):
    """Which value a line shows; selects its line style."""

    MAX = "MAX"
    MIN = "MIN"
    MEAN_STATE = "MEAN_STATE"
    VALUE = "VALUE"


@dataclass(slots=True, frozen=True)
class ChartTitle:
    """Wrapped title lines. Inputs: headline, subtitle (tuple[str, ...]): one item per line."""

    headline: tuple[str, ...]
    subtitle: tuple[str, ...]


def stat_linestyle(stat: Stat) -> LineStyle:
    """Line style of a value line.

    Inputs: stat (Stat). Outputs: LineStyle: ``-`` for the largest temperature and a
        plain history value, ``--`` for the smallest, ``:`` for the orbit-mean state.
    """
    if stat is Stat.MIN:
        return "--"
    if stat is Stat.MEAN_STATE:
        return ":"
    return "-"


def mode_shade(index: int) -> str:
    """Shade of the mode lane for the index-th mode drawn (0-based), repeating after
    ``MODE_SHADES``. Inputs: index (int). Outputs: str."""
    return MODE_SHADES[index % len(MODE_SHADES)]


def limit_color(hot: bool) -> str:
    """Colour of a limit. Inputs: hot (bool): hot limit. Outputs: str: red hot, blue cold."""
    return HOT_COLOR if hot else COLD_COLOR


def limit_look(applied: bool, tick: bool) -> tuple[LineStyle | DashStyle, float, float]:
    """Line style, width and alpha of a limit.

    Inputs: applied (bool): the limit applies in the regime of the panel; tick (bool):
        a margins tick (heavier, short dash) instead of a history line.
    Outputs: (style, width, alpha): applied solid at ``TICK_WIDTH`` or ``LIMIT_WIDTH``,
        alpha 1; not applied ``TICK_DASH`` at ``FADED_TICK_WIDTH`` or ``DASH`` at
        ``FADED_WIDTH``, alpha ``FADED_ALPHA``. Dash lengths scale with the width.
    """
    if applied:
        return "-", TICK_WIDTH if tick else LIMIT_WIDTH, 1.0
    if tick:
        return TICK_DASH, FADED_TICK_WIDTH, FADED_ALPHA
    return DASH, FADED_WIDTH, FADED_ALPHA


def guideline_style() -> tuple[str, LineStyle]:
    """Colour and line style of the guideline. Outputs: (colour, line style)."""
    return GUIDELINE_COLOR, "-."


def panel_grid(count: int, max_columns: int = MAX_COLUMNS) -> tuple[int, int]:
    """Rows and columns of a panel grid.

    Inputs: count (int): panels, >= 1; max_columns (int). Outputs: (rows, columns).
    """
    columns = max(1, min(count, max_columns))
    return int(math.ceil(max(count, 1) / columns)), columns


def default_left(width_in: float) -> float:
    """Default left margin as a fraction of the width: 8 percent, at least ``Y_ROOM_IN``.

    Inputs: width_in (float): figure width, inch. Outputs: float.
    Notes: the floor keeps the y tick labels and the axis label of a one-panel figure
    inside the figure.
    """
    return max(0.08, Y_ROOM_IN / width_in)


def _right(width_in: float, right_in: float) -> float:
    """Right edge of the panels as a fraction of the width."""
    return min(RIGHT, 1.0 - right_in / width_in)


def _wspace(total_in: float, columns: int, gap_in: float | None) -> float:
    """``wspace`` that gives a column gap of ``gap_in`` (None: ``WSPACE``)."""
    if gap_in is None or columns < 2:
        return WSPACE
    axes_in = (total_in - gap_in * (columns - 1)) / columns
    return gap_in / axes_in


def axes_width_in(
    width_in: float,
    columns: int,
    left: float | None = None,
    right_in: float = 0.0,
    gap_in: float | None = None,
) -> float:
    """Width of one axes of a grid made by ``new_figure``, inch.

    Inputs: width_in (float): figure width; columns (int); left (float | None): left
        margin as a fraction of the width, None for ``default_left``; right_in (float):
        right margin, inch; gap_in (float | None): column gap, inch (None: ``WSPACE``).
    Outputs: float.
    """
    left = default_left(width_in) if left is None else left
    total = width_in * (_right(width_in, right_in) - left)
    return total / (columns + _wspace(total, columns, gap_in) * (columns - 1))


def new_figure(
    rows: int,
    columns: int,
    width_in: float = PANEL_W_IN,
    panel_h_in: float = PANEL_H_IN,
    hspace: float = 0.55,
    bottom_in: float = 0.45,
    left: float | None = None,
    title_h_in: float = TITLE_H_IN,
    legend_h_in: float = LEGEND_H_IN,
    right_in: float = 0.0,
    gap_in: float | None = None,
) -> Figure:
    """Empty figure sized for a panel grid, with an Agg canvas.

    Inputs: rows, columns (int); width_in, panel_h_in (float): figure width and the
        height of one panel, inch; hspace (float): vertical gap between panels as a
        fraction of a panel height; bottom_in (float): room for the x labels of the
        last row, inch; left (float | None): left margin as a fraction of the width
        (room for y labels), None for ``default_left``; title_h_in, legend_h_in (float):
        room above and below the panels; right_in (float): right margin, inch (at least
        2 percent of the width); gap_in (float | None): gap between columns, inch (None:
        ``WSPACE`` of an axes width).
    Outputs: Figure.
    Notes: fixed margins (no ``tight_layout``): faster and deterministic. A chart that
    must fit measured labels moves the left margin itself (``subplots_adjust``).
    """
    height = panel_h_in * rows + title_h_in + legend_h_in + bottom_in
    fig = Figure(figsize=(width_in, height), dpi=DPI)
    FigureCanvasAgg(fig)
    bottom = (legend_h_in + bottom_in) / height
    top = 1.0 - title_h_in / height
    left = default_left(width_in) if left is None else left
    right = _right(width_in, right_in)
    wspace = _wspace(width_in * (right - left), columns, gap_in)
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, wspace=wspace,
                        hspace=hspace)  # fmt: skip
    return fig


def style_axes(ax: Axes, grid_axis: Literal["both", "x", "y"] = "both") -> None:
    """Recessive axes: hairline solid grid, light axis lines, secondary-ink tick labels.

    Inputs: ax (Axes); grid_axis: which grid lines to draw. Outputs: None.
    Notes: the top and right spines are hidden.
    """
    ax.tick_params(labelsize=LABEL_SIZE, labelcolor=INK_2, color=AXIS_COLOR)
    ax.grid(True, axis=grid_axis, color=GRID_COLOR, linewidth=GRID_WIDTH, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_COLOR)


def panel_axes(fig: Figure, rows: int, columns: int, count: int) -> list[Axes]:
    """The first ``count`` axes of a grid on ``fig``, styled (``style_axes``).

    Inputs: fig (Figure); rows, columns, count (int). Outputs: list[Axes].
    """
    axes: list[Axes] = []
    for index in range(count):
        ax = fig.add_subplot(rows, columns, index + 1)
        style_axes(ax)
        axes.append(ax)
    return axes


def wrap_text(text: str, width_in: float, size_pt: float) -> list[str]:
    """Lines of a text wrapped to a width.

    Inputs: text (str); width_in (float): room, inch; size_pt (float): font size.
    Outputs: list[str]: at least one line (an empty text gives ``[""]``).
    Notes: an estimate of ``CHAR_EM`` em per character, wide enough for mixed text in
    the default font.
    """
    chars = max(12, int(width_in * 72.0 / (size_pt * CHAR_EM)))
    return textwrap.wrap(text, chars) or [""]


def panel_title(ax: Axes, text: str, width_in: float) -> int:
    """Left-aligned panel title in secondary ink, wrapped to the panel width.

    Inputs: ax (Axes); text (str); width_in (float): width of the axes, inch.
    Outputs: int: the number of lines.
    """
    lines = wrap_text(text, width_in, PANEL_TITLE_SIZE)
    ax.set_title("\n".join(lines), loc="left", fontsize=PANEL_TITLE_SIZE, color=INK_2,
                 linespacing=LINE_SPACING)  # fmt: skip
    return len(lines)


def run_line(graph: str, cases: str) -> str:
    """Run identity, shown once. Inputs: graph, cases (str): names.

    Outputs: str: the name when both are equal, else ``graph <graph>, cases <cases>``.
    """
    return graph if graph == cases else f"graph {graph}, cases {cases}"


def chart_title(
    headline: str, environment: str, lines: Sequence[str], width_in: float
) -> ChartTitle:
    """Title of a chart, wrapped to the figure width.

    Inputs: headline (str): what the chart shows; environment (str): appended as
        `` - <environment>`` when not empty; lines (Sequence[str]): subtitle lines (run
        identity first), each wrapped; width_in (float): figure width, inch.
    Outputs: ChartTitle.
    """
    room = width_in - 2.0 * LEFT_IN
    head = f"{headline} - {environment}" if environment else headline
    subtitle = [part for line in lines for part in wrap_text(line, room, SUBTITLE_SIZE)]
    return ChartTitle(tuple(wrap_text(head, room, HEADLINE_SIZE)), tuple(subtitle))


def _line_in(size_pt: float) -> float:
    """Height of one text line, inch."""
    return size_pt * LINE_SPACING / 72.0


def title_height_in(title: ChartTitle, panel_title_lines: int = 1) -> float:
    """Room above the panels for a title and the panel titles of the first row, inch.

    Inputs: title (ChartTitle); panel_title_lines (int): lines of the tallest panel
        title of the first row (0 for none). Outputs: float.
    """
    return (TITLE_TOP_IN + len(title.headline) * _line_in(HEADLINE_SIZE)
            + len(title.subtitle) * _line_in(SUBTITLE_SIZE) + TITLE_GAP_IN
            + panel_title_lines * _line_in(PANEL_TITLE_SIZE) + 0.06)  # fmt: skip


def draw_title(fig: Figure, title: ChartTitle) -> None:
    """Draw a title at the top left of a figure.

    Inputs: fig (Figure); title (ChartTitle). Outputs: None.
    """
    width, height = fig.get_figwidth(), fig.get_figheight()
    x = LEFT_IN / width
    y = 1.0 - TITLE_TOP_IN / height
    fig.suptitle("\n".join(title.headline), x=x, y=y, ha="left", va="top",
                 fontsize=HEADLINE_SIZE, color=INK, linespacing=LINE_SPACING,
                 gid="headline")  # fmt: skip
    if title.subtitle:
        y -= len(title.headline) * _line_in(HEADLINE_SIZE) / height
        fig.text(x, y, "\n".join(title.subtitle), ha="left", va="top", fontsize=SUBTITLE_SIZE,
                 color=INK_2, linespacing=LINE_SPACING, gid="subtitle")  # fmt: skip


def legend_layout(labels: Sequence[str], width_in: float) -> tuple[int, float]:
    """Columns and height of a figure legend.

    Inputs: labels (Sequence[str]); width_in (float): figure width, inch.
    Outputs: (columns, height inch).
    """
    longest = max((len(label) for label in labels), default=1)
    entry_in = (LABEL_SIZE * (1.8 + 0.5 + 1.2) + longest * LABEL_SIZE * CHAR_EM) / 72.0
    columns = max(1, min(len(labels), int((width_in - 0.3) / entry_in)))
    rows = int(math.ceil(max(len(labels), 1) / columns))
    return columns, legend_height_in(rows)


def legend_height_in(rows: int) -> float:
    """Height of a figure legend of ``rows`` rows, inch. Inputs: rows (int). Outputs: float."""
    return 0.16 + rows * LABEL_SIZE * 1.6 / 72.0


def text_width_in(fig: Figure, texts: Sequence[Text]) -> float:
    """Widest rendered extent of some texts, inch (Agg renderer).

    Inputs: fig (Figure): with an Agg canvas; texts (Sequence[Text]): on ``fig``.
    Outputs: float.
    """
    widths = [t.get_window_extent().width for t in texts if t.get_text()]
    return max(widths, default=0.0) / fig.dpi


def save_figure(fig: Figure, path: Path) -> Path:
    """Save a figure as PNG at ``DPI`` with fixed metadata.

    Inputs: fig (Figure); path (Path): parent folders are created. Outputs: Path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, format="png", metadata={"Software": None})
    return path

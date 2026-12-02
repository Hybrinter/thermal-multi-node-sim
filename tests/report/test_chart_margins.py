"""Tests of chart (a), the margins chart, on the synthetic run folder."""

from pathlib import Path

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text

from tcs.report.chart_margins import (
    SHORT_HALF_IN,
    TALL_HALF_IN,
    margins_chart_name,
    margins_figure,
)
from tcs.report.limits import Regime
from tcs.report.plot import load_run_view
from tcs.report.style import FADED_ALPHA, FADED_TICK_WIDTH, TICK_DASH, TICK_WIDTH
from tcs.report.tables import MarginRow, margins_path, read_margins
from tests.report.chart_text import (
    JUDGING,
    LONG_LABEL,
    assert_text_fits,
    long_label_run,
    subtitle,
    texts,
)
from tests.report.run_folder import CASES, ENVIRONMENT, GRAPH

LABELS = ["SWIR lens", "Visible camera", "Jetson", "Transfer tray"]
OPERATING_TITLE = (
    "Operating regime: operating limits apply (survival limit where a part has no operating limit)"
)
SURVIVAL_TITLE = "Survival regime: survival limits apply"


def _line(ax: Axes, gid: str) -> Line2D | None:
    """The line of an axes with a gid, or None."""
    return next((ln for ln in ax.lines if ln.get_gid() == gid), None)


def _limits(ax: Axes, node: str) -> dict[str, Line2D]:
    """The limit ticks of a node by gid, without the node part."""
    out = {}
    for ln in ax.lines:
        gid = str(ln.get_gid())
        if gid.startswith("limit:") and gid.endswith(f":{node}"):
            out[gid.removesuffix(f":{node}")] = ln
    return out


def _bar(ax: Axes, gid: str) -> Rectangle:
    """The bar of an axes with a gid."""
    found = [p for p in ax.patches if p.get_gid() == gid]
    assert len(found) == 1 and isinstance(found[0], Rectangle)
    return found[0]


def _rows(run_dir: Path) -> list[MarginRow]:
    """Rows of margins.csv."""
    return read_margins(margins_path(run_dir))


def _panel_titles(fig: Figure) -> list[str]:
    """The regime texts above the panels, top to bottom."""
    return [t.get_text() for t in fig.findobj(Text) if t.get_gid() == "panel_title"]


def _labels(ax: Axes) -> list[str]:
    """y tick labels of a panel with the wrapping undone."""
    return [t.get_text().replace("\n", " ") for t in ax.get_yticklabels()]


def _half_height(line: Line2D) -> float:
    """Half the rendered length of a tick, inch."""
    xy = np.column_stack([line.get_xdata(), line.get_ydata()]).astype(float)
    pixels = line.get_transform().transform(xy)  # np.ndarray[float64, (2, 2)]
    fig = line.get_figure(root=True)
    assert fig is not None
    return float(abs(pixels[1, 1] - pixels[0, 1])) / fig.dpi / 2.0


def _tick_heights(fig: Figure) -> dict[str, set[float]]:
    """Rendered half-lengths of every tick, inch (rounded to 1e-6), by kind word."""
    out: dict[str, set[float]] = {"survival": set(), "operating": set()}
    for ax in fig.axes:
        for line in ax.lines:
            gid = str(line.get_gid())
            if gid.startswith("limit:"):
                out[gid.split(":")[2]].add(round(_half_height(line), 6))
    return out


def _applied(line: Line2D) -> bool:
    """True for a solid full-colour tick; False for a dashed faded one (else fail)."""
    if line.get_linestyle() == "-":
        assert line.get_alpha() in (None, 1.0) and line.get_linewidth() == TICK_WIDTH
        return True
    assert line.get_linestyle() == "--" and line.get_alpha() == FADED_ALPHA
    assert line.get_linewidth() == FADED_TICK_WIDTH
    return False


def test_panels_rows_and_title(synthetic_run_inputs: Path) -> None:
    """One panel per regime, a row for every node in graph order, the titles."""
    view = load_run_view(synthetic_run_inputs, False)
    fig = margins_figure(view, ENVIRONMENT, _rows(synthetic_run_inputs))
    assert fig is not None
    assert _panel_titles(fig) == [OPERATING_TITLE, SURVIVAL_TITLE]
    for ax in fig.axes:
        assert _labels(ax) == LABELS
    assert fig.get_suptitle() == f"Temperature range vs. limits - {ENVIRONMENT}"
    assert subtitle(fig) == f"graph {GRAPH}, cases {CASES}"
    assert margins_chart_name(ENVIRONMENT) == "margins_on_facility.png"
    assert not JUDGING.search(texts(fig))
    assert_text_fits(fig)


def test_ids_without_input_copies(synthetic_run: Path) -> None:
    """Without the graph copy every node of the rows is drawn, labelled by id."""
    fig = margins_figure(load_run_view(synthetic_run, False), ENVIRONMENT, _rows(synthetic_run))
    assert fig is not None
    assert _labels(fig.axes[0]) == ["jetson", "vis_camera", "swir_lens", "tray"]


def test_range_and_bounds(synthetic_run_inputs: Path) -> None:
    """Bars span the repeating-orbit range; marks sit at the bounds."""
    rows = _rows(synthetic_run_inputs)
    fig = margins_figure(load_run_view(synthetic_run_inputs, False), ENVIRONMENT, rows)
    assert fig is not None
    axes = {Regime.OPERATING: fig.axes[0], Regime.SURVIVAL: fig.axes[1]}
    checked = 0
    for row in rows:
        ax = axes[row.regime]
        assert row.peak_min_c is not None and row.peak_max_c is not None
        bar = _bar(ax, f"range:{row.node}")
        assert bar.get_x() == pytest.approx(row.peak_min_c)
        assert bar.get_x() + bar.get_width() == pytest.approx(row.peak_max_c)
        for name, value in (("bound:hot", row.bound_hot_c), ("bound:cold", row.bound_cold_c)):
            line = _line(ax, f"{name}:{row.node}")
            if value is None:
                assert line is None
                continue
            assert line is not None
            assert list(line.get_xdata()) == pytest.approx([value])
            checked += 1
        low, high = ax.get_xlim()
        drawn = [float(x) for ln in ax.lines for x in np.asarray(ln.get_xdata(), dtype=float)]
        assert low < min(drawn) and max(drawn) < high
    assert checked == 8
    assert not _limits(fig.axes[0], "tray") and not _limits(fig.axes[1], "tray")


def test_both_sets_with_style_and_height(synthetic_run_inputs: Path) -> None:
    """The visible camera: four ticks per regime; applied solid, survival tall."""
    rows = _rows(synthetic_run_inputs)
    fig = margins_figure(load_run_view(synthetic_run_inputs, False), ENVIRONMENT, rows)
    assert fig is not None
    values = {"limit:cold:survival": -25.0, "limit:cold:operating": -5.0,
              "limit:hot:operating": 45.0, "limit:hot:survival": 60.0}  # fmt: skip
    for ax, regime in zip(fig.axes, (Regime.OPERATING, Regime.SURVIVAL), strict=True):
        ticks = _limits(ax, "vis_camera")
        assert set(ticks) == set(values)
        for gid, line in ticks.items():
            assert list(line.get_xdata()) == pytest.approx([values[gid]] * 2)
            survival = gid.endswith("survival")
            assert _half_height(line) == pytest.approx(TALL_HALF_IN if survival else SHORT_HALF_IN)
            assert _applied(line) is (survival is (regime is Regime.SURVIVAL))
        row = next(r for r in rows if r.node == "vis_camera" and r.regime is regime)
        applied = [ln for ln in ticks.values() if _applied(ln)]
        assert sorted(float(ln.get_xdata()[0]) for ln in applied) == pytest.approx(
            [row.limit_cold_c, row.limit_hot_c]
        )
    assert TICK_DASH[1][0] > 0.0


def test_fallback_and_operating_only(synthetic_run_inputs: Path) -> None:
    """Lens (survival only): its survival ticks apply in the operating regime. Jetson
    (operating only): dashed short ticks alone in the survival regime."""
    fig = margins_figure(load_run_view(synthetic_run_inputs, False), ENVIRONMENT,
                         _rows(synthetic_run_inputs))  # fmt: skip
    assert fig is not None
    operating, survival = fig.axes
    for ax in (operating, survival):
        lens = _limits(ax, "swir_lens")
        assert set(lens) == {"limit:cold:survival", "limit:hot:survival"}
        assert all(_applied(ln) and _half_height(ln) == pytest.approx(TALL_HALF_IN)
                   for ln in lens.values())  # fmt: skip
    jetson = _limits(survival, "jetson")
    assert set(jetson) == {"limit:cold:operating", "limit:hot:operating"}
    assert not any(_applied(ln) for ln in jetson.values())
    assert all(_half_height(ln) == pytest.approx(SHORT_HALF_IN) for ln in jetson.values())
    assert all(_applied(ln) for ln in _limits(operating, "jetson").values())
    assert _line(survival, "bound:cold:jetson") is not None
    assert _line(survival, "bound:hot:jetson") is None


def _row(node: str, regime: Regime) -> MarginRow:
    """A hand-made margins row of a node (limit cells empty: the graph copy decides)."""
    return MarginRow(ENVIRONMENT, regime, node, 50.0, -40.0, 30.0, "a", -10.0, "b", None, None,
                     None, None)  # fmt: skip


def test_partial_limit_sets(synthetic_run_inputs: Path) -> None:
    """Motor stator (no hot survival) and a hot-operating-only kickplate, both regimes."""
    rows = [
        _row(node, regime) for regime in Regime for node in ("motor_stator", "kick_port_jetson")
    ]
    fig = margins_figure(load_run_view(synthetic_run_inputs, False), ENVIRONMENT, rows)
    assert fig is not None
    operating, survival = fig.axes
    stator = {gid: _applied(ln) for gid, ln in _limits(operating, "motor_stator").items()}
    assert stator == {"limit:cold:survival": False, "limit:cold:operating": True,
                      "limit:hot:operating": True}  # fmt: skip
    stator = {gid: _applied(ln) for gid, ln in _limits(survival, "motor_stator").items()}
    assert stator == {"limit:cold:survival": True, "limit:cold:operating": False,
                      "limit:hot:operating": False}  # fmt: skip
    assert {g: _applied(ln) for g, ln in _limits(operating, "kick_port_jetson").items()} == {
        "limit:hot:operating": True
    }
    assert {g: _applied(ln) for g, ln in _limits(survival, "kick_port_jetson").items()} == {
        "limit:hot:operating": False
    }


def test_degrade_without_graph_copy(synthetic_run: Path) -> None:
    """Without the graph copy only the applied cells are drawn, solid, kind by regime."""
    rows = _rows(synthetic_run)
    fig = margins_figure(load_run_view(synthetic_run, False), ENVIRONMENT, rows)
    assert fig is not None
    for ax, regime in zip(fig.axes, (Regime.OPERATING, Regime.SURVIVAL), strict=True):
        word = "survival" if regime is Regime.SURVIVAL else "operating"
        for row in (r for r in rows if r.regime is regime):
            ticks = _limits(ax, row.node)
            expected = {}
            if row.limit_cold_c is not None:
                expected[f"limit:cold:{word}"] = row.limit_cold_c
            if row.limit_hot_c is not None:
                expected[f"limit:hot:{word}"] = row.limit_hot_c
            assert {g: float(ln.get_xdata()[0]) for g, ln in ticks.items()} == expected
            for line in ticks.values():
                assert _applied(line)
                tall = regime is Regime.SURVIVAL
                assert _half_height(line) == pytest.approx(TALL_HALF_IN if tall else SHORT_HALF_IN)
    assert not _limits(fig.axes[1], "jetson")


def test_long_label_is_not_clipped(tmp_path: Path) -> None:
    """An 80-character label is wrapped and stays inside the figure."""
    run_dir = long_label_run(tmp_path)
    fig = margins_figure(load_run_view(run_dir, False), ENVIRONMENT, _rows(run_dir))
    assert fig is not None
    labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    long = next(label for label in labels if label.startswith("Visible camera"))
    assert long.replace("\n", " ") == LONG_LABEL and long.count("\n") >= 2
    assert_text_fits(fig)


def test_no_drawable_node(synthetic_run: Path) -> None:
    """An environment without a row gives no figure."""
    assert margins_figure(load_run_view(synthetic_run, False), "worksite",
                          _rows(synthetic_run)) is None  # fmt: skip


def test_tick_length_is_physical(synthetic_run_inputs: Path, tmp_path: Path) -> None:
    """A tick of one kind has the same rendered length whatever the label line count."""
    short = margins_figure(load_run_view(synthetic_run_inputs, False), ENVIRONMENT,
                           _rows(synthetic_run_inputs))  # fmt: skip
    run_dir = long_label_run(tmp_path)
    tall = margins_figure(load_run_view(run_dir, False), ENVIRONMENT, _rows(run_dir))
    assert short is not None and tall is not None
    rows_in = [ax.get_window_extent().height / ax.get_figure(root=True).dpi  # type: ignore[union-attr]
               / len(ax.get_yticks()) for ax in (short.axes[0], tall.axes[0])]  # fmt: skip
    assert rows_in[1] > rows_in[0] * 1.2
    expected = {"survival": {round(TALL_HALF_IN, 6)}, "operating": {round(SHORT_HALF_IN, 6)}}
    assert _tick_heights(short) == expected
    assert _tick_heights(tall) == expected


def test_ticks_above_bounds(synthetic_run_inputs: Path) -> None:
    """Every tick is drawn above the bound marks and the bar; applied above not applied."""
    fig = margins_figure(load_run_view(synthetic_run_inputs, False), ENVIRONMENT,
                         _rows(synthetic_run_inputs))  # fmt: skip
    assert fig is not None
    for ax in fig.axes:
        ticks = [ln for ln in ax.lines if str(ln.get_gid()).startswith("limit:")]
        bounds = [ln for ln in ax.lines if str(ln.get_gid()).startswith("bound:")]
        assert ticks and bounds
        top_bound = max(ln.get_zorder() for ln in bounds)
        assert all(ln.get_zorder() > top_bound for ln in ticks)
        assert all(p.get_zorder() < top_bound for p in ax.patches)
        applied = [ln.get_zorder() for ln in ticks if _applied(ln)]
        faded = [ln.get_zorder() for ln in ticks if not _applied(ln)]
        assert not faded or min(applied) > max(faded)


def test_short_tick_shows_three_dashes() -> None:
    """The dash of a not-applied tick repeats at least three times on a short tick."""
    length_pt = 2.0 * SHORT_HALF_IN * 72.0
    on, off = (v * FADED_TICK_WIDTH for v in TICK_DASH[1])
    dashes = int(length_pt // (on + off)) + (1 if length_pt % (on + off) > 0.0 else 0)
    assert dashes >= 3


def test_legend_grouped_in_columns(synthetic_run_inputs: Path) -> None:
    """Legend columns of two: range/bound, cold/hot, survival/operating, solid/dashed,
    guideline (padded)."""
    fig = margins_figure(load_run_view(synthetic_run_inputs, False), ENVIRONMENT,
                         _rows(synthetic_run_inputs))  # fmt: skip
    assert fig is not None
    legend = fig.legends[0]
    labels = [t.get_text() for t in legend.get_texts()]
    assert labels == [
        "repeating-orbit range", "cold / hot bound", "cold limit", "hot limit",
        "survival limit (tall tick)", "operating limit (short tick)",
        "solid: applied in this regime", "dashed: not applied in this regime",
        "provider guideline", "",
    ]  # fmt: skip
    assert legend._ncols == 5  # noqa: SLF001
    assert_text_fits(fig)

"""Tests of the shared chart style and of the chart module sources."""

import re
from pathlib import Path

import pytest

from tcs.report.style import (
    AXIS_COLOR,
    BOUND_COLOR,
    COLD_COLOR,
    DASH,
    ECLIPSE_COLOR,
    FADED_ALPHA,
    FADED_TICK_WIDTH,
    FADED_WIDTH,
    GRID_COLOR,
    GUIDELINE_COLOR,
    HOT_COLOR,
    INK,
    INK_2,
    LIMIT_WIDTH,
    MODE_COLOR,
    RANGE_COLOR,
    REFERENCE_COLOR,
    TEMP_COLOR,
    TICK_DASH,
    TICK_WIDTH,
    TOLERANCE_COLOR,
    Stat,
    axes_width_in,
    chart_title,
    guideline_style,
    limit_color,
    limit_look,
    new_figure,
    panel_grid,
    run_line,
    save_figure,
    stat_linestyle,
)

REPORT = Path(__file__).resolve().parents[2] / "tcs" / "report"
CHART_MODULES = (
    "plot.py",
    "style.py",
    "chart_common.py",
    "chart_limits.py",
    "chart_orbit.py",
    "chart_margins.py",
    "chart_settle.py",
)
OLD_WORDS = re.compile(r"coating|quick|sweep|\bbars\b", re.I)


def test_value_line_styles() -> None:
    """Largest solid, smallest dashed, orbit-mean state dotted."""
    assert stat_linestyle(Stat.MAX) == "-"
    assert stat_linestyle(Stat.VALUE) == "-"
    assert stat_linestyle(Stat.MIN) == "--"
    assert stat_linestyle(Stat.MEAN_STATE) == ":"


def test_role_colours() -> None:
    """The checked palette: data neutral, limits red hot and blue cold, guideline dash-dot."""
    assert (INK, INK_2) == ("#191919", "#666666")
    assert TEMP_COLOR == BOUND_COLOR == INK and RANGE_COLOR == MODE_COLOR == INK_2
    assert (HOT_COLOR, COLD_COLOR, REFERENCE_COLOR) == ("#ec4647", "#257de0", "#00b894")
    assert (GRID_COLOR, AXIS_COLOR) == ("#e7e7e7", "#c2c2c2")
    assert limit_color(True) == HOT_COLOR and limit_color(False) == COLD_COLOR
    assert guideline_style() == (GUIDELINE_COLOR, "-.")
    roles = [INK, INK_2, HOT_COLOR, COLD_COLOR, REFERENCE_COLOR, TOLERANCE_COLOR,
             GUIDELINE_COLOR, ECLIPSE_COLOR, GRID_COLOR, AXIS_COLOR]  # fmt: skip
    assert len(set(roles)) == len(roles)


def test_limit_look() -> None:
    """Applied: solid, full width, opaque. Not applied: dashed, thinner, faded. Ticks are
    heavier than lines."""
    assert limit_look(True, True) == ("-", TICK_WIDTH, 1.0) and TICK_WIDTH == 2.0
    assert limit_look(True, False) == ("-", LIMIT_WIDTH, 1.0)
    assert limit_look(False, True) == (TICK_DASH, FADED_TICK_WIDTH, FADED_ALPHA)
    assert limit_look(False, False) == (DASH, FADED_WIDTH, FADED_ALPHA)
    assert FADED_TICK_WIDTH == 1.3 and FADED_WIDTH == 1.0 and FADED_ALPHA == 0.65
    assert FADED_TICK_WIDTH < TICK_WIDTH and FADED_WIDTH < LIMIT_WIDTH
    assert ECLIPSE_COLOR == "#eeeeee"


def test_right_margin_and_gap() -> None:
    """A right margin and a column gap in inches give the axes those distances."""
    fig = new_figure(1, 3, width_in=12.0, right_in=0.65, gap_in=1.1)
    axes = [fig.add_subplot(1, 3, i + 1) for i in range(3)]
    boxes = [ax.get_position() for ax in axes]
    assert (1.0 - boxes[2].x1) * 12.0 == pytest.approx(0.65)
    assert (boxes[1].x0 - boxes[0].x1) * 12.0 == pytest.approx(1.1)
    assert boxes[0].width * 12.0 == pytest.approx(axes_width_in(12.0, 3, right_in=0.65,
                                                                gap_in=1.1))  # fmt: skip


def test_panel_grid_and_title() -> None:
    """Grid shape; headline with the environment; run identity once; wrapped case line."""
    assert panel_grid(8) == (3, 3)
    assert panel_grid(2) == (1, 2)
    assert panel_grid(8, 2) == (4, 2)
    assert run_line("gimbal3_operating", "gimbal3_operating") == "gimbal3_operating"
    assert run_line("baseline", "smoke") == "graph baseline, cases smoke"
    title = chart_title("Temperature range vs. limits", "transfer", ["baseline"], 8.0)
    assert title.headline == ("Temperature range vs. limits - transfer",)
    assert title.subtitle == ("baseline",)
    assert chart_title("Peaks", "", [], 8.0).headline == ("Peaks",)
    long_case = "tr_cooldown: " + "The payload cools from 20 C on the transfer tray. " * 4
    title = chart_title("Per-orbit temperature peaks", "transfer", ["a", long_case], 4.2)
    assert title.subtitle[0] == "a"
    assert len(title.subtitle) > 2 and all(len(line) <= 60 for line in title.subtitle)
    assert " ".join(title.subtitle[1:]) == long_case.strip()


def test_save_is_deterministic(tmp_path: Path) -> None:
    """Same figure, same PNG bytes, 150 dpi, no software string."""
    paths = []
    for name in ("a.png", "b.png"):
        fig = new_figure(1, 1)
        ax = fig.add_subplot(1, 1, 1)
        ax.plot([0.0, 1.0], [2.0, 3.0])
        paths.append(save_figure(fig, tmp_path / name))
    data = paths[0].read_bytes()
    assert data and data == paths[1].read_bytes()
    assert b"matplotlib" not in data.lower()
    assert fig.dpi == 150


def test_no_old_words_in_chart_modules() -> None:
    """No coating, quick, sweep or bars identifier or word is left in the chart code."""
    for name in CHART_MODULES:
        text = (REPORT / name).read_text(encoding="utf-8")
        assert not OLD_WORDS.search(text), name
    assert not (REPORT / "chart_sweep.py").exists()
    assert not (REPORT / "chart_bars.py").exists()
    assert not (REPORT / "chart_time.py").exists()

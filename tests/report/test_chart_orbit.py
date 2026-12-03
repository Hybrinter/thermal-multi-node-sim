"""Tests of chart (b), temperature against time, on the synthetic run folder."""

from pathlib import Path

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text

from tcs.report.chart_limits import DrawnLimit, add_kind_labels
from tcs.report.chart_orbit import orbit_figure, step_spans, true_spans
from tcs.report.limits import LimitKind
from tcs.report.plot import load_run_view
from tcs.report.style import (
    ECLIPSE_COLOR,
    FADED_ALPHA,
    FADED_WIDTH,
    LIMIT_WIDTH,
    MODE_LANE,
    mode_shade,
    new_figure,
)
from tcs.report.tables import History, HistoryRow, case_dir, history_path, read_history
from tests.report.chart_text import (
    JUDGING,
    LONG_LABEL,
    assert_text_fits,
    long_label_run,
    subtitle,
    texts,
)
from tests.report.run_folder import (
    CASES,
    GRAPH,
    ORBIT_COLD,
    ORBIT_HOT,
    SETTLE,
    history_of,
    summary_rows,
)

LABELS = ["SWIR lens", "Visible camera (JAI GOX-8901C-USB)", "Jetson module (P3767)"]
NODE_OF = {
    "SWIR lens": "swir_lens",
    "Visible camera (JAI GOX-8901C-USB)": "vis_camera",
    "Jetson module (P3767)": "jetson",
}


def _figure(run_dir: Path, case: str, all_nodes: bool = False) -> Figure:
    """Build the history chart of one case."""
    history = read_history(history_path(case_dir(run_dir, case)))
    fig = orbit_figure(load_run_view(run_dir, all_nodes), case, history)
    assert fig is not None
    return fig


def _titles(fig: Figure) -> list[str]:
    """Panel titles, left-aligned."""
    return [ax.get_title("left") for ax in fig.axes]


def _gid(ax: Axes, gid: str) -> list[float]:
    """y values of the horizontal lines of an axes with a gid (first point of each)."""
    return [float(np.asarray(ln.get_ydata())[0]) for ln in ax.lines if ln.get_gid() == gid]


def _limits(ax: Axes) -> dict[str, tuple[float, bool]]:
    """Limit lines of a panel by gid: (value, applied); applied is solid full colour."""
    out = {}
    for ln in ax.lines:
        gid = str(ln.get_gid())
        if gid.startswith("limit:"):
            assert isinstance(ln, Line2D)
            applied = ln.get_linestyle() == "-"
            if applied:
                assert ln.get_linewidth() == LIMIT_WIDTH
            else:
                assert ln.get_linestyle() == "--" and ln.get_alpha() == FADED_ALPHA
                assert ln.get_linewidth() == FADED_WIDTH < LIMIT_WIDTH
            out[gid] = (float(np.asarray(ln.get_ydata())[0]), applied)
    return out


def _kind_labels(ax: Axes) -> dict[str, str]:
    """Kind labels of a panel: gid to text."""
    return {str(t.get_gid()): t.get_text() for t in ax.texts if str(t.get_gid()).startswith(
        "limit_label:")}  # fmt: skip


def _spans(ax: Axes, gid: str) -> list[tuple[float, float]]:
    """x extents of the bands of an axes with a gid."""
    out = []
    for patch in ax.patches:
        if patch.get_gid() == gid:
            assert isinstance(patch, Rectangle)
            out.append((patch.get_x(), patch.get_x() + patch.get_width()))
    return out


def test_orbit_case(synthetic_run_inputs: Path) -> None:
    """Panels, eclipse spans, both limit sets, orbit-mean state, the mode lane, titles."""
    fig = _figure(synthetic_run_inputs, ORBIT_HOT)
    assert _titles(fig) == LABELS
    history = history_of(ORBIT_HOT)
    x = np.array([row.t_s for row in history.rows]) / 60.0
    sunlit = np.array([row.sunlit for row in history.rows])
    expected = true_spans(x, ~sunlit)
    assert len(expected) == 1
    rows = {r.node: r for r in summary_rows() if r.case == ORBIT_HOT}
    for ax in fig.axes:
        node = NODE_OF[ax.get_title("left")]
        spans = _spans(ax, "eclipse")
        assert len(spans) == 1 and spans[0] == pytest.approx(expected[0])
        assert not _spans(ax, "mode:imaging")
        assert len(_spans(ax, "mode:idle")) == 2 and len(_spans(ax, "mode:cameras_on")) == 1
        limits = _limits(ax)
        applied = sorted(value for value, on in limits.values() if on)
        assert applied == pytest.approx(sorted([rows[node].limit_cold_c, rows[node].limit_hot_c]))
        assert {g.replace("limit:", "limit_label:") for g in limits} == set(_kind_labels(ax))
        assert _gid(ax, "mean_state") == [rows[node].t_orbit_mean_c]
        assert not _gid(ax, "guideline:min")
        assert ax.get_xlabel() == "minutes from orbit noon"
        low, high = ax.get_ylim()
        assert all(low < value < high for value, _ in limits.values())
    assert fig.get_suptitle() == "Temperature over the repeating orbit - on_facility"
    lines = subtitle(fig).split("\n")
    assert lines[0] == f"graph {GRAPH}, cases {CASES}"
    assert " ".join(lines[1:]) == (
        f"{ORBIT_HOT} | operating | beta=75 | flux=high_combined | control=latch | "
        "duty=0.64 out | life=eol"
    )
    assert not JUDGING.search(texts(fig))
    assert_text_fits(fig)


def _lane(ax: Axes) -> dict[str, list[Rectangle]]:
    """The mode lane bands of an axes by mode name."""
    out: dict[str, list[Rectangle]] = {}
    for patch in ax.patches:
        gid = str(patch.get_gid())
        if gid.startswith("mode:") and isinstance(patch, Rectangle):
            out.setdefault(gid.removeprefix("mode:"), []).append(patch)
    return out


def _legend(fig: Figure) -> list[str]:
    """Texts of the figure legend."""
    return [t.get_text() for legend in fig.legends for t in legend.get_texts()]


def test_mode_lane(synthetic_run_inputs: Path) -> None:
    """A controlled case: a band along the top edge per run of a mode other than the
    sunlit default (step semantics: a band starts at the row before its first row), one
    shade per mode in scheme order, a legend entry per mode drawn; eclipse bands kept."""
    fig = _figure(synthetic_run_inputs, ORBIT_HOT)
    history = history_of(ORBIT_HOT)
    x = np.array([row.t_s for row in history.rows]) / 60.0
    modes = [row.mode for row in history.rows]
    for name in ("idle", "cameras_on"):
        mask = np.array([m == name for m in modes])
        expected = step_spans(x, mask)
        first = int(np.flatnonzero(mask[1:])[0]) + 1
        assert expected[0][0] == pytest.approx(x[first - 1])
        for ax in fig.axes:
            drawn = _spans(ax, f"mode:{name}")
            assert np.allclose(np.array(drawn), np.array(expected), rtol=0.0, atol=1e-9)
    for ax in fig.axes:
        lane = _lane(ax)
        assert set(lane) == {"idle", "cameras_on"}
        shades = {name: {to_hex(p.get_facecolor()) for p in bands} for name, bands in lane.items()}
        assert shades == {"idle": {mode_shade(0)}, "cameras_on": {mode_shade(1)}}
        assert mode_shade(0) != mode_shade(1)
        assert ECLIPSE_COLOR not in (mode_shade(0), mode_shade(1))
        for bands in lane.values():
            for band in bands:
                # axvspan: y in axes units, so the band is the top MODE_LANE of the panel
                top = (band.get_y(), band.get_y() + band.get_height())
                assert top == pytest.approx((1.0 - MODE_LANE, 1.0))
        assert len(_spans(ax, "eclipse")) == 1
    legend = _legend(fig)
    assert "mode idle" in legend and "mode cameras_on" in legend and "eclipse" in legend
    assert "mode imaging" not in legend
    assert legend.index("mode idle") < legend.index("mode cameras_on")


def test_no_lane_without_a_scheme_or_graph(synthetic_run_inputs: Path, synthetic_run: Path) -> None:
    """A case without a control scheme has no lane even though its mode column is filled;
    without the graph copy the sunlit default is not known and there is no lane."""
    fig = _figure(synthetic_run_inputs, ORBIT_COLD)
    assert all(not _lane(ax) for ax in fig.axes)
    assert not any(label.startswith("mode ") for label in _legend(fig))
    bare = _figure(synthetic_run, ORBIT_HOT)
    assert all(not _lane(ax) for ax in bare.axes)


def test_both_sets_and_kind_labels(synthetic_run_inputs: Path) -> None:
    """The camera carries both sets in both regimes; labels sit right of the axes."""
    for case, regime in ((ORBIT_HOT, "operating"), (ORBIT_COLD, "survival")):
        fig = _figure(synthetic_run_inputs, case)
        camera = next(
            ax for ax in fig.axes if ax.get_title("left") == "Visible camera (JAI GOX-8901C-USB)"
        )
        limits = _limits(camera)
        assert {g: v for g, (v, _) in limits.items()} == pytest.approx({
            "limit:cold:survival": -25.0, "limit:cold:operating": -5.0,
            "limit:hot:operating": 45.0, "limit:hot:survival": 60.0,
        })  # fmt: skip
        assert all(on is gid.endswith(regime) for gid, (_, on) in limits.items())
        fig.draw_without_rendering()
        labels = {t.get_gid(): t for t in camera.texts}
        right = camera.get_window_extent().x1
        for text in labels.values():
            assert text.get_ha() == "left" and text.get_va() == "center"
            assert text.get_bbox_patch() is None
            assert text.get_window_extent().x0 > right
        y = {gid: text.get_window_extent().y0 for gid, text in labels.items()}
        assert y["limit_label:hot:survival"] > y["limit_label:hot:operating"]
        assert y["limit_label:cold:operating"] > y["limit_label:cold:survival"]
        assert labels["limit_label:hot:survival"].get_text() == "survival"
        assert labels["limit_label:cold:operating"].get_text() == "operating"
        assert_text_fits(fig)


def test_close_kind_labels_are_nudged_apart() -> None:
    """Two lines at one value: the labels move apart by the least amount, survival on the
    outer side, centred on the line; a label far away does not move."""
    for hot in (True, False):
        fig = new_figure(1, 1, width_in=5.0, right_in=0.7)
        ax = fig.add_subplot(1, 1, 1)
        ax.set_ylim(0.0, 100.0)
        kinds = ((LimitKind.HOT_SURVIVAL, LimitKind.HOT_OPERATING) if hot
                 else (LimitKind.COLD_SURVIVAL, LimitKind.COLD_OPERATING))  # fmt: skip
        limits = [DrawnLimit(kinds[0], 50.0, True), DrawnLimit(kinds[1], 50.0, False),
                  DrawnLimit(kinds[1], 10.0, True)]  # fmt: skip
        add_kind_labels(ax, limits)
        fig.draw_without_rendering()
        boxes = sorted((t.get_window_extent() for t in ax.texts), key=lambda b: b.y0)
        alone, low, high = boxes
        words = [t.get_text() for t in sorted(ax.texts, key=lambda t: t.get_window_extent().y0)]
        assert words[1:] == (["operating", "survival"] if hot else ["survival", "operating"])
        assert low.y1 <= high.y0 + 1.0
        assert high.y0 - low.y1 < 5.0
        line = ax.transData.transform((0.0, 50.0))[1]
        assert (low.y0 + high.y1) / 2.0 == pytest.approx(line, abs=1.5)
        assert (alone.y0 + alone.y1) / 2.0 == pytest.approx(ax.transData.transform((0, 10))[1],
                                                            abs=1.0)  # fmt: skip


def test_survival_case_limits(synthetic_run_inputs: Path) -> None:
    """The off orbit: survival limits apply, the guideline; Jetson's limits are not applied."""
    fig = _figure(synthetic_run_inputs, ORBIT_COLD)
    by_title = {ax.get_title("left"): ax for ax in fig.axes}
    camera = _limits(by_title["Visible camera (JAI GOX-8901C-USB)"])
    assert camera["limit:cold:survival"] == (pytest.approx(-25.0), True)
    assert camera["limit:hot:survival"] == (pytest.approx(60.0), True)
    jetson = _limits(by_title["Jetson module (P3767)"])
    assert set(jetson) == {"limit:cold:operating", "limit:hot:operating"}
    assert not any(on for _, on in jetson.values())
    for ax in fig.axes:
        assert len(_gid(ax, "guideline:min")) == 1 and len(_gid(ax, "guideline:max")) == 1
        assert not _spans(ax, "mode")
    assert subtitle(fig).splitlines()[1].startswith(f"{ORBIT_COLD} | survival | beta=0 |")


def test_transient_with_history(synthetic_run_inputs: Path) -> None:
    """A transient: hours from the start, eclipse every orbit, no orbit-mean state."""
    fig = _figure(synthetic_run_inputs, SETTLE)
    assert fig.get_suptitle() == "Temperature over the run - on_facility"
    for ax in fig.axes:
        assert ax.get_xlabel() == "hours from start"
        assert len(_spans(ax, "eclipse")) == 8
        assert not _gid(ax, "mean_state")
        assert any(gid.startswith("limit:hot") for gid in _limits(ax))


def test_without_input_copies(synthetic_run: Path) -> None:
    """Without the copies: ids as labels, no mode bar, the summary limits drawn as applied."""
    fig = _figure(synthetic_run, ORBIT_HOT)
    assert _titles(fig) == ["jetson", "vis_camera", "swir_lens"]
    rows = {r.node: r for r in summary_rows() if r.case == ORBIT_HOT}
    for ax in fig.axes:
        assert not _spans(ax, "mode")
        row = rows[ax.get_title("left")]
        assert _limits(ax) == {
            "limit:cold:operating": (row.limit_cold_c, True),
            "limit:hot:operating": (row.limit_hot_c, True),
        }
        assert not _kind_labels(ax)
    every = _figure(synthetic_run, ORBIT_HOT, all_nodes=True)
    assert _titles(every)[-1] == "tray"


def test_long_label_is_not_clipped(tmp_path: Path) -> None:
    """An 80-character panel title is wrapped to the panel and meets no neighbour."""
    fig = _figure(long_label_run(tmp_path), ORBIT_HOT)
    long = next(t for t in _titles(fig) if t.startswith("Visible camera"))
    assert long.replace("\n", " ") == LONG_LABEL and "\n" in long
    assert_text_fits(fig)
    assert any(isinstance(t, Text) and t.get_gid() == "headline" for t in fig.findobj(Text))


def _one_node(history: History, node: str) -> History:
    """The history of one node only."""
    index = history.nodes.index(node)
    rows = tuple(HistoryRow(r.t_s, r.sunlit, r.mode, (r.temps_c[index],)) for r in history.rows)
    return History((node,), rows)


def test_one_panel_figure_fits(tmp_path: Path) -> None:
    """A one-panel chart (4.2 in wide): every title line wraps and nothing is clipped."""
    run_dir = long_label_run(tmp_path)
    view = load_run_view(run_dir, False)
    history = read_history(history_path(case_dir(run_dir, ORBIT_HOT)))
    fig = orbit_figure(view, ORBIT_HOT, _one_node(history, "vis_camera"))
    assert fig is not None and len(fig.axes) == 1
    assert len(subtitle(fig).splitlines()) >= 3
    assert_text_fits(fig)


def test_case_without_summary_rows(synthetic_run_inputs: Path) -> None:
    """No summary row and no case: no regime is known, so no limits and no regime tag."""
    view = load_run_view(synthetic_run_inputs, False)
    history = read_history(history_path(case_dir(synthetic_run_inputs, ORBIT_HOT)))
    fig = orbit_figure(view, "not_a_case", history)
    assert fig is not None
    assert fig.get_suptitle() == "Temperature over the run"
    assert subtitle(fig).splitlines()[1] == "not_a_case"
    for ax in fig.axes:
        assert not _limits(ax) and not _kind_labels(ax)


def test_true_spans() -> None:
    """Step-semantics spans."""
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    mask = np.array([True, True, False, True, True])
    assert true_spans(x, mask) == [(0.0, 2.0), (3.0, 4.0)]


def test_step_spans() -> None:
    """Row i is the step from x[i - 1] to x[i]; row 0 is not read."""
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    assert step_spans(x, np.array([True, True, False, True, True])) == [(0.0, 1.0), (2.0, 4.0)]
    assert step_spans(x, np.array([True, False, False, False, False])) == []
    assert step_spans(x, np.array([False, False, True, False, False])) == [(1.0, 2.0)]

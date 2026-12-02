"""Checks of the text of a chart, shared by the chart tests: no judging words, nothing clipped.

``long_label_run`` writes the synthetic run folder with the input copies and gives the
visible camera an 80-character label, the stress case of the layout.
"""

import re
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.transforms import Bbox

from tcs.report.tables import input_dir
from tests.report.run_folder import CASES, GRAPH, build_run

JUDGING = re.compile(r"\b(pass\w*|fail\w*|ok|violat\w*|exceed\w*|good|bad|unsafe|safe)\b", re.I)
LONG_LABEL = (
    "Visible camera (JAI GOX-8901C-USB) on the camera fixture, behind the front lens element"
)


def texts(fig: Figure) -> str:
    """All text of a figure, joined."""
    return " ".join(t.get_text() for t in fig.findobj(Text))


def subtitle(fig: Figure) -> str:
    """Text of the subtitle of a chart (gid ``subtitle``)."""
    found = [t.get_text() for t in fig.findobj(Text) if t.get_gid() == "subtitle"]
    assert len(found) == 1
    return found[0]


def long_label_run(tmp_path: Path) -> Path:
    """Synthetic run folder with input copies; the visible camera has ``LONG_LABEL``."""
    assert len(LONG_LABEL) >= 80
    run_dir = tmp_path / GRAPH / CASES
    build_run(run_dir, inputs=True)
    graph = input_dir(run_dir) / "graph.json"
    text = graph.read_text(encoding="utf-8")
    assert text.count('"label": "Visible camera"') == 1
    graph.write_text(text.replace('"label": "Visible camera"', f'"label": "{LONG_LABEL}"'),
                     encoding="utf-8")  # fmt: skip
    return run_dir


def _overlap(a: Bbox, b: Bbox) -> bool:
    """True when two boxes share more than one pixel in both directions."""
    return min(a.x1, b.x1) - max(a.x0, b.x0) > 1.0 and min(a.y1, b.y1) - max(a.y0, b.y0) > 1.0


def assert_text_fits(fig: Figure) -> None:
    """No text leaves the figure; no panel title meets another panel or panel title;
    no kind label meets an axes, another kind label or a neighbouring tick label.

    Panel titles are the left titles of the axes and the texts with gid ``panel_title``;
    the headline and the subtitle must not meet any axes either.
    """
    fig.draw_without_rendering()
    box = fig.bbox
    hidden: set[int] = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not low - 1e-9 <= tick.get_loc() <= high + 1e-9:
                    hidden |= {id(tick.label1), id(tick.label2)}
    for text in fig.findobj(Text):
        if id(text) in hidden or not text.get_visible() or not text.get_text().strip():
            continue
        ext = text.get_window_extent()
        assert ext.x0 >= box.x0 - 1 and ext.x1 <= box.x1 + 1, text.get_text()
        assert ext.y0 >= box.y0 - 1 and ext.y1 <= box.y1 + 1, text.get_text()
    axes = list(fig.axes)
    titles: list[tuple[Text, object]] = []
    for text in fig.findobj(Text):
        if not text.get_text().strip():
            continue
        if text.get_gid() == "panel_title":
            titles.append((text, text.axes))
        for ax in axes:
            if text is not ax.title and text.axes is ax and text.get_text() == ax.get_title("left"):
                titles.append((text, ax))
    assert titles
    heads = [t for t in fig.findobj(Text) if t.get_gid() in ("headline", "subtitle")]
    assert heads
    for text, owner in titles:
        ext = text.get_window_extent()
        for ax in axes:
            if ax is not owner:
                assert not _overlap(ext, ax.get_window_extent()), text.get_text()
        for other, _ in titles:
            if other is not text:
                assert not _overlap(ext, other.get_window_extent()), text.get_text()
        for head in heads:
            assert not _overlap(ext, head.get_window_extent()), text.get_text()
    for head in heads:
        for ax in axes:
            assert not _overlap(head.get_window_extent(), ax.get_window_extent()), head.get_text()
    _assert_kind_labels_clear(fig, hidden)


def _assert_kind_labels_clear(fig: Figure, hidden: set[int]) -> None:
    """Kind labels (gid ``limit_label:*``), with 2 px to spare, stay inside the figure and
    meet no axes, no y tick label, panel title or axis label, and no other kind label."""
    labels = [t for t in fig.findobj(Text) if str(t.get_gid()).startswith("limit_label:")]
    others = [
        t for ax in fig.axes for t in [*ax.get_yticklabels(), ax.yaxis.label, ax.title,
                                       ax._left_title]  # noqa: SLF001
        if id(t) not in hidden and t.get_visible() and t.get_text().strip()
    ]  # fmt: skip
    for text in labels:
        ext = text.get_window_extent().padded(2.0)
        assert fig.bbox.x0 <= ext.x0 and ext.x1 <= fig.bbox.x1, text.get_gid()
        for ax in fig.axes:
            assert not _overlap(ext, ax.get_window_extent()), text.get_gid()
        for other in others:
            assert not _overlap(ext, other.get_window_extent()), (text.get_gid(), other.get_text())
        for other in labels:
            if other is not text:
                assert not _overlap(text.get_window_extent(), other.get_window_extent()), (
                    text.get_gid()
                )

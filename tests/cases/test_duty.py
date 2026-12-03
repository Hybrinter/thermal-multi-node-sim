"""End-to-end tests of the duty outputs on the control bench (tray environment): the six
summary columns, duty.csv, modes.csv, the duty lines printed by run, and plot after run.

One module run (``execute_run``, real charts) of controlled orbits under the schemes
``latch`` and ``day_night``, an uncontrolled orbit (schedule ``on``), and transients like
the latch orbit: three whole orbits without and with history, a run with a part orbit and
a run shorter than one orbit. One test runs the solver directly: the step a controlled
orbit's first step follows.
"""

import contextlib
import io
import json
import math
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tcs.cases.run_cmd import RunRequest, execute_run
from tcs.cli import main
from tcs.inputs.load_config import load_configs
from tcs.orbit import eclipse_fraction
from tcs.report.margins_text import duty_block
from tcs.report.tables import (
    SUMMARY_COLUMNS,
    DutyTable,
    History,
    ModeRow,
    SummaryRow,
    case_dir,
    duty_path,
    history_path,
    modes_path,
    read_duty,
    read_history,
    read_modes,
    read_summary,
    summary_path,
)
from tcs.settings import Configs
from tcs.solve import OrbitSegment, mode_changes, solve_cyclic_controlled
from tcs.types import LoadSchedule
from tests.cases.conftest import LATCH_RESET_K, LATCH_TRIP_K, RunBench
from tests.test_control import PERIOD_S, _slow_bench

PLACE: dict[str, Any] = {"environment": "bench", "pose": "p", "attitude": "XVV_POS"}
ORBIT: dict[str, Any] = {**PLACE, "kind": "orbit", "beta_deg": 0.0, "flux": "bench_high",
                         "life": "bol"}  # fmt: skip
LIKE: dict[str, Any] = {"kind": "transient", "like": "latch", "start": {"end_of": "latch"}}
CASES: list[dict[str, Any]] = [
    {**ORBIT, "id": "latch", "control": "latch"},
    {**ORBIT, "id": "dn", "control": "day_night"},
    {**ORBIT, "id": "on", "schedule": "on"},
    {**LIKE, "id": "tr", "duration_orbits": 3},
    {**LIKE, "id": "trh", "duration_orbits": 3, "history": True},
    {**LIKE, "id": "part", "duration_h": 2.0},
    {**LIKE, "id": "short", "duration_h": 0.5},
]
NAME = "duty_cases"
DUTY_COLUMNS = ("control", "duty", "duty_min", "duty_max", "duty_of_sunlit",
                "switches_per_orbit")  # fmt: skip
HOT_LIMIT_C = 70.0
TRIP_C = HOT_LIMIT_C + LATCH_TRIP_K
RESET_C = HOT_LIMIT_C + LATCH_RESET_K
LINE = re.compile(r"^  (\S+)  duty (\d\.\d\d \[\d\.\d\d-\d\.\d\d\]|n/a)  (\S+)$")


@dataclass(frozen=True)
class Done:
    """The module run: run folder, printed text, run.json, configs folder."""

    run_dir: Path
    printed: str
    record: dict[str, Any]
    configs: Path

    def summary(self, case: str) -> SummaryRow:
        """First summary row of a case."""
        return next(r for r in read_summary(summary_path(self.run_dir)) if r.case == case)

    def duty(self, case: str) -> DutyTable:
        """duty.csv of a case."""
        return read_duty(duty_path(case_dir(self.run_dir, case)))

    def modes(self, case: str) -> list[ModeRow]:
        """modes.csv of a case."""
        return read_modes(modes_path(case_dir(self.run_dir, case)))

    def history(self, case: str) -> History:
        """history.csv of a case."""
        return read_history(history_path(case_dir(self.run_dir, case)))

    def entry(self, case: str) -> dict[str, Any]:
        """The case_results entry of a case."""
        return next(c for c in self.record["case_results"] if c["id"] == case)


@pytest.fixture(scope="module")
def done(
    tmp_path_factory: pytest.TempPathFactory,
    control_run_bench_writer: Callable[[Path], RunBench],
    case_file_writer: Callable[[Path, str, list[dict[str, Any]]], Path],
) -> Iterator[Done]:
    """One run of the control bench with every duty case, charts drawn."""
    folder = tmp_path_factory.mktemp("duty")
    bench = control_run_bench_writer(folder / "tool")
    cases = case_file_writer(folder / "cases", NAME, CASES)
    out = folder / "runs"
    req = RunRequest(bench.graph, cases, bench.study, bench.configs, out, 1, True,
                     bench.root / "cache", bench.root, True)  # fmt: skip
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = execute_run(req)
    run_dir = out / "chain" / NAME
    assert code == 0, buffer.getvalue()
    record = json.loads((run_dir / "run.json").read_text("utf-8"))
    yield Done(run_dir, buffer.getvalue(), record, bench.configs)


def _shares(table: DutyTable, mode: str) -> list[float]:
    """The share column of one mode."""
    index = table.modes.index(mode)
    return [row.shares[index] for row in table.rows]


def test_summary_columns(done: Done) -> None:
    """Controlled orbit, controlled transient and uncontrolled case: the six columns at
    the end, the same on every row of a case, empty without a scheme."""
    rows = read_summary(summary_path(done.run_dir))
    assert SUMMARY_COLUMNS[-6:] == DUTY_COLUMNS
    for case in ("latch", "dn", "on", "tr", "part", "short"):
        mine = [r.cells()[-6:] for r in rows if r.case == case]
        assert len(mine) == 3 and mine[0] == mine[1] == mine[2], case
    on = done.summary("on")
    assert all(getattr(on, name) is None for name in DUTY_COLUMNS)
    latch = done.summary("latch")
    assert latch.control == "latch" and latch.duty is not None
    assert latch.duty_min is not None and latch.duty_max is not None
    assert 0.0 < latch.duty_min <= latch.duty <= latch.duty_max < 1.0
    assert latch.switches_per_orbit is not None and latch.switches_per_orbit > 2.0
    # beta 0 has an eclipse and the latch scheme images ("on") in eclipse too
    assert latch.duty_of_sunlit is not None and latch.duty_of_sunlit > latch.duty
    dn = done.summary("dn")
    assert dn.control == "day_night" and dn.duty_of_sunlit == pytest.approx(1.0, abs=2e-6)
    assert dn.duty_min == dn.duty == dn.duty_max and dn.switches_per_orbit == 2.0
    tr = done.summary("tr")
    shares = _shares(done.duty("tr"), "on")
    assert tr.control == "latch" and tr.duty == shares[-1]
    assert (tr.duty_min, tr.duty_max) == (min(shares), max(shares))
    assert tr.switches_per_orbit == done.duty("tr").rows[-1].switches


def test_part_orbit_and_no_whole_orbit(done: Done) -> None:
    """A part orbit is the last row of duty.csv and is left out of the summary values; a
    run without a whole orbit has an empty duty but names its scheme."""
    table = done.duty("part")
    assert [row.orbit for row in table.rows] == [1, 2]
    part = done.summary("part")
    assert part.duty == _shares(table, "on")[0] and part.duty_min == part.duty_max == part.duty
    assert done.duty("short").rows and len(done.duty("short").rows) == 1
    short = done.summary("short")
    assert short.control == "latch"
    assert all(getattr(short, n) is None for n in DUTY_COLUMNS[1:])


def test_duty_csv(done: Done) -> None:
    """Shares add up to 1, columns in the mode order of the scheme, the window mean of
    the sunlit default mode equals the summary duty (hot-start run: to half the duty
    tolerance), the sunlit fraction against the orbit geometry."""
    configs = load_configs(done.configs).value
    assert configs is not None
    for case in ("latch", "dn", "tr", "part"):
        table = done.duty(case)
        for row in table.rows:
            assert sum(row.shares) == pytest.approx(1.0, abs=1e-5)
    assert done.duty("latch").modes == ("on", "low")
    assert done.duty("dn").modes == ("on", "off")
    latch = done.duty("latch")
    orbits = [row.orbit for row in latch.rows]
    assert orbits == list(range(orbits[0], orbits[0] + len(orbits)))
    assert orbits[-1] == done.entry("latch")["orbits"]
    mean = float(np.mean(_shares(latch, "on")))
    duty = done.summary("latch").duty
    assert duty is not None
    assert abs(mean - duty) <= configs.orbit.settle_duty_tol / 2.0 + 1e-6
    assert float(np.mean(_shares(done.duty("dn"), "on"))) == pytest.approx(
        done.summary("dn").duty, abs=1e-6
    )
    eclipse = eclipse_fraction(0.0, 410000.0)
    period = done.history("dn").rows[-1].t_s
    for case in ("latch", "dn"):
        for row in done.duty(case).rows:
            assert row.sunlit_fraction == pytest.approx(1.0 - eclipse, abs=configs.orbit.dt_s
                                                        / period)  # fmt: skip
    # day_night images exactly while sunlit: its share of "on" is the sunlit fraction
    for row in done.duty("dn").rows:
        assert row.shares[0] == pytest.approx(row.sunlit_fraction, abs=2e-6)


def _changes(history: History) -> list[int]:
    """Rows of the changes of the mode column of an orbit after its first step (row i is a
    change when its mode differs from row i - 1; row 1, the first step, is left out)."""
    modes = [row.mode for row in history.rows]
    return [i for i in range(2, len(modes)) if modes[i] != modes[i - 1]]


def test_modes_csv_of_the_latch_orbit(done: Done) -> None:
    """The rows of modes.csv are as many as the mode changes the solver counted in the last
    orbit (the last row of duty.csv); every change of the recorded modes after the first
    step appears once, at the start of its step, and a change at the first step (against
    the last step of the orbit before, which history.csv does not hold) only when the
    solver counted one there. Every trip is at or above the trip temperature of the
    rule, every release at or below the reset, the node of the rule (a) with its
    temperature from history.csv."""
    history = done.history("latch")
    rows = done.modes("latch")
    changes = _changes(history)
    assert len(rows) == done.duty("latch").rows[-1].switches and len(rows) >= 4
    first = len(rows) - len(changes)
    assert first in (0, 1)
    starts = [0] * first + [i - 1 for i in changes]
    column = history.nodes.index("a")
    last = done.entry("latch")["orbits"]
    for row, start in zip(rows, starts, strict=True):
        assert row.orbit == last and row.mode == history.rows[start + 1].mode
        assert row.t_s == pytest.approx(history.rows[start].t_s, abs=1e-3)
        assert row.node == "a"
        assert row.temp_c == pytest.approx(history.rows[start].temps_c[column], abs=1e-3)
        assert row.temp_c is not None
        if row.mode == "low":
            assert row.rule == "a_hot" and row.temp_c >= TRIP_C - 1e-3
        else:
            assert row.rule is None and row.temp_c <= RESET_C + 1e-3
    assert {row.mode for row in rows} == {"low", "on"}
    assert sum(1 for row in rows if row.mode == "on" and row.t_s > 0.0) >= 2


def test_step_before_is_the_last_step_of_the_orbit_before(configs: Configs) -> None:
    """``ControlledOrbit.step_before`` of a run of n orbits is the mode and rule of the last
    step of the same problem run for n - 1 orbits (the same hot-start run, one orbit
    shorter), and the mode ``orbit_switches`` counted the first step of the last orbit
    against; a one-orbit run has None. On this free-running latch the third orbit starts
    after a latched step and ends in a default mode, so it does not follow itself."""
    net, schedule, controller = _slow_bench(730.0)
    flat = LoadSchedule(schedule.t_s, np.zeros_like(schedule.q_w) + [3.0, 0.0, 0.0], PERIOD_S)
    runs = [
        solve_cyclic_controlled(
            net, flat, controller, 5.0, 3, 1e-9, 1e-9, n, configs.steady, configs.integrator
        )
        for n in (1, 2, 3)
    ]
    assert runs[0].step_before is None
    for prev, out in zip(runs[:-1], runs[1:], strict=True):
        res, last = out.result, prev.result
        assert res.mode is not None and res.rule is not None
        assert last.mode is not None and last.rule is not None
        assert out.step_before == (int(last.mode[-1]), int(last.rule[-1]))
        assert out.step_before is not None
        seg = OrbitSegment(res.t_s, res.temps_k, res.switch_on, res.mode, res.rule)
        assert mode_changes(seg, out.step_before[0]) == int(out.orbit_switches[-1])
    third = runs[2].result
    assert third.mode is not None and third.rule is not None
    assert runs[2].step_before == (1, 0) != (int(third.mode[-1]), int(third.rule[-1]))


def test_modes_csv_of_day_night(done: Done) -> None:
    """Two changes per orbit at the umbra edges, no rule, no node."""
    rows = done.modes("dn")
    assert [row.mode for row in rows] == ["off", "on"]
    assert all(r.rule is None and r.node is None and r.temp_c is None for r in rows)
    assert [row.switches for row in done.duty("dn").rows] == [2] * len(done.duty("dn").rows)


def test_transient_events_without_history(done: Done) -> None:
    """A transient without history writes the same modes.csv as with history (the events
    are collected while it steps), and that file matches its history; per orbit the rows
    match the switches of duty.csv."""
    folder, with_history = case_dir(done.run_dir, "tr"), case_dir(done.run_dir, "trh")
    assert not history_path(folder).exists() and history_path(with_history).exists()
    assert modes_path(folder).read_bytes() == modes_path(with_history).read_bytes()
    assert duty_path(folder).read_bytes() == duty_path(with_history).read_bytes()
    rows = done.modes("trh")
    history = done.history("trh")
    modes = [row.mode for row in history.rows]
    changes = [i for i in range(2, len(modes)) if modes[i] != modes[i - 1]]
    assert [r.t_s for r in rows] == pytest.approx([history.rows[i - 1].t_s for i in changes],
                                                  abs=1e-3)  # fmt: skip
    per_orbit = [sum(1 for r in rows if r.orbit == o) for o in (1, 2, 3)]
    assert per_orbit == [row.switches for row in done.duty("tr").rows]


def test_run_json_entries(done: Done) -> None:
    """tcs-run/4: the duty keys with the summary values; mode_share by name."""
    assert done.record["schema"] == "tcs-run/4"
    latch, on, short = done.entry("latch"), done.entry("on"), done.entry("short")
    row = done.summary("latch")
    assert latch["control"] == "latch"
    for key in DUTY_COLUMNS[1:]:
        assert latch[key] == pytest.approx(getattr(row, key), rel=1e-5, abs=1e-6)
    assert set(latch["mode_share"]) == {"on", "low"}
    assert latch["mode_share"]["on"] == latch["duty"]
    assert math.fsum(latch["mode_share"].values()) == pytest.approx(1.0)
    assert all(on[key] is None for key in (*DUTY_COLUMNS, "mode_share"))
    assert short["control"] == "latch" and short["duty"] is None and short["mode_share"] is None
    assert done.entry("tr")["mode_share"]["on"] == done.entry("tr")["duty"]


def test_printed_duty_lines(done: Done) -> None:
    """After the margins block one line per controlled case, in case order, made from
    the tables alone."""
    expected = duty_block(read_summary(summary_path(done.run_dir)))
    assert [LINE.match(line).group(1) for line in expected] == [  # type: ignore[union-attr]
        "latch", "dn", "tr", "trh", "part", "short",
    ]  # fmt: skip
    lines = done.printed.splitlines()
    start = lines.index(expected[0])
    assert lines[start : start + len(expected)] == expected
    assert lines[start - 1].startswith("  bench ")  # the last line of the margins block
    row = done.summary("latch")
    assert row.duty is not None and row.duty_min is not None and row.duty_max is not None
    assert expected[0] == (
        f"  latch  duty {row.duty:.2f} [{row.duty_min:.2f}-{row.duty_max:.2f}]  latch"
    )
    assert expected[-1] == "  short  duty n/a  latch"


def test_plot_after_run(done: Done, capsys: pytest.CaptureFixture[str]) -> None:
    """plot redraws the same charts from the tables: same files, same bytes, the same
    duty lines from summary.csv; the tables are left as they are."""

    def files(suffix: str) -> dict[str, bytes]:
        """Files of the run folder with a suffix, by relative path."""
        return {p.relative_to(done.run_dir).as_posix(): p.read_bytes()
                for p in done.run_dir.rglob(f"*{suffix}")}  # fmt: skip

    charts, tables = files(".png"), files(".csv")
    assert "cases/latch/charts/history.png" in charts
    assert "cases/trh/charts/history.png" in charts
    before = duty_block(read_summary(summary_path(done.run_dir)))
    assert main(["plot", str(done.run_dir)]) == 0
    assert f"{len(charts)} charts" in capsys.readouterr().out
    assert files(".png") == charts and files(".csv") == tables
    assert duty_block(read_summary(summary_path(done.run_dir))) == before

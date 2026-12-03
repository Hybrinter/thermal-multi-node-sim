"""Tests of the synthetic run folder helper."""

from pathlib import Path

from tcs.inputs.case_schema import CaseKind
from tcs.report.tables import (
    case_dir,
    duty_path,
    history_path,
    margin_rows,
    margins_path,
    modes_path,
    peaks_path,
    read_duty,
    read_history,
    read_margins,
    read_modes,
    read_peaks,
    read_summary,
    summary_path,
)
from tests.report.run_folder import (
    CASE_IDS,
    CONTROLLED,
    HISTORY_CASES,
    NODES,
    ORBIT_HOT,
    PEAK_CASES,
    SETTLE,
    SETTLE_ORBITS,
    duty_table,
    history_of,
    mode_rows,
    peak_rows,
    settle_orbit,
    summary_rows,
)


def test_every_file_reads_back(synthetic_run: Path) -> None:
    """Every table of the run folder reads back to the rows the helper built."""
    assert (synthetic_run / "run.json").is_file()
    summary = read_summary(summary_path(synthetic_run))
    assert summary == summary_rows()
    assert read_margins(margins_path(synthetic_run)) == margin_rows(summary)
    for case in HISTORY_CASES:
        assert read_history(history_path(case_dir(synthetic_run, case))) == history_of(case)
    for case in PEAK_CASES:
        assert read_peaks(peaks_path(case_dir(synthetic_run, case))) == peak_rows(case)
    for case in CONTROLLED:
        folder = case_dir(synthetic_run, case)
        assert read_duty(duty_path(folder)) == duty_table(case)
        assert read_modes(modes_path(folder)) == mode_rows(case)
    assert {row.case for row in summary} == set(CASE_IDS)
    assert {row.case for row in summary if row.control is not None} == set(CONTROLLED)


def test_run_is_consistent(synthetic_run: Path) -> None:
    """Orbit peaks are inside the bounds; the settling run settles before its end."""
    margins = read_margins(margins_path(synthetic_run))
    assert len(margins) == 2 * len(NODES)
    for row in margins:
        assert row.peak_max_c is not None and row.peak_min_c is not None
        if row.bound_hot_c is not None:
            assert row.peak_max_c < row.bound_hot_c
        if row.bound_cold_c is not None:
            assert row.peak_min_c > row.bound_cold_c
    assert 1 < settle_orbit() < SETTLE_ORBITS
    last = [row for row in peak_rows(SETTLE) if row.orbit == SETTLE_ORBITS]
    assert all(row.settled for row in last)
    history = history_of(ORBIT_HOT)
    assert any(row.sunlit for row in history.rows) and not all(r.sunlit for r in history.rows)
    kinds = {row.kind for row in read_summary(summary_path(synthetic_run))}
    assert kinds == set(CaseKind)
    assert Path(synthetic_run).name == "synthetic_cases"

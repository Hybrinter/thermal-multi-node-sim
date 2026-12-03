"""The result tables of a run: paths, writers and readers (spec 6).

This module is the one place that writes or parses a result table. The run writes with
it and the charts read with it. It re-exports the row classes (``table_rows``,
``flow_rows``), the cell formatter (``table_cells.fmt_float``), ``margin_rows``
(``table_margins``) and ``sorted_summary`` (``table_summary``), so callers import
everything from here.

Files, under ``run_dir = runs/<graph>/<cases>/``:
    ``summary.csv``                       ``SummaryRow``
    ``margins.csv``                       ``MarginRow``
    ``input/``                            copies of the inputs
    ``charts/margins_<environment>.png``  the margins chart of an environment
    ``cases/<case id>/history.csv``       ``History`` / ``HistoryRow``
    ``cases/<case id>/peaks.csv``         ``PeakRow`` (transient)
    ``cases/<case id>/duty.csv``          ``DutyTable`` / ``DutyRow`` (controlled orbit,
                                          transient)
    ``cases/<case id>/modes.csv``         ``ModeRow`` (controlled orbit, transient)
    ``cases/<case id>/state.json``        end state (orbit, transient)
    ``cases/<case id>/flows.csv``         ``FlowRow`` (orbit, transient); a bound case
                                          has ``flows_<flux>.csv``, one per flux set
    ``cases/<case id>/heatflow.html``     heat-flow page; ``heatflow_<flux>.html`` likewise
    ``cases/<case id>/charts/``           charts of the case

Non-obvious behaviour:
    - Text is UTF-8 (ASCII in practice), ``\\n`` line ends on every platform, one header
      row, ``,`` separated, no quoting (a cell with ``,`` or a quote raises), and a final
      line end. Same rows, same bytes.
    - Rows are written in the order given; writers do not sort (``sorted_summary`` gives
      the file order of ``summary.csv``).
    - A reader checks the header against the expected columns and raises ValueError
      naming the file when they differ; a history header must start with the three fixed
      columns, the node ids follow; a duty header with its three fixed columns, then one
      ``share_<mode>`` column per mode.
    - The path functions only join names; they create nothing. The writers create the
      parent folders.

Satisfies: spec 3.3, 3.4, 6 (thermal tool redesign).
"""

from collections.abc import Sequence
from pathlib import Path

from .flow_rows import FLOW_COLUMNS, FlowKind, FlowRow, flow_kind_word, parse_flow_kind
from .table_cells import FloatKind, fmt_float
from .table_margins import margin_rows
from .table_rows import (
    DUTY_FIXED_COLUMNS,
    HISTORY_FIXED_COLUMNS,
    MARGIN_COLUMNS,
    MODE_COLUMNS,
    PEAK_COLUMNS,
    SHARE_PREFIX,
    SUMMARY_COLUMNS,
    DutyRow,
    DutyTable,
    History,
    HistoryRow,
    MarginRow,
    ModeRow,
    PeakRow,
    SummaryRow,
    case_kind_word,
    parse_case_kind,
)
from .table_summary import sorted_summary

__all__ = [
    "DUTY_FIXED_COLUMNS",
    "FLOW_COLUMNS",
    "HISTORY_FIXED_COLUMNS",
    "MARGIN_COLUMNS",
    "MODE_COLUMNS",
    "PEAK_COLUMNS",
    "SHARE_PREFIX",
    "SUMMARY_COLUMNS",
    "DutyRow",
    "DutyTable",
    "FloatKind",
    "FlowKind",
    "FlowRow",
    "History",
    "HistoryRow",
    "MarginRow",
    "ModeRow",
    "PeakRow",
    "SummaryRow",
    "case_charts_dir",
    "case_dir",
    "case_kind_word",
    "duty_path",
    "flow_kind_word",
    "flows_path",
    "fmt_float",
    "heatflow_page_path",
    "history_path",
    "input_dir",
    "margin_rows",
    "margins_path",
    "modes_path",
    "parse_case_kind",
    "parse_flow_kind",
    "peaks_path",
    "read_duty",
    "read_flows",
    "read_history",
    "read_margins",
    "read_modes",
    "read_peaks",
    "read_summary",
    "run_charts_dir",
    "sorted_summary",
    "state_path",
    "summary_path",
    "write_duty",
    "write_flows",
    "write_history",
    "write_margins",
    "write_modes",
    "write_peaks",
    "write_summary",
]

CASES_DIR = "cases"
CHARTS_DIR = "charts"


def summary_path(run_dir: Path) -> Path:
    """``<run_dir>/summary.csv``. Inputs: run_dir (Path): ``runs/<graph>/<cases>``."""
    return run_dir / "summary.csv"


def margins_path(run_dir: Path) -> Path:
    """``<run_dir>/margins.csv``. Inputs: run_dir (Path). Outputs: Path."""
    return run_dir / "margins.csv"


def input_dir(run_dir: Path) -> Path:
    """``<run_dir>/input/``, the copies of the inputs. Inputs: run_dir (Path)."""
    return run_dir / "input"


def run_charts_dir(run_dir: Path) -> Path:
    """``<run_dir>/charts/``, the margins charts ``margins_<environment>.png``.

    Inputs: run_dir (Path). Outputs: Path.
    """
    return run_dir / CHARTS_DIR


def case_dir(run_dir: Path, case_id: str) -> Path:
    """``<run_dir>/cases/<case id>/``. Inputs: run_dir (Path); case_id (str)."""
    return run_dir / CASES_DIR / case_id


def history_path(case: Path) -> Path:
    """``<case dir>/history.csv``. Inputs: case (Path): ``case_dir``. Outputs: Path."""
    return case / "history.csv"


def peaks_path(case: Path) -> Path:
    """``<case dir>/peaks.csv``. Inputs: case (Path): ``case_dir``. Outputs: Path."""
    return case / "peaks.csv"


def duty_path(case: Path) -> Path:
    """``<case dir>/duty.csv``. Inputs: case (Path): ``case_dir``. Outputs: Path."""
    return case / "duty.csv"


def modes_path(case: Path) -> Path:
    """``<case dir>/modes.csv``. Inputs: case (Path): ``case_dir``. Outputs: Path."""
    return case / "modes.csv"


def state_path(case: Path) -> Path:
    """``<case dir>/state.json``. Inputs: case (Path): ``case_dir``. Outputs: Path."""
    return case / "state.json"


def flows_path(case: Path, flux: str | None) -> Path:
    """Flow table of a case: ``flows.csv``, or ``flows_<flux>.csv`` for a bound.

    Inputs: case (Path): ``case_dir``; flux (str | None): the flux set of a bound case;
        None for an orbit or a transient (one flux set). Outputs: Path.
    """
    return case / ("flows.csv" if flux is None else f"flows_{flux}.csv")


def heatflow_page_path(case: Path, flux: str | None) -> Path:
    """Heat-flow page of a case: ``heatflow.html``, or ``heatflow_<flux>.html`` for a bound.

    Inputs: case (Path): ``case_dir``; flux (str | None): as for ``flows_path``.
    Outputs: Path.
    """
    return case / ("heatflow.html" if flux is None else f"heatflow_{flux}.html")


def case_charts_dir(case: Path) -> Path:
    """``<case dir>/charts/``. Inputs: case (Path): ``case_dir``. Outputs: Path."""
    return case / CHARTS_DIR


def _write(path: Path, header: Sequence[str], lines: Sequence[list[str]]) -> None:
    """Write one CSV table.

    Inputs: path (Path): parent folders are created; header (Sequence[str]);
        lines (Sequence[list[str]]): cells per data line. Outputs: None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(",".join(cells) + "\n" for cells in [list(header), *lines])
    path.write_text(text, encoding="utf-8", newline="\n")


def _read(path: Path) -> tuple[list[str], list[list[str]]]:
    """Read one CSV table.

    Inputs: path (Path). Outputs: (header, data lines as cell lists).
    Notes: raises ValueError when the file is empty or a line has the wrong cell count.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"table '{path}' is empty; run the case again.")
    header = lines[0].split(",")
    rows = [line.split(",") for line in lines[1:] if line != ""]
    for number, cells in enumerate(rows, start=2):
        if len(cells) != len(header):
            raise ValueError(
                f"table '{path}' line {number} has {len(cells)} cells, the header "
                f"{len(header)}; the file is damaged, run the case again."
            )
    return header, rows


def _check_header(path: Path, header: list[str], expected: Sequence[str]) -> None:
    """Raise ValueError when a header differs.

    Inputs: path (Path); header (list[str]); expected (Sequence[str]). Outputs: None.
    """
    if tuple(header) != tuple(expected):
        raise ValueError(
            f"table '{path}' has the columns {header}, expected {list(expected)}; it was "
            "written by another tool version, run the case again."
        )


def write_summary(path: Path, rows: Sequence[SummaryRow]) -> None:
    """Write ``summary.csv``. Inputs: path (Path); rows (Sequence[SummaryRow])."""
    _write(path, SUMMARY_COLUMNS, [row.cells() for row in rows])


def read_summary(path: Path) -> list[SummaryRow]:
    """Read ``summary.csv``. Inputs: path (Path). Outputs: list[SummaryRow]."""
    header, lines = _read(path)
    _check_header(path, header, SUMMARY_COLUMNS)
    return [SummaryRow.from_cells(cells) for cells in lines]


def write_margins(path: Path, rows: Sequence[MarginRow]) -> None:
    """Write ``margins.csv``. Inputs: path (Path); rows (Sequence[MarginRow])."""
    _write(path, MARGIN_COLUMNS, [row.cells() for row in rows])


def read_margins(path: Path) -> list[MarginRow]:
    """Read ``margins.csv``. Inputs: path (Path). Outputs: list[MarginRow]."""
    header, lines = _read(path)
    _check_header(path, header, MARGIN_COLUMNS)
    return [MarginRow.from_cells(cells) for cells in lines]


def write_history(path: Path, history: History) -> None:
    """Write ``history.csv``.

    Inputs: path (Path); history (History). Outputs: None.
    Notes: raises ValueError when a row has a different number of temperatures than
    ``history.nodes``.
    """
    width = len(history.nodes)
    for row in history.rows:
        if len(row.temps_c) != width:
            raise ValueError(
                f"history '{path}': a row has {len(row.temps_c)} temperatures for {width} nodes."
            )
    header = [*HISTORY_FIXED_COLUMNS, *history.nodes]
    _write(path, header, [row.cells() for row in history.rows])


def read_history(path: Path) -> History:
    """Read ``history.csv``. Inputs: path (Path). Outputs: History."""
    header, lines = _read(path)
    fixed = len(HISTORY_FIXED_COLUMNS)
    _check_header(path, header[:fixed], HISTORY_FIXED_COLUMNS)
    rows = tuple(HistoryRow.from_cells(cells) for cells in lines)
    return History(tuple(header[fixed:]), rows)


def write_peaks(path: Path, rows: Sequence[PeakRow]) -> None:
    """Write ``peaks.csv``. Inputs: path (Path); rows (Sequence[PeakRow]): by orbit, node."""
    _write(path, PEAK_COLUMNS, [row.cells() for row in rows])


def read_peaks(path: Path) -> list[PeakRow]:
    """Read ``peaks.csv``. Inputs: path (Path). Outputs: list[PeakRow]."""
    header, lines = _read(path)
    _check_header(path, header, PEAK_COLUMNS)
    return [PeakRow.from_cells(cells) for cells in lines]


def write_duty(path: Path, table: DutyTable) -> None:
    """Write ``duty.csv``.

    Inputs: path (Path); table (DutyTable). Outputs: None.
    Notes: raises ValueError when a row has a different number of shares than
    ``table.modes``.
    """
    width = len(table.modes)
    for row in table.rows:
        if len(row.shares) != width:
            raise ValueError(f"duty '{path}': a row has {len(row.shares)} shares, {width} modes.")
    header = [*DUTY_FIXED_COLUMNS, *(SHARE_PREFIX + mode for mode in table.modes)]
    _write(path, header, [row.cells() for row in table.rows])


def read_duty(path: Path) -> DutyTable:
    """Read ``duty.csv``. Inputs: path (Path). Outputs: DutyTable."""
    header, lines = _read(path)
    fixed = len(DUTY_FIXED_COLUMNS)
    _check_header(path, header[:fixed], DUTY_FIXED_COLUMNS)
    shares = header[fixed:]
    if not shares or not all(name.startswith(SHARE_PREFIX) for name in shares):
        raise ValueError(
            f"table '{path}' has the columns {header}, expected {list(DUTY_FIXED_COLUMNS)} "
            f"and '{SHARE_PREFIX}<mode>' columns; run the case again."
        )
    modes = tuple(name[len(SHARE_PREFIX) :] for name in shares)
    return DutyTable(modes, tuple(DutyRow.from_cells(cells) for cells in lines))


def write_modes(path: Path, rows: Sequence[ModeRow]) -> None:
    """Write ``modes.csv``. Inputs: path (Path); rows (Sequence[ModeRow]): in time order."""
    _write(path, MODE_COLUMNS, [row.cells() for row in rows])


def read_modes(path: Path) -> list[ModeRow]:
    """Read ``modes.csv``. Inputs: path (Path). Outputs: list[ModeRow]."""
    header, lines = _read(path)
    _check_header(path, header, MODE_COLUMNS)
    return [ModeRow.from_cells(cells) for cells in lines]


def write_flows(path: Path, rows: Sequence[FlowRow]) -> None:
    """Write ``flows.csv`` or ``flows_<flux>.csv``. Inputs: path (Path); rows."""
    _write(path, FLOW_COLUMNS, [row.cells() for row in rows])


def read_flows(path: Path) -> list[FlowRow]:
    """Read ``flows.csv`` or ``flows_<flux>.csv``. Inputs: path (Path). Outputs: list[FlowRow]."""
    header, lines = _read(path)
    _check_header(path, header, FLOW_COLUMNS)
    return [FlowRow.from_cells(cells) for cells in lines]

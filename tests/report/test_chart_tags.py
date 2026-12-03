"""Tests of the condition tag lines of the charts, on the synthetic run folder."""

import dataclasses
from pathlib import Path

from tcs.inputs.case_schema import CaseKind
from tcs.report.chart_common import RunView
from tcs.report.chart_tags import case_tags, fmt_number, panel_tags
from tcs.report.limits import Regime
from tcs.report.plot import load_run_view
from tcs.report.table_rows import SummaryRow
from tests.report.chart_text import JUDGING
from tests.report.run_folder import ENVIRONMENT, ORBIT_COLD, ORBIT_HOT, POWER_LOSS, SETTLE


def _orbit_rows(view: RunView, regime: Regime) -> list[SummaryRow]:
    """The orbit rows of the synthetic summary in one regime."""
    return [r for r in view.summary if r.kind is CaseKind.ORBIT and r.regime is regime]


def test_fmt_number() -> None:
    """No trailing .0; negative and fractional values kept; no negative zero."""
    assert [fmt_number(v) for v in (75.0, -75.0, 0.0, -0.0, 0.5, 72.0, 12.25)] == [
        "75", "-75", "0", "0", "0.5", "72", "12.25",
    ]  # fmt: skip


def test_orbit_case_tags(synthetic_run_inputs: Path) -> None:
    """An orbit case: id, regime, beta, flux, life; a control scheme in place of the
    schedule, with its achieved duty marked as a result."""
    view = load_run_view(synthetic_run_inputs, False)
    assert case_tags(view, ORBIT_HOT) == (
        "of_imaging_hot | operating | beta=75 | flux=high_combined | control=latch | "
        "duty=0.64 out | life=eol"
    )
    assert case_tags(view, ORBIT_COLD) == (
        "of_off_cold | survival | beta=0 | flux=low_olr | schedule=off | life=bol"
    )


def test_duty_tag_rounding_and_empty(synthetic_run_inputs: Path) -> None:
    """The duty tag is two decimals of the table cell; an empty duty cell reads n/a; a
    case without a scheme has no control or duty tag."""
    view = load_run_view(synthetic_run_inputs, False)
    rows = [
        dataclasses.replace(r, duty=0.374999 if r.case == ORBIT_HOT else None)
        if r.control is not None else r
        for r in view.summary
    ]  # fmt: skip
    changed = dataclasses.replace(view, summary=tuple(rows))
    assert " | control=latch | duty=0.37 out | " in case_tags(changed, ORBIT_HOT)
    assert " | control=latch | duty=n/a out | " in case_tags(changed, SETTLE)
    assert "control=" not in case_tags(changed, ORBIT_COLD)
    assert "duty=" not in case_tags(changed, POWER_LOSS)


def test_transient_tags(synthetic_run_inputs: Path) -> None:
    """Transients: the start and the stop follow the resolved point."""
    view = load_run_view(synthetic_run_inputs, False)
    assert case_tags(view, SETTLE).endswith(
        " | control=latch | duty=0.64 out | life=eol | start=20 C | until settled"
    )
    assert case_tags(view, POWER_LOSS) == (
        "of_power_loss | survival | beta=0 | flux=low_olr | schedule=off | life=bol | "
        "start=end of of_imaging_cold | 72 h"
    )


def test_like_values_without_summary_rows(synthetic_run_inputs: Path) -> None:
    """Without summary rows a transient with ``like`` shows the inherited values, and
    the regime from its schedule; a control scheme without its duty (no summary row)."""
    view = dataclasses.replace(load_run_view(synthetic_run_inputs, False), summary=())
    assert view.cases[SETTLE].like == "of_imaging_b0_hot"
    assert case_tags(view, SETTLE) == (
        "of_imaging_settle | operating | beta=0 | flux=high_combined | control=latch | "
        "life=eol | start=20 C | until settled"
    )
    assert case_tags(view, POWER_LOSS).startswith(
        "of_power_loss | survival | beta=0 | flux=low_olr | schedule=off | life=bol |"
    )


def test_unknown_values_are_left_out(synthetic_run: Path) -> None:
    """Without the case-file copy no start or stop; an unknown case is its id alone."""
    view = load_run_view(synthetic_run, False)
    assert case_tags(view, POWER_LOSS).endswith(" | life=bol")
    assert case_tags(view, "not_a_case") == "not_a_case"


def test_panel_tags(synthetic_run_inputs: Path) -> None:
    """Regime word, then the betas and flux sets of the orbit rows of the panel."""
    view = load_run_view(synthetic_run_inputs, False)
    assert panel_tags(view, ENVIRONMENT, Regime.OPERATING) == (
        "operating | beta=75 | flux=high_combined"
    )
    assert panel_tags(view, ENVIRONMENT, Regime.SURVIVAL) == "survival | beta=0 | flux=low_olr"
    assert panel_tags(view, "elsewhere", Regime.SURVIVAL) == "survival"
    for text in (panel_tags(view, ENVIRONMENT, r) for r in Regime):
        assert not JUDGING.search(text) and text.isascii()


def test_panel_tags_several_values(synthetic_run_inputs: Path) -> None:
    """Up to four values listed ascending; beyond four a beta range and a flux count."""
    view = load_run_view(synthetic_run_inputs, False)
    base = _orbit_rows(view, Regime.OPERATING)[0]
    three = [dataclasses.replace(base, beta_deg=b, flux=f)
             for b, f in ((75.0, "b"), (-75.0, "a"), (0.0, "b"))]  # fmt: skip
    assert panel_tags(dataclasses.replace(view, summary=tuple(three)), ENVIRONMENT,
                      Regime.OPERATING) == "operating | beta=-75, 0, 75 | flux=a, b"  # fmt: skip
    five = [dataclasses.replace(base, beta_deg=float(b), flux=f"f{b}")
            for b in (-60, -30, 0, 30, 60)]  # fmt: skip
    assert panel_tags(dataclasses.replace(view, summary=tuple(five)), ENVIRONMENT,
                      Regime.OPERATING) == "operating | beta=-60..60 | flux=5 sets"  # fmt: skip


def test_panel_without_orbit_cases(synthetic_run_inputs: Path) -> None:
    """Bound rows only: the regime word alone."""
    view = load_run_view(synthetic_run_inputs, False)
    bounds = tuple(r for r in view.summary if r.kind is not CaseKind.ORBIT)
    trimmed = dataclasses.replace(view, summary=bounds)
    assert panel_tags(trimmed, ENVIRONMENT, Regime.OPERATING) == "operating"

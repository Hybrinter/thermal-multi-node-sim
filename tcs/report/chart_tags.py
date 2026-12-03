"""Condition tags: the compact line that names the conditions of a case or a panel.

``case_tags`` gives the tag line of one case (history and peaks charts); ``panel_tags``
the tag line of one margins panel (an environment and regime). Tags are separated by
``" | "`` and written ``key=value`` where a key helps.

Non-obvious behaviour:
    - Case line: ``<case id> | <operating|survival> | beta=<deg> | flux=<set> |
      schedule=<name> | life=<bol|eol>``, then for a transient its
      start (``start=20 C``, ``start=end of <case>``, ``start=state file``) and its stop
      (``72 h``, ``<n> orbits``, ``until settled``).
    - A case with a control scheme shows ``control=<id> | duty=0.37 out`` in place of
      the schedule tag: the duty of its summary rows to two decimals (rounded from the
      table cell, as the ``run`` duty lines are), ``n/a`` when that cell is empty; the
      word ``out`` marks the duty as a result, not an input. Without summary rows (the
      case-file copy only) the duty is not known and only ``control=<id>`` is shown.
    - The values are the resolved values of the case: the summary rows of the case first
      (written by the run after ``like`` was applied), else the case-file copy with
      ``like`` applied (``case_schema.resolve_cases``, done in ``plot.load_run_view``).
      The regime comes from the summary rows, else from the schedule of the copy
      (``limits.regime_of``). The start and stop come from the case-file copy only. A
      tag whose value is not known is left out.
    - Panel line: ``<operating|survival> | beta=<values> | flux=<values>`` over the
      ``orbit`` rows of the summary of that environment and regime (the rows behind the
      repeating-orbit ranges). Up to ``MAX_LISTED`` distinct values are listed in ascending order;
      beyond that beta is shown as ``<min>..<max>`` and flux as ``<n> sets``. A panel
      without orbit rows has the regime word alone.
    - Numbers are written without a trailing ``.0`` (``fmt_number``).

Functions: fmt_number, case_tags, panel_tags.

Satisfies: spec 6 charts (thermal tool redesign).
"""

from collections.abc import Sequence

from ..inputs.case_schema import CaseDef, CaseKind, StartKind
from .chart_common import RunView, case_rows
from .limits import Regime, regime_of, regime_word
from .table_cells import FloatKind, fmt_float

SEPARATOR = " | "
MAX_LISTED = 4
RESULT_WORD = "out"
SHARE = FloatKind.SHARE


def fmt_number(value: float) -> str:
    """A number without a trailing ``.0``: 75.0 -> ``75``, -0.0 -> ``0``, 0.5 -> ``0.5``.

    Inputs: value (float). Outputs: str.
    """
    text = f"{value:.6g}"
    return "0" if text in ("-0", "0") else text


def _transient_tags(case: CaseDef) -> list[str]:
    """Start and stop tags of a transient (empty for any other kind)."""
    out: list[str] = []
    if case.kind is not CaseKind.TRANSIENT:
        return out
    start = case.start
    if start is not None:
        if start.kind is StartKind.UNIFORM and start.uniform_k is not None:
            out.append(f"start={fmt_number(round(start.uniform_k - 273.15, 3))} C")
        elif start.kind is StartKind.END_OF and start.end_of is not None:
            out.append(f"start=end of {start.end_of}")
        elif start.kind is StartKind.STATE_FILE:
            out.append("start=state file")
    if case.duration_s is not None:
        out.append(f"{fmt_number(case.duration_s / 3600.0)} h")
    elif case.duration_orbits is not None:
        out.append(f"{case.duration_orbits} orbits")
    elif case.until_settled is not None:
        out.append("until settled")
    return out


def case_tags(view: RunView, case_id: str) -> str:
    """Tag line of one case (see the module docstring).

    Inputs: view (RunView); case_id (str). Outputs: str: never empty (the id at least).
    """
    row = next(iter(case_rows(view, case_id).values()), None)
    case = view.cases.get(case_id)
    tags = [case_id]
    if row is not None:
        tags.append(regime_word(row.regime))
    elif case is not None and case.kind in (CaseKind.ORBIT, CaseKind.TRANSIENT):
        tags.append(regime_word(regime_of(case.schedule)))
    beta = row.beta_deg if row is not None else None if case is None else case.beta_deg
    flux = row.flux if row is not None else None if case is None else case.flux
    schedule = row.schedule if row is not None else None if case is None else case.schedule
    control = row.control if row is not None else None if case is None else case.control
    life: str | None = None
    if row is not None:
        life = row.life
    elif case is not None and case.life is not None:
        life = case.life.value.lower()
    if beta is not None:
        tags.append(f"beta={fmt_number(beta)}")
    if flux:
        tags.append(f"flux={flux}")
    if control:
        tags.append(f"control={control}")
        if row is not None:
            duty = "n/a" if row.duty is None else f"{float(fmt_float(row.duty, SHARE)):.2f}"
            tags.append(f"duty={duty} {RESULT_WORD}")
    elif schedule:
        tags.append(f"schedule={schedule}")
    if life:
        tags.append(f"life={life}")
    if case is not None:
        tags += _transient_tags(case)
    return SEPARATOR.join(tags)


def _listed(values: Sequence[float]) -> str:
    """Distinct numbers ascending, or ``min..max`` beyond ``MAX_LISTED``."""
    distinct = sorted(set(values))
    if len(distinct) > MAX_LISTED:
        return f"{fmt_number(distinct[0])}..{fmt_number(distinct[-1])}"
    return ", ".join(fmt_number(v) for v in distinct)


def panel_tags(view: RunView, environment: str, regime: Regime) -> str:
    """Tag line of a margins panel (see the module docstring).

    Inputs: view (RunView); environment (str); regime (Regime). Outputs: str.
    """
    rows = [
        row for row in view.summary
        if row.kind is CaseKind.ORBIT and row.environment == environment
        and row.regime is regime
    ]  # fmt: skip
    tags = [regime_word(regime)]
    betas = [row.beta_deg for row in rows if row.beta_deg is not None]
    if betas:
        tags.append(f"beta={_listed(betas)}")
    fluxes = sorted({row.flux for row in rows if row.flux})
    if len(fluxes) > MAX_LISTED:
        tags.append(f"flux={len(fluxes)} sets")
    elif fluxes:
        tags.append(f"flux={', '.join(fluxes)}")
    return SEPARATOR.join(tags)

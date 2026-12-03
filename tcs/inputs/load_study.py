"""Read a parsed ``study.json`` into ``Study``.

Non-obvious behaviour:
    - A flux set's ``side`` is the word ``high`` or ``low``; ``solar_w_per_m2`` is
      optional (left out: the window extreme of the side).
    - ``mission_window`` holds ``start`` and ``end`` written ``YYYY-MM-DD``; another
      form is S2. ``end`` before ``start`` is rule S5, not a load failure.
    - A schedule is ``constant`` and needs ``mode``. The fixed imaging window was
      removed: kind ``noon_window`` and the keys ``on_mode``, ``off_mode`` and ``duty``
      are S2 with their own message (a case selects a control scheme of the graph with
      ``control`` instead).
    - ``guideline_c`` (``min`` / ``max`` in deg C) is stored in kelvin.
    - The old keys ``coatings`` and ``numerics`` are unknown keys (S2) like any other.

Functions: read_study.

Satisfies: spec 4.2, 5.8, rules S1 and S2 (thermal tool redesign).
"""

from ..types import Severity, Side
from .graph_schema import NO_PROVENANCE
from .load_graph import check_schema
from .load_json import Json
from .load_reader import PLACEHOLDER_DATE, Fields, Sink
from .study_schema import (
    FluxSet,
    Guideline,
    MissionWindow,
    Orbit,
    Schedule,
    ScheduleKind,
    Study,
)

STUDY_SCHEMA = "tcs-study/1"
SCHEDULE_KINDS = {"constant": ScheduleKind.CONSTANT}
SIDES = {"high": Side.HIGH, "low": Side.LOW}
REMOVED_KIND = "noon_window"
REMOVED_KEYS = ("on_mode", "off_mode", "duty")
WINDOW_REMOVED = (
    "the fixed imaging window was removed; a case now selects a control scheme of the "
    "graph with 'control'"
)


def _read_flux_set(sink: Sink, fid: str, raw: Json, path: str) -> FluxSet:
    """Read one flux set. Inputs: sink; fid (str); raw; path. Outputs: FluxSet."""
    f = Fields(sink, raw, path)
    side = f.word("side", SIDES) or Side.HIGH
    flux = FluxSet(
        fid,
        side,
        f.number("albedo"),
        f.number("olr_w_per_m2"),
        f.opt_number("solar_w_per_m2"),
        f.prov(),
    )
    f.done()
    return flux


def _read_window(f: Fields) -> MissionWindow:
    """Read ``mission_window``. Inputs: f (Fields). Outputs: MissionWindow."""
    window = MissionWindow(f.date("start"), f.date("end"), f.prov())
    f.done()
    return window


def _check_removed(sink: Sink, f: Fields) -> bool:
    """S2 for kind ``noon_window`` and each key of the removed window.

    Inputs: sink (Sink); f (Fields): the schedule. Outputs: bool: True when the kind is
        ``noon_window``. Notes: the keys are marked read, so ``done`` does not report
        them again as unknown.
    """
    removed = f.data.get("kind") == REMOVED_KIND
    if removed:
        f.has("kind")
        sink.add("S2", Severity.ERROR, f.at("kind"), f"kind '{REMOVED_KIND}': {WINDOW_REMOVED}.")
    for key in REMOVED_KEYS:
        if key in f.data:
            f.has(key)
            sink.add("S2", Severity.ERROR, f.at(key), f"key '{key}': {WINDOW_REMOVED}.")
    return removed


def _read_schedule(sink: Sink, sid: str, raw: Json, path: str) -> Schedule:
    """Read one schedule. Inputs: sink; sid (str); raw; path. Outputs: Schedule."""
    f = Fields(sink, raw, path)
    if _check_removed(sink, f):
        mode = f.opt_text("mode") or ""
    else:
        f.word("kind", SCHEDULE_KINDS)
        mode = f.text("mode")
    schedule = Schedule(sid, ScheduleKind.CONSTANT, mode, f.prov())
    f.done()
    return schedule


def read_study(sink: Sink, raw: Json) -> Study:
    """Read a whole parsed study file.

    Inputs: sink (Sink); raw (Json). Outputs: Study; meaningful only when
    ``sink.failed`` is False.
    """
    f = Fields(sink, raw, "")
    check_schema(f, STUDY_SCHEMA)
    description = f.text("description")
    g = f.sub("orbit")
    orbit = Orbit(0.0, False, f.prov())
    if g is not None:
        orbit = Orbit(g.number("altitude_m"), g.boolean("albedo_sza_correction"), g.prov())
        g.done()
    solar_constant = f.number("solar_constant_w_per_m2")
    g = f.sub("mission_window")
    window = MissionWindow(PLACEHOLDER_DATE, PLACEHOLDER_DATE, NO_PROVENANCE)
    if g is not None:
        window = _read_window(g)
    flux_sets = {
        fid: _read_flux_set(sink, fid, item, path)
        for fid, item, path in f.entries("flux_sets", True)
    }
    space = f.number("space_temp_k")
    guideline = None
    g = f.sub("guideline_c", False)
    if g is not None:
        guideline = Guideline(g.temp("min"), g.temp("max"), g.prov())
        g.done()
    schedules = {
        sid: _read_schedule(sink, sid, item, path)
        for sid, item, path in f.entries("schedules", True)
    }
    f.done()
    return Study(
        sink.source,
        description,
        orbit,
        solar_constant,
        window,
        flux_sets,
        space,
        guideline,
        schedules,
    )

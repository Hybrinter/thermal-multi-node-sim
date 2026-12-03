"""Study schema: the modes a schedule uses."""

from tcs.inputs.graph_schema import NO_PROVENANCE
from tcs.inputs.study_schema import Schedule, ScheduleKind


def test_schedule_modes() -> None:
    """A constant schedule lists its one mode."""
    constant = Schedule("idle", ScheduleKind.CONSTANT, "idle", NO_PROVENANCE)
    assert constant.modes() == ("idle",)

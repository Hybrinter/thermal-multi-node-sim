"""Tests of tcs.resolve.records: the conductors of a pose."""

from pathlib import Path

from tcs.inputs.load import load_environment, load_graph
from tcs.resolve.records import conductor_records

ROOT = Path(__file__).resolve().parents[2]
LOCKS = {"lock_vis", "lock_swir"}


def test_conductor_records_of_a_pose() -> None:
    """The launch-lock contacts are in the stowed records only; the mount is in both."""
    graph = load_graph(ROOT / "graphs" / "baseline.json").value
    env = load_environment(ROOT / "environments" / "on_facility.json").value
    assert graph is not None and env is not None
    operating = [c.id for c in conductor_records(graph, env, "operating")]
    stowed = [c.id for c in conductor_records(graph, env, "stowed")]
    assert len(operating) == 25 and len(stowed) == 27
    assert LOCKS.isdisjoint(operating) and LOCKS <= set(stowed)
    assert [c for c in stowed if c not in LOCKS] == operating
    assert operating[-1] == "mount"

"""Tests of tcs.cases.run_record: case status and entries, load totals, the layout of
run.json and the tool hash."""

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from tcs.cases import run_record
from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.envload import ViewStore
from tcs.cases.outputs import InputFiles
from tcs.cases.run_record import (
    RUN_SCHEMA,
    RunSources,
    Seconds,
    bound_loads,
    case_entry,
    case_status,
    run_json,
    tool_sha256,
    write_run_json,
)
from tcs.cases.solve_case import (
    BoundSolution,
    CaseSolution,
    Failed,
    OrbitSolution,
    TransientSolution,
    solve_case,
)
from tcs.inputs.case_schema import resolve_cases
from tcs.inputs.load import cases_from_text
from tcs.inputs.load_config import CONFIG_FILES, DEFAULT_CONFIG_DIR
from tcs.settings import Configs
from tcs.types import Finding, Severity

PLACE: dict[str, Any] = {"environment": "bench", "pose": "p", "attitude": "XVV_POS"}
DUTY_KEYS: tuple[str, ...] = ("control", "duty", "duty_min", "duty_max", "duty_of_sunlit",
                              "switches_per_orbit", "mode_share")  # fmt: skip
ORBIT: dict[str, Any] = {**PLACE, "id": "o", "kind": "orbit", "beta_deg": 0.0,
                         "flux": "bench_low", "control": "day_night", "life": "bol"}  # fmt: skip


def _solve(setup: EnvSetup, configs: Configs, *entries: dict[str, Any]) -> dict[str, CaseSolution]:
    """Solve the cases in file order."""
    items = [{"title": e["id"], **e} for e in entries]
    loaded = cases_from_text(json.dumps({"schema": "tcs-cases/1", "name": "t", "cases": items}),
                             "t.json")  # fmt: skip
    assert loaded.value is not None, loaded.findings
    asm = Assembler(setup, ViewStore())
    out: dict[str, CaseSolution] = {}
    for case in resolve_cases(loaded.value):
        out[case.id] = solve_case(asm, case, configs, out, None)
    return out


def test_status_entries_and_loads(chain_setup: EnvSetup, configs: Configs) -> None:
    """Statuses of every kind and outcome; entries; one load record per hot flux set."""
    sols = _solve(
        chain_setup, configs,
        {**PLACE, "id": "hot", "kind": "bound_hot", "mode": "on", "beta_search_deg": [0]},
        ORBIT,
        {"id": "s", "kind": "transient", "like": "o", "start": {"end_of": "o"},
         "until_settled": {"reference": "o"}},
        {"id": "m", "kind": "transient", "like": "o", "start": {"uniform_c": 60.0},
         "until_settled": {"reference": "o", "max_orbits": 1}},
    )  # fmt: skip
    hot, orbit, s, m = sols["hot"], sols["o"], sols["s"], sols["m"]
    assert isinstance(hot, BoundSolution) and isinstance(orbit, OrbitSolution)
    assert isinstance(s, TransientSolution) and isinstance(m, TransientSolution)
    assert [case_status(x) for x in (hot, orbit, s, m)] == [
        "solved", "solved", "solved", "not_converged",
    ]  # fmt: skip
    stuck = dataclasses.replace(orbit, result=dataclasses.replace(orbit.result, converged=False))
    assert case_status(stuck) == "not_converged"
    assert case_status(Failed(orbit.case, "x", None)) == "failed"
    assert case_status(Failed(s.case, "x", "o")) == "blocked"
    found = orbit.result.controlled
    assert found is not None
    head = {"id": "o", "kind": "orbit", "environment": "bench", "status": "solved",
            "orbits": orbit.result.orbits}  # fmt: skip
    duty = float(found.share[0])
    assert case_entry(orbit) == {
        **head, "control": "day_night", "duty": duty, "duty_min": float(found.share_min[0]),
        "duty_max": float(found.share_max[0]), "duty_of_sunlit": pytest.approx(1.0, abs=1e-12),
        "switches_per_orbit": 2.0,
        "mode_share": {"on": duty, "off": pytest.approx(1.0 - duty, abs=1e-12)},
    }  # fmt: skip
    assert all(case_entry(hot)[key] is None for key in DUTY_KEYS)
    entry = case_entry(s)
    assert entry["stopped"] == "settled" and entry["settle_orbit"] == s.run.settle_orbit_all
    assert entry["settle_time_h"] == s.run.settle_orbit_all * orbit.problem.period_s / 3600
    missed = case_entry(m)
    assert missed["stopped"] == "max_orbits" and missed["settle_orbit"] is None
    assert missed["settle_time_h"] is None
    # tcs-run/4: the duty keys close every entry; a transient's are of its last whole orbit
    assert list(entry)[-len(DUTY_KEYS) :] == list(DUTY_KEYS)
    assert list(case_entry(hot))[-len(DUTY_KEYS) :] == list(DUTY_KEYS)
    assert s.run.orbit_share is not None and not s.run.last_is_partial
    assert entry["control"] == "day_night" and entry["duty"] == float(s.run.orbit_share[-1, 0])
    assert entry["mode_share"] == {"on": entry["duty"], "off": float(s.run.orbit_share[-1, 1])}
    assert entry["duty_min"] == float(min(s.run.orbit_share[:, 0]))
    loads = bound_loads(sols)
    assert [x["flux"] for x in loads] == [sv.flux for sv in hot.solves]
    env = hot.solves[0].envelope
    assert env is not None
    assert loads[0] == {"case": "hot", "flux": hot.solves[0].flux,
                        "envelope_total_w": env.envelope_total_w,
                        "instant_total_w": env.instant_total_w}  # fmt: skip


def test_run_json_layout(tmp_path: Path) -> None:
    """Keys in order, hashes of the seven configs, seconds of each phase, counts."""
    for name in ("g.json", "c.json", "s.json", "e.json"):
        (tmp_path / name).write_text(name, encoding="utf-8")
    (tmp_path / "g.json").write_bytes(b'{"g": 1}\r\n')  # hashed with \r\n read as \n
    files = InputFiles(tmp_path / "g.json", tmp_path / "s.json", tmp_path / "c.json",
                       (("on", tmp_path / "e.json"),), DEFAULT_CONFIG_DIR)  # fmt: skip
    seconds = Seconds(4.0, 1.0, 2.0, 0.5)
    src = RunSources("g", "c", files, 3, "t0", "t1", seconds, 2, 1, True, "numpy", 1, "numpy")
    found = [Finding("E2", Severity.ERROR, "x", "m"), Finding("E5", Severity.INFO, "y", "m")] * 2
    data = run_json(src, {}, found)
    assert list(data) == [
        "schema", "graph", "cases", "study", "environments", "configs", "tool_sha256",
        "workers", "solve_processes", "kernels", "started", "finished", "seconds",
        "geometry", "solved", "findings",
        "case_results", "bound_loads", "charts_drawn",
    ]  # fmt: skip
    assert data["schema"] == RUN_SCHEMA == "tcs-run/4"
    assert data["charts_drawn"] is True
    assert data["kernels"] == {"solve": "numpy", "trace": "numpy"}
    traced = run_json(dataclasses.replace(src, trace_kernel="compiled"), {}, found)
    assert traced["kernels"] == {"solve": "numpy", "trace": "compiled"}
    no_charts = run_json(dataclasses.replace(src, charts_drawn=False), {}, found)
    assert no_charts["charts_drawn"] is False and list(no_charts) == list(data)
    graph_sha = hashlib.sha256(b'{"g": 1}\n').hexdigest()
    assert data["graph"] == {"name": "g", "file": "g.json", "sha256": graph_sha}
    cases_sha = hashlib.sha256(b"c.json").hexdigest()
    assert data["cases"] == {"name": "c", "file": "c.json", "sha256": cases_sha}
    env_sha = hashlib.sha256(b"e.json").hexdigest()
    assert data["environments"] == {"on": {"file": "e.json", "sha256": env_sha}}
    configs = data["configs"]
    assert isinstance(configs, dict) and list(configs["files"]) == list(CONFIG_FILES)
    assert data["seconds"] == {"total": 4.0, "trace": 1.0, "solve": 2.0, "report": 0.5}
    assert data["findings"] == {"ERROR": 1, "WARN": 0, "INFO": 1}
    assert data["solved"] == {"bound_hot": 0, "bound_cold": 0, "orbit": 0, "transient": 0}
    path = tmp_path / "run.json"
    write_run_json(path, data)
    text = path.read_text("utf-8")
    assert text.endswith("}\n") and json.loads(text) == data


def test_tool_hash_is_stable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The tool hash is 64 hex characters and the same twice; on a small copied tree it is
    the documented digest (each ``tcs/**/*.py`` in sorted order: relative path, then the
    bytes with ``\r\n`` read as ``\n``), and it follows the content and names of the
    sources only."""
    first = tool_sha256()
    assert len(first) == 64 and first == tool_sha256()
    src = tmp_path / "tcs"
    (src / "sub").mkdir(parents=True)
    (src / "b.py").write_bytes(b"x = 1\r\n")
    (src / "sub" / "a.py").write_bytes(b"y = 2\n")
    (src / "notes.txt").write_bytes(b"not a source")
    monkeypatch.setattr(run_record, "TOOL_ROOT", tmp_path)
    expected = hashlib.sha256(b"b.py" + b"x = 1\n" + b"sub/a.py" + b"y = 2\n").hexdigest()
    assert tool_sha256() == expected
    (src / "b.py").write_bytes(b"x = 1\n")
    (src / "notes.txt").write_bytes(b"changed")
    assert tool_sha256() == expected
    (src / "sub" / "a.py").write_bytes(b"y = 3\n")
    changed = tool_sha256()
    assert changed != expected
    (src / "sub" / "a.py").rename(src / "sub" / "c.py")
    assert tool_sha256() not in (expected, changed)

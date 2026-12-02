"""End-to-end checks of the installed example: the commands as the user runs them.

``thermal.py`` runs in a subprocess from the repository root, as the README shows, on the
installed graph, environments, study and case file. To stay cheap every command uses a
copy of ``configs/`` with 5,000 rays per surface, 300 visibility directions and 144
visibility points per surface, ``--no-cache`` (nothing is written to ``.cache/``) and a
temporary ``--out`` folder. One ``run`` of the whole case file is shared by the tests of
the run folder. Only results that do not depend on Monte Carlo noise are compared with
fixed values.

To save wall-clock time the independent processes run at the same time: ``run``, ``check``
and ``heatflow`` start together (``Launches``); ``plot`` (on a copy of the run folder, so the
shared folder keeps the charts ``run`` drew) and ``diff`` start as soon as ``run`` is done.
``fmt --check`` is launched once with every installed file.
"""

import csv
import json
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tcs.inputs.fmt import format_text
from tcs.inputs.load import load_cases, load_environment, load_graph, load_study
from tcs.inputs.load_config import load_configs
from tcs.report.tables import SUMMARY_COLUMNS
from tcs.types import Finding, Severity

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
THERMAL = ROOT / "thermal.py"
GRAPH = ROOT / "graphs" / "baseline.json"
CASES = ROOT / "cases" / "baseline.json"
STUDY = ROOT / "study.json"
CONFIGS = ROOT / "configs"
ENV_NAMES = ("on_facility", "transfer", "worksite")
ENVIRONMENTS = tuple(ROOT / "environments" / f"{n}.json" for n in ENV_NAMES)
CONFIG_FILES = tuple(sorted(CONFIGS.glob("*.json")))
CHECK_PAIRS = {
    ("on_facility", "operating"),
    ("on_facility", "stowed"),
    ("transfer", "stowed"),
    ("worksite", "stowed"),
}
OLD_LAYOUT = ("bol", "eol", "tables", "states")
FMT_PATHS = (GRAPH, STUDY, CASES, *ENVIRONMENTS, *CONFIG_FILES)
REMOVED_OPTIONS = (["--quick"], ["--steady"], ["--only", "x"], ["--life", "bol"])

Row = dict[str, str]


def _start(args: list[str]) -> subprocess.Popen[str]:
    """Start thermal.py from the repository root; the output is captured."""
    return subprocess.Popen(
        [sys.executable, str(THERMAL.relative_to(REPO)), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=REPO,
    )


def _finish(proc: subprocess.Popen[str]) -> subprocess.CompletedProcess[str]:
    """Wait for a started process (killed after 900 s) and return it finished."""
    try:
        stdout, stderr = proc.communicate(timeout=900)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise
    return subprocess.CompletedProcess(proc.args, proc.returncode, stdout, stderr)


def _thermal(args: list[str]) -> subprocess.CompletedProcess[str]:
    """Run thermal.py from the repository root and return the finished process."""
    return _finish(_start(args))


class Launches:
    """thermal.py processes started ahead of the tests that read them, by name.

    Only the processes of the selected tests (``wanted``) start ahead; any other starts
    when a test asks for its result.
    """

    def __init__(self, wanted: set[str]) -> None:
        """No process yet."""
        self.wanted = wanted
        self.args: dict[str, list[str]] = {}
        self.procs: dict[str, subprocess.Popen[str]] = {}
        self.done: dict[str, subprocess.CompletedProcess[str]] = {}
        self.paths: dict[str, Path] = {}
        self.charts: list[Path] = []

    def start(self, name: str, args: list[str]) -> None:
        """Start a process under a name now if a selected test reads it, else on demand."""
        self.args[name] = args
        if name in self.wanted:
            self.procs[name] = _start(args)

    def result(self, name: str) -> subprocess.CompletedProcess[str]:
        """The finished process of a name (started if needed; waits for it once)."""
        if name not in self.done:
            if name not in self.procs:
                self.procs[name] = _start(self.args[name])
            self.done[name] = _finish(self.procs[name])
        return self.done[name]

    def close(self) -> None:
        """Wait for every process no test has read."""
        for name in list(self.procs):
            self.result(name)


LAUNCH_OF_TEST = {
    "test_check_pairs_counts_and_totals": "check",
    "test_heatflow_bound_balance": "heatflow",
    "test_plot_redraws_the_charts": "plot",
    "test_diff_names_the_edited_record": "diff",
}


def _wanted(request: pytest.FixtureRequest) -> set[str]:
    """The processes the selected tests of this module read."""
    items = [i for i in request.session.items if i.path == request.path]
    wanted = {LAUNCH_OF_TEST.get(i.name.split("[")[0], "") for i in items}
    if any("run_out" in getattr(i, "fixturenames", ()) for i in items):
        wanted.add("run")
    return wanted


def _rel(path: Path) -> str:
    """A path of the tool folder relative to the repository root, as the README writes it."""
    return str(path.relative_to(REPO))


def _json(path: Path) -> dict[str, Any]:
    """Read a JSON object."""
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _rows(path: Path) -> list[Row]:
    """Read the rows of a CSV file."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _errors(findings: tuple[Finding, ...]) -> list[Finding]:
    """The ERROR findings."""
    return [f for f in findings if f.severity is Severity.ERROR]


def _files(folder: Path) -> set[str]:
    """Every file below a folder, as POSIX paths relative to it."""
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}


def _cases() -> list[dict[str, Any]]:
    """The cases of the installed case file, as written."""
    cases = _json(CASES)["cases"]
    assert isinstance(cases, list)
    return cases


def _sides() -> dict[str, list[str]]:
    """The flux set ids of each side of the installed study."""
    sets = _json(STUDY)["flux_sets"]
    assert isinstance(sets, dict)
    out: dict[str, list[str]] = {"high": [], "low": []}
    for name, value in sets.items():
        out[value["side"]].append(name)
    return out


def _side(kind: object) -> str:
    """The flux side of a bound kind."""
    return "high" if kind == "bound_hot" else "low"


def _common(config_dir: Path, out: Path) -> list[str]:
    """The cheap options shared by the solving commands."""
    return ["--config-dir", str(config_dir), "--no-cache", "--out", str(out)]


@pytest.fixture(scope="module")
def cheap_configs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A copy of configs/ with a reduced trace, in canonical layout."""
    folder = tmp_path_factory.mktemp("configs")
    for path in CONFIG_FILES:
        (folder / path.name).write_bytes(path.read_bytes())
    geometry = folder / "geometry.json"
    data = _json(geometry)
    data["rays_per_surface"] = 5000
    data["visibility_directions"] = 300
    data["visibility_points_per_surface"] = 144
    geometry.write_text(format_text(json.dumps(data)), encoding="utf-8", newline="\n")
    return folder


@pytest.fixture(scope="module")
def launches(
    cheap_configs: Path, tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest
) -> Iterator[Launches]:
    """``run``, ``check`` and ``heatflow`` started together, each with its own --out."""
    procs = Launches(_wanted(request))
    for name in ("runs", "check", "heatflow"):
        procs.paths[name] = tmp_path_factory.mktemp(name)
    runs = _common(cheap_configs, procs.paths["runs"])
    procs.start("run", ["run", _rel(GRAPH), _rel(CASES), *runs, "--workers", "2"])
    procs.start("check", ["check", _rel(GRAPH), *_common(cheap_configs, procs.paths["check"])])
    args = ["heatflow", _rel(GRAPH), _rel(CASES), "--case", "of_cold_bound_off"]
    procs.start(
        "heatflow", [*args, "--flux", "low_olr", *_common(cheap_configs, procs.paths["heatflow"])]
    )
    yield procs
    procs.close()


def _edited_graph(folder: Path) -> Path:
    """A copy of the graph with one edited mass and the name ``edited``."""
    text = GRAPH.read_text(encoding="utf-8")
    old = '{"what": "camera", "material": "electronics", "mass_kg": 0.065,'
    assert text.count(old) == 1 and text.count('"name": "baseline",') == 1
    text = text.replace(old, old.replace("0.065", "0.08"))
    edited = folder / "edited.json"
    edited.write_text(text.replace('"name": "baseline",', '"name": "edited",'), "utf-8")
    return edited


@pytest.fixture(scope="module")
def run_out(
    cheap_configs: Path, launches: Launches, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """The --out folder of one run of the whole installed case file.

    Once ``run`` is done, starts ``plot`` on a copy of the run folder whose charts are
    deleted first, and ``diff`` of an edited graph into this folder.
    """
    out = launches.paths["runs"]
    done = launches.result("run")
    assert done.returncode == 0, done.stdout + done.stderr
    plot_dir = tmp_path_factory.mktemp("plot") / "baseline" / "baseline"
    shutil.copytree(out / "baseline" / "baseline", plot_dir)
    charts = sorted(plot_dir.rglob("*.png"))
    for path in charts:
        path.unlink()
    launches.paths["plot"] = plot_dir
    launches.charts = charts
    launches.start("plot", ["plot", str(plot_dir)])
    edited = _edited_graph(tmp_path_factory.mktemp("edited"))
    launches.start(
        "diff", ["diff", _rel(GRAPH), str(edited), _rel(CASES), *_common(cheap_configs, out)]
    )
    return out


@pytest.fixture(scope="module")
def run_dir(run_out: Path) -> Path:
    """The run folder runs/<graph>/<cases>/ of the shared run."""
    return run_out / "baseline" / "baseline"


@pytest.fixture(scope="module")
def summary(run_dir: Path) -> list[Row]:
    """The rows of summary.csv of the shared run."""
    return _rows(run_dir / "summary.csv")


def test_installed_files_load_without_error() -> None:
    """The graph, environments, study, case file and configs load with no ERROR."""
    loaded = [
        load_graph(GRAPH),
        load_study(STUDY),
        load_cases(CASES),
        *(load_environment(p) for p in ENVIRONMENTS),
    ]
    for item in loaded:
        assert item.value is not None
        assert _errors(item.findings) == []
    configs = load_configs(CONFIGS)
    assert configs.value is not None
    assert _errors(configs.findings) == []
    assert len(CONFIG_FILES) == 7


@pytest.fixture(scope="module")
def fmt_check() -> subprocess.CompletedProcess[str]:
    """One ``fmt --check`` of every installed file (it reports each file on its own line)."""
    return _thermal(["fmt", *(_rel(p) for p in FMT_PATHS), "--check"])


@pytest.mark.parametrize("path", FMT_PATHS, ids=lambda p: p.name)
def test_fmt_check_passes(path: Path, fmt_check: subprocess.CompletedProcess[str]) -> None:
    """fmt --check finds every installed file canonical."""
    done = fmt_check
    assert f"{_rel(path)}: canonical" in done.stdout.splitlines(), done.stdout + done.stderr
    assert done.returncode == 0, done.stdout + done.stderr


def test_check_pairs_counts_and_totals(launches: Launches) -> None:
    """check gives no ERROR, the four (environment, pose) pairs and the example totals."""
    done = launches.result("check")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "0 ERROR" in done.stdout.splitlines()[0]
    graph_dir = launches.paths["check"] / "baseline"
    assert (graph_dir / "validation.md").is_file() and (graph_dir / "view.html").is_file()
    pairs = {(p.parts[-3], p.stem) for p in graph_dir.glob("*/resolved/*.json")}
    assert pairs == CHECK_PAIRS
    graph_conductors = {c["id"] for c in json.loads(GRAPH.read_text("utf-8"))["conductors"]}
    assert len(graph_conductors) == 20
    for env, pose in sorted(CHECK_PAIRS):
        resolved = _json(graph_dir / env / "resolved" / f"{pose}.json")
        assert resolved["schema"] == "tcs-resolved/2"
        assert (graph_dir / env / "resolved" / f"{pose}.view_factors.csv").is_file()
        nodes = [n for n in resolved["nodes"] if n["origin"] == "payload"]
        surfaces = [s for s in resolved["surfaces"] if s["origin"] == "payload"]
        assert len(nodes) == 16
        assert len(surfaces) == 38
        assert graph_conductors <= {c["id"] for c in resolved["conductors"]}
        totals = resolved["totals"]
        assert totals["mass_kg"] == pytest.approx(6.1, abs=1e-9)
        assert totals["c_j_per_k"] == pytest.approx(4856.34, abs=0.01)
        assert totals["power_w"]["imaging"] == pytest.approx(50.0, abs=1e-6)
        assert totals["area_m2"] == pytest.approx(sum(s["area_m2"] for s in surfaces), rel=1e-4)
        numerics = resolved["numerics"]
        assert (numerics["rays_per_surface"], numerics["visibility_directions"]) == (5000, 300)
        checks = resolved["checks"]
        assert checks["row_sum_error"] < 1e-9
        assert checks["bookkeeping_error"] < 1e-9


def test_run_folder_tree(run_dir: Path) -> None:
    """The run folder holds exactly the files of the README layout."""
    expected = {
        "run.json",
        "summary.csv",
        "margins.csv",
        "findings.md",
        "input/graph.json",
        "input/study.json",
        "input/cases.json",
        *(f"input/environments/{n}.json" for n in ENV_NAMES),
        *(f"input/configs/{p.name}" for p in CONFIG_FILES),
        *(f"charts/margins_{n}.png" for n in ENV_NAMES),
    }
    sides = _sides()
    for case in _cases():
        folder = f"cases/{case['id']}"
        if case["kind"] == "orbit":
            expected |= {f"{folder}/{n}" for n in ("history.csv", "state.json")}
            expected.add(f"{folder}/charts/history.png")
            if case.get("heatflow"):
                expected |= {f"{folder}/flows.csv", f"{folder}/heatflow.html"}
        elif case["kind"] == "transient":
            expected |= {f"{folder}/{n}" for n in ("peaks.csv", "state.json")}
            expected.add(f"{folder}/charts/peaks.png")
            if case.get("history"):
                expected |= {f"{folder}/history.csv", f"{folder}/charts/history.png"}
        elif case.get("heatflow"):
            for flux in sides[_side(case["kind"])]:
                expected |= {f"{folder}/flows_{flux}.csv", f"{folder}/heatflow_{flux}.html"}
    assert _files(run_dir) == expected
    old = [p for p in run_dir.parent.rglob("*") if p.is_dir() and p.name in OLD_LAYOUT]
    assert old == []


def test_run_record(run_dir: Path) -> None:
    """run.json: schema, phase seconds, config hashes, solved kinds, bound loads, findings."""
    record = _json(run_dir / "run.json")
    assert record["schema"] == "tcs-run/3"
    seconds = record["seconds"]
    assert set(seconds) == {"total", "trace", "solve", "report"}
    assert all(value >= 0.0 for value in seconds.values())
    assert set(record["configs"]["files"]) == {p.name for p in CONFIG_FILES}
    assert record["solved"] == dict(Counter(c["kind"] for c in _cases()))
    hot = [c["id"] for c in _cases() if c["kind"] == "bound_hot"]
    loads = record["bound_loads"]
    assert sorted((b["case"], b["flux"]) for b in loads) == sorted(
        (case, flux) for case in hot for flux in _sides()["high"]
    )
    for entry in loads:
        assert entry["envelope_total_w"] >= entry["instant_total_w"] > 0.0
    assert record["findings"]["ERROR"] == 0


def test_summary_rows(summary: list[Row], run_dir: Path) -> None:
    """summary.csv: the header, three rows per node of a bound, every case, converged orbits."""
    with (run_dir / "summary.csv").open(encoding="utf-8", newline="") as handle:
        assert tuple(next(csv.reader(handle))) == SUMMARY_COLUMNS
    sides = _sides()
    cases = _cases()
    assert {r["case"] for r in summary} == {c["id"] for c in cases}
    for case in cases:
        rows = [r for r in summary if r["case"] == case["id"]]
        if case["kind"] in ("bound_hot", "bound_cold"):
            per_node: dict[str, list[str]] = {}
            for r in rows:
                per_node.setdefault(r["node"], []).append(r["flux"])
            for fluxes in per_node.values():
                assert sorted(fluxes) == sorted(sides[_side(case["kind"])])
    assert all(r["converged"] == "true" for r in summary if r["kind"] == "orbit")


def _by_node(summary: list[Row], case: str, flux: str) -> dict[str, Row]:
    """The rows of one case and flux set, by node."""
    return {r["node"]: r for r in summary if r["case"] == case and r["flux"] == flux}


def test_bounds_bracket_the_peaks(summary: list[Row], run_dir: Path) -> None:
    """No B1 ERROR; on_facility operating: cold bound <= peaks <= hot bound on every node."""
    findings = (run_dir / "findings.md").read_text(encoding="utf-8")
    assert "| B1 | ERROR |" not in findings
    tol = float(_json(CONFIGS / "checks.json")["bound_tol_k"])
    hot_case = next(c for c in _cases() if c["id"] == "of_imaging_hot")
    cold_case = next(c for c in _cases() if c["id"] == "of_idle_cold")
    hot_bound = _by_node(summary, "of_hot_bound", str(hot_case["flux"]))
    cold_bound = _by_node(summary, "of_cold_bound_idle", str(cold_case["flux"]))
    peak_hot = _by_node(summary, "of_imaging_hot", str(hot_case["flux"]))
    peak_cold = _by_node(summary, "of_idle_cold", str(cold_case["flux"]))
    assert set(peak_hot) == set(hot_bound) == set(cold_bound) == set(peak_cold)
    for node, row in peak_hot.items():
        cold_c, hot_c = float(cold_bound[node]["t_min_c"]), float(hot_bound[node]["t_max_c"])
        low_c, high_c = float(peak_cold[node]["t_min_c"]), float(row["t_max_c"])
        assert cold_c <= low_c + tol and low_c <= high_c and high_c <= hot_c + tol, node
    for r in _rows(run_dir / "margins.csv"):
        if r["peak_min_c"] and r["peak_max_c"]:
            assert float(r["peak_min_c"]) <= float(r["peak_max_c"])


def test_settled_transients_and_energy(summary: list[Row], run_dir: Path) -> None:
    """Every until_settled transient settled; every row balances within the E1 limit."""
    results = {r["id"]: r for r in _json(run_dir / "run.json")["case_results"]}
    settled = [c["id"] for c in _cases() if "until_settled" in c]
    assert settled
    for case in settled:
        assert results[case]["stopped"] == "settled"
        rows = [r for r in summary if r["case"] == case]
        assert rows and all(r["settle_orbit"] for r in rows)
    limit = float(_json(CONFIGS / "checks.json")["energy_imbalance_max"])
    assert max(abs(float(r["energy_imbalance"])) for r in summary) <= limit


def test_plot_redraws_the_charts(run_out: Path, launches: Launches) -> None:
    """plot draws the same set of charts again from the tables (copy of the run folder)."""
    charts = launches.charts
    assert charts and not any(p.exists() for p in charts)
    done = launches.result("plot")
    assert done.returncode == 0, done.stdout + done.stderr
    assert sorted(launches.paths["plot"].rglob("*.png")) == charts


def test_heatflow_bound_balance(launches: Launches) -> None:
    """heatflow of a cold bound writes its page; every payload node balances."""
    done = launches.result("heatflow")
    tmp_path = launches.paths["heatflow"]
    assert done.returncode == 0, done.stdout + done.stderr
    folder = tmp_path / "baseline" / "baseline" / "cases" / "of_cold_bound_off"
    assert _files(folder) == {"flows_low_olr.csv", "heatflow_low_olr.html"}
    resolved = _json(tmp_path / "baseline" / "on_facility" / "resolved" / "stowed.json")
    payload = [n["id"] for n in resolved["nodes"] if n["origin"] == "payload"]
    rows = _rows(folder / "flows_low_olr.csv")
    for node in payload:
        terms: list[float] = []
        for r in rows:
            value = float(r["mean_w"])
            if (r["kind"] == "power" or r["kind"].startswith("env_")) and r["a"] == node:
                terms.append(value)
            elif r["kind"] in ("conductor", "radiation"):
                terms += [-value] * (r["a"] == node) + [value] * (r["b"] == node)
        gross = sum(abs(t) for t in terms) / 2.0
        assert abs(sum(terms)) <= 1e-3 * gross, (node, sum(terms), gross)


def test_diff_names_the_edited_record(run_out: Path, launches: Launches) -> None:
    """diff against a copy with one edited mass names that record."""
    done = launches.result("diff")
    assert done.returncode == 0, done.stdout + done.stderr
    report = (run_out / "edited" / "diff_against_baseline.md").read_text(encoding="utf-8")
    assert "- CHANGED `vis_camera/camera`" in report
    assert "`mass_kg`: 0.065 -> 0.08" in report


@pytest.mark.parametrize("option", REMOVED_OPTIONS, ids=lambda o: o[0])
def test_removed_run_options_are_rejected(option: list[str]) -> None:
    """run refuses the options of the old tool with an argparse error."""
    done = _thermal(["run", _rel(GRAPH), _rel(CASES), *option])
    assert done.returncode == 2
    assert "error: unrecognized arguments" in done.stderr


def test_heatflow_coating_is_rejected() -> None:
    """heatflow refuses --coating with an argparse error."""
    done = _thermal(["heatflow", _rel(GRAPH), _rel(CASES), "--case", "x", "--coating", "x"])
    assert done.returncode == 2
    assert "error: unrecognized arguments" in done.stderr

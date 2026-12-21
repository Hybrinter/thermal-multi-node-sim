"""Helpers shared by the validation modules: finding builders, id rules, provenance walk.

Non-obvious behaviour:
    - ``Out`` collects findings for one file; object ids are ``<file>:<path>`` with the
      same path spelling as the loader (``nodes[kick_stbd].surfaces[stbd_outer]``,
      ``materials.al6061``, ``conductors[backstop_port].parts[0]``).
    - ``graph_prov`` / ``env_prov`` / ``study_prov`` list every record that carries
      provenance, with a flag for "tag required" (spec 5.2). Rules S6, P1 and P2 all
      walk these lists, so the three rules see the same records.
    - Severity of each rule is fixed in ``SEVERITY``; S5 and the other rules never pick
      a severity themselves.
    - A tag is required on ``mission_window`` (a physical input of the study) as on the
      orbit and the flux sets.
    - ``graph_prov`` lists a joint once: the fastener (tag required), the joint record
      and each of its ``head``, ``thread`` and ``contact`` parts (tag required). The
      nodes and conductors ``expand_joints`` made from it (``origin`` set) are skipped,
      so S6, P1 and P2 do not repeat a joint per bolt.
    - ``check_parts`` checks one list of conductor parts (S4, S5); conductors and the
      parts of a joint share it.

Satisfies: spec 5.2, 5.14 (thermal tool redesign).
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..types import Finding, Severity
from .env_schema import Environment, EnvNodeKind
from .graph_schema import ConductorDef, ConductorPart, Graph, Material, Provenance
from .study_schema import Study

ID_PATTERN = re.compile(r"[a-z][a-z0-9_]*")
RESERVED_IDS: frozenset[str] = frozenset({"space", "mount", "mount_footprint"})
FOOTPRINT_ID = "mount_footprint"
OFF_MODE = "off"
ABSOLUTE_ZERO_K = 0.0

SEVERITY: dict[str, Severity] = {
    "S1": Severity.ERROR, "S2": Severity.ERROR, "S3": Severity.ERROR, "S4": Severity.ERROR,
    "S5": Severity.ERROR, "S6": Severity.ERROR, "S7": Severity.WARN, "S8": Severity.WARN,
    "S9": Severity.ERROR, "T1": Severity.ERROR, "T2": Severity.ERROR, "T3": Severity.ERROR,
    "T4": Severity.INFO, "M1": Severity.WARN, "M2": Severity.WARN, "M3": Severity.WARN,
    "K1": Severity.ERROR, "K2": Severity.ERROR, "K3": Severity.INFO, "O1": Severity.INFO,
    "O3": Severity.INFO, "P1": Severity.INFO, "P2": Severity.WARN, "J1": Severity.ERROR,
    "J2": Severity.WARN, "J3": Severity.ERROR, "T5": Severity.INFO, "T6": Severity.ERROR,
    "T7": Severity.INFO,
}  # fmt: skip


@dataclass(slots=True)
class Out:
    """Finding collector for one file.

    Inputs: source (str): file name used as the id prefix.
    """

    source: str
    findings: list[Finding] = field(default_factory=list)

    def add(self, rule: str, path: str, message: str) -> None:
        """Add a finding with the rule's fixed severity.

        Inputs: rule (str); path (str); message (str). Outputs: None.
        """
        self.findings.append(Finding(rule, SEVERITY[rule], f"{self.source}:{path}", message))


def check_id(out: Out, path: str, value: str, what: str) -> None:
    """Rule S3 for one id: well formed and not reserved.

    Inputs: out (Out); path (str); value (str): the id; what (str): e.g. "node id".
    Outputs: None.
    """
    if ID_PATTERN.fullmatch(value) is None:
        out.add("S3", path, f"{what} '{value}' must match [a-z][a-z0-9_]*; rename it.")
    elif value in RESERVED_IDS:
        out.add("S3", path, f"{what} '{value}' is a reserved name; rename it.")


def check_unique(out: Out, entries: list[tuple[str, str]], what: str) -> None:
    """Rule S3: ids in one namespace are unique.

    Inputs: out (Out); entries (list[tuple[str, str]]): (id, path) pairs; what (str).
    Outputs: None. Notes: the second and later uses are reported.
    """
    seen: set[str] = set()
    for value, path in entries:
        if value in seen:
            out.add("S3", path, f"{what} '{value}' is used twice; give each one its own id.")
        seen.add(value)


def check_parts(
    out: Out, base: str, parts: Sequence[ConductorPart], materials: dict[str, Material]
) -> None:
    """S4 and S5 of a list of conductor parts.

    Inputs: out (Out); base (str): path of the list (``conductors[x].parts``,
        ``joints[j].head``); parts; materials (may be empty). Outputs: None.
    Notes: ``count`` 1 or more; ``g_w_per_k``, ``length_m`` and both ``section_m`` values
        above 0; a bar names a material with ``k_w_per_m_k``.
    """
    for i, part in enumerate(parts):
        ppath = f"{base}[{i}]"
        if part.count < 1:
            out.add("S5", f"{ppath}.count", "count must be 1 or more.")
        values = [("g_w_per_k", part.g_w_per_k), ("length_m", part.length_m)]
        if part.section_m is not None:
            values += [("section_m", min(part.section_m))]
        for name, value in values:
            if value is not None and value <= 0.0:
                out.add("S5", f"{ppath}.{name}", f"{name} must be above 0.")
        if part.g_w_per_k is None:
            material = materials.get(part.material or "")
            if material is None:
                out.add(
                    "S4",
                    f"{ppath}.material",
                    f"material '{part.material}' is not "
                    "defined; add it to 'materials' or correct the name.",
                )
            elif material.k_w_per_m_k is None:
                out.add(
                    "S4",
                    f"{ppath}.material",
                    f"material '{part.material}' has no "
                    "k_w_per_m_k; add it or give the part a g_w_per_k.",
                )


@dataclass(slots=True, frozen=True)
class ProvRecord:
    """A record that carries provenance.

    Inputs: path (str): object path without file; prov (Provenance);
        required (bool): a tag is required on it (spec 5.2).
    """

    path: str
    prov: Provenance
    required: bool


def _conductor_prov(cond: ConductorDef, base: str) -> list[ProvRecord]:
    """Records of one conductor. Inputs: cond; base (str). Outputs: list[ProvRecord]."""
    path = f"{base}[{cond.id}]"
    records = [ProvRecord(path, cond.prov, False)]
    records += [ProvRecord(f"{path}.parts[{i}]", p.prov, True) for i, p in enumerate(cond.parts)]
    if cond.switch is not None:
        records.append(ProvRecord(f"{path}.switch", cond.switch.prov, True))
    return records


def graph_prov(graph: Graph) -> list[ProvRecord]:
    """Every provenance-carrying record of a graph. Inputs: graph. Outputs: list."""
    records: list[ProvRecord] = []
    if graph.totals is not None:
        records.append(ProvRecord("totals", graph.totals.prov, False))
    records += [ProvRecord(f"materials.{k}", m.prov, True) for k, m in graph.materials.items()]
    records += [ProvRecord(f"finishes.{k}", f.prov, True) for k, f in graph.finishes.items()]
    records += [ProvRecord(f"poses.{k}", p.prov, False) for k, p in graph.poses.items()]
    records += [ProvRecord(f"power[{row.node}]", row.prov, True) for row in graph.power]
    records += [ProvRecord(f"controls.{k}", c.prov, True) for k, c in graph.controls.items()]
    if graph.mount is not None and graph.mount.footprint is not None:
        records.append(ProvRecord("mount.footprint", graph.mount.footprint.prov, True))
    for node in graph.nodes:
        if node.origin is not None:
            continue
        base = f"nodes[{node.id}]"
        records.append(ProvRecord(base, node.prov, False))
        records += [ProvRecord(f"{base}.mass[{i}]", m.prov, True) for i, m in enumerate(node.mass)]
        if node.limits is not None:
            records.append(ProvRecord(f"{base}.limits", node.limits.prov, True))
        records += [ProvRecord(f"{base}.surfaces[{s.id}]", s.prov, True) for s in node.surfaces]
    for cond in graph.conductors:
        if cond.origin is None:
            records += _conductor_prov(cond, "conductors")
    records += [ProvRecord(f"fasteners.{k}", f.prov, True) for k, f in graph.fasteners.items()]
    for joint in graph.joints:
        base = f"joints[{joint.id}]"
        records.append(ProvRecord(base, joint.prov, False))
        for key, parts in (
            ("head", joint.head),
            ("thread", joint.thread),
            ("contact", joint.contact),
        ):
            records += [
                ProvRecord(f"{base}.{key}[{i}]", p.prov, True) for i, p in enumerate(parts or ())
            ]
    return records


def env_prov(env: Environment) -> list[ProvRecord]:
    """Every provenance-carrying record of an environment. Inputs: env. Outputs: list."""
    records = [
        ProvRecord("attitude", env.attitude.prov, False),
        ProvRecord("placement", env.placement.prov, False),
    ]
    if env.mount is not None:
        records.append(ProvRecord("mount", env.mount.prov, True))
    records += [ProvRecord(f"finishes.{k}", f.prov, True) for k, f in env.finishes.items()]
    for node in env.nodes:
        base = f"nodes[{node.id}]"
        records.append(ProvRecord(base, node.prov, node.kind is EnvNodeKind.DIFFUSION))
        if node.temp is not None:
            records.append(ProvRecord(f"{base}.temp_c", node.temp.prov, True))
        if node.power is not None:
            records.append(ProvRecord(f"{base}.power_w", node.power.prov, True))
        records += [ProvRecord(f"{base}.surfaces[{s.id}]", s.prov, True) for s in node.surfaces]
    for cond in env.conductors:
        records += _conductor_prov(cond, "conductors")
    records += [ProvRecord(f"sky[{r.id}]", r.prov, True) for r in env.sky]
    if env.reference_loads is not None:
        records.append(ProvRecord("reference_loads", env.reference_loads.prov, False))
    return records


def study_prov(study: Study) -> list[ProvRecord]:
    """Every provenance-carrying record of a study file. Inputs: study. Outputs: list."""
    records = [
        ProvRecord("orbit", study.orbit.prov, True),
        ProvRecord("mission_window", study.mission_window.prov, True),
    ]
    records += [ProvRecord(f"flux_sets.{k}", f.prov, True) for k, f in study.flux_sets.items()]
    if study.guideline is not None:
        records.append(ProvRecord("guideline_c", study.guideline.prov, True))
    records += [ProvRecord(f"schedules.{k}", s.prov, False) for k, s in study.schedules.items()]
    return records

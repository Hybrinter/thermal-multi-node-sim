"""One point of a case: the conditions a single solve runs under (spec 3.2, 4.1).

A point is one environment, pose, attitude (station environment) or orientation (free
environment), beta, flux set, power schedule or control scheme, and life. There are no
grids: one case is one point.

Non-obvious behaviour:
    - ``schedule`` is None for a problem with constant power and no schedule (a bound
      case); such a point has no mode, so ``Assembler.problem`` refuses it and
      ``Assembler.steady_problem`` takes the mode instead.
    - ``control`` names a control scheme of the graph; the point then has no schedule
      (the duty is a result).
    - ``orientation`` is an index from 0 to 23 into ``axis_aligned_rotations()``; it is
      None in a station environment, where ``attitude`` is set instead.

Classes: Point. Functions: is_free.

Satisfies: spec 3.2 (one case is one point), 4.1.
"""

from dataclasses import dataclass

from ..inputs.env_schema import AttitudeKind, Environment
from ..types import Attitude, Life

ORIENTATIONS: int = 24


@dataclass(slots=True, frozen=True)
class Point:
    """The conditions of one solve.

    Inputs: environment (str): environment name; pose (str); attitude (Attitude | None):
        station environments; orientation (int | None): index 0 to 23, free
        environments; beta_deg (float); flux (str): flux set id; schedule (str | None):
        schedule id, None for constant power without a schedule (a bound case);
        control (str | None): id of a control scheme of the graph, set in place of
        ``schedule``; life (Life).
    """

    environment: str
    pose: str
    attitude: Attitude | None
    orientation: int | None
    beta_deg: float
    flux: str
    schedule: str | None
    control: str | None
    life: Life


def is_free(env: Environment) -> bool:
    """True for a ``free`` environment.

    Inputs: env (Environment). Outputs: bool.
    """
    return env.attitude.kind is AttitudeKind.FREE

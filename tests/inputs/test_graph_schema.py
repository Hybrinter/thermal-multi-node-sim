"""Graph schema: the switch mapping, the absorptance of a finish per life, the modes of a
control scheme and the limits by name."""

import math

import pytest

from tcs.inputs.graph_schema import (
    NO_PROVENANCE,
    ControlDef,
    ControlRule,
    Finish,
    LimitName,
    Limits,
    RuleWhen,
    SwitchDef,
)
from tcs.types import Life, SwitchSense


def test_switch_mapping() -> None:
    """A switch maps onto the solver's ThermalSwitch."""
    switch = SwitchDef(0.37, 0.016, 275.15, 271.15, SwitchSense.COLDER_END, 10.0, True,
                       NO_PROVENANCE)  # fmt: skip
    thermal = switch.to_thermal_switch()
    assert thermal.t_on_k == 275.15 and thermal.t_off_k == 271.15
    assert thermal.q_max_w == 10.0 and thermal.initial_on
    unlimited = SwitchDef(1.0, 0.0, 275.15, 271.15, SwitchSense.NODE_B, None, False,
                          NO_PROVENANCE)  # fmt: skip
    assert math.isinf(unlimited.to_thermal_switch().q_max_w)


def test_finish_absorptance_per_life() -> None:
    """A finish gives its bol or eol absorptance."""
    finish = Finish("tape", 0.08, 0.1, 0.81, 233.15, NO_PROVENANCE)
    assert finish.absorptance(Life.BOL) == 0.08 and finish.absorptance(Life.EOL) == 0.1


def _rule(rule_id: str, mode: str) -> ControlRule:
    """A hot rule commanding a mode."""
    return ControlRule(rule_id, ("a",), LimitName.HOT_OPERATING, -2.0, -5.0, mode,
                       RuleWhen.ALWAYS)  # fmt: skip


def test_control_modes_defaults_first_each_once() -> None:
    """modes() gives the sunlit and the eclipse default, then the rule modes in rule order,
    each once."""
    rules = (_rule("r1", "off"), _rule("r2", "imaging"), _rule("r3", "heater"),
             _rule("r4", "off"))  # fmt: skip
    control = ControlDef("c", "imaging", "idle", rules, NO_PROVENANCE)
    assert control.modes() == ("imaging", "idle", "off", "heater")
    same = ControlDef("c", "idle", "idle", (), NO_PROVENANCE)
    assert same.modes() == ("idle",)
    eclipse_first = ControlDef("c", "idle", "imaging", (_rule("r", "imaging"),), NO_PROVENANCE)
    assert eclipse_first.modes() == ("idle", "imaging")


def test_limit_name_hot() -> None:
    """The two hot limits trip upward, the two cold ones downward; values are file keys."""
    assert {name for name in LimitName if name.hot} == {
        LimitName.HOT_OPERATING,
        LimitName.HOT_SURVIVAL,
    }
    assert {name.value for name in LimitName} == {
        "cold_survival_c", "cold_operating_c", "hot_operating_c", "hot_survival_c",
    }  # fmt: skip


@pytest.mark.parametrize(
    ("name", "value"),
    [
        (LimitName.COLD_SURVIVAL, 248.15),
        (LimitName.COLD_OPERATING, 268.15),
        (LimitName.HOT_OPERATING, 318.15),
        (LimitName.HOT_SURVIVAL, 333.15),
    ],
)
def test_limits_value_k(name: LimitName, value: float) -> None:
    """Each name gives its own limit (four distinct values); an unset limit is None."""
    limits = Limits(248.15, 268.15, 318.15, 333.15, None, NO_PROVENANCE)
    assert limits.value_k(name) == value
    unset = Limits(None, None, None, None, 0.1, NO_PROVENANCE)
    assert unset.value_k(name) is None

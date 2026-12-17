"""Dataset loading and the fitness function."""
import random

import pytest

from fitness import FitnessResult, fitness
from instance import load_instance


@pytest.fixture(scope="module")
def inst():
    return load_instance("data")


def empty_schedule(inst):
    return {n: [None] * inst.n_days for n in inst.nurses}


def test_instance_contents(inst):
    assert inst.n_weeks == 4 and inst.n_days == 28
    assert list(inst.nurses) == ["Patrick", "Andrea", "Stefaan", "Sara", "Nguyen"]
    assert set(inst.shifts) == {"Early", "Late", "Night", "OnCall"}
    assert inst.forbidden["OnCall"] == ["Early", "Late", "Night", "OnCall"]


def test_one_week_subinstance(inst):
    week = inst.one_week(0)
    assert week.n_days == 7 and week.n_weeks == 1
    assert week.weeks[0] is inst.weeks[0]


def test_empty_schedule_reference_values(inst):
    """Hand-checked numbers: every minimum is missed (98) and the soft total is 9340."""
    result = fitness(empty_schedule(inst), inst)
    assert result.score == (98, 9340)
    assert result.soft_breakdown["optimal_coverage"] == 4350
    assert result.soft_breakdown["consecutive_days_off"] == 3750
    assert result.soft_breakdown["total_assignments"] == 1180
    assert result.soft_breakdown["consecutive_shift"] == 60


def test_scalar_puts_hard_violations_first():
    result = FitnessResult(1, 5, {}, {})
    assert result.scalar() == 10_005
    assert FitnessResult(0, 9_999, {}, {}).scalar() < result.scalar()


def test_fitness_rejects_wrong_shape(inst):
    bad = empty_schedule(inst)
    bad["Sara"] = bad["Sara"][:10]
    with pytest.raises(ValueError):
        fitness(bad, inst)
    with pytest.raises(ValueError):
        fitness({}, inst)


def test_unknown_skill_is_a_hard_violation(inst):
    s = empty_schedule(inst)
    s["Sara"][3] = ("Early", "HeadNurse")        # Sara is not a head nurse
    assert fitness(s, inst).hard_breakdown["missing_skill_or_invalid_assignment"] == 1


def test_fitness_is_deterministic(inst):
    rng = random.Random(1)
    options = [(sh, sk) for sh in inst.shifts for sk in ("HeadNurse", "Nurse")]
    s = {n: [rng.choice(options + [None]) for _ in range(inst.n_days)] for n in inst.nurses}
    assert fitness(s, inst) == fitness(s, inst)

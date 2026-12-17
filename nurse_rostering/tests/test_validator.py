"""The validator is written independently of fitness.py, so the two must agree."""
import random

import pytest

from backtracking import backtracking
from fitness import fitness
from instance import load_instance
from validator import hard_count, is_valid, report, validate


@pytest.fixture(scope="module")
def inst():
    return load_instance("data")


@pytest.fixture(scope="module")
def valid(inst):
    """A schedule known to satisfy every hard constraint (found by our Backtracking)."""
    schedule, _ = backtracking(inst)
    assert schedule is not None
    return schedule


def copy_of(schedule):
    return {n: list(row) for n, row in schedule.items()}


def test_valid_schedule_passes_both(valid, inst):
    assert is_valid(valid, inst)
    assert fitness(valid, inst).hard_violations == 0
    assert report(valid, inst).startswith("VALID")


def test_empty_schedule_fails_on_coverage_only(inst):
    empty = {n: [None] * inst.n_days for n in inst.nurses}
    problems = validate(empty, inst)
    assert problems and all("needs" in msg for _, msg in problems)
    assert hard_count(empty, inst) == fitness(empty, inst).hard_violations == 98


def test_forbidden_succession_against_history(valid, inst):
    s = copy_of(valid)
    s["Patrick"][0] = ("Early", "Nurse")          # Patrick's last shift in the history is Night
    assert any("cannot follow Night (history)" in m for _, m in validate(s, inst))


def test_forbidden_succession_inside_the_period(valid, inst):
    s = copy_of(valid)
    s["Sara"][4], s["Sara"][5] = ("Night", "Nurse"), ("Early", "Nurse")
    assert any("Early cannot follow Night" in m for _, m in validate(s, inst))


def test_missing_skill_detected(valid, inst):
    s = copy_of(valid)
    day = next(d for d, a in enumerate(s["Sara"]) if a)
    s["Sara"][day] = (s["Sara"][day][0], "HeadNurse")    # Sara is not a head nurse
    assert any("lacks skill" in m for _, m in validate(s, inst))


def test_unknown_shift_and_unknown_nurse(valid, inst):
    s = copy_of(valid)
    s["Sara"][0] = ("Brunch", "Nurse")
    assert any("unknown shift" in m for _, m in validate(s, inst))
    s = copy_of(valid)
    s["Ghost"] = [None] * inst.n_days
    assert any("unknown nurse" in m for _, m in validate(s, inst))


def test_bad_shape_is_reported_not_crashed(valid, inst):
    s = copy_of(valid)
    s["Sara"] = s["Sara"][:10]
    assert any("expected 28" in m for _, m in validate(s, inst))


def test_validator_and_fitness_agree_on_random_schedules(inst):
    options = [(sh, sk) for sh in inst.shifts for sk in ("HeadNurse", "Nurse")]
    for seed in range(200):
        r = random.Random(seed)
        p = r.choice([0.2, 0.5, 0.8])
        s = {n: [r.choice(options) if r.random() < p else None for _ in range(inst.n_days)]
             for n in inst.nurses}
        assert hard_count(s, inst) == fitness(s, inst).hard_violations, seed

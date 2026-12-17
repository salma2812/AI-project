"""Backtracking: finds hard-valid schedules, reports impossibility, honours the time limit."""
import copy

import pytest

from backtracking import backtracking
from experiments import scale_instance
from fitness import fitness
from instance import load_instance
from validator import is_valid, report


@pytest.fixture(scope="module")
def inst():
    return load_instance("data")


@pytest.fixture(scope="module")
def week(inst):
    return inst.one_week(0)


def test_finds_valid_schedule_for_week_one(week):
    schedule, stats = backtracking(week)
    assert schedule is not None, stats
    assert is_valid(schedule, week), report(schedule, week)
    assert fitness(schedule, week).hard_violations == 0


def test_finds_valid_schedule_for_all_four_weeks(inst):
    schedule, _ = backtracking(inst)
    assert schedule is not None and is_valid(schedule, inst)


def test_schedule_has_right_shape(week):
    schedule, _ = backtracking(week)
    assert set(schedule) == set(week.nurses)
    assert all(len(row) == 7 for row in schedule.values())


def test_does_not_assign_beyond_the_minimum(week):
    """Cells are only filled while a minimum is uncovered, so coverage == minimum exactly."""
    schedule, _ = backtracking(week)
    for dow in range(7):
        for (shift, skill), per_day in week.weeks[0]["requirements"].items():
            have = sum(1 for row in schedule.values() if row[dow] == (shift, skill))
            assert have == per_day[dow][0]


def test_returns_none_when_impossible(week):
    impossible = copy.deepcopy(week)
    impossible.weeks[0]["requirements"][("Early", "Nurse")][0] = (9, 9)
    schedule, stats = backtracking(impossible)
    assert schedule is None and not stats["timed_out"]


def test_does_not_modify_the_instance(week):
    before = copy.deepcopy(week.weeks)
    backtracking(week)
    assert week.weeks == before


def test_stats_are_reported(week):
    _, stats = backtracking(week)
    assert stats["nodes"] > 0 and stats["seconds"] >= 0 and stats["timed_out"] is False


def test_time_limit_stops_the_search(inst):
    big = scale_instance(inst, 32)
    schedule, stats = backtracking(big, time_limit=0.2)
    assert stats["timed_out"] and schedule is None


def test_large_instance_does_not_hit_recursion_limit(inst):
    big = scale_instance(inst, 8)           # 40 nurses x 28 days = 1120 cells > default limit
    schedule, stats = backtracking(big, time_limit=30)
    assert schedule is not None and is_valid(schedule, big)

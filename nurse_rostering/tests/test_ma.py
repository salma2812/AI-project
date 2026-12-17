"""Memetic algorithm: local-search moves and the full run."""
import random

import pytest

from fitness import fitness
from ga import run_ga
from ga_individual import copy_schedule, random_individual
from instance import load_instance
from memetic import (_try_clear, _try_fill, _try_swap, coverage_deficits, local_search,
                     run_ma, violated_requests)
from validator import is_valid


@pytest.fixture(scope="module")
def inst():
    return load_instance("data")


def test_local_search_never_makes_fitness_worse(inst):
    for seed in range(5):
        rng = random.Random(seed)
        start = random_individual(inst, rng)
        improved = local_search(start, inst, rng, max_attempts=50)
        assert fitness(improved, inst).score <= fitness(start, inst).score


def test_local_search_does_not_modify_input(inst):
    rng = random.Random(0)
    start = random_individual(inst, rng)
    snapshot = copy_schedule(start)
    local_search(start, inst, rng, max_attempts=20)
    assert start == snapshot


def test_local_search_improves_a_poor_schedule(inst):
    empty = {n: [None] * inst.n_days for n in inst.nurses}
    improved = local_search(empty, inst, random.Random(0), max_attempts=200)
    assert fitness(improved, inst).score < fitness(empty, inst).score


def test_swap_exchanges_cells_only_when_skills_allow(inst):
    s = {n: [None] * inst.n_days for n in inst.nurses}
    s["Patrick"][0] = ("Early", "HeadNurse")
    nurses = ["Patrick", "Sara"]                     # Sara cannot be head nurse
    assert _try_swap(s, inst, random.Random(0), nurses, 0) is False
    assert s["Patrick"][0] == ("Early", "HeadNurse")
    s["Patrick"][0] = ("Early", "Nurse")
    assert _try_swap(s, inst, random.Random(0), nurses, 0) is True
    assert s["Sara"][0] == ("Early", "Nurse") and s["Patrick"][0] is None


def test_fill_covers_a_deficit_without_breaking_successions(inst):
    s = {n: [None] * inst.n_days for n in inst.nurses}
    deficits = coverage_deficits(s, inst)
    assert deficits
    assert _try_fill(s, inst, random.Random(0), list(inst.nurses), deficits) is True
    assert fitness(s, inst).hard_breakdown["forbidden_succession"] == 0
    assert sum(1 for row in s.values() for c in row if c) == 1


def test_clear_removes_a_requested_day_off(inst):
    nurse, requests = next((n, r) for n, r in inst.off_requests.items() if r)
    day, shift = requests[0]
    s = {n: [None] * inst.n_days for n in inst.nurses}
    s[nurse][day] = ("Early", "Nurse") if shift in ("Any", "Early") else (shift, "Nurse")
    bad = violated_requests(s, inst)
    assert (nurse, day) in bad
    _try_clear(s, random.Random(0), [(nurse, day)])
    assert s[nurse][day] is None


def test_run_ma_same_seed_same_result(inst):
    a, _ = run_ma(inst, pop_size=8, generations=3, seed=7, local_search_attempts=10)
    b, _ = run_ma(inst, pop_size=8, generations=3, seed=7, local_search_attempts=10)
    assert a == b


def test_run_ma_returns_valid_schedule(inst):
    schedule, history = run_ma(inst, pop_size=20, generations=30, seed=1,
                               local_search_attempts=50)
    assert is_valid(schedule, inst)
    assert history[-1] <= history[0]


def test_ma_beats_ga_with_the_same_generations(inst):
    """Averaged over a few seeds so one lucky run cannot decide the test."""
    ga = [run_ga(inst, pop_size=20, generations=20, seed=s)[1][-1] for s in range(3)]
    ma = [run_ma(inst, pop_size=20, generations=20, seed=s, local_search_attempts=50)[1][-1]
          for s in range(3)]
    assert sum(ma) < sum(ga)

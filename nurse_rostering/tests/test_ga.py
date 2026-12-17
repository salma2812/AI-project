"""Genetic algorithm building blocks and a short end-to-end run."""
import random

import pytest

from fitness import fitness
from ga import crossover, mutate, run_ga, tournament_select
from ga_individual import (copy_schedule, evaluate, nurse_options,
                           previous_shift, random_individual, repair)
from instance import load_instance
from validator import is_valid


@pytest.fixture(scope="module")
def inst():
    return load_instance("data")


def test_nurse_options_respect_skills(inst):
    assert {skill for _, skill in nurse_options(inst, "Sara")} == {"Nurse"}
    assert len(nurse_options(inst, "Patrick")) == 2 * len(inst.shifts)


def test_random_individual_is_legal_per_cell(inst):
    s = random_individual(inst, random.Random(0))
    assert set(s) == set(inst.nurses)
    for nurse, row in s.items():
        assert len(row) == inst.n_days
        for d, cell in enumerate(row):
            if cell is None:
                continue
            assert cell[1] in inst.nurses[nurse]["skills"]
            prev = previous_shift(s, inst, nurse, d)
            assert prev is None or cell[0] not in inst.forbidden_sets.get(prev, ())


def test_random_individual_is_seeded(inst):
    assert random_individual(inst, random.Random(3)) == random_individual(inst, random.Random(3))


def test_copy_schedule_is_independent(inst):
    s = random_individual(inst, random.Random(0))
    original = s["Sara"][0]
    c = copy_schedule(s)
    c["Sara"][0] = ("Night", "Nurse") if original != ("Night", "Nurse") else None
    assert s["Sara"][0] == original and c["Sara"] is not s["Sara"]


def test_repair_clears_illegal_cells_and_keeps_legal_ones(inst):
    s = random_individual(inst, random.Random(0))
    s["Sara"][0] = ("Early", "HeadNurse")            # missing skill
    s["Patrick"][0] = ("Early", "Nurse")             # forbidden after history Night
    fixed = repair(s, inst)
    assert fixed["Sara"][0] is None and fixed["Patrick"][0] is None
    assert fitness(fixed, inst).hard_breakdown["forbidden_succession"] == 0
    assert fitness(fixed, inst).hard_breakdown["missing_skill_or_invalid_assignment"] == 0
    assert s["Sara"][0] == ("Early", "HeadNurse")    # input untouched


def test_crossover_takes_a_prefix_from_a_and_a_suffix_from_b(inst):
    a = {n: [("Early", "Nurse")] * inst.n_days for n in inst.nurses}
    b = {n: [None] * inst.n_days for n in inst.nurses}
    child = crossover(a, b, random.Random(0))
    for row in child.values():
        cut = row.index(None)
        assert all(c == ("Early", "Nurse") for c in row[:cut]) and all(c is None for c in row[cut:])


def test_mutation_rate_zero_changes_nothing_and_input_is_kept(inst):
    s = random_individual(inst, random.Random(0))
    snapshot = copy_schedule(s)
    assert mutate(s, inst, random.Random(0), rate=0.0) == s
    mutate(s, inst, random.Random(0), rate=1.0)
    assert s == snapshot


def test_tournament_picks_the_best_contender():
    population = ["a", "b", "c"]
    assert tournament_select(population, [3, 1, 2], random.Random(0), k=3) == "b"


def test_run_ga_is_deterministic_and_elitist(inst):
    a, hist_a = run_ga(inst, pop_size=10, generations=8, seed=4)
    b, hist_b = run_ga(inst, pop_size=10, generations=8, seed=4)
    assert a == b and hist_a == hist_b
    assert len(hist_a) == 8
    assert all(x >= y for x, y in zip(hist_a, hist_a[1:]))       # best never gets worse
    assert evaluate(a, inst) == hist_a[-1]


def test_run_ga_improves_on_random_start(inst):
    _, history = run_ga(inst, pop_size=20, generations=30, seed=1)
    assert history[-1] < history[0]


def test_run_ga_works_on_one_week(inst):
    week = inst.one_week(0)
    schedule, _ = run_ga(week, pop_size=20, generations=30, seed=0)
    assert is_valid(schedule, week)

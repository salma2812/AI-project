from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import experiments
from backtracking import backtracking
from instance import load_instance
from validator import is_valid


@pytest.fixture(scope="module")
def inst():
    return load_instance("data")


def test_scale_instance_multiplies_nurses_and_requirements(inst):
    big = experiments.scale_instance(inst, 3)
    assert len(big.nurses) == 15 and set(big.history) == set(big.nurses)
    assert big.n_days == inst.n_days
    key = ("Early", "Nurse")
    assert big.weeks[0]["requirements"][key][0] == tuple(3 * v for v in inst.weeks[0]["requirements"][key][0])
    assert is_valid(backtracking(big)[0], big)


def test_scale_instance_does_not_change_the_original(inst):
    nurses_before = list(inst.nurses)
    experiments.scale_instance(inst, 2)
    assert list(inst.nurses) == nurses_before


def test_eval_counter_marks_every_generation(inst):
    from ga import run_ga
    row, curve = experiments.run_evolutionary("GA", inst, run_ga, 8, 0, generations=5)
    assert len(curve) == 5
    assert row["work"] == 8 + 5 * (8 - experiments.ELITE)
    assert [x for x, _ in curve] == sorted(x for x, _ in curve)


def test_eval_counter_restores_fitness(inst):
    import ga_individual
    import memetic
    original = ga_individual.fitness
    with experiments.count_evaluations(4):
        pass
    assert ga_individual.fitness is original and memetic.fitness is original


def test_summarize_groups_rows():
    rows = [{"algo": "A", "scope": "s", "soft": 10, "time_s": 1, "work": 4, "valid": True},
            {"algo": "A", "scope": "s", "soft": 20, "time_s": 3, "work": 6, "valid": False}]
    (entry,) = experiments.summarize(rows)
    assert entry["soft_mean"] == 15 and entry["soft_std"] == 5 and entry["valid"] == 1
    assert entry["time_mean"] == 2 and entry["work_mean"] == 5


def test_quick_run_writes_all_outputs(tmp_path):
    experiments.main(["--quick", "--out", str(tmp_path)])
    names = {p.name for p in tmp_path.iterdir()}
    for expected in ("comparison.png", "evolution.png", "scalability.png", "params.png",
                     "comparison_summary.csv", "scalability.csv", "params_summary.csv"):
        assert expected in names


GUI_FILE = str(Path(__file__).resolve().parent.parent / "gui.py")


def _widget(widgets, label):
    return next(w for w in widgets if w.label == label)


def run_gui(algo, scope="Week 1"):
    """Drive the Streamlit app headlessly: pick an algorithm and period, press Solve."""
    at = AppTest.from_file(GUI_FILE, default_timeout=120).run()
    at.selectbox[0].select(algo).run()

    period = _widget(at.radio, "Period")
    if scope != "Week 1":                      # any other scope = the "All N weeks" option
        scope = next(o for o in period.options if o != "Week 1")
    period.set_value(scope).run()

    if algo != "Backtracking":
        # generations: keep the test fast
        _widget(at.number_input, "Generations").set_value(5).run()
    at.button[0].click().run()
    return at


def test_gui_loads_without_errors():
    at = AppTest.from_file(GUI_FILE).run()
    assert not at.exception and at.title[0].value == "Nurse Rostering Solver"


@pytest.mark.parametrize("algo", ["Backtracking", "Genetic Algorithm", "Memetic Algorithm"])
def test_gui_shows_a_roster_for_each_algorithm(algo):
    at = run_gui(algo)
    assert not at.exception
    assert any("Hard violations" in m.value for m in at.markdown)
    assert len(at.dataframe) == 1


def test_gui_backtracking_result_is_valid_for_all_weeks():
    at = run_gui("Backtracking", "All 4 weeks")
    assert not at.exception
    assert at.code[0].value.startswith("VALID")

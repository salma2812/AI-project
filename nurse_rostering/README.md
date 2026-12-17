# Hospital Nurse Rostering (AI310 / CS361, project 18)

Assign nurses to shifts over a 4-week period with three solvers, all in Python:

| Solver | File | What it does |
|---|---|---|
| Backtracking | `backtracking.py` | Finds a schedule that satisfies every **hard** constraint (meant for one week). |
| Genetic Algorithm | `ga.py`, `ga_individual.py` | Evolves whole schedules; fitness = hard violations x 10000 + soft penalty. |
| Memetic Algorithm | `memetic.py` | GA + local search (swap / fill / clear) applied to every child. |

## Layout

```
data/               dataset (INRC-II n005w4 + custom OnCall shift): Sc-*, H0-*, WD-*-custom-0..3
instance.py         load_instance("data") -> Instance; load_instance_from_files({name: bytes}) for uploads
fitness.py          fitness(schedule, inst) -> hard violations + weighted soft penalty (INRC-II weights)
validator.py        independent hard-constraint checker that explains each violation
backtracking.py     Backtracking with forward checking
ga_individual.py    representation, random individual, repair, helpers
ga.py               Genetic Algorithm
memetic.py          Memetic Algorithm
experiments.py      all experiments -> results/*.csv and results/*.png
gui.py              basic GUI (Streamlit): built-in dataset or upload your own files, evolution plot
tests/              pytest suite
```

Schedule format: `{nurse: [None | (shift, skill), ...]}` with `inst.n_days` (= 28) cells per nurse;
`None` is a day off.

## Install and run

```bash
pip install -r requirements.txt

streamlit run gui.py               # GUI at http://localhost:8501 (choose "Upload my own files" for other data)
python experiments.py              # all experiments (about 8 minutes), writes ./results
python experiments.py --only compare scalability   # or choose experiments
python experiments.py --quick      # tiny budgets, only checks that everything runs
python -m pytest                   # tests (about 25 seconds)
```

Use from code:

```python
from instance import load_instance
from backtracking import backtracking
from memetic import run_ma
from fitness import fitness
from validator import report

inst = load_instance("data")
week = inst.one_week(0)                          # 1-week instance for Backtracking
schedule, stats = backtracking(week)
schedule, history = run_ma(inst, pop_size=20, generations=40, seed=0)
print(fitness(schedule, inst).score)             # (hard, soft)
print(report(schedule, inst))                    # VALID or the list of violations
```

## Experiments (`results/`)

| File | Content |
|---|---|
| `comparison_summary.csv`, `comparison.png` | Backtracking vs GA vs MA, 1 week and 4 weeks: soft penalty, time, work |
| `evolution.png`, `evolution_1week.png` | Best fitness vs fitness evaluations and vs generations (mean +- std over seeds) |
| `scalability.csv`, `scalability.png` | Backtracking on instances with k times more nurses and requirements |
| `params_summary.csv`, `params.png` | Population size, mutation rate and local-search budget sweeps |
| `*_runs.csv` | every individual run |

The GA is run with the same number of generations as the MA and with the same number of fitness
evaluations ("GA (same evals)"), because the MA spends extra evaluations in its local search.
All runs are deterministic for their seed.

## Dataset

INRC-II instance `n005w4` (5 nurses, 4 weeks; early / late / night shifts, `HeadNurse` and `Nurse`
skills, FullTime and PartTime contracts). The original data has no on-call shift, so an `OnCall`
shift (1 consecutive day, must be followed by a day off) was added to the scenario and to the week
files. Total daily OnCall optimal = 31 (average of the three existing shifts' total minimum
coverage: (29 + 31 + 33) / 3), total OnCall minimum = 5 (a design decision that keeps the hard
constraints satisfiable with five nurses).

Facts worth knowing: the total minimum coverage is 98 assignments while the contracts allow at most
88, so the soft `total_assignments` penalty can never reach 0; an empty schedule scores
`(98, 9340)`.

## Fitness

Hard (counted, 10000 each in the scalar fitness): minimum coverage per day/shift/skill, valid
shift and skill, forbidden shift successions (day 0 is checked against the history).
Soft weights (INRC-II): optimal coverage 30, consecutive same shift 15, consecutive working days 30,
consecutive days off 30, shift-off requests 10, complete weekends 30, total assignments 20,
working weekends 30.

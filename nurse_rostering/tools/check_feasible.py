"""check_feasible.py - REFERENCE TOOL ONLY (needs: pip install ortools).

Tells you whether the instance has ANY schedule that satisfies every hard constraint, and can
save one as a test fixture.  It is NOT one of the project's algorithms - the course requires our
own Backtracking / GA / Memetic, so never present this solver as part of the solution.

    python tools/check_feasible.py data [--save tests/valid_schedule.json]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from instance import load_instance  # noqa: E402


def solve_hard(inst, seconds=30):
    from ortools.sat.python import cp_model
    m = cp_model.CpModel()
    x = {}
    for n, info in inst.nurses.items():
        for t in range(inst.n_days):
            for s in inst.shifts:
                for k in info["skills"]:
                    x[n, t, s, k] = m.NewBoolVar("")
            m.Add(sum(x[n, t, s, k] for s in inst.shifts for k in info["skills"]) <= 1)
    for t in range(inst.n_days):
        w, dow = divmod(t, 7)
        for (s, k), per_day in inst.weeks[w]["requirements"].items():
            m.Add(sum(x[n, t, s, k] for n in inst.nurses if (n, t, s, k) in x) >= per_day[dow][0])

    def works(n, t, s):
        return sum(x[n, t, s, k] for k in inst.nurses[n]["skills"])

    for n in inst.nurses:
        last = inst.history[n]["last_shift"]
        for s in inst.shifts:
            if s in inst.forbidden_sets.get(last, ()):
                m.Add(works(n, 0, s) == 0)
            for t in range(1, inst.n_days):
                for prev, banned in inst.forbidden_sets.items():
                    if s in banned:
                        m.Add(works(n, t - 1, prev) + works(n, t, s) <= 1)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    status = solver.StatusName(solver.Solve(m))
    if status not in ("OPTIMAL", "FEASIBLE"):
        return status, None
    schedule = {n: [next(((s, k) for s in inst.shifts for k in inst.nurses[n]["skills"]
                          if solver.Value(x[n, t, s, k])), None)
                    for t in range(inst.n_days)] for n in inst.nurses}
    return status, schedule


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", nargs="?", default="data")
    ap.add_argument("--save")
    a = ap.parse_args()
    status, schedule = solve_hard(load_instance(a.data_dir))
    print("Hard-feasible:", status)
    if schedule and a.save:
        Path(a.save).write_text(json.dumps(schedule), encoding="utf-8")
        print("Saved", a.save)
    sys.exit(0 if schedule else 1)

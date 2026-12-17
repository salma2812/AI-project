"""generate_oncall.py - adds the custom OnCall shift to the original INRC-II week files.

The dataset has no OnCall shift, so (per the TA) it is generated from the existing
shifts' daily load.  Run once; the output files are the dataset we submit.

    python tools/generate_oncall.py --src original_data --out data --name n005w4

Reads  <src>/WD-<name>-<w>.txt          (original files, no OnCall)
Writes <out>/WD-<name>-custom-<w>.txt   (same + "OnCall" rows)

Scenario file: Sc-<name>-custom.txt is edited BY HAND (add `OnCall (1,1)` to SHIFT_TYPES and
`OnCall 4 Early Late Night OnCall` to the forbidden successions).  It is not generated here.

How the numbers are made (all deterministic for a given --seed):
  * OPTIMAL total (--opt-total) is spread over the days in proportion to that day's existing
    minimum load (largest-remainder rounding, random tie-break).
  * MINIMUM total (--min-total) is placed on days whose optimal >= 1, calmest days first, and
    a day is accepted ONLY if the instance still has a schedule satisfying every hard
    constraint (checked with tools/check_feasible.py, needs `pip install ortools`).
    Why: with 5 nurses, an OnCall minimum on the wrong day (OnCall forces a day off after it,
    Night can only be followed by Night/OnCall/off) makes the hard constraints unsatisfiable,
    and the old rule (busiest days first) produced exactly that.  Calm-first alone is NOT enough
    (it still picked infeasible days), so the feasibility check is what guarantees validity.
    Without ortools the script falls back to calm-first and warns you.
"""
import argparse
import random
import re
import sys
from pathlib import Path

SKILLED = ("Early", "Late", "Night")


def read_daily_load(src, name, n_weeks):
    load = [0] * (7 * n_weeks)
    for w in range(n_weeks):
        for line in (Path(src) / f"WD-{name}-{w}.txt").read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) >= 3 and p[0] in SKILLED and p[1] in ("HeadNurse", "Nurse"):
                for dow, (mn, _) in enumerate(re.findall(r"\((\d+),(\d+)\)", line)):
                    load[w * 7 + dow] += int(mn)
    return load


def spread_optimal(load, total, rnd):
    share = [x / sum(load) * total for x in load]
    opt = [int(s) for s in share]
    order = sorted(range(len(load)), key=lambda i: (share[i] - opt[i], rnd.random()), reverse=True)
    for i in order[: total - sum(opt)]:
        opt[i] += 1
    return opt


def choose_min_days(load, opt, total, rnd, is_feasible=None):
    """Greedy: calmest days first; keep a day only if is_feasible(min_array) is True."""
    candidates = [i for i in range(len(load)) if opt[i] >= 1]
    candidates.sort(key=lambda i: (load[i], rnd.random()))
    mn = [0] * len(load)
    picked = 0
    for i in candidates:
        if picked == total:
            break
        mn[i] = 1
        if is_feasible is not None and not is_feasible(mn):
            mn[i] = 0
            continue
        picked += 1
    return mn


def write_week_files(src, out, name, n_weeks, mn, opt):
    Path(out).mkdir(parents=True, exist_ok=True)
    for w in range(n_weeks):
        lines = (Path(src) / f"WD-{name}-{w}.txt").read_text(encoding="utf-8").rstrip().splitlines()
        row = lambda d: f"({mn[w * 7 + d]},{opt[w * 7 + d]})"
        oncall = ["OnCall HeadNurse " + " ".join("(0,0)" for _ in range(7)),
                  "OnCall Nurse " + " ".join(row(d) for d in range(7))]
        cut = next(i for i, l in enumerate(lines) if l.startswith("SHIFT_OFF_REQUESTS"))
        text = "\n".join(lines[:cut] + oncall + [""] + lines[cut:]) + "\n"
        text = text.replace(f"WEEK_DATA\n{name}\n", f"WEEK_DATA\n{name}-custom\n", 1)
        (Path(out) / f"WD-{name}-custom-{w}.txt").write_text(text, encoding="utf-8")


def make_feasibility_check(args):
    """Return a function(min_array) -> bool, or None if ortools / scenario files are missing."""
    try:
        import ortools  # noqa: F401
    except ImportError:
        return None
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from instance import load_instance
    from check_feasible import solve_hard
    out = Path(args.out)
    if not list(out.glob("Sc-*.txt")) or not list(out.glob("H0-*.txt")):
        return None

    def is_feasible(mn):
        write_week_files(args.src, out, args.name, args.weeks, mn, args._opt)
        status, _ = solve_hard(load_instance(out), seconds=20)
        return status in ("OPTIMAL", "FEASIBLE")
    return is_feasible


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="original_data")
    ap.add_argument("--out", default="data")
    ap.add_argument("--name", default="n005w4")
    ap.add_argument("--weeks", type=int, default=4)
    ap.add_argument("--min-total", type=int, default=5)
    ap.add_argument("--opt-total", type=int, default=31)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    rnd = random.Random(a.seed)
    load = read_daily_load(a.src, a.name, a.weeks)
    opt = spread_optimal(load, a.opt_total, rnd)
    a._opt = opt
    check = make_feasibility_check(a)
    if check is None:
        print("WARNING: ortools or Sc/H0 files in --out not found -> picking calmest days WITHOUT "
              "a feasibility check. Run tools/check_feasible.py afterwards.")
    mn = choose_min_days(load, opt, a.min_total, rnd, check)
    assert all(mn[i] <= opt[i] for i in range(len(load)))
    assert sum(opt) == a.opt_total
    if sum(mn) < a.min_total:
        print(f"WARNING: only {sum(mn)} of {a.min_total} OnCall-min days could be placed feasibly.")
    write_week_files(a.src, a.out, a.name, a.weeks, mn, opt)

    print("OnCall min per day:", mn, "sum", sum(mn))
    print("OnCall opt per day:", opt, "sum", sum(opt))
    if check is not None:
        print("Feasibility checked with CP-SAT: the instance has a hard-valid schedule.")


if __name__ == "__main__":
    main()

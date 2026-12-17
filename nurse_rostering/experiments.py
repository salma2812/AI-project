import argparse
import copy
import csv
import statistics
import time
from contextlib import contextmanager
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402

import ga_individual             # noqa: E402
import memetic                   # noqa: E402
from backtracking import backtracking          # noqa: E402
from fitness import fitness                    # noqa: E402
from ga import run_ga                          # noqa: E402
from instance import load_instance             # noqa: E402
from memetic import run_ma                     # noqa: E402
from validator import is_valid                 # noqa: E402

ELITE = 2
COLORS = {"Backtracking": "#2a9d8f", "GA": "#8d99ae", "GA (same evals)": "#457b9d", "MA": "#e76f51"}


# ------------------------------------------------------------- counting evaluations
class EvalCounter:
    """Counts fitness evaluations and remembers the running total at each generation end."""

    def __init__(self, pop_size, elite=ELITE):
        self.pop_size, self.elite = pop_size, elite
        self.total = 0          # every evaluation (GA + local search)
        self.ga_evals = 0       # evaluations made by the GA loop itself
        self.marks = []         # `total` at the end of every generation

    def ga_call(self):
        self.ga_evals += 1
        self.total += 1
        done = self.ga_evals - self.pop_size          # children evaluated so far
        per_gen = self.pop_size - self.elite
        if done > 0 and done % per_gen == 0:
            self.marks.append(self.total)

    def local_search_call(self):
        self.total += 1


@contextmanager
def count_evaluations(pop_size):
    """Temporarily wrap the `fitness` used by ga_individual (GA) and memetic (local search)."""
    counter = EvalCounter(pop_size)
    real = ga_individual.fitness

    def ga_fit(schedule, inst):
        counter.ga_call()
        return real(schedule, inst)

    def ls_fit(schedule, inst):
        counter.local_search_call()
        return real(schedule, inst)

    ga_individual.fitness, memetic.fitness = ga_fit, ls_fit
    try:
        yield counter
    finally:
        ga_individual.fitness, memetic.fitness = real, real


# ------------------------------------------------------------------ single runs
def run_evolutionary(label, inst, runner, pop_size, seed, **kwargs):
    """Run the GA or MA once. Returns (row, curve) with curve = [(evaluations, best_fitness)]."""
    with count_evaluations(pop_size) as counter:
        start = time.perf_counter()
        schedule, history = runner(inst, pop_size=pop_size, seed=seed, **kwargs)
        elapsed = time.perf_counter() - start
    result = fitness(schedule, inst)
    row = {"algo": label, "seed": seed, "hard": result.hard_violations,
           "soft": result.soft_penalty, "time_s": round(elapsed, 3),
           "work": counter.total, "valid": is_valid(schedule, inst)}
    return row, list(zip(counter.marks, history))


def run_backtracking(inst, time_limit):
    """Run Backtracking once. `work` is the number of search nodes."""
    schedule, stats = backtracking(inst, time_limit=time_limit)
    row = {"algo": "Backtracking", "seed": "-", "time_s": stats["seconds"],
           "work": stats["nodes"], "backtracks": stats["backtracks"],
           "timed_out": stats["timed_out"], "valid": schedule is not None}
    if schedule is not None:
        result = fitness(schedule, inst)
        row.update(hard=result.hard_violations, soft=result.soft_penalty)
    else:
        row.update(hard=None, soft=None)
    return row


# ------------------------------------------------------------------- summaries
def summarize(rows, keys=("scope", "algo")):
    """Group rows by `keys`; mean/std of soft, time and work, plus the number of valid runs."""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r.get(k) for k in keys), []).append(r)
    table = []
    for key, sub in groups.items():
        soft = [r["soft"] for r in sub if r["soft"] is not None]
        entry = dict(zip(keys, key))
        entry.update(
            runs=len(sub), valid=sum(bool(r["valid"]) for r in sub),
            soft_mean=round(statistics.mean(soft), 1) if soft else None,
            soft_std=round(statistics.pstdev(soft), 1) if soft else None,
            soft_min=min(soft) if soft else None,
            time_mean=round(statistics.mean(r["time_s"] for r in sub), 4),
            work_mean=round(statistics.mean(r["work"] for r in sub)))
        table.append(entry)
    return table


def print_table(table, title):
    print(f"\n=== {title} ===")
    for entry in table:
        print("  " + " | ".join(f"{k}={v}" for k, v in entry.items()))


def write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# -------------------------------------------------- experiment 1: Backtracking vs GA vs MA
def run_comparison(inst, seeds, pop_size, generations, ls_attempts, bt_time_limit=60):
    """Backtracking, GA (two budgets) and MA on the 1-week and the full instance.

    Returns (rows, curves) where curves[(scope, algo)] = list of per-seed curves.
    """
    rows, curves = [], {}
    for scope, sub in (("1 week", inst.one_week(0)), (f"{inst.n_weeks} weeks", inst)):
        row = run_backtracking(sub, bt_time_limit)
        row["scope"] = scope
        rows.append(row)
        print(row, flush=True)

        for seed in seeds:
            ma_row, ma_curve = run_evolutionary(
                "MA", sub, run_ma, pop_size, seed, generations=generations,
                local_search_attempts=ls_attempts)
            # GA with the same number of generations (much cheaper) ...
            ga_row, ga_curve = run_evolutionary(
                "GA", sub, run_ga, pop_size, seed, generations=generations)
            # ... and GA with the same number of fitness evaluations as the MA.
            same_gens = max(1, round((ma_row["work"] - pop_size) / (pop_size - ELITE)))
            ge_row, ge_curve = run_evolutionary(
                "GA (same evals)", sub, run_ga, pop_size, seed, generations=same_gens)
            for r, c in ((ga_row, ga_curve), (ma_row, ma_curve), (ge_row, ge_curve)):
                r["scope"] = scope
                rows.append(r)
                curves.setdefault((scope, r["algo"]), []).append(c)
                print(r, flush=True)
    return rows, curves


def _resample(curves, n_points=200):
    """Put several (evaluations, fitness) step curves on one log-spaced grid -> mean, std."""
    lo = max(c[0][0] for c in curves)
    hi = min(c[-1][0] for c in curves)
    grid = np.geomspace(lo, max(hi, lo + 1), n_points)
    values = []
    for c in curves:
        xs = np.array([p[0] for p in c])
        ys = np.array([p[1] for p in c], dtype=float)
        values.append(ys[np.searchsorted(xs, grid, side="right") - 1])
    values = np.array(values)
    return grid, values.mean(axis=0), values.std(axis=0)


def plot_evolution(curves, scope, path):
    """Best fitness vs fitness evaluations (fair) and vs generations, mean +- std over seeds."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for algo in ("GA", "GA (same evals)", "MA"):
        runs = curves.get((scope, algo))
        if not runs:
            continue
        grid, mean, std = _resample(runs)
        # "GA" and "GA (same evals)" share their seed, so they follow the same path at first:
        # draw the short GA run dashed on top so that it stays visible.
        style = {"linestyle": "--", "linewidth": 2, "zorder": 3} if algo == "GA" else {}
        ax1.plot(grid, mean, label=algo, color=COLORS[algo], **style)
        ax1.fill_between(grid, mean - std, mean + std, color=COLORS[algo], alpha=0.2)

        if algo == "GA (same evals)":      # thousands of generations: not comparable per generation
            continue
        length = min(len(c) for c in runs)
        ys = np.array([[p[1] for p in c[:length]] for c in runs], dtype=float)
        gens = np.arange(1, length + 1)
        ax2.plot(gens, ys.mean(axis=0), label=algo, color=COLORS[algo])
        ax2.fill_between(gens, ys.mean(axis=0) - ys.std(axis=0),
                         ys.mean(axis=0) + ys.std(axis=0), color=COLORS[algo], alpha=0.2)
    ax1.set(xscale="log", yscale="log", xlabel="fitness evaluations (log)",
            ylabel="best fitness (hard x 10000 + soft, log)",
            title=f"Evolution vs. computation - {scope}")
    ax2.set(yscale="log", xlabel="generation", ylabel="best fitness (log)",
            title=f"Same number of generations - {scope}")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(rows, path):
    """Bar charts of final soft penalty and runtime for every algorithm and scope."""
    table = summarize(rows)
    scopes = list(dict.fromkeys(t["scope"] for t in table))
    algos = [a for a in COLORS if any(t["algo"] == a for t in table)]
    width = 0.8 / len(algos)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, algo in enumerate(algos):
        for ax, mean_key, std_key in ((ax1, "soft_mean", "soft_std"), (ax2, "time_mean", None)):
            xs, ys, errs = [], [], []
            for j, scope in enumerate(scopes):
                entry = next((t for t in table if t["scope"] == scope and t["algo"] == algo), None)
                if entry and entry[mean_key] is not None:
                    xs.append(j + i * width - 0.4 + width / 2)
                    ys.append(entry[mean_key])
                    errs.append(entry[std_key] if std_key else 0)
            ax.bar(xs, ys, width, yerr=errs, color=COLORS[algo], label=algo, capsize=3)
    ax1.set(title="Final soft penalty of a hard-valid schedule (lower is better)",
            ylabel="soft penalty")
    ax2.set(title="Run time (log scale)", ylabel="seconds", yscale="log")
    for ax in (ax1, ax2):
        ax.set_xticks(range(len(scopes)))
        ax.set_xticklabels(scopes)
        ax.grid(axis="y", alpha=0.3)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------ experiment 2: scalability
def scale_instance(inst, k):
    """Instance with k times more nurses (clones) and k times the staffing requirements.

    Clone c of nurse N is called "N_c" and copies its contract, skills, history and
    shift-off requests, so the load per nurse stays the same while the search space grows.
    """
    big = copy.deepcopy(inst)
    names = list(inst.nurses)
    big.nurses, big.history = {}, {}
    for c in range(k):
        for n in names:
            name = n if c == 0 else f"{n}_{c}"
            big.nurses[name] = inst.nurses[n]
            big.history[name] = inst.history[n]
    for week in big.weeks.values():
        week["requirements"] = {key: [(lo * k, opt * k) for lo, opt in per_day]
                                for key, per_day in week["requirements"].items()}
        week["off_requests"] = [(n if c == 0 else f"{n}_{c}", shift, day)
                                for n, shift, day in week["off_requests"] for c in range(k)]
    big.__post_init__()
    return big


def run_scalability(inst, factors, time_limit):
    """Backtracking on `inst` scaled by each factor (hard constraints only)."""
    rows = []
    for k in factors:
        big = scale_instance(inst, k)
        row = run_backtracking(big, time_limit)
        row.update(factor=k, nurses=len(big.nurses), cells=len(big.nurses) * big.n_days,
                   backtracks=row["backtracks"])
        rows.append(row)
        print(row, flush=True)
    return rows


def plot_scalability(rows, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    nurses = [r["nurses"] for r in rows]
    ax1.plot(nurses, [max(r["time_s"], 1e-4) for r in rows], "o-", color=COLORS["Backtracking"])
    ax1.set(xlabel="number of nurses", ylabel="seconds (log)", yscale="log",
            title="Backtracking run time")
    ax2.plot(nurses, [r["work"] for r in rows], "o-", label="nodes", color=COLORS["Backtracking"])
    ax2.plot(nurses, [r["backtracks"] for r in rows], "s--", label="backtracks", color="#e9c46a")
    ax2.set(xlabel="number of nurses", ylabel="count (log)", yscale="log",
            title="Search effort")
    for r in rows:
        if r["timed_out"]:
            ax1.annotate("timeout", (r["nurses"], r["time_s"]))
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------- experiment 3: hyper-parameters
def run_param_sweeps(inst, seeds, base, sweeps):
    """Vary one parameter at a time around `base`.

    `sweeps` = [(parameter, values, algorithms)] where parameter is one of
    pop_size, mutation_rate, ls_attempts.  The sweep runs on the full instance.
    """
    rows = []
    for param, values, algos in sweeps:
        for value in values:
            cfg = dict(base, **{param: value})
            for algo in algos:
                for seed in seeds:
                    if algo == "MA":
                        row, _ = run_evolutionary(
                            "MA", inst, run_ma, cfg["pop_size"], seed,
                            generations=cfg["generations"], mutation_rate=cfg["mutation_rate"],
                            local_search_attempts=cfg["ls_attempts"])
                    else:
                        row, _ = run_evolutionary(
                            "GA", inst, run_ga, cfg["pop_size"], seed,
                            generations=cfg["generations"], mutation_rate=cfg["mutation_rate"])
                    row.update(param=param, value=value)
                    rows.append(row)
                    print(row, flush=True)
    return rows


def plot_params(rows, path):
    params = list(dict.fromkeys(r["param"] for r in rows))
    fig, axes = plt.subplots(1, len(params), figsize=(4.6 * len(params), 4.2), squeeze=False)
    for ax, param in zip(axes[0], params):
        sub = [r for r in rows if r["param"] == param]
        for algo in dict.fromkeys(r["algo"] for r in sub):
            values = sorted({r["value"] for r in sub if r["algo"] == algo})
            means, stds = [], []
            for v in values:
                soft = [r["soft"] for r in sub if r["algo"] == algo and r["value"] == v]
                means.append(statistics.mean(soft))
                stds.append(statistics.pstdev(soft))
            ax.errorbar(values, means, yerr=stds, marker="o", capsize=3,
                        label=algo, color=COLORS[algo])
        ax.set(xlabel=param, ylabel="final soft penalty", title=f"Effect of {param}")
        if param == "mutation_rate":
            ax.set_xscale("log")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------ main
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=("compare", "scalability", "params"),
                        help="run only these experiments (default: all)")
    parser.add_argument("--data", default="data", help="instance folder")
    parser.add_argument("--out", default="results", help="output folder")
    parser.add_argument("--seeds", type=int, default=5, help="number of seeds (0..n-1)")
    parser.add_argument("--quick", action="store_true", help="tiny budgets, smoke test only")
    args = parser.parse_args(argv)

    inst = load_instance(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chosen = args.only or ("compare", "scalability", "params")

    if args.quick:
        seeds = range(2)
        base = dict(pop_size=8, generations=5, mutation_rate=0.02, ls_attempts=10)
        factors, bt_limit = (1, 2, 4), 5
        sweeps = [("pop_size", (6, 10), ("GA", "MA")), ("ls_attempts", (5, 10), ("MA",))]
    else:
        seeds = range(args.seeds)
        base = dict(pop_size=20, generations=40, mutation_rate=0.02, ls_attempts=50)
        factors, bt_limit = (1, 2, 4, 8, 16, 24, 32), 20
        sweeps = [("pop_size", (10, 20, 40), ("GA", "MA")),
                  ("mutation_rate", (0.005, 0.02, 0.05, 0.1), ("GA", "MA")),
                  ("ls_attempts", (10, 25, 50, 100), ("MA",))]
    sweep_seeds = range(min(3, len(seeds)))

    if "compare" in chosen:
        rows, curves = run_comparison(inst, seeds, base["pop_size"], base["generations"],
                                      base["ls_attempts"], bt_time_limit=60)
        write_csv(out / "comparison_runs.csv", rows)
        write_csv(out / "evolution_curves.csv",
                  ({"scope": scope, "algo": algo, "run": i, "evaluations": evals, "best_fitness": best}
                   for (scope, algo), runs in curves.items()
                   for i, curve in enumerate(runs) for evals, best in curve))
        table = summarize(rows)
        write_csv(out / "comparison_summary.csv", table)
        print_table(table, "Backtracking vs GA vs MA")
        plot_comparison(rows, out / "comparison.png")
        plot_evolution(curves, f"{inst.n_weeks} weeks", out / "evolution.png")
        plot_evolution(curves, "1 week", out / "evolution_1week.png")

    if "scalability" in chosen:
        rows = run_scalability(inst, factors, bt_limit)
        write_csv(out / "scalability.csv", rows)
        plot_scalability(rows, out / "scalability.png")

    if "params" in chosen:
        rows = run_param_sweeps(inst, sweep_seeds, base, sweeps)
        write_csv(out / "params_runs.csv", rows)
        table = summarize(rows, keys=("param", "value", "algo"))
        write_csv(out / "params_summary.csv", table)
        print_table(table, "Hyper-parameter sweeps")
        plot_params(rows, out / "params.png")

    print(f"\nResults written to {out.resolve()}")


if __name__ == "__main__":
    main()

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

WEIGHTS = {
    "optimal_coverage": 30,
    "consecutive_shift": 15,
    "consecutive_working": 30,
    "consecutive_days_off": 30,
    "preferences": 10,
    "complete_weekend": 30,
    "total_assignments": 20,
    "working_weekends": 30,
}

HARD_WEIGHT = 10_000   # for .scalar(): must exceed any realistic soft penalty


@dataclass(frozen=True)
class FitnessResult:
    hard_violations: int
    soft_penalty: int
    hard_breakdown: dict
    soft_breakdown: dict

    @property
    def score(self):
        return (self.hard_violations, self.soft_penalty)

    def scalar(self, hard_weight=HARD_WEIGHT):
        return self.hard_violations * hard_weight + self.soft_penalty


def _is_assignment(a):
    return isinstance(a, (tuple, list)) and len(a) == 2


def _run_penalty(length, limits, weight):
    low, high = limits
    return (max(0, low - length) + max(0, length - high)) * weight


def fitness(schedule, inst):
    if not schedule:
        raise ValueError("schedule cannot be empty")
    for nurse in inst.nurses:
        if nurse not in schedule:
            raise ValueError(f"Missing schedule row for nurse {nurse}")
        if len(schedule[nurse]) != inst.n_days:
            raise ValueError(f"{nurse} has {len(schedule[nurse])} days; expected {inst.n_days}")

    hard = {"understaffing": 0, "missing_skill_or_invalid_assignment": 0, "forbidden_succession": 0}
    soft = {name: 0 for name in WEIGHTS}

    # ---- coverage: minimum (hard) and optimal (soft)
    for day in range(inst.n_days):
        week, dow = divmod(day, 7)
        counts = Counter(tuple(schedule[n][day]) for n in inst.nurses if _is_assignment(schedule[n][day]))
        for key, per_day in inst.weeks[week]["requirements"].items():
            minimum, optimal = per_day[dow]
            hard["understaffing"] += max(0, minimum - counts[key])
            soft["optimal_coverage"] += max(0, optimal - counts[key]) * WEIGHTS["optimal_coverage"]

    # ---- per nurse
    for nurse, info in inst.nurses.items():
        row = schedule[nurse]
        contract = inst.contracts[info["contract"]]
        hist = inst.history.get(nurse, {})
        skills = set(info["skills"])
        last_shift = hist.get("last_shift", "None")

        # hard: valid assignment + forbidden succession (day 0 checked against history)
        previous = last_shift if last_shift != "None" else None
        for a in row:
            if not _is_assignment(a):
                if a is not None:
                    hard["missing_skill_or_invalid_assignment"] += 1
                previous = None
                continue
            shift, skill = a
            if shift not in inst.shifts or skill not in skills:
                hard["missing_skill_or_invalid_assignment"] += 1
            if previous is not None and shift in inst.forbidden_sets.get(previous, ()):
                hard["forbidden_succession"] += 1
            previous = shift

        # soft: runs of work / same shift / days off (history continues the first run)
        working = last_shift != "None"
        work_run = hist.get("working_run", 0) if working else 0
        shift_run = hist.get("same_shift_run", 0) if working else 0
        off_run = 0 if working else hist.get("off_run", 0)
        active = last_shift if working else None

        def close_work_run():
            soft["consecutive_working"] += _run_penalty(
                work_run, contract["consecutive_working_days"], WEIGHTS["consecutive_working"])
            if active in inst.shifts:
                soft["consecutive_shift"] += _run_penalty(
                    shift_run, inst.shifts[active], WEIGHTS["consecutive_shift"])

        def close_off_run():
            soft["consecutive_days_off"] += _run_penalty(
                off_run, contract["consecutive_days_off"], WEIGHTS["consecutive_days_off"])

        for a in row:
            if not _is_assignment(a):                 # day off
                if working:
                    close_work_run()
                    working, work_run, shift_run, active, off_run = False, 0, 0, None, 1
                else:
                    off_run += 1
            elif working:                             # working day, run continues
                work_run += 1
                if a[0] == active:
                    shift_run += 1
                else:
                    if active in inst.shifts:
                        soft["consecutive_shift"] += _run_penalty(
                            shift_run, inst.shifts[active], WEIGHTS["consecutive_shift"])
                    active, shift_run = a[0], 1
            else:                                     # first working day after days off
                close_off_run()
                working, work_run, shift_run, off_run, active = True, 1, 1, 0, a[0]
        if working:                                   # close the run that ends the horizon
            close_work_run()
        else:
            close_off_run()

        # soft: preferences (off-requests that were NOT respected)
        for day, requested in inst.off_requests.get(nurse, []):
            a = row[day]
            if _is_assignment(a) and (requested == "Any" or a[0] == requested):
                soft["preferences"] += WEIGHTS["preferences"]

        # soft: complete weekends, total assignments, working weekends
        sat_sun = [(row[w * 7 + 5], row[w * 7 + 6]) for w in range(inst.n_weeks)]
        if contract["complete_weekends"]:
            soft["complete_weekend"] += WEIGHTS["complete_weekend"] * sum(
                (sat is None) != (sun is None) for sat, sun in sat_sun)

        total = hist.get("total_assignments", 0) + sum(a is not None for a in row)
        soft["total_assignments"] += _run_penalty(total, contract["assignments"], WEIGHTS["total_assignments"])

        weekends = hist.get("working_weekends", 0) + sum(
            sat is not None or sun is not None for sat, sun in sat_sun)
        soft["working_weekends"] += max(0, weekends - contract["max_working_weekends"]) * WEIGHTS["working_weekends"]

    return FitnessResult(sum(hard.values()), sum(soft.values()), hard, soft)

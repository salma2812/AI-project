from collections import Counter

from fitness import fitness
from ga import run_ga
from ga_individual import copy_schedule, previous_shift


def coverage_deficits(schedule, inst):
    """List (day, (shift, skill), below_minimum) for every pair under its optimal coverage."""
    deficits = []
    for day in range(inst.n_days):
        week, dow = divmod(day, 7)
        counts = Counter(
            tuple(schedule[n][day]) for n in schedule if schedule[n][day] is not None
        )
        for key, per_day in inst.weeks[week]["requirements"].items():
            minimum, optimal = per_day[dow]
            if counts[key] < optimal:
                deficits.append((day, key, counts[key] < minimum))
    return deficits


def violated_requests(schedule, inst):
    """List (nurse, day) where the nurse works although a shift-off request exists."""
    bad = []
    for nurse, requests in inst.off_requests.items():
        for day, requested in requests:
            cell = schedule[nurse][day]
            if cell is not None and (requested == "Any" or cell[0] == requested):
                bad.append((nurse, day))
    return bad


def _try_swap(candidate, inst, rng, nurses, day):
    """Swap two random nurses' cells on `day` if skills allow. Returns True if changed."""
    nurse1, nurse2 = rng.sample(nurses, 2)
    a1, a2 = candidate[nurse1][day], candidate[nurse2][day]
    if a1 is None and a2 is None:
        return False
    if a1 == a2:
        return False
    if a2 is not None and a2[1] not in inst.nurses[nurse1]["skills"]:
        return False
    if a1 is not None and a1[1] not in inst.nurses[nurse2]["skills"]:
        return False
    candidate[nurse1][day], candidate[nurse2][day] = a2, a1
    return True


def _succession_ok(candidate, inst, nurse, day, shift):
    """True if working `shift` on `day` breaks no forbidden succession (day before and after)."""
    prev = previous_shift(candidate, inst, nurse, day)
    if prev is not None and shift in inst.forbidden_sets.get(prev, set()):
        return False
    if day + 1 < inst.n_days:
        nxt = candidate[nurse][day + 1]
        if nxt is not None and nxt[0] in inst.forbidden_sets.get(shift, set()):
            return False
    return True


def _try_fill(candidate, inst, rng, nurses, deficits):
    """Cover one missing (shift, skill) with an eligible nurse. Returns True if changed."""
    hard_ones = [d for d in deficits if d[2]]
    day, key, _ = rng.choice(hard_ones if hard_ones else deficits)
    shift, skill = key
    able = [n for n in nurses
            if skill in inst.nurses[n]["skills"] and candidate[n][day] != key
            and _succession_ok(candidate, inst, n, day, shift)]
    if not able:
        return False
    off = [n for n in able if candidate[n][day] is None]
    nurse = rng.choice(off if off else able)
    candidate[nurse][day] = (shift, skill)
    return True


def _try_clear(candidate, rng, bad_requests):
    """Give a day off to a nurse who requested it. Always changes the schedule."""
    nurse, day = rng.choice(bad_requests)
    candidate[nurse][day] = None
    return True


def local_search(schedule, inst, rng, max_attempts=50):
    """First-improvement local search; returns an improved copy (the input is untouched).

    Tries up to `max_attempts` random moves and keeps each one only if the fitness
    tuple (hard, soft) gets strictly better, so the result is never worse than the input.
    """
    current = copy_schedule(schedule)
    current_score = fitness(current, inst).score
    nurses = list(inst.nurses)
    if len(nurses) < 2:
        return current

    for _ in range(max_attempts):
        candidate = copy_schedule(current)
        deficits = coverage_deficits(candidate, inst)
        bad_requests = violated_requests(candidate, inst)

        moves = ["swap"]
        if deficits:
            moves += ["fill", "fill"]
        if bad_requests:
            moves.append("clear")
        kind = rng.choice(moves)

        if kind == "swap":
            day = rng.choice(deficits)[0] if deficits and rng.random() < 0.5 \
                else rng.randrange(inst.n_days)
            changed = _try_swap(candidate, inst, rng, nurses, day)
        elif kind == "fill":
            changed = _try_fill(candidate, inst, rng, nurses, deficits)
        else:
            changed = _try_clear(candidate, rng, bad_requests)

        if not changed:
            continue

        candidate_score = fitness(candidate, inst).score
        if candidate_score < current_score:
            current, current_score = candidate, candidate_score

    return current


def run_ma(inst, pop_size=50, generations=200, seed=0,
           local_search_attempts=50, local_search_rate=1.0, **ga_kwargs):
    

    def improve(schedule, inst, rng):
        if rng.random() >= local_search_rate:
            return schedule
        return local_search(schedule, inst, rng, max_attempts=local_search_attempts)

    return run_ga(inst, pop_size=pop_size, generations=generations,
                  seed=seed, improve=improve, **ga_kwargs)

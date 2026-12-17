from fitness import fitness


def copy_schedule(schedule):
    """Return an independent copy (rows are copied; the assignment tuples are immutable)."""
    return {nurse: list(row) for nurse, row in schedule.items()}


def nurse_options(inst, nurse):
    """All (shift, skill) pairs this nurse may work, in a fixed order."""
    skills = inst.nurses[nurse]["skills"]
    return [(shift, skill) for shift in inst.shifts for skill in skills]


def evaluate(schedule, inst):
    """Single-number fitness of a schedule: hard * 10000 + soft (lower is better)."""
    return fitness(schedule, inst).scalar()


def previous_shift(schedule, inst, nurse, d):
    """Shift worked by `nurse` on day d-1 (history's last shift for d == 0), or None if off."""
    if d == 0:
        last = inst.history[nurse]["last_shift"]
        return None if last in (None, "None") else last
    entry = schedule[nurse][d - 1]
    return None if entry is None else entry[0]


def random_individual(inst, rng):
    """Random schedule that already respects skills and forbidden successions.

    Day by day, every (shift, skill) pair gets its minimum number of nurses, chosen at
    random among the nurses that are free, have the skill and may legally follow
    yesterday's shift.  Pairs needing the rarest skill are served first.  If too few
    nurses are eligible the minimum stays uncovered (the fitness will penalise it).
    """
    schedule = {nurse: [None] * inst.n_days for nurse in inst.nurses}

    skill_counts = {}
    for nurse_info in inst.nurses.values():
        for skill in nurse_info["skills"]:
            skill_counts[skill] = skill_counts.get(skill, 0) + 1

    for d in range(inst.n_days):
        week, dow = divmod(d, 7)
        day_reqs = inst.weeks[week]["requirements"]

        needed = [pair for pair, per_day in day_reqs.items() if per_day[dow][0] > 0]
        rng.shuffle(needed)
        needed.sort(key=lambda pair: skill_counts.get(pair[1], 0))

        for shift, skill in needed:
            minimum = day_reqs[(shift, skill)][dow][0]
            for _ in range(minimum):
                candidates = []
                for nurse in inst.nurses:
                    if schedule[nurse][d] is not None:
                        continue
                    if skill not in inst.nurses[nurse]["skills"]:
                        continue
                    prev = previous_shift(schedule, inst, nurse, d)
                    if prev is not None and shift in inst.forbidden_sets.get(prev, set()):
                        continue
                    candidates.append(nurse)

                if candidates:
                    schedule[rng.choice(candidates)][d] = (shift, skill)

    return schedule


def repair(schedule, inst, rng=None):
    """Return a copy where every illegal cell is set to "off".

    A cell is illegal if its shift is unknown, the nurse lacks the skill, or the shift is
    forbidden after the (already repaired) previous day.  Cells are processed left to
    right so a cleared cell can make the next one legal.  `rng` is accepted only so the
    signature matches the other operators; the repair is deterministic.
    """
    repaired = copy_schedule(schedule)

    for nurse in repaired:
        allowed_skills = inst.nurses[nurse]["skills"]
        for d in range(inst.n_days):
            entry = repaired[nurse][d]
            if entry is None:
                continue

            shift, skill = entry[0], entry[1]
            prev = previous_shift(repaired, inst, nurse, d)

            if (shift not in inst.shifts
                    or skill not in allowed_skills
                    or (prev is not None and shift in inst.forbidden_sets.get(prev, set()))):
                repaired[nurse][d] = None
            else:
                repaired[nurse][d] = (shift, skill)

    return repaired

from collections import Counter

from instance import DAY_NAMES


def _label(day):
    return f"week {day // 7 + 1} {DAY_NAMES[day % 7]}"


def _assignment(a):
    return tuple(a) if isinstance(a, (tuple, list)) and len(a) == 2 else None


def validate(schedule, inst):
    """Return [(units, message), ...]. Empty list == valid.
    sum(units) equals fitness(schedule, inst).hard_violations."""
    problems = []

    for nurse in inst.nurses:
        if nurse not in schedule:
            problems.append((1, f"{nurse}: no schedule row"))
        elif len(schedule[nurse]) != inst.n_days:
            problems.append((1, f"{nurse}: {len(schedule[nurse])} days, expected {inst.n_days}"))
    for nurse in schedule:
        if nurse not in inst.nurses:
            problems.append((1, f"{nurse}: unknown nurse"))
    if problems:                       # wrong shape: later checks would crash
        return problems

    for nurse, info in inst.nurses.items():
        for day, a in enumerate(schedule[nurse]):
            if a is None:
                continue
            pair = _assignment(a)
            if pair is None:
                problems.append((1, f"{nurse} {_label(day)}: malformed assignment {a!r}"))
                continue
            shift, skill = pair
            if shift not in inst.shifts:
                problems.append((1, f"{nurse} {_label(day)}: unknown shift {shift}"))
            if skill not in info["skills"]:
                problems.append((1, f"{nurse} {_label(day)}: lacks skill {skill}"))

    for day in range(inst.n_days):
        week, dow = divmod(day, 7)
        have = Counter(p for p in (_assignment(schedule[n][day]) for n in inst.nurses) if p)
        for (shift, skill), per_day in inst.weeks[week]["requirements"].items():
            minimum = per_day[dow][0]
            if have[(shift, skill)] < minimum:
                problems.append((minimum - have[(shift, skill)],
                                 f"{_label(day)}: {shift}/{skill} has {have[(shift, skill)]}, needs {minimum}"))

    for nurse in inst.nurses:
        last = inst.history.get(nurse, {}).get("last_shift")
        prev = None if last in (None, "None") else last
        for day, a in enumerate(schedule[nurse]):
            pair = _assignment(a)
            cur = pair[0] if pair else None
            if prev is not None and cur is not None and cur in inst.forbidden.get(prev, []):
                where = "history" if day == 0 else _label(day - 1)
                problems.append((1, f"{nurse} {_label(day)}: {cur} cannot follow {prev} ({where})"))
            prev = cur
    return problems


def is_valid(schedule, inst):
    return not validate(schedule, inst)


def hard_count(schedule, inst):
    return sum(units for units, _ in validate(schedule, inst))


def report(schedule, inst):
    problems = validate(schedule, inst)
    if not problems:
        return "VALID: all hard constraints satisfied."
    return "\n".join([f"INVALID: {sum(u for u, _ in problems)} hard violation(s)"]
                     + [f"  - {msg}" for _, msg in problems])

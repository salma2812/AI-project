import sys
import time

OFF = None


def backtracking(inst, time_limit=None):
    """Search for a hard-constraint-valid schedule.

    Args:
        inst: an `Instance` (use `inst.one_week(0)` for the one-week scenario).
        time_limit: optional wall-clock limit in seconds.

    Returns:
        (schedule, stats). `schedule` is {nurse: [None | (shift, skill)]} or None if no
        valid schedule exists or the time limit was hit. `stats` holds `nodes` (cell
        assignments tried), `backtracks`, `seconds` and `timed_out`.
    """
    nurses = list(inst.nurses)
    n = len(nurses)
    n_days = inst.n_days
    total_cells = n * n_days

    # The recursion goes one level per cell, which exceeds Python's default limit
    # (1000) on large instances.
    sys.setrecursionlimit(max(sys.getrecursionlimit(), total_cells + 1000))

    # needs[day] = {(shift, skill): minimum} for the pairs required on that day.
    needs = []
    for day in range(n_days):
        week, dow = divmod(day, 7)
        today = {}
        for key, per_day in inst.weeks[week]["requirements"].items():
            minimum = per_day[dow][0]
            if minimum > 0:
                today[key] = minimum
        needs.append(today)

    schedule = {nurse: [OFF] * n_days for nurse in nurses}
    stats = {"nodes": 0, "backtracks": 0, "seconds": 0.0, "timed_out": False}
    start = time.perf_counter()

    def prev_shift(nurse, day):
        """Shift worked on the previous day (the history's last shift on day 0)."""
        if day == 0:
            last = inst.history.get(nurse, {}).get("last_shift", "None")
            return None if last == "None" else last
        yesterday = schedule[nurse][day - 1]
        return yesterday[0] if yesterday else None

    def allowed_after(prev, shift):
        """True if `shift` may follow `prev` (forbidden successions)."""
        return prev is None or shift not in inst.forbidden_sets.get(prev, ())

    def counts_so_far(day, upto):
        """How many nurses (index <= upto) already work each (shift, skill) on `day`."""
        counts = {}
        for nurse in nurses[:upto + 1]:
            a = schedule[nurse][day]
            if a is not None:
                counts[a] = counts.get(a, 0) + 1
        return counts

    def options(nurse, day, k):
        """Domain of the cell (day, nurse k): still-needed pairs first, then OFF."""
        counts = counts_so_far(day, k - 1)
        prev = prev_shift(nurse, day)
        skills = inst.nurses[nurse]["skills"]
        wanted = []
        for (shift, skill), minimum in needs[day].items():
            if (skill in skills and allowed_after(prev, shift)
                    and counts.get((shift, skill), 0) < minimum):
                wanted.append((shift, skill))
        return wanted + [OFF]

    def still_possible(day, k):
        """Forward check: can the nurses after index k still cover today's minimums?"""
        counts = counts_so_far(day, k)
        remaining = nurses[k + 1:]
        total_missing = 0
        for (shift, skill), minimum in needs[day].items():
            missing = minimum - counts.get((shift, skill), 0)
            if missing <= 0:
                continue
            total_missing += missing
            able = sum(1 for nurse in remaining
                       if skill in inst.nurses[nurse]["skills"]
                       and allowed_after(prev_shift(nurse, day), shift))
            if able < missing:
                return False
        return total_missing <= len(remaining)

    def place(cell):
        """Fill cell number `cell` (row-major by day, then nurse); True when all are filled."""
        if cell == total_cells:
            return True

        if time_limit is not None and time.perf_counter() - start >= time_limit:
            stats["timed_out"] = True
            raise TimeoutError

        day, k = divmod(cell, n)
        nurse = nurses[k]

        for choice in options(nurse, day, k):
            stats["nodes"] += 1
            schedule[nurse][day] = choice
            if still_possible(day, k) and place(cell + 1):
                return True
            schedule[nurse][day] = OFF
            stats["backtracks"] += 1

        return False

    try:
        found = place(0)
    except TimeoutError:
        found = False

    stats["seconds"] = round(time.perf_counter() - start, 4)
    return (schedule if found else None), stats

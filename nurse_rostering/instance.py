from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _spaced(text):
    return text.replace("(", " ").replace(")", " ").replace(",", " ")


def _lines(path):
    return [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


# ---------------------------------------------------------------- readers
def read_num_weeks(path):
    for line in _lines(path):
        if line.startswith("WEEKS"):
            return int(line.split("=", 1)[1])
    raise ValueError(f"No WEEKS line in {path}")


def read_scenario(path):
    """-> (shifts, nurses).  shifts[name] = (min_consecutive, max_consecutive)
    nurses[name] = {"contract": str, "skills": [str, ...]}"""
    lines = _lines(path)
    shifts, nurses = {}, {}
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("SHIFT_TYPES"):
            count = int(line.split("=", 1)[1])
            for row in lines[i + 1:i + 1 + count]:
                p = _spaced(row).split()
                shifts[p[0]] = (int(p[1]), int(p[2]))
            i += count + 1
        elif line.startswith("NURSES"):
            count = int(line.split("=", 1)[1])
            for row in lines[i + 1:i + 1 + count]:
                p = row.split()
                n_skills = int(p[2])
                nurses[p[0]] = {"contract": p[1], "skills": p[3:3 + n_skills]}
            i += count + 1
        else:
            i += 1
    if not shifts or not nurses:
        raise ValueError(f"Could not read shifts and nurses from {path}")
    return shifts, nurses


def read_forbidden(path):
    """-> {previous_shift: [shifts that may NOT follow it]}"""
    forbidden, inside = {}, False
    for line in _lines(path):
        if line.startswith("FORBIDDEN"):
            inside = True
        elif line.startswith("CONTRACTS"):
            break
        elif inside:
            p = line.split()
            forbidden[p[0]] = p[2:2 + int(p[1])]
    return forbidden


def read_contracts(path):
    """-> {name: {assignments, consecutive_working_days, consecutive_days_off: (min, max),
                  max_working_weekends: int, complete_weekends: bool}}"""
    contracts, inside = {}, False
    for line in _lines(path):
        if line.startswith("CONTRACTS"):
            inside = True
        elif inside and line.startswith("NURSES"):
            break
        elif inside:
            p = line.split()
            if len(p) < 6:
                continue
            pairs = [tuple(int(v) for v in tok.strip("(),").split(",")) for tok in p[1:4]]
            contracts[p[0]] = {
                "assignments": pairs[0],
                "consecutive_working_days": pairs[1],
                "consecutive_days_off": pairs[2],
                "max_working_weekends": int(p[4]),
                "complete_weekends": bool(int(p[5])),
            }
    if not contracts:
        raise ValueError(f"No contracts found in {path}")
    return contracts


def read_history(path):
    history, inside = {}, False
    for line in _lines(path):
        if line.startswith("NURSE_HISTORY"):
            inside = True
        elif inside:
            p = line.split()
            if len(p) >= 7:
                history[p[0]] = {
                    "total_assignments": int(p[1]),
                    "working_weekends": int(p[2]),
                    "last_shift": p[3],
                    "same_shift_run": int(p[4]),
                    "working_run": int(p[5]),
                    "off_run": int(p[6]),
                }
    if not history:
        raise ValueError(f"No nurse history rows found in {path}")
    return history


def read_week(path):
    """-> {"requirements": {(shift, skill): [(minimum, optimal) x 7 days]},
           "off_requests": [(nurse, shift, day_name)]}"""
    requirements, off_requests, mode = {}, [], None
    for line in _lines(path):
        if line.startswith("REQUIREMENTS"):
            mode = "req"
        elif line.startswith("SHIFT_OFF_REQUESTS"):
            mode = "off"
        elif mode == "req":
            p = _spaced(line).split()
            nums = [int(v) for v in p[2:]]
            requirements[(p[0], p[1])] = [(nums[d], nums[d + 1]) for d in range(0, 14, 2)]
        elif mode == "off":
            nurse, shift, day = line.split()
            off_requests.append((nurse, shift, day))
    return {"requirements": requirements, "off_requests": off_requests}


# --------------------------------------------------------------- instance
@dataclass
class Instance:
    name: str
    n_weeks: int
    shifts: dict
    nurses: dict
    contracts: dict
    history: dict
    weeks: dict
    forbidden: dict
    # derived once, reused by every fitness call
    n_days: int = field(init=False)
    forbidden_sets: dict = field(init=False)
    off_requests: dict = field(init=False)    # nurse -> [(absolute_day, shift)]

    def __post_init__(self):
        self.n_days = 7 * self.n_weeks
        self.forbidden_sets = {s: set(v) for s, v in self.forbidden.items()}
        self.off_requests = {n: [] for n in self.nurses}
        for w, data in self.weeks.items():
            for nurse, shift, day in data["off_requests"]:
                self.off_requests[nurse].append((w * 7 + DAY_NAMES.index(day), shift))

    def one_week(self, week_id=0):
        """Sub-instance with a single week (for the Backtracking requirement)."""
        return Instance(f"{self.name}-week{week_id}", 1, self.shifts, self.nurses,
                        self.contracts, self.history, {0: self.weeks[week_id]}, self.forbidden)


def _only(folder, pattern):
    found = sorted(folder.glob(pattern))
    if len(found) != 1:
        raise FileNotFoundError(f"Expected exactly one file matching {pattern} in {folder}, found {len(found)}")
    return found[0]


def load_instance(data_dir=".", scenario=None, history=None):
    folder = Path(data_dir)
    sc = Path(scenario) if scenario else _only(folder, "Sc-*.txt")
    h0 = Path(history) if history else _only(folder, "H0-*.txt")
    name = sc.stem[len("Sc-"):]
    n_weeks = read_num_weeks(sc)
    shifts, nurses = read_scenario(sc)
    weeks = {w: read_week(folder / f"WD-{name}-{w}.txt") for w in range(n_weeks)}
    return Instance(name, n_weeks, shifts, nurses, read_contracts(sc),
                    read_history(h0), weeks, read_forbidden(sc))


def load_instance_from_files(files):
    """Load an instance from uploaded files: `files` is {file_name: bytes}.

    Needs one Sc-<name>.txt, one H0-*.txt and WD-<name>-<w>.txt for every week listed in
    the scenario.  Raises ValueError / FileNotFoundError with a readable message otherwise.
    """
    if not files:
        raise ValueError("No files were uploaded")
    with tempfile.TemporaryDirectory() as tmp:
        for file_name, content in files.items():
            (Path(tmp) / Path(file_name).name).write_bytes(content)
        return load_instance(tmp)

import io
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

from backtracking import backtracking
from fitness import fitness
from ga import run_ga
from instance import DAY_NAMES, load_instance, load_instance_from_files
from memetic import run_ma
from validator import report

DATA_DIR = Path(__file__).parent / "data"


@st.cache_resource
def get_builtin_instance():
    return load_instance(DATA_DIR)   # works from any folder


def sample_zip():
    """The built-in data files as a zip, so users can see the expected format."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for f in sorted(DATA_DIR.glob("*.txt")):
            z.write(f, f.name)
    return buffer.getvalue()


def shift_letters(inst):
    """One short unique label per shift (first letter, longer if two shifts clash)."""
    letters = {}
    for shift in inst.shifts:
        for size in range(1, len(shift) + 1):
            label = shift[:size]
            if label not in letters.values():
                letters[shift] = label
                break
    return letters


st.title("Nurse Rostering Solver")

# ---- data
source = st.radio("Data", ["Built-in dataset", "Upload my own files"], horizontal=True)
if source == "Built-in dataset":
    inst = get_builtin_instance()
else:
    st.caption("Upload the scenario (Sc-*.txt), the history (H0-*.txt) and one week file "
               "(WD-<name>-<w>.txt) for every week, numbered from 0.")
    st.download_button("Download the sample files (zip) to see the format", sample_zip(),
                       file_name="nurse_rostering_sample_data.zip")
    uploaded = st.file_uploader("Data files", type=["txt"], accept_multiple_files=True)
    inst = None
    if uploaded:
        try:
            inst = load_instance_from_files({f.name: f.getvalue() for f in uploaded})
        except Exception as error:            # bad format / missing week file / ...
            st.error(f"Could not read the files: {error}")
    if inst is None:
        st.info("Waiting for valid data files.")
        st.stop()

st.write(f"Instance **{inst.name}**: {len(inst.nurses)} nurses, {inst.n_weeks} weeks, "
         f"shifts: {', '.join(inst.shifts)}")

# ---- inputs
algo = st.selectbox("Algorithm", ["Backtracking", "Genetic Algorithm", "Memetic Algorithm"])
all_weeks = f"All {inst.n_weeks} weeks"
scope = st.radio("Period", ["Week 1", all_weeks], horizontal=True)
if algo != "Backtracking":
    seed = st.number_input("Seed", value=0, step=1)
    pop_size = st.number_input("Population size", value=20, min_value=4, step=1)
    generations = st.number_input("Generations", value=40, min_value=1, step=1)
    mutation_rate = st.number_input("Mutation rate", value=0.02, min_value=0.0, max_value=1.0, step=0.005)
if algo == "Memetic Algorithm":
    ls_attempts = st.number_input("Local-search attempts", value=50, min_value=1, step=1)

# ---- run
if st.button("Solve"):
    target = inst.one_week(0) if scope == "Week 1" else inst
    with st.spinner("Solving..."):
        if algo == "Backtracking":
            schedule, stats = backtracking(target, time_limit=30)
            info = f"Search stats: {stats}"
        else:
            common = dict(pop_size=int(pop_size), generations=int(generations),
                          seed=int(seed), mutation_rate=float(mutation_rate))
            if algo == "Genetic Algorithm":
                schedule, history = run_ga(target, **common)
            else:
                schedule, history = run_ma(target, local_search_attempts=int(ls_attempts), **common)
            info = f"Best fitness: first generation {history[0]}, last generation {history[-1]}"

    # ---- output
    if schedule is None:
        st.error("No valid schedule found.")
    else:
        letters = shift_letters(target)
        days = [f"{DAY_NAMES[d % 7]} w{d // 7 + 1}" for d in range(target.n_days)]
        table = {n: ["-" if c is None else letters[c[0]] for c in row] for n, row in schedule.items()}
        st.subheader("Roster")
        st.dataframe(pd.DataFrame(table, index=days).T)
        st.caption(", ".join(f"{label} = {shift}" for shift, label in letters.items()) + ", - = day off")

        result = fitness(schedule, target)
        st.subheader("Result")
        st.write(f"Hard violations: **{result.hard_violations}** | Soft penalty: **{result.soft_penalty}**")
        st.write(info)
        if algo != "Backtracking":
            st.line_chart(pd.DataFrame({"best fitness": history}))
        st.code(report(schedule, target))

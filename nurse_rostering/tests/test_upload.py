"""load_instance_from_files: the loader used by the GUI's upload option."""
from pathlib import Path

import pytest

from instance import load_instance, load_instance_from_files

DATA = Path(__file__).resolve().parent.parent / "data"


def _files():
    return {f.name: f.read_bytes() for f in DATA.glob("*.txt")}


def test_uploaded_files_give_same_instance_as_folder():
    uploaded = load_instance_from_files(_files())
    built_in = load_instance(DATA)
    assert uploaded.name == built_in.name
    assert uploaded.n_days == built_in.n_days
    assert uploaded.nurses == built_in.nurses
    assert uploaded.weeks == built_in.weeks


def test_no_files_is_rejected():
    with pytest.raises(ValueError):
        load_instance_from_files({})


def test_missing_week_file_is_reported():
    files = _files()
    del files["WD-n005w4-custom-3.txt"]
    with pytest.raises(FileNotFoundError):
        load_instance_from_files(files)


def test_missing_scenario_is_reported():
    files = {k: v for k, v in _files().items() if not k.startswith("Sc-")}
    with pytest.raises(FileNotFoundError):
        load_instance_from_files(files)

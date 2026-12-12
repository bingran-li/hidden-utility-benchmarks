from pathlib import Path

import pytest

from bench.instance import load_instance
from pilot.synth_task import write_structured_table

CONTEXT = Path(__file__).resolve().parents[1] / "tests" / "synthetic_context.txt"


@pytest.fixture(scope="session")
def small_dir(tmp_path_factory):
    return write_structured_table(tmp_path_factory.mktemp("m") / "small", cards=(2, 4, 4, 4), seed=3)


@pytest.fixture(scope="session")
def small_inst(small_dir):
    return load_instance(small_dir, CONTEXT)


@pytest.fixture(scope="session")
def full_dir(tmp_path_factory):
    return write_structured_table(tmp_path_factory.mktemp("m") / "full", seed=1)

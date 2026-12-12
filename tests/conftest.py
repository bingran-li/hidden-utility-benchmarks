import pytest

from bench.instance import load_instance
from tests.synth import CONTEXT_V3, write_table


@pytest.fixture(scope="session")
def table_dir(tmp_path_factory):
    return write_table(tmp_path_factory.mktemp("synth") / "full")


@pytest.fixture(scope="session")
def small_dir(tmp_path_factory):
    return write_table(tmp_path_factory.mktemp("synth") / "small", cards=(2, 3, 3, 4), seed=7)


@pytest.fixture(scope="session")
def inst(table_dir):
    return load_instance(table_dir, CONTEXT_V3)


@pytest.fixture(scope="session")
def small(small_dir):
    return load_instance(small_dir, CONTEXT_V3)

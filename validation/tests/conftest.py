"""Command-line options that choose the pipeline and the generator, e.g.

    pytest -m statistical --pipeline reference --generator cpp

The defaults run the current code: SIMPLE with lognormal_galaxies.
"""
import pytest

from validation import backends


def pytest_addoption(parser):
    parser.addoption("--pipeline", default="reference", choices=backends.PIPELINES,
                     help="code from the catalog to P(k) (default: reference, the current SIMPLE)")
    parser.addoption("--generator", default="cpp", choices=backends.GENERATORS,
                     help="lognormal catalog generator (default: cpp, lognormal_galaxies)")


@pytest.fixture(scope="session")
def run(pytestconfig):
    """run(config, seed) with the pipeline and generator chosen on the command line."""
    pipeline = pytestconfig.getoption("--pipeline")
    generator = pytestconfig.getoption("--generator")
    return lambda config, seed: backends.run(config, seed, pipeline, generator)

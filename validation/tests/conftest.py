"""Command-line options that choose the pipeline and the generator, e.g.

    pytest -m statistical --pipeline=reference --generator=cpp

(with "=": without a test path in the command, "--pipeline reference" stops
with "unrecognized arguments", see docs/validation.md).

The defaults run the current code: SIMPLE with lognormal_galaxies.
"""
import pytest

from validation import backends, seeds, stats
from validation.configs import load_config
from validation.ensemble import run_ensemble


def pytest_addoption(parser):
    parser.addoption("--pipeline", default="reference", choices=backends.PIPELINES,
                     help="code from the catalog to P(k) (default: reference, the current SIMPLE); jax: "
                          "simple-jax op by op; jit, batch: simple-jax compiled, generator included, "
                          "with jax.jit(simulate) or run_batch (only with --generator jax)")
    parser.addoption("--generator", default="cpp", choices=backends.GENERATORS,
                     help="lognormal catalog generator (default: cpp, lognormal_galaxies)")


@pytest.fixture(scope="session")
def run(pytestconfig):
    """run(config, seed) with the pipeline and generator chosen on the command line."""
    pipeline = pytestconfig.getoption("--pipeline")
    generator = pytestconfig.getoption("--generator")
    return lambda config, seed: backends.run(config, seed, pipeline, generator)


@pytest.fixture(scope="session")
def ensemble(pytestconfig):
    """ensemble(config_name, seed_list): the stacked results, computed once per session."""
    pipeline = pytestconfig.getoption("--pipeline")
    generator = pytestconfig.getoption("--generator")
    cache = {}

    def get(config_name, seed_list):
        key = (config_name, tuple(seed_list))
        if key not in cache:
            cache[key] = run_ensemble(load_config(config_name), seed_list, pipeline, generator)
        return cache[key]
    return get


@pytest.fixture(scope="session")
def check(ensemble):
    """check(config_name, p_values) runs a statistical test. p_values(ensemble)
    returns a dictionary of named p-values. Even a correct code fails one of
    them now and then, so a failure with the seeds in seeds.TEST is repeated
    once with the disjoint seeds.RERUN, and the test fails only if that fails too."""
    # the two calls below use these lists, and the HTML report names them (validation/report.py)
    seed_lists = (seeds.TEST, seeds.RERUN)

    def check(config_name, p_values):
        first = p_values(ensemble(config_name, seed_lists[0]))
        if min(first.values()) >= stats.ALPHA:
            return
        again = p_values(ensemble(config_name, seed_lists[1]))
        assert min(again.values()) >= stats.ALPHA, (
            f"p < {stats.ALPHA:.4f} with both seed lists: {first}, then {again}")
    check.seed_lists = seed_lists
    return check

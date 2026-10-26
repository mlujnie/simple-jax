"""The same seed gives the same realization, and different seeds give
different ones. These tests run the generator, so they belong to the
statistical tier, although they are deterministic."""
import numpy as np
import pytest

from validation.configs import load_config

pytestmark = pytest.mark.statistical


@pytest.fixture(scope="module")
def config():
    return load_config("realspace_unsmoothed")


@pytest.fixture(scope="module")
def seed_1(run, config):
    return run(config, seed=1)


def test_results_have_all_tracers(config, seed_1):
    for tracer in ["intensity", "n_gal", "cross"]:
        for multipole in ["_P0", "_P2"]:
            P = seed_1[tracer + multipole]
            assert P.shape == (config["nkbin"],)
            assert np.all(np.isfinite(P))
    k = seed_1["k"]
    assert np.all((k > config["kmin"]) & (k < config["kmax"]))


def test_same_seed_same_results(run, config, seed_1):
    again = run(config, seed=1)
    assert again.keys() == seed_1.keys()
    for key in seed_1:
        np.testing.assert_array_equal(again[key], seed_1[key])


def test_different_seeds_differ(run, config, seed_1):
    other = run(config, seed=2)
    assert other["N_gal"] != seed_1["N_gal"]
    assert not np.allclose(other["n_gal_P0"], seed_1["n_gal_P0"])

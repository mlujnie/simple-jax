"""Tests of the switches --pipeline jit and --pipeline batch (tests/conftest.py),
which make the statistical tests take their mocks from the compiled JAX
mock: jax.jit(IntensityMock.simulate), one seed per call ("jit"), or
IntensityMock.run_batch, backends.PER_CALL seeds per call ("batch"), both
with the JAX generator inside the compiled function (backends.run_compiled).

The statistical tests use what backends.run and ensemble.run_ensemble
return, so the compiled path must return the same numbers as the op by op
path (backends.run_jax) for the same seed (test_compiled_ensemble_is_op_by_op):
the same keys and shapes; the galaxy counts, N_exp, the box, the
generator's P_G table (which test_paper.py uses for its expectation) and
the mean intensity of the map, box and slices, exactly; mean_intensity, a
float64 number computed by the compiled program, to 1e-12 of itself; P0 and
P2 to 1e-6 of the tracer's largest |P0|. The last two are the tolerances of
test_batch.py (run_batch against simulate), where they are explained:
compiled, XLA may round or sum in another order (measured here, simple-jax
26a47de + this branch, JAX 0.12.0.1, x86-64 CPU: mean_intensity 1 ulp,
at most 1.8e-16 of itself, apart in four configs; project files
jitted-suite/pr-c/). Compiled, a seed is not guaranteed to give the
same catalog (a Poisson count can flip, see IntensityMock.simulate), but at
the 16^3 cells used here none of the seeds below flips (measured), so the
counts are compared exactly. test_run_gives_one_seed: backends.run, which
test_seeds.py calls, gives the ensemble's entry of its seed, with the same
tolerances (a batch of one and a batch of two are compiled separately:
P0 1 ulp apart measured), also when the first guess of catalog rows is too
small and the compiled function runs again with rows for all galaxies.

The configs are small versions of the ten statistical configs and
generator_only (small_config): 16^3 cells in a 128 Mpc/h box, about 56,000
galaxies, no mask, SIMPLE's default k bins, the pixel noise as a number
instead of a 64^3 mesh, and realspace_probabilistic's min_flux mesh as a
random 16^3 mesh, as in test_batch.py. Seeds 1-3, with two seeds per
run_batch call, so that the batch path joins a full and a partial call.

These two tests take about 1.5 minutes per config (each op by op run and
each compiled function compiles again), so they are in the statistical
tier and run only with --pipeline jit or batch, for that pipeline (about
15 minutes). test_compiled_needs_jax_generator is fast. JAX only.
"""
import numpy as np
import pytest

from validation import backends
from validation.configs import load_config
from validation.ensemble import run_ensemble
from validation.tests import test_realspace

pytest.importorskip("jax")  # skips this file without JAX (Python 3.8)

CONFIGS = test_realspace.CONFIGS + ["rsd_full", "generator_only"]
SEEDS = [1, 2, 3]
SMALL = {"box_size": "np.array([128, 128, 128]) * u.Mpc / cosmo.h", "N_mesh": [16, 16, 16],
         "obs_mask": None, "kmin": None, "kmax": None, "nkbin": None}


def small_config(name):
    """The small version of config `name` (see the module docstring)."""
    import astropy.units as u
    from validation import intensity

    config = dict(load_config(name), **SMALL)
    if "sigma_noise" in config:
        config["sigma_noise"] = "4.25e-12 * u.erg / u.s / u.cm**2 / u.sr / u.AA"
    if intensity.min_flux_is_mesh(config):  # S_lim from 1e-17 to 3e-17 erg/s/cm^2
        S_lim = np.random.default_rng(0).uniform(1e-17, 3e-17, SMALL["N_mesh"])
        config["min_flux"] = S_lim * u.erg / u.s / u.cm**2
    return config


@pytest.fixture(scope="module")
def pipeline(pytestconfig):
    """The compiled pipeline chosen with --pipeline; the test is skipped for the others."""
    name = pytestconfig.getoption("--pipeline")
    if name not in backends.COMPILED:
        pytest.skip("runs with --pipeline jit or batch")
    return name


def assert_same(result, reference, name):
    """The numbers of one seed, `result`, equal those of `reference` (see the module docstring)."""
    assert sorted(result) == sorted(reference), name
    for key, value in reference.items():
        assert np.shape(result[key]) == np.shape(value), f"{name} {key}"
        atol, rtol = 0.0, 0.0
        if "_P" in key:  # a multipole of a tracer, e.g. n_gal_P0
            atol = 1e-6 * np.max(np.abs(reference[key.rsplit("_P", 1)[0] + "_P0"]))
        if key == "mean_intensity":
            rtol = 1e-12
        np.testing.assert_allclose(result[key], value, rtol=rtol, atol=atol, err_msg=f"{name} {key}")


@pytest.fixture(scope="module", params=CONFIGS)
def op_by_op(request):
    """The config's name and small version, and run_jax's results (op by op) for each seed."""
    config = small_config(request.param)
    return request.param, config, [backends.run_jax(config, seed, "jax") for seed in SEEDS]


@pytest.mark.statistical
def test_compiled_ensemble_is_op_by_op(pipeline, op_by_op, monkeypatch):  # pipeline first: skips before op_by_op runs
    name, config, expected = op_by_op
    monkeypatch.setattr(backends, "PER_CALL", 2)  # a full and a partial run_batch call
    ensemble = run_ensemble(config, SEEDS, pipeline, "jax")
    for i, reference in enumerate(expected):
        assert_same({key: value[i] for key, value in ensemble.items()}, reference, f"{name} seed {SEEDS[i]}")


@pytest.mark.statistical
def test_run_gives_one_seed(pipeline, monkeypatch):
    # backends.run, which test_seeds.py calls, gives the ensemble's entry of its
    # seed, here with too few catalog rows at first (about 56,000 galaxies), so
    # that it runs again with rows for all (see lognormal_catalog.catalog_rows)
    from simple_jax import lognormal_catalog

    config = small_config("realspace_unsmoothed")
    ensemble = run_ensemble(config, [1, 2], pipeline, "jax")
    monkeypatch.setattr(lognormal_catalog, "catalog_rows", lambda N_gal: 1024)
    assert_same(backends.run(config, 2, pipeline, "jax"), {key: value[1] for key, value in ensemble.items()},
                "realspace_unsmoothed")


@pytest.mark.fast
@pytest.mark.parametrize("pipeline", ["jit", "batch"])
def test_compiled_needs_jax_generator(pipeline):
    # the compiled mock runs the JAX generator inside; the C++ catalogs cannot go in
    config = small_config("realspace_unsmoothed")
    with pytest.raises(ValueError, match="generator 'jax'"):
        backends.run(config, 1, pipeline, "cpp")
    with pytest.raises(ValueError, match="generator 'jax'"):
        run_ensemble(config, [1], pipeline, "cpp")

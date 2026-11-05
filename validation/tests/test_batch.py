"""Tests of step P15: one mock as a pure function of the seed
(simple_jax.mock.IntensityMock.simulate), batched with jax.vmap
(run_batch). JAX only; on small versions of two configs (16^3 cells in a
128 Mpc/h box, about 56,000 galaxies, no mask):

* rsd: rsd_full (RSD, min_flux as a table of z, all galaxies in the
  intensity map, detected ones in the galaxy map, smoothing) with a noise
  sigma given as a number instead of its 64^3 mesh;
* probabilistic: realspace_probabilistic (detection probability p(r) on a
  min_flux mesh, here a random 16^3 mesh instead of the 64^3 one), with the
  same noise.

Both with SIMPLE's default k bins (fundamental-mode wide, up to k_N).

* test_simulate_is_run_from_catalog: simulate(seed) gives exactly the maps
  and P(k) of run_from_catalog on run_lognormal_simulation's catalog for
  that seed, the path that the statistical tests check (backends.run_jax),
  and its N_galaxies is that catalog's length.
* test_run_batch_is_simulate: run_batch([3, 2^32 - 1]) gives the meshes of
  simulate(3) and simulate(2^32 - 1) exactly, and their P0 and P2 to 1e-6 of the
  tracer's largest |P0| (jit and vmap may sum the FFTs and bins of the
  float32 meshes in another order: at most 5.0e-7 measured, ten configs at
  64^3, seed 1, PR P15), a second batch of new seeds compiles nothing, and
  a copy of the mock (copy.deepcopy) does not take the compiled batch along.
  mean_intensity is compared to 1e-12 of itself: it is a float64 number
  (in rsd the integral of the luminosity function, the same for every seed;
  in probabilistic the mean of the float32 intensity mesh, which is compared
  exactly), and the program compiled by jit and vmap may round or sum it
  differently from simulate, which runs op by op (rsd: 6 ulp = 9.0e-16
  apart on an arm64 Mac with Python 3.13, CPU; identical on x86-64 Linux;
  the cause is inferred, it was not reproduced on arm64).
* test_too_many_galaxies: with fewer catalog rows than galaxies,
  run_lognormal_simulation draws again with rows for all galaxies (the same
  catalog as with enough rows), simulate gives NaN maps and P(k), and
  run_batch runs again with enough rows (the maps of run_from_catalog, as
  in test_run_batch_is_simulate).
* test_steps_under_one_jit: draw_catalog, luminosities, catalog and
  intensity_map chained under one jax.jit (examples/jitted_partial_run.py)
  give exactly simulate's intensity_mesh for the same seed.
"""
import copy
import importlib.util
import os
import tempfile

import numpy as np
import pytest

from validation.configs import load_config

pytestmark = pytest.mark.fast

SMALL = {"box_size": "np.array([128, 128, 128]) * u.Mpc / cosmo.h", "N_mesh": [16, 16, 16],
         "obs_mask": None, "sigma_noise": "4.25e-12 * u.erg / u.s / u.cm**2 / u.sr / u.AA",
         "kmin": None, "kmax": None, "nkbin": None}  # SIMPLE's default k bins


def small_mock(name, simple_interface=False):
    """The small version of config `name` (see the module docstring): the
    pipeline (simple_jax.mock.IntensityMock), or SIMPLE's class
    (simple_interface.LognormalIntensityMock) for its generator's catalog."""
    mock = pytest.importorskip("simple_jax.mock")  # skips the test if JAX is not installed
    from simple_jax.simple_interface import LognormalIntensityMock
    import astropy.units as u
    config = dict(load_config({"rsd": "rsd_full", "probabilistic": "realspace_probabilistic"}[name]), **SMALL)
    if name == "probabilistic":  # S_lim from 1e-17 to 3e-17 erg/s/cm^2, a random mesh
        S_lim = np.random.default_rng(0).uniform(1e-17, 3e-17, SMALL["N_mesh"])
        config["min_flux"] = S_lim * u.erg / u.s / u.cm**2
    return LognormalIntensityMock(config) if simple_interface else mock.IntensityMock(config)


def assert_close(results, reference, rtol=0.0):
    """The maps and P(k) of `results` equal those of `reference`: P0 and P2
    to rtol of the tracer's largest |P0|, and, if rtol > 0 (a batch against
    one seed), mean_intensity to 1e-12 of itself (see the module docstring);
    the meshes and k exactly."""
    for key, value in results.items():
        if key != "N_galaxies":
            tracer = key.rsplit("_P", 1)[0]
            tol = rtol * np.nanmax(np.abs(reference[tracer + "_P0"])) if "_P" in key else 0.0
            rel = 1e-12 if key == "mean_intensity" and rtol > 0 else 0.0
            np.testing.assert_allclose(value, reference[key], rtol=rel, atol=tol, err_msg=key)


@pytest.mark.parametrize("name", ["rsd", "probabilistic"])
def test_simulate_is_run_from_catalog(name):
    lim = small_mock(name, simple_interface=True)
    with tempfile.TemporaryDirectory() as out_dir:  # for the generator's table files
        lim.out_dir, lim.seed_lognormal = out_dir, 3
        lim.run_lognormal_simulation()
    x, v = (lim.cat[key].value for key in ["Position", "Velocity"])
    results = lim.mock.simulate(3)
    assert int(results["N_galaxies"]) == len(x)
    assert_close(results, lim.mock.run_from_catalog(x, seed=3, velocity=v))


@pytest.mark.parametrize("name", ["rsd", "probabilistic"])
def test_run_batch_is_simulate(name):
    mock = small_mock(name)  # skips the test where simple_jax (and JAX) is not installed
    import jax
    from jax import monitoring

    batch = mock.run_batch([3, 2**32 - 1])  # the largest seed_lognormal, int64 under vmap
    for i, seed in enumerate([3, 2**32 - 1]):
        assert_close({key: value[i] for key, value in batch.items()}, mock.simulate(seed), rtol=1e-6)
    compilations = []

    def listener(event, duration, **kwargs):
        if "compile" in event:
            compilations.append(event)

    monitoring.register_event_duration_secs_listener(listener)
    try:
        jax.block_until_ready(mock.run_batch([5, 6]))
        assert compilations == []
    finally:  # the listener would otherwise stay for the rest of the session
        monitoring.unregister_event_duration_listener(listener)
    assert copy.deepcopy(mock)._cache == {}  # its jitted functions belong to the original


def test_too_many_galaxies(monkeypatch):
    lim = small_mock("rsd", simple_interface=True)
    from simple_jax import lognormal_catalog

    with tempfile.TemporaryDirectory() as out_dir:  # for the generator's table files
        lim.out_dir, lim.seed_lognormal = out_dir, 3
        lim.run_lognormal_simulation()
        x, v = (lim.cat[key].value for key in ["Position", "Velocity"])
        monkeypatch.setattr(lognormal_catalog, "catalog_rows", lambda N_gal: 1024)  # ~56,000 galaxies
        lim.run_lognormal_simulation()
    assert np.array_equal(lim.cat["Position"].value, x) and np.array_equal(lim.cat["Velocity"].value, v)
    results = lim.mock.simulate(3)
    assert int(results["N_galaxies"]) > 1024
    assert all(np.all(np.isnan(value)) for key, value in results.items() if key != "N_galaxies")
    batch = lim.mock.run_batch([3])
    assert int(batch["N_galaxies"][0]) == len(x)
    assert_close({key: value[0] for key, value in batch.items()},
                 lim.mock.run_from_catalog(x, seed=3, velocity=v), rtol=1e-6)


@pytest.mark.parametrize("name", ["rsd", "probabilistic"])
def test_steps_under_one_jit(name):
    mock = small_mock(name)
    import jax
    from validation import backends
    path = os.path.join(backends.REPOSITORY_DIR, "examples", "jitted_partial_run.py")
    spec = importlib.util.spec_from_file_location("jitted_partial_run", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)

    intensity_mesh = example.intensity_mesh_function(mock)
    np.testing.assert_array_equal(intensity_mesh(3), jax.jit(mock.simulate)(3)["intensity_mesh"])

"""Tests of the precision of simple-jax (step P16, Maja's decision of
2026-11-02): the meshes, their Fourier transforms, the positions and P(k) on
the grid are float32; the small tables, the per-galaxy columns other than the
positions, and the binned sums are float64. How much float32 changes the
results is tested by the tests that compare with SIMPLE, whose tolerances
allow for SIMPLE's own float32 meshes (test_injection.py,
test_model_regression.py, test_simple_interface.py and the statistical tests).

* test_generator_dtypes: the JAX generator's modes are complex64, its fields
  and the catalog's positions and velocities float32, on a 16^3 grid.
* test_pipeline_dtypes: run_from_catalog on the injection catalog
  (detected_min_flux_mesh_rsd: smoothing, noise, mask, RSD, a min_flux mesh)
  gives float32 meshes and float64 P0, P2, k and mean intensity, and the
  step methods keep float32 meshes.
* test_ffts_are_float32: every FFT in the compiled mesh steps
  (paint_and_smooth, power_spectra with all five tracers) is complex<f32>.
* test_model_dtypes: the model's window convolutions are float32 and its
  binned multipoles float64.
* test_float64_positions_are_rounded_first: catalog() of float64 positions
  (the injection positions moved by up to 1e-5 Mpc/h) gives exactly the
  cells, redshifts and fluxes of the float32 Position it stores.
The compiled path (test plan B4), on the compiled runs of test_batch.py
(16^3 versions of the configs, run_batch of seeds 3 and 2^32 - 1 and
jax.jit(simulate) of seed 3):

* test_compiled_outputs: the keys, shapes and dtypes of the results of
  run_batch and jax.jit(simulate) are those docs/outputs.md lists, with and
  without a noise mesh (rsd_full, realspace_unsmoothed).
* test_compiled_ffts_are_float32: every FFT in the StableHLO of the whole
  jax.jit(simulate), generator included, is complex<f32> (rsd_full).
* test_lim_runs_the_pipeline: lim.simulate and lim.run_batch of SIMPLE's
  interface are the pipeline's methods.
"""
import re

import numpy as np
import pytest

mock = pytest.importorskip("simple_jax.mock")  # skips the module if jax is not installed
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from simple_jax import lognormal_catalog, lognormal_field as lf, pk_model  # noqa: E402
from simple_jax.simple_interface import LognormalIntensityMock  # noqa: E402
from validation.simple_files import run_config  # noqa: E402
from validation.tests import test_batch  # noqa: E402
from validation.tests.test_injection import load_injection  # noqa: E402

pytestmark = pytest.mark.fast
RUN = "detected_min_flux_mesh_rsd"
TRACERS = ("intensity", "n_gal", "cross", "sky_subtracted_intensity", "sky_subtracted_cross")


def test_generator_dtypes():
    k = np.geomspace(1e-3, 10, 200)  # a flat P_G = 100 (Mpc/h)^3 and f = 0.5
    tables = (None, (k, 100 * np.ones_like(k)), (k, 100 * np.ones_like(k)))
    shape, box = lf.grid([128.0] * 3, 16)
    P = lf.power_on_grid(*tables[1][:2], shape, box)
    assert lf.gaussian_modes(1, shape, box, P, P)[0].dtype == jnp.complex64
    _, x, v, grids = lognormal_catalog.from_tables(tables, [128.0] * 3, 16, 4000, 1,
                                                   (k, 0.5 * np.ones_like(k)), 100.0)
    for array in [x, v, grids["matter"], grids["velocity"]]:
        assert array.dtype == np.float32


def test_pipeline_dtypes():
    catalog, _ = load_injection()
    lim = LognormalIntensityMock(dict(run_config(RUN), seed_lognormal=7))
    results = lim.run_from_catalog(catalog["Position"], catalog["luminosity"], catalog["noise_mesh"],
                                   seed=7, velocity=catalog["Velocity"])
    for key in ["intensity_mesh", "noise_mesh", "n_gal_mesh", "Position", "Velocity"]:
        assert np.asarray(results[key]).dtype == np.float32, key
    for key in ["k", "intensity_P0", "cross_P2", "mean_intensity", "flux", "RSD_Position"]:
        assert np.asarray(results[key]).dtype == np.float64, key

    # SIMPLE's step methods keep the meshes as float32 quantities
    lim.cat = lim.quantities({key: catalog[key] for key in ["Position", "Velocity", "luminosity"]})
    lim.assign_redshift_along_axis()
    lim.assign_flux()
    lim.get_galaxy_indices("RSD_Position", "RSD_indices")
    lim.apply_selection_function()
    assert lim.paint_intensity_mesh().dtype == np.float32
    assert lim.paint_galaxy_mesh().dtype == np.float32
    lim.get_intensity_noise_cube()
    assert lim.noise_mesh.dtype == np.float32


def test_ffts_are_float32():
    catalog, _ = load_injection()
    lim = mock.IntensityMock(run_config(RUN))
    cat = lim.catalog(catalog["Position"], jnp.asarray(catalog["luminosity"]), catalog["Velocity"])
    weights = lim.intensity(cat["luminosity"], cat["cosmo_redshift"], lim.V_cell)
    lowered = [
        mock.paint_and_smooth.lower(cat["RSD_indices"], weights, lim.N_mesh, lim.box,
                                    lim.s_par, lim.s_perp, lim.tophat),
        mock.power_spectra.lower(np.ones(lim.N_mesh), np.ones(lim.N_mesh), np.ones(lim.N_mesh), 1.0,
                                 np.ones(lim.N_mesh[0]), lim.mask, lim.box, lim.kmin, lim.kmax,
                                 lim.nkbin, TRACERS, lim.sky_R)]
    for code in lowered:
        ffts = [line for line in code.as_text().splitlines() if "stablehlo.fft" in line]
        assert ffts
        for line in ffts:
            assert set(re.findall(r"complex<f\d+>", line)) == {"complex<f32>"}, line


def test_model_dtypes():
    model = pytest.importorskip("simple_jax.model")
    lim = model.Power_Spectrum_Model(run_config(RUN))
    W = np.ones(lim.N_mesh)  # float64 inputs, float32 result
    assert pk_model.convolve_window(np.ones((lim.N_mesh[0], lim.N_mesh[1], lim.N_mesh[2] // 2 + 1)),
                                    W).dtype == jnp.float32
    assert pk_model.white_noise_through_window(W, 1.0).dtype == jnp.float32
    k, P0, P2 = lim.get_model("sky_subtracted_cross")
    assert k.dtype == P0.dtype == P2.dtype == np.float64


def test_float64_positions_are_rounded_first():
    """float64 positions give the cells and redshifts of their float32 Position,
    so that a saved catalog paints the same maps again."""
    catalog, _ = load_injection()
    lim = mock.IntensityMock(run_config(RUN))
    rng = np.random.default_rng(1)
    position = catalog["Position"] + rng.uniform(-1e-5, 1e-5, catalog["Position"].shape)  # float64
    luminosity = jnp.asarray(catalog["luminosity"])
    given = lim.catalog(position, luminosity, catalog["Velocity"].astype(np.float64))
    stored = lim.catalog(np.asarray(given["Position"]), luminosity, np.asarray(given["Velocity"]))
    for key in ["realspace_indices", "RSD_indices", "cosmo_redshift", "RSD_Position", "flux"]:
        np.testing.assert_array_equal(given[key], stored[key], err_msg=key)


def test_compiled_outputs():
    # B4: the keys, shapes and dtypes of the results of run_batch (two seeds)
    # and jax.jit(simulate) as docs/outputs.md lists them, on the 16^3
    # versions of rsd_full (with a noise mesh) and realspace_unsmoothed
    # (without noise, so noise_mesh is a 0 per seed)
    for name in ["rsd_full", "realspace_unsmoothed"]:
        lim, batch, jitted = test_batch.compiled_runs(name)
        P = [tracer + multipole for tracer in lim.tracers for multipole in ["_P0", "_P2"]]
        noise = lim.N_mesh if lim.sigma_noise is not None else ()
        expected = dict({key: (lim.N_mesh, np.float32) for key in ["intensity_mesh", "n_gal_mesh"]},
                        noise_mesh=(noise, np.float32), mean_intensity=((), np.float64),
                        N_galaxies=((), np.int64), k=((lim.nkbin,), np.float64),
                        **{key: ((lim.nkbin,), np.float64) for key in P})
        for results, first_axis in [(jitted, ()), (batch, (len(test_batch.SEEDS),))]:
            assert sorted(results) == sorted(expected)
            for key, (shape, dtype) in expected.items():
                assert np.shape(results[key]) == first_axis + tuple(shape), key
                assert results[key].dtype == dtype, key


def test_compiled_ffts_are_float32():
    # B4: every FFT in the whole compiled simulate, generator included, is
    # complex<f32>, on the 16^3 rsd_full (whose generator also makes delta_m
    # and the velocities). The StableHLO text holds each FFT function once,
    # however often it is called.
    lim = test_batch.compiled_runs("rsd_full")[0]
    code = jax.jit(lim.simulate).lower(test_batch.SEEDS[0]).as_text()
    ffts = [line for line in code.splitlines() if "stablehlo.fft" in line]
    assert ffts
    for line in ffts:
        assert set(re.findall(r"complex<f\d+>", line)) == {"complex<f32>"}, line


def test_lim_runs_the_pipeline():
    # B4: lim.simulate and lim.run_batch of SIMPLE's interface are those of the pipeline lim.mock
    lim = LognormalIntensityMock(run_config(RUN))
    for name in ["simulate", "run_batch"]:
        method = getattr(lim, name)
        assert method.__func__ is getattr(mock.IntensityMock, name) and method.__self__ is lim.mock, name

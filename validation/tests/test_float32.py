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
"""
import re

import numpy as np
import pytest

mock = pytest.importorskip("simple_jax.mock")  # skips the module if jax is not installed
import jax.numpy as jnp  # noqa: E402

from simple_jax import lognormal_catalog, lognormal_field as lf, pk_model  # noqa: E402
from simple_jax.simple_interface import LognormalIntensityMock  # noqa: E402
from validation.simple_files import run_config  # noqa: E402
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
    _, x, v, grids = lognormal_catalog.from_tables(tables, shape, box, 4000, 1,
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
    weights = lim.intensity(cat["luminosity"], cat["cosmo_redshift"], lim.V_cell_Mpc3)
    lowered = [
        mock.paint_and_smooth.lower(cat["RSD_indices"], weights, lim.N_mesh, lim.box,
                                    lim.s_par, lim.s_perp, lim.tophat),
        mock.power_spectra.lower(np.ones(lim.N_mesh), np.ones(lim.N_mesh), np.ones(lim.N_mesh),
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
    assert pk_model.sky_subtracted_white_noise(np.full((1, lim.N_mesh[1], lim.N_mesh[2] // 2 + 1), 0.5),
                                               W, 1.0).dtype == jnp.float32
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


@pytest.mark.parametrize("name", ["rsd", "probabilistic"])
def test_maps_in_units_of_mean_intensity(name):
    """simulate's intensity and noise maps are in units of mean_intensity
    (fix plan PR 7a, audit finding M22), on the 16^3 mocks of test_batch.py:
    "rsd" (I_lambda, noise, the expected mean intensity) and "probabilistic"
    (a min_flux mesh: the measured mean), seed 3.
    * jnp.var and jnp.std of the float32 maps are finite, not 0, and equal
      the float64 ones to 1e-5. Returned in erg/s/cm^2/arcsec^2/AA, an
      I_lambda map of about 1e-23 has squares of 1e-46, below float32's
      smallest number 1.4e-45, and jnp.var of it was 0.0 (M22).
    * A map times mean_intensity is the map in mock.unit: for the intensity,
      the mesh painted and smoothed from the same catalog's weights
      (paint_and_smooth, which does not know the mean), to float32 rounding;
      for the noise, a standard deviation of sigma_noise in every cell, to
      the 5 % that 16^3 = 4096 normal numbers allow (expected scatter of
      the standard deviation 1 / sqrt(2 * 4096) = 1.1 %).
    * mean_intensity is the expected mean, so the map of one mock has a mean
      near 1 but not 1 ("rsd": within 20 %, and off by more than 1e-4); with
      a min_flux mesh it is the measured mean of the painted map, so that
      map's mean is 1 to float32 rounding (1e-6)."""
    from validation.tests.test_batch import small_mock
    lim = small_mock(name)
    results = lim.simulate(3)
    I, I_mean = results["intensity_mesh"], float(results["mean_intensity"])
    maps = [I] + ([results["noise_mesh"]] if lim.sigma_noise is not None else [])
    for mesh in maps:
        assert mesh.dtype == jnp.float32
        exact = np.var(np.asarray(mesh, np.float64))
        assert exact > 0
        np.testing.assert_allclose(float(jnp.var(mesh)), exact, rtol=1e-5)
        np.testing.assert_allclose(float(jnp.std(mesh)), np.sqrt(exact), rtol=1e-5)

    # the map in mock.unit, painted from the same catalog without the mean
    cat, _ = lim.draw_catalog(3)
    columns = lim.catalog(cat["Position"], lim.luminosities(3, len(cat["real"])), cat["Velocity"], 3)
    columns["real"] = cat["real"]
    weights = lim.selected(columns, "intensity") * lim.intensity(
        columns["luminosity"], columns["cosmo_redshift"], lim.V_cell_Mpc3)
    painted = np.asarray(mock.paint_and_smooth(lim.indices(columns), weights, lim.N_mesh, lim.box,
                                               lim.s_par, lim.s_perp, lim.tophat), np.float64)
    np.testing.assert_allclose(np.asarray(I, np.float64) * I_mean, painted,
                               rtol=0, atol=1e-6 * np.max(np.abs(painted)))
    mean = np.mean(np.asarray(I, np.float64))
    if lim.S_lim_mesh is None:
        assert 1e-4 < abs(mean - 1) < 0.2
    else:
        assert abs(mean - 1) < 1e-6
        np.testing.assert_allclose(I_mean, np.mean(painted), rtol=1e-12)
    if lim.sigma_noise is not None:
        noise = np.asarray(results["noise_mesh"], np.float64) * I_mean  # in mock.unit
        sigma = np.broadcast_to(lim.sigma_noise, lim.N_mesh)  # in mock.unit
        assert abs(np.std(noise[sigma > 0] / sigma[sigma > 0]) - 1) < 0.05

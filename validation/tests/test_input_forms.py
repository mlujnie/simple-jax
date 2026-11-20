"""Tests of SIMPLE's input forms that simple_jax.simple_interface.
LognormalIntensityMock (its pipeline, simple_jax.mock.IntensityMock) reads
since step P14b (SIMPLE a064a48, docs/input_formats.rst), on the input
dictionaries of validation/simple_input_forms.py.

* test_against_simple: every value of simple_input_forms.values (N_mesh from
  voxel_length, the default k bins and dk, the cosmology by name and as
  a dict, n_bar_gal, the expected slice means with the luminosity function
  and min_flux as functions, the flux limit from limit_ngal as a function
  and a table, sigma per slice from sigma_noise as a function and a table,
  and the detections of a test catalog) equals SIMPLE a064a48's to 1e-6
  (needs SIMPLE in SIMPLE_PYTHON, so skipped in CI).
* test_forms: the same values on the JAX side against what they are made
  from (CI): the cosmology, N_mesh, the k bins as SIMPLE's formulas, the
  luminosity function's table (n_bar_gal against the function's integral to
  1e-8 at the table's nodes; n_bar and rho_L above 5 and 20 L* between them
  to 5e-8 and 2e-7; a function that is 0 above a cut, to 2e-4), the min_flux table, limit_ngal as a function and as a table give the
  same flux limit, sigma of each slice, and errors for missing N_mesh and
  limit_ngal out of range.
* test_save_and_load: a mock with functions is saved and loaded with its
  tables and meshes, and gives the same means.
"""
import os
import subprocess
import warnings

import astropy.units as u
import numpy as np
import pytest
from astropy.cosmology import FlatwCDM, Planck18

from validation import backends, simple_input_forms as forms

pytestmark = pytest.mark.fast


def test_against_simple(tmp_path):
    interface = pytest.importorskip("simple_jax.simple_interface")
    if "SIMPLE_PYTHON" not in os.environ:
        pytest.skip("set SIMPLE_PYTHON to a Python with SIMPLE")
    subprocess.run([os.environ["SIMPLE_PYTHON"], "-m", "validation.simple_input_forms", str(tmp_path)],
                   check=True, cwd=backends.REPOSITORY_DIR)
    expected = np.load(tmp_path / "simple.npz")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # dk is deprecated
        for name, config in forms.configs(str(tmp_path)).items():
            values = forms.values(forms.make_mock(interface.LognormalIntensityMock, config))
            assert sorted(values) == sorted(key.split("/")[1] for key in expected.files if key.startswith(name + "/"))
            for key, value in values.items():
                # the default k bins are not SIMPLE's (differences page, entry 15):
                # kmax and nkbin are defaults in all four forms, kmin in all but cosmology_dict
                if key in ("kmax", "nkbin") or (key == "kmin" and "kmin" not in config):
                    continue
                np.testing.assert_allclose(value, expected[f"{name}/{key}"], rtol=1e-6, atol=0,
                                           err_msg=f"{name} {key}")


def test_forms(tmp_path):
    interface = pytest.importorskip("simple_jax.simple_interface")
    from simple_jax import mean_intensity
    from simple_jax.mock import N_Z
    configs = forms.configs(str(tmp_path))
    lim = interface.LognormalIntensityMock(configs["functions"])
    # Planck18 by name; N_mesh from voxel_length, rounded down; the default k bins
    # (test_default_bins.py): the least common multiple of 64, 48 and 32 is 192, the
    # width 192 / 32 - 1 = 5 times k_0 = 2 pi / (192 cells), and k_N = 96 k_0 leaves room
    # for 18 bins from 2.5 k_0: 2.5 + 18 * 5 = 92.5 k_0
    assert lim.astropy_cosmo is Planck18
    assert lim.N_mesh == (64, 48, 32)  # 400 / 6.2 = 64.5, 300 / 6.2 = 48.4, 200 / 6.2 = 32.3
    k_0 = 2 * np.pi / (192 * lim.box[0] / 64)
    assert (lim.kmin, lim.kmax) == pytest.approx((2.5 * k_0, 92.5 * k_0), rel=1e-12) and lim.nkbin == 18
    assert lim.verbose is False
    # the luminosity function's table: n_bar_gal is the function's integral (1e5 points, as SIMPLE)
    L = np.logspace(np.log10(0.2), np.log10(0.2e10), 100000)
    n_bar = np.trapezoid(forms.luminosity_function(L), L)
    assert lim.n_bar_gal.to_value(u.Mpc**-3) == pytest.approx(n_bar, rel=1e-8)
    # between the table's nodes: n_bar and rho_L above L_lim = 5 and 20 L* (L* = 4.87) as the
    # function's, on the same 1e4 trapezoid nodes (the table is off by about 4.4e-9 L_lim / L*)
    for L_lim, rtol in [(5 * 4.87, 5e-8), (20 * 4.87, 2e-7)]:
        L = np.logspace(np.log10(L_lim), np.log10(0.2e10), 10000)
        for m in [0, 1]:
            exact = np.trapezoid(forms.luminosity_function(L) * L**m, L)
            assert float(mean_intensity.integral(L_lim, 0.2e10, m, lim.lf)) == pytest.approx(exact, rel=rtol)
    # a function that is 0 above a cut (a power law below L_c = 10, Lmax = inf): the table
    # falls to ~0 within one table interval (h = 2.3e-4 in ln L) above the last nonzero
    # node, so the integrals above L_lim = 0.2 and 1 are the exact ones to at most the
    # integrand at the cut times h: 1.3e-4 relative (without the floor at the smallest
    # float the table carried the power law past the cut: n_bar +5 %, rho_L x 83)
    def cut(L):
        return 3.37e-4 * (L / 4.87)**-1.8 / 4.87 * (L < 10)
    lf = interface.LognormalIntensityMock(dict(configs["functions"], luminosity_function=cut)).lf
    for L_lim in [0.2, 1.0]:
        for m in [0, 1]:
            exact = 3.37e-4 * 4.87**0.8 * (10**(m - 0.8) - L_lim**(m - 0.8)) / (m - 0.8)
            fine = float(mean_intensity.integral(L_lim, 0.2e10, m, lf, n=3000000))  # quadrature error < 1e-5
            assert fine == pytest.approx(exact, rel=2e-4)
    # min_flux(z) tabulated on N_Z redshifts, exact at them
    z, S = lim.S_lim_table
    assert len(z) == N_Z and z[0] < lim.z_mid - lim.delta_redshift and z[-1] > lim.z_mid + lim.delta_redshift
    np.testing.assert_allclose(S, forms.min_flux(z).to_value(forms.FLUX), rtol=1e-15)
    # sigma_noise(z) at each slice's redshift, in every cell of the slice
    sigma = forms.sigma_noise(lim.redshift_mesh_axis).to_value(lim.unit)
    np.testing.assert_allclose(lim.sigma_noise, np.broadcast_to(sigma[:, None, None], lim.N_mesh), rtol=1e-15)
    # limit_ngal as a function and as a table of the same function: the same flux limit
    # at the redshifts in the box (the table is interpolated linearly: 2e-4)
    from_function = interface.LognormalIntensityMock(configs["limit_ngal_function"])
    from_table = interface.LognormalIntensityMock(configs["limit_ngal_table"])
    np.testing.assert_allclose(from_table.min_flux(forms.Z), from_function.min_flux(forms.Z), rtol=2e-4)
    np.testing.assert_allclose(from_table.sigma_noise, lim.sigma_noise, rtol=2e-4)
    # a dict of FlatwCDM's parameters; N_mesh wins over voxel_length; kmin in 1/Mpc; dk
    with pytest.warns(FutureWarning, match="dk is deprecated"):
        lim = interface.LognormalIntensityMock(configs["cosmology_dict"])
    assert isinstance(lim.astropy_cosmo, FlatwCDM) and lim.astropy_cosmo.w0 == -0.9 and lim.N_mesh == (32, 24, 16)
    assert lim.kmin == pytest.approx(0.02 / lim.astropy_cosmo.h, rel=1e-15)
    assert lim.nkbin == int(np.floor((lim.kmax - lim.kmin) / (0.05 / lim.astropy_cosmo.h))) - 1
    # errors: neither N_mesh nor voxel_length; limit_ngal above the density of all galaxies
    config = dict(configs["functions"])
    del config["voxel_length"]
    with pytest.raises(ValueError, match="N_mesh"):
        interface.LognormalIntensityMock(config)
    with pytest.raises(ValueError, match="limit_ngal"):
        interface.LognormalIntensityMock(dict(configs["limit_ngal_function"], limit_ngal=lambda z: 1 / u.Mpc**3))


def test_save_and_load(tmp_path):
    interface = pytest.importorskip("simple_jax.simple_interface")
    configs = forms.configs(str(tmp_path))
    for name in ["functions", "limit_ngal_function"]:
        lim = interface.LognormalIntensityMock(configs[name])
        lim.save_to_file(str(tmp_path / f"{name}.h5"))
        loaded = interface.LognormalIntensityMock.from_file(str(tmp_path / f"{name}.h5"))
        assert loaded.input_dict["min_flux"] == str(tmp_path / f"{name}_min_flux.ecsv")  # SIMPLE's table file
        for key in ["N_mesh", "kmin", "kmax", "nkbin", "S_lim_table", "sigma_noise"]:
            np.testing.assert_array_equal(getattr(loaded, key), getattr(lim, key), err_msg=key)
        for key in ["L", "phi"]:
            np.testing.assert_array_equal(loaded.lf[key], lim.lf[key])
        np.testing.assert_array_equal(loaded.mean_intensity_per_redshift_mesh, lim.mean_intensity_per_redshift_mesh)

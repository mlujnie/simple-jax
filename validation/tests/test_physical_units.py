"""Tests of fix plan PR 7c (decision D18 of the audit of 2026-11): the
results as astropy quantities in physical units,
simple_jax.mock.IntensityMock.in_physical_units.

simple-jax returns P(k) in (Mpc/h)^3 times u_I^2 (intensity), u_I (cross)
or 1 (n_gal), with u_I = the mean intensity I_mean, and the intensity and
noise maps in units of I_mean. in_physical_units multiplies by I_mean in
float64 and attaches the units. The mocks are the two 16^3 mocks of
test_batch.py (small_mock: I_lambda of Lyman alpha in a 128 Mpc/h box at
z = 2.22, with noise; "rsd" has the expected mean intensity, "probabilistic"
a min_flux mesh and so the measured mean, one per seed).

* test_quantities: for one mock (simulate(3)), k is in h/Mpc; P0 and P2 of
  the intensity are P I_mean^2 in mock.unit^2 (Mpc/h)^3, of the cross
  P I_mean in mock.unit (Mpc/h)^3 and of n_gal P in (Mpc/h)^3, as float64;
  converted to Mpc^3 they are divided by h^3; the two maps are the map
  times I_mean in mock.unit; I_mean^2 in float32 is wrong by more than 1 %
  for this I_lambda map (about 1e-45, where float32 has steps of 1.4e-45;
  the reason for float64).
* test_batch_of_mocks: for run_batch of two seeds each mock is multiplied by
  its own mean intensity (they differ with a min_flux mesh).
* test_needs_mean_intensity: results without mean_intensity raise a
  ValueError that names it, unless nothing needs it.
* test_file_unit_attribute: the unit attribute of a P(k) file of
  simple_jax.files.save_power_spectra, read as docs/units.md says
  (u.Quantity(dataset, unit attribute)), gives the same quantity.
"""
import numpy as np
import pytest

from validation.tests.test_batch import small_mock

pytestmark = pytest.mark.fast


def P_unit(mock, tracer):
    """The unit of the tracer's P(k): mock.unit^2, mock.unit or 1 times (Mpc/h)^3."""
    n = 2 if tracer.endswith("intensity") else 1 if "cross" in tracer else 0
    return n, mock.unit**n * mock.Mpch**3


@pytest.mark.parametrize("name", ["rsd", "probabilistic"])
def test_quantities(name):
    import astropy.units as u
    mock = small_mock(name)
    results = {key: np.asarray(value) for key, value in mock.simulate(3).items()}
    q = mock.in_physical_units(results)
    assert set(q) == set(results)
    I_mean, h = float(results["mean_intensity"]), mock.astropy_cosmo.h
    # the square needs float64: in float32 it is below the smallest normal number 1.2e-38,
    # where numpy keeps steps of 1.4e-45 (and XLA gives 0), so it is wrong by more than 1 %
    assert abs(float(np.float32(I_mean)**2) / I_mean**2 - 1) > 0.01

    assert q["k"].unit == 1 / mock.Mpch
    np.testing.assert_array_equal(q["k"].value, results["k"])
    np.testing.assert_allclose(q["k"].to_value(1 / u.Mpc), results["k"] * h, rtol=1e-14)
    assert len(mock.tracers) >= 3
    for tracer in mock.tracers:
        n, unit = P_unit(mock, tracer)
        for ell in ["_P0", "_P2"]:
            P = q[tracer + ell]
            assert P.unit == unit and P.dtype == np.float64
            np.testing.assert_allclose(P.value, results[tracer + ell] * I_mean**n, rtol=1e-14)
            assert np.all(np.isfinite(P.value)) and np.any(P.value != 0)
            # in Mpc^3: 1 (Mpc/h)^3 = h^-3 Mpc^3
            np.testing.assert_allclose(P.to_value(mock.unit**n * u.Mpc**3),
                                       results[tracer + ell] * I_mean**n / h**3, rtol=1e-13)
    for key in ["intensity_mesh", "noise_mesh"]:
        assert q[key].unit == mock.unit and q[key].dtype == np.float64
        np.testing.assert_allclose(q[key].value, results[key].astype(float) * I_mean, rtol=1e-14)
        assert np.var(q[key].value) > 0
    assert q["mean_intensity"] == I_mean * mock.unit
    assert q["n_gal_mesh"].unit == mock.Mpch**-3
    np.testing.assert_array_equal(q["n_gal_mesh"].value, results["n_gal_mesh"])
    assert not isinstance(q["N_galaxies"], u.Quantity)


def test_batch_of_mocks():
    mock = small_mock("probabilistic")
    results = {key: np.asarray(value) for key, value in mock.run_batch([3, 5]).items()}
    I_mean = results["mean_intensity"]
    assert I_mean.shape == (2,) and I_mean[0] != I_mean[1]
    q = mock.in_physical_units(results)
    for i in range(2):
        np.testing.assert_allclose(q["intensity_P0"][i].value, results["intensity_P0"][i] * I_mean[i]**2, rtol=1e-14)
        np.testing.assert_allclose(q["cross_P2"][i].value, results["cross_P2"][i] * I_mean[i], rtol=1e-14)
        np.testing.assert_allclose(q["intensity_mesh"][i].value,
                                   results["intensity_mesh"][i].astype(float) * I_mean[i], rtol=1e-14)
    np.testing.assert_array_equal(q["n_gal_P0"].value, results["n_gal_P0"])


def test_needs_mean_intensity():
    mock = small_mock("rsd")
    P = {"k": np.ones(3), "n_gal_P0": np.ones(3), "intensity_P0": np.ones(3)}
    with pytest.raises(ValueError, match="mean_intensity"):
        mock.in_physical_units(P)
    del P["intensity_P0"]  # the galaxy P(k) needs no mean intensity
    assert mock.in_physical_units(P)["n_gal_P0"].unit == mock.Mpch**3


def test_file_unit_attribute(tmp_path):
    import astropy.units as u
    import h5py
    mock = small_mock("rsd")  # skips the test if JAX is not installed
    from simple_jax import files
    results = {key: np.asarray(value) for key, value in mock.simulate(3).items()}
    q = mock.in_physical_units(results)
    files.save_power_spectra(mock, results, tmp_path / "pk.h5")
    with h5py.File(tmp_path / "pk.h5", "r") as f:
        for tracer in mock.tracers:
            n, unit = P_unit(mock, tracer)
            for name, ell in [("monopole", "_P0"), ("quadrupole", "_P2")]:
                P = u.Quantity(f[tracer][name][()], f[tracer][name].attrs["unit"])
                np.testing.assert_allclose(P.to_value(unit), q[tracer + ell].value, rtol=1e-13)

"""Tests of SIMPLE's save_to_file / from_file (SIMPLE 19f81ce; unchanged since fb42ed3).

The meshes are the stored ones of tests/test_injection.py: the intensity and
n_gal meshes of realspace_paper_small_all and the noise mesh, made from one
fixed catalog of 20,000 uniform galaxies (references/injection.h5). Nothing
is drawn at random, so the test compares numbers, not statistics.

save_to_file writes the meshes, the mask and the catalog columns as they
are, so these must come back exactly. The units are written as text,
str(unit), which keeps 6 significant digits of a unit's scale. Two units
here have a scale: Mpc/h (1.4779781 Mpc, written as 1.47798 Mpc) and the
unit of the intensity meshes (3.2575574e40 erg m / ..., written as
3.25756e40). After loading, the box is therefore 1.27e-6 larger and the
intensity meshes 8.0e-7 larger in fixed units. A number with 6 significant
digits is off by at most 5e-6, which is UNIT_RTOL.

The intensity P(k) is proportional to the box volume (three factors of the
Mpc/h error) and to the square of the mesh unit (two factors), so for some
other cosmology it could move by up to 5 x 5e-6 = 2.5e-5. The inputs here
are fixed, and the P(k) differ by at most 5.4e-6 of their largest |value|;
PK_RTOL = 2e-5 is about 4 times that. With the exact units put back, they
agree to 1.5e-8.

(downsample_all_meshes was tested here at first; it had three bugs and was
removed from SIMPLE instead, see SIMPLE #16.)
"""
import astropy.units as u
import numpy as np
import pytest

from validation.backends import I_UNIT, TRACERS
from validation.configs import load_config
from validation.tests.test_injection import load_injection

pytestmark = pytest.mark.fast

UNIT_RTOL = 5e-6  # a unit's scale is written with 6 significant digits
PK_RTOL = 2e-5  # about 4 times the measured 5.4e-6
MESHES = ["intensity_mesh", "noise_mesh", "n_gal_mesh"]


def stored_mock(config_name):
    """A LognormalIntensityMock of the config with the stored meshes and catalog."""
    simple = pytest.importorskip("simple.simple")  # skips the test if SIMPLE is not installed
    catalog, results = load_injection()
    stored = results["realspace_paper_small_all"]
    lim = simple.LognormalIntensityMock(dict(load_config(config_name), seed_lognormal=0))
    lim.intensity_mesh = (stored["intensity_mesh"] * I_UNIT).to(lim.mean_intensity.unit)
    lim.noise_mesh = (catalog["noise_mesh"] * I_UNIT).to(lim.mean_intensity.unit)
    lim.n_gal_mesh = stored["n_gal_mesh"] * u.Mpc**-3
    lim.cat = {"Position": catalog["Position"] * lim.Mpch,
               "Velocity": catalog["Velocity"] * u.km / u.s,
               "luminosity": catalog["luminosity"] * u.erg / u.s,
               "cosmo_redshift": stored["cosmo_redshift"],
               "flux": stored["flux"] * u.erg / u.s / u.cm**2,
               "detected": stored["detected"],
               "realspace_indices": stored["realspace_indices"]}
    return lim


def power_spectra(lim):
    """k, P0 and P2 of each tracer in run_pk, as numpy arrays."""
    return {tracer: [np.asarray(x) for x in lim.Pk_multipoles(tracer=tracer)]
            for tracer in TRACERS if lim.run_pk[tracer]}


def assert_close(actual, expected, rtol):
    """Equal to rtol of the largest |value|; NaN (empty k bins) where expected is."""
    np.testing.assert_allclose(actual, expected, rtol=0, atol=rtol * np.nanmax(np.abs(expected)))


def test_save_load(tmp_path):
    # config 3: mask, flux-limit table, smoothing and an HDF5 sigma_noise mesh
    simple = pytest.importorskip("simple.simple")
    lim = stored_mock("realspace_paper_small_all")
    P = power_spectra(lim)  # before saving, as in LognormalIntensityMock.run()
    lim.save_to_file(str(tmp_path / "mock.h5"), catalog_filename=str(tmp_path / "catalog.h5"))
    new = simple.LognormalIntensityMock.from_file(str(tmp_path / "mock.h5"),
                                                  catalog_filename=str(tmp_path / "catalog.h5"))

    # the stored numbers come back exactly
    for key in MESHES:
        assert getattr(new, key).dtype == getattr(lim, key).dtype, key
        np.testing.assert_array_equal(getattr(new, key).value, getattr(lim, key).value, key)
    np.testing.assert_array_equal(new.obs_mask, lim.obs_mask)
    assert sorted(new.cat) == sorted(lim.cat)
    for key in lim.cat:
        np.testing.assert_array_equal(np.asarray(new.cat[key]), np.asarray(lim.cat[key]), key)

    # in fixed units, to the 6 digits of the written units
    assert np.all(new.N_mesh == lim.N_mesh) and new.redshift == lim.redshift
    pairs = [(new.box_size, lim.box_size, u.Mpc),
             (new.cat["Position"], lim.cat["Position"], u.Mpc),
             (new.mean_intensity, lim.mean_intensity, I_UNIT),
             (new.mean_ngal_per_redshift_mesh, lim.mean_ngal_per_redshift_mesh, u.Mpc**-3)]
    pairs += [(getattr(new, key), getattr(lim, key), I_UNIT) for key in MESHES[:2]]
    for a, b, unit in pairs:
        assert_close(a.to_value(unit), b.to_value(unit), UNIT_RTOL)

    # every input of the config comes back, also those that do not enter the
    # P(k) of stored meshes (e.g. the smoothing switches); functions such as
    # the luminosity function and min_flux(z) are tested through the P(k)
    for key in sorted(dict(load_config("realspace_paper_small_all"), seed_lognormal=0)):
        attribute = "astropy_cosmo" if key == "cosmology" else key  # the cosmology file is read into astropy_cosmo
        a, b = getattr(new, attribute), getattr(lim, attribute)
        if key == "obs_mask" or callable(b):
            continue  # the mask is compared above
        if key == "cosmology":
            # the same parameters; the name comes back cut to its first
            # character (save_to_file writes strings with astype("S1"))
            assert a.is_equivalent(b), key
            continue
        if isinstance(b, u.Quantity):
            assert a.si.unit == b.si.unit, key
            assert_close(a.si.value, b.si.value, UNIT_RTOL)
        else:
            assert np.all(a == b), key

    # and so the same P(k)
    new_P = power_spectra(new)
    assert sorted(new_P) == sorted(P)
    for tracer in P:
        for a, b in zip(new_P[tracer], P[tracer]):
            assert_close(a, b, PK_RTOL)


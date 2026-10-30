"""Tests of SIMPLE's save_to_file / from_file and downsample_all_meshes
(SIMPLE fb42ed3).

The meshes are the stored ones of tests/test_injection.py: the intensity and
n_gal meshes of realspace_paper_small_all and the noise mesh, made from one
fixed catalog of 20,000 uniform galaxies (references/injection.h5). Nothing
is drawn at random, so the tests compare numbers, not statistics.

Save and load. save_to_file writes the meshes, the mask and the catalog
columns as they are, so these must come back exactly. The units are written
as text, str(unit), which keeps 6 significant digits of a unit's scale. Two
units here have a scale: Mpc/h (1.4779781 Mpc, written as 1.47798 Mpc) and
the unit of the intensity meshes (3.2575574e40 erg m / ..., written as
3.25756e40). After loading, the box is therefore 1.27e-6 larger and the
intensity meshes 8.0e-7 larger in fixed units. A number with 6 significant
digits is off by at most 5e-6, which is UNIT_RTOL. The P(k) then differ by
up to 5.4e-6 of their largest |value| (P is proportional to the box volume),
so PK_RTOL is 2e-5. With the exact units put back, they agree to 1.5e-8.

Downsampling. downsample_all_meshes(N) puts every mesh on a coarser grid of
N cells with pmesh, keeping the mean. Here 64^3 cells become 32^3, so each
coarse cell should be the mean of 2 x 2 x 2 fine cells. In SIMPLE, cell i
spans [i, i+1) cell lengths (get_galaxy_indices, redshift_mesh_axis), so
coarse cell j should hold fine cells 2j and 2j + 1 along each axis.
Three of the tests fail at fb42ed3 and are marked as expected failures:

  A  with a mask, downsample_all_meshes stops with an AttributeError, since
     the mask is a numpy array and _downsample_mesh takes mesh.value;
  B  it sets a new attribute voxel_size instead of voxel_length, so the
     redshift of each slice, k_Nyquist and voxel_volume use the old cell
     length; the slices then span only z = 1.94 to 2.20 instead of 2.51,
     and the n_gal mesh is divided by the wrong n_gal(z) when that depends
     on z (a flux limit);
  C  coarse cell j holds fine cells 2j - 1 and 2j (measured), so the coarse
     grid is one fine cell (half a coarse cell) away from SIMPLE's cells.
     This likely comes from pmesh placing each fine value at its index and
     assigning it to the nearest coarse point (inferred, not checked in
     pmesh's code). The expected P(k) is the same, but each coarse slice
     gets a redshift half a coarse cell off.
"""
import astropy.units as u
import numpy as np
import pytest

from validation.backends import I_UNIT, TRACERS
from validation.configs import load_config
from validation.tests.test_injection import load_injection

pytestmark = pytest.mark.fast

UNIT_RTOL = 5e-6  # a unit's scale is written with 6 significant digits
PK_RTOL = 2e-5
FLOAT32_RTOL = 1e-6
N_FINE, N_COARSE = 64, 32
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

    # and so the same P(k)
    new_P = power_spectra(new)
    assert sorted(new_P) == sorted(P)
    for tracer in P:
        for a, b in zip(new_P[tracer], P[tracer]):
            assert_close(a, b, PK_RTOL)


def block_mean(mesh):
    """The mean of each block of 2 x 2 x 2 cells: fine cells 2j and 2j + 1 in each axis."""
    n = N_COARSE
    return np.asarray(mesh, dtype=float).reshape(n, 2, n, 2, n, 2).mean(axis=(1, 3, 5))


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="C: SIMPLE fb42ed3 averages fine cells 2j - 1 and 2j")
def test_downsample_cells():
    lim = stored_mock("realspace_unsmoothed")  # no mask, because of A
    before = {key: getattr(lim, key).copy() for key in MESHES}
    lim.downsample_all_meshes([N_COARSE] * 3)
    for key in MESHES:
        assert_close(getattr(lim, key).to_value(before[key].unit), block_mean(before[key].value),
                     FLOAT32_RTOL)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="B: SIMPLE fb42ed3 keeps the old voxel_length")
def test_downsample_geometry():
    # the grid after downsampling is that of a mock made with N_COARSE cells
    simple = pytest.importorskip("simple.simple")
    lim = stored_mock("realspace_unsmoothed")
    lim.downsample_all_meshes([N_COARSE] * 3)
    coarse = simple.LognormalIntensityMock(dict(load_config("realspace_unsmoothed"),
                                                N_mesh=[N_COARSE] * 3, seed_lognormal=0))
    assert np.all(lim.N_mesh == coarse.N_mesh)
    for key in ["voxel_length", "voxel_volume", "k_Nyquist", "redshift_mesh_axis"]:
        np.testing.assert_allclose(getattr(lim, key), getattr(coarse, key), rtol=1e-12, err_msg=key)


@pytest.mark.parametrize("config_name", [
    "realspace_unsmoothed",
    pytest.param("realspace_paper_small_all", marks=pytest.mark.xfail(
        strict=True, raises=(AttributeError, AssertionError),
        reason="A: SIMPLE fb42ed3 cannot downsample the mask; then B")),
])
def test_downsample_pk(config_name):
    # After downsampling, the mean of each mesh is kept, and P(k) is that of
    # a mock made with N_COARSE cells and given the downsampled meshes. This
    # tests the steps after the meshes, independently of C.
    simple = pytest.importorskip("simple.simple")
    lim = stored_mock(config_name)
    means = {key: np.mean(getattr(lim, key)) for key in MESHES}
    lim.downsample_all_meshes([N_COARSE] * 3)
    for key in MESHES:
        np.testing.assert_allclose(np.mean(getattr(lim, key)).to_value(means[key].unit),
                                   means[key].value, rtol=FLOAT32_RTOL, err_msg=key)

    # the coarse mock gets its mask and noise from the downsampled meshes
    config = {k: v for k, v in load_config(config_name).items() if k not in ["obs_mask", "sigma_noise"]}
    coarse = simple.LognormalIntensityMock(dict(config, N_mesh=[N_COARSE] * 3, seed_lognormal=0))
    for key in MESHES:
        setattr(coarse, key, getattr(lim, key))
    coarse.obs_mask = None if lim.obs_mask is None else np.asarray(lim.obs_mask)
    # The intensity is divided by mean_intensity, the mean of I(z) over the
    # slice centres, which moves by 1e-5 from 64 to 32 slices. Downsampling
    # keeps the fine grid's value (a cached property), so the coarse mock
    # gets it too.
    coarse.mean_intensity = lim.mean_intensity
    P, coarse_P = power_spectra(lim), power_spectra(coarse)
    for tracer in P:
        for a, b in zip(P[tracer], coarse_P[tracer]):
            assert_close(a, b, FLOAT32_RTOL)

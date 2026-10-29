"""Tests of SIMPLE's catalog stage on an injected catalog.

The catalog stage turns the generator's positions and velocities into each
galaxy's redshift, RSD position, luminosity, flux and cell (SIMPLE b7dbdf2 or
later). x is the line of sight (LOS), z_mid the config's redshift and L_x the
box length along x:

    cosmo_redshift  z = z(D_min + x),  D_min = D(z_mid - dz),  D(z_mid + dz) - D(z_mid - dz) = L_x
    RSD_redshift    (1 + z)(1 + v_x / c) - 1
    RSD_Position    x + v_x (1 + z) / H(z) along x, unchanged along y and z
    luminosity      drawn from dn/dlog10 L between Lmin and Lmax
    flux            L / (4 pi D_L(z)^2)
    cell index      floor(x / cell length) in each axis, wrapped into the periodic box

where D is the comoving and D_L the luminosity distance. Each test sets the
mock's catalog by hand, so the generator never runs, and computes the
expected values with astropy and numpy, not with SIMPLE's interpolation
tables.

SIMPLE interpolates z(D) linearly between only N_mesh[0] redshifts. On the
64-cell LOS of config 1 its z differs from astropy's z_at_value by at most
8.7e-6 (measured on 20,001 positions), so the redshift test uses 2e-5.
"""
import astropy.constants as const
import astropy.units as u
import numpy as np
import pytest
from astropy.cosmology import Cosmology, z_at_value
from scipy.stats import chi2

from validation.configs import load_config
from validation.intensity import luminosity_moments

pytestmark = pytest.mark.fast

CONFIG = load_config("realspace_unsmoothed")  # 64^3 cells, 512 Mpc/h, z = 2.22


def make_mock(n_gal, single_redshift=False, seed=1):
    """A LognormalIntensityMock from config 1 with n_gal galaxies placed
    uniformly in the box, moving with random velocities of 300 km/s per
    axis. Its catalog is set by hand, so lognormal_galaxies is not needed."""
    simple = pytest.importorskip("simple.simple")  # skips the test if SIMPLE is not installed
    lim = simple.LognormalIntensityMock(dict(CONFIG, single_redshift=single_redshift,
                                             seed_lognormal=seed))
    rng = np.random.default_rng(seed)
    box = lim.box_size.to_value(lim.Mpch)
    velocity = rng.normal(0, 300, size=(n_gal, 3)) * u.km / u.s
    lim.cat = {
        "Position": rng.uniform(0, box, size=(n_gal, 3)) * lim.Mpch,
        "Velocity": velocity,
        # 1 + v_x / c, as in load_lognormal_catalog_cpp. Set here, so how the
        # generator's loader computes it is left to the generator tests.
        "RSD_redshift_factor": (1 + velocity[:, 0] / const.c).to_value(1),
    }
    return lim


def cosmology():
    """The config's cosmology, read here independently of SIMPLE."""
    return Cosmology.read(CONFIG["cosmology"], format="ascii.ecsv")


def test_redshift_along_the_LOS():
    lim = make_mock(200)
    lim.assign_redshift_along_axis()
    cosmo = cosmology()
    z_mid, dz = lim.redshift, float(lim.delta_redshift)
    L_x = lim.box_size[0].to_value(u.Mpc)

    # the box spans the redshifts z_mid - dz to z_mid + dz
    D = cosmo.comoving_distance([z_mid - dz, z_mid + dz]).to_value(u.Mpc)
    np.testing.assert_allclose(D[1] - D[0], L_x, rtol=1e-6)
    np.testing.assert_allclose(lim.minimum_distance.to_value(u.Mpc), D[0], rtol=1e-12)

    # each galaxy's redshift is the redshift at its distance D_min + x
    x = lim.cat["Position"][:, 0].to_value(u.Mpc)
    exact = z_at_value(cosmo.comoving_distance, (D[0] + x) * u.Mpc,
                       zmin=z_mid - 2 * dz, zmax=z_mid + 2 * dz).value
    np.testing.assert_allclose(lim.cat["cosmo_redshift"], exact, rtol=0, atol=2e-5)


@pytest.mark.parametrize("single_redshift", [False, True], ids=["along the LOS", "single"])
def test_RSD(single_redshift):
    lim = make_mock(1000, single_redshift)
    if single_redshift:
        lim.assign_single_redshift()
    else:
        lim.assign_redshift_along_axis()
    z = np.asarray(lim.cat["cosmo_redshift"])
    if single_redshift:
        np.testing.assert_array_equal(z, lim.redshift)

    v_x = lim.cat["Velocity"][:, 0]
    np.testing.assert_allclose(lim.cat["RSD_redshift"],
                               (1 + z) * (1 + (v_x / const.c).to_value(1)) - 1, rtol=1e-12)
    # x moves by v_x (1 + z) / H(z), with H in km/s/(Mpc/h); y and z stay
    H = cosmology().H(z).to_value(u.km / u.s / lim.Mpch)
    shift = (lim.cat["RSD_Position"] - lim.cat["Position"]).to_value(lim.Mpch)
    # (the shift is a difference of positions of ~500 Mpc/h, hence the atol)
    np.testing.assert_allclose(shift[:, 0], v_x.to_value(u.km / u.s) * (1 + z) / H,
                               rtol=1e-12, atol=1e-10)
    np.testing.assert_array_equal(shift[:, 1:], 0.0)


def test_flux():
    # flux = L / (4 pi D_L(z)^2), with L set by hand so that no draw is needed
    lim = make_mock(1000)
    L = np.random.default_rng(2).uniform(0.1, 100, size=1000)
    lim.cat["luminosity"] = L * lim.luminosity_unit
    lim.assign_flux()
    D_L = cosmology().luminosity_distance(lim.cat["cosmo_redshift"])
    expected = L * lim.luminosity_unit / (4 * np.pi * D_L**2)
    np.testing.assert_allclose(lim.cat["flux"].to_value(u.erg / u.s / u.cm**2),
                               expected.to_value(u.erg / u.s / u.cm**2), rtol=1e-8)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_cell_indices(dtype):
    # floor(x / cell length) mod 64 in each axis, for positions at cell
    # centres, on cell edges, at 0 and at L, and outside the box (wrapped).
    # The cell length is SIMPLE's box length / 64. SIMPLE's box length in
    # Mpc/h is 512 * (1 + 2e-16) after its unit conversions, so a position
    # exactly on a cell edge can land in either cell; the expected index uses
    # the same box length and positions as SIMPLE, so it agrees on the edges too.
    lim = make_mock(1)
    x = np.array([4.0, 8.0, 0.0, 512.0, 511.5, -0.5, 512.5, -513.0, 1028.0, 300.0])
    lim.cat["Position"] = np.stack([x, np.roll(x, 3), np.roll(x, 6)], axis=1).astype(dtype) * lim.Mpch
    lim.get_galaxy_indices("Position", "realspace_indices")
    position = lim.cat["Position"].to_value(lim.Mpch).astype(np.float64)
    cell = lim.box_size.to_value(lim.Mpch) / 64
    expected = np.floor(position / cell).astype(int) % 64
    np.testing.assert_array_equal(lim.cat["realspace_indices"], expected)


def test_luminosity_draw():
    # 10^6 luminosities against N dn/dlog10L integrated over 0.1-dex bins
    # (luminosity_moments, from the config's table, not SIMPLE's code).
    n_gal = 10**6
    lim = make_mock(n_gal)
    lim.assign_luminosity()
    L = lim.cat["luminosity"].to_value(u.erg / u.s)
    Lmin = lim.Lmin.to_value(u.erg / u.s)
    assert L.min() >= Lmin and L.max() <= 1e10 * Lmin  # Lmax = inf means 1e10 Lmin

    edges = Lmin * 10 ** np.arange(0, 10.01, 0.1)
    counts = np.histogram(L, bins=edges)[0]
    n_bar = luminosity_moments(CONFIG)(edges[:-1], edges[1:])[0]
    expected = n_gal * n_bar / n_bar.sum()
    # bins expected to hold fewer than 10 galaxies are merged into the last one
    last = np.nonzero(expected >= 10)[0][-1]
    counts = np.append(counts[:last], counts[last:].sum())
    expected = np.append(expected[:last], expected[last:].sum())
    p = chi2.sf(np.sum((counts - expected) ** 2 / expected), len(counts) - 1)
    assert p > 1e-3, p

    # the same seed gives the same luminosities
    lim2 = make_mock(n_gal)
    lim2.assign_luminosity()
    np.testing.assert_array_equal(lim2.cat["luminosity"].to_value(u.erg / u.s), L)

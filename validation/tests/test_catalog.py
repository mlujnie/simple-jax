"""Tests of the catalog stage on an injected catalog: SIMPLE's and the JAX
port's, simple_jax.catalog.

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
catalog by hand, so the generator never runs, and computes the expected
values with astropy and numpy.

SIMPLE interpolates z(D) linearly between only N_mesh[0] redshifts. On the
64-cell LOS of config 1 its z differs from astropy's z_at_value by at most
8.7e-6 (measured on 20,001 positions), so the redshift test uses 2e-5. The
JAX code inverts D(z) itself (simple_jax.cosmology.redshift_at_distance), so
its z is the redshift at the galaxy's distance whatever the number of cells
(test_redshift_does_not_depend_on_the_cells), and differs from SIMPLE's by
SIMPLE's interpolation error. Its D_L table is a copy of SIMPLE's.
test_copies_simple_tables compares SIMPLE with a numpy copy of SIMPLE's
tables to 1e-12, and the JAX code with astropy's D(z) and a numpy copy of
SIMPLE's D_L table. (SIMPLE needs Python 3.8 and JAX a recent Python, so the
two never run together.)
"""
import astropy.constants as const
import astropy.units as u
import numpy as np
import pytest
from astropy.cosmology import Cosmology, z_at_value
from scipy.interpolate import interp1d
from scipy.stats import chi2, kstest

from validation.configs import load_config
from validation.intensity import evaluate, luminosity_moments

pytestmark = pytest.mark.fast

CONFIG = load_config("realspace_unsmoothed")  # 64^3 cells, 512 Mpc/h, z = 2.22
Z_MID = CONFIG["redshift"]
LMIN = evaluate(CONFIG["Lmin"]).to_value(u.erg / u.s)
CODES = ["simple", "jax"]


def cosmology():
    """The config's cosmology, read here independently of SIMPLE."""
    return Cosmology.read(CONFIG["cosmology"], format="ascii.ecsv")


def make_mock(n_gal, single_redshift=False, seed=1):
    """A LognormalIntensityMock from config 1 with the injected catalog."""
    simple = pytest.importorskip("simple.simple")  # skips the test if SIMPLE is not installed
    lim = simple.LognormalIntensityMock(dict(CONFIG, single_redshift=single_redshift,
                                             seed_lognormal=seed))
    position, velocity = injected_catalog(n_gal, seed)
    lim.cat = {
        "Position": position * lim.Mpch,
        "Velocity": velocity * u.km / u.s,
        # 1 + v_x / c, as in load_lognormal_catalog_cpp. Set here, so how the
        # generator's loader computes it is left to the generator tests.
        "RSD_redshift_factor": 1 + velocity[:, 0] / const.c.to_value(u.km / u.s),
    }
    return lim


def injected_catalog(n_gal, seed=1):
    """n_gal galaxies placed uniformly in the 512 Mpc/h box (Mpc/h), moving
    with random velocities of 300 km/s per axis (km/s)."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 512, size=(n_gal, 3)), rng.normal(0, 300, size=(n_gal, 3))


def run_catalog(code, n_gal, single_redshift=False, L=None):
    """The injected catalog through SIMPLE ("simple") or simple_jax.catalog
    ("jax"): positions and velocities, and a dict of plain arrays with the
    redshift z, the half width dz of the box in redshift, the RSD position
    rsd, the observed redshift rsd_redshift and, if luminosities L (erg/s)
    are given, the flux (erg/s/cm^2)."""
    position, velocity = injected_catalog(n_gal)
    if code == "simple":
        lim = make_mock(n_gal, single_redshift)
        lim.assign_single_redshift() if single_redshift else lim.assign_redshift_along_axis()
        out = {"z": np.asarray(lim.cat["cosmo_redshift"]), "dz": float(lim.delta_redshift),
               "rsd": lim.cat["RSD_Position"].to_value(lim.Mpch),
               "rsd_redshift": np.asarray(lim.cat["RSD_redshift"])}
        if L is not None:
            lim.cat["luminosity"] = L * u.erg / u.s
            lim.assign_flux()
            out["flux"] = lim.cat["flux"].to_value(u.erg / u.s / u.cm**2)
        return position, velocity, out

    catalog = pytest.importorskip("simple_jax.catalog")  # skips the test if jax is not installed
    from simple_jax.cosmology import from_astropy
    params = from_astropy(cosmology(), Z_MID)
    if single_redshift:
        z, dz = np.full(n_gal, Z_MID), 0.0
    else:
        z, dz = catalog.redshift_along_los(position[:, 0], Z_MID, 512.0, params)
    rsd_x, rsd_redshift = catalog.rsd(position[:, 0], velocity[:, 0], z, params)
    out = {"z": np.asarray(z), "dz": float(dz), "rsd_redshift": np.asarray(rsd_redshift),
           "rsd": np.stack([np.asarray(rsd_x), position[:, 1], position[:, 2]], axis=1)}
    if L is not None:
        out["flux"] = np.asarray(catalog.flux(L, z, params))
    return position, velocity, out


@pytest.mark.parametrize("code", CODES)
def test_redshift_along_the_LOS(code):
    position, _, out = run_catalog(code, 200)
    cosmo = cosmology()
    h = cosmo.h
    # the box spans the redshifts z_mid - dz to z_mid + dz
    D = cosmo.comoving_distance([Z_MID - out["dz"], Z_MID + out["dz"]]).to_value(u.Mpc)
    np.testing.assert_allclose(D[1] - D[0], 512 / h, rtol=1e-6)
    # each galaxy's redshift is the redshift at its distance D_min + x
    exact = z_at_value(cosmo.comoving_distance, (D[0] + position[:, 0] / h) * u.Mpc,
                       zmin=Z_MID - 2 * out["dz"], zmax=Z_MID + 2 * out["dz"]).value
    np.testing.assert_allclose(out["z"], exact, rtol=0, atol=2e-5)


@pytest.mark.parametrize("code", CODES)
@pytest.mark.parametrize("single_redshift", [False, True], ids=["along the LOS", "single"])
def test_RSD(single_redshift, code):
    position, velocity, out = run_catalog(code, 1000, single_redshift)
    z, v_x = out["z"], velocity[:, 0]
    if single_redshift:
        np.testing.assert_array_equal(z, Z_MID)
    np.testing.assert_allclose(out["rsd_redshift"],
                               (1 + z) * (1 + v_x / const.c.to_value(u.km / u.s)) - 1, rtol=1e-12)
    # x moves by v_x (1 + z) / H(z), with H in km/s/(Mpc/h); y and z stay
    cosmo = cosmology()
    H = cosmo.H(z).to_value(u.km / u.s / u.Mpc) / cosmo.h
    shift = out["rsd"] - position
    # (the shift is a difference of positions of ~500 Mpc/h, hence the atol)
    np.testing.assert_allclose(shift[:, 0], v_x * (1 + z) / H, rtol=1e-12, atol=1e-10)
    # (SIMPLE's y and z differ from the injected ones by ~1e-13 after its unit
    # conversions, so the unchanged axes are checked to the same atol)
    np.testing.assert_allclose(shift[:, 1:], 0.0, atol=1e-10)


@pytest.mark.parametrize("code", CODES)
@pytest.mark.parametrize("single_redshift", [False, True], ids=["along the LOS", "single"])
def test_flux(single_redshift, code):
    # flux = L / (4 pi D_L(z)^2), with L set by hand so that no draw is needed.
    # With a single redshift the D_L table has zero width (all 1000 nodes at z_mid).
    L = np.random.default_rng(2).uniform(1e41, 1e44, size=1000)
    _, _, out = run_catalog(code, 1000, single_redshift, L=L)
    D_L = cosmology().luminosity_distance(out["z"]).to_value(u.cm)
    np.testing.assert_allclose(out["flux"], L / (4 * np.pi * D_L**2), rtol=1e-8)


@pytest.mark.parametrize("code", CODES)
def test_copies_simple_tables(code):
    # SIMPLE: z and flux against a numpy copy of SIMPLE's interpolation tables
    # (simple.py, delta_redshift, assign_redshift_along_axis and assign_flux),
    # with astropy's distances, to 1e-12. JAX: dz and the D_L table likewise;
    # its z is not from SIMPLE's z(D) table but the redshift at the distance
    # D_min + x, so that astropy's D(z) gives x back to 1e-7 Mpc
    L = np.random.default_rng(2).uniform(1e41, 1e44, size=1000)
    position, _, out = run_catalog(code, 1000, L=L)
    cosmo = cosmology()

    def D(z):
        return cosmo.comoving_distance(z).to_value(u.Mpc)

    dzs = np.linspace(0, Z_MID, 1000)
    dz = interp1d(D(Z_MID + dzs) - D(Z_MID - dzs), dzs)(512 / cosmo.h)
    np.testing.assert_allclose(out["dz"], dz, rtol=1e-12)
    if code == "jax":
        z = out["z"]
        np.testing.assert_allclose(D(z) - D(Z_MID - dz), position[:, 0] / cosmo.h, rtol=0, atol=1e-7)
    else:
        zs = np.linspace(Z_MID - dz - 0.1, Z_MID + dz + 0.1, 64)
        z = interp1d(D(zs), zs)(D(Z_MID - dz) + position[:, 0] / cosmo.h)
        np.testing.assert_allclose(out["z"], z, rtol=0, atol=1e-12)
    zs = np.linspace(z.min(), z.max(), 1000)
    D_L = interp1d(zs, cosmo.luminosity_distance(zs).to_value(u.cm))(z)
    np.testing.assert_allclose(out["flux"], L / (4 * np.pi * D_L**2), rtol=1e-12)


def test_redshift_does_not_depend_on_the_cells():
    """A galaxy's redshift is the redshift at its comoving distance D_min + x, whatever the number of
    cells along the line of sight: IntensityMock.redshifts for config 1's box (512 Mpc/h at z = 2.2245)
    with 4 and with 64 cells along each axis gives the same z, and astropy's D(z) - D(z_mid - dz) is x to
    1e-7 Mpc (1e-10 in z). (SIMPLE, and simple-jax up to 40e4496, interpolate z(D) linearly between
    N_mesh[0] redshifts: off by up to 8.7e-6 in z for 64 cells, see the docstring above, and by more
    for fewer cells; the audit's finding M21.)"""
    mock = pytest.importorskip("simple_jax.mock")
    cosmo = cosmology()
    x = np.linspace(0, 512, 201).astype(np.float32)  # Mpc/h
    position = np.stack([x, np.full(201, 4.0), np.full(201, 4.0)], axis=1)
    z = {}
    for n_x in [4, 64]:
        lim = mock.IntensityMock(dict(CONFIG, N_mesh=[n_x, n_x, n_x]))  # cubic cells
        z[n_x] = np.asarray(lim.redshifts(position, None, False)["cosmo_redshift"])
        D = cosmo.comoving_distance(z[n_x]).to_value(u.Mpc)
        D_min = cosmo.comoving_distance(Z_MID - lim.delta_redshift).to_value(u.Mpc)
        np.testing.assert_allclose(D - D_min, x / cosmo.h, rtol=0, atol=1e-7, err_msg=f"{n_x} cells")
    np.testing.assert_array_equal(z[4], z[64])


@pytest.mark.parametrize("code", CODES)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_cell_indices(dtype, code):
    # floor(x / cell length) mod 64 in each axis, for positions at cell
    # centres, on cell edges, at 0 and at L, and outside the box (wrapped).
    # SIMPLE's box length in Mpc/h is 512 * (1 + 2e-16) after its unit
    # conversions, so a position exactly on a cell edge can land in either
    # cell; the expected index uses the same box length and positions as the
    # code, so it agrees on the edges too.
    x = np.array([4.0, 8.0, 0.0, 512.0, 511.5, -0.5, 512.5, -513.0, 1028.0, 300.0])
    position = np.stack([x, np.roll(x, 3), np.roll(x, 6)], axis=1).astype(dtype)
    if code == "simple":
        lim = make_mock(1)
        lim.cat["Position"] = position * lim.Mpch
        lim.get_galaxy_indices("Position", "realspace_indices")
        indices = lim.cat["realspace_indices"]
        position = lim.cat["Position"].to_value(lim.Mpch)
        box = lim.box_size.to_value(lim.Mpch)[0]
    else:
        catalog = pytest.importorskip("simple_jax.catalog")
        indices = np.asarray(catalog.cell_indices(position, (64, 64, 64), (512.0, 512.0, 512.0)))
        box = 512.0
    expected = np.floor(position.astype(np.float64) / (box / 64)).astype(int) % 64
    np.testing.assert_array_equal(indices, expected)


@pytest.mark.parametrize("code", CODES)
def test_luminosity_draw(code):
    # 10^6 luminosities against N dn/dlog10L integrated over 0.1-dex bins
    # (luminosity_moments, from the config's table, not the code's).
    n_gal = 10**6

    def draw(seed=1):
        if code == "simple":
            lim = make_mock(n_gal, seed=seed)
            lim.assign_luminosity()
            return lim.cat["luminosity"].to_value(u.erg / u.s)
        catalog = pytest.importorskip("simple_jax.catalog")
        jax = pytest.importorskip("jax")
        unit = evaluate(CONFIG["luminosity_unit"]).to_value(u.erg / u.s)
        L_table, phi_table = np.loadtxt(CONFIG["luminosity_function"], delimiter=",",
                                        skiprows=1, unpack=True)
        cells = catalog.luminosity_cells(L_table * unit, phi_table, LMIN,
                                         evaluate(CONFIG["Lmax"]).to_value(u.erg / u.s))
        key = catalog.stage_key(seed, catalog.LUMINOSITY_STAGE)
        return np.asarray(catalog.draw_luminosity(key, n_gal, *cells))

    L = draw()
    assert L.min() >= LMIN and L.max() <= 1e10 * LMIN  # Lmax = inf means 1e10 Lmin

    edges = LMIN * 10 ** np.arange(0, 10.01, 0.1)
    counts = np.histogram(L, bins=edges)[0]
    n_bar = luminosity_moments(CONFIG)(edges[:-1], edges[1:])[0]
    expected = n_gal * n_bar / n_bar.sum()
    # bins expected to hold fewer than 10 galaxies are merged into the last one
    last = np.nonzero(expected >= 10)[0][-1]
    counts = np.append(counts[:last], counts[last:].sum())
    expected = np.append(expected[:last], expected[last:].sum())
    p = chi2.sf(np.sum((counts - expected) ** 2 / expected), len(counts) - 1)
    assert p > 1e-3, p

    # The place of each L within its 10^-3-dex cell is uniform, in the fainter
    # and the brighter half alike (KS tests). The chi^2 above cannot see
    # inside a cell; this catches e.g. the cell and offset drawn with one key.
    frac = (np.log10(L / LMIN) / 1e-3) % 1
    faint = L < np.median(L)
    for half in (frac[faint], frac[~faint]):
        assert kstest(half, "uniform").pvalue > 1e-3

    # the same seed gives the same luminosities, another seed others
    np.testing.assert_array_equal(draw(), L)
    assert not np.any(draw(seed=2) == L)


def test_luminosity_cells_zeros_and_finite_lmax():
    # A table dn/dL = L^-2 with zero rows, as log_interp1d sees them in SIMPLE:
    # the zeros are dropped and the power law is extrapolated, so the cell
    # probabilities are proportional to dn/dlog10 L = ln(10) L^-1. Lmax is finite.
    catalog = pytest.importorskip("simple_jax.catalog")
    jax = pytest.importorskip("jax")
    L_table = np.logspace(40, 44, 41)
    phi_table = np.where(L_table < 1e43, L_table**-2.0, 0.0)
    Lmin, Lmax = 1e41, 1e43
    centres, probability, width = catalog.luminosity_cells(L_table, phi_table, Lmin, Lmax)
    edges = np.log10(Lmin) + width * np.arange(len(centres) + 1)
    np.testing.assert_allclose(edges[[0, -1]], np.log10([Lmin, Lmax]), rtol=1e-14)
    expected = 10.0**-centres
    np.testing.assert_allclose(probability, expected / expected.sum(), rtol=1e-10)
    key = catalog.stage_key(1, catalog.LUMINOSITY_STAGE)  # a philox4x32 key, as the mock's
    L = np.asarray(catalog.draw_luminosity(key, 10**5, centres, probability, width))
    assert L.min() >= Lmin and L.max() <= Lmax
    # Lmax = inf: 10^4 cells of 10^-3 dex from Lmin to 10^10 Lmin, as SIMPLE's
    centres = catalog.luminosity_cells(L_table, phi_table, Lmin, np.inf)[0]
    np.testing.assert_allclose(centres, np.log10(Lmin) + (np.arange(10**4) + 0.5) * 1e-3,
                               rtol=1e-14)

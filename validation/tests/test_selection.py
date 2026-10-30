"""Tests of SIMPLE's selection function (apply_selection_function, SIMPLE
fb42ed3) on an injected catalog.

SIMPLE detects a galaxy if its flux S is above the flux limit S_lim, where
S_lim is one of

    a number          detected = S > S_lim
    a function of z   detected = S > S_lim(z), z the galaxy's cosmo_redshift;
                      a table of z and S_lim is interpolated linearly and
                      kept constant beyond its ends
    a 3D mesh         detected = S > S_lim[cell], the cell of the galaxy's
                      Position, or of its RSD_Position with RSD

With a 3D mesh and a selection_function table of flux ratios r and
detection probabilities p, a galaxy is instead detected with probability
p(S / S_lim[cell]), interpolated linearly in the table, 0 below it and 1
above it.

With limit_ngal instead of min_flux, SIMPLE derives the flux limit from a
target density n_lim of detected galaxies, with n(>L) = int_L phi(L') dL'
and L_lim(z) = 4 pi D_L(z)^2 S_lim:

    a number          a single S_lim, such that the mean of n(>L_lim(z))
                      over the slice redshifts is n_lim
    a function of z   S_lim(z) such that n(>L_lim(z)) = n_lim(z)

Each test sets the mock's catalog by hand, so the generator never runs, and
computes the expected values with numpy and astropy, not with SIMPLE's code.

The min_flux tests also run on the JAX port, simple_jax.selection, with
expected values computed in the same way (SIMPLE and JAX never run in the
same environment, see test_estimator.py): the same inputs for S_lim as a
number and as a table in z; for the 3D mesh, inputs drawn in the same way,
but in another order.
The JAX port takes each galaxy's cell indices as input, so it has a single
cell lookup. Its probabilistic selection draws from jax.random, so it agrees
with SIMPLE in distribution, not galaxy by galaxy. limit_ngal is not ported
yet.
"""
import astropy.units as u
import numpy as np
import pytest
from astropy.cosmology import Cosmology
from astropy.table import Table
from scipy.stats import chi2, norm

from validation.configs import load_config
from validation.intensity import evaluate, luminosity_moments

pytestmark = pytest.mark.fast

CONFIG = load_config("realspace_unsmoothed")  # 64^3 cells, 512 Mpc/h, z = 2.22
FLUX = u.erg / u.s / u.cm**2
LMIN = evaluate(CONFIG["Lmin"]).to_value(u.erg / u.s)


def make_mock(n_gal, seed=1, **config):
    """A LognormalIntensityMock from config 1, changed by config, with n_gal
    galaxies placed uniformly in the box (no velocities). Its catalog is set
    by hand, so lognormal_galaxies is not needed."""
    simple = pytest.importorskip("simple.simple")  # skips the test if SIMPLE is not installed
    lim = simple.LognormalIntensityMock(dict(CONFIG, seed_lognormal=seed, **config))
    box = lim.box_size.to_value(lim.Mpch)
    rng = np.random.default_rng(seed)
    lim.cat = {"Position": rng.uniform(0, box, size=(n_gal, 3)) * lim.Mpch,
               "Velocity": np.zeros((n_gal, 3)) * u.km / u.s,
               "RSD_redshift_factor": np.ones(n_gal)}
    return lim


def jax_selection():
    """simple_jax.selection; skips the test if JAX is not installed."""
    return pytest.importorskip("simple_jax.selection")


def cells(lim, position):
    """The cell of each galaxy, floor(x / cell length) mod 64 in each axis."""
    cell = lim.box_size.to_value(lim.Mpch) / 64
    return np.floor(lim.cat[position].to_value(lim.Mpch) / cell).astype(int) % 64


def n_above(L):
    """n(>L) in Mpc^-3 for L in erg/s, from the config's luminosity function."""
    return luminosity_moments(CONFIG)(L, np.inf)[0]


def L_lim(z, S_lim):
    """The luminosity 4 pi D_L(z)^2 S_lim in erg/s of a galaxy at the flux limit."""
    cosmo = Cosmology.read(CONFIG["cosmology"], format="ascii.ecsv")
    return 4 * np.pi * cosmo.luminosity_distance(z).to_value(u.cm) ** 2 * S_lim


def test_no_flux_limit():
    lim = make_mock(10)
    lim.cat["flux"] = np.ones(10) * FLUX
    lim.apply_selection_function()
    assert lim.cat["detected"].all()


@pytest.mark.parametrize("backend", ["simple", "jax"])
def test_flux_limit_number(backend):
    # random fluxes around S_lim, and one exactly at S_lim (not detected)
    S_lim = 2e-17
    S = np.append(np.random.default_rng(2).uniform(0, 2 * S_lim, 999), S_lim)
    if backend == "jax":
        detected = np.asarray(jax_selection().detected(S, S_lim))
    else:
        lim = make_mock(1000, min_flux=S_lim * FLUX)
        lim.cat["flux"] = S * FLUX
        lim.apply_selection_function()
        detected = lim.cat["detected"]
    np.testing.assert_array_equal(detected, S > S_lim)
    assert not detected[-1]


@pytest.mark.parametrize("backend", ["simple", "jax"])
def test_flux_limit_of_redshift(backend):
    # the table of config 3, at redshifts spread beyond both of its ends. The
    # last two galaxies sit exactly at the limit beyond the table's ends,
    # where the limit is the stored end value. Neither is detected. (At the
    # table's own redshifts, scipy's interp1d need not return the stored
    # value to the last bit, so no galaxy is placed there.)
    filename = load_config("realspace_paper_small_detected")["min_flux"]
    table = Table.read(filename, format="ascii.ecsv")
    z_table, S_table = np.asarray(table["redshift"]), table["min_flux"].quantity.to_value(FLUX)
    rng = np.random.default_rng(3)
    z = np.concatenate([rng.uniform(z_table[0] - 0.1, z_table[-1] + 0.1, 1000),
                        [z_table[0] - 0.05, z_table[-1] + 0.05]])
    S_lim = np.interp(z, z_table, S_table)  # constant beyond the ends
    S = np.append(rng.uniform(0.5, 1.5, 1000) * S_lim[:1000], S_lim[1000:])
    if backend == "jax":
        selection = jax_selection()
        detected = np.asarray(selection.detected(S, selection.flux_limit_of_redshift(z, z_table, S_table)))
    else:
        lim = make_mock(1002, min_flux=filename)
        lim.cat["cosmo_redshift"] = z
        lim.cat["flux"] = S * FLUX
        lim.apply_selection_function()
        detected = lim.cat["detected"]
    np.testing.assert_array_equal(detected, S > S_lim)
    assert not detected[1000:].any()


# SIMPLE looks up each galaxy's cell from its Position, or from its
# RSD_Position with RSD, or uses the cell indices stored in the catalog if
# there are any; JAX takes the cell indices as input.
CELL_CASES = [("simple", RSD, use_indices) for RSD in (False, True) for use_indices in (False, True)]
CELL_CASES.append(("jax", False, True))
CELL_IDS = ["simple-real space-positions", "simple-real space-indices",
            "simple-RSD-positions", "simple-RSD-indices", "jax-indices"]


def mesh_mock(n_gal, mesh, RSD, use_indices, rng, **config):
    """A SIMPLE mock with the flux limit mesh and n_gal galaxies, and the cell
    of each galaxy that SIMPLE should look up. The RSD positions and the
    stored indices are random, independent of the real positions, so that
    a mix-up shows."""
    lim = make_mock(n_gal, min_flux=mesh * FLUX, RSD=RSD, **config)
    lim.cat["RSD_Position"] = rng.uniform(0, 1, size=(n_gal, 3)) * lim.box_size
    if use_indices:
        lim.cat["RSD_indices" if RSD else "realspace_indices"] = rng.integers(0, 64, size=(n_gal, 3))
        return lim, lim.cat["RSD_indices" if RSD else "realspace_indices"]
    return lim, cells(lim, "RSD_Position" if RSD else "Position")


@pytest.mark.parametrize("backend, RSD, use_indices", CELL_CASES, ids=CELL_IDS)
def test_flux_limit_mesh(backend, RSD, use_indices):
    # A random limit in each cell. The last galaxy sits exactly at its
    # cell's limit, so it is not detected.
    rng = np.random.default_rng(4)
    mesh = rng.uniform(0.5, 1.5, size=(64, 64, 64)) * 1e-17
    if backend == "jax":
        cell = rng.integers(0, 64, size=(1000, 3))
    else:
        lim, cell = mesh_mock(1000, mesh, RSD, use_indices, rng)
    ix, iy, iz = np.asarray(cell).T
    S = rng.uniform(0.5, 1.5, 1000) * 1e-17
    S[-1] = mesh[ix[-1], iy[-1], iz[-1]]
    if backend == "jax":
        selection = jax_selection()
        detected = np.asarray(selection.detected(S, selection.flux_limit_in_cell(mesh, cell)))
    else:
        lim.cat["flux"] = S * FLUX
        lim.apply_selection_function()
        detected = lim.cat["detected"]
    np.testing.assert_array_equal(detected, S > mesh[ix, iy, iz])
    assert not detected[-1]


@pytest.mark.parametrize("backend, RSD, use_indices", CELL_CASES, ids=CELL_IDS)
def test_probabilistic_selection(tmp_path, backend, RSD, use_indices):
    # 10^5 galaxies with flux ratios r = S / S_lim[cell] uniform in [0, 3],
    # binned in r. The table p(r) runs from p = 0.1 at r = 0.5 to 0.9 at
    # r = 2, so SIMPLE's p = 0 below and p = 1 above the table differ from
    # its end values. With p_i = p(r_i), the detected count in a bin has mean
    # sum p_i and variance sum p_i (1 - p_i). For SIMPLE, all of its cell
    # lookups are tested, as in test_flux_limit_mesh: this branch has its own.
    r_table, p_table = [0.5, 1.0, 1.5, 2.0], [0.1, 0.3, 0.6, 0.9]
    table = tmp_path / "selection_function.csv"
    table.write_text("flux_ratio,p\n" + "".join(f"{r},{p}\n" for r, p in zip(r_table, p_table)))
    n_gal = 10**5
    rng = np.random.default_rng(5)
    mesh = rng.uniform(0.5, 1.5, size=(64, 64, 64)) * 1e-17
    if backend == "jax":
        cell = rng.integers(0, 64, size=(n_gal, 3))
    else:
        lim, cell = mesh_mock(n_gal, mesh, RSD, use_indices, rng, selection_function=str(table))
    ix, iy, iz = np.asarray(cell).T
    r = rng.uniform(0, 3, n_gal)
    S = r * mesh[ix, iy, iz]
    if backend == "jax":
        selection = jax_selection()
        import jax  # installed, since simple_jax.selection imported
        flux_ratio = S / selection.flux_limit_in_cell(mesh, cell)
        detected = np.asarray(selection.detected_probabilistic(jax.random.PRNGKey(5), flux_ratio,
                                                               r_table, p_table))
        # another key gives other detections, so the draw depends on the key
        other = selection.detected_probabilistic(jax.random.PRNGKey(6), flux_ratio, r_table, p_table)
        assert (np.asarray(other) != detected).any()
    else:
        lim.cat["flux"] = S * FLUX
        np.random.seed(5)  # SIMPLE draws the detections from numpy's global random state
        lim.apply_selection_function()
        detected = lim.cat["detected"]

    assert not detected[r < 0.5].any() and detected[r > 2].all()
    p = np.interp(r, r_table, p_table)
    bins = np.digitize(r, np.arange(0.5, 2.01, 0.25))  # bins 1 to 6 are in the table
    inside = (bins >= 1) & (bins <= 6)
    count, mean, var = (np.bincount(bins[inside], weights=w[inside])[1:]
                        for w in (detected, p, p * (1 - p)))
    p_value = chi2.sf(np.sum((count - mean) ** 2 / var), len(count))
    assert p_value > 1e-3, (count, mean)


def test_limit_ngal_number():
    # The derived S_lim gives the target density on average over the 64 slice
    # redshifts, to 4.4e-4 for targets of 0.01 to 0.5 times n(>Lmin)
    # (measured). For realspace_limit_ngal (target 0.48 n(>Lmin)) the offset
    # is 3.3e-4: 2.4e-4 from SIMPLE's trapezoid integral of phi(L) on 1000
    # log-spaced L from L_lim(z) to Lmax and 9e-5 from its linear
    # interpolation of n between 20 trial limits (simple-jax #42).
    # A target of 0.1 n(>Lmin) is tested to 2e-3.
    n_lim = 0.1 * n_above(LMIN)
    n_gal = 10**6
    lim = make_mock(n_gal, limit_ngal=n_lim / u.Mpc**3)
    lim.assign_redshift_along_axis()
    lim.assign_luminosity()
    lim.assign_flux()
    lim.apply_selection_function()
    S_lim = lim.min_flux.to_value(FLUX)
    np.testing.assert_allclose(n_above(L_lim(lim.redshift_mesh_axis, S_lim)).mean(), n_lim, rtol=2e-3)
    np.testing.assert_array_equal(lim.cat["detected"], lim.cat["flux"].to_value(FLUX) > S_lim)

    # The detected galaxies, with luminosities drawn from phi: a fraction
    # f = n_lim / n(>Lmin) of the galaxies is detected, to within the
    # binomial error sqrt(n_gal f (1 - f)).
    f = 0.1
    z_score = (lim.cat["detected"].sum() - n_gal * f) / np.sqrt(n_gal * f * (1 - f))
    assert 2 * norm.sf(abs(z_score)) > 1e-3, z_score


def test_limit_ngal_of_redshift(tmp_path):
    # A target density that falls linearly from 0.15 to 0.05 n(>Lmin) between
    # z = 1.8 and 2.7 (the box spans z = 1.94 to 2.51), as a table. At each
    # slice redshift, the derived S_lim(z) gives n(>L_lim(z)) = n_lim(z), to
    # 8.5e-4 for targets of 0.01 to 0.5 n(>Lmin) (measured; probably from
    # SIMPLE's linear interpolation of L between 1000 values of n(>L), not
    # checked). It is tested to 2e-3.
    n_all = n_above(LMIN)
    z_table = np.linspace(1.8, 2.7, 10)
    n_table = np.linspace(0.15, 0.05, 10) * n_all
    filename = str(tmp_path / "limit_ngal.ecsv")
    Table({"redshift": z_table, "limit_ngal": n_table / u.Mpc**3}).write(filename, format="ascii.ecsv")
    lim = make_mock(1000, limit_ngal=filename)
    lim.assign_redshift_along_axis()
    lim.cat["flux"] = np.random.default_rng(6).uniform(0.5, 5, 1000) * 1e-17 * FLUX
    lim.apply_selection_function()
    z = lim.redshift_mesh_axis
    S_lim = lim.min_flux(z).to_value(FLUX)
    np.testing.assert_allclose(n_above(L_lim(z, S_lim)), np.interp(z, z_table, n_table), rtol=2e-3)
    S_lim = lim.min_flux(lim.cat["cosmo_redshift"]).to_value(FLUX)
    np.testing.assert_array_equal(lim.cat["detected"], lim.cat["flux"].to_value(FLUX) > S_lim)

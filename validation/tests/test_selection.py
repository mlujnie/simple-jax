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
with SIMPLE in distribution, not galaxy by galaxy.

The limit_ngal tests run on both. The derived flux limits give the target
densities to 1e-6, with n(>L) from luminosity_moments, which integrates phi
on its own grid (SIMPLE's flux limit is exact to about 3e-8 since SIMPLE
#22). Each code also matches limit_ngal_numpy, a copy of SIMPLE's limit_ngal
algorithm in numpy, scipy and astropy, to 1e-10, which tests the port more
tightly still. The JAX port takes the slice redshifts and the box's
redshift range as inputs; the tests give it SIMPLE's (geometry).
"""
import astropy.units as u
import numpy as np
import pytest
from astropy.cosmology import Cosmology, z_at_value
from astropy.table import Table
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from scipy.stats import chi2, norm

from validation.configs import load_config
from validation.intensity import evaluate, luminosity_moments

pytestmark = pytest.mark.fast

CONFIG = load_config("realspace_unsmoothed")  # 64^3 cells, 512 Mpc/h, z = 2.22
FLUX = u.erg / u.s / u.cm**2
LMIN = evaluate(CONFIG["Lmin"]).to_value(u.erg / u.s)
COSMO = Cosmology.read(CONFIG["cosmology"], format="ascii.ecsv")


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
    return 4 * np.pi * COSMO.luminosity_distance(z).to_value(u.cm) ** 2 * S_lim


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
        key, other_key = (jax.random.key(s, impl="philox4x32") for s in [5, 6])  # the mock's generator
        detected = np.asarray(selection.detected_probabilistic(key, flux_ratio, r_table, p_table))
        # another key gives other detections, so the draw depends on the key
        other = selection.detected_probabilistic(other_key, flux_ratio, r_table, p_table)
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


# limit_ngal. Config 1's slices, and its luminosity function as SIMPLE reads it
LF_TABLE = Table.read(CONFIG["luminosity_function"], format="csv")
L_UNIT = evaluate(CONFIG["luminosity_unit"]).to_value(u.erg / u.s)
# targets: 0.1 n(>Lmin) as a number, and as a table in z falling linearly
# from 0.15 to 0.05 n(>Lmin) between z = 1.8 and 2.7 (the box spans z = 1.94
# to 2.51)
N_LIM_NUMBER = 0.1 * n_above(LMIN)
N_LIM_TABLE = (np.linspace(1.8, 2.7, 10), np.linspace(0.15, 0.05, 10) * n_above(LMIN))


def geometry():
    """The box's central redshift z_mid, SIMPLE's delta_redshift dz (the box
    spans z_mid - dz to z_mid + dz) and redshift_mesh_axis (the redshifts of
    the 64 slice centres), computed with astropy as SIMPLE does."""
    z_mid, L_box = CONFIG["redshift"], 512 / COSMO.h  # Mpc
    dzs = np.linspace(0.0, z_mid, 1000)
    widths = (COSMO.comoving_distance(z_mid + dzs) - COSMO.comoving_distance(z_mid - dzs)).to_value(u.Mpc)
    dz = float(interp1d(widths, dzs)(L_box))
    D = COSMO.comoving_distance(z_mid - dz) + L_box / 64 * (np.arange(64) + 0.5) * u.Mpc
    return z_mid, dz, z_at_value(COSMO.comoving_distance, D).value


def limit_ngal_jax(n_lim):
    """The flux limit from simple_jax.selection for the target n_lim: a number
    (n_lim a number), or the redshifts and S_lim of SIMPLE's table (n_lim a
    table (z, n))."""
    selection = jax_selection()
    import jax.numpy as jnp  # installed, since simple_jax.selection imported
    from simple_jax.cosmology import from_astropy
    from simple_jax.mean_intensity import luminosity_function_table
    Lmax = evaluate(CONFIG["Lmax"]).to_value(u.erg / u.s) / L_UNIT
    lf = luminosity_function_table(LF_TABLE["L"], LF_TABLE["dn/dL"], LMIN / L_UNIT, Lmax, L_UNIT)
    z_mid, dz, z_slices = geometry()
    if np.ndim(n_lim) == 0:
        return float(selection.flux_limit_for_mean_density(n_lim, z_slices, lf, from_astropy(COSMO, z_mid)))
    z_table, n_table = n_lim
    z, S_lim = selection.flux_limit_table_for_density(lambda z: jnp.interp(z, z_table, n_table),
                                                      z_mid, dz, lf, from_astropy(COSMO, z_mid))
    return np.asarray(z), np.asarray(S_lim)


def limit_ngal_simple(tmp_path, n_lim, flux=None, z=None):
    """As limit_ngal_jax, from SIMPLE, and the mock (with the fluxes flux and
    cosmological redshifts z, or 10 galaxies at the box centre)."""
    n_gal = 10 if flux is None else len(flux)
    if np.ndim(n_lim) == 0:
        target = n_lim / u.Mpc**3
    else:  # SIMPLE reads a table of z and n_lim from a file
        target = str(tmp_path / "limit_ngal.ecsv")
        Table({"redshift": n_lim[0], "limit_ngal": n_lim[1] / u.Mpc**3}).write(target, format="ascii.ecsv")
    lim = make_mock(n_gal, limit_ngal=target)
    lim.cat["flux"] = (np.full(n_gal, 1e-17) if flux is None else flux) * FLUX
    lim.cat["cosmo_redshift"] = np.full(n_gal, CONFIG["redshift"]) if z is None else z
    z_mid, dz, z_slices = geometry()  # the slices SIMPLE uses, which the JAX tests take
    np.testing.assert_allclose([lim.delta_redshift, *lim.redshift_mesh_axis], [dz, *z_slices], rtol=1e-12)
    lim.apply_selection_function()
    if np.ndim(n_lim) == 0:
        return lim.min_flux.to_value(FLUX), lim
    table = lim.min_flux_table
    return (np.asarray(table["redshift"]), table["min_flux"].quantity.to_value(FLUX)), lim


def limit_ngal_numpy(n_lim):
    """As limit_ngal_jax, with a copy of SIMPLE #22's limit_ngal branch of
    apply_selection_function in numpy, scipy and astropy."""
    keep = LF_TABLE["dn/dL"] > 0  # SIMPLE's log_interp1d, as in simple_jax.mean_intensity
    log_phi = interp1d(np.log10(LF_TABLE["L"][keep]), np.log10(LF_TABLE["dn/dL"][keep]),
                       fill_value="extrapolate")
    Lmin = LMIN / L_UNIT
    # config 1's Lmax = inf, which SIMPLE's __init__ sets to 1e10 Lmin
    Ls = np.logspace(np.log10(Lmin), np.log10(1e10 * Lmin), 100001)
    running = cumulative_trapezoid(10 ** log_phi(np.log10(Ls)), Ls, initial=0)
    log_Ls, n = np.log(Ls), running[-1] - running  # n(>L)
    z_mid, dz, z_slices = geometry()
    if np.ndim(n_lim) == 0:
        log_L_per_S = np.log(4 * np.pi * COSMO.luminosity_distance(z_slices).to_value(u.cm) ** 2 / L_UNIT)
        log_S = brentq(lambda log_S: np.mean(np.interp(log_S + log_L_per_S, log_Ls, n)) - n_lim,
                       log_Ls[0] - log_L_per_S.max(), log_Ls[-1] - log_L_per_S.min(), xtol=1e-12)
        return np.exp(log_S)
    z_table, n_table = n_lim
    z = np.linspace(z_mid - dz - 0.01, z_mid + dz + 0.1, 100)
    L = np.exp(np.interp(np.interp(z, z_table, n_table), n[::-1], log_Ls[::-1]))
    return z, L * L_UNIT / (4 * np.pi * COSMO.luminosity_distance(z).to_value(u.cm) ** 2)


@pytest.mark.parametrize("target", ["number 0.1", "number 0.9", "table in z"])
@pytest.mark.parametrize("backend", ["simple", "jax"])
def test_limit_ngal_matches_simple_algorithm(tmp_path, backend, target):
    # SIMPLE and JAX each match the numpy copy of SIMPLE's algorithm to 1e-10.
    # A number target of 0.9 n(>Lmin) puts the root near the lower end of the
    # search range (all galaxies detected in every slice), 0.1 n(>Lmin) far
    # from it.
    n_lim = {"number 0.1": N_LIM_NUMBER, "number 0.9": 0.9 * n_above(LMIN), "table in z": N_LIM_TABLE}[target]
    if backend == "jax":
        result = limit_ngal_jax(n_lim)
    else:
        result = limit_ngal_simple(tmp_path, n_lim)[0]
    np.testing.assert_allclose(result, limit_ngal_numpy(n_lim), rtol=1e-10)


@pytest.mark.parametrize("backend", ["simple", "jax"])
def test_limit_ngal_number(tmp_path, backend):
    # The derived S_lim gives the target density on average over the 64 slice
    # redshifts. SIMPLE's n(>L) (a trapezoid rule on 100001 luminosities) is
    # within 3e-8 of the exact integral for realspace_limit_ngal (measured in
    # SIMPLE #22 against n(>L) summed analytically over the power-law
    # intervals of the log-log interpolated table), and n_above here is a
    # finer integral of its own, so 1e-6 leaves room for both.
    n_lim, n_gal = N_LIM_NUMBER, 10**6
    if backend == "jax":
        S_lim = limit_ngal_jax(n_lim)
    else:
        lim = make_mock(n_gal, limit_ngal=n_lim / u.Mpc**3)
        lim.assign_redshift_along_axis()
        lim.assign_luminosity()
        lim.assign_flux()
        lim.apply_selection_function()
        S_lim = lim.min_flux.to_value(FLUX)
        np.testing.assert_array_equal(lim.cat["detected"], lim.cat["flux"].to_value(FLUX) > S_lim)

        # The detected galaxies, with luminosities drawn from phi by SIMPLE: a
        # fraction f = n_lim / n(>Lmin) of the galaxies is detected, to within
        # the binomial error sqrt(n_gal f (1 - f)).
        f = 0.1
        z_score = (lim.cat["detected"].sum() - n_gal * f) / np.sqrt(n_gal * f * (1 - f))
        assert 2 * norm.sf(abs(z_score)) > 1e-3, z_score
    z_slices = geometry()[2]
    np.testing.assert_allclose(n_above(L_lim(z_slices, S_lim)).mean(), n_lim, rtol=1e-6)


@pytest.mark.parametrize("backend", ["simple", "jax"])
def test_limit_ngal_of_redshift(tmp_path, backend):
    # At each slice redshift, the derived S_lim(z) gives n(>L_lim(z)) =
    # n_lim(z), to 1e-6 as in test_limit_ngal_number, apart from SIMPLE's
    # linear interpolation of S_lim between its 100 table redshifts (spaced
    # 7e-3 in z), which is not exact. On the table's redshifts it is tested
    # to 1e-6, at the slice redshifts to 5e-5 (measured: up to 1.3e-5, near
    # the nodes of the n_lim table, where n_lim(z) has kinks that the S_lim
    # table smooths over). Galaxies are detected if S > S_lim(z), with S_lim
    # interpolated linearly in the table.
    rng = np.random.default_rng(6)
    z_mid, dz, z_slices = geometry()
    z_gal = rng.uniform(z_mid - dz, z_mid + dz, 1000)
    S = rng.uniform(0.5, 5, 1000) * 1e-17
    if backend == "jax":
        selection = jax_selection()
        z_table, S_table = limit_ngal_jax(N_LIM_TABLE)
        S_lim_slices = np.asarray(selection.flux_limit_of_redshift(z_slices, z_table, S_table))
        S_lim = np.asarray(selection.flux_limit_of_redshift(z_gal, z_table, S_table))
        detected = np.asarray(selection.detected(S, S_lim))
    else:
        (z_table, S_table), lim = limit_ngal_simple(tmp_path, N_LIM_TABLE, flux=S, z=z_gal)
        S_lim_slices = lim.min_flux(z_slices).to_value(FLUX)
        S_lim = lim.min_flux(z_gal).to_value(FLUX)
        detected = lim.cat["detected"]
    np.testing.assert_allclose(n_above(L_lim(z_table, S_table)), np.interp(z_table, *N_LIM_TABLE), rtol=1e-6)
    np.testing.assert_allclose(n_above(L_lim(z_slices, S_lim_slices)), np.interp(z_slices, *N_LIM_TABLE),
                               rtol=5e-5)
    np.testing.assert_allclose(S_lim, np.interp(z_gal, z_table, S_table), rtol=1e-14)
    np.testing.assert_array_equal(detected, S > S_lim)


@pytest.mark.parametrize("target", ["number above", "number negative", "table in z above"])
@pytest.mark.parametrize("backend", ["simple", "jax"])
def test_limit_ngal_out_of_range(tmp_path, backend, target):
    # A target just above n(>Lmin), which no luminosity limit reaches, or a
    # negative number: SIMPLE raises a ValueError, and JAX returns NaN. (A
    # negative target in a table is clamped to Lmax by SIMPLE, so it is not
    # tested.) The table rises above n(>Lmin) inside the box.
    n_all = n_above(LMIN)
    n_lim = {"number above": 1.001 * n_all, "number negative": -0.1 * n_all,
             "table in z above": (N_LIM_TABLE[0], np.linspace(0.9, 1.1, 10) * n_all)}[target]
    if backend == "jax":
        S_lim = limit_ngal_jax(n_lim)
        assert np.isnan(S_lim if np.ndim(n_lim) == 0 else S_lim[1]).any()
    else:
        with pytest.raises(ValueError):
            limit_ngal_simple(tmp_path, n_lim)


def test_limit_ngal_jit():
    # the same flux limit when compiled with jax.jit (the luminosity function
    # and the slices fixed)
    jax = pytest.importorskip("jax")
    n_lim = N_LIM_NUMBER
    S_lim = limit_ngal_jax(n_lim)
    selection = jax_selection()
    from simple_jax.cosmology import from_astropy
    from simple_jax.mean_intensity import luminosity_function_table
    lf = luminosity_function_table(LF_TABLE["L"], LF_TABLE["dn/dL"], LMIN / L_UNIT, np.inf, L_UNIT)
    z_slices, cosmo = geometry()[2], from_astropy(COSMO, CONFIG["redshift"])
    jitted = jax.jit(lambda n: selection.flux_limit_for_mean_density(n, z_slices, lf, cosmo))
    np.testing.assert_allclose(jitted(n_lim), S_lim, rtol=1e-14)

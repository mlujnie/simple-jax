"""Tests of a flux limit whose luminosity limit L_lim = 4 pi D_L(z)^2 S_lim
lies outside [Lmin, Lmax], the luminosities the mock's galaxies have.

There the limit must act as Lmin (below it: every galaxy is detected) or as
Lmax (above it: none is). Before the fix, simple_jax.mean_intensity
integrated the luminosity function from L_lim also below Lmin, for a flux
limit that is a number or a function of z, so the galaxy map was divided by
a density of galaxies that the mock does not have (audit finding W3).

Setup of every test, that of the audit's script R4/llim.py: astropy's
Planck18, z = 2, a box of 128 Mpc/h with 32^3 cells, bias 1.5, no RSD, no
noise, no mask, no smoothing; a Schechter luminosity function
phi(L) = phi* (L/L*)^alpha exp(-L/L*) / L* with L* = 4.87e42 erg/s,
phi* = 3.37e-4 Mpc^-3 and alpha = -1.8, from Lmin = 2e41 erg/s; the Lyman
alpha line; the built-in input P(k) (n_s = 0.9645, ln(1e10 A_s) = 3.094).
At z = 2 a galaxy of Lmin has the flux 6.59e-18 erg/s/cm^2.
"""
import astropy.units as u
import numpy as np
import pytest
from astropy.cosmology import Planck18
from scipy.integrate import quad

pytestmark = pytest.mark.fast

FLUX = u.erg / u.s / u.cm**2
L_STAR, PHI_STAR, ALPHA = 4.87, 3.37e-4, -1.8  # L* in 1e42 erg/s, phi* in Mpc^-3
LMIN = 0.2  # in 1e42 erg/s
SEEDS = np.arange(1, 17)  # of the two tests that draw mocks


def schechter(L):
    """phi(L) in Mpc^-3 per 1e42 erg/s, L in 1e42 erg/s."""
    return PHI_STAR * (L / L_STAR)**ALPHA * np.exp(-L / L_STAR) / L_STAR


def both(selection):
    """galaxy_selection with the same selection for both maps."""
    return {"intensity": selection, "n_gal": selection}


def config(**change):
    """The input dictionary of the setup above, with `change`."""
    d = {"cosmology": Planck18, "n_s": 0.9645, "lnAs": 3.094, "redshift": 2.0,
         "box_size": np.array([128, 128, 128]) * u.Mpc / Planck18.h, "N_mesh": [32, 32, 32],
         "RSD": False, "bias": 1.5, "single_redshift": True,
         "luminosity_function": schechter, "luminosity_unit": 1e42 * u.erg / u.s,
         "Lmin": LMIN * 1e42 * u.erg / u.s, "lambda_restframe": 1215.67 * u.angstrom,
         "galaxy_selection": {"intensity": "all", "n_gal": "detected"},
         "run_pk": {"intensity": False, "n_gal": True, "cross": False},
         "kmin": 0.05, "kmax": 0.75, "nkbin": 7}
    d.update(change)
    return d


def make_mock(**change):
    """The IntensityMock of config(**change); skips without jax."""
    mock = pytest.importorskip("simple_jax.mock")
    return mock.IntensityMock(config(**change))


def expected_means(**change):
    """mean_intensity (erg/s/cm^2/Angstrom/arcsec^2) and n_bar of each slice
    ((h/Mpc)^3) that the mock of config(**change) divides its maps by."""
    mock = make_mock(**change)
    I_mean, n_bar = mock.I_mean(), mock.n_bar()
    return float(I_mean), np.asarray(n_bar)


def expected_n_bar(selection, **change):
    """expected_means' n_bar for the galaxy map of `selection`, with all
    galaxies in the intensity map (a mock whose intensity map has no
    galaxies is refused, see test_galaxy_selection_input.py)."""
    return expected_means(galaxy_selection={"intensity": "all", "n_gal": selection}, **change)[1]


def luminosity_density(selection, **change):
    """rho_L (erg/s/Mpc^3) of `selection` in each slice, which the expected
    mean intensity is proportional to, from the settings of the mock of
    config(**change): simple_jax.mean_intensity.luminosity_density as
    IntensityMock.I_mean calls it."""
    from simple_jax import mean_intensity
    mock = make_mock(**change)
    z = mock.slice_redshifts()
    return np.asarray(mean_intensity.luminosity_density(z, selection, mock.lf, mock.cosmo, mock.flux_limit(z)))


@pytest.mark.parametrize("min_flux", [1e-18, 1e-19])
def test_limit_below_Lmin_detects_all(min_flux):
    """A flux limit below the flux of Lmin (6.59e-18 erg/s/cm^2): the expected
    means are those without a flux limit. Before the fix n_bar of the
    detected galaxies was 2.36e-2 and 1.67e-1 Mpc^-3 for these two limits,
    against 4.37e-3 Mpc^-3 of all galaxies, and the mean intensity of the
    undetected ones was negative."""
    I_all, n_all = expected_means(galaxy_selection=both("all"))
    # the audit's number, in Mpc^-3; n_bar is in (h/Mpc)^3 = Mpc^-3 / h^3
    np.testing.assert_allclose(n_all * Planck18.h**3, 4.37e-3, rtol=1e-3)
    # detected: all galaxies. n_bar of all galaxies is integrated on 10^5
    # luminosities and n_bar of the detected ones on 10^4 (as in SIMPLE),
    # which differ by 2.5e-6 here; the intensity is integrated on 10^4 in both
    I_det, n_det = expected_means(min_flux=min_flux * FLUX, galaxy_selection=both("detected"))
    np.testing.assert_allclose(n_det, n_all, rtol=1e-5)
    np.testing.assert_allclose(I_det, I_all, rtol=1e-12)
    # undetected: none, so n_bar and the luminosity density are exactly 0 (the
    # mock with the undetected galaxies in the intensity map is refused)
    assert np.all(expected_n_bar("undetected", min_flux=min_flux * FLUX) == 0)
    assert np.all(luminosity_density("undetected", min_flux=min_flux * FLUX) == 0)


def test_limit_above_Lmax_detects_none():
    """A flux limit above the flux of Lmax = 1e44 erg/s (3.3e-15 erg/s/cm^2 at
    z = 2): no galaxy is detected, and the undetected ones are all galaxies.
    Before the fix the mean intensity and n_bar of the detected ones were
    negative (-4.7e-33 erg/s/cm^2/Angstrom/arcsec^2 and -1.7e-15 Mpc^-3)."""
    Lmax, limit = 1e44 * u.erg / u.s, 1e-14 * FLUX
    I_all, n_all = expected_means(Lmax=Lmax, galaxy_selection=both("all"))
    assert np.all(expected_n_bar("detected", Lmax=Lmax, min_flux=limit) == 0)
    assert np.all(luminosity_density("detected", Lmax=Lmax, min_flux=limit) == 0)
    I_undet, n_undet = expected_means(Lmax=Lmax, min_flux=limit, galaxy_selection=both("undetected"))
    np.testing.assert_allclose(n_undet, n_all, rtol=1e-5)  # 10^4 against 10^5 luminosities: 1.8e-7 here
    np.testing.assert_allclose(I_undet, I_all, rtol=1e-12)


@pytest.mark.parametrize("selection", ["detected", "undetected"])
@pytest.mark.parametrize("min_flux", [1e-19, 3e-17, 1e-14])
def test_number_and_mesh_agree(min_flux, selection):
    """The same flux limit as a number and as a mesh (the same in every cell)
    gives the same expected n_bar per slice, for a limit below the flux of
    Lmin, between those of Lmin and Lmax, and above that of Lmax = 1e44
    erg/s. The mesh integrates on 10^5 luminosities and interpolates, the
    number on 10^4: they differ by up to 1.8e-7 of n_bar of all galaxies.
    Before the fix only the mesh clipped L_lim, and for the limit below the
    flux of Lmin the two differed by 37 times n_bar of all galaxies; the
    other two limits passed before the fix too."""
    # all galaxies in the intensity map: one without galaxies is refused
    change = {"Lmax": 1e44 * u.erg / u.s, "galaxy_selection": {"intensity": "all", "n_gal": selection}}
    n_all = expected_means(Lmax=change["Lmax"], galaxy_selection=both("all"))[1]
    n_number = expected_means(min_flux=min_flux * FLUX, **change)[1]
    mesh_mock = make_mock(min_flux=np.full((32, 32, 32), min_flux) * FLUX, **change)
    n_mesh = np.asarray(mesh_mock.mesh_n_bar(mesh_mock.slice_redshifts()))  # what its n_bar() returns
    np.testing.assert_allclose(n_mesh, n_number, rtol=0, atol=1e-6 * n_all[0])


def test_galaxy_power_with_limit_below_Lmin():
    """Mocks with a flux limit below the flux of Lmin: the P0 of the galaxy
    map of the detected galaxies is that of the mock without a flux limit
    (same seed), and the mean P0 of 16 mocks (seeds 1 to 16, run_batch)
    agrees with the model. Before the fix the map was divided by a n_bar
    that was 38 times too large, and P0 was about 1500 (38^2) times too small.
    The n_gal map itself (a density, not divided by n_bar) is compared as a
    control: it was the same as without a flux limit before the fix too, so
    that only n_bar differed.

    The model's intensity P0 for the detected galaxies with this limit also
    equals that of all galaxies without a limit (its Poisson noise holds the
    integral of L^2 phi from L_lim; no noise, so P0 is signal plus Poisson
    noise). Before the fix its first bin was 2058.0 instead of 2198.4 (Mpc/h)^3.

    The model is simple_jax.model.Power_Spectrum_Model with lognormal_P=True
    (b^2 times the grid-lognormal spectrum of the built-in P(k), plus 1/n_bar).
    Tolerance 10 %: in the 7 bins the 16 mocks' mean differed from the model
    by at most 3.5 % (second bin), with standard errors of the mean of 4.7 %
    in the lowest bin and 1.0 to 2.0 % in the others (JAX 0.12.0.1, CPU)."""
    model = pytest.importorskip("simple_jax.model")
    limit = {"min_flux": 1e-19 * FLUX}
    mock, mock_all = make_mock(**limit), make_mock(galaxy_selection=both("all"))
    one, one_all = mock.simulate(1), mock_all.simulate(1)
    assert np.array_equal(one["n_gal_mesh"], one_all["n_gal_mesh"])  # a control: true before the fix too
    np.testing.assert_allclose(one["n_gal_P0"], one_all["n_gal_P0"], rtol=2e-5)  # n_bar differs by 2.5e-6, P0 by 4.9e-6
    P0_mocks = np.mean(np.asarray(mock.run_batch(SEEDS)["n_gal_P0"]), axis=0)
    P0_model = model.Power_Spectrum_Model(config(**limit), lognormal_P=True).get_model("n_gal")[1]
    np.testing.assert_allclose(P0_mocks, P0_model, rtol=0.1)
    # the model's intensity P0: detected with this limit against all without a limit
    intensity = {"run_pk": {"intensity": True, "n_gal": False, "cross": False}}
    P0_I, P0_I_all = [model.Power_Spectrum_Model(config(**change, **intensity), lognormal_P=True).get_model("intensity")[1]
                      for change in (dict(limit, galaxy_selection=both("detected")), {"galaxy_selection": both("all")})]
    np.testing.assert_allclose(P0_I, P0_I_all, rtol=1e-10)


def test_limit_crossing_Lmin_inside_the_box():
    """A flux limit as a function of z whose L_lim crosses Lmin in the middle
    of the box (z = 2), in a box with one redshift per slice:
    S_lim(z) = S_0 (1 + 5 (z - 2)), with S_0 the flux of a galaxy of Lmin at
    z = 2. On the near side L_lim < Lmin and every galaxy is detected; on
    the far side L_lim > Lmin.

    * The expected n_bar of the detected galaxies in each slice equals
      int phi(L) dL from max(L_lim, Lmin), integrated here with scipy's quad
      on the Schechter function and astropy's luminosity distance, to 1e-4
      (largest difference 2.5e-6). Before the fix it was up to 52 % too large
      on the near side.
    * The mean over 16 mocks (seeds 1 to 16) of the galaxy map in each slice
      agrees with it to 20 %: one slice holds about 920 galaxies when all are
      detected, and the 16 mocks' slice means differed from the expected
      ones by 3.6 % (rms over the slices, largest 7.0 %; JAX 0.12.0.1, CPU).
      This checks the expectation itself: the mock has the galaxies from
      Lmin on the near side, and no more.
    """
    S_0 = (LMIN * 1e42 * u.erg / u.s / (4 * np.pi * Planck18.luminosity_distance(2.0)**2)).to_value(FLUX)

    def S_lim(z):
        return S_0 * (1 + 5 * (z - 2)) * FLUX

    mock = make_mock(single_redshift=False, min_flux=S_lim)
    z = np.asarray(mock.slice_redshifts())
    n_bar = np.asarray(mock.n_bar())
    L_lim = (4 * np.pi * Planck18.luminosity_distance(z)**2 * S_lim(z)).to_value(1e42 * u.erg / u.s)
    assert np.sum(L_lim < LMIN) >= 10 and np.sum(L_lim > LMIN) >= 10  # the limit crosses Lmin inside the box
    # 1e10 Lmin is the Lmax the mock uses for Lmax = inf; the integrand is 0 long before
    expected = np.array([quad(schechter, max(L, LMIN), 1e10 * LMIN, points=[10 * L_STAR, 100 * L_STAR],
                              epsabs=0, epsrel=1e-10)[0] for L in L_lim])
    # the luminosity function is in 1/Mpc^3, n_bar in (h/Mpc)^3 = 1/Mpc^3 / h^3
    np.testing.assert_allclose(n_bar * Planck18.h**3, expected, rtol=1e-4)
    slice_means = np.mean(np.asarray(mock.run_batch(SEEDS)["n_gal_mesh"]), axis=(0, 2, 3))
    np.testing.assert_allclose(slice_means * Planck18.h**3, expected, rtol=0.2)

"""Tests of the smoothing of the intensity mesh on a fixed mesh: SIMPLE's and
the JAX port, simple_jax.smoothing.

SIMPLE smooths the painted intensity mesh I(x) by multiplying its Fourier
transform by a real transfer function D(k_par, k_perp) (paint_intensity_mesh
with aniso_filter_gaussian or aniso_filter, SIMPLE fb42ed3), where x is the
line of sight (LOS), k_par = k_x and k_perp^2 = k_y^2 + k_z^2:

    I~_smoothed(k) = D(k_par, k_perp) I~(k),  D = D_par(k_par) D_perp(k_perp),
    D_par  = exp(-k_par^2 s_par^2 / 2)       Gaussian spectral smoothing,
    D_par  = sinc(k_par s_par / 2)            top-hat spectral smoothing,
                                              sinc(y) = sin(y) / y,
    D_perp = exp(-k_perp^2 s_perp^2 / 2)      Gaussian angular smoothing,

as in Eqs. 18-20 of the SIMPLE paper (Lujan Niemeyer, Bernal & Komatsu
2023, ApJ 958, 4, Sect. 2.2). D_par = 1 or D_perp = 1 when that smoothing is
off. So, mode by mode, the power spectrum of the intensity is multiplied by
D^2, as in pk_3d_model's D_sq_par_of_k * D_sq_perp_of_k, and its cross
spectrum with the (never smoothed) galaxy map by D.

The smoothing lengths are comoving distances at the config's redshift z
(sigma_par and sigma_perp in SIMPLE). A wavelength interval dlambda in the
observed frame spans dz = dlambda / lambda_0 for a line at rest wavelength
lambda_0, since lambda = lambda_0 (1 + z), and a redshift interval dz spans
the comoving distance c dz / H(z); an angle sigma_beam spans the comoving
distance (1 + z) D_A(z) sigma_beam, with D_A the angular diameter distance:

    s_par = c dlambda / (lambda_0 H(z)),   s_perp = (1 + z) D_A(z) sigma_beam.

Each test paints the same fixed catalog without and with smoothing and
checks I~_smoothed = D I~ for every mode of the 64^3 FFT grid, which
includes the Nyquist planes and gives P_smoothed / P_unsmoothed = D^2.
Checking the complex amplitudes instead of only the power also checks the
sign of D, which matters for the cross spectrum and where the top-hat's sinc
is negative. The expected D is computed here with numpy and astropy, not
with SIMPLE, and pk_3d_model's D^2 is checked against it. A further test
checks that the galaxy mesh is not smoothed.

The JAX code has no painting step yet, so the JAX tests count the same
catalog's galaxies in each cell (nearest grid point) with numpy for the
unsmoothed mesh, smooth it with simple_jax.smoothing, with s_par and s_perp
from its own conversions, and run the same check against the same D.

Two further tests run on both codes. s_par for a line given in frequency
(nu_restframe and dnu) is checked against s_par for the same interval given
in wavelength: with dnu = c dlambda / lambda_obs^2 (lambda_obs = lambda_0 (1 + z)),
c dnu (1 + z)^2 / (nu_0 H(z)) = c dlambda / (lambda_0 H(z)). The angular top-hat
of SIMPLE's get_sky_background, D = 2 J_1(k_perp R) / (k_perp R) with R =
(1 + z) D_A(z) theta for a footprint of angle theta, is checked like the
smoothing above.

A last, JAX-only test checks the wave vectors and apply_filter on a small
mesh that is not cubic and has an odd last axis, as the paper grid has.

SIMPLE makes its meshes in single precision (float32). On these meshes
|I~_smoothed - D I~| is at most 1.5e-5 of the rms of |I~| (measured for each
case below), and 4.8e-5 for the sky-background top-hat, so the test uses
2e-4. Wrong filters give 0.7 or more: a Gaussian D without the 1/2, the LOS
on the wrong axis, the top-hat's |sinc| or a top-hat twice as wide.
Smoothing lengths too large by 0.1% give 1.9e-3 or more, and by 0.03% give
5.7e-4 or more; a top-hat radius R too large by 0.1% gives 3.0e-3. The JAX
code smooths in float32 too (step P16; in float64 before, it deviated by at
most 5.4e-14): at most 1.5e-5 for the cases below, 4.6e-6 for the top-hat
and 1.7e-7 on the small odd mesh, so it is tested to 2e-4 as SIMPLE.
"""
import astropy.constants as const
import astropy.units as u
import numpy as np
import pytest
from astropy.cosmology import Cosmology
from scipy.special import j1

from validation.configs import load_config

pytestmark = pytest.mark.fast

BOX = 512  # Mpc/h
CONFIG = dict(load_config("realspace_unsmoothed"),  # 64^3 cells, BOX, z = 2.22
              lambda_restframe=1215.67 * u.angstrom)  # Lyman alpha, as in the config
TOL = {"simple": 2e-4, "jax": 2e-4}  # of the rms of |I~|; both codes' meshes are float32

# Smoothing settings for each case. dlambda = 5.41 A and sigma_beam = 1.8076
# arcmin are config 3's (s_par = 4.0 and s_perp = 2.0 Mpc/h at z = 2.22). The
# top-hat is 5 times wider (s_par = 20 Mpc/h), so that its sinc crosses zero at
# k_par = 2 pi / s_par = 0.31 h/Mpc, below the Nyquist frequency k_N = 0.39 h/Mpc.
GAUSSIAN_SPECTRAL = dict(do_spectral_smooth=True, dlambda=5.41 * u.angstrom)
TOPHAT_SPECTRAL = dict(do_spectral_smooth=True, do_spectral_tophat_smooth=True,
                       dlambda=27.05 * u.angstrom)
ANGULAR = dict(do_angular_smooth=True, sigma_beam=1.8076 * u.arcmin)
CASES = {
    "gaussian spectral": GAUSSIAN_SPECTRAL,
    "top-hat spectral": TOPHAT_SPECTRAL,
    "angular": ANGULAR,
    "gaussian spectral and angular": dict(GAUSSIAN_SPECTRAL, **ANGULAR),  # as config 3
    "top-hat spectral and angular": dict(TOPHAT_SPECTRAL, **ANGULAR),
    # the top-hat filter function (aniso_filter) with no spectral smoothing
    "angular, top-hat flag on": dict(ANGULAR, do_spectral_tophat_smooth=True),
}
# Footprint of the sky-background top-hat: R = 20 Mpc/h at z = 2.22, so that
# 2 J_1(k_perp R) / (k_perp R) crosses zero at k_perp = 3.83 / R = 0.19 h/Mpc < k_N.
FOOTPRINT = 18.076 * u.arcmin


def cosmology():
    """The config's astropy cosmology, and h."""
    cosmo = Cosmology.read(CONFIG["cosmology"], format="ascii.ecsv")
    return cosmo, cosmo.h


def smoothing_lengths(case):
    """s_par and s_perp in Mpc/h, from the config with astropy (see above)."""
    config = dict(CONFIG, **CASES[case])
    cosmo, h = cosmology()
    z = config["redshift"]
    Mpch = u.Mpc / h
    s_par, s_perp = 0.0, 0.0
    if config["do_spectral_smooth"]:
        s_par = const.c * config["dlambda"] / (config["lambda_restframe"] * cosmo.H(z))
        s_par = s_par.to_value(Mpch)
    if config["do_angular_smooth"]:
        sigma_beam = config["sigma_beam"].to_value(u.rad)
        s_perp = ((1 + z) * cosmo.angular_diameter_distance(z) * sigma_beam).to_value(Mpch)
    return s_par, s_perp


def jax_smoothing():
    """simple_jax.smoothing; the test skips where JAX is not installed, but
    fails if smoothing.py itself cannot be imported."""
    pytest.importorskip("jax")
    from simple_jax import smoothing
    return smoothing


def jax_smoothing_lengths(case):
    """s_par and s_perp in Mpc/h, from simple_jax.smoothing's conversions."""
    smoothing = jax_smoothing()
    config = dict(CONFIG, **CASES[case])
    cosmo, h = cosmology()
    z = config["redshift"]
    H_z = cosmo.H(z).to_value(u.km / u.s / u.Mpc) / h  # km/s/(Mpc/h)
    D_A = cosmo.angular_diameter_distance(z).to_value(u.Mpc) * h  # Mpc/h
    s_par, s_perp = 0.0, 0.0
    if config["do_spectral_smooth"]:
        s_par = smoothing.sigma_par_wavelength(config["dlambda"].to_value(u.AA),
                                               config["lambda_restframe"].to_value(u.AA), H_z)
    if config["do_angular_smooth"]:
        s_perp = smoothing.sigma_perp(config["sigma_beam"].to_value(u.rad), z, D_A)
    return s_par, s_perp


def wavevectors():
    """k_par and k_perp in h/Mpc on numpy's rfftn grid of the config's mesh."""
    N = CONFIG["N_mesh"][0]
    cell = BOX / N  # Mpc/h
    k = 2 * np.pi * np.fft.fftfreq(N, d=cell)
    k_last = 2 * np.pi * np.fft.rfftfreq(N, d=cell)  # the halved last axis
    kx, ky, kz = np.meshgrid(k, k, k_last, indexing="ij")
    return np.abs(kx), np.sqrt(ky**2 + kz**2)


def expected_D(case, k_par, k_perp):
    """D(k_par, k_perp) of Eqs. 18-20 of the SIMPLE paper (see above)."""
    s_par, s_perp = smoothing_lengths(case)
    if CASES[case].get("do_spectral_tophat_smooth"):
        D_par = np.sinc(k_par * s_par / 2 / np.pi)  # numpy's sinc(y) is sin(pi y) / (pi y)
    else:
        D_par = np.exp(-k_par**2 * s_par**2 / 2)
    D_perp = np.exp(-k_perp**2 * s_perp**2 / 2)
    return D_par * D_perp


def positions(n_gal=10**6):
    """Positions in Mpc/h of n_gal galaxies placed uniformly in the box (seed 1)."""
    return np.random.default_rng(1).uniform(0, BOX, size=(n_gal, 3))


def simple_mock(settings):
    """SIMPLE's LognormalIntensityMock for CONFIG with the settings, and the
    fixed catalog: galaxies of 1e42 erg/s, all at the config's redshift. The
    redshift and luminosity only scale each galaxy's signal, which does not
    matter for a filter."""
    simple = pytest.importorskip("simple.simple")  # skips the test if SIMPLE is not installed
    lim = simple.LognormalIntensityMock(dict(CONFIG, **settings))
    assert np.allclose(lim.box_size.to_value(lim.Mpch), BOX)
    x = positions()
    lim.cat = {
        "Position": x * lim.Mpch,
        "cosmo_redshift": np.full(len(x), lim.redshift),
        "luminosity": np.full(len(x), 1e42) * u.erg / u.s,
    }
    return lim


def counts_mesh():
    """The number of galaxies of the fixed catalog in each cell, with numpy."""
    N = CONFIG["N_mesh"][0]
    return np.histogramdd(positions(), bins=N, range=[(0, BOX)] * 3)[0]


def painted_meshes(case, tracer="intensity"):
    """SIMPLE's mesh of the tracer for the fixed catalog, without and with
    the case's smoothing."""
    lim = simple_mock(CASES[case])
    # paint once with the smoothing switched off, then with the case's settings
    smoothing = (lim.do_spectral_smooth, lim.do_angular_smooth)
    lim.do_spectral_smooth = lim.do_angular_smooth = False
    unsmoothed = np.array(lim.paint_intensity_mesh(position="Position", tracer=tracer))
    lim.do_spectral_smooth, lim.do_angular_smooth = smoothing
    smoothed = np.array(lim.paint_intensity_mesh(position="Position", tracer=tracer))
    return unsmoothed, smoothed


def jax_meshes(case):
    """The counts mesh without and with the case's smoothing by simple_jax.smoothing."""
    smoothing = jax_smoothing()
    unsmoothed = counts_mesh()
    tophat = CASES[case].get("do_spectral_tophat_smooth", False)
    D_filter = smoothing.aniso_filter if tophat else smoothing.aniso_filter_gaussian
    k_par, k_perp = smoothing.wavevectors(unsmoothed.shape, (BOX,) * 3)
    D = D_filter(k_par, k_perp, *jax_smoothing_lengths(case))
    return unsmoothed, np.asarray(smoothing.apply_filter(unsmoothed, D))


def check_filter(unsmoothed, smoothed, D, tol):
    """|I~_smoothed - D I~| < tol times the rms of |I~| (k = 0 left out) for every mode."""
    I_k = np.fft.rfftn(unsmoothed)
    I_smoothed_k = np.fft.rfftn(smoothed)
    power = np.abs(I_k)**2
    power[0, 0, 0] = 0  # k = 0 holds the mean, not the fluctuations
    rms = np.sqrt(np.mean(power))
    assert np.max(np.abs(I_smoothed_k - D * I_k)) < tol * rms


@pytest.mark.parametrize("code", ["simple", "jax"])
@pytest.mark.parametrize("case", CASES)
def test_smoothing_transfer_function(case, code):
    """I~_smoothed = D I~ for every mode, so P_smoothed / P_unsmoothed = D^2."""
    unsmoothed, smoothed = painted_meshes(case) if code == "simple" else jax_meshes(case)
    check_filter(unsmoothed, smoothed, expected_D(case, *wavevectors()), TOL[code])


@pytest.mark.parametrize("code", ["simple", "jax"])
def test_sigma_par_frequency(code):
    """s_par for a frequency interval dnu equals s_par for the same interval
    in wavelength, dlambda = 5.41 A (see above)."""
    s_par = smoothing_lengths("gaussian spectral")[0]
    z = CONFIG["redshift"]
    lambda_0 = CONFIG["lambda_restframe"]
    nu_0 = (const.c / lambda_0).to(u.Hz)
    dnu = (const.c * GAUSSIAN_SPECTRAL["dlambda"] / (lambda_0 * (1 + z))**2).to(u.Hz)
    if code == "simple":
        simple = pytest.importorskip("simple.simple")
        config = {key: value for key, value in CONFIG.items() if key != "lambda_restframe"}
        lim = simple.LognormalIntensityMock(dict(config, do_spectral_smooth=True,
                                                 nu_restframe=nu_0, dnu=dnu))
        s_par_nu = lim.sigma_par().to_value(lim.Mpch)
    else:
        smoothing = jax_smoothing()
        cosmo, h = cosmology()
        H_z = cosmo.H(z).to_value(u.km / u.s / u.Mpc) / h  # km/s/(Mpc/h)
        s_par_nu = smoothing.sigma_par_frequency(dnu.value, nu_0.value, z, H_z)
    np.testing.assert_allclose(s_par_nu, s_par, rtol=1e-12)


@pytest.mark.parametrize("code", ["simple", "jax"])
def test_sky_background_tophat(code):
    """The angular top-hat of get_sky_background multiplies I~ by
    D = 2 J_1(k_perp R) / (k_perp R), R = (1 + z) D_A(z) theta (see above)."""
    cosmo, h = cosmology()
    z = CONFIG["redshift"]
    D_A = cosmo.angular_diameter_distance(z).to_value(u.Mpc) * h  # Mpc/h
    R = (1 + z) * D_A * FOOTPRINT.to_value(u.rad)
    if code == "simple":
        lim = simple_mock({})  # no smoothing
        unsmoothed = np.array(lim.paint_intensity_mesh(position="Position", tracer="intensity"))
        smoothed = np.array(lim.get_sky_background(FOOTPRINT))
    else:
        smoothing = jax_smoothing()
        import jax
        unsmoothed = counts_mesh()
        k_perp = smoothing.wavevectors(unsmoothed.shape, (BOX,) * 3)[1]
        R_jax = smoothing.sigma_perp(FOOTPRINT.to_value(u.rad), z, D_A)
        D = jax.jit(smoothing.angular_tophat_filter)(k_perp, R_jax)  # works under jit
        smoothed = np.asarray(smoothing.apply_filter(unsmoothed, D))
    x = wavevectors()[1] * R
    D = 2 * j1(x) / np.where(x > 0, x, 1.0)
    D[x == 0] = 1.0
    check_filter(unsmoothed, smoothed, D, TOL[code])


def test_galaxy_mesh_not_smoothed():
    """SIMPLE smooths only the intensity, so the galaxy mesh is unchanged and
    its cross spectrum with the intensity gets one factor D, not D^2."""
    unsmoothed, smoothed = painted_meshes("gaussian spectral and angular", tracer="n_gal")
    assert np.array_equal(smoothed, unsmoothed)


@pytest.mark.parametrize("case", CASES)
def test_pk_3d_model_damping(case, tmp_path):
    """pk_3d_model's D_sq_par_of_k * D_sq_perp_of_k, with its own s_par and
    s_perp, is the D^2 that the smoothing applies."""
    pk_3d_model = pytest.importorskip("simple.pk_3d_model")
    # the model reads a growth-rate table even without RSD; it is not used here
    np.savetxt(tmp_path / "fnu.txt", [[1e-5, 1.0], [10.0, 1.0]])
    config = dict(CONFIG, **CASES[case], out_dir=f"{tmp_path}/",
                  f_growth_filename=f"{tmp_path}/fnu.txt")
    model = pk_3d_model.Power_Spectrum_Model(config, out_filename=f"{tmp_path}/model.h5")
    k_par, k_perp = wavevectors()
    D_sq = model.D_sq_par_of_k(k_par, model.s_par) * model.D_sq_perp_of_k(k_perp, model.s_perp)
    np.testing.assert_allclose(D_sq, expected_D(case, k_par, k_perp)**2, rtol=1e-10, atol=1e-12)


def test_jax_non_cubic_odd_mesh():
    """wavevectors and apply_filter on an 8 x 6 x 5 mesh in a 40 x 30 x 50
    (Mpc/h)^3 box, against numpy's FFT frequencies, for a random field."""
    smoothing = jax_smoothing()
    N, box = (8, 6, 5), (40.0, 30.0, 50.0)
    kx, ky = [2 * np.pi * np.fft.fftfreq(n, d=l / n) for n, l in zip(N[:2], box[:2])]
    kz = 2 * np.pi * np.fft.rfftfreq(N[2], d=box[2] / N[2])
    kx, ky, kz = np.meshgrid(kx, ky, kz, indexing="ij")
    k_par, k_perp = [np.broadcast_to(k, kx.shape) for k in smoothing.wavevectors(N, box)]
    np.testing.assert_allclose(k_par, np.abs(kx), rtol=1e-14)
    np.testing.assert_allclose(k_perp, np.sqrt(ky**2 + kz**2), rtol=1e-14)
    field = np.random.default_rng(2).normal(size=N)
    D = np.exp(-(kx * 3.0)**2 / 2 - (ky**2 + kz**2) * 5.0**2 / 2)  # s_par = 3, s_perp = 5
    smoothed = np.asarray(smoothing.apply_filter(field, smoothing.aniso_filter_gaussian(
        *smoothing.wavevectors(N, box), 3.0, 5.0)))
    check_filter(field, smoothed, D, TOL["jax"])

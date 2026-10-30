"""Tests of SIMPLE's smoothing of the intensity mesh on a fixed mesh.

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

Not tested here: SIMPLE's s_par for a line given in frequency (nu_restframe
and dnu), which belongs to the nu_restframe config of TEST_PLAN.md.

SIMPLE makes its meshes in single precision (float32). On these meshes
|I~_smoothed - D I~| is at most 1.5e-5 of the rms of |I~| (measured for each
case below), so the test uses 2e-4. Wrong filters give 0.7 or more: a
Gaussian D without the 1/2, the LOS on the wrong axis, the top-hat's |sinc|
or a top-hat twice as wide. Smoothing lengths too large by 0.1% give 1.9e-3
or more, and by 0.03% give 5.7e-4 or more.
"""
import astropy.constants as const
import astropy.units as u
import numpy as np
import pytest
from astropy.cosmology import Cosmology

from validation.configs import load_config

pytestmark = pytest.mark.fast

BOX = 512  # Mpc/h
CONFIG = dict(load_config("realspace_unsmoothed"),  # 64^3 cells, BOX, z = 2.22
              lambda_restframe=1215.67 * u.angstrom)  # Lyman alpha, as in the config
TOL = 2e-4  # of the rms of |I~|; SIMPLE's meshes are float32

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


def smoothing_lengths(case):
    """s_par and s_perp in Mpc/h, from the config with astropy (see above)."""
    config = dict(CONFIG, **CASES[case])
    cosmo = Cosmology.read(config["cosmology"], format="ascii.ecsv")
    z = config["redshift"]
    Mpch = u.Mpc / cosmo.h
    s_par, s_perp = 0.0, 0.0
    if config["do_spectral_smooth"]:
        s_par = (const.c * config["dlambda"] / (config["lambda_restframe"] * cosmo.H(z))).to_value(Mpch)
    if config["do_angular_smooth"]:
        sigma_beam = config["sigma_beam"].to_value(u.rad)
        s_perp = ((1 + z) * cosmo.angular_diameter_distance(z) * sigma_beam).to_value(Mpch)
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


def painted_meshes(case, tracer="intensity", n_gal=10**6):
    """SIMPLE's mesh of the tracer for one fixed catalog, without and with
    the case's smoothing. n_gal galaxies of 1e42 erg/s are placed uniformly in the
    box (seed 1), all at the config's redshift: the redshift and luminosity
    only scale each galaxy's signal, which does not matter for a filter."""
    simple = pytest.importorskip("simple.simple")  # skips the test if SIMPLE is not installed
    lim = simple.LognormalIntensityMock(dict(CONFIG, **CASES[case]))
    box = lim.box_size.to_value(lim.Mpch)
    assert np.allclose(box, BOX)
    rng = np.random.default_rng(1)
    lim.cat = {
        "Position": rng.uniform(0, box, size=(n_gal, 3)) * lim.Mpch,
        "cosmo_redshift": np.full(n_gal, lim.redshift),
        "luminosity": np.full(n_gal, 1e42) * u.erg / u.s,
    }
    # paint once with the smoothing switched off, then with the case's settings
    smoothing = (lim.do_spectral_smooth, lim.do_angular_smooth)
    lim.do_spectral_smooth = lim.do_angular_smooth = False
    unsmoothed = np.array(lim.paint_intensity_mesh(position="Position", tracer=tracer))
    lim.do_spectral_smooth, lim.do_angular_smooth = smoothing
    smoothed = np.array(lim.paint_intensity_mesh(position="Position", tracer=tracer))
    return unsmoothed, smoothed


@pytest.mark.parametrize("case", CASES)
def test_smoothing_transfer_function(case):
    """I~_smoothed = D I~ for every mode, so P_smoothed / P_unsmoothed = D^2."""
    unsmoothed, smoothed = painted_meshes(case)
    I_k = np.fft.rfftn(unsmoothed)
    I_smoothed_k = np.fft.rfftn(smoothed)
    D = expected_D(case, *wavevectors())
    power = np.abs(I_k)**2
    power[0, 0, 0] = 0  # k = 0 holds the mean, not the fluctuations
    rms = np.sqrt(np.mean(power))
    assert np.max(np.abs(I_smoothed_k - D * I_k)) < TOL * rms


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

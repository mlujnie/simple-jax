"""Tests of SIMPLE's sky subtraction on a fixed mesh (SIMPLE 231f89c, PR #14, or later),
and of its JAX port, simple_jax.prepare.

The "sky_subtracted_intensity" and "sky_subtracted_cross" power spectra use
the intensity map minus an estimate of the sky background that the map itself
contributes (_get_prepared_intensity_mesh(sky_subtraction=True)). In order,
with m = I / I_mean the intensity mesh divided by its mean, n the pixel noise
divided by I_mean (0 if there is none), and W the observation mask (1 if
there is none):

    1. sky(x) = T[m + n](x)       get_sky_background(footprint_radius)
    2. f(x)   = m + n - sky       the noise is added after the subtraction,
                                  but it is also in the sky estimate
    3. f      = f - its mean in each slice along the LOS
    4. f      = W f

T is a top-hat average over a disk of comoving radius R perpendicular to the
line of sight (LOS, the x axis), R = (1 + z) D_A(z) theta for the footprint
radius theta at the box's central redshift z. In Fourier space T multiplies
by the Fourier transform of the disk divided by its area,

    D(k_perp) = (1 / (pi R^2)) int_0^R J_0(k_perp r) 2 pi r dr
              = 2 J_1(k_perp R) / (k_perp R),        D(0) = 1,

using d/dy [y J_1(y)] = y J_0(y), with k_perp^2 = k_y^2 + k_z^2. SIMPLE applies
this D to every mode of the periodic mesh (angular_tophat_filter; checked on
its own by test_smoothing.test_sky_background_tophat). This is Eqs. 22-23 of
the SIMPLE paper (Lujan Niemeyer, Bernal & Komatsu 2023, ApJ 958, 4, Sect. 2.3,
with s_f = R), and the factors below are its Eqs. 24-25: 1 - 2 D + D^2 for the
auto spectrum and 1 - D for the cross spectrum.

So steps 1-2 give f~ = (1 - D) (m~ + n~). Where k_perp = 0, 1 - D = 0, so
the sky subtraction itself removes every k_perp = 0 mode, which step 3 also
removes in the map without sky subtraction. Step 3 changes no other mode.
Without a mask, then, mode by mode

    I~_sub(k) = (1 - D(k_perp)) I~(k),   P_sub / P = (1 - 2 J_1(k_perp R) / (k_perp R))^2

for k_perp > 0, for the signal and the noise alike, and the cross spectrum
with the galaxy map gets one factor 1 - D. D < 0 where 3.83 < k_perp R < 7.02
(the first two zeros of J_1), and in every second lobe further on, so 1 - D > 1
there: those modes are amplified, by up to (1 + 0.132)^2 = 1.28 in P.

With a mask, step 4 comes after the subtraction, so the masked map is
W IFFT[(1 - D) f~], and P_sub is (1 - D)^2 P convolved with the window,
not a ratio mode by mode. The sky is estimated from the whole mesh,
including the cells outside the mask, and with one R for the whole box.

The tests check SIMPLE's prepared meshes, with and without sky subtraction,
against these formulas computed here with numpy, for every mode of a 64^3
mesh, with and without config 2's mask and with and without a fixed noise
mesh. The intensity mesh is a fixed random field m = 1 + 0.1 g (g standard
normal, seed 1), so that every mode has power. The noise is n = 0.05 g'
(seed 2). These are fixed inputs, not a realistic field; the steps above are
linear in m + n, so any field would do.

Two tests check pk_3d_model: its R (s_perp_sky) and D_sq_tophat_of_k are the
R and D^2 above, and its sky-subtracted models are its models without sky
subtraction times (1 - D)^2 (intensity) or 1 - D (cross). Up to SIMPLE
fb42ed3, the model used (1 - |D|)^2 and 1 - |D|, which differ from the
paper's Eqs. 24-25 where D < 0, and stopped with a KeyError; SIMPLE #14
fixed both, and the model's noise with sky subtraction (tested there).

The mesh tests run on SIMPLE and on simple_jax.prepare (its R from
simple_jax.cosmology; the mask read from config 2's file), each where it is
installed. SIMPLE's meshes are float32: |I~_SIMPLE - I~_expected| is at most
4.5e-5 of the rms of |I~| in these cases, so the test uses 2e-4, as
test_smoothing. An R too large by 0.1% gives 3.0e-3, and by 0.03% gives
9.1e-4. The JAX meshes are float32 too (step P16; as float64 they differed
by at most 1.7e-13) and differ by at most 5.7e-5, so the JAX test also uses
2e-4.
"""
import astropy.units as u
import h5py
import numpy as np
import pytest
from astropy.cosmology import Cosmology
from scipy.special import j1

from validation.configs import load_config

pytestmark = pytest.mark.fast

N, BOX = 64, 512  # cells per side, Mpc/h
# Footprint radius: R = 20 Mpc/h at z = 2.22, so that D < 0 from
# k_perp = 3.83 / R = 0.19 h/Mpc to 7.02 / R = 0.35 h/Mpc, below k_N = 0.39 h/Mpc.
FOOTPRINT = 18.076 * u.arcmin
TOL = {"simple": 2e-4, "jax": 2e-4}  # of the rms of |I~|; both codes' meshes are float32
# config 2 is config 1 (64^3 cells, 512 Mpc/h, z = 2.22) with a mask
CONFIGS = {False: "realspace_unsmoothed", True: "realspace_masked"}


def fixed_fields():
    """The intensity mesh m and the noise mesh n, both divided by I_mean."""
    m = 1 + 0.1 * np.random.default_rng(1).normal(size=(N, N, N))
    n = 0.05 * np.random.default_rng(2).normal(size=(N, N, N))
    return m, n


def tophat_D():
    """D(k_perp) = 2 J_1(k_perp R) / (k_perp R) on numpy's rfftn grid, and R in Mpc/h."""
    config = load_config(CONFIGS[False])
    cosmo = Cosmology.read(config["cosmology"], format="ascii.ecsv")
    z = config["redshift"]
    D_A = cosmo.angular_diameter_distance(z).to_value(u.Mpc) * cosmo.h  # Mpc/h
    R = (1 + z) * D_A * FOOTPRINT.to_value(u.rad)
    k = 2 * np.pi * np.fft.fftfreq(N, d=BOX / N)
    k_last = 2 * np.pi * np.fft.rfftfreq(N, d=BOX / N)  # the halved last axis
    ky, kz = np.meshgrid(k, k_last, indexing="ij")
    x = np.sqrt(ky**2 + kz**2)[None, :, :] * R * np.ones((N, 1, 1))  # same for every k_x
    D = 2 * j1(x) / np.where(x > 0, x, 1.0)
    D[x == 0] = 1.0
    return D, R


def jax_meshes(masked, noisy):
    """simple_jax.prepare's prepared intensity mesh in Fourier space without
    and with sky subtraction for the fixed fields, and the mask W (1 without a mask)."""
    prepare = pytest.importorskip("simple_jax.prepare")  # skips the test if JAX is not installed
    from simple_jax.cosmology import from_astropy
    config = load_config(CONFIGS[masked])
    cosmo = from_astropy(Cosmology.read(config["cosmology"], format="ascii.ecsv"), config["redshift"])
    R = prepare.sky_radius(config["redshift"], FOOTPRINT.to_value(u.rad), cosmo)
    W = np.ones((N, N, N))
    if masked:
        with h5py.File(config["obs_mask"], "r") as f:
            W = f["mask"][:]
    m, n = fixed_fields()
    I_mean = 3.7  # any mean intensity; the prepared mesh is in units of it
    args = (m * I_mean, I_mean, [BOX] * 3, n if noisy else None, W if masked else None)
    I = prepare.prepared_intensity(*args)
    I_sub = prepare.prepared_intensity(*args, sky_R=R)
    return np.fft.rfftn(np.asarray(I)), np.fft.rfftn(np.asarray(I_sub)), W


def meshes(code, masked, noisy):
    """SIMPLE's or simple_jax's prepared intensity mesh in Fourier space without
    and with sky subtraction for the fixed fields, and the mask W (1 without a mask)."""
    if code == "jax":
        return jax_meshes(masked, noisy)
    simple = pytest.importorskip("simple.simple")  # skips the test if SIMPLE is not installed
    lim = simple.LognormalIntensityMock(dict(load_config(CONFIGS[masked]),
                                             footprint_radius=FOOTPRINT))
    m, n = fixed_fields()
    lim.intensity_mesh = m * lim.mean_intensity
    lim.noise_mesh = n * lim.mean_intensity if noisy else None
    lim._get_prepared_intensity_mesh(sky_subtraction=False)
    lim._get_prepared_intensity_mesh(sky_subtraction=True)
    # pmesh's r2c divides by the number of cells; numpy's rfftn does not
    I_k = np.array(lim.prepared_intensity_mesh_ft) * N**3
    I_sub_k = np.array(lim.prepared_skysub_intensity_mesh_ft) * N**3
    W = np.ones((N, N, N)) if lim.obs_mask is None else np.asarray(lim.obs_mask, float)
    return I_k, I_sub_k, W


def check_modes(actual, expected, scale, tol):
    """|actual - expected| < tol times the rms of |scale| for every mode."""
    rms = np.sqrt(np.mean(np.abs(scale)**2))
    assert np.max(np.abs(actual - expected)) < tol * rms


@pytest.mark.parametrize("code", ["simple", "jax"])
@pytest.mark.parametrize("noisy", [False, True], ids=["no_noise", "noise"])
@pytest.mark.parametrize("masked", [False, True], ids=["no_mask", "mask"])
def test_sky_subtracted_mesh(masked, noisy, code):
    """Steps 1-4 above, for every mode: I~ without and I~_sub with sky subtraction."""
    I_k, I_sub_k, W = meshes(code, masked, noisy)
    m, n = fixed_fields()
    f = m + n if noisy else m
    D = tophat_D()[0]
    expected_I_k = np.fft.rfftn(W * (f - f.mean(axis=(1, 2))[:, None, None]))
    expected_I_sub_k = np.fft.rfftn(W * np.fft.irfftn((1 - D) * np.fft.rfftn(f), s=f.shape, axes=(0, 1, 2)))
    check_modes(I_k, expected_I_k, expected_I_k, TOL[code])
    check_modes(I_sub_k, expected_I_sub_k, expected_I_k, TOL[code])
    if not masked:
        # the transfer function itself: I~_sub = (1 - D) I~, so P_sub / P = (1 - D)^2
        check_modes(I_sub_k, (1 - D) * I_k, I_k, TOL[code])


def test_jax_sky_radius():
    """simple_jax.prepare's R (simple_jax.cosmology's distance) is astropy's."""
    prepare = pytest.importorskip("simple_jax.prepare")  # skips the test if JAX is not installed
    from simple_jax.cosmology import from_astropy
    config = load_config(CONFIGS[False])
    cosmo = from_astropy(Cosmology.read(config["cosmology"], format="ascii.ecsv"), config["redshift"])
    R = prepare.sky_radius(config["redshift"], FOOTPRINT.to_value(u.rad), cosmo)
    np.testing.assert_allclose(R, tophat_D()[1], rtol=1e-10)


def power_spectrum_model(tmp_path):
    """pk_3d_model's Power_Spectrum_Model for config 1 with the footprint."""
    pk_3d_model = pytest.importorskip("simple.pk_3d_model")
    # the model reads a growth-rate table even without RSD; it is not used here
    np.savetxt(tmp_path / "fnu.txt", [[1e-5, 1.0], [10.0, 1.0]])
    config = dict(load_config(CONFIGS[False]), footprint_radius=FOOTPRINT,
                  out_dir=f"{tmp_path}/", f_growth_filename=f"{tmp_path}/fnu.txt")
    model = pk_3d_model.Power_Spectrum_Model(config, out_filename=f"{tmp_path}/model.h5")
    model.get_kspec()  # the k grid (k_par, k_perp), rfftn layout
    return model


def test_pk_3d_model_tophat(tmp_path):
    """pk_3d_model's s_perp_sky is R, and its D_sq_tophat_of_k is D^2."""
    model = power_spectrum_model(tmp_path)
    D, R = tophat_D()
    np.testing.assert_allclose(model.s_perp_sky, R, rtol=1e-10)
    D_sq = model.D_sq_tophat_of_k(np.asarray(model.k_perp), model.s_perp_sky)
    np.testing.assert_allclose(D_sq, D**2, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("tracer, power", [("intensity", 2), ("cross", 1)])
def test_pk_3d_model_sky_subtraction(tracer, power, tmp_path):
    """Without a mask and noise, pk_3d_model's sky-subtracted 3D model is its
    model without sky subtraction times (1 - D)^2 (intensity) or 1 - D (cross),
    for every mode with k_perp > 0. Its window is then the mean per slice, which
    depends on x only and so mixes only k_par, while D depends only on k_perp."""
    model = power_spectrum_model(tmp_path)
    model.sigma_noise = 0 * model.mean_intensity  # no pixel noise
    model.do_model_shot_noise = True  # with a "modelled" Poisson noise of 0
    model.im_shot_noise_model = model.ngal_shot_noise_model = 0 * model.Mpch**3
    model.cross_shot_noise_model = 0 * model.Mpch**3
    get_model = getattr(model, f"get_{tracer}_model")
    P = np.asarray(get_model(return_3d=True)[0])
    P_sub = np.asarray(get_model(sky_subtraction=True, return_3d=True)[0])
    D = tophat_D()[0]
    observed = np.asarray(model.k_perp) > 0
    np.testing.assert_allclose(P_sub[observed], ((1 - D)**power * P)[observed],
                               rtol=1e-6, atol=1e-6 * np.max(np.abs(P)))

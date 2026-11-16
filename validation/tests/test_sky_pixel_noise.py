"""Tests of the pixel noise of the sky-subtracted intensity model
(simple_jax.pk_model.sky_subtracted_white_noise, used by intensity_noise with
sky subtraction) for a sigma that changes from cell to cell.

With sky subtraction the estimator makes d = W (n - T[n]) from the pixel
noise n(x) = sigma(x) e(x) (e white with variance 1; T the angular top-hat
average of the sky estimate; W the mask). Its expected power is an exact sum
over the cells. validation/expectation.py computes it with numpy
(sky_subtracted_white_noise; the derivation is in its docstring), the model
in JAX, from a single slice if the mask and sigma^2 are each a profile along
the line of sight times a pattern on the sky (pk_model.los_factors).

Setup of the tests: 32^3 cells in a (256 Mpc/h)^3 box (cells of 8 Mpc/h,
k_N = 0.39 h/Mpc), sky radius R = 20.9 Mpc/h, pure pixel noise (no signal, no
Poisson noise), a^2 = sigma^2 V_cell with sigma in units of the mean
intensity. This is the setup of the audit's reproduction script
(repro/R1/t1d_skynoise.py), with the same random masks and N_IFU map
(numpy default_rng(3)):

    masks   none; a sky mask (35 % of the 32^2 sky pixels masked, the same in
            every slice); a 3D mask (the sky mask times an independent 30 %
            of all cells masked); the sky mask times a profile along the
            line of sight (0.5 to 1.5, drawn per slice)
    sigma   1 / sqrt(N_IFU) with N_IFU = 1 to 4 drawn per sky pixel, the form
            of the SIMPLE paper's noise (Lujan Niemeyer, Bernal & Komatsu
            2023, ApJ 958, 4, Sect. 4, the equation for sigma_I_lambda(x),
            read in the arXiv source 2307.08475); that times a profile
            along the line of sight (0.5 to 1.5 per slice), as the paper's
            noise level changes with wavelength; 1 / sqrt(N_IFU) with
            N_IFU = 1 to 4 drawn per cell; the same sigma in every cell

1. test_exact_sum_limits (numpy only): the exact sum of expectation.py
   equals mean(a^2) (1 - D_sky)^2 without a mask (N_IFU sigma) and
   a^2 times (1 - D_sky)^2 convolved with the window for a uniform sigma (3D
   mask), in every mode to 1e-12 of the white level mean(W^2 a^2) (measured
   2e-14 and 3e-15).
2. test_exact_sum_against_noise_maps: the exact sum is the mean power of
   2000 noise maps through simple_jax.prepare.prepared_intensity (sky
   subtraction on) and simple_jax.power_spectrum, for the N_IFU sigma without
   a mask and with the 3D mask, in P0 of eight bins from k = 0 to 0.39 h/Mpc.
   Each bin must agree within 4.5 standard errors of the mean (for a correct
   code one bin in 150,000 fails; the seed is fixed, so the test does not
   flicker). Measured: at most 1.8 standard errors, the standard error being
   0.04 to 0.7 % of P0.
3. test_model_against_exact_sum: the model equals the exact sum in every
   mode to 1e-5 of the white level, and in P0 of the first four bins to 1e-5,
   for the six cases in its parameters; in the four without the 3D mask the
   model works from one slice. Measured (JAX 0.12.0.1, x86-64 CPU): at most
   6.4e-7 per mode and 1.0e-6 in P0 (the model's FFTs are float32).
   At simple-jax c48cfd5 (the model before this fix: (1 - D_sky)^2 convolved
   with W sigma) the five cases with an N_IFU sigma fail: P0 of the model
   is too high by a factor 30, 2.2, 1.2 and 1.05 in bins 1 to 4 without a
   mask (exact / model - 1 = -97, -56, -17, -4.3 %, as the audit measured
   with noise maps), by 14, 12, 7 and 2.5 % with the sky mask and by 6.2,
   5.6, 3.7 and 1.6 % with the 3D mask.
4. test_los_factors: los_factors reduces a mask and a noise that factorize to
   one slice, also any noise without a mask, and leaves them alone if one
   cell of either is changed.
"""
import numpy as np
import pytest

from validation import expectation

pytestmark = pytest.mark.fast

N, BOX, R = 32, 256.0, 20.9  # cells per side, Mpc/h, Mpc/h
V_CELL = (BOX / N)**3
KMIN, KMAX, NKBIN = 0.0, 0.39, 8


def masks_and_sigmas():
    """The masks W and the sigma meshes of the module docstring."""
    rng = np.random.default_rng(3)
    shape = (N, N, N)
    sky_mask = (rng.random((N, N)) > 0.35).astype(float)
    masks = {"no_mask": np.ones(shape), "sky_mask": np.broadcast_to(sky_mask, shape).copy(),
             "3d_mask": (rng.random(shape) > 0.3) * sky_mask}
    N_IFU = rng.integers(1, 5, (N, N))
    sigmas = {"N_IFU": np.broadcast_to(1 / np.sqrt(N_IFU), shape).copy(), "uniform": np.full(shape, 0.7)}
    masks["sky_mask_profile"] = masks["sky_mask"] * (0.5 + rng.random(N))[:, None, None]
    sigmas["N_IFU_profile"] = sigmas["N_IFU"] * (0.5 + rng.random(N))[:, None, None]
    sigmas["N_IFU_3d"] = 1 / np.sqrt(rng.integers(1, 5, shape))
    return masks, sigmas


def exact_sum(W, sigma):
    """The exact sum of validation/expectation.py and the white level."""
    a2 = sigma**2 * V_CELL
    return expectation.sky_subtracted_white_noise(W, a2, expectation.sky_tophat(BOX, N, R)), np.mean(W**2 * a2)


def P0(P):
    """P0 of P (rfft half grid) in the eight bins, with numpy."""
    k, mu, _ = expectation.k_grid(BOX, N)
    return expectation.bin_multipoles(P, k, mu, KMIN, KMAX, NKBIN)[1]


def test_exact_sum_limits():
    masks, sigmas = masks_and_sigmas()
    D_sky = expectation.sky_tophat(BOX, N, R)
    exact, white = exact_sum(masks["no_mask"], sigmas["N_IFU"])
    assert np.max(np.abs(exact - white * (1 - D_sky)**2)) / white < 1e-12
    W = masks["3d_mask"]
    exact, white = exact_sum(W, sigmas["uniform"])
    convolved = 0.7**2 * V_CELL * expectation.convolve_window((1 - D_sky)**2, W, W)
    assert np.max(np.abs(exact - convolved)) / white < 1e-12


@pytest.mark.parametrize("mask", ["no_mask", "3d_mask"])
def test_exact_sum_against_noise_maps(mask):
    jax = pytest.importorskip("jax")  # skips the test if JAX is not installed
    import jax.numpy as jnp
    from simple_jax import power_spectrum, prepare
    masks, sigmas = masks_and_sigmas()
    W, sigma = jnp.asarray(masks[mask], jnp.float32), jnp.asarray(sigmas["N_IFU"], jnp.float32)
    shape, box = (N, N, N), (BOX, BOX, BOX)
    k, mu, w = power_spectrum.k_grid(shape, box)

    def P0_of_map(key):
        noise = jax.random.normal(key, shape, jnp.float32) * sigma
        d = prepare.prepared_intensity(jnp.zeros(shape, jnp.float32), 1.0, box, noise, W, R)
        return power_spectrum.bin_multipoles(power_spectrum.power(d, None, box), k, mu, w, KMIN, KMAX, NKBIN)[1]

    P = np.asarray(jax.lax.map(jax.jit(P0_of_map), jax.random.split(jax.random.key(0), 2000)))
    error = np.std(P, axis=0, ddof=1) / np.sqrt(len(P))
    exact = P0(exact_sum(masks[mask], sigmas["N_IFU"])[0])
    assert np.max(np.abs(np.mean(P, axis=0) - exact) / error) < 4.5


@pytest.mark.parametrize("mask, sigma", [("no_mask", "N_IFU"), ("no_mask", "N_IFU_3d"), ("sky_mask", "N_IFU"),
                                         ("sky_mask_profile", "N_IFU_profile"), ("3d_mask", "N_IFU"),
                                         ("3d_mask", "uniform")])
def test_model_against_exact_sum(mask, sigma):
    pk_model = pytest.importorskip("simple_jax.pk_model")  # skips the test if JAX is not installed
    from simple_jax import power_spectrum, smoothing
    masks, sigmas = masks_and_sigmas()
    W, sigma = masks[mask], sigmas[sigma]
    k, _, _ = power_spectrum.k_grid((N, N, N), (BOX, BOX, BOX))
    _, k_perp = smoothing.wavevectors((N, N, N), (BOX, BOX, BOX))
    sky = pk_model.sky_subtraction_factor(k_perp, R)
    removed = pk_model.removed_modes("intensity", k, k_perp)
    # D = 1 and P_shot = 0: only the pixel noise
    model = np.asarray(pk_model.intensity_noise(1.0, sky, removed, W, np.zeros(N), sigma**2 * V_CELL))
    exact, white = exact_sum(W, sigma)
    assert model.shape == exact.shape
    assert np.max(np.abs(model - exact)) / white < 1e-5
    assert np.max(np.abs(P0(model)[:4] / P0(exact)[:4] - 1)) < 1e-5


def test_los_factors():
    pk_model = pytest.importorskip("simple_jax.pk_model")  # skips the test if JAX is not installed
    masks, sigmas = masks_and_sigmas()
    W, a2 = masks["sky_mask_profile"], sigmas["N_IFU_profile"]**2
    assert [x.shape for x in pk_model.los_factors(W, a2)] == [(1, N, N)] * 2
    # without a mask only the slice means of a2 enter, so any a2 is reduced
    assert [x.shape for x in pk_model.los_factors(masks["no_mask"], sigmas["N_IFU_3d"]**2)] == [(1, N, N)] * 2
    for changed in (0, 1):  # one cell of W, then of a2, times 1.001
        meshes = [W.copy(), a2.copy()]
        meshes[changed][3, np.nonzero(W[3])[0][0], np.nonzero(W[3])[1][0]] *= 1.001
        assert [x.shape for x in pk_model.los_factors(*meshes)] == [(N, N, N)] * 2
    # no noise: nothing to compute
    assert not np.any(pk_model.sky_subtracted_white_noise(np.ones((1, N, N // 2 + 1)), W, 0.0))

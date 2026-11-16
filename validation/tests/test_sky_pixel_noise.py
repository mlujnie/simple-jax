"""Tests of the pixel noise of the sky-subtracted intensity model
(simple_jax.pk_model.sky_subtracted_white_noise, used by intensity_noise with
sky subtraction) for a sigma that changes from cell to cell.

With sky subtraction the estimator makes d = W (n - T[n]) from the pixel
noise n(x) = sigma(x) e(x) (e white with variance 1; T the angular top-hat
average of the sky estimate; W the mask). Its expected power is an exact sum
over the cells. validation/expectation.py computes it with numpy
(sky_subtracted_white_noise; the derivation is in its docstring), the model
in JAX: without a sum where a closed form is exact (a mask or a sigma that is
the same in all cells of each slice), else from a single slice if the mask is
a profile along the line of sight times a pattern on the sky
(pk_model.los_factors), else from all slices.

Setup of the tests: 32^3 cells in a (256 Mpc/h)^3 box (cells of 8 Mpc/h,
k_N = 0.39 h/Mpc), sky radius R = 20.9 Mpc/h, pure pixel noise (no signal, no
Poisson noise), a^2 = sigma^2 V_cell with sigma in units of the mean
intensity. This is the setup of the audit's reproduction script
(repro/R1/t1d_skynoise.py), with the same random masks and N_IFU map
(numpy default_rng(3)):

    masks   none; a sky mask (35 % of the 32^2 sky pixels masked, the same in
            every slice); a 3D mask (the sky mask times an independent 30 %
            of all cells masked); the sky mask times a profile along the
            line of sight (0.5 to 1.5, drawn per slice); such a profile
            alone (the same weight in all cells of a slice)
    sigma   1 / sqrt(N_IFU) with N_IFU = 1 to 4 drawn per sky pixel, the form
            of the SIMPLE paper's noise (Lujan Niemeyer, Bernal & Komatsu
            2023, ApJ 958, 4, Sect. 4, the equation for sigma_I_lambda(x),
            read in the arXiv source 2307.08475); that times a profile
            along the line of sight (0.5 to 1.5 per slice), as the paper's
            noise level changes with wavelength; 1 / sqrt(N_IFU) with
            N_IFU = 1 to 4 drawn per cell, and that times a profile; a
            profile alone (the same sigma in all cells of a slice); the same
            sigma in every cell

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
   for the nine cases in its parameters. They take every path of the model:
   mean(W^2 a^2) (1 - D_sky)^2 without a mask and for the profile mask (any
   sigma); one slice for the sky mask, with and without a profile, and a
   sigma per sky pixel or per cell; all slices for the 3D mask with the
   N_IFU sigma; the convolution with the window W sigma for the 3D mask with
   a uniform sigma or a profile sigma. Measured (JAX 0.12.0.1, x86-64 CPU):
   at most 4.8e-7 per mode and 1.8e-7 in P0 (the model's FFTs are float32).
   At simple-jax c48cfd5 (the model before this fix: (1 - D_sky)^2 convolved
   with W sigma) the seven cases with an N_IFU sigma fail: P0 of the model
   is too high by a factor 30, 2.2, 1.2 and 1.05 in bins 1 to 4 without a
   mask (exact / model - 1 = -97, -56, -17, -4.3 %, as the audit measured
   with noise maps), by 14, 12, 7 and 2.5 % with the sky mask and by 6.2,
   5.6, 3.7 and 1.6 % with the 3D mask.
4. test_los_factors: los_factors reduces a mask that factorizes to one
   slice for any noise, also no mask, and keeps all slices if one cell of
   the mask is changed.
5. test_model_on_a_non_cubic_mesh: the model on 6 x 10 x 9 cells in a box of
   60 x 90 x 99 Mpc/h (sky radius 25 Mpc/h, N_IFU = 1 to 4 per cell), with a
   3D mask (all slices) and with a sky mask times a profile (one slice),
   against the estimator applied with numpy to a unit noise in each cell,
   to 1e-5 of the white level per mode (measured 2.5e-7 and 2.8e-7). The
   other tests are cubic and would not see the two sky axes swapped.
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
    profile = (0.5 + rng.random(N))[:, None, None]
    masks["los_profile"] = profile * np.ones(shape)
    sigmas["N_IFU_3d_profile"] = sigmas["N_IFU_3d"] * profile
    sigmas["profile"] = profile * np.ones(shape)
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
                                         ("sky_mask_profile", "N_IFU_profile"),
                                         ("sky_mask_profile", "N_IFU_3d_profile"),
                                         ("los_profile", "N_IFU_3d_profile"), ("3d_mask", "N_IFU"),
                                         ("3d_mask", "uniform"), ("3d_mask", "profile")])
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
    W, a2 = masks["sky_mask_profile"], sigmas["N_IFU_3d_profile"]**2
    # a mask that factorizes is reduced to one slice for any a2, also no mask
    assert [x.shape for x in pk_model.los_factors(W, a2)] == [(1, N, N)] * 2
    assert [x.shape for x in pk_model.los_factors(masks["no_mask"], a2)] == [(1, N, N)] * 2
    # one cell of W times 1.001: all slices are kept
    W = W.copy()
    W[3, np.nonzero(W[3])[0][0], np.nonzero(W[3])[1][0]] *= 1.001
    assert [x.shape for x in pk_model.los_factors(W, a2)] == [(N, N, N)] * 2
    # no noise: no power
    assert not np.any(pk_model.sky_subtracted_white_noise(np.ones((1, N, N // 2 + 1)), W, 0.0))


@pytest.mark.parametrize("case", ["3d_mask", "sky_mask_profile"])
def test_model_on_a_non_cubic_mesh(case):
    pk_model = pytest.importorskip("simple_jax.pk_model")  # skips the test if JAX is not installed
    from simple_jax import power_spectrum, smoothing
    shape, box, radius = (6, 10, 9), (60.0, 90.0, 99.0), 25.0  # cells, Mpc/h, Mpc/h
    rng = np.random.default_rng(5)
    sigma = 1 / np.sqrt(rng.integers(1, 5, shape))  # N_IFU = 1 to 4 per cell
    if case == "3d_mask":  # all slices are summed
        W = (rng.random(shape) > 0.3).astype(float)
    else:  # one slice is summed
        W = (rng.random(shape[1:]) > 0.35) * (0.5 + rng.random(shape[0]))[:, None, None]
    a2 = sigma**2 * np.prod(box) / np.prod(shape)
    # the expectation, with numpy alone: the estimator's map for a unit noise
    # in one cell y, W times (1 - T) of it, has the power V |d~|^2 / N_c^2;
    # the expected power is the sum over y of sigma^2(y) times that
    k_y = 2 * np.pi * np.fft.fftfreq(shape[1], box[1] / shape[1])[:, None]
    k_z = 2 * np.pi * np.fft.rfftfreq(shape[2], box[2] / shape[2])[None, :]
    x = np.sqrt(k_y**2 + k_z**2) * radius
    D_sky = np.where(x > 0, 2 * expectation.j1(x) / np.where(x > 0, x, 1.0), 1.0)
    exact = np.zeros((shape[0], shape[1], shape[2] // 2 + 1))
    for y in np.ndindex(shape):
        unit = np.zeros(shape)
        unit[y] = 1.0
        d = W * np.fft.irfftn(np.fft.rfftn(unit) * (1 - D_sky), s=shape, axes=(0, 1, 2))
        exact += sigma[y]**2 * np.abs(np.fft.rfftn(d))**2 * np.prod(box) / np.prod(shape)**2
    k, _, _ = power_spectrum.k_grid(shape, box)
    _, k_perp = smoothing.wavevectors(shape, box)
    sky = pk_model.sky_subtraction_factor(k_perp, radius)
    removed = pk_model.removed_modes("intensity", k, k_perp)
    model = np.asarray(pk_model.intensity_noise(1.0, sky, removed, W, np.zeros(shape[0]), a2))
    assert pk_model.los_factors(W, a2)[0].shape[0] == (shape[0] if case == "3d_mask" else 1)
    assert model.shape == exact.shape
    assert np.max(np.abs(model - exact)) / np.mean(W**2 * a2) < 1e-5

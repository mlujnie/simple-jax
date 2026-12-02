"""Tests of the pixel noise of the sky-subtracted intensity model
(simple_jax.pk_model.sky_subtracted_white_noise, used by intensity_noise with
sky subtraction) for a sigma that changes from cell to cell.

With sky subtraction the estimator makes d = W (n - T[n]) from the pixel
noise n(x) = sigma(x) e(x) (e white with variance 1; T the angular top-hat
average of the sky estimate; W the mask). Its expected power is an exact sum
over the cells. validation/expectation.py computes it with numpy
(sky_subtracted_white_noise; the derivation is in its docstring). The model
in JAX uses a closed form where one is exact (a mask or a sigma that is the
same in all cells of each slice), and otherwise the average power of random
noise maps through the same steps, which has a random error.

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
3. test_closed_forms_against_exact_sum: the model equals the exact sum in
   every mode to 1e-5 of the white level, and in P0 of the first four bins
   to 1e-5, where it uses a closed form: mean(W^2 a^2) (1 - D_sky)^2 without
   a mask (sigma per sky pixel, and per cell) and for the profile mask
   (sigma per cell times a profile); the convolution with the window
   W sigma for the 3D mask with a uniform sigma or a profile sigma. It is
   called with n_maps = 0, so a noise map in these cases would give nan.
   Measured (JAX 0.12.0.1, x86-64 CPU): at most 2.9e-7 per mode and 1.6e-7
   in P0 (the model's FFTs are float32).
4. test_noise_maps_against_exact_sum: where the model averages over noise
   maps (the sky mask with the N_IFU sigma; the sky mask times a profile
   with sigma per sky pixel or per cell, times a profile; the 3D mask with
   the N_IFU sigma), its mean over 32 seeds of 30 maps each equals the
   exact sum: in each of the 32 x 17 modes k_perp within 6 standard errors
   of the mean over the seeds (measured: at most 3.3, 4.3, 3.5 and 5.2 in
   the four cases; for the last one, 256 seeds give pulls with rms 1.01,
   mean -0.06 and at most 3.0, so the 5.2 is a fluctuation), the standard
   error being at most 2 % of the white level (measured 0.9 to 1.2 %); and
   in P0 of the first four bins to 0.5 % (measured at most 0.21 %). The
   seeds are fixed, so the test does not flicker.
   At simple-jax c48cfd5 (the model before this fix: (1 - D_sky)^2 convolved
   with W sigma) P0 of the model is too high by a factor 30, 2.2, 1.2 and
   1.05 in bins 1 to 4 for the N_IFU sigma without a mask
   (exact / model - 1 = -97, -56, -17, -4.3 %, as the audit measured with
   noise maps), by 14, 12, 7 and 2.5 % with the sky mask and by 6.2, 5.6,
   3.7 and 1.6 % with the 3D mask.
5. test_noise_maps_seed_and_number: the same seed gives the same model and
   another seed another one; the defaults are 100 maps and seed 0; the rms
   over the modes of model / exact - 1 falls by a factor 4 from 25 to 400
   maps (bound 3.2 to 5.0; measured 4.05) and is 1 / sqrt(n_maps n_x)
   times 0.8 to 1.5 (measured 0.98: 0.87 % for 400 maps of 32 slices);
   without noise the model is 0.
6. test_model_on_a_non_cubic_mesh: the model on 6 x 10 x 9 cells in a box of
   60 x 90 x 99 Mpc/h (sky radius 25 Mpc/h, N_IFU = 1 to 4 per cell), with a
   3D mask and with a sky mask times a profile, against the estimator
   applied with numpy to a unit noise in each cell: the mean over 32 seeds
   of 500 maps each agrees in every mode within 6 standard errors (measured
   2.5), which are at most 1 % of the white level (measured 0.5 %). The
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


def pixel_noise_model(pk_model, shape, box, radius, W, a2, **options):
    """The model's pixel noise of the sky-subtracted intensity on the rfft
    half grid (D = 1 and P_shot = 0: only the pixel noise)."""
    from simple_jax import power_spectrum, smoothing
    k, _, _ = power_spectrum.k_grid(shape, box)
    _, k_perp = smoothing.wavevectors(shape, box)
    sky = pk_model.sky_subtraction_factor(k_perp, radius)
    removed = pk_model.removed_modes("intensity", k, k_perp)
    return np.asarray(pk_model.intensity_noise(1.0, sky, removed, W, np.zeros(shape[0]), a2, **options))


def mean_over_seeds(pk_model, shape, box, radius, W, a2, n_seeds, n_maps):
    """Mean and standard error of the mean of the model over n_seeds seeds
    with n_maps noise maps each, for every mode k_perp (the model does not
    depend on k_par, so its first slice is taken)."""
    models = np.array([pixel_noise_model(pk_model, shape, box, radius, W, a2, n_maps=n_maps, seed=seed)[0]
                       for seed in range(n_seeds)])
    return np.mean(models, axis=0), np.std(models, axis=0, ddof=1) / np.sqrt(n_seeds)


@pytest.mark.parametrize("mask, sigma", [("no_mask", "N_IFU"), ("no_mask", "N_IFU_3d"),
                                         ("los_profile", "N_IFU_3d_profile"),
                                         ("3d_mask", "uniform"), ("3d_mask", "profile")])
def test_closed_forms_against_exact_sum(mask, sigma):
    pk_model = pytest.importorskip("simple_jax.pk_model")  # skips the test if JAX is not installed
    masks, sigmas = masks_and_sigmas()
    W, sigma = masks[mask], sigmas[sigma]
    # n_maps = 0: a closed form draws no noise map
    model = pixel_noise_model(pk_model, (N, N, N), (BOX, BOX, BOX), R, W, sigma**2 * V_CELL, n_maps=0)
    exact, white = exact_sum(W, sigma)
    assert model.shape == exact.shape
    assert np.max(np.abs(model - exact)) / white < 1e-5
    assert np.max(np.abs(P0(model)[:4] / P0(exact)[:4] - 1)) < 1e-5


@pytest.mark.parametrize("mask, sigma", [("sky_mask", "N_IFU"), ("sky_mask_profile", "N_IFU_profile"),
                                         ("sky_mask_profile", "N_IFU_3d_profile"), ("3d_mask", "N_IFU")])
def test_noise_maps_against_exact_sum(mask, sigma):
    pk_model = pytest.importorskip("simple_jax.pk_model")  # skips the test if JAX is not installed
    masks, sigmas = masks_and_sigmas()
    W, a2 = masks[mask], sigmas[sigma]**2 * V_CELL
    exact, white = exact_sum(W, sigmas[sigma])
    mean, error = mean_over_seeds(pk_model, (N, N, N), (BOX, BOX, BOX), R, W, a2, n_seeds=32, n_maps=30)
    # unbiased in every mode k_perp: within 6 standard errors, which are small
    pull = np.abs(mean - exact[0]) / error
    assert np.max(pull) < 6
    assert np.max(error) / white < 0.02
    # and in P0 of the first four bins, to 0.5 %
    assert np.max(np.abs(P0(np.broadcast_to(mean, exact.shape))[:4] / P0(exact)[:4] - 1)) < 5e-3


def test_noise_maps_seed_and_number():
    pk_model = pytest.importorskip("simple_jax.pk_model")  # skips the test if JAX is not installed
    masks, sigmas = masks_and_sigmas()
    W, a2 = masks["3d_mask"], sigmas["N_IFU"]**2 * V_CELL
    exact, white = exact_sum(W, sigmas["N_IFU"])

    def model(**options):
        return pixel_noise_model(pk_model, (N, N, N), (BOX, BOX, BOX), R, W, a2, **options)

    # the same seed gives the same model, another seed another one; the defaults are 100 maps and seed 0
    assert np.array_equal(model(n_maps=100, seed=0), model())
    assert not np.array_equal(model(seed=1), model())
    # the random error falls as 1 / sqrt(n_maps): rms over the modes of
    # (model - exact) / exact, 4 times smaller for 16 times the maps
    rms = [np.sqrt(np.mean((model(n_maps=n)[0, 1:] / exact[0, 1:] - 1)**2)) for n in (25, 400)]
    assert 3.2 < rms[0] / rms[1] < 5.0
    # about 1 / sqrt(n_maps n_x) each: 3.5 % and 0.9 % here
    assert 0.8 < rms[1] * np.sqrt(400 * N) < 1.5
    # no noise: no power
    assert not np.any(pk_model.sky_subtracted_white_noise(np.ones((1, N, N // 2 + 1)), W, 0.0))


@pytest.mark.parametrize("case", ["3d_mask", "sky_mask_profile"])
def test_model_on_a_non_cubic_mesh(case):
    pk_model = pytest.importorskip("simple_jax.pk_model")  # skips the test if JAX is not installed
    shape, box, radius = (6, 10, 9), (60.0, 90.0, 99.0), 25.0  # cells, Mpc/h, Mpc/h
    rng = np.random.default_rng(5)
    sigma = 1 / np.sqrt(rng.integers(1, 5, shape))  # N_IFU = 1 to 4 per cell
    if case == "3d_mask":
        W = (rng.random(shape) > 0.3).astype(float)
    else:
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
    assert np.allclose(exact, exact[:1], rtol=1e-10, atol=0)  # the same for every k_par
    mean, error = mean_over_seeds(pk_model, shape, box, radius, W, a2, n_seeds=32, n_maps=500)
    assert np.max(np.abs(mean - exact[0]) / error) < 6
    assert np.max(error) / np.mean(W**2 * a2) < 0.01

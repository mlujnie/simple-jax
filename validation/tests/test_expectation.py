"""Tests of the grid-lognormal expectation and of the binning in
validation/expectation.py."""
import numpy as np
import pytest
from scipy.special import iv
from scipy.stats import binned_statistic

from validation import expectation, stats

pytestmark = pytest.mark.fast


def test_linear_limit():
    # For a tiny P_G, exp(xi_G) - 1 = xi_G, so P_LN = P_G on every mode
    # but k = 0. This checks the normalization of both FFTs.
    L, n = 300.0, 16
    P_G = lambda k: 1e-8 * k**-1.5 * np.exp(-(k / 0.3) ** 2)
    P = expectation.grid_lognormal_pk(P_G, L, n)
    k = expectation.k_grid(L, n)[0]
    np.testing.assert_allclose(P[k > 0], P_G(k[k > 0]), rtol=1e-6)


def test_six_modes_against_bessel_series():
    # With P_G = P on the six modes |k| = k_f and 0 elsewhere,
    # xi_G(r) = a [cos(k_f x) + cos(k_f y) + cos(k_f z)] with a = 2 P / V.
    # exp(a cos t) = sum_l I_l(a) e^{ilt}, so on n cells per axis
    # P_LN(q) = V [c(q_x) c(q_y) c(q_z) - 1 if q = 0], where c(q) is the sum
    # of I_l(a) over all l = q mod n (Abramowitz & Stegun 9.6.34).
    L, n, a = 100.0, 8, 1.5
    V, k_f = L**3, 2 * np.pi / L
    P_G = lambda k: np.where(np.isclose(k, k_f), a * V / 2, 0.0)
    P = expectation.grid_lognormal_pk(P_G, L, n)

    l = np.arange(-40, 41)
    c = np.array([np.sum(iv(l[(l - q) % n == 0], a)) for q in range(n)])
    expected = c[:, None, None] * c[None, :, None] * c[None, None, : n // 2 + 1]
    expected[0, 0, 0] -= 1
    np.testing.assert_allclose(P, V * expected, rtol=1e-10, atol=1e-10 * V)


def test_binning_matches_simple():
    # k_grid and bin_multipoles reproduce SIMPLE's get_kspec and bin_scipy.
    tools = pytest.importorskip("simple.tools")
    tools_python = pytest.importorskip("simple.tools_python")
    L, n = 512.0, 32
    kspec, muspec = tools.get_kspec_cython(n, n, n, L, L, L)[:2]
    k, mu, k_perp = expectation.k_grid(L, n)
    np.testing.assert_allclose(k, kspec, rtol=1e-12)
    np.testing.assert_allclose(mu, muspec, rtol=1e-12, atol=1e-15)

    P = np.random.default_rng(1).uniform(size=k.shape)
    edges = np.linspace(0.02, 0.35, 13)
    weights = tools_python.half_grid_weights((n, n, n)).ravel()
    simple_bins = tools_python.bin_scipy(P.ravel(), edges, kspec.ravel(), muspec.ravel(), weights)
    ours = expectation.bin_multipoles(P, k, mu, 0.02, 0.35, 12)
    for a, b in zip(ours, simple_bins):
        np.testing.assert_allclose(a, b, rtol=1e-12)


@pytest.mark.parametrize("n", [16, 15])
def test_binning_is_a_full_grid_mean(n):
    # For an isotropic P, the full-grid mean of mu^2 over a bin is exactly
    # 1/3 by cubic symmetry, so P2 = 0. Plain half-grid means gave
    # P2/P0 = 0.35 in the first bin here. Also compare with plain means over
    # the full grid, for even and odd n. For n = 16 the bins go past
    # k_N = 0.098 h/Mpc, so they include the k_z = k_N plane.
    L = 512.0
    k, mu, k_perp = expectation.k_grid(L, n)
    P = np.where(k > 0, k, 1.0) ** -1.5
    k_mean, P0, P2 = expectation.bin_multipoles(P, k, mu, 0.01, 0.15, 8)
    np.testing.assert_allclose(P2 / P0, 0.0, atol=1e-12)

    k1 = 2 * np.pi * np.fft.fftfreq(n, d=L / n)
    k_full = np.sqrt(k1[:, None, None]**2 + k1[None, :, None]**2 + k1[None, None, :]**2)
    edges = np.linspace(0.01, 0.15, 9)
    def full_mean(values):
        return binned_statistic(k_full.ravel(), values.ravel(), bins=edges, statistic="mean")[0]
    np.testing.assert_allclose(k_mean, full_mean(k_full), rtol=1e-12)
    np.testing.assert_allclose(P0, full_mean(np.where(k_full > 0, k_full, 1.0) ** -1.5), rtol=1e-12)


def test_masked_fields_against_mocks():
    # Independent numpy mocks of the intensity and galaxy maps of a masked
    # config, on a small grid: a lognormal field normalized by its own
    # variance (as lognormal_galaxies does), Poisson galaxies spread evenly in
    # their cells, random luminosities, a strong trend K(x) of the intensity
    # per luminosity along the line of sight, and a mask that changes across
    # the slices. As in SIMPLE, the intensity map is divided by one mean for
    # the box, each slice's mean is subtracted, and then both maps are
    # multiplied by the mask. Their mean power spectra must match
    # expected_multipoles, with the k_perp = 0 modes removed before the
    # window, for the signal and for the Poisson noise.
    L, n, n_real = 256.0, 16, 2000
    V, h = L**3, L / n
    Vc = h**3
    P_G = lambda k: 5e5 * k * np.exp(-(k / 0.08) ** 2)  # sigma_G^2 = 0.52
    n_bar, s = 2e-3, 0.8                                # lognormal luminosities, <L> = exp(s^2/2)
    L1, L2 = np.exp(s**2 / 2), np.exp(2 * s**2)
    K = lambda x: (1 + 0.6 * x / L) ** -2.5
    bins = (0.02, 0.19, 8)
    rng = np.random.default_rng(0)
    # half of the sky columns observed, with weights from 0.5 to 1.5
    W = (rng.uniform(size=(n, n)) < 0.5) * rng.uniform(0.5, 1.5, size=(n, n))

    k, mu, k_perp = expectation.k_grid(L, n)
    P_G_grid = np.where(k > 0, P_G(np.where(k > 0, k, 1.0)), 0.0)
    I_bar = np.mean(K((np.arange(n) + 0.5) * h)) * n_bar * L1   # mean over the slice centres
    results = []
    for _ in range(n_real):
        G = np.fft.irfftn(np.fft.rfftn(rng.standard_normal((n, n, n))) * np.sqrt(P_G_grid * n**3 / V),
                          s=(n, n, n), axes=(0, 1, 2))
        counts = rng.poisson(n_bar * Vc * np.exp(G - np.mean(G**2) / 2))
        cell = np.repeat(np.arange(n**3), counts.ravel())
        x = (cell // n**2 + rng.uniform(size=cell.size)) * h   # x is axis 0
        lum = rng.lognormal(0.0, s, size=cell.size)
        F_I = np.bincount(cell, K(x) * lum / Vc, minlength=n**3).reshape(n, n, n) / I_bar
        F_I = (F_I - F_I.mean(axis=(1, 2))[:, None, None]) * W
        F_g = (counts / (n_bar * Vc) - 1) * W
        t_I, t_g = np.fft.rfftn(F_I) / n**3, np.fft.rfftn(F_g) / n**3
        P = [V * np.abs(t_I) ** 2, V * np.abs(t_g) ** 2, V * np.real(t_I * np.conj(t_g))]
        results.append(np.concatenate([expectation.bin_multipoles(p, k, mu, *bins)[1:] for p in P]).ravel())
    results = np.array(results)

    # weights along the line of sight: K averaged over each slice, times n_bar <L> / I_bar
    x_sub = (np.arange(n)[:, None] + (np.arange(64) + 0.5) / 64) * h
    w = (K(x_sub).mean(axis=1) * n_bar * L1 / I_bar)[:, None, None]
    shot_I = (np.mean(K(x_sub) ** 2, axis=1) * n_bar * L2 / I_bar**2)[:, None, None]
    P_LN, white = expectation.grid_lognormal_pk(P_G, L, n), np.ones_like(k)

    def expected(removed):
        # signal plus Poisson noise; the galaxy map loses only k = 0, and its noise nothing
        def E(P, removed, W1, W2=None):
            return np.ravel(expectation.expected_multipoles(P, L, *bins, removed, W1, W2)[1:])
        return np.concatenate([
            E(P_LN, removed, W * w) + E(white, removed, W * np.sqrt(shot_I)),
            E(P_LN, k == 0, W) + E(white, False, W) / n_bar,
            E(P_LN, removed, W * w, W) + E(white, removed, W * w / n_bar, W)])

    assert stats.hotelling(results, expected(k_perp == 0))[1] > stats.ALPHA
    # removing the k_perp = 0 modes after the window instead is rejected
    def removed_after(P, W1, W2=None):
        P = expectation.convolve_window(np.where(k == 0, 0.0, P), W1, W1 if W2 is None else W2)
        return np.ravel(expectation.bin_multipoles(np.where(k_perp == 0, 0.0, P), k, mu, *bins)[1:])
    after = expected(k_perp == 0)
    after[:16] = removed_after(P_LN, W * w) + removed_after(white, W * np.sqrt(shot_I))
    assert stats.hotelling(results[:, :16], after[:16])[1] < 1e-10
    # without the weights w, the expectation is rejected too
    w = np.mean(w)
    assert stats.hotelling(results, expected(k_perp == 0))[1] < 1e-10


def test_smoothed_noisy_intensity_against_mocks():
    # The same kind of numpy mocks for the parts that realspace_paper_small
    # adds: the intensity map is smoothed with a Gaussian along and across
    # the line of sight (multiplying its Fourier modes by D), then a pixel
    # noise is added whose sigma changes from cell to cell and is 0 off the
    # mask, then each slice's mean is subtracted and the maps are masked. The
    # galaxy map is not smoothed. The mean power spectra must match: the
    # signal and Poisson noise with D^2 (D for the cross) before the window,
    # and the pixel noise from slice_mean_white_noise. K changes only a
    # little along the line of sight, so that the expectation's approximation
    # (the smoothing applied before the weights w) is far below the mocks'
    # precision.
    L, n, n_real = 256.0, 16, 2000
    V, h = L**3, L / n
    Vc = h**3
    P_G = lambda k: 5e5 * k * np.exp(-(k / 0.08) ** 2)
    n_bar, s = 2e-3, 0.8
    L1, L2 = np.exp(s**2 / 2), np.exp(2 * s**2)
    K = lambda x: 1 + 0.1 * np.cos(2 * np.pi * x / L)
    s_par, s_perp = 12.0, 8.0
    bins = (0.02, 0.19, 8)
    rng = np.random.default_rng(1)
    W = (rng.uniform(size=(n, n)) < 0.5) * rng.uniform(0.5, 1.5, size=(n, n))
    # pixel noise: sigma grows along the line of sight and changes across it, 0 off the mask
    sigma = 1.5 * (1 + np.arange(n) / n)[:, None, None] * rng.uniform(0.5, 1.5, size=(n, n)) * (W > 0)

    k, mu, k_perp = expectation.k_grid(L, n)
    k1 = 2 * np.pi * np.fft.fftfreq(n, d=h)
    D_mock = np.exp(-(k1[:, None, None] ** 2 * s_par**2 + (k1[None, :, None] ** 2 + k1[None, None, : n // 2 + 1] ** 2) * s_perp**2) / 2)
    P_G_grid = np.where(k > 0, P_G(np.where(k > 0, k, 1.0)), 0.0)
    I_bar = np.mean(K((np.arange(n) + 0.5) * h)) * n_bar * L1
    results = []
    for _ in range(n_real):
        G = np.fft.irfftn(np.fft.rfftn(rng.standard_normal((n, n, n))) * np.sqrt(P_G_grid * n**3 / V),
                          s=(n, n, n), axes=(0, 1, 2))
        counts = rng.poisson(n_bar * Vc * np.exp(G - np.mean(G**2) / 2))
        cell = np.repeat(np.arange(n**3), counts.ravel())
        x = (cell // n**2 + rng.uniform(size=cell.size)) * h
        lum = rng.lognormal(0.0, s, size=cell.size)
        F_I = np.bincount(cell, K(x) * lum / Vc, minlength=n**3).reshape(n, n, n) / I_bar
        F_I = np.fft.irfftn(np.fft.rfftn(F_I) * D_mock, s=(n, n, n), axes=(0, 1, 2))   # smoothing
        F_I = F_I + sigma * rng.standard_normal((n, n, n))              # pixel noise
        F_I = (F_I - F_I.mean(axis=(1, 2))[:, None, None]) * W
        F_g = (counts / (n_bar * Vc) - 1) * W
        t_I, t_g = np.fft.rfftn(F_I) / n**3, np.fft.rfftn(F_g) / n**3
        P = [V * np.abs(t_I) ** 2, V * np.real(t_I * np.conj(t_g))]
        results.append(np.concatenate([expectation.bin_multipoles(p, k, mu, *bins)[1:] for p in P]).ravel())
    results = np.array(results)

    x_sub = (np.arange(n)[:, None] + (np.arange(64) + 0.5) / 64) * h
    w = (K(x_sub).mean(axis=1) * n_bar * L1 / I_bar)[:, None, None]
    shot_I = (np.mean(K(x_sub) ** 2, axis=1) * n_bar * L2 / I_bar**2)[:, None, None]
    P_LN = expectation.grid_lognormal_pk(P_G, L, n)
    D = expectation.gaussian_damping(L, n, s_par, s_perp)
    removed = k_perp == 0
    pixel = expectation.slice_mean_white_noise(W, sigma**2 * Vc, n)

    def E(P, W1, W2=None):
        return np.ravel(expectation.expected_multipoles(P, L, *bins, removed, W1, W2)[1:])

    def expected(pixel):
        return np.concatenate([
            E(P_LN * D**2, W * w) + E(D**2, W * np.sqrt(shot_I))
            + np.ravel(expectation.bin_multipoles(pixel, k, mu, *bins)[1:]),
            E(P_LN * D, W * w, W) + E(D, W * w / n_bar, W)])

    assert stats.hotelling(results, expected(pixel))[1] > stats.ALPHA
    # a pixel noise that is just white after the mask, mean(W^2 sigma^2) Vc
    # without the slice-mean correction, is rejected
    flat = np.where(removed, 0.0, np.mean(W**2 * sigma**2) * Vc)
    assert stats.hotelling(results[:, :16], expected(flat)[:16])[1] < 1e-10

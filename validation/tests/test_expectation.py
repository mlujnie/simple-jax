"""Tests of the grid-lognormal expectation and of the binning in
validation/expectation.py."""
import numpy as np
import pytest
from scipy.special import iv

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
    simple_bins = tools_python.bin_scipy(P.ravel(), edges, kspec.ravel(), muspec.ravel())
    ours = expectation.bin_multipoles(P, k, mu, 0.02, 0.35, 12)
    for a, b in zip(ours, simple_bins):
        np.testing.assert_allclose(a, b, rtol=1e-12)


def test_weighted_fields_against_mocks():
    # Independent numpy mocks of the intensity and galaxy maps of config 1,
    # on a small grid: a lognormal field, Poisson galaxies spread evenly in
    # their cells, random luminosities, and a strong trend K(x) of the
    # intensity per luminosity along the line of sight. The intensity map is
    # divided by one mean for the box and each slice's mean is subtracted,
    # as in SIMPLE. Their mean power spectra must match grid_lognormal_pk
    # with weights, and not the unweighted one.
    L, n, n_real = 256.0, 16, 2000
    V, h = L**3, L / n
    Vc = h**3
    P_G = lambda k: 5e5 * k * np.exp(-(k / 0.08) ** 2)  # sigma_G^2 = 0.52
    n_bar, s = 2e-3, 0.8                                # lognormal luminosities, <L> = exp(s^2/2)
    L1, L2 = np.exp(s**2 / 2), np.exp(2 * s**2)
    K = lambda x: (1 + 0.6 * x / L) ** -2.5
    bins = (0.02, 0.19, 8)

    k, mu, k_perp = expectation.k_grid(L, n)
    P_G_grid = np.where(k > 0, P_G(np.where(k > 0, k, 1.0)), 0.0)
    sigma2 = np.fft.irfftn(P_G_grid, s=(n, n, n))[0, 0, 0] * n**3 / V  # xi_G(0)
    I_bar = np.mean(K((np.arange(n) + 0.5) * h)) * n_bar * L1   # mean over the slice centres
    rng = np.random.default_rng(0)
    results = []
    for _ in range(n_real):
        G = np.fft.irfftn(np.fft.rfftn(rng.standard_normal((n, n, n))) * np.sqrt(P_G_grid * n**3 / V),
                          s=(n, n, n))
        counts = rng.poisson(n_bar * Vc * np.exp(G - sigma2 / 2))
        cell = np.repeat(np.arange(n**3), counts.ravel())
        x = (cell // n**2 + rng.uniform(size=cell.size)) * h   # x is axis 0
        lum = rng.lognormal(0.0, s, size=cell.size)
        F_I = np.bincount(cell, K(x) * lum / Vc, minlength=n**3).reshape(n, n, n) / I_bar
        F_I -= F_I.mean(axis=(1, 2))[:, None, None]
        F_g = counts / (n_bar * Vc) - 1
        t_I, t_g = np.fft.rfftn(F_I) / n**3, np.fft.rfftn(F_g) / n**3
        P_I = expectation.bin_multipoles(V * np.abs(t_I) ** 2, k, mu, *bins)
        P_X = expectation.bin_multipoles(V * np.real(t_I * np.conj(t_g)), k, mu, *bins)
        results.append(np.concatenate([P_I[1], P_I[2], P_X[1], P_X[2]]))
    results = np.array(results)

    # weights: K averaged over each slice, times n_bar <L> / I_bar
    x_sub = (np.arange(n)[:, None] + (np.arange(64) + 0.5) / 64) * h
    w = K(x_sub).mean(axis=1) * n_bar * L1 / I_bar
    shot_I = np.mean(K(x_sub) ** 2) * n_bar * L2 / I_bar**2
    shot_X = np.mean(w) / n_bar
    _, Wp0, Wp2 = expectation.bin_multipoles((k_perp > 0) * 1.0, k, mu, *bins)

    _, P0, P2 = expectation.expected_multipoles(P_G, L, n, *bins, True)
    X0, X2 = np.mean(w) * P0, np.mean(w) * P2  # the galaxy map has weight 1

    def expected(w_I):
        _, I0, I2 = expectation.expected_multipoles(P_G, L, n, *bins, True, w_I)
        return np.concatenate([I0 + shot_I * Wp0, I2 + shot_I * Wp2,
                               X0 + shot_X * Wp0, X2 + shot_X * Wp2])

    assert stats.hotelling(results, expected(w))[1] > stats.ALPHA
    # the unweighted expectation, mean(w)^2 P_LN for the intensity, is rejected
    naive = expected(np.full(n, np.mean(w)))
    assert stats.hotelling(results, naive)[1] < 1e-10

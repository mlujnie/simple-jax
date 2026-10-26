"""Tests of the grid-lognormal expectation and of the binning in
validation/expectation.py."""
import numpy as np
import pytest
from scipy.special import iv

from validation import expectation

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

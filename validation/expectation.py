"""Expected power spectrum of a lognormal_galaxies catalog, and SIMPLE's binning.

lognormal_galaxies draws a Gaussian field G with power spectrum P_G on an
n^3 grid, sets delta = exp(G - sigma^2/2) - 1 in each cell, and puts
Poisson(n_bar (1 + delta)) galaxies in each cell. In real space SIMPLE
paints them back onto the same grid. The expected power spectrum of the
painted field is then exactly (up to the generator using each realization's
own variance for sigma^2)

    P_LN(k) = V_c sum_r [exp(xi_G(r)) - 1] exp(-i k.r) + V / N_gal,
    xi_G(r) = (1/V) sum_{k' != 0} P_G(|k'|) exp(i k'.r),

where the sums run over the grid's cells r and Fourier modes k', V is the box
volume and V_c the cell volume. It is lower than b^2 P_in at high k because
the grid has no Gaussian modes above the Nyquist frequency. The derivation is
in the note "Grid-lognormal expectation: derivation and algorithm"; the
lognormal relation is from Coles & Jones (1991, MNRAS 248, 1), the generator
from Agrawal et al. (2017, JCAP 10, 003).

All k are in h/Mpc, lengths in Mpc/h and power spectra in (Mpc/h)^3. The
line of sight is the x axis, as in SIMPLE.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.stats import binned_statistic


def gaussian_power(k_G, P_G):
    """P_G(k) from the generator's table (<prefix>_pkG.dat), interpolated as
    lognormal_galaxies does: a natural cubic spline in linear k."""
    return CubicSpline(k_G, P_G, bc_type="natural")


def k_grid(box_size, n):
    """|k|, mu = |k_x| / |k| and k_perp on the rfft half grid of an n^3 grid,
    as in SIMPLE's get_kspec (mu = 0 at k = 0)."""
    k1 = 2 * np.pi * np.fft.fftfreq(n, d=box_size / n)
    kx, ky = k1[:, None, None], k1[None, :, None]
    kz = k1[None, None, : n // 2 + 1]
    k_perp = np.sqrt(ky**2 + kz**2) + 0 * kx  # broadcast to the full half grid
    k = np.sqrt(kx**2 + k_perp**2)
    mu = np.abs(kx) / np.where(k > 0, k, 1.0)
    return k, mu, k_perp


def grid_lognormal_pk(P_G, box_size, n, w=None):
    """Expected power spectrum of the lognormal density field on the n^3 grid,
    without shot noise, on the rfft half grid. P_G is a function of |k|.

    With weights w (one per slice along the line of sight), it is instead
    the expected power spectrum of the field w delta. Its correlation
    function is R(r_x) [exp(xi_G(r)) - 1], with
    R(r_x) = (1/n) sum_a w[a + r_x] w[a] (periodic, like the grid), so

        P(k) = V_c sum_r R(r_x) [exp(xi_G(r)) - 1] exp(-i k.r).

    This is the convolution with the window function in Eqs. 11 and 13 of
    Lujan Niemeyer, Bernal & Komatsu (2023, ApJ 958, 4), done in real space.
    It is not mean(w)^2 times P_LN, nor mean(w^2) times P_LN, because R(r_x)
    changes with r_x. The cross power spectrum of w delta with delta is
    exactly mean(w) P_LN.
    """
    V = box_size**3
    N_cells = n**3
    k = k_grid(box_size, n)[0]
    P_G_grid = np.where(k > 0, P_G(np.where(k > 0, k, 1.0)), 0.0)  # no k = 0 mode
    # xi_G(r) = (1/V) sum_k P_G e^{ik.r}; irfftn includes a factor 1/N_cells
    xi_G = np.fft.irfftn(P_G_grid, s=(n, n, n)) * (N_cells / V)
    xi = np.expm1(xi_G)
    if w is not None:
        # np.roll(w, -r)[a] = w[a + r]; axis 0 of xi is r_x
        R = np.array([np.mean(np.roll(w, -r) * w) for r in range(n)])
        xi = R[:, None, None] * xi
    # P_LN(k) = V_c sum_r [exp(xi_G) - 1] e^{-ik.r}, with V_c = V / N_cells
    return np.fft.rfftn(xi).real * (V / N_cells)


def bin_multipoles(P, k, mu, kmin, kmax, nkbin):
    """Monopole and quadrupole of P (on the rfft half grid) in nkbin bins
    from kmin to kmax, as SIMPLE's bin_scipy: plain means over the modes of
    the half grid whose |k| is in the bin. Returns the mean k, P0 and P2."""
    edges = np.linspace(kmin, kmax, nkbin + 1)
    k, P, mu = k.ravel(), P.ravel(), mu.ravel()

    def mean(values):
        return binned_statistic(k, values, bins=edges, statistic="mean")[0]

    L2 = (3 * mu**2 - 1) / 2
    return mean(k), mean(P), 5 * mean(P * L2)


def expected_multipoles(P_G, box_size, n, kmin, kmax, nkbin, remove_k_perp_0=False, w=None):
    """Expected monopole and quadrupole of a real-space lognormal_galaxies
    catalog painted on its own grid, without shot noise. Returns the mean k,
    P0 and P2 in SIMPLE's bins. w are weights along the line of sight, as in
    grid_lognormal_pk.

    The modes that SIMPLE's estimator removes are zero here too, and still
    count in the bin means: k = 0 for n_gal, and every mode with k_perp = 0
    for intensity and cross (remove_k_perp_0=True), because those subtract
    the mean of each slice along the line of sight.
    """
    P = grid_lognormal_pk(P_G, box_size, n, w)
    k, mu, k_perp = k_grid(box_size, n)
    P[k == 0] = 0.0
    if remove_k_perp_0:
        P[k_perp == 0] = 0.0
    return bin_multipoles(P, k, mu, kmin, kmax, nkbin)

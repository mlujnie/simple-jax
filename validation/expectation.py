"""Expected power spectrum of a lognormal_galaxies catalog, and SIMPLE's binning.

lognormal_galaxies draws a Gaussian field G with power spectrum P_G on a
grid of cubic cells, sets delta = exp(G - sigma^2/2) - 1 in each cell, and puts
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

The grid is given by box_size and n: each is one number for a cubic box of
n^3 cells, or three numbers (L_x, L_y, L_z) and (n_x, n_y, n_z) for a
non-cubic one (grid_of).
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import j1
from scipy.stats import binned_statistic


def gaussian_power(k_G, P_G):
    """P_G(k) from the generator's table (<prefix>_pkG.dat), interpolated as
    lognormal_galaxies does: a natural cubic spline in linear k."""
    return CubicSpline(k_G, P_G, bc_type="natural")


def grid_of(box_size, n):
    """The side lengths (L_x, L_y, L_z) as an array and the numbers of cells
    (n_x, n_y, n_z) as a tuple, from one number each (a cubic box of n^3
    cells) or three."""
    return np.ones(3) * box_size, tuple(int(m) for m in np.ones(3, dtype=int) * n)


def k_grid(box_size, n):
    """|k|, mu = |k_x| / |k| and k_perp on the rfft half grid of the grid,
    as in SIMPLE's get_kspec (mu = 0 at k = 0)."""
    box, shape = grid_of(box_size, n)
    kx, ky, kz = (2 * np.pi * np.fft.fftfreq(m, d=L / m) for L, m in zip(box, shape))
    kx, ky = kx[:, None, None], ky[None, :, None]
    kz = kz[None, None, : shape[2] // 2 + 1]
    k_perp = np.sqrt(ky**2 + kz**2) + 0 * kx  # broadcast to the full half grid
    k = np.sqrt(kx**2 + k_perp**2)
    mu = np.abs(kx) / np.where(k > 0, k, 1.0)
    return k, mu, k_perp


def grid_lognormal_pk(P_G, box_size, n):
    """Expected power spectrum of the lognormal density field on the grid,
    without shot noise, on the rfft half grid. P_G is a function of |k|."""
    box, shape = grid_of(box_size, n)
    V = np.prod(box)
    N_cells = np.prod(shape)
    k = k_grid(box_size, n)[0]
    P_G_grid = np.where(k > 0, P_G(np.where(k > 0, k, 1.0)), 0.0)  # no k = 0 mode
    # xi_G(r) = (1/V) sum_k P_G e^{ik.r}; irfftn includes a factor 1/N_cells
    xi_G = np.fft.irfftn(P_G_grid, s=shape, axes=(0, 1, 2)) * (N_cells / V)
    # P_LN(k) = V_c sum_r [exp(xi_G) - 1] e^{-ik.r}, with V_c = V / N_cells
    return np.fft.rfftn(np.expm1(xi_G)).real * (V / N_cells)


def convolve_window(P, W1, W2, n=None):
    """P (on the rfft half grid) convolved with the windows W1 and W2
    (real-space arrays that broadcast to the grid of n cells; by default the
    cubic grid with as many cells along each axis as P has along x):

        P_W(k) = sum_q P(q) W1(k - q) W2(k - q)^*,  W(k) = (1/N) sum_x W(x) e^{-ik.x}.

    If a field g has the power spectrum P, this is the expected cross power
    spectrum of the fields W1 g and W2 g (Eqs. 11 and 13 of Lujan Niemeyer,
    Bernal & Komatsu 2023, ApJ 958, 4, on the grid). As in SIMPLE's
    get_3d_pk_model it is done in real space: the correlation function of g
    times the correlation of the windows,

        R(r) = (1/N) sum_x W1(x + r) W2(x).

    With W1 = W2 = 1 it returns P; for a white P = 1 it gives mean(W1 W2).
    """
    shape = grid_of(1.0, P.shape[0] if n is None else n)[1]
    W1, W2 = np.broadcast_to(W1, shape), np.broadcast_to(W2, shape)
    # irfftn(W1(k) W2(k)^*) = sum_x W1(x + r) W2(x) for unnormalized FFTs
    R = np.fft.irfftn(np.fft.rfftn(W1) * np.conj(np.fft.rfftn(W2)), s=shape, axes=(0, 1, 2)) / W1.size
    xi = np.fft.irfftn(P, s=shape, axes=(0, 1, 2))  # (1/N) sum_q P(q) e^{iq.r}
    return np.fft.rfftn(xi * R).real


def bin_multipoles(P, k, mu, kmin, kmax, nkbin, n=None):
    """Monopole and quadrupole of P (on the rfft half grid of the grid of n
    cells; by default the cubic grid with as many cells along each axis as k
    has along x) in
    nkbin bins from kmin to kmax, as SIMPLE's bin_scipy: means over the modes
    of the full FFT grid whose |k| is in the bin. Returns the mean k, P0 and P2.

    The half grid stores k_z >= 0. Since P(-k) = P(k), a mode with
    0 < k_z < k_N stands for itself and its partner -k and gets weight 2;
    on the k_z = 0 and k_z = k_N planes both k and -k are stored, so each
    gets weight 1. Plain means over the half grid would count these planes
    twice as much, where the mean of mu^2 is 1/2 instead of 1/3, and give
    an isotropic P a quadrupole."""
    n_z = grid_of(1.0, k.shape[0] if n is None else n)[1][2]
    w = np.full(n_z // 2 + 1, 2.0)
    w[0] = 1.0  # k_z = 0 plane
    if n_z % 2 == 0:
        w[-1] = 1.0  # k_z = k_N plane
    w = np.broadcast_to(w, k.shape).ravel()

    edges = np.linspace(kmin, kmax, nkbin + 1)
    k, P, mu = k.ravel(), P.ravel(), mu.ravel()
    n_full = binned_statistic(k, w, bins=edges, statistic="sum")[0]  # full-grid modes per bin

    def mean(values):
        total = binned_statistic(k, w * values, bins=edges, statistic="sum")[0]
        with np.errstate(invalid="ignore"):  # empty bins give nan, as before
            return total / n_full

    L2 = (3 * mu**2 - 1) / 2
    return mean(k), mean(P), 5 * mean(P * L2)


def expected_multipoles(P, box_size, kmin, kmax, nkbin, removed, W1=1.0, W2=None, n=None):
    """Expected monopole and quadrupole of a field of power spectrum P (on the
    rfft half grid) after SIMPLE's estimator: it removes some modes, then
    multiplies by the window W1 (and W2 for the second field of a cross power
    spectrum; W2 = W1 if None). Returns the mean k, P0 and P2 in SIMPLE's bins.

    removed (a boolean array on the half grid, or False) are the modes that are
    zero before the window: k = 0 for the n_gal signal, and every mode with
    k_perp = 0 for intensity and cross, whose estimator subtracts the mean of
    each slice along the line of sight. A window that changes across the slice,
    like a mask, spreads power back into these modes, so they are removed
    before the window, as in SIMPLE's get_3d_pk_model, and not after. n is
    the grid's number of cells (by default cubic, as many as P has along x).
    """
    n = P.shape[0] if n is None else n
    P = convolve_window(np.where(removed, 0.0, P), W1, W1 if W2 is None else W2, n)
    k, mu, k_perp = k_grid(box_size, n)
    return bin_multipoles(P, k, mu, kmin, kmax, nkbin, n)


def gaussian_damping(box_size, n, s_par, s_perp):
    """D(k) = exp(-(k_par^2 s_par^2 + k_perp^2 s_perp^2) / 2) on the rfft half
    grid: SIMPLE's Gaussian smoothing of the intensity map multiplies each
    Fourier mode by D, so its power by D^2 (pk_3d_model's D_sq_par_of_k times
    D_sq_perp_of_k). k_par = |k_x|, the line of sight is the x axis."""
    k, mu, k_perp = k_grid(box_size, n)
    return np.exp(-((mu * k * s_par) ** 2 + (k_perp * s_perp) ** 2) / 2)


def slice_mean_white_noise(W, a2, n):
    """Expected power spectrum, on the rfft half grid, of a white noise e that
    is independent from cell to cell, with power a2(x) in cell x (its variance
    times the cell volume) on the grid of n cells, after SIMPLE's estimator subtracts the mean of
    each slice along the line of sight (over all n_perp cells of the slice)
    and multiplies by the window W:

        m(x) = W(x) [e(x) - mean of e over the slice of x].

    <e(x) e(y)> is sigma^2(x) if x = y and 0 otherwise, so for x and y in the
    same slice

        <m(x) m(y)> = W(x) W(y) [sigma^2(x) delta_xy - (sigma^2(x) + sigma^2(y)) / n_perp
                                 + (mean of sigma^2 over the slice) / n_perp]

    and 0 for different slices. Its Fourier transform gives

        P(k) = mean(W^2 a2) - (1 / n_par) sum over slices of
               [2 Re(F[W a2](k_perp) F[W](k_perp)^*) - mean_perp(a2) |F[W](k_perp)|^2],

    where F is the 2D Fourier transform of a slice divided by n_perp. It does
    not depend on k_par, because different slices are independent. Without a
    mask (W = 1) it is mean(a2) at k_perp != 0 and 0 at k_perp = 0. This is
    the noise of a pixel noise that is added after the smoothing, as in
    SIMPLE; pk_3d_model.white_noise_through_window computes the same.
    """
    shape = grid_of(1.0, n)[1]
    W, a2 = np.broadcast_to(W, shape), np.broadcast_to(a2, shape)
    n_perp = shape[1] * shape[2]
    W_hat = np.fft.rfft2(W) / n_perp  # each slice (axes 1 and 2), on the k_perp half grid
    Wa2_hat = np.fft.rfft2(W * a2) / n_perp
    a2_perp = np.mean(a2, axis=(1, 2))[:, None, None]
    correction = np.mean(2 * np.real(Wa2_hat * np.conj(W_hat)) - a2_perp * np.abs(W_hat) ** 2, axis=0)
    return np.mean(W**2 * a2) - np.broadcast_to(correction, W_hat.shape)


def sky_tophat(box_size, n, R):
    """D_sky(k_perp) = 2 J_1(k_perp R) / (k_perp R), 1 at k_perp = 0, on the
    rfft half grid: the angular top-hat of radius R (Mpc/h) with which
    SIMPLE estimates the sky (SIMPLE paper, Lujan Niemeyer, Bernal & Komatsu
    2023, ApJ 958, 4, Eq. 23)."""
    x = k_grid(box_size, n)[2] * R
    return np.where(x > 0, 2 * j1(x) / np.where(x > 0, x, 1.0), 1.0)


def sky_subtracted_white_noise(W, a2, D_sky):
    """Expected power spectrum, on the rfft half grid, of a white noise e that
    is independent from cell to cell, with power a2(x) in cell x (its variance
    sigma^2(x) times the cell volume) on an n^3 grid, after SIMPLE's
    estimator with sky subtraction: the sky average T[e] is subtracted (T
    multiplies the Fourier transform by D_sky(k_perp), sky_tophat) and the
    map is multiplied by the window W,

        m(x) = W(x) sum_y F(x - y) e(y),   F(r) = [r = 0] - T(r),

    with T(r) the inverse Fourier transform of D_sky. The estimator also
    subtracts the mean of each slice along the line of sight before the
    window, which changes nothing: D_sky = 1 at k_perp = 0, so e - T[e] has
    no k_perp = 0 mode.

    This is the exact sum, with no assumption on W or a2. With
    <e(y) e(y')> = sigma^2(y) [y = y'],

        <|m~(k)|^2> = sum_y sigma^2(y) |sum_x W(x) F(x - y) e^{-ik.x}|^2,
        P(k) = (V / N^2) <|m~(k)|^2> = (1 / N) sum_y a2(y) |...|^2,

    N = n^3 the number of cells and V the box volume. D_sky does not depend
    on k_par, so F(r) is 0 unless r lies in one slice: the sum over x runs
    over the slice of y only, and its absolute value is that of the 2D
    Fourier transform of W(x) F(x - y) in that slice, which does not depend
    on k_par. The code loops over the n^2 positions of y in a slice and takes
    the 2D transforms of all slices at once (n^2 FFTs of n^3 cells: 0.3 s
    for n = 32, 9 s for n = 64). Two limits follow from the sum and are
    checked in tests/test_sky_pixel_noise.py: without a mask (W = 1) it is
    mean(a2) (1 - D_sky)^2, since the inner sum is then (1 - D_sky) e^{-ik.y};
    and for the same a2 in every cell it is a2 times (1 - D_sky)^2 convolved
    with the window (convolve_window), the power of W times a field of power
    a2 (1 - D_sky)^2. simple_jax.pk_model.sky_subtracted_white_noise computes
    an unbiased estimate of it in JAX (an average over noise maps), or a
    closed form where W and a2 allow one.
    """
    n = np.shape(D_sky)[0]
    W, a2 = np.broadcast_to(W, (n, n, n)), np.broadcast_to(a2, (n, n, n))
    F = -np.fft.irfft2(D_sky[0], s=(n, n))  # -T(r) in a slice
    F[0, 0] += 1
    P = np.zeros((n, n // 2 + 1))
    for j in range(n):
        for l in range(n):
            F_y = np.roll(F, (j, l), axis=(0, 1))  # F(x - y) for y at (j, l) of the slice
            G = np.fft.rfft2(W * F_y)  # of every slice (axes 1 and 2)
            P += np.sum(a2[:, j, l, None, None] * np.abs(G) ** 2, axis=0)
    return np.broadcast_to(P / n**3, D_sky.shape)

"""Power spectrum monopole and quadrupole in JAX, as SIMPLE's Pk_multipoles,
and the power spectrum in bins of (k_par, k_perp) and of (k, mu), as SIMPLE's
bin_Pk_2d and bin_Pk_mu.

For real fields delta_1 and delta_2 on a grid of N cells in a box of volume V,

    delta~(k) = (1/N) sum_x delta(x) e^{-ik.x},
    P(k)  = V Re[delta~_1(k) delta~_2(k)^*],
    P0 = <P>_bin,  P2 = 5 <P L_2(mu)>_bin,  L_2(mu) = (3 mu^2 - 1) / 2,  mu = |k_x| / |k|,

where x is the line of sight and <.>_bin is the mean over the modes of the
full FFT grid whose |k| is in the bin (for bin_Pk_2d and bin_Pk_mu: whose
(k_par, k_perp) = (|k_x|, sqrt(k_y^2 + k_z^2)) or (|k|, mu) is in the bin).
Only the rfft half grid (k_z >= 0) is computed. Since P(-k) = P(k), a mode
with 0 < k_z < k_N stands for itself and -k and gets weight 2; on the k_z = 0
and k_z = k_N planes both k and -k are stored, so each gets weight 1. This is SIMPLE's get_kspec_cython
(simple/tools.pyx, which comes from https://github.com/cblakeastro/intensitypower),
half_grid_weights and bin_scipy (simple/tools_python.py) and Pk_multipoles
(simple/simple.py); bin_Pk_2d and bin_Pk_mu are those of SIMPLE
(simple/tools_python.py, with the same half-grid weights).

Precision: the Fourier transforms and P(k) on the grid are float32 (as
SIMPLE's pmesh fields); the k grid, mu, the weights and the sums over the
bins are float64, so the bins and their means are those of float64 k.

All k are in h/Mpc, lengths in Mpc/h and power spectra in (Mpc/h)^3.
"""
import jax
import numpy as np

jax.config.update("jax_enable_x64", True)  # float64 by default; meshes are made float32 explicitly
import jax.numpy as jnp  # noqa: E402


def k_grid(N_mesh, box_size):
    """|k|, mu = |k_x| / |k| (0 at k = 0) and the half-grid weights, on the
    rfft half grid, computed as in SIMPLE's get_kspec_cython, but in float64.
    SIMPLE takes the box lengths as C floats and computes the cell size L/n in
    single precision, so where L/n is not exact in float32 (e.g. 512/31) its
    k differ from these by up to ~3e-8 relative. For the validation and paper
    grids (512/64, 622/311) L/n is exact and the two agree to ~1e-16."""
    kx, ky, kz = [2 * np.pi * jnp.fft.fftfreq(n, d=l / n) for n, l in zip(N_mesh, box_size)]
    kz = kz[: N_mesh[2] // 2 + 1]
    k = jnp.sqrt(kx[:, None, None]**2 + ky[None, :, None]**2 + kz[None, None, :]**2)
    mu = jnp.abs(kx)[:, None, None] / jnp.where(k > 0, k, 1.0)
    # weight 2, except on the k_z = 0 plane and, for even n_z, the k_z = k_N plane
    w = jnp.full(len(kz), 2.0).at[0].set(1.0)
    if N_mesh[2] % 2 == 0:
        w = w.at[-1].set(1.0)
    return k, mu, jnp.broadcast_to(w, k.shape)


def default_bin_width(N_mesh, box_size):
    """The width w of the default k bins, whose edges are (i + 1/2) w, for a
    mesh with cubic cells of side D, chosen so that no mode lies on an edge.

    Along axis i the modes are k_i = 2 pi n_i / (N_i D) with whole n_i. With
    M the least common multiple of the N_i and k_0 = 2 pi / (D M), this is
    k_i = k_0 n_i M / N_i, a whole multiple of k_0, so every mode has
    |k|^2 = k_0^2 K with K a whole number. For w = m k_0 with whole m, a mode
    on the edge (i + 1/2) w would need K = (2 i + 1)^2 m^2 / 4. (2 i + 1)^2 is
    odd, so for odd m the right side is not a whole number and no mode lies on
    an edge. For even m it can be one.

    The fundamental mode of the shortest side is 2 pi / (min(N) D) =
    (M / min(N)) k_0. w is that if M / min(N) is odd, and one k_0 less if it
    is even. For a cubic box M = N, so w is the fundamental mode k_F and
    |k|^2 / k_F^2 = K is never (i + 1/2)^2 = i^2 + i + 1/4."""
    M = int(np.lcm.reduce(np.asarray(N_mesh, dtype=np.int64)))
    m = M // int(min(N_mesh))
    if m % 2 == 0:
        m -= 1
    D = box_size[0] / N_mesh[0]  # the cell size
    return m * 2 * np.pi / (D * M)


def bin_index(x, edges):
    """The bin of each x for the bin edges `edges` (a numpy array), as scipy's
    binned_statistic: bin i is [e_i, e_i+1), the last bin is closed on the
    right, and an x just above the last edge goes into the last bin if the two
    are equal when rounded to `decimal` places (1e-6 to 1e-5 of the
    narrowest bin width). An x outside the bins gets -1 or len(edges) - 1."""
    edges = np.asarray(edges, dtype=float)
    n = len(edges) - 1  # number of bins
    i = jnp.searchsorted(jnp.asarray(edges), x, side="right") - 1
    decimal = int(-np.log10(np.min(np.diff(edges)))) + 6  # as scipy
    # scipy compares x and the edge rounded with np.around, i.e. rint(x 10^decimal)
    # / 10^decimal; the integers rint(x 10^decimal) are compared here instead,
    # since JAX's division can differ from numpy's in the last bit
    on_last_edge = (x >= edges[-1]) & (jnp.rint(x * 10.0**decimal) == np.rint(edges[-1] * 10.0**decimal))
    return jnp.where(on_last_edge, n - 1, i)


def bin_sums(w, *bins):
    """A function sums(values) that gives the sums of w * values over the modes
    in each bin, as scipy's binned_statistic (one pair in bins) or
    binned_statistic_2d (two pairs) with statistic="sum". Each pair in bins is
    (x, edges): the coordinate of each mode and the bin edges along it. The
    result has one axis per pair."""
    shape = tuple(len(edges) - 1 for x, edges in bins)  # number of bins along each axis
    flat = 0  # the index of each mode's bin in the flattened result
    for (x, edges), n in zip(bins, shape):
        i = bin_index(x, edges)
        w = jnp.where((i >= 0) & (i < n), w, 0.0)  # modes outside the bins get no weight
        flat = flat * n + jnp.clip(i, 0, n - 1)

    def sums(values):
        # modes with no weight are left out, so a nan or inf there does not
        # enter a sum (0 * nan = nan), as scipy leaves out values outside the bins;
        # summed in float64 also for float32 values, as numpy's bincount in
        # scipy's binned_statistic
        weighted = jnp.where(w > 0, w * jnp.asarray(values, jnp.float64), 0.0)
        return jnp.bincount(flat.ravel(), weighted.ravel(), length=int(np.prod(shape))).reshape(shape)
    return sums


def bin_multipoles(P, k, mu, w, kmin, kmax, nkbin):
    """Mean k, P0, P2 and the number of independent modes (half the full-grid
    modes) in nkbin bins from kmin to kmax, as SIMPLE's bin_scipy. The bins are
    those of bin_index; empty bins give nan."""
    edges = np.linspace(kmin, kmax, nkbin + 1)  # as SIMPLE, in numpy
    total = bin_sums(w, (k, edges))
    n_full = total(1.0)  # number of full-grid modes in each bin
    L2 = (3 * mu**2 - 1) / 2
    return total(k) / n_full, total(P) / n_full, 5 * total(P * L2) / n_full, n_full / 2


def bin_Pk_2d(P, k, mu, w, k_bins):
    """P(k_par, k_perp): the mean of P over the full-grid modes in each bin of
    k_par = k mu (along the line of sight) and k_perp = k sqrt(1 - mu^2), both
    with the bin edges k_bins, as SIMPLE's bin_Pk_2d. Rows are k_par bins,
    columns k_perp bins; the bins are those of bin_index; empty bins give nan."""
    k_par, k_perp = k * mu, k * jnp.sqrt(1 - mu**2)  # as SIMPLE's get_kspec_cython
    total = bin_sums(w, (k_par, k_bins), (k_perp, k_bins))
    return total(P) / total(1.0)  # total(1.0): number of full-grid modes


def bin_Pk_mu(P, k, mu, w, k_bins, mu_bins):
    """Mean k, mean mu and mean P over the full-grid modes in each bin of
    k (edges k_bins, rows) and mu (edges mu_bins, columns), as SIMPLE's
    bin_Pk_mu. The bins are those of bin_index, so a mode with mu = 1 is in
    the last bin if mu_bins ends at 1; empty bins give nan."""
    total = bin_sums(w, (k, k_bins), (mu, mu_bins))
    n_full = total(1.0)  # number of full-grid modes in each bin
    return total(k) / n_full, total(mu) / n_full, total(P) / n_full


def power(delta_1, delta_2, box_size):
    """P(k) = V Re[delta~_1(k) delta~_2(k)^*] on the rfft half grid of the real
    fields delta_1 and delta_2 (an auto power spectrum if delta_2 is None),
    in float32 (the fields are rounded to float32)."""
    V = float(np.prod(box_size))  # a Python float, which keeps the float32 of the fields
    t1 = jnp.fft.rfftn(jnp.asarray(delta_1, jnp.float32)) / delta_1.size
    t2 = t1 if delta_2 is None else jnp.fft.rfftn(jnp.asarray(delta_2, jnp.float32)) / delta_2.size
    return V * jnp.real(t1 * jnp.conj(t2))


def multipoles(delta_1, delta_2, box_size, kmin, kmax, nkbin):
    """Mean k, P0 and P2 of the real fields delta_1 and delta_2 (an auto
    power spectrum if delta_2 is None) in nkbin bins from kmin to kmax."""
    k, mu, w = k_grid(delta_1.shape, box_size)
    return bin_multipoles(power(delta_1, delta_2, box_size), k, mu, w, kmin, kmax, nkbin)[:3]

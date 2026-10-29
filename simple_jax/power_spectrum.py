"""Power spectrum monopole and quadrupole in JAX, as SIMPLE's Pk_multipoles.

For real fields delta_1 and delta_2 on a grid of N cells in a box of volume V,

    delta~(k) = (1/N) sum_x delta(x) e^{-ik.x},
    P(k)  = V Re[delta~_1(k) delta~_2(k)^*],
    P0 = <P>_bin,  P2 = 5 <P L_2(mu)>_bin,  L_2(mu) = (3 mu^2 - 1) / 2,  mu = |k_x| / |k|,

where x is the line of sight and <.>_bin is the mean over the modes of the
full FFT grid whose |k| is in the bin. Only the rfft half grid (k_z >= 0) is
computed. Since P(-k) = P(k), a mode with 0 < k_z < k_N stands for itself and
-k and gets weight 2; on the k_z = 0 and k_z = k_N planes both k and -k are
stored, so each gets weight 1. This is SIMPLE b7dbdf2's get_kspec_cython
(simple/tools.pyx, which comes from https://github.com/cblakeastro/intensitypower),
half_grid_weights and bin_scipy (simple/tools_python.py) and Pk_multipoles
(simple/simple.py), in float64.

All k are in h/Mpc, lengths in Mpc/h and power spectra in (Mpc/h)^3.
"""
import jax
import numpy as np

jax.config.update("jax_enable_x64", True)  # float64 everywhere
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


def bin_multipoles(P, k, mu, w, kmin, kmax, nkbin):
    """Mean k, P0, P2 and the number of independent modes (half the full-grid
    modes) in nkbin bins from kmin to kmax, as SIMPLE's bin_scipy.

    The bins are [e_i, e_i+1), the last one closed on the right, as in scipy's
    binned_statistic, which also puts a mode just above kmax into the last bin
    if it equals kmax when both are rounded to `decimal` places (about 1e-6
    of a bin width). Empty bins give nan."""
    edges = np.linspace(kmin, kmax, nkbin + 1)  # as SIMPLE, in numpy
    i = jnp.searchsorted(jnp.asarray(edges), k, side="right") - 1  # bin of each mode
    decimal = int(-np.log10(np.min(np.diff(edges)))) + 6  # as scipy
    on_kmax = (k >= edges[-1]) & (jnp.round(k, decimal) == np.round(edges[-1], decimal))
    i = jnp.where(on_kmax, nkbin - 1, i)  # a mode at kmax is in the last bin
    w = jnp.where((i >= 0) & (i < nkbin), w, 0.0)  # modes outside the bins get no weight
    i = jnp.clip(i, 0, nkbin - 1)

    def total(values):
        # weighted sum of the values in each bin
        return jnp.bincount(i.ravel(), (w * values).ravel(), length=nkbin)

    n_full = total(1.0)  # number of full-grid modes in each bin
    L2 = (3 * mu**2 - 1) / 2
    return total(k) / n_full, total(P) / n_full, 5 * total(P * L2) / n_full, n_full / 2


def multipoles(delta_1, delta_2, box_size, kmin, kmax, nkbin):
    """Mean k, P0 and P2 of the real fields delta_1 and delta_2 (an auto
    power spectrum if delta_2 is None) in nkbin bins from kmin to kmax."""
    V = np.prod(box_size)
    t1 = jnp.fft.rfftn(jnp.asarray(delta_1)) / delta_1.size
    t2 = t1 if delta_2 is None else jnp.fft.rfftn(jnp.asarray(delta_2)) / delta_2.size
    P = V * jnp.real(t1 * jnp.conj(t2))
    k, mu, w = k_grid(delta_1.shape, box_size)
    return bin_multipoles(P, k, mu, w, kmin, kmax, nkbin)[:3]

"""Tests of the power spectrum in bins of (k_par, k_perp) and of (k, mu):
SIMPLE's bin_Pk_2d and bin_Pk_mu (simple/tools_python.py, a064a48) and the
JAX port in simple_jax/power_spectrum.py, on fixed fields.

With x the line of sight, a mode k has k_par = |k_x|, k_perp = sqrt(k_y^2 + k_z^2)
and mu = |k_x| / |k|, and

    P(k_par, k_perp) = <P>_bin,  and in (k, mu) bins: <k>_bin, <mu>_bin, <P>_bin,

where <.>_bin is the mean over the modes of the full FFT grid in the bin. Both
codes store only the rfft half grid (k_z >= 0) and weight its modes by the
number of full-grid modes each stands for (SIMPLE #12, see
test_estimator.py), and compute k_par = k mu and k_perp = k sqrt(1 - mu^2)
as SIMPLE's get_kspec_cython. Here P is computed in numpy (float64) for both,
so only the binning is tested, to 1e-12.

SIMPLE needs Python 3.8 and JAX a recent Python, so both are tested against
the same exact values and the same numpy estimator, which compares them with
each other.

The bin edges lie on no grid value: a mode on an edge is binned by rounding,
which a port need not reproduce bit for bit. The k edges are rational numbers
and the grid's k_par, k_perp and k are 2 pi / L times square roots of
integers (or of sums of squares of rationals), so they never coincide; the
mu edges are chosen so that no mu = n_x / |n| of these grids is on one. The
edges 0 (k_par = 0, k_perp = 0, mu = 0) and mu = 1 (modes along the line of
sight) are on grid values, which are exact in both codes: values on the
first edge are in the first bin, values on the last edge in the last bin
(scipy's rule).
"""
import numpy as np
import pytest
from scipy.stats import binned_statistic_2d

pytestmark = pytest.mark.fast

N, L = 32, 512.0
K_F = 2 * np.pi / L
# k bins in units of k_f: [0, 0.5), [0.5, 1.5), ..., [15.5, 16.5], one per |n_x|;
# sqrt(integer) is never m + 1/2
M_EDGES = np.concatenate([[0.0], np.arange(17) + 0.5])
MU_EDGES = np.array([0.0, 0.2937, 0.5113, 0.8071, 1.0])


def half_grid_inputs(estimator, N_mesh, box):
    """k, mu, k_par, k_perp and the half-grid weights of SIMPLE's
    get_kspec_cython and half_grid_weights, or of the JAX k_grid."""
    if estimator == "jax":
        power_spectrum = pytest.importorskip("simple_jax.power_spectrum")
        k, mu, w = [np.asarray(x) for x in power_spectrum.k_grid(N_mesh, box)]
        return k, mu, k * mu, k * np.sqrt(1 - mu**2), w
    tools = pytest.importorskip("simple.tools")
    from simple.tools_python import half_grid_weights
    k, mu, _, _, _, _, k_par, k_perp = tools.get_kspec_cython(*N_mesh, *box, dohalf=True, doindep=False)
    return k, mu, k_par, k_perp, np.asarray(half_grid_weights(N_mesh))


def bin_2d(estimator, P, N_mesh, box, k_bins):
    """P(k_par, k_perp) of P on the rfft half grid, from SIMPLE or JAX."""
    k, mu, k_par, k_perp, w = half_grid_inputs(estimator, N_mesh, box)
    if estimator == "jax":
        from simple_jax import power_spectrum
        return np.asarray(power_spectrum.bin_Pk_2d(P, k, mu, w, k_bins))
    from simple.tools_python import bin_Pk_2d
    return bin_Pk_2d(P.ravel(), k_bins, k_par.ravel(), k_perp.ravel(), w.ravel())


def bin_mu(estimator, P, N_mesh, box, k_bins, mu_bins):
    """Mean k, mean mu and P in (k, mu) bins of P on the rfft half grid, from SIMPLE or JAX."""
    k, mu, k_par, k_perp, w = half_grid_inputs(estimator, N_mesh, box)
    if estimator == "jax":
        from simple_jax import power_spectrum
        return [np.asarray(x) for x in power_spectrum.bin_Pk_mu(P, k, mu, w, k_bins, mu_bins)]
    from simple.tools_python import bin_Pk_mu
    return bin_Pk_mu(P.ravel(), k_bins, k.ravel(), mu.ravel(), mu_bins, w.ravel())


def full_grid_modes(N_mesh, box):
    """k_x, k_y, k_z of every mode of the full FFT grid."""
    return np.meshgrid(*[2 * np.pi * np.fft.fftfreq(n, d=l / n) for n, l in zip(N_mesh, box)],
                       indexing="ij")


def half_grid_power(field, box):
    """P = V |delta~|^2 on the rfft half grid, delta~ = FFT / number of cells, in numpy."""
    return np.prod(box) * np.abs(np.fft.rfftn(field) / field.size)**2


def plane_wave(n0, A, phase):
    """A cos(k0.x + phase) on the N^3 grid, with k0 = n0 times the fundamental k."""
    j = np.indices((N, N, N))
    return A * np.cos(2 * np.pi * np.tensordot(n0, j, axes=1) / N + phase)


@pytest.mark.parametrize("estimator", ["simple", "jax"])
@pytest.mark.parametrize("n0", [(3, 1, 2), (2, 3, 0), (1, 2, 16), (2, 0, 0)],
                         ids=["general", "kz=0 plane", "kz=kN plane", "along the LOS"])
def test_one_plane_wave(n0, estimator):
    # delta(x) = A cos(k0.x + phase) has P(+-k0) = V A^2/4 and P = 0 elsewhere
    # (test_estimator.test_one_plane_wave). k0 and -k0 have the same k_par,
    # k_perp, k and mu, so the bin of k0 has P = 2 (V A^2/4) / n_bin, with
    # n_bin its number of full-grid modes, counted here with integers; every
    # other bin has P = 0 or, if empty, nan. The k0 along the line of sight
    # has mu = 1 and k_perp = 0, which are on the last and the first edge.
    A, phase = 0.7, 0.3
    P = half_grid_power(plane_wave(n0, A, phase), (L, L, L))
    n_x, n_y, n_z = np.meshgrid(*[np.fft.fftfreq(N, 1 / N)] * 3, indexing="ij")  # integer wave numbers
    n_par, n_perp, n = np.abs(n_x), np.sqrt(n_y**2 + n_z**2), np.sqrt(n_x**2 + n_y**2 + n_z**2)
    mu = n_par / np.where(n > 0, n, 1)
    mu0 = n0[0] / np.linalg.norm(n0)

    def check(ours, x_edges, y_edges, x, y, x0, y0):
        # bins with x = n_par, y = n_perp (or n and mu) of the grid; the expected P in each
        counts = np.histogram2d(x.ravel(), y.ravel(), bins=[x_edges, y_edges])[0]
        i, j = np.searchsorted(x_edges, x0, side="right") - 1, np.searchsorted(y_edges, y0, side="right") - 1
        j = min(j, len(y_edges) - 2)  # mu0 = 1 is in the last bin
        expected = np.where(counts > 0, 0.0, np.nan)
        expected[i, j] = 2 * L**3 * A**2 / 4 / counts[i, j]
        np.testing.assert_allclose(ours, expected, rtol=1e-12, atol=1e-12 * expected[i, j])

    ours_2d = bin_2d(estimator, P, (N, N, N), (L, L, L), M_EDGES * K_F)
    check(ours_2d, M_EDGES, M_EDGES, n_par, n_perp, n0[0], np.hypot(n0[1], n0[2]))
    ours_mu = bin_mu(estimator, P, (N, N, N), (L, L, L), M_EDGES * K_F, MU_EDGES)
    check(ours_mu[2], M_EDGES, MU_EDGES, n, mu, np.linalg.norm(n0), mu0)


@pytest.mark.parametrize("estimator", ["simple", "jax"])
@pytest.mark.parametrize("N_mesh, box", [((32, 32, 32), (512.0, 512.0, 512.0)),
                                         ((16, 12, 9), (320.0, 240.0, 225.0))],
                         ids=["cube", "not a cube, odd n_z"])
def test_random_field_against_numpy(N_mesh, box, estimator):
    # A fixed white-noise field against an independent estimator in numpy: the
    # full FFT grid, k_par = |k_x| and k_perp = sqrt(k_y^2 + k_z^2), and plain
    # means per bin with scipy. The box that is not a cube catches swapped
    # axes, the odd n_z a wrong weight on a k_z = k_N plane that is not there.
    field = np.random.default_rng(42).standard_normal(N_mesh)
    k_bins = np.linspace(0.0, 0.2937, 9)

    kx, ky, kz = full_grid_modes(N_mesh, box)
    k = np.sqrt(kx**2 + ky**2 + kz**2)
    mu = np.abs(kx) / np.where(k > 0, k, 1.0)
    P = np.prod(box) * np.abs(np.fft.fftn(field) / field.size)**2

    def mean(x, y, x_edges, y_edges, values):
        return binned_statistic_2d(x.ravel(), y.ravel(), values.ravel(),
                                   bins=[x_edges, y_edges], statistic="mean")[0]

    ours_2d = bin_2d(estimator, half_grid_power(field, box), N_mesh, box, k_bins)
    np.testing.assert_allclose(ours_2d, mean(np.abs(kx), np.hypot(ky, kz), k_bins, k_bins, P), rtol=1e-12)
    ours_mu = bin_mu(estimator, half_grid_power(field, box), N_mesh, box, k_bins, MU_EDGES)
    for a, values in zip(ours_mu, [k, mu, P]):
        np.testing.assert_allclose(a, mean(k, mu, k_bins, MU_EDGES, values), rtol=1e-12)


def test_jax_jit():
    # Both JAX functions run under jax.jit with P as the traced input (the k
    # grid, weights and bin edges fixed) and give the same as without it.
    jax = pytest.importorskip("jax")
    from simple_jax import power_spectrum
    k, mu, w = power_spectrum.k_grid((N, N, N), (L, L, L))
    P = half_grid_power(np.random.default_rng(1).standard_normal((N, N, N)), (L, L, L))
    k_bins = M_EDGES * K_F
    pk_2d = jax.jit(lambda P: power_spectrum.bin_Pk_2d(P, k, mu, w, k_bins))
    pk_mu = jax.jit(lambda P: power_spectrum.bin_Pk_mu(P, k, mu, w, k_bins, MU_EDGES))
    np.testing.assert_array_equal(pk_2d(P), power_spectrum.bin_Pk_2d(P, k, mu, w, k_bins))
    for a, b in zip(pk_mu(P), power_spectrum.bin_Pk_mu(P, k, mu, w, k_bins, MU_EDGES)):
        np.testing.assert_array_equal(a, b)


def test_jax_bin_index_as_scipy():
    # The bin of each value as scipy's binned_statistic finds it, for values on
    # every edge, just above and below each edge, and just above the last
    # edge: 1e-9 of a bin width above it is in the last bin, 1e-4 above it is not.
    from scipy.stats import binned_statistic
    power_spectrum = pytest.importorskip("simple_jax.power_spectrum")
    edges = np.linspace(0.01, 0.39, 38)
    width = edges[1] - edges[0]
    x = np.concatenate([edges, edges + 1e-9 * width, edges - 1e-9 * width, edges[-1] + [1e-4 * width],
                        np.random.default_rng(1).uniform(0, 0.4, 1000)])
    expected = binned_statistic(x, x, bins=edges, statistic="sum").binnumber - 1  # -1 below, 37 above
    np.testing.assert_array_equal(power_spectrum.bin_index(x, edges), expected)
    assert expected[len(edges) + len(edges) - 1] == len(edges) - 2  # last edge + 1e-9 width: last bin
    assert expected[-1001] == len(edges) - 1  # last edge + 1e-4 width: outside


def test_jax_nan_outside_the_bins():
    # A nan or inf in P at a mode outside the bins (here k = 0, below the first
    # k edge) does not reach any bin, as scipy (and so SIMPLE) leaves such modes out.
    power_spectrum = pytest.importorskip("simple_jax.power_spectrum")
    k, mu, w = power_spectrum.k_grid((N, N, N), (L, L, L))
    P = half_grid_power(np.random.default_rng(1).standard_normal((N, N, N)), (L, L, L))
    P_bad = P.copy()
    P_bad[0, 0, 0], P_bad[0, 0, 1] = np.nan, np.inf  # k = 0 and |k| = k_f
    k_bins = M_EDGES[2:] * K_F  # from 1.5 k_f: both modes are outside
    np.testing.assert_array_equal(power_spectrum.bin_Pk_2d(P_bad, k, mu, w, k_bins),
                                  power_spectrum.bin_Pk_2d(P, k, mu, w, k_bins))
    for a, b in zip(power_spectrum.bin_Pk_mu(P_bad, k, mu, w, k_bins, MU_EDGES),
                    power_spectrum.bin_Pk_mu(P, k, mu, w, k_bins, MU_EDGES)):
        np.testing.assert_array_equal(a, b)

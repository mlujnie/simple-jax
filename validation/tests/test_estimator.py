"""Tests of the power spectrum estimator on fixed fields: SIMPLE's
Pk_multipoles and the JAX port, simple_jax.power_spectrum.multipoles.

For SIMPLE, each test puts a known field into a LognormalIntensityMock as its
prepared Fourier field (pmesh's r2c, as in SIMPLE's _get_prepared_*_mesh) and
calls Pk_multipoles. The catalog generator never runs, so these tests check
only the step from a field delta(x) to the binned multipoles:

    P(k) = V Re[delta~_1(k) delta~_2(k)^*],  delta~(k) = (1/N) sum_x delta(x) e^{-ik.x},
    P0 = <P>_bin,  P2 = 5 <P L_2(mu)>_bin,  mu = |k_x| / |k|  (x is the line of sight),

where V is the box volume, N the number of cells and <.>_bin the mean over
the modes of the full FFT grid whose |k| is in the bin (SIMPLE b7dbdf2 or
later). The mask, the slice means and the noise come before this step and
are tested by the pipeline tests.

SIMPLE needs Python 3.8 (pmesh) and JAX a recent Python, so the two never run
in the same environment. Both are tested against the same exact values and
the same numpy estimator, which compares them with each other.

SIMPLE makes its fields in single precision (make_map uses dtype float32),
so its results agree with exact values only to about 1e-7 to 1e-6. On the
fields of test_random_field_against_numpy with 200 seeds, the largest
deviations were 5e-7 in P0 and 1.3e-6 times the largest P0 in P2 (both on
the 16 x 12 x 10 grid), so SIMPLE is tested to 1e-5. The JAX code's
fields and FFTs are float32 too (P16), and it is tested to the same 1e-5
(largest deviation 1.3e-7 on these tests; 1e-10 in float64 before P16).
"""
import numpy as np
import pytest
from scipy.stats import binned_statistic

from validation import expectation
from validation.configs import load_config

pytestmark = pytest.mark.fast

RTOL = {"simple": 1e-5, "jax": 1e-5}  # both FFTs are single precision (float32)


def make_mock(N_mesh, box, kmin, kmax, nkbin):
    """A LognormalIntensityMock from config 1, with another mesh, box and bins."""
    simple = pytest.importorskip("simple.simple")
    config = dict(load_config("realspace_unsmoothed"), N_mesh=list(N_mesh),
                  box_size=f"np.array({list(box)}) * u.Mpc / cosmo.h",
                  kmin=kmin, kmax=kmax, nkbin=nkbin)
    return simple.LognormalIntensityMock(config)


def multipoles(estimator, box, bins, d1, d2=None):
    """Mean k, P0 and P2 of the fields d1 and d2 (an auto power spectrum if d2
    is None), from "jax" or from SIMPLE's Pk_multipoles with a tracer, e.g.
    "simple n_gal". bins = (kmin, kmax, nkbin)."""
    if estimator == "jax":
        power_spectrum = pytest.importorskip("simple_jax.power_spectrum")
        return [np.asarray(x) for x in power_spectrum.multipoles(d1, d2, box, *bins)]

    lim = make_mock(d1.shape, box, *bins)  # skips the test if SIMPLE is not installed
    from simple.tools_python import make_map
    def fourier(field):
        # the field's pmesh Fourier transform, as SIMPLE prepares it
        return make_map(field, Nmesh=lim.N_mesh, BoxSize=lim.box_size.to_value(lim.Mpch)).r2c()
    tracer = estimator.split()[1]
    if tracer in ["intensity", "cross"]:
        lim.prepared_intensity_mesh_ft = fourier(d1)
    if tracer == "n_gal":
        lim.prepared_n_gal_mesh_ft = fourier(d1)
    if tracer == "cross":
        lim.prepared_n_gal_mesh_ft = fourier(d2)
    return lim.Pk_multipoles(tracer)


def plane_wave(N, n0, A, phase):
    """A cos(k0.x + phase) on an N^3 grid, with k0 = n0 times the fundamental k."""
    j = np.indices((N, N, N))
    return A * np.cos(2 * np.pi * np.tensordot(n0, j, axes=1) / N + phase)


def independent_modes(N, m_edges):
    """Exact number of independent modes (half the full-grid modes) in bins whose
    edges are m_edges in units of the fundamental k, counted with integers."""
    n1 = np.fft.fftfreq(N, 1 / N)  # integer wave numbers of the full grid
    n2 = n1[:, None, None]**2 + n1[None, :, None]**2 + n1[None, None, :]**2
    return np.histogram(n2, bins=np.asarray(m_edges)**2)[0] / 2


# One bin per shell: edges at (m + 1/2) k_f, never on a shell |k| = sqrt(integer) k_f.
# (With edges on shells, e.g. at integer multiples of k_f, rounding decides
# which bin a mode on the edge goes into, so a port could differ there.)
N, L = 32, 512.0
K_F = 2 * np.pi / L
M_EDGES = np.arange(18) + 0.5  # 17 bins up to 17.5 k_f, past k_N = 16 k_f
BINS = (M_EDGES[0] * K_F, M_EDGES[-1] * K_F, len(M_EDGES) - 1)


@pytest.mark.parametrize("estimator", ["simple intensity", "simple n_gal", "jax"])
@pytest.mark.parametrize("n0", [(3, 1, 2), (2, 3, 0), (1, 2, 16)],
                         ids=["general", "kz=0 plane", "kz=kN plane"])
def test_one_plane_wave(n0, estimator):
    # delta(x) = A cos(k0.x + phase) has delta~(+-k0) = (A/2) e^{+-i phase} and
    # nothing else, so P(+-k0) = V A^2/4. The bin of k0 averages over 2 N_ind
    # full-grid modes, so P0 = 2 (V A^2/4) / (2 N_ind) = V A^2 / (4 N_ind) and
    # P2 = 5 L_2(mu0) P0; every other bin is 0. The three k0 are on a general
    # half-grid plane (weight 2), on k_z = 0 and on k_z = k_N (weight 1, as both
    # k0 and -k0 are stored there).
    A, phase = 0.7, 0.3
    k, P0, P2 = multipoles(estimator, (L, L, L), BINS, plane_wave(N, n0, A, phase))

    m0 = np.sqrt(np.sum(np.square(n0)))  # |k0| / k_f
    b = np.searchsorted(M_EDGES, m0) - 1  # the bin of k0
    mu0 = n0[0] / m0
    expected = L**3 * A**2 / (4 * independent_modes(N, M_EDGES)[b])
    rtol = RTOL[estimator.split()[0]]
    np.testing.assert_allclose(P0[b], expected, rtol=rtol)
    np.testing.assert_allclose(P2[b], 5 * (3 * mu0**2 - 1) / 2 * expected, rtol=rtol)
    others = np.arange(len(P0)) != b
    np.testing.assert_allclose(P0[others], 0.0, atol=1e-10 * expected)
    np.testing.assert_allclose(P2[others], 0.0, atol=1e-10 * expected)


@pytest.mark.parametrize("estimator", ["simple cross", "jax"])
def test_cross_of_two_plane_waves(estimator):
    # The same k0 with amplitudes A1, A2 and phases p1, p2:
    # Re[delta~_1(k0) delta~_2(k0)^*] = (A1 A2 / 4) cos(p1 - p2), at k0 and -k0.
    n0, A1, A2, p1, p2 = (3, 1, 2), 0.7, 1.3, 0.3, 1.5
    k, P0, P2 = multipoles(estimator, (L, L, L), BINS,
                           plane_wave(N, n0, A1, p1), plane_wave(N, n0, A2, p2))

    m0 = np.sqrt(np.sum(np.square(n0)))  # |k0| / k_f
    b = np.searchsorted(M_EDGES, m0) - 1  # the bin of k0
    mu0 = n0[0] / m0
    expected = L**3 * A1 * A2 * np.cos(p1 - p2) / (4 * independent_modes(N, M_EDGES)[b])
    rtol = RTOL[estimator.split()[0]]
    np.testing.assert_allclose(P0[b], expected, rtol=rtol)
    np.testing.assert_allclose(P2[b], 5 * (3 * mu0**2 - 1) / 2 * expected, rtol=rtol)
    others = np.arange(len(P0)) != b
    np.testing.assert_allclose(P0[others], 0.0, atol=1e-10 * expected)
    np.testing.assert_allclose(P2[others], 0.0, atol=1e-10 * expected)


@pytest.mark.parametrize("estimator", ["simple", "jax"])
@pytest.mark.parametrize("n", [32, 31])
def test_mode_counts(n, estimator):
    # The number of independent modes per bin against an exact integer count,
    # for an even grid (with a k_z = k_N plane) and an odd one (without).
    if estimator == "jax":
        power_spectrum = pytest.importorskip("simple_jax.power_spectrum")
        k, mu, w = power_spectrum.k_grid((n, n, n), (L, L, L))
        n_modes = power_spectrum.bin_multipoles(k, k, mu, w, *BINS)[3]
    else:
        lim = make_mock((n, n, n), (L, L, L), *BINS)
        lim.get_kspec()
        n_modes = lim.bin_scipy(np.ones(np.shape(lim.kspec)), return_nmodes=True)[3]
    np.testing.assert_array_equal(n_modes, independent_modes(n, M_EDGES))


@pytest.mark.parametrize("estimator", ["simple", "jax"])
def test_mode_at_kmax(estimator):
    # kmax = 3 k_f is a grid |k|: the modes with |n| = 3 are in the last bin,
    # which scipy closes on the right (np.histogram does the same). The inner
    # edge, 1.75 k_f, lies on no shell.
    bins = (0.5 * K_F, 3 * K_F, 2)
    if estimator == "jax":
        power_spectrum = pytest.importorskip("simple_jax.power_spectrum")
        k, mu, w = power_spectrum.k_grid((N, N, N), (L, L, L))
        n_modes = power_spectrum.bin_multipoles(k, k, mu, w, *bins)[3]
    else:
        lim = make_mock((N, N, N), (L, L, L), *bins)
        lim.get_kspec()
        n_modes = lim.bin_scipy(np.ones(np.shape(lim.kspec)), return_nmodes=True)[3]
    np.testing.assert_array_equal(n_modes, independent_modes(N, [0.5, 1.75, 3.0]))


@pytest.mark.parametrize("estimator, cross", [("simple intensity", False), ("simple n_gal", False),
                                              ("simple cross", True), ("jax", False), ("jax", True)])
@pytest.mark.parametrize("N_mesh, box", [((32, 32, 32), (512.0, 512.0, 512.0)),
                                         ((16, 12, 10), (320.0, 240.0, 200.0))],
                         ids=["cube", "not a cube"])
def test_random_field_against_numpy(N_mesh, box, estimator, cross):
    # A fixed white-noise field (and a correlated second field for the cross)
    # against an independent estimator in numpy: the full FFT grid,
    # P = V Re[delta~_1 delta~_2^*], and plain means per bin. The box that is
    # not a cube catches swapped axes.
    rng = np.random.default_rng(42)
    d1 = rng.standard_normal(N_mesh)
    d2 = 0.5 * d1 + rng.standard_normal(N_mesh) if cross else None
    ours = multipoles(estimator, box, (0.01, 0.25, 12), d1, d2)

    # the numpy estimator
    t1 = np.fft.fftn(d1) / d1.size
    t2 = t1 if d2 is None else np.fft.fftn(d2) / d2.size
    P = np.prod(box) * np.real(t1 * np.conj(t2))
    kx, ky, kz = np.meshgrid(*[2 * np.pi * np.fft.fftfreq(n, d=l / n) for n, l in zip(N_mesh, box)],
                             indexing="ij")
    k = np.sqrt(kx**2 + ky**2 + kz**2)
    mu = np.abs(kx) / np.where(k > 0, k, 1.0)
    edges = np.linspace(0.01, 0.25, 13)
    def mean(values):
        return binned_statistic(k.ravel(), values.ravel(), bins=edges, statistic="mean")[0]
    k_mean, P0, P2 = mean(k), mean(P), 5 * mean(P * (3 * mu**2 - 1) / 2)

    rtol = RTOL[estimator.split()[0]]
    np.testing.assert_allclose(ours[0], k_mean, rtol=1e-12)
    np.testing.assert_allclose(ours[1], P0, rtol=rtol)
    # P2 of white noise is close to 0, so its error is measured against P0
    np.testing.assert_allclose(ours[2], P2, rtol=0, atol=rtol * np.max(np.abs(P0)))


def test_jax_k_grid():
    # The JAX k grid against the numpy copy of SIMPLE's get_kspec_cython in
    # expectation.k_grid (itself checked against SIMPLE by
    # test_binning_matches_simple, for n = 32). The two agree to rounding, not
    # bit for bit, so a mode exactly on a bin edge may be binned differently
    # (see M_EDGES). SIMPLE computes L/n in float32, and expectation.k_grid and
    # the JAX code do not, so on n = 31 SIMPLE's k differ by ~3e-8 (see k_grid).
    power_spectrum = pytest.importorskip("simple_jax.power_spectrum")
    for n in [32, 31]:
        k, mu, w = power_spectrum.k_grid((n, n, n), (L, L, L))
        k_simple, mu_simple = expectation.k_grid(L, n)[:2]
        np.testing.assert_allclose(k, k_simple, rtol=1e-14)
        np.testing.assert_allclose(mu, mu_simple, rtol=1e-14, atol=1e-15)

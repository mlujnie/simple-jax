"""The default k bins (IntensityMock.__init__, simple_jax.power_spectrum.default_bin_width).

Before, the default bins were SIMPLE's: kmin = 0, kmax = pi min(N_mesh) /
max(box_size) and bins as wide as the fundamental mode k_F = 2 pi / L of the
shortest side (commit c48cfd5, simple_jax/mock.py lines 409-420). Their edges
i k_F are exactly where the modes on the axes lie (k = n k_F), so that
round-off decided the bin of these modes: for N = 60, L = 500 Mpc/h and
N = 48, L = 700 Mpc/h, 22 of 29 and 16 of 23 axis modes were in the bin below
their edge (audit of c48cfd5, project file
simple-jax-audit-fable/repro/lead/default_bins_edge_modes.py). The first bin
held only the k = 0 mode.

Now the default bins have the edges (i + 1/2) w, from kmin = w / 2 up to the
largest edge that is not above the Nyquist frequency k_N, with w = k_F for a
cubic box (default_bin_width for a non-cubic one).

* test_cubic_box: the default kmin, kmax and nkbin; every axis mode n is in
  the bin that contains n k_F; the k = 0 mode is in no bin.
* test_no_mode_on_an_edge: for cubic and non-cubic meshes, no mode lies on a
  default bin edge, in whole-number arithmetic and in floating point; with
  the fundamental mode of the shortest side as the width, modes of the
  64 x 32 x 32 mesh do.
* test_odd_mesh: for an odd number of cells the last edge is k_N itself,
  also when round-off leaves (k_N - kmin) / w just below a whole number.
* test_given_bins: kmin, kmax and nkbin that are given are used as before,
  and a given kmin moves the default kmax along with it; a kmin that leaves
  no room for a default bin below k_N raises an error that says so.
* test_first_bin_of_a_mock: the first default bin of a mock's power spectrum
  holds the modes around k_F, not k = 0.
"""
import numpy as np
import pytest

from validation.configs import load_config

pytestmark = pytest.mark.fast
pytest.importorskip("jax")  # skips this file without JAX (Python 3.8)

# N_mesh of meshes with cubic cells: cubic boxes (the two of
# default_bins_edge_modes.py, config 1's, an odd one) and non-cubic ones
CUBIC = [(60, 60, 60), (48, 48, 48), (64, 64, 64), (31, 31, 31)]
NON_CUBIC = [(64, 32, 32), (48, 32, 40), (50, 30, 30), (96, 64, 64), (60, 40, 20), (33, 22, 11)]


def mock(N_mesh, cell=8.0, **changes):
    """Config 1 on N_mesh cubic cells of `cell` Mpc/h, with the default k bins."""
    from simple_jax.mock import IntensityMock
    config = dict(load_config("realspace_unsmoothed"), N_mesh=list(N_mesh),
                  box_size=f"np.array({[cell * n for n in N_mesh]}) * u.Mpc / cosmo.h",
                  kmin=None, kmax=None, nkbin=None)
    config.update(changes)
    return IntensityMock(config)


@pytest.mark.parametrize("N, L", [(60, 500.0), (48, 700.0), (64, 512.0)])
def test_cubic_box(N, L):
    from simple_jax import power_spectrum as ps
    m = mock((N,) * 3, cell=L / N)
    k_F = 2 * np.pi / L
    assert m.kmin == pytest.approx(0.5 * k_F, rel=1e-12)
    assert m.kmax == pytest.approx((N / 2 - 0.5) * k_F, rel=1e-12)  # the last edge below k_N = (N / 2) k_F
    assert m.nkbin == N // 2 - 1
    edges = np.linspace(m.kmin, m.kmax, m.nkbin + 1)
    np.testing.assert_allclose(edges, (np.arange(N // 2) + 0.5) * k_F, rtol=1e-12)
    # the modes on the x axis, k = n k_F for n = 1 to N/2 - 1: bin n - 1 is
    # [(n - 1/2) k_F, (n + 1/2) k_F), the bin that contains n k_F
    k = np.asarray(ps.k_grid((N,) * 3, np.array([L] * 3))[0])
    n = np.arange(1, N // 2)
    np.testing.assert_allclose(k[n, 0, 0], n * k_F, rtol=1e-12)
    for axis_modes in [k[n, 0, 0], k[0, n, 0], k[0, 0, n]]:
        assert np.array_equal(np.asarray(ps.bin_index(axis_modes, edges)), n - 1)
    assert int(ps.bin_index(k[0, 0, 0], edges)) == -1  # k = 0 is below the first bin


@pytest.mark.parametrize("N_mesh", CUBIC + NON_CUBIC)
def test_no_mode_on_an_edge(N_mesh):
    from simple_jax import power_spectrum as ps
    cell = 8.0
    m = mock(N_mesh, cell)
    M = int(np.lcm.reduce(N_mesh))
    k_0 = 2 * np.pi / (cell * M)
    w = (m.kmax - m.kmin) / m.nkbin
    assert w == pytest.approx(ps.default_bin_width(N_mesh, m.box), rel=1e-12)
    assert m.kmin == pytest.approx(w / 2, rel=1e-12)
    k_N = np.pi / cell
    assert k_N - w < m.kmax <= k_N * (1 + 1e-12)  # the largest edge not above k_N
    # the width is an odd multiple of k_0, at most the fundamental mode of the
    # shortest side, and that one for a cubic box
    ratio = w / k_0
    odd = int(round(ratio))
    assert ratio == pytest.approx(odd, abs=1e-9) and odd % 2 == 1
    assert odd in (M // min(N_mesh), M // min(N_mesh) - 1)
    if len(set(N_mesh)) == 1:
        assert odd == 1
    # In whole numbers: every mode has |k|^2 = K k_0^2 with K the sum of
    # (n_i M / N_i)^2, and the edges are (2 i + 1) odd k_0 / 2. A mode is on
    # an edge if 4 K is the square of an odd multiple of `odd`
    def on_an_edge(width):  # width in units of k_0
        n = [np.fft.fftfreq(N, 1 / N).round().astype(np.int64) * (M // N) for N in N_mesh]
        K = n[0][:, None, None]**2 + n[1][None, :, None]**2 + n[2][None, None, :]**2
        root = np.rint(np.sqrt(4.0 * K)).astype(np.int64)
        return int(np.sum((root * root == 4 * K) & (root % width == 0) & ((root // width) % 2 == 1)))
    assert on_an_edge(odd) == 0
    if N_mesh == (64, 32, 32):  # with the shortest side's fundamental mode, 2 k_0, modes are on edges
        assert on_an_edge(2) > 0
    # In floating point: no mode of the mesh is within 1e-6 w of an edge
    k = np.asarray(ps.k_grid(N_mesh, np.array(m.box))[0])
    edges = np.linspace(m.kmin, m.kmax, m.nkbin + 1)
    distance = np.min(np.abs(k[..., None] - edges), axis=-1) / w
    assert distance.min() > 1e-6, distance.min()


@pytest.mark.parametrize("N", [7, 11, 19, 21, 31, 35, 311])
def test_odd_mesh(N):
    # k_N = (N / 2) k_F is the edge ((N - 1) / 2 + 1/2) k_F, so the bins run
    # from k_F / 2 to k_N, (N - 1) / 2 of them. In floating point
    # (k_N - kmin) / w can come out just below (N - 1) / 2: for the boxes of
    # this file's mock(), which are 8 N Mpc/h up to the round-off of the unit
    # conversion, it is 2.9999999999999996 for N = 7, 8.999999999999998 for
    # N = 19 and 16.999999999999996 for N = 35 (the first assert). Without the
    # 1e-9 in mock.py these three lose their last bin
    from simple_jax import power_spectrum as ps
    m = mock((N,) * 3)
    k_F = 2 * np.pi / (8.0 * N)
    ratio = (np.pi * N / m.box[0] - m.kmin) / ps.default_bin_width(m.N_mesh, m.box)
    assert (ratio < (N - 1) // 2) == (N in (7, 19, 35))
    assert m.nkbin == (N - 1) // 2
    assert (m.kmin, m.kmax) == pytest.approx((0.5 * k_F, np.pi / 8.0), rel=1e-12)


def test_given_bins():
    # config 1's own bins are used as given
    m = mock((64, 64, 64), kmin=0.02, kmax=0.39, nkbin=10)
    assert (m.kmin, m.kmax, m.nkbin) == (0.02, 0.39, 10)
    k_F = 2 * np.pi / 512
    # kmin given: kmax is kmin + n w with the largest n below k_N = 32 k_F, here n = 31
    m = mock((64, 64, 64), kmin=0.75 * k_F)
    assert m.kmax == pytest.approx(31.75 * k_F, rel=1e-12) and m.nkbin == 31
    m = mock((64, 64, 64), kmin=0.0)  # SIMPLE's default edges i k_F, by setting kmin = 0
    assert m.kmax == pytest.approx(32 * k_F, rel=1e-12) and m.nkbin == 32
    # kmax given: kmin = k_F / 2 and bins of about k_F
    m = mock((64, 64, 64), kmax=20.2 * k_F)
    assert m.kmin == pytest.approx(0.5 * k_F, rel=1e-12) and m.nkbin == 20
    # kmin within one bin width of k_N, or above it, and no kmax: no default bin fits
    for kmin in [31.7 * k_F, 40 * k_F]:
        with pytest.raises(ValueError, match="no room for a default k bin") as error:
            mock((64, 64, 64), kmin=kmin)
        assert f"kmin = {kmin:.6g} h/Mpc" in str(error.value) and "k_N = 0.392699 h/Mpc" in str(error.value)
    assert mock((64, 64, 64), kmin=31.7 * k_F, kmax=32 * k_F, nkbin=2).nkbin == 2  # with kmax given: used
    with pytest.raises(ValueError, match="must be below kmax"):  # the error of a given kmax
        mock((64, 64, 64), kmin=0.3, kmax=0.2)
    # nkbin given: the default range in that many bins
    m = mock((64, 64, 64), nkbin=5)
    assert (m.kmin, m.kmax) == pytest.approx((0.5 * k_F, 31.5 * k_F), rel=1e-12) and m.nkbin == 5


def test_first_bin_of_a_mock():
    # One mock of config 1 on 16^3 cells of 8 Mpc/h (128 Mpc/h box), seed 1,
    # galaxy map: 7 bins, and the first holds the 6 modes at k_F, the 12 at
    # sqrt(2) k_F (sqrt(3) = 1.73 is in the second bin), so its mean k is
    # (6 + 12 sqrt(2)) / 18 k_F. Before, the first bin was the k = 0 mode (k = 0)
    m = mock((16, 16, 16), run_pk={"n_gal": True})
    out = m.simulate(1)
    k_F = 2 * np.pi / 128
    k = np.asarray(out["k"])
    assert k.shape == (7,) and np.all(np.isfinite(k)) and np.all(np.isfinite(np.asarray(out["n_gal_P0"])))
    assert k[0] == pytest.approx((6 + 12 * np.sqrt(2)) / 18 * k_F, rel=1e-6)
    assert np.all(np.diff(k) > 0.8 * k_F)

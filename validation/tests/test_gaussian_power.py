"""Tests of the xi(r) and P_G(k) tables of simple_jax.gaussian_power.

The tables are those of lognormal_galaxies' compute_xi and calc_pkG (branch
intensity-mapping, bb7334c), with the same cuts, grids, rounding and dropped
rows, but integrated with FFTLog instead of Ooura's intdeo. Three kinds of
test:

* analytic pairs, which need no reference: a Gaussian, and a sharp cut at
  K_CUT as in compute_xi;
* scipy's QUADPACK on config 1's input P(k), example_pk.dat: FFTLog agrees
  with it to ~1e-8 relative (the tolerance here is 1e-6);
* the C++ tables for config 1, stored in
  references/generator_tables_realspace_unsmoothed.h5. The C++ code itself is
  off by up to 1.3e-3 in P_G on the k range of config 1's grid (QUADPACK
  agrees with FFTLog, not with the C++), so these tests use 2e-3.

Config 1: 64^3 cells in a 512 Mpc/h box, b = 1.5, matter b = 1. Its grid has
|k| from k_F = 2 pi / 512 = 0.0123 to sqrt(3) k_N = 0.680 h/Mpc, where k_N =
pi 64 / 512 is the Nyquist frequency; P_G is tested on that range.
"""
import os
import warnings

import h5py
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

from simple_jax import gaussian_power as gp

pytestmark = pytest.mark.fast

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K_IN, P_IN = np.loadtxt(os.path.join(HERE, "inputs", "example_pk.dat"), unpack=True)
BIAS = 1.5  # config 1
K_F, K_MAX = 2 * np.pi / 512, np.sqrt(3) * np.pi * 64 / 512  # k range of config 1's grid
TOL_CPP = 2e-3  # the C++ integration error, see above


def cpp_tables():
    with h5py.File(os.path.join(HERE, "references", "generator_tables_realspace_unsmoothed.h5"), "r") as f:
        return {key: f[key][()] for key in f}


def test_hankel_gaussian_pair():
    """P(k) = A exp(-k^2 R^2 / 2) and xi(r) = A (2 pi)^(-3/2) R^(-3) exp(-r^2 / 2 R^2)
    are a transform pair, in both directions."""
    A, R = 1e4, 10.0
    x, i0 = gp.log_grid(0.0, 0.001)
    xi_exact = lambda r: A * (2 * np.pi)**-1.5 * R**-3 * np.exp(-r**2 / (2 * R**2))
    P_exact = lambda k: A * np.exp(-k**2 * R**2 / 2)
    r, xi = gp.hankel_j0(x**3 * P_exact(x) / (2 * np.pi**2), x)  # xi(r)
    k, P = gp.hankel_j0(4 * np.pi * x**3 * xi_exact(x), x)  # and back
    # 4 decades on either side of the grid's centre, as the tables use, where
    # P or xi > 4e-6 of its maximum
    on = (r > 1e-4) & (r < 5 * R)
    assert np.allclose(xi[on], xi_exact(r[on]), rtol=1e-8, atol=0)
    on = (k > 1e-4) & (k < 5 / R)
    assert np.allclose(P[on], P_exact(k[on]), rtol=1e-8, atol=0)


def test_correlation_function_sharp_cut():
    """For P = 1 up to K_CUT and 0 above, xi(r) = (sin Kr - Kr cos Kr) / (2 pi^2 r^3).
    This checks the half weight at the cut: a cut half a grid step off moves
    xi(r -> 0) = K^3 / (6 pi^2) by 5e-5. The FFTLog error on the oscillation
    cos(K_CUT r) that the cut adds grows as r^2 (5e-7 of its amplitude
    K_CUT / (2 pi^2 r^2) below r = 1 Mpc/h, 5e-4 at 20 Mpc/h), so the test
    stops at 1 Mpc/h. In config 1, P(K_CUT) = 1.2e-4 (Mpc/h)^3, so there the
    oscillation is below 6e-4 / r^2 and the error below 1e-9 at all r."""
    k_in = np.geomspace(1e-6, 1e4, 1000)
    xi = gp.correlation_function(k_in, np.ones_like(k_in))
    Kr = gp.K_CUT * gp.R_TABLE
    exact = (np.sin(Kr) - Kr * np.cos(Kr)) / (2 * np.pi**2 * gp.R_TABLE**3)
    envelope = gp.K_CUT / (2 * np.pi**2 * gp.R_TABLE**2)  # amplitude of the oscillation
    on = gp.R_TABLE < 1
    assert np.all(np.abs(xi - exact)[on] <= 1e-5 * (np.abs(exact) + envelope)[on])


def test_gaussian_power_gaussian_pair():
    """With b^2 xi = exp(xi_G) - 1 and xi_G = A exp(-r^2 / 2 R^2), calc_pkG's
    P_G is A (2 pi)^(3/2) R^3 exp(-k^2 R^2 / 2). This checks the spline in r,
    ln(1 + b^2 xi), the bias and the 4 pi."""
    A, R, b = 0.5, 10.0, 2.0
    xi = np.expm1(A * np.exp(-gp.R_TABLE**2 / (2 * R**2))) / b**2
    k, P_G = gp.gaussian_power(gp.R_TABLE, xi, b)
    exact = A * (2 * np.pi)**1.5 * R**3 * np.exp(-k**2 * R**2 / 2)
    on = k < 0.5
    assert np.allclose(P_G[on], exact[on], rtol=1e-6, atol=0)


def test_gaussian_power_sharp_cut():
    """For ln(1 + b^2 xi) = A up to R_MAX and 0 above,
    P_G(k) = 4 pi A (sin kR - kR cos kR) / k^3 with R = 10^4 Mpc/h. This checks
    the cut at R_MAX, as the sharp-cut test of xi does for K_CUT. The test
    stops at kR = 100 (k = 0.01 h/Mpc), as that one does. Its error is 1.6e-10
    of the envelope; without the half weight at R_MAX it would be 1.6e-7 (the
    weight matters little here, since j0(kR) is small for kR > 3)."""
    A, b, R = 0.1, 1.5, 1e4
    k, P_G = gp.gaussian_power(gp.R_TABLE, np.full(1000, np.expm1(A) / b**2), b)
    exact = 4 * np.pi * A * (np.sin(k * R) - k * R * np.cos(k * R)) / k**3
    envelope = 4 * np.pi * A * R**2 / k**2  # amplitude of the oscillation
    on = k < 0.01
    assert np.all(np.abs(P_G - exact)[on] <= 2e-8 * (np.abs(exact) + envelope)[on])


def test_matches_quadpack():
    """xi(r) and P_G(k) for config 1 agree with scipy's QUADPACK (QAWO, the
    sine weight), at a few r and k."""
    lnP = CubicSpline(np.log(K_IN), np.log(P_IN), bc_type="natural")
    xi = gp.correlation_function(K_IN, P_IN)
    edges = np.geomspace(K_IN[0], gp.K_CUT, 25)
    for j in [0, 300, 500, 600]:  # r = 3.2e-4, 0.081, 3.2, 20 Mpc/h
        r = gp.R_TABLE[j]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # QUADPACK warns about its own error estimate
            s = sum(quad(lambda k: k * np.exp(lnP(np.log(k))), a, c, weight="sin", wvar=r,
                         limit=200, epsabs=0, epsrel=1e-10)[0] for a, c in zip(edges[:-1], edges[1:]))
        assert xi[j] == pytest.approx(s / (2 * np.pi**2 * r), rel=1e-6)
    # P_G from the stored C++ xi table, so that only the second integral is tested
    ref = cpp_tables()
    k, P_G = gp.gaussian_power(ref["r"], ref["xi"], BIAS)
    xi_spline = CubicSpline(ref["r"], BIAS**2 * ref["xi"], bc_type="natural")
    edges = np.concatenate([[0], ref["r"][25:-1:25]])
    edges = np.append(edges[edges < gp.R_MAX], gp.R_MAX)
    for i in [209, 270, 330]:  # k = 0.0123, 0.050, 0.200 h/Mpc
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = sum(quad(lambda r: r * np.log1p(xi_spline(r)), a, c, weight="sin", wvar=gp.K_TABLE[i],
                         limit=200, epsabs=0, epsrel=1e-10)[0] for a, c in zip(edges[:-1], edges[1:]))
        assert P_G[k == gp.K_TABLE[i]][0] == pytest.approx(4 * np.pi * s / gp.K_TABLE[i], rel=1e-6)


def test_correlation_function_matches_cpp():
    """The rounded xi table vs compute_xi's. The r column is the same to the
    last digit. xi agrees to 1e-2 of max |xi(r' >= r)| below r = 500 Mpc/h;
    the C++ value is off by up to 4e-3 there (QUADPACK agrees with FFTLog),
    and above 500 Mpc/h, where |xi| < 1.3e-6, its relative error grows to
    order 1."""
    ref = cpp_tables()
    (r, xi), _, _ = gp.gaussian_power_tables(K_IN, P_IN, BIAS)
    assert np.array_equal(r, ref["r"])
    assert np.array_equal(xi, gp.round_5_digits(xi))  # xi is written with 5 digits, as E16.5
    envelope = np.maximum.accumulate(np.abs(ref["xi"][::-1]))[::-1]  # max |xi(r' >= r)|
    on = r < 500
    assert np.all(np.abs(xi - ref["xi"])[on] <= 1e-2 * envelope[on])


@pytest.mark.parametrize("tracer", ["galaxies", "matter"])
@pytest.mark.parametrize("xi_from", ["cpp", "jax"])
def test_gaussian_power_matches_cpp(tracer, xi_from):
    """P_G vs calc_pkG's table, for the galaxies (b = 1.5) and the matter
    (b = 1), from the C++ xi table (only calc_pkG is tested) or from the JAX
    one (the whole chain from example_pk.dat). The kept rows are the same up
    to k = K_CUT; above, P_G is at the level of either code's integration
    error and the sign of a row is noise. P_G agrees to TOL_CPP on the k range
    of config 1's grid."""
    ref = cpp_tables()
    b, k_ref, P_ref = (BIAS, ref["k_G"], ref["P_G"]) if tracer == "galaxies" else (1.0, ref["k_mG"], ref["P_mG"])
    if xi_from == "cpp":
        k, P_G = gp.gaussian_power(ref["r"], ref["xi"], b)
    else:
        _, galaxies, matter = gp.gaussian_power_tables(K_IN, P_IN, BIAS)
        k, P_G = galaxies if tracer == "galaxies" else matter
    assert np.all(P_G > 0)  # rows with P_G <= 0 are dropped
    assert np.allclose(k[k <= gp.K_CUT], k_ref[k_ref <= gp.K_CUT], rtol=1e-9, atol=0)  # 10 digits in the file
    on = (k_ref >= K_F) & (k_ref <= K_MAX)
    assert np.allclose(P_G[k <= gp.K_CUT][on[k_ref <= gp.K_CUT]], P_ref[on], rtol=TOL_CPP, atol=0)


def test_reference_is_the_pipeline_table():
    """The stored galaxy table is the one lognormal_galaxies wrote for the
    stored config-1 ensemble (realspace_unsmoothed.h5)."""
    ref = cpp_tables()
    with h5py.File(os.path.join(HERE, "references", "realspace_unsmoothed.h5"), "r") as f:
        assert np.array_equal(f["k_G"][()], ref["k_G"]) and np.array_equal(f["P_G"][()], ref["P_G"])

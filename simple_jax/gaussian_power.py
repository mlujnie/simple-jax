"""The Gaussian power spectrum P_G(k) of lognormal_galaxies, from the input P(k).

lognormal_galaxies (branch intensity-mapping, bb7334c; Agrawal et al. 2017,
JCAP 10, 003) makes a lognormal field delta = exp(G - sigma^2/2) - 1 from a
Gaussian field G. For delta to have the correlation function b^2 xi(r), G must
have xi_G(r) = ln(1 + b^2 xi(r)). The generator computes, before any random
number is drawn,

    xi(r)  = 1/(2 pi^2) int_{k_1}^{k_cut} P(k) k^2 j0(kr) dk          (compute_xi.f90)
    P_G(k) = 4 pi int_0^{r_max} ln(1 + b^2 xi(r)) r^2 j0(kr) dr        (calc_pkG.cpp)

with j0(x) = sin(x)/x, and SIMPLE runs calc_pkG for the galaxies (b = bias)
and for the matter (b = 1). This module copies the numerical choices of those
programs, as Maja decided (2026-10-30):

* P(k) is a natural cubic spline in (ln k, ln P) through the input file, and
  the integral runs from the file's first k, k_1, to K_CUT = 100 h/Mpc, above
  which P = 0 (compute_xi.f90, kmax_ov_h).
* xi is computed at R_TABLE, r_j = 10^(-3.5 + 8j/1000) Mpc/h, j = 1..1000, and
  written with 5 significant digits (Fortran E16.5); r is rounded too.
* calc_pkG reads that rounded table, makes b^2 xi a natural cubic spline in
  linear r (extrapolated below the first r down to r = 0), sets xi = 0 above
  R_MAX = 10^4 Mpc/h (SIMPLE's rmax), and computes P_G at K_TABLE,
  k_i = 10^(-3.5 + 0.01 i) h/Mpc, i = 0..600. Rows with P_G <= 0 are dropped.

Only the integration method differs (and pi: compute_xi.f90 uses
3.1415926535 in 2 pi^2, which moves xi by 6e-11; this module uses np.pi).
The C++ code uses Ooura's double-exponential rule for oscillatory integrals
(intdeo, tolerance 1e-8).
With the sharp cuts at K_CUT and R_MAX it is off by up to ~1e-3 (checked
against scipy's QUADPACK for config 1, see the tests). Here both integrals are
done with FFTLog (Hamilton 2000, MNRAS 312, 257, arXiv:astro-ph/9905191,
appendix). For config 1 it agrees with QUADPACK to 1e-7 in P_G on the k range
of the grid, and in xi to 1e-8 relative below r = 10 Mpc/h and to 7e-10
absolute up to r = 1000 Mpc/h. Above 1000 Mpc/h, where |xi| < 1e-8, the two
differ by up to 5e-10 (which one is closer is not known); this moves P_G by
2e-5 on the grid's k range. The tables are
computed once per input P(k), outside the random loop, so this module uses
numpy and scipy in float64: JAX has no complex log-gamma and no cubic spline,
and speed does not matter here.

FFTLog. Both integrals are G(y) = int_0^inf F(x) j0(xy) dx/x, with
F(k) = k^3 P(k) / (2 pi^2) for xi(r), and F(r) = 4 pi r^3 ln(1 + b^2 xi(r))
for P_G(k). Sample F on N log-spaced points x_n = x_0 e^{n D}, and write
F(x) x^{-q} as a Fourier series in ln x of period N D:

    F(x) x^{-q} = sum_m c_m (x / x_0)^{i w_m},   w_m = 2 pi m / (N D),
    c_m = (1/N) sum_n F(x_n) x_n^{-q} e^{-2 pi i m n / N}.

Each power law has an exact transform,

    int_0^inf x^{q + i w} j0(xy) dx/x = y^{-(q + i w)} M(q + i w),
    M(z) = int_0^inf t^{z-1} j0(t) dt = sqrt(pi) 2^{z-2} Gamma(z/2) / Gamma((3-z)/2),

valid for 0 < Re z < 2 (M(1) = int sin(t)/t dt = pi/2). So on the output
points y_j = y_0 e^{j D},

    G(y_j) = y_j^{-q} sum_m c_m M(q + i w_m) (x_0 y_0)^{-i w_m} e^{-2 pi i m j / N},

which is one more discrete Fourier transform. Here y_0 = 1 / x_{N-1}, so that
x_n y_{N-1-n} = 1. The series is periodic in ln x, so F x^{-q} and G y^q must
be close to 0 at both ends of the grid: the grids span 16 decades, F is 0
outside the integration range, and q = 1. A sharp cut that falls on a grid
point gets half its value there: a Fourier series converges to the mean of
the two sides at a jump, so the cut then sits exactly at that point.

All k are in h/Mpc, r in Mpc/h, xi is dimensionless and P(k), P_G(k) are in
(Mpc/h)^3.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import loggamma

K_CUT = 100.0  # h/Mpc; P(k) = 0 above (compute_xi.f90, kmax_ov_h)
R_MAX = 1e4  # Mpc/h; xi(r) = 0 above (SIMPLE's rmax for calc_pkG)
R_TABLE = 10.0**(-3.5 + 8 * np.arange(1, 1001) / 1000)  # r_j of compute_xi.f90
K_TABLE = 10.0**(0.01 * np.arange(601) - 3.5)  # k_i of calc_pkG.cpp
SUB = 512  # FFTLog points per step of the output table
DECADES = 8  # the FFTLog grid spans this many decades on each side of the table's centre


def hankel_j0(F, x, q=1.0):
    """G(y) = int_0^inf F(x) j0(xy) dx/x by FFTLog, from F sampled on the
    log-spaced points x. Returns y = 1 / x[::-1] and G(y)."""
    N = len(x)
    D = np.log(x[1] / x[0])  # log spacing
    y = 1 / x[::-1]
    c = np.fft.rfft(F * x**-q) / N  # c_m for m = 0 .. N/2
    w = 2 * np.pi * np.arange(len(c)) / (N * D)
    z = q + 1j * w
    M = np.sqrt(np.pi) * 2**(z - 2) * np.exp(loggamma(z / 2) - loggamma((3 - z) / 2))
    u = M * (x[0] * y[0])**(-1j * w)
    if N % 2 == 0:
        u[-1] = u[-1].real  # the m = N/2 term stands for +N/2 and -N/2
    # sum over m = -N/2 .. N/2 - 1 of c_m u_m e^{-2 pi i m j / N}, with c_{-m} u_{-m}
    # the complex conjugate of c_m u_m since F is real: N times irfft of conj(c u)
    return y, y**-q * N * np.fft.irfft(np.conj(c * u), N)


def log_grid(centre, step):
    """Points 10^(centre + step n) for n = -N/2 .. N/2 - 1, spanning
    2 DECADES, and the index of 10^centre."""
    n = int(round(DECADES / step))
    return 10.0**(centre + step * np.arange(-n, n)), n


def correlation_function(k_in, P_in):
    """xi(r) at R_TABLE from the input table P_in(k_in), as compute_xi.f90,
    before the rounding to 5 digits."""
    if k_in[-1] < K_CUT:
        raise ValueError("the input P(k) must reach k = 100 h/Mpc")  # the Fortran would extrapolate
    lnP = CubicSpline(np.log(k_in), np.log(P_in), bc_type="natural")
    # input grid in k such that the output r = 1/k[::-1] contains R_TABLE
    step = 0.008 / SUB  # R_TABLE has 0.008 decades per step
    r, i0 = log_grid(np.log10(R_TABLE[499]), step)
    k = 1 / r[::-1]
    # weight: 1 inside [k_1, K_CUT), 1/2 at K_CUT, 0 outside
    weight = np.where(np.isclose(k, K_CUT, rtol=1e-12), 0.5, (k >= k_in[0]) & (k < K_CUT))
    P = np.exp(lnP(np.clip(np.log(k), np.log(k_in[0]), np.log(K_CUT))))
    r, xi = hankel_j0(weight * k**3 * P / (2 * np.pi**2), k)
    return xi[i0 + SUB * (np.arange(1, 1001) - 500)]  # at R_TABLE


def round_5_digits(x):
    """x rounded to 5 significant digits, as the Fortran format E16.5."""
    return np.array([float("%.4e" % v) for v in x])


def gaussian_power(r, xi, bias):
    """k and P_G(k) at the K_TABLE rows with P_G > 0, from the (rounded) table
    xi(r) and the linear bias, as calc_pkG.cpp."""
    xi_spline = CubicSpline(r, bias**2 * xi, bc_type="natural")  # linear r, extrapolated
    # input grid in r such that the output k = 1/r[::-1] contains K_TABLE
    step = 0.01 / SUB  # K_TABLE has 0.01 decades per step
    k, i0 = log_grid(np.log10(K_TABLE[300]), step)
    r = 1 / k[::-1]
    # weight: 1 below R_MAX, 1/2 at R_MAX, 0 above
    weight = np.where(np.isclose(r, R_MAX, rtol=1e-12), 0.5, r < R_MAX)
    xi_G = np.log1p(xi_spline(np.minimum(r, R_MAX)))  # ln(1 + b^2 xi)
    k, P_G = hankel_j0(weight * 4 * np.pi * r**3 * xi_G, r)
    P_G = P_G[i0 + SUB * (np.arange(601) - 300)]  # at K_TABLE
    return K_TABLE[P_G > 0], P_G[P_G > 0]


def gaussian_power_tables(k_in, P_in, bias):
    """The three tables SIMPLE makes with lognormal_galaxies: the rounded
    (r, xi), and (k, P_G) for the galaxies (bias) and for the matter (b = 1)."""
    r = round_5_digits(R_TABLE)
    xi = round_5_digits(correlation_function(k_in, P_in))
    return (r, xi), gaussian_power(r, xi, bias), gaussian_power(r, xi, 1.0)

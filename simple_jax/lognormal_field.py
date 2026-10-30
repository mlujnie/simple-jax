"""The Gaussian and lognormal density fields of lognormal_galaxies, and its
velocities, in JAX.

A copy of stages 3 to 5 of gen_Poisson_mock_LogNormal.cpp (branch
intensity-mapping, bb7334c; Agrawal et al. 2017, JCAP
10, 003), L120-150, L248-526 and L577-612, with use_cpkG = 0 as SIMPLE runs it:

grid    cubic cells of side D = max(L)/nmax, n_i = ceil(nmax L_i / max(L))
        cells along axis i, so the box is D n_i, which can be larger than L_i
modes   on the rfft half grid, G~_g(k) a Gaussian random field with
        <|G~_g(k)|^2> = V P_G,g(|k|), V = the box volume, and G~(0) = 0; the
        matter modes from the same random numbers, G~_m = G~_g sqrt(P_G,m / P_G,g)
field   G(x) = (1/V) sum_k G~(k) e^{ik.x}, over all modes of the grid
delta   delta(x) = exp(G(x) - sigma^2/2) - 1, with sigma^2 the variance of this
        realization's G over the grid's cells
v       v~(k) = i aH f(k) k/k^2 delta~_m(k) from the lognormal matter density,
        delta~_m = (V/N) sum_x delta_m(x) e^{-ik.x}, and v(x) = (1/V) sum_k
        v~(k) e^{ik.x}, in km/s. On the k_z = 0 and k_N planes, v~_i at the
        Nyquist index of axis i is set to 0, which the C++ code's c2r FFT does
        implicitly (validation/tests/test_velocities.py)

P_G(k) is a natural cubic spline in linear k through the tables of
simple_jax.gaussian_power, as the C++ code's GSL cspline. GSL stops if a |k|
is outside the table, and the C++ code takes the square root of a negative
spline value without a check; power_on_grid raises an error in both cases.

How the modes are drawn. The C++ code draws Re and Im of each mode from
N(0, V P_G / 2), sets the modes on the k_z = 0 (and, for even n_z, k_z =
k_N) plane to be Hermitian, G~(-k) = G~(k)*, and draws the self-conjugate
modes (-k = k on the grid) as real numbers from N(0, V P_G). Here the same
distribution comes from the FFT of real white noise: for N cells of
independent w(x) ~ N(0, 1),

    w~(k) = sum_x w(x) e^{-ik.x},   Var(Re w~) = sum_x cos^2(k.x) = N/2,
    Var(Im w~) = N/2, Cov(Re, Im) = -sum_x cos sin = 0,

for every mode that is not self-conjugate (the sums of cos(2k.x) and
sin(2k.x) over the grid vanish unless 2k = 0 on the grid). Different modes
are independent (unless k' = -k): E[w~(k) w~(k')*] = sum_x e^{-i(k-k').x}
= N delta_{k,k'} and E[w~(k) w~(k')] = N delta_{k,-k'}, and the w~ are linear
in the Gaussian w, so jointly Gaussian, and uncorrelated jointly Gaussian
variables are independent. w~(-k) = w~(k)* holds automatically, and a
self-conjugate mode is real with variance N. So G~ = w~ sqrt(V P_G / N) has
exactly the distribution of the C++ modes. The random numbers differ from the
C++ mt19937 stream; one key, fold_in(key(seed), GAUSSIAN_MODES_STAGE), with
the stage number kept in simple_jax.catalog, gives the same field for the same
seed on every run.

Lengths are in Mpc/h, k in h/Mpc, P_G in (Mpc/h)^3; G and delta are
dimensionless. The C++ code uses pi = 3.14159265358979 for k; this module
uses np.pi (a relative difference of 1e-15 in k).
"""
import jax
import numpy as np
from scipy.interpolate import CubicSpline

from simple_jax.catalog import GAUSSIAN_MODES_STAGE  # one key per random step

jax.config.update("jax_enable_x64", True)  # float64 everywhere
import jax.numpy as jnp  # noqa: E402


def grid(lengths, nmax):
    """The C++ code's grid for box lengths (L_x, L_y, L_z) and nmax: the
    number of cells along each axis, and the box lengths D n_i."""
    lengths = np.asarray(lengths, dtype=float)
    shape = tuple(int(np.ceil(nmax * L / lengths.max())) for L in lengths)
    return shape, lengths.max() / nmax * np.array(shape)


def wavenumbers(shape, box):
    """|k| of each mode of the rfft half grid."""
    kx, ky, kz = (2 * np.pi * np.fft.fftfreq(n, L / n) for n, L in zip(shape, box))
    kz = np.abs(kz[:shape[2] // 2 + 1])  # rfft keeps k_z >= 0 (k_N is +k_N, as in the C++)
    return np.sqrt(kx[:, None, None]**2 + ky[None, :, None]**2 + kz[None, None, :]**2)


def power_on_grid(k_table, P_table, shape, box):
    """P_G(|k|) on the rfft half grid from a (k, P_G) table of
    simple_jax.gaussian_power, a natural cubic spline in linear k; 0 at k = 0."""
    k = wavenumbers(shape, box)
    k_modes = k[k > 0]
    if k_modes.min() < k_table[0] or k_modes.max() > k_table[-1]:
        raise ValueError("the grid's |k| reaches outside the P_G table")  # GSL would stop
    P = np.zeros(k.shape)
    P[k > 0] = CubicSpline(k_table, P_table, bc_type="natural")(k_modes)
    if np.any(P < 0):
        raise ValueError("the P_G spline is negative on the grid")  # the C++ would take sqrt(P < 0)
    return P


def gaussian_modes(seed, shape, box, P_g, P_m):
    """G~_g and G~_m on the rfft half grid, from P_G,g and P_G,m on that grid
    (power_on_grid): the FFT of white noise times sqrt(V P_G / N)."""
    key = jax.random.fold_in(jax.random.key(seed), GAUSSIAN_MODES_STAGE)
    w = jnp.fft.rfftn(jax.random.normal(key, shape))  # w~(k), see the module docstring
    V, N = np.prod(box), np.prod(shape)
    return w * jnp.sqrt(P_g * V / N), w * jnp.sqrt(P_m * V / N)  # P_G(0) = 0 sets G~(0) = 0


def gaussian_field(modes, shape, box):
    """G(x) = (1/V) sum_k G~(k) e^{ik.x}; irfftn divides by N, so times N/V."""
    return jnp.fft.irfftn(modes, s=shape) * (np.prod(shape) / np.prod(box))


def lognormal(G):
    """delta = exp(G - sigma^2/2) - 1, with sigma^2 the variance of G over the grid."""
    return jnp.exp(-G.var() / 2) * jnp.exp(G) - 1


def wavevectors(shape, box):
    """k_x, k_y, k_z of each mode of the rfft half grid, shaped to broadcast
    against it. On an even axis the Nyquist index n/2 gets -k_N in x and y and
    +k_N in z, as in the C++ code; on an odd axis the frequencies are the
    correct ones of np.fft.fftfreq, unlike the C++ (test_lognormal_field.py)."""
    kx, ky, kz = (2 * np.pi * np.fft.fftfreq(n, L / n) for n, L in zip(shape, box))
    kz = np.abs(kz[:shape[2] // 2 + 1])
    return kx[:, None, None], ky[None, :, None], kz[None, None, :]


def velocity_factor(k_table, f_table, aH, shape, box):
    """i aH f(|k|) k/k^2 on the rfft half grid, for each axis (shape 3 x the
    half grid), 0 at k = 0 and for the Nyquist components below. f(k) is a natural cubic spline in linear k
    through the (k, f) table, as the C++ code's GSL cspline of its f(k) file;
    aH in km/s/(Mpc/h), so that the velocities are in km/s."""
    k = wavenumbers(shape, box)
    k_modes = k[k > 0]
    if k_modes.min() < k_table[0] or k_modes.max() > k_table[-1]:
        raise ValueError("the grid's |k| reaches outside the f(k) table")  # GSL would stop
    f = np.zeros(k.shape)
    f[k > 0] = CubicSpline(k_table, f_table, bc_type="natural")(k_modes)
    k2 = np.where(k > 0, k**2, 1.0)  # at k = 0, f = 0 gives a factor 0 instead of 0/0
    factor = np.stack([1j * aH * f * k_i / k2 for k_i in np.broadcast_arrays(*wavevectors(shape, box))])
    # On the planes k_z = 0 and k_N, which hold both k and -k, k_i at the Nyquist
    # index of axis i is the same for k and -k, so i k_i delta~ is anti-Hermitian
    # there. The C++ code's c2r FFT keeps only the Hermitian part, which is 0, so
    # these factors are set to 0 here, and the modes passed to irfftn are Hermitian.
    planes = [0] + ([shape[2] // 2] if shape[2] % 2 == 0 else [])
    if shape[0] % 2 == 0:
        factor[0, shape[0] // 2, :, planes] = 0
    if shape[1] % 2 == 0:
        factor[1, :, shape[1] // 2, planes] = 0
    if shape[2] % 2 == 0:
        factor[2, :, :, shape[2] // 2] = 0
    return factor


def velocity_modes(delta_m, factor, box):
    """v~(k) = i aH f(k) k/k^2 delta~_m(k) for each axis, from the matter
    density delta_m(x) and velocity_factor. delta~_m(k) = (V/N) sum_x
    delta_m(x) e^{-ik.x}, the rfftn times the cell volume, as in the C++."""
    return factor * (jnp.fft.rfftn(delta_m) * (np.prod(box) / delta_m.size))


def velocity_field(v_modes, shape, box):
    """v(x) = (1/V) sum_k v~(k) e^{ik.x} for each axis, as an n_x x n_y x n_z x 3
    array (the C++ velocity file's order), with gaussian_field's transform."""
    return jnp.stack([gaussian_field(v, shape, box) for v in v_modes], axis=-1)

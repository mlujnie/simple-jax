"""The Gaussian and lognormal density fields of lognormal_galaxies, and its
velocities, in JAX.

A copy of stages 3 to 5 of gen_Poisson_mock_LogNormal.cpp (branch
intensity-mapping; Agrawal et al. 2017, JCAP
10, 003), L120-150, L248-526 and L577-612, with use_cpkG = 0 as SIMPLE runs it:

grid    cubic cells of side D = max(L)/nmax, n_i = ceil(nmax L_i / max(L))
        cells along axis i, so the box is D n_i, which can be larger than L_i
        (grid; a ratio within a relative 1e-9 above a whole number is taken
        as that number, unlike in the C++ code, see grid). A mock
        (simple_jax.mock) does not use this rule: its mesh has
        cubic cells (cubic_cell), and the generator works on that mesh
modes   on the rfft half grid, G~_g(k) a Gaussian random field with
        <|G~_g(k)|^2> = V P_G,g(|k|), V = the box volume, and G~(0) = 0; the
        matter modes from the same random numbers, G~_m = G~_g sqrt(P_G,m / P_G,g)
field   G(x) = (1/V) sum_k G~(k) e^{ik.x}, over all modes of the grid
delta   delta(x) = exp(G(x) - sigma^2/2) - 1, with sigma^2 the variance of this
        realization's G over the grid's cells
v       v~(k) = i aH f(k) k/k^2 delta~_m(k) from the lognormal matter density,
        delta~_m = (V/N) sum_x delta_m(x) e^{-ik.x}, and v(x) = (1/V) sum_k
        v~(k) e^{ik.x}, in km/s, with v~_i = 0 at the Nyquist index of axis
        i (wavevectors). The C++ code keeps a Nyquist part of v_x and v_y off
        the k_z = 0 and k_N planes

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
C++ mt19937 stream; one key, stage_key(seed, GAUSSIAN_MODES_STAGE), with
the stage number kept in simple_jax.catalog, gives the same field for the same
seed on every run.

Precision: the grids (white noise, modes, G, delta, v) are float32 (complex64
in Fourier space); the tables, |k| and the factors are computed in float64
and rounded to float32 where they multiply a grid. jax.random.normal in
float32 is erf^-1 of a float32 uniform, so every w lies between about -5.42
and 5.22 (the ends of the float32 uniform), which cuts off 1.2e-7 of N(0, 1).

Lengths are in Mpc/h, k in h/Mpc, P_G in (Mpc/h)^3; G and delta are
dimensionless. The C++ code uses pi = 3.14159265358979 for k; this module
uses np.pi (a relative difference of 1e-15 in k).
"""
import jax
import numpy as np
from scipy.interpolate import CubicSpline

from simple_jax.catalog import GAUSSIAN_MODES_STAGE, stage_key  # one key per random step

jax.config.update("jax_enable_x64", True)  # float64 by default; meshes are made float32 explicitly
import jax.numpy as jnp  # noqa: E402


def cubic_cell(box, N_mesh):
    """The side D of the cells of a mesh of N_mesh cells in a box of side
    lengths `box`, if the cells are cubic: box_i / N_mesh_i the same along the
    three axes, up to a relative 1e-9 (the round-off of a unit conversion is
    1e-16). Raises a ValueError otherwise. The generator puts a galaxy at
    (i + u) D in cell i (simple_jax.lognormal_catalog), which is its cell of
    the mesh only if every cell has the side D."""
    cells = np.asarray(box, dtype=float) / np.asarray(N_mesh)
    difference = np.max(np.abs(cells - cells[0])) / cells[0]
    if difference > 1e-9:
        def text(values):  # 12 digits, to show a difference of 1e-9
            return "(" + ", ".join(f"{value:.12g}" for value in values) + ")"
        raise ValueError(
            f"the mesh needs cubic cells: box_size = {text(box)} Mpc/h with N_mesh = {text(N_mesh)} "
            f"has cells of {text(cells)} Mpc/h, which differ by a relative {difference:.3g} (the limit "
            f"is 1e-9). Change box_size or N_mesh so that box_size / N_mesh is the same along the "
            f"three axes: for cells of {cells[0]:.12g} Mpc/h, N_mesh = "
            f"{text(np.asarray(box) / cells[0])} (whole numbers needed), or box_size = "
            f"{text(cells[0] * np.asarray(N_mesh))} Mpc/h.")
    return float(cells[0])


def grid(lengths, nmax):
    """The C++ code's grid for box lengths (L_x, L_y, L_z) and nmax: cubic
    cells of side D = max(L) / nmax, n_i = ceil(nmax L_i / max(L)) cells along
    axis i, and the box lengths D n_i (gen_Poisson_mock_LogNormal.cpp bb7334c,
    L115-131). Used by lognormal_catalog.generate, which takes
    lognormal_galaxies' arguments, and not by a mock.

    One difference from the C++ code: a ratio nmax L_i / max(L) that is above
    a whole number by less than a relative 1e-9 counts as that whole number.
    In floating point the ratio of a box that is a whole number of cells can
    come out one unit in the last place too high, and ceil then adds a cell:
    for L = (200.00000000000006,) * 3 and nmax = 50 the ratio is
    50.00000000000001, and the C++ lines, compiled on their own with g++ on
    x86-64, give 51 cells (a box of 204 Mpc/h). Here it gives 50."""
    lengths = np.asarray(lengths, dtype=float)
    ratios = nmax * lengths / lengths.max()
    shape = tuple(int(n) for n in np.ceil(ratios * (1 - 1e-9)))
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
    key = stage_key(seed, GAUSSIAN_MODES_STAGE)
    w = jnp.fft.rfftn(jax.random.normal(key, shape, jnp.float32))  # w~(k), see the module docstring
    V_over_N = float(np.prod(box) / np.prod(shape))
    # the amplitudes in float64, then float32; P_G(0) = 0 sets G~(0) = 0
    a_g, a_m = (jnp.sqrt(jnp.asarray(P, jnp.float64) * V_over_N).astype(jnp.float32) for P in (P_g, P_m))
    return w * a_g, w * a_m


def gaussian_field(modes, shape, box):
    """G(x) = (1/V) sum_k G~(k) e^{ik.x}; irfftn divides by N, so times N/V. In float32."""
    G = jnp.fft.irfftn(jnp.asarray(modes, jnp.complex64), s=shape)
    return G * float(np.prod(shape) / np.prod(box))  # a Python float keeps float32


# Compiled on its own, so that delta is rounded the same op by op and inside
# jax.jit or jax.vmap (simulate, run_batch). Without it, op by op rounds
# c exp(G) to float32 and then subtracts 1, while XLA fuses the multiply and
# the subtraction and rounds once; about half of the cells then differed by
# one float32 ulp, which can change a cell's Poisson count (project files
# poisson-flips/).
@jax.jit
def lognormal(G):
    """delta = exp(G - sigma^2/2) - 1, with sigma^2 the variance of G over the grid."""
    return jnp.exp(-G.var() / 2) * jnp.exp(G) - 1


def wavevectors(shape, box):
    """k_x, k_y, k_z of each mode of the rfft half grid for a first derivative,
    shaped to broadcast against it. At the Nyquist index n/2 of an even axis
    k_i is 0: on the grid that mode alternates in sign, (-1)^j, so +k_N and -k_N
    describe it equally well and give opposite derivatives, and the usual rule
    for odd-order spectral derivatives sets it to 0 (Driscoll 2022, FD and
    Spectral Methods for PDE, Sec. 6.3). The C++ code uses -k_N in x and y and
    +k_N in z instead. On an odd axis the
    frequencies are the correct ones of np.fft.fftfreq, unlike the C++."""
    kx, ky, kz = (2 * np.pi * np.fft.fftfreq(n, L / n) for n, L in zip(shape, box))
    kz = np.abs(kz[:shape[2] // 2 + 1])
    for k_i, n in zip((kx, ky, kz), shape):
        if n % 2 == 0:
            k_i[n // 2] = 0  # the Nyquist index
    return kx[:, None, None], ky[None, :, None], kz[None, None, :]


def velocity_factor(k_table, f_table, aH, shape, box):
    """i aH f(|k|) k/k^2 on the rfft half grid, for each axis (shape 3 x the
    half grid), 0 at k = 0 and at the Nyquist index of axis i (wavevectors);
    f(|k|) and k^2 use the full |k|. f(k) is a natural cubic spline in linear k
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
    return factor.astype(np.complex64)  # computed in float64, used on the complex64 modes


def velocity_modes(delta_m, factor, box):
    """v~(k) = i aH f(k) k/k^2 delta~_m(k) for each axis, from the matter
    density delta_m(x) and velocity_factor. delta~_m(k) = (V/N) sum_x
    delta_m(x) e^{-ik.x}, the rfftn times the cell volume, as in the C++. In float32."""
    delta_m_tilde = jnp.fft.rfftn(jnp.asarray(delta_m, jnp.float32))
    return factor * (delta_m_tilde * float(np.prod(box) / delta_m.size))  # factor: complex64


def velocity_field(v_modes, shape, box):
    """v(x) = (1/V) sum_k v~(k) e^{ik.x} for each axis, as an n_x x n_y x n_z x 3
    array (the C++ velocity file's order), with gaussian_field's transform."""
    return jnp.stack([gaussian_field(v, shape, box) for v in v_modes], axis=-1)

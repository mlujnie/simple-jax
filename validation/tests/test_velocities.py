"""Tests of the velocities in simple_jax.lognormal_field: v~(k) = i aH f(k)
k/k^2 delta~_m(k) and the velocity grid v(x) of lognormal_galaxies
(gen_Poisson_mock_LogNormal.cpp L577-612, branch intensity-mapping, bb7334c).

The step is deterministic, so the JAX code gets the C++ delta_m (stored in
references/generator_fields.h5) and is compared with the C++ velocity grid
(references/generator_velocities.h5, made by
validation/generator/make_velocity_reference.py) on the two grids of
test_lognormal_field.py: config 1's 64^3 grid in a 512 Mpc/h box, and a
16 x 9 x 11 grid in a 130 x 73.125 x 89.375 (Mpc/h)^3 box. f(k) is the
Eisenstein-Hu f(k) table of compute_pk for config 1 (Planck18, z = 2.2245,
m_nu = 0.06 eV; f = 0.96213 to 0.96271 on the grids' |k|), aH = 100 E(z)/(1 + z) = 103.19
km/s/(Mpc/h) as SIMPLE sets it. The C++ v~ is d3r rfftn(v), with d3r = V/N.

Two sets of modes differ between the codes, on purpose:

Nyquist   v~_i at the Nyquist index n_i/2 of an even axis i. The JAX code sets
          it to 0 (lf.wavevectors; Maja's decision on simple-jax #39). The
          C++ uses k_x = -k_N, k_y = -k_N, k_z = +k_N there. On the planes
          k_z = 0 and k_N, which hold both k and -k, -k then has the same k_i
          as k, so i k_i delta~ is anti-Hermitian; a c2r FFT keeps only the
          Hermitian part (v~(k) + v~(-k)*)/2 of the planes, which is 0 here
          (FFTW 3.3.10 does this). So the C++ v_z has no Nyquist part, but its
          v_x and v_y keep one on the other k_z, with a sign set only by the
          choice of -k_N.
odd axes  the C++ gives index (n - 1)/2 of an odd n_x or n_y the frequency
          -(n + 1)/2 (test_lognormal_field.py); the JAX code uses the right
          one. On the planes the c2r mixes each such mode with its partner,
          so both differ.

test_velocity_modes compares all other modes; test_cpp_nyquist_and_odd_axes
checks that the C++ values on both sets are the ones explained above.

The JAX velocities are float32 (step P16): the C++ delta_m is rounded to
float32 and transformed in float32. So the JAX code is tested to TOL32 =
1e-5 of each test's scale; the largest deviations measured are 1.3e-6 (the
whole chain from delta_m, rms of v), 9.8e-7 (v(x) from the C++ v~) and
8.2e-8 (v~). The C++ against its own formula stays at TOL = 1e-12.
"""
import functools
import os

import h5py
import numpy as np
import pytest
from scipy.interpolate import CubicSpline

lf = pytest.importorskip("simple_jax.lognormal_field")  # skips the module if jax is not installed

pytestmark = pytest.mark.fast

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOL = 1e-12  # float64: the C++ against its own formula
TOL32 = 1e-5  # the JAX float32 velocities (see the top)


@functools.lru_cache()
def setup(grid):
    """shape, box, the C++ delta_m and v(x), the JAX velocity_factor, the f(k) table and aH."""
    refs = os.path.join(HERE, "references")
    with h5py.File(os.path.join(refs, "generator_fields.h5"), "r") as f:
        shape, box = lf.grid(f[grid].attrs["lengths"], int(f[grid].attrs["nmax"]))
        delta_m = f[grid]["delta_m"][()]
    with h5py.File(os.path.join(refs, "generator_velocities.h5"), "r") as f:
        v, k_f, f_k, aH = f[grid]["v"][()], f["k_f"][()], f["f"][()], f.attrs["aH"]
    return shape, box, delta_m, v, lf.velocity_factor(k_f, f_k, aH, shape, box), (k_f, f_k, aH)


def cpp_modes(grid):
    """The C++ v~ = d3r rfftn(v) for each axis, shape 3 x the half grid."""
    shape, box, _, v = setup(grid)[:4]
    return np.moveaxis(np.fft.rfftn(v, axes=(0, 1, 2)), -1, 0) * (np.prod(box) / np.prod(shape))


def planes(shape):
    """The k_z indices of the planes that hold both k and -k: k_z = 0, and k_N for even n_z."""
    return [0] + ([shape[2] // 2] if shape[2] % 2 == 0 else [])


def partner(a):
    """a at (-i0, -i1) mod n, the Hermitian partner of each mode on a plane."""
    return np.roll(a[..., ::-1, ::-1], 1, axis=(-2, -1))


def hermitian_part(modes, shape):
    """What a c2r FFT keeps of half-grid modes: (X(k) + X(-k)*)/2 on the planes, X elsewhere."""
    out = modes.copy()
    for p in planes(shape):
        out[..., p] = (modes[..., p] + np.conj(partner(modes[..., p]))) / 2
    return out


def nyquist(shape, planes_only=False):
    """True for v~_i at the Nyquist index of an even axis i (module docstring);
    with planes_only, only on the planes k_z = 0 and k_N."""
    mask = np.zeros((3, shape[0], shape[1], shape[2] // 2 + 1), bool)
    if shape[0] % 2 == 0:
        mask[0, shape[0] // 2] = True
    if shape[1] % 2 == 0:
        mask[1, :, shape[1] // 2] = True
    if shape[2] % 2 == 0:
        mask[2, :, :, shape[2] // 2] = True
    if planes_only:
        mask[..., [i for i in range(mask.shape[-1]) if i not in planes(shape)]] = False
    return mask


def cpp_k_wrong(shape):
    """True where the C++ code uses a wrong frequency (index (n - 1)/2 of an odd
    n_x or n_y), and on the planes also at the partners of those modes."""
    i0, i1, _ = np.indices((shape[0], shape[1], shape[2] // 2 + 1))
    wrong = ((i0 == shape[0] // 2) & (shape[0] % 2 == 1)) | ((i1 == shape[1] // 2) & (shape[1] % 2 == 1))
    for p in planes(shape):
        wrong[:, :, p] |= partner(wrong[:, :, p])
    return wrong


def cpp_factor(grid):
    """The C++ i aH f(k) k/k^2: frequency (i < n/2) ? i : i - n in x and y, i in
    z, its pi = 3.14159265358979, and the GSL natural cubic spline of f(k)."""
    shape, box, _, _, _, (k_f, f_k, aH) = setup(grid)
    kx, ky = (2 * 3.14159265358979 / L * np.where(np.arange(n) < n // 2, np.arange(n), np.arange(n) - n)
              for n, L in zip(shape[:2], box[:2]))
    kz = 2 * 3.14159265358979 / box[2] * np.arange(shape[2] // 2 + 1)
    k_vec = np.broadcast_arrays(kx[:, None, None], ky[None, :, None], kz[None, None, :])
    k = np.sqrt(sum(k_i**2 for k_i in k_vec))
    f = np.where(k > 0, CubicSpline(k_f, f_k, bc_type="natural")(np.maximum(k, k_f[0])), 0)
    return np.stack([1j * aH * f * k_i / np.where(k > 0, k**2, 1) for k_i in k_vec])


@pytest.mark.parametrize("grid", ["cubic", "odd"])
def test_velocity_modes(grid):
    """v~ = i aH f(k) k/k^2 delta~_m mode by mode: lf.velocity_modes of the C++
    delta_m against the C++ v~, relative to the largest |v~|, on every mode
    but the Nyquist and odd-axis ones (module docstring). The Nyquist
    components are 0 exactly, and the JAX v~ is Hermitian on the planes, so
    jnp.fft.irfftn does not depend on how it treats non-Hermitian input."""
    shape, box, delta_m, _, factor, _ = setup(grid)
    v_jax, v_cpp = np.asarray(lf.velocity_modes(delta_m, factor, box)), cpp_modes(grid)
    scale = np.max(np.abs(v_cpp))
    assert np.max(np.abs(v_jax - v_cpp)[~nyquist(shape) & ~cpp_k_wrong(shape)]) <= TOL32 * scale
    assert np.all(v_jax[nyquist(shape)] == 0)
    assert np.max(np.abs(v_jax - hermitian_part(v_jax, shape))) <= TOL32 * scale


@pytest.mark.parametrize("grid", ["cubic", "odd"])
def test_cpp_nyquist_and_odd_axes(grid):
    """The C++ v~ on every mode is the Hermitian part (what its c2r keeps) of
    the C++ formula with the C++ frequencies: 0 for the Nyquist components on
    the planes, and on the odd grid the wrong frequency of index (n - 1)/2, mixed with the
    partner on the k_z = 0 plane."""
    shape, box, delta_m, _, _, _ = setup(grid)
    v_cpp = cpp_modes(grid)
    expected = hermitian_part(cpp_factor(grid) * np.fft.rfftn(delta_m) * (np.prod(box) / np.prod(shape)), shape)
    assert np.max(np.abs(v_cpp - expected)) <= TOL * np.max(np.abs(v_cpp))
    assert np.max(np.abs(v_cpp[nyquist(shape, planes_only=True) & ~cpp_k_wrong(shape)])) <= TOL * np.max(np.abs(v_cpp))
    assert cpp_k_wrong(shape).any() == (grid == "odd")


@pytest.mark.parametrize("grid", ["cubic", "odd"])
def test_velocity_field(grid):
    """v(x) = (1/V) sum_k v~ e^{ik.x}: lf.velocity_field of the C++ v~
    reproduces the C++ v(x) (the transform and the n_x x n_y x n_z x 3
    order), and on the cubic grid the whole JAX chain from the C++ delta_m
    equals the C++ v(x) without its Nyquist part (the C++ v~ with the Nyquist
    components set to 0), both to TOL32 of the rms of v. The odd grid also
    differs through the C++ odd-axis frequencies, so it has no chain check."""
    shape, box, delta_m, v_cpp, factor, _ = setup(grid)
    v = np.asarray(lf.velocity_field(cpp_modes(grid), shape, box))
    assert v.shape == v_cpp.shape
    assert np.max(np.abs(v - v_cpp)) <= TOL32 * np.std(v_cpp)
    if grid == "cubic":
        v_cpp_no_nyquist = np.asarray(lf.velocity_field(np.where(nyquist(shape), 0, cpp_modes(grid)), shape, box))
        v = np.asarray(lf.velocity_field(lf.velocity_modes(delta_m, factor, box), shape, box))
        assert np.max(np.abs(v - v_cpp_no_nyquist)) <= TOL32 * np.std(v_cpp)


def test_plane_wave():
    """Without the C++: delta_m = A cos(k x) with k = 3 k_F along x gives
    v_x = -aH f(k) A sin(k x) / k and v_y = v_z = 0 (linear continuity,
    div v = -aH f delta_m, so matter falls into the overdensity at x = 0)."""
    shape, box, _, _, factor, (k_f, f_k, aH) = setup("cubic")
    x = np.arange(shape[0]) * box[0] / shape[0]
    k, A = 3 * 2 * np.pi / box[0], 0.1
    delta_m = np.broadcast_to(A * np.cos(k * x)[:, None, None], shape)
    v = np.asarray(lf.velocity_field(lf.velocity_modes(delta_m, factor, box), shape, box))
    f = CubicSpline(k_f, f_k, bc_type="natural")(k)
    expected = -aH * f * A / k * np.sin(k * x)[:, None, None]
    assert np.allclose(v[..., 0], expected, rtol=0, atol=TOL32 * aH * A / k)
    assert np.allclose(v[..., 1:], 0, rtol=0, atol=TOL32 * aH * A / k)


def test_velocity_factor_raises():
    """Where the C++ code would stop (|k| outside the f(k) table), velocity_factor raises."""
    shape, box, _, _, _, (k_f, f_k, aH) = setup("cubic")
    for cut in [k_f > 0.02, k_f < 0.5]:  # the grid's |k| reaches from 0.0123 to 0.68 h/Mpc
        with pytest.raises(ValueError, match="outside"):
            lf.velocity_factor(k_f[cut], f_k[cut], aH, shape, box)

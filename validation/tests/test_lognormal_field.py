"""Tests of simple_jax.lognormal_field: the Gaussian modes G~ and the lognormal
densities delta of lognormal_galaxies (gen_Poisson_mock_LogNormal.cpp,
branch intensity-mapping, bb7334c), with use_cpkG = 0 as SIMPLE runs it.

The C++ modes and densities are stored in references/generator_fields.h5
(made by validation/generator/make_field_reference.py with
dump_intermediates.patch), for two grids:

    cubic   config 1's grid: 64^3 cells in a 512 Mpc/h box (seed 12345)
    odd     box lengths 130 x 70 x 85 Mpc/h with nmax = 16: a 16 x 9 x 11 grid
            in a 130 x 73.125 x 89.375 (Mpc/h)^3 box (seed 678)

Both use config 1's P_G tables (references/generator_tables_realspace_unsmoothed.h5:
galaxies with b = 1.5, from example_pk.dat at z = 2.2245, and matter). The
deterministic steps (G~ to G to delta, the P_G spline, the matter modes) are
compared with the C++; the random modes are tested by their symmetries and
statistics, on the C++ modes and on the JAX ones. The JAX grids are float32
(step P16), so the JAX code is tested to TOL32 = 1e-5, of the scale each test
states; the largest deviations measured are 2.5e-6 (the rfftn's Hermitian
symmetry, cubic grid), 1.3e-6 (delta from the C++ modes, relative to
1 + delta) and 1.8e-7 (the matter-galaxy link). The C++ against itself and
its float64 spline values stay at TOL = 1e-12.

Finding: for an odd number of cells n along x or y, the C++ code gives the
modes with index (n - 1)/2 the frequency -(n + 1)/2 instead of (n - 1)/2
(`(i < n/2) ? i : i - n` with the integer n/2), so they get P_G at a wrong
|k|. On the k_z = 0 plane the C++ draws one member of each pair k, -k and
copies its conjugate to the other, so a pair is wrong there if the drawn
member has index (n - 1)/2: 18 of the 32 plane modes with i_y = 4 or 5 on
the 16 x 9 x 11 grid, besides the 80 with i_y = 4 and k_z > 0. The JAX code
uses the right frequencies, so these tests leave out exactly those 98 C++
modes (cpp_k_correct), and test_cpp_k_on_odd_axes checks the C++ behaviour.
Grids with even n, such as all the validation configs, are not affected; an
odd n comes from an odd nmax or from a non-cubic box.
"""
import functools
import os

import h5py
import numpy as np
import pytest
from scipy import stats as sps
from scipy.interpolate import CubicSpline

from validation import expectation, stats

lf = pytest.importorskip("simple_jax.lognormal_field")  # skips the module if jax is not installed
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

pytestmark = pytest.mark.fast

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOL = 1e-12  # float64: the C++ against itself and the spline
TOL32 = 1e-5  # the JAX float32 grids (see the top)
SEEDS = range(50)  # for the ensemble tests of the JAX code


@functools.lru_cache()
def tables():
    with h5py.File(os.path.join(HERE, "references", "generator_tables_realspace_unsmoothed.h5"), "r") as f:
        return f["k_G"][()], f["P_G"][()], f["k_mG"][()], f["P_mG"][()]


@functools.lru_cache()
def setup(grid):
    """shape, box, P_G,g and P_G,m on the grid, and the stored C++ arrays."""
    with h5py.File(os.path.join(HERE, "references", "generator_fields.h5"), "r") as f:
        g = f[grid]
        ref = {key: g[key][()] for key in g}
        shape, box = lf.grid(g.attrs["lengths"], int(g.attrs["nmax"]))
    k_G, P_G, k_mG, P_mG = tables()
    return shape, box, lf.power_on_grid(k_G, P_G, shape, box), lf.power_on_grid(k_mG, P_mG, shape, box), ref


def modes(code, grid, seed=0):
    """G~_g and G~_m of the C++ (G~_m only for the odd grid) or of the JAX code."""
    shape, box, P_g, P_m, ref = setup(grid)
    if code == "cpp":
        return ref["modes_g"], ref.get("modes_m")
    return tuple(np.asarray(m) for m in lf.gaussian_modes(seed, shape, box, P_g, P_m))


def cpp_k_correct(shape):
    """False on the half-grid modes where the C++ code uses a wrong |k| (see
    the module docstring): x or y index (n - 1)/2 of an odd n. On the planes
    of planes() the C++ draws the member of each pair k, -k with the smaller
    flat index i0 n1 + i1 and copies its conjugate to the other, so there a
    pair is wrong if its drawn member has index (n - 1)/2."""
    i0, i1, _ = np.indices((shape[0], shape[1], shape[2] // 2 + 1))
    wrong = np.zeros(i0.shape, bool)
    for i, n in [(i0, shape[0]), (i1, shape[1])]:
        if n % 2:
            wrong |= i == n // 2
    flat = i0[:, :, 0] * shape[1] + i1[:, :, 0]
    for p in planes(shape):
        drawn_wrong = wrong[:, :, p] & (flat < partner(flat))
        wrong[:, :, p] = drawn_wrong | partner(drawn_wrong)
    return ~wrong


def planes(shape):
    """The k_z indices of the planes that hold both k and -k: k_z = 0, and k_N for even n_z."""
    return [0] + ([shape[2] // 2] if shape[2] % 2 == 0 else [])


def partner(a):
    """a at (-i0, -i1) mod n, the Hermitian partner of each mode on a plane."""
    return np.roll(a[::-1, ::-1], 1, axis=(0, 1))


def independent(shape):
    """The half-grid modes that are complex and independent: all with
    0 < k_z < k_N, and on the planes the one of each pair k, -k with the
    smaller flat index i0 n1 + i1. This leaves out the real, self-conjugate
    modes (-k = k) and k = 0."""
    i0, i1 = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    flat = i0 * shape[1] + i1
    mask = np.ones((shape[0], shape[1], shape[2] // 2 + 1), bool)
    mask[:, :, planes(shape)] = (flat < partner(flat))[:, :, None]
    return mask


def full_grid_sum(P, shape):
    """Sum of P over all modes of the full grid, from the rfft half grid."""
    weight = np.full(P.shape, 2.0)
    weight[:, :, planes(shape)] = 1  # these planes hold k and -k already
    return np.sum(weight * P)


def test_grid():
    """The grid and box from lf.grid are the C++ code's (n read from the
    header of its density file). The largest |k| of lf.wavenumbers is that of
    the frequencies n_i // 2 along each axis, and along each axis of the odd
    grid |k| / k_F is |frequency| index by index: an odd axis has none above
    (n - 1)/2, unlike in the C++ code."""
    for grid in ["cubic", "odd"]:
        shape, box, _, _, ref = setup(grid)
        assert shape == ref["delta_g"].shape
        k_max = np.sqrt(np.sum((2 * np.pi / box * (np.array(shape) // 2))**2))
        assert lf.wavenumbers(shape, box).max() == pytest.approx(k_max, rel=1e-14)
    # |k| along each axis of the odd grid, index by index, in units of k_F
    shape, box = setup("odd")[:2]
    k = lf.wavenumbers(shape, box)
    assert np.allclose(k[:, 0, 0] * box[0] / (2 * np.pi), [0, 1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2, 1], rtol=1e-14)
    assert np.allclose(k[0, :, 0] * box[1] / (2 * np.pi), [0, 1, 2, 3, 4, 4, 3, 2, 1], rtol=1e-14)
    assert np.allclose(k[0, 0, :] * box[2] / (2 * np.pi), [0, 1, 2, 3, 4, 5], rtol=1e-14)
    assert np.array_equal(setup("odd")[1], [130, 73.125, 89.375])  # 8.125 Mpc/h cells


@pytest.mark.parametrize("code, grid", [("cpp", "cubic"), ("cpp", "odd"), ("jax", "cubic"), ("jax", "odd")])
def test_modes_symmetry(code, grid):
    """G~(0) = 0; G~(-k) = G~(k)* on the planes that hold both; the
    self-conjugate modes are real. Exact for the C++, which sets them so;
    to rounding for the JAX rfftn."""
    shape = setup(grid)[0]
    for G in modes(code, grid):
        if G is None:
            continue
        tol = 0 if code == "cpp" else TOL32 * np.sqrt(np.mean(np.abs(G)**2))
        assert G[0, 0, 0] == 0
        p = G[:, :, planes(shape)]
        assert np.max(np.abs(p - np.conj(partner(p)))) <= tol
        self_conjugate = [(i, j) for i in {0, shape[0] // 2} for j in {0, shape[1] // 2}
                          if (2 * i) % shape[0] == 0 and (2 * j) % shape[1] == 0]
        for i, j in self_conjugate:
            assert np.all(np.abs(G[i, j, planes(shape)].imag) <= tol)


@pytest.mark.parametrize("code, grid", [("cpp", "odd"), ("jax", "cubic"), ("jax", "odd")])
def test_matter_galaxy_link(code, grid):
    """With use_cpkG = 0, G~_m = G~_g sqrt(P_G,m / P_G,g) for every mode. For
    the C++ this also checks lf.power_on_grid against GSL's spline (they
    agree to 5e-16). The cubic C++ grid has no stored G~_m; its link is
    checked through delta_m in test_density_from_cpp_modes."""
    shape, _, P_g, P_m, _ = setup(grid)
    G_g, G_m = modes(code, grid)
    on = (P_g > 0) & (cpp_k_correct(shape) if code == "cpp" else True)
    assert np.allclose(G_m[on], G_g[on] * np.sqrt(P_m[on] / P_g[on]), rtol=TOL if code == "cpp" else TOL32,
                       atol=0)


def test_cpp_k_on_odd_axes():
    """The C++ finding of the module docstring: on the odd grid (n_y = 9), the
    modes with i_y = 4 and k_z > 0 have the P_G ratio of k_y = -5 k_F, not
    +4 k_F."""
    shape, box, _, _, ref = setup("odd")
    k_G, P_G, k_mG, P_mG = tables()
    k_F = 2 * np.pi / box[1]
    k = lf.wavenumbers(shape, box)[:, 4, 1:]  # with k_y = 4 k_F
    k_cpp = np.sqrt(k**2 - (4 * k_F)**2 + (5 * k_F)**2)
    ratio = np.sqrt(CubicSpline(k_mG, P_mG, bc_type="natural")(k_cpp) / CubicSpline(k_G, P_G, bc_type="natural")(k_cpp))
    assert np.allclose(ref["modes_m"][:, 4, 1:], ref["modes_g"][:, 4, 1:] * ratio, rtol=TOL, atol=0)


@pytest.mark.parametrize("grid", ["cubic", "odd"])
@pytest.mark.parametrize("tracer", ["g", "m"])
def test_density_from_cpp_modes(grid, tracer):
    """delta from the C++ modes through lf.gaussian_field and lf.lognormal vs
    the C++ delta, relative to 1 + delta. The cubic G~_m is G~_g sqrt(P_G,m / P_G,g)."""
    shape, box, P_g, P_m, ref = setup(grid)
    G = ref["modes_" + tracer] if tracer == "g" or grid == "odd" else ref["modes_g"] * np.sqrt(
        np.divide(P_m, P_g, out=np.zeros(P_g.shape), where=P_g > 0))
    delta = np.asarray(lf.lognormal(lf.gaussian_field(G, shape, box)))
    assert np.allclose(1 + delta, 1 + ref["delta_" + tracer], rtol=TOL32, atol=0)


@pytest.mark.parametrize("code, grid, n_seeds", [("cpp", "cubic", 1), ("jax", "cubic", 1), ("jax", "odd", 20)])
def test_mode_power(code, grid, n_seeds):
    """<|G~|^2> = V P_G: x = |G~|^2 / (V P_G) of each independent complex
    mode is exponentially distributed with mean 1, so the mean of n modes is
    Gamma(n, 1/n). Tested in 10 shells of |k| with equal numbers of modes, the
    smallest p corrected for the 10 shells (Sidak), on one realization (64^3)
    or 20 (the 16 x 9 x 11 grid)."""
    shape, box, P_g, _, _ = setup(grid)
    k = lf.wavenumbers(shape, box)[independent(shape)]
    x = np.concatenate([np.abs(modes(code, grid, seed)[0][independent(shape)])**2
                        / (np.prod(box) * P_g[independent(shape)]) for seed in range(n_seeds)])
    shells = np.array_split(np.argsort(np.tile(k, n_seeds)), 10)
    p = [2 * min(sps.gamma.cdf(x[s].mean(), len(s), scale=1 / len(s)),
                 sps.gamma.sf(x[s].mean(), len(s), scale=1 / len(s))) for s in shells]
    assert -np.expm1(10 * np.log1p(-min(p))) >= stats.ALPHA


@functools.lru_cache()
def jax_ensemble(compiled=False):
    """For SEEDS on the cubic grid: sigma^2 of G_g, the grid mean of delta_g,
    and |delta~|^2 / V of both tracers on the half grid, binned (see binned).
    The fields are made op by op, or, if compiled, under one jax.jit (test
    plan A3, see test_compiled_steps.py)."""
    shape, box, P_g, P_m, _ = setup("cubic")

    def fields(seed):  # sigma^2 of G_g, and delta_g and delta_m
        G_g, G_m = (lf.gaussian_field(G, shape, box) for G in lf.gaussian_modes(seed, shape, box, P_g, P_m))
        return G_g.var(), lf.lognormal(G_g), lf.lognormal(G_m)

    if compiled:
        fields = jax.jit(fields)
    out = {"sigma2": [], "mean": [], "P_g": [], "P_m": []}
    for seed in SEEDS:
        sigma2, delta_g, delta_m = fields(seed)
        for tracer, delta in zip("gm", (np.asarray(delta_g), np.asarray(delta_m))):
            out["P_" + tracer].append(binned(np.abs(np.fft.rfftn(delta))**2 * np.prod(box) / np.prod(shape)**2))
        out["sigma2"].append(float(sigma2))
        out["mean"].append(np.asarray(delta_g).mean())
    return {key: np.array(value) for key, value in out.items()}


def binned(P):
    """Mean of P (on the cubic grid's half grid) in 10 bins of |k| from k_F to k_N."""
    shape, box = setup("cubic")[:2]
    edges = np.linspace(2 * np.pi / box[0], np.pi * shape[0] / box[0], 11)
    i = np.digitize(lf.wavenumbers(shape, box), edges)
    return np.array([P[i == b].mean() for b in range(1, 11)])


@pytest.mark.parametrize("compiled", [False, True], ids=["op by op", "jit"])
def test_grid_variance(compiled):
    """<sigma^2> of G over the grid = (1/V^2) sum_k <|G~(k)|^2> = (1/V) sum_k P_G
    over all modes of the full grid but k = 0 (Parseval). One-sample t test of
    the 50 sigma^2."""
    shape, box, P_g, _, _ = setup("cubic")
    expected = full_grid_sum(P_g, shape) / np.prod(box)
    assert sps.ttest_1samp(jax_ensemble(compiled)["sigma2"], expected).pvalue >= stats.ALPHA


@pytest.mark.parametrize("compiled", [False, True], ids=["op by op", "jit"])
def test_lognormal_transform(compiled):
    """delta = exp(G - sigma^2/2) - 1 cell by cell, with sigma^2 the variance
    of this G, so 1 + delta is lognormal since G is Gaussian (no separate PDF
    test), to TOL32 (1 + |delta|): delta is float32 (measured: at most 1.5e-7);
    and the grid mean of delta is 0 within its scatter over 50 seeds (t test),
    with delta made op by op or compiled."""
    shape, box, P_g, P_m, _ = setup("cubic")
    G = lf.gaussian_field(lf.gaussian_modes(0, shape, box, P_g, P_m)[0], shape, box)  # float32
    G64 = np.asarray(G, float)
    assert np.allclose(lf.lognormal(G), np.expm1(G64 - np.var(G64) / 2), rtol=TOL32, atol=TOL32)
    assert sps.ttest_1samp(jax_ensemble(compiled)["mean"], 0).pvalue >= stats.ALPHA


def test_lognormal_same_compiled():
    """delta of both tracers op by op is bit for bit the delta of the same
    steps under jax.jit, one seed per call, and under jax.jit(jax.vmap),
    three seeds in one call (cubic grid, seeds 0-2). Each cell's Poisson
    count is drawn from nbar (1 + delta_g), so a delta_g that is one float32
    ulp off can change a count and every later galaxy's position (project
    files poisson-flips/). Without its own jax.jit, lognormal rounded
    c exp(G) - 1 twice op by op and once compiled (XLA fuses the multiply and
    the subtraction), and about half of the cells differed by one ulp.
    A failure on another platform (GPU, arm64) or JAX version means that XLA
    rounds differently there, not that either mock is wrong."""
    shape, box, P_g, P_m, _ = setup("cubic")

    def deltas(seed):
        return [lf.lognormal(lf.gaussian_field(m, shape, box)) for m in lf.gaussian_modes(seed, shape, box, P_g, P_m)]

    seeds = [0, 1, 2]
    batch = jax.jit(jax.vmap(deltas))(jnp.asarray(seeds))
    for i, seed in enumerate(seeds):
        op = deltas(seed)
        for compiled in (jax.jit(deltas)(seed), [d[i] for d in batch]):
            for a, b in zip(op, compiled):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("compiled", [False, True], ids=["op by op", "jit"])
@pytest.mark.parametrize("tracer", ["g", "m"])
def test_lognormal_power(tracer, compiled):
    """|delta~|^2 / V, binned, against the grid-lognormal expectation
    (validation/expectation.py) of the same P_G table, which has no shot
    noise; Hotelling T^2, per-bin and amplitude tests over 50 seeds. The
    expectation uses the true sigma^2 where the generator uses each
    realization's. For these 50 seeds, delta made with the true sigma^2
    (full_grid_sum(P_G) / V) changes the binned mean by at most 5.1e-4,
    against a statistical error of the mean of up to 1.4e-2 (measured at
    simple-jax 02abc66)."""
    k_G, P_G, k_mG, P_mG = tables()
    k, P = (k_G, P_G) if tracer == "g" else (k_mG, P_mG)
    shape, box = setup("cubic")[:2]
    mu = binned(expectation.grid_lognormal_pk(expectation.gaussian_power(k, P), box[0], shape[0]))
    X = jax_ensemble(compiled)["P_" + tracer]
    p = [stats.hotelling(X, mu)[1], stats.per_bin(X, mu)[1], stats.amplitude(X, mu)[-1]]
    assert min(p) >= stats.ALPHA


def test_seeds():
    """The same seed gives the same modes; another seed other modes."""
    a, b, c = (modes("jax", "odd", seed)[0] for seed in [7, 7, 8])
    assert np.array_equal(a, b) and not np.allclose(a, c)


def test_stages_distinct():
    """Every random step has its own stage number, all kept in
    simple_jax.catalog, and the numbers never change."""
    from simple_jax import catalog
    stages = [value for name, value in vars(catalog).items() if name.endswith("_STAGE")]
    assert (catalog.LUMINOSITY_STAGE, lf.GAUSSIAN_MODES_STAGE, catalog.NOISE_STAGE) == (1, 2, 3)  # never renumber
    assert len(set(stages)) == len(stages)


def test_power_on_grid_raises():
    """Where the C++ code would stop (|k| outside the table) or take the
    square root of a negative P_G, power_on_grid raises."""
    k_G, P_G = tables()[:2]
    shape, box = (64, 64, 64), np.full(3, 512.0)
    for cut in [k_G > 0.02, k_G < 0.5]:  # the grid's |k| reaches from 0.0123 to 0.68 h/Mpc
        with pytest.raises(ValueError, match="outside"):
            lf.power_on_grid(k_G[cut], P_G[cut], shape, box)
    with pytest.raises(ValueError, match="negative"):
        lf.power_on_grid(k_G, P_G - P_G[k_G <= 0.68][-1] * 1.01, shape, box)  # negative near 0.68

"""Tests of simple_jax.lognormal_catalog: the Poisson counts, positions and
output of lognormal_galaxies (gen_Poisson_mock_LogNormal.cpp, branch
intensity-mapping, bb7334c), on the C++ catalogs stored in
references/generator_catalog.h5 and on the JAX ones.

Both codes draw from the same C++ galaxy densities delta_g, those of
references/generator_fields.h5 (made by validation/generator/make_catalog_reference.py):

    cubic   config 1's 64^3 grid (512 Mpc/h, D = 8 Mpc/h), N_gal = 2^19:
            the number of galaxies in each cell
    odd     a 16 x 9 x 11 grid (D = 8.125 Mpc/h), N_gal = 4000: the C++
            binary catalog file and the velocity grid it was made with
            (from a dummy f(k) = 1 and aH = 100 km/s/(Mpc/h), so not physical
            velocities; the tests only need each galaxy's cell's value)

The random numbers of the two codes differ, so the counts and positions are
compared with their distribution, and the file format exactly.
"""
import functools
import os
import tempfile

import h5py
import numpy as np
import pytest
from scipy import stats as sps

from validation import stats

lc = pytest.importorskip("simple_jax.lognormal_catalog")  # skips the module if jax is not installed
import jax  # noqa: E402

from simple_jax import catalog, lognormal_field as lf  # noqa: E402

pytestmark = pytest.mark.fast

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@functools.lru_cache()
def reference(grid):
    """The stored C++ arrays and attributes of a grid, with delta_g of
    generator_fields.h5, the grid shape and the box lengths D n_i."""
    with h5py.File(os.path.join(HERE, "references", "generator_catalog.h5"), "r") as f:
        ref = {key: f[grid][key][()] for key in f[grid]}
        ref.update(f[grid].attrs)
    with h5py.File(os.path.join(HERE, "references", "generator_fields.h5"), "r") as f:
        ref["delta_g"] = f[grid]["delta_g"][()]
    ref["shape"], ref["box"] = lf.grid(ref["lengths"], int(ref["nmax"]))
    return ref


def read(data):
    """The C++ binary catalog (bytes), read with the dtypes of SIMPLE's
    transform_bin_to_h5 (simple/tools_python.py): the box lengths, N and the
    rows (x, y, z, v_x, v_y, v_z)."""
    box = np.frombuffer(data, np.float64, 3)
    N = int(np.frombuffer(data, np.int64, 1, offset=24)[0])
    return box, N, np.frombuffer(data, np.float32, 6 * N, offset=32).reshape(N, 6)


def written(box, x, v):
    """The bytes of the file that lc.write writes."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "catalog.bin")
        lc.write(path, box, x, v)
        with open(path, "rb") as f:
            return f.read()


def jax_catalog(seed, N_gal):
    """The JAX catalog on the odd grid (C++ delta_g and velocities), as the file's bytes."""
    ref = reference("odd")
    x, v = lc.galaxies(seed, ref["delta_g"], ref["velocity"], N_gal, ref["box"][0] / ref["shape"][0])
    return written(ref["box"], x, v)


def count_pvalues(N_cell, delta_g, N_gal, n_bins=10):
    """p-values of the counts' mean and variance against Poisson with
    lambda = nbar (1 + delta_g), in 10 bins of delta_g with equal numbers of
    cells. In each bin, z_mean = sum(N - lambda) / sqrt(sum lambda) and
    z_var = sum((N - lambda)^2 - lambda) / sqrt(sum(lambda + 2 lambda^2))
    (Var((N - lambda)^2) = mu_4 - lambda^2 = lambda + 2 lambda^2 for a
    Poisson variable) are close to N(0, 1); the sums of z^2 over the bins are
    chi^2 with 10 degrees of freedom."""
    lam = N_gal / delta_g.size * (1 + delta_g.ravel())
    d = N_cell.ravel() - lam
    bins = np.array_split(np.argsort(delta_g.ravel()), n_bins)
    z_mean = [d[b].sum() / np.sqrt(lam[b].sum()) for b in bins]
    z_var = [(d[b]**2 - lam[b]).sum() / np.sqrt((lam[b] + 2 * lam[b]**2).sum()) for b in bins]
    return [sps.chi2.sf(np.sum(np.square(z)), n_bins) for z in (z_mean, z_var)]


def cells(x, shape, D):
    """Galaxies per cell from floor(x / D) of positions x (N, 3); x equal to
    the box length goes into the last cell."""
    i = np.minimum(np.floor(np.asarray(x, np.float64) / D).astype(int), np.array(shape) - 1)
    return np.bincount(np.ravel_multi_index(i.T, shape), minlength=np.prod(shape)).reshape(shape)


@pytest.mark.parametrize("grid", ["cubic", "odd"])
@pytest.mark.parametrize("code", ["cpp", "jax"])
def test_counts(code, grid):
    """For the same delta_g, the galaxies per cell have mean and variance
    nbar (1 + delta_g) in every bin of delta_g. Both codes' counts come from
    the galaxies' positions, floor(x / D), so this also checks that the
    positions follow the counts. A coordinate rounded onto a cell edge (4 of
    the C++ cubic catalog's) can be counted in the next cell; that is
    negligible here."""
    ref = reference(grid)
    shape, D = tuple(ref["shape"]), ref["box"][0] / ref["shape"][0]
    if code == "cpp" and grid == "cubic":
        N_cell = ref["N_cell"]  # counted the same way by make_catalog_reference.py
    elif code == "cpp":
        N_cell = cells(read(ref["catalog_bin"].tobytes())[2][:, :3], shape, D)
    else:
        x = lc.galaxies(1, ref["delta_g"], np.zeros(shape + (3,)), ref["N_gal"], D)[0]
        N_cell = cells(x, shape, D)
    assert min(count_pvalues(N_cell, ref["delta_g"], ref["N_gal"])) >= stats.ALPHA


@pytest.mark.parametrize("code", ["cpp", "jax"])
def test_positions(code):
    """Each galaxy in its cell, uniform within it (independently along the
    three axes, tested by their correlation), the cells in C order, and
    with the velocity of its cell, on the odd grid. As both codes round
    i D + u D to float32, a coordinate can land on the upper edge of its cell
    (which floor puts in the next cell); those are counted, not failed: the
    coordinates exactly on an edge (other than 0) must be few, and every other
    galaxy must be in the cell that the order and the velocity say."""
    ref = reference("odd")
    data = ref["catalog_bin"].tobytes() if code == "cpp" else jax_catalog(2, 10**5)
    box, N, rows = read(data)
    shape, D = ref["shape"], ref["box"][0] / ref["shape"][0]
    x = rows[:, :3].astype(np.float64)
    assert np.all((x >= 0) & (x <= box))
    i = np.floor(x / D).astype(int)
    on_edge = (x > 0) & (x == i * D)
    assert on_edge.sum() <= 10  # about 3e-6 per coordinate here
    ok = ~on_edge.any(axis=1)
    flat = np.ravel_multi_index(i[ok].T, shape)
    assert np.all(np.diff(flat) >= 0)  # cell by cell, in C order
    velocity = ref["velocity"].reshape(-1, 3).astype(np.float32)
    assert np.array_equal(rows[ok, 3:], velocity[flat])  # the cell's velocity, as float32
    u = (x[ok] / D - i[ok]).T  # offset in the cell, per axis
    p = [sps.kstest(u_axis, "uniform").pvalue for u_axis in u]  # uniform
    p += [sps.pearsonr(u[a], u[b]).pvalue for a, b in [(0, 1), (1, 2), (0, 2)]]  # uncorrelated axes
    assert min(p) >= stats.ALPHA


def test_output_format():
    """The JAX writer gives the C++ file byte by byte: the C++ catalog, read
    and written again, is unchanged. The header holds the grid's box D n_i
    (not the input lengths) and N as a 64-bit integer, then N rows of six
    float32; SIMPLE's reader dtypes read a JAX file back unchanged, and
    lc.read (which the JAX pipeline uses on C++ catalogs) reads the C++ file
    as they do."""
    ref = reference("odd")
    data = ref["catalog_bin"].tobytes()
    box, N, rows = read(data)
    assert np.array_equal(box, ref["box"]) and len(data) == 32 + 24 * N
    assert written(box, rows[:, :3], rows[:, 3:]) == data
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "catalog.bin")
        with open(path, "wb") as f:
            f.write(data)
        box_read, x_read, v_read = lc.read(path)
    assert np.array_equal(box_read, box)
    assert np.array_equal(x_read, rows[:, :3]) and np.array_equal(v_read, rows[:, 3:])
    x, v = lc.galaxies(3, ref["delta_g"], ref["velocity"], 4000, box[0] / ref["shape"][0])
    box_jax, N_jax, rows_jax = read(written(box, x, v))
    assert np.array_equal(box_jax, box) and N_jax == len(x)
    assert x.dtype == v.dtype == np.float32
    assert np.array_equal(rows_jax, np.hstack([x, v]))


def test_counts_are_poisson():
    """counts() draws exact Poisson counts, on two grids. On a grid of 7
    means from 1e-3 to 499 (10^5 cells each; all below LAM_SPLIT, so the
    inversion) each count is the inverse Poisson CDF of scipy at the cell's
    uniform (the inversion is exact up to float64 rounding of the CDF). On a
    grid of 2^17 cells at exactly LAM_SPLIT (so that N_gal / cells is exactly
    1), which goes to jax.random.poisson, they are not. For every mean, the
    histogram of the counts passes a chi^2 test against the Poisson
    probabilities (bins with at least 20 expected cells, the tail merged into
    the last one), Sidak-corrected for the number of means."""
    key = catalog.stage_key(11, catalog.COUNTS_STAGE)
    lams = np.array([1e-3, 1e-2, 0.1, 1, 10, 100, 499])
    lam = np.repeat(lams[:, None], 10**5, axis=1)
    N = np.asarray(lc.counts(key, lam - 1, lam.size))  # lambda = N_gal / cells (1 + delta_g)
    u = np.asarray(jax.random.uniform(key, lam.shape))  # the inversion's uniforms
    np.testing.assert_array_equal(N, sps.poisson.ppf(u, lam))
    lam_split = np.full((1, 2**17), lc.LAM_SPLIT)
    N_split = np.asarray(lc.counts(key, lam_split - 1, lam_split.size))
    u_split = np.asarray(jax.random.uniform(key, lam_split.shape))
    assert np.mean(N_split == sps.poisson.ppf(u_split, lc.LAM_SPLIT)) < 0.1
    N, lams = list(N) + list(N_split), list(lams) + [lc.LAM_SPLIT]
    p = []
    for row, mean in zip(N, lams):
        n = np.arange(row.max() + 2)
        expected = len(row) * sps.poisson.pmf(n, mean)
        expected[-1] = len(row) * sps.poisson.sf(n[-2], mean)  # the tail above the largest count
        edges = [0]  # first counts of bins of consecutive counts, each with >= 20 expected cells
        for i in range(len(n)):
            if expected[edges[-1]:i + 1].sum() >= 20 and expected[i + 1:].sum() >= 20:
                edges.append(i + 1)
        observed = np.add.reduceat(np.bincount(row, minlength=len(n)), edges)  # the last bin to the end
        exp_bins = np.add.reduceat(expected, edges)
        if len(edges) > 1:  # a mean of 1e-3 still has two bins (0, >= 1)
            p.append(sps.chisquare(observed, exp_bins * len(row) / exp_bins.sum()).pvalue)
    assert -np.expm1(len(p) * np.log1p(-min(p))) >= stats.ALPHA


def test_counts_under_vmap():
    """jax.vmap(counts) over two grids, one with every mean below LAM_SPLIT
    (the inversion) and one with a mean above it (jax.random.poisson for the
    whole grid), gives each grid the counts of counts() on that grid alone,
    bit for bit, and each sampler's own counts."""
    delta_g = np.stack([np.linspace(1e-3, 499, 4000), np.linspace(1e-3, 600, 4000)]) - 1
    lam = 1 + delta_g  # the means, as counts computes them: N_gal / cells = 4000 / 4000
    keys = jax.random.split(catalog.stage_key(5, catalog.COUNTS_STAGE))
    N = jax.vmap(lc.counts, in_axes=(0, 0, None))(keys, delta_g, 4000)
    for i in range(2):
        np.testing.assert_array_equal(N[i], lc.counts(keys[i], delta_g[i], 4000))
    np.testing.assert_array_equal(N[0], lc.poisson_inversion(keys[0], lam[0]))
    np.testing.assert_array_equal(N[1], jax.random.poisson(lc.threefry_key(keys[1]), lam[1]))


@pytest.mark.parametrize("largest", [499, 600])
def test_counts_under_vmap_run_one_sampler(monkeypatch, largest):
    """Under jax.vmap, jax.random.poisson runs only in a batch with a grid
    whose largest mean is LAM_SPLIT or more: here never with means up to 499
    in both grids, once with 600 in one. (With lax.cond, as before F3, it ran
    in every batch. Whether XLA really skips the work, rather than computing
    jax.random.poisson before the loop, is measured in the project files,
    f3-optimize/, not here.) Each call of jax.random.poisson is counted with
    a jax.debug.callback; counts is traced anew from counts.__wrapped__."""
    calls, poisson = [], jax.random.poisson

    def counted(key, lam):
        jax.debug.callback(lambda: calls.append(1))
        return poisson(key, lam)

    monkeypatch.setattr(jax.random, "poisson", counted)
    delta_g = np.stack([np.linspace(1e-3, 499, 4000), np.linspace(1e-3, largest, 4000)]) - 1
    N = jax.vmap(lc.counts.__wrapped__, in_axes=(0, 0, None))(jax.random.split(catalog.stage_key(5, catalog.COUNTS_STAGE)), delta_g, 4000)
    jax.block_until_ready(N)
    jax.effects_barrier()  # wait for the callbacks
    assert len(calls) == (largest >= lc.LAM_SPLIT)


def test_seeds():
    """The same seed gives the same catalog, another seed another, and the
    counts and positions use the keys of their own stages. Unlike
    SIMPLE's mode seeds (10^5 values, so seed_lognormal 42 and 501 share one;
    validation/seeds.py), the keys of seeds 0 to 99999 differ for every
    random step (every *_STAGE of simple_jax.catalog) and between steps, and seeds above 2^32 are not truncated."""
    a, b, c = (jax_catalog(seed, 4000) for seed in [7, 7, 8])
    assert a == b and a != c
    ref = reference("odd")  # the keys of galaxies(): stage_key(seed, stage) for each step
    D = ref["box"][0] / ref["shape"][0]
    N_cell = lc.counts(catalog.stage_key(7, catalog.COUNTS_STAGE), ref["delta_g"], 4000)
    x = lc.positions(catalog.stage_key(7, catalog.POSITIONS_STAGE), N_cell, D)[0]
    assert np.array_equal(x, lc.galaxies(7, ref["delta_g"], ref["velocity"], 4000, D)[0])
    stages = [value for name, value in vars(catalog).items() if name.endswith("_STAGE")]
    seeds = np.arange(10**5)
    keys = [jax.vmap(lambda s: jax.random.key_data(catalog.stage_key(s, stage)))(seeds)
            for stage in stages]
    keys = np.concatenate([np.asarray(k) for k in keys])
    assert len(np.unique(keys, axis=0)) == len(stages) * len(seeds)
    assert not np.array_equal(*(jax.random.key_data(catalog.stage_key(s, 1)) for s in [1, 2**32 + 1]))


def test_stages():
    """The catalog's stage numbers never change (test_stages_distinct in
    test_lognormal_field.py checks that all stages differ). Stage 6 is the
    mock's detection probability (simple_jax.mock)."""
    assert (catalog.COUNTS_STAGE, catalog.POSITIONS_STAGE, catalog.SELECTION_STAGE) == (4, 5, 6)


def test_compiled_draw_is_op_by_op():
    """The generator's catalog (lognormal_catalog.draw) op by op is bit for
    bit that of jax.jit(jax.vmap(draw)) (as run_batch draws it), for seeds 17,
    20 and 50 of realspace_paper_small_all (64^3): the number of galaxies,
    positions and velocities. Before lognormal_field.lognormal had its own
    jax.jit, XLA rounded delta_g differently compiled, and these three seeds
    had one Poisson count changed (7 to 8, 26 to 28, 3 to 4), so N and every
    later position differed (project files poisson-flips/).
    A failure on another platform (GPU, arm64) or JAX version means that XLA
    rounds differently there, not that either mock is wrong."""
    from validation.configs import load_config
    from simple_jax.mock import IntensityMock

    shape, box, inputs, N_gal = IntensityMock(load_config("realspace_paper_small_all")).generator_grids()
    rows = lc.catalog_rows(N_gal)

    def draw(seed):
        x, v, N, _ = lc.draw(seed, shape, box, inputs, N_gal, rows)
        return x, v, N

    seeds = [17, 20, 50]
    batch = jax.jit(jax.vmap(draw))(jax.numpy.asarray(seeds))
    for i, seed in enumerate(seeds):
        x, v, N = draw(seed)
        assert int(N) == int(batch[2][i])
        np.testing.assert_array_equal(np.asarray(x), np.asarray(batch[0][i]))
        np.testing.assert_array_equal(np.asarray(v), np.asarray(batch[1][i]))

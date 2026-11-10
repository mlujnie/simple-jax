"""The steps of the JAX mock compiled (jax.jit, jax.vmap) against the same
steps op by op (test plan "Compiled path", A1-A4). JAX only.

Users run the mock compiled: jax.jit(simulate), run_batch (jax.jit of
jax.vmap of simulate), or their own steps under jax.jit. The other tests run
the steps op by op. Compiled, XLA may fuse and order the operations
differently, so the results can differ by rounding; these tests check that
they differ by no more than the tolerances of the op-by-op tests, and where
nothing is random or fixed by the seed, that they are the same.

A1  test_injection_compiled: padded_run on the stored catalog and noise of
    references/injection.h5, for all 13 runs of test_injection.py, under
    jax.jit and under jax.jit(jax.vmap) over two copies of the catalog,
    against SIMPLE's stored results with test_injection.py's tolerances, and
    against padded_run op by op: the catalog columns to FLOAT64_RTOL of
    test_injection.py (measured: 5.3e-16), the meshes and k exactly,
    mean_intensity to 1e-12 of itself as in test_batch.py (measured:
    2.6e-16), and P0 and P2 to 1e-6, test_batch.py's number, of the key's
    largest |value|, as test_injection.py normalizes (measured: 4.8e-7,
    sky_subtracted_cross_P2 of detected_sky_subtracted). test_batch.py's
    1e-6 of the tracer's largest |P0| would fail there (1.2e-6): on this
    catalog the P(k) are not physical, and |P2| of the sky-subtracted cross
    is larger than its |P0| (Maja's choice, 2026-11-10). No count can
    change here: the catalog is given.
A2  test_draws_compiled: the luminosities, the noise cube, the Gaussian
    modes, the probabilistic detections and the uniforms of the counts and
    positions under jax.jit and jax.vmap equal the op-by-op draws for the
    same seed exactly (measured: bit for bit), so the distribution tests of
    the op-by-op draws (test_catalog, test_noise_cube, test_lognormal_field,
    test_injection) hold for them. test_generator_grids_while_tracing: the
    generator's tables made while JAX traces equal the op-by-op ones.
A3  test_fields_compiled: delta_g, delta_m and the velocities of the
    generator (lognormal_catalog.draw) under jax.jit and jax.vmap against op
    by op, to TOL32 = 1e-5 of test_lognormal_field.py (relative to 1 + delta)
    and test_velocities.py (relative to the rms velocity). Measured, seeds
    1-5, rsd_full at 64^3 and 16^3: delta_g 3.0e-6, delta_m 7.5e-7,
    velocities 1.1e-6 before lognormal_field.lognormal had its own jax.jit
    (#118); 0 (bit for bit) since. The Poisson mean of a cell is lam = nbar (1 + delta_g),
    so lam_jit / lam_op - 1 = (delta_g,jit - delta_g,op) / (1 + delta_g,op):
    the delta_g check is also the check of lam. The 50-seed statistics of
    the fields (test_grid_variance, test_lognormal_transform,
    test_lognormal_power) run on compiled draws in test_lognormal_field.py.
A4  test_flip_audit, test_compiled_catalog: the "flip audit"
    (validation/flips.py) on realspace_paper_small_all at 64^3, seeds 17,
    20 and 50 (whose compiled counts differed before #118, see below) and 1-5: delta_g
    differs by no more than TOL32 (1 + delta_g), and every count that
    changes under jax.jit is explained by it; the CDF check runs on every
    grid drawn by inversion. The positions of jax.jit(draw_catalog) are those that
    lognormal_catalog.padded_positions gives op by op for the compiled
    counts, so the catalog differs from op by op only through the counts.
    test_compiled_counts_statistics: the counts per bin of delta_g and the
    positions in their cells on a compiled draw, as test_lognormal_catalog.py.

Measured before lognormal_field.lognormal had its own jax.jit (simple-jax
26a47de, JAX 0.12.0.1, Python 3.12, 4-core x86-64 CPU; project files
jitted-suite/pr-a/): under jax.jit one cell's count changed for seeds 17
(7 to 8), 20 (26 to 28) and 50 (3 to 4) of seeds 1-50, and for no other
seed. The same seeds changed, by the same numbers of galaxies, under
jax.jit(draw_catalog) and jax.jit(jax.vmap(draw_catalog)) over five seeds,
and in run_batch (project files jitted-validation/pr109-review/
flips_64_out.txt). Since #118 (main 21cca97) the fields and counts are bit
for bit those of op by op on that CPU and no count of seeds 1-50 changes
(project files jitted-suite/pr-a/after-118/), so the audit finds no changed
cell there; it stays, with the same seeds, because another JAX version or
platform can change counts again, and the audit must explain them all the
same. Seeds 20 and 50 have a mean of 500 or more
(lognormal_catalog.LAM_SPLIT), so their counts are drawn by
jax.random.poisson, where a count can change by more than one; 8 of seeds
1-50 do.
"""
import functools

import numpy as np
import pytest
from scipy import stats as sps

from validation import backends, flips, stats
from validation.backends import intensity_unit
from validation.configs import load_config
from validation.make_reference import INJECTION_BRANCHES, INJECTION_CONFIGS, injection_config
from validation.tests import test_batch, test_injection
from validation.tests.test_lognormal_catalog import count_pvalues

jax = pytest.importorskip("jax")  # skips this file without JAX (Python 3.8)
import jax.numpy as jnp  # noqa: E402

from simple_jax import catalog, lognormal_catalog as lc, lognormal_field as lf, selection  # noqa: E402
from simple_jax.mock import IntensityMock  # noqa: E402

pytestmark = pytest.mark.fast

SEEDS = [1, 2, 2**32 - 1]  # A2: the largest seed_lognormal too
TOL32 = 1e-5  # A3: test_lognormal_field.TOL32 and test_velocities.TOL32
AUDIT_CONFIG = "realspace_paper_small_all"
AUDIT_SEEDS = [17, 20, 50, 1, 2, 3, 4, 5]


def compiled(f, seeds):
    """f(seed) for each seed, under jax.jit (one seed per call) and under
    jax.jit(jax.vmap(f)) (all seeds in one call): two lists of results."""
    jitted = [jax.jit(f)(seed) for seed in seeds]
    batch = jax.jit(jax.vmap(f))(jnp.asarray(seeds))
    return jitted, [jax.tree.map(lambda a: a[i], batch) for i in range(len(seeds))]


# A1: the injection

@pytest.mark.parametrize("transform", ["jit", "vmap"])
@pytest.mark.parametrize("config_name", INJECTION_CONFIGS + list(INJECTION_BRANCHES))
def test_injection_compiled(config_name, transform):
    catalog_, stored = test_injection.load_injection()
    config = injection_config(config_name)
    mock = IntensityMock(config)
    noise_mesh = None  # the stored noise mesh is in SIMPLE's unit, as in backends.run_jax_injected
    if config.get("sigma_noise") is not None:
        noise_mesh = catalog_["noise_mesh"] * intensity_unit(config).to(mock.unit)
    keys = ["Position", "Velocity", "luminosity"]
    cat = mock.padded({key: catalog_[key] for key in keys}, keys)
    op = mock.padded_run(cat, None, noise_mesh)
    if transform == "jit":
        runs = [jax.jit(mock.padded_run)(cat, None, noise_mesh)]
    else:  # two copies of the catalog in one call
        two = {key: np.stack([value, value]) for key, value in cat.items()}
        batch = jax.jit(jax.vmap(mock.padded_run, in_axes=(0, None, None)))(two, None, noise_mesh)
        runs = [jax.tree.map(lambda a: a[i], batch) for i in range(2)]
    N = len(catalog_["Position"])
    for columns, maps, P in runs:
        # against op by op: the catalog columns, then the maps and P(k)
        for key, value in columns.items():
            test_injection.assert_close(np.asarray(value), np.asarray(op[0][key]), test_injection.FLOAT64_RTOL, key)
        for key, value in dict(maps, **P).items():
            rtol = 1e-6 if "_P" in key else 1e-12 if key == "mean_intensity" else 0.0
            test_injection.assert_close(np.asarray(value), np.asarray(dict(op[1], **op[2])[key]), rtol, key)
        # against SIMPLE's stored results, as test_injection.test_pipeline_matches_reference
        results = dict({key: np.asarray(value)[:N] for key, value in columns.items()}, **maps, **P)
        test_injection.assert_matches_reference(backends.jax_injected_results(mock, config, results),
                                                stored[config_name], catalog_, config_name, "jax")


# A2: the random draws

def probabilistic_mock():
    """realspace_probabilistic's mock (detection probability p(r) on a flux-limit mesh, noise mesh)."""
    return IntensityMock(load_config("realspace_probabilistic"))


def draw(name):
    """The draw `name` as a function of the seed."""
    mock = probabilistic_mock()
    shape, box, inputs, _ = mock.generator_grids()
    if name == "luminosity":
        return lambda seed: mock.luminosities(seed, 10000)
    if name == "noise":  # in units of an I_mean of 3e-22 erg/s/cm^2/arcsec^2/AA
        return lambda seed: mock.noise_cube(seed, 3e-22)
    if name == "gaussian_modes":
        return lambda seed: lf.gaussian_modes(seed, shape, box, inputs["P_g"], inputs["P_m"])
    if name == "detected":  # on the injected catalog (as test_injection.test_jax_probabilistic_detection)
        injected = test_injection.load_injection()[0]
        return lambda seed: mock.catalog(injected["Position"], injected["luminosity"], seed=seed)["detected"]
    if name == "count_uniforms":
        return lambda seed: jax.random.uniform(catalog.stage_key(seed, catalog.COUNTS_STAGE), shape)
    if name == "position_uniforms":  # (padded_positions draws one row of three per galaxy)
        return lambda seed: jax.random.uniform(catalog.stage_key(seed, catalog.POSITIONS_STAGE), (10000, 3))


@pytest.mark.parametrize("name", ["luminosity", "noise", "gaussian_modes", "detected", "count_uniforms",
                                  "position_uniforms"])
def test_draws_compiled(name):
    f = draw(name)
    for runs in compiled(f, SEEDS):
        for seed, result in zip(SEEDS, runs):
            jax.tree.map(np.testing.assert_array_equal, result, f(seed))
    if name == "detected":  # some galaxies are detected, others not
        assert 0 < np.mean(f(1)) < 1


def test_generator_grids_while_tracing():
    # the generator's tables (P_G on the grid, the velocity factor) and N_gal,
    # made on the first call of generator_grids while JAX traces simulate,
    # equal those made op by op
    config = load_config("rsd_full")
    expected = IntensityMock(config).generator_grids()
    mock = IntensityMock(config)
    jax.jit(lambda seed: mock.draw_catalog(seed)[1]).lower(1)  # traces draw_catalog
    shape, box, inputs, N_gal = mock.generator_grids()  # kept from the trace
    assert (shape, N_gal) == (expected[0], expected[3])
    np.testing.assert_array_equal(box, expected[1])
    for key, value in inputs.items():
        assert isinstance(value, np.ndarray)  # a concrete array, not a traced one
        np.testing.assert_array_equal(value, expected[2][key], err_msg=key)


# A3: the generator's fields

def generator_fields(mock):
    """seed -> delta_g, delta_m and the velocity field of the mock's generator
    (lognormal_catalog.draw; delta_g by its first steps, as flips.generator_counts)."""
    shape, box, inputs, N_gal = mock.generator_grids()

    def fields(seed):
        modes_g, _ = lf.gaussian_modes(seed, shape, box, inputs["P_g"], inputs["P_m"])
        delta_g = lf.lognormal(lf.gaussian_field(modes_g, shape, box))
        grids = lc.draw(seed, shape, box, inputs, N_gal, 1024)[3]  # (the catalog's rows do not matter here)
        return {"delta_g": delta_g, "delta_m": grids["matter"], "velocity": grids["velocity"]}
    return fields


@pytest.mark.parametrize("size", ["16^3", "64^3"])
def test_fields_compiled(size):
    # rsd_full (RSD, so the generator makes delta_m and the velocities), at
    # 64^3 and in test_batch's 16^3 version
    config = load_config("rsd_full")
    mock = IntensityMock(dict(config, **test_batch.SMALL) if size == "16^3" else config)
    f = generator_fields(mock)
    seeds = [1, 2, 3]
    for runs in compiled(f, seeds):
        for seed, result in zip(seeds, runs):
            op = f(seed)
            for key in ["delta_g", "delta_m"]:  # relative to 1 + delta
                assert np.max(np.abs(result[key] - op[key]) / (1 + op[key])) <= TOL32, key
            v = op["velocity"]
            assert np.max(np.abs(result["velocity"] - v)) <= TOL32 * np.sqrt(np.mean(v**2))


# A4: the flip audit

@functools.lru_cache()
def audit_mock():
    """The mock of AUDIT_CONFIG and its jax.jit(draw_catalog), made once per session."""
    mock = IntensityMock(load_config(AUDIT_CONFIG))
    return mock, jax.jit(mock.draw_catalog)


@functools.lru_cache()
def audit(seed):
    """flips.flip_audit of AUDIT_CONFIG for seed, computed once per session."""
    return flips.flip_audit(audit_mock()[0], seed)


@pytest.mark.parametrize("seed", AUDIT_SEEDS)
def test_flip_audit(seed):
    assert len(audit(seed)["unexplained"]) == 0, audit(seed)["unexplained"]
    # check 2 runs on the grids drawn by inversion: all but seeds 20 and 50,
    # whose largest means (755 and 623) are above LAM_SPLIT; the others' are
    # 303-497 (project files jitted-suite/pr-a/a4_maxlam_out.txt)
    assert audit(seed)["inversion"] == (seed not in (20, 50))


def test_inversion_recount():
    # The audit's CDF (flips.poisson_cdf) gives the inversion's counts of
    # lognormal_catalog.counts op by op for seed 17 (every mean below
    # LAM_SPLIT), in every cell: the count n is the number of m >= 0 with
    # F(m; lam) <= u, so F(n - 1; lam) <= u < F(n; lam), as F grows with m.
    # So the audit's check 2 compares u with the code's own F.
    mock = audit_mock()[0]
    N_gal = mock.generator_grids()[3]
    delta_g, counts = flips.generator_counts(mock, 17, compiled=False)
    lam = N_gal / delta_g.size * (1 + delta_g.astype(np.float64))
    assert lam.max() < lc.LAM_SPLIT
    u = np.asarray(jax.random.uniform(catalog.stage_key(17, catalog.COUNTS_STAGE), delta_g.shape))
    assert np.all(u < flips.poisson_cdf(counts, lam))
    some = counts > 0  # F(-1) = 0 <= u for the others
    assert np.all(flips.poisson_cdf(counts[some] - 1, lam[some]) <= u[some])


@pytest.mark.parametrize("seed", AUDIT_SEEDS)
def test_compiled_catalog(seed):
    # jax.jit(draw_catalog): N is the audit's compiled N, and the positions
    # are those of padded_positions op by op for the audit's compiled counts
    mock, draw_catalog = audit_mock()
    shape, box = mock.generator_grids()[:2]
    cat, N = draw_catalog(seed)
    counts = audit(seed)["counts_jit"]
    assert int(N) == audit(seed)["N_jit"]
    x, _ = lc.padded_positions(catalog.stage_key(seed, catalog.POSITIONS_STAGE), jnp.asarray(counts),
                               box[0] / shape[0], len(cat["real"]))
    np.testing.assert_array_equal(np.asarray(cat["Position"])[:int(N)], np.asarray(x)[:int(N)])


@pytest.mark.parametrize("seed", [17, 20])
def test_compiled_counts_statistics(seed):
    # On a compiled draw (seed 17 by inversion, seed 20 by jax.random.poisson),
    # as test_lognormal_catalog.test_counts and test_positions: the counts
    # have mean and variance nbar (1 + delta_g) in 10 bins of delta_g (the
    # compiled delta_g), and the positions are uniform in their cells,
    # independently along the three axes. The cell of a coordinate rounded
    # onto its cell's upper edge (test_lognormal_catalog.test_positions) is
    # taken from floor, which moves at most a few galaxies.
    mock, draw_catalog = audit_mock()
    shape, box, _, N_gal = mock.generator_grids()
    delta_g, counts = flips.generator_counts(mock, seed, compiled=True)
    assert min(count_pvalues(counts, delta_g, N_gal)) >= stats.ALPHA
    cat, N = draw_catalog(seed)
    D = box[0] / shape[0]
    u = (np.asarray(cat["Position"], np.float64)[:int(N)] / D) % 1  # offset in the cell, per axis
    p = [sps.kstest(u_axis, "uniform").pvalue for u_axis in u.T]
    p += [sps.pearsonr(u[:, a], u[:, b]).pvalue for a, b in [(0, 1), (1, 2), (0, 2)]]
    assert min(p) >= stats.ALPHA

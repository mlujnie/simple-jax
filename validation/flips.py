"""The flip audit of the compiled generator (test plan A4).

Compiled (jax.jit, jax.vmap), XLA can round the float32 galaxy density
delta_g of the JAX generator differently from the op-by-op run (at most
3.0e-6 of 1 + delta_g at 64^3 before lognormal_field.lognormal had its own
jax.jit, #118; bit for bit since, on one x86-64 CPU with JAX 0.12.0.1, which
is not guaranteed elsewhere; tests/test_compiled_steps.py). Each cell's
Poisson count is drawn with the mean lam = nbar (1 + delta_g), in float64,
so a cell's count can change, and then every later galaxy of the catalog
takes another row's position (lognormal_catalog.padded_positions). flip_audit
checks, for one seed, that every changed count comes from the rounding of
delta_g alone:

0. the compiled delta_g differs from the op-by-op one by rounding only:
   |delta_jit - delta_op| <= TOL32 (1 + delta_op) in every cell
   (rounding_explained), the tolerance of the A3 test of the fields;
1. the compiled counts equal lognormal_catalog.counts run op by op on the
   compiled delta_g, in every cell, so that only delta_g differs;
2. if the grid is drawn by inversion of the Poisson CDF (every lam below
   lognormal_catalog.LAM_SPLIT), every changed count changed by one, and the
   cell's uniform u lies between the CDF values of the two means
   (inversion_explained).

A grid with a mean of LAM_SPLIT or more is drawn with jax.random.poisson, a
rejection sampler, whose count can change by more than one (seed 20 of
realspace_paper_small_all at 64^3 before #118: one cell from 26 to 28,
project files jitted-suite/pr-a/); only checks 0 and 1 apply there. A grid whose largest
mean lies below LAM_SPLIT in one run and not in the other would be drawn by
the two samplers, so that almost every count could change; checks 0 and 1
would still pass. It needs a largest mean within about 1e-5 (relative) of
LAM_SPLIT, which none of the audited grids has (not measured how often it
happens).

The compiled delta_g is that of the generator's first steps
(lognormal_catalog.draw: gaussian_modes, gaussian_field, lognormal) under
one jax.jit, on their own. They are not the whole compiled simulate, whose
delta_g cannot be read out; at 64^3 before #118 they changed the counts of
the same seeds (17, 20 and 50 of seeds 1-50) as jax.jit(draw_catalog) and
run_batch, five seeds per call (jitted-suite/pr-a/). So the audit explains
the counts of its own jax.jit of these steps; a test that calls a difference
of another compiled program (run_batch, jax.jit(simulate)) explained must
also tie that program's catalog to counts_jit, as
tests/test_compiled_steps.py::test_compiled_catalog does for
jax.jit(draw_catalog), and tests/test_batch.py::assert_op_by_op for
run_batch and jax.jit(simulate) (their results must be those of simulate
op by op with counts_jit).

JAX is imported inside the functions, so that the validation package
imports in Python 3.8 without JAX.
"""
import functools

import numpy as np

TOL32 = 1e-5  # check 0: test_compiled_steps.TOL32, the float32 tolerance of the fields


def poisson_cdf(m, lam):
    """F(m; lam), the Poisson CDF at m (one m per cell) for means lam, in
    float64, summed as lognormal_catalog.poisson_inversion sums it:
    p(0) = exp(-lam), p(n) = p(n - 1) lam / n, F(m) = p(0) + ... + p(m)."""
    m, lam = np.asarray(m), np.asarray(lam, np.float64)
    p = np.exp(-lam)
    F = p
    for n in range(1, int(m.max(initial=0)) + 1):
        p = p * lam / n
        F = F + np.where(n <= m, p, 0.0)  # only the cells with n <= m add p(n)
    return F


def rounding_explained(delta_op, delta_jit):
    """Check 0: whether the compiled delta_g of each cell differs from the
    op-by-op one by no more than TOL32 (1 + delta_op), in float64."""
    delta_op, delta_jit = (np.asarray(d, np.float64) for d in (delta_op, delta_jit))
    return np.abs(delta_jit - delta_op) <= TOL32 * (1 + delta_op)


def inversion_explained(lam_a, lam_b, n_a, n_b, u):
    """For cells drawn by inversion with uniforms u, means lam_a and lam_b
    and counts n_a and n_b of two runs: whether each cell's counts are
    explained by the two means. The inversion gives the count
    n = the number of m >= 0 with F(m; lam) <= u, and F falls as lam grows.
    So two counts that differ by one, m and m + 1, must have
    F(m; lam of the m + 1 run) <= u < F(m; lam of the m run). Equal counts
    are explained."""
    m = np.minimum(n_a, n_b)
    lam_larger, lam_smaller = np.where(n_a > n_b, lam_a, lam_b), np.where(n_a > n_b, lam_b, lam_a)
    flipped = (poisson_cdf(m, lam_larger) <= u) & (u < poisson_cdf(m, lam_smaller))
    return (n_a == n_b) | ((np.abs(n_a - n_b) == 1) & flipped)


def generator_counts(mock, seed, compiled):
    """delta_g and the counts per cell of the JAX generator of `mock` (a
    simple_jax.mock.IntensityMock) for seed_lognormal = seed, op by op or
    under one jax.jit: the steps of lognormal_catalog.draw up to the counts."""
    steps, jitted = generator_steps(mock)
    delta_g, counts = (jitted if compiled else steps)(seed)
    return np.asarray(delta_g), np.asarray(counts)


@functools.lru_cache()
def generator_steps(mock):
    """The function seed -> (delta_g, counts) of generator_counts, and its
    jax.jit, made once per mock, so that it compiles once."""
    import jax
    from simple_jax import lognormal_catalog as lc, lognormal_field as lf
    from simple_jax.catalog import COUNTS_STAGE, stage_key

    shape, box, inputs, N_gal = mock.generator_grids()

    def steps(seed):
        modes_g, _ = lf.gaussian_modes(seed, shape, box, inputs["P_g"], inputs["P_m"])
        delta_g = lf.lognormal(lf.gaussian_field(modes_g, shape, box))
        return delta_g, lc.counts(stage_key(seed, COUNTS_STAGE), delta_g, N_gal)
    return steps, jax.jit(steps)


def flip_audit(mock, seed):
    """The flip audit (see the module docstring) of the JAX generator of
    `mock` for seed_lognormal = seed. Returns a dictionary: the counts per
    cell op by op and compiled (counts_op, counts_jit), their totals N_op
    and N_jit, the flat indices of the cells whose counts differ (changed),
    and of the cells that checks 0-2 do not explain (unexplained; empty if
    all are explained), and whether check 2 ran (inversion: True if the
    grid was drawn by inversion in both runs)."""
    import jax
    from simple_jax import lognormal_catalog as lc
    from simple_jax.catalog import COUNTS_STAGE, stage_key

    N_gal = mock.generator_grids()[3]
    key = stage_key(seed, COUNTS_STAGE)
    delta_op, counts_op = generator_counts(mock, seed, compiled=False)
    delta_jit, counts_jit = generator_counts(mock, seed, compiled=True)
    # check 0: delta_g differs by rounding only
    unexplained = ~rounding_explained(delta_op, delta_jit)
    # check 1: the op-by-op counts of the compiled delta_g
    unexplained |= np.asarray(lc.counts(key, delta_jit, N_gal)) != counts_jit
    # check 2, on a grid drawn by inversion (the means as lognormal_catalog.counts computes them)
    lam_op, lam_jit = (N_gal / d.size * (1 + d.astype(np.float64)) for d in (delta_op, delta_jit))
    inversion = False  # whether check 2 ran
    if max(lam_op.max(), lam_jit.max()) < lc.LAM_SPLIT:
        u = np.asarray(jax.random.uniform(key, delta_op.shape))  # the inversion's uniforms
        unexplained |= ~inversion_explained(lam_op, lam_jit, counts_op, counts_jit, u)
        inversion = True
    return {"counts_op": counts_op, "counts_jit": counts_jit,
            "N_op": int(counts_op.sum()), "N_jit": int(counts_jit.sum()),
            "changed": np.flatnonzero(counts_op != counts_jit), "unexplained": np.flatnonzero(unexplained),
            "inversion": inversion}

"""Tests of validation/flips.py, the flip audit of the compiled generator
(test plan A4), on hand-made counts. Its use on compiled draws is in
test_compiled_steps.py.

The audit explains a count that changed under jax.jit by the rounding of the
cell's mean lam: with the Poisson CDF F(m; lam) and one uniform u per cell,
the inversion gives the count n = the number of m >= 0 with F(m; lam) <= u.
"""
import numpy as np
import pytest
from scipy import stats as sps

from validation import flips

pytestmark = pytest.mark.fast


def test_poisson_cdf():
    # F(m; lam) for m = 0..40 and lam from 0.01 to 400 against scipy, and
    # summed as lognormal_catalog.poisson_inversion sums it
    # (p(0) = exp(-lam), p(m) = p(m - 1) lam / m), so that the audit can
    # recount the inversion exactly (test_compiled_steps.py)
    lam = np.array([0.01, 0.5, 5.25, 23.9, 99.0, 400.0])
    for m in [0, 1, 7, 40]:
        np.testing.assert_allclose(flips.poisson_cdf(np.full(lam.shape, m), lam), sps.poisson.cdf(m, lam),
                                   rtol=1e-12, atol=1e-300)
    p, F = np.exp(-lam), np.exp(-lam)
    for m in range(1, 8):
        p = p * lam / m
        F = F + p
    np.testing.assert_array_equal(flips.poisson_cdf(np.full(lam.shape, 7), lam), F)
    # one m per cell
    np.testing.assert_array_equal(flips.poisson_cdf(np.array([0, 7]), lam[[0, 2]]),
                                  [np.exp(-0.01), F[2]])


def test_inversion_explained():
    # Cells of mean lam_op = 5.25 and lam_jit = 5.25 (1 + 1e-6). A count of 7
    # op by op and 8 compiled is explained only if u lies in
    # [F(7; lam_jit), F(7; lam_op)): n_jit = 8 needs F(7; lam_jit) <= u, and
    # n_op = 7 needs u < F(7; lam_op).
    lam_op, lam_jit = 5.25, 5.25 * (1 + 1e-6)
    F_op, F_jit = sps.poisson.cdf(7, lam_op), sps.poisson.cdf(7, lam_jit)
    assert F_jit < F_op  # F falls as lam grows
    inside = (F_op + F_jit) / 2
    u = np.array([inside, F_op + 1e-9, F_jit - 1e-9, inside, inside])
    n_op = np.array([7, 7, 7, 8, 7])
    # the fourth: the larger count on the side of the smaller lam, which no u
    # gives; the last: a change by two
    n_jit = np.array([8, 8, 8, 7, 9])
    explained = flips.inversion_explained(np.full(5, lam_op), np.full(5, lam_jit), n_op, n_jit, u)
    np.testing.assert_array_equal(explained, [True, False, False, False, False])
    # the same with the two paths swapped
    np.testing.assert_array_equal(
        flips.inversion_explained(np.full(5, lam_jit), np.full(5, lam_op), n_jit, n_op, u), explained)


def test_rounding_explained():
    # Check 0 of the audit: a compiled delta_g differs from the op-by-op one by
    # rounding only where |delta_jit - delta_op| <= TOL32 (1 + delta_op), with
    # TOL32 = 1e-5 of test_compiled_steps.py's A3 (measured at most 3.0e-6)
    assert flips.TOL32 == 1e-5
    delta_op = np.array([0.0, 0.0, 3.0, 3.0, -0.9, -0.9], np.float32)
    delta_jit = delta_op + np.array([9e-6, 2e-5, 3.9e-5, 4.1e-5, 0.9e-6, 1.1e-6], np.float32)
    np.testing.assert_array_equal(flips.rounding_explained(delta_op, delta_jit),
                                  [True, False, True, False, True, False])

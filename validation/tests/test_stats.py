"""Tests of the statistical tests in validation/stats.py on Gaussian data,
for which their distributions are known."""
import numpy as np
import pytest
from scipy import stats as scipy_stats

from validation import stats

pytestmark = pytest.mark.fast


def correlated_gaussian(rng, shape, p):
    """Gaussian realizations of p correlated bins with mean 1, std 0.1."""
    corr = 0.5 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    L = np.linalg.cholesky(0.01 * corr)
    return 1 + rng.standard_normal(shape + (p,)) @ L.T


@pytest.mark.parametrize("two_samples", [False, True])
def test_one_bin_is_students_t_test(two_samples):
    # With one bin, all three tests are Student's t test.
    rng = np.random.default_rng(1)
    X = 1 + 0.1 * rng.standard_normal((20, 1))
    if two_samples:
        reference = 1 + 0.1 * rng.standard_normal((30, 1))
        p_t = scipy_stats.ttest_ind(X[:, 0], reference[:, 0]).pvalue
    else:
        reference = np.array([0.97])
        p_t = scipy_stats.ttest_1samp(X[:, 0], reference[0]).pvalue
    assert stats.hotelling(X, reference)[1] == pytest.approx(p_t, rel=1e-10)
    assert stats.per_bin(X, reference)[1] == pytest.approx(p_t, rel=1e-10)
    assert stats.amplitude(X, reference)[2] == pytest.approx(p_t, rel=1e-10)


def p_values(test, two_samples, correlated):
    """p-values of a test for 2000 trials of a correct code, each with 25
    realizations of 8 bins (and a reference ensemble of 40 realizations)."""
    rng = np.random.default_rng(2)
    draw = correlated_gaussian if correlated else (
        lambda rng, shape, p: 1 + 0.1 * rng.standard_normal(shape + (p,)))
    X = draw(rng, (2000, 25), 8)
    references = draw(rng, (2000, 40), 8) if two_samples else np.ones((2000, 8))
    return np.array([getattr(stats, test)(x, ref)[-1] for x, ref in zip(X, references)])


@pytest.mark.parametrize("two_samples", [False, True])
@pytest.mark.parametrize("test", ["hotelling", "amplitude"])
def test_p_values_are_uniform_for_a_correct_code(test, two_samples):
    # If the code is correct, p is uniform between 0 and 1 (KS test).
    p = p_values(test, two_samples, correlated=True)
    assert scipy_stats.kstest(p, "uniform").pvalue > 0.01


@pytest.mark.parametrize("two_samples", [False, True])
def test_per_bin(two_samples):
    # Uniform for independent bins; for correlated bins the Sidak correction
    # is conservative, so small p-values are rarer than for a uniform p.
    p = p_values("per_bin", two_samples, correlated=False)
    assert scipy_stats.kstest(p, "uniform").pvalue > 0.01
    p = p_values("per_bin", two_samples, correlated=True)
    assert np.mean(p < 0.05) < 0.05


def test_mean_of_T2():
    # For a correct code the mean of T^2 is m p / (m - p - 1).
    rng = np.random.default_rng(3)
    X = correlated_gaussian(rng, (4000, 25), 8)
    T2 = [stats.hotelling(x, np.ones(8))[0] for x in X]
    m, p = 24, 8
    expected = m * p / (m - p - 1)
    # the std of T^2 is about 0.6 of its mean here, so allow 4 x 0.6 / sqrt(4000)
    assert np.mean(T2) == pytest.approx(expected, rel=0.04)


def test_an_offset_fails():
    # A 10% offset of every bin is 5 times the error of the mean (2% per bin)
    rng = np.random.default_rng(4)
    X = correlated_gaussian(rng, (25,), 8) * 1.1
    assert stats.hotelling(X, np.ones(8))[1] < stats.ALPHA
    assert stats.per_bin(X, np.ones(8))[1] < stats.ALPHA
    assert stats.amplitude(X, np.ones(8))[2] < stats.ALPHA


def test_per_bin_threshold():
    # 18 bins and 50 realizations: 4.1 sigma, as in the validation proposal
    assert stats.per_bin_threshold(18, 49) == pytest.approx(4.1, abs=0.05)
    # one bin and many realizations: the plain 3 sigma
    assert stats.per_bin_threshold(1, 10**6) == pytest.approx(3.0, abs=1e-4)

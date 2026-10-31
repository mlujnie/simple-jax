"""Statistical tests of an ensemble of realizations, against the expected mean
or against a reference ensemble.

Each test returns a p-value: the probability that a correct code is at least
this far off. A test fails if p < ALPHA, the two-sided 3 sigma rate (0.27%).

The three tests share three ingredients, computed by difference():

    d  the ensemble mean minus the expected mean (one sample), or minus the
       mean of the reference ensemble (two samples)
    C  the estimated covariance of d
    m  the number of degrees of freedom of C

One sample: N realizations X (N x p bins) against the expected mean mu,

    d = mean(X) - mu,      C = S / N,                        m = N - 1,

with S the sample covariance of X. Two samples: X (N x p) against a
reference ensemble Y (M x p),

    d = mean(X) - mean(Y), C = S_pooled (1/N + 1/M),          m = N + M - 2,

with S_pooled = ((N - 1) S_X + (M - 1) S_Y) / m. The two-sample form assumes
that X and Y have the same covariance, which is true if both codes are correct.

For Gaussian realizations, m C is Wishart distributed with m degrees of
freedom and independent of d, which makes the distributions of the Hotelling
and per-bin statistics below exact (Anderson 2003, An Introduction to
Multivariate Statistical Analysis, 3rd ed., ch. 5). P(k) is not Gaussian:
on 399 SIMPLE runs (n_gal monopole in 18 bins, and with the quadrupole in 36
bins), the three tests failed a correct code 0.2-0.5% of the time with 50
realizations, against the nominal 0.27%. With 25 realizations Hotelling's
test failed 1.0% of the time. validation/calibrate.py repeats this for every
test of tests/test_realspace.py and rsd_full. For the nine configs of
simple-jax #46 (SIMPLE 19f81ce; 5b792a5 for single_redshift and
realspace_brightness_temperature; 4289858, which makes the limit_ngal flux
limit exact (SIMPLE #22), for realspace_limit_ngal; with lognormal_galaxies
bb7334c; 500 realizations; the tests' bins): in 2000 random 50-seed subsets
of the 500, each kind of test failed 0.26-0.34% of the time, and no single
p-value fell below ALPHA in more than 5 ALPHA of the subsets. Before SIMPLE #22, the
amplitude test of the galaxies per slice of realspace_limit_ngal failed 8.6%
of the time, because SIMPLE's flux limit was 3.4e-4 above the exact one.
realspace_probabilistic is not calibrated yet.
"""
import numpy as np
from scipy import stats

# two-sided 3 sigma
ALPHA = 2 * stats.norm.sf(3)


def difference(X, reference):
    """Return d, C and m (see the module docstring).

    X is an (N x p) array of N realizations of p bins. reference is either the
    expected mean (p values) or a reference ensemble (M x p).
    """
    X = np.asarray(X, dtype=float)
    reference = np.asarray(reference, dtype=float)
    N = len(X)
    S_X = np.atleast_2d(np.cov(X, rowvar=False))
    if reference.ndim == 1:
        return X.mean(axis=0) - reference, S_X / N, N - 1
    M = len(reference)
    m = N + M - 2
    S_Y = np.atleast_2d(np.cov(reference, rowvar=False))
    S_pooled = ((N - 1) * S_X + (M - 1) * S_Y) / m
    return X.mean(axis=0) - reference.mean(axis=0), S_pooled * (1 / N + 1 / M), m


def hotelling(X, reference):
    """Hotelling's T^2 test of all p bins together. Returns T^2 and p.

    T^2 = d^T C^-1 d, and (m - p + 1) / (m p) T^2 follows the F distribution
    with p and m - p + 1 degrees of freedom. For one sample this is the
    familiar (N - p) / (p (N - 1)) T^2 ~ F(p, N - p). It needs m >= p, i.e.
    more realizations than bins.

    For a correct code the mean of T^2 is m p / (m - p - 1).
    """
    d, C, m = difference(X, reference)
    p = len(d)
    if m < p:
        raise ValueError(f"Hotelling's T^2 needs more realizations than bins ({p})")
    T2 = d @ np.linalg.solve(C, d)
    F = (m - p + 1) / (m * p) * T2
    return T2, stats.f.sf(F, p, m - p + 1)


def per_bin(X, reference):
    """Test of each bin, corrected for the number of bins. Returns t and p.

    t[i] = d[i] / sqrt(C[i, i]) is the deviation of bin i in units of its
    error, and follows Student's t distribution with m degrees of freedom.
    p is the probability that the worst of the p bins is at least this far
    off, 1 - (1 - p_worst)^p (Sidak correction). This is exact for independent
    bins. For correlated bins it is an approximation, which is conservative
    for Gaussian variables (Sidak 1967, JASA 62, 626).
    """
    d, C, m = difference(X, reference)
    t = d / np.sqrt(np.diag(C))
    p_worst = 2 * stats.t.sf(np.max(np.abs(t)), m)
    return t, -np.expm1(len(d) * np.log1p(-p_worst))


def per_bin_threshold(p, m):
    """The |t| above which per_bin fails, for p bins and m degrees of freedom."""
    alpha_bin = -np.expm1(np.log1p(-ALPHA) / p)
    return stats.t.isf(alpha_bin / 2, m)


def amplitude(X, reference):
    """Test of the overall amplitude. Returns A, its error sigma_A, and p.

    A is the fit of the ensemble mean to the expected shape mu, with
    inverse-variance weights w[i] = mu[i] / C[i, i]:

        A = 1 + (w . d) / (w . mu),    sigma_A = sqrt(w^T C w) / (w . mu),

    so A = 1 for a correct code. mu is the expected mean (one sample) or the
    mean of the reference ensemble (two samples). This equals fitting one
    amplitude A_r = (w . X_r) / (w . mu) to each realization and averaging.
    (A - 1) / sigma_A follows Student's t distribution with m degrees of
    freedom if w is fixed; here w comes from the data's own variances, so the
    distribution is close to, but not exactly, Student's t.
    """
    d, C, m = difference(X, reference)
    reference = np.asarray(reference, dtype=float)
    mu = reference if reference.ndim == 1 else reference.mean(axis=0)
    w = mu / np.diag(C)
    A = 1 + (w @ d) / (w @ mu)
    sigma_A = np.sqrt(w @ C @ w) / (w @ mu)
    return A, sigma_A, 2 * stats.t.sf(abs(A - 1) / sigma_A, m)

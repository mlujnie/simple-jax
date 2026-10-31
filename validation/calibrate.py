"""Calibration of the statistical tests: the current code against itself.

A correct code fails each p-value of the statistical tests with probability
stats.ALPHA (0.27%) if the tests are calibrated. This script checks that for
the statistical tests of the configs of tests/test_realspace.py and of
rsd_full (tests/test_rsd.py). It runs the current code (SIMPLE with
lognormal_galaxies) on each of the ten disjoint seed lists in
seeds.CALIBRATION, computes every
p-value of those tests for each list, exactly as the tests do, and counts how
often they fall below ALPHA (and below 1% and 5%) against how often they
should.
Ten lists give few p-values below ALPHA, so it also computes the rates from
random 50-seed subsets of all 500 realizations.

In the tests, a check (one call of `check` in tests/conftest.py, with one to
three p-values) fails if its smallest p-value is below ALPHA with seeds.TEST
and again with seeds.RERUN. Here every ordered pair of calibration lists
plays TEST and RERUN, to count how often a check would fail both times. The
rsd_full checks compare every list with the same stored reference ensemble,
so their differences from it are correlated between lists, with rho = 0.5
for 50 + 50 realizations; the script measures that correlation.

It also tests all 500 realizations together, which is about 3 times more
sensitive to a bias of the expectation (configs 1-3) than one list; for
rsd_full, whose reference keeps 50 realizations, only about 1.35 times.

Full tier, not run in CI: 10 lists x 50 seeds x 10 configs = 5000 runs of
about 4 s each; the report takes a few minutes. A config added to
test_realspace.CONFIGS needs `run` before `report` works again (`run` skips
the ensembles already stored). Run from the simple-jax folder:

    python -m validation.calibrate run OUT_DIR [LIST ...]   # run and store the ensembles
    python -m validation.calibrate report OUT_DIR           # p-values and failure rates

LIST are indices into seeds.CALIBRATION (default: all), so that several
processes can run different lists.
"""
import itertools
import os
import sys

import numpy as np

from validation import seeds, stats
from validation.configs import load_config
from validation.ensemble import load_reference, run_ensemble
from validation.tests import test_realspace, test_rsd

CONFIGS = test_realspace.CONFIGS + [test_rsd.CONFIG]
TRACERS = ["n_gal", "intensity", "cross"]
N_SUBSETS = 2000


def ensemble_file(out_dir, config_name, i):
    return os.path.join(out_dir, f"{config_name}_{i}.npz")


def run(out_dir, lists):
    """Run and store the ensemble of every config for the calibration lists
    `lists`, skipping the ensembles that are already stored."""
    for i in lists:
        for config_name in CONFIGS:
            path = ensemble_file(out_dir, config_name, i)
            if not os.path.exists(path):
                ensemble = run_ensemble(load_config(config_name), seeds.CALIBRATION[i])
                np.savez(path, **ensemble)


def p_values(ensembles, expected):
    """Every p-value of the statistical tests of configs 1-3 and rsd_full for
    one ensemble per config: {check: {test: p}}. The tests are called with a
    `check` that records the p-values, instead of the one in conftest.py,
    which fails and reruns."""
    result = {}

    def check_as(name):
        def check(config_name, test):
            result[name] = test(ensembles[config_name])
        return check
    test_realspace.test_galaxy_count(check_as("galaxy_count"))
    for config_name in test_realspace.CONFIGS:
        E = expected[config_name]
        test_realspace.test_mean_intensity(check_as(f"mean_intensity[{config_name}]"), E)
        test_realspace.test_galaxies_per_slice(check_as(f"galaxies_per_slice[{config_name}]"), E)
        test_realspace.test_mean_intensity_per_slice(check_as(f"mean_intensity_per_slice[{config_name}]"), E)
        for tracer, multipole in itertools.product(TRACERS, [0, 2]):
            test_realspace.test_multipole(check_as(f"multipole[{config_name}-{tracer}-P{multipole}]"),
                                          E, tracer, multipole)
    for tracer, multipole in itertools.product(TRACERS, [0, 2]):
        test_rsd.test_multipole_vs_reference(check_as(f"rsd[{tracer}-P{multipole}]"), tracer, multipole)
    return result


def rsd_t_correlation(ensembles):
    """The correlation between two lists of the per-bin deviations t of
    rsd_full from the reference (stats.per_bin), over all pairs of lists,
    multipoles and bins. rho = 0.5 if all lists share the reference."""
    reference = load_reference(test_rsd.CONFIG)
    n, L = load_config(test_rsd.CONFIG)["N_mesh"][0], reference["box_size"][0][0]
    low_k = reference["k"][0] < np.pi * n / L / 2
    pairs = []
    for tracer, multipole in itertools.product(TRACERS, [0, 2]):
        key = f"{tracer}_P{multipole}"
        t = [stats.per_bin(e[test_rsd.CONFIG][key][:, low_k], reference[key][:, low_k])[0] for e in ensembles]
        pairs += [(t[i], t[j]) for i, j in itertools.combinations(range(len(t)), 2)]
    t1, t2 = np.concatenate([a for a, _ in pairs]), np.concatenate([b for _, b in pairs])
    return np.corrcoef(t1, t2)[0, 1]


def report(out_dir):
    expected = {name: test_realspace.compute_expected(name) for name in test_realspace.CONFIGS}
    ensembles = [{name: dict(np.load(ensemble_file(out_dir, name, i))) for name in CONFIGS}
                 for i in range(len(seeds.CALIBRATION))]
    # p[i][check][test]: the p-values of calibration list i
    p = [p_values(e, expected) for e in ensembles]
    checks = list(p[0])
    np.savez(os.path.join(out_dir, "p_values.npz"),
             **{f"{c} {t}": [p_i[c][t] for p_i in p] for c in checks for t in p[0][c]})
    n_lists = len(p)
    print(f"{n_lists} lists of 50 seeds, {len(checks)} checks, ALPHA = {stats.ALPHA:.5f}\n")

    # 1. single p-values below ALPHA, 1% and 5%, by kind of test
    print("p-values below a threshold, by test (observed / expected for uniform p):")
    print(f"{'test':12s} {'number':>7s} {'< ALPHA':>14s} {'< 1%':>14s} {'< 5%':>14s}")
    kinds = sorted({t for c in checks for t in p[0][c]})
    for kind in kinds + ["all"]:
        values = np.array([p_i[c][t] for p_i in p for c in checks for t in p_i[c] if kind in (t, "all")])
        row = [f"{np.sum(values < a):4d} / {a * len(values):6.2f}" for a in (stats.ALPHA, 0.01, 0.05)]
        print(f"{kind:12s} {len(values):7d} " + " ".join(f"{r:>14s}" for r in row))

    # 2. checks that fail one list: min p < ALPHA. For independent p-values
    # the rate is 1 - (1 - ALPHA)^k for k p-values; it is less if they are
    # correlated, for nearly Gaussian two-sided statistics (Sidak 1967, JASA 62, 626)
    failed = np.array([[min(p_i[c].values()) < stats.ALPHA for c in checks] for p_i in p])
    implied = np.array([1 - (1 - stats.ALPHA) ** len(p[0][c]) for c in checks])
    print(f"\nchecks that fail one list: {failed.sum()} of {failed.size}, "
          f"expected at most {n_lists * implied.sum():.2f}")
    print(f"lists in which a check fails (a rerun is needed): {failed.any(axis=1).sum()} of {n_lists}, "
          f"expected at most {n_lists * (1 - np.prod(1 - implied)):.2f}")
    for i, j in zip(*np.nonzero(failed)):
        print(f"  list {i}: {checks[j]}", {t: float(value) for t, value in p[i][checks[j]].items()})

    # 3. checks that fail both the first list and the rerun, over all ordered pairs of lists
    both = sum(np.sum(failed[i] & failed[j]) for i, j in itertools.permutations(range(n_lists), 2))
    print(f"\nchecks that fail two lists: {both} in {n_lists * (n_lists - 1)} ordered pairs of lists")
    print(f"correlation of the rsd_full per-bin deviations between lists: {rsd_t_correlation(ensembles):.3f} "
          "(0.5 on average over reference ensembles)")

    # 4. all lists together: 500 realizations
    together = {name: {key: np.concatenate([e[name][key] for e in ensembles]) for key in ensembles[0][name]}
                for name in CONFIGS}
    p_all = p_values(together, expected)
    smallest = sorted((value, f"{c} {t}") for c in checks for t, value in p_all[c].items())[:5]
    print("\nall 500 realizations together, the five smallest p-values:")
    for value, name in smallest:
        print(f"  {name}: {value:.4f}")

    # 5. sharper rates than ten lists give: random 50-seed subsets of the 500
    # realizations (the same seeds for every config). Each subset is 50
    # independent realizations, so the mean rate over subsets is an unbiased
    # estimate of the rate for one list. The subsets overlap, so this is not
    # as precise as as many disjoint lists would be.
    rng = np.random.default_rng(1)
    subsets = []
    for _ in range(N_SUBSETS):
        i = rng.choice(len(together[CONFIGS[0]]["N_gal"]), 50, replace=False)
        subsets.append(p_values({name: {key: v[i] for key, v in e.items()} for name, e in together.items()},
                                expected))
    print(f"\n{N_SUBSETS} random 50-seed subsets, fraction of p-values below a threshold:")
    print(f"{'test':12s} {'< ALPHA':>8s} {'< 1%':>8s} {'< 5%':>8s}")
    for kind in kinds:
        values = np.array([s[c][kind] for s in subsets for c in checks if kind in s[c]])
        print(f"{kind:12s} " + " ".join(f"{np.mean(values < a):8.4f}" for a in (stats.ALPHA, 0.01, 0.05)))
    rerun = np.mean([any(min(s[c].values()) < stats.ALPHA for c in checks) for s in subsets])
    print(f"subsets in which a check fails (a rerun is needed): {rerun:.3f}")
    # all subsets share the 500-realization mean, so a 2 sigma offset of that
    # mean from the truth lifts one p-value's rate to about 3 ALPHA by chance
    print("p-values below ALPHA in more than 5 ALPHA of the subsets:")
    for c in checks:
        for t in subsets[0][c]:
            rate = np.mean([s[c][t] < stats.ALPHA for s in subsets])
            if rate > 5 * stats.ALPHA:
                print(f"  {c} {t}: {rate:.4f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], [int(i) for i in sys.argv[3:]] or range(len(seeds.CALIBRATION)))
    elif sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        raise SystemExit(__doc__)

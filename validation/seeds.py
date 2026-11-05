"""The fixed seed lists of the statistical and full tiers.

The lists are disjoint, so that the tested ensemble, its rerun, the stored
reference ensemble and the calibration ensembles are independent. SIMPLE
derives the mode seed of lognormal_galaxies from seed_lognormal with Python's
random module, and a few seeds share a mode seed (for example 42 and 501, 252
and 264), which gives them the same density field. tests/test_seed_lists.py
checks that no two seeds used here do.
"""
import random

# the tested ensemble
TEST = list(range(1, 51))
# a second, disjoint ensemble, used only if a test fails with TEST
RERUN = list(range(51, 101))
# the reference ensemble that make_reference.py stores
REFERENCE = list(range(101, 151))
# ten more disjoint lists of 50 seeds, for validation/calibrate.py: the seeds
# 151 to 652 without 264 and 501, which share a mode seed with 252 and 42
_calibration_seeds = [seed for seed in range(151, 653) if seed not in (264, 501)]
CALIBRATION = [_calibration_seeds[50 * i:50 * (i + 1)] for i in range(10)]
# the full tier (tests/test_paper.py): 100 seeds, and 100 more used only if a
# check fails with the first; the seeds 653 to 853 without 659, which shares a
# mode seed with a calibration seed
_full_seeds = [seed for seed in range(653, 854) if seed != 659]
FULL, FULL_RERUN = _full_seeds[:100], _full_seeds[100:]


def simple_mode_seed(seed):
    """The mode seed that SIMPLE passes to lognormal_galaxies for seed_lognormal
    = seed (run_lognormal_simulation_cpp: random.seed, then random.randint)."""
    return random.Random(int(seed)).randint(1, 100000)

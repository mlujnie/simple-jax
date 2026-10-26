"""The fixed seed lists of the statistical tier.

The lists are disjoint, so that the tested ensemble, its rerun and the stored
reference ensemble are independent. SIMPLE derives the mode seed of
lognormal_galaxies from seed_lognormal with Python's random module, and a few
seeds share a mode seed (for example 42 and 501, 252 and 264), which gives
them the same density field. test_seeds.py checks that no two seeds used here
do.
"""
import random

# the tested ensemble
TEST = list(range(1, 51))
# a second, disjoint ensemble, used only if a test fails with TEST
RERUN = list(range(51, 101))
# the reference ensemble that make_reference.py stores
REFERENCE = list(range(101, 151))


def simple_mode_seed(seed):
    """The mode seed that SIMPLE passes to lognormal_galaxies for seed_lognormal
    = seed (run_lognormal_simulation_cpp: random.seed, then random.randint)."""
    return random.Random(int(seed)).randint(1, 100000)

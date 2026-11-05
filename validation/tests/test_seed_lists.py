"""The seed lists of the statistical and full tiers are disjoint, and no two of their
seeds give lognormal_galaxies the same density field."""
import pytest

from validation import seeds

pytestmark = pytest.mark.fast


ALL_SEEDS = (seeds.TEST + seeds.RERUN + seeds.REFERENCE + sum(seeds.CALIBRATION, [])
             + seeds.FULL + seeds.FULL_RERUN)


def test_seed_lists_are_disjoint():
    assert len(set(ALL_SEEDS)) == len(ALL_SEEDS)
    assert [len(seed_list) for seed_list in seeds.CALIBRATION] == [50] * 10
    assert len(seeds.FULL) == len(seeds.FULL_RERUN) == 100


def test_no_shared_mode_seeds():
    # 42 and 501 share a mode seed, so the check would catch them
    assert seeds.simple_mode_seed(42) == seeds.simple_mode_seed(501)
    mode_seeds = [seeds.simple_mode_seed(seed) for seed in ALL_SEEDS]
    assert len(set(mode_seeds)) == len(mode_seeds)

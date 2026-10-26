"""The seed lists of the statistical tier are disjoint, and no two of their
seeds give lognormal_galaxies the same density field."""
import pytest

from validation import seeds

pytestmark = pytest.mark.fast


def test_seed_lists_are_disjoint():
    all_seeds = seeds.TEST + seeds.RERUN + seeds.REFERENCE
    assert len(set(all_seeds)) == len(all_seeds)


def test_no_shared_mode_seeds():
    # 42 and 501 share a mode seed, so the check would catch them
    assert seeds.simple_mode_seed(42) == seeds.simple_mode_seed(501)
    all_seeds = seeds.TEST + seeds.RERUN + seeds.REFERENCE
    mode_seeds = [seeds.simple_mode_seed(seed) for seed in all_seeds]
    assert len(set(mode_seeds)) == len(mode_seeds)

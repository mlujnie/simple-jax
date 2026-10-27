"""The mask of the realspace_masked config (validation/mask.py)."""
import h5py
import numpy as np
import pytest

from validation import mask
from validation.configs import load_config

pytestmark = pytest.mark.fast


def test_focal_plane():
    # 78 IFUs on every second cell of the 19 x 19 focal plane
    plane = mask.focal_plane()
    assert plane.sum() == 78
    assert plane[1::2, :].sum() == 0 and plane[:, 1::2].sum() == 0


def test_matches_get_hetdex_mask():
    # Numbers from the paper's own get_hetdex_mask (simple-paper-scripts
    # 4c26922) on a 512 x 512 sky grid with seed 0, which gave the same array
    # as mask.py: the number of observed IFUs, and the IFUs in each of the
    # first 20 rows (row 17 starts the second tiling, shifted by 17).
    sky = mask.hetdex_mask(512, 1, seed=0)[0]
    assert sky.sum() == 44329
    np.testing.assert_array_equal(sky.sum(axis=1)[:20], [63, 0, 125, 0, 156, 0, 156, 0, 109, 0,
                                                         109, 0, 156, 0, 156, 0, 125, 68, 63, 136])


def test_stored_mask():
    # the stored file is the mask that mask.py makes, the same in every slice
    with h5py.File(load_config("realspace_masked")["obs_mask"], "r") as f:
        stored = f["mask"][:]
    np.testing.assert_array_equal(stored, mask.hetdex_mask(512, 8, seed=0))
    assert np.all(stored == stored[0])
    # the mean and mean square quoted in realspace_masked.yaml
    np.testing.assert_allclose([stored.mean(), (stored**2).mean()], [0.16910, 0.036700], rtol=1e-4)

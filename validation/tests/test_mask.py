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


def test_stored_mask():
    # the stored file is the mask that mask.py makes, the same in every slice
    with h5py.File(load_config("realspace_masked")["obs_mask"], "r") as f:
        stored = f["mask"][:]
    np.testing.assert_array_equal(stored, mask.hetdex_mask(512, 8, seed=0))
    assert np.all(stored == stored[0])

"""Tests of simple_jax/tools.py, the port of SIMPLE a064a48's mask and YAML
helpers (simple/tools_python.py: get_cylinder_mask, get_checker_mask,
yaml_file_to_dictionary, yaml_stream_to_dictionary).

The masks must equal SIMPLE's exactly (values, dtype, shape). SIMPLE needs
pmesh, which CI does not install, so the expected masks are stored here: small
masks in full and the number of observed cells of larger ones. They are what
SIMPLE a064a48's own functions return: get_cylinder_mask(N_mesh)[0] and
get_checker_mask(N_mesh, N_cells)[0] for the slices, and .sum() of the whole
mask for the counts (the four functions need only numpy and astropy, so they
can be copied out of simple/tools_python.py to remake the values without
pmesh). When SIMPLE is installed, test_masks_as_simple compares with it
directly.

The port is plain numpy, so these tests run in both Pythons of CI.
"""
import glob
import os

import numpy as np
import pytest
import yaml as pyyaml
from astropy import units as u
from astropy.io.misc import yaml as astropy_yaml

from simple_jax import tools
from validation.configs import VALIDATION_DIR

pytestmark = pytest.mark.fast

# SIMPLE's cylinder slices. Both axes are centred on N_mesh[1]/2 with radius
# N_mesh[1]/2, so the first row and column are outside, and for
# N_mesh[1] != N_mesh[2] the cylinder is off centre along the third axis.
CYLINDER_SLICES = {
    (4, 4): [[0, 0, 0, 0],
             [0, 1, 1, 1],
             [0, 1, 1, 1],
             [0, 1, 1, 1]],
    (4, 6): [[0, 0, 0, 0, 0, 0],
             [0, 1, 1, 1, 0, 0],
             [0, 1, 1, 1, 0, 0],
             [0, 1, 1, 1, 0, 0]],
    (6, 4): [[0, 0, 0, 0],
             [0, 1, 1, 1],
             [0, 1, 1, 1],
             [0, 1, 1, 1],
             [0, 1, 1, 1],
             [0, 1, 1, 1]],
}
# SIMPLE's checker slices: (N_mesh[1], N_mesh[2], N_cells) -> slice
CHECKER_SLICES = {
    (4, 6, 1): [[0, 1, 0, 1, 0, 1],
                [0, 0, 0, 0, 0, 0],
                [0, 1, 0, 1, 0, 1],
                [0, 0, 0, 0, 0, 0]],
    (6, 8, 2): [[0, 0, 1, 1, 0, 0, 1, 1],
                [0, 0, 1, 1, 0, 0, 1, 1],
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 1, 0, 0, 1, 1],
                [0, 0, 1, 1, 0, 0, 1, 1]],
}
# number of observed cells in SIMPLE's masks:
# N_mesh -> (cylinder, checker with N_cells = 3, checker with N_cells = 5)
COUNTS = {
    (2, 8, 16): (90, 70, 60),
    (3, 16, 8): (267, 81, 90),
    (5, 7, 7): (160, 60, 50),
    (4, 7, 9): (128, 48, 80),
    (2, 9, 6): (76, 36, 10),
    (64, 64, 64): (205120, 65472, 65280),
    (16, 311, 311): (1214592, 386880, 386880),
    (8, 64, 32): (12568, 3960, 4080),
    (8, 33, 65): (6784, 4608, 4320),
}


@pytest.mark.parametrize("shape", list(CYLINDER_SLICES))
def test_cylinder_mask_small(shape):
    """The whole mask on small grids, with two slices along the line of sight."""
    mask = tools.get_cylinder_mask([2, *shape])
    assert mask.dtype == bool and mask.shape == (2, *shape)
    assert np.array_equal(mask, np.array([CYLINDER_SLICES[shape]] * 2, dtype=bool))


@pytest.mark.parametrize("key", list(CHECKER_SLICES))
def test_checker_mask_small(key):
    """The whole mask on small grids, with three slices along the line of sight."""
    n1, n2, N_cells = key
    mask = tools.get_checker_mask([3, n1, n2], N_cells)
    assert mask.dtype == np.float64 and mask.shape == (3, n1, n2)
    assert np.array_equal(mask, np.array([CHECKER_SLICES[key]] * 3, dtype=float))


def test_checker_mask_default_one_cell():
    """N_cells = 1 is the default."""
    assert np.array_equal(tools.get_checker_mask((2, 5, 7)), tools.get_checker_mask((2, 5, 7), 1))


@pytest.mark.parametrize("N_mesh", list(COUNTS))
def test_mask_counts(N_mesh):
    """Observed cells of square and non-square grids, as in SIMPLE; every slice the same."""
    masks = [tools.get_cylinder_mask(N_mesh), tools.get_checker_mask(N_mesh, 3), tools.get_checker_mask(N_mesh, 5)]
    for mask, count in zip(masks, COUNTS[N_mesh]):
        assert mask.shape == N_mesh and mask.sum() == count
        assert (mask == mask[:1]).all()


def test_cylinder_off_centre():
    """The finding in the docstring: for N_mesh = [2, 8, 16] only columns 1-7 have cells inside."""
    mask = tools.get_cylinder_mask(np.array([2, 8, 16]))
    assert np.array_equal(np.nonzero(mask[0].any(axis=0))[0], np.arange(1, 8))
    assert np.array_equal(np.nonzero(mask[0].any(axis=1))[0], np.arange(1, 8))


@pytest.mark.parametrize("N_mesh", [(1, 4, 6), (2, 8, 16), (3, 16, 8), (4, 7, 9), (8, 33, 65), (64, 64, 64)])
def test_masks_as_simple(N_mesh):
    """Exactly SIMPLE's masks, when SIMPLE is installed."""
    simple_tools = pytest.importorskip("simple.tools_python")
    pairs = [(simple_tools.get_cylinder_mask(N_mesh), tools.get_cylinder_mask(N_mesh))]
    pairs += [(simple_tools.get_checker_mask(N_mesh, n), tools.get_checker_mask(N_mesh, n)) for n in [1, 2, 3]]
    for expected, mask in pairs:
        assert mask.dtype == expected.dtype and np.array_equal(mask, expected)


CONFIGS = sorted(glob.glob(os.path.join(VALIDATION_DIR, "configs", "*.yaml")))


@pytest.mark.parametrize("filename", CONFIGS, ids=os.path.basename)
def test_yaml_configs(filename):
    """The validation configs read as with PyYAML's safe loader (they have no astropy tags)."""
    with open(filename) as f:
        expected = pyyaml.safe_load(f)
    assert tools.yaml_file_to_dictionary(filename) == expected
    with open(filename) as f:
        assert tools.yaml_stream_to_dictionary(f) == expected


def test_yaml_astropy_tags(tmp_path):
    """astropy's tags are read, as by SIMPLE's yaml_file_to_dictionary (astropy's loader)."""
    data = {"box_size": [512.0, 256.0] * u.Mpc, "N_mesh": [64, 32, 16], "redshift": 2.2}
    text = astropy_yaml.dump(data)
    assert "!astropy.units.Quantity" in text
    filename = tmp_path / "input.yaml"
    filename.write_text(text)
    for read in [tools.yaml_file_to_dictionary(str(filename)), tools.yaml_stream_to_dictionary(text)]:
        assert read.keys() == data.keys() and read["N_mesh"] == data["N_mesh"] and read["redshift"] == 2.2
        assert read["box_size"].unit == u.Mpc and np.array_equal(read["box_size"].value, [512.0, 256.0])

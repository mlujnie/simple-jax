"""SIMPLE's helpers for users: observation masks and YAML input files.

Ported from SIMPLE a064a48, simple/tools_python.py (yaml_file_to_dictionary,
yaml_stream_to_dictionary, get_cylinder_mask, get_checker_mask). They build
inputs once, before a run, so they are plain numpy, not JAX, and do not need
a recent Python.

A mask has the shape N_mesh of the mesh; its first axis is the line of sight.
SIMPLE multiplies the maps by it (1 or True: observed, 0 or False: not).
"""
import numpy as np
from astropy.io.misc import yaml


def yaml_stream_to_dictionary(stream):
    """The dictionary in an opened YAML file (or a YAML string).

    Read with astropy's YAML loader, as yaml_file_to_dictionary. It is PyYAML's
    safe loader that also reads astropy's tags (e.g. !astropy.units.Quantity).

    Not as in SIMPLE a064a48: SIMPLE's version calls `load`, which is not
    imported there (the import is commented out), so it raises NameError. It
    was meant to use PyYAML's full Loader; this port uses the same loader as
    yaml_file_to_dictionary instead, so that both read a file the same way.
    """
    return yaml.load(stream)


def yaml_file_to_dictionary(filename):
    """The dictionary in the YAML file `filename` (SIMPLE's input files)."""
    with open(filename, "r") as stream:
        return yaml_stream_to_dictionary(stream)


def get_cylinder_mask(N_mesh):
    """Boolean mask of a cylinder along the first axis (the line of sight).

    As in SIMPLE a064a48, exactly: cell (i, j) of a slice, i along the second
    axis and j along the third, is inside if

        sqrt((i - N_mesh[1]/2)^2 + (j - N_mesh[1]/2)^2) < N_mesh[1]/2.

    Both axes use N_mesh[1], so for N_mesh[1] != N_mesh[2] the cylinder is not
    centred on the third axis (for N_mesh = [2, 8, 16], only columns 1-7 of 16
    have cells inside). On the second axis (and on both when N_mesh[1] =
    N_mesh[2]) the centre is at index N/2, half a cell from the grid centre
    (N - 1)/2. The first row and column are always outside.
    """
    i = np.arange(N_mesh[1])[:, None] - N_mesh[1] / 2.0  # second axis, as a column
    j = np.arange(N_mesh[2])[None, :] - N_mesh[1] / 2.0  # third axis, as a row
    mask_2d = np.sqrt(i**2 + j**2) < N_mesh[1] / 2.0
    # the same slice at every position along the line of sight
    return np.repeat(mask_2d[None, :, :], N_mesh[0], axis=0)


def get_checker_mask(N_mesh, N_cells=1):
    """Checkerboard mask (floats 0 and 1), the same in every slice of the first axis.

    As in SIMPLE a064a48: the squares are N_cells x N_cells cells, and cell (i, j)
    of a slice is observed (1) if square (i // N_cells, j // N_cells) has an
    even row and an odd column, so a quarter of the squares are observed.
    """
    i = np.arange(N_mesh[1])[:, None]  # second axis, as a column
    j = np.arange(N_mesh[2])[None, :]  # third axis, as a row
    mask_2d = (((i // N_cells) % 2 == 0) & ((j // N_cells) % 2 == 1)).astype(float)
    return np.repeat(mask_2d[None, :, :], N_mesh[0], axis=0)

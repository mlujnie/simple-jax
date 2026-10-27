"""A HETDEX-like observation mask for the validation configs.

This is the mask of the SIMPLE paper's validation (get_hetdex_mask in
get_hetdex_specifications.py of mlujnie/simple-paper-scripts at 4c26922),
made for a smaller box and a coarser grid:

1. On a sky grid of 1 Mpc/h cells, a HETDEX shot (the focal plane) is a
   19 x 19 cell pattern with an IFU on every second cell. One IFU is 51 arcsec,
   about 1 Mpc/h at z = 2.2. Shots are tiled every 34 cells along y and 20 along
   z, with a second tiling shifted by (17, 10). Each shot is observed with the
   probability SHOT_PROBABILITY, which gives the HETDEX fill factor.
2. The mask of a cell is the number of IFUs in it (2 where two shots overlap).
   It is the same in every slice along the line of sight.
3. The mask is averaged over blocks of cells onto the config's grid, as
   SIMPLE's downsample_mask does for blocks of 2 x 2 x 2 cells.

The values are weights: SIMPLE multiplies the fields by them (obs_mask).
"""
import numpy as np

# fill factor 460,000 IFUs x (51 arcsec)^2 / 540 deg^2 = 0.17096, divided by
# the fill factor of a complete tiling, 0.23121951722236678 (both from
# get_hetdex_specifications.py)
SHOT_PROBABILITY = 460000 * 51**2 / (540 * 3600**2) / 0.23121951722236678


def focal_plane():
    """The 19 x 19 focal plane of a shot: 1 where an IFU is."""
    per_row = [6, 8, 8, 10, 10, 10, 10, 8, 8, 6]  # IFUs in each row of the 10 x 10 IFU grid
    ifus = np.zeros((10, 10))
    for i, n in enumerate(per_row):
        ifus[i, (10 - n) // 2:(10 + n) // 2] = 1
    ifus[4:7, 4:6] = 0  # the hole in the middle
    plane = np.zeros((19, 19))
    plane[::2, ::2] = ifus
    return plane


def hetdex_mask(n_fine, block, seed):
    """The mask on an n_fine^2 sky grid of 1 Mpc/h cells, averaged over
    block x block cells, as an (n, n, n) array with n = n_fine // block."""
    rng = np.random.RandomState(seed)  # the same draws as np.random.seed(seed)
    plane = focal_plane().T  # get_hetdex_mask adds focal_plane[j, i] at [i, j]
    sky = np.zeros((n_fine + 19, n_fine + 19))  # room for shots over the edge
    first = [(34 * i, 20 * j) for i in range(80) for j in range(80)]
    second = [(34 * i + 17, 20 * j + 10) for i in range(80) for j in range(80)]
    for y, z in first + second:
        # one draw for every shot, also outside the box, to keep the sequence
        observed = rng.choice([True, False], p=[SHOT_PROBABILITY, 1 - SHOT_PROBABILITY])
        if observed and y < n_fine and z < n_fine:
            sky[y:y + 19, z:z + 19] += plane
    sky = sky[:n_fine, :n_fine]  # shots over the edge are cut, not wrapped
    n = n_fine // block
    coarse = sky.reshape(n, block, n, block).mean(axis=(1, 3))
    return np.broadcast_to(coarse, (n, n, n)).copy()


if __name__ == "__main__":
    # write the mask of the realspace_masked config: a 512 Mpc/h box on a 64^3
    # grid, so 8 x 8 cells of 1 Mpc/h in each cell; seed 0, as in the paper
    import os

    import h5py

    from validation.configs import VALIDATION_DIR
    with h5py.File(os.path.join(VALIDATION_DIR, "inputs", "hetdex_like_mask_64.h5"), "w") as f:
        f.create_dataset("mask", data=hetdex_mask(512, 8, seed=0), compression="gzip")

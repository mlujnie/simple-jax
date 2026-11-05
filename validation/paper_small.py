"""Inputs of the realspace_paper_small configs: the flux limit and the noise.

    python -m validation.paper_small

writes the files the configs read:

inputs/flux_limits_smooth.ecsv
    The flux limit S_min(z) of the SIMPLE paper's validation (HETDEX limits
    divided by 5, inputs/validation_fluxlimits_wavedep_sensitivity.ecsv, from
    SIMPLE's tests/input),
    replaced by a cubic in z fitted to it over the box. The table zigzags
    every dz = 0.003 (about 2.5 Mpc/h), while SIMPLE takes the mean density
    and intensity of a slice from S_min at the slice centre. On the 8 Mpc/h
    slices here the centre value then differs from the slice average by 1%
    (up to 4%). On the smooth cubic it differs by less than 1e-4, so the test
    checks the selection and not this approximation.

inputs/sigma_noise_64.h5
    The standard deviation of the pixel noise in each cell, shaped as in the
    paper's noise mesh: sigma(z) / sqrt(number of IFUs in the cell), with
    sigma(z) the noise of one IFU at the slice centre: the sigma_noise column
    of inputs/validation_ifu_sigma_noise.ecsv (from SIMPLE's tests/input),
    which is the HETDEX noise of one IFU (column I_ifu_noise) divided by 30,
    as in the paper's validation. (The SIMPLE paper, Sec. 5, says "a factor
    of 300"; that is a typo for 30, checked against the scripts of the
    paper.) A cell of
    the 64^3 grid holds 8 x 8 cells of 1 Mpc/h, so it has 64 * mask IFUs. Where
    the mask is 0 there is no data, and sigma = 0. The whole mesh is
    multiplied by NOISE_SCALE, so that the pixel noise power after the mask,
    mean(W^2 sigma^2) V_cell, equals the Poisson noise power of the intensity
    of all galaxies, mean(W^2 shot_I) (test_paper_small.py checks this).
    Unscaled it would be 30 times larger in power and hide the signal; equal
    noise terms test both.

inputs/min_flux_mesh_64.h5 and inputs/selection_function.csv
    The flux limit and the detection probability of realspace_probabilistic.
    SIMPLE uses a selection_function table only with min_flux as a 3D mesh,
    so the mesh holds the smooth flux limit above at each slice centre, the
    same in every cell of the slice. The table gives the probability p of
    detecting a galaxy whose flux is r times the limit of its cell: a
    smoothstep in ln r, p = 3t^2 - 2t^3 with t = ln(r / 0.5) / ln 4, which
    rises from 0 at r = 0.5 through 1/2 at r = 1 to 1 at r = 2, on 41 points.
"""
import os

import h5py
import numpy as np
from astropy.cosmology import Cosmology
from astropy.table import Table
from scipy.interpolate import interp1d

from validation import intensity
from validation.configs import VALIDATION_DIR, load_config

INPUTS = os.path.join(VALIDATION_DIR, "inputs")
# (Poisson / unscaled pixel noise power)^(1/2) of realspace_paper_small_all,
# (3.87e-44 / 1.18e-42)^(1/2) in I_UNIT^2 (Mpc/h)^3, rounded
NOISE_SCALE = 0.181


def smooth_flux_limit(table, z_low, z_high):
    """A table of S_min(z) on 1000 points from z_low to z_high: the cubic in z
    that best fits the rows of table (an astropy Table with columns redshift
    and min_flux) in that range."""
    z, S = np.asarray(table["redshift"]), np.asarray(table["min_flux"])
    inside = (z >= z_low) & (z <= z_high)
    fit = np.polynomial.Polynomial.fit(z[inside], S[inside], deg=3)
    z_new = np.linspace(z_low, z_high, 1000)
    return Table({"redshift": z_new, "min_flux": fit(z_new) * table["min_flux"].unit})


def sigma_noise_mesh(table, z_slices, mask, ifus_per_cell=64):
    """sigma(z) / sqrt(ifus_per_cell mask) in each cell, 0 where mask = 0, as an
    (n, n, n) array in the unit of the table's sigma_noise column;
    ifus_per_cell is the number of 1 Mpc/h cells in a cell (64 on the 64^3
    grid of a 512 Mpc/h box). z_slices
    are the redshifts of the slice centres; sigma(z) is interpolated linearly
    in the table, as SIMPLE does for a sigma_noise table."""
    # beyond the table its first and last values, as SIMPLE does
    sigma = interp1d(table["redshift"], table["sigma_noise"], bounds_error=False,
                     fill_value=(table["sigma_noise"][0], table["sigma_noise"][-1]))(z_slices)
    n_ifu = ifus_per_cell * mask
    return np.where(n_ifu > 0, sigma[:, None, None] / np.sqrt(np.where(n_ifu > 0, n_ifu, 1)), 0.0)


def selection_function_table():
    """The detection probability p at 41 flux ratios r from 0.5 to 2 (see above)."""
    r = np.geomspace(0.5, 2.0, 41)
    t = np.log(r / 0.5) / np.log(4.0)
    return Table({"flux_ratio": r, "p": 3 * t**2 - 2 * t**3})


def make_inputs():
    """The smooth flux-limit table, the sigma_noise mesh (with its unit), the
    min_flux mesh (in the table's unit) and the selection function table."""
    config = load_config("realspace_paper_small_all")
    cosmo = Cosmology.read(config["cosmology"], format="ascii.ecsv")
    z_sub = intensity.slice_redshifts(config, cosmo)
    # the box, with a margin of one slice on each side
    dz = z_sub[1, 0] - z_sub[0, 0]
    flux = Table.read(os.path.join(INPUTS, "validation_fluxlimits_wavedep_sensitivity.ecsv"),
                      format="ascii.ecsv")
    smooth = smooth_flux_limit(flux, z_sub.min() - dz, z_sub.max() + dz)

    noise = Table.read(os.path.join(INPUTS, "validation_ifu_sigma_noise.ecsv"), format="ascii.ecsv")
    with h5py.File(config["obs_mask"], "r") as f:
        mask = f["mask"][:]
    z_slices = intensity.slice_redshifts(config, cosmo, n_sub=1)[:, 0]
    sigma = NOISE_SCALE * sigma_noise_mesh(noise, z_slices, mask)
    # the smooth flux limit at each slice centre, the same across the slice
    S = np.interp(z_slices, smooth["redshift"], smooth["min_flux"])
    min_flux = np.broadcast_to(S[:, None, None], mask.shape)
    return smooth, sigma, str(noise["sigma_noise"].unit), min_flux, selection_function_table()


if __name__ == "__main__":
    smooth, sigma, unit, min_flux, selection = make_inputs()
    smooth.write(os.path.join(INPUTS, "flux_limits_smooth.ecsv"), format="ascii.ecsv", overwrite=True)
    with h5py.File(os.path.join(INPUTS, "sigma_noise_64.h5"), "w") as f:
        f.create_dataset("sigma_noise", data=sigma, compression="gzip")
        f["sigma_noise"].attrs["unit"] = unit
    # SIMPLE reads a min_flux mesh from the dataset min_flux and its unit attribute
    with h5py.File(os.path.join(INPUTS, "min_flux_mesh_64.h5"), "w") as f:
        f.create_dataset("min_flux", data=min_flux, compression="gzip")
        f["min_flux"].attrs["unit"] = str(smooth["min_flux"].unit)
    selection.write(os.path.join(INPUTS, "selection_function.csv"), format="csv", overwrite=True)

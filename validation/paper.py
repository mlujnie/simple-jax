"""Inputs of the realspace_paper configs (the full tier).

    python -m validation.paper

writes the files the configs read (make_inputs; make_meshes writes only the
two meshes). The two meshes are 311^3 float64 arrays
(about 0.2 GB each), so they are made here and not stored in git
(.gitignore):

inputs/planck18_cosmology.ecsv
    astropy's Planck18, the cosmology of the SIMPLE paper's validation
    (astropy's stated source: Planck Collaboration 2020, A&A 641, A6, Table 2,
    TT,TE,EE+lowE+lensing+BAO; the numbers were not checked against the
    paper here). H0 = 67.66, Om0 = 0.30966 (without the 0.06 eV neutrino),
    Ob0 = 0.04897.

inputs/paper_pk.dat, inputs/paper_fnu.dat
    The linear P(k) (k in h/Mpc, P in (Mpc/h)^3) and the growth rate f(k) at
    the box's redshift for that cosmology, lnAs = 3.094 and n_s = 0.9645, from
    simple_jax.linear_power as it was up to simple-jax 40e4496 (the port of
    lognormal_galaxies' compute_pk, with its neutrino arguments and constants;
    the module now gives a P(k) that differs by up to 2.4 %, see
    docs/differences_from_simple.md, entry 5). The files are kept as they
    are: they are the input of the full tier, and any P(k) will do. A_s is taken
    at 0.05/Mpc, as in simple-jax, not at 0.002/Mpc as in SIMPLE, so this P(k)
    is about 12% above SIMPLE's for the same lnAs (linear-power/ in the
    project files). The configs give it as a file, because the validation's
    JAX generator reads one (backends.run_jax).

inputs/hetdex_like_mask_311.h5
    The paper's HETDEX-like mask: mask.hetdex_mask on 622^2 cells of 1 Mpc/h,
    averaged over 2 x 2 cells onto the 311^3 grid, seed 0.

inputs/sigma_noise_311.h5
    The paper's pixel noise: sigma(z) / sqrt(4 mask), with sigma(z) the
    sigma_noise column of inputs/validation_ifu_sigma_noise.ecsv (HETDEX's
    noise of one IFU divided by 30) at each slice centre; a 2 Mpc/h cell holds
    2 x 2 cells of 1 Mpc/h, so 4 mask IFUs: 0, 1 or 2 here (33172, 62355
    and 1194 of the 311^2 sky cells), the paper's N_IFU. The paper's Sec. 5
    says the noise is reduced by 300; paper_small.py records that this is a
    typo for 30, found against the paper's scripts in an earlier step (not
    re-checked here). 0 where the mask is 0 (no data; what the paper's scripts
    did there was not checked). Not scaled, unlike realspace_paper_small's.
"""
import os

import h5py
import numpy as np
from astropy.cosmology import Planck18
from astropy.table import Table

from validation import intensity, mask, paper_small
from validation.configs import VALIDATION_DIR, load_config

INPUTS = os.path.join(VALIDATION_DIR, "inputs")


def make_inputs():
    """Write the five input files of the realspace_paper configs."""
    Planck18.write(os.path.join(INPUTS, "planck18_cosmology.ecsv"), format="ascii.ecsv", overwrite=True)
    config = load_config("realspace_paper_all")

    from simple_jax import linear_power  # needs JAX, so a recent Python
    k, P, f = linear_power.compute_pk_simple(Planck18, config["n_s"], config["lnAs"], config["redshift"])
    np.savetxt(config["input_pk_filename"], np.c_[k, P])
    np.savetxt(config["f_growth_filename"], np.c_[k, f])
    make_meshes()


def make_meshes():
    """Write only the two meshes (the mask and the noise), which are not in
    git, and leave the three tracked files as they are."""
    config = load_config("realspace_paper_all")
    W = mask.hetdex_mask(622, 2, seed=0)
    with h5py.File(config["obs_mask"], "w") as ff:
        ff.create_dataset("mask", data=W, compression="gzip")

    noise = Table.read(os.path.join(INPUTS, "validation_ifu_sigma_noise.ecsv"), format="ascii.ecsv")
    z_slices = intensity.slice_redshifts(config, Planck18, n_sub=1)[:, 0]
    sigma = paper_small.sigma_noise_mesh(noise, z_slices, W, ifus_per_cell=4)
    with h5py.File(config["sigma_noise"], "w") as ff:
        ff.create_dataset("sigma_noise", data=sigma, compression="gzip")
        ff["sigma_noise"].attrs["unit"] = str(noise["sigma_noise"].unit)


if __name__ == "__main__":
    make_inputs()

"""SIMPLE's input forms that simple_jax.simple_interface.LognormalIntensityMock
reads since step P14b (SIMPLE a064a48, docs/input_formats.rst), on four input
dictionaries, and the values that depend on them, for test_input_forms.py:
values(lim) works on SIMPLE's mock and on simple_jax's. In SIMPLE's Python
(named by SIMPLE_PYTHON):

    python -m validation.simple_input_forms <out_dir>

writes the ECSV tables to <out_dir> and saves SIMPLE's values of all
dictionaries to <out_dir>/simple.npz, as "<name>/<value>". Needs SIMPLE or
JAX, not both.

The setup of every dictionary: a box of 400 x 300 x 200 Mpc (not Mpc/h),
z = 2.0, Planck18 by name, the luminosity function of SIMPLE's tutorial as a
Python function (the Schechter function of SIMPLE's
demo/simple_tutorial_notebook.ipynb, which cites Konno et al. 2016, ApJ 823,
20; by the automated review of PR #78, its parameters are the z = 2.2 fit
with alpha fixed at -1.8 in their Table 5, not the paper's main fit: not
checked here, the paper could not be opened), Lmin = 2e41 erg/s,
Lmax = inf, Lyman alpha, both maps of the detected galaxies, no RSD, mask or
smoothing, and no kmin, kmax or nkbin:

* functions: voxel_length 6.2 Mpc along each axis, which gives cells of
  6.25 Mpc (see below), min_flux and sigma_noise as functions of z;
* limit_ngal_function: limit_ngal as a function of z;
* limit_ngal_table: limit_ngal and sigma_noise as ECSV tables of z (31
  redshifts from 1.6 to 2.4);
* cosmology_dict: the cosmology as a dict of FlatwCDM's parameters (w0 =
  -0.9), N_mesh (32, 24, 16) next to voxel_length (N_mesh wins), kmin in
  1/Mpc and the deprecated dk in 1/Mpc (SIMPLE stops on a plain number
  for dk when kmax is its default).

The default k bins of simple-jax are not SIMPLE's any more
(docs/differences_from_simple.md, entry 15), so test_input_forms.py compares
kmin, kmax and nkbin with SIMPLE's only where the form gives them (kmin of
cosmology_dict).

simple-jax needs cubic cells (simple_jax.lognormal_field.cubic_cell), so
every mesh here has them: 400 / 6.2 = 64.5, 300 / 6.2 = 48.4 and
200 / 6.2 = 32.3 are rounded down to (64, 48, 32) cells, of 6.25 Mpc along
each axis; (32, 24, 16) cells are 12.5 Mpc along each axis. (Until the
generator's grid became the mesh, voxel_length was (6.5, 7, 9) Mpc, which
gave (61, 42, 22) cells of 6.56, 7.14 and 9.09 Mpc.)
"""
import os
import sys

import astropy.units as u
import numpy as np
from astropy.table import Table

FLUX = u.erg / u.s / u.cm**2
I_UNIT = u.erg / (u.s * u.cm**2 * u.arcsec**2 * u.AA)
Z = np.linspace(1.87, 2.13, 261)  # redshifts in the box (z = 2 +- 0.136) for the flux limit


def luminosity_function(L):
    """dn/dL in Mpc^-3 per 1e42 erg/s at L in 1e42 erg/s, as SIMPLE's tutorial."""
    Lstar, phistar, alpha = 4.87, 3.37e-4, -1.8
    return phistar * (L / Lstar)**alpha * np.exp(-L / Lstar) / Lstar


def min_flux(z):
    return 2e-17 * ((1 + z) / 3)**3 * FLUX


def limit_ngal(z):
    return 2e-3 * np.exp(-(z - 2.0)) / u.Mpc**3


def sigma_noise(z):
    return 2e-22 * ((1 + z) / 3)**2 * I_UNIT


def configs(out_dir):
    """{name: input dictionary}, the tables written to out_dir."""
    z = np.linspace(1.6, 2.4, 31)
    tables = {key: os.path.join(out_dir, key + ".ecsv") for key in ["limit_ngal", "sigma_noise"]}
    Table({"redshift": z, "limit_ngal": limit_ngal(z)}).write(tables["limit_ngal"], overwrite=True)
    Table({"redshift": z, "sigma_noise": sigma_noise(z)}).write(tables["sigma_noise"], overwrite=True)
    base = {"bias": 1.5, "redshift": 2.0, "single_redshift": False, "RSD": False,
            "box_size": np.array([400, 300, 200]) * u.Mpc, "voxel_length": np.array([6.2, 6.2, 6.2]) * u.Mpc,
            "luminosity_unit": 1e42 * u.erg / u.s, "Lmin": 2e41 * u.erg / u.s, "Lmax": np.inf * u.erg / u.s,
            "galaxy_selection": {"intensity": "detected", "n_gal": "detected"},
            "lambda_restframe": 1215.67 * u.AA, "luminosity_function": luminosity_function,
            "run_pk": {"intensity": True}, "seed_lognormal": 1, "cosmology": "Planck18",
            "lnAs": 3.094, "n_s": 0.9645, "verbose": False, "out_dir": out_dir}
    flat_wcdm = {"H0": 70.0, "Om0": 0.3, "w0": -0.9, "Tcmb0": 2.7255, "m_nu": [0.0, 0.0, 0.06], "Ob0": 0.049}
    return {"functions": dict(base, min_flux=min_flux, sigma_noise=sigma_noise),
            "limit_ngal_function": dict(base, limit_ngal=limit_ngal),
            "limit_ngal_table": dict(base, limit_ngal=tables["limit_ngal"], sigma_noise=tables["sigma_noise"]),
            "cosmology_dict": dict(base, cosmology=flat_wcdm, N_mesh=[32, 24, 16], dk=0.05 / u.Mpc,
                                   kmin=0.02 / u.Mpc)}


def test_catalog():
    """Redshifts (uniform in 1.87 to 2.13, inside the box) and fluxes
    (log-uniform in 1e-18 to 1e-15 erg/s/cm^2) of 20,000 galaxies."""
    rng = np.random.default_rng(5)
    return rng.uniform(1.87, 2.13, 20000), 10**rng.uniform(-18, -15, 20000)


def make_mock(cls, config):
    """The mock of `config`, with the test catalog's detections in
    lim.cat["detected"]: SIMPLE's apply_selection_function, which also turns
    limit_ngal into min_flux; simple_jax's detect."""
    lim = cls(dict(config))
    z, flux = test_catalog()
    if hasattr(lim, "detect"):  # simple_jax
        lim.cat = {"detected": np.asarray(lim.detect({"flux": flux, "cosmo_redshift": z}))}
    else:
        lim.cat = {"flux": flux * FLUX, "cosmo_redshift": z}
        lim.apply_selection_function()
    return lim


def values(lim):
    """{name: value as a float array}: N_mesh, the k bins (h/Mpc), the
    cosmology, n_bar_gal, the slice redshifts, the expected mean intensity and
    n_gal of each slice, the detections, the flux limit at Z (if any) and
    sigma of each slice (for sigma_noise of z), as SIMPLE's
    get_intensity_noise_cube computes it."""
    Mpch, cosmo = lim.Mpch, lim.astropy_cosmo
    v = {"N_mesh": lim.N_mesh, "nkbin": lim.nkbin, "H0": cosmo.H0.value, "Om0": cosmo.Om0,
         "w0": getattr(cosmo, "w0", -1.0), "n_bar_gal": lim.n_bar_gal.to_value(u.Mpc**-3),
         "z_slices": lim.redshift_mesh_axis, "detected": lim.cat["detected"],
         "I_mean": lim.mean_intensity_per_redshift_mesh.to_value(I_UNIT),
         "n_bar": lim.mean_ngal_per_redshift_mesh.to_value(u.Mpc**-3)}
    v.update({key: u.Quantity(getattr(lim, key), 1 / Mpch).to_value(1 / Mpch) for key in ["kmin", "kmax"]})
    if lim.min_flux is not None:
        v["min_flux"] = (lim.min_flux(Z) if callable(lim.min_flux) else lim.min_flux * np.ones(len(Z))).to_value(FLUX)
    if callable(lim.sigma_noise):  # SIMPLE
        v["sigma"] = lim.sigma_noise(lim.redshift_mesh_axis).to_value(I_UNIT)
    elif np.ndim(lim.sigma_noise) == 3:  # simple_jax: sigma of each slice, in lim.unit
        v["sigma"] = lim.sigma_noise[:, 0, 0] * lim.unit.to(I_UNIT)
    return {key: np.asarray(value, dtype=float).ravel() for key, value in v.items()}


if __name__ == "__main__":
    from simple.simple import LognormalIntensityMock

    out_dir = sys.argv[1]
    results = {}
    for name, config in configs(out_dir).items():
        lim = make_mock(LognormalIntensityMock, config)
        results.update({f"{name}/{key}": value for key, value in values(lim).items()})
    np.savez(os.path.join(out_dir, "simple.npz"), **results)

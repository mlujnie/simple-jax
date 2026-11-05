"""SIMPLE's attribute and method names that simple_jax.simple_interface.
LognormalIntensityMock keeps as aliases (see docs/differences_from_simple.md),
evaluated on the ten validation configs with maps (all but generator_only)
as plain numbers, for test_simple_interface.py: names(lim) works on SIMPLE a064a48's mock and on
simple_jax's. In SIMPLE's Python (named by SIMPLE_PYTHON):

    python -m validation.simple_names <out.npz>

saves SIMPLE's values of all configs to <out.npz>, as "<config>/<name>".
Nothing is drawn at random and no catalog or mesh is made, so the names that
need one (n_bar_gal_mesh, n_gal_detected and the measured slice means of a
min_flux mesh) are tested on the JAX side only. Needs SIMPLE or JAX, not both.
"""
import os
import shutil
import sys

import astropy.units as u
import numpy as np

from validation.configs import load_config

CONFIGS = ["realspace_unsmoothed", "realspace_masked", "realspace_paper_small_all",
           "realspace_paper_small_detected", "realspace_paper_small_undetected",
           "realspace_probabilistic", "realspace_limit_ngal", "realspace_brightness_temperature",
           "rsd_full", "single_redshift"]
TRACERS = ["intensity", "n_gal", "cross", "sky_subtracted_intensity", "sky_subtracted_cross"]
FLUX = u.erg / u.s / u.cm**2
Z = np.linspace(2.0, 2.5, 6)  # redshifts
L = np.logspace(-1.5, 1.5, 7)  # luminosities in luminosity_unit
R = np.linspace(0.0, 2.5, 11)  # flux ratios r = flux / S_lim
K = np.linspace(0.01, 0.39, 9)  # wavenumbers in h/Mpc


def make_mock(cls, name, out_dir):
    """The mock of config `name` with seed 0, writing to out_dir. For SIMPLE,
    as its run would: the input P(k) copied where SIMPLE reads it, and
    limit_ngal turned into min_flux (apply_selection_function, here on one
    galaxy, since S_lim does not depend on the catalog)."""
    config = dict(load_config(name), seed_lognormal=0, out_dir=str(out_dir))
    os.makedirs(os.path.join(out_dir, "inputs"), exist_ok=True)
    shutil.copy(config["input_pk_filename"], os.path.join(out_dir, "inputs", "example_pk.txt"))
    lim = cls(config)
    if lim.min_flux is None and config.get("limit_ngal") is not None:  # SIMPLE before its selection
        lim.cat = {"flux": np.ones(1) * FLUX, "cosmo_redshift": np.array([lim.redshift])}
        lim.apply_selection_function()
    return lim


def number(value, unit=None):
    """value as a float array, in `unit` if given; nan for None."""
    if value is None:
        return np.array(np.nan)
    if unit is not None:
        return np.asarray(u.Quantity(value).to_value(unit), dtype=float)
    return np.asarray(value, dtype=float)


def names(lim):
    """{name: value as a float array (nan for None), or a string for the file names}."""
    v = {}
    # the inputs (sigma_par first, since SIMPLE sets nuObs_mean in it)
    v["sigma_par"] = number(lim.sigma_par(), lim.Mpch)
    v["sigma_perp"] = number(lim.sigma_perp(), lim.Mpch)
    v["lambda_restframe"] = number(lim.lambda_restframe, u.AA)
    v["nu_restframe"] = number(lim.nu_restframe, u.Hz)
    for key, unit in [("nuObs_mean", u.Hz), ("dlambda", u.AA), ("dnu", u.Hz), ("sigma_beam", u.rad)]:
        v[key] = number(getattr(lim, key, None), unit)  # SIMPLE: no attribute if not given
    v["footprint_radius"] = number(lim.footprint_radius, u.rad)
    for key in ["do_spectral_smooth", "do_angular_smooth", "do_spectral_tophat_smooth", "min_flux_is_mesh",
                "LOS", "obs_mask"]:
        v[key] = number(getattr(lim, key))
    for key in ["min_flux_file", "limit_ngal_file", "sigma_noise_file"]:
        v[key] = np.array(str(getattr(lim, key, None)))
    v["run_pk"] = number([lim.run_pk[t] for t in TRACERS])
    p = lim.detection_probability
    v["detection_probability"] = number(None if p is None else p(R))
    S = lim.min_flux
    v["min_flux"] = number(S(Z) if callable(S) else S, FLUX)
    # the box
    v["voxel_length"] = number(lim.voxel_length, lim.Mpch)
    v["voxel_volume"] = number(lim.voxel_volume, lim.Mpch**3)
    v["k_Nyquist"] = number(lim.k_Nyquist, 1 / lim.Mpch)
    v["redshift_mesh_axis"] = number(lim.redshift_mesh_axis)
    v["mean_redshift"] = number(lim.mean_redshift)
    v["delta_redshift"] = number(lim.delta_redshift)
    v["minimum_distance"] = number(lim.minimum_distance, lim.Mpch)
    v["get_comoving_distance_per_delta_z"] = number(lim.get_comoving_distance_per_delta_z(Z, 0.1), u.Mpc)
    # the luminosity function and the input P(k)
    v["luminosity_function"] = number(lim.luminosity_function(L))
    v["log10_luminosity_function"] = number(lim.log10_luminosity_function(np.log10(L)))
    v["luminosity_function_times_L"] = number(lim.luminosity_function_times_L(L))
    v["input_power_spectrum"] = number(lim.input_power_spectrum(K), lim.Mpch**3)
    # the means, in the map's unit (uK, or per arcsec^2 and AA or Hz) and Mpc^-3
    if lim.brightness_temperature:
        map_unit = u.uK
    else:
        map_unit = FLUX / u.arcsec**2 / (u.AA if lim.lambda_restframe is not None else u.Hz)
    v["intensity_per_luminosity_density"] = number(lim.intensity_per_luminosity_density(Z),
                                                   map_unit / (u.erg / u.s / u.Mpc**3))
    z = lim.redshift_mesh_axis if lim.min_flux_is_mesh else Z  # a mesh needs the slice redshifts
    for tracer, unit in [("intensity", map_unit), ("n_gal", u.Mpc**-3)]:
        for selection in ["all", "detected", "undetected"]:
            mean = lim.mean_intensity_per_redshift(z, selection, tracer, use_mesh_means=False)
            v["mean_intensity_per_redshift_" + tracer + "_" + selection] = number(mean, unit)
    if not lim.min_flux_is_mesh:  # with a mesh it is the measured mean of the painted mesh
        v["mean_intensity_per_redshift_mesh"] = number(lim.mean_intensity_per_redshift_mesh, map_unit)
    v["mean_ngal_per_redshift_mesh"] = number(lim.mean_ngal_per_redshift_mesh, u.Mpc**-3)
    if lim.min_flux_is_mesh:
        L_lim = np.logspace(-1, 1, 50)  # in luminosity_unit
        for m in [0, 1, 2]:
            v["mean_selected_luminosity_moment_" + str(m)] = number(
                [lim.mean_selected_luminosity_moment(L_lim, s, m) for s in ["detected", "undetected"]])
    v["copy_info"] = number(lim.copy_info().N_mesh)
    return v


if __name__ == "__main__":
    import tempfile

    from simple.simple import LognormalIntensityMock

    out = {}
    for name in CONFIGS:
        lim = make_mock(LognormalIntensityMock, name, tempfile.mkdtemp())
        out.update({name + "/" + key: value for key, value in names(lim).items()})
    np.savez(sys.argv[1], **out)

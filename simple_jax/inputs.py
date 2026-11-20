"""Checks of the input dictionary, before and while IntensityMock reads it.

A key that the code does not know used to be ignored, so a misspelled key
(sigma_nosie, Rsd, nkbins) silently gave the default, and a switch written
as text (RSD: 'no') switched the option on, since every non-empty string is
true in Python. These checks raise instead, and warn about a key that is
given but not used. Plain Python: nothing here needs JAX.
"""
import difflib
import warnings

import numpy as np

# Every key that the classes of simple-jax read (docs/inputs.md describes
# each). They are SIMPLE's keys (SIMPLE 25add5b, simple/simple.py).
KNOWN_KEYS = [
    # cosmology and input P(k)
    "cosmology", "n_s", "lnAs", "bias", "input_pk_filename", "f_growth_filename",
    # box
    "redshift", "box_size", "N_mesh", "voxel_length", "single_redshift", "RSD",
    # line and map
    "lambda_restframe", "nu_restframe", "brightness_temperature",
    # luminosity function
    "luminosity_unit", "luminosity_function", "Lmin", "Lmax",
    # detection
    "galaxy_selection", "min_flux", "limit_ngal", "selection_function",
    # smoothing
    "do_spectral_smooth", "dlambda", "dnu", "do_spectral_tophat_smooth", "do_angular_smooth", "sigma_beam",
    # noise, mask and sky subtraction
    "sigma_noise", "obs_mask", "footprint_radius",
    # power spectra
    "run_pk", "kmin", "kmax", "nkbin", "dk",
    # SIMPLE's class (simple_interface.LognormalIntensityMock): seed and output files
    "seed_lognormal", "out_dir", "outfile_prefix",
]
# Keys of SIMPLE that simple-jax dropped, and what happens instead. They
# are accepted, so that an input written for SIMPLE still loads, with a
# warning if they ask for what simple-jax does not do (see check_keys).
DROPPED_KEYS = {
    "verbose": "simple-jax prints nothing",
    "calc_pk_lognormal": "simple-jax does not compute lognormal_galaxies' own P(k) of the catalog",
    "output_galidx": "simple-jax does not write the galaxies' cell indices of lognormal_galaxies",
}
# The keys that switch an option on or off
SWITCHES = ["single_redshift", "RSD", "brightness_temperature", "do_spectral_smooth",
            "do_spectral_tophat_smooth", "do_angular_smooth"] + list(DROPPED_KEYS)


def unknown_key_error(key, known, where="input"):
    """The ValueError for a key that is not in `known`: it names the key and
    the known key closest to it (difflib: the most letters in common, in
    order, here without regard to upper and lower case, so that Rsd finds
    RSD), or lists all known keys if none is close."""
    lower = {k.lower(): k for k in known}  # the known keys by their lower-case form
    close = [lower[k] for k in difflib.get_close_matches(str(key).lower(), list(lower), n=1)]
    hint = f"Did you mean '{close[0]}'?" if close else "The known keys are: " + ", ".join(known) + "."
    return ValueError(f"unknown {where} key '{key}'. {hint}")


def check_keys(d):
    """Raise a ValueError for a key of the input dictionary d that
    simple-jax does not know, naming the closest known key. A key that
    simple-jax dropped from SIMPLE is accepted (check_switches warns if it
    is switched on)."""
    for key in d:
        if key not in KNOWN_KEYS and key not in DROPPED_KEYS:
            raise unknown_key_error(key, KNOWN_KEYS + list(DROPPED_KEYS))


def check_switches(d):
    """Raise a ValueError unless each switch that is given in d is True or
    False (or None, as if not given). Text such as 'no' or 'false' is
    refused: Python takes every non-empty string as true, so it would switch
    the option on. Call it on the evaluated inputs, where a YAML string
    'False' has become False. A key that simple-jax dropped from SIMPLE
    gives a warning if it is switched on, since then the user asks for what
    is not done."""
    for key in SWITCHES:
        check_bool(key, d.get(key))
        if key in DROPPED_KEYS and d.get(key):  # True (after check_bool it is a boolean or None)
            warnings.warn(f"the input '{key}' is ignored: {DROPPED_KEYS[key]}.")


def check_bool(name, value):
    """Raise a ValueError unless value is True, False or None (numpy's
    booleans, which an HDF5 file returns, are accepted too)."""
    if value is not None and not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} = {value!r} must be True or False (a boolean, not {type(value).__name__})")


def check_run_pk(run_pk, tracers):
    """Raise a ValueError unless run_pk (None: not given) is a dictionary
    whose keys are tracers and whose values are True or False."""
    if run_pk is None:
        return
    if not isinstance(run_pk, dict):
        raise ValueError(f"run_pk = {run_pk!r} must be a dictionary such as {{'intensity': True}}")
    for tracer, value in run_pk.items():
        if tracer not in tracers:
            raise unknown_key_error(tracer, tracers, "run_pk")
        check_bool(f"run_pk['{tracer}']", value)


def warn_unused(d, flux_limit_mesh):
    """Warn about each key that is given in d (the evaluated inputs) but not
    used, with the reason. flux_limit_mesh: whether min_flux is a mesh.
    A smoothing length whose switch is given as False does not warn: the
    user switched the smoothing off and may switch it on again. It warns if
    the switch is not given at all, since then it was probably forgotten.
    do_spectral_tophat_smooth: True warns unless do_spectral_smooth is True:
    it only chooses the shape of the smoothing that do_spectral_smooth
    switches on."""
    given = {key for key, value in d.items() if value is not None}
    by_wavelength = "lambda_restframe" in given  # the line is given by its rest wavelength
    unused = [
        # (the key, whether it is unused, why)
        ("dlambda", "do_spectral_smooth" not in given, "do_spectral_smooth: True is not given"),
        ("dnu", "do_spectral_smooth" not in given, "do_spectral_smooth: True is not given"),
        ("dlambda", d.get("do_spectral_smooth") and not by_wavelength,
         "the line is given by nu_restframe, so the smoothing length is dnu"),
        ("dnu", d.get("do_spectral_smooth") and by_wavelength,
         "the line is given by lambda_restframe, so the smoothing length is dlambda"),
        ("do_spectral_tophat_smooth", d.get("do_spectral_tophat_smooth") and not d.get("do_spectral_smooth"),
         "do_spectral_smooth is not True, so nothing is smoothed along the line of sight"),
        ("sigma_beam", "do_angular_smooth" not in given, "do_angular_smooth: True is not given"),
        ("limit_ngal", "min_flux" in given, "min_flux is given and sets the flux limit"),
        ("nu_restframe", by_wavelength, "lambda_restframe is given and sets the line"),
        ("selection_function", not flux_limit_mesh,
         "it is used only with a min_flux mesh (one flux limit per cell)"),
    ]
    for key, is_unused, why in unused:
        if key in given and is_unused:
            warnings.warn(f"the input '{key}' is given but not used: {why}.")

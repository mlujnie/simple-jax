"""Run one realization of a config and return its results.

The tests only call run(), so that the same tests can run against the current
SIMPLE code now and against SIMPLE-JAX later. There are two switches:

pipeline:  the code from the galaxy catalog to the power spectra.
           "reference" is the current SIMPLE code; "jax" will be SIMPLE-JAX.
generator: the code that makes the lognormal galaxy catalog.
           "cpp" is lognormal_galaxies (C++), called by SIMPLE; "jax" will be
           its JAX port.

The two switches are separate, so that each half of the port can be validated
on its own and together.
"""
import os
import tempfile

import astropy.units as u
import numpy as np

PIPELINES = ["reference"]
GENERATORS = ["cpp"]
TRACERS = ["intensity", "n_gal", "cross"]
I_UNIT = u.erg / (u.s * u.cm**2 * u.arcsec**2 * u.AA)  # specific intensity I_lambda


def run(config, seed, pipeline="reference", generator="cpp"):
    """Run one realization of `config` (a dictionary from load_config) with
    lognormal seed `seed`, and return a dictionary of numpy arrays:

    k                 mean |k| of the modes in each bin, in h/Mpc
    <tracer>_P0, _P2  monopole and quadrupole in (Mpc/h)^3, for each tracer in
                      config["run_pk"]. The fields are divided by their mean,
                      as in SIMPLE's Pk_multipoles. No noise is subtracted.
    N_gal             number of galaxies in the catalog
    N_exp             expected number of galaxies, n_bar V from the luminosity function
    n_gal_per_slice   number of galaxies in the galaxy map (all or detected) in
                      each slice along the line of sight (the x axis)
    mean_intensity    the intensity that the intensity map is divided by, in I_UNIT
    intensity_mean    mean of the intensity map over the box, in I_UNIT
    intensity_per_slice  mean of the intensity map (after smoothing, without
                      noise) over each slice, in I_UNIT
    box_size          side lengths of the box in Mpc/h
    k_G, P_G          the generator's Gaussian power spectrum table, in h/Mpc
                      and (Mpc/h)^3 (the same for every seed)
    """
    if pipeline == "reference" and generator == "cpp":
        return run_reference(config, seed)
    raise ValueError(f"pipeline {pipeline!r} with generator {generator!r} is not available yet")


def run_reference(config, seed):
    """Run the current SIMPLE code, which calls lognormal_galaxies."""
    from simple.simple import LognormalIntensityMock

    with tempfile.TemporaryDirectory() as tmp_dir:
        # SIMPLE writes the lognormal catalog to out_dir; it is deleted afterwards
        input_dict = dict(config, seed_lognormal=seed, out_dir=tmp_dir + "/",
                          outfile_prefix="validation")
        lim = LognormalIntensityMock(input_dict)
        lim.run(save_results=False)

        # P_G table that lognormal_galaxies wrote and used for this catalog
        k_G, P_G = np.loadtxt(os.path.join(tmp_dir, "inputs", "validation_pkG.dat"),
                              unpack=True)[:2]
        # the galaxies in the galaxy map, and the slice of each
        in_map = np.ones(len(lim.cat["Position"]), dtype=bool)
        if lim.galaxy_selection["n_gal"] != "all":
            in_map = lim.cat["detected"] == (lim.galaxy_selection["n_gal"] == "detected")
        n = lim.N_mesh[0]
        x_index = np.asarray(lim.cat["realspace_indices"])[:, 0]
        results = {
            "N_gal": len(lim.cat["Position"]),
            "n_gal_per_slice": np.bincount(x_index[in_map], minlength=n),
            "N_exp": (lim.n_bar_gal * lim.box_volume).to_value(1),
            "box_size": lim.box_size.to_value(lim.Mpch),
            "k_G": k_G,
            "P_G": P_G,
        }
        if lim.run_pk["intensity"] or lim.run_pk["cross"]:
            results["mean_intensity"] = lim.mean_intensity.to_value(I_UNIT)
            results["intensity_mean"] = np.mean(lim.intensity_mesh).to_value(I_UNIT)
            results["intensity_per_slice"] = np.mean(lim.intensity_mesh, axis=(1, 2)).to_value(I_UNIT)
        for tracer in TRACERS:
            if lim.run_pk[tracer]:
                k, P0, P2 = lim.Pk_multipoles(tracer=tracer)
                results["k"] = np.asarray(k)
                results[tracer + "_P0"] = np.asarray(P0)
                results[tracer + "_P2"] = np.asarray(P2)
    return results

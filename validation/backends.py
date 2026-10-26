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
import tempfile

import numpy as np

PIPELINES = ["reference"]
GENERATORS = ["cpp"]
TRACERS = ["intensity", "n_gal", "cross"]


def run(config, seed, pipeline="reference", generator="cpp"):
    """Run one realization of `config` (a dictionary from load_config) with
    lognormal seed `seed`, and return a dictionary of numpy arrays:

    k                 mean |k| of the modes in each bin, in h/Mpc
    <tracer>_P0, _P2  monopole and quadrupole in (Mpc/h)^3, for each tracer in
                      config["run_pk"]. The fields are divided by their mean,
                      as in SIMPLE's Pk_multipoles. No noise is subtracted.
    N_gal             number of galaxies in the catalog
    N_exp             expected number of galaxies, n_bar V from the luminosity function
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

        results = {
            "N_gal": len(lim.cat["Position"]),
            "N_exp": (lim.n_bar_gal * lim.box_volume).to_value(1),
        }
        for tracer in TRACERS:
            if lim.run_pk[tracer]:
                k, P0, P2 = lim.Pk_multipoles(tracer=tracer)
                results["k"] = np.asarray(k)
                results[tracer + "_P0"] = np.asarray(P0)
                results[tracer + "_P2"] = np.asarray(P2)
    return results

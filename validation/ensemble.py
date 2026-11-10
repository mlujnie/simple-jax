"""Ensembles of realizations, and the stored reference ensembles."""
import os

import h5py
import numpy as np

from validation import backends
from validation.configs import VALIDATION_DIR

REFERENCE_DIR = os.path.join(VALIDATION_DIR, "references")


def run_ensemble(config, seeds, pipeline="reference", generator="cpp"):
    """Run one realization per seed and stack the results: each entry of the
    returned dictionary is an array whose first axis is the seed."""
    results = [backends.run(config, seed, pipeline, generator) for seed in seeds]
    return {key: np.array([r[key] for r in results]) for key in results[0]}


def run_batch_ensemble(config, seeds, per_call=5):
    """The stacked results that run_ensemble(config, seeds, "jax", "jax")
    gives, but with every mock made by the compiled IntensityMock.run_batch,
    per_call seeds per call, instead of op by op (backends.run_jax). Without
    the generator's P_G table (k_G, P_G), which run_batch does not return.
    Needs JAX."""
    from simple_jax.mock import IntensityMock

    mock = IntensityMock(config)
    calls = [backends.in_simple_units(mock, config, mock.run_batch(seeds[i:i + per_call]))
             for i in range(0, len(seeds), per_call)]
    out = {key: np.concatenate([np.atleast_1d(r[key]) for r in calls]) for key in calls[0]}
    results = {
        "N_gal": out["N_galaxies"],
        # the galaxies of the galaxy map in each slice: n_gal_mesh is the
        # number of galaxies in a cell over its volume V_cell (in Mpc^3)
        "n_gal_per_slice": np.rint(np.sum(out["n_gal_mesh"], axis=(2, 3), dtype=float) * mock.V_cell),
        "N_exp": np.full(len(seeds), (mock.n_bar_gal * mock.box_volume).to_value(1)),
        "box_size": np.tile(mock.box, (len(seeds), 1)),
        "mean_intensity": out["mean_intensity"],
        "intensity_mean": np.mean(out["intensity_mesh"], axis=(1, 2, 3)),
        "intensity_per_slice": np.mean(out["intensity_mesh"], axis=(2, 3)),
    }
    for key in out:  # k and the multipoles of each tracer
        if key == "k" or "_P" in key:
            results[key] = out[key]
    return results


def reference_file(config_name):
    return os.path.join(REFERENCE_DIR, config_name + ".h5")


def load_reference(config_name):
    """The stored reference of a config (see make_reference.py): a dictionary
    with the stacked ensemble and the generator's P_G table (k_G, P_G)."""
    with h5py.File(reference_file(config_name), "r") as f:
        reference = {key: f["ensemble"][key][()] for key in f["ensemble"]}
        reference["k_G"] = f["k_G"][()]
        reference["P_G"] = f["P_G"][()]
    return reference

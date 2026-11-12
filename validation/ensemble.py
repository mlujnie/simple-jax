"""Ensembles of realizations, and the stored reference ensembles."""
import os

import h5py
import numpy as np

from validation import backends
from validation.configs import VALIDATION_DIR

REFERENCE_DIR = os.path.join(VALIDATION_DIR, "references")


def run_ensemble(config, seeds, pipeline="reference", generator="cpp"):
    """Run one realization per seed and stack the results: each entry of the
    returned dictionary is an array whose first axis is the seed. The
    compiled pipelines ("jit", "batch") make the mocks in fewer calls
    (backends.run_compiled)."""
    if pipeline in backends.COMPILED:
        return backends.run_compiled(config, seeds, pipeline, generator)
    results = [backends.run(config, seed, pipeline, generator) for seed in seeds]
    return {key: np.array([r[key] for r in results]) for key in results[0]}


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

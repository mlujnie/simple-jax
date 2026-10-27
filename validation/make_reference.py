"""Make the stored reference of a config with the current SIMPLE code.

    python -m validation.make_reference realspace_unsmoothed [--overwrite]

This runs SIMPLE with lognormal_galaxies (the reference pipeline and
generator) for the seeds in seeds.REFERENCE and writes
validation/references/<config>.h5 with

    ensemble/<key>  the stacked results of backends.run (first axis: seed)
    k_G, P_G        the generator's Gaussian power spectrum table

and, as attributes, the seeds, the config and the versions of the code.

References are only remade on purpose: an existing file is kept unless
--overwrite is given, and each remake gets a line in references/CHANGELOG.md.
"""
import argparse
import datetime
import os
import subprocess
import sys

import h5py
import numpy as np

from validation import seeds
from validation.configs import VALIDATION_DIR, load_config
from validation.ensemble import REFERENCE_DIR, reference_file, run_ensemble


def git_commit(path):
    """The commit of the git checkout at path, with "-dirty" if tracked files
    were changed, or "unknown" if path is not in a git checkout."""
    try:
        commit = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], check=True,
                                capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    dirty = subprocess.run(["git", "-C", path, "diff", "--quiet", "HEAD"]).returncode != 0
    return commit + ("-dirty" if dirty else "")


def code_versions():
    import astropy
    import scipy
    import simple
    from simple.config import Config

    lognormal_galaxies_path = Config().lognormal_galaxies_path
    return {
        "simple_commit": git_commit(os.path.dirname(simple.__file__)),
        "lognormal_galaxies_commit": git_commit(lognormal_galaxies_path),
        "simple_jax_commit": git_commit(VALIDATION_DIR),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "astropy": astropy.__version__,
    }


def make_reference(config_name, overwrite=False):
    filename = reference_file(config_name)
    if os.path.exists(filename) and not overwrite:
        raise FileExistsError(f"{filename} exists; pass --overwrite to remake it")
    config = load_config(config_name)
    ensemble = run_ensemble(config, seeds.REFERENCE)
    # before the file is written: rewriting a stored reference would mark simple-jax dirty
    versions = code_versions()

    os.makedirs(REFERENCE_DIR, exist_ok=True)
    with h5py.File(filename, "w") as f:
        for key in ["k_G", "P_G"]:
            # the same table for every seed
            assert np.all(ensemble[key] == ensemble[key][0])
            f[key] = ensemble.pop(key)[0]
        for key, value in ensemble.items():
            f["ensemble/" + key] = value
        f.attrs["seeds"] = seeds.REFERENCE
        with open(os.path.join(VALIDATION_DIR, "configs", config_name + ".yaml")) as config_file:
            f.attrs["config"] = config_file.read()
        f.attrs["created"] = datetime.date.today().isoformat()
        for key, value in versions.items():
            f.attrs[key] = value
    print(f"Wrote {filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config", help="config name, e.g. realspace_unsmoothed")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing reference")
    args = parser.parse_args()
    make_reference(args.config, args.overwrite)

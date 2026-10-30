"""Make the stored reference of a config with the current SIMPLE code.

    python -m validation.make_reference realspace_unsmoothed [--overwrite]

This runs SIMPLE with lognormal_galaxies (the reference pipeline and
generator) for the seeds in seeds.REFERENCE and writes
validation/references/<config>.h5 with

    ensemble/<key>  the stacked results of backends.run (first axis: seed)
    k_G, P_G        the generator's Gaussian power spectrum table

and, as attributes, the seeds, the config and the versions of the code.

    python -m validation.make_reference injection [--overwrite]

makes validation/references/injection.h5 instead: one fixed catalog and noise
mesh (see make_injection_catalog) and, for each config in INJECTION_CONFIGS,
the results of backends.run_injected on them.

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

from validation import backends, seeds
from validation.configs import VALIDATION_DIR, load_config
from validation.ensemble import REFERENCE_DIR, reference_file, run_ensemble

# config 3: the same catalog, n_gal map and noise; all, detected or undetected
# galaxies in the intensity map
INJECTION_CONFIGS = ["realspace_paper_small_all", "realspace_paper_small_detected",
                     "realspace_paper_small_undetected"]
INJECTION_N_GAL = 20000
INJECTION_SEED = 1000  # outside the seed lists of seeds.py (1-150)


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


def make_injection_catalog(config):
    """The injected catalog: INJECTION_N_GAL galaxies placed uniformly in the
    box (no clustering), with velocities of 300 km/s rms per axis, as float32
    like the lognormal_galaxies output; luminosities drawn with SIMPLE's
    assign_luminosity; and Gaussian noise in each cell, as float32, of standard
    deviation sigma_noise sqrt(N / N_exp) (see below). All in the units of
    backends.run_injected."""
    from simple.simple import LognormalIntensityMock

    rng = np.random.default_rng(INJECTION_SEED)
    lim = LognormalIntensityMock(dict(config, seed_lognormal=INJECTION_SEED))
    box = lim.box_size.to_value(lim.Mpch)
    position = rng.uniform(0, box, size=(INJECTION_N_GAL, 3)).astype(np.float32)
    lim.cat = {"Position": position * lim.Mpch}
    lim.assign_luminosity()
    # The catalog has a fraction f = N / N_exp of config 3's galaxies, while
    # the meshes are still divided by config 3's expected mean, so the
    # galaxies' shot noise in P(k) is f times that of config 3. The noise is
    # scaled by sqrt(f), so that noise and shot noise keep config 3's ratio.
    f = INJECTION_N_GAL / (lim.n_bar_gal * lim.box_volume).to_value(1)
    sigma = np.sqrt(f) * lim.sigma_noise.to_value(backends.I_UNIT)
    return {
        "Position": position,
        "Velocity": rng.normal(0, 300, size=(INJECTION_N_GAL, 3)).astype(np.float32),
        "luminosity": lim.cat["luminosity"].to_value("erg/s"),
        "noise_mesh": (rng.normal(0, 1, size=sigma.shape) * sigma).astype(np.float32),
    }


def write_compressed(f, name, value):
    """Write value to the dataset name, gzip-compressed unless it is a scalar."""
    f.create_dataset(name, data=value, compression="gzip" if np.ndim(value) else None)


def make_injection_reference(overwrite=False):
    filename = reference_file("injection")
    if os.path.exists(filename) and not overwrite:
        raise FileExistsError(f"{filename} exists; pass --overwrite to remake it")
    catalog = make_injection_catalog(load_config(INJECTION_CONFIGS[0]))
    results = {name: backends.run_injected(load_config(name), catalog)
               for name in INJECTION_CONFIGS}
    versions = code_versions()

    with h5py.File(filename, "w") as f:
        for key, value in catalog.items():
            write_compressed(f, "catalog/" + key, value)
        for name in INJECTION_CONFIGS:
            for key, value in results[name].items():
                write_compressed(f, name + "/" + key, value)
            with open(os.path.join(VALIDATION_DIR, "configs", name + ".yaml")) as config_file:
                f[name].attrs["config"] = config_file.read()
        f.attrs["seed"] = INJECTION_SEED
        f.attrs["created"] = datetime.date.today().isoformat()
        for key, value in versions.items():
            f.attrs[key] = value
    print(f"Wrote {filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config", help="config name, e.g. realspace_unsmoothed, or injection")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing reference")
    args = parser.parse_args()
    if args.config == "injection":
        make_injection_reference(args.overwrite)
    else:
        make_reference(args.config, args.overwrite)

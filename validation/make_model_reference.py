"""Make the stored references of SIMPLE's power spectrum model (pk_3d_model.py).

    python -m validation.make_model_reference [setup ...] [--overwrite]

For each setup in SETUPS (or the ones given), this runs get_models() of SIMPLE's
Power_Spectrum_Model and writes validation/references/pk_model_<setup>.h5
with, for each tracer in the setup's run_pk,

    <tracer>/k                  mean k of each bin, in h/Mpc
    <tracer>/n_modes            number of modes in each bin
    <tracer>/signal_P0, _P2     monopole and quadrupole of the signal
    <tracer>/noise_P0, _P2      monopole and quadrupole of the noise
    <tracer>/P_shot, S_bar      the Poisson and pixel noise terms that
                                get_models() writes to its output file

in SIMPLE's units: (Mpc/h)^3, for fields divided by their mean. Nothing is
drawn at random: do_model_shot_noise is False (the Poisson noise is computed
from the luminosity function, not by shuffling the galaxies), and the pixel
noise sigma is config 3's stored mesh (or 0), not a realization. So a port
must reproduce these to rounding error, which is below 1e-6 for the
multipoles, since SIMPLE's window convolution is float32
(tests/test_model_regression.py).

The model is linear in the input P(k), Pm_kspec = b^2 P_lin(k), or with RSD
(setup rsd_full) the Kaiser (b + f(k) mu^2)^2 P_lin(k), so the noise is the
model with Pm_kspec = 0, and the signal is the full model minus the noise.
SIMPLE from ee72018 on multiplies f mu^2 by sinc(k_par Delta) by default
(rsd_cell_factor); it is switched off here, so that the reference is the
Kaiser formula itself for every SIMPLE (the JAX tests compare with
rsd_cell_factor=False; tests/test_rsd_model.py tests the factor).

References are only remade on purpose: an existing file is kept unless
--overwrite is given, and each remake gets a line in references/CHANGELOG.md.
"""
import argparse
import datetime
import inspect
import os
import tempfile

import h5py
import numpy as np
import yaml

from validation.configs import VALIDATION_DIR, load_config
from validation.ensemble import REFERENCE_DIR
from validation.make_reference import code_versions

# setup name: (config, changes to it)
SETUPS = {
    "realspace_unsmoothed": ("realspace_unsmoothed", {}),
    "realspace_masked": ("realspace_masked", {}),
    "realspace_paper_small_all": ("realspace_paper_small_all", {}),
    "realspace_paper_small_detected": ("realspace_paper_small_detected", {}),
    "realspace_paper_small_undetected": ("realspace_paper_small_undetected", {}),
    # config 3 with a top-hat instead of a Gaussian spectral smoothing (width
    # 4 Mpc/h, from dlambda), the sky-subtracted intensity and cross (top-hat
    # of footprint_radius = 9 arcmin across the line of sight), and all
    # galaxies in the galaxy map but only the detected ones in the intensity
    # map, where the cross noise density differs from the other setups'
    "sky_subtracted_tophat": ("realspace_paper_small_all", {
        "do_spectral_tophat_smooth": True,
        "galaxy_selection": {"intensity": "detected", "n_gal": "all"},
        "run_pk": {"intensity": True, "n_gal": True, "cross": True,
                   "sky_subtracted_intensity": True, "sky_subtracted_cross": True}}),
    # config 3 _detected with min_flux as a 3D mesh and a detection
    # probability p(flux / min_flux): the expected n_bar, I and Poisson noise
    # of each slice from the mesh and p (SIMPLE #20 and #21)
    "realspace_probabilistic": ("realspace_probabilistic", {}),
    # config 3 with RSD: the Kaiser P_m = (b + f(k) mu^2)^2 P_lin(k), with the
    # growth rate f(k) of the config's table
    "rsd_full": ("rsd_full", {}),
}


def model_reference_file(setup):
    return os.path.join(REFERENCE_DIR, "pk_model_" + setup + ".h5")


def model_config(setup):
    """The SIMPLE input dictionary of a setup."""
    config_name, changes = SETUPS[setup]
    return dict(load_config(config_name), **changes)


def get_models(config, tmp_dir, noise_only=False):
    """Run get_models() of SIMPLE's Power_Spectrum_Model for config, without
    the signal (Pm_kspec = 0) if noise_only. Returns what it writes to its
    output file: {tracer: {key: array}}."""
    from simple.pk_3d_model import Power_Spectrum_Model

    # the model reads a growth-rate table even without RSD, where it is not
    # used: a constant f = 1 if the config gives none
    f_file = config.get("f_growth_filename")
    if f_file is None:
        f_file = os.path.join(tmp_dir, "fnu.txt")
        np.savetxt(f_file, [[1e-5, 1.0], [10.0, 1.0]])
    out_filename = os.path.join(tmp_dir, f"model_{noise_only}.h5")
    # the Kaiser formula itself: SIMPLE from ee72018 on has rsd_cell_factor
    # (default True), older ones do not know the argument
    kwargs = {}
    if "rsd_cell_factor" in inspect.signature(Power_Spectrum_Model.__init__).parameters:
        kwargs["rsd_cell_factor"] = False
    model = Power_Spectrum_Model(dict(config, out_dir=tmp_dir + "/", f_growth_filename=f_file),
                                 do_model_shot_noise=False, out_filename=out_filename, **kwargs)
    model.get_kspec()
    if model.sigma_noise is None:
        model.sigma_noise = 0 * model.mean_intensity  # no pixel noise; None is not accepted
    if noise_only:
        model.Pm_kspec = np.zeros(np.shape(model.kspec)) * model.Mpch**3
    model.get_models()
    with h5py.File(out_filename, "r") as f:
        return {tracer: {key: f[tracer][key][()] for key in f[tracer]} for tracer in f}


def run_model(config):
    """The signal and noise multipoles of SIMPLE's model for config, and the
    other outputs of get_models(): {tracer: {key: array}}, keys as in the
    module docstring."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        full = get_models(config, tmp_dir)
        noise = get_models(config, tmp_dir, noise_only=True)
    results = {}
    for tracer, out in full.items():
        results[tracer] = {
            "k": out["k_bins"], "n_modes": out["n_modes"],
            "P_shot": out["P_shot"], "S_bar": out["S_bar"],
            "signal_P0": out["monopole"] - noise[tracer]["monopole"],
            "signal_P2": out["quadrupole"] - noise[tracer]["quadrupole"],
            "noise_P0": noise[tracer]["monopole"],
            "noise_P2": noise[tracer]["quadrupole"],
        }
    return results


def make_model_reference(setup, versions, overwrite=False):
    """Write the reference of setup, with the code versions (from code_versions,
    taken before any reference is written: rewriting a stored reference would
    mark simple-jax dirty)."""
    filename = model_reference_file(setup)
    if os.path.exists(filename) and not overwrite:
        raise FileExistsError(f"{filename} exists; pass --overwrite to remake it")
    results = run_model(model_config(setup))

    config_name, changes = SETUPS[setup]
    with h5py.File(filename, "w") as f:
        for tracer, values in results.items():
            for key, value in values.items():
                f[tracer + "/" + key] = value
        with open(os.path.join(VALIDATION_DIR, "configs", config_name + ".yaml")) as config_file:
            f.attrs["config"] = config_file.read()
        f.attrs["config_changes"] = yaml.safe_dump(changes)
        f.attrs["created"] = datetime.date.today().isoformat()
        for key, value in versions.items():
            f.attrs[key] = value
    print(f"Wrote {filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("setups", nargs="*", default=list(SETUPS), help="setups to make (default: all)")
    parser.add_argument("--overwrite", action="store_true", help="replace existing references")
    args = parser.parse_args()
    versions = code_versions()
    versions.pop("lognormal_galaxies_commit")  # the model does not run the generator
    for setup in args.setups:
        make_model_reference(setup, versions, args.overwrite)

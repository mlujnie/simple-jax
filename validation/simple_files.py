"""SIMPLE's side of the tests of simple_jax.files (tests/test_files.py),
run in SIMPLE's Python (Python 3.8, named by SIMPLE_PYTHON):

    python -m validation.simple_files save <name> <mock.h5> <catalog.h5>
        SIMPLE's save_to_file of the injection run <name> (an injection
        config of make_reference): SIMPLE with the stored catalog, meshes and
        noise of references/injection.h5
    python -m validation.simple_files load <name> <mock.h5> <catalog.h5> <out.npz>
        SIMPLE's from_file of a file of simple_jax.files.save_to_file, and
        in <out.npz>: its P(k) (k, <tracer>_P0, _P2), mean_intensity, the
        expected n_gal per slice, seed_lognormal, the inputs of the config
        whose attribute differs from that of SIMPLE made from the config
        ("differ"), and the catalog columns as "cat_<column>", positions in
        SIMPLE's Mpc/h (<catalog.h5> "none": no catalog). <name> may be a
        small run (name + SMALL), whose mesh inputs are next to <mock.h5>

Nothing is drawn at random. Needs SIMPLE, not JAX.
"""
import os
import sys

import astropy.units as u
import h5py
import numpy as np

from validation.backends import I_UNIT, SKY_TRACERS, TRACERS, intensity_unit
from validation.configs import load_config
from validation.make_reference import injection_config
from validation.tests.test_injection import load_injection

# two runs of test_files.py beyond the injection configs: a min_flux mesh with
# a detection probability (selection_function), and config 3 with the noise
# sigma given as a number, per sr where the maps are per arcsec^2 (the noise
# mesh itself is still the stored one)
PROBABILISTIC = "detected_min_flux_mesh_probabilistic"
SCALAR_NOISE = "realspace_paper_small_all_scalar_noise"
# the small (16^3) version of a run, for the compiled mocks of test_files.py,
# and the one config without noise and smoothing that is not an injection run
SMALL = "_16"
UNSMOOTHED = "realspace_unsmoothed"


def small_config(config, folder):
    """The config on 16^3 cells in a 128 Mpc/h box (the same 8 Mpc/h cells
    as the 64^3 configs in 512 Mpc/h), with every input form kept: a mask,
    min_flux or sigma_noise mesh (an HDF5 file of 64^3 cells) is replaced by
    every 4th cell of it along each axis, written to an HDF5 file of the same
    layout in `folder`, which both codes then read. The k bins are one
    fundamental mode k_f = 2 pi / (128 Mpc/h) wide, with edges at
    (m + 1/2) k_f for m = 0, ..., 8 (up to past k_N = 8 k_f), so that no
    edge lies on a shell |k| = sqrt(integer) k_f, as in test_estimator.py: with
    SIMPLE's default bins (edges at m k_f) rounding decides the bin of the
    modes on an edge, and SIMPLE's mean k of the loaded meshes differed from
    the JAX run's by up to 4e-3 in two bins (seed 3)."""
    k_f = 2 * np.pi / 128  # h/Mpc
    small = dict(config, box_size="np.array([128, 128, 128]) * u.Mpc / cosmo.h", N_mesh=[16, 16, 16],
                 kmin=0.5 * k_f, kmax=8.5 * k_f, nkbin=8)
    for key, dataset in [("obs_mask", "mask"), ("min_flux", "min_flux"), ("sigma_noise", "sigma_noise")]:
        value = config.get(key)
        if isinstance(value, str) and value.endswith(".h5"):
            small[key] = os.path.join(str(folder), key + "_16.h5")
            with h5py.File(value, "r") as f, h5py.File(small[key], "w") as g:
                g[dataset] = f[dataset][::4, ::4, ::4]
                g[dataset].attrs.update(f[dataset].attrs)  # the unit
    return small


def run_config(name, folder=None):
    """The config of an injection run, PROBABILISTIC or SCALAR_NOISE, or, for
    a name ending in SMALL (and "realspace_unsmoothed" + SMALL), its small
    version (small_config), whose mesh inputs are written to `folder`."""
    if name.endswith(SMALL):
        base = name[:-len(SMALL)]
        return small_config(load_config(base) if base == UNSMOOTHED else run_config(base), folder)
    if name == PROBABILISTIC:
        selection_function = load_config("realspace_probabilistic")["selection_function"]
        return dict(injection_config("detected_min_flux_mesh"), selection_function=selection_function)
    if name == SCALAR_NOISE:
        return dict(injection_config("realspace_paper_small_all"),
                    sigma_noise="4.25e-12 * u.erg / u.s / u.cm**2 / u.sr / u.AA")
    return injection_config(name)


def stored_mock(name):
    """SIMPLE's LognormalIntensityMock of the injection run `name`, with the stored catalog and meshes."""
    from simple.simple import LognormalIntensityMock

    config = run_config(name)
    catalog, results = load_injection()
    stored = results[name]
    lim = LognormalIntensityMock(dict(config, seed_lognormal=0))
    lim.cat = {"Position": catalog["Position"] * lim.Mpch,
               "Velocity": catalog["Velocity"] * u.km / u.s,
               "luminosity": catalog["luminosity"] * u.erg / u.s,
               "cosmo_redshift": stored["cosmo_redshift"],
               "flux": stored["flux"] * u.erg / u.s / u.cm**2,
               "detected": stored["detected"],
               "realspace_indices": stored["realspace_indices"]}
    if lim.RSD:
        lim.cat.update(RSD_Position=stored["RSD_Position"] * lim.Mpch,
                       RSD_redshift=stored["RSD_redshift"], RSD_indices=stored["RSD_indices"])
    if config.get("limit_ngal") is not None:
        # With limit_ngal, SIMPLE sets the flux limit (min_flux) only in
        # apply_selection_function, as run() does. Before that step min_flux is
        # None, and lim.mean_intensity, which is computed once and kept
        # (functools.cached_property), would be the mean of all galaxies
        # (8.04e-23 instead of 6.74e-23 for detected_limit_ngal; SIMPLE
        # f346248, project files pr-checks/simple-jax-limit-ngal-mean/). So
        # the step runs here, before mean_intensity is first read. It sets
        # the stored detected flags again.
        lim.apply_selection_function()
        assert np.array_equal(lim.cat["detected"], stored["detected"])
    # first in the config's unit: with a min_flux mesh the mean intensity is the mesh's mean
    lim.intensity_mesh = stored["intensity_mesh"] * intensity_unit(config)
    unit = lim.mean_intensity.unit
    lim.intensity_mesh = lim.intensity_mesh.to(unit)
    lim.n_gal_mesh = stored["n_gal_mesh"] * u.Mpc**-3
    if config.get("sigma_noise") is not None:
        lim.noise_mesh = (catalog["noise_mesh"] * I_UNIT).to(unit)
    return lim


def loaded_mock(name, filename, catalog_filename, out):
    """SIMPLE's from_file of `filename`; writes what the module docstring says to `out`."""
    from simple.simple import LognormalIntensityMock

    # a small run's mesh inputs are next to the file (test_files.py writes them there)
    config = dict(run_config(name, os.path.dirname(filename)), seed_lognormal=0)
    catalog_filename = None if catalog_filename == "none" else catalog_filename
    lim = LognormalIntensityMock.from_file(filename, catalog_filename=catalog_filename)
    ref = LognormalIntensityMock(config)
    differ = []
    for key in config:
        if key in ["cosmology", "obs_mask", "seed_lognormal"]:
            continue  # compared below; not saved
        a, b = getattr(lim, key), getattr(ref, key)
        if callable(b):  # functions of z (min_flux, sigma_noise tables): through the P(k)
            continue
        if isinstance(b, u.Quantity):
            same = a.unit.is_equivalent(b.unit) and np.allclose(a.si.value, b.si.value, rtol=1e-12, atol=0)
        else:
            same = np.all(np.asarray(a) == np.asarray(b))
        if not same:
            differ.append(key)
    if (lim.detection_probability is None) != (ref.detection_probability is None):
        differ.append("selection_function")  # a function, so only whether it is there
    if not lim.astropy_cosmo.is_equivalent(ref.astropy_cosmo):
        differ.append("cosmology")
    if (ref.obs_mask is not None or lim.obs_mask is not None) and not np.array_equal(lim.obs_mask, ref.obs_mask):
        differ.append("obs_mask")

    unit = intensity_unit(config)
    results = {"differ": np.array(differ, dtype=str), "seed_lognormal": lim.seed_lognormal,
               "mean_intensity": lim.mean_intensity.to_value(unit),
               "n_gal_per_slice": lim.mean_ngal_per_redshift_mesh.to_value(u.Mpc**-3)[:, 0, 0]}
    if catalog_filename is not None:  # the catalog columns, positions in SIMPLE's Mpc/h
        units = dict(Position=lim.Mpch, RSD_Position=lim.Mpch, Velocity=u.km / u.s,
                     luminosity=u.erg / u.s, flux=u.erg / u.s / u.cm**2)
        for key, value in lim.cat.items():
            results["cat_" + key] = value.to_value(units[key]) if key in units else np.asarray(value)
    for tracer in TRACERS + SKY_TRACERS:
        if lim.run_pk[tracer]:
            k, P0, P2 = lim.Pk_multipoles(tracer=tracer)
            results.update({"k": np.asarray(k), tracer + "_P0": np.asarray(P0),
                            tracer + "_P2": np.asarray(P2)})
    np.savez(out, **results)


if __name__ == "__main__" and sys.argv[1] == "save":
    stored_mock(sys.argv[2]).save_to_file(sys.argv[3], catalog_filename=sys.argv[4])
elif __name__ == "__main__" and sys.argv[1] == "load":
    loaded_mock(*sys.argv[2:6])

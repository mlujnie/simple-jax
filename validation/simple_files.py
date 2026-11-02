"""SIMPLE's side of the tests of simple_jax.files (tests/test_files.py),
run in SIMPLE's Python (Python 3.8, named by SIMPLE_PYTHON):

    python -m validation.simple_files save <name> <mock.h5> <catalog.h5>
        SIMPLE's save_to_file of the injection run <name> (an injection
        config of make_reference): SIMPLE with the stored catalog, meshes and
        noise of references/injection.h5
    python -m validation.simple_files load <name> <mock.h5> <catalog.h5> <out.npz>
        SIMPLE's from_file of a file of simple_jax.files.save_to_file, and
        in <out.npz>: its P(k) (k, <tracer>_P0, _P2), mean_intensity, the
        expected n_gal per slice, and the inputs of the config whose
        attribute differs from that of SIMPLE made from the config ("differ")

Nothing is drawn at random. Needs SIMPLE, not JAX.
"""
import sys

import astropy.units as u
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


def run_config(name):
    """The config of an injection run, PROBABILISTIC or SCALAR_NOISE."""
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
    # first in the config's unit: with a min_flux mesh the mean intensity is the mesh's mean
    lim.intensity_mesh = stored["intensity_mesh"] * intensity_unit(config)
    unit = lim.mean_intensity.unit
    lim.intensity_mesh = lim.intensity_mesh.to(unit)
    lim.n_gal_mesh = stored["n_gal_mesh"] * u.Mpc**-3
    if config.get("sigma_noise") is not None:
        lim.noise_mesh = (catalog["noise_mesh"] * I_UNIT).to(unit)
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
    return lim


def loaded_mock(name, filename, catalog_filename, out):
    """SIMPLE's from_file of `filename`; writes what the module docstring says to `out`."""
    from simple.simple import LognormalIntensityMock

    config = dict(run_config(name), seed_lognormal=0)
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
    results = {"differ": np.array(differ, dtype=str),
               "mean_intensity": lim.mean_intensity.to_value(unit),
               "n_gal_per_slice": lim.mean_ngal_per_redshift_mesh.to_value(u.Mpc**-3)[:, 0, 0]}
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

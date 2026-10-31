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

run_injected() runs only the pipeline, on a given catalog and noise mesh, so
that two pipelines can be compared at float precision (tests/test_injection.py).
"""
import os
import tempfile

import astropy.constants as const
import astropy.units as u
import numpy as np

PIPELINES = ["reference"]
GENERATORS = ["cpp"]
TRACERS = ["intensity", "n_gal", "cross"]
SKY_TRACERS = ["sky_subtracted_intensity", "sky_subtracted_cross"]
I_UNIT = u.erg / (u.s * u.cm**2 * u.arcsec**2 * u.AA)  # specific intensity I_lambda
I_NU_UNIT = u.erg / (u.s * u.cm**2 * u.arcsec**2 * u.Hz)  # specific intensity I_nu


def intensity_unit(config):
    """The unit of a config's intensity results: uK if the map is a brightness
    temperature (brightness_temperature: True), I_NU_UNIT if the line is
    given by nu_restframe only (an I_nu map), otherwise I_UNIT."""
    if config.get("brightness_temperature"):
        return u.uK
    return I_UNIT if config.get("lambda_restframe") is not None else I_NU_UNIT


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
                      each slice along the line of sight (the x axis), where
                      it is painted (at its RSD position if RSD is on)
    mean_intensity    the intensity that the intensity map is divided by, in
                      intensity_unit(config) (I_UNIT, or uK for a brightness
                      temperature)
    intensity_mean    mean of the intensity map over the box, in intensity_unit(config)
    intensity_per_slice  mean of the intensity map (after smoothing, without
                      noise) over each slice, in intensity_unit(config)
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
        # the galaxies in the galaxy map, and the slice each is painted in
        # (at its RSD position if RSD is on)
        in_map = np.ones(len(lim.cat["Position"]), dtype=bool)
        if lim.galaxy_selection["n_gal"] != "all":
            in_map = lim.cat["detected"] == (lim.galaxy_selection["n_gal"] == "detected")
        n = lim.N_mesh[0]
        indices = "RSD_indices" if lim.RSD else "realspace_indices"
        x_index = np.asarray(lim.cat[indices])[:, 0]
        results = {
            "N_gal": len(lim.cat["Position"]),
            "n_gal_per_slice": np.bincount(x_index[in_map], minlength=n),
            "N_exp": (lim.n_bar_gal * lim.box_volume).to_value(1),
            "box_size": lim.box_size.to_value(lim.Mpch),
            "k_G": k_G,
            "P_G": P_G,
        }
        if lim.run_pk["intensity"] or lim.run_pk["cross"]:
            unit = intensity_unit(config)
            results["mean_intensity"] = lim.mean_intensity.to_value(unit)
            results["intensity_mean"] = np.mean(lim.intensity_mesh).to_value(unit)
            results["intensity_per_slice"] = np.mean(lim.intensity_mesh, axis=(1, 2)).to_value(unit)
        for tracer in TRACERS:
            if lim.run_pk[tracer]:
                k, P0, P2 = lim.Pk_multipoles(tracer=tracer)
                results["k"] = np.asarray(k)
                results[tracer + "_P0"] = np.asarray(P0)
                results[tracer + "_P2"] = np.asarray(P2)
    return results


def run_injected(config, catalog, pipeline="reference"):
    """Run the pipeline on a given catalog instead of a lognormal one, with
    nothing drawn at random. `catalog` is a dictionary of numpy arrays:

    Position      galaxy positions in Mpc/h, shape (N, 3); x is the line of sight
    Velocity      galaxy velocities in km/s, shape (N, 3)
    luminosity    line luminosities in erg/s, shape (N,)
    noise_mesh    the noise added to the intensity map, in intensity_unit(config),
                  shape N_mesh; used only if the config has sigma_noise

    Returns a dictionary of numpy arrays: the catalog stage per galaxy
    (cosmo_redshift, flux in erg/s/cm^2, detected, realspace_indices), the
    meshes (intensity_mesh in intensity_unit(config), after smoothing and
    without noise; n_gal_mesh in 1/Mpc^3), mean_intensity in
    intensity_unit(config), and k, <tracer>_P0 and <tracer>_P2 as in run(),
    also for the sky-subtracted tracers. Only real space (RSD: False) for now.
    """
    if pipeline == "reference":
        return run_reference_injected(config, catalog)
    if pipeline == "jax":
        return run_jax_injected(config, catalog)
    raise ValueError(f"pipeline {pipeline!r} is not available yet")


def run_reference_injected(config, catalog):
    """The steps of SIMPLE's LognormalIntensityMock.run(), with the catalog,
    the luminosities and the noise set by hand instead of drawn."""
    from simple.simple import LognormalIntensityMock

    assert not config["RSD"], "run_injected does real space only"
    # seed_lognormal is not used: nothing is drawn
    lim = LognormalIntensityMock(dict(config, seed_lognormal=0))
    velocity = catalog["Velocity"] * u.km / u.s
    lim.cat = {
        "Position": catalog["Position"] * lim.Mpch,
        "Velocity": velocity,
        # 1 + v_x / c, as in SIMPLE's load_lognormal_catalog_cpp
        "RSD_redshift_factor": (1 + velocity[:, 0] / const.c).to_value(1),
    }
    # the catalog stage, in the order of run()
    if lim.single_redshift:
        lim.assign_single_redshift()
    else:
        lim.assign_redshift_along_axis()
    lim.cat["luminosity"] = (catalog["luminosity"] * u.erg / u.s).to(lim.luminosity_unit)
    lim.assign_flux()
    lim.get_galaxy_indices("Position", "realspace_indices")
    lim.apply_selection_function()
    # the meshes; the given noise replaces get_intensity_noise_cube() (None
    # without sigma_noise, as SIMPLE's noise_mesh before run() draws it)
    unit = intensity_unit(config)
    lim.paint_intensity_mesh(position="Position")
    if config.get("sigma_noise") is not None:
        lim.noise_mesh = (catalog["noise_mesh"] * unit).to(lim.mean_intensity)
    lim.paint_galaxy_mesh(position="Position")

    results = {
        "cosmo_redshift": np.asarray(lim.cat["cosmo_redshift"]),
        "flux": lim.cat["flux"].to_value(u.erg / u.s / u.cm**2),
        "detected": np.asarray(lim.cat["detected"]),
        "realspace_indices": np.asarray(lim.cat["realspace_indices"]),
        "intensity_mesh": lim.intensity_mesh.to_value(unit),
        "n_gal_mesh": lim.n_gal_mesh.to_value(u.Mpc**-3),
        "mean_intensity": lim.mean_intensity.to_value(unit),
    }
    for tracer in TRACERS + SKY_TRACERS:
        if lim.run_pk[tracer]:
            k, P0, P2 = lim.Pk_multipoles(tracer=tracer)
            results["k"] = np.asarray(k)
            results[tracer + "_P0"] = np.asarray(P0)
            results[tracer + "_P2"] = np.asarray(P2)
    return results


def run_jax_injected(config, catalog):
    """SIMPLE-JAX's pipeline (simple_jax.mock) on the given catalog, with the
    given luminosities and noise."""
    from simple_jax.mock import LognormalIntensityMock

    assert not config["RSD"], "run_injected does real space only"
    mock = LognormalIntensityMock(config)
    noise_mesh = catalog["noise_mesh"] if config.get("sigma_noise") is not None else None
    results = mock.run(catalog["Position"], catalog["luminosity"], noise_mesh)
    return {key: np.asarray(value) for key, value in results.items()}

"""Run one realization of a config and return its results.

The tests only call run(), so that the same tests can run against the current
SIMPLE code now and against SIMPLE-JAX later. There are two switches:

pipeline:  the code from the galaxy catalog to the power spectra.
           "reference" is the current SIMPLE code; "jax" is SIMPLE-JAX
           (simple_jax.mock), op by op. "jit" and "batch" are SIMPLE-JAX
           compiled, generator included (run_compiled): jax.jit of
           IntensityMock.simulate, one seed per call, or
           IntensityMock.run_batch, PER_CALL seeds per call.
generator: the code that makes the lognormal galaxy catalog.
           "cpp" is lognormal_galaxies (C++), called by SIMPLE; "jax" is its
           JAX port (simple_jax.gaussian_power, lognormal_field and
           lognormal_catalog, chained in jax_catalog).

The two switches are separate, so that each half of the port can be validated
on its own and together.

SIMPLE needs Python 3.8 (for pmesh) and JAX a recent Python, so they cannot
run in one process. With pipeline "reference" and generator "jax",
run_reference_jax_generator runs the JAX generator in a second Python, given
by the environment variable SIMPLE_JAX_PYTHON, which writes the catalog in
lognormal_galaxies' binary format for SIMPLE to read ("backend mixing").
With pipeline "jax" (run_jax, in the recent Python), the JAX generator runs
in the same Python, and generator "cpp" runs SIMPLE's call of
lognormal_galaxies in a second Python, given by SIMPLE_PYTHON, which leaves
the C++ catalog in a temporary folder for the JAX pipeline to read.

run_injected() runs only the pipeline, on a given catalog and noise mesh, so
that two pipelines can be compared at float precision (tests/test_injection.py).
"""
import json
import os
import subprocess
import sys
import tempfile
from unittest import mock

import astropy.constants as const
import astropy.units as u
import numpy as np

REPOSITORY_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINES = ["reference", "jax", "jit", "batch"]
GENERATORS = ["cpp", "jax"]
# the compiled JAX mock (run_compiled), with its description for the report
COMPILED = {"jit": "jax.jit(IntensityMock.simulate), one seed per call",
            "batch": "IntensityMock.run_batch, {} seeds per call"}
PER_CALL = 5  # seeds per run_batch call with pipeline "batch"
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


def in_simple_units(mock, config, results):
    """The JAX results with the intensity and noise meshes and the mean
    intensity as physical maps in SIMPLE's unit, intensity_unit(config), and
    the n_gal mesh in 1/Mpc^3, as the stored references hold them.
    simple-jax returns the n_gal mesh in (h/Mpc)^3, which times h^3 (in
    float32) is the mesh in 1/Mpc^3. It returns the two meshes in
    units of mean_intensity, and mean_intensity in mock.unit (Jy/sr for an
    I_nu map, simple_jax.mock.I_NU_UNIT): each mesh is multiplied by its
    mock's mean_intensity in SIMPLE's unit, in float32. Converted in numpy,
    which keeps float32 numbers below 1.2e-38 (SIMPLE's I_nu maps are about
    1e-34)."""
    scale = mock.unit.to(intensity_unit(config))
    results = {key: np.asarray(value) for key, value in results.items()}
    results["mean_intensity"] = results["mean_intensity"] * scale
    if "n_gal_mesh" in results:
        results["n_gal_mesh"] = results["n_gal_mesh"] * np.float32(mock.astropy_cosmo.h**3)
    for key in ["intensity_mesh", "noise_mesh"]:
        # one mean per mock: a number, or with a first axis of mocks (run_compiled)
        # one per mock, which then multiplies that mock's mesh
        I_mean = np.float32(results["mean_intensity"]).reshape((-1,) + (1,) * (results[key].ndim - 1))
        results[key] = results[key] * (I_mean if results[key].ndim > 0 else I_mean[0])
    return results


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
    if pipeline == "reference" and generator == "jax":
        return run_reference_jax_generator(config, seed)
    if pipeline == "jax" and generator in GENERATORS:
        return run_jax(config, seed, generator)
    if pipeline in COMPILED:  # an ensemble of one seed
        return {key: value[0] for key, value in run_compiled(config, [seed], pipeline, generator).items()}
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


def run_reference_jax_generator(config, seed):
    """Run the current SIMPLE code on the catalog of the JAX generator: as
    run_reference, but SIMPLE's call of lognormal_galaxies
    (run_lognormal_simulation_cpp) is replaced by a call of jax_catalog in
    the Python SIMPLE_JAX_PYTHON, with the inputs SIMPLE would give the C++
    code, except aH: the JAX generator gets a H(z) of the cosmology, as in
    the JAX pipeline (simple_jax.mock.IntensityMock.generator_inputs), while
    SIMPLE before b73e7d5 gives the C++ code 100 sqrt(Om0 (1 + z)^3 + Ode0) / (1 + z),
    which is 0.25 % smaller for the validation cosmology at z = 2.2245 (see
    docs/differences_from_simple.md, "aH given to the generator"); SIMPLE
    b73e7d5 (mlujnie/simple#24) and later give it the same aH as here. The JAX
    generator writes the catalog and its P_G table where the C++ code would,
    and SIMPLE goes on as usual."""
    from simple.simple import LognormalIntensityMock

    if "SIMPLE_JAX_PYTHON" not in os.environ:
        raise RuntimeError("set SIMPLE_JAX_PYTHON to a Python with simple-jax and JAX for generator 'jax'")

    def jax_generator(lim, *args, **kwargs):
        cosmo, z = lim.astropy_cosmo, lim.redshift
        inputs = {
            "pk_file": lim.input_pk_filename,
            "bias": lim.bias,
            "lengths": list(lim.box_size.to_value(lim.Mpch)),
            "nmax": int(max(lim.N_mesh)),
            "N_gal": lim.N_gal,
            "seed": lim.seed_lognormal,  # as the JAX key; SIMPLE draws no seeds from it here
            # the velocities need a growth rate table f(k); real space uses no velocities
            "f_file": lim.f_growth_filename if lim.RSD else None,
            # a H(z) in km/s/(Mpc/h): astropy's H in km/s/Mpc, divided by h
            "aH": cosmo.H(z).to_value("km / (s Mpc)") / cosmo.h / (1 + z),
            "catalog_file": lim.lognormal_bin_filename,
            "pkG_file": os.path.join(lim.out_dir, "inputs", lim.outfile_prefix + "_pkG.dat"),
        }
        # this path does not make f(k) from the cosmology (simple_jax.linear_power,
        # as run_jax does), so an RSD config needs its f(k) table
        if lim.RSD and not os.path.exists(lim.f_growth_filename):
            raise ValueError("the JAX generator needs an existing f_growth_filename in the config for RSD")
        subprocess.run([os.environ["SIMPLE_JAX_PYTHON"], "-m", "validation.backends", "jax",
                        json.dumps(inputs)], check=True, cwd=REPOSITORY_DIR)

    with mock.patch.object(LognormalIntensityMock, "run_lognormal_simulation_cpp", jax_generator):
        return run_reference(config, seed)


def run_jax(config, seed, generator):
    """SIMPLE-JAX: the lognormal catalog of the generator ("jax" in this
    Python, "cpp" in SIMPLE_PYTHON), then simple_jax.mock with the
    luminosities and the noise drawn with jax.random from `seed`. Returns
    what run() returns. Needs JAX, so a recent Python. With generator "cpp"
    the velocities are made with SIMPLE's aH (cpp_catalog), which for SIMPLE
    before b73e7d5 is 0.25 % smaller than the aH of generator "jax" for the
    validation cosmology and since b73e7d5 (mlujnie/simple#24) equal to it
    (docs/differences_from_simple.md, "aH given to the generator"); the
    compiled pipelines only have generator "jax"."""
    import jax
    from simple_jax import lognormal_catalog
    from simple_jax.simple_interface import LognormalIntensityMock

    lim = LognormalIntensityMock(dict(config, seed_lognormal=seed))
    # the expected number of galaxies n_bar V, as SIMPLE's n_bar_gal (on 10^5
    # luminosities) and N_gal (rounded down), which the generator is given
    N_exp = (lim.n_bar_gal * lim.box_volume).to_value(1)
    if generator == "jax":  # the class's generator (simple_jax.lognormal_catalog.from_tables on the mesh)
        # the validation gives the generator the configs' P(k) table: without it the class
        # would compute P(k) from the cosmology instead, which no config means. f(k) for
        # the velocities comes from f_growth_filename, or else from the cosmology
        # (simple_jax.linear_power); only RSD uses the velocities
        if not os.path.exists(config.get("input_pk_filename") or ""):
            raise ValueError("the JAX generator needs an existing input_pk_filename in the config")
        with tempfile.TemporaryDirectory() as tmp_dir:  # for the generator's table files
            lim.out_dir = tmp_dir
            lim.run_lognormal_simulation()
        position, velocity = (lim.cat[key].value for key in ["Position", "Velocity"])
        k_G, P_G = lim.pkG
    else:
        if "SIMPLE_PYTHON" not in os.environ:
            raise RuntimeError("set SIMPLE_PYTHON to a Python with SIMPLE for generator 'cpp'")
        with tempfile.TemporaryDirectory() as tmp_dir:
            subprocess.run([os.environ["SIMPLE_PYTHON"], "-m", "validation.backends", "cpp",
                            json.dumps({"config": config, "seed": seed, "out_dir": tmp_dir})],
                           check=True, cwd=REPOSITORY_DIR)
            _, position, velocity = lognormal_catalog.read(os.path.join(tmp_dir, "catalog.bin"))
            k_G, P_G = np.loadtxt(os.path.join(tmp_dir, "inputs", "validation_pkG.dat"),
                                  unpack=True)[:2]
    out = in_simple_units(lim, config, lim.mock.run_from_catalog(position, seed=seed, velocity=velocity))
    # JAX compiles each step again for every new number of galaxies and keeps
    # all of them, which grows the memory by ~0.1 GB per realization (config
    # 1's grid); a new seed has a new number of galaxies anyway, so drop them
    jax.clear_caches()

    # the galaxies in the galaxy map, and the slice each is painted in
    in_map = np.broadcast_to(np.asarray(lim.selected(out, "n_gal")) > 0, (len(position),))
    x_index = out["RSD_indices" if lim.RSD else "realspace_indices"][:, 0]
    results = {
        "N_gal": len(position),
        "n_gal_per_slice": np.bincount(x_index[in_map], minlength=lim.N_mesh[0]),
        "N_exp": N_exp,
        "box_size": np.array(lim.box),
        "k_G": k_G,
        "P_G": P_G,
    }
    if "intensity" in lim.tracers or "cross" in lim.tracers:
        results["mean_intensity"] = out["mean_intensity"]
        results["intensity_mean"] = np.mean(out["intensity_mesh"])
        results["intensity_per_slice"] = np.mean(out["intensity_mesh"], axis=(1, 2))
    for tracer in TRACERS:
        if tracer in lim.tracers:
            for key in ["k", tracer + "_P0", tracer + "_P2"]:
                results[key] = out[key]
    return results


def run_compiled(config, seeds, pipeline, generator="jax"):
    """What run() returns for each seed in `seeds`, stacked (the first axis
    is the seed), with the mocks made by the compiled JAX mock instead of op
    by op (run_jax): pipeline "jit" calls jax.jit(IntensityMock.simulate)
    for one seed at a time, "batch" calls IntensityMock.run_batch with
    PER_CALL seeds at a time. The JAX generator runs inside the compiled
    function, so generator must be "jax". Of each call only these numbers
    are kept, not the meshes (at 311^3 each mesh takes 120 MB per seed).
    Compiled, a seed is not guaranteed to give the same catalog as op by op
    (see IntensityMock.simulate), so the numbers can differ from run_jax's
    for the same seed. Needs JAX."""
    import jax
    from simple_jax import catalog, gaussian_power, lognormal_catalog
    from simple_jax.mock import IntensityMock

    if generator != "jax":
        raise ValueError(f"pipeline {pipeline!r} has the JAX generator inside: use generator 'jax'")
    mock = IntensityMock(config)
    N_gal = mock.generator_grids()[3]  # the expected number of galaxies, rounded down, given to the generator
    simulate = jax.jit(mock.simulate, static_argnums=1)
    rows = [lognormal_catalog.catalog_rows(N_gal)]  # the catalog rows of "jit", raised if a catalog needs more

    def jit_call(seed):
        """jax.jit(simulate) for one seed, as a batch of one. If the catalog has
        more galaxies than rows, simulate gives NaN, so it runs again with
        rows for all of them, as run_batch does."""
        out = simulate(seed, rows[0])
        if int(out["N_galaxies"]) > rows[0]:
            rows[0] = catalog.padded_size(int(out["N_galaxies"]))
            out = simulate(seed, rows[0])
        return {key: value[None] for key, value in out.items()}

    def numbers(out):
        """run()'s numbers of the mocks of one call, out (simulate's results
        with a first axis for the seed)."""
        out = in_simple_units(mock, config, out)
        n = len(out["N_galaxies"])
        results = {
            "N_gal": out["N_galaxies"],
            # the galaxies of the galaxy map in each slice: n_gal_mesh is the number
            # of galaxies in a cell over the cell's volume V_cell (in Mpc^3)
            "n_gal_per_slice": np.rint(np.sum(out["n_gal_mesh"], axis=(2, 3), dtype=float) * mock.V_cell_Mpc3),
            "N_exp": np.full(n, (mock.n_bar_gal * mock.box_volume).to_value(1)),
            "box_size": np.tile(mock.box, (n, 1)),
        }
        if "intensity" in mock.tracers or "cross" in mock.tracers:
            results["mean_intensity"] = out["mean_intensity"]
            results["intensity_mean"] = np.mean(out["intensity_mesh"], axis=(1, 2, 3))
            results["intensity_per_slice"] = np.mean(out["intensity_mesh"], axis=(2, 3))
        for key in out:  # k and the multipoles of each tracer
            if key == "k" or "_P" in key:
                results[key] = out[key]
        return results

    if pipeline == "batch":
        calls = [numbers(mock.run_batch(seeds[i:i + PER_CALL])) for i in range(0, len(seeds), PER_CALL)]
    else:
        calls = [numbers(jit_call(seed)) for seed in seeds]
    results = {key: np.concatenate([call[key] for call in calls]) for key in calls[0]}
    # the generator's P_G table, the same for every seed (as LognormalIntensityMock.pkG in run_jax)
    k_G, P_G = gaussian_power.gaussian_power_tables(*mock.generator_inputs()[0], mock.bias)[1]
    results["k_G"], results["P_G"] = np.tile(k_G, (len(seeds), 1)), np.tile(P_G, (len(seeds), 1))
    jax.clear_caches()  # drop the compiled functions of this config, as run_jax does
    return results


def cpp_catalog(config, seed, out_dir):
    """SIMPLE's call of lognormal_galaxies for `config` and seed_lognormal =
    `seed`, with the files in out_dir: the catalog (out_dir/catalog.bin) and
    the P_G table (out_dir/inputs/validation_pkG.dat). Needs SIMPLE, so Python 3.8.
    The velocities carry SIMPLE's aH (see run_jax)."""
    from simple.simple import LognormalIntensityMock

    lim = LognormalIntensityMock(dict(config, seed_lognormal=seed, out_dir=out_dir + "/",
                                      outfile_prefix="validation"))
    lim.run_lognormal_simulation_cpp()
    os.rename(lim.lognormal_bin_filename, os.path.join(out_dir, "catalog.bin"))


def jax_catalog(pk_file, bias, lengths, nmax, N_gal, seed, f_file, aH):
    """simple_jax.lognormal_catalog.generate on the files that SIMPLE gives
    lognormal_galaxies: the input P(k) file (k in h/Mpc, P in (Mpc/h)^3) and
    the growth rate f(k) file (k, f; None for zero velocities); the other
    arguments as there. Needs JAX, so a recent Python."""
    from simple_jax import lognormal_catalog

    k_in, P_in = np.loadtxt(pk_file, unpack=True)[:2]
    f_table = None if f_file is None else np.loadtxt(f_file, unpack=True)[:2]
    return lognormal_catalog.generate(k_in, P_in, bias, lengths, nmax, N_gal, seed, f_table, aH)


def run_injected(config, catalog, pipeline="reference"):
    """Run the pipeline on a given catalog instead of a lognormal one, with
    nothing drawn at random. `catalog` is a dictionary of numpy arrays:

    Position      galaxy positions in Mpc/h, shape (N, 3); x is the line of sight
    Velocity      galaxy velocities in km/s, shape (N, 3)
    luminosity    line luminosities in erg/s, shape (N,)
    noise_mesh    the noise added to the intensity map, in I_UNIT (an I_lambda,
                  as sigma_noise_64.h5), shape N_mesh; used only if the config
                  has sigma_noise (an I_nu or T_b map with it stops with a
                  UnitConversionError in SIMPLE's run(), and with a ValueError
                  that names sigma_noise when the JAX mock is made)

    Returns a dictionary of numpy arrays: the catalog stage per galaxy
    (cosmo_redshift, flux in erg/s/cm^2, detected, realspace_indices), the
    meshes (intensity_mesh in intensity_unit(config), after smoothing and
    without noise; n_gal_mesh in 1/Mpc^3), mean_intensity in
    intensity_unit(config), and k, <tracer>_P0 and <tracer>_P2 as in run(),
    also for the sky-subtracted tracers. With RSD also RSD_Position (Mpc/h),
    RSD_redshift and RSD_indices, the cells the maps are painted in.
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

    # seed_lognormal is not used: nothing is drawn
    lim = LognormalIntensityMock(dict(config, seed_lognormal=0))
    velocity = catalog["Velocity"] * u.km / u.s
    lim.cat = {
        "Position": catalog["Position"] * lim.Mpch,
        "Velocity": velocity,
        # 1 + v_x / c in float64, as SIMPLE's load_lognormal_catalog_cpp
        # computes it (its dot product with the integer LOS gives float64)
        "RSD_redshift_factor": (1 + velocity[:, 0].astype(np.float64) / const.c).to_value(1),
    }
    # the catalog stage, in the order of run()
    if lim.single_redshift:
        lim.assign_single_redshift()
    else:
        lim.assign_redshift_along_axis()
    lim.cat["luminosity"] = (catalog["luminosity"] * u.erg / u.s).to(lim.luminosity_unit)
    lim.assign_flux()
    lim.get_galaxy_indices("Position", "realspace_indices")
    position = "Position"
    if lim.RSD:  # the maps are painted at the RSD positions, as in run()
        position = "RSD_Position"
        lim.get_galaxy_indices(position, "RSD_indices")
    lim.apply_selection_function()
    # the meshes; the given noise replaces get_intensity_noise_cube() (None
    # without sigma_noise, as SIMPLE's noise_mesh before run() draws it)
    unit = intensity_unit(config)
    lim.paint_intensity_mesh(position=position)
    if config.get("sigma_noise") is not None:
        lim.noise_mesh = (catalog["noise_mesh"] * I_UNIT).to(lim.mean_intensity)
    lim.paint_galaxy_mesh(position=position)

    results = {
        "cosmo_redshift": np.asarray(lim.cat["cosmo_redshift"]),
        "flux": lim.cat["flux"].to_value(u.erg / u.s / u.cm**2),
        "detected": np.asarray(lim.cat["detected"]),
        "realspace_indices": np.asarray(lim.cat["realspace_indices"]),
        "intensity_mesh": lim.intensity_mesh.to_value(unit),
        "n_gal_mesh": lim.n_gal_mesh.to_value(u.Mpc**-3),
        "mean_intensity": lim.mean_intensity.to_value(unit),
    }
    if lim.RSD:
        results["RSD_Position"] = lim.cat["RSD_Position"].to_value(lim.Mpch)
        results["RSD_redshift"] = np.asarray(lim.cat["RSD_redshift"])
        results["RSD_indices"] = np.asarray(lim.cat["RSD_indices"])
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
    from simple_jax.mock import IntensityMock

    mock = IntensityMock(config)
    noise_mesh = None  # the stored noise mesh is in SIMPLE's unit (intensity_unit(config))
    if config.get("sigma_noise") is not None:
        noise_mesh = catalog["noise_mesh"] * intensity_unit(config).to(mock.unit)
    return jax_injected_results(mock, config, mock.run_from_catalog(
        catalog["Position"], catalog["luminosity"], noise_mesh, velocity=catalog["Velocity"]))


def jax_injected_results(mock, config, results):
    """The JAX mock's results on the injected catalog as run_injected returns
    them: in SIMPLE's units, without the given inputs."""
    results = in_simple_units(mock, config, results)
    inputs = ["Position", "Velocity", "luminosity", "noise_mesh"]  # given, not results
    if not mock.RSD:  # made from the velocities in every run, but compared only with
        # RSD, where SIMPLE's run_injected also returns them
        inputs += ["RSD_Position", "RSD_redshift"]
    return {key: value for key, value in results.items() if key not in inputs}


if __name__ == "__main__" and sys.argv[1] == "cpp":
    # python -m validation.backends cpp '<config, seed, out_dir as JSON>' (see
    # run_jax): the C++ catalog and P_G table in out_dir
    cpp_catalog(**json.loads(sys.argv[2]))

if __name__ == "__main__" and sys.argv[1] == "jax":
    # python -m validation.backends jax '<inputs as JSON>' (see run_reference_jax_generator):
    # write the JAX catalog and P_G table where SIMPLE expects lognormal_galaxies' output
    from simple_jax import lognormal_catalog

    inputs = json.loads(sys.argv[2])
    catalog_file, pkG_file = inputs.pop("catalog_file"), inputs.pop("pkG_file")
    box, x, v, (k_G, P_G) = jax_catalog(**inputs)
    for filename in [catalog_file, pkG_file]:
        os.makedirs(os.path.dirname(filename), exist_ok=True)
    lognormal_catalog.write(catalog_file, box, x, v)
    np.savetxt(pkG_file, np.column_stack([k_G, P_G]))

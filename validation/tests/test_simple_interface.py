"""Tests of SIMPLE's interface, simple_jax.simple_interface.
LognormalIntensityMock: SIMPLE's step methods, run(), its files, from_file
and the deprecated names (steps P11a and P11b; SIMPLE a064a48,
simple/simple.py).

* test_steps_as_run_from_catalog: on the injection runs of test_files.py (a
  fixed catalog of 20,000 galaxies with fixed luminosities and noise; seed 7
  for the detections with a detection probability), SIMPLE's steps
  (assign_*, get_galaxy_indices, apply_selection_function, paint_*_mesh,
  Pk_multipoles) give the catalog and meshes of the pure run_from_catalog
  exactly, and its P(k) to 1e-12 of the largest |P|. The painted intensity
  mesh is in units of the mean intensity, as SIMPLE's; the noise mesh is
  set by hand in self.unit and divided by I_mean for the P(k), as the
  pipeline does with a given noise mesh.
* test_run: run() of rsd_full from seed_lognormal = 1 (generator, catalog
  steps, drawn noise) makes the catalog of backends.jax_catalog with the
  config's inputs exactly and gives the P(k) of backends.run_jax, which
  calls the pure steps on that catalog, to 1e-12 of the largest |P|
  (measured 0 since fix plan PR 7a, which keeps the drawn noise mesh in
  units of I_mean, as the pipeline; before, run() kept it in self.unit as
  float32 and divided it by I_mean again, 2.8e-7); it writes SIMPLE's files
  in out_dir's layout, and from_file of them gives the catalog, the meshes
  and the same P(k). (Painting the loaded catalog again is not exact: its
  positions come back 1e-16 off, see simple_jax.files, which moves a galaxy
  that the generator put exactly on a cell edge, float32 rounding, into the
  next cell: 8 cells of the n_gal mesh differ for this seed, pairs of
  neighbouring cells, which is why we infer this cause.)
* test_tables_from_the_cosmology: without input_pk_filename and
  f_growth_filename, run_lognormal_simulation computes P(k) and f(k) with
  simple_jax.linear_power and saves them to out_dir/inputs/.
* test_velocities_without_rsd: without RSD and without f_growth_filename,
  the catalog has the velocities of f(k) from the cosmology (Maja,
  2026-11-03: in every run, as SIMPLE), the same positions as without them,
  and assign_redshift_along_axis makes RSD_Position and RSD_redshift.
* test_yaml_and_defaults, test_deprecated_names: a YAML file name gives the
  same mock as its dictionary; SIMPLE's defaults; the C++ generator's
  methods warn and forward.
* test_generator_outputs (P11b): output_matter and output_velocity keep the
  generator's matter density and velocity grids, leave the catalog as it is,
  and write them, with the Gaussian tables, as HDF5 under SIMPLE's names.
* test_partial_run (P11b): examples/simple_interface_partial_run.py makes
  only the catalog and the intensity mesh, the same as run_from_catalog's,
  and its files load.
* test_settings_cannot_change (the split of mock.py): setting a setting or
  step of IntensityMock, or of the pipeline through LognormalIntensityMock,
  raises an AttributeError, and so does changing one of its arrays in
  place; the arrays given in the inputs stay writable; LognormalIntensityMock's
  own names (results, seed, out_dir) can be set; copy.deepcopy of a
  LognormalIntensityMock works (its __getattr__ does not recurse).
"""
import copy
import importlib.util
import os
import subprocess

import astropy.units as u
import h5py
import numpy as np
import pytest
import yaml

from validation import backends
from validation.configs import load_config
from validation.simple_files import run_config
from validation.tests.test_files import NEW_RUNS, RUNS
from validation.tests.test_injection import assert_close, load_injection

pytestmark = pytest.mark.fast
TRACERS = ["intensity", "n_gal", "cross", "sky_subtracted_intensity", "sky_subtracted_cross"]


def aH(astropy_cosmo, z):
    """a H(z) in km/s/(Mpc/h): astropy's H(z) in km/s/Mpc, divided by h and
    by 1 + z. The class gives it to the generator (test_cosmology.py::test_aH
    checks its value against the Friedmann equation)."""
    return astropy_cosmo.H(z).to_value(u.km / u.s / u.Mpc) / astropy_cosmo.h / (1 + z)


@pytest.mark.parametrize("name", RUNS + NEW_RUNS)
def test_steps_as_run_from_catalog(name):
    interface = pytest.importorskip("simple_jax.simple_interface")  # skips the test if JAX is not installed
    from simple_jax.mock import I_UNIT
    catalog, _ = load_injection()
    config = dict(run_config(name), seed_lognormal=7)
    noise = catalog["noise_mesh"] if config.get("sigma_noise") is not None else None
    lim = interface.LognormalIntensityMock(config)
    expected = lim.run_from_catalog(catalog["Position"], catalog["luminosity"], noise, seed=7,
                                    velocity=catalog["Velocity"])

    # SIMPLE's steps, as in its run(), with the given luminosities and noise
    lim.cat = lim.quantities({key: catalog[key] for key in ["Position", "Velocity", "luminosity"]})
    lim.assign_redshift_along_axis(single=lim.single_redshift)
    lim.assign_flux()
    lim.get_galaxy_indices("Position", "realspace_indices")
    if lim.RSD:
        lim.get_galaxy_indices("RSD_Position", "RSD_indices")
    lim.apply_selection_function()
    lim.paint_intensity_mesh()
    lim.paint_galaxy_mesh()
    if noise is not None:
        lim.noise_mesh = noise * I_UNIT

    # the catalog and the meshes exactly, as quantities in the units of lim.units()
    for key, value in lim.numbers(dict(lim.cat, n_gal_mesh=lim.n_gal_mesh)).items():
        np.testing.assert_array_equal(value, np.asarray(expected[key]), err_msg=key)
    # the intensity mesh in units of the mean intensity, as SIMPLE's: the same
    # numbers as the pipeline's, with the mean intensity as its unit
    np.testing.assert_array_equal(lim.intensity_mesh.value, np.asarray(expected["intensity_mesh"]))
    assert lim.intensity_mesh.unit == u.Unit(lim.mean_intensity)
    np.testing.assert_allclose(lim.intensity_mesh.to_value(lim.unit),
                               np.asarray(expected["intensity_mesh"]) * float(expected["mean_intensity"]),
                               rtol=1e-6)  # float32
    assert sorted(lim.cat) == sorted(set(expected) & set(lim.cat))
    np.testing.assert_allclose(lim.mean_intensity.to_value(lim.unit), expected["mean_intensity"],
                               rtol=1e-15)
    # SIMPLE's names of the means, which need the catalog or the meshes
    assert lim.n_gal_detected == lim.N_gal_detected / lim.box_volume
    assert lim.n_bar_gal_mesh == np.mean(lim.n_gal_mesh)
    z = lim.redshift_mesh_axis
    I_z = lim.mean_intensity_per_redshift(z, lim.galaxy_selection["intensity"]).to_value(lim.unit)
    np.testing.assert_allclose(np.mean(I_z), expected["mean_intensity"], rtol=1e-6)  # float32 meshes
    n_bar = lim.mean_ngal_per_redshift_mesh.to_value(lim.Mpch**-3)[:, 0, 0]  # (h/Mpc)^3, as n_bar()
    # the galaxy densities are given in (h/Mpc)^3 (not converted from another unit)
    for density in [lim.n_gal_mesh, lim.n_bar_gal, lim.n_bar_gal_mesh, lim.n_gal_detected,
                    lim.mean_ngal_per_redshift_mesh,
                    lim.mean_intensity_per_redshift(z, lim.galaxy_selection["n_gal"], tracer="n_gal")]:
        assert density.unit == lim.Mpch**-3
    assert lim.box_volume.unit == lim.Mpch**3
    np.testing.assert_allclose(n_bar, lim.n_bar(), rtol=1e-12)
    if lim.S_lim_mesh is not None:  # the expected means of a mesh need one redshift per slice
        with pytest.raises(ValueError, match="one per slice"):
            lim.mean_intensity_per_redshift(z[:1], "detected", use_mesh_means=False)

    # the P(k) of each tracer in run_pk, and of the others the inputs allow
    for tracer in TRACERS:
        if tracer.startswith("sky") and lim.sky_R is None:
            continue
        k, P0, P2 = lim.Pk_multipoles(tracer)
        if tracer in lim.tracers:
            np.testing.assert_array_equal(k, expected["k"])
            assert_close(P0, np.asarray(expected[tracer + "_P0"]), 1e-12, tracer)
            assert_close(P2, np.asarray(expected[tracer + "_P2"]), 1e-12, tracer)
        assert np.all(np.isfinite(P0)) and np.all(np.isfinite(P2)), tracer
    # a P(k) of a map that was not painted is an error, not 0
    lim.intensity_mesh = None
    with pytest.raises(ValueError, match="paint_intensity_mesh"):
        lim.Pk_multipoles("cross")
    P0 = lim.Pk_multipoles("n_gal")[1]  # n_gal needs only its own map
    assert np.all(np.isfinite(P0)) and np.any(P0 != 0)


def test_run(tmp_path):
    interface = pytest.importorskip("simple_jax.simple_interface")
    files = pytest.importorskip("simple_jax.files")
    config = load_config("rsd_full")
    lim = interface.LognormalIntensityMock(dict(config, seed_lognormal=1, out_dir=str(tmp_path),
                                                outfile_prefix="test"))
    P = lim.run(save_meshes=True)
    expected = backends.run(config, 1, "jax", "jax")
    assert len(lim.cat["Position"]) == expected["N_gal"] and lim.N_gal == int(expected["N_exp"])
    # the class gives the generator the inputs SIMPLE gives it (the config's files, the box,
    # N_gal, the seed), except aH, which is H(z_mid) / h / (1 + z_mid) of the cosmology (SIMPLE
    # 25add5b: 103.187, here 103.447 km/s/(Mpc/h)): the same catalog as backends.jax_catalog with them
    _, x, v, _ = backends.jax_catalog(config["input_pk_filename"], config["bias"], [512.0] * 3, 64,
                                      int(expected["N_exp"]), 1, config["f_growth_filename"],
                                      aH(lim.astropy_cosmo, lim.z_mid))
    np.testing.assert_array_equal(lim.cat["Position"].to_value(lim.Mpch), x)
    np.testing.assert_array_equal(lim.cat["Velocity"].to_value(u.km / u.s), v)
    np.testing.assert_array_equal(P["k"], expected["k"])
    for key in [tracer + P for tracer in lim.tracers for P in ["_P0", "_P2"]]:
        assert_close(P[key], expected[key], 1e-12, key)  # see the top

    # SIMPLE's files in out_dir: lognormal/rsd/<prefix>_lim_instance.h5, the
    # catalog lognormal/<prefix>_lognormal_rlz0.h5 and the P(k) pk/rsd/<prefix>_pk.h5
    instance = tmp_path / "lognormal" / "rsd" / "test_lim_instance.h5"
    catalog = tmp_path / "lognormal" / "test_lognormal_rlz0.h5"
    assert lim.catalog_filename == str(catalog)
    saved = files.read_power_spectra(tmp_path / "pk" / "rsd" / "test_pk.h5")
    assert sorted(saved) == sorted(lim.tracers)
    for tracer in lim.tracers:
        for value, key in zip(saved[tracer], ["k", "_P0", "_P2"]):
            np.testing.assert_array_equal(value, P[key if key == "k" else tracer + key])

    # from_file gives the catalog, the meshes, the seed and the P(k)
    new = interface.LognormalIntensityMock.from_file(str(instance), catalog_filename=str(catalog))
    assert new.seed_lognormal == 1 and new.out_dir == str(tmp_path) and new.outfile_prefix == "test"
    assert sorted(new.cat) == sorted(lim.cat)
    for key in new.cat:  # positions via Mpc (see simple_jax.files)
        assert_close(new.cat[key].astype(float), lim.cat[key].astype(float), 1e-15, key)
    for key in ["intensity_mesh", "noise_mesh", "n_gal_mesh"]:
        np.testing.assert_array_equal(getattr(new, key), getattr(lim, key), err_msg=key)
    for tracer in lim.tracers:
        for value, key in zip(new.Pk_multipoles(tracer), ["k", "_P0", "_P2"]):
            assert_close(value, P[key if key == "k" else tracer + key], 1e-12, tracer + key)
    # run(skip_lognormal=True) keeps the catalog and paints the same maps again
    n_gal_mesh = lim.n_gal_mesh
    assert_close(lim.run(skip_lognormal=True, save_results=False)["n_gal_P0"], P["n_gal_P0"], 1e-12)
    np.testing.assert_array_equal(lim.n_gal_mesh, n_gal_mesh)


def test_tables_from_the_cosmology(tmp_path):
    interface = pytest.importorskip("simple_jax.simple_interface")
    from simple_jax import linear_power
    config = {key: value for key, value in load_config("rsd_full").items()
              if key not in ["input_pk_filename", "f_growth_filename"]}
    lim = interface.LognormalIntensityMock(dict(config, seed_lognormal=1, out_dir=str(tmp_path)))
    lim.run_lognormal_simulation()
    k, P, f = linear_power.compute_pk_simple(lim.astropy_cosmo, lim.n_s, lim.lnAs, lim.z_mid)
    with h5py.File(tmp_path / "inputs" / "example_pk.h5", "r") as table:  # SIMPLE's default prefix
        for key, value in [("k", k), ("P", P), ("f", f)]:
            np.testing.assert_array_equal(table[key][()], value)
    # a catalog of about N_gal galaxies in the box, with velocities (RSD)
    x, v = lim.cat["Position"].to_value(lim.Mpch), lim.cat["Velocity"].to_value(u.km / u.s)
    assert abs(len(x) - lim.N_gal) < 5 * np.sqrt(lim.N_gal)
    assert np.all((x >= 0) & (x <= np.array(lim.box)))
    assert np.all(np.isfinite(v)) and np.std(v) > 10


def test_velocities_without_rsd(tmp_path):
    interface = pytest.importorskip("simple_jax.simple_interface")
    from simple_jax import linear_power, lognormal_catalog
    config = dict(load_config("realspace_unsmoothed"), seed_lognormal=1, out_dir=str(tmp_path))
    assert not config["RSD"] and "f_growth_filename" not in config
    lim = interface.LognormalIntensityMock(config)
    lim.run_lognormal_simulation()
    x, v = lim.cat["Position"].to_value(lim.Mpch), lim.cat["Velocity"].to_value(u.km / u.s)
    assert np.all(np.isfinite(v)) and np.std(v) > 10  # velocities in every run, as SIMPLE

    # those of f(k) from the cosmology, and the positions do not depend on them
    k, _, f = linear_power.compute_pk_simple(lim.astropy_cosmo, lim.n_s, lim.lnAs, lim.z_mid)
    inputs = (*np.loadtxt(config["input_pk_filename"], unpack=True)[:2], config["bias"], list(lim.box),
              max(lim.N_mesh), lim.N_gal, 1)
    np.testing.assert_array_equal(v, lognormal_catalog.generate(*inputs, (k, f), aH(lim.astropy_cosmo, lim.z_mid))[2])
    np.testing.assert_array_equal(x, lognormal_catalog.generate(*inputs)[1])

    # RSD_Position and RSD_redshift without RSD too, as SIMPLE's assign_redshift_along_axis
    lim.assign_redshift_along_axis()
    assert {"RSD_Position", "RSD_redshift"} <= set(lim.cat)
    assert np.any(lim.cat["RSD_Position"] != lim.cat["Position"])


def test_yaml_and_defaults(tmp_path):
    interface = pytest.importorskip("simple_jax.simple_interface")
    config = load_config("realspace_paper_small_all")
    with open(tmp_path / "config.yaml", "w") as f:
        yaml.safe_dump(dict(config, seed_lognormal=3), f)
    from_yaml = interface.LognormalIntensityMock(str(tmp_path / "config.yaml"))
    from_dict = interface.LognormalIntensityMock(dict(config, seed_lognormal=3))
    for key in ["seed_lognormal", "box", "N_mesh", "tracers", "S_lim_table", "s_par", "sigma_noise"]:
        np.testing.assert_array_equal(getattr(from_yaml, key), getattr(from_dict, key), err_msg=key)
    # SIMPLE's defaults: out_dir, outfile_prefix, and a random seed_lognormal, kept in the inputs
    lim = interface.LognormalIntensityMock(config)
    assert (lim.out_dir, lim.outfile_prefix) == ("./data", "example")
    assert 0 <= lim.seed_lognormal < 2**32 - 1 and lim.input_dict["seed_lognormal"] == lim.seed_lognormal
    assert interface.LognormalIntensityMock(dict(config, outfile_prefix="m")).input_dict["outfile_prefix"] == "m"
    assert lim.box_size.unit == lim.Mpch
    np.testing.assert_allclose(lim.box_size.to_value(u.Mpc), 512 / lim.astropy_cosmo.h, rtol=1e-15)


def test_simple_names(tmp_path):
    interface = pytest.importorskip("simple_jax.simple_interface")
    from validation import simple_names
    # the inputs under SIMPLE's names, and SIMPLE's defaults for those not given
    config = load_config("realspace_paper_small_detected")
    del config["do_spectral_tophat_smooth"], config["footprint_radius"]
    lim = interface.LognormalIntensityMock(dict(config, run_pk={"n_gal": True}))
    assert lim.dlambda == 5.41 * u.AA and lim.sigma_beam == 1.8076 * u.arcmin  # as in the config
    assert lim.do_spectral_smooth is True and lim.do_spectral_tophat_smooth is False
    assert lim.footprint_radius is None and lim.dnu is None and lim.limit_ngal_file is None
    assert lim.min_flux_file == config["min_flux"] and lim.obs_mask is lim.mask
    assert lim.run_pk == {t: t == "n_gal" for t in TRACERS} and list(lim.LOS) == [1, 0, 0]
    assert lim.voxel_volume.to_value(lim.Mpch**3) == pytest.approx(lim.V_cell, rel=1e-14)  # (Mpc/h)^3
    assert lim.voxel_volume.to_value(u.Mpc**3) == pytest.approx(lim.V_cell_Mpc3, rel=1e-14)
    # SIMPLE a064a48's values of the names (validation/simple_names.py), with
    # SIMPLE in the Python named by SIMPLE_PYTHON; skipped without it, as in CI
    if "SIMPLE_PYTHON" not in os.environ:
        pytest.skip("set SIMPLE_PYTHON to a Python with SIMPLE")
    subprocess.run([os.environ["SIMPLE_PYTHON"], "-m", "validation.simple_names", str(tmp_path / "simple.npz")],
                   check=True, cwd=backends.REPOSITORY_DIR)
    expected = np.load(tmp_path / "simple.npz")
    for name in simple_names.CONFIGS:
        values = simple_names.names(simple_names.make_mock(interface.LognormalIntensityMock, name, tmp_path))
        assert sorted(values) == sorted(key.split("/")[1] for key in expected.files if key.startswith(name + "/"))
        for key, value in values.items():
            b = expected[name + "/" + key]
            if b.dtype.kind == "U":  # the file names
                assert str(value) == str(b), (name, key)
            else:  # None (nan) in both, else to 1e-7 of the largest |value|
                given = ~np.isnan(b)
                np.testing.assert_array_equal(~np.isnan(value), given, err_msg=f"{name} {key}")
                if np.any(given):
                    assert_close(value[given], b[given], 1e-7, f"{name} {key}")


def test_deprecated_names():
    interface = pytest.importorskip("simple_jax.simple_interface")
    lim = interface.LognormalIntensityMock(dict(load_config("realspace_unsmoothed"), seed_lognormal=1))
    calls = []
    lim.run_lognormal_simulation = lambda *args: calls.append(args)  # instead of the generator
    with pytest.warns(FutureWarning, match="deprecated"):
        lim.run_lognormal_simulation_cpp(output_velocity=1)
    with pytest.warns(FutureWarning, match="deprecated"):
        lim.load_lognormal_catalog_cpp(bin_filename=lim.lognormal_bin_filename)
    assert calls == [(True, False)]  # output_velocity and output_matter forwarded


def test_generator_outputs(tmp_path):
    interface = pytest.importorskip("simple_jax.simple_interface")
    from simple_jax import gaussian_power, lognormal_field as lf
    config = dict(load_config("rsd_full"), seed_lognormal=1, out_dir=str(tmp_path), outfile_prefix="t")
    plain = interface.LognormalIntensityMock(config)
    plain.run_lognormal_simulation()
    lim = interface.LognormalIntensityMock(config)
    lim.run_lognormal_simulation(output_velocity=True, output_matter=True)

    # the grids only on request, and the same catalog with or without them
    assert plain.matter_mesh is None and plain.velocity_mesh is None
    for key in ["Position", "Velocity"]:
        np.testing.assert_array_equal(lim.cat[key], plain.cat[key], err_msg=key)
    # the velocity grid is the one lognormal_field makes from the matter grid
    # (with the config's f(k) and aH), and each galaxy has the
    # velocity of its cell (all but those that float32 rounds onto a cell edge)
    shape, box = lim.N_mesh, np.array(lim.box)  # the generator's grid is the mesh
    factor = lf.velocity_factor(*np.loadtxt(config["f_growth_filename"], unpack=True)[:2],
                                aH(lim.astropy_cosmo, lim.z_mid), shape, box)
    v = lf.velocity_field(lf.velocity_modes(lim.matter_mesh, factor, box), shape, box)
    np.testing.assert_array_equal(lim.velocity_mesh.to_value(u.km / u.s), v)
    x = lim.cat["Position"].to_value(lim.Mpch)
    cell = tuple(np.minimum(x // (box[0] / shape[0]), np.array(shape) - 1).astype(int).T)
    same = np.all(lim.cat["Velocity"].value == np.asarray(v)[cell].astype(np.float32), axis=1)
    assert same.mean() > 0.999
    assert lim.matter_mesh.shape == shape and lim.matter_mesh.min() > -1  # a lognormal delta_m
    assert abs(lim.matter_mesh.mean()) < 0.01 and lim.matter_mesh.std() > 0.1

    # the files, as HDF5 with units: the grids in out_dir/lognormal/, the tables in out_dir/inputs/
    k_in, P_in = np.loadtxt(config["input_pk_filename"], unpack=True)[:2]
    (r, xi), pkG, mpkG = gaussian_power.gaussian_power_tables(k_in, P_in, config["bias"])
    expected = {"lognormal/t_density_lognormal_rlz0.h5": {"L_box": (box, "Mpc / littleh"),
                                                          "matter_mesh": (lim.matter_mesh, "")},
                "lognormal/t_velocity_lognormal_rlz0.h5": {"L_box": (box, "Mpc / littleh"),
                                                           "velocity_mesh": (v, "km / s")},
                "inputs/t_Rh_xi.h5": {"r": (r, "Mpc / littleh"), "xi": (xi, "")},
                "inputs/t_pkG.h5": {"k": (pkG[0], "littleh / Mpc"), "P_G": (pkG[1], "Mpc3 / littleh3")},
                "inputs/t_mpkG.h5": {"k": (mpkG[0], "littleh / Mpc"), "P_G": (mpkG[1], "Mpc3 / littleh3")}}
    for name, datasets in expected.items():
        with h5py.File(tmp_path / name, "r") as f:
            assert sorted(f) == sorted(datasets), name
            for key, (value, unit) in datasets.items():
                np.testing.assert_array_equal(f[key][()], value, err_msg=name + key)
                assert f[key].attrs["unit"] == unit
    np.testing.assert_array_equal(lim.pkG, pkG)

    # without RSD, output_matter alone gives the matter grid, and no velocity grid
    real = interface.LognormalIntensityMock(dict(load_config("realspace_unsmoothed"), seed_lognormal=1,
                                                 out_dir=str(tmp_path)))
    real.run_lognormal_simulation(output_matter=True)
    assert real.velocity_mesh is None and real.matter_mesh.min() > -1
    assert (tmp_path / "lognormal" / "example_density_lognormal_rlz0.h5").exists()


def test_partial_run(tmp_path):
    interface = pytest.importorskip("simple_jax.simple_interface")
    spec = importlib.util.spec_from_file_location(
        "partial_run", os.path.join(backends.REPOSITORY_DIR, "examples", "simple_interface_partial_run.py"))
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    config = dict(load_config("rsd_full"), seed_lognormal=1)
    lim = example.partial_run(config, str(tmp_path))

    # only the catalog and the intensity mesh were made
    assert lim.n_gal_mesh is None and lim.noise_mesh is None and lim.matter_mesh is None
    assert sorted(lim.cat) == sorted(["Position", "Velocity", "luminosity", "cosmo_redshift",
                                      "RSD_Position", "RSD_redshift", "flux", "RSD_indices", "detected"])
    # the intensity mesh of the pure steps on this catalog
    expected = lim.run_from_catalog(lim.cat["Position"].value, lim.cat["luminosity"].value, seed=1,
                                    velocity=lim.cat["Velocity"].value)
    np.testing.assert_array_equal(lim.intensity_mesh.value, expected["intensity_mesh"])

    # its files: the catalog columns, the inputs with the intensity mesh, and the velocity grid
    new = interface.LognormalIntensityMock.from_file(str(tmp_path / "lognormal" / "rsd" / "example_lim_instance.h5"),
                                                str(tmp_path / "lognormal" / "example_catalog.h5"))
    assert new.n_gal_mesh is None and new.noise_mesh is None
    np.testing.assert_array_equal(new.intensity_mesh, lim.intensity_mesh)
    assert sorted(new.cat) == ["Position", "Velocity", "luminosity"]
    for key in new.cat:  # positions via Mpc (see simple_jax.files)
        assert_close(new.cat[key].value, lim.cat[key].value, 1e-15, key)
    with h5py.File(tmp_path / "lognormal" / "example_velocity_lognormal_rlz0.h5", "r") as f:
        np.testing.assert_array_equal(f["velocity_mesh"][()], lim.velocity_mesh.value)


def test_partial_run_single_redshift(tmp_path):
    """The example takes single_redshift from the config, as run(): every
    galaxy at z_mid (validation config single_redshift, seed 1)."""
    pytest.importorskip("simple_jax.mock")
    spec = importlib.util.spec_from_file_location(
        "partial_run", os.path.join(backends.REPOSITORY_DIR, "examples", "simple_interface_partial_run.py"))
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    lim = example.partial_run(dict(load_config("single_redshift"), seed_lognormal=1), str(tmp_path))
    # z_mid to float32 rounding (along the axis z changes far more than that)
    np.testing.assert_allclose(lim.cat["cosmo_redshift"], lim.z_mid, rtol=1e-6)


def test_settings_cannot_change():
    interface = pytest.importorskip("simple_jax.simple_interface")
    from simple_jax.mock import IntensityMock
    lim = interface.LognormalIntensityMock(dict(load_config("realspace_probabilistic"), seed_lognormal=1))
    # a setting or step, set on the pipeline or through SIMPLE's class
    for obj in (lim.mock, lim):
        for name, value in [("RSD", True), ("box", (1.0, 1.0, 1.0)), ("sigma_noise", None),
                            ("intensity_map", None), ("new_name", 1)]:
            if obj is lim and name == "new_name":  # SIMPLE's class can take new names
                continue
            with pytest.raises(AttributeError, match="cannot set"):
                setattr(obj, name, value)
    # the arrays among the settings, changed in place
    for array in (lim.box_size, lim.mask, lim.S_lim_mesh, lim.sigma_noise, lim.p_table[0]):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 0
    # the array given stays writable, and changing it does not change the mock
    mask = np.ones((64, 64, 64))
    mock = IntensityMock(dict(load_config("realspace_unsmoothed"), obs_mask=mask))
    mask[0, 0, 0] = 0
    assert mock.mask[0, 0, 0] == 1
    # SIMPLE's class's own names can be set, and are not the pipeline's
    lim.seed_lognormal, lim.out_dir, lim.cat = 2, "elsewhere", {}
    assert "seed_lognormal" not in vars(lim.mock) and "out_dir" not in vars(lim.mock)
    # what save_to_file writes and copy_info copies has the new values, as SIMPLE
    assert lim.input_dict["seed_lognormal"] == 2 and lim.input_dict["out_dir"] == "elsewhere"
    assert lim.copy_info().seed_lognormal == 2
    # a copy is a new mock with the same settings
    new = copy.deepcopy(lim)
    assert new.mock is not lim.mock and new.box == lim.box and new.seed_lognormal == 2
    np.testing.assert_array_equal(new.S_lim_mesh, lim.S_lim_mesh)


def test_empty_intensity_map_is_refused(tmp_path):
    """An intensity map without galaxies has the mean intensity 0, so it
    cannot be given in units of it. The setup of test_flux_limit_range.py
    with a flux limit above the flux of Lmax (1e-14 erg/s/cm^2; Lmax = 1e44
    erg/s has 3.3e-15 at z = 2) and the detected galaxies in the intensity
    map.
    * The limit as a number: the mock is refused when it is made, with a
      ValueError that says that the selection has no galaxies.
    * The limit as a mesh with that value in every cell, for which the mean
      intensity is measured from the map and the mock is made:
      paint_intensity_mesh raises a ValueError that says so (fix plan PR
      7a), where the division would give NaN and astropy's unit of scale 0
      a UnitScaleError."""
    interface = pytest.importorskip("simple_jax.simple_interface")
    from validation.tests.test_flux_limit_range import FLUX, both, config
    change = dict(Lmax=1e44 * u.erg / u.s, galaxy_selection=both("detected"),
                  run_pk={"intensity": True}, seed_lognormal=1, out_dir=str(tmp_path))
    with pytest.raises(ValueError, match="no galaxies in the whole box"):
        interface.LognormalIntensityMock(config(min_flux=1e-14 * FLUX, **change))
    lim = interface.LognormalIntensityMock(config(min_flux=np.full((32, 32, 32), 1e-14) * FLUX, **change))
    with pytest.raises(ValueError, match="mean intensity is 0"):
        lim.run(save_results=False)
    assert lim.N_gal_detected == 0 and lim.intensity_mesh is None


def test_noise_before_the_map_is_refused():
    """With a min_flux mesh the mean intensity is the mean of the painted
    intensity mesh, so the noise, which is in units of it, cannot be drawn
    before the map is painted: get_intensity_noise_cube raises a ValueError
    that says so (astropy's unit of scale 0 would raise a UnitScaleError).
    The 16^3 mock with a min_flux mesh and noise of test_batch.py."""
    from validation.tests.test_batch import small_mock
    lim = small_mock("probabilistic", simple_interface=True)
    assert lim.sigma_noise is not None and lim.intensity_mesh is None
    with pytest.raises(ValueError, match="paint_intensity_mesh first"):
        lim.get_intensity_noise_cube()
    assert lim.noise_mesh is None

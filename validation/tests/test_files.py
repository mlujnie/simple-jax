"""Tests of simple_jax.files: the JAX pipeline's inputs and results saved and
loaded in SIMPLE's file formats (SIMPLE a064a48).

The runs are injection runs of test_injection.py (references/injection.h5):
a fixed catalog of 20,000 galaxies with fixed luminosities and noise, so
nothing is drawn except the detections with a detection probability (seed 7).

* test_round_trip (JAX, runs in CI): what simple_jax.files writes comes
  back, also for an I_nu map, which simple-jax writes in Jy/sr (NU_RUN):
  the meshes, the mask, the catalog and the P(k) exactly (positions
  to 1e-15: Mpc/h is the quantity 1.478 Mpc in astropy, see
  simple_jax.files), every input of the mock exactly, and so the P(k) of the
  loaded meshes too (to 1e-12, rounding in the FFT). Since saving and
  loading share their units, it also checks the written units and values against
  SIMPLE's (a unit wrong in both directions would come back right), the
  flux limit written as min_flux, and the P(k) file's unit attribute.
  Also on the compiled run (jax.jit(padded_run)) of CATALOG_RUNS, whose
  catalog columns, meshes and P(k) come back the same way (the P(k) of the
  loaded meshes to 1e-6 of the largest P0, see assert_saved_pk).
* test_compiled_round_trip (JAX, runs in CI): the compiled mocks of
  seeds 3 and 5 (jax.jit(simulate), and run_batch on config 3) of 16^3
  versions of these runs and of realspace_unsmoothed (SMALL_RUNS,
  validation.simple_files.small_config), each saved with its seed, come
  back with that seed: the meshes and mean intensity exactly, in SIMPLE's
  units, no noise mesh without noise, and the saved P(k) exactly and from
  the loaded meshes to 1e-6 of the largest P0. About 15 s per run (most of
  it compiling), 35 s for config 3; jax.jit(simulate) and not run_batch on
  the other runs, since run_batch compiles in about 16 s per run and jit
  in 7 s.
* test_partial_results (JAX, runs in CI): a partial run's results (only the
  intensity mesh) and a seed, as examples/partial_run.py saves them,
  come back with that seed; test_partial_results_vmap: the same for the
  example's compiled partial run under jax.vmap over two seeds.
* test_nan_is_refused (JAX, runs in CI): results with one NaN in a mesh,
  the mean intensity, a catalog column or a P(k) make save_to_file,
  save_galaxy_catalog and save_power_spectra raise a ValueError naming the
  key, and write no file (an earlier file of that name is unchanged); an
  empty k bin (NaN k and P(k)) is saved and read back as NaN.
* test_compiled_overflow_is_refused (JAX, runs in CI): the NaN maps and
  P(k) of simulate with fewer catalog rows than galaxies are not saved.
* test_other_attributes_are_not_inputs (JAX, runs in CI): a file that also
  holds what SIMPLE's save_to_file writes besides the inputs (attributes of
  its class such as space, a dataset with a unit such as k_Nyquist, and
  verbose: True) loads without an error or a warning and gives the same
  mock; without the filter in from_file the unknown keys raise
  (simple_jax.inputs, fix plan PR 6a).
* test_loading_a_file_does_not_warn (JAX, runs in CI): a file that holds
  limit_ngal and the min_flux computed from it, and one with SIMPLE's
  nu_restframe attribute next to lambda_restframe (a stand-in), load
  without the warning "given but not used", which the same keys give
  when the user gives them.
* test_simple_reads_jax_file and test_jax_reads_simple_file: SIMPLE loads a
  file of simple_jax.files, and simple_jax.files loads a file of SIMPLE's
  save_to_file. SIMPLE runs in the Python named by SIMPLE_PYTHON
  (validation/simple_files.py); without it these are skipped, as in CI.
  SIMPLE's P(k) of the loaded JAX meshes are compared with the JAX run's
  P(k) of the same meshes, and the JAX P(k) of SIMPLE's loaded meshes with
  the stored SIMPLE P(k), to MESH_RTOL of test_injection.py: the two codes'
  FFTs and meshes differ by float32 rounding, and SIMPLE writes its units
  with 6 digits (test_save_load.py: P(k) 5.4e-6 off after its own round trip).
  test_simple_reads_jax_file also checks the catalog SIMPLE reads, every
  column exactly but the positions (5e-6, SIMPLE's Mpc/h), and runs on the
  compiled CATALOG_RUNS too; test_simple_reads_compiled_file does the same
  without a catalog on the compiled mocks of test_compiled_round_trip
  (seed 3, jax.jit(simulate)), and checks the seed SIMPLE reads.
  test_jax_reads_simple_file fails on simple-jax main 26a47de with
  KeyError 'z_mid' (the settings moved to lim.mock in simple-jax #92);
  not fixed here.
"""
import importlib.util
import os
import subprocess

import astropy.units as u
import h5py
import numpy as np
import pytest

from validation import backends
from validation.simple_files import PROBABILISTIC, SCALAR_NOISE, SMALL, UNSMOOTHED, run_config
from validation.tests.test_injection import MESH_RTOL, assert_close, load_injection

pytestmark = pytest.mark.fast

# injection runs that between them write every form of input that
# simple_jax.files saves: config 3 (mask, flux-limit table, smoothing,
# sigma_noise mesh), a min_flux mesh with RSD (velocities), T_b of a line given
# by nu_restframe, limit_ngal, min_flux as a number; and (not stored, see
# validation/simple_files.py) a min_flux mesh with a selection_function and
# sigma_noise as a number
RUNS = ["realspace_paper_small_all", "detected_min_flux_mesh_rsd",
        "detected_brightness_temperature_nu", "detected_limit_ngal", "detected_min_flux_number"]
NEW_RUNS = [PROBABILISTIC, SCALAR_NOISE]
# an I_nu map, in Jy/sr in simple-jax's files; only simple-jax reads them back,
# since SIMPLE need not read Jy/sr files (Maja, 2026-11-04; docs/units.md)
NU_RUN = "detected_nu_restframe"
# the units of SIMPLE's files (simple/simple.py, a064a48), written down here
# independently of simple_jax.files; Position in Mpc (SIMPLE: Mpc/h as a scaled unit)
SIMPLE_UNITS = {"n_gal_mesh": u.Mpc**-3, "Position": u.Mpc, "RSD_Position": u.Mpc,
                "Velocity": u.km / u.s, "luminosity": u.erg / u.s, "flux": u.erg / u.s / u.cm**2}
# the compiled mocks (jax.jit(simulate), run_batch) of 16^3 versions of all these
# runs and of realspace_unsmoothed (no noise, no smoothing), seeds 3 and 5
# (validation.simple_files.small_config)
SMALL_RUNS = [name + SMALL for name in RUNS + NEW_RUNS + [NU_RUN, UNSMOOTHED]]
SEEDS = [3, 5]
# runs whose catalog is also made by a compiled padded_run: all columns but
# RSD_indices; with RSD; with detections drawn under jit
CATALOG_RUNS = [RUNS[0], "detected_min_flux_mesh_rsd", PROBABILISTIC]


def jax_run(name, compiled=False):
    """The JAX mock of the run and its results on the stored catalog, op by
    op (run_from_catalog) or, if `compiled`, by jax.jit(padded_run) on the
    padded catalog, of which the first N rows are the catalog's galaxies."""
    interface = pytest.importorskip("simple_jax.simple_interface")  # skips the test if JAX is not installed
    catalog, _ = load_injection()
    config = run_config(name)
    lim = interface.LognormalIntensityMock(config)
    noise = catalog["noise_mesh"] if config.get("sigma_noise") is not None else None
    if not compiled:
        results = lim.run_from_catalog(catalog["Position"], catalog["luminosity"], noise, seed=7,
                                       velocity=catalog["Velocity"])
        return lim, {key: np.asarray(value) for key, value in results.items()}
    import jax
    keys = ["Position", "Velocity", "luminosity"]
    padded = lim.mock.padded({key: catalog[key] for key in keys}, keys)
    columns, maps, P = jax.jit(lim.mock.padded_run)(padded, 7, noise)
    N = len(catalog["Position"])
    return lim, {key: np.asarray(value)[:N] for key, value in columns.items()} | \
        {key: np.asarray(value) for key, value in (maps | P).items()}


@pytest.mark.parametrize("name, compiled", [(name, False) for name in RUNS + NEW_RUNS + [NU_RUN]] +
                         [(name, True) for name in CATALOG_RUNS])
def test_round_trip(name, compiled, tmp_path):
    files = pytest.importorskip("simple_jax.files")
    lim, results = jax_run(name, compiled)
    files.save_to_file(lim, results, tmp_path / "mock.h5", catalog_filename=tmp_path / "catalog.h5")
    files.save_power_spectra(lim, results, tmp_path / "pk.h5")
    new, loaded = files.from_file(tmp_path / "mock.h5", catalog_filename=tmp_path / "catalog.h5")

    # the meshes, mean intensity and catalog come back
    keys = ["intensity_mesh", "n_gal_mesh", "mean_intensity", "cosmo_redshift", "flux",
            "detected", "realspace_indices", "luminosity", "Velocity"]
    keys += ["noise_mesh"] if np.ndim(results["noise_mesh"]) == 3 else []
    keys += ["RSD_redshift"] + (["RSD_indices"] if lim.RSD else [])  # RSD columns from the velocities
    positions = ["Position", "RSD_Position"]
    assert sorted(loaded) == sorted(keys + positions)
    for key in keys:
        np.testing.assert_array_equal(loaded[key], results[key], err_msg=key)
    for key in positions:
        np.testing.assert_allclose(loaded[key], results[key], rtol=1e-15, err_msg=key)

    # the units written, as SIMPLE's; the flux limit (also from limit_ngal) and sigma
    # as text if they are one number, since SIMPLE cannot read a dataset with one value
    assert_simple_units(lim, run_config(name), results, [tmp_path / "mock.h5", tmp_path / "catalog.h5"])
    with h5py.File(tmp_path / "mock.h5", "r") as f:
        if lim.S_lim is not None:
            np.testing.assert_allclose(u.Quantity(f.attrs["min_flux"]).to_value(files.FLUX_UNIT),
                                       lim.S_lim, rtol=1e-15)
        if name == SCALAR_NOISE:  # the config's sigma_noise, written down here (per sr)
            expected = 4.25e-12 * u.erg / u.s / u.cm**2 / u.sr / u.AA
            sigma = u.Quantity(f.attrs["sigma_noise"])
            np.testing.assert_allclose(sigma.to_value(expected.unit), expected.value, rtol=1e-14)

    # every input of the mock (of SIMPLE's class and of its pipeline lim.mock): numbers,
    # arrays (mask, meshes, tables) and the cosmology
    for old, loaded_mock in [(lim, new), (lim.mock, new.mock)]:
        for key, value in vars(old).items():
            if key not in ["input_dict", "astropy_cosmo", "mock"]:  # the inputs as given; the cosmology below
                assert_same(vars(loaded_mock)[key], value, key)
    assert new.astropy_cosmo.is_equivalent(lim.astropy_cosmo)

    # and so the same P(k) from the loaded meshes, and the saved P(k)
    assert_saved_pk(new, loaded, results, tmp_path / "pk.h5", compiled)


def assert_simple_units(mock, config, results, filenames):
    """The meshes and catalog columns in the files have SIMPLE's units, and
    the results' values in them: the results' units are those of
    simple_jax.mock, positions in Mpc/h, so 1/h times them in Mpc. The
    intensity and noise meshes are in units of the mean intensity, which is
    their unit attribute, with all its digits."""
    unit = backends.intensity_unit(config)  # SIMPLE's map unit
    unit = u.Jy / u.sr if unit == backends.I_NU_UNIT else unit  # simple-jax's I_nu maps are in Jy/sr
    I_mean = float(results["mean_intensity"]) * unit
    map_unit = {"intensity_mesh": u.Unit(I_mean), "noise_mesh": u.Unit(I_mean), "mean_intensity": unit}
    for filename in filenames:
        with h5py.File(filename, "r") as h:
            for key in ["intensity_mesh", "noise_mesh"]:
                if key in h:  # all digits, not the six of str(unit)
                    assert u.Quantity(h[key].attrs["unit"]).to_value(unit) == I_mean.value
    for filename in filenames:
        with h5py.File(filename, "r") as h:
            for key, unit in dict(SIMPLE_UNITS, **map_unit).items():
                if key == "n_gal_mesh" and key in h:
                    # (h/Mpc)^3 = h^3 Mpc^-3, as the number h^3 with all its digits times Mpc-3
                    assert h[key].attrs["unit"] == f"{mock.astropy_cosmo.h**3} Mpc-3"
                elif key in h:
                    assert u.Unit(h[key].attrs["unit"]) == unit, key
                    factor = 1 / mock.astropy_cosmo.h if "Position" in key else 1
                    np.testing.assert_allclose(h[key][()], results[key] * factor, rtol=1e-15, err_msg=key)


def assert_saved_pk(new, loaded, results, filename, compiled=False):
    """The P(k) file holds k, P0 and P2 of every tracer of the results
    exactly, with SIMPLE's unit attribute, and the loaded mock `new` gives
    them from the `loaded` meshes: op by op to 1e-12 of each multipole's
    largest |value| (rounding in the FFT), and for compiled results to 1e-6
    of the tracer's largest |P0|, the tolerance of test_batch.py between
    compiled and op-by-op P(k) (jit may sum the float32 FFTs and bins in
    another order; measured at most 1.6e-7 in test_compiled_round_trip and
    0 in the compiled test_round_trip, k identical; simple-jax 26a47de,
    JAX 0.12.0.1, x86-64 CPU; project files jitted-suite/pr-d/)."""
    P = new.multipoles(loaded["intensity_mesh"], loaded["n_gal_mesh"], loaded.get("noise_mesh", 0.0))
    saved = pytest.importorskip("simple_jax.files").read_power_spectra(filename)
    assert sorted(saved) == sorted(new.tracers)
    # the unit attribute, as SIMPLE's Pk_multipoles: (Mpc/h)^3 times I^2, I or 1
    I = results["mean_intensity"] * new.unit
    Mpch3 = (u.Mpc / new.astropy_cosmo.h)**3
    with h5py.File(filename, "r") as f:
        for tracer in new.tracers:
            expected = Mpch3 * {"intensity": I**2, "sky_subtracted_intensity": I**2, "cross": I,
                                "sky_subtracted_cross": I, "n_gal": 1}[tracer]
            for key in ["monopole", "quadrupole"]:
                written = u.Quantity(f[tracer][key].attrs["unit"])
                np.testing.assert_allclose(written.to_value(expected.unit), expected.value,
                                           rtol=1e-12, err_msg=tracer)
    for tracer in new.tracers:
        for (key, saved_value) in zip(["k", tracer + "_P0", tracer + "_P2"], saved[tracer]):
            np.testing.assert_array_equal(saved_value, results[key], key)
        if compiled:
            from validation.tests.test_batch import assert_close as assert_batch_close
            keys = ["k", tracer + "_P0", tracer + "_P2"]
            assert_batch_close({key: np.asarray(P[key]) for key in keys}, results, rtol=1e-6)
        else:
            for key in ["k", tracer + "_P0", tracer + "_P2"]:
                assert_close(np.asarray(P[key]), results[key], 1e-12, key)


def test_partial_results(tmp_path):
    """Results of a partial run (only the intensity mesh and the mean
    intensity it is in units of) and a seed given to save_to_file, as
    examples/partial_run.py saves them: only these two are written, and the
    seed instead of the inputs' one. Without the mean intensity the mesh is
    refused, and nothing is written (no file is made); a file that has
    the mesh without the mean intensity is refused by from_file."""
    files = pytest.importorskip("simple_jax.files")
    lim, results = jax_run(RUNS[0])
    partial = {key: results[key] for key in ["intensity_mesh", "mean_intensity"]}
    files.save_to_file(lim.mock, partial, tmp_path / "mock.h5", seed=5)
    new, loaded = files.from_file(tmp_path / "mock.h5")
    assert new.seed_lognormal == 5 and sorted(loaded) == ["intensity_mesh", "mean_intensity"]
    np.testing.assert_array_equal(loaded["intensity_mesh"], results["intensity_mesh"])
    assert loaded["mean_intensity"] == results["mean_intensity"]
    with h5py.File(tmp_path / "mock.h5", "r") as f:
        assert u.Unit(f["mean_intensity"].attrs["unit"]) == lim.unit and "n_gal_mesh" not in f
    with pytest.raises(ValueError, match="mean_intensity"):
        files.save_to_file(lim.mock, {"intensity_mesh": results["intensity_mesh"]}, tmp_path / "no_mean.h5")
    assert not os.path.exists(tmp_path / "no_mean.h5")
    # and a file that has the mesh but no mean intensity is refused when it is loaded
    with h5py.File(tmp_path / "mock.h5", "a") as f:
        del f["mean_intensity"]
    with pytest.raises(ValueError, match="mean_intensity"):
        files.from_file(tmp_path / "mock.h5")


def test_meshes_in_other_units_load(tmp_path):
    """from_file returns the intensity and noise meshes in units of the file's
    mean_intensity whatever unit the file has them in. A file of the run
    with noise is rewritten in two other forms:
    * the meshes in the map unit, as simple-jax wrote them before the maps
      were returned in units of the mean intensity (the dataset times the
      float32 mean, the unit attribute the map unit): they load back to
      1e-6 of the largest value of each mesh (float32 rounding of the
      product and the quotient);
    * SIMPLE's form, the unit attribute the mean intensity with astropy's
      six digits (str(unit)): they load back to 2e-6 (the six digits).
    A from_file that took the datasets' numbers without their unit would
    return the first form wrong by the factor of the mean intensity (the
    second form only shows that such a unit is read)."""
    files = pytest.importorskip("simple_jax.files")
    lim, results = jax_run(RUNS[0])
    assert np.ndim(results["noise_mesh"]) == 3
    I_mean = float(results["mean_intensity"]) * lim.unit
    files.save_to_file(lim.mock, results, tmp_path / "mock.h5")
    for form, rtol in [("map unit", 1e-6), ("six digits", 2e-6)]:
        with h5py.File(tmp_path / "mock.h5", "a") as f:
            for key in ["intensity_mesh", "noise_mesh"]:
                if form == "map unit":
                    f[key][...] = np.asarray(results[key]) * np.float32(I_mean.value)
                    f[key].attrs["unit"] = str(lim.unit)
                else:
                    f[key][...] = np.asarray(results[key])
                    f[key].attrs["unit"] = str(u.Unit(I_mean))
                    assert len(f[key].attrs["unit"].split()[0]) <= 12  # e.g. 8.04157e-23: six digits
        _, loaded = files.from_file(tmp_path / "mock.h5")
        for key in ["intensity_mesh", "noise_mesh"]:
            expected = np.asarray(results[key])
            assert loaded[key].shape == expected.shape
            np.testing.assert_allclose(loaded[key], expected, rtol=0, atol=rtol * np.max(np.abs(expected)),
                                       err_msg=f"{form} {key}")


def test_galaxy_mesh_in_other_units_loads(tmp_path):
    """from_file returns n_gal_mesh in (h/Mpc)^3, as float32, whatever unit
    the file has it in. The file of a run is rewritten with the mesh in
    1/Mpc^3 (the dataset times h^3 in float32), as SIMPLE writes it and as
    simple-jax did before the densities were in powers of Mpc/h, with the
    unit attribute as "1 / Mpc3", "Mpc-3" or (the dataset times 1e9)
    "1 / Gpc3": the mesh loads back to 1e-6 of its largest value. A
    from_file that took the dataset's numbers without their unit would
    return it wrong by h^3 = 0.31."""
    files = pytest.importorskip("simple_jax.files")
    lim, results = jax_run(RUNS[0])
    expected = np.asarray(results["n_gal_mesh"])
    assert expected.dtype == np.float32 and np.max(expected) > 0
    h3 = np.float32(lim.astropy_cosmo.h**3)
    files.save_to_file(lim.mock, results, tmp_path / "mock.h5")
    _, loaded = files.from_file(tmp_path / "mock.h5")
    assert loaded["n_gal_mesh"].dtype == np.float32  # cast back after the float64 conversion
    np.testing.assert_array_equal(loaded["n_gal_mesh"], expected)
    for unit, factor in [("1 / Mpc3", 1.0), ("Mpc-3", 1.0), ("1 / Gpc3", 1e9)]:
        with h5py.File(tmp_path / "mock.h5", "a") as f:
            f["n_gal_mesh"][...] = expected * h3 * np.float32(factor)
            f["n_gal_mesh"].attrs["unit"] = unit
        _, loaded = files.from_file(tmp_path / "mock.h5")
        assert loaded["n_gal_mesh"].dtype == np.float32
        np.testing.assert_allclose(loaded["n_gal_mesh"], expected, rtol=0, atol=1e-6 * np.max(expected), err_msg=unit)


def test_inputs_in_mpc_per_h_round_trip(tmp_path):
    """A mock made with inputs that are quantities in another mock's
    mock.Mpch (its box_size, and kmin and kmax in 1 / mock.Mpch) is saved
    and loaded: the unit named "(Mpc/h)" cannot be read from text, so such
    inputs are written in Mpc with all digits. The loaded mock has the same
    box, kmin and kmax to 1e-14."""
    files = pytest.importorskip("simple_jax.files")
    from simple_jax.simple_interface import LognormalIntensityMock
    other, _ = jax_run(RUNS[0])
    config = dict(other.input_dict, box_size=other.box_size, kmin=0.03 / other.Mpch, kmax=0.3 / other.Mpch)
    assert str(config["box_size"].unit) == "(Mpc/h)"
    lim = LognormalIntensityMock(config)
    np.testing.assert_allclose(lim.box, other.box, rtol=1e-14)
    files.save_to_file(lim.mock, {}, tmp_path / "mock.h5")
    with h5py.File(tmp_path / "mock.h5", "r") as f:
        assert "(Mpc/h)" not in f.attrs["kmin"] and f["box_size"].attrs["unit"] == "Mpc"
    loaded, _ = files.from_file(tmp_path / "mock.h5")
    np.testing.assert_allclose(loaded.box, lim.box, rtol=1e-14)
    assert loaded.kmin == pytest.approx(0.03, rel=1e-14) and loaded.kmax == pytest.approx(0.3, rel=1e-14)
    assert lim.kmin == pytest.approx(0.03, rel=1e-14)


@pytest.mark.parametrize("name", SMALL_RUNS)
def test_compiled_round_trip(name, tmp_path):
    """The compiled mocks of seeds 3 and 5 (jax.jit(simulate); for config 3
    also run_batch), each saved with its seed as examples/quickstart.py
    does, load back with that seed, the meshes and mean intensity exactly,
    in SIMPLE's units, no noise mesh without noise, and the P(k) as in
    test_round_trip."""
    files = pytest.importorskip("simple_jax.files")
    import jax
    from simple_jax.mock import IntensityMock
    config = run_config(name, tmp_path)  # writes the small mesh inputs to tmp_path
    mock = IntensityMock(config)
    runs = {"jit": [jax.jit(mock.simulate)(seed) for seed in SEEDS]}
    if name == RUNS[0] + SMALL:  # run_batch on config 3 only: it compiles in about 16 s, jit in 7 s
        batch = mock.run_batch(SEEDS)
        runs["batch"] = [{key: value[i] for key, value in batch.items()} for i in range(len(SEEDS))]
    keys = ["intensity_mesh", "n_gal_mesh", "mean_intensity"] + (["noise_mesh"] if mock.sigma_noise is not None
                                                                  else [])
    for path, mocks in runs.items():
        mocks = [{key: np.asarray(value) for key, value in results.items()} for results in mocks]
        for seed, results in zip(SEEDS, mocks):  # each mock with its seed
            files.save_to_file(mock, results, tmp_path / f"{path}_seed{seed}.h5", seed=seed)
            files.save_power_spectra(mock, results, tmp_path / f"{path}_seed{seed}_pk.h5")
        for seed, results in zip(SEEDS, mocks):
            new, loaded = files.from_file(tmp_path / f"{path}_seed{seed}.h5")
            assert new.seed_lognormal == seed, path
            assert sorted(loaded) == sorted(keys), path  # no noise mesh without noise
            for key in keys:
                np.testing.assert_array_equal(loaded[key], results[key], err_msg=f"{path} {key}")
            assert_simple_units(mock, config, results, [tmp_path / f"{path}_seed{seed}.h5"])
            assert_saved_pk(new, loaded, results, tmp_path / f"{path}_seed{seed}_pk.h5", compiled=True)


def test_partial_results_vmap(tmp_path):
    """examples/partial_run.py's compiled partial run (catalog and intensity
    mesh) under jax.vmap over seeds 3 and 5, on test_batch.py's 16^3 rsd
    mock: each mesh saved with its seed loads back with that seed, exactly,
    and is the mesh of the example's jitted function for that seed alone.
    That last check holds bit for bit only where no Poisson count flips
    between the vmap and the single-seed program (simple_jax.mock
    IntensityMock.simulate); measured: identical for seeds 3, 5 and
    2^32 - 1 on the 16^3 rsd and probabilistic mocks (simple-jax 26a47de,
    JAX 0.12.0.1, x86-64 CPU)."""
    files = pytest.importorskip("simple_jax.files")
    import jax
    from validation.tests.test_batch import small_mock
    spec = importlib.util.spec_from_file_location(
        "partial_run", os.path.join(backends.REPOSITORY_DIR, "examples", "partial_run.py"))
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    mock = small_mock("rsd")
    intensity_mesh = example.intensity_mesh_function(mock)  # jitted, seed -> mesh
    meshes, I_means = [np.asarray(x) for x in jax.vmap(intensity_mesh)(np.array(SEEDS))]
    assert np.all(np.isfinite(meshes))
    for seed, mesh in zip(SEEDS, meshes):  # each seed's mesh, as with that seed alone
        np.testing.assert_array_equal(mesh, intensity_mesh(seed)[0])
    for seed, mesh, I_mean in zip(SEEDS, meshes, I_means):
        files.save_to_file(mock, {"intensity_mesh": mesh, "mean_intensity": I_mean},
                           tmp_path / f"intensity_mesh_seed{seed}.h5", seed=seed)
    for seed, mesh, I_mean in zip(SEEDS, meshes, I_means):
        new, loaded = files.from_file(tmp_path / f"intensity_mesh_seed{seed}.h5")
        assert new.seed_lognormal == seed and sorted(loaded) == ["intensity_mesh", "mean_intensity"]
        np.testing.assert_array_equal(loaded["intensity_mesh"], mesh)
        assert loaded["mean_intensity"] == I_mean


def test_nan_is_refused(tmp_path):
    """Results with one NaN value in a mesh, the mean intensity, a catalog
    column or a P(k) are not saved: save_to_file, save_galaxy_catalog and
    save_power_spectra raise a ValueError that names the key, and write no
    file (an earlier file of the same name is left as it was). An empty k
    bin, whose mean k and P(k) are NaN, is saved as it is."""
    files = pytest.importorskip("simple_jax.files")
    lim, results = jax_run(RUNS[0])  # config 3: also a noise mesh
    old = tmp_path / "old.h5"
    files.save_to_file(lim, results, old)  # an earlier file under the same name
    files.save_power_spectra(lim, results, old)  # save_power_spectra adds to a file
    old_bytes = old.read_bytes()
    meshes = ["intensity_mesh", "noise_mesh", "n_gal_mesh", "mean_intensity"]
    catalog = ["Position", "RSD_Position", "Velocity", "cosmo_redshift", "RSD_redshift",
               "luminosity", "flux"]
    P = ["mean_intensity"] + [tracer + P for tracer in lim.tracers for P in ["_P0", "_P2"]]
    mock, catalog_file = tmp_path / "mock.h5", tmp_path / "catalog.h5"
    cases = [  # (keys, how they are saved, the new files it would write)
        (meshes, lambda bad: files.save_to_file(lim, bad, old), []),
        (meshes + catalog, lambda bad: files.save_to_file(lim, bad, mock, catalog_file), [mock, catalog_file]),
        (catalog, lambda bad: files.save_galaxy_catalog(lim, bad, catalog_file), [catalog_file]),
        (P, lambda bad: files.save_power_spectra(lim, bad, old), [])]
    for keys, save, new_files in cases:
        for key in keys:
            bad = dict(results, **{key: np.array(results[key], dtype=float)})
            bad[key].flat[0] = np.nan  # one NaN value
            with pytest.raises(ValueError, match=key):
                save(bad)
            assert not any(f.exists() for f in new_files), key
            assert old.read_bytes() == old_bytes, key

    # an empty k bin: NaN k and P(k) in the first bin, written and read back
    empty = dict(results, **{key: np.array(results[key]) for key in P[1:] + ["k"]})
    for key in P[1:] + ["k"]:
        empty[key][0] = np.nan
    files.save_power_spectra(lim, empty, tmp_path / "pk.h5")
    for tracer, saved in files.read_power_spectra(tmp_path / "pk.h5").items():
        for key, value in zip(["k", tracer + "_P0", tracer + "_P2"], saved):
            np.testing.assert_array_equal(value, empty[key], key)  # NaN where NaN


def test_compiled_overflow_is_refused(tmp_path):
    """A compiled simulate with fewer catalog rows than galaxies returns NaN maps and
    P(k) (test_batch.py::test_too_many_galaxies), which are not saved."""
    files = pytest.importorskip("simple_jax.files")
    from validation.tests.test_batch import small_mock
    mock = small_mock("rsd")  # about 56,000 galaxies
    import jax
    results = {key: np.asarray(value)
               for key, value in jax.jit(mock.simulate, static_argnums=1)(3, 1024).items()}
    assert int(results["N_galaxies"]) > 1024 and np.isnan(results["intensity_mesh"]).all()
    with pytest.raises(ValueError, match="NaN"):
        files.save_to_file(mock, results, tmp_path / "mock.h5")
    with pytest.raises(ValueError, match="NaN"):
        files.save_power_spectra(mock, results, tmp_path / "pk.h5")
    assert list(tmp_path.iterdir()) == []


def simple_python(*args):
    """Run validation.simple_files with these arguments in SIMPLE's Python
    (with none, only skip the test if SIMPLE_PYTHON is not set)."""
    if "SIMPLE_PYTHON" not in os.environ:
        pytest.skip("set SIMPLE_PYTHON to a Python with SIMPLE")
    if not args:
        return
    subprocess.run([os.environ["SIMPLE_PYTHON"], "-m", "validation.simple_files"] + [str(a) for a in args],
                   check=True, cwd=backends.REPOSITORY_DIR)


@pytest.mark.parametrize("name, compiled", [(name, False) for name in RUNS + NEW_RUNS] +
                         [(name, True) for name in CATALOG_RUNS])
def test_simple_reads_jax_file(name, compiled, tmp_path):
    files = pytest.importorskip("simple_jax.files")
    simple_python()  # skips the test without SIMPLE before the JAX run
    lim, results = jax_run(name, compiled)
    files.save_to_file(lim, results, tmp_path / "mock.h5", catalog_filename=tmp_path / "catalog.h5")
    simple_python("load", name, tmp_path / "mock.h5", tmp_path / "catalog.h5", tmp_path / "out.npz")
    simple = dict(np.load(tmp_path / "out.npz"))

    # SIMPLE gets the catalog: every column, in SIMPLE's units (positions via its
    # Mpc/h, written with 6 digits, see the module docstring), and
    for key in [key for key in files.CATALOG_KEYS if key in results]:
        assert_close(simple.pop("cat_" + key), results[key], 5e-6 if "Position" in key else 0.0, key)
    assert_simple_agrees(simple, lim, results)


@pytest.mark.parametrize("name", [name for name in SMALL_RUNS if name != NU_RUN + SMALL])
def test_simple_reads_compiled_file(name, tmp_path):
    """SIMPLE loads the file of a jax.jit(simulate) mock of seed 3 of the
    16^3 runs of test_compiled_round_trip (but the I_nu one, see NU_RUN)."""
    files = pytest.importorskip("simple_jax.files")
    simple_python()  # skips the test without SIMPLE before the JAX run
    import jax
    from simple_jax.mock import IntensityMock
    mock = IntensityMock(run_config(name, tmp_path))  # the small mesh inputs next to the mock file
    results = {key: np.asarray(value) for key, value in jax.jit(mock.simulate)(SEEDS[0]).items()}
    files.save_to_file(mock, results, tmp_path / "mock.h5", seed=SEEDS[0])
    simple_python("load", name, tmp_path / "mock.h5", "none", tmp_path / "out.npz")
    simple = dict(np.load(tmp_path / "out.npz"))
    assert simple.pop("seed_lognormal") == SEEDS[0]
    assert_simple_agrees(simple, mock, results)


def assert_simple_agrees(simple, mock, results):
    """What SIMPLE made of the loaded file (validation.simple_files load): the
    config's inputs (selection_function too), the same means and the same
    P(k) of the same meshes as the JAX results."""
    simple.pop("seed_lognormal", None)
    assert list(simple.pop("differ")) == []
    np.testing.assert_allclose(simple.pop("mean_intensity"), results["mean_intensity"], rtol=1e-7)
    n_bar = np.asarray(mock.n_bar()) * mock.astropy_cosmo.h**3  # in 1/Mpc^3, as SIMPLE's here
    np.testing.assert_allclose(simple.pop("n_gal_per_slice"), n_bar, rtol=1e-7)
    assert sorted(simple) == sorted(key for key in results if key == "k" or key[-3:] in ["_P0", "_P2"])
    for key in simple:
        assert_close(simple[key], results[key], MESH_RTOL, key)


def test_other_attributes_are_not_inputs(tmp_path):
    import warnings
    files = pytest.importorskip("simple_jax.files")
    lim, results = jax_run(RUNS[0])
    files.save_to_file(lim, results, tmp_path / "mock.h5")
    with h5py.File(tmp_path / "mock.h5", "a") as f:  # as SIMPLE's save_to_file (simple/simple.py, 25add5b)
        f.attrs.update({"space": "realspace", "voxel_volume": "512.0 Mpc3", "N_gal": 20000, "verbose": True})
        f["k_Nyquist"] = np.full(3, np.pi / 8.0)
        f["k_Nyquist"].attrs["unit"] = "1 / Mpc"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        new, loaded = files.from_file(tmp_path / "mock.h5")
    # the inputs come back, but for the keys simple-jax dropped (verbose, calc_pk_lognormal)
    dropped = pytest.importorskip("simple_jax.inputs").DROPPED_KEYS
    assert sorted(new.mock.input_dict) == sorted(key for key in lim.mock.input_dict if key not in dropped)
    assert "verbose" in lim.mock.input_dict and "space" not in new.mock.input_dict
    np.testing.assert_array_equal(loaded["intensity_mesh"], results["intensity_mesh"])


def test_loading_a_file_does_not_warn(tmp_path):
    # A file holds values that the saved mock derived next to the inputs they
    # came from, which as inputs would warn "given but not used": the min_flux
    # computed from limit_ngal (simple-jax's and SIMPLE's files), and in
    # SIMPLE's files nu_restframe = c / lambda_restframe (simple/simple.py
    # 25add5b sets self.nu_restframe for a brightness temperature; read, not
    # run; here added to a simple-jax file). Loading either must not warn.
    import warnings
    import astropy.constants as const
    files = pytest.importorskip("simple_jax.files")
    for name, extra in [("detected_limit_ngal", {}),
                        (RUNS[0], {"nu_restframe": str((const.c / (1215.67 * u.angstrom)).to(u.Hz))})]:
        lim, results = jax_run(name)
        files.save_to_file(lim, results, tmp_path / "mock.h5")
        with h5py.File(tmp_path / "mock.h5", "a") as f:
            f.attrs.update(extra)
            both = ["limit_ngal", "min_flux"] if not extra else ["lambda_restframe", "nu_restframe"]
            assert all(key in f.attrs or key in f for key in both)  # the file holds both keys
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            new, loaded = files.from_file(tmp_path / "mock.h5")
        assert new.mock.lambda_0 == pytest.approx(lim.mock.lambda_0, rel=1e-6)  # the line is still lambda_restframe's
        np.testing.assert_array_equal(loaded["intensity_mesh"], results["intensity_mesh"])
    # only those warnings are switched off: another one still comes through from_file
    with h5py.File(tmp_path / "mock.h5", "a") as f:
        f.attrs["kmax"] = 2 * f.attrs["kmax"]  # above the Nyquist frequency of the mesh
    with pytest.warns(UserWarning, match="is above the Nyquist frequency of the mesh"):
        files.from_file(tmp_path / "mock.h5")
    # the same inputs given by the user do warn
    with pytest.warns(UserWarning, match="the input 'limit_ngal' is given but not used"):
        pytest.importorskip("simple_jax.simple_interface").LognormalIntensityMock(dict(
            lim.mock.input_dict, limit_ngal=1e-4 / u.Mpc**3, min_flux=3e-17 * u.erg / u.s / u.cm**2))


@pytest.mark.parametrize("name", RUNS)
def test_jax_reads_simple_file(name, tmp_path):
    files = pytest.importorskip("simple_jax.files")
    simple_python("save", name, tmp_path / "mock.h5", tmp_path / "catalog.h5")
    new, loaded = files.from_file(tmp_path / "mock.h5", catalog_filename=tmp_path / "catalog.h5")
    lim, results = jax_run(name)
    catalog, stored = load_injection()
    stored = stored[name]

    # from_file returns the intensity mesh in units of the file's
    # mean_intensity, and the n_gal mesh in (h/Mpc)^3 (simple_jax.files); the
    # stored meshes are SIMPLE's: the physical intensity in SIMPLE's unit and
    # n_gal in 1/Mpc^3. So the loaded meshes are converted as
    # backends.in_simple_units converts a JAX run's.
    I_mean = loaded["mean_intensity"] * new.unit.to(backends.intensity_unit(run_config(name)))
    in_simple_units = dict(loaded, intensity_mesh=loaded["intensity_mesh"] * np.float32(I_mean),
                           n_gal_mesh=loaded["n_gal_mesh"] * np.float32(new.astropy_cosmo.h**3))

    # the stored meshes and catalog (SIMPLE's units have 6 digits, see the docstring)
    for key in ["intensity_mesh", "n_gal_mesh", "cosmo_redshift", "flux", "detected",
                "realspace_indices", "Position", "luminosity", "Velocity"]:
        expected = stored[key] if key in stored else catalog[key]
        assert_close(in_simple_units[key], expected, 5e-6, key)
    # the file's mean intensity is the stored one of the run: for
    # detected_limit_ngal that of the detected galaxies (validation.simple_files.stored_mock)
    np.testing.assert_allclose(I_mean, stored["mean_intensity"], rtol=5e-6, err_msg="mean_intensity")

    # the mock's inputs: those it needs to make the meshes, means and P(k);
    # they are settings of the pipeline lim.mock (simple_jax.mock.IntensityMock)
    for key in ["z_mid", "single_redshift", "RSD", "N_mesh", "mask", "S_lim", "S_lim_table",
                "S_lim_mesh", "galaxy_selection", "lambda_0", "nu_0", "brightness_temperature",
                "tophat", "sigma_noise", "tracers", "kmin", "kmax", "nkbin"]:
        # S_lim from limit_ngal depends on the luminosity function, which
        # SIMPLE saves evaluated on its own luminosities: 1.1e-8 off
        assert_same(vars(new.mock)[key], vars(lim.mock)[key], key, rtol=1e-7 if key == "S_lim" else 1e-12)
    for key in ["box", "s_par", "s_perp", "sky_R"]:  # via Mpc/h, written with 6 digits by SIMPLE
        assert_same(vars(new.mock)[key], vars(lim.mock)[key], key, rtol=5e-6)

    # and the stored P(k) from the loaded meshes
    P = new.multipoles(loaded["intensity_mesh"], loaded["n_gal_mesh"], loaded.get("noise_mesh", 0.0))
    for key in P:
        assert_close(np.asarray(P[key]), stored[key], MESH_RTOL, key)


def assert_same(a, b, key, rtol=0.0):
    """a equals b (numbers and arrays to rtol), for None, strings, numbers,
    arrays, and tuples and dictionaries of them."""
    if isinstance(b, dict):
        assert sorted(a) == sorted(b), key
        for little_key in b:
            assert_same(a[little_key], b[little_key], key, rtol)
    elif isinstance(b, tuple):
        assert len(a) == len(b), key
        for x, y in zip(a, b):
            assert_same(x, y, key, rtol)
    elif b is None or isinstance(b, (str, u.UnitBase)):
        assert a == b, key
    else:
        np.testing.assert_allclose(a, b, rtol=rtol, atol=0, err_msg=key)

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
* test_partial_results (JAX, runs in CI): a partial run's results (only the
  intensity mesh) and a seed, as examples/partial_run.py saves them,
  come back with that seed.
* test_nan_is_refused (JAX, runs in CI): results with one NaN in a mesh,
  the mean intensity, a catalog column or a P(k) make save_to_file,
  save_galaxy_catalog and save_power_spectra raise a ValueError naming the
  key, and write no file (an earlier file of that name is unchanged); an
  empty k bin (NaN k and P(k)) is saved and read back as NaN.
* test_compiled_overflow_is_refused (JAX, runs in CI): the NaN maps and
  P(k) of simulate with fewer catalog rows than galaxies are not saved.
* test_simple_reads_jax_file and test_jax_reads_simple_file: SIMPLE loads a
  file of simple_jax.files, and simple_jax.files loads a file of SIMPLE's
  save_to_file. SIMPLE runs in the Python named by SIMPLE_PYTHON
  (validation/simple_files.py); without it these are skipped, as in CI.
  SIMPLE's P(k) of the loaded JAX meshes are compared with the JAX run's
  P(k) of the same meshes, and the JAX P(k) of SIMPLE's loaded meshes with
  the stored SIMPLE P(k), to MESH_RTOL of test_injection.py: the two codes'
  FFTs and meshes differ by float32 rounding, and SIMPLE writes its units
  with 6 digits (test_save_load.py: P(k) 5.4e-6 off after its own round trip).
"""
import os
import subprocess

import astropy.units as u
import h5py
import numpy as np
import pytest

from validation import backends
from validation.simple_files import PROBABILISTIC, SCALAR_NOISE, run_config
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


def jax_run(name):
    """The JAX mock of the run and its results on the stored catalog."""
    interface = pytest.importorskip("simple_jax.simple_interface")  # skips the test if JAX is not installed
    catalog, _ = load_injection()
    config = run_config(name)
    lim = interface.LognormalIntensityMock(config)
    noise = catalog["noise_mesh"] if config.get("sigma_noise") is not None else None
    results = lim.run_from_catalog(catalog["Position"], catalog["luminosity"], noise, seed=7,
                                   velocity=catalog["Velocity"])
    return lim, {key: np.asarray(value) for key, value in results.items()}


@pytest.mark.parametrize("name", RUNS + NEW_RUNS + [NU_RUN])
def test_round_trip(name, tmp_path):
    files = pytest.importorskip("simple_jax.files")
    lim, results = jax_run(name)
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
    unit = backends.intensity_unit(run_config(name))  # SIMPLE's map unit
    unit = u.Jy / u.sr if unit == backends.I_NU_UNIT else unit  # simple-jax's I_nu maps are in Jy/sr
    map_unit = {key: unit for key in ["intensity_mesh", "noise_mesh", "mean_intensity"]}
    with h5py.File(tmp_path / "mock.h5", "r") as f, h5py.File(tmp_path / "catalog.h5", "r") as g:
        for key, unit in dict(SIMPLE_UNITS, **map_unit).items():
            for h in [f, g]:
                if key in h:
                    # the unit, and the values in it: the results' units are those of
                    # simple_jax.mock, positions in Mpc/h, so 1/h times them in Mpc
                    assert u.Unit(h[key].attrs["unit"]) == unit, key
                    factor = 1 / lim.astropy_cosmo.h if "Position" in key else 1
                    np.testing.assert_allclose(h[key][()], results[key] * factor, rtol=1e-15, err_msg=key)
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
    P = new.multipoles(loaded["intensity_mesh"], loaded["n_gal_mesh"], loaded.get("noise_mesh", 0.0))
    saved = files.read_power_spectra(tmp_path / "pk.h5")
    assert sorted(saved) == sorted(lim.tracers)
    # the unit attribute, as SIMPLE's Pk_multipoles: (Mpc/h)^3 times I^2, I or 1
    I = results["mean_intensity"] * lim.unit
    Mpch3 = (u.Mpc / lim.astropy_cosmo.h)**3
    with h5py.File(tmp_path / "pk.h5", "r") as f:
        for tracer in lim.tracers:
            expected = Mpch3 * {"intensity": I**2, "sky_subtracted_intensity": I**2, "cross": I,
                                "sky_subtracted_cross": I, "n_gal": 1}[tracer]
            for key in ["monopole", "quadrupole"]:
                written = u.Quantity(f[tracer][key].attrs["unit"])
                np.testing.assert_allclose(written.to_value(expected.unit), expected.value,
                                           rtol=1e-12, err_msg=tracer)
    for tracer in lim.tracers:
        for (key, saved_value) in zip(["k", tracer + "_P0", tracer + "_P2"], saved[tracer]):
            np.testing.assert_array_equal(saved_value, results[key], key)
            assert_close(np.asarray(P[key]), results[key], 1e-12, key)


def test_partial_results(tmp_path):
    """Results of a partial run (only the intensity mesh, no mean intensity)
    and a seed given to save_to_file, as examples/partial_run.py saves
    them: only the intensity mesh is written, and the seed instead of the inputs' one."""
    files = pytest.importorskip("simple_jax.files")
    lim, results = jax_run(RUNS[0])
    files.save_to_file(lim.mock, {"intensity_mesh": results["intensity_mesh"]}, tmp_path / "mock.h5", seed=5)
    new, loaded = files.from_file(tmp_path / "mock.h5")
    assert new.seed_lognormal == 5 and list(loaded) == ["intensity_mesh"]
    np.testing.assert_array_equal(loaded["intensity_mesh"], results["intensity_mesh"])
    with h5py.File(tmp_path / "mock.h5", "r") as f:
        assert "mean_intensity" not in f and u.Unit(f["intensity_mesh"].attrs["unit"]) == lim.unit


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
    """simulate with fewer catalog rows than galaxies returns NaN maps and
    P(k) (test_batch.py::test_too_many_galaxies), which are not saved."""
    files = pytest.importorskip("simple_jax.files")
    from validation.tests.test_batch import small_mock
    mock = small_mock("rsd")  # about 56,000 galaxies
    results = {key: np.asarray(value) for key, value in mock.simulate(3, rows=1024).items()}
    assert int(results["N_galaxies"]) > 1024 and np.isnan(results["intensity_mesh"]).all()
    with pytest.raises(ValueError, match="NaN"):
        files.save_to_file(mock, results, tmp_path / "mock.h5")
    with pytest.raises(ValueError, match="NaN"):
        files.save_power_spectra(mock, results, tmp_path / "pk.h5")
    assert list(tmp_path.iterdir()) == []


def simple_python(*args):
    """Run validation.simple_files with these arguments in SIMPLE's Python."""
    if "SIMPLE_PYTHON" not in os.environ:
        pytest.skip("set SIMPLE_PYTHON to a Python with SIMPLE")
    subprocess.run([os.environ["SIMPLE_PYTHON"], "-m", "validation.simple_files"] + [str(a) for a in args],
                   check=True, cwd=backends.REPOSITORY_DIR)


@pytest.mark.parametrize("name", RUNS + NEW_RUNS)
def test_simple_reads_jax_file(name, tmp_path):
    files = pytest.importorskip("simple_jax.files")
    lim, results = jax_run(name)
    files.save_to_file(lim, results, tmp_path / "mock.h5", catalog_filename=tmp_path / "catalog.h5")
    simple_python("load", name, tmp_path / "mock.h5", tmp_path / "catalog.h5", tmp_path / "out.npz")
    simple = dict(np.load(tmp_path / "out.npz"))

    # SIMPLE gets the config's inputs (selection_function too), the same means
    # and the same P(k) of the same meshes as the JAX run
    assert list(simple.pop("differ")) == []
    np.testing.assert_allclose(simple.pop("mean_intensity"), results["mean_intensity"], rtol=1e-7)
    n_bar = np.asarray(lim.means(results["intensity_mesh"])[1])
    np.testing.assert_allclose(simple.pop("n_gal_per_slice"), n_bar, rtol=1e-7)
    assert sorted(simple) == sorted(key for key in results if key == "k" or key[-3:] in ["_P0", "_P2"])
    for key in simple:
        assert_close(simple[key], results[key], MESH_RTOL, key)


@pytest.mark.parametrize("name", RUNS)
def test_jax_reads_simple_file(name, tmp_path):
    files = pytest.importorskip("simple_jax.files")
    simple_python("save", name, tmp_path / "mock.h5", tmp_path / "catalog.h5")
    new, loaded = files.from_file(tmp_path / "mock.h5", catalog_filename=tmp_path / "catalog.h5")
    lim, results = jax_run(name)
    catalog, stored = load_injection()
    stored = stored[name]

    # the stored meshes and catalog (SIMPLE's units have 6 digits, see the docstring)
    for key in ["intensity_mesh", "n_gal_mesh", "cosmo_redshift", "flux", "detected",
                "realspace_indices", "Position", "luminosity", "Velocity"]:
        expected = stored[key] if key in stored else catalog[key]
        assert_close(loaded[key], expected, 5e-6, key)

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

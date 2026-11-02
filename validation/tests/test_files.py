"""Tests of simple_jax.files: the JAX pipeline's inputs and results saved and
loaded in SIMPLE's file formats (SIMPLE a064a48).

The runs are injection runs of test_injection.py (references/injection.h5):
a fixed catalog of 20,000 galaxies with fixed luminosities and noise, so
nothing is drawn except the detections with a detection probability (seed 7).

* test_round_trip (JAX): what simple_jax.files writes comes back: the meshes,
  the mask, the catalog and the P(k) exactly (positions to 1e-15: their
  unit Mpc/h is read as a number times Mpc, see simple_jax.files), every
  input of the mock exactly, and so the P(k) of the loaded meshes too (to 1e-12, rounding in
  the FFT).
* test_simple_reads_jax_file and test_jax_reads_simple_file: SIMPLE loads a
  file of simple_jax.files, and simple_jax.files loads a file of SIMPLE's
  save_to_file. SIMPLE runs in the Python named by SIMPLE_PYTHON
  (validation/simple_files.py); without it these are skipped, as in CI.
  The P(k) of the loaded meshes are compared with the stored SIMPLE P(k) of
  the run, to MESH_RTOL of test_injection.py: JAX's meshes differ from
  SIMPLE's by float32 rounding, and SIMPLE writes its units with 6 digits
  (test_save_load.py: P(k) 5.4e-6 off after its own round trip).
"""
import os
import subprocess

import astropy.units as u
import numpy as np
import pytest

from validation import backends
from validation.configs import load_config
from validation.make_reference import injection_config
from validation.tests.test_injection import MESH_RTOL, assert_close, load_injection

pytestmark = pytest.mark.fast

# runs that between them write every form of input that simple_jax.files saves:
# config 3 (mask, flux-limit table, smoothing, sigma_noise mesh), a min_flux mesh
# with RSD (velocities), T_b of a line given by nu_restframe, limit_ngal, min_flux
# as a number, and a min_flux mesh with a detection probability (selection_function)
RUNS = ["realspace_paper_small_all", "detected_min_flux_mesh_rsd",
        "detected_brightness_temperature_nu", "detected_limit_ngal", "detected_min_flux_number"]
PROBABILISTIC = "detected_min_flux_mesh_probabilistic"


def run_config(name):
    """The config of a run in RUNS or PROBABILISTIC."""
    if name == PROBABILISTIC:
        selection_function = load_config("realspace_probabilistic")["selection_function"]
        return dict(injection_config("detected_min_flux_mesh"), selection_function=selection_function)
    return injection_config(name)


def jax_run(name):
    """The JAX mock of the run and its results on the stored catalog."""
    mock = pytest.importorskip("simple_jax.mock")  # skips the test if JAX is not installed
    catalog, _ = load_injection()
    config = run_config(name)
    lim = mock.LognormalIntensityMock(config)
    noise = catalog["noise_mesh"] if config.get("sigma_noise") is not None else None
    results = lim.run(catalog["Position"], catalog["luminosity"], noise, seed=7,
                      velocity=catalog["Velocity"])
    return lim, {key: np.asarray(value) for key, value in results.items()}


@pytest.mark.parametrize("name", RUNS + [PROBABILISTIC])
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
    keys += ["RSD_redshift", "RSD_indices"] if lim.RSD else []
    positions = ["Position", "RSD_Position"] if lim.RSD else ["Position"]
    assert sorted(loaded) == sorted(keys + positions)
    for key in keys:
        np.testing.assert_array_equal(loaded[key], results[key], err_msg=key)
    for key in positions:
        np.testing.assert_allclose(loaded[key], results[key], rtol=1e-15, err_msg=key)

    # every input of the mock: numbers, arrays (mask, meshes, tables) and the cosmology
    for key, value in vars(lim).items():
        if key not in ["input_dict", "astropy_cosmo"]:  # the inputs as given; the cosmology below
            assert_same(vars(new)[key], value, key)
    assert new.astropy_cosmo.is_equivalent(lim.astropy_cosmo)

    # and so the same P(k) from the loaded meshes, and the saved P(k)
    P = new.multipoles(loaded["intensity_mesh"], loaded["n_gal_mesh"], loaded.get("noise_mesh", 0.0))
    saved = files.read_power_spectra(tmp_path / "pk.h5")
    assert sorted(saved) == sorted(lim.tracers)
    for tracer in lim.tracers:
        for (key, saved_value) in zip(["k", tracer + "_P0", tracer + "_P2"], saved[tracer]):
            np.testing.assert_array_equal(saved_value, results[key], key)
            assert_close(np.asarray(P[key]), results[key], 1e-12, key)


def simple_python(*args):
    """Run validation.simple_files with these arguments in SIMPLE's Python."""
    if "SIMPLE_PYTHON" not in os.environ:
        pytest.skip("set SIMPLE_PYTHON to a Python with SIMPLE")
    subprocess.run([os.environ["SIMPLE_PYTHON"], "-m", "validation.simple_files"] + [str(a) for a in args],
                   check=True, cwd=backends.REPOSITORY_DIR)


@pytest.mark.parametrize("name", RUNS)
def test_simple_reads_jax_file(name, tmp_path):
    files = pytest.importorskip("simple_jax.files")
    lim, results = jax_run(name)
    files.save_to_file(lim, results, tmp_path / "mock.h5", catalog_filename=tmp_path / "catalog.h5")
    simple_python("load", name, tmp_path / "mock.h5", tmp_path / "catalog.h5", tmp_path / "out.npz")
    simple = dict(np.load(tmp_path / "out.npz"))
    stored = load_injection()[1][name]

    # SIMPLE gets the config's inputs, the same means and the stored P(k)
    assert list(simple.pop("differ")) == []
    np.testing.assert_allclose(simple.pop("mean_intensity"), stored["mean_intensity"], rtol=1e-7)
    n_bar = np.asarray(lim.means(results["intensity_mesh"])[1])
    np.testing.assert_allclose(simple.pop("n_gal_per_slice"), n_bar, rtol=1e-7)
    assert sorted(simple) == sorted(key for key in stored if key == "k" or key[-3:] in ["_P0", "_P2"])
    for key in simple:
        assert_close(simple[key], stored[key], MESH_RTOL, key)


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

    # the mock's inputs: those it needs to make the meshes, means and P(k)
    for key in ["z_mid", "single_redshift", "RSD", "N_mesh", "mask", "S_lim", "S_lim_table",
                "S_lim_mesh", "galaxy_selection", "lambda_0", "nu_0", "brightness_temperature",
                "tophat", "sigma_noise", "tracers", "kmin", "kmax", "nkbin"]:
        # S_lim from limit_ngal depends on the luminosity function, which
        # SIMPLE saves evaluated on its own luminosities: 1.1e-8 off
        assert_same(vars(new)[key], vars(lim)[key], key, rtol=1e-7 if key == "S_lim" else 1e-12)
    for key in ["box_size", "s_par", "s_perp", "sky_R"]:  # via Mpc/h, written with 6 digits by SIMPLE
        assert_same(vars(new)[key], vars(lim)[key], key, rtol=5e-6)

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

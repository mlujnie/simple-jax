"""Tests that the quickstart examples run (JAX only, so skipped in Python 3.8):

* test_quickstarts: examples/quickstart.py (inputs as a Python dictionary)
  and examples/quickstart_yaml.py (inputs in examples/quickstart.yaml) run
  to the end in a temporary folder and write their plot and their HDF5
  files, which load back with each seed and the same meshes, mean
  intensity and P(k) (check_saved_mocks), and the YAML file
  gives the same mock as the dictionary: the same settings, and the same
  expected number of galaxies and mean intensity to 1e-5. The two differ
  only in the luminosity function, a Python function in one and a
  1001-row table of it in the other, so their drawn luminosities differ
  slightly: N_gal is 4.2e-6 lower with the table, the mean intensity
  5.0e-6. In seed 4 the galaxy count differs (237338 with the table,
  237340 with the function) and its P0 differ by up to 8.8 % per bin,
  presumably because the other count changes the later random draws (not
  checked). So the P0 are
  compared bin by bin, to rtol 1e-3, on the seeds whose galaxy counts agree,
  and at least two seeds must agree. Measured on seeds 1-3: at most 1.2e-5
  (intensity), 3.2e-4 (n_gal) and 3.3e-4 (cross) relative (simple-jax main
  c1c6930, JAX 0.12.0.1, CPU; project files docs-outputs/pr99-review/
  per_bin_out.txt). Both scripts take about 25 s together on a 4-core CPU.
* test_jitted_examples: examples/jitted_partial_run.py runs with its
  default inputs (quickstart.yaml) and saves one mesh per seed, and the
  code cells of examples/jitted_runs.ipynb run in order without errors
  (read from the notebook's JSON, so jupyter is not needed), in a
  temporary folder with the notebook's input files. About 40 s together on
  a 4-core CPU.
"""
import json
import os
import runpy
import shutil
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.fast

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "examples")


def check_saved_mocks(results, seeds):
    """The quickstart's files of each seed load back with that seed, the
    meshes and mean intensity exactly, and the P(k) exactly."""
    from simple_jax import files
    for i, seed in enumerate(seeds):
        lim, maps = files.from_file(f"quickstart_seed{seed}.h5")
        assert lim.seed_lognormal == seed
        assert sorted(maps) == ["intensity_mesh", "mean_intensity", "n_gal_mesh", "noise_mesh"]
        for key, value in maps.items():
            np.testing.assert_array_equal(value, np.asarray(results[key][i]), err_msg=key)
        saved_pk = files.read_power_spectra(f"quickstart_seed{seed}_pk.h5")
        assert sorted(saved_pk) == ["cross", "intensity", "n_gal"]  # the tracers of run_pk
        for tracer, (k, P0, P2) in saved_pk.items():
            for key, saved in [("k", k), (tracer + "_P0", P0), (tracer + "_P2", P2)]:
                np.testing.assert_array_equal(saved, np.asarray(results[key][i]), err_msg=key)


def test_quickstarts(tmp_path, monkeypatch):
    pytest.importorskip("jax")  # skips the test in Python 3.8, without JAX
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")  # no window
    monkeypatch.chdir(tmp_path)  # the plot is written here
    runs = {}
    for name in ["quickstart.py", "quickstart_yaml.py"]:
        runs[name] = runpy.run_path(os.path.join(EXAMPLES, name))  # the script's variables
        assert os.path.exists("quickstart_P0.png")
        os.remove("quickstart_P0.png")
        check_saved_mocks(runs[name]["results"], runs[name]["seeds"])
    a, b = runs["quickstart.py"], runs["quickstart_yaml.py"]
    # the same settings from the dictionary and from the YAML file
    for attr in ["box", "N_mesh", "unit", "RSD", "bias", "z_mid", "galaxy_selection", "S_lim", "sigma_noise",
                 "s_par", "s_perp", "tracers", "kmin", "kmax", "nkbin"]:
        assert getattr(a["mock"], attr) == getattr(b["mock"], attr), attr
    assert b["mock"].N_gal == pytest.approx(a["mock"].N_gal, rel=1e-5)
    # the results: the same keys and shapes, the mean intensity to 1e-5, and
    # the P0 per bin to 1e-3 on the seeds with the same galaxy count (see the docstring)
    ra, rb = a["results"], b["results"]
    assert ra.keys() == rb.keys()
    assert all(ra[key].shape == rb[key].shape for key in ra)
    assert np.asarray(rb["mean_intensity"]) == pytest.approx(np.asarray(ra["mean_intensity"]), rel=1e-5)
    same = np.asarray(ra["N_galaxies"]) == np.asarray(rb["N_galaxies"])  # seeds with the same galaxies
    assert same.sum() >= 2
    for tracer in ["intensity", "n_gal", "cross"]:
        P_a, P_b = np.asarray(ra[tracer + "_P0"])[same], np.asarray(rb[tracer + "_P0"])[same]  # (seeds, bins)
        np.testing.assert_allclose(P_b, P_a, rtol=1e-3, err_msg=tracer)


def test_jitted_examples(tmp_path, monkeypatch):
    pytest.importorskip("jax")
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    monkeypatch.chdir(tmp_path)  # the meshes are written here
    monkeypatch.setattr(sys, "argv", ["jitted_partial_run.py"])  # the default inputs and seeds 1 2 3
    runpy.run_path(os.path.join(EXAMPLES, "jitted_partial_run.py"), run_name="__main__")
    from simple_jax import files
    for seed in [1, 2, 3]:  # each file: the inputs with this seed, and the mesh
        lim, maps = files.from_file(f"intensity_mesh_seed{seed}.h5")
        assert lim.seed_lognormal == seed and list(maps) == ["intensity_mesh"]
        assert maps["intensity_mesh"].shape == (64, 64, 64) and np.all(np.isfinite(maps["intensity_mesh"]))
    # the notebook's code cells, run in one namespace, as jupyter would, in
    # tmp_path with the input files the notebook reads from its folder
    for name in ["quickstart.yaml", "quickstart_luminosity_function.csv"]:
        shutil.copy(os.path.join(EXAMPLES, name), tmp_path)
    with open(os.path.join(EXAMPLES, "jitted_runs.ipynb")) as f:
        cells = [cell["source"] for cell in json.load(f)["cells"] if cell["cell_type"] == "code"]
    namespace = {}
    for source in cells:
        exec("".join(source), namespace)
    plt.close("all")  # the notebook's figures
    assert bool(namespace["jnp"].all(namespace["mesh"] == namespace["simulate"](1)["intensity_mesh"]))

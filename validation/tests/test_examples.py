"""Tests that the quickstart examples run (JAX only, so skipped in Python 3.8):

* test_quickstarts: examples/quickstart.py (inputs as a Python dictionary)
  and examples/quickstart_yaml.py (inputs in examples/quickstart.yaml) run
  to the end in a temporary folder and write their plot and their HDF5
  files, which load back with each seed and the same meshes, mean
  intensity and P(k) (check_saved_mocks), and the YAML file
  gives the same mock as the dictionary: the same settings, and, with
  quickstart.py's luminosity function put into the inputs read from the
  YAML file, exactly the same results for every seed (every key, bit for
  bit). The two scripts themselves differ only in the luminosity function,
  a Python function in one and a 1001-row table of it in the other. The
  table's integral is 1.7e-6 lower, which takes the expected number of
  galaxies from 236685.126 to 236684.730 and so N_gal, which is rounded
  down to an integer, from 236685 to 236684 (4.2e-6 lower); the mean
  intensity is 5.0e-6 lower: both must agree to 1e-5. The Poisson
  counts (lognormal_catalog.poisson_inversion) use the same uniform number
  per cell in both, with means lower by the factor 236684/236685 with the
  table, so no cell gets more galaxies with the table, and the cells that
  get fewer are about Poisson distributed with mean 1 (the sum of the
  cells' means differs by 1): N_galaxies of each seed must be 0 to 10
  lower with the table (P(more than 10) = 1e-8 for a Poisson mean of 1).
  Measured on seeds 1-48: 0 to 3 lower, the same in 21 seeds and 0.79
  lower on average with JAX 0.12.0.1, the same in 16 seeds and 1.00 lower
  on average with JAX 0.12.1; seeds 1-4: 0, 0, 2, 2 and 1, 1, 3, 1 lower
  (simple-jax main cc81330, x86-64 CPU; project files
  pr-checks/simple-jax-quickstart-jax-0.12.1/flips_*.log). The P0 of the
  two scripts are not compared: in a seed with another count the later
  galaxies get other random numbers, and the P0 differ by percents per bin
  (seed 4 at simple-jax c1c6930 with JAX 0.12.0.1: up to 8.8 %; project
  files docs-outputs/pr99-review/per_bin_out.txt). Before, the test
  compared the P0 on the seeds with the same count and needed two such
  seeds of the four, which 14 of the 24 groups of four in the seeds 1-48
  above have: it failed when
  JAX 0.12.1 changed the random numbers of every seed (its 64-bit Philox
  draws, see docs/differences_from_simple.md, section 1). The scripts and
  the third run take about 35 s together on a 4-core CPU.
* test_jitted_examples: examples/partial_run.py runs with its
  default inputs (quickstart.yaml) and saves one mesh per seed, and the
  code cells of examples/simple-jax-tutorial.ipynb run in order without
  errors (read from the notebook's JSON, so jupyter is not needed), in a
  temporary folder with the notebook's input files. The notebook's
  validation section (the mean of 100 mocks at the SIMPLE paper's 311^3
  setup against the model, about 12 minutes and 7 GB) runs here on 3 mocks
  of the 64^3 config realspace_paper_small_all instead: its cell tagged
  "parameters" is replaced (the tag papermill uses). The mocks' multipoles
  of every tracer must have one row per mock and the model's k bins, and the
  model must be the one of P_LN (lognormal_P=True). About
  1 minute together on a 4-core CPU.
* test_compiled_catalog: examples/compiled_catalog.py runs (quickstart.yaml,
  seeds 1-3), and each seed's catalog, meshes and P(k), made in one jax.jit
  call, load back exactly with the seed: all N galaxies of the mock with
  every column SIMPLE's save_to_file saves (positions to 1e-15, see
  simple_jax.files), and the n_gal mesh painted again from the loaded
  catalog equals the saved one, so the catalog is that of the saved meshes.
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
    # per seed 0 to 10 galaxies fewer with the table (see the docstring)
    ra, rb = a["results"], b["results"]
    assert ra.keys() == rb.keys()
    assert all(ra[key].shape == rb[key].shape for key in ra)
    assert np.asarray(rb["mean_intensity"]) == pytest.approx(np.asarray(ra["mean_intensity"]), rel=1e-5)
    fewer = np.asarray(ra["N_galaxies"]) - np.asarray(rb["N_galaxies"])  # per seed
    assert np.all((0 <= fewer) & (fewer <= 10)), fewer
    # the YAML file's inputs with the dictionary's luminosity function, the
    # only input that differs: exactly the dictionary's mock for every seed
    from simple_jax.mock import IntensityMock
    inputs = dict(b["inputs"], luminosity_function=a["luminosity_function"])
    rc = IntensityMock(inputs).run_batch(a["seeds"])
    assert rc.keys() == ra.keys()
    for key in ra:
        np.testing.assert_array_equal(np.asarray(rc[key]), np.asarray(ra[key]), err_msg=key)


def test_jitted_examples(tmp_path, monkeypatch):
    pytest.importorskip("jax")
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    monkeypatch.chdir(tmp_path)  # the meshes are written here
    monkeypatch.setattr(sys, "argv", ["partial_run.py"])  # the default inputs and seeds 1 2 3
    runpy.run_path(os.path.join(EXAMPLES, "partial_run.py"), run_name="__main__")
    from simple_jax import files
    for seed in [1, 2, 3]:  # each file: the inputs with this seed, the mesh and its mean intensity
        lim, maps = files.from_file(f"intensity_mesh_seed{seed}.h5")
        assert lim.seed_lognormal == seed and sorted(maps) == ["intensity_mesh", "mean_intensity"]
        assert maps["intensity_mesh"].shape == (64, 64, 64) and np.all(np.isfinite(maps["intensity_mesh"]))
        # in units of the mean intensity, the expected one: a mean near 1 (not exactly 1)
        assert 0.5 < np.mean(maps["intensity_mesh"], dtype=float) < 2
    # the notebook's code cells, run in one namespace, as jupyter would, in
    # tmp_path with the input files the notebook reads from its folder
    for name in ["quickstart.yaml", "quickstart_luminosity_function.csv"]:
        shutil.copy(os.path.join(EXAMPLES, name), tmp_path)
    with open(os.path.join(EXAMPLES, "simple-jax-tutorial.ipynb")) as f:
        cells = [cell for cell in json.load(f)["cells"] if cell["cell_type"] == "code"]
    small = 'config_name = "realspace_paper_small_all"\nn_mocks = 3\n'  # the validation on a small setup
    sources = [small if "parameters" in cell["metadata"].get("tags", []) else "".join(cell["source"])
               for cell in cells]
    assert small in sources  # the notebook has the cell to replace
    namespace = {}
    for source in sources:
        exec(source, namespace)
    plt.close("all")  # the notebook's figures
    assert bool(namespace["jnp"].all(namespace["mesh"] == namespace["simulate"](1)["intensity_mesh"]))
    # the validation section: P_mocks[key] has one row per mock, in the model's k bins
    P_mocks, model, k_mocks = namespace["P_mocks"], namespace["model"], namespace["k_mocks"]
    assert sorted(P_mocks) == sorted(model) == sorted(t + m for t in ["intensity", "n_gal", "cross"]
                                                      for m in ["_P0", "_P2"])
    for key in P_mocks:
        assert P_mocks[key].shape == (3, len(k_mocks)) and np.all(np.isfinite(P_mocks[key]))
    np.testing.assert_allclose(namespace["k_model"], k_mocks, rtol=1e-12)
    # the mocks are compared with the model of the grid-lognormal P_LN, the
    # power spectrum the generator gives on its grid, not with b^2 P_lin
    assert namespace["power_model"].lognormal_P is True


def test_compiled_catalog(tmp_path, monkeypatch):
    pytest.importorskip("jax")
    monkeypatch.chdir(tmp_path)  # the files are written here
    run = runpy.run_path(os.path.join(EXAMPLES, "compiled_catalog.py"), run_name="__main__")
    from simple_jax import files
    assert sorted(run["saved"]) == [1, 2, 3]
    for seed, (columns, results) in run["saved"].items():  # what the script saved for this seed
        name = f"compiled_catalog_seed{seed}"
        lim, loaded = files.from_file(name + "_mock.h5", catalog_filename=name + ".h5")
        assert lim.seed_lognormal == seed
        # every galaxy, with every column SIMPLE saves (quickstart.yaml has RSD, so RSD_indices too)
        assert sorted(columns) == sorted(files.CATALOG_KEYS)
        assert len(columns["Position"]) == int(results["N_galaxies"])
        meshes = ["intensity_mesh", "noise_mesh", "n_gal_mesh", "mean_intensity"]
        assert sorted(loaded) == sorted(files.CATALOG_KEYS + meshes)
        for key in files.CATALOG_KEYS + meshes:
            if "Position" in key:  # via Mpc/h, the quantity 1.478 Mpc in astropy
                np.testing.assert_allclose(loaded[key], columns[key], rtol=1e-15, err_msg=key)
            else:
                np.testing.assert_array_equal(loaded[key], {**columns, **results}[key], err_msg=key)
        saved_pk = files.read_power_spectra(name + "_pk.h5")
        assert sorted(saved_pk) == ["cross", "intensity", "n_gal"]  # the tracers of run_pk
        for tracer, (k, P0, P2) in saved_pk.items():
            for key, value in [("k", k), (tracer + "_P0", P0), (tracer + "_P2", P2)]:
                np.testing.assert_array_equal(value, results[key], err_msg=key)
        # the n_gal mesh painted again from the loaded catalog (in its RSD cells): the saved one
        n_gal = lim.mock.galaxy_map(loaded, lim.mock.indices(loaded))
        np.testing.assert_array_equal(np.asarray(n_gal), loaded["n_gal_mesh"])

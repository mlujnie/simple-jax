"""Tests that the quickstart examples run (JAX only, so skipped in Python 3.8):

* test_quickstarts: examples/quickstart.py (inputs as a Python dictionary)
  and examples/quickstart_yaml.py (inputs in examples/quickstart.yaml) run
  to the end in a temporary folder and write their plot, and the YAML file
  gives the same mock as the dictionary: the same settings, and the same
  expected number of galaxies and mean intensity to 1e-5. The two differ
  only in the luminosity function, a Python function in one and a
  1001-row table of it in the other, so their drawn luminosities differ
  slightly: N_gal is 4.2e-6 lower with the table, the mean intensity
  5.0e-6, and P0 of seeds 1-4 differs by at most 0.9 % of the tracer's
  largest P0 (simple-jax main c1c6930, JAX 0.12.0.1, CPU; project files
  docs-outputs/quickstart-test/). The P0 are compared to 3 %.
  Both scripts take about 25 s together on a 4-core CPU.
"""
import os
import runpy

import numpy as np
import pytest

pytestmark = pytest.mark.fast

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "examples")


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
    a, b = runs["quickstart.py"], runs["quickstart_yaml.py"]
    # the same settings from the dictionary and from the YAML file
    for attr in ["box", "N_mesh", "unit", "RSD", "bias", "z_mid", "galaxy_selection", "S_lim", "sigma_noise",
                 "s_par", "s_perp", "tracers", "kmin", "kmax", "nkbin"]:
        assert getattr(a["mock"], attr) == getattr(b["mock"], attr), attr
    assert b["mock"].N_gal == pytest.approx(a["mock"].N_gal, rel=1e-5)
    # the results: the same keys and shapes, means to 1e-5 and P0 to 3 % (see the docstring)
    ra, rb = a["results"], b["results"]
    assert ra.keys() == rb.keys()
    assert all(ra[key].shape == rb[key].shape for key in ra)
    assert np.asarray(rb["mean_intensity"]) == pytest.approx(np.asarray(ra["mean_intensity"]), rel=1e-5)
    for tracer in ["intensity", "n_gal", "cross"]:
        P_a, P_b = np.asarray(ra[tracer + "_P0"]), np.asarray(rb[tracer + "_P0"])
        assert np.max(np.abs(P_a - P_b)) < 0.03 * np.max(np.abs(P_a)), tracer

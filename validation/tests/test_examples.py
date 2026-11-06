"""Tests that the quickstart examples run (JAX only, so skipped in Python 3.8):

* test_quickstarts: examples/quickstart.py (inputs as a Python dictionary)
  and examples/quickstart_yaml.py (inputs in examples/quickstart.yaml) run
  to the end in a temporary folder and write their plot, and the YAML file
  gives the same mock as the dictionary: the same settings, and the same
  expected number of galaxies and mean intensity to 1e-5. The two differ
  only in the luminosity function, a Python function in one and a
  1001-row table of it in the other, so their drawn luminosities differ
  slightly: N_gal is 4.2e-6 lower with the table, the mean intensity
  5.0e-6, and seed 4 makes 2 fewer galaxies (237338 of 237340). So the P0
  are compared bin by bin: in each k bin, the means over the four seeds
  of the two runs must differ by less than 3 standard errors of the mean
  (the scatter of the four seeds divided by 2). Measured: at most 0.88
  (intensity), 1.29 (n_gal) and 2.02 (cross) standard errors; per bin and
  seed the P0 differ by up to 8.8 % in the cross P0 near k_N, where it is
  150 times below its peak (simple-jax main c1c6930, JAX 0.12.0.1, CPU;
  project files docs-outputs/quickstart-test/). Both scripts take about
  25 s together on a 4-core CPU.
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
    # the results: the same keys and shapes, the mean intensity to 1e-5 and the
    # P0 to 3 standard errors of the four-seed mean in each bin (see the docstring)
    ra, rb = a["results"], b["results"]
    assert ra.keys() == rb.keys()
    assert all(ra[key].shape == rb[key].shape for key in ra)
    assert np.asarray(rb["mean_intensity"]) == pytest.approx(np.asarray(ra["mean_intensity"]), rel=1e-5)
    for tracer in ["intensity", "n_gal", "cross"]:
        P_a, P_b = np.asarray(ra[tracer + "_P0"]), np.asarray(rb[tracer + "_P0"])  # (seeds, bins)
        standard_error = P_a.std(axis=0, ddof=1) / np.sqrt(len(P_a))
        assert np.all(np.abs(P_a.mean(axis=0) - P_b.mean(axis=0)) < 3 * standard_error), tracer

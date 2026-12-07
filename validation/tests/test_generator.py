"""Tests of the whole lognormal generator: the catalog P(k) of the generator
chosen with --generator, the JAX generator fed into the current SIMPLE and
either generator fed into the JAX pipeline ("backend mixing",
validation/backends.py).

Catalog P(k), real space: the real-space configs of test_realspace.py test
the catalog's P(k) against the grid-lognormal expectation + 1/n_bar, for any
generator; config 1 (realspace_unsmoothed) is the unsmoothed catalog P(k).
Run them with the JAX generator inside SIMPLE as

    SIMPLE_JAX_PYTHON=/path/to/recent/python pytest -m statistical --generator=jax

in the Python 3.8 environment of SIMPLE, where SIMPLE_JAX_PYTHON is a Python
in which simple-jax and JAX are installed.

Catalog P(k), redshift space: generator_only (config 1's geometry with RSD,
galaxy map only) has no expectation, so its n_gal monopole and quadrupole
are compared with the stored ensemble of lognormal_galaxies
(references/generator_only.h5, seeds.REFERENCE), with the two-sample forms of
Hotelling's T^2, the per-bin and the amplitude test (validation/stats.py),
in the 18 bins below half the Nyquist frequency, as tests/test_rsd.py does.
The JAX velocities are 0 at the Nyquist index of each axis while the C++
code keeps a Nyquist part (simple_jax.lognormal_field.wavevectors); for
config 1's grid this changes P2 by at most 7.7% of its scatter per
realization, with a mean difference consistent with 0 over 20 seeds
(/mnt/project-files/velocities/review/nyquist_pk.py, reviewer of simple-jax #39).

The fast tests check the JAX generator chain (backends.jax_catalog) and the
jitted positions; with SIMPLE and SIMPLE_JAX_PYTHON, one realization of
the JAX generator inside SIMPLE against the C++ P_G table and n_bar V; and,
with JAX, one realization of rsd_full through the JAX pipeline from a seed
(the C++ generator only with SIMPLE_PYTHON, a Python with SIMPLE), against
what does not depend on the seed in SIMPLE's stored ensemble.
"""
import os

import numpy as np
import pytest

from validation import backends, stats
from validation.configs import load_config
from validation.ensemble import load_reference

CONFIG = "generator_only"


@pytest.mark.statistical
@pytest.mark.parametrize("multipole", [0, 2])
def test_multipole_vs_reference(check, multipole):
    reference = load_reference(CONFIG)
    key = f"n_gal_P{multipole}"
    # the bins below half the Nyquist frequency, pi n / L / 2
    n, L = load_config(CONFIG)["N_mesh"][0], reference["box_size"][0][0]
    low_k = reference["k"][0] < np.pi * n / L / 2

    def test(ens):
        X, Y = ens[key][:, low_k], reference[key][:, low_k]
        return {"Hotelling": stats.hotelling(X, Y)[1], "per bin": stats.per_bin(X, Y)[1],
                "amplitude": stats.amplitude(X, Y)[2]}
    check(CONFIG, test)


def small_catalog(seed, f_file=None):
    """backends.jax_catalog on a 16 x 9 x 11 grid of 8 Mpc/h cells with
    config 1's P(k), bias and f(k), and 20000 galaxies. aH = 103.19 km/s/(Mpc/h)
    is a fixed number of this test: SIMPLE 25add5b's value for config 1,
    100 sqrt(Om0 (1 + z)^3 + Ode0) / (1 + z) at z = 2.2245 with Om0 = 0.30966.
    (simple-jax itself gives the generator H(z) / h / (1 + z) of the cosmology,
    103.45; the tests that use small_catalog do not depend on which.)"""
    config = load_config(CONFIG)
    return backends.jax_catalog(config["input_pk_filename"], config["bias"], [128.0, 72.0, 88.0], 16,
                                20000, seed, f_file, 103.19)


@pytest.mark.fast
def test_jax_catalog():
    pytest.importorskip("simple_jax.lognormal_catalog")  # needs jax
    config = load_config(CONFIG)
    box, x, v, (k_G, P_G) = small_catalog(1, config["f_growth_filename"])
    np.testing.assert_array_equal(box, [128.0, 72.0, 88.0])
    # the number of galaxies is Poisson around N_gal (5 sigma), all in the box
    assert abs(len(x) - 20000) < 5 * np.sqrt(20000)
    assert x.dtype == v.dtype == np.float32 and np.all((x >= 0) & (x <= box))
    assert np.all(np.std(v, axis=0) > 50)  # km/s; velocities from f(k)
    # without f(k) the velocities are 0; the same seed gives the same catalog,
    # also for seeds whose SIMPLE mode seeds coincide (42 and 501, seeds.py)
    x0, v0 = small_catalog(1)[1:3]
    np.testing.assert_array_equal(x0, x)
    assert not np.any(v0)
    assert not np.array_equal(small_catalog(42)[1][:100], small_catalog(501)[1][:100])


@pytest.mark.fast
def test_padded_positions():
    # jit needs a fixed number of rows; the first N rows must not depend on it
    lc = pytest.importorskip("simple_jax.lognormal_catalog")
    import jax
    key = jax.random.key(3, impl="philox4x32")  # the generator of simple_jax.catalog.stage_key
    N_cell = lc.counts(key, np.zeros((4, 5, 6)), 1000)
    N = int(N_cell.sum())
    x, flat = lc.positions(key, N_cell, 2.0)
    assert len(x) == len(flat) == N
    for size in [N, N + 1, 4 * N]:
        x_size, flat_size = lc.padded_positions(key, N_cell, 2.0, size)
        np.testing.assert_array_equal(x_size[:N], x)
        np.testing.assert_array_equal(flat_size[:N], flat)


@pytest.mark.fast
def test_jax_generator_in_simple():
    # one realization of the JAX generator inside SIMPLE (backend mixing)
    pytest.importorskip("simple.simple")
    if "SIMPLE_JAX_PYTHON" not in os.environ:
        pytest.skip("set SIMPLE_JAX_PYTHON to a Python with simple-jax and JAX")
    config = load_config(CONFIG)
    result = backends.run(config, 1, "reference", "jax")
    reference = load_reference(CONFIG)
    # the JAX P_G table (FFTLog) and the C++ one (intdeo) differ by up to
    # ~1e-3 on the grid's k range, from k_F to sqrt(3) k_N (simple_jax.gaussian_power)
    L, n = result["box_size"][0], config["N_mesh"][0]
    on_grid = (result["k_G"] > 0.9 * 2 * np.pi / L) & (result["k_G"] < 1.1 * np.sqrt(3) * np.pi * n / L)
    P_cpp = np.interp(result["k_G"][on_grid], reference["k_G"], reference["P_G"])  # the same k
    assert np.max(np.abs(result["P_G"][on_grid] / P_cpp - 1)) < 2e-3
    # SIMPLE's catalog has N_gal ~ Poisson(n_bar V), and every galaxy is in the map
    assert abs(result["N_gal"] - result["N_exp"]) < 5 * np.sqrt(result["N_exp"])
    assert result["n_gal_per_slice"].sum() == result["N_gal"]


@pytest.mark.fast
@pytest.mark.parametrize("generator", backends.GENERATORS)
def test_jax_pipeline_from_a_seed(generator):
    # one realization of rsd_full through the JAX pipeline (simple_jax.mock),
    # with the catalog of either generator
    pytest.importorskip("simple_jax.mock")  # skips the test if JAX is not installed
    if generator == "cpp" and "SIMPLE_PYTHON" not in os.environ:
        pytest.skip("set SIMPLE_PYTHON to a Python with SIMPLE for the C++ generator")
    result = backends.run(load_config("rsd_full"), 1, "jax", generator)
    reference = load_reference("rsd_full")
    assert sorted(result) == sorted(reference)  # the results of SIMPLE's run()
    # n_bar V (on 10^5 luminosities, as SIMPLE), the mean intensity (see
    # test_injection.py for 1e-7) and the bins' mean |k| (float32 in SIMPLE)
    # do not depend on the seed
    np.testing.assert_allclose(result["N_exp"], reference["N_exp"][0], rtol=1e-12)
    np.testing.assert_allclose(result["mean_intensity"], reference["mean_intensity"][0], rtol=1e-7)
    np.testing.assert_allclose(result["k"], reference["k"][0], rtol=1e-6)
    assert abs(result["N_gal"] - result["N_exp"]) < 5 * np.sqrt(result["N_exp"])
    # the C++ code gets the same inputs from SIMPLE as for the reference, so
    # its P_G table is the stored one
    if generator == "cpp":
        np.testing.assert_allclose(result["P_G"], reference["P_G"], rtol=1e-12)

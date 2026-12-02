"""Tests of step P15a: the galaxy arrays are padded, so that a new number of
galaxies N (a new seed) compiles nothing again (simple_jax.catalog.padded_size,
simple_jax.mock.IntensityMock.padded).

* test_padded_size: N rounded up to a multiple of 2^(k - 4), for
  2^k <= N < 2^(k + 1): at least N rows, fewer than N / 16 more, and 16
  sizes for all N above 2^k up to 2^(k + 1).
* test_padding_changes_nothing: on the injection runs of test_files.py (a
  fixed catalog of 20,000 galaxies with fixed luminosities and noise; seed 7
  for the detections with a detection probability), run_from_catalog, which
  pads, gives exactly the catalog of the pure step catalog() on the
  unpadded columns and the meshes painted from it.
* test_draws_keep_their_first_rows: the luminosity draw of n rows gives the
  first n rows of a draw of padded_size(n) rows, which assign_luminosity and
  run_from_catalog rely on (jax.random with philox4x32 keys,
  simple_jax.catalog.stage_key; the detection draw is covered by
  test_padding_changes_nothing's run with a detection probability).
* test_no_compilation_for_new_N: run_from_catalog, and SIMPLE's step
  methods as run() calls them, on 19,999 galaxies of that catalog after
  20,000 compile nothing (both pad to 20,480 rows). The compilations are
  counted with jax.monitoring's compile-time events.
"""
import numpy as np
import pytest

from validation.simple_files import run_config
from validation.tests.test_files import NEW_RUNS, RUNS
from validation.tests.test_injection import load_injection

pytestmark = pytest.mark.fast


def test_padded_size():
    catalog = pytest.importorskip("simple_jax.catalog")
    assert [catalog.padded_size(N) for N in range(36)] == list(range(33)) + [34, 34, 36]
    for k in [5, 10, 21]:
        N = np.arange(2**k + 1, 2**(k + 1) + 1)
        size = np.array([catalog.padded_size(n) for n in N])
        assert np.all(size >= N) and np.all(size - N < N / 16)
        assert len(np.unique(size)) == 16


def run(lim, catalog, n):
    """run_from_catalog on the first n galaxies of the stored catalog."""
    noise = catalog["noise_mesh"] if lim.sigma_noise is not None else None
    return lim.run_from_catalog(catalog["Position"][:n], catalog["luminosity"][:n], noise, seed=7,
                                velocity=catalog["Velocity"][:n])


@pytest.mark.parametrize("name", RUNS + NEW_RUNS)
def test_padding_changes_nothing(name):
    mock = pytest.importorskip("simple_jax.mock")
    catalog, _ = load_injection()
    lim = mock.IntensityMock(run_config(name))
    results = run(lim, catalog, None)
    # the pure steps on the 20,000 rows, without padding
    cat = lim.catalog(catalog["Position"], catalog["luminosity"], catalog["Velocity"], seed=7)
    assert set(cat) <= set(results)
    for key in cat:
        np.testing.assert_array_equal(results[key], cat[key], err_msg=key)
    I, I_mean = lim.intensity_map(cat, lim.indices(cat))
    np.testing.assert_array_equal(results["intensity_mesh"], I)
    np.testing.assert_array_equal(results["mean_intensity"], I_mean)
    np.testing.assert_array_equal(results["n_gal_mesh"], lim.galaxy_map(cat, lim.indices(cat)))


def test_draws_keep_their_first_rows():
    mock = pytest.importorskip("simple_jax.mock")
    from simple_jax import catalog as jax_catalog

    lim = mock.IntensityMock(run_config("realspace_paper_small_all"))
    for n in [20000, 19999]:
        np.testing.assert_array_equal(lim.luminosities(7, n),
                                      lim.luminosities(7, jax_catalog.padded_size(n))[:n])


def steps(lim, catalog, n):
    """SIMPLE's step methods, as run() calls them, on the first n galaxies of the stored catalog."""
    lim.cat = lim.quantities({key: catalog[key][:n] for key in ["Position", "Velocity"]})
    lim.assign_redshift_along_axis(single=lim.single_redshift)
    lim.assign_luminosity()
    lim.assign_flux()
    lim.get_galaxy_indices("Position", "realspace_indices")
    if lim.RSD:
        lim.get_galaxy_indices("RSD_Position", "RSD_indices")
    lim.apply_selection_function()
    lim.paint_intensity_mesh()
    lim.paint_galaxy_mesh()


@pytest.mark.parametrize("path", [run, steps])
def test_no_compilation_for_new_N(path):
    pytest.importorskip("simple_jax.mock")
    import jax
    from jax import monitoring
    from simple_jax import catalog as jax_catalog
    from simple_jax.simple_interface import LognormalIntensityMock

    compilations = []

    def listener(event, duration, **kwargs):
        if "compile" in event:
            compilations.append(event)

    catalog, _ = load_injection()
    assert jax_catalog.padded_size(20000) == jax_catalog.padded_size(19999) == 20480
    # RSD and a mesh; seed_lognormal for the step methods' luminosity draw
    lim = LognormalIntensityMock(dict(run_config("detected_min_flux_mesh_rsd"), seed_lognormal=7))
    monitoring.register_event_duration_secs_listener(listener)
    try:
        path(lim, catalog, 20000)
        jax.jit(lambda x: x + 1)(np.arange(3))  # a new function compiles, so the events are counted
        assert compilations
        compilations.clear()
        path(lim, catalog, 19999)
        assert compilations == []
    finally:  # the listener would otherwise stay for the rest of the session
        monitoring.unregister_event_duration_listener(listener)

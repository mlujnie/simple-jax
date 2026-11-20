"""Tests of step P15: one mock as a pure function of the seed
(simple_jax.mock.IntensityMock.simulate), batched with jax.vmap
(run_batch). JAX only; on small versions of two configs (16^3 cells in a
128 Mpc/h box, about 56,000 galaxies, no mask):

* rsd: rsd_full (RSD, min_flux as a table of z, all galaxies in the
  intensity map, detected ones in the galaxy map, smoothing) with a noise
  sigma given as a number instead of its 64^3 mesh;
* probabilistic: realspace_probabilistic (detection probability p(r) on a
  min_flux mesh, here a random 16^3 mesh instead of the 64^3 one), with the
  same noise.

Both with the default k bins (fundamental-mode wide, from half of it up to k_N).

* test_simulate_is_run_from_catalog: simulate(seed) gives exactly the maps
  and P(k) of run_from_catalog on run_lognormal_simulation's catalog for
  that seed, the path that the statistical tests check (backends.run_jax),
  and its N_galaxies is that catalog's length.
* test_run_batch_is_simulate: run_batch([3, 2^32 - 1]) gives the meshes of
  simulate(3) and simulate(2^32 - 1) exactly, and their P0 and P2 to 1e-6 of the
  tracer's largest |P0| (jit and vmap may sum the FFTs and bins of the
  float32 meshes in another order: at most 5.0e-7 measured, ten configs at
  64^3, seed 1, PR P15), a second batch of new seeds compiles nothing, and
  a copy of the mock (copy.deepcopy) does not take the compiled batch along.
  mean_intensity is compared to 1e-12 of itself: it is a float64 number
  (in rsd the integral of the luminosity function, the same for every seed;
  in probabilistic the mean of the float32 intensity mesh, which is compared
  exactly), and the program compiled by jit and vmap may round or sum it
  differently from simulate, which runs op by op (rsd: 6 ulp = 9.0e-16
  apart on an arm64 Mac with Python 3.13, CPU; identical on x86-64 Linux;
  the cause is inferred, it was not reproduced on arm64).
* test_too_many_galaxies: with fewer catalog rows than galaxies,
  run_lognormal_simulation draws again with rows for all galaxies (the same
  catalog as with enough rows), simulate op by op raises a ValueError
  that gives the rows the seed needs (and runs with them, and with exactly
  as many rows as galaxies, but not with one fewer; fix plan PR 6d, audit
  finding M19: before, it returned NaN maps and P(k)), simulate under
  jax.jit and under jax.vmap gives NaN maps and P(k), and run_batch runs
  again with enough rows (the maps of run_from_catalog, as in
  test_run_batch_is_simulate).
* test_steps_under_one_jit: draw_catalog, luminosities, catalog and
  intensity_map chained under one jax.jit (examples/partial_run.py)
  give exactly simulate's intensity_mesh for the same seed.
The compiled path (test plan "Compiled path", B1-B4; PR B), on the 16^3
versions (validation.simple_files.small_config: 128 Mpc/h box, the mask,
min_flux and sigma_noise meshes every 4th cell, k bins one k_f wide with
edges at (m + 1/2) k_f) of the ten configs of the statistical tests, seeds
3 and 2^32 - 1 (compiled_runs: run_batch(SEEDS) and jax.jit(simulate)(3),
computed once per session):

* test_compiled_is_op_by_op (B1, B2): the compiled mocks are simulate's op
  by op for the same seed, as assert_op_by_op checks: the same N_galaxies,
  the meshes and k exactly, P0 and P2 to 1e-6 of the tracer's largest |P0|
  and mean_intensity to 1e-12 (assert_close). Measured (simple-jax f551cba,
  JAX 0.12.0.1, Python 3.12, 4-core x86-64 CPU; project files
  jitted-suite/pr-b/): N_galaxies equal, meshes and k identical, P(k) at
  most 3.1e-7 (realspace_paper_small_undetected), mean_intensity at most
  2.2e-16. A different mock is allowed only if a Poisson count changed
  under compiling: the flip audit (validation/flips.py) must explain every
  changed count, and the compiled results must be those of
  simulate op by op with the audit's compiled counts (simulate_with_counts),
  which ties the compiled program's catalog to the audit's counts. On
  x86-64 no count changed here, so the audit was not needed.
  test_batch_inputs.py runs the same on the input forms and the open
  w0waCDM mock (statistical tier).
* test_op_by_op_or_explained_flip: assert_op_by_op accepts a changed count
  only as described (with the audit replaced by one that reports it, since
  no count changes on x86-64).
* test_jit_simulate_compiles_once (B2): jax.jit(simulate) compiles nothing
  for a new seed (2^32 - 1 after 3).
* test_batch_seeds (B3, rsd_full): the same call twice gives the same bits;
  a seed's mock does not depend on its place in the batch or on the batch
  size (as assert_same_mock; measured: reversed order bit for bit, batch of
  one P(k) 1.2e-16 apart); the two seeds give different catalogs; the keys
  of the seven random stages, made under jax.vmap, are each seed's op-by-op
  keys and all differ.
* test_compiled_outputs (B4): the keys, shapes and dtypes of the results of
  run_batch and jax.jit(simulate) are those docs/outputs.md lists, with and
  without a noise mesh (rsd_full, realspace_unsmoothed).
* test_compiled_ffts_are_float32 (B4): every FFT in the StableHLO of the
  whole jax.jit(simulate), generator included, is complex<f32> (rsd_full),
  as test_float32.py checks for the mesh steps.
* test_lim_runs_the_pipeline (B4): lim.simulate and lim.run_batch of
  SIMPLE's interface are the pipeline's methods.
"""
import copy
import functools
import importlib.util
import os
import re
import tempfile
import warnings

import numpy as np
import pytest

from validation import flips, simple_input_forms as forms
from validation.configs import load_config
from validation.simple_files import small_config
from validation.tests import test_cosmology, test_realspace

pytestmark = pytest.mark.fast

SMALL = {"box_size": "np.array([128, 128, 128]) * u.Mpc / cosmo.h", "N_mesh": [16, 16, 16],
         "obs_mask": None, "sigma_noise": "4.25e-12 * u.erg / u.s / u.cm**2 / u.sr / u.AA",
         "kmin": None, "kmax": None, "nkbin": None}  # the default k bins


def small_mock(name, simple_interface=False):
    """The small version of config `name` (see the module docstring): the
    pipeline (simple_jax.mock.IntensityMock), or SIMPLE's class
    (simple_interface.LognormalIntensityMock) for its generator's catalog."""
    mock = pytest.importorskip("simple_jax.mock")  # skips the test if JAX is not installed
    from simple_jax.simple_interface import LognormalIntensityMock
    import astropy.units as u
    config = dict(load_config({"rsd": "rsd_full", "probabilistic": "realspace_probabilistic"}[name]), **SMALL)
    if name == "probabilistic":  # S_lim from 1e-17 to 3e-17 erg/s/cm^2, a random mesh
        S_lim = np.random.default_rng(0).uniform(1e-17, 3e-17, SMALL["N_mesh"])
        config["min_flux"] = S_lim * u.erg / u.s / u.cm**2
    return LognormalIntensityMock(config) if simple_interface else mock.IntensityMock(config)


def assert_close(results, reference, rtol=0.0):
    """The maps and P(k) of `results` equal those of `reference`: P0 and P2
    to rtol of the tracer's largest |P0|, and, if rtol > 0 (a batch against
    one seed), mean_intensity to 1e-12 of itself (see the module docstring);
    the meshes and k exactly."""
    for key, value in results.items():
        if key != "N_galaxies":
            tracer = key.rsplit("_P", 1)[0]
            tol = rtol * np.nanmax(np.abs(reference[tracer + "_P0"])) if "_P" in key else 0.0
            rel = 1e-12 if key == "mean_intensity" and rtol > 0 else 0.0
            np.testing.assert_allclose(value, reference[key], rtol=rel, atol=tol, err_msg=key)


@pytest.mark.parametrize("name", ["rsd", "probabilistic"])
def test_simulate_is_run_from_catalog(name):
    lim = small_mock(name, simple_interface=True)
    with tempfile.TemporaryDirectory() as out_dir:  # for the generator's table files
        lim.out_dir, lim.seed_lognormal = out_dir, 3
        lim.run_lognormal_simulation()
    x, v = (lim.cat[key].value for key in ["Position", "Velocity"])
    results = lim.mock.simulate(3)
    assert int(results["N_galaxies"]) == len(x)
    assert_close(results, lim.mock.run_from_catalog(x, seed=3, velocity=v))


@pytest.mark.parametrize("name", ["rsd", "probabilistic"])
def test_run_batch_is_simulate(name):
    mock = small_mock(name)  # skips the test where simple_jax (and JAX) is not installed
    import jax
    from jax import monitoring

    batch = mock.run_batch([3, 2**32 - 1])  # the largest seed_lognormal, int64 under vmap
    for i, seed in enumerate([3, 2**32 - 1]):
        assert_close({key: value[i] for key, value in batch.items()}, mock.simulate(seed), rtol=1e-6)
    compilations = []

    def listener(event, duration, **kwargs):
        if "compile" in event:
            compilations.append(event)

    monitoring.register_event_duration_secs_listener(listener)
    try:
        jax.block_until_ready(mock.run_batch([5, 6]))
        assert compilations == []
    finally:  # the listener would otherwise stay for the rest of the session
        monitoring.unregister_event_duration_listener(listener)
    assert copy.deepcopy(mock)._cache == {}  # its jitted functions belong to the original


def test_too_many_galaxies(monkeypatch):
    lim = small_mock("rsd", simple_interface=True)
    from simple_jax import lognormal_catalog

    with tempfile.TemporaryDirectory() as out_dir:  # for the generator's table files
        lim.out_dir, lim.seed_lognormal = out_dir, 3
        lim.run_lognormal_simulation()
        x, v = (lim.cat[key].value for key in ["Position", "Velocity"])
        monkeypatch.setattr(lognormal_catalog, "catalog_rows", lambda N_gal: 1024)  # ~56,000 galaxies
        lim.run_lognormal_simulation()
    assert np.array_equal(lim.cat["Position"].value, x) and np.array_equal(lim.cat["Velocity"].value, v)
    # op by op, simulate raises and names the rows the seed needs ...
    import jax
    from simple_jax import catalog
    rows = catalog.padded_size(len(x))
    with pytest.raises(ValueError, match=f"seed 3 draws {len(x)} galaxies, more than the 1024 rows of the "
                                         f"padded catalog.*simulate\\(3, rows={rows}\\)"):
        lim.mock.simulate(3)
    with pytest.raises(ValueError, match="more than the 2048 rows"):
        lim.mock.simulate(3, rows=2048)
    # ... and with those rows, or exactly enough, it gives the mock (fewer rows than galaxies by one raise)
    enough = lim.mock.simulate(3, rows=rows)
    assert int(enough["N_galaxies"]) == len(x) and np.all(np.isfinite(enough["intensity_mesh"]))
    assert np.all(np.isfinite(lim.mock.simulate(3, rows=len(x))["intensity_mesh"]))
    with pytest.raises(ValueError, match=f"more than the {len(x) - 1} rows"):
        lim.mock.simulate(3, rows=len(x) - 1)
    # compiled, it cannot raise: NaN maps and P(k), under jax.jit and under jax.vmap
    results = jax.jit(lim.mock.simulate)(3)
    assert int(results["N_galaxies"]) == len(x) > 1024
    assert all(np.all(np.isnan(value)) for key, value in results.items() if key != "N_galaxies")
    results = jax.vmap(lim.mock.simulate)(np.array([3, 4]))
    assert np.all(np.isnan(results["intensity_P0"])) and np.all(np.asarray(results["N_galaxies"]) > 1024)
    batch = lim.mock.run_batch([3])
    assert int(batch["N_galaxies"][0]) == len(x)
    assert_close({key: value[0] for key, value in batch.items()},
                 lim.mock.run_from_catalog(x, seed=3, velocity=v), rtol=1e-6)


@pytest.mark.parametrize("name", ["rsd", "probabilistic"])
def test_steps_under_one_jit(name):
    mock = small_mock(name)
    import jax
    from validation import backends
    path = os.path.join(backends.REPOSITORY_DIR, "examples", "partial_run.py")
    spec = importlib.util.spec_from_file_location("partial_run", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)

    intensity_mesh = example.intensity_mesh_function(mock)
    mesh, I_mean = intensity_mesh(3)
    simulated = jax.jit(mock.simulate)(3)
    np.testing.assert_array_equal(mesh, simulated["intensity_mesh"])
    # the mean intensity is a float64 that the two compiled functions may round differently in the
    # last bit (seen with JAX 0.12.0.1 on an x86-64 CPU for "rsd": 1.5e-16), which does not change
    # the float32 mean that the mesh is divided by (the meshes above are equal bit for bit)
    np.testing.assert_allclose(I_mean, simulated["mean_intensity"], rtol=1e-15, atol=0)


# The compiled path, PR B (test plan B1-B4): jax.jit(simulate) and run_batch

COMPILED_CONFIGS = test_realspace.CONFIGS + ["rsd_full"]  # the ten configs of the statistical tests
FORMS = ["functions", "limit_ngal_function", "limit_ngal_table", "cosmology_dict"]
SEEDS = [3, 2**32 - 1]  # the largest seed_lognormal too


def compiled_config(name, folder):
    """The input dictionary of `name`: a config of COMPILED_CONFIGS on 16^3
    cells (simple_files.small_config, its mesh inputs written to `folder`),
    an input form of simple_input_forms (FORMS, its tables written to
    `folder`), or the open w0waCDM mock of test_cosmology.py."""
    if name in FORMS:
        return forms.configs(folder)[name]
    if name == "open w0waCDM":
        return test_cosmology.open_w0wa_config()
    return small_config(load_config(name), folder)


@functools.lru_cache()
def compiled_runs(name):
    """The mock of compiled_config(name) and its compiled results: run_batch(SEEDS)
    and jax.jit(simulate)(SEEDS[0]). Computed once per session (each compiles
    in about 6-15 s on a 4-core CPU)."""
    pytest.importorskip("simple_jax.mock")  # skips the test if JAX is not installed
    import jax
    from simple_jax.mock import IntensityMock
    with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # dk of the cosmology_dict form is deprecated
        mock = IntensityMock(compiled_config(name, folder))  # reads the files it needs here
    return mock, mock.run_batch(SEEDS), jax.jit(mock.simulate)(SEEDS[0])


def assert_same_mock(results, reference):
    """The same N_galaxies, and the maps and P(k) as assert_close with rtol 1e-6."""
    assert int(results["N_galaxies"]) == int(reference["N_galaxies"])
    assert np.all(np.isfinite(results["intensity_mesh"]))  # not NaN (too few rows, see simulate)
    assert_close(results, reference, rtol=1e-6)


def simulate_with_counts(mock, seed, counts, rows=None):
    """simulate(seed, rows) op by op, with `counts` as the generator's
    number of galaxies per cell instead of lognormal_catalog.counts."""
    import jax.numpy as jnp
    from simple_jax import lognormal_catalog
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lognormal_catalog, "counts", lambda key, delta_g, N_gal: jnp.asarray(counts))
        return mock.simulate(seed, rows)


def assert_op_by_op(mock, seed, results, rows=None):
    """B1, B2: the compiled `results` of `mock` for `seed` (a member of
    run_batch, whose catalogs have `rows` rows, or jax.jit(simulate)) are
    those of simulate(seed, rows) op by op (assert_same_mock). If not, a
    Poisson count must have changed under compiling: the flip audit
    (validation/flips.py) must explain every changed count, and `results`
    must be those of simulate op by op with the audit's compiled counts, so
    that the compiled program's catalog is the one of those counts (as
    flips.py asks of a test that calls a difference explained). If the
    audit finds no changed count, its compiled counts are the op-by-op
    ones, and the second comparison fails as the first did."""
    try:
        assert_same_mock(results, mock.simulate(seed, rows))
    except AssertionError:
        audit = flips.flip_audit(mock, seed)
        assert len(audit["unexplained"]) == 0, audit["unexplained"]
        assert_same_mock(results, simulate_with_counts(mock, seed, audit["counts_jit"], rows))


def test_op_by_op_or_explained_flip(monkeypatch):
    # The rule of B1 and B2 (assert_op_by_op), on rsd_full at 16^3, seed 3:
    # the op-by-op mock passes; a mock with one more galaxy in cell 0 fails,
    # since the flip audit does not find that change. With a flip audit
    # replaced by one that reports a changed count, that mock passes if the
    # audit's compiled counts are its counts (cell 0 + 1) and explained, and
    # fails if the audit leaves the change unexplained, or if the audit's
    # compiled counts are not the mock's (cell 1 + 1).
    mock = compiled_runs("rsd_full")[0]
    counts = flips.generator_counts(mock, 3, compiled=False)[1]
    assert_op_by_op(mock, 3, mock.simulate(3))
    changed = counts.copy()
    changed.flat[0] += 1
    flipped = simulate_with_counts(mock, 3, changed)
    with pytest.raises(AssertionError):
        assert_op_by_op(mock, 3, flipped)
    for cell, unexplained, passes in [(0, [], True), (0, [0], False), (1, [], False)]:
        counts_jit = counts.copy()
        counts_jit.flat[cell] += 1
        audit = {"counts_jit": counts_jit, "N_jit": int(counts_jit.sum()), "changed": np.array([cell]),
                 "unexplained": np.array(unexplained, int)}
        monkeypatch.setattr(flips, "flip_audit", lambda mock, seed: audit)
        if passes:
            assert_op_by_op(mock, 3, flipped)
        else:
            with pytest.raises(AssertionError):
                assert_op_by_op(mock, 3, flipped)


def check_compiled_is_op_by_op(name):
    """B1, B2: run_batch(SEEDS) and jax.jit(simulate)(SEEDS[0]) of
    compiled_runs(name) give the mocks of simulate op by op (or a flip that
    the audit explains, see assert_op_by_op)."""
    mock, batch, jitted = compiled_runs(name)
    for i, seed in enumerate(SEEDS):
        assert_op_by_op(mock, seed, {key: value[i] for key, value in batch.items()}, mock._cache["rows"])
    assert_op_by_op(mock, SEEDS[0], jitted)


@pytest.mark.parametrize("name", COMPILED_CONFIGS)
def test_compiled_is_op_by_op(name):
    # B1, B2 on the ten configs; the input forms and the open w0waCDM mock
    # are in test_batch_inputs.py (statistical tier, for the fast tier's time)
    check_compiled_is_op_by_op(name)


def test_jit_simulate_compiles_once():
    # B2: jax.jit(simulate) compiles nothing for a new seed, also 2^32 - 1
    mock = compiled_runs("rsd_full")[0]
    import jax
    from jax import monitoring
    jitted = jax.jit(mock.simulate)
    jax.block_until_ready(jitted(SEEDS[0]))
    compilations = []

    def listener(event, duration, **kwargs):
        if "compile" in event:
            compilations.append(event)

    monitoring.register_event_duration_secs_listener(listener)
    try:
        jax.block_until_ready(jitted(SEEDS[1]))
        assert compilations == []
    finally:  # the listener would otherwise stay for the rest of the session
        monitoring.unregister_event_duration_listener(listener)


def test_batch_seeds():
    # B3, on rsd_full at 16^3: the same call gives the same bits; a seed's
    # mock does not depend on its place in the batch or on the batch size;
    # the two seeds give different catalogs; and the keys of every random
    # stage, made under jax.vmap over the seeds, are those of each seed op by
    # op and all differ
    mock, batch, _ = compiled_runs("rsd_full")
    import jax
    import jax.numpy as jnp
    from simple_jax import catalog
    for key, value in mock.run_batch(SEEDS).items():
        np.testing.assert_array_equal(value, batch[key], err_msg=key)
    reverse, last = mock.run_batch(SEEDS[::-1]), mock.run_batch(SEEDS[1:])
    for i in range(len(SEEDS)):
        assert_same_mock({key: value[-1 - i] for key, value in reverse.items()},
                         {key: value[i] for key, value in batch.items()})
    assert_same_mock({key: value[0] for key, value in last.items()}, {key: value[1] for key, value in batch.items()})
    assert batch["N_galaxies"][0] != batch["N_galaxies"][1]
    assert not np.array_equal(batch["n_gal_mesh"][0], batch["n_gal_mesh"][1])
    stages = range(catalog.LUMINOSITY_STAGE, catalog.SHOT_NOISE_STAGE + 1)
    keys = jax.vmap(lambda seed: jnp.stack([jax.random.key_data(catalog.stage_key(seed, stage))
                                            for stage in stages]))(jnp.asarray(SEEDS))
    for i, seed in enumerate(SEEDS):
        for j, stage in enumerate(stages):
            np.testing.assert_array_equal(keys[i, j], jax.random.key_data(catalog.stage_key(seed, stage)))
    assert len({tuple(np.asarray(key)) for key in keys.reshape(-1, keys.shape[-1])}) == keys.shape[0] * keys.shape[1]


def test_compiled_outputs():
    # B4: the keys, shapes and dtypes of the results of run_batch (two seeds)
    # and jax.jit(simulate) as docs/outputs.md lists them, on rsd_full (with
    # a noise mesh) and realspace_unsmoothed (without noise, so noise_mesh
    # is a 0 per seed)
    for name in ["rsd_full", "realspace_unsmoothed"]:
        mock, batch, jitted = compiled_runs(name)
        P = [tracer + multipole for tracer in mock.tracers for multipole in ["_P0", "_P2"]]
        noise = mock.N_mesh if mock.sigma_noise is not None else ()
        expected = dict({key: (mock.N_mesh, np.float32) for key in ["intensity_mesh", "n_gal_mesh"]},
                        noise_mesh=(noise, np.float32), mean_intensity=((), np.float64),
                        N_galaxies=((), np.int64), k=((mock.nkbin,), np.float64),
                        **{key: ((mock.nkbin,), np.float64) for key in P})
        for results, first_axis in [(jitted, ()), (batch, (len(SEEDS),))]:
            assert sorted(results) == sorted(expected)
            for key, (shape, dtype) in expected.items():
                assert np.shape(results[key]) == first_axis + tuple(shape), key
                assert results[key].dtype == dtype, key


def test_compiled_ffts_are_float32():
    # B4: every FFT in the whole compiled simulate, generator included, is
    # complex<f32>, on rsd_full (whose generator also makes delta_m and the
    # velocities). The StableHLO text holds each FFT function once, however
    # often it is called.
    mock = compiled_runs("rsd_full")[0]
    import jax
    code = jax.jit(mock.simulate).lower(SEEDS[0]).as_text()
    ffts = [line for line in code.splitlines() if "stablehlo.fft" in line]
    assert ffts
    for line in ffts:
        assert set(re.findall(r"complex<f\d+>", line)) == {"complex<f32>"}, line


def test_lim_runs_the_pipeline():
    # B4: lim.simulate and lim.run_batch of SIMPLE's interface are those of the pipeline lim.mock
    lim = small_mock("rsd", simple_interface=True)
    from simple_jax.mock import IntensityMock
    for name in ["simulate", "run_batch"]:
        method = getattr(lim, name)
        assert method.__func__ is getattr(IntensityMock, name) and method.__self__ is lim.mock, name

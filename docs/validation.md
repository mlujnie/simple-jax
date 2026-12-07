# Validation

How simple-jax is compared with SIMPLE, and how to install and run the
tests and remake the stored references.

The tests in `validation/` run on the current SIMPLE code (the reference) and
on SIMPLE-JAX. Two switches choose the code:

* `--pipeline`: the code from the galaxy catalog to the power spectra.
  `reference` is the current SIMPLE code; `jax` is SIMPLE-JAX
  (`simple_jax/mock.py`), with the luminosities and the noise drawn with
  `jax.random`, run op by op. `jit` and `batch` are SIMPLE-JAX compiled, as
  users run it, with the JAX generator inside the compiled function (so only
  with `--generator jax`): `jit` calls `jax.jit(IntensityMock.simulate)` for
  one seed at a time, `batch` calls `IntensityMock.run_batch` with five seeds
  at a time (`run_compiled` in `validation/backends.py`). Compiled, a seed
  is not guaranteed to give the same catalog as op by op (on another
  platform or JAX version a Poisson count can flip, see
  `IntensityMock.simulate`), so these switches test the statistics of the
  compiled mocks themselves.
* `--generator`: the code that makes the lognormal galaxy catalog.
  `cpp` is lognormal_galaxies (C++), called by SIMPLE; `jax` is its JAX port.
  With `--pipeline reference --generator jax`, SIMPLE (Python 3.8) runs on
  catalogs of the JAX generator, which runs in the Python named by the
  environment variable `SIMPLE_JAX_PYTHON` (see below). With
  `--pipeline jax` (in the recent Python), the JAX generator runs in the same
  Python, and `--generator cpp` runs SIMPLE's call of lognormal_galaxies in
  the Python named by `SIMPLE_PYTHON`.

The tests come in three tiers, chosen with pytest markers:

| Marker | Contents | Runs on |
| --- | --- | --- |
| `fast` | deterministic tests on stored inputs, no lognormal_galaxies; with JAX also the statistical tests of `test_realspace.py` on 50 mocks made by the compiled `run_batch` (`test_jitted.py`), since the other statistical tests run the mock op by op | laptop: about 11 minutes with JAX on a 4-core CPU, plus 1 minute for `test_jitted.py` (22 to 32 minutes in all on 4-core cloud machines, December 2026); under a minute in Python 3.8 without JAX, where the JAX tests are skipped |
| `statistical` | seed ensembles of small configs | laptop or cluster, minutes |
| `full` | the paper configuration with 100 seeds (`test_paper.py`; first `python -m validation.paper`) | cluster, or with `--pipeline jax --generator jax` about 3 hours on a 4-core CPU with 16 GB, no GPU (7.2 GB per realization, JAX 0.12) |

## Install

1. Install SIMPLE and lognormal_galaxies as in
   [SIMPLE's README](https://github.com/mlujnie/simple#installation). Use
   SIMPLE at a064a48 (main after PR #22) or later. b7dbdf2 (PR #12) made it
   bin P(k) with means over the full FFT grid, which the expectation here and
   all stored references use (see `validation/references/CHANGELOG.md`); #14
   fixed `pk_3d_model`'s sky-subtracted models, which `test_sky_subtraction.py`
   needs; #17 fixed single-redshift mode (the slices' redshift and
   `pk_3d_model`), which the `single_redshift` tests that run SIMPLE (its
   `pk_3d_model` comparisons and statistical tests) and remaking its stored
   reference need; #18 gave `pk_3d_model`'s intensity Poisson noise the right
   factor for T_b and I_nu maps (it always used the I_lambda one), which the
   `realspace_brightness_temperature` noise comparison with `pk_3d_model`
   needs; #20 made `pk_3d_model` model a `min_flux` mesh (it stopped with an
   AxisError), which the `realspace_probabilistic` comparisons with
   `pk_3d_model` need; #21 made the mock divide the n_gal map by the
   expected mean density also for a `min_flux` mesh (it divided by the
   measured slice means), which the `realspace_probabilistic` tests and its
   stored reference need; #22 made the flux limit derived from `limit_ngal`
   exact (it was 3.4e-4 high), which the `limit_ngal` tests of
   `test_selection.py` and `test_paper_small.py` need.
2. In the same environment, run `pip install -e ".[validation]"` in the
   clone of this repository. In Python 3.8 this installs no jax.

The JAX code in `simple_jax/` needs a recent Python, so it cannot share
SIMPLE's Python 3.8 environment. Install it in a second environment
(Python 3.12 or later) with the same `pip install -e ".[validation]"`, which
there includes jax. The tests of the JAX code then run there, and the
tests that need SIMPLE are skipped.

On macOS (an osx-64 conda environment with Python 3.8, and pfft-python and
pmesh from the bccp channel), these errors came up and were fixed as follows:

* `import pmesh` fails with `Library not loaded: @rpath/libmpi.12.dylib`.
  `conda list mpich` shows the `external_0` build, a placeholder for an MPI
  installed outside conda that contains no library. Replace it with a real
  build:

      conda install -c conda-forge "mpich[version='3.3.2', build='h*']"

* `No module named 'simple.config'`: SIMPLE's `simple/config.py` is not in
  git. Copy `simple/config_example.py` to it and set the path of
  lognormal_galaxies, compiled on the same machine (SIMPLE's README, step 4).
* `ValueError: Use of bounds is incompatible with 'method=Brent'`: astropy
  older than 5.2 passes bounds to scipy (1.10 or later) in `z_at_value`.
  Install astropy 5.2.2, the last version for Python 3.8.

The warnings `numpy.ndarray size changed` and `numpy.ufunc size changed` mean
that a compiled package was built against an older numpy; they are harmless.

## Test

    pytest -m fast
    pytest -m statistical
    pytest -m statistical --pipeline=reference --generator=cpp   # the same, explicit
    SIMPLE_JAX_PYTHON=/path/to/jax-env/bin/python pytest -m statistical --generator=jax
    pytest -m statistical --pipeline=jax --generator=jax           # in the JAX environment
    SIMPLE_PYTHON=/path/to/simple-env/bin/python pytest -m statistical --pipeline=jax
    pytest -m statistical --pipeline=jit --generator=jax           # compiled, in the JAX environment
    pytest -m statistical --pipeline=batch --generator=jax

Write the two switches with `=`, as here. Without a test path in the
command, `--pipeline jax` (with a space) stops with `unrecognized
arguments` (pytest 8.3.5 and 9.2.0), probably because pytest then reads
`jax` as a path before it has loaded `validation/tests/conftest.py`, which
defines the switches (inferred from the behaviour, not checked in pytest's
code). With a path, as in `pytest validation/tests -m statistical
--pipeline jax`, both forms work.

The third line runs SIMPLE (in its Python 3.8 environment) on catalogs of the
JAX generator. `SIMPLE_JAX_PYTHON` is the Python of the second environment
above, the one with jax, from this same clone. The next
two lines run SIMPLE-JAX in that environment, on catalogs of the JAX
generator or of lognormal_galaxies, which SIMPLE (in its Python 3.8
environment, `SIMPLE_PYTHON`) makes. The JAX pipeline runs every config;
it draws the detections of `realspace_probabilistic` with `jax.random`, so
they differ from SIMPLE's galaxy by galaxy, and only the statistics compare.
With `--pipeline jax --generator jax`, a config with RSD and no
`f_growth_filename` gets the growth rate f(k) from the cosmology
(`simple_jax.linear_power`, which started as a port of lognormal_galaxies'
`compute_pk` and differs from it in the points of
`docs/differences_from_simple.md`, entry 5).
With `--pipeline reference --generator jax` it does not: there a config with
RSD needs the growth rate table f(k) as `f_growth_filename`
(`run_reference_jax_generator` in `validation/backends.py`);
`generator_only` and `rsd_full` have one.

A statistical test runs 50 realizations (the seeds in `validation/seeds.py`)
and compares them with the expectation or with the stored reference ensemble.
Even a correct code fails such a test now and then, so a failing test is
repeated once with 50 other seeds and fails only if it fails again.

Add `-p validation.report --html-report report.html` to any of these lines
to get a diagnostics report of the run: one HTML page with the code and
commits, every test that ran with its outcome and what it checks, and for
each config of the statistical tests its setup, p-values and plots of the
multipoles and the galaxies and intensity per slice against the expectation
or the stored reference (`validation/report.py`).

## References

The stored references in `validation/references/` are made with the current
SIMPLE at the commits listed in `validation/references/CHANGELOG.md`, for
example

    python -m validation.make_reference realspace_unsmoothed

They are only remade on purpose (`--overwrite`), with a line in
`validation/references/CHANGELOG.md`.

# SIMPLE-JAX

A port of the Simple Intensity Map Producer for Line Emission
([SIMPLE](https://github.com/mlujnie/simple)) to JAX.

Work in progress. The first step is a validation framework that compares the
port with the current SIMPLE code.

If you use SIMPLE, please cite the paper
([arXiv:2307.08475](https://arxiv.org/abs/2307.08475),
[ApJ 958 4](https://iopscience.iop.org/article/10.3847/1538-4357/acfef4)) or the
code on Zenodo (http://doi.org/10.5281/zenodo.8319528).

## Install

simple-jax is not on PyPI yet. Install it from GitHub, in Python 3.12 or
later (tested in 3.12 and 3.13):

    pip install git+https://github.com/mlujnie/simple-jax

pip clones the repository into a temporary folder, installs a copy of the
code into the environment and deletes the clone, so this copy is not meant
to be edited (edits are lost on the next reinstall). To change the code
(developer mode), clone the repository and install it editable instead;
edits in the folder then take effect without reinstalling:

    git clone https://github.com/mlujnie/simple-jax.git
    cd simple-jax
    pip install -e .

Either way, this installs the library (`simple_jax`, version in
`simple_jax.__version__`, now 0.1.0.dev0: not released yet) with numpy,
scipy, astropy, h5py, pyyaml and JAX for CPUs. For an NVIDIA GPU (Linux
x86_64 or aarch64 only), add JAX's CUDA build in the same environment, as in
[JAX's installation guide](https://docs.jax.dev/en/latest/installation.html):

    pip install -U "jax[cuda13]"   # or "jax[cuda12]" if the driver is too old for CUDA 13

On a GPU, JAX reserves 75 % of the total GPU memory when its first operation
runs ([GPU memory allocation](https://docs.jax.dev/en/latest/gpu_memory_allocation.html)).
To change that, set one of these before starting Python:

    export XLA_PYTHON_CLIENT_PREALLOCATE=false   # take memory as needed (more fragmentation)
    export XLA_PYTHON_CLIENT_MEM_FRACTION=.50    # reserve 50 % instead of 75 %

The validation (`validation/`, with pytest and matplotlib) is not part of
this install; it runs from a clone of the repository (see
[Validation](#validation)).

## Usage

The [tutorial](examples/tutorial.ipynb) is SIMPLE's tutorial notebook run with
simple-jax: a mock step by step, its plots, saving and loading, the power
spectra, and the power spectrum model against the mean of 20 mocks. It runs
in about two minutes on a 4-core CPU.

simple-jax has two classes, both made from SIMPLE's input dictionary or the
name of its YAML file. [docs/classes.md](docs/classes.md) compares them step
by step.

`simple_jax.mock.IntensityMock` is the pipeline itself: its methods are pure
JAX functions of their arguments (a seed, a catalog) and the inputs, which
keep nothing and write no files, so they can be jitted, chained and run on a GPU. Many mocks of the
same inputs can run in one call, with `jax.vmap` over the seeds; each gives
the maps and P(k) that `LognormalIntensityMock.run()` (below) gives for that seed, to float32 rounding (see
`docs/differences_from_simple.md`). The settings cannot be changed after
the mock is made (setting one raises an error), so make a new mock for new
inputs. On a 4-core CPU, with `rsd_full`'s settings without its mask
(3.6 M galaxies), `run_batch` with 4 or 8 seeds took 1.3-1.4 s per mock at
64³ cells and 1.4 s at 128³, and `jax.jit(mock.simulate)` one seed at a time
1.1 s at 64³, 1.5 s at 128³ and 3.6 s at 256³ (simple-jax #88; setup in
`docs/port_notes.md`). It has not been measured on a GPU:

```python
import jax
from simple_jax.mock import IntensityMock

mock = IntensityMock("example_input_file.yaml")
results = mock.run_batch([1, 2, 3, 4])  # results["intensity_P0"] has shape (4, nkbin)
one = jax.jit(mock.simulate)(5)  # one seed: the maps and P(k), as JAX arrays (no catalog)
```

Any chain of its steps can be jitted on its own, as in
[examples/jitted_partial_run.py](examples/jitted_partial_run.py) (only the
catalog and the intensity mesh).

`simple_jax.simple_interface.LognormalIntensityMock` is SIMPLE's class of
the same name on top of the pipeline, so a script written for SIMPLE only
changes its import line:

```python
from simple_jax.simple_interface import LognormalIntensityMock

lim = LognormalIntensityMock("example_input_file.yaml")
lim.run(save_meshes=True)  # catalog, meshes and P(k), saved under lim.out_dir

# or step by step, as in SIMPLE's tutorial notebook
lim.run_lognormal_simulation()  # the JAX generator, from seed_lognormal
# (output_matter=True, output_velocity=True also keep and save its grids)
lim.assign_redshift_along_axis()
lim.assign_luminosity()
lim.assign_flux()
lim.get_galaxy_indices("RSD_Position", "RSD_indices")  # with RSD
lim.apply_selection_function()
lim.paint_intensity_mesh()
lim.get_intensity_noise_cube()
lim.paint_galaxy_mesh()
k, P0, P2 = lim.Pk_multipoles(tracer="intensity", save=True)
```

It keeps the results on the instance as numpy arrays and astropy quantities
(`lim.cat`, `lim.intensity_mesh`, ...), and every file is HDF5 in SIMPLE's
`out_dir` layout. Its pipeline is `lim.mock`, and the pipeline's settings and
steps can be read on `lim` too (`lim.box`, `lim.simulate(5)`). Unlike in
SIMPLE, a setting cannot be changed after the mock is made. Any part of the
run can be done alone, as in [examples/partial_run.py](examples/partial_run.py)
(only the catalog and the intensity mesh, with files). How simple-jax
differs from SIMPLE is listed in
[docs/differences_from_simple.md](docs/differences_from_simple.md).

## Validation

The tests in `validation/` run on the current SIMPLE code (the reference) and
on SIMPLE-JAX. Two switches choose the code:

* `--pipeline`: the code from the galaxy catalog to the power spectra.
  `reference` is the current SIMPLE code; `jax` is SIMPLE-JAX
  (`simple_jax/mock.py`), with the luminosities and the noise drawn with
  `jax.random`.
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
| `fast` | deterministic tests on stored inputs, no generator | laptop, under a minute |
| `statistical` | seed ensembles of small configs | laptop or cluster, minutes |
| `full` | the paper configuration with 100 seeds (`test_paper.py`; first `python -m validation.paper`) | cluster, or with `--pipeline jax --generator jax` about 3 hours on a 4-core CPU with 16 GB, no GPU (7.2 GB per realization, JAX 0.12) |

### Install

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
2. In the same environment, run `pip install -e ".[validation]"` in this
   folder. In Python 3.8 this installs no jax.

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

### Test

    pytest -m fast
    pytest -m statistical
    pytest -m statistical --pipeline reference --generator cpp   # the same, explicit
    SIMPLE_JAX_PYTHON=/path/to/jax-env/bin/python pytest -m statistical --generator jax
    pytest -m statistical --pipeline jax --generator jax           # in the JAX environment
    SIMPLE_PYTHON=/path/to/simple-env/bin/python pytest -m statistical --pipeline jax

The third line runs SIMPLE (in its Python 3.8 environment) on catalogs of the
JAX generator. `SIMPLE_JAX_PYTHON` is the Python of the second environment
above, the one with jax, from this same folder. The next
two lines run SIMPLE-JAX in that environment, on catalogs of the JAX
generator or of lognormal_galaxies, which SIMPLE (in its Python 3.8
environment, `SIMPLE_PYTHON`) makes. The JAX pipeline runs every config;
it draws the detections of `realspace_probabilistic` with `jax.random`, so
they differ from SIMPLE's galaxy by galaxy, and only the statistics compare.
The JAX
generator does not yet make f(k) from the cosmology (`simple_jax.linear_power`
ports lognormal_galaxies' `compute_pk`, but the generator does not call it
yet), so a config with RSD needs the growth rate table f(k) as
`f_growth_filename`; `generator_only` and `rsd_full` have one.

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

### References

The stored references in `validation/references/` are made with the current
SIMPLE at the commits listed in `validation/references/CHANGELOG.md`, for
example

    python -m validation.make_reference realspace_unsmoothed

They are only remade on purpose (`--overwrite`), with a line in
`validation/references/CHANGELOG.md`.

### Layout

    simple_jax/       the JAX port, so far:
      power_spectrum.py  monopole and quadrupole of P(k), as SIMPLE's Pk_multipoles, and P(k_par, k_perp) and P(k, mu), as its bin_Pk_2d and bin_Pk_mu
      cosmology.py       E(z), H(z), D(z) and D_L(z), as astropy's FlatLambdaCDM and FlatwCDM
      catalog.py         each galaxy's redshift, RSD position, luminosity, flux and cell, as SIMPLE's catalog stage
      selection.py       flux-limit selection, as SIMPLE's apply_selection_function
      smoothing.py       Gaussian, top-hat and sky top-hat smoothing of a mesh, as SIMPLE's filters
      gaussian_power.py  the Gaussian power spectrum P_G(k) from the input P(k), as lognormal_galaxies
      linear_power.py    the linear P(k) and growth rate f(k) from the cosmology, as lognormal_galaxies' compute_pk
      mean_intensity.py  expected mean intensity and galaxy density per redshift, as SIMPLE's mean_intensity_per_redshift
      lognormal_field.py  the Gaussian modes, the lognormal density field and the velocities, as lognormal_galaxies
      lognormal_catalog.py  the galaxy catalog (Poisson counts per cell, positions within the cells), as lognormal_galaxies; generate() runs the whole generator, from_tables() also gives its matter and velocity grids
      painting.py        the intensity and galaxy meshes painted from the catalog, as SIMPLE's paint_intensity_mesh and paint_galaxy_mesh
      noise.py           the pixel noise cube, as SIMPLE's get_intensity_noise_cube
      prepare.py         sky subtraction, noise, slice means and mask applied to the meshes, as SIMPLE's _get_prepared_intensity_mesh and _get_prepared_n_gal_mesh
      pk_model.py        the power spectrum model (signal and noise) as pure functions, as in SIMPLE's Power_Spectrum_Model
      model.py           Power_Spectrum_Model, used as SIMPLE's class of that name, on top of pk_model.py
      mock.py            IntensityMock: the pure, jittable pipeline from the seed (or a catalog) to the power spectra, with simulate() and run_batch()
      simple_interface.py  LognormalIntensityMock, used as SIMPLE's class of that name on top of IntensityMock: the step methods, run() and the files
      files.py           save and load the mock, its meshes, catalog and P(k) in SIMPLE's file formats
    examples/
      tutorial.ipynb  SIMPLE's tutorial notebook with simple-jax, and the model against 20 mocks
      partial_run.py  only the catalog with velocities and luminosities, and the intensity mesh, with SIMPLE's class and files
      jitted_partial_run.py  the catalog and the intensity mesh for a seed with IntensityMock, under one jax.jit
    validation/
      backends.py   run(config, seed, pipeline, generator): one realization
      ensemble.py   run_ensemble(config, seeds, ...), load_reference(name)
      seeds.py      the fixed seed lists of the statistical tier
      report.py     the HTML diagnostics report of a pytest run (a pytest plugin)
      make_reference.py  makes the stored references
      make_model_reference.py  makes the stored references of SIMPLE's pk_3d_model
      configs.py    load_config(name): a config as a SIMPLE input dictionary
      stats.py      Hotelling, per-bin and amplitude tests, each giving a p-value
      expectation.py  expected P(k) of a lognormal_galaxies catalog on its grid,
                    and SIMPLE's binning
      intensity.py  expected line intensity of each slice along the line of sight
      mask.py       the HETDEX-like mask of the masked config (python -m validation.mask
                    writes inputs/hetdex_like_mask_64.h5)
      paper_small.py  the smooth flux limit and the pixel-noise mesh of the
                    realspace_paper_small configs, and the min_flux mesh and
                    detection probabilities of realspace_probabilistic
                    (python -m validation.paper_small writes inputs/flux_limits_smooth.ecsv,
                    inputs/sigma_noise_64.h5, inputs/min_flux_mesh_64.h5 and
                    inputs/selection_function.csv)
      paper.py      the inputs of the realspace_paper configs (python -m validation.paper
                    writes inputs/planck18_cosmology.ecsv, paper_pk.dat, paper_fnu.dat,
                    hetdex_like_mask_311.h5 and sigma_noise_311.h5; the two meshes
                    are not in git)
      configs/      the configs, as SIMPLE input files: realspace_unsmoothed (config 1),
                    realspace_masked (config 1 with the mask),
                    realspace_paper_small_all, _detected, _undetected (config 3: the
                    masked config with a flux limit, smoothing and pixel noise),
                    rsd_full (realspace_paper_small_all with RSD),
                    single_redshift (config 1 with every galaxy at the box's redshift),
                    realspace_probabilistic (realspace_paper_small_detected with
                    a detection probability instead of a hard flux limit)
                    and generator_only (config 1 with RSD, galaxy map only);
                    realspace_paper_all, _detected, _undetected (the full tier: the
                    SIMPLE paper's validation at its size, 311^3 cells in 622 Mpc/h)
      inputs/       tables the configs use (from SIMPLE's tests/input at d9fcd9b),
                    the mask, the smooth flux limit, the noise mesh, the min_flux mesh and
                    selection-function table of realspace_probabilistic, and
                    example_fnu.txt (the f(k) of lognormal_galaxies' compute_pk for
                    config 1; not SIMPLE's tests/input/example_fnu.txt, which differs),
                    and compute_pk_mnu0.2_z1.3.txt (compute_pk's own sample P(k),
                    copied from lognormal_galaxies)
                    (example_pk.dat, the input P(k) of every config, is lognormal_galaxies'
                    example table of unknown origin, not the P(k) of the configs'
                    cosmology and redshift; the tests use it on both sides)
      references/   the stored references: one HDF5 file per config, pk_model_*.h5
                    (pk_3d_model), injection.h5 (SIMPLE's meshes and P(k) for a
                    fixed injected catalog, with config 3 and variants of it) and
                    the generator's fields, velocities, catalogs and tables
      generator/    makes references/generator_fields.h5 and generator_catalog.h5
                    from lognormal_galaxies (make_field_reference.py and
                    make_catalog_reference.py, with dump_intermediates.patch applied,
                    from the P_G tables in generator_tables_realspace_unsmoothed.h5),
                    and generator_velocities.h5 (make_velocity_reference.py, with
                    the f(k) table of lognormal_galaxies' compute_pk)
      tests/        the tests; conftest.py adds --pipeline and --generator

## License

SIMPLE-JAX is a port of SIMPLE and, like SIMPLE, is free software: you can
redistribute it and/or modify it under the terms of the GNU General Public
License as published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version (SPDX: `GPL-3.0-or-later`).
It is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
A PARTICULAR PURPOSE. See [LICENSE](LICENSE) for the full text.

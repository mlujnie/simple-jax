# For developers

What is where in the repository, how to build these pages, and the rules
for changes.

## Layout

    simple_jax/       the JAX port, so far:
      power_spectrum.py  monopole and quadrupole of P(k), as SIMPLE's Pk_multipoles, and P(k_par, k_perp) and P(k, mu), as its bin_Pk_2d and bin_Pk_mu
      cosmology.py       H(z), D(z) and D_L(z) for JAX, as tables of any astropy cosmology
      catalog.py         each galaxy's redshift, RSD position, luminosity, flux and cell, as SIMPLE's catalog stage
      selection.py       flux-limit selection, as SIMPLE's apply_selection_function
      smoothing.py       Gaussian, top-hat and sky top-hat smoothing of a mesh, as SIMPLE's filters
      gaussian_power.py  the Gaussian power spectrum P_G(k) from the input P(k), as lognormal_galaxies
      linear_power.py    the linear P(k) and growth rate f(k) from the cosmology (fitting formulae; started as a port of lognormal_galaxies' compute_pk)
      mean_intensity.py  expected mean intensity and galaxy density per redshift, as SIMPLE's mean_intensity_per_redshift
      lognormal_field.py  the Gaussian modes, the lognormal density field and the velocities, as lognormal_galaxies
      lognormal_catalog.py  the galaxy catalog (Poisson counts per cell, positions within the cells), as lognormal_galaxies; generate() runs the whole generator, from_tables() also gives its matter and velocity grids
      painting.py        the intensity and galaxy meshes painted from the catalog, as SIMPLE's paint_intensity_mesh and paint_galaxy_mesh
      noise.py           the pixel noise cube, as SIMPLE's get_intensity_noise_cube
      prepare.py         sky subtraction, noise, slice means and mask applied to the meshes, as SIMPLE's _get_prepared_intensity_mesh and _get_prepared_n_gal_mesh
      pk_model.py        the power spectrum model (signal and noise) as pure functions, as in SIMPLE's Power_Spectrum_Model
      model.py           Power_Spectrum_Model, used as SIMPLE's class of that name, on top of pk_model.py
      inputs.py          checks of the input dictionary (unknown keys, switches that are not booleans, keys that are given but not used), the reader of its strings, which replaces SIMPLE's eval, and the conversions and range checks whose errors name the key
      mock.py            IntensityMock: the pure, jittable pipeline from the seed (or a catalog) to the power spectra, with simulate() and run_batch()
      simple_interface.py  LognormalIntensityMock, used as SIMPLE's class of that name on top of IntensityMock: the step methods, run() and the files
      files.py           save and load the mock, its meshes, catalog and P(k) in SIMPLE's file formats
    examples/
      README.md       what each example does
      quickstart.py, quickstart_yaml.py, quickstart.yaml  four mocks with run_batch, inputs as a dictionary or a YAML file
      simple-jax-tutorial.ipynb  the main tutorial: full and partial runs with IntensityMock's jitted steps (simulate, run_batch, the steps under jax.jit and jax.vmap), and 100 mocks of the paper setup against the model
      simple-interface-tutorial.ipynb  SIMPLE's tutorial notebook with simple-jax's LognormalIntensityMock, and the model against 100 real-space and 20 RSD mocks
      compiled_catalog.py  the catalog, meshes and P(k) of a seed under one jax.jit, saved with all galaxies
      partial_run.py  the catalog and the intensity mesh for a seed with IntensityMock, under one jax.jit
      simple_interface_partial_run.py  only the catalog with velocities and luminosities, and the intensity mesh, with SIMPLE's class and files
    validation/
      backends.py   run(config, seed, pipeline, generator): one realization
      ensemble.py   run_ensemble(config, seeds, ...), load_reference(name)
      seeds.py      the fixed seed lists of the statistical tier
      report.py     the HTML diagnostics report of a pytest run (a pytest plugin)
      make_reference.py  makes the stored references
      make_model_reference.py  makes the stored references of SIMPLE's pk_3d_model
      configs.py    load_config(name): a config as a SIMPLE input dictionary
      stats.py      Hotelling, per-bin and amplitude tests, each giving a p-value
      flips.py      the flip audit: whether the compiled generator's Poisson counts differ
                    from op by op only through the rounding of delta_g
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

## Build these pages

In a clone of the repository, in Python 3.12 or later (the build imports
simple_jax, which needs jax):

    pip install -e ".[docs]"
    sphinx-build docs docs/_build/html

## Rules for changes

* [CLAUDE.md](https://github.com/mlujnie/simple-jax/blob/main/CLAUDE.md):
  the rules for code, docs and pull requests (notation, what every number and
  plot states, citations, simple code, the Python versions of the validation).
* [REVIEW.md](https://github.com/mlujnie/simple-jax/blob/main/REVIEW.md): how a
  pull request is reviewed (CI, the automated review and the human review).
* `.github/pull_request_template.md`: the sections of a pull request.
* `validation/TEST_PLAN.md`: the planned tests, updated by a pull request that
  adds or changes one.
* `validation/references/CHANGELOG.md`: a line for every change to the stored
  references.

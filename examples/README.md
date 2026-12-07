# Examples

Scripts and notebooks that show how to use simple-jax. Run the scripts from a
clone of the repository with simple-jax installed (`pip install -e .`, see the
[README](../README.md)); the plots need `matplotlib`, the notebooks `jupyter`.
The times are for a 4-core CPU without a GPU, including JAX's compiling.
They depend on the machine: on a 4-core cloud machine the 100 mocks of the
main tutorial took 24.5 minutes instead of 12-15 (commit d24ccc5, JAX
0.12.1, 2026-12-05), while the quickstart took the same 10 to 15 s.

simple-jax has two classes ([docs/classes.md](../docs/classes.md)):
`IntensityMock`, the fast pipeline of pure, jittable steps, and
`LognormalIntensityMock`, SIMPLE's class with its step methods and files. Each
example says which one it uses.

## Start here

* [quickstart.py](quickstart.py) (`IntensityMock`): four Lyman-alpha mocks at
  z = 2 (256 Mpc/h box, 64³ cells) in one call of `run_batch`, with the inputs
  as a Python dictionary. Prints the keys and shapes of the results, saves
  each mock in SIMPLE's HDF5 files (`quickstart_seed<seed>.h5`: the inputs,
  meshes and mean intensity, with units; `quickstart_seed<seed>_pk.h5`: the
  P(k)) and plots the mean monopoles P0 of the intensity, galaxy and cross
  power spectra (`quickstart_P0.png`). 10 to 15 s.
* [quickstart_yaml.py](quickstart_yaml.py): the same, with the inputs read
  from [quickstart.yaml](quickstart.yaml), which explains every input (meaning,
  unit, default), and the luminosity function from the table
  [quickstart_luminosity_function.csv](quickstart_luminosity_function.csv).
  It writes the same file names as `quickstart.py`, so run it in another
  folder to keep both results.

* [compiled_catalog.py](compiled_catalog.py) (`IntensityMock`): full
  mocks compiled with `jax.jit` that keep the catalog. For seeds 1, 2 and 3
  of `quickstart.yaml`, one compiled call makes the catalog
  (`draw_catalog`) and the meshes and P(k) from it (`padded_run`), and
  saves, in SIMPLE's HDF5 files, all galaxies with every column SIMPLE saves
  (`compiled_catalog_seed<seed>.h5`), the inputs and meshes
  (`compiled_catalog_seed<seed>_mock.h5`) and the P(k)
  (`compiled_catalog_seed<seed>_pk.h5`):
  `python examples/compiled_catalog.py`. About 10 s.

## Notebooks

* [simple-jax-tutorial.ipynb](simple-jax-tutorial.ipynb) (`IntensityMock`):
  **the main tutorial**. Full and partial runs with the jitted pipeline. A
  full run with `jax.jit(mock.simulate)` and `run_batch`; then a partial run
  (only the catalog and the intensity mesh) from the single steps, called one
  by one, then compiled as one function with `jax.jit` and run for several
  seeds with `jax.vmap`, and the power spectrum of the saved mesh. Uses the
  setup of `quickstart.yaml`. About 40 s. Last, a validation: the mean of
  100 mocks in the SIMPLE paper's setup (validation config
  `realspace_paper_all`, 311³ cells) against the model of the grid-lognormal
  P_LN (`Power_Spectrum_Model(..., lognormal_P=True)`), which
  takes 12-15 minutes and 7 GB of memory and needs the git checkout.
* [simple-interface-tutorial.ipynb](simple-interface-tutorial.ipynb)
  (`LognormalIntensityMock`): SIMPLE's tutorial notebook run with simple-jax's
  SIMPLE interface, for SIMPLE users. A mock made step by step with SIMPLE's
  methods, with plots of the catalog, the meshes and the power spectra, saving
  and loading the files, `run()` in one step, and the power spectrum model
  against the mean of 100 mocks in real space and 20 mocks with RSD (128³
  cells). About five minutes.

## Partial runs

A partial run makes only the parts of a mock you need, here the catalog and
the intensity mesh, without the galaxy mesh, noise or power spectra.

* [partial_run.py](partial_run.py) (`IntensityMock`): the
  catalog and the intensity mesh for a seed as one function compiled with
  `jax.jit`, which gives `simulate`'s intensity mesh bit for bit. Saves each
  mesh with the inputs in SIMPLE's HDF5 format
  (`simple_jax.files.save_to_file`), as `intensity_mesh_seed<seed>.h5`:
  `python examples/partial_run.py [inputs.yaml] [seed ...]` (default
  `quickstart.yaml`, seeds 1 2 3). About 8 s.
  `simple-jax-tutorial.ipynb` explains it step by step.
* [simple_interface_partial_run.py](simple_interface_partial_run.py)
  (`LognormalIntensityMock`): calls SIMPLE's
  step methods up to `paint_intensity_mesh`, and writes SIMPLE's files: the
  catalog (positions, velocities, luminosities), the velocity grid, the
  generator's tables, and the inputs with the intensity mesh, which
  `LognormalIntensityMock.from_file` loads again. Runs on a validation config
  (default `rsd_full`):
  `python examples/simple_interface_partial_run.py [config] [out_dir]`.
  About 20 s.

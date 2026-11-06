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

How simple-jax is compared with SIMPLE, and how to install and run the
tests, is in [docs/validation.md](docs/validation.md). The layout of the
repository and the rules for changes are in
[docs/developer.md](docs/developer.md).

## License

SIMPLE-JAX is a port of SIMPLE and, like SIMPLE, is free software: you can
redistribute it and/or modify it under the terms of the GNU General Public
License as published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version (SPDX: `GPL-3.0-or-later`).
It is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
A PARTICULAR PURPOSE. See [LICENSE](LICENSE) for the full text.

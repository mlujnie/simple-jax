# simple-jax

simple-jax makes lognormal mock line-intensity maps and the matching
galaxy maps, and measures their power spectra. It is a port to
[JAX](https://docs.jax.dev) of SIMPLE, the Simple Intensity Map Producer for
Line Emission ([code](https://github.com/mlujnie/simple), paper:
[arXiv:2307.08475](https://arxiv.org/abs/2307.08475),
[ApJ 958 4](https://iopscience.iop.org/article/10.3847/1538-4357/acfef4)).

From a cosmology, a luminosity function and a description of the survey,
simple-jax

* draws a lognormal galaxy catalog in a box and gives each galaxy a line
  luminosity;
* paints the galaxies into a line-intensity map (I_λ, I_ν or a brightness
  temperature T_b) and a galaxy map;
* can apply a flux limit, smoothing by the beam and the spectral
  resolution, pixel noise, a mask and sky subtraction;
* measures the monopole P0 and quadrupole P2 of the intensity, galaxy and
  cross power spectra, and has a model that gives the matching P0 and P2.

The inputs are SIMPLE's input dictionary, or a YAML file of it. Because
every step is written in JAX, a whole mock can be compiled, run on a GPU,
and run for many seeds in one call.

simple-jax follows SIMPLE's pipeline:

<img src="docs/SIMPLE_pipeline.png" alt="SIMPLE's pipeline: inputs (luminosity function, cosmology, noise, smoothing, selection function, sky subtraction, mask) lead to a lognormal galaxy catalog, its luminosities, the intensity mesh, the detected galaxy catalog and mesh, and the power spectrum multipoles" width="600"/>

In simple-jax, as in SIMPLE, the noise is kept in its own map and added to
the intensity map when the power spectra are measured.
*(Figure copied with credit from SIMPLE's README: `docs/SIMPLE_pipeline.png`
in SIMPLE, commit 54dd081.)*

## Install

simple-jax needs Python 3.12 or later (tested in 3.12 and 3.13) and JAX 0.12
or later (tested with JAX 0.12.0.1 and 0.12.1). It is not on PyPI yet, so
install it from GitHub. Start in a fresh environment, so that an older
Python or JAX does not get in the way:

    python3.12 -m venv simple-jax-env
    source simple-jax-env/bin/activate
    pip install git+https://github.com/mlujnie/simple-jax

(With conda, the first two lines are `conda create -n simple-jax python=3.12`
and `conda activate simple-jax`.) This installs `simple_jax` with numpy,
scipy, astropy, h5py, pyyaml and JAX for CPUs. To check the install:

    python -c "import jax, simple_jax.mock; print(simple_jax.__version__, jax.__version__, jax.devices())"

prints the two versions and `[CpuDevice(id=0)]`. The second number, the JAX
version, must be 0.12 or later.

The examples and notebooks are not part of this install. To get them, or
to edit the code, clone the repository and install the clone instead
(editable, so that changes to the code take effect at once):

    git clone https://github.com/mlujnie/simple-jax.git
    cd simple-jax
    pip install -e .
    pip install matplotlib    # for the plots of the examples

If something goes wrong:

* The check stops with `ModuleNotFoundError: No module named 'jax'`: the
  Python is older than 3.12. There the install finishes without an error
  but without JAX (Python 3.8 is allowed only for the validation next to
  SIMPLE). Make an environment with Python 3.12 or later and install again.
* The check prints a JAX version below 0.12, or making a mock stops with
  `ValueError: unrecognized PRNG implementation "philox4x32"` (seen with
  JAX 0.6.2 to 0.10.1) or `jax.errors.UnexpectedTracerError` (JAX 0.4.38
  and 0.5.3): the JAX is too old. The check itself does not notice this.
  `pip install -U jax` gets the current JAX.

JAX has CPU builds for Linux, macOS (Apple silicon) and, as experimental,
Windows ([JAX's installation guide](https://docs.jax.dev/en/latest/installation.html));
simple-jax's test workflow runs on Linux (x86-64).

For an NVIDIA GPU (Linux only), add JAX's CUDA build, as in JAX's
installation guide:

    pip install -U "jax[cuda13]"   # needs NVIDIA driver 580 or later
    pip install -U "jax[cuda12]"   # instead, for a driver from 525 on

The check above should then list a GPU device, not only `CpuDevice(id=0)`.
JAX reserves 75 % of the GPU memory when it starts
([GPU memory allocation](https://docs.jax.dev/en/latest/gpu_memory_allocation.html));
`export XLA_PYTHON_CLIENT_MEM_FRACTION=.50` before starting Python reserves
50 % instead.

## Quickstart

[examples/quickstart.py](examples/quickstart.py) makes four mocks of the
Lyman-alpha line intensity and of the detected galaxies at z = 2, in a
256 Mpc/h box with 64³ cells. Run it in a clone (see Install; it needs
matplotlib):

    python examples/quickstart.py

It runs in 10 to 15 s on a 4-core CPU, most of it compiling. It prints the
key and shape of each result, saves each mock in the current folder
(`quickstart_seed<seed>.h5` and `quickstart_seed<seed>_pk.h5`, eight files)
and plots the mean monopole P0 of the four mocks (`quickstart_P0.png`):

<img src="docs/quickstart_example.png" alt="Monopole P0 against k of the intensity, galaxy and cross power spectra, mean and standard deviation of four mocks, with vertical lines at the Nyquist frequency k_N and at k_N/2 and k_N/3" width="500"/>

*The plot as made by `examples/quickstart.py` (simple-jax commit
d24ccc5, JAX 0.12.1, x86-64 CPU): mean and standard deviation over seeds 1
to 4 of the monopole P0 of the intensity, galaxy and cross power spectra,
for the inputs below. Shot noise and pixel noise are not subtracted (see
"What you get").*

The core of the script is the following, which also runs on its own,
without a clone and without matplotlib:

```python
import astropy.units as u
import numpy as np
from astropy.cosmology import Planck18
from simple_jax.mock import IntensityMock

def luminosity_function(L):
    """dn/dL in 1/Mpc^3 per 1e42 erg/s at L in 1e42 erg/s: a Schechter function
    of Lyman-alpha emitters at z = 2.2 (Konno et al. 2016, arXiv:1512.01854)"""
    Lstar, phistar, alpha = 4.87, 3.37e-4, -1.8
    return phistar * (L / Lstar)**alpha * np.exp(-L / Lstar) / Lstar

inputs = {
    "cosmology": Planck18,                    # distances, H(z), and the input P(k)
    "n_s": 0.9645, "lnAs": 3.094,             # primordial P(k): n_s and ln(10^10 A_s)
    "redshift": 2.0,                          # middle of the box in redshift
    "box_size": np.array([256, 256, 256]) * u.Mpc / Planck18.h,  # 256 Mpc/h
    "N_mesh": [64, 64, 64],                   # cells; axis 0 is the line of sight
    "RSD": True,                              # redshift-space distortions
    "bias": 1.5,                              # linear galaxy bias
    "luminosity_function": luminosity_function,  # dn/dL: a function, a table or a CSV file
    "luminosity_unit": 1e42 * u.erg / u.s,    # the unit of L in the luminosity function
    "Lmin": 2e41 * u.erg / u.s,               # the faintest galaxy made
    "lambda_restframe": 1215.67 * u.angstrom, # the line: Lyman-alpha, so the map is I_lambda
    "min_flux": 3e-17 * u.erg / u.s / u.cm**2,  # flux limit of the detected galaxies
    "galaxy_selection": {"intensity": "all", "n_gal": "detected"},  # which galaxies each map has
    "do_angular_smooth": True, "sigma_beam": 6 * u.arcsec,    # Gaussian beam (sigma, not FWHM)
    "do_spectral_smooth": True, "dlambda": 5 * u.angstrom,    # spectral resolution (sigma)
    "sigma_noise": 2e-22 * u.erg / u.s / u.cm**2 / u.angstrom / u.arcsec**2,  # pixel noise
    "run_pk": {"intensity": True, "n_gal": True, "cross": True},  # which power spectra
    "kmin": 0.02, "kmax": 0.78, "nkbin": 31,  # k bins in h/Mpc
}
mock = IntensityMock(inputs)
results = mock.run_batch([1, 2, 3, 4])  # four mocks, seeds 1 to 4, in one call
print(results["intensity_P0"].shape)    # (4, 31): one row per seed, one column per k bin
```

The line decides the kind of map: `lambda_restframe` gives I_λ,
`nu_restframe` (without `lambda_restframe`) gives I_ν, and
`brightness_temperature: True` gives T_b instead. All inputs are listed in
[Inputs](docs/inputs.md).

[examples/quickstart_yaml.py](examples/quickstart_yaml.py) runs the same
mock from the YAML file [examples/quickstart.yaml](examples/quickstart.yaml),
which explains every input with its unit and default. It writes the same
file names as `quickstart.py`, so run it in another folder to keep both
results. A file name inside a YAML file (here the table of the luminosity
function) is read relative to the folder Python runs in, not relative to
the YAML file; `quickstart_yaml.py` shows how to point it to the right
folder.

## What you get

`results` is a dictionary of JAX arrays, each with a first axis of one row
per seed (`np.asarray` turns one into a numpy array):

| Key | Shape | Unit | What it is |
| --- | --- | --- | --- |
| `k` | (seeds, nkbin) | h/Mpc | mean \|k\| of the Fourier modes in each k bin |
| `intensity_P0`, `intensity_P2` | (seeds, nkbin) | Ī² (Mpc/h)³ | monopole and quadrupole of the intensity power spectrum; the same for `sky_subtracted_intensity` |
| `cross_P0`, `cross_P2` | (seeds, nkbin) | Ī (Mpc/h)³ | the same of the cross power spectrum (intensity × galaxies); the same for `sky_subtracted_cross` |
| `n_gal_P0`, `n_gal_P2` | (seeds, nkbin) | (Mpc/h)³ | the same of the galaxy power spectrum |
| `intensity_mesh` | (seeds, *N_mesh) | Ī | line intensity in each cell divided by Ī, smoothed, without noise |
| `noise_mesh` | (seeds, *N_mesh) | Ī | pixel noise in each cell divided by Ī; (seeds,) of zeros without `sigma_noise` |
| `n_gal_mesh` | (seeds, *N_mesh) | (h/Mpc)³ | number density of the galaxies of the galaxy map |
| `mean_intensity` | (seeds,) | map unit | mean intensity Ī that the maps are in units of (expected from the luminosity function; see Outputs). `intensity_mesh` times `mean_intensity` is the map in the map unit |
| `N_galaxies` | (seeds,) | | number of galaxies drawn |

Ī is the mean intensity, the key `mean_intensity`. There is a P0 and a P2
for each tracer set True in `run_pk`: `intensity`, `n_gal`, `cross`,
`sky_subtracted_intensity` and `sky_subtracted_cross`. The map unit `mock.unit` is erg/s/cm²/arcsec²/Å for
I_λ, Jy/sr for I_ν and μK for T_b ([Units](docs/units.md)).

Physical units: `mock.in_physical_units(results)` returns the results as
astropy quantities, with the P0, P2 and the two maps multiplied by
`mean_intensity` (squared for the intensity P0 and P2) in float64. It takes
the results of all mocks (the arrays then keep their first axis of one row
per seed) or, as here, of one mock:

```python
physical = mock.in_physical_units({key: value[0] for key, value in results.items()})  # the first mock
physical["intensity_P0"]                                # in mock.unit² (Mpc/h)³
physical["intensity_P0"].to(mock.unit**2 * u.Mpc**3)    # in mock.unit² Mpc³, without h
physical["k"].to(1 / u.Mpc)
```

P0 and P2 are the power spectra of the intensity fluctuation δI = I − ⟨I⟩
and of the galaxy overdensity, as in the SIMPLE paper, with the intensity
in units of its mean Ī (u_I in the paper; the code divides the map by Ī), averaged
over the Fourier modes in each of `nkbin` equal-width bins from `kmin` to
`kmax`, with P2 weighted by 5 L₂(μ). Shot noise and pixel noise are not
subtracted, and the mask, smoothing and painting are not corrected for;
`simple_jax.model.Power_Spectrum_Model` gives the model P0 and P2 with
these effects included. [Outputs](docs/outputs.md) has the details.

With `run_batch`, as above, a mock that draws more galaxies than there is
room for is run again automatically. If you compile
`jax.jit(mock.simulate)` yourself, read "A catalog that did not fit" in
[Outputs](docs/outputs.md) first.

## Two classes

`simple_jax.mock.IntensityMock`, used above, is the fast way: its methods
return JAX arrays, keep nothing, write no files, and can be compiled with
`jax.jit` and run for many seeds at once.

`simple_jax.simple_interface.LognormalIntensityMock` is SIMPLE's class:
most scripts written for SIMPLE run after changing their import line
([Differences from SIMPLE](docs/differences_from_simple.md) lists what
does not, such as changing a setting after the mock is made). It runs one
seed (`seed_lognormal` in the inputs), keeps the results as numpy arrays
and astropy quantities, and writes SIMPLE's HDF5 files to `out_dir`:

```python
from simple_jax.simple_interface import LognormalIntensityMock

lim = LognormalIntensityMock({**inputs, "seed_lognormal": 1, "out_dir": "./my_mock"})  # or the name of a YAML file
lim.run(save_meshes=True)                          # one mock: catalog, maps and P(k), saved in out_dir
k, P0, P2 = lim.Pk_multipoles(tracer="intensity")  # or step by step, as in SIMPLE's tutorial
```

## Learn more

* [Getting started](docs/getting_started.md): the quickstart step by step,
  and what happens in a mock.
* [Tutorial notebook](examples/simple-jax-tutorial.ipynb), the main
  tutorial: full and partial runs with `IntensityMock`'s jitted functions
  (`simulate`, `run_batch`, the steps under `jax.jit` and `jax.vmap`), and
  the mean of 100 mocks in the SIMPLE paper's setup against the model.
  This last part needs the editable install (`pip install -e .`), and far
  more time and memory than the rest
  ([Examples](examples/README.md) has the numbers).
* [SIMPLE-interface tutorial](examples/simple-interface-tutorial.ipynb), for
  SIMPLE users: SIMPLE's tutorial run with simple-jax's
  `LognormalIntensityMock`, a mock step by step, its plots, and the model
  against the mean of 100 mocks in real space and 20 mocks with RSD.
* [Examples](examples/README.md): every example script and notebook in a
  few lines. The scripts and notebooks run in a clone (see Install); the
  notebooks also need `pip install jupyter matplotlib`.
* [Inputs](docs/inputs.md), [Outputs](docs/outputs.md) and
  [Units](docs/units.md).
* [Migrating from SIMPLE](docs/migrating.md): a SIMPLE script moved to
  simple-jax, and what catches people out.
* [The two classes, step by step](docs/classes.md), next to SIMPLE's
  methods.
* [Differences from SIMPLE](docs/differences_from_simple.md): random
  numbers, float32, and what is read differently.

## Validation

simple-jax is tested against SIMPLE: deterministic tests compare each step
with references stored from SIMPLE, and statistical tests compare the
power spectra of seed ensembles. In a clone, these two lines run the
quick tests:

    pip install -e ".[validation]"
    pytest -m fast

They take 11 to 32 minutes on a 4-core CPU, depending on the machine (4-core
cloud machines took 22 to 32 minutes in December 2026), and end with a line
like `1161 passed, 267 skipped`. The skipped tests are expected: 260 of
them need SIMPLE itself, which is not installed here, and 7 need camb, dask
or the large input files made by `python -m validation.paper`.
[Validation](docs/validation.md) explains the tests and how to run them,
and [Developer notes](docs/developer.md) the layout of the repository.

## Help and status

simple-jax is not released yet (`simple_jax.__version__` is `0.1.0.dev0`;
the first release will be 0.1.0). Please report problems and ask questions
in the [GitHub issues](https://github.com/mlujnie/simple-jax/issues).

## Citing

If you use simple-jax, please cite the SIMPLE paper
([arXiv:2307.08475](https://arxiv.org/abs/2307.08475),
[ApJ 958 4](https://iopscience.iop.org/article/10.3847/1538-4357/acfef4)) or
the SIMPLE code on Zenodo (http://doi.org/10.5281/zenodo.8319528).

## License

simple-jax is a port of SIMPLE and, like SIMPLE, is free software: you can
redistribute it and/or modify it under the terms of the GNU General Public
License as published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version (SPDX: `GPL-3.0-or-later`).
It is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
A PARTICULAR PURPOSE. See [LICENSE](LICENSE) for the full text.

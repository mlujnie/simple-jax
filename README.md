# simple-jax

simple-jax makes lognormal mock line-intensity maps and the matching
galaxy maps, and measures their power spectra. It is a port to
[JAX](https://docs.jax.dev) of SIMPLE, the Simple Intensity Map Producer for
Line Emission ([code](https://github.com/mlujnie/simple), paper:
[arXiv:2307.08475](https://arxiv.org/abs/2307.08475),
[ApJ 958 4](https://iopscience.iop.org/article/10.3847/1538-4357/acfef4)).

From a cosmology (an astropy cosmology; a dark-energy w that changes with
redshift needs P(k) and f(k) tables), a luminosity function and a
description of the survey, it draws a lognormal galaxy catalog in a box, gives each galaxy a line
luminosity, and paints the galaxies into a line-intensity map (I_λ, I_ν or
a brightness temperature T_b) and a galaxy map. It can apply a flux limit,
smoothing by the beam and the spectral resolution, pixel noise, a mask and
sky subtraction. It then measures the monopole P0 and quadrupole P2 of the
intensity, galaxy and cross power spectra, and a model gives the
matching P0 and P2. It takes SIMPLE's inputs, and because every step is
written in JAX, a whole mock can be compiled, run on a GPU, and run for
many seeds in one call.

simple-jax follows SIMPLE's pipeline:

<img src="docs/SIMPLE_pipeline.png" alt="SIMPLE's pipeline: inputs (luminosity function, cosmology, noise, smoothing, selection function, sky subtraction, mask) lead to a lognormal galaxy catalog, its luminosities, the intensity mesh, the detected galaxy catalog and mesh, and the power spectrum multipoles" width="600"/>

*Figure from SIMPLE's README (`docs/SIMPLE_pipeline.png` in SIMPLE,
commit 54dd081), copied with credit. In simple-jax, as in SIMPLE, the
noise is kept in its own map and added to the intensity map when the power
spectra are measured.*
[The two classes, step by step](docs/classes.md) names the function that
does each step.

## Install

simple-jax is not on PyPI yet. Install it from GitHub, in Python 3.12 or
later (tested in 3.12 and 3.13):

    pip install git+https://github.com/mlujnie/simple-jax

This installs `simple_jax` with numpy, scipy, astropy, h5py, pyyaml and JAX
for CPUs. To edit the code, clone the repository and install it editable
instead (`git clone https://github.com/mlujnie/simple-jax.git`, then
`pip install -e .` in the clone).

For an NVIDIA GPU (Linux only), add JAX's CUDA build, as in
[JAX's installation guide](https://docs.jax.dev/en/latest/installation.html):

    pip install -U "jax[cuda13]"   # or "jax[cuda12]" if the driver is too old for CUDA 13

JAX then reserves 75 % of the GPU memory when it starts
([GPU memory allocation](https://docs.jax.dev/en/latest/gpu_memory_allocation.html));
`export XLA_PYTHON_CLIENT_MEM_FRACTION=.50` before starting Python reserves
50 % instead.

## Quickstart

[examples/quickstart.py](examples/quickstart.py) makes four mocks of the
Lyman-alpha line intensity and of the detected galaxies at z = 2, in a
256 Mpc/h box with 64³ cells. It runs in about 15 s on a 4-core laptop CPU,
most of it compiling. Its core is:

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

The script also plots the mean P0 of the four mocks (`pip install
matplotlib` for the plot).
[examples/quickstart_yaml.py](examples/quickstart_yaml.py) runs the same
mock from the YAML file [examples/quickstart.yaml](examples/quickstart.yaml),
which explains every input with its unit and default. All inputs are
listed in [Inputs](docs/inputs.md).

## What you get

`results` is a dictionary of JAX arrays, each with a first axis of one row
per seed (`np.asarray` turns one into a numpy array):

| Key | Shape | Unit | What it is |
| --- | --- | --- | --- |
| `k` | (seeds, nkbin) | h/Mpc | mean \|k\| of the Fourier modes in each k bin |
| `<tracer>_P0`, `<tracer>_P2` | (seeds, nkbin) | (Mpc/h)³ u_I² (intensity, sky_subtracted_intensity), u_I (cross, sky_subtracted_cross), 1 (n_gal) | monopole and quadrupole of the power spectrum, with u_I = Ī = `mean_intensity` |
| `intensity_mesh` | (seeds, *N_mesh) | Ī = `mean_intensity` | line intensity in each cell divided by Ī, smoothed, without noise |
| `noise_mesh` | (seeds, *N_mesh) | Ī = `mean_intensity` | pixel noise in each cell divided by Ī; (seeds,) of zeros without `sigma_noise` |
| `n_gal_mesh` | (seeds, *N_mesh) | (h/Mpc)³ | number density of the galaxies of the galaxy map |
| `mean_intensity` | (seeds,) | map unit | mean intensity Ī that the maps are in units of (expected from the luminosity function; see Outputs). `intensity_mesh` times `mean_intensity` is the map in the map unit |
| `N_galaxies` | (seeds,) | | number of galaxies drawn |

The tracers are those set True in `run_pk`: `intensity`, `n_gal`, `cross`
(intensity × galaxies), `sky_subtracted_intensity` and
`sky_subtracted_cross`. The map unit `mock.unit` is erg/s/cm²/arcsec²/Å for
I_λ, Jy/sr for I_ν and μK for T_b ([Units](docs/units.md)).

Physical units: `mock.in_physical_units(results)` returns the results as
astropy quantities, with the P0, P2 and the two maps multiplied by
`mean_intensity` (squared for the intensity P0 and P2) in float64:

```python
physical = mock.in_physical_units({key: value[0] for key, value in results.items()})  # the first mock
physical["intensity_P0"]                                # in mock.unit² (Mpc/h)³
physical["intensity_P0"].to(mock.unit**2 * u.Mpc**3)    # in mock.unit² Mpc³, without h
physical["k"].to(1 / u.Mpc)
```

P0 and P2 are the power spectra of the intensity fluctuation δI = I − ⟨I⟩
and of the galaxy overdensity, as in the SIMPLE paper, with the intensity
in units of its mean, u_I = Ī (the code divides the map by Ī), averaged
over the Fourier modes in each of `nkbin` equal-width bins from `kmin` to
`kmax`, with P2 weighted by 5 L₂(μ). Shot noise and pixel noise are not
subtracted, and the mask, smoothing and painting are not corrected for;
`simple_jax.model.Power_Spectrum_Model` gives the model P0 and P2 with
these effects included. If a mock draws more galaxies than `simulate` made
room for, `run_batch` runs it again and `simulate` raises an error; only a
compiled `jax.jit(mock.simulate)` returns NaN results instead, which
`simple_jax.files` refuses to save and which must not be left out of an
average.
[Outputs](docs/outputs.md) has the details.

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

lim = LognormalIntensityMock({**inputs, "seed_lognormal": 1, "out_dir": "./my_mock"})  # or a YAML file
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
* [SIMPLE-interface tutorial](examples/simple-interface-tutorial.ipynb), for
  SIMPLE users: SIMPLE's tutorial run with simple-jax's
  `LognormalIntensityMock`, a mock step by step, its plots, and the model
  against the mean of 100 mocks in real space and 20 mocks with RSD.
* [Examples](examples/README.md): every example script and notebook in a
  few lines.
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
power spectra of seed ensembles. In a clone, `pip install -e ".[validation]"`
and `pytest -m fast` run the quick tests (about 11 minutes on a 4-core
CPU). [Validation](docs/validation.md) explains the tests
and how to run them, and [Developer notes](docs/developer.md) the layout of
the repository.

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

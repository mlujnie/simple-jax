# Getting started

This page is for a reader who knows cosmology but neither SIMPLE nor
simple-jax. It shows how to install simple-jax, walks through the quickstart
script, and says in words what happens in a mock.

## Install

simple-jax needs Python 3.12 or later (tested in 3.12 and 3.13) and JAX 0.12
or later (tested with JAX 0.12.0.1 and 0.12.1). It is not on PyPI yet, so
install it from GitHub, in a fresh environment:

    python3.12 -m venv simple-jax-env
    source simple-jax-env/bin/activate
    pip install git+https://github.com/mlujnie/simple-jax

This installs `simple_jax` with numpy, scipy, astropy, h5py, pyyaml and JAX
for CPUs. In a Python older than 3.12 the install finishes without an error
but without JAX, and `import simple_jax.mock` then stops with
`No module named 'jax'`. The examples are not part of this install. To get
them, or to edit the code, clone the repository and install the clone
instead (editable):

    git clone https://github.com/mlujnie/simple-jax.git
    cd simple-jax
    pip install -e .
    pip install matplotlib    # for the plots of the examples

For an NVIDIA GPU (Linux only), add JAX's CUDA build, as in
[JAX's installation guide](https://docs.jax.dev/en/latest/installation.html):
`pip install -U "jax[cuda13]"` (NVIDIA driver 580 or later), or
`"jax[cuda12]"` for a driver from 525 on. `python -c "import jax; print(jax.devices())"`
should then list a GPU device, not only `CpuDevice(id=0)`. JAX then reserves 75 % of the GPU memory when it starts
([GPU memory allocation](https://docs.jax.dev/en/latest/gpu_memory_allocation.html)).
To reserve less, or to take memory only as needed, set one of these before
starting Python:

    export XLA_PYTHON_CLIENT_MEM_FRACTION=.50    # reserve 50 % instead of 75 %
    export XLA_PYTHON_CLIENT_PREALLOCATE=false   # take memory as needed (more fragmentation)

## The quickstart, step by step

The quickstart comes in two versions with the same mock:
[examples/quickstart.py](https://github.com/mlujnie/simple-jax/blob/main/examples/quickstart.py)
has the inputs as a Python dictionary, and
[examples/quickstart_yaml.py](https://github.com/mlujnie/simple-jax/blob/main/examples/quickstart_yaml.py)
reads them from
[examples/quickstart.yaml](https://github.com/mlujnie/simple-jax/blob/main/examples/quickstart.yaml),
which explains every input with its unit and default. From a clone, run
`python examples/quickstart.py`. It takes 10 to 15 s on a 4-core CPU, most
of it compiling. Both scripts write the same file names into the current
folder.

**1. The inputs.** A mock is described by one dictionary, SIMPLE's input
dictionary, or the YAML file of it. The quickstart's inputs are in groups:

* the cosmology (`Planck18` here; any astropy cosmology, but one whose dark-energy w
  changes with redshift needs P(k) and f(k) tables, see [Inputs](inputs.md)) and the
  primordial power spectrum
  (`n_s`, `lnAs`), from which simple-jax computes the linear matter P(k)
  and growth rate f(k);
* the box: its redshift (z = 2 at its centre), its size (256 Mpc/h), its
  cells (64³; axis 0 is the line of sight), and redshift-space distortions;
* the galaxies: their linear bias (1.5), their luminosity function dn/dL (a
  Schechter function of Lyman-alpha emitters, Konno et al. 2016,
  arXiv:1512.01854) and its unit, and the faintest luminosity `Lmin`;
* the line (Lyman-alpha, given by its rest-frame wavelength, so the map is
  I_λ);
* the survey: the flux limit of the detected galaxies, which galaxies go
  into the intensity map (all) and the galaxy map (the detected ones), the
  beam and spectral resolution, and the pixel noise;
* the power spectra to measure (intensity, galaxies, cross) and the k bins.

Quantities carry astropy units, and simple-jax converts them. Every input
is listed in [Inputs](inputs.md).

**2. The mock.**

```python
from simple_jax.mock import IntensityMock

mock = IntensityMock(inputs)            # reads and converts the inputs; draws nothing
results = mock.run_batch([1, 2, 3, 4])  # four mocks, seeds 1 to 4, in one call
```

`IntensityMock(inputs)` reads the inputs and converts them to simple-jax's
units. Its settings cannot be changed afterwards; make a new mock for new
inputs. `run_batch` computes the input P(k) on its first call, compiles the
whole mock once, and runs it for all seeds together. A seed fixes every random number
of a mock: the same seed gives the same mock with the same function.
(`run_batch` and `jax.jit(simulate)` are compiled; they gave the same mock
as `run()` in every check, but this is not guaranteed on every platform; see [Classes](classes.md).
If you compile `jax.jit(mock.simulate)` yourself, a mock with more galaxies
than its catalog has rows comes back as NaN; do not leave such mocks out of
an average, see "A catalog that did not fit" in [Outputs](outputs.md).)

**3. The results.** `results` is a dictionary of JAX arrays, each with one
row per seed: `k`, the power spectra `intensity_P0`, `intensity_P2`,
`n_gal_P0`, ..., each of shape (4, 31) here, the maps `intensity_mesh`,
`noise_mesh` and `n_gal_mesh` of shape (4, 64, 64, 64), and
`mean_intensity` and `N_galaxies`. [Outputs](outputs.md) gives each key's
unit, and what exactly P0 and P2 are. In short, they are the multipoles of
the power spectra of the intensity fluctuation δI = I − ⟨I⟩ and of the
galaxy overdensity, with the intensity in units of its mean u_I = Ī as in
the SIMPLE paper (the code divides the map by Ī), with shot noise and pixel
noise included and the mask and smoothing not corrected for.
`simple_jax.model.Power_Spectrum_Model` gives the model P0 and P2 with
these effects included (see the
[SIMPLE-interface tutorial](https://github.com/mlujnie/simple-jax/blob/main/examples/simple-interface-tutorial.ipynb)).

**4. Saving.** The script saves each mock in SIMPLE's file formats, as
SIMPLE's `run(save_meshes=True)` does:

```python
from simple_jax import files

for i, seed in enumerate([1, 2, 3, 4]):
    results_i = {key: value[i] for key, value in results.items()}  # the results of this seed
    files.save_to_file(mock, results_i, f"quickstart_seed{seed}.h5", seed=seed)
    files.save_power_spectra(mock, results_i, f"quickstart_seed{seed}_pk.h5")
```

`quickstart_seed<seed>.h5` holds the inputs (with `seed_lognormal` set to
the seed of the mock), the meshes and the mean intensity, each with its
unit in the `unit` attribute; `quickstart_seed<seed>_pk.h5` holds k, P0 and
P2 of each tracer. `files.from_file` and `files.read_power_spectra`, or
SIMPLE's `LognormalIntensityMock.from_file`, load them again
([Outputs](outputs.md)).

**5. The plot.** The script plots the mean and scatter of P0 over the four
seeds, with vertical lines at the Nyquist frequency k_N = π N / L and at
k_N/2 and k_N/3, with the units of each power spectrum in the legend. It
saves `quickstart_P0.png` in the current folder.

## What happens in a mock

simple-jax follows SIMPLE's pipeline (Lujan Niemeyer et al. 2023, ApJ 958,
4, [arXiv:2307.08475](https://arxiv.org/abs/2307.08475), which describes
each step in full):

![SIMPLE's pipeline: inputs (luminosity function, cosmology, noise, smoothing, selection function, sky subtraction, mask) lead to a lognormal galaxy catalog, its luminosities, the intensity mesh, the detected galaxy catalog and mesh, and the power spectrum multipoles](SIMPLE_pipeline.png)

*Figure from SIMPLE's README (`docs/SIMPLE_pipeline.png` in SIMPLE,
commit 54dd081), copied with credit.*

For one seed, a mock takes these steps. [The two classes, step by
step](classes.md) names the function of each.

0. **The galaxy catalog.** A lognormal galaxy catalog is drawn in the box,
   with the method of lognormal_galaxies (Agrawal et al. 2017, JCAP 10,
   003, [arXiv:1706.09195](https://arxiv.org/abs/1706.09195)): a lognormal
   galaxy density field whose power spectrum is b² times the input matter
   P(k), sampled with galaxies at the mean density n̄ that the luminosity
   function gives above `Lmin`. With RSD, each galaxy also gets a velocity
   from the lognormal matter field, through the linear continuity equation
   with the growth rate f(k). simple-jax uses a JAX port of
   lognormal_galaxies, which draws other random numbers than the C++ code
   SIMPLE calls.
1. **Redshifts, luminosities and fluxes.** Each galaxy's redshift follows
   from its distance along the line of sight; the input redshift is the
   middle of the box in redshift ([Conventions](conventions.md)). With RSD, its position is moved by its velocity along the
   line of sight. Its luminosity is drawn from the luminosity function, and
   its line flux follows from the luminosity distance.
2. **Selection.** A galaxy whose flux is above the flux limit is detected.
   The flux limit is given, or derived from a target density of detected
   galaxies (`limit_ngal`); with a flux limit per cell, a table of detection
   probabilities can make the detection random.
3. **The maps.** The intensity of the galaxies chosen for the intensity
   map is painted into the cells they lie in, giving the line intensity of
   each cell, and the map is smoothed by the beam and the spectral
   resolution. The chosen galaxies of the galaxy map are counted per cell,
   giving their number density.
4. **The means.** The mean intensity Ī (one number, averaged over the
   slices along the line of sight) and the mean galaxy density n̄(z) of
   each slice are computed from the luminosity function and the selection
   (with a flux limit per cell, Ī is the measured mean of the map). The
   intensity map is returned divided by Ī.
5. **Noise.** Gaussian pixel noise is drawn in every cell, kept as its own
   map, also in units of Ī.
6. **Power spectra.** The galaxy map is divided by n̄(z). From the
   intensity map, the sky is subtracted if asked, the noise is added, and
   the mean of each slice along the line of sight is subtracted. The mask
   is applied to both maps, and the monopole and quadrupole of the power
   spectra are measured in k bins.

How the steps are computed differs from SIMPLE in a few places (random
numbers, float32, the default P(k)); [Differences from
SIMPLE](differences_from_simple.md) lists them all.

## Next

* The main [tutorial notebook](https://github.com/mlujnie/simple-jax/blob/main/examples/simple-jax-tutorial.ipynb)
  makes full and partial runs with `IntensityMock`'s steps under `jax.jit`,
  and compares the mean of 100 mocks in the SIMPLE paper's setup with the
  model.
* The [SIMPLE-interface tutorial](https://github.com/mlujnie/simple-jax/blob/main/examples/simple-interface-tutorial.ipynb)
  runs SIMPLE's tutorial with simple-jax: a mock step by step with
  `LognormalIntensityMock`, its plots, saving and loading, and the model
  against the mean of 100 mocks in real space and 20 mocks with RSD.
  The [examples README](https://github.com/mlujnie/simple-jax/blob/main/examples/README.md)
  lists every example.
* [Inputs](inputs.md), [Outputs](outputs.md) and [Units](units.md) are the
  reference pages.
* [The two classes, step by step](classes.md) explains `IntensityMock` and
  `LognormalIntensityMock`, SIMPLE's class, which runs SIMPLE's scripts and
  writes SIMPLE's files.

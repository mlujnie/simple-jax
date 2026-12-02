# Migrating from SIMPLE

Most scripts written for SIMPLE run in simple-jax after one change, their
import line. This page shows a typical SIMPLE script, the lines that change
for simple-jax, and how to run many seeds at once. It then lists what
catches people out. The method-by-method comparison is in
[The two classes, step by step](classes.md), and every difference, with its
size and source, in [Differences from SIMPLE](differences_from_simple.md).

## Before you start

* simple-jax runs in Python 3.12 or later, SIMPLE in Python 3.8 (for
  pmesh), so the two need separate environments. simple-jax needs neither
  pmesh nor the C++ lognormal_galaxies. Installing it is described in
  [Getting started](getting_started.md).
* Your input dictionary or YAML file works as it is. Two inputs give other
  numbers than in SIMPLE: `lnAs`, when P(k) is computed from the cosmology,
  and the unit of I_ν maps (both explained below).

## A SIMPLE script

This script makes one mock step by step, as SIMPLE's tutorial does
(`demo/simple_tutorial_notebook.ipynb` in SIMPLE), and then 20 mocks for the
mean intensity P0. The setup is the tutorial's, with 64³ cells instead of
128³ so that it runs in about a minute in simple-jax.

```python
import astropy.units as u
import numpy as np
from astropy.cosmology import Planck18
from simple.simple import LognormalIntensityMock

luminosity_unit = 1e42 * u.erg / u.s

def luminosity_function(L):
    # dn/dL in 1/Mpc^3/luminosity_unit at L in luminosity_unit: the Schechter fit of
    # Konno et al. 2016 (ApJ 823, 20), Table 5, EW > 60 A sample with alpha fixed at -1.8
    Lstar, phistar, alpha = 4.87, 3.37e-4, -1.8
    return phistar * (L / Lstar)**alpha * np.exp(-L / Lstar) / Lstar

input_dict = {
    "cosmology": Planck18, "lnAs": 3.094, "n_s": 0.9645,
    "redshift": 2.0, "box_size": np.array([400, 400, 400]) * u.Mpc, "N_mesh": [64, 64, 64],
    "RSD": True, "bias": 1.5,
    "luminosity_function": luminosity_function, "luminosity_unit": luminosity_unit,
    "Lmin": 2e41 * u.erg / u.s, "lambda_restframe": 1215.67 * u.angstrom,
    "min_flux": 3e-17 * u.erg / u.s / u.cm**2,
    "galaxy_selection": {"intensity": "all", "n_gal": "detected"},
    "do_angular_smooth": True, "sigma_beam": 6 * u.arcsec,
    "do_spectral_smooth": True, "dlambda": 5 * u.angstrom,
    "sigma_noise": 2e-22 * u.erg / u.s / u.cm**2 / u.angstrom / u.arcsec**2,
    "run_pk": {"intensity": True, "n_gal": True, "cross": True},
    # the tutorial's bins. At 64^3, k_N = 0.74 h/Mpc: simple-jax warns that kmax is above it
    "kmin": 0.04, "kmax": 1.0, "nkbin": 24,
    "seed_lognormal": 100, "out_dir": "./mocks/", "outfile_prefix": "mock",
}

# one mock, step by step
lim = LognormalIntensityMock(input_dict)
lim.run_lognormal_simulation_cpp()
lim.load_lognormal_catalog_cpp(bin_filename=lim.lognormal_bin_filename)
lim.assign_redshift_along_axis()
lim.assign_luminosity()
lim.assign_flux()
lim.apply_selection_function()
lim.paint_intensity_mesh(position="RSD_Position")
lim.get_intensity_noise_cube()
lim.paint_galaxy_mesh(position="RSD_Position")
k, P0, P2 = lim.Pk_multipoles(tracer="intensity", save=True)

# 20 mocks, one per seed, and their mean intensity P0
P0_all = []
for seed in range(1, 21):
    lim = LognormalIntensityMock({**input_dict, "seed_lognormal": seed})
    lim.run(save_results=False)
    k, P0, P2 = lim.Pk_multipoles(tracer="intensity")
    P0_all.append(P0)
P0_mean = np.mean(P0_all, axis=0)
```

## The same script in simple-jax

**Change the import.** This is the only change the script needs:

```diff
-from simple.simple import LognormalIntensityMock
+from simple_jax.simple_interface import LognormalIntensityMock
```

The script now runs. `LognormalIntensityMock` has SIMPLE's methods, with
SIMPLE's names and arguments, and keeps its results on the instance
(`lim.cat`, `lim.intensity_mesh`, ...) as numpy arrays and astropy
quantities, as SIMPLE does. It writes SIMPLE's files under `out_dir`.

**Use the JAX generator (recommended).** simple-jax has no C++
generator. The two C++ calls still work, but they warn (`FutureWarning`),
and the first runs the JAX generator. Replace them by the one call that
does the same:

```diff
-lim.run_lognormal_simulation_cpp()
-lim.load_lognormal_catalog_cpp(bin_filename=lim.lognormal_bin_filename)
+lim.run_lognormal_simulation()
```

The power spectrum model moves in the same way:

```diff
-from simple.pk_3d_model import Power_Spectrum_Model
+from simple_jax.model import Power_Spectrum_Model
```

## Many seeds in one call

The loop over seeds above makes one mock after the other. simple-jax's
pipeline class, `IntensityMock`, makes them all in one compiled call,
`run_batch`, which is much faster. It takes the same input dictionary
(`seed_lognormal`, `out_dir` and `outfile_prefix` are not used, since the
seeds are given to `run_batch` and nothing is written):

```python
from simple_jax.mock import IntensityMock

mock = IntensityMock(input_dict)
results = mock.run_batch(np.arange(1, 21))           # 20 mocks, seeds 1 to 20
k = np.asarray(results["k"][0])                      # the k bins are the same for every seed
P0_mean = np.asarray(results["intensity_P0"]).mean(axis=0)
```

`results` is a dictionary of JAX arrays with one row per seed; its keys are
listed under "Results, units and arrays" below. For the
same seed, `run_batch` gave the P(k) that `lim.run()` gives, to float32
rounding (at most 4e-8 of the largest P0 for seeds 1 to 20 here). This is
not guaranteed: `run_batch` is compiled, and on another platform or JAX
version a seed could give another mock of the same statistics
([Classes](classes.md)).

On a 4-core CPU, the loop above, run with simple-jax's
`LognormalIntensityMock` (SIMPLE was not timed), took 1.8 s per mock, and
`run_batch` 0.13 to 0.18 s per mock once compiled (two runs of 20 seeds
per call). Most
of the gain comes from compiling the whole mock into one program:
`jax.jit(mock.simulate)`, called for one seed at a time, took 0.22 s per
mock. The first call of `run_batch` compiles, so it took 12 s for its 20
mocks, and a call with another number of seeds compiles again (simple-jax
4e02509, JAX 0.12.0.1, CPU, the setup of the script above, with
2.8 × 10⁵ galaxies per mock). The times grow with the number of galaxies:
with 3.6 × 10⁶ galaxies at 64³, `run_batch` took about 1.3 s per mock and
was no faster than `jax.jit(simulate)` ([Port notes](port_notes.md),
"Where the numbers in the docstrings come from").

`run_batch` keeps every mock of the call in memory: the intensity, noise
and galaxy meshes alone take up to 3 × 4 bytes × (number of cells) per
seed, 3 MB at 64³ and 25 MB at 128³, and the steps need more while they
run. For many seeds or large meshes, call it on chunks of seeds of one
size, so that it compiles only once:

```python
P0_all = [np.asarray(mock.run_batch(np.arange(start, start + 10))["intensity_P0"])
          for start in range(1, 101, 10)]   # 100 mocks, 10 per call
P0_mean = np.concatenate(P0_all).mean(axis=0)
```

Use `LognormalIntensityMock` for one mock that you want to look at step by
step or save to files, and `IntensityMock.run_batch` for many mocks. Both
run the same code, and `lim.mock` is the `IntensityMock` of a
`LognormalIntensityMock`.

## What catches people out

### Seeds: the same seed gives another mock

simple-jax draws its random numbers with JAX, so `seed_lognormal = 100`
gives a different mock than in SIMPLE. The statistics are the same: the
validation compares ensembles of seeds of both codes and finds them
consistent ([Validation](validation.md)). To compare with SIMPLE, compare
means and scatters over many seeds, not one mock.

In simple-jax a seed gives the same mock every time, in both classes, with
the same JAX version on the same platform; the compiled `run_batch` and
`jax.jit(simulate)` gave the same mock as `run()` in every check, but this
is not guaranteed, see [Classes](classes.md). A new JAX version may change the
mock of a seed but not its statistics
([Differences from SIMPLE](differences_from_simple.md), entry 1).

### The amplitude `lnAs`

Without `input_pk_filename` and `f_growth_filename`, the input P(k) is
computed from the cosmology, `n_s` and `lnAs` = ln(10¹⁰ A_s). simple-jax
takes A_s at the pivot k₀ = 0.05/Mpc, as Planck quotes it; SIMPLE takes it
at 0.002/Mpc. The primordial spectrum is A_s (k/k₀)^(n_s − 1), so the same
`lnAs` gives a P(k) that is (0.05/0.002)^(1 − n_s) times SIMPLE's, 1.121
for n_s = 0.9645. To get SIMPLE's P(k), give

    lnAs (simple-jax) = lnAs (SIMPLE) + (n_s − 1) ln 25,

for example 3.094 − 0.0355 × 3.219 = 2.980 for the script above. With both
files given, nothing changes. Details: [Inputs](inputs.md), "The pivot of
A_s".

### Settings cannot be changed after the mock is made

SIMPLE lets a script change an input on the mock, e.g. `lim.RSD = False`.
simple-jax compiles each step for the inputs it was made with, so a change
would be ignored without a warning. Instead it raises an `AttributeError`
(a `ValueError` for a change inside an array such as `lim.box_size`). Make
a new mock with the new input:

```python
lim_real = LognormalIntensityMock({**input_dict, "RSD": False})
```

The seed, `out_dir` and `outfile_prefix` can be set, as in SIMPLE, so
`lim.seed_lognormal = seed` followed by `lim.run()` makes the mock of a new
seed. The dictionaries `lim.input_dict`, `lim.lf` and
`lim.galaxy_selection` cannot be protected from changes, so do not change
them.

### Steps do not run on their own

Some of SIMPLE's steps run the steps they need first: `assign_luminosity`
runs the generator if there is no catalog, and `get_intensity_noise_cube`
paints the intensity mesh if there is none. In simple-jax each step only
does its own work, so call the steps in the order of the script above. A
missing catalog column raises a `KeyError`, and `Pk_multipoles` a
`ValueError` if a mesh it needs was not painted.

### Results, units and arrays

`LognormalIntensityMock` keeps SIMPLE's names, as numpy arrays and astropy
quantities, with these differences:

* `run()` returns the power spectra, a dictionary with `k`,
  `<tracer>_P0` and `<tracer>_P2` (SIMPLE's returns nothing).
* The galaxy densities `n_gal_mesh`, `n_bar_gal`, `n_bar_gal_mesh`,
  `n_gal_detected` and `mean_ngal_per_redshift_mesh` are quantities in
  (h/Mpc)³, not in Mpc⁻³ as in SIMPLE: code that converts (`.to(u.Mpc**-3)`,
  or a ratio of two of them) gets SIMPLE's values, and one that reads
  `.value` gets numbers 1/h³ times larger (3.23 times for h = 0.6766).
  `box_volume` is in (Mpc/h)³ as in SIMPLE
  ([differences](differences_from_simple.md), entry 18).
* An I_ν map (a line given by `nu_restframe`) is in Jy/sr, not
  erg/s/cm²/arcsec²/Hz: the meshes, `mean_intensity` and the saved files.
  A script that converts with `.to(unit)` gets the same numbers; one that
  reads `.value` gets others. I_λ maps and brightness temperatures keep
  SIMPLE's units. P(k) is not affected, since the maps are divided by their
  mean.
* `lim.intensity_mesh` and `lim.noise_mesh` are quantities in units of the
  mean intensity, as in SIMPLE. `lim.mean_intensity` is that intensity as a
  number in the map unit (SIMPLE: 1.0 in a unit that is the mean intensity
  itself), so `.to(unit)` gives the same and `.value` does not.
* `lim.cat["luminosity"]` is in erg/s (SIMPLE: in `luminosity_unit`).
* `lim.noise_mesh` is None without `sigma_noise` (SIMPLE: a mesh of zeros).

`IntensityMock.run_batch` returns JAX arrays, plain numbers without astropy
units, each with a first axis of one row per seed:

| What | `LognormalIntensityMock` (SIMPLE's names) | key of `run_batch` |
| --- | --- | --- |
| k, P0, P2 of a tracer | `lim.Pk_multipoles(tracer)` | `k`, `<tracer>_P0`, `<tracer>_P2` |
| the intensity map | `lim.intensity_mesh` | `intensity_mesh` |
| the noise map | `lim.noise_mesh` | `noise_mesh` |
| the galaxy map | `lim.n_gal_mesh` | `n_gal_mesh` |
| the mean intensity | `lim.mean_intensity` | `mean_intensity` |
| the number of galaxies | `len(lim.cat["Position"])` | `N_galaxies` |
| the catalog | `lim.cat` | none (use `LognormalIntensityMock`) |

The intensity and noise maps are in units of `mean_intensity`, which is in
the map unit `mock.unit` (erg/s/cm²/arcsec²/Å for I_λ, Jy/sr for I_ν, μK
for T_b), and n_gal is in (h/Mpc)³; [Outputs](outputs.md)
has every key with its shape and unit. Most numpy functions accept JAX
arrays, and `np.asarray` turns one into a numpy array. A JAX array cannot
be changed in place (`P0[0] = 1` raises a `TypeError`), so convert it
first if you need to.

### Galaxy redshifts and fluxes differ slightly

SIMPLE reads each galaxy's redshift from a table of z(D) with N_mesh[0]
entries; simple-jax computes the redshift at the galaxy's distance. For 64
cells over 512 Mpc/h at z = 2.2245 the redshifts differ by up to 8.7e-6 and
the fluxes by 1.1e-5, and by less on finer meshes. This matters only when
you compare the two codes galaxy by galaxy
([Differences from SIMPLE](differences_from_simple.md), entry 19).

### float32 and float64

As in SIMPLE, the meshes and their Fourier transforms are float32. The k
bins, P0, P2, the tables and the integrals are float64, for which
simple-jax switches on JAX's float64 mode (`jax_enable_x64`) when it is
imported. That switch also makes float64 the default of your own JAX code
in the same Python session, which is slow on many GPUs; give it
`dtype=jnp.float32` where speed matters
([Differences from SIMPLE](differences_from_simple.md), entry 6).

### What is not there

* `calc_pk_lognormal` is ignored: lognormal_galaxies' own P(k) of the
  galaxies is not computed. `calc_pk_lognormal: True` and `verbose: True`
  give a warning that says so.
* An input key that simple-jax does not know raises an error that names it
  and the closest known key, and so does a switch such as `RSD` that is not
  True or False. SIMPLE ignores an unknown key and takes `RSD: 'no'` as
  True ([Differences from SIMPLE](differences_from_simple.md), entry 16).
* SIMPLE's Fourier grids and the helpers that use them (`kspec`, `muspec`,
  `k_par`, `k_perp`, `get_sky_background`, the prepared meshes
  `prepared_*_ft`, `bin_scipy`, ...) are made inside the compiled steps and
  not kept, so a script that uses one stops with an `AttributeError`.
  `simple_jax.power_spectrum.k_grid` makes the k grid.
* `from_file` takes only `filename` and `catalog_filename`;
  `assign_flux` and `paint_intensity_mesh` have fewer arguments
  ([Differences from SIMPLE](differences_from_simple.md), "Arguments").

### Files

The files have SIMPLE's names and layout under `out_dir`, and
`LognormalIntensityMock.from_file` reads the mock files that SIMPLE wrote.
The generator's files (the P_G(k) tables, the computed input P(k) and, on
request, the density and velocity grids) are HDF5 files ending in `.h5`,
where SIMPLE writes text and binary files
([Differences from SIMPLE](differences_from_simple.md), "Generator files"
and "Input tables").

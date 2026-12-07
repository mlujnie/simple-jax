# Outputs

This page lists what a simple-jax mock gives back: the dictionary of
results of `IntensityMock` (`run_batch`, `simulate`, `run_from_catalog`,
`multipoles`), what the power spectra in it are, and what
`LognormalIntensityMock` keeps and writes. The units are those of
[Units](units.md). The shapes and dtypes below were measured on
simple-jax main baa717b (JAX 0.12.0.1, configs `realspace_unsmoothed` and `rsd_full` of
`validation/configs/`: 64³ cells in a 512 Mpc/h box, kmin 0.01 h/Mpc, kmax
0.39 h/Mpc, nkbin 37, tracers intensity, n_gal and cross).

## The results dictionary

```python
from simple_jax.mock import IntensityMock

mock = IntensityMock("my_inputs.yaml")    # or SIMPLE's input dictionary
results = mock.run_batch([1, 2, 3, 4])    # four mocks, seeds 1 to 4
```

`results` is a dictionary of JAX arrays. `run_batch(seeds)` gives each key
a first axis of length `len(seeds)`, one row per seed; `simulate(seed)`
gives one mock, without that axis. In the table, `N_mesh` is the number of
cells along each axis (axis 0 is the line of sight), `nkbin` the number of
k bins, and the map unit `mock.unit` is erg/s/cm²/arcsec²/Å for an I_λ map,
Jy/sr for an I_ν map and μK for a T_b map ([Units](units.md)).

| Key | Shape (`simulate`) | dtype | Unit | What it is |
| --- | --- | --- | --- | --- |
| `k` | (nkbin,) | float64 | h/Mpc | mean \|k\| of the Fourier modes in each k bin (the same for every seed that ran, see below) |
| `<tracer>_P0` | (nkbin,) | float64 | (Mpc/h)³ u_I² (intensity, sky_subtracted_intensity), u_I (cross, sky_subtracted_cross), 1 (n_gal); u_I = Ī | monopole of the tracer's power spectrum in each k bin |
| `<tracer>_P2` | (nkbin,) | float64 | (Mpc/h)³ u_I² (intensity, sky_subtracted_intensity), u_I (cross, sky_subtracted_cross), 1 (n_gal); u_I = Ī | quadrupole of the tracer's power spectrum in each k bin |
| `intensity_mesh` | N_mesh | float32 | Ī = `mean_intensity` | line intensity of the galaxies in each cell, smoothed, without noise, divided by Ī |
| `noise_mesh` | N_mesh, or () without `sigma_noise` | float32 | Ī = `mean_intensity` | pixel noise of each cell divided by Ī (0 without `sigma_noise`) |
| `n_gal_mesh` | N_mesh | float32 | (h/Mpc)³ | number density of the galaxies of the galaxy map in each cell: their number in the cell over the cell volume `mock.V_cell` in (Mpc/h)³. Times h³ it is in Mpc⁻³ ([Units](units.md), "Where h is") |
| `mean_intensity` | () | float64 | map unit | mean intensity Ī that the intensity and noise maps are in units of (below): the mean over the slices along the line of sight, not I(z_mid) ([Conventions](conventions.md)) |
| `N_galaxies` | () | int64 | none | number of galaxies the generator made |

`run_batch` adds the seed axis in front: for 4 seeds `k` and each P0, P2
have shape (4, nkbin), the meshes (4, *N_mesh), and `mean_intensity`,
`N_galaxies` and a noise mesh without noise (4,).

**The maps are in units of the mean intensity.** As SIMPLE's, the
intensity and noise maps are returned divided by Ī, so their numbers are of
order one, and `mean_intensity` gives Ī in the map unit:

    I = np.asarray(results["intensity_mesh"], np.float64) * float(results["mean_intensity"])  # the map in mock.unit

The `np.float64` matters if you go on to square the map: without it the
product is float32, as the returned map (numpy keeps the dtype of a
float32 array that is multiplied by a Python float). An I_λ map is about
1e-23 erg/s/cm²/arcsec²/Å, and its square, 1e-46, is below the smallest
float32 number, so the variance of a float32 map in that unit comes out as
0.

Ī is the *expected* mean intensity, computed from the luminosity function
and the selection and averaged over the slices along the line of sight. So
the map of one mock has a mean near 1, not exactly 1: it differs from 1 by
that mock's fluctuation. The exception is a flux limit per cell (a
`min_flux` mesh): there Ī is the measured mean of the mock's own painted
map, as in SIMPLE, and the map has the mean 1 to float32 rounding
([Conventions](conventions.md), section 5).

**Tracers.** Only the tracers set to True in the input `run_pk` have P0
and P2 keys:

| Tracer | Power spectrum of |
| --- | --- |
| `intensity` | the intensity map with itself |
| `n_gal` | the galaxy map with itself |
| `cross` | the intensity map with the galaxy map |
| `sky_subtracted_intensity` | the sky-subtracted intensity map with itself (needs `footprint_radius`) |
| `sky_subtracted_cross` | the sky-subtracted intensity map with the galaxy map (needs `footprint_radius`) |

**Which galaxies are in the maps.** `galaxy_selection` chooses, for the
intensity map and for the galaxy map separately, all galaxies, the detected
ones or the undetected ones (detected: flux above the flux limit
`min_flux`, or one derived from `limit_ngal`). Each galaxy is painted in the
cell it lies in (nearest grid point); with RSD, in the cell of its
redshift-space position.

**A catalog that did not fit.** JAX needs the number of catalog rows before
it runs, so `simulate` makes room for a number of galaxies a little above
the expected number. If the generator makes more:

* `run_batch` notices it and runs the batch again with enough rows;
* `simulate(seed)` called directly (not compiled) raises a `ValueError`
  that gives the number of rows the seed needs, for
  `simulate(seed, rows=...)`;
* a compiled `simulate` (`jax.jit(mock.simulate)`, or under `jax.vmap`)
  cannot raise an error that depends on a value, so every key of that mock
  except `N_galaxies` is NaN (`k` and `mean_intensity` too), and
  `N_galaxies` is larger than the rows. The saving functions of
  `simple_jax.files` refuse such a mock: they raise a ValueError and write
  nothing.

Do not average your own `jax.jit(mock.simulate)` results with
`numpy.nanmean` or by leaving out the NaN mocks: the mocks that did not fit
are those with the most galaxies, the most clustered ones, so the mean of
the others is biased low (measured in one setup, by the independent check
of PR 137 at simple-jax 8758b27, JAX 0.12.0.1: n_gal and intensity, 5 ×
the linear P(k) of `rsd_full`, bias 2, 200 Mpc/h box, 64³ cells, z = 2.22,
real space, no mask, smoothing, noise or flux limit, default k bins, seeds
1-40, of which 7 did not fit in the default rows. Without those 7 the mean
number of galaxies is 1.04 % lower and the mean P0 of n_gal, intensity
and cross 14 % to 38 % lower over the 31 bins; project files
`pr-checks/simple-jax-pr137/clustered_setup_8758b27.log`; not derived). Run those
seeds again with more rows, as `run_batch` does:

```python
import jax
from simple_jax import catalog, lognormal_catalog

simulate = jax.jit(mock.simulate, static_argnums=1)  # rows is a fixed number for JAX
rows = lognormal_catalog.catalog_rows(mock.N_gal)     # the default number of rows
results = simulate(seed, rows)
if int(results["N_galaxies"]) > rows:                 # the catalog did not fit
    results = simulate(seed, catalog.padded_size(int(results["N_galaxies"])))
```

**Empty k bins** (no Fourier mode in the bin, for example a first bin
from kmin > 0 to below the fundamental mode 2π/L) give NaN in `k`, P0 and
P2. `save_power_spectra` writes them as they are.

**The k = 0 mode** is in no bin with the default bins, which start at half
the bin width (see "Power spectra" in [inputs](inputs.md)). With `kmin: 0` the
first bin holds it, and if the bin is narrower than the first modes, only
it: then `k[0]` is 0 and P0[0] = V ⟨δ_1⟩⟨δ_2⟩, the product of the mean
contrasts of the two maps (P2[0] = -2.5 P0[0], since μ = 0 there). Such a
bin says nothing about clustering; leave it out. It is not small for the
galaxy map, whose contrast is taken relative to the expected n̄(z), not
the measured mean: on simple-jax 7eff61b, config `realspace_unsmoothed`
(all galaxies, real space, no mask, noise or smoothing; 64³ cells, 512
Mpc/h box) with the bins that were the default then (kmin 0, kmax
0.393 h/Mpc, 32 bins, SIMPLE's default), seed 1, `n_gal_P0[0]` is
469 (Mpc/h)³.

### `run_from_catalog` and `multipoles`

`mock.run_from_catalog(position, ...)` runs the same steps on a catalog
that you give. It returns the keys above (without `N_galaxies`, and without
a seed axis) and the catalog columns, as numpy arrays with one row per
galaxy:

| Key | Shape | Unit | What it is |
| --- | --- | --- | --- |
| `Position` | (N, 3) | Mpc/h | position in the box; axis 0 is the line of sight |
| `Velocity` | (N, 3) | km/s | peculiar velocity (only if velocities are given) |
| `luminosity` | (N,) | erg/s | line luminosity |
| `cosmo_redshift` | (N,) | none | redshift from the distance along the line of sight |
| `RSD_Position` | (N, 3) | Mpc/h | position moved along the line of sight by the velocity (with velocities) |
| `RSD_redshift` | (N,) | none | observed redshift, cosmological and Doppler (with velocities) |
| `flux` | (N,) | erg/s/cm² | line flux, from the luminosity and `cosmo_redshift` |
| `realspace_indices` | (N, 3) | none | cell of `Position` |
| `RSD_indices` | (N, 3) | none | cell of `RSD_Position` (with RSD only) |
| `detected` | (N,) | none | True if the galaxy is above the flux limit (or, with a detection probability `selection_function`, if it was drawn as detected) |

`mock.multipoles(intensity_mesh, n_gal_mesh, noise_mesh)` gives only `k`
and the P0, P2 keys, from meshes you give (for example meshes loaded from
a file), in the units of the table above: the intensity and noise meshes
in units of the mean intensity. A noise mesh that you give to
`run_from_catalog` is an input, in the map unit like `sigma_noise`; it
comes back in `noise_mesh` divided by Ī.

So `noise_mesh` has two units: the map unit where it is an input of
`run_from_catalog` or `padded_run`, and Ī where it is a result and where
`multipoles` takes it. Do not give a returned `noise_mesh` back to
`run_from_catalog`: nothing can tell the two apart, and the noise would be
too large or too small by the factor 1/Ī in the map unit (for an I_λ map,
1/Ī is about 1e22 and the intensity P0 comes out as `inf`; for an I_ν map
in Jy/sr, where Ī can be of order 1e3, the noise would be that much too
small and the P(k) finite). Multiply it by `mean_intensity` first, in
float32 as the map.

`mock.units()` gives the unit of `mean_intensity`, the galaxy mesh and the
catalog columns with a unit (`Position`, `RSD_Position`, `Velocity`,
`luminosity`, `flux`), and `lim.quantities(results)` of a
`LognormalIntensityMock` turns those keys into astropy quantities; the
intensity and noise meshes (in units of `mean_intensity`), `k` and the
P0, P2 stay numbers, in h/Mpc and in the units above.
`mock.in_physical_units(results)` returns every key with a unit as an
astropy quantity in physical units: the P0, P2 and the two meshes
multiplied by `mean_intensity` (squared for the intensity P0, P2) in
float64, k in h/Mpc ([Units](units.md), "The power spectra are in units of
the mean intensity"). Values that are quantities already are converted
with their own unit and not multiplied again. For the P(k) of a
`LognormalIntensityMock`, which come without `mean_intensity`:
`lim.in_physical_units(dict(lim.run(), mean_intensity=lim.mean_intensity))`.

### The catalog of a compiled mock

`simulate` and `run_batch` return no catalog. To keep it, compile
`mock.draw_catalog(seed, rows)` and `mock.padded_run(cat, seed)` as one
function: `padded_run` returns the catalog columns of the table above for
all rows, then the maps and the P(k). The first `N` rows are the galaxies;
the rows after them are copies of the last galaxy with no weight in the
maps, so keep `[:N]`. [examples/compiled_catalog.py](../examples/compiled_catalog.py)
does this and saves, per seed, all galaxies with every column
(`simple_jax.files.save_galaxy_catalog`), the inputs and meshes
(`save_to_file`) and the P(k) (`save_power_spectra`) in SIMPLE's file
formats.

## What P0 and P2 are

The power spectra are in the units of the SIMPLE paper (its Figs. 3 and
4): the intensity in units of its mean, u_I = Ī, and the galaxies in
units of u_g = 1. So the intensity P0 and P2 are in u_I² (Mpc/h)³, the
cross P0 and P2 in u_I (Mpc/h)³ and the n_gal P0 and P2 in (Mpc/h)³
([Units](units.md)). In the code the maps are divided by their expected
mean (Ī and n̄(z), step 1 below). Nothing is subtracted from the power
spectra and nothing is corrected. Each step below is SIMPLE's (`Pk_multipoles` and the
methods it calls, `simple/simple.py`; the SIMPLE paper, Lujan Niemeyer et
al. 2023, ApJ 958, 4, arXiv:2307.08475); the code is in
`simple_jax/prepare.py` and `simple_jax/power_spectrum.py`.

1. **The maps are prepared.** With I the intensity map, Ī the mean
   intensity, n the noise map divided by Ī, W the mask (1 where observed,
   0 elsewhere; 1 everywhere without a mask) and n̄(z) the expected number
   density of the galaxy map in each slice along the line of sight:

   ```
   m   = I/Ī
   m   = m - T[m + n]     (sky-subtracted tracers only; T is the sky background)
   m   = m + n
   m   = m - (the mean of m over each slice along the line of sight)
   δ_I = W m
   δ_g = W [ n_gal / n̄(z) - 1 ]   (0 where n̄(z) = 0)
   ```

   Ī is the mean over the slices of the expected intensity of the selected
   galaxies (from the luminosity function, the flux limit and the
   cosmology), not the mean of the map; with a `min_flux` mesh it is the
   mean of the intensity map. The sky background T[...] is the map averaged
   over a disk of radius `footprint_radius` (an angle, converted to a
   comoving radius at the box's redshift) perpendicular to the line of
   sight; it includes the noise.

2. **Fourier transform.** For a box of volume V with N cells,

   ```
   δ̃(k) = (1/N) Σ_x δ(x) exp(-i k·x)
   P(k) = V Re[ δ̃_1(k) δ̃_2(k)* ]
   ```

   with δ_1 = δ_2 = δ_I for `intensity`, δ_g for `n_gal`, and δ_1 = δ_I,
   δ_2 = δ_g for `cross`.

3. **Multipoles in k bins.** The bins are `nkbin` bins of equal width from
   `kmin` to `kmax` (bin i is [e_i, e_i+1), the last one also includes
   kmax). With μ = |k_x| / |k| the cosine between k and the line of sight,
   and the means taken over all Fourier modes of the FFT grid whose |k| is
   in the bin,

   ```
   k  = mean of |k|
   P0 = mean of P(k)
   P2 = 5 × mean of P(k) L_2(μ),   L_2(μ) = (3μ² - 1) / 2
   ```

What this means when you compare P0 and P2 with a model:

* **Shot noise and pixel noise are included**, not subtracted. For the
  galaxy map without a mask this adds about 1/n̄ to P0 (n̄ in (h/Mpc)³).
* **The mask is not corrected for.** The masked maps are transformed as
  they are, with no division by the observed fraction of the volume and no
  deconvolution of the window.
* **The smoothing is not undone** (beam and spectral resolution), and the
  nearest-grid-point painting is neither deconvolved nor corrected for
  aliasing.

`simple_jax.model.Power_Spectrum_Model` gives the matching model P0 and P2
with these effects included, as SIMPLE's class of that name does (see the
[SIMPLE-interface tutorial](https://github.com/mlujnie/simple-jax/blob/main/examples/simple-interface-tutorial.ipynb)).
In redshift space the model is linear and the mocks are not: how far the
two agree, and the factor sinc(k_par Δ) that the model puts on the velocity
term, is in [Redshift space](rsd.md).

### The noise in the power spectra

The P0 and P2 of a mock contain the Poisson (shot) noise of the galaxies
and, for the intensity, the pixel noise. The model gives both:

```python
from simple_jax.model import Power_Spectrum_Model

model = Power_Spectrum_Model(inputs)       # the mock's input dictionary
noise = model.get_noise("intensity")       # or "n_gal", "cross", "sky_subtracted_intensity", "sky_subtracted_cross"
noise["k"], noise["P0"], noise["P2"]       # the noise in the model's P0 and P2 in each k bin
noise["P_shot"], noise["S_bar"]            # the levels of the Poisson and of the pixel noise
k, P0, P2 = model.get_model("intensity")   # signal plus noise: P0 - noise["P0"] is the signal
```

All are in the units of the P0 of that tracer: (Mpc/h)³ times Ī²
(intensity), Ī (cross) or 1 (n_gal).

* `P0` and `P2` are the noise as it is in the measured multipoles, with the
  smoothing, the sky subtraction and the masks applied. Subtract these
  from a measured P0, not the levels below. For `sky_subtracted_intensity`
  with a mask and a `sigma_noise` that changes from cell to cell within a
  slice (a mesh), the pixel noise in them is an average over random noise
  maps, with a random error: for 100 maps of 64 slices about 1 % rms of the
  pixel noise P0 in the lowest k bins, and about 1.5 % of it in P2 (see "The pixel noise of the
  sky-subtracted intensity" under "The power spectrum model" in
  [differences from SIMPLE](differences_from_simple.md)). One case is known
  to be wrong: with `do_model_shot_noise` and a mask, the noise of
  `sky_subtracted_intensity` is far off at low k (see "The noise of the
  sky-subtracted model with `do_model_shot_noise`" under "Kept as in
  SIMPLE" there).
* `P_shot` is the level of the Poisson noise before the smoothing: the mean
  over the slices along the line of sight (and over the mask) of the noise
  of each slice, which changes with redshift
  ([Conventions](conventions.md), section 3). `model.slice_inputs()`
  returns the values per slice.
* `S_bar` is the level of the pixel noise, (σ/Ī)² V_cell averaged over the
  cells with the mask, with σ = `sigma_noise` and V_cell = `mock.V_cell`,
  the cell volume in (Mpc/h)³. In the map unit squared it is σ² V_cell.
  Where it comes from: the noise n(x) of the N cells is independent with
  variance σ², the estimator's transform is ñ(k) = (1/N) Σ_x n(x) e^(−ik·x)
  and P = V |ñ|² with V the box volume (the estimator above), so
  ⟨|ñ(k)|²⟩ = (1/N²) Σ_x σ² = σ²/N and ⟨P⟩ = σ² V/N = σ² V_cell at every k.
  `sigma_noise` is the noise per cell, so for the same `sigma_noise` a
  mesh with cells of half the side has one eighth of the pixel-noise
  power.
* The noise `P0` is not this flat level in every bin, and `P2` is not 0,
  even without smoothing and mask. The derivation above is for the map
  before the estimator subtracts the mean of each slice along the line of
  sight from the intensity map. That subtraction sets the modes with
  k_perp = 0 (along the line of sight) to 0, the noise with them, and
  these modes are counted in the bins. So in a bin of n modes of which m
  have k_perp = 0, the noise P0 of the intensity and of the cross is
  (1 − m/n) (`P_shot` + `S_bar`). The lowest default bin of a cubic box
  holds the 6 modes (±1, 0, 0) k_f and the 12 modes (±1, ±1, 0) k_f and
  their permutations, n = 18, of which the m = 2 along the line of sight
  are removed: P0 = (16/18) × level = 0.8889 × level. The quadrupole is
  5 times the mean over the n modes of P L_2(μ), L_2(μ) = (3μ² − 1)/2; the
  sum of L_2 over the 18 modes is 0 and the two removed modes have
  L_2 = 1, so P2 = 5 × (0 − 2)/18 × level = −0.5556 × level. The model
  gives these numbers (128 Mpc/h box of 32³ cells, default bins, no
  smoothing, no mask, real space, intensity and cross: P0 / level 0.8889
  in the lowest bin and 0.9992 in the highest, P2 / level −0.5556 and
  −0.0038; simple-jax at the commit that added this paragraph). The noise
  of `n_gal`, whose map has no slice mean subtracted, is `P_shot` in every
  bin and its P2 is 0 there.
* With `do_model_shot_noise=True`, `noise["P_shot"]` is not one level but
  an array on the half grid of the real FFT (the Poisson noise of the
  random catalogs at every mode).

The attributes `im_shot_noise_model`, `ngal_shot_noise_model` and
`cross_shot_noise_model` of the model are not these levels: they belong to
SIMPLE's other noise model (`do_model_shot_noise=True`, the Poisson noise
of random catalogs) and are `None` without it.

The defaults, if not given: bins as wide as the fundamental mode 2π / L of
a cubic box, with edges at (i + ½) times that, from half of it up to the
largest edge that is not above the Nyquist frequency. No mode lies on such
an edge, and the k = 0 mode is in no bin. For a box that is not cubic, and
for how this differs from SIMPLE, see "Power spectra" in [inputs](inputs.md).

## `LognormalIntensityMock`

The SIMPLE-style class keeps the results on the instance, as numpy arrays
and astropy quantities in the units above:

| Attribute | What it is |
| --- | --- |
| `lim.cat` | the catalog, a dictionary of the columns of the table above |
| `lim.intensity_mesh`, `lim.noise_mesh` | the intensity and noise meshes, as in SIMPLE quantities in units of Ī: `.value` is the map divided by Ī, and the unit is Ī itself (e.g. 3.7e-23 erg/s/cm²/arcsec²/Å), so `.to(lim.unit)` gives the map in the map unit, in float32 as the mesh: use `lim.intensity_mesh.astype(np.float64).to(lim.unit)` before squaring an I_λ map (see above) |
| `lim.n_gal_mesh` | the galaxy mesh, a quantity in (h/Mpc)³ (SIMPLE's is in Mpc⁻³: `.to(u.Mpc**-3)` gives its values, and `.value` is 1/h³ times larger) |
| `lim.mean_intensity` | Ī, a quantity in the map unit |
| `lim.matter_mesh` | the generator's lognormal matter density δ_m, with `run_lognormal_simulation(output_matter=True)`; None otherwise |
| `lim.velocity_mesh` | the generator's velocity field, shape (n_0, n_1, n_2, 3), km/s, with `run_lognormal_simulation(output_velocity=True)`; None otherwise |

`lim.run()` returns the P(k) dictionary (`k`, `<tracer>_P0`, `_P2`, as
numpy arrays) and `lim.Pk_multipoles(tracer)` returns `(k, P0, P2)` of one
tracer. The files are HDF5, in SIMPLE's layout under `out_dir`, named with
`outfile_prefix`, and `<space>` is `rsd` with RSD and `realspace` without:

| File | Written by | Contents |
| --- | --- | --- |
| `pk/<space>/<prefix>_pk.h5` | `run()` (`save_results=True`), `Pk_multipoles(save=True)` | per tracer a group with `mean_k`, `monopole`, `quadrupole` |
| `lognormal/<space>/<prefix>_lim_instance.h5` | `run(save_meshes=True)`, `save_to_file` | the inputs and the meshes |
| `lognormal/<prefix>_lognormal_rlz0.h5` | `run(save_meshes=True)` | the catalog |
| `inputs/<prefix>_pk.h5` | `run_lognormal_simulation()` | the P(k) and f(k) computed from the cosmology (only if `input_pk_filename` or `f_growth_filename` is not given; with `input_pk_filename` and without `n_s` or `lnAs`, P is NaN: only the computed f(k) is used then) |
| `inputs/<prefix>_Rh_xi.h5`, `_pkG.h5`, `_mpkG.h5` | `run_lognormal_simulation()` | the generator's tables: ξ(r) and the Gaussian P_G(k) of the galaxies and of the matter |
| `lognormal/<prefix>_density_lognormal_rlz0.h5` | `run_lognormal_simulation(output_matter=True)` | `L_box` and `matter_mesh` |
| `lognormal/<prefix>_velocity_lognormal_rlz0.h5` | `run_lognormal_simulation(output_velocity=True)` | `L_box` and `velocity_mesh` (km/s) |

The two grids are on the mesh, which is the generator's grid: N_mesh
cubic cells, and `L_box` is `box_size` in Mpc/h.

In the P(k) file, the `unit` attribute of each monopole and quadrupole is,
as in SIMPLE, (Mpc/h)³ times Ī² (intensity), Ī (cross) or 1 (n_gal),
the units the numbers are in (see [Units](units.md)). The files load back with
`simple_jax.files.read_power_spectra(filename)` (P(k)) and
`LognormalIntensityMock.from_file(filename, catalog_filename)` (the mock,
its meshes and catalog); SIMPLE's files load the same way.

# The two classes, step by step

simple-jax has two classes. Both are made from SIMPLE's input dictionary, or
the name of a YAML file of it, and both run the same code:

* `simple_jax.mock.IntensityMock` is the **pipeline**. Each of its methods
  is one step: a pure function of its arguments and of the inputs. It keeps
  no results, writes no files and returns JAX arrays, so the steps can be
  chained under one `jax.jit`, run on a GPU, and run for many seeds at once
  (`run_batch`). Its settings cannot be changed after it is made.
* `simple_jax.simple_interface.LognormalIntensityMock` is **SIMPLE's
  class** (`simple/simple.py`) on top of the pipeline, which it keeps in
  `lim.mock`. Its methods have SIMPLE's names and arguments; each calls
  steps of the pipeline and keeps the result on the instance (`lim.cat`,
  `lim.intensity_mesh`, ...) as numpy arrays and astropy quantities, and
  writes SIMPLE's files. A name it does not have, such as `lim.box` or
  `lim.simulate`, is read from `lim.mock`.

This page lists, for a reader who knows SIMPLE, what each method does. The
physics of each step is SIMPLE's (the SIMPLE paper, Lujan Niemeyer et al.
2023, ApJ 958, 4, arXiv:2307.08475) and is not derived again here; where
simple-jax differs from SIMPLE, the row says so and names the entry of
[Differences from SIMPLE](differences_from_simple.md). Units: positions and
box in Mpc/h, velocities in km/s, luminosities in erg/s, fluxes in
erg/s/cm², n_gal in (h/Mpc)³, k in h/Mpc, P(k) in (Mpc/h)³ times u_I² (intensity), u_I
(cross) or 1 (n_gal) with u_I = ⟨I⟩, the intensity and noise maps in units
of the mean intensity I_mean, and I_mean in the map unit `mock.unit` (I_λ
in erg/s/cm²/arcsec²/Å, I_ν in Jy/sr, T_b in μK; see [Units](units.md)).

## How `run()` and `simulate()` walk through the same steps

Both make one mock for one seed with the same steps, in the same order:

| Step | `LognormalIntensityMock.run()` (stores each result) | `IntensityMock.simulate(seed)` (one pure function) |
| --- | --- | --- |
| 0. catalog of the generator | `run_lognormal_simulation()` → `lim.cat` = Position, Velocity | `draw_catalog(seed)` |
| 1. redshifts, luminosities, fluxes, cells | `assign_redshift_along_axis()`, `assign_luminosity()`, `assign_flux()`, `get_galaxy_indices(...)` → columns of `lim.cat` | `catalog(...)` (inside `padded_run`) |
| 2. selection | `apply_selection_function()` → `lim.cat["detected"]` | `detect(...)` (inside `catalog`) |
| 3. meshes | `paint_intensity_mesh()`, `paint_galaxy_mesh()` → `lim.intensity_mesh`, `lim.n_gal_mesh` | `intensity_map(...)`, `galaxy_map(...)` |
| 4. means | `lim.mean_intensity` (computed on access) | `I_mean(...)` (inside `intensity_map`), `n_bar()` |
| 5. noise | `get_intensity_noise_cube()` → `lim.noise_mesh` | `noise_cube(...)` |
| 6. power spectra | `multipoles(...)` of the meshes; saved by `save_power_spectra` | `multipoles`'s jitted core, `power_spectra(...)` |

`run()` goes through Python after each step: it converts the result to
numpy and astropy, keeps it, and pads the catalog again for the next step
(see `padded` below). `simulate` hands the whole chain to JAX at once, so
`jax.jit(mock.simulate)` compiles it into one program: 1.8 s per mock
against 5.7 s for `run(save_results=False)` at 64³ cells (simple-jax
dd9aafe, `rsd_full` without its mask, sigma_noise a number, 4-core CPU,
median of 3 calls after the first; project files `mock-split/`). For the same seed, `simulate` called op by op gives exactly the maps
and P(k) of `run_from_catalog` on `run_lognormal_simulation`'s catalog
(`test_batch.py`). `run()` makes the same catalog and gives the same P(k)
(on `rsd_full`, seed 1, no difference, at simple-jax main 2fbc1e5 with fix
plan PR 7a, JAX 0.12.0.1 and 0.12.1, x86-64 CPU; `test_run` in
`test_simple_interface.py` checks 1e-12 of the largest |P|). Compiled (`jax.jit(simulate)`, `run_batch`), a seed gave the same
mock in every check (CPU, JAX 0.12.0.1: `run_batch` at 64³ on
`realspace_paper_small_all`, seeds 1-50, P0 within 2.1e-7 of the largest;
the generator's density field and counts under `jax.jit` at 311³, seed 1).
`lognormal_field.lognormal` is jitted on its own for this: op by op, JAX
rounded exp(G − σ²/2) − 1 in two steps and XLA in one, and about half of the
cells of the float32 density field differed by one unit in the last place;
where that moved a cell's Poisson count by one, every later galaxy got
another position (3 of those 50 seeds, and at 311³). XLA may still round a
float32 result differently on another platform or JAX version, so a
compiled mock is not guaranteed to be the op-by-op one, and its statistics
are tested on their own (`test_jitted.py`). Any other chain of the steps can be jitted in
the same way, e.g. only the catalog and the intensity mesh in
`examples/partial_run.py`.

## `IntensityMock`: the steps

"Jit" says whether the step can be called inside the user's own `jax.jit`.
"Yes (jitted)" means the step calls a jitted function itself. A step that
needs a seed draws its random numbers from `catalog.stage_key(seed, stage)`,
one stream per stage (see [Differences from SIMPLE](differences_from_simple.md),
entry 1), so the same seed gives the same random numbers in every chain
(a compiled chain may still round a float32 result differently, see above).

### The generator

| Method | What it does | Inputs → outputs | Jit | In SIMPLE |
| --- | --- | --- | --- | --- |
| `draw_catalog(seed, rows=None)` | The lognormal galaxy catalog for this seed (the JAX port of lognormal_galaxies), with a fixed number of rows so that JAX knows the array sizes before it runs. The rows after the N galaxies are copies of the last galaxy, marked `real = False`. | seed → `{"Position" (rows, 3) Mpc/h, "Velocity" (rows, 3) km/s with RSD, else None, "real" (rows,) bool}`, N | yes | `run_lognormal_simulation` (the C++ lognormal_galaxies, `run_lognormal_simulation_cpp` and `load_lognormal_catalog_cpp`) |
| `generator_grids()` | The generator's tables that do not depend on the seed (Gaussian P_G(k) on the grid, the velocity factor with RSD), made once and kept in `_cache`. | → (shape, box, inputs, N_gal) | yes | inside lognormal_galaxies |
| `generator_inputs()` | The generator's input tables: the input P(k), the growth rate f(k) (from the files, or computed from the cosmology, entry 5) and aH. | → (k, P), (k, f), aH, computed tables or None | no (reads files) | the inputs SIMPLE writes for lognormal_galaxies |
| `N_gal`, `n_bar_gal`, `box_volume` | The expected number of galaxies n̄ V (rounded down, as SIMPLE gives the generator), the density n̄ of all galaxies (the luminosity function's integral) and the box volume. | → int; (h/Mpc)³; (Mpc/h)³ (quantities) | no (Python numbers) | the same names |

### Steps 1 and 2: the catalog

| Method | What it does | Inputs → outputs | Jit | In SIMPLE |
| --- | --- | --- | --- | --- |
| `luminosities(seed, n_gal)` | Draws n_gal luminosities from the luminosity function. The first n of a longer draw are the same, so padding does not change them. | seed, count → L (n_gal,) erg/s | yes | `assign_luminosity` |
| `redshifts(position, velocity, single)` | Each galaxy's redshift from its distance along the line of sight (x), or z_mid for all if `single`; with velocities also its RSD position x + v_x (1 + z)/H(z) and observed redshift. Without `single`, raises a ValueError if the box is not shorter along x than the comoving distance to 2 z_mid (`check_box_length`; only a mock made with `single_redshift` can have such a box). | positions (N, 3), velocities or None → `{"cosmo_redshift"[, "RSD_Position", "RSD_redshift"]}` | yes | `assign_redshift_along_axis`, `assign_single_redshift` |
| `cells(position)` | The cell of each galaxy (indices into the mesh). | positions (N, 3) → (N, 3) int | yes | `get_galaxy_indices` |
| `flux_limit(z)` | The flux limit S_lim at redshifts z: a number, or the table of S_lim(z) (from `min_flux` or `limit_ngal`, made in `__init__`); None without one. | z → S_lim erg/s/cm² | yes | `min_flux` (SIMPLE derives it from `limit_ngal` in `apply_selection_function`) |
| `detect(cat, seed=None)` | Whether each galaxy is detected: flux above S_lim, or, with a `min_flux` mesh and a `selection_function`, drawn with probability p(flux / S_lim). With a mesh, S_lim is that of the cell the galaxy is painted in. | catalog columns (flux, cosmo_redshift, cells), seed for p → (N,) bool | yes | `apply_selection_function` |
| `catalog(position, luminosity, velocity=None, seed=None)` | Steps 1 and 2 in one call: positions and velocities rounded to float32, redshifts, flux, the cells (real space, and the RSD cell with RSD) and `detected`. | positions, L, velocities (with RSD), seed → dictionary of catalog columns | yes | `assign_redshift_along_axis`, `assign_flux`, `get_galaxy_indices`, `apply_selection_function` together (with the luminosities given) |

### Steps 3 to 6: meshes, means, noise and P(k)

| Method | What it does | Inputs → outputs | Jit | In SIMPLE |
| --- | --- | --- | --- | --- |
| `intensity(L, z, V_cell_Mpc3)` | The intensity (or T_b) that a luminosity L at redshift z gives in a cell of volume V_cell_Mpc3: the painting weight of one galaxy. | L erg/s, z, V_cell_Mpc3 Mpc³ (without h: `mock.V_cell_Mpc3`, not `mock.V_cell`) → map unit | yes | inside `paint_intensity_mesh`, `intensity_per_luminosity_density` |
| `indices(cat)`, `selected(cat, tracer)` | The cells the maps are painted in (the RSD cells with RSD), and each galaxy's weight in a tracer's map: 1 if `galaxy_selection` selects it, else 0, and 0 for the padded copies. | catalog → (N, 3) int; (N,) | yes | inside `paint_*_mesh` |
| `intensity_map(cat, indices)` | Steps 3 and 4: paints the selected galaxies' intensity into the mesh, smooths it (Gaussian, or a top-hat along the line of sight) and divides it by the mean intensity I_mean (`I_mean`). | catalog, cells → mesh N_mesh float32 in units of I_mean, and I_mean (map unit) | yes (jitted) | `paint_intensity_mesh` |
| `galaxy_map(cat, indices)` | Step 3: paints the selected galaxies' number density n_gal (not smoothed). | catalog, cells → mesh N_mesh float32, (h/Mpc)³ | yes | `paint_galaxy_mesh` |
| `slice_redshifts()` | The redshift of each slice along the line of sight (z_mid in all with `single_redshift`). | → (N_mesh[0],) | yes | `redshift_mesh_axis` |
| `I_mean(I=None)` | Step 4: the mean intensity I_mean that the intensity and noise maps are in units of: expected from the luminosity function and the selection, or with a `min_flux` mesh the measured mean of the painted mesh I (in the map unit). | painted mesh (only with a `min_flux` mesh) → I_mean (map unit) | yes | `mean_intensity` |
| `n_bar()` | Step 4: the expected n̄ of each slice. | → n̄ (N_mesh[0],) (h/Mpc)³ | yes | `mean_ngal_per_redshift_mesh` (from `mean_intensity_per_redshift`) |
| `mesh_n_bar(z)` | With a `min_flux` mesh: the expected n̄ of each slice from the mesh and p(r), the mean over the slice's cells. | slice redshifts → (N_mesh[0],) (h/Mpc)³ | yes | `mean_intensity_per_redshift(..., use_mesh_means=False)` for n_gal |
| `noise_cube(seed, I_mean)` | Step 5: the pixel noise, normal numbers times sigma_noise / I_mean; 0 without `sigma_noise`. | seed, I_mean → mesh in units of I_mean | yes | `get_intensity_noise_cube` |
| `multipoles(intensity_mesh, n_gal_mesh, noise_mesh=0, tracers=None)` | Steps 4 and 6 on given meshes (the intensity and noise meshes in units of I_mean, as the steps return them): n̄, then each tracer's maps prepared (the galaxy map divided by n̄, noise added, mask, sky subtraction) and its monopole P0 and quadrupole P2 in k bins. | meshes → `{"k", "<tracer>_P0", "<tracer>_P2"}` | yes (jitted) | `Pk_multipoles` (with `_get_prepared_intensity_mesh`, `_get_prepared_n_gal_mesh`, `get_sky_background`, `bin_scipy`) |

### Whole runs

| Method | What it does | Inputs → outputs | Jit | In SIMPLE |
| --- | --- | --- | --- | --- |
| `padded_run(cat, seed=None, noise_mesh=None)` | Steps 1 to 6 on a padded catalog (copies of the last galaxy, `real = False`, weight 0 in the maps). Luminosities and noise are drawn with the seed unless given. | padded catalog, seed → catalog columns, maps (`intensity_mesh`, `noise_mesh`, `n_gal_mesh`, `mean_intensity`), P(k) | yes | the part of `run` after the catalog is made |
| `simulate(seed, rows=None)` | One whole mock: `draw_catalog`, then `padded_run`. If the generator made more galaxies than rows, it raises an error op by op, and the maps and P(k) are NaN compiled. | seed → maps, P(k), `N_galaxies` | yes | `run` (without files and without the catalog columns) |
| `run_batch(seeds)` | `simulate` for many seeds in one call (jitted `jax.vmap`, kept in `_cache`); runs again with more rows if a catalog did not fit. | seeds → each result with a first axis of len(seeds) | no (it jits itself) | none |
| `run_from_catalog(position, luminosity=None, noise_mesh=None, seed=None, velocity=None)` | Steps 1 to 6 on a given catalog of any length N: pads it to `catalog.padded_size(N)` rows (so that a new N rarely compiles again), runs `padded_run`, and keeps the first N rows. | catalog (numbers), seed → catalog columns (numpy, N rows), maps, P(k) | no (numpy padding) | `run(skip_lognormal=...)` on a given catalog |
| `padded(cat, keys)` | The padding of `run_from_catalog` and of SIMPLE's step methods. | columns of N rows → `catalog.padded_size(N)` rows and `real` | no (numpy) | none |

### Other names

| Method | What it is | In SIMPLE |
| --- | --- | --- |
| `units()`, `numbers(results)` | The unit of each result key; quantities turned into numbers in those units. | none |
| `in_physical_units(results)` | The results as astropy quantities in physical units: k in h/Mpc, P0 and P2 times Ī² (intensity) or Ī (cross) in the map unit (squared) times (Mpc/h)³, the intensity and noise maps times Ī in the map unit, in float64; the other keys with the units of `units()`. | none (SIMPLE's `Pk_multipoles` returns quantities in units of Ī) |
| `delta_redshift` | Half the box's redshift range. | the same name |
| The settings | Everything `__init__` reads from the inputs, e.g. `box`, `N_mesh`, `RSD`, `lf`, `S_lim`, `S_lim_table`, `S_lim_mesh`, `p_table`, `sigma_noise`, `s_par`, `s_perp`, `mask`, `tracers`, `kmin`, `kmax`, `nkbin`, `unit`, `input_dict`. They cannot be set after the mock is made, and the arrays `box_size`, `mask`, `S_lim_mesh`, `S_lim_table`, `p_table` and `sigma_noise` are read-only copies (a change of an array given in the inputs does not reach the mock). The dictionaries `input_dict`, `lf` and `galaxy_selection`, and the arrays in them, cannot be frozen; do not change them. | SIMPLE's attributes, which can be changed (see [Differences from SIMPLE](differences_from_simple.md), "Settings cannot be changed after the mock is made") |

## `LognormalIntensityMock`: SIMPLE's methods

Every method here has SIMPLE's name and arguments (SIMPLE a064a48). Its
inputs are the columns in `lim.cat` and the meshes on the instance; it pads
the catalog columns (`mock.padded`), calls the pipeline's steps, keeps the
first N rows and stores the result as quantities. The steps are those of
SIMPLE, so each method gives what SIMPLE's of the same name gives, up to the
differences named in the last column (all in
[Differences from SIMPLE](differences_from_simple.md); "Interface" means its
section "Interface differences").

### SIMPLE's step methods

| Method | Calls (pipeline steps) | Stores | Writes | Differs from SIMPLE |
| --- | --- | --- | --- | --- |
| `run_lognormal_simulation(output_velocity=False, output_matter=False)` | `generator_inputs`, then the generator (`lognormal_catalog.from_tables`) for `seed_lognormal` | `cat` = Position, Velocity; `pkG`; on request `matter_mesh`, `velocity_mesh` | `inputs/<prefix>_Rh_xi.h5`, `_pkG.h5`, `_mpkG.h5`, the computed `_pk.h5`; on request the grids under `lognormal/` | the JAX generator (results entries 1-5; Interface: "Generator", "Generator files", "Input tables") |
| `assign_redshift_along_axis(single=False)`, `assign_single_redshift()` | `redshifts` | `cat["cosmo_redshift"]`, with velocities `RSD_Position`, `RSD_redshift` | nothing | entry 7 (distances from JAX); Interface: "RSD columns", "`run`", "No steps run on their own" |
| `assign_luminosity()` | `luminosities(seed_lognormal, ...)` | `cat["luminosity"]` (erg/s) | nothing | entry 1 (JAX random numbers); Interface: "Attributes" (erg/s, SIMPLE: `luminosity_unit`) |
| `assign_flux()` | `catalog.flux` | `cat["flux"]` | nothing | Interface: "Arguments" (no `luminosity` argument) |
| `get_galaxy_indices(position, indices)` | `cells` | `cat[indices]` | nothing | none |
| `apply_selection_function()` | `detect(..., seed_lognormal)` | `cat["detected"]` | nothing | entry 1 (the probabilistic draw); `min_flux` from `limit_ngal` is set in `__init__` (Interface, "SIMPLE's other names") |
| `paint_intensity_mesh(position=None)` | `intensity_map`, `cells` | `intensity_mesh` (float32 quantity in units of the mean intensity, as SIMPLE's) | nothing | entry 6 (float32); Interface: "I_nu maps in Jy/sr", "RSD columns", "Arguments" |
| `paint_galaxy_mesh(position=None)` | `galaxy_map`, `cells` | `n_gal_mesh` | nothing | entry 6; Interface: "RSD columns" |
| `mean_intensity` (property) | `I_mean`; with a `min_flux` mesh the mean of `intensity_mesh` (for a mesh that `paint_intensity_mesh` or `from_file` made, the mean it was divided by) | nothing (computed on each access) | nothing | Interface: "Attributes" |
| `get_intensity_noise_cube()` | `mean_intensity`, `noise_cube(seed_lognormal, ...)` | `noise_mesh` (a quantity in units of the mean intensity; None without `sigma_noise`) | nothing | entry 1; Interface: "Attributes", "No steps run on their own" |
| `Pk_multipoles(tracer="intensity", save=False)` | `multipoles` of the meshes on the instance | nothing | with `save`, `pk/<rsd\|realspace>/<prefix>_pk.h5` | entries 6, 7; Interface: "No steps run on their own" |
| `run(skip_lognormal=False, save_meshes=False, save_results=True)` | all of the above, in SIMPLE's order (table at the top) | all of the above; `catalog_filename` | with `save_meshes`, `lognormal/<rsd\|realspace>/<prefix>_lim_instance.h5` and `lognormal/<prefix>_lognormal_rlz0.h5`; with `save_results`, the P(k) file | Interface: "`run`" (returns the P(k)) |

### Files

| Method | What it does | Differs from SIMPLE |
| --- | --- | --- |
| `save_to_file(filename, catalog_filename=None)`, `from_file(filename, catalog_filename=None)` | Save the inputs and meshes (and the catalog) in SIMPLE's file format, all HDF5, and load a mock from such a file (`simple_jax.files`). | entry 10; Interface: "Arguments" |
| `save_galaxy_catalog(...)`, `read_galaxy_catalog(catalog_filename)` | Save or read catalog columns, as SIMPLE. | entry 10 |
| `save_power_spectra(P)` | Adds P(k) to SIMPLE's P(k) file. | none |
| `output_filename(folder, ending)` | `out_dir/<folder>/<outfile_prefix><ending>`, SIMPLE's layout. | none |

### Helpers and SIMPLE's other names

| Method | What it does |
| --- | --- |
| `quantities(results)`, `unpadded(results)`, `meshes(tracers)` | Results as quantities in the map's units; the first N rows of padded results; the meshes as numbers for `multipoles`. |
| `N_gal_detected`, `n_gal_detected`, `n_bar_gal_mesh` | Counts and means of the catalog and meshes on the instance, as SIMPLE's. |
| `seed_lognormal`, `out_dir`, `outfile_prefix`, `space`, `catalog_filename` | The class's own inputs (they can be set; the seed is drawn as in SIMPLE if not given), the output subfolder (`rsd` or `realspace`), and the catalog file that `run(save_meshes=True)` wrote. `input_dict` is the pipeline's inputs with the current values of the first three: what `save_to_file` writes and `copy_info` copies, as SIMPLE. |
| SIMPLE's other attributes and methods: `lambda_restframe`, `dlambda`, `dnu`, `sigma_beam`, `do_spectral_smooth`, `do_angular_smooth`, `do_spectral_tophat_smooth`, `footprint_radius`, `verbose`, `min_flux_file`, `limit_ngal_file`, `sigma_noise_file`, `LOS`, `run_pk`, `obs_mask`, `nu_restframe`, `nuObs_mean`, `detection_probability`, `min_flux`, `min_flux_is_mesh`, `sigma_par`, `sigma_perp`, `copy_info`, `voxel_length`, `voxel_volume`, `k_Nyquist`, `redshift_mesh_axis`, `mean_redshift`, `minimum_distance`, `get_comoving_distance_per_delta_z`, `luminosity_function`, `log10_luminosity_function`, `luminosity_function_times_L`, `input_power_spectrum`, `intensity_per_luminosity_density`, `mean_selected_luminosity_moment`, `mean_intensity_per_redshift`, `mean_intensity_per_redshift_mesh`, `mean_ngal_per_redshift_mesh`, `_convert_input_dictionary` | Thin aliases of what the pipeline has, listed with their differences in [Differences from SIMPLE](differences_from_simple.md), Interface: "SIMPLE's other names". |
| `run_lognormal_simulation_cpp`, `load_lognormal_catalog_cpp`, `lognormal_bin_filename` | SIMPLE's C++ generator methods: deprecated, they warn (Interface: "Generator"). |

`simple_jax.model.Power_Spectrum_Model`, SIMPLE's model class, is a
subclass of `LognormalIntensityMock` (see
[Differences from SIMPLE](differences_from_simple.md), "The power spectrum
model"). Its methods for a user: `get_model(tracer)` (k, P0, P2 of signal
plus noise), `get_noise(tracer)` (the noise P0 and P2 per k bin and the
levels `P_shot` and `S_bar` of the Poisson and the pixel noise; not in
SIMPLE) and `slice_inputs()` (what the model uses per slice along the
line of sight: I(z)/⟨I⟩, the Poisson noise of the intensity and of the
cross power, n̄ and ⟨I⟩); see [Outputs](outputs.md), "The noise in the
power spectra". Its attributes `noise_maps` (100) and `noise_maps_seed` (0)
set the number of random noise maps and their seed for the pixel noise of
`sky_subtracted_intensity` with a mask and a `sigma_noise` mesh (see
[Inputs](inputs.md), "Mask and sky subtraction").

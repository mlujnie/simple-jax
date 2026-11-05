# Porting notes

The docstrings in `simple_jax` describe what the code does today. This page
keeps the history they used to carry: which version of SIMPLE or
lognormal_galaxies each module was copied from, later SIMPLE changes that the
port follows, decisions taken during the port, and where the numbers quoted
in the docstrings come from. Behaviour differences a user can see are in
[Differences from SIMPLE](differences_from_simple.md).

Unless a docstring says otherwise, "SIMPLE" means SIMPLE main a064a48
(<https://github.com/mlujnie/simple>), and "lognormal_galaxies" means its
branch `intensity-mapping` at bb7334c. "Config 1" is
`validation/configs/realspace_unsmoothed.yaml` (see the differences page).
PR numbers without a repository name are simple-jax pull requests; "SIMPLE #n"
are SIMPLE pull requests.

## Version each module was ported from

The port was written step by step, so different modules were copied from
different SIMPLE commits. The later SIMPLE changes listed here are the ones
the port follows; the validation compares every module with SIMPLE a064a48.

| Module | Copied from | Later changes followed |
| --- | --- | --- |
| `catalog` | SIMPLE b7dbdf2: assign_redshift_along_axis, assign_single_redshift, assign_luminosity, assign_flux, get_galaxy_indices | |
| `selection` | SIMPLE fb42ed3: apply_selection_function | limit_ngal branch as of SIMPLE #22, which made n(>L) and its root exact |
| `painting`, `smoothing` | SIMPLE fb42ed3 | |
| `noise` | SIMPLE fb42ed3: get_intensity_noise_cube, redshift_mesh_axis | none; in SIMPLE cda6b27 redshift_mesh_axis gives every slice z_mid in single-redshift mode, which the caller reproduces by passing z_mid * ones(n_x) |
| `prepare` | SIMPLE cda6b27: get_sky_background, _get_prepared_intensity_mesh, _get_prepared_n_gal_mesh | |
| `mean_intensity` | SIMPLE fb42ed3: mean_intensity_per_redshift, luminosity_function_times_L, n_bar_gal; SIMPLE a064a48: mean_selected_luminosity_moment | the n_gal map divided by the expected mean of a min_flux mesh since SIMPLE #21 |
| `power_spectrum` | SIMPLE b7dbdf2: get_kspec_cython, half_grid_weights, bin_scipy, Pk_multipoles; SIMPLE a064a48: bin_Pk_2d, bin_Pk_mu | half-grid weights of SIMPLE #12 |
| `pk_model` | SIMPLE 5b792a5: pk_3d_model.py | signed D in the cross power (SIMPLE #19, d9c291c, in a064a48); min_flux mesh and selection_function (SIMPLE #20, #21) |
| `mock` | SIMPLE 18264e6: LognormalIntensityMock.run | RSD, limit_ngal and the min_flux mesh as SIMPLE a064a48; all input forms of a064a48 |
| `simple_interface` | SIMPLE a064a48: LognormalIntensityMock's step methods, files and attribute names | in `mock` until the split of `mock.py` (simple-jax #92) |
| `model`, `files`, `tools` | SIMPLE a064a48 | |
| `gaussian_power`, `linear_power`, `lognormal_field`, `lognormal_catalog` | lognormal_galaxies bb7334c | |

Before SIMPLE #19, get_cross_model and get_cross_noise used
|D| = sqrt(D_sq_par D_sq_perp) for the cross power with top-hat smoothing
along the line of sight. This differs from the signed D only where
k_par s_par > 2 pi, beyond the Nyquist frequency unless s_par is more than
two cells.

SIMPLE's pk_3d_model never derives the flux limit from limit_ngal (found in
simple-jax #42); this is not fixed in SIMPLE, since limit_ngal is not used.

## Decisions taken during the port

Each was decided by the maintainer, on the date given.

* 2026-10-30, `gaussian_power`: copy the numerical choices of
  lognormal_galaxies' compute_xi.f90 and calc_pkG.cpp (spline, k cut, r
  tables, 5 significant digits), and change only the integration method.
* 2026-11-02, `linear_power`: the pivot of A_s is k0 = 0.05/Mpc (Planck's),
  not compute_pk's 0.002/Mpc.
* 2026-11-02 (step P16), `mock`: meshes, their Fourier transforms, positions,
  velocities and P(k) on the grid in float32; the rest in float64.
* 2026-11-03, `mock.run_lognormal_simulation`: the velocities are computed in
  every run, as SIMPLE's lognormal_galaxies does.
* 2026-11-04 (simple-jax #80), `mock`: I_nu maps are in Jy/sr, since SIMPLE's
  unit erg/s/cm^2/arcsec^2/Hz puts them near the float32 limit.

## Where the numbers in the docstrings come from

* `mock`: simulate and run_batch (one mock as a pure function of the seed,
  run over many seeds with jax.vmap) are step P15 of the plan (simple-jax #72
  and #82). run_batch's time per mock (rsd_full's settings without its mask,
  3.6 M galaxies, 4-core CPU) was measured in step F3 (simple-jax #86,
  project files f3-optimize/): 1.3 s at 64^3 (8 seeds per call), 1.6 s at
  128^3 (4 or 8 seeds), against 1.8 s and 2.3 s for jax.jit(simulate) one
  seed at a time. Since the switch to philox4x32 keys (simple-jax #88,
  project files philox/, measured again on one machine with main fc25b27
  and the Philox branch cc26132, median of 3 calls after the first):
  jax.jit(simulate) one seed at a time takes 1.09 s at 64^3, 1.54 s at
  128^3 and 3.60 s at 256^3 (with threefry2x32 1.54, 2.10 and 5.22 s),
  and run_batch 1.28-1.36 s at 64^3 (4 or 8 seeds; threefry2x32
  1.19-1.38 s) and 1.36-1.44 s at 128^3 (threefry2x32 1.39-1.40 s), with
  2-5 % less peak memory. Why run_batch gains nothing was not
  investigated (unexplained).

* `catalog`: the redshift table error of 8.7e-6 is for config 1.
* `files`: SIMPLE a064a48 loses the selection_function in from_file, so the
  expected n_gal per slice of a loaded mock is 0.960-0.963 of its value
  (SIMPLE a064a48 on the injected catalog of `validation/tests/test_files.py`,
  with realspace_probabilistic's min_flux mesh and selection_function). The
  1e-6 position error of SIMPLE's own files is checked in
  `validation/tests/test_save_load.py`.
* `linear_power`: the three neutrino simplifications move P by 1-2 % for
  config 1 (Planck18 with m_nu = [0, 0, 0.06] eV, z = 2.2245). These numbers
  come from the reviewer of simple-jax #66 and are unconfirmed.
* `lognormal_catalog`: the timings of the two Poisson samplers (where
  jax.random.poisson becomes faster) and the 3.3e-15 accuracy of the float64
  inversion were measured in simple-jax #77 (CPU, 4 cores, float64). The
  2.2 s vs 0.46 s per 128^3 field under jax.vmap was measured in simple-jax
  #82 (step P15, CPU). Step F3 runs each sampler in a while_loop instead of
  lax.cond: 0.31 s per field under jax.vmap at 128^3, the same counts bit
  for bit (project files f3-optimize/). The scatter of the mean of
  delta_g in catalog_rows was measured in #82, and the setup where N exceeds
  the rows (5 times rsd_full's P_lin, b = 2, 200 Mpc/h, 64^3) comes from its
  review. That the first N rows of positions do not depend on the number of
  rows is tested in `validation/tests/test_generator.py`.
* `lognormal_catalog`: two seed_lognormal values that share a mode seed in
  SIMPLE are shown in `validation/seeds.py`.
* `lognormal_field`: the C++ code's Nyquist velocities and odd-axis
  frequencies are tested in `validation/tests/test_velocities.py` and
  `validation/tests/test_lognormal_field.py`.

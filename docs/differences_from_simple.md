# Differences from SIMPLE

This page lists every known difference between simple-jax and
[SIMPLE](https://github.com/mlujnie/simple) that a user can see in the
results or the behaviour, with its reason, its size and where it was
measured. It compares simple-jax main 4429194 with SIMPLE main a064a48 and
lognormal_galaxies (branch `intensity-mapping`, bb7334c), the C++ generator
that SIMPLE calls.

simple-jax has no SIMPLE-style user class yet (planned). Until then, the
entries below are about the `simple_jax` modules and the JAX pipeline that
the validation runs from a seed (`validation/backends.py`, `run_jax`).
"Config 1" is `validation/configs/realspace_unsmoothed.yaml`: 64³ cells,
512 Mpc/h box, z = 2.2245, bias 1.5, Planck18 with one 0.06 eV neutrino
(`validation/inputs/example_cosmology.ecsv`), input P(k) from
`validation/inputs/example_pk.dat`, no mask, noise or smoothing.

Each entry gives what differs, why, how large the effect is and the source.
Numbers come from the scripts named in the source; "project files" are the
validation records of this port, not part of the repository. Papers and web
pages are cited as the module docstrings and PRs cite them; they were not
re-opened for this page.

## Differences in results

### 1. The same seed gives a different mock

* **What.** All random numbers come from `jax.random`, so a given
  `seed_lognormal` gives a different realization than SIMPLE: the Gaussian
  modes, the Poisson counts and the positions of the generator, the
  luminosities, the pixel noise and the probabilistic detections
  (`selection_function`). Each random step uses its own key,
  `jax.random.fold_in(jax.random.key(seed), stage)`, with the stage numbers
  in `simple_jax/catalog.py`. SIMPLE draws from numpy's and dask's global
  generators and from three mt19937 streams in lognormal_galaxies, seeded
  with three numbers that Python's `random.randint(1, 100000)` draws from
  `seed_lognormal`.
* **Why.** JAX has its own generator, so SIMPLE's streams cannot be
  reproduced. The keys also remove two weak points of SIMPLE: two values of
  `seed_lognormal` can share a lognormal_galaxies seed (only 10⁵ values),
  and SIMPLE's probabilistic selection draws from numpy's global state, so
  one extra draw between the luminosity draw and the selection would change
  the detections.
* **Size.** The distributions are the same. The statistical tests pass with
  the JAX pipeline and either generator: `test_realspace.py` on config 1 and
  `test_rsd.py` on `rsd_full`, 16 of 16, and the other translated configs,
  56 of 56 (simple-jax 0a7e054, SIMPLE a064a48). A seed gives the same mock
  with the same JAX version and platform; across JAX versions only the
  distribution is kept (jax 0.5.0 changed the values, see JAX's "API
  compatibility" page, "Numerics and randomness").
* **Source.** Catalog-stage plan, question 4 (Maja, 2026-10-29); simple-jax
  #25 (luminosities), #29 (modes), #36 (noise), #41 (counts, positions),
  #62 (detections), #61 (statistical tests; project files
  `jax-pipeline-seed/stat_*.txt`); seed collisions in `validation/seeds.py`.

### 2. The Nyquist velocity components are 0

* **What.** The JAX generator sets the component $\tilde{v}_i$ to 0 at the
  Nyquist index of axis i, for every even axis. lognormal_galaxies uses
  k_i = −k_N in x and y and +k_N in z there, so it keeps a Nyquist part of
  v_x and v_y off the k_z = 0 and k_z = k_N planes.
* **Why.** On the grid the Nyquist mode alternates in sign, so +k_N and
  −k_N describe it equally well and give opposite derivatives; the usual
  rule for odd derivatives sets that mode to 0 (Maja's decision, simple-jax
  #39; the docstring of `simple_jax/lognormal_field.py` cites Driscoll 2022,
  *FD and Spectral Methods for PDE*, Sec. 6.3).
* **Size.** On config 1's grid, zeroing the Nyquist components moves v by
  at most 12 % of the rms v of the C++ field (taking +k_N instead of −k_N in
  x and y would move it by 25 %, so the C++ choice is not better defined).
  In P(k) (RSD galaxies moved with both velocity fields, 20 seeds, config 1's
  grid, 37 bins from 0.01 to 0.39 h/Mpc, no mask, noise or smoothing): at
  most 7.7 % of σ per realization in P2 and 5.2 % in P0, and the mean
  difference is consistent with 0.
* **Source.** simple-jax #39; project files `velocities/nyquist_convention.py`,
  `velocities/review/nyquist_pk.py` (+ `_out.txt`).

### 3. P_G(k) is computed accurately (FFTLog)

* **What.** The Gaussian power spectrum P_G(k) and the correlation function
  ξ(r) it comes from are computed with FFTLog (Hamilton 2000, MNRAS 312,
  257) instead of lognormal_galaxies' double-exponential rule `intdeo`. All
  other numerical choices of `compute_xi` and `calc_pkG` are copied (k cut,
  r_max, grids, 5-digit ξ table, dropped rows).
* **Why.** `intdeo` misses its 1e-8 tolerance on these integrals; FFTLog
  agrees with QUADPACK to 1e-7 in P_G on the k range of config 1's grid
  (Maja's decision, 2026-10-30).
* **Size.** For config 1's input P(k), lognormal_galaxies' P_G is off by up
  to 1.3e-3 (rms 1.8e-4) for 0.012 ≤ k ≤ 0.68 h/Mpc, which moves the
  expected galaxy P(k) of config 1 by at most 3e-4 per bin. Below about
  k = 0.01 h/Mpc, used only by boxes larger than about 630 Mpc/h, the C++
  P_G is off by about 10 % at k = 0.001 h/Mpc (uncertain at the few-percent
  level).
* **Source.** simple-jax #23; `simple_jax/gaussian_power.py` docstring;
  project files `generator-tables/lognormal_galaxies_integration_error.md`.

### 4. Correct wavenumbers on odd grids

* **What.** For an axis with an odd number of cells n, lognormal_galaxies
  gives index (n − 1)/2 the frequency −(n + 1)/2 instead of +(n − 1)/2 in x
  and y, in the Gaussian modes and in the velocities. simple-jax uses the
  correct frequencies (`np.fft.fftfreq`).
* **Why.** It is a bug in the C++ code (integer division n/2).
* **Size.** About 1/n of the modes per odd axis get P_G at a wrong |k| (98
  of 863 modes on a 16 × 9 × 11 test grid). Only odd n_x or n_y are
  affected: an odd `N_mesh` maximum, or a non-cubic box. Cubic boxes with
  even N_mesh, such as every validation config, are not. The effect on P(k)
  was not measured.
* **Source.** simple-jax #29; project files
  `generator-tables/lognormal_galaxies_integration_error.md` (second part),
  `gaussian-field/review/odd_axis_check.py`.

### 5. The input P(k) from the cosmology takes A_s at 0.05/Mpc

* **What.** `simple_jax.linear_power` (a port of lognormal_galaxies'
  `eisensteinhubaonu/compute_pk`, which SIMPLE runs when a config gives no
  `input_pk_filename` or `f_growth_filename`) takes A_s from `lnAs` =
  ln(10¹⁰ A_s) at the pivot k0 = 0.05/Mpc. compute_pk, and so SIMPLE, take
  it at 0.002/Mpc.
* **Why.** Planck quotes A_s at 0.05/Mpc (Planck 2018 VI, A&A 641, A6,
  Sec. 2.1), so a Planck value can be given as it is (Maja's decision,
  2026-11-02).
* **Size.** For the same `lnAs`, P(k) is (0.05/0.002)^(1 − n_s) times
  SIMPLE's: 1.121 for n_s = 0.9645 (config 1). For Planck18 with
  ln(10¹⁰ A_s) = 3.047 and n_s = 0.9665, σ_8(z = 0) is 0.812 here and 0.769
  in SIMPLE (Planck 2018: 0.810). To reproduce SIMPLE, give
  A_s(0.05/Mpc) = A_s (0.05/0.002)^(n_s − 1), with A_s the amplitude given
  to SIMPLE. The tables are also written in full float64, where compute_pk
  prints 8 digits, and without the single-precision constants of the
  Fortran (P up to 5e-7). f(k) does not depend on A_s.
* **Not changed.** The massive neutrinos are treated as in SIMPLE, on
  purpose, to be fixed later (Maja, 2026-11-02; see "Kept as in SIMPLE").
* **Not wired in yet.** No simple-jax pipeline calls `linear_power` yet; the
  validation configs give both files.
* **Source.** simple-jax #66; `simple_jax/linear_power.py` docstring;
  project files `linear-power/omega_k_and_sigma8.py` (+ `_out.txt`),
  `linear-power/compare_compute_pk.py`.

### 6. float64 meshes and FFTs

* **What.** simple-jax computes everything in float64: every JAX module
  turns on `jax_enable_x64` when it is imported (the table modules use
  numpy in float64). SIMPLE casts its meshes to
  float32 pmesh fields (`make_map`) and sums D_min + x in float32 for the
  redshifts. The generator's positions and velocities stay float32 in both,
  as lognormal_galaxies writes them.
* **Why.** float64 first, to validate the port at float32 rounding; float32
  meshes and FFTs are planned (Maja's decision, 2026-11-02, step P16).
* **Size.** On the injected catalog of `validation/references/injection.h5`,
  JAX and SIMPLE agree to at most 9.6e-7 of the largest value in the meshes
  and P(k), 2.2e-7 in z and 4.5e-7 in flux (the maximum over
  `realspace_paper_small_all`, `_detected` and `_undetected`). SIMPLE's
  float32 sum alone moves z by 5.6e-7. The global switch also turns float64
  on for the user's own JAX code in the same Python, which is slow on many
  GPUs.
* **Source.** simple-jax #50, #56; project files `mock-pipeline/diffs_out.txt`,
  `mock-pipeline/README.md`; master plan, decision 3.

### 7. Distances and slice redshifts from JAX, not astropy

* **What.** D(z), D_L(z) and H(z) come from `simple_jax.cosmology`, a copy of
  astropy's FlatLambdaCDM and FlatwCDM with a Gauss–Legendre integral. The
  slice redshifts invert D(z) on a table of 10⁴ redshifts, where SIMPLE uses
  astropy's `z_at_value`. The catalog stage copies SIMPLE's interpolation
  tables (z(D) on N_mesh[0] nodes, D_L on 1000 nodes), so its coarse
  interpolation is the same as SIMPLE's.
* **Why.** So that the cosmology can enter JAX code (and be differentiated).
* **Size.** Galaxy by galaxy (float64 positions): 8e-15 in z, 4e-14 in
  flux, no cell differs. Slice redshifts: 8.9e-9 from `z_at_value`
  (`realspace_masked`), which moves the model's I(z)/⟨I⟩ by 1.9e-8.
* **Source.** simple-jax #15, #22, #36, #47; project files
  `catalog-step/pr22-review/`, `pk-model-port/compare_jax_out.txt`.

### 8. Unsorted tables are sorted

* **What.** A `min_flux` table of z and a `selection_function` table are
  sorted by their first column before use. Beyond the ends of a `min_flux`
  table, SIMPLE takes the first or last row, simple-jax the row with the
  smallest or largest z.
* **Size.** The two agree for every sorted table; no config has an unsorted
  one.
* **Source.** `simple_jax/mock.py` (comments in `__init__`); the project's
  list of items to check later, "Unsorted sigma_noise tables" (the same
  pattern in SIMPLE).

### 9. Fewer checks of bad input

* **What.** Outside its tables `jnp.interp` returns the end value, where
  SIMPLE's `interp1d` raises: a box longer than D(2 z_mid), or positions
  beyond the 0.1 margin of the z(D) table, give wrong redshifts without an
  error. NaN or infinite positions go into an arbitrary cell, where SIMPLE
  refuses them. Painting drops indices beyond the mesh and wraps negative
  ones without a check. In the other direction, the JAX generator raises an
  error where the C++ code would stop (|k| outside the P_G table) or take
  the square root of a negative P_G, and `limit_ngal` outside
  [0, n(>Lmin)] raises an error (SIMPLE raises above n(>Lmin)).
* **Size.** No result changes for valid input.
* **Source.** Docstrings of `simple_jax/catalog.py`, `painting.py`,
  `lognormal_field.py`; `simple_jax/mock.py` (`limit_ngal`).

## Dropped options

* **`calc_pk_lognormal`.** lognormal_galaxies' own P(k) of all galaxies is
  not computed; the option is dropped without a deprecation message (Maja,
  2026-11-02, master plan).

## Kept as in SIMPLE

These known issues of SIMPLE are copied on purpose, so that both codes give
the same results; each is on the project's list of items to check later
(not public).

* **Neutrinos in the input P(k) and f(k).** SIMPLE passes astropy's Om0
  without the massive neutrinos, and compute_pk uses N_nu = 3.046 where
  Eisenstein & Hu 1999 mean the number of massive species. Fixing them would
  move P by up to 1.0 % and 1.7 % for config 1 (reviewer of simple-jax #66, project files
  `linear-power/review/om0_nu.py`, `nnu.py`). Kept for now, to be fixed
  later (Maja, 2026-11-02).
* **aH given to the generator.** 100 √(Om0 (1+z)³ + Ode0)/(1+z), 0.25 %
  below a H(z) for config 1 (`validation/backends.py`, `lognormal_aH`).
* **RSD at the box ends** (catalog-stage plan, finding B). A galaxy that RSD
  moves across a line-of-sight end is painted at the other end with the z
  and flux of its own position: at most 1.25 % of P0 in `rsd_full` (simple-jax
  #33).
* **The flux ignores the peculiar velocity** (finding C); the size was not
  derived.
* Smaller ones: L_lim not clipped to [Lmin, Lmax]; 'undetected' without a
  flux limit; the cross noise c(z) on the intensity window.

## To be decided in later steps

These are not differences yet, because simple-jax has no user class or
model class; they are listed so that those steps decide them.

* **`delta_redshift` in single-redshift mode.** SIMPLE (since cda6b27)
  gives the box's true half width in z. simple-jax has no such output yet;
  the validation's JAX path returns 0 (`validation/tests/test_catalog.py`,
  simple-jax #40).
* **σ(z) given as a function in the noise model.** SIMPLE's
  `get_intensity_model` then uses the standard deviation of the drawn noise
  mesh in every cell; `simple_jax.pk_model` takes σ per cell from the
  caller.
* **aH** (above): the JAX pipeline could use a H(z) of the cosmology it
  uses for the displacement.
* **`limit_ngal` in the model.** SIMPLE's power spectrum model ignores
  `limit_ngal` (models every galaxy as detected; won't fix in SIMPLE).
  `simple_jax.pk_model` gets its windows from the caller, so the model class
  decides which flux limit it passes.

## Interface differences

To be filled in when the SIMPLE-style class is added (step P11).

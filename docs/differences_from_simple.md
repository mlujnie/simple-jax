# Differences from SIMPLE

This page lists every known difference between simple-jax and
[SIMPLE](https://github.com/mlujnie/simple) that a user can see in the
results or the behaviour, with its reason, its size and where it was
measured. It compares simple-jax main d140b21 with SIMPLE main a064a48 and
lognormal_galaxies (branch `intensity-mapping`, bb7334c), the C++ generator
that SIMPLE calls.

The entries on results are about the `simple_jax` modules and the JAX
pipeline that the validation runs from a seed (`validation/backends.py`,
`run_jax`). simple-jax's SIMPLE-style user class,
`simple_jax.simple_interface.LognormalIntensityMock`, runs the same
pipeline (`simple_jax.mock.IntensityMock`, see [the two classes](classes.md));
how its interface differs from SIMPLE's is listed at the end.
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
  `jax.random.fold_in(jax.random.key(seed, impl="philox4x32"), stage)`
  (`catalog.stage_key`), with the stage numbers in `simple_jax/catalog.py`. Since P16 the Gaussian modes and the noise
  are float32 draws, so a seed gives another realization than before
  (section 6). Since simple-jax #88 the keys use JAX's philox4x32 generator
  instead of its default, threefry2x32, so every seed again gives another
  realization (see "Random number generator" below). SIMPLE draws from numpy's and dask's global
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
  56 of 56 (simple-jax 0a7e054, SIMPLE a064a48); `test_realspace.py` on
  `realspace_limit_ngal` and `realspace_probabilistic` (the probabilistic
  detections), 18 of 18 (simple-jax dfea09d, SIMPLE a064a48); and with the
  C++ generator every statistical test of every config, 93 of 93 (simple-jax
  a411386, SIMPLE a064a48). With the Philox keys, every statistical test with
  the JAX pipeline and the JAX generator passes, 93 of 93 (simple-jax
  cc26132, #88). A seed gives the same mock
  with the same JAX version and platform (`run()`, `simulate` op by op,
  and compiled with `jax.jit` or `run_batch` gave the same mock in every
  check, but compiled this is not guaranteed, see "Many mocks in one call"
  below); across JAX versions only the
  distribution is kept (jax 0.5.0 changed the values, see JAX's "API
  compatibility" page, "Numerics and randomness"; jax 0.12.1 changed them
  again: its 64-bit Philox draws are others, so every float64 uniform is
  another number (see "Random number generator" below);
  `jax.random.poisson` keeps other samples for means of 10 or more; and
  a float32 `jax.random.normal`, the only kind simple-jax draws, changes
  slightly, by at most 2.1e-5 in a draw of 64³ numbers (a float64 normal
  with a Philox key is another number altogether)
  (JAX's change log, 0.12.1, for the Poisson and the float32 normal
  change; the 64-bit Philox change is not in it;
  all three measured with jax 0.12.0.1 and 0.12.1 on an x86-64 CPU, project
  files `pr-checks/simple-jax-quickstart-jax-0.12.1/`). The fast tests pass
  with both versions).
* **Random number generator.** philox4x32 is Philox4x32-10 of Salmon et
  al. (2011, "Parallel random numbers: as easy as 1, 2, 3", Proc. SC11,
  doi:10.1145/2063384.2063405). Their generators all pass TestU01's
  BigCrush (abstract). Philox4x32 passes all their tests (SmallCrush,
  Crush and BigCrush on many parallel streams, Sec. 2.2.1) already with 7
  rounds (Sec. 4.3). They recommend the 10-round version, with its extra
  rounds as a safety margin, for GPUs (Sec. 5). JAX's version gives
  Random123's known-answer test vectors for Philox4x32-10 (checked with
  jax 0.12, project files `philox/kat.py`; not a test here, as it needs
  JAX's private module).
  **Unverified:** the paper tested the generator's own output, the four
  32-bit words of each block in counter order. JAX makes its numbers from
  the blocks in another way (jax 0.12, `jax/_src/random/philox4x32.py`): a
  32-bit draw is the XOR of the four words of one block; a 64-bit draw
  (every float64 uniform) is made of the four words w0 to w3 of one block:
  up to jax 0.12.0.1 of the first two, w0 and w1, with the other two
  dropped; since jax 0.12.1 of w0 XOR w1 as its upper and w2 XOR w3 as its
  lower 32 bits; key(seed) is the first two words of the block with key
  0 at counter (seed_hi, seed_lo, 0, 0); fold_in(K, d) is the first two
  words of the block with key K at counter (0, 0, 0, d). That a fixed
  function of the blocks keeps their quality is an inference. Only the
  statistical tests here and weaker checks of 200 seeds × 7 stages
  (uniformity, correlations between neighbouring seeds and stages, bit
  frequencies; project files `philox/review/streams.py`, all pass; made
  before jax 0.12.1) support it. For the 64-bit draws of jax 0.12.1, checks
  of the same kind on 40 seeds × 7 stages with 2¹⁷ draws each (χ² of the
  float64 uniforms in 64 bins, lag-1 correlation, frequency of each bit,
  correlation between neighbouring seeds and stages) show nothing that
  stays with more draws: the lowest of the 280 χ² p-values is 2.0e-5
  (seed 11, stage 6; 0.41 with 2²² draws of that key), the largest of the
  240 correlations between stages has |z| = 3.88 (seed 30, stages 3 and 4;
  1.45 with 2²² draws), and seeds 41-80 give 2.6e-3 and 3.10 (x86-64 CPU;
  project files `pr-checks/simple-jax-quickstart-jax-0.12.1/streams64*`). (threefry2x32 also made a 32-bit draw as the XOR of its
  words.)
  Philox4x32 has a 64-bit key, as threefry2x32. On a CPU it made
  `jax.jit(simulate)` 27-31 % faster per mock, while `run_batch` stayed
  about as fast (see `docs/port_notes.md`). `jax.random.poisson`, which the generator uses
  for a grid with a mean of 500 or more, accepts only threefry2x32 keys,
  so it gets a threefry2x32 key made of two 32-bit words drawn with the
  Philox key (`lognormal_catalog.threefry_key`).
* **Source.** Catalog-stage plan, question 4 (Maja, 2026-10-29); simple-jax
  #25 (luminosities), #29 (modes), #36 (noise), #41 (counts, positions),
  #62 (detections), #61, #62, #67 (statistical tests; project files
  `jax-pipeline-seed/stat_*.txt`, `jax-pipeline-p9/stat_cpp_generator.txt`;
  `validation/TEST_PLAN.md`, "Backend mixing"); seed collisions in
  `validation/seeds.py`.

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
  at most 12 % (rms 2.5 %) of the rms v of the C++ field, 281 km/s (taking
  +k_N instead of −k_N in x and y would move it by up to 25 %, so the C++
  choice is not better defined). In P(k) (the same RSD galaxies moved with
  both velocity fields, 20 seeds, config 1's grid, 37 bins from 0.01 to
  0.39 h/Mpc, no mask, noise or smoothing), the difference per realization
  is on average 7.7 % of σ in P2 and 5.2 % in P0, in the worst bin. The
  mean difference over the 20 paired seeds is small but detectable: at most
  3.9e-3 of P2 and 3.9e-4 of P0 per bin, and at most 0.17 of the error of
  the mean of 50 realizations; a paired test gives χ² = 59.9 for 37 bins in
  P2 (p = 0.010) and 51.5 in P0 (p = 0.057), with the bins treated as
  independent.
* **Source.** simple-jax #39; project files `velocities/nyquist_convention.py`,
  `velocities/review/nyquist_pk.py` (+ `_out.txt`, `.npz`; the paired test
  from the `.npz`, by the reviewer of this page).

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
  to 1.3e-3 relative (rms 1.8e-4) for 0.012 ≤ k ≤ 0.68 h/Mpc, which moves the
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

### 5. The input P(k) and f(k) from the cosmology: the pivot of A_s, neutrinos, constants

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
  ln(10¹⁰ A_s) = 3.047 and n_s = 0.9665, σ_8(z = 0) was 0.812 with this
  pivot and 0.769 with SIMPLE's, at simple-jax 40e4496 (Planck 2018:
  0.810; for σ_8 since the neutrino changes see below). To reproduce SIMPLE, give
  A_s(0.05/Mpc) = A_s (0.05/0.002)^(n_s − 1), with A_s the amplitude given
  to SIMPLE. The tables are also written in full float64, where compute_pk
  prints 8 digits, and without the single-precision constants of the
  Fortran (P up to 5e-7). f(k) does not depend on A_s.
  The mocks of the SIMPLE paper (arXiv:2307.08475) were made with SIMPLE,
  so with A_s taken at 0.002/Mpc: their P(k) is 1 − 1/1.121 = 11 % below
  the P(k) that the paper's ln(10¹⁰ A_s) = 3.094 gives at Planck's pivot
  (a factor (0.002/0.05)^(1 − n_s) = 0.892 for n_s = 0.9645).
* **Massive neutrinos, T_CMB and constants.** Since the pre-publication
  audit (findings C4 and C2), `simple_jax.linear_power` differs from
  compute_pk as SIMPLE runs it in five more points (`linear_power.py`
  docstring):
  * Om0 includes the massive neutrinos, Om0(astropy) + m_ν / 93.1 eV / h²,
    as compute_pk asks for; SIMPLE gives it astropy's Om0, which leaves
    them out.
  * N_ν is the number of massive neutrino species (Eisenstein & Hu 1999,
    ApJ 511, 5, Sec. 2), where compute_pk has 3.046.
  * α_ν is Eisenstein & Hu 1999, Eq. 15 as published, with N_ν in the
    denominator; Wayne Hu's power.f, which compute_pk uses, has it without
    N_ν. The two are the same for N_ν = 1.
  * T_CMB is astropy's `Tcmb0`, where compute_pk has 2.726 K, and 2.725 K
    in one of its three transfer functions.
  * c/H0 = 2997.92458 Mpc/h and π are exact, where compute_pk has 2998 and
    3.14159.

  Size, for astropy's Planck18 (m_ν = [0, 0, 0.06] eV, Tcmb0 = 2.7255 K),
  n_s = 0.9665, ln(10¹⁰ A_s) = 3.047, 61 k from 10⁻³ to 1 h/Mpc, against
  simple-jax 40e4496, which had compute_pk's choices: P changes by −2.1 %
  to +1.7 % at z = 0 and by −2.4 % to +1.4 % at z = 2.2245, and f grows by
  0.0009 to 0.0019. One at a time at z = 2.2245: Om0 with the neutrinos
  −0.7 % to +1.0 % in P and +0.0009 in f; N_ν = 1 −1.8 % to +0.7 % and up
  to +0.0010; Tcmb0 up to +0.11 % and no change of f. The exact constants
  lower P by 0.010 % ((2997.92458/2998)⁴ (π/3.14159)² − 1 = −9.9e-5). With compute_pk's N_ν = 3.046, the published Eq. 15
  and the single T_CMB would raise P by up to 2.1 % (not used: N_ν is 1
  here).
  Against CAMB 2.0.5 for the same inputs (one massive species, N_ν = 1),
  P at k = 10⁻³ h/Mpc is now 0.06 % (z = 0) and 0.02 % (z = 2.2245) low,
  where it was 1.1 % and 1.5 % high, and f at z = 2.2245 is between 0.04 %
  below and 0.05 % above (was up to 0.17 % low; CAMB's f from its P at
  z (1 ± 0.01)). The shape stays that of the fitting formulae: up to 6.7 %
  above CAMB near k = 0.1 h/Mpc and 2.0 % below near 0.02 h/Mpc, and
  σ_8(z = 0) = 0.8176 against CAMB's 0.8100 (0.94 % high; 0.26 % before)
  (`validation/tests/test_linear_power.py`, module docstring and
  `test_against_camb`).

  This comparison does not test Eq. 15, because for N_ν = 1 its published
  form and power.f's are the same number. For two and three species of
  equal mass the published form is not the closer one to CAMB (simple-jax
  2a5cb5d against CAMB 2.0.5; flat ΛCDM with H0 = 67.66, Om0 = 0.30966,
  Ob0 = 0.04897, Tcmb0 = 2.7255 K, Neff = 3.046, n_s = 0.9665,
  ln(10¹⁰ A_s) = 3.047; 61 k from 10⁻³ to 1 h/Mpc, z = 2.2245; found by the
  reviewer of simple-jax #127 and rerun by the author, script
  `repro/pkg3/eq15_camb_checker.py` in the project files):

  | m_ν [eV] | P / P_CAMB − 1 at k = 10⁻³ h/Mpc | published Eq. 15: largest, rms for k ≥ 0.05 h/Mpc | power.f's form: largest, rms for k ≥ 0.05 h/Mpc |
  | --- | --- | --- | --- |
  | 3 × 0.1 | −2.4 % | +6.3 %, 2.6 % | +3.5 %, 2.1 % |
  | 2 × 0.15 | −1.5 % | +6.0 %, 2.2 % | +4.4 %, 1.8 % |
  | 3 × 0.04 | −0.8 % | +7.1 %, 3.0 % | +5.3 %, 1.9 % |

  The difference between the two forms is inside the error of the fitting
  formulae themselves. Eq. 15 is kept as published (decision D4 of the fix
  plan). The amplitude at low k is also up to 2.4 % from CAMB for these
  cosmologies, so neither the shape nor the amplitude of this P(k) is that
  of a Boltzmann code: we strongly recommend tables from CAMB or CLASS.
* **A w that changes with redshift is refused.** compute_pk's growth
  equation has a constant dark-energy equation of state w, and SIMPLE gives
  it w(z) of the box (`simple/simple.py`, `run_lognormal_simulation_cpp`).
  For a cosmology whose w changes with redshift this is not its growth: for
  flat w0waCDM with w0 = −0.9, wa = −0.5 (H0 = 67.66 km/s/Mpc, Om0 = 0.31,
  no radiation), f is 1.1, 2.3 and 0.9 % too large at z = 0.3, 1 and
  2.2245, and P 1.6 % too small, 1.1 % and 0.5 % too large, against the
  growth equation with astropy's E(z) (simple-jax 40e4496, `growth` of
  `simple_jax/linear_power.py`; script `R1/t4_aH.py` of the pre-publication
  audit, finding W6). simple-jax raises an error for such a cosmology
  unless both `input_pk_filename` and `f_growth_filename` are given
  (`linear_power.check_cosmology`, called when the mock is made;
  `test_linear_power.py::test_w_changing_with_redshift_needs_tables`). The
  growth equation was not extended (Maja, November 2026).
* **Where it is used.** Both classes compute P(k) and f(k) with it when
  `input_pk_filename` or `f_growth_filename` is not given
  (`IntensityMock.generator_inputs`, since step P11a, #70). The validation
  configs give both files, so the statistical tests do not use it.
* **Source.** simple-jax #66; `simple_jax/linear_power.py` docstring;
  project files `linear-power/omega_k_and_sigma8.py` (+ `_out.txt`),
  `linear-power/compare_compute_pk.py`.

### 6. float32 meshes and FFTs, float64 k and tables

* **What.** Since step P16 (Maja's decision, 2026-11-02), the meshes, their
  FFTs, the generator's fields, the positions and velocities and P(k) on
  the grid are float32, as in SIMPLE; the k grid, the binned sums, the
  tables and integrals and the other catalog columns are float64, as is
  the generator's Poisson inversion. Every JAX module turns on
  `jax_enable_x64` when it is imported, for the float64 parts. SIMPLE
  sums D_min + x in float32 for the redshifts, and computes the cell size
  L/n of the k grid in float32 (`get_kspec_cython` takes the box lengths
  as C floats, `simple/tools.pyx:545`). XLA sets float32 numbers below
  1.2e-38 to 0, where numpy keeps them, so I_nu maps are in Jy/sr (see
  "I_nu maps in Jy/sr" under the interface differences). Positions and
  velocities given in float64 are rounded to float32 before every step, so
  the stored Position gives the cells and redshifts that were painted. A
  seed gives a different JAX realization than simple-jax did before P16
  (the Gaussian modes and the noise are now drawn by float32
  `jax.random.normal`; see section 1).
* **Why.** Memory of the large meshes (the plan's step P16): on CPU at
  256³ (512 Mpc/h box, 3.6 M galaxies) each step's peak memory is 0.70-0.79
  of float64's, and the wall time about the same (0.77-1.00); the GPU gain
  is not measured. The port was first validated in float64.
* **Size.** On the injected catalog of `validation/references/injection.h5`,
  JAX and SIMPLE agree to at most 1.0e-6 of the largest value in the
  meshes and P(k) over all thirteen injection runs (1.2e-6 in float64
  before P16), and per galaxy to 2.2e-7 relative in z and 4.5e-7 in flux.
  SIMPLE's float32 sum moves z by 5.6e-7 (absolute). k agrees to about
  1e-16 where L/n is exact in float32 (512/64, 622/311) and differs by up
  to about 3e-8 relative where it is not (e.g. 512/31). The global switch
  also turns float64 on for the user's own JAX code in the same Python,
  which is slow on many GPUs.
* **Source.** simple-jax #50, #56, #80;
  `simple_jax/power_spectrum.py` (`k_grid`); project files
  `float32/injection_diffs_branch_out.txt`, `float32/profile/bench_summary_out.txt`, `mock-pipeline/diffs_out.txt`,
  `mock-pipeline/review/per_galaxy_out.txt`; master plan, decision 3.

### 7. Distances and slice redshifts from tables of astropy's values

* **What.** The cosmology is any astropy cosmology, as in SIMPLE. For the
  JAX code, `simple_jax.cosmology` evaluates astropy's H(z), D(z) and D_L(z)
  once per mock, every 10⁻³ in z from −0.1 to 2 z_mid + 0.1, and interpolates
  them with cubic splines; SIMPLE calls astropy directly. The slice
  redshifts invert D(z) on a table of 10⁴ redshifts, where SIMPLE uses
  astropy's `z_at_value`. The catalog stage copies two of SIMPLE's
  interpolation tables (the box's half width dz on 1000 nodes, D_L on 1000
  nodes), so their coarse interpolation is the same as SIMPLE's. It does
  not copy the third, SIMPLE's z(D) table for the galaxy redshifts: see
  entry 19.
* **Why.** astropy cannot run inside `jax.jit`. A table keeps astropy as
  the only source of the cosmology, so that these tables can be made for
  every astropy cosmology (w0waCDM, curved universes, a user's own class;
  the computed P(k) and f(k) need a constant w, see entry 5). Gradients with respect
  to the cosmological parameters are not available. Until simple-jax #98,
  `simple_jax.cosmology` was a differentiable JAX copy of astropy's
  FlatLambdaCDM and FlatwCDM, which refused every other cosmology; Maja
  chose the tables on 2026-11-06.
* **Size.** The splines agree with astropy to 1.7e-13 relative in H, D and
  D_L above z = 0.05, and to 5e-11 Mpc at all z, for z_mid = 2.2245 and
  the eight cosmologies of `test_cosmology.py` (flat, open and closed;
  ΛCDM, wCDM, w0waCDM, wpwaCDM, w0wzCDM). Making the tables takes 0.04 to
  0.14 s per mock. For z_mid = 6 (tables to z = 12.1) D differs from astropy by up
  to 1e-10, which is astropy's own integration error there: a more precise
  integral of astropy's 1/E(z) is 5e-11 from the spline and 1.4e-10 from
  astropy. Against the earlier JAX copy, on 20,000 test galaxies of three
  configs: 4e-15 in z, 4e-14 in flux, no cell or detection differs. That
  copy agreed with SIMPLE galaxy by galaxy to 8e-15 in z and 4e-14 in flux,
  and in the slice redshifts to 8.9e-9 from `z_at_value`, which moves the
  model's per-slice inputs (I(z)/⟨I⟩, n̄, the shot noise P_shot and the
  cross noise) by up to 1e-7 relative over the eight setups compared
  (largest: P_shot of the intensity for `realspace_paper_small_undetected`;
  run at P5b, simple-jax #52, against SIMPLE 5b792a5).
* **Source.** simple-jax #15, #22, #36, #47, #52, #98; project files
  `astropy-cosmology/`, `catalog-step/pr22-review/`,
  `pk-model-port/compare_jax_out.txt`.

### 8. An unsorted `min_flux` table

* **What.** Beyond the ends of a `min_flux` table of z, SIMPLE takes its
  first or last row (`simple/simple.py:784-789`), simple-jax the row with
  the smallest or largest z.
* **Size.** The two agree for every table sorted by z; no config has an
  unsorted one.
* **Source.** `simple_jax/mock.py` (comments in `__init__`); the project's
  list of items to check later, "Unsorted sigma_noise tables" (the same
  pattern in SIMPLE).

### 9. Fewer checks of bad input

* **What.** Outside its tables `jnp.interp` returns the end value, where
  SIMPLE's `interp1d` raises: a position whose distance is outside the
  cosmology tables (z < −0.1 or z > 2 z_mid + 0.1) gets the redshift NaN
  without an error. (A box that is not shorter
  along the line of sight than the comoving distance D(2 z_mid), which
  would reach z ≤ 0, raises an error when the mock is made, unless
  `single_redshift` is set; on a mock made with `single_redshift`, asking
  for the redshifts along the line of sight, `assign_redshift_along_axis()`
  or `redshifts(..., single=False)`, raises the same error. `redshift` ≤ 0,
  `kmin` ≥ `kmax` and `Lmin` ≥ `Lmax` raise too, and `kmax` above the
  Nyquist frequency gives a warning.) NaN or infinite positions go into an
  arbitrary cell, where SIMPLE refuses them. Painting drops indices beyond the mesh and wraps negative
  ones without a check. In the other direction, the JAX generator raises an
  error where the C++ code would stop (|k| outside the P_G table) or take
  the square root of a negative P_G, and `limit_ngal` outside
  [0, n(>Lmin)] raises an error (SIMPLE raises above n(>Lmin)).
* **Size.** No result changes for valid input.
* **Source.** Docstrings of `simple_jax/catalog.py`, `painting.py`,
  `lognormal_field.py`; `simple_jax/mock.py` (`limit_ngal`).

### 10. Saved mock files

* **What.** `simple_jax.files` writes and reads SIMPLE's mock, catalog and
  power spectrum files, with four differences in the mock file:
  * the luminosity function is written as the table it was given, not
    evaluated on 10⁴ luminosities from Lmin to 1e10 Lmin (both are
    interpolated in log L and log dn/dL when read);
  * `selection_function` is written (its file name). SIMPLE a064a48 does
    not write it, so SIMPLE's `from_file` loses the detection probability p;
  * a flux limit derived from `limit_ngal` is written as `min_flux` (a
    number), where SIMPLE writes a table `<filename>_min_flux.ecsv`;
  * only the input parameters are written, which is all that `from_file`
    reads; SIMPLE writes every attribute of its instance;
  * the unit attribute of the intensity and noise meshes, which is the
    mean intensity that they are in units of, has all digits of it; SIMPLE
    writes six (see [Units](units.md), "Files").

  When it reads a luminosity function that SIMPLE saved, simple-jax leaves
  out the subnormal dn/dL (below 2.2e-308) at its far end, since JAX on a
  CPU sets them to 0.
* **Why.** So that a loaded mock is the same mock.
* **Size.** Without p, SIMPLE's loaded mock has 0.960 to 0.963 of the
  expected n_gal per slice that the n_gal map is divided by (SIMPLE a064a48,
  injected catalog of `validation/tests/test_files.py` with
  `realspace_probabilistic`'s `min_flux` mesh and `selection_function`).
  The positions come back to 3e-16 here and 1e-6 off in SIMPLE's own files.
  That depends on the astropy version (how it writes Mpc/h), not on the
  code.
* **Source.** simple-jax #64; `simple_jax/files.py` and
  `simple_jax/mean_intensity.py` (`luminosity_function_table`) docstrings;
  project files `jax-save-load/simple_drops_selection_function.py`
  (+ `_out.txt`).

### 11. The luminosity limit of a flux limit is clipped to [Lmin, Lmax]

* **What.** For a flux limit that is a number or a function of z (also one
  derived from `limit_ngal`), SIMPLE 25add5b integrates the luminosity
  function from L_lim(z) = 4π D_L(z)² S_lim(z) to Lmax for the detected
  galaxies, and from Lmin to L_lim(z) for the undetected ones, also where
  L_lim lies below Lmin or above Lmax (`simple/simple.py`,
  `mean_intensity_per_redshift`; `simple/pk_3d_model.py`,
  `intensity_shot_noise_per_slice`). The mock has no galaxies there. With
  L_lim below Lmin, the expected n̄ of the detected galaxies, which the
  galaxy map is divided by, is then larger than the density of all
  galaxies, and n̄ and the mean intensity of the undetected ones are
  negative. simple-jax clips L_lim to [Lmin, Lmax]
  (`simple_jax.mean_intensity.clip_limit`), as both codes do for a
  `min_flux` mesh: a limit below Lmin detects all galaxies, one above Lmax
  none. This is not a difference from a SIMPLE that includes
  SIMPLE #26, which clips it in the same way.
* **Size.** None where L_lim is inside [Lmin, Lmax] in every slice, as in
  every validation config (their stored references did not change with the
  clipping). Otherwise large. Measured with simple-jax 40e4496, which had
  SIMPLE's integrals, and with the clipping (simple-jax #122): astropy's
  Planck18, z = 2 in every slice (`single_redshift`), 128 Mpc/h box, 32³
  cells, bias 1.5, no RSD, noise, mask or smoothing; Schechter luminosity
  function (L* = 4.87e42 erg/s, φ* = 3.37e-4 Mpc⁻³, α = −1.8) from
  Lmin = 2e41 erg/s, whose flux at z = 2 is 6.59e-18 erg/s/cm²; galaxy map
  of the detected galaxies. For S_lim = 1e-18 and 1e-19 erg/s/cm², the
  unclipped n̄ is 2.36e-2 and 1.67e-1 Mpc⁻³, against 4.37e-3 Mpc⁻³ of all
  galaxies, which the mock has (5.4 and 38 times too large); the galaxy P0
  is too small by the square of that, e.g. by 1460 in every bin for
  S_lim = 1e-19 erg/s/cm² (seed 1, 7 bins from k = 0.05 to 0.75 h/Mpc).
* **Source.** `simple_jax/mean_intensity.py` (module docstring,
  `clip_limit`); `validation/tests/test_flux_limit_range.py`; simple-jax
  #122; the pre-publication audit of simple-jax c48cfd5 (finding W3,
  project files `simple-jax-audit-fable/repro/R1/t2_edge.py` and
  `R4/llim.py`).

### 12. aH given to the generator

* **What.** The generator turns its displacements (Mpc/h) into velocities
  (km/s) with the factor aH f(k). simple-jax gives it
  aH = H(z_mid) / h / (1 + z_mid) of the mock's astropy cosmology, in km/s
  per Mpc/h (`simple_jax/mock.py`, `generator_inputs`). SIMPLE before
  b73e7d5 (the merge of mlujnie/simple#24) gives lognormal_galaxies
  100 √(Om0 (1+z)³ + Ode0)/(1+z)
  (`simple/simple.py`, `run_lognormal_simulation_cpp`), which is a H(z) / h
  only for flat ΛCDM without radiation and massive neutrinos. Since
  mlujnie/simple#24 (merged on 2026-12-03 as b73e7d5) SIMPLE gives
  the same aH as simple-jax, so this is no longer a difference from the
  current SIMPLE.
* **Why.** Both codes then move each galaxy along the line of sight by
  v_x (1 + z) / H(z) with astropy's H(z). With SIMPLE's aH the displacement
  is the generator's times aH(SIMPLE) / aH(cosmology), so the redshift-space
  distortions belong to a growth rate f that is wrong by this factor (found
  by the pre-publication audit of simple-jax c48cfd5, finding W5).
* **Size.** aH(SIMPLE) / aH(cosmology) − 1 at z = 2.2245: −0.25 % for
  config 1's cosmology (103.187 against 103.448 km/s/(Mpc/h)) and for
  astropy's Planck18; for H0 = 67.66 km/s/Mpc, Om0 = 0.31 and no radiation:
  −3.0 % for flat wCDM with w = −0.8, +1.6 % with w = −1.2, −2.3 % for
  ΛCDM with Ω_k = +0.05 (Ode0 = 0.64) and +2.4 % with Ω_k = −0.05
  (Ode0 = 0.74) (astropy 8.0.2; the cosmologies of
  `validation/tests/test_cosmology.py::test_aH`). The galaxy velocities and
  the RSD displacements change by the inverse factor; real-space mocks do
  not change. The change of P(k) in redshift space was not measured. An
  estimate from linear Kaiser theory, not from a mock (no cell-size or
  lognormal effect): the displacement scales with f, so with config 1's
  bias 1.5 and f = 0.962 (the smallest value of the config's f(k) table,
  which reaches 0.965; β = f/b = 0.641), a displacement 0.253 % larger
  changes the galaxy P0 ∝ 1 + 2β/3 + β²/5 by +0.10 % and P2 ∝ 4β/3 + 4β²/7
  by +0.31 %. The
  stored reference ensembles `validation/references/rsd_full.h5` and
  `generator_only.h5` were first made with SIMPLE's old aH (0.25 % smaller)
  and were remade with SIMPLE f346248 (`validation/references/CHANGELOG.md`,
  2026-12-04). Measured there, on the same 50 seeds: the mean P0 of n_gal,
  intensity and cross rose by 0.08 to 0.09 % and the mean P2 by 0.33 to
  0.38 % (medians of the relative change over the 18 bins below k_N/2),
  close to this estimate. The statistical
  test that compares with the first (`validation/tests/test_rsd.py`)
  detects a displacement scaled by 1.05 only in part (see its docstring).
  With a SIMPLE before b73e7d5, the two mixed combinations of the
  validation carry both values: with `--pipeline reference --generator jax`
  the JAX generator gets the cosmology's aH inside SIMPLE, and with
  `--pipeline jax --generator cpp` the JAX pipeline gets velocities made
  with SIMPLE's aH (`validation/backends.py`).
* **Source.** `validation/tests/test_cosmology.py::test_aH`; the same fix
  in SIMPLE is mlujnie/simple #24.

### 13. The mesh must have cubic cells, and the generator works on it

* **What.** simple-jax raises an error unless the three cell sizes
  `box_size / N_mesh` agree to a relative 10⁻⁹, and its generator draws the
  density field and the galaxies on that mesh (`N_mesh` cells in
  `box_size`). A non-cubic box with cubic cells is allowed. SIMPLE accepts
  any `box_size` and `N_mesh` and gives lognormal_galaxies the three box
  lengths and max(N_mesh), from which the C++ code makes its own grid of
  cubic cells of side D = max(L_i) / max(N_mesh) with
  n_i = ceil(max(N_mesh) L_i / max(L_i)) cells (gen_Poisson_mock_LogNormal.cpp
  bb7334c, lines 115 to 131). `simple_jax.lognormal_field.grid` keeps that
  rule for `lognormal_catalog.generate`, which takes lognormal_galaxies'
  arguments, with one change: a ratio max(N_mesh) L_i / max(L_i) that is
  above a whole number by less than a relative 10⁻⁹ counts as that whole
  number. `voxel_length`: N_mesh is `box_size / voxel_length` rounded
  down, in both codes, but simple-jax first multiplies the ratio by
  1 + 10⁻⁹, so that a ratio left just below a whole number by the unit
  conversion gives that number of cells. SIMPLE (`astype(int)`,
  simple/simple.py line 759 at 25add5b) gives one cell fewer there: for a
  30 Mpc/h box and 0.5 Mpc/h voxels, both given in Mpc with Planck15's h,
  the ratio is 59.99999999999999, and SIMPLE's rule gives 59 cells of
  0.508 Mpc/h where simple-jax gives 60 (`test_voxel_length`; SIMPLE's
  line was simple-jax's until 40e4496 and gave 59 there, SIMPLE itself was
  not run).
* **Why.** Up to simple-jax c48cfd5 the generator's grid was computed with
  that rule from `box_size` in Mpc/h. A box given in Mpc and converted to
  Mpc/h can be off in the last digit (200 Mpc/h given as
  `200 * u.Mpc / Planck18.h` is 200.00000000000006), and the ceil of
  50 × 200.00000000000006 / 200.00000000000006 = 50.00000000000001 is 51:
  the galaxies were drawn in a box of 204 Mpc/h, and those beyond 200 Mpc/h
  were wrapped into the first layer of cells. The same happened whenever a
  side was not a multiple of D. With non-cubic cells the generator's grid
  and the mesh differ, and the painted map is not the lognormal field of
  the generator's grid, so such a mesh is now an error (decision D1 of the
  pre-publication fix plan, November 2026).
* **Size.** For a 200 Mpc/h box (given as `200 * u.Mpc / Planck18.h`)
  with 50³ cells at simple-jax 40e4496 (`simple_jax/` as at c48cfd5), the
  generator's grid was 51³, and in the galaxy map (all galaxies, real
  space) the first layer of cells along x, y and z held 1.99, 1.85 and
  1.84 times the expected galaxy density and the other layers 0.90 to
  1.06 times it. Setup: mean of 4 mocks (`IntensityMock.simulate`, seeds 1
  to 4; JAX 0.12.0.1 on an x86-64 CPU), Planck18, n_s = 0.9665,
  lnAs = 3.047, P(k) from the cosmology, redshift 2.8 with
  `single_redshift`, bias 2, no mask, noise or smoothing, and the
  luminosity function dn/dL = (φ*/L*) (L/L*)^α exp(−L/L*) with
  L* = 2.1 × 10⁶ L_⊙, φ* = 2.8 × 10⁻³ Mpc⁻³, α = −1.87 and
  Lmin = 10⁵ L_⊙ (947509 galaxies expected; the script is project file
  `simple-jax-audit-fable/repro/R4/c6_density.py`). Whether
  SIMPLE with lognormal_galaxies shows the same for such a box was not
  measured; the C++ lines above, compiled on their own (g++ 13, x86-64),
  also give 51 cells for the lengths 200.00000000000006 and nmax = 50.
  For the validation configs (512 Mpc/h boxes with 64³ cells) nothing
  changes: one mock each of `realspace_unsmoothed`,
  `realspace_paper_small_all` and `rsd_full` (`IntensityMock.simulate`,
  seed 3, JAX 0.12.0.1 on an x86-64 CPU) has every output array identical,
  bit for bit, at simple-jax 40e4496 and with this change.
* **Source.** `simple_jax/lognormal_field.py` (`cubic_cell`, `grid`),
  `simple_jax/mock.py` (`voxel_length`),
  `validation/tests/test_box_geometry.py`,
  `validation/tests/test_non_cubic.py`.

### 14. `galaxy_selection` is checked when the mock is made

* **What.** simple-jax raises a `ValueError` when the mock is made
  (`simple_jax/mock.py`, `IntensityMock.__init__`, and so in
  `LognormalIntensityMock` and `Power_Spectrum_Model`) for: a
  `galaxy_selection` value other than `all`, `detected` or `undetected`,
  or a missing `intensity` or `n_gal` entry (an input without
  `galaxy_selection` raises a `ValueError` that says it is required);
  `undetected` for either map without `min_flux` or `limit_ngal`; and a
  flux limit (not a mesh) that leaves the intensity map with exactly no
  galaxies in the whole box, so that its expected mean intensity is 0 (the
  galaxy map is not checked: an empty one gives n_gal and cross power
  spectra of 0 in the mock). `Power_Spectrum_Model.get_model` and
  `get_noise` also raise one for the n_gal, cross and sky-subtracted cross
  models if the galaxy map's selection has no galaxies in a slice (n̄ = 0
  there), where it would divide by 0; the mock sets δ = 0 in such a slice,
  as SIMPLE's does (`simple/simple.py`, `Pk_multipoles`). SIMPLE 25add5b
  raises for an unknown value when it paints the map (`simple/simple.py`,
  `paint_intensity_mesh`, which paints both maps). For `undetected`
  without a flux limit it detects every galaxy and paints an empty map,
  while `mean_intensity_per_redshift` returns the mean of all galaxies
  (read from the code, `simple/simple.py`, not run).
* **Size.** The mock's results do not change for an input that is
  accepted. The model's change only for a galaxy map with empty slices
  (below). Before this check simple-jax c48cfd5 gave, for `undetected` in
  the intensity map without a flux limit, an empty map, the mean intensity
  of all galaxies and an intensity P0 of 0 in every bin (the audit's
  setup: Planck18, z = 2, 256 Mpc/h box, 32³ cells, Schechter luminosity
  function from Lmin = 2e41 erg/s, seed 1). For a galaxy map with empty
  slices, the model of simple-jax fe6b5c8 (since #122) returned an n_gal
  P0 of `inf`, and a cross and a sky-subtracted cross P0 of NaN where the
  two maps share galaxies, but finite and wrong ones where they share
  none. Measured with `validation/configs/realspace_unsmoothed.yaml`
  (config 1: 512 Mpc/h box, 64³ cells, z = 1.94 to 2.50 along the line of
  sight, bias 1.5, Lmin = 1e41 erg/s, real space, no noise, mask or
  smoothing) and min_flux = 2.5e-18 erg/s/cm², for which the undetected
  galaxies are missing in 36 of the 64 slices: with `undetected` in the
  galaxy map and `all` or `undetected` in the intensity map, cross P0 is
  NaN; with `detected` in the intensity map, the model's cross P0 in the
  first three bins (k = 0.016, 0.027, 0.038 h/Mpc) was 12290, 11552, 8978
  (Mpc/h)³, against 5446, 4815, 3032 (Mpc/h)³ for the mean of 8 mocks
  (seeds 1 to 8, the same code and input). All of these now raise.
* **Source.** `validation/tests/test_galaxy_selection_input.py`; the
  pre-publication audit of simple-jax c48cfd5 (finding M23, project files
  `simple-jax-audit-fable/repro/R1/t2_edge.py`).

### 15. The default k bins

* **What.** Without `kmin`, `kmax` and `nkbin`, SIMPLE (25add5b,
  simple/simple.py lines 927 to 955; read, not run) bins from kmin = 0 to
  kmax = π min(N_mesh) / max(box_size) in bins as wide as the fundamental
  mode k_F = 2π / min(box_size): the edges are i k_F. simple-jax had the
  same defaults up to 499b0ed. Now its default bins have the edges
  (i + ½) w, from w / 2 up to the largest edge that is not above the
  Nyquist frequency k_N = π / (cell size), with w = k_F for a cubic box
  (N/2 − 1 bins for N cells per side if N is even; (N − 1)/2 bins, the last
  edge at k_N, if N is odd). For a box that is not
  cubic, w is the largest odd multiple of k_0 = 2π / (D M) that is not
  above the fundamental mode of the shortest side (D the cell size, M the
  least common multiple of `N_mesh`; `docs/inputs.md`, "Power spectra").
  Given `kmin`, `kmax` and `nkbin` are used as before, and `kmin: 0` gives
  SIMPLE's edges for a cubic box.
* **Why.** The modes on the axes have |k| = n k_F, exactly on SIMPLE's
  default edges, so the last bit of the floating-point |k| decides whether
  such a mode is in the bin above or below its edge, and other modes with
  |k|² / k_F² a square number (3² + 4² = 5²) likewise. On the new edges no
  mode can lie: |k|² / k_F² is a whole number and (i + ½)² is not, and for
  a box that is not cubic the same holds with k_0 and an odd multiple of it
  (`simple_jax.power_spectrum.default_bin_width`). SIMPLE's first default
  bin holds only the k = 0 mode, whose value V ⟨δ_1⟩⟨δ_2⟩ says nothing
  about clustering; the new first bin starts above it (decision D13 of the
  pre-publication fix plan, agreed by Maja on 2026-11-16; the rule for a
  box that is not cubic is this pull request's).
* **Size.** With the old default bins at simple-jax 361ffc7
  (`simple_jax.power_spectrum.k_grid` and `bin_index`, JAX 0.12.0.1 on an
  x86-64 CPU), of the modes k = n k_F on the x axis, n = 1 to N/2 − 1, 22
  of 29 were in the bin below their edge for N = 60 cells in a 500 Mpc/h
  box and 16 of 23 for N = 48 in 700 Mpc/h; none of 31 for N = 64 in 512
  Mpc/h and none of 154 for N = 311 in 622 Mpc/h (project file
  `simple-jax-audit-fable/repro/lead/default_bins_edge_modes.py`). In which
  bin SIMPLE puts them was not measured. Had the new edges been
  (i + ½) times the fundamental mode of the shortest side for every box,
  672 of the 34154 modes with |k| ≤ k_N of a 64 × 32 × 32 mesh and 252 of
  24970 of a 60 × 40 × 20 mesh would lie on an edge (counted in whole
  numbers; project file `simple-jax-fix-pkg1/default_bin_edges.py`); with
  the odd multiple none does, for these and for the other meshes of
  `test_no_mode_on_an_edge`. A power spectrum measured with default bins
  has other bins than before, so its values cannot be compared bin by bin
  with SIMPLE's default output; every config of `validation/configs/`
  gives its bins, and no stored reference changes.
* **Source.** `simple_jax/power_spectrum.py` (`default_bin_width`),
  `simple_jax/mock.py` (`__init__`),
  `validation/tests/test_default_bins.py`.

### 16. Unknown keys, switches and unused keys are checked

* **What.** When the mock is made (`simple_jax/inputs.py`, called by
  `IntensityMock.__init__`, and so in `LognormalIntensityMock` and
  `Power_Spectrum_Model`):
  * a key of the input dictionary that simple-jax does not know raises a
    `ValueError` that names it and the closest known key, and so does an
    unknown tracer in `run_pk` or an unknown entry of `galaxy_selection`.
    SIMPLE 25add5b reads the keys it knows with `input_dict[...]` or `in
    input_dict.keys()` and never looks at the others (read from the code,
    `simple/simple.py`, not run), and simple-jax did the same up to
    2fbc1e5;
  * `verbose`, `calc_pk_lognormal` and `output_galidx`, which simple-jax
    dropped, are accepted; set to True they give a warning that they are
    ignored, set to False or None they give none;
  * the switches `RSD`, `single_redshift`, `brightness_temperature`,
    `do_spectral_smooth`, `do_spectral_tophat_smooth`, `do_angular_smooth`
    and the entries of `run_pk` must be True or False (None: not given).
    Anything else raises a `ValueError`. Before, simple-jax took the
    truth value of what was given, and SIMPLE does so in `if` statements,
    so the text `'no'` or `'false'` switched the option on;
  * a key that is given but not used gives a warning: `dlambda` or `dnu`
    when `do_spectral_smooth` is not given (with `do_spectral_smooth:
    False` the user switched the smoothing off, and there is no warning),
    or the one that does not belong to the way the line is given;
    `do_spectral_tophat_smooth: True` unless `do_spectral_smooth` is True
    (the top-hat switch only chooses the shape of the smoothing that
    `do_spectral_smooth` switches on, in SIMPLE 25add5b too, by reading
    `simple/simple.py`);
    `sigma_beam` when `do_angular_smooth` is not given;
    `limit_ngal` with `min_flux`; `nu_restframe` with `lambda_restframe`;
    `selection_function` without a `min_flux` mesh.
  A saved mock file is checked less: SIMPLE's `save_to_file` also writes
  attributes of its class that are not inputs, so
  `simple_jax.files.from_file` keeps the known input keys of the file and
  drops the rest, the three dropped keys included. The kept keys go
  through the checks of the switches and of `run_pk`, but not through the
  warnings about keys that are given but not used: a file holds values
  that the saved mock derived next to the inputs they came from (the
  `min_flux` computed from `limit_ngal`; in SIMPLE's files `nu_restframe`
  next to `lambda_restframe`), which is not the user's mistake.
* **Why.** A misspelled key silently gave the default: in the audit of
  simple-jax c48cfd5, `sigma_nosie` gave a mock without noise, `min_flx`
  one without a flux limit, `Rsd: True` a real-space mock,
  `do_spectral_smoth` no smoothing, `nkbins` the default bins and the
  tracer `intensty` no power spectrum, all without a message (finding M11;
  decision D14 of the pre-publication fix plan, Maja, 2026-11-16).
* **Size.** No result changes for an input that is accepted without a
  warning. An input for SIMPLE that holds a key SIMPLE ignores (a
  misspelled one, or a note of the user's own) now raises and must be
  cleaned.
* **Source.** `simple_jax/inputs.py`;
  `validation/tests/test_input_keys.py`; the audit's project files
  `simple-jax-audit-fable/repro/R4/validation_inputs.py` (cases 9 to 9g,
  18) and `validation_yaml.py`.

### 17. Strings are read by a strict parser, not by `eval`

* **What.** SIMPLE 25add5b evaluates every string of the input dictionary
  with Python's `eval` (`simple/simple.py`, `_convert_input_dictionary`,
  and again for `box_size`, `voxel_length` and `footprint_radius`), and
  `from_file` hands the text attributes of a saved mock to the same code
  (read from the code, not run). simple-jax did the same up to 2fbc1e5.
  Now `simple_jax.inputs.evaluate` reads a string with
  `simple_jax.inputs.parse`, which walks the syntax tree that Python's
  `ast` module makes of it and knows only numbers, `True`, `False`,
  `None`, `+ - * / **`, lists, `np.array([...])`, `np.inf`, `np.pi`,
  `u.<unit>`, `const.<constant>` and `cosmo.h`. This covers every string
  of the configs in `validation/configs/`, of `examples/quickstart.yaml`
  and of the tests. A string that is not written as Python is read by
  astropy as a quantity (`'9 arcmin'`), as before. Any other string raises
  a `ValueError` that names the key and the string; SIMPLE keeps it as
  text. The strings of the keys that take names (`cosmology`,
  `input_pk_filename`, `f_growth_filename`, `luminosity_function`,
  `obs_mask`, `selection_function`, `out_dir`, `outfile_prefix`) are never
  read as expressions, and for `min_flux`, `limit_ngal` and `sigma_noise`
  a string is a file name only if that file exists.
  `simple_jax.files.from_file` reads a text attribute of a mock file as a
  number, as a quantity (astropy's unit reader) or as the name of an
  existing table file, and never as an expression.
* **Why.** A YAML file or a mock file could run any code: in the audit of
  simple-jax c48cfd5, `kmin: __import__('os').system('echo ...') or 0.02`
  ran the command and the mock was made, and `min_flux: input` waited for
  the keyboard. Because a string that could not be evaluated was kept as
  text, a misspelled unit in `min_flux` or `sigma_noise` failed with
  `FileNotFoundError` for a file named like the expression, and in `Lmin`
  or `dlambda` with `AttributeError: 'str' object has no attribute
  'to_value'` (finding M12; decision D15 of the pre-publication fix plan,
  Maja, 2026-11-16).
* **Size.** No result changes: every string of the shipped configs is read
  to the same value, type and unit as with `eval`
  (`test_input_strings.py::test_shipped_strings`). An input for SIMPLE
  whose strings hold other Python (a function call such as `np.sqrt(2)`,
  `cosmo.H0`, an exponent above 100) must be rewritten or given as a
  Python dictionary. A power of a whole number is computed in floating
  point (`2**3` is 8.0), so that a large power cannot take long. A list
  takes arithmetic only with a unit or a quantity (`[512, 512, 512] *
  u.Mpc` is read; `[32] * 3` is refused).
* **Source.** `simple_jax/inputs.py`, `simple_jax/files.py`
  (`text_attribute`); `validation/tests/test_input_strings.py`; the
  audit's project file `simple-jax-audit-fable/repro/R4/validation_yaml.py`.

### 18. Number densities and volumes in powers of Mpc/h

* **What.** SIMPLE (25add5b, read, not run) gives `n_gal_mesh`,
  `n_bar_gal` and `n_gal_detected` in Mpc⁻³ (simple/simple.py lines 2476,
  1446 and 1476). simple-jax gives them, `n_bar_gal_mesh`,
  `mean_ngal_per_redshift_mesh` and the pipeline's `n_gal_mesh`, `n_bar()`
  and `n_bar_gal` in (h/Mpc)³, and `V_cell` and `box_volume` in (Mpc/h)³,
  like the box, the positions, k and P(k). The attributes of
  `LognormalIntensityMock` are astropy quantities, so they are the same
  densities as SIMPLE's and `.to(u.Mpc**-3)` gives SIMPLE's numbers; a
  script that takes `.value` without converting gets numbers larger by
  1/h³ (a density) or smaller by h³ (a volume). The inputs `luminosity_function` and `limit_ngal` stay in Mpc⁻³, as
  in SIMPLE. In a saved mock file the `n_gal_mesh` dataset holds the
  numbers in (h/Mpc)³ and its unit attribute is h³ Mpc⁻³ written as a
  number with all its digits (such as `0.30973906309599997 Mpc-3`), which
  SIMPLE's astropy reads (parsed with astropy 5.2.2; SIMPLE's `from_file`
  was not run on such a file).
* **Why.** Decision D17 of the audit of 2026-11: `mock.box` in Mpc/h next
  to `mock.V_cell` in Mpc³ invited a wrong pixel-noise power σ² V_cell.
* **Size.** The factor 1/h³ (3.229 for h = 0.6766) in the numbers of a
  density and h³ (0.3097) in those of a volume; no density, map or P(k)
  changes beyond float32 rounding.
* **Source.** `simple_jax/mock.py` (`__init__`, `galaxy_map`, `n_bar`,
  `box_volume`, `n_bar_gal`), [Units](units.md), "Where h is";
  `validation/tests/test_little_h.py`.

### 19. Galaxy redshifts are exact, not from SIMPLE's z(D) table

* **What.** Each galaxy's redshift is the redshift at its comoving distance
  D(z_mid − dz) + x along the line of sight. SIMPLE (25add5b,
  `assign_redshift_along_axis`, read, not run) interpolates z(D) linearly
  between only N_mesh[0] redshifts spaced evenly from z_mid − dz − 0.1 to
  z_mid + dz + 0.1, so its redshifts carry the error of that table and
  depend on the number of cells. simple-jax inverts D(z) instead
  (`simple_jax.cosmology.redshift_at_distance`): once per mock it makes a
  cubic spline of z over evenly spaced distances from the D(z) spline of
  entry 7, with as many nodes (every 10⁻³ in z on average), and evaluates
  it for every galaxy. The fluxes (through D_L(z)), the map weights, the
  RSD shift v_x (1 + z) / H(z) and the RSD redshift follow the redshift.
  The slice redshifts and the box's half width dz are not changed (entry 7).
* **Why.** Maja's decision of 2026-12-02 (audit finding M21): SIMPLE keeps
  its table, which she wrote because it was much faster than computing z
  for every galaxy; simple-jax uses the exact z. Until then simple-jax
  copied the table (her answer 2 in the catalog-stage plan, 2026-10-29).
  The exact z is not slower in simple-jax (see Speed).
* **Size.** Largest error of SIMPLE's table against the inverse of
  astropy's D(z), on 20,001 positions along the 512 Mpc/h of config 1
  (z_mid = 2.2245, dz = 0.2837; a numpy copy of SIMPLE's table with
  astropy's D), and the relative flux error 2 Δz dlnD_L/dz that follows:

  | N_mesh[0] | Δz | flux | along the line of sight |
  | --- | --- | --- | --- |
  | 4 | 3.8e-3 | 4.7e-3 | 3.4 Mpc/h |
  | 16 | 1.5e-4 | 1.9e-4 | 0.14 Mpc/h |
  | 32 | 3.6e-5 | 4.5e-5 | 0.032 Mpc/h |
  | 64 | 8.7e-6 | 1.1e-5 | 0.0078 Mpc/h |
  | 128 | 2.1e-6 | 2.7e-6 | 0.0019 Mpc/h |
  | 311 | 3.6e-7 | 4.5e-7 | 0.00032 Mpc/h |
  | 1024 | 3.3e-8 | 4.2e-8 | 0.00003 Mpc/h |

  (the last column is Δz c / H(z_mid), the distance that Δz corresponds
  to). The error falls as 1/N_mesh[0]² and grows with the redshift range
  of the box. simple-jax's z is 4e-15 from the same inverse of astropy's
  D(z), for every N_mesh. On the 20,000 injected galaxies of
  `validation/references/injection.h5` (config 3's 64³ grid, thirteen
  runs, SIMPLE fb42ed3 stored): z differs from SIMPLE's by up to 8.8e-6
  (4.5e-6 of z), the flux by 1.1e-5, the RSD shift by 1.1e-6, the intensity
  meshes by 9.3e-6 and their P0 and P2 by 8.8e-6 of the largest value (1.0e-6
  with SIMPLE's table, entry 6); no detection and no cell changes, so the
  galaxy maps are the same. A galaxy whose flux is within 1.1e-5 of a
  flux limit could be detected in one code and not in the other; none of
  the 20,000 is.
* **Accuracy of the inverse.** z → D(z) spline → z gives z back to 9e-14
  over the whole table (−0.1 to 2 z_mid + 0.1) for z_mid = 0.05 to 2.2245,
  and to 4e-11 between z_mid/2 and 3 z_mid/2 for z_mid = 4 and 6, where
  astropy's own D(z) is accurate to about 1e-10 (entry 7); Planck18, the
  validation cosmology and an open w0waCDM, 200,001 redshifts each.
* **Speed.** For 10⁷ galaxies under `jax.jit` (one CPU process on a 4-core
  Intel Xeon at 2.3 GHz, jax 0.12.1, best of 7 calls after compilation):
  0.02 s for the exact z and 0.5 s for a JAX copy of SIMPLE's table with 64
  nodes (0.6 s with 311), whose `jnp.interp` searches the nodes for every
  galaxy while the spline's nodes are evenly spaced and need no search.
  Without `jax.jit`, 10⁶ galaxies take 53 ms (exact) and 42 ms (table).
  scipy's `interp1d` on 64 nodes, as SIMPLE calls it, takes 0.33 s for 10⁷
  distances on the same machine (numpy 2; SIMPLE itself was not timed).
  Making all cosmology tables takes 0.05 s per mock.
* **Source.** `simple_jax/cosmology.py` (`from_astropy`,
  `redshift_at_distance`), `simple_jax/catalog.py` (`redshift_along_los`);
  `validation/tests/test_cosmology.py::test_redshift_at_distance`,
  `test_catalog.py::test_redshift_does_not_depend_on_the_cells`,
  `test_injection.py` (the JAX pipeline as it is and with SIMPLE's table
  put back); project files `pr-checks/simple-jax-pr144/`.

## Not translated yet

Nothing since steps P13 and P14b: simple-jax reads every input form and
option of SIMPLE a064a48 except the ones under "Dropped options" below.

## Input forms

simple-jax reads every input form of SIMPLE a064a48 (step P14b). Python
functions are turned into the tables the JAX steps use, once, when the mock
is made, where SIMPLE calls them where it needs them:

* **The luminosity function as a function** is tabulated at 10⁵
  luminosities spaced evenly in log L from Lmin to Lmax (1e10 Lmin for
  Lmax = inf, as SIMPLE) and interpolated in log L and log dn/dL like a CSV
  table. For the Schechter function of SIMPLE's tutorial, n̄ and ρ_L of the
  galaxies above a luminosity limit L_lim are off by about 4.4e-9 L_lim/L*,
  e.g. 2.6e-8 for L_lim = 5 L* and 9.2e-8 for 20 L* (project files `input-forms/lf_table_accuracy.py`).
  Zeros of the function (a cut, or an underflow) are tabulated as the
  smallest float, so the table falls to about 0 within one table interval
  (2.3e-4 in ln L) above the last nonzero luminosity; a CSV table's zero rows
  are dropped instead, and its last slope carried on. So a cut moves by up
  to that interval: the integrals change by up to the integrand at the cut
  times 2.3e-4, 1.3e-4 relative for a power law cut at 10 L_unit
  (`test_input_forms.py`). SIMPLE calls the function at the 10⁴ luminosities
  of its integrals, so where one of them falls in that interval SIMPLE's
  value differs by up to one quadrature step there (up to 1.2e-3 for that
  power law above L_lim = 1; found in the review of #78).
* **`min_flux` as a function of z** is tabulated at 1000 redshifts from
  z_mid − dz − 0.01 to z_mid + dz + 0.1 (dz the box's half depth in z) and
  interpolated linearly like an ECSV table: off by at most 1.4e-7 for
  S_lim ∝ 1/D_L(z)² in a 512 Mpc/h box at z = 2 (project files
  `input-forms/z_table_accuracy.py`).
* **A function of z** (`min_flux`, `limit_ngal`, `sigma_noise`) is called
  with one redshift at a time and must return a quantity. SIMPLE calls
  `min_flux` and `sigma_noise` with arrays of redshifts too.
* **`sigma_noise` as a function or ECSV table of z** becomes the mesh of
  σ(z) at each slice's redshift (a read-only view, the same in every cell of
  a slice), which is what SIMPLE draws the noise with. The power spectrum
  model therefore gets σ of each slice; SIMPLE's model uses the standard
  deviation of the drawn noise mesh in every cell (see "To be decided"
  below).
* **Saving.** SIMPLE cannot save a mock whose `min_flux`, `limit_ngal` or
  `sigma_noise` is a function. simple-jax writes the luminosity function as
  its table, `sigma_noise` of z as the σ mesh, and a flux-limit table made
  from `min_flux(z)` or from `limit_ngal` of z as `min_flux` in the file
  `<filename>_min_flux.ecsv`, as SIMPLE writes the one it makes from a
  `limit_ngal` table.
* **`dk`** (deprecated) as a plain number is in h/Mpc, as kmin and kmax;
  SIMPLE stops with an error (an AttributeError) on a plain `dk` when `kmax` is its default
  (a quantity).
* **Errors name the key.** A wrong or missing input raises a `ValueError`
  when the mock is made that names the key, what it must be and the value
  given (`simple_jax.inputs`: `required`, `in_unit`, `number`, `whole`,
  `three`, `above_zero`, `dictionary`). A key that takes one value must
  get one (not two, and not one in a list), and a function of z that
  returns a plain number or the wrong unit is named with its key.
  Before (up to simple-jax 2fbc1e5), `Lmin` as a plain number raised
  `AttributeError: 'float' object has no attribute 'to_value'`, an input
  without the line `KeyError: 'nu_restframe'`, and `N_mesh` with two
  entries a `TypeError` about shapes (audit of c48cfd5, finding M13).
  What SIMPLE raises in these cases was not run.
* **Values out of range raise.** A negative, NaN or infinite
  `lambda_restframe`, `nu_restframe`, `sigma_noise`, `dlambda`, `dnu`,
  `sigma_beam` or `footprint_radius`, a negative or NaN `min_flux`, an
  `Lmin` that is not above 0, a NaN, infinite or negative entry of
  `obs_mask`, a luminosity function with a negative, NaN or infinite dn/dL
  or an L that is not above 0, a `selection_function` with a probability
  outside 0 to 1, a negative `kmin`, an infinite `kmax` and a `dk` that is
  not above 0 or leaves no bin raise a `ValueError` that names the key
  when the mock is made (`simple_jax.inputs`: `above_zero`,
  `not_negative`; the full list of ranges is in [Inputs](inputs.md),
  "Ranges"). The same holds for each entry of a mesh, each row of a table
  and each value a function of z returns. Before (up to simple-jax
  1148380), the mock was made: a negative noise sigma or smoothing length
  acted as the positive one, a NaN went into the maps, and the rows of a
  luminosity function with a negative or NaN dn/dL were left out without
  a word. The values at the ends that have a meaning are kept: 0 for
  `min_flux`, `sigma_noise`, the smoothing lengths, `kmin` and mask
  entries, and infinity for `min_flux`. SIMPLE 25add5b has no such checks
  (by reading `simple/simple.py`; not run).
* **`bias`, `n_s` and `lnAs`** are checked when the mock is made: `bias`
  is required and must be above 0 (0 gives no clustering to draw; a
  negative bias gives the mock of the positive one, which the model with
  RSD does not describe, see [Conventions](conventions.md), section 4;
  SIMPLE accepts both, by reading `simple/simple.py` 25add5b, not run), and `n_s` and `lnAs` are required unless
  `input_pk_filename` is given: they are needed for the linear P(k) only,
  not for the growth rate f(k), which is computed from the cosmology when
  `f_growth_filename` is not given (`linear_power.compute_pk_simple`; up to
  simple-jax 1148380 they were required unless both files were given).
  With an input P(k) and a computed f(k),
  `LognormalIntensityMock.run_lognormal_simulation` saves the computed
  tables as before; their P is NaN if `n_s` or `lnAs` is not given.
  Before, the
  mock was made and the first draw failed (a `TypeError`; an `IndexError`
  for `bias: 0`). SIMPLE requires `RSD`, `bias`, `n_s` and `lnAs` always.
* **`N_mesh`** must be three whole numbers above 0, and `nkbin` a whole
  number above 0; a number that is not whole was rounded down before.
* **`cosmology`** as a name that astropy does not have (`Planck2018`)
  raises a `ValueError` that lists astropy's names; before, it was read
  as the name of a file that is not found.
* **`luminosity_unit`** may be a bare unit, such as `u.Lsun`, which is one
  of it (`1 * u.Lsun`, which is also what `input_dict` then holds and a
  mock file saves). SIMPLE needs the quantity (read from
  `simple/simple.py` 25add5b, not run).
* **`verbose`** is accepted, but simple-jax prints nothing (SIMPLE logs its
  steps unless `verbose` is False); `verbose: True` gives a warning that
  says so (entry 16).

On four input dictionaries (`validation/simple_input_forms.py`: voxel_length,
SIMPLE's default k bins (simple-jax's defaults were SIMPLE's then; entry 15)
and dk, Planck18 by name and a FlatwCDM dict, the
tutorial's luminosity function and min_flux, limit_ngal and sigma_noise as
functions and tables) the box, k bins, cosmology, n̄, slice means, flux limit,
σ per slice and the detections of 20,000 test galaxies agree with SIMPLE
a064a48 to 4.1e-8, the detections exactly
(`test_input_forms.py::test_against_simple`; see its TEST_PLAN row).

## Dropped options

* **`calc_pk_lognormal`.** lognormal_galaxies' own P(k) of all galaxies is
  not computed. The key is accepted, and `calc_pk_lognormal: True` gives a
  warning that it is ignored (entry 16; decision D14 of the
  pre-publication fix plan, Maja, 2026-11-16, which replaces "dropped
  without a deprecation message" of 2026-11-02).

## Kept as in SIMPLE

These known issues of SIMPLE are copied on purpose, so that both codes give
the same results. Most are on the project's list of items to check later
(not public); findings B and C are in the catalog-stage plan.

* **RSD at the box ends** (catalog-stage plan, finding B). A galaxy that RSD
  moves across a line-of-sight end is painted at the other end with the z
  and flux of its own position: at most 1.25 % of P0 in `rsd_full` (simple-jax
  #33).
* **The flux ignores the peculiar velocity** (finding C); the size was not
  derived.
* **The flux limit at the slice centre.** The expected n̄ and mean
  intensity of a slice use the flux limit at the slice's centre redshift,
  while each galaxy is selected at its own z. For a flux-limit table that
  zigzags within a slice (the HETDEX table divided by 5) the detected n̄ is
  off by 1.2 % rms and 4.0 % at most per 8 Mpc/h slice (64³, 512 Mpc/h);
  `realspace_paper_small_*` use a smooth table instead (project files
  `paper-small/slice_average_check.py`).
* **The noise of the sky-subtracted model with `do_model_shot_noise`, for a
  mask.** This form adds the pixel noise S_bar V (1 - D_sky)^2 after the
  window. Without a mask that is the exact pixel noise for any sigma (see
  "The power spectrum model" below). With a mask it is far off at low k even
  for a constant sigma: (1 - D_sky)^2 is about 0 at low k_perp, while the
  masked map leaks power there (measured / model 8100 in the lowest bin, 31
  in bin 5, 1.5 in bin 18; setup `sky_subtracted_tophat` with the mask, 200
  realizations; independent review of P13, project files
  `model-class/review/pixel_noise_controls*`). Its Poisson term
  P_shot D^2 (1 - D_sky)^2, also added after the window, is affected in the
  same way (inferred, not measured). Not fixed yet (to be decided). The
  default model (`do_model_shot_noise=False`) does not have this problem.
* Smaller ones: `selection_function` ignored unless `min_flux` is a mesh; in
  the model (`simple_jax.pk_model`), the cross noise c(z) on the intensity
  window (the same as the exact form while the masks do not change along
  the line of sight, as in every config).

## To be decided in later steps

These are not differences yet, because simple-jax has no user class or
model class; they are listed so that those steps decide them.

* **σ(z) given as a function in the noise model.** SIMPLE's
  `get_intensity_model` then uses the standard deviation of the drawn noise
  mesh in every cell; `simple_jax.pk_model` takes σ per cell from the
  caller, and since P14b the mock's `sigma_noise` holds σ(z) of each slice
  in every cell (the expected σ, which the drawn standard deviation
  estimates).

## Interface differences

`simple_jax.simple_interface.LognormalIntensityMock` takes SIMPLE's input
dictionary or YAML file name and has SIMPLE's step methods, `run`, `Pk_multipoles`,
`save_to_file`, `from_file`, `save_galaxy_catalog` and
`read_galaxy_catalog` with SIMPLE's arguments and attributes (`cat`,
`intensity_mesh`, `noise_mesh`, `n_gal_mesh`, `mean_intensity`, `N_gal`,
`box_size`, ...), as numpy arrays and astropy quantities (simple-jax #70,
step P11a). It runs the pipeline `simple_jax.mock.IntensityMock`, kept in
`lim.mock`, and reads every name it does not have itself from it (since
the split of `mock.py`; [the two classes](classes.md) compares them step
by step). It differs from SIMPLE a064a48's class in these ways:

* **Settings cannot be changed after the mock is made.** Setting one of
  the pipeline's settings or steps, e.g. `lim.RSD = True` or
  `lim.sigma_noise = ...`, raises an AttributeError, and changing one of
  its arrays in place raises a ValueError (`box_size`, `mask`, a `min_flux`
  or `sigma_noise` mesh, the flux-limit and detection-probability tables are
  read-only copies; the dictionaries `input_dict`, `lf` and
  `galaxy_selection` cannot be frozen, so do not change them); make a
  new mock with the new inputs (Maja, 2026-11-05). SIMPLE lets a script
  change an attribute after the mock is made. Here the jitted steps would
  not see such a change (`run_batch` keeps its compiled function, and
  `generator_grids` its tables), so it is refused instead of being
  silently ignored. The dictionaries `input_dict`, `lf` and
  `galaxy_selection` cannot be frozen by Python and must not be changed
  either. The class's own names can be set as in SIMPLE: the results
  (`cat`, `intensity_mesh`, `noise_mesh`, `n_gal_mesh`, ...),
  `seed_lognormal`, `out_dir` and `outfile_prefix`.

* **I_nu maps in Jy/sr.** A map of a line given by `nu_restframe` (I_nu)
  is in Jy/sr: the intensity and noise meshes, `mean_intensity`, the
  model's mean intensity and the saved files (Maja, 2026-11-04, simple-jax
  #80). SIMPLE uses erg/s/cm²/arcsec²/Hz, in which a line intensity map is
  about 1e-34 (0.43 Jy/sr), only 4 decades above float32's smallest normal
  number, 1.2e-38; XLA on a CPU sets smaller float32 numbers to 0, so in
  SIMPLE's unit the float32 maps lost up to 1.9e-5 of their largest value
  and the intensity P2 9.4e-5 (`detected_nu_restframe`; project files
  `float32/README.md`). A `sigma_noise` or a mesh file with a unit is
  converted, so SIMPLE's inputs and files give the same map; `sigma_noise`
  must have a unit, as in SIMPLE (a plain number stops with a
  `ValueError` that names the key). P(k) has no intensity
  unit and is unchanged. I_lambda (erg/s/cm²/arcsec²/Å; mean intensities of
  4e-25 to 8e-23 in the injection runs) and T_b (uK) keep SIMPLE's units.
  Whether SIMPLE's `from_file` converts a file that simple-jax wrote in
  Jy/sr is not required (Maja, 2026-11-04), and not verified (expected
  from SIMPLE's code, not run); simple-jax reads its own Jy/sr files back
  (`test_files.py`; see [Units](units.md)).
* **Generator.** Only the JAX generator:
  `run_lognormal_simulation(output_velocity=False, output_matter=False)`
  makes the catalog in `cat`. `run_lognormal_simulation_cpp` (SIMPLE's
  arguments; `output_galidx` is ignored, as SIMPLE does not pass it on to
  lognormal_galaxies) warns (FutureWarning) and runs it;
  `load_lognormal_catalog_cpp` warns and does nothing;
  `lognormal_bin_filename` is None.
* **Generator files.** All HDF5, one dataset per quantity with its unit in
  `attrs["unit"]` (h as astropy's `littleh`), under the names that
  lognormal_galaxies' files have in SIMPLE, ending in `.h5`:
  `inputs/<prefix>_Rh_xi.h5` (r, xi), `_pkG.h5` and `_mpkG.h5` (k, P_G of
  the galaxies and of the matter; the galaxies' table is also kept in
  `pkG`), and on the generator's grid, with `output_matter`,
  `lognormal/<prefix>_density_lognormal_rlz0.h5` (`L_box`, `matter_mesh`:
  the lognormal matter density delta_m) and, with `output_velocity`,
  `_velocity_lognormal_rlz0.h5` (`L_box`, `velocity_mesh`: shape
  (n_0, n_1, n_2, 3), km/s). lognormal_galaxies writes these as text tables
  and binary grids (three float64 lengths, three int cell numbers, then one
  or three float64 values per cell; gen_Poisson_mock_LogNormal.cpp bb7334c
  L537-565 and L645-680), which SIMPLE does not read back. Its lengths are
  the input box lengths L_i (L125, L546-548); `L_box` here is `box_size` in
  Mpc/h, since the generator's grid is the mesh (entry 13). The two grids are
  also kept in `matter_mesh` and `velocity_mesh` (None unless asked for).
  The catalog is not written by the generator: SIMPLE turns
  lognormal_galaxies' binary catalog into `lognormal/<prefix>_lognormal_rlz0.h5`
  (Position, Velocity, L_box, N_gal) in every run; here
  `run(save_meshes=True)` writes that file, as SIMPLE's `run` then does
  too, and `save_galaxy_catalog` any columns.
* **No NaN saved (new).** `save_to_file`, `save_galaxy_catalog` and
  `save_power_spectra` (here and in `simple_jax.files`) raise a ValueError
  and write nothing if a mesh, the mean intensity, a catalog column, or a
  P(k) in a k bin with modes holds NaN (Maja, 2026-11-10). A compiled
  `simulate` whose catalog had too few rows returns such NaN results
  (`IntensityMock.simulate`); SIMPLE saves NaN without a warning. Empty k
  bins (NaN `k` and P(k), as SIMPLE's) are saved as they are.
* **Input tables.** Without `input_pk_filename` or `f_growth_filename`,
  P(k) and f(k) come from `simple_jax.linear_power`
  (A_s at 0.05/Mpc, entry 5) and are written to
  `out_dir/inputs/<prefix>_pk.h5` (HDF5, datasets k, P, f with units).
  SIMPLE writes text files `_pk.txt` and `_fnu.txt` and stores those paths
  in `input_pk_filename` and `f_growth_filename`; here they stay None, and
  the file holds both tables even when only one of them is used.
* **RSD columns.** As in SIMPLE, the galaxy velocities are computed in
  every run (Maja, 2026-11-03), and `assign_redshift_along_axis` makes
  `RSD_Position` and `RSD_redshift` with or without RSD; `run` makes
  `RSD_indices` only with RSD, as SIMPLE's `run` does. There is no
  `RSD_redshift_factor`, and `paint_intensity_mesh` and `paint_galaxy_mesh`
  paint at `RSD_Position` with RSD and at `Position` otherwise by default
  (SIMPLE: `RSD_Position` always, which in real space would paint the
  galaxies where only RSD should put them; `run` gives both the position
  explicitly, so its maps are the same).
* **`run`.** Returns the P(k) (`k`, `<tracer>_P0`, `_P2`; SIMPLE returns
  nothing) and computes all tracers in one call. It finds the real-space
  and, with RSD, the RSD cells (SIMPLE's `run` only those it paints in).
  `assign_redshift_along_axis(single=...)` takes the choice that SIMPLE
  makes with two methods (both exist).
* **Many mocks in one call (new).** `IntensityMock.simulate(seed)` (also
  `lim.simulate(seed)`) runs the generator
  and all steps for one seed as a pure JAX function and returns the maps,
  P(k) and the number of galaxies (no catalog columns, no files);
  `run_batch(seeds)` runs it for many seeds in one jitted `jax.vmap` call
  (step P15). For the same seed, `simulate` op by op gives exactly the
  maps and P(k) of `run_from_catalog` on `run_lognormal_simulation`'s
  catalog (which `run()` gives to float32 rounding). On the meshes checked
  (16³ in `test_batch.py`, ten configs at 64³ with seed 1), `run_batch`
  gave the same meshes, the P(k) to float32 rounding (at most 5e-7 of the
  tracer's largest P0) and the mean intensity to float64 rounding (the
  same float64 integral or mesh mean: identical on x86-64 Linux, 9e-16
  apart on an arm64 Mac, presumably because it is compiled differently,
  which was not checked on arm64). Compiled (`jax.jit(simulate)`,
  `run_batch`), a seed also gave the same catalog in every check (CPU,
  JAX 0.12.0.1: `run_batch` at 64³ on `realspace_paper_small_all`, seeds
  1-50; the generator under `jax.jit` at 311³, seed 1), since
  `lognormal_field.lognormal` is jitted on its own. Before that, XLA
  rounded the float32 density field differently compiled, and where that
  moved a cell's Poisson count by one, every later galaxy got another
  position (311³, seed 1: one galaxy fewer, P(k) 3-5e-3 of the largest P0
  apart; 64³: 3 of seeds 1-50; project files `jitted-validation/`,
  `poisson-flips/`). This is still not guaranteed on another platform or
  JAX version; both would be draws of the same model, and `test_jitted.py`
  tests the statistics of the compiled mocks. SIMPLE has no such method.
* **Attributes.** `mean_intensity` is computed on each access (SIMPLE: a
  cached property) and is a number in the map unit (SIMPLE: 1.0 in a unit
  that is the mean intensity itself); the intensity and noise meshes are
  in units of it, as in SIMPLE; `noise_mesh` is None without `sigma_noise` (SIMPLE: a
  mesh of zeros, which here would take memory); `cat["luminosity"]` is in
  erg/s (SIMPLE: in `luminosity_unit`); `box` holds the box lengths in
  Mpc/h as numbers next to the quantity `box_size`; an infinite `Lmax`
  stays infinite (SIMPLE sets it to 1e10 `Lmin`; the luminosity draws and
  integrals are the same, see `simple_jax.mean_intensity`).
* **SIMPLE's other names.** The class also has, as thin aliases at the
  end of `simple_jax/simple_interface.py`, SIMPLE a064a48's other attributes and
  methods that hold something simple-jax computes anyway:
  * the inputs, as SIMPLE keeps them: `lambda_restframe`, `nu_restframe`,
    `dlambda`, `dnu`, `sigma_beam`, `do_spectral_smooth`,
    `do_angular_smooth`, `do_spectral_tophat_smooth`, `footprint_radius`,
    `min_flux_file`, `limit_ngal_file`, `sigma_noise_file`, `run_pk` (a
    dict over the five tracers, from `tracers`), `obs_mask` (`mask`),
    `LOS`, `nuObs_mean`, `detection_probability` (from `p_table`),
    `min_flux` (from `S_lim`, `S_lim_table` or `S_lim_mesh`),
    `min_flux_is_mesh`, `sigma_par()` and `sigma_perp()` (`s_par`,
    `s_perp`), `copy_info()` and `_convert_input_dictionary()`;
  * the box: `voxel_length`, `voxel_volume`, `k_Nyquist`,
    `redshift_mesh_axis` (`slice_redshifts()`), `mean_redshift`,
    `delta_redshift`, `minimum_distance` and
    `get_comoving_distance_per_delta_z()`;
  * the luminosity function and the input P(k): `luminosity_function()`,
    `log10_luminosity_function()`, `luminosity_function_times_L()` and
    `input_power_spectrum()`;
  * the means: `n_bar_gal_mesh`, `n_gal_detected`,
    `intensity_per_luminosity_density()`,
    `mean_selected_luminosity_moment()`, `mean_intensity_per_redshift()`,
    `mean_intensity_per_redshift_mesh` and `mean_ngal_per_redshift_mesh`
    (`simple_jax.mean_intensity`).

  Each gives what SIMPLE's of the same name gives, in a unit of the same
  dimension (e.g. `voxel_volume` in (Mpc/h)³, `nu_restframe` in Hz). On
  the ten validation configs with maps, without a catalog, the values of
  SIMPLE a064a48 and simple-jax agree to 4.6e-8 of the largest value or
  better, name by name (`test_simple_names`, with SIMPLE in
  `SIMPLE_PYTHON`, so not in CI; 2026-11-03, `validation/simple_names.py`):
  most to 3e-14, `min_flux` from `limit_ngal` to 7.4e-10 (inferred cause: another root
  finder, and the slice redshifts), the slice redshifts to 7.2e-9 (entry 7)
  and the means per slice, which take them, to 4.6e-8. Where they still differ:
  * all are computed on each access (SIMPLE caches most of them), so they
    follow later changes of the meshes;
  * they are read-only: `lim.do_spectral_smooth = False` raises an
    AttributeError (property has no setter), where SIMPLE scripts may
    assign to `min_flux`, the `do_*smooth` flags or
    `mean_ngal_per_redshift_mesh`; to change an input, make a new mock
    (as for every setting, see the first item);
  * `dlambda`, `dnu`, `sigma_beam` and the `*_file` names are the inputs
    if given and None if not; `nuObs_mean` is ν₀/(1 + z) whenever ν₀ is
    known. SIMPLE sets them only in some cases (`dlambda` and `dnu` with
    `do_spectral_smooth`, `sigma_beam` with `do_angular_smooth`, the file
    names for file inputs, `nuObs_mean` in `sigma_par` with
    `nu_restframe` and `dnu`) and has no such attribute otherwise
    (AttributeError);
  * `copy_info()` keeps `seed_lognormal`, since `__init__` stores the
    drawn seed in `input_dict`, so the copy makes the same realization;
    SIMPLE's copy draws a new seed if none was given;
  * `nu_restframe` of a T_b map of a line given by `lambda_restframe` is
    c / λ₀ from the start (SIMPLE sets it only when it paints), and
    `min_flux` with `limit_ngal` is the S_lim of the box from the start
    (SIMPLE sets it in `apply_selection_function`);
  * `detection_probability` is None without a `min_flux` mesh (SIMPLE
    keeps it, but uses it only with a mesh), and is a plain function of r
    (SIMPLE: a scipy `interp1d`, whose table `.x`, `.y` SIMPLE's
    `mean_selected_luminosity_moment` reads; here the table is `p_table`
    and the thresholds of the means `thresholds`);
  * `input_power_spectrum` reads `input_pk_filename`, or without it the
    P(k) that `run_lognormal_simulation` computed and saved
    (`<outfile_prefix>_pk.h5`), and is constant beyond the table (SIMPLE
    reads `out_dir/inputs/<outfile_prefix>_pk.txt` and raises there);
  * `delta_redshift` is the box's half width in z also with
    `single_redshift`, as in SIMPLE since cda6b27.
* **Not in the class.** SIMPLE's Fourier-space grids and the helpers that
  make them or use them: `get_kspec`, `get_mesh_positions`, `kspec`,
  `muspec`, `indep`, `kx`, `ky`, `kz`, `k_par`, `k_perp`, `mesh_position`
  (`simple_jax.power_spectrum.k_grid` and `simple_jax.smoothing.wavevectors`
  make the k grids the steps need), `sky_intensity_mesh`,
  `get_sky_background` (`simple_jax.prepare.sky_background`), the
  Fourier-space prepared meshes `prepared_intensity_mesh_ft`,
  `prepared_skysub_intensity_mesh_ft` and `prepared_n_gal_mesh_ft` with
  `_get_prepared_intensity_mesh` and `_get_prepared_n_gal_mesh`
  (`simple_jax.prepare`), `bin_scipy` and `prepare_k_values`
  (`simple_jax.power_spectrum`). They are made inside the jitted steps and
  not kept, which saves memory, so they are not simple aliases; a script
  that uses one stops there with an AttributeError. The names that SIMPLE's
  tutorial notebook uses (`redshift_mesh_axis`, `delta_redshift`,
  `min_flux`, `luminosity_function`, `mean_intensity_per_redshift_mesh`,
  `mean_ngal_per_redshift_mesh`) all exist.
* **Arguments.** `from_file` takes only `filename` and `catalog_filename`
  (SIMPLE also `only_params` and `only_meshes`); `assign_flux` has no
  `luminosity` argument (SIMPLE: the catalog column to use); and
  `paint_intensity_mesh` takes only `position` (SIMPLE also `redshift`,
  `tracer` and `luminosity`, with which its `paint_galaxy_mesh` paints the
  n_gal map).
* **No steps run on their own.** SIMPLE's `assign_redshift_along_axis`,
  `assign_luminosity` and `assign_single_redshift` run the generator if
  there is no catalog, and `get_intensity_noise_cube` paints the intensity
  mesh if there is none. Here each step does only its own work: a missing
  catalog column raises a KeyError, and `Pk_multipoles` (and so `run`)
  raises a ValueError if a mesh the tracer needs was not painted.
* **`Mpch`** is a unit (`u.Unit(u.Mpc / h)`, a scaled Mpc), so that a
  float32 position keeps its exact value in a quantity. In SIMPLE it is
  what `u.Mpc / h` gives, a unit in the astropy of Python 3.8 and a
  quantity in a recent astropy.

A partial run (only the catalog with velocities and luminosities, and the
intensity mesh) with `LognormalIntensityMock` is shown in
`examples/simple_interface_partial_run.py`.

### The power spectrum model

`simple_jax.model.Power_Spectrum_Model` is SIMPLE's class of the same name
(`simple/pk_3d_model.py`): a subclass of the mock with SIMPLE's
constructor (`input_dict`, `do_model_shot_noise`, `out_filename`,
`galaxy_mask`, `intensity_mask`, and the new `lognormal_P` and
`rsd_cell_factor`), `from_file`, `get_model`, `get_models`,
`get_intensity_model`, `get_n_gal_model`, `get_cross_model` and
`model_shot_noise`, and SIMPLE's output file (step P13). It computes the
model with `simple_jax.pk_model`, in float64 except the float32 window
convolutions (P16); on the stored setups of
`validation/tests/test_model_regression.py` (configs 1, 2, 3 with all
three selections, top-hat smoothing with the sky-subtracted tracers, a
min_flux mesh with a detection probability, and RSD with
`rsd_cell_factor=False`) its monopole and
quadrupole are SIMPLE's to at most 7e-7 of |signal P0| + |noise P0|, which
is SIMPLE's float32 rounding (signal 3.7e-7 after P16, 7.0e-7 before), except for the pixel noise of the
sky-subtracted intensity (first entry below). It differs from SIMPLE a064a48's class in
these ways:

* **The pixel noise of the sky-subtracted intensity.** For a pixel noise
  σ(x) that changes within a slice along the line of sight (a `sigma_noise`
  mesh), the model of SIMPLE a064a48 of the `sky_subtracted_intensity` noise
  is wrong, and simple-jax computes the expectation instead: exactly where a closed
  form exists, and otherwise as an average over random noise maps, with a
  random error (for 100 maps of 64 slices an rms of about 1 % of the pixel
  noise P0 in the lowest k bins, and about 1.5 % of it in P2, see below)
  (`simple_jax.pk_model.sky_subtracted_white_noise`). SIMPLE has the same
  fix since its pull request #27 (SIMPLE f346248), with the same closed
  forms and the same average over 100 maps, drawn with numpy
  (`default_rng(0)`) and not with JAX: where the model averages over maps,
  the two codes agree only to the random error of the two averages. In
  setup (i) below, with the default seeds, they differ by at most 1.6e-3 of
  |signal P0| + |noise P0| per bin in the noise P0 and 9.9e-3 of it in the
  noise P2 (simple-jax 3bba9c4, JAX 0.12.0.1, against the reference stored
  from SIMPLE f346248).

  *The expectation.* Sums run over the N_c cells of the mesh, and
  d̃(k) = Σ_x d(x) e^{-ik·x}. The pixel noise in units of the mean intensity
  is n(y) = σ(y) e(y) with ⟨e(y) e(y′)⟩ = 1 for y = y′ and 0 otherwise. The
  estimator subtracts the sky average T[n], T[n](x) = Σ_y T(x − y) n(y)
  with T(r) the inverse Fourier transform of D_sky(k_perp), and then
  multiplies by the mask W ([Outputs](outputs.md), "What P0 and P2 are"; the
  subtraction of the slice mean in between changes
  nothing here, since D_sky(0) = 1 and so n − T[n] has mean 0 in every
  slice). So the map is

      d(x) = W(x) Σ_y F(x − y) n(y),   F(r) = [r = 0] − T(r),

  and with the estimator's P(k) = V |d̃(k)|² / N_c² and
  a²(y) = σ²(y) V_cell, V_cell = V / N_c,

      ⟨|d̃(k)|²⟩ = Σ_y σ²(y) |Σ_x W(x) F(x − y) e^{-ik·x}|²,
      N(k) = V ⟨|d̃(k)|²⟩ / N_c² = (1 / N_c) Σ_y a²(y) |Σ_x W(x) F(x − y) e^{-ik·x}|².

  The first line uses only ⟨n(y) n(y′)⟩ = σ²(y) [y = y′]. D_sky depends on
  k_perp only, so F(r) = 0 unless r lies within one slice; the inner sum
  then runs over the slice of y, and its absolute value is that of the 2D
  Fourier transform of W(x) F(x − y) in that slice. N(k) therefore depends
  on k_perp only.

  *Two limits.* Without a mask the inner sum is (1 − D_sky(k_perp)) e^{-ik·y}
  and N(k) = mean(a²) (1 − D_sky)², which is S_bar V (1 − D_sky)², the
  `do_model_shot_noise` form.
  For the same a² in all cells, N(k) = a² times (1 − D_sky)² convolved with
  the window W, the power of W times a field of power a² (1 − D_sky)².

  *What SIMPLE computed before its fix.* (1 − D_sky)² convolved with the
  window W a (SIMPLE commit 629ad19 and every SIMPLE before f346248;
  simple-jax up to c48cfd5), called "SIMPLE's old term" below. That is the power of
  W a (e − T[e]): σ is applied after the sky average instead of before it.
  The two agree only if σ is the same in all cells of a slice (then
  T[σ e] = σ T[e], since T averages within a slice).

  *Size.* (i) Setup `sky_subtracted_tophat` of
  `validation/tests/test_model_regression.py` (config 3 with top-hat
  spectral smoothing: 64³ cells, 512 Mpc/h box, z = 2.2245, detected
  galaxies in the intensity map, its mask with weights 0 to 0.28, mean 0.17,
  the same in every slice, its σ mesh with rms / mean 0.71, sky radius
  9.96 Mpc/h; SIMPLE's model before its fix, as stored from SIMPLE 19f81ce in this
  setup's reference until 2026-12-03, the exact sum
  from `validation/expectation.py` at simple-jax #123): the exact pixel noise P0 is
  2.05, 1.69 and 1.03 times SIMPLE's old term at k = 0.016, 0.098 and
  0.385 h/Mpc; the whole noise model of the tracer (Poisson plus pixel)
  rises by 56, 37 and 2 %, and signal plus noise (signal b² P_lin from the
  config's input P(k) table) by 21, 12 and 1.4 %. (ii) The audit's pure-noise
  case (`validation/tests/test_sky_pixel_noise.py`: 32³ cells, 256 Mpc/h,
  sky radius 20.9 Mpc/h, σ ∝ 1/√N_IFU with N_IFU = 1 to 4 per sky pixel,
  eight bins from k = 0 to 0.39 h/Mpc): without a mask SIMPLE's old term is 30,
  2.2, 1.2 and 1.05 times the exact sum in the first four bins; with a mask
  of 35 % of the sky pixels it is 14, 12, 7 and 2.5 % too high.

  *What simple-jax computes.* Two cases have a closed form that follows
  from the sum, and the code uses it: if the mask is the same in all cells
  of each slice (for example no mask), N(k) = mean(W² a²) (1 − D_sky)² for
  any σ; and if σ is the same in all cells of each slice (a number or a
  function of redshift), SIMPLE's convolution with the window W a is exact
  for any mask. Otherwise, for a mask and a σ that both change within a
  slice, the sum itself would take one 2D FFT of the mesh for each cell of a
  slice (hours for 311³ cells with a mask that changes along the line of
  sight), and the code averages over random noise maps instead (chosen by
  Maja, 2026-12-02): it draws e in every cell, makes d = W (n − T[n]) with
  n = σ e, and takes the 2D power of every slice of d. The sum above is the
  mean over the slices of the expected 2D power of each slice (F acts
  within a slice), so the mean over the slices and over the maps is an
  unbiased estimate of N(k). The number of maps is 100 and the seed 0
  (`noise_maps` and `noise_maps_seed` of `Power_Spectrum_Model`; `n_maps`
  and `seed` of `pk_model.intensity_noise`); the same seed gives the same
  model. Config 3 and the HETDEX-like mock of the SIMPLE paper are of this
  kind: a mask that is constant along the line of sight and σ = a level
  that changes with wavelength / √N_IFU(sky position) (arXiv:2307.08475,
  Sect. 4, the equation for σ_Iλ(x); read in the arXiv source).

  *Random error.* The power of one slice of one map has a standard
  deviation of about its mean, so a mode k_perp has a relative error of
  about 1 / √(n_maps n_x), n_x the number of slices. Measured on setup (i)
  against the exact sum, as the rms over 32 seeds of the error of the
  pixel noise multipole in per cent of the exact pixel noise P0 of the same
  bin (bins 1 to 4, where it is largest): for 100 maps P0 0.79, 0.37, 0.38,
  0.36 % and P2 1.5, 1.1, 0.8, 0.5 %; for 300 maps P0 0.47, 0.24, 0.23,
  0.18 % and P2 0.93, 0.61, 0.44, 0.30 %. The quadrupole is about twice as
  uncertain as the monopole. A single seed and bin can be off by more: the
  largest of the 32 seeds and 37 bins is 1.8 % in P0 and 2.8 % in P2 for 100
  maps (the P2 value is the default seed 0 in the first bin). For 100 maps
  the rms is 0.4 % (P0) and 0.6 % (P2) of signal plus noise P0 in the first
  bin (16 seeds). On a 311³ mesh (cells of 4 Mpc/h, a random sky mask with weights,
  σ² = 1 / N_IFU per sky pixel times a profile along the line of sight, sky
  radius 9.96 Mpc/h, 37 bins up to k_N; scatter of P0 between 4 seeds, P2
  not measured) 0.3 % for 10 maps. Time: 0.7 s for 100 maps of 64³ cells and 0.56 s for each map of
  311³ cells (4 cores of an Intel Xeon at 2.3 GHz, JAX 0.12.0.1, CPU), so
  about a minute for the default at 311³.

  *Checked by.* `test_sky_pixel_noise.py`: the numpy sum of
  `validation/expectation.py` against the two limits and against the mean
  power of 2000 noise maps through `simple_jax.prepare` (within 1.8 standard
  errors of 0.04 to 0.7 %); the closed forms of the model against that sum
  (1e-5 of the white level); and the model's average over noise maps
  against it: the mean over 32 seeds agrees in every mode k_perp within its
  standard error (at most 5.2 standard errors over 544 modes and four
  cases; over 256 seeds the pulls have rms 1.01 and mean −0.06) and in P0
  of the first four bins to 0.21 % or better (cubic mesh; per mode also on
  a non-cubic mesh). The
  audit's suggestion, (1 − D_sky)² convolved with W, times
  mean(W² a²) / mean(W²), is not used: it is within 2 % on case (ii) but
  33 % below the exact sum in P0 of the first bin on setup (i) (computed
  with numpy from this formula, with `expectation.convolve_window`).

* **`limit_ngal`.** The model uses the flux limit that `limit_ngal` gives,
  the one the mock selects with. SIMPLE's model ignores `limit_ngal` and
  models all galaxies (for `realspace_limit_ngal` its intensity and cross
  signal are 40 and 19 % off, its n_gal and cross noise 53 and 42 %, and its
  intensity noise stops with a TypeError; not fixed in SIMPLE, since
  `limit_ngal` is hardly used). Here the model passes the same comparisons
  with the expectation as for the other configs
  (`test_signal_matches_jax_model`, `test_noise_matches_jax_model`).
* **`rsd_cell_factor`.** A new constructor argument (default True). With
  RSD the signal is (b + f μ² sinc(k_par Δ))² P_lin, Δ the cell size along
  the line of sight. SIMPLE has the same argument with the same default
  since its pull request #28 (SIMPLE ee72018); before it, and so at the
  a064a48 that this page compares with, SIMPLE's model had the Kaiser formula
  (b + f μ²)² P_lin, which `rsd_cell_factor=False` gives in both codes. The mocks of both
  codes have the factor in the part that is linear in the galaxies' shifts, because
  every galaxy of a cell gets the cell's velocity and is painted in the
  nearest cell of the same grid (found by the pre-publication audit of
  simple-jax c48cfd5, finding W2). In the nearly Gaussian case of
  `validation/tests/test_rsd_model.py` (cells of 8 Mpc/h, input 0.05 P_lin,
  240 mocks) the mocks agree with the default model below k_N/2 and are up
  to 4 % (monopole) and 30 % (quadrupole) below the Kaiser formula there.
  With a realistic amplitude neither form describes the quadrupole of the
  mocks to 10 % above k ≈ 0.18 h/Mpc. The derivation, what the factor
  leaves out, and mocks against both forms for cells of 8, 4 and 2 Mpc/h:
  [Redshift space](rsd.md). The stored model reference of the RSD setup
  (`pk_model_rsd_full.h5`, the model of SIMPLE a064a48) is compared with
  `rsd_cell_factor=False`.
* **`lognormal_P`.** A new constructor argument (default False, SIMPLE's
  model). With `lognormal_P=True` the signal uses P_LN, the power spectrum
  that the lognormal generator gives on its grid, in place of b² P_lin
  (`simple_jax.pk_model.grid_lognormal_power`, from the generator's P_G
  table of `simple_jax.gaussian_power`). The generator draws its Gaussian
  field only in the grid's modes, so P_LN is a little below b² P_lin at
  high k: for SIMPLE's tutorial setup (128³ cells, 270.6 Mpc/h) the signal
  is 0.4 % lower at k = 0.42 and 1.0 % at 0.90 h/Mpc. 800 real-space
  mocks agree with the P_LN model in every tracer (Hotelling p 0.22–0.95
  below k_N/2); against the b² P_lin model the n_gal and cross monopoles
  fail (p 1.5e-4 to 3.4e-4), while the intensity monopole, whose errors
  are larger, does not (p = 0.16) (project files `highk-offset/`). Real space only (ValueError with RSD). The
  generator's grid is the mesh (entry 13), also in a non-cubic box. Checked against the
  independent expectation of `validation/expectation.py` from the same P_G
  table (`test_lognormal_P_model_matches_expectation`).
* **Means.** As in SIMPLE's model, `mean_intensity_per_redshift` gives the
  expected means also for a min_flux mesh (`use_mesh_means=False` by
  default), and so do `mean_intensity_per_redshift_mesh`,
  `mean_ngal_per_redshift_mesh` and `mean_intensity`: the model has no
  painted meshes to measure. They equal the I(z), n̄(z) and ⟨I⟩ the model
  uses (`test_model_class_means`). As the mock's aliases, the two `_mesh`
  names have the shape (N_mesh[0], 1, 1), not the full mesh.
* **`model_shot_noise`.** The positions and the shuffles are drawn with
  `jax.random` from `seed_lognormal` (stage `catalog.SHOT_NOISE_STAGE`),
  where SIMPLE draws them from numpy's global random state, so a given seed
  gives other (statistically equivalent) random catalogs. As in SIMPLE, the
  luminosities are those the mock draws with `seed_lognormal`. The random
  catalog follows `single_redshift` (SIMPLE's always gets redshifts along
  the line of sight). It changes nothing on the instance but the three
  noise attributes; SIMPLE's replaces `cat` by the random catalog, deletes
  `intensity_mesh` and `n_gal_mesh` and switches the smoothing off
  (`do_angular_smooth`, `do_spectral_smooth`). `im_shot_noise_model`,
  `ngal_shot_noise_model` and `cross_shot_noise_model` are real numpy
  arrays in (Mpc/h)^3 (SIMPLE: complex quantities, of which only the real
  part enters the model).
* **Input tables.** `f_growth_filename` is read only with RSD (SIMPLE
  reads it always and stops without it). Without `input_pk_filename` or,
  with RSD, `f_growth_filename`, P(k) and f(k) are computed from the
  cosmology as `run_lognormal_simulation` does (SIMPLE's model then stops).
  `Plin` and `f_growth` are functions of k as in SIMPLE (linear
  interpolation, extrapolated beyond the table).
* **No pixel noise** can be `sigma_noise: None` (SIMPLE's model needs a
  quantity, e.g. 0 times the mean intensity).
* **Output file.** The same groups and datasets, in float64. The unit
  attributes are the same units, written as astropy simplifies them (e.g.
  `1.0 1.45198e-44 Mpc3 erg2 / (Angstrom2 s2 arcsec4 cm4)` for the
  intensity, where SIMPLE with astropy 5.2 writes `1.0 2.38267e+81 erg2 m2 /
  (Angstrom2 km2 Mpc s2 sr2)`, the same to 1e-6), and `k_bins` gets the
  unit h/Mpc (`1.0 0.6766 / Mpc` for h = 0.6766; SIMPLE writes the number
  1.0); project files `model-class/file_format*`. With `out_filename`
  None, nothing is written (SIMPLE stops).
* **Return values.** `get_model` takes `return_3d` too; the 3D model is
  real (SIMPLE: complex, with the rounding of its convolution as the
  imaginary part). `get_models` returns nothing, as in SIMPLE.
* **`get_noise`.** New: `get_noise(tracer)` returns the noise part of the
  model's P0 and P2 per k bin and the levels `P_shot` and `S_bar`, which
  SIMPLE only writes to the model's output file
  ([Outputs](outputs.md), "The noise in the power spectra").
* **`from_file`.** Loads the mock with `LognormalIntensityMock.from_file`
  and keeps the meshes named in `only_meshes` (none with `only_params`);
  the model itself needs only the inputs. The catalog is always kept, as in
  SIMPLE. The mask is part of the inputs and is always kept; SIMPLE sets
  `obs_mask` to None when `"obs_mask"` is not in `only_meshes`.
* **Not in the class.** SIMPLE's steps of the model are the pure
  functions of `simple_jax.pk_model` (in brackets): `kaiser_pkmu` and
  `Pm_kspec` (`matter_power`), `D_sq_par_of_k`, `D_sq_perp_of_k` and
  `D_of_k` (`damping`), `sky_subtraction_factor`, `removed_modes`,
  `convolve_window`, `white_noise_through_window`, `get_intensity_noise`
  (`intensity_noise`), `get_cross_noise` (`cross_noise`),
  `get_3d_pk_model` (`signal`, and `simple_jax.power_spectrum.
  bin_multipoles`), `intensity_shot_noise_per_slice`,
  `cross_shot_noise_per_slice`, `get_intensity_shot_noise`,
  `get_cross_shot_noise`, `luminosity_function_times_Lsq` and
  `integrate_luminosity_function_times_Lsq` (`slice_inputs()` of the
  class), `get_S_bar`, `get_Q_bar`, `get_observed_volume`, `weight_mesh_im`,
  `weight_mesh_ngal`, `k_N`, and the CIC corrections `D_cic_of_k` and
  `D_cic_corr` and `D_sq_tophat_of_k`, which no model of SIMPLE uses. So a
  script that sets `Pm_kspec` (as the validation does with SIMPLE) sets
  `Plin` instead.

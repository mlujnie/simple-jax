# Validation test plan

Every test the validation framework is meant to have, and where it stands.
A PR that adds or changes a planned test updates its line here, so a
reviewer can check that each planned test exists and tests what it says.

Status: **done** (with the test that does it), **partial** (what is
missing), or **planned**. Tier: fast, statistical (stat) or full.

## Configs

| Config | Contents | Status |
| --- | --- | --- |
| `realspace_unsmoothed` | all galaxies; no selection, noise, mask or smoothing; 64³ cells in a 512 Mpc/h box | done |
| `realspace_masked` | `realspace_unsmoothed` with the HETDEX-like mask (`get_hetdex_mask`, seed 0, averaged onto 64²) | done |
| `realspace_paper_small_all`, `_detected`, `_undetected` | `realspace_masked` with the paper's ÷5 flux limits as a smooth cubic in z, detected galaxies for n_gal and all, detected or undetected ones for the intensity, Gaussian spectral and angular smoothing of 4 and 2 Mpc/h, and pixel noise σ(z)/√(IFUs in the cell) (the paper's ÷30 noise, scaled to the Poisson noise; 0 off the mask) | done |
| `rsd_full` | `realspace_paper_small` with RSD | planned |
| `single_redshift` | `realspace_unsmoothed` with `single_redshift = True`: every galaxy at the box's redshift, so the same mean intensity, n̄ and Poisson noise in every slice | done: all of `test_realspace.py` except `test_galaxy_count` (same catalogs as config 1): the box mean intensity, galaxies and intensity per slice, monopole and quadrupole of n_gal, intensity and cross, and the `pk_3d_model` comparisons (needs SIMPLE #17 or later) |
| `limit_ngal`, `probabilistic_selection`, `brightness_temperature` / `nu_restframe` | one small config per code branch | planned |
| `generator_only` | the lognormal_galaxies tests on a 64³ grid | planned |
| `realspace_paper` | the unchanged paper config | planned (full tier) |

## The framework itself

| Test | Tier | Status |
| --- | --- | --- |
| Statistical tests: Hotelling T², per-bin and amplitude give uniform p-values for a correct code and fail an offset | fast | done: `test_stats.py` |
| Grid-lognormal expectation: linear limit, Bessel series, SIMPLE's binning (full-grid means, SIMPLE #12), weighted and masked fields, smoothing and pixel noise | fast | done: `test_expectation.py` |
| Seed lists are disjoint and share no density field | fast | done: `test_seed_lists.py` |
| Calibration: the current code against itself with disjoint seeds passes every statistical test | stat | planned |
| Diagnostic report: one HTML page per run | — | planned |

## SIMPLE pipeline

| Test | What it checks | Tier | Status |
| --- | --- | --- | --- |
| Number of galaxies | realized total vs `N_gal`; detected count per slice vs `mean_intensity_per_redshift(tracer="n_gal", galaxy_selection="detected")` × slice volume | stat | done: total for config 1 (`test_galaxy_count`); galaxies of the n_gal map per slice, all (configs 1, 2) or detected (config 3), vs the luminosity function's n̄ averaged over the slice (`test_galaxies_per_slice`) |
| Luminosity function | histogram of log10 L vs N_gal dn/dlog10L; Lmin ≤ L; the high-L tail | fast | done for SIMPLE and for `simple_jax.catalog`: `test_luminosity_draw` (10⁶ draws, χ² in 0.1-dex bins, the bins expected to hold < 10 galaxies merged into one tail bin; Lmin ≤ L ≤ 10¹⁰ Lmin; the place within each 10⁻³-dex cell uniform in the fainter and the brighter half (KS); same seed, same draw; another seed, another draw); for JAX, `test_luminosity_cells_zeros_and_finite_lmax` (a power-law table with zero rows and a finite Lmax: cell edges, probabilities to 1e-10, Lmin ≤ L ≤ Lmax; for Lmax = ∞ the 10⁴ cell centres exactly) |
| Selection function | fixed fluxes: `detected == flux > min_flux` exactly; detected fraction per slice; probabilistic branch per flux-ratio bin; `limit_ngal` | fast + stat | partial: done for SIMPLE on an injected catalog (`test_selection.py`): `detected == flux > min_flux` exactly for `min_flux` as a number, a table in z and a 3D mesh (cells from positions or stored indices, real space and RSD), a flux at the limit not detected; probabilistic branch, with the same four cell lookups: detected count per flux-ratio bin vs Σp (χ²), none detected below the table and all above it; `limit_ngal` as a number and as a table in z: the derived flux limit gives the target density to 2e-3; for the number, the detected fraction of 10⁶ drawn luminosities matches it. Detected galaxies per slice in an ensemble: done for config 3 (`test_galaxies_per_slice`). JAX port (`simple_jax/selection.py`): the `min_flux` tests (number, table in z, 3D mesh, probabilistic) also run on JAX, with the cell indices as input; `limit_ngal` in JAX is planned |
| Mean intensity per slice | mesh mean per slice vs `mean_intensity_per_redshift`, for all, detected and undetected; the JAX port of `mean_intensity_per_redshift` | stat + fast | done: box mean (`test_mean_intensity`) and each slice, after the smoothing (`test_mean_intensity_per_slice`), for all (configs 1–3), detected and undetected (config 3). JAX port (`simple_jax/mean_intensity.py`) done: SIMPLE and JAX each match a numpy copy of SIMPLE's integrals to 1e-10 at 7 fixed z, both tracers, all three selections, for the inputs of configs 1 and 3, config 3 with min_flux = 1e-19 as a number (L_lim below Lmin and the table) and config 3 with an unsorted toy table holding φ ≤ 0 entries, and both return the slice means for a `min_flux` mesh (`test_mean_intensity.py`, fast) |
| Brightness temperature and ν_restframe | the mean-intensity test on those branches | stat | planned |
| Real-space P(k) vs theory | ensemble-mean monopole and quadrupole vs the model per bin, for intensity, n_gal and cross; not for sky-subtracted tracers | stat | done for configs 1–3 (mask, selections, smoothing, Poisson and pixel noise) in `test_multipole`, checked against `pk_3d_model` by `test_signal_matches_pk_3d_model` and `test_noise_matches_pk_3d_model`; not for top-hat spectral smoothing |
| Redshift-space P(k) vs the current code | monopole and quadrupole vs the stored reference ensemble, two-sample Hotelling and per-bin | stat | planned |
| Smoothing transfer function | fixed mesh: P_smoothed / P_unsmoothed = D²(k_par, k_perp) for Gaussian and top-hat spectral and Gaussian angular smoothing | fast | done for SIMPLE and JAX (`simple_jax/smoothing.py`): `test_smoothing.py` checks Ĩ_smoothed = D Ĩ for every mode of one 64³ mesh (painted by SIMPLE; counted with numpy for JAX, which has no painting yet), so P_smoothed / P_unsmoothed = D² and the sign of D, for each smoothing alone and spectral with angular; also s_par for a line given in frequency (`dnu`) and the angular top-hat of `get_sky_background`, on both codes; and, for SIMPLE only, that `pk_3d_model`'s D² is the same and that the galaxy mesh is not smoothed |
| Sky-subtraction transfer function | fixed noise-free mesh: ratio = (1 − 2 jinc(k_perp R))², as `D_sq_tophat_of_k` | fast | planned |
| Noise cube | per-slice std vs `sigma_noise(z)`, mean ≈ 0, flat noise power S̄ V; scalar, table and HDF5-mesh `sigma_noise` | fast | done for SIMPLE: `test_noise_cube.py` on config 1 with an empty intensity map, for a scalar, a table (interpolated at the slice centres, constant beyond its ends) and config 3's HDF5 mesh (0 off the mask): per slice, the std (χ²) and mean of noise / σ, and a KS test for a Gaussian (`test_noise_per_slice`); 50 noise cubes through `Pk_multipoles` against white noise with the slice means subtracted, per bin (monopole and quadrupole) and amplitude (`test_noise_power`); no `sigma_noise` gives 0 (`test_no_noise`); the JAX noise cube is planned |
| Estimator and binning | `Pk_multipoles` on fixed fields: one plane wave on a general half-grid plane, on k_z = 0 and on k_z = k_N (intensity, n_gal); two plane waves (cross); a white-noise field against a numpy estimator on a cubic and a non-cubic grid. `bin_scipy` mode counts against an exact integer count, even and odd grid | fast | done: `test_estimator.py`, for SIMPLE and for `simple_jax.power_spectrum` |
| Mask | masked P(k) on fixed meshes vs an independent numpy calculation (no stored reference needed); masked ensemble vs the window-convolved model | fast + stat | done for SIMPLE: `test_mask_mesh.py` paints a plane-wave field and a white-noise field (seed 1) with config 2's mask and config 3's Gaussian smoothing, with n_mean(z) varied along the LOS, and checks the prepared intensity and n_gal meshes and the intensity, n_gal and cross multipoles against numpy (smoothing, whole-slice mean, then the mask) to 3e-5; ensemble vs the window-convolved model for `realspace_masked` (`test_multipole`); stored mask (`test_mask.py`). `pk_3d_model` (SIMPLE b059471 or later) agrees with the masked expectation, noise included (`test_noise_matches_pk_3d_model`); the JAX mask path is planned |
| Catalog geometry | `cosmo_redshift` vs astropy `z_at_value`; `RSD_Position = Position + v(1+z)/H`; flux = L / 4πD_L²; cell indices wrapped into the box; positions inside the box | fast | done on an injected catalog for SIMPLE and for `simple_jax.catalog` (`test_catalog.py`), both also against a numpy copy of SIMPLE's interpolation tables to 1e-12; positions inside the box and `RSD_redshift_factor` (set in the generator's loader) belong to the generator tests |
| Background cosmology (JAX) | `simple_jax.cosmology` E(z), H(z), D(z), D_L(z) vs astropy for flat ΛCDM and wCDM, with one, three or four massive, massless or no neutrinos and no radiation; gradients vs finite differences of astropy; jit | fast | done: `test_cosmology.py` |
| Fixed-catalog injection | one stored catalog (20,000 uniform galaxies, velocities, luminosities) and noise mesh through the pipeline with the config 3 settings (all, detected, undetected intensity); each galaxy's z, flux, detection and cell, the intensity and n_gal meshes and P(k) vs the stored `references/injection.h5`, without statistics: float64 values to 1e-10, the float32 meshes and P(k) to 1e-5, detection and cells exactly | fast | done for SIMPLE (`test_injection.py`, which also checks the stored file without SIMPLE); the JAX pipeline is planned (`--pipeline jax`) |
| Cross power and shot noise | cross spectrum, and `get_cross_shot_noise` = 0 for undetected intensity × detected n_gal | stat | done: cross spectrum for configs 1–3 (`test_multipole`); its noise, 0 for undetected intensity × detected n_gal, against `pk_3d_model` (`test_noise_matches_pk_3d_model`) |
| Seed reproducibility | same seed, same output; different seeds differ | fast | done: `test_seeds.py` |
| Save/load and downsampling | `save_to_file` / `from_file` round trip and `downsample_all_meshes` give the same P(k) | fast | planned |
| Model regression | `Power_Spectrum_Model` outputs on fixed inputs vs a stored reference | fast | planned |

## lognormal_galaxies generator

| Test | What it checks | Tier | Status |
| --- | --- | --- | --- |
| ξ and P_G tables | JAX vs C++ on the same input P(k); the same rows dropped where P_G ≤ 0 | fast | done: `test_gaussian_power.py` checks `simple_jax.gaussian_power` (FFTLog) on analytic pairs (a Gaussian, and the sharp cut at k = 100 h/Mpc) and against QUADPACK to 10⁻⁶; against the stored C++ tables for config 1 (`generator_tables_realspace_unsmoothed.h5`) to 2×10⁻³ in P_G on the k range of the grid, galaxies and matter, from the C++ ξ and from the JAX ξ, with the same rows kept up to k = 100 h/Mpc. The tolerance is the C++ code's own integration error (up to 1.3×10⁻³), not the 10⁻⁴ first planned |
| Gaussian field | shell-averaged \|G(k)\|² / (V P_G) = 1; Hermitian symmetry; DC = 0; grid variance = (1/V) Σ P_G | fast | done: `test_lognormal_field.py` on the C++ modes stored in `generator_fields.h5` (config 1's 64³ grid and a 16 × 9 × 11 grid) and on `simple_jax.lognormal_field`: G̃(0) = 0, G̃(−k) = G̃(k)* on the k_z = 0 and k_N planes, real self-conjugate modes; \|G̃\|² / (V P_G) of the independent modes in 10 shells against its Gamma distribution (one 64³ realization of each code, 20 JAX realizations of the small grid); the grid lengths and n of `lf.grid` as the C++; JAX grid variance vs (1/V) Σ P_G over 50 seeds. Finding: for odd n_x or n_y the C++ gives the modes of index (n − 1)/2 the frequency −(n + 1)/2, so a wrong P_G (`test_cpp_k_on_odd_axes`); the JAX code uses the right one |
| Lognormal transform | one-point PDF of 1 + δ is lognormal with the measured σ²; mean δ ≈ 0; P(k) matches the grid-lognormal expectation | fast | done: `test_lognormal_field.py`: δ_g and δ_m from the stored C++ modes through `simple_jax.lognormal_field` equal the C++ δ to 10⁻¹² in 1 + δ (both grids); ln(1 + δ) = G − σ²/2 cell by cell; over 50 JAX seeds on the 64³ grid, the grid mean of δ is 0 (t test) and the binned \|δ̃\|² / V of galaxies and matter matches the grid-lognormal expectation (Hotelling, per-bin and amplitude, 10 bins from k_F to k_N) |
| Matter–galaxy link | with `use_cpkG = 0`, G_g(k) / G_m(k) = √(P_G,g / P_G,m) for every mode | fast | done: `test_lognormal_field.py` to 10⁻¹² for the C++ modes of the small grid (which also checks the P_G spline against GSL's), for the 64³ C++ grid through δ_m, and for JAX on both grids |
| Velocities | for a fixed δ_m, v(k) = i aH f(k) k/k² δ_m(k) mode by mode | fast | planned |
| Poisson counts | for a fixed δ_g, per-cell counts have mean and variance n̄(1 + δ_g) | stat | planned |
| Positions | each galaxy inside its generating cell, uniform within it | fast + stat | planned |
| Catalog P(k) | unsmoothed real-space P(k) vs the grid-lognormal expectation + 1/n̄; RSD multipoles vs the stored C++ ensemble | stat | partial: real space done for config 1 (`test_multipole[n_gal]`) |
| Backend mixing | JAX generator into the current SIMPLE, and C++ generator into the JAX SIMPLE, each vs the reference | stat | planned |
| Output format | float32, same column order and units as the C++ binary | fast | planned |
| Seeds | different `seed_lognormal` values give different mode seeds | fast | planned |

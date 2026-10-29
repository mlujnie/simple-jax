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
| `realspace_paper_small` | the paper config scaled down: ÷5 flux limits, ÷30 noise, HETDEX-like mask, all three intensity selections, spectral and angular smoothing | planned |
| `rsd_full` | `realspace_paper_small` with RSD | planned |
| `single_redshift`, `limit_ngal`, `probabilistic_selection`, `brightness_temperature` / `nu_restframe` | one small config per code branch | planned |
| `generator_only` | the lognormal_galaxies tests on a 64³ grid | planned |
| `realspace_paper` | the unchanged paper config | planned (full tier) |

## The framework itself

| Test | Tier | Status |
| --- | --- | --- |
| Statistical tests: Hotelling T², per-bin and amplitude give uniform p-values for a correct code and fail an offset | fast | done: `test_stats.py` |
| Grid-lognormal expectation: linear limit, Bessel series, SIMPLE's binning (full-grid means, SIMPLE #12), weighted and masked fields | fast | done: `test_expectation.py` |
| Seed lists are disjoint and share no density field | fast | done: `test_seed_lists.py` |
| Calibration: the current code against itself with disjoint seeds passes every statistical test | stat | planned |
| Diagnostic report: one HTML page per run | — | planned |

## SIMPLE pipeline

| Test | What it checks | Tier | Status |
| --- | --- | --- | --- |
| Number of galaxies | realized total vs `N_gal`; detected count per slice vs `mean_intensity_per_redshift(tracer="n_gal", galaxy_selection="detected")` × slice volume | stat | partial: total done for config 1 (`test_galaxy_count`); detected count needs a config with a selection |
| Luminosity function | histogram of log10 L vs N_gal dn/dlog10L; Lmin ≤ L; the high-L tail | stat | planned |
| Selection function | fixed fluxes: `detected == flux > min_flux` exactly; detected fraction per slice; probabilistic branch per flux-ratio bin; `limit_ngal` | fast + stat | planned |
| Mean intensity per slice | mesh mean per slice vs `mean_intensity_per_redshift`, for all, detected and undetected | stat | partial: all galaxies done for config 1 (`test_mean_intensity`) |
| Brightness temperature and ν_restframe | the mean-intensity test on those branches | stat | planned |
| Real-space P(k) vs theory | ensemble-mean monopole and quadrupole vs the model per bin, for intensity, n_gal and cross; not for sky-subtracted tracers | stat | partial: configs 1 and 2 (mask) done (`test_multipole`, checked against `pk_3d_model` by `test_signal_matches_pk_3d_model` and `test_noise_matches_pk_3d_model`); noise and smoothing need `realspace_paper_small` |
| Redshift-space P(k) vs the current code | monopole and quadrupole vs the stored reference ensemble, two-sample Hotelling and per-bin | stat | planned |
| Smoothing transfer function | fixed mesh: P_smoothed / P_unsmoothed = D²(k_par, k_perp) for Gaussian and top-hat spectral and Gaussian angular smoothing | fast | planned |
| Sky-subtraction transfer function | fixed noise-free mesh: ratio = (1 − 2 jinc(k_perp R))², as `D_sq_tophat_of_k` | fast | planned |
| Noise cube | per-slice std vs `sigma_noise(z)`, mean ≈ 0, flat noise power S̄ V; scalar, table and HDF5-mesh `sigma_noise` | stat | planned |
| Estimator and binning | `Pk_multipoles` on fixed fields: one plane wave on a general half-grid plane, on k_z = 0 and on k_z = k_N (intensity, n_gal); two plane waves (cross); a white-noise field against a numpy estimator on a cubic and a non-cubic grid. `bin_scipy` mode counts against an exact integer count, even and odd grid | fast | done: `test_estimator.py`, for SIMPLE and for `simple_jax.power_spectrum` |
| Mask | masked P(k) on fixed meshes vs reference; masked ensemble vs the window-convolved model | fast + stat | partial: ensemble vs the window-convolved model done for `realspace_masked` (`test_multipole`); stored mask (`test_mask.py`); fixed-mesh test planned. `pk_3d_model` (SIMPLE b059471 or later) agrees with the masked expectation, noise included (`test_noise_matches_pk_3d_model`) |
| Catalog geometry | `cosmo_redshift` vs astropy `z_at_value`; `RSD_Position = Position + v(1+z)/H`; flux = L / 4πD_L²; positions inside the box | fast | planned |
| Cross power and shot noise | cross spectrum, and `get_cross_shot_noise` = 0 for undetected intensity × detected n_gal | stat | partial: cross spectrum done for config 1 (`test_multipole`) |
| Seed reproducibility | same seed, same output; different seeds differ | fast | done: `test_seeds.py` |
| Save/load and downsampling | `save_to_file` / `from_file` round trip and `downsample_all_meshes` give the same P(k) | fast | planned |
| Model regression | `Power_Spectrum_Model` outputs on fixed inputs vs a stored reference | fast | planned |

## lognormal_galaxies generator

| Test | What it checks | Tier | Status |
| --- | --- | --- | --- |
| ξ and P_G tables | JAX vs C++ on the same input P(k), to ~10⁻⁴; the same rows dropped where P_G ≤ 0 | fast | planned |
| Gaussian field | shell-averaged \|G(k)\|² / (V P_G) = 1; Hermitian symmetry; DC = 0; grid variance = (1/V) Σ P_G | fast + stat | planned |
| Lognormal transform | one-point PDF of 1 + δ is lognormal with the measured σ²; mean δ ≈ 0; P(k) matches the grid-lognormal expectation | stat | planned |
| Matter–galaxy link | with `use_cpkG = 0`, G_g(k) / G_m(k) = √(P_G,g / P_G,m) for every mode | fast | planned |
| Velocities | for a fixed δ_m, v(k) = i aH f(k) k/k² δ_m(k) mode by mode | fast | planned |
| Poisson counts | for a fixed δ_g, per-cell counts have mean and variance n̄(1 + δ_g) | stat | planned |
| Positions | each galaxy inside its generating cell, uniform within it | fast + stat | planned |
| Catalog P(k) | unsmoothed real-space P(k) vs the grid-lognormal expectation + 1/n̄; RSD multipoles vs the stored C++ ensemble | stat | partial: real space done for config 1 (`test_multipole[n_gal]`) |
| Backend mixing | JAX generator into the current SIMPLE, and C++ generator into the JAX SIMPLE, each vs the reference | stat | planned |
| Output format | float32, same column order and units as the C++ binary | fast | planned |
| Seeds | different `seed_lognormal` values give different mode seeds | fast | planned |

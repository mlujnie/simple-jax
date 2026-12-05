# Changes to the stored references

One line per (re)made reference: date, config, the commits it was made
with, and why.

- 2026-10-26 realspace_unsmoothed: first reference, SIMPLE fa5431c,
  lognormal_galaxies bb7334c, simple-jax 2a1987e.
- 2026-10-27 realspace_unsmoothed: adds mean_intensity and intensity_mean,
  for the intensity and cross tests; the other entries are bit-identical to
  the first reference. SIMPLE fa5431c, lognormal_galaxies bb7334c,
  simple-jax fb37b89.
- 2026-10-27 realspace_unsmoothed: remade on SIMPLE 60d4488, which draws
  luminosities only between Lmin and Lmax (SIMPLE #9). The intensity mean
  rises by 0.080%, the intensity P(k) by 0.16% and the cross P(k) by 0.080%;
  the n_gal entries are bit-identical. lognormal_galaxies bb7334c,
  simple-jax cbd5824.
- 2026-10-27 realspace_masked: first reference, SIMPLE 2afc46b,
  lognormal_galaxies bb7334c, simple-jax 436729f. Same seeds as the
  realspace_unsmoothed reference, so the catalogs and the N_gal and mean
  intensity entries are the same; only the P(k) entries carry the mask.
- 2026-10-29 realspace_unsmoothed and realspace_masked: remade on SIMPLE
  ec70c1b (PR #12), which bins P(k) with means over the full FFT grid
  instead of plain means over the rfft half grid. Same seeds (101-150), so
  N_gal, N_exp, the mean intensities and k_G, P_G are bit-identical. The
  mean k of each bin moves by up to 1.7% (first bin). Ensemble-mean changes,
  first bin / largest: n_gal P0 +0.19% / +0.57% (unsmoothed), +0.56% / +0.56%
  (masked); intensity and cross P0 +4.3% in the first bin, where the removed
  k_perp = 0 modes now weigh less; P2 changes by -0.37 P0 (n_gal) and -0.20 P0
  (intensity, cross) in the first bin and about -0.037 P0 near k_N/2.
  lognormal_galaxies bb7334c, simple-jax 3a4feac.
- 2026-10-29 realspace_paper_small_all, realspace_paper_small_detected and
  realspace_paper_small_undetected: first references, SIMPLE b7dbdf2 (main
  after #12, full-grid binning), lognormal_galaxies bb7334c, simple-jax
  6303bbc, seeds 101-150. The three share the catalogs and the n_gal map
  (detected galaxies); they differ in the galaxies in the intensity map.
- 2026-10-30 injection: first reference, SIMPLE fb42ed3 (main after #13),
  simple-jax ffec45c; lognormal_galaxies not used. One fixed catalog of
  20,000 uniform galaxies and one noise mesh (seed 1000), and SIMPLE's results
  on them for realspace_paper_small_all, _detected and _undetected: per-galaxy
  z, flux, detection and cell, the intensity and n_gal meshes and P(k). For
  float-precision comparisons of a pipeline (tests/test_injection.py). Python
  3.8.20, numpy 1.24.4, scipy 1.10.1, astropy 5.2.2, pmesh 0.1.59 (pip).
- 2026-10-30 generator_tables_realspace_unsmoothed: first reference, the
  xi(r) table of compute_xi and the P_G(k) tables of calc_pkG (galaxies,
  b = 1.5, and matter, b = 1) for validation/inputs/example_pk.dat, with the
  arguments SIMPLE fb42ed3 passes. lognormal_galaxies bb7334c, built with
  gfortran and g++ 13.3.0, GSL 2.7.1, FFTW 3.3.10. The galaxy table is
  bit-identical to k_G, P_G in realspace_unsmoothed.h5.
- 2026-10-30 generator_fields: first reference, the Gaussian modes G~_g
  (rfft half grid, before the c2r FFT) and the densities delta_g and delta_m
  of gen_Poisson_mock_LogNormal, use_cpkG = 0, with the P_G tables of
  generator_tables_realspace_unsmoothed.h5, on config 1's 64^3 grid (512
  Mpc/h, seed 12345) and on a 16 x 9 x 11 grid (box 130 x 70 x 85 Mpc/h,
  nmax 16, seed 678; G~_m stored too). lognormal_galaxies bb7334c with
  validation/generator/dump_intermediates.patch, built with g++ 13.3.0, GSL
  2.7.1, FFTW 3.3.10; made by validation/generator/make_field_reference.py
  at simple-jax dc9bb02.
- 2026-10-30 rsd_full: first reference, SIMPLE fb42ed3, lognormal_galaxies
  bb7334c, simple-jax 994892e, seeds 101-150. realspace_paper_small_all with
  RSD, for tests/test_rsd.py. Same seeds as the config 3 references, and
  N_gal, P_G and mean_intensity are identical to theirs; the maps are
  painted at the RSD positions. Python
  3.8.20, numpy 1.24.4, scipy 1.10.1, astropy 5.2.2, pmesh 0.1.59 (pip).
- 2026-10-30 pk_model_realspace_unsmoothed, _realspace_masked,
  _realspace_paper_small_all, _detected, _undetected and
  _sky_subtracted_tophat: first references of SIMPLE's `pk_3d_model`
  (`get_models()`, do_model_shot_noise False), made by
  `python -m validation.make_model_reference`: per tracer the signal and noise
  P0 and P2, k, mode counts, P_shot and S_bar. SIMPLE 19f81ce (main after
  #14, which fixes the sky-subtracted models), simple-jax 7ec8e3a;
  lognormal_galaxies not used. Python 3.8.20, numpy 1.24.4, scipy 1.10.1,
  astropy 5.2.2, pmesh 0.1.59 (pip). For float-precision comparisons of the
  model (tests/test_model_regression.py).
- 2026-10-30 single_redshift: first reference, SIMPLE 2d13927 (SIMPLE #17,
  which gives every slice the box's redshift in single-redshift mode),
  lognormal_galaxies bb7334c, simple-jax 39da6ed; seeds 101-150, the same
  as realspace_unsmoothed, so N_gal, N_exp, k_G and P_G are bit-identical
  and n_gal P(k) agrees to 1e-7. Python 3.8.20, numpy 1.24.4, scipy 1.10.1,
  astropy 5.2.2, pmesh 0.1.59 (pip). Needs SIMPLE #17 or later: before it,
  mean_intensity (the unit of the intensity map) was 5.81e-23 instead of
  K(z) rho_L = 7.79e-23 erg/s/cm^2/arcsec^2/A.
- 2026-10-30 generator_catalog: first reference, galaxy catalogs of
  gen_Poisson_mock_LogNormal on the grids, mode seeds and delta_g of
  generator_fields.h5 (checked to 1e-12), position seed 2 and count seed 3:
  the galaxies per cell on config 1's 64^3 grid with N_gal = 2^19, and the
  whole binary catalog file (N_gal = 4000) and velocity grid of the
  16 x 9 x 11 grid (from the dummy f(k) = 1 and aH = 100 km/s/(Mpc/h) of
  make_field_reference.run, so not physical velocities; the tests use them
  only as each cell's value). lognormal_galaxies bb7334c with
  validation/generator/dump_intermediates.patch, built with g++ 13.3.0, GSL
  2.7.1, FFTW 3.3.10; made by validation/generator/make_catalog_reference.py
  at simple-jax 47f8a71.
- 2026-10-30 realspace_limit_ngal: first reference, SIMPLE 19f81ce,
  lognormal_galaxies bb7334c, simple-jax fcb5f5f, seeds 101-150.
  realspace_paper_small_detected with limit_ngal = 4e-3 Mpc^-3 instead of
  the flux-limit table, for tests/test_realspace.py. Python 3.8.20, numpy
  1.24.4, scipy 1.10.1, astropy 5.2.2, pmesh 0.1.59 (pip).
- 2026-10-30 generator_velocities: first reference, the velocity grids v(x)
  (km/s, n0 x n1 x n2 x 3) of gen_Poisson_mock_LogNormal with
  output_velocity = 1 on the two grids of generator_fields.h5 (same P_G
  tables and seeds; its delta_m is checked to be bitwise the stored one),
  with the f(k) table of eisensteinhubaonu/compute_pk for config 1
  (Planck18, z = 2.2245) and SIMPLE's aH = 103.187 km/s/(Mpc/h), both
  stored in the file. lognormal_galaxies bb7334c (with
  dump_intermediates.patch applied, which does not change v), built with
  g++ 13.3.0, gfortran 13.3.0, GSL 2.7.1, FFTW 3.3.10; made by
  validation/generator/make_velocity_reference.py at simple-jax 3344946.
- 2026-10-30 generator_only: first reference, SIMPLE 5b792a5, lognormal_galaxies
  bb7334c (built with g++ 13.3.0, gfortran 13.3.0, GSL 2.7.1, FFTW 3.3.10),
  simple-jax d1d4007, seeds 101-150. Config 1's geometry with RSD and only
  the galaxy map (n_gal P0, P2, counts per slice), for tests/test_generator.py.
  f(k) is inputs/example_fnu.txt, the table compute_pk writes for config 1
  (identical to the one in generator_velocities.h5), so N_gal and P_G are
  those of the config 1 reference for the same seeds. Python 3.8.20, numpy
  1.24.4, scipy 1.10.1, astropy 5.2.2, pmesh 0.1.59 (pip).
- 2026-10-30 realspace_brightness_temperature: first reference, SIMPLE 19f81ce
  (SIMPLE #17 changes only the single-redshift mode, so it gives the same
  file), lognormal_galaxies bb7334c, simple-jax 7584875 (the same code was
  rebased as 65b97c5), seeds 101-150. Config 1 with
  the map in brightness temperature (uK) and the line given by nu_restframe;
  the intensity results are in uK. N_gal, n_gal_P0 and P_G are identical to
  realspace_unsmoothed.h5 (same catalogs). Python 3.8.20, numpy 1.24.4, scipy
  1.10.1, astropy 5.2.2, pmesh 0.1.59 (pip).
- 2026-10-30 realspace_probabilistic: first reference, SIMPLE 5b792a5,
  lognormal_galaxies bb7334c, simple-jax 12fe08f, seeds 101-150.
  realspace_paper_small_detected with min_flux as a 3D mesh and a
  selection_function table (SIMPLE's probabilistic selection), for
  tests/test_realspace.py. Made twice (the first time from 18c2c3b with
  tests and docs being edited); the two files are bit-identical. Python
  3.8.20, numpy 1.24.4, scipy 1.10.1, astropy 5.2.2, pmesh 0.1.59 (pip).
- 2026-10-31 rsd_full: not remade. rsd_full.yaml gained f_growth_filename:
  inputs/example_fnu.txt (simple-jax #51), so that the JAX generator gets
  velocities; the file's config attribute keeps the old text. The table is
  byte-identical to the one lognormal_galaxies' compute_pk (bb7334c) writes
  for this config, so the C++ results are unchanged (all outputs
  bit-identical for seed 101).
- 2026-10-31 realspace_probabilistic: remade with SIMPLE 22eac18 (PR #21:
  the n_gal map of a min_flux mesh is divided by the expected mean density
  of each slice, not by the measured slice means), lognormal_galaxies
  bb7334c, simple-jax 22c3da8, seeds 101-150. The n_gal and cross
  multipoles change; P_G, the counts and every intensity entry are
  identical. The low-k bins now keep their k_perp = 0 modes, which have
  mu = 1, so n_gal P2 changes most: its seed mean changes by a factor
  new/old - 1 = -0.61, -0.54, -0.59 and -0.86 in bins 0-3, which is 0.43,
  0.11, 0.11 and 0.07 of n_gal P0. The seed mean of n_gal P0 rises by
  9.3 % in bin 0 and by 0.3-2.6 % in bins 1-5. Cross P2 changes by up to
  5 % (at most 1.2 % of cross P0), and cross P0 by about +0.1 %. Python
  3.8.20, numpy 1.24.4, scipy 1.10.1, astropy 5.2.2, pmesh 0.1.59 (uv).
- 2026-10-31 realspace_limit_ngal: remade on SIMPLE 4289858 (was 19f81ce;
  SIMPLE #22, merged as a064a48; a064a48 adds only 1396077, a comment and tests, and
  SIMPLE #21, which changes only the min_flux-mesh path this config does not
  take), which makes the flux limit derived from limit_ngal exact: S_lim falls
  by 3.4e-4 to within 3e-8 of the exact value. The mean galaxies per slice
  rise by 3.29e-4 and the mean intensity by 9.1e-5; N_gal, N_exp, box_size
  and k are bit-identical. The newly detected galaxies are a random 3.3e-4
  of the catalog, and SIMPLE's expected density of each slice (3.30e-4) and
  mean intensity (9.1e-5), which the maps are divided by, rise with them. So
  the signals stay and only the noise terms change: the n_gal Poisson noise
  (N / n_bar^2) by -3.3e-4, the intensity noise (Poisson + pixel, / I^2) by
  -1.8e-4 (the new galaxies are at the flux limit, so their sum L^2 is
  neglected) and the cross noise (sum L / (I n_bar)) by -3.3e-4. Times the
  expected noise of compute_expected, this predicts a change of every P0 that
  grows with k to -6.4e-5 (n_gal), -1.28e-4 (intensity) and -6.1e-5 (cross) of
  P0 in the last bin. The measured seed means (in units of the old P0) are
  -6.1e-5, -1.28e-4 and -5.8e-5 there (+- 2.6e-5, 0.4e-5, 2.1e-5), with
  chi2 = 34.9, 33.6 and 32.0 for 37 bins against the prediction, and P2
  gives chi2 = 35.7, 49.3 and 53.5 (bins treated as independent). Checked
  with limit-ngal-exact/p0-change/ in the project files. lognormal_galaxies
  bb7334c, simple-jax c09d0ff, seeds 101-150. Python 3.8.20, numpy 1.24.4,
  scipy 1.10.1, astropy 5.2.2, pmesh 0.1.59 (pip).
- 2026-10-31 injection: remade with SIMPLE 18264e6, simple-jax f7444bb,
  adding six variants of realspace_paper_small_detected
  (make_reference.INJECTION_BRANCHES: single_redshift, min_flux as a number,
  I_nu with dnu smoothing, T_b of a line given by nu_restframe or by
  lambda_restframe, the sky-subtracted intensity and cross) for the JAX mock
  branches of step P8c. The catalog and noise mesh are bit-identical; the three
  config 3 groups moved by at most 5.5e-7 of the largest |value| (intensity
  P2 of _undetected), float32 rounding of this pmesh build. The file grew
  from 5.8 to 14.3 MB. Python 3.8.20, numpy 1.24.4, scipy 1.10.1, astropy
  5.2.2, pmesh 0.1.59 (pip).
- 2026-11-02 pk_model_realspace_probabilistic: new model reference (setup
  realspace_probabilistic of make_model_reference: min_flux a 3D mesh with
  a detection probability), for the JAX port of the expected means per slice
  of a min_flux mesh (step P5c). SIMPLE a064a48, simple-jax 4ab6e62. Python
  3.8.20, numpy 1.24.4, scipy 1.10.1, astropy 5.2.2, pmesh 0.1.59 (pip).
- 2026-11-02 injection: remade with SIMPLE a064a48, simple-jax 0a7e054,
  adding the variant `detected_rsd` of realspace_paper_small_detected
  (make_reference.INJECTION_BRANCHES: RSD True; the stored velocities, 300
  km/s rms per axis, move the galaxies by 2.9 Mpc/h rms along x, so 29% of
  them change cell and 85 are moved out of the box and wrapped) for the JAX
  RSD of step P8b. The group also stores RSD_Position, RSD_redshift and
  RSD_indices. The catalog, the noise mesh and the nine earlier groups are
  bit-identical. backends.run_reference_injected now computes the factor
  1 + v_x / c in float64, as SIMPLE's load_lognormal_catalog_cpp does (in
  float32 it moved RSD_redshift by up to 2.1e-7); no earlier group uses it.
  The file grew from 14.3 to 16.3 MB. lognormal_galaxies bb7334c (not used
  here). Python 3.8.20, numpy 1.24.4, scipy 1.10.1, astropy 5.2.2, pmesh
  0.1.59 (pip).
- 2026-11-02 injection: remade with SIMPLE a064a48, simple-jax dfea09d,
  adding three variants of realspace_paper_small_detected
  (make_reference.INJECTION_BRANCHES) for the JAX selections of step P8d:
  `detected_limit_ngal` (limit_ngal = 4e-3 Mpc^-3 instead of the flux-limit
  table: one flux limit for the box, 9,600 of the 20,000 galaxies detected),
  `detected_min_flux_mesh` (realspace_probabilistic's flux-limit mesh
  without its detection probability: a hard limit per cell, 9,854 detected)
  and `detected_min_flux_mesh_rsd` (the same with RSD, where SIMPLE takes the
  limit of the galaxy's RSD cell: 9,876 detected, 96 galaxies differ from
  real space). The catalog, the noise mesh and the ten earlier groups are
  bit-identical. The file grew from 16.3 to 21.2 MB. lognormal_galaxies
  bb7334c (not used here). Python 3.8.20, numpy 1.24.4, scipy 1.10.1,
  astropy 5.2.2, pmesh 0.1.59 (pip).
- 2026-11-03 pk_model_rsd_full: new model reference (setup rsd_full of
  make_model_reference: config 3 all with RSD, the Kaiser P_m with the
  config's f(k) table; get_models now passes the config's
  f_growth_filename when it has one, f = 1 otherwise, which changes no
  earlier setup since none has RSD), for the JAX model class of step P13.
  SIMPLE a064a48, simple-jax 1c99dc4. Python 3.8.20, numpy 1.24.4, scipy
  1.10.1, astropy 5.2.2, pmesh 0.1.59 (pip).
- 2026-11-16 rsd_full and generator_only: not remade. Since the pull request
  "aH given to the generator from the astropy cosmology" (simple-jax #125,
  audit finding W5), simple-jax gives the generator aH = H(z_mid) / h /
  (1 + z_mid) of the cosmology (103.447 km/s/(Mpc/h) for these configs),
  while both files were made with SIMPLE and so with SIMPLE's
  100 sqrt(Om0 (1 + z)^3 + Ode0) / (1 + z) = 103.187, 0.25 % smaller: their
  velocities and RSD displacements are 0.25 % smaller than those of the
  JAX code they are compared with. To be remade once SIMPLE has the same
  fix (mlujnie/simple #24).
- 2026-12-03 pk_model_sky_subtracted_tophat: remade with SIMPLE f346248
  (main after mlujnie/simple#27, which fixes the pixel noise of the
  sky-subtracted intensity for a mask and a sigma that both change within a
  slice, audit finding W4: an average over 100 random noise maps, numpy
  default_rng(0), in place of (1 - D_sky)^2 convolved with the window
  W sigma). Was SIMPLE 19f81ce. Only the noise of sky_subtracted_intensity
  changes: its noise P0 (Poisson plus pixel) is 1.55, 1.33 and 1.02 times
  the old one at k = 0.016, 0.108 and 0.385 h/Mpc, a change of up to 21 % of
  the old file's |signal P0| + |noise P0| per bin (17 % of the new file's;
  P2: up to 1.5 % and 1.4 %). Its signal P0
  and P2 move by at most 2.5e-8 of the old scale (tolerance of the tests
  1e-5); every other dataset is identical. With it the JAX tests no longer
  add "exact sum minus SIMPLE's term" to the stored noise
  (sky_pixel_noise_change of tests/test_model_regression.py, removed). The
  other pk_model references are not remade. simple-jax 3bba9c4. Python
  3.8.20, numpy 1.24.4, scipy 1.10.1, astropy 5.2.2, pmesh 0.1.59 (pip).
- 2026-12-04 rsd_full and generator_only: remade with SIMPLE f346248 (main
  after mlujnie/simple#24, which gives lognormal_galaxies aH = H(z) / h /
  (1 + z) of the astropy cosmology, 103.448 km/s/(Mpc/h) here, in place of
  100 sqrt(Om0 (1 + z)^3 + Ode0) / (1 + z) = 103.187), so that the stored
  C++ ensembles now have the aH that simple-jax gives its generator (see
  the line of 2026-11-16). Was SIMPLE fb42ed3 (rsd_full) and 5b792a5
  (generator_only). Same 50 seeds (101 to 150). Identical: N_gal, N_exp,
  box_size, k, k_G and mean_intensity; P_G differs by at most 3.1e-9
  relative (a different machine and compiler, not the change). The
  redshift-space multipoles, mean over the 50 seeds, move as the linear
  Kaiser estimate of docs/differences_from_simple.md, entry 12 (P0 +0.10 %,
  P2 +0.31 %) says: rsd_full P0 of n_gal, intensity and cross by +0.08 to
  +0.09 %, P2 by +0.33 to +0.38 % (median of the signed relative change
  over the 18 bins below k_N/2, where test_rsd.py compares); generator_only
  n_gal P0 and P2 by at most 9.6e-4 and 3.6e-3 of the largest |mean|. Every
  change of a mean is at most 0.28 of the 50-seed error of that bin. The
  galaxy and intensity means per slice move by at most 1.65e-4 and
  1.85e-4 of their own value (galaxies moved across slice edges), intensity_mean by 2.4e-7.
  lognormal_galaxies bb7334c with local changes ("-dirty"): build settings
  for macOS only (the include and library paths of libomp and rpath flags
  in the Makefiles) and a rebuilt binary of calc_cpk_const_los_v2, which
  the references do not use; no source file changed. simple-jax 3bba9c4 (validation code
  unchanged since). Python 3.8.18, numpy 1.24.3, scipy 1.10.1, astropy
  5.2.2, on a MacBook Pro (M1 Pro, osx-64 conda environment).

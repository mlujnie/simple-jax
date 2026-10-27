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

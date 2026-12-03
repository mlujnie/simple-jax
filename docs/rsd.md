# Redshift space: the cell size in the model

In redshift space the mocks of the built-in generator do not follow the
Kaiser formula (Kaiser 1987, MNRAS 227, 1), even where the density field is
linear. The velocity term of the formula is lowered by a factor that
depends on the cell size Δ of the mesh along the line of sight:

    P_m(k, μ) = (b + f μ² sinc(k_par Δ))² P_lin(k),    sinc(x) = sin(x) / x.

`Power_Spectrum_Model` uses this form by default (`rsd_cell_factor=True`;
`simple_jax.pk_model.rsd_cell_factor`). This page derives the factor, says
what it leaves out, and shows how far mocks and model agree. The original
SIMPLE with `lognormal_galaxies` builds its mocks in the same way and has
the same effect (found by the pre-publication audit of simple-jax c48cfd5,
finding W2); its model had the Kaiser formula without the factor up to
SIMPLE 25add5b and has the same factor, on by default, since SIMPLE ee72018
(SIMPLE pull request #28).

Short version for users:

* The factor is exact for the part of the map that is linear in the
  galaxies' shifts. It describes the mocks where the fields are linear
  (a small input P(k)) and, in addition, the shifts are small compared with
  a cell or k_par Δ is below about 1. Neither of the last two is enough on
  its own at a realistic amplitude.
* For a realistic amplitude, the quadrupole of the mocks differs by 10 % or
  more from the Kaiser formula and from the form with the factor from
  k ≈ 0.18 h/Mpc upwards, for cells of 8, 4 and 2 Mpc/h (z = 2, bias 1.5;
  the tables below). This excess over the linear model shrinks with the
  input P(k), so it is of second order in the fields and not an effect of
  the cells. Compare redshift-space mocks with a model only below that k,
  or with other mocks.
* For a catalog with its own velocities (`run_from_catalog`) the factor
  does not apply; use `rsd_cell_factor=False`.

## Where the effect comes from

Two steps of the mock together make it:

1. The generator makes the galaxy density and the velocity field on a
   grid. The galaxies of a cell are placed at random, uniformly in the
   cell, and **every galaxy of a cell gets the velocity of that cell**
   (`simple_jax/lognormal_catalog.py`, `padded_galaxies`; no
   interpolation, as in `lognormal_galaxies`).
2. The galaxies are moved along the line of sight x by
   s = v_x (1 + z) / H(z) and **painted on the same grid in the nearest
   cell** (`simple_jax/painting.py`, `paint`).

So all galaxies of a cell move together, by the same s, and are then
counted in cells of the same size.

## Derivation

One dimension is enough: the line of sight x. The other two coordinates
of a galaxy do not change. Cell j has the centre x_j = (j + 1/2) Δ and
holds N_j galaxies, uniformly distributed over the cell; all of them are
shifted by s_j. I write N'_j for the number of galaxies counted in cell j
after the shift, and take its expectation over the positions inside the
cells (the scatter around it is part of the Poisson noise).

**Step 1: how many galaxies of cell i end up in cell j.** After the shift
the galaxies of cell i are uniform on the interval of length Δ centred on
x_i + s_i. The fraction that lies in cell j is the length of the overlap
of that interval with cell j, divided by Δ. Two intervals of length Δ
whose centres are d apart overlap by Δ − |d| if |d| < Δ and not at all
otherwise. Here d = x_i + s_i − x_j. For |s_i| < Δ this gives

    into cell i itself (d = s_i):          1 − |s_i| / Δ
    into cell i + 1 (d = s_i − Δ):         s_i / Δ    if s_i > 0, else 0
    into cell i − 1 (d = s_i + Δ):         −s_i / Δ   if s_i < 0, else 0

and nothing into any other cell.

**Step 2: the count in cell j.** Cell j keeps its own galaxies that did
not leave and receives galaxies from its two neighbours:

    N'_j = N_j (1 − |s_j| / Δ) + N_{j−1} max(s_{j−1}, 0) / Δ + N_{j+1} max(−s_{j+1}, 0) / Δ.

With max(s, 0) = (|s| + s) / 2 and max(−s, 0) = (|s| − s) / 2, and
sorting the terms into those with s and those with |s|:

    N'_j = N_j
           + [ (N s)_{j−1} − (N s)_{j+1} ] / (2 Δ)
           + [ (N |s|)_{j−1} − 2 (N |s|)_j + (N |s|)_{j+1} ] / (2 Δ).        (1)

Equation (1) is exact for the expected counts as long as |s| < Δ in every
cell. Nothing was expanded. The second line is a centred difference of
N s over two cells. The third line is a second difference of N |s|; it
does not change sign with s.

**Step 3: Fourier space.** For a quantity A_j on the cells let
Ã(k) = Σ_j A_j e^{−i k x_j}. Shifting the index by one multiplies Ã by a
phase: Σ_j A_{j−1} e^{−i k x_j} = Σ_j A_j e^{−i k (x_j + Δ)} = e^{−i k Δ} Ã(k),
and in the same way A_{j+1} gives e^{+i k Δ} Ã(k). Equation (1) is then

    Ñ'(k) = Ñ(k) + [(e^{−i k Δ} − e^{i k Δ}) / (2 Δ)] (N s)~(k)
                 + [(e^{−i k Δ} − 2 + e^{i k Δ}) / (2 Δ)] (N |s|)~(k)

          = Ñ(k) − i [sin(k Δ) / Δ] (N s)~(k) − [(1 − cos(k Δ)) / Δ] (N |s|)~(k),        (2)

using e^{i y} − e^{−i y} = 2 i sin y and e^{i y} + e^{−i y} = 2 cos y.

**Step 4: compare with the continuum.** Without a grid, a density n(x)
whose elements move by s(x) changes to first order in s by −d(n s)/dx
(conservation of the number of galaxies), in Fourier space by
−i k (n s)~(k). In equation (2) the term linear in s has
−i sin(k Δ) / Δ in place of −i k. The ratio is

    [sin(k Δ) / Δ] / k = sin(k Δ) / (k Δ) = sinc(k Δ).

**Step 5: the Kaiser formula with the factor.** To first order in the
fields, N = N̄ (1 + δ_g) with δ̃_g = b δ̃_m, and N s = N̄ s. The generator
makes the velocity from the matter density as
ṽ(k) = i aH f(k) (k / k²) δ̃_m(k) (`lognormal_field.velocity_modes`), and for
galaxies at one redshift s = v_x / (aH), so
s̃(k) = i f (k_par / k²) δ̃_m(k). Putting this into the term linear in s of
equation (2), now with k_par for the wavenumber along the line of sight,
and dividing by N̄:

    −i [sin(k_par Δ) / Δ] · i f (k_par / k²) δ̃_m
        = f [k_par sin(k_par Δ) / (Δ k²)] δ̃_m
        = f (k_par² / k²) [sin(k_par Δ) / (k_par Δ)] δ̃_m
        = f μ² sinc(k_par Δ) δ̃_m,        μ = k_par / k.

Together with the density term, δ̃'(k) = (b + f μ² sinc(k_par Δ)) δ̃_m(k),
and the power spectrum is the form at the top of this page. For Δ → 0 the
factor is 1 and the Kaiser formula is recovered. At the Nyquist frequency
k_par = π / Δ the factor is 0; the generator also sets the velocity modes
at the Nyquist frequency to 0 (`docs/differences_from_simple.md`, entry 2).

The factor multiplies only the velocity term. The density term has no
factor: without shifts, the painted map is the generator's own grid of
counts.

### The same factor from the Fourier side

This is the route sketched in the audit report (six steps). It gives the
same factor and shows why it is the cell size of *both* steps that enters.
sinc(y) = sin(y) / y throughout.

1. *Top hat of one cell.* Before painting, the galaxies of cell i have the
   density (N_i / Δ) on the interval of length Δ centred on x_i + s_i. Its
   Fourier transform ∫ dx e^{−i k x} (...) is
   N_i e^{−i k (x_i + s_i)} (1/Δ) ∫_{−Δ/2}^{Δ/2} e^{−i k x} dx
   = N_i e^{−i k (x_i + s_i)} sinc(k Δ / 2), because
   ∫_{−Δ/2}^{Δ/2} e^{−i k x} dx = 2 sin(k Δ / 2) / k.
2. *Shift to first order.* e^{−i k s_i} = 1 − i k s_i + terms of order s_i².
3. *Sum over the cells.* ñ(k) = sinc(k Δ / 2) [Ñ(k) − i k (N s)~(k)], with
   Ã(k) = Σ_i A_i e^{−i k x_i} as above. Because x_i = (i + 1/2) Δ,
   Ã(k + 2π m / Δ) = Σ_i A_i e^{−i k x_i} e^{−i π m (2 i + 1)} = (−1)^m Ã(k)
   for every integer m.
4. *Painting in the nearest cell.* N'_j is the integral of n(x) over cell j,
   N'_j = ∫ dq/(2π) ñ(q) Δ sinc(q Δ / 2) e^{i q x_j}. Its transform on the
   cells is Ñ'(k) = ∫ dq/(2π) ñ(q) Δ sinc(q Δ / 2) Σ_j e^{i (q − k) x_j}. The
   sum over j is e^{i (q − k) Δ / 2} Σ_j e^{i (q − k) j Δ}
   = e^{i (q − k) Δ / 2} (2π / Δ) Σ_m δ_D(q − k − 2π m / Δ) (the Fourier
   series of a row of delta functions), and at q = k + 2π m / Δ the phase
   in front is e^{i π m} = (−1)^m. So, with k_m = k + 2π m / Δ,
   Ñ'(k) = Σ_m (−1)^m sinc(k_m Δ / 2) ñ(k_m)
   = Σ_m sinc²(k_m Δ / 2) [Ñ(k) − i k_m (N s)~(k)];
   the two factors (−1)^m, one from this step and one from step 3, cancel.
5. *The two sums.* Write y = k Δ / 2, so k_m Δ / 2 = y + π m and
   sin²(y + π m) = sin² y for every m. The partial-fraction series of the
   cotangent is cot y = Σ_m 1 / (y + π m), summed symmetrically (m and −m
   together), and its derivative is 1 / sin² y = Σ_m 1 / (y + π m)². Then

       Σ_m sinc²(y + π m)     = sin² y Σ_m 1 / (y + π m)² = 1,
       Σ_m k_m sinc²(y + π m) = (2 / Δ) sin² y Σ_m 1 / (y + π m)
                              = (2 / Δ) sin² y cot y = (2 / Δ) sin y cos y = sin(k Δ) / Δ.

   (I give no reference for the cotangent series whose equation number I
   have checked; `validation/tests/test_rsd_model.py::test_alias_sums`
   checks both sums numerically.)
6. *Result.* Ñ'(k) = Ñ(k) − i [sin(k Δ) / Δ] (N s)~(k), the first two terms
   of equation (2).

The Fourier route does not give the third term of equation (2). The second
sum of step 5 converges only when summed symmetrically, and the next order
in s would need Σ_m k_m² sinc²(y + π m) = (4 / Δ²) sin² y Σ_m 1, which
diverges: the painted map cannot be expanded in powers of s. The overlap
of step 1 of the derivation has a kink at s = 0, and the term in |s| is
what the expansion misses.

## What the factor leaves out

**The term in |s|.** The third term of equation (2),
−[(1 − cos(k_par Δ)) / Δ] (N |s|)~, is not in the model. It has two parts:

* The fluctuations of |s| around its mean add power,
  [(1 − cos(k_par Δ)) / Δ]² P_|s|(k), with P_|s| the power spectrum of |s|.
  They are not correlated with δ_m or s (|s| does not change when δ_m and
  s change sign), but |s| is of first order in the fields, so P_|s| is of
  the same order as P_lin: **this part does not go away for small
  amplitudes.** It is small at low k_par Δ, where
  (1 − cos(k_par Δ))² ≈ (k_par Δ)⁴ / 4.
* The mean of |s| lowers the density term: N |s| contains N̄ ⟨|s|⟩ δ_g,
  which adds −(⟨|s|⟩ / Δ) (1 − cos(k_par Δ)) b δ̃_m to δ̃'. For a Gaussian
  s with standard deviation σ_s, ⟨|s|⟩ = σ_s √(2/π). This part is smaller
  than the model's terms by the factor ⟨|s|⟩ / Δ, so it goes away when the
  shifts are small compared with a cell. It is not the only term of that
  order (the product δ_g s in N s, for one, is correlated with |s|); I did
  not derive the others.

How far this was checked (`docs/figures/rsd_abs_shift_term.py`; the first
case of the figure below with other amplitudes, 8 bins from k_F/2 to k_N,
P_|s| computed for a Gaussian s on the grid; run at simple-jax 9c6dc4e,
before simple-jax #127 changed P_lin by about 1 %): with the input 0.01 P_lin
(⟨|s|⟩ / Δ = 0.02, 960 mocks) the quadrupole of the mocks is 12, 12, 18 and
105 % above the model in the four bins above k_N/2 (2.3, 1.6, 1.2 and 3.0
standard errors); with the fluctuation part added it is within 1.5
standard errors in all eight bins but the first (−2.3 in both), and the
monopole stays within 2.2. With 0.05 P_lin (⟨|s|⟩ / Δ = 0.05, 480 mocks)
the terms of the next order show: the quadrupole of the mocks is 6 to 58 %
above the model in those four bins, 5 to 16 % below it with the
fluctuation part added, and 13 to 121 % above it with the mean part added
as well. So the fluctuation part is supported by the mocks of the smallest
amplitude, at the level of their errors, and the terms of the next order
are not under control. Neither part is in `Power_Spectrum_Model`.

**Shifts of a cell or more.** Equation (1) needs |s| < Δ. Larger shifts
carry galaxies beyond the neighbouring cell.

**Everything beyond linear order.** The terms of second order in the
fields, such as δ_g s in N s, and the difference between the lognormal
field on the grid and b² P_lin (`lognormal_P`, which is refused with RSD).
These are not grid effects of the velocities; the mocks with small cells
show them too (second table below).

**The window of the cells across the line of sight** does not enter: the
shift is along the line of sight only.

**A generator grid that is not the mesh** does not occur in simple-jax:
the generator works on the mesh, whose cells must be cubic
(`docs/differences_from_simple.md`, entry 13). SIMPLE's `lognormal_galaxies`
makes its own grid, which is the mesh only for cubic cells that divide the
box; the derivation takes the cells of the velocities to be the cells of
the painted map.

## Mocks against the model

![Ratio of the mean monopole and quadrupole of 480 redshift-space mocks to the model, with and without the factor, for three cases](rsd_cell_factor.png)

*Mean n_gal monopole (top) and quadrupole (bottom) of 480 mocks divided by
the model, for the Kaiser formula (orange squares,
`rsd_cell_factor=False`) and with sinc(k_par Δ) on the velocity term (blue
circles, the default). Error bars: standard error of the mean. Left: cells
of 8 Mpc/h with the input P(k) scaled by 0.05 (small shifts, nearly
Gaussian field); middle: cells of 8 Mpc/h; right: cells of 4 Mpc/h. In the
quadrupole panels the last points of the blue curves are above the plotted
range (table below). Code: simple-jax 4458c88 (the figure and all tables of this
page were made at that commit); mocks from
`IntensityMock.run_batch`, seeds 1 to 480; model from
`Power_Spectrum_Model.get_model("n_gal")`, which includes the shot noise
1/n̄ = 70.9 (Mpc/h)³. Setup: box 256 Mpc/h with 32³ or 64³ cells; astropy's
Planck18; one redshift z = 2 for all galaxies; bias 1.5; all galaxies of a
Schechter luminosity function above 2·10⁴¹ erg/s (236,685 on average); no
mask, smoothing or noise; 12 bins from k_F/2 to k_N. Theory P(k): P_lin(k)
and f(k) from `simple_jax.linear_power` (the Eisenstein & Hu fitting
formula; n_s = 0.9645, ln(10¹⁰ A_s) = 3.094), f = 0.955 to 0.956 at the k
of these grids. Script:
`docs/figures/rsd_cell_factor.py`.*

The numbers of the figure: the mean of the mocks divided by the Kaiser
formula and by the form with the factor, and the standard error of the mean
divided by the model with the factor ("error"):

Cells of 8 Mpc/h, input 0.05 P_lin (k_N = 0.3927 h/Mpc):

| k [h/Mpc] | k / k_N | P0: Kaiser | P0: with factor | P0 error | P2: Kaiser | P2: with factor | P2 error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.035 | 0.089 | 0.981 | 0.983 | 0.013 | 0.881 | 0.888 | 0.056 |
| 0.064 | 0.162 | 0.985 | 0.993 | 0.007 | 0.924 | 0.960 | 0.032 |
| 0.094 | 0.240 | 0.973 | 0.990 | 0.004 | 0.890 | 0.978 | 0.022 |
| 0.125 | 0.317 | 0.973 | 0.998 | 0.003 | 0.844 | 1.005 | 0.019 |
| 0.155 | 0.394 | 0.962 | 0.994 | 0.003 | 0.783 | 1.021 | 0.021 |
| 0.187 | 0.477 | 0.957 | 0.996 | 0.002 | 0.680 | 1.020 | 0.020 |
| 0.220 | 0.561 | 0.952 | 0.996 | 0.002 | 0.596 | 1.056 | 0.023 |
| 0.252 | 0.642 | 0.949 | 0.995 | 0.002 | 0.503 | 1.081 | 0.031 |
| 0.283 | 0.721 | 0.951 | 0.999 | 0.001 | 0.420 | 1.160 | 0.039 |
| 0.314 | 0.800 | 0.948 | 0.997 | 0.001 | 0.313 | 1.195 | 0.055 |
| 0.345 | 0.880 | 0.948 | 0.995 | 0.001 | 0.231 | 1.311 | 0.088 |
| 0.377 | 0.960 | 0.951 | 0.997 | 0.001 | 0.168 | 1.693 | 0.162 |

Cells of 8 Mpc/h, input P_lin (k_N = 0.3927 h/Mpc):

| k [h/Mpc] | k / k_N | P0: Kaiser | P0: with factor | P0 error | P2: Kaiser | P2: with factor | P2 error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.035 | 0.089 | 0.971 | 0.973 | 0.013 | 0.894 | 0.901 | 0.052 |
| 0.064 | 0.162 | 0.979 | 0.988 | 0.007 | 0.932 | 0.969 | 0.028 |
| 0.094 | 0.240 | 0.960 | 0.982 | 0.004 | 0.907 | 0.997 | 0.017 |
| 0.125 | 0.317 | 0.960 | 0.998 | 0.004 | 0.890 | 1.059 | 0.015 |
| 0.155 | 0.394 | 0.944 | 0.998 | 0.003 | 0.860 | 1.121 | 0.013 |
| 0.187 | 0.477 | 0.923 | 1.001 | 0.003 | 0.786 | 1.180 | 0.012 |
| 0.220 | 0.561 | 0.897 | 0.997 | 0.002 | 0.716 | 1.269 | 0.012 |
| 0.252 | 0.642 | 0.871 | 0.991 | 0.002 | 0.616 | 1.324 | 0.014 |
| 0.283 | 0.721 | 0.843 | 0.984 | 0.002 | 0.528 | 1.458 | 0.015 |
| 0.314 | 0.800 | 0.818 | 0.979 | 0.002 | 0.436 | 1.663 | 0.018 |
| 0.345 | 0.880 | 0.799 | 0.974 | 0.002 | 0.365 | 2.069 | 0.025 |
| 0.377 | 0.960 | 0.786 | 0.974 | 0.002 | 0.308 | 3.107 | 0.046 |

Cells of 4 Mpc/h, input P_lin (k_N = 0.7854 h/Mpc):

| k [h/Mpc] | k / k_N | P0: Kaiser | P0: with factor | P0 error | P2: Kaiser | P2: with factor | P2 error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.057 | 0.073 | 1.003 | 1.005 | 0.007 | 1.017 | 1.024 | 0.027 |
| 0.115 | 0.146 | 1.008 | 1.016 | 0.003 | 1.032 | 1.067 | 0.012 |
| 0.178 | 0.227 | 1.026 | 1.046 | 0.002 | 1.116 | 1.217 | 0.009 |
| 0.241 | 0.307 | 1.036 | 1.071 | 0.002 | 1.184 | 1.387 | 0.007 |
| 0.305 | 0.388 | 1.034 | 1.088 | 0.002 | 1.209 | 1.568 | 0.007 |
| 0.369 | 0.469 | 1.019 | 1.091 | 0.001 | 1.185 | 1.749 | 0.007 |
| 0.433 | 0.551 | 0.994 | 1.082 | 0.001 | 1.109 | 1.915 | 0.007 |
| 0.498 | 0.634 | 0.967 | 1.070 | 0.001 | 1.008 | 2.132 | 0.008 |
| 0.562 | 0.715 | 0.939 | 1.052 | 0.001 | 0.882 | 2.384 | 0.008 |
| 0.626 | 0.797 | 0.918 | 1.039 | 0.001 | 0.755 | 2.782 | 0.011 |
| 0.690 | 0.878 | 0.904 | 1.029 | 0.001 | 0.651 | 3.648 | 0.015 |
| 0.754 | 0.960 | 0.900 | 1.027 | 0.001 | 0.592 | 6.213 | 0.030 |

The same comparison in the same k bins for three cell sizes (input P_lin;
240, 240 and 96 mocks, seeds from 1; 8 bins from k_F/2 to 0.39 h/Mpc;
otherwise the setup of the figure; printed by the same script):

Cells of 8 Mpc/h (input P_lin, 240 mocks):

| k [h/Mpc] | P0: Kaiser | P0: with factor | P0 error | P2: Kaiser | P2: with factor | P2 error |
| --- | --- | --- | --- | --- | --- | --- |
| 0.045 | 0.984 | 0.989 | 0.014 | 0.979 | 1.000 | 0.048 |
| 0.087 | 0.964 | 0.982 | 0.006 | 0.891 | 0.970 | 0.023 |
| 0.133 | 0.956 | 0.997 | 0.004 | 0.879 | 1.070 | 0.017 |
| 0.180 | 0.931 | 1.002 | 0.003 | 0.812 | 1.167 | 0.016 |
| 0.227 | 0.892 | 0.995 | 0.003 | 0.702 | 1.283 | 0.014 |
| 0.273 | 0.853 | 0.987 | 0.003 | 0.552 | 1.389 | 0.018 |
| 0.320 | 0.816 | 0.978 | 0.002 | 0.428 | 1.689 | 0.023 |
| 0.368 | 0.790 | 0.976 | 0.002 | 0.331 | 2.741 | 0.045 |

Cells of 4 Mpc/h (input P_lin, 240 mocks):

| k [h/Mpc] | P0: Kaiser | P0: with factor | P0 error | P2: Kaiser | P2: with factor | P2 error |
| --- | --- | --- | --- | --- | --- | --- |
| 0.045 | 0.993 | 0.995 | 0.014 | 1.000 | 1.006 | 0.048 |
| 0.087 | 1.003 | 1.008 | 0.007 | 1.006 | 1.027 | 0.024 |
| 0.133 | 1.019 | 1.030 | 0.005 | 1.070 | 1.123 | 0.017 |
| 0.180 | 1.030 | 1.050 | 0.004 | 1.144 | 1.250 | 0.015 |
| 0.227 | 1.034 | 1.066 | 0.003 | 1.185 | 1.365 | 0.012 |
| 0.273 | 1.038 | 1.082 | 0.003 | 1.213 | 1.494 | 0.012 |
| 0.320 | 1.032 | 1.090 | 0.002 | 1.213 | 1.619 | 0.011 |
| 0.368 | 1.019 | 1.091 | 0.002 | 1.200 | 1.767 | 0.011 |

Cells of 2 Mpc/h (input P_lin, 96 mocks):

| k [h/Mpc] | P0: Kaiser | P0: with factor | P0 error | P2: Kaiser | P2: with factor | P2 error |
| --- | --- | --- | --- | --- | --- | --- |
| 0.045 | 0.995 | 0.996 | 0.024 | 0.985 | 0.987 | 0.072 |
| 0.087 | 1.015 | 1.016 | 0.011 | 1.047 | 1.052 | 0.040 |
| 0.133 | 1.027 | 1.030 | 0.006 | 1.111 | 1.125 | 0.023 |
| 0.180 | 1.049 | 1.054 | 0.005 | 1.204 | 1.230 | 0.020 |
| 0.227 | 1.065 | 1.074 | 0.005 | 1.292 | 1.338 | 0.018 |
| 0.273 | 1.078 | 1.090 | 0.005 | 1.340 | 1.410 | 0.018 |
| 0.320 | 1.084 | 1.100 | 0.004 | 1.414 | 1.517 | 0.015 |
| 0.368 | 1.085 | 1.105 | 0.003 | 1.467 | 1.610 | 0.014 |

The cells of 4 Mpc/h again with a smaller input P(k), in the same bins
(240 mocks each, seeds 1 to 240; σ_s = 1.17 and 0.52 Mpc/h, against 2.42
for the input P_lin):

Cells of 4 Mpc/h, input 0.25 P_lin (240 mocks):

| k [h/Mpc] | P0: Kaiser | P0: with factor | P0 error | P2: Kaiser | P2: with factor | P2 error |
| --- | --- | --- | --- | --- | --- | --- |
| 0.045 | 0.992 | 0.993 | 0.013 | 0.983 | 0.989 | 0.049 |
| 0.087 | 0.992 | 0.997 | 0.006 | 0.962 | 0.982 | 0.024 |
| 0.133 | 0.995 | 1.005 | 0.004 | 0.973 | 1.022 | 0.017 |
| 0.180 | 0.991 | 1.008 | 0.003 | 0.980 | 1.070 | 0.013 |
| 0.227 | 0.981 | 1.006 | 0.002 | 0.953 | 1.098 | 0.012 |
| 0.273 | 0.976 | 1.008 | 0.002 | 0.911 | 1.121 | 0.012 |
| 0.320 | 0.971 | 1.010 | 0.001 | 0.869 | 1.160 | 0.010 |
| 0.368 | 0.960 | 1.004 | 0.001 | 0.813 | 1.197 | 0.011 |

Cells of 4 Mpc/h, input 0.05 P_lin (240 mocks):

| k [h/Mpc] | P0: Kaiser | P0: with factor | P0 error | P2: Kaiser | P2: with factor | P2 error |
| --- | --- | --- | --- | --- | --- | --- |
| 0.045 | 0.994 | 0.996 | 0.013 | 0.977 | 0.983 | 0.054 |
| 0.087 | 0.990 | 0.993 | 0.006 | 0.939 | 0.959 | 0.028 |
| 0.133 | 0.992 | 0.999 | 0.004 | 0.939 | 0.985 | 0.022 |
| 0.180 | 0.994 | 1.004 | 0.002 | 0.937 | 1.024 | 0.018 |
| 0.227 | 0.983 | 0.996 | 0.002 | 0.899 | 1.036 | 0.021 |
| 0.273 | 0.982 | 0.997 | 0.002 | 0.816 | 1.005 | 0.020 |
| 0.320 | 0.986 | 1.001 | 0.001 | 0.776 | 1.036 | 0.023 |
| 0.368 | 0.978 | 0.995 | 0.001 | 0.692 | 1.019 | 0.028 |

What the numbers say:

* **Small shifts (first case; σ_s = 0.43 Mpc/h = 0.05 Δ).** With the
  factor the monopole agrees to 1 % in every bin above the first and the
  quadrupole to 6 % from 0.16 to 0.56 k_N (the first bin is 11 % low, twice
  its error). The mocks are 5 % below the Kaiser formula in the monopole
  and at half of it in the quadrupole at 0.64 k_N. The rise of the
  quadrupole ratio towards k_N is, as far as checked above, the term in
  |s|.
* **Cells of 8 Mpc/h (σ_s = 2.0 Mpc/h = 0.25 Δ).** With the factor the
  monopole agrees to 3 % everywhere; the mocks are up to 21 % below the
  Kaiser formula. The quadrupole is 6 % above the model with the factor at
  0.32 k_N and 18 % at 0.48 k_N.
* **Cells of 4 Mpc/h (σ_s = 2.4 Mpc/h = 0.6 Δ).** The Kaiser formula is
  closer to the mocks than the form with the factor: at 0.39 k_N the
  monopole of the mocks is 3 % above the Kaiser formula and 9 % above the
  form with the factor, the quadrupole 21 % and 57 %. This does not show
  that the factor is wrong at this cell size. At a fixed k up to about
  0.2 h/Mpc, the ratio of the mocks to the model with the factor is nearly
  the same for cells of 8, 4 and 2 Mpc/h (second table: quadrupole 1.17,
  1.25 and 1.23 at k = 0.18 h/Mpc, where the ratios to the Kaiser formula
  are 0.81, 1.14 and 1.20), so the factor does describe the dependence on
  the cell size there. What remains is that the mocks with a realistic
  amplitude have more power in redshift space than the linear formula,
  also for small cells (2 Mpc/h: monopole 5 % and quadrupole 20 % above the
  Kaiser formula at k = 0.18 h/Mpc). For cells of 4 Mpc/h this excess and
  the cell-size effect nearly cancel in the Kaiser formula.
* **The excess shrinks with the input P(k) (last two tables).** For cells
  of 4 Mpc/h the quadrupole of the mocks over the model with the factor is
  1.25, 1.07 and 1.02 at k = 0.18 h/Mpc and 1.77, 1.20 and 1.02 at
  0.37 h/Mpc for the input P_lin, 0.25 P_lin and 0.05 P_lin (errors 0.01 to
  0.03), and the monopole at 0.37 h/Mpc is 1.09, 1.00 and 1.00. So the
  excess is of second order in the fields: it is not a missing linear term
  and not the cell size. With 0.05 P_lin the model with the factor
  describes the quadrupole of the 4 Mpc/h mocks within two standard errors
  in all 8 bins up to k_N/2 and their monopole within 0.7 % (the last bin
  is 0.5 % low, which is 4 standard errors), where the quadrupole of the
  mocks is 31 % below the Kaiser formula (mocks / Kaiser 0.69). Which second-order term it is, I did not derive.
  The independent check of this page's pull request (simple-jax #130)
  measured the same with other seeds, and the check of SIMPLE #28 with a
  generator of its own.
* Above k_par Δ ≈ 1 with shifts that are not small compared with a cell
  (4 Mpc/h, k > 0.4 h/Mpc), the mocks lose much less quadrupole than the
  factor says: equation (1) no longer holds.

σ_s is the standard deviation of the shifts v_x / (aH) of the galaxies of
the generator's catalog of seed 1 (printed by the script).

## With RSD the signal is always b² P_lin based

`Power_Spectrum_Model(..., lognormal_P=True)` is refused with RSD, because
P_LN is the power spectrum of the lognormal field in real space. So in
redshift space the model's signal is built on b² P_lin, and the small
difference between the mocks' real-space power on the grid and b² P_lin
(`docs/differences_from_simple.md`, "The power spectrum model") is part of the mock-to-model difference above.

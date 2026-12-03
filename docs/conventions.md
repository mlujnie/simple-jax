# Conventions

Five conventions of simple-jax that are easy to read differently. Each is
SIMPLE's convention too unless it says otherwise. They are stated here with
the place in the code and with the size of the difference in one example.

The example for 1 to 4 is the quickstart setup (`examples/quickstart.yaml`):
astropy's Planck18, `redshift` 2, a box of 256 Mpc/h with 64³ cells, bias
1.5, Lyα as I_λ, a flux limit of 3 × 10⁻¹⁷ erg/s/cm², all galaxies in the
intensity map and the detected ones in the galaxy map, no mask. The numbers
are printed by `docs/figures/conventions_numbers.py` (run at simple-jax 5039a2f,
CPU, JAX 0.12.0.1, Python 3.12).

## 1. `redshift` is the middle of the box in redshift

The box spans z_mid − Δz to z_mid + Δz, where z_mid is the input `redshift`
and Δz is such that the comoving distance between the two ends is the box
length along the line of sight, D(z_mid + Δz) − D(z_mid − Δz) = L
(`simple_jax.catalog.redshift_along_los`). So z_mid is the midpoint of the
box in redshift. It is not the redshift of the box's centre in distance,
because D(z) is not linear in z.

In the example Δz = 0.1286: the box runs from z = 1.8714 to 2.1286. The
near half in redshift is 131.81 Mpc/h long and the far half 124.19 Mpc/h.
The redshift of the point 128 Mpc/h into the box, its centre in distance, is
1.9962.

What is computed at z_mid and used for the whole box: the input P(k) and
f(k) (a P(k) file is used as given and must be for this redshift), the
factor aH that turns the generator's displacement into a velocity, and the
comoving smoothing lengths and the sky-subtraction radius (see
[Inputs](inputs.md)). With `single_redshift: True`, every galaxy and every
slice is at z_mid.

The way back from the velocity to the RSD shift is not at z_mid: each
galaxy is moved by v_x (1 + z)/H(z) with its own redshift z
(`simple_jax.catalog.rsd`), so the shift is the generator's displacement
times aH(z_mid)/aH(z), which is 1 only at z_mid (or everywhere with
`single_redshift`). This is decided (decision D9 of the fix plan, Maja,
2026-12-03): the shift stays v_x / aH(z) at the galaxy's own redshift, with
aH(z) = H(z)/(1 + z), as in SIMPLE.

The two other options were measured against it before the decision: the
shift v_x / aH(z_mid), and that one times f(z) D(z) / (f(z_mid) D(z_mid)),
the velocity rescaled to the galaxy's redshift by linear growth. Setup:
`validation/configs/realspace_paper_all.yaml` with `RSD: True` (box
622 Mpc/h, 311³ cells, z_mid = 2.2245, bias 1.5, all galaxies in the
intensity map and the detected ones in the galaxy map, mask, flux limits,
smoothing and noise as in that file), 100 mocks, seeds 1 to 100, each run
with the three shifts from the same catalog, simple-jax 002969d; 24 k bins
from 0.04 to 1.0 h/Mpc. No theory P(k) enters: the numbers are differences
between mocks. Below k = 0.4 h/Mpc the two options change the mean P0 of
the galaxies by at most 0.12 %, of the cross power by 0.34 % and of the
intensity by 0.44 %, and the mean P2 by at most 0.44 %, 1.2 % and 2.1 %.
There the first option lowers them and the second raises them. In every bin
of the three (galaxies, cross power, intensity) the change of P0 and of P2
is at most 0.19 of the scatter of one mock.
(The script and its output are not in the repository; they are with the
report of fix plan PR 5c.)

## 2. `mean_intensity` is the average over the slices

The intensity map is divided by one number Ī, the output `mean_intensity`.
Each slice j of the mesh along the line of sight has a redshift z_j (that of
the slice's centre), and the luminosity function with the flux limit at z_j
gives the expected intensity I(z_j) of the galaxies in the map. Ī is the
mean of the I(z_j) over the slices (`IntensityMock.I_mean`). It is not
I(z_mid).

In the example I(z_j) falls from 9.860 × 10⁻²³ in the nearest slice to
7.408 × 10⁻²³ erg/s/cm²/Å/arcsec² in the farthest. Their mean is
8.585 × 10⁻²³, and I(z_mid) is 8.522 × 10⁻²³: Ī is 0.74 % above I(z_mid).

The intensity fluctuation that P(k) is computed from is I(x)/Ī − 1 with this
one Ī, so the expected value of the map, I(z_j)/Ī − 1, is not zero in a
slice: it runs from +0.149 to −0.137 in the example. The model
(`Power_Spectrum_Model`) contains this as the window I(z_j)/Ī that the
signal is multiplied by in each slice. The galaxy map is treated
differently: it is divided by the expected n̄(z_j) of its own slice, so its
expected fluctuation is zero in every slice.

## 3. The Poisson noise is not one number in a light-cone box

Because the expected intensity and number density change along the line of
sight, so does the Poisson (shot) noise. Per slice, in (Mpc/h)³ and before
smoothing and the mask (`Power_Spectrum_Model.slice_inputs`):

* intensity: (I(z_j)/Ī)² ρ_L2(z_j) / ρ_L(z_j)², with ρ_L and ρ_L2 the first
  and second moments ∫ L φ dL and ∫ L² φ dL of the luminosity function over
  the galaxies in the map;
* galaxies: 1/n̄(z_j);
* cross: I_both(z_j) / (Ī n̄(z_j)), with I_both the expected intensity of the
  galaxies that are in both maps.

In the example:

| | nearest slice | farthest slice | mean over the slices |
| --- | --- | --- | --- |
| intensity | 281.8 | 159.1 | 215.1 |
| galaxies, 1/n̄(z_j) | 295.2 | 432.8 | 358.9 |
| cross | 209.5 | 196.0 | 202.9 |

The noise of such a map is white within a slice, with a variance σ_j² that
depends on the slice. Its power spectrum at a mode k is the mean of σ_j²
over the cells times the cell volume: with ñ(k) = Σ_x n(x) e^(−ik·x) and
⟨n(x) n(x′)⟩ = σ_j(x)² for x = x′ and 0 otherwise,
⟨|ñ(k)|²⟩ = Σ_x σ_j(x)², the same for every k. So without smoothing and
mask the noise in P0 is the mean over the slices (the last column), and
this is the `P_shot` in the model's output file. Three things follow.

* 1/n̄ of the whole box is another number: the mean of 1/n̄(z_j) is 358.9
  (Mpc/h)³ here, and one over the mean of n̄(z_j) is 354.5 (Mpc/h)³, 1.2 %
  less. Subtracting V/N from the galaxy P0 leaves that difference in.
* The mask acts on the noise of all three (the model's noise of the galaxy
  map is the mean of W_g²/n̄(z_j) over the cells, with W_g the mask), and
  the smoothing on the noise of the intensity map and of the cross power.
  The model applies the smoothing mode by mode, so `P_shot` of the output
  file is the level before the smoothing, not the noise at each k. The
  model's noise at each k is its P0 with the signal set to zero:
  `Power_Spectrum_Model.get_noise(tracer)` returns it per k bin, together
  with `P_shot` and the pixel-noise level `S_bar`
  ([Outputs](outputs.md), "The noise in the power spectra").
* The noise of different modes is correlated: by the same sum,
  ⟨ñ(k) ñ*(k′)⟩ = Σ_x σ_j(x)² e^(−i(k−k′)·x), which is not zero for k ≠ k′
  that differ only along the line of sight. The size of this in the
  covariance of P(k) was not measured here.

## 4. The sign of the bias

The generator gives the galaxy field the correlation function b² ξ(r)
(`simple_jax.gaussian_power.gaussian_power`), and the velocities come from
the matter field, which does not contain b. So only b² enters a mock:
`bias: -1.5` gives the mock of `bias: 1.5`, equal in every number (checked
for seed 1 of the example with `simulate`). A mock with galaxies
anticorrelated with the matter cannot be made.

The model with RSD does contain the sign: its signal is
(b + f μ² sinc(k_∥ Δ))² P_lin ([Redshift space: the cell size in the model](rsd.md)). At
small k, where the sinc is 1, the Kaiser multipoles (Kaiser 1987, MNRAS 227,
1) are P0 = (b² + 2bf/3 + f²/5) P_lin and P2 = (4bf/3 + 4f²/7) P_lin. With
f = 0.958 (the example's growth rate at small k) these are 3.391 and 2.440
times P_lin for b = 1.5, but 1.476 and −1.391 for b = −1.5. A model with a
negative bias therefore does not describe the mock made with the same
input. Give a positive `bias`: since fix plan PR 6c a `bias` that is not
above 0 raises a `ValueError` when the mock or the model is made (before,
it was accepted, and mock and model disagreed without a word).

## 5. With a flux-limit mesh, each mock is divided by its own mean intensity

Without a `min_flux` mesh, Ī is the expected value of section 2, the same
number for every mock and for the model. With a `min_flux` mesh (a flux
limit per cell), the mock's Ī is the measured mean of its own intensity
mesh (`IntensityMock.I_mean`; SIMPLE does the same), while the model divides
by the expected mean (`Power_Spectrum_Model.mean_intensity`), since it has
no mesh to measure. The galaxy map is divided by the expected n̄(z_j) in
both cases.

The measured mean differs from mock to mock. A mock whose measured mean is
Ī_m has, at every k ≠ 0, the intensity P(k) of the same map divided by the
expected mean Ī_e times (Ī_e/Ī_m)², and its cross P(k) times Ī_e/Ī_m. The
mode k = 0 of the intensity map is exactly zero in every mock.

Measured for `validation/configs/realspace_probabilistic.yaml` (box
128 Mpc/h, 64³ cells, z_mid = 2.2245, bias 1.5, the detected galaxies in
both maps, a `min_flux` mesh with a detection probability, mask, smoothing
and noise as in that file; 320 mocks of `run_batch`, seeds 1 to 320,
simple-jax 5039a2f): Ī_m/Ī_e has the mean 0.99991 ± 0.00011 and the
standard deviation 0.0020, from 0.9952 to 1.0056. So the measured mean has
no offset from the expected one at the level of 1 × 10⁻⁴ (the first 64 of
these mocks alone gave 0.9995 ± 0.0002, which was chance; the independent
check of simple-jax #133 found 1.00000 ± 0.00013 for seeds 65 to 320). The
convention changes the intensity P(k) of one mock by up to 1.0 % among
these 320, and the mean of (Ī_e/Ī_m)² over them is 1.0002, so the ensemble
mean by 0.02 %, which is within the error of that mean. In a smaller box or
with fewer galaxies the scatter of Ī_m is larger; that was not measured.

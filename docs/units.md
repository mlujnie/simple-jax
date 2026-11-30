# Units

simple-jax uses SIMPLE's units, with one exception: a map of the specific
intensity per unit frequency, I_ν (a line given by `nu_restframe`), is in
Jy/sr, where SIMPLE uses erg/s/cm²/arcsec²/Hz. This page lists the units of
the inputs and the results, explains the I_ν exception, and says how units
are converted when files are written and read. Code: simple-jax main
3b76b04 (after #80, float32) and SIMPLE a064a48.

## The map unit

The mean intensity Ī (`mean_intensity`) is in the *map unit* below, and the
intensity map and the noise map are returned in units of Ī, as in SIMPLE:
numbers of order one, which times `mean_intensity` are the maps in the map
unit ([Outputs](outputs.md)). Painting, smoothing and the noise input work
in the *map
unit*, `mock.unit`, which depends on the kind of map:

| Map | Set by | `mock.unit` | SIMPLE's unit |
| --- | --- | --- | --- |
| I_λ | `lambda_restframe` | erg/s/cm²/arcsec²/Å | the same |
| I_ν | `nu_restframe` (no `lambda_restframe`) | **Jy/sr** | erg/s/cm²/arcsec²/Hz |
| T_b | `brightness_temperature: True` | μK | the same |

### Why I_ν maps are in Jy/sr

Since #80 (step P16) the maps are float32. The smallest normal float32
number is 2⁻¹²⁶ = 1.18e-38 (IEEE 754; `numpy.finfo(numpy.float32).tiny`).
XLA on a CPU sets smaller float32 numbers to 0 (flush to zero), where numpy
keeps them as subnormal numbers: in JAX on a CPU,
`jnp.float32(1e-37) * 1e-3` gives 0.

In SIMPLE's unit, a line intensity map is close to that limit. For the
Lyman-α injection run `detected_nu_restframe` of the validation (SIMPLE
18264e6's fixed catalog of 20,000 galaxies, `validation/references/injection.h5`;
512 Mpc/h box, 64³ cells, z_mid = 2.22, ν_0 = 2.466e15 Hz, the cosmology
`validation/inputs/example_cosmology.ecsv`, the flux-limit table
`flux_limits_smooth.ecsv`, detected galaxies, Gaussian smoothing along and
across the line of sight, the 64³ HETDEX-like mask, no noise), the expected
mean intensity Ī is 3.4e-34 erg/s/cm²/arcsec²/Hz and the stored mesh has a
maximum of 6.1e-34; 4.4 % of its cells have |I| below 1.2e-38 (project
files `units-docs/inu_file_units_out.txt`). With float32 maps in SIMPLE's
unit, the JAX I_ν mesh differed from SIMPLE's by up to 1.9e-5 of its
maximum, and the intensity P2 by 9.4e-5 (project files `float32/README.md`).
In Jy/sr the same run agrees with SIMPLE to 3.0e-7 in the mesh and 5.9e-7
in P2 (#80's branch at 98164cd, `float32/injection_diffs_branch_jysr_out.txt`;
the float64 code before #80, main 0b3bfdb: 1.2e-7 and 8.0e-7,
`float32/injection_diffs_main_out.txt`; each relative to the largest stored
value). Maja chose Jy/sr for all I_ν outputs on 2026-11-04
(#80).

The conversion factor follows from the definitions 1 Jy = 10⁻²³ erg/s/cm²/Hz
and 1 arcsec = π / (180 · 3600) rad:

    1 arcsec² = (4.8481e-6 rad)² = 2.3504e-11 sr

    1 erg/s/cm²/arcsec²/Hz = 10²³ Jy / (2.3504e-11 sr) = 4.2545e33 Jy/sr

So 1e-34 erg/s/cm²/arcsec²/Hz is 0.43 Jy/sr, and the Lyman-α run above
has Ī = 1.44 Jy/sr and a largest cell of 2.60 Jy/sr. astropy gives the same
factor, `(u.erg / u.s / u.cm**2 / u.arcsec**2 / u.Hz).to(u.Jy / u.sr)`
(astropy 8.0.2). A cell of 1.2e-38 in SIMPLE's unit is 5e-5 Jy/sr, 33
decades above the float32 limit.

I_λ maps keep SIMPLE's unit: their mean intensities are 4e-25 to 8e-23
erg/s/cm²/arcsec²/Å in the injection runs (`differences_from_simple.md`),
more than 13 decades above the limit. T_b maps in μK are far from it too:
the T_b map of the same line and catalog (`detected_brightness_temperature_nu`)
has a mean of 4.4e-13 μK and its smallest nonzero cell is 1.0e-18 μK.

The power spectra do not depend on the map unit (see below), so this
changes only the meshes, the mean intensity and the unit attributes in the
files.

## Inputs

As in SIMPLE, an input with a dimension is an astropy quantity, or a string
that gives one, as in SIMPLE's YAML files (read without `eval`, see
[Inputs](inputs.md); e.g.
`'1215.67 * u.angstrom'` or `'np.array([512, 512, 512]) * u.Mpc / cosmo.h'`).
`LognormalIntensityMock` converts each one to its own unit once, when it is
made, so any unit of the right dimension can be given. For example
`sigma_noise = 0.5 * u.Jy / u.sr` and the same intensity in SIMPLE's unit,
`1.175e-34 * u.erg / u.s / u.cm**2 / u.arcsec**2 / u.Hz`, give the same
noise (`mock.sigma_noise` 0.5 and 0.49999999999999994; project files
`units-docs/inu_file_units.py`).

| Input | Converted to | Note |
| --- | --- | --- |
| `box_size`, `voxel_length` | Mpc/h | |
| `lambda_restframe`, `dlambda` | Å | |
| `nu_restframe`, `dnu` | Hz | |
| `Lmin`, `Lmax` | `luminosity_unit` | |
| `luminosity_unit` | erg/s | |
| `luminosity_function` | L in `luminosity_unit`, dn/dL in Mpc⁻³ per `luminosity_unit` | numbers, as in SIMPLE; Mpc without h, see "Where h is" below |
| `min_flux` | erg/s/cm² | a number, a mesh, an ECSV table of z, an HDF5 file or a function of z, each with its unit |
| `limit_ngal` | Mpc⁻³ | Mpc without h, as in SIMPLE; a quantity in another unit is converted |
| `sigma_noise` | the map unit | must have a unit, see below |
| `sigma_beam`, `footprint_radius` | rad | |
| `kmin`, `kmax`, `dk` | h/Mpc | a plain number is in h/Mpc, as in SIMPLE (`dk`: see the differences page) |
| `redshift`, `bias`, `n_s`, `lnAs`, `N_mesh`, `nkbin` | no unit | |
| `input_pk_filename`, `f_growth_filename` | k in h/Mpc, P in (Mpc/h)³ | text files without units, as in SIMPLE |

### `sigma_noise` must have a unit

A `sigma_noise` that is a plain number (e.g. `sigma_noise: 0.5`), a plain
array, or a function of z that returns plain numbers stops with an error:
a `ValueError` that names `sigma_noise` (since fix plan PR 6c; before,
astropy's `UnitConversionError`). It holds
astropy's message ("'' (dimensionless) and 'Jy / sr' (surface
brightness) are not convertible" for an I_ν map). It is never read as a
number in the map unit. Checked in simple-jax 3b76b04 for an I_ν map
(project files `units-docs/inu_file_units.py` and `_out.txt`) and, by the
reviewer of #85, for an I_ν and an I_λ map with a number, a plain array, a
function returning numbers and the YAML string `'0.5'`
(`units-docs/review/review_checks.py` and `_out.txt`). SIMPLE
a064a48 also needs a quantity: its `get_intensity_noise_cube` calls
`sigma_noise.to(...)` (`simple/simple.py:2645`), which a Python float does
not have (inferred from the code, not run). So an input dictionary written
for SIMPLE, with `sigma_noise` in SIMPLE's I_ν unit, gives the same noise
in simple-jax. Until simple-jax #86, the module docstring of
`simple_jax.mock` wrongly said that a plain number is read in the map unit;
#86 corrected it.

## Results

| Result | Unit | SIMPLE |
| --- | --- | --- |
| `Position`, `RSD_Position`, `box_size` | Mpc/h | the same |
| `Velocity` | km/s | the same |
| `cosmo_redshift`, `RSD_redshift` | none | the same |
| `luminosity` | erg/s | in `luminosity_unit` |
| `flux` | erg/s/cm² | `luminosity_unit`/cm² (the same for `luminosity_unit` = erg/s) |
| `mean_intensity` | the map unit | SIMPLE: 1.0 in a unit that is Ī itself; the same intensity, except I_ν (Jy/sr here) |
| `intensity_mesh`, `noise_mesh` | Ī = `mean_intensity` | the same |
| `n_gal_mesh` | (h/Mpc)³ | SIMPLE: Mpc⁻³; the same density ([Differences](differences_from_simple.md), entry 18) |
| `k` (bin means) | h/Mpc | the same |
| P0, P2 of every tracer, and the model's (`get_model`) | (Mpc/h)³ times Ī² (intensity, sky_subtracted_intensity), Ī (cross, sky_subtracted_cross) or 1 (n_gal), with Ī = `mean_intensity` | the same |

### Where h is

Lengths, volumes and number densities that simple-jax returns or keeps as
attributes are in powers of Mpc/h:

| Quantity | Unit |
| --- | --- |
| positions, `mock.box`, `mock.box_size`, the smoothing lengths `mock.s_par`, `mock.s_perp`, the sky radius | Mpc/h |
| the cell volume `mock.V_cell`, the box volume `mock.box_volume` | (Mpc/h)³ |
| `n_gal_mesh`, `mock.n_bar()`, `mock.n_bar_gal`, and of `LognormalIntensityMock` `n_bar_gal_mesh`, `n_gal_detected`, `mean_ngal_per_redshift_mesh` | (h/Mpc)³ |
| k, P(k) | h/Mpc, (Mpc/h)³ |

A number density n in (h/Mpc)³ is n in Mpc⁻³ divided by h³, and a volume V
in (Mpc/h)³ is V in Mpc³ times h³: 1 Mpc/h = (1/h) Mpc, so
1 (Mpc/h)³ = h⁻³ Mpc³ and 1 (h/Mpc)³ = h³ Mpc⁻³. With astropy,
`mock.Mpch` is the unit Mpc/h of the mock's cosmology, and those of the
table above that are quantities convert themselves:

```python
n = results["n_gal_mesh"] * mock.Mpch**-3  # a quantity in (h/Mpc)³
n.to(u.Mpc**-3)                            # the same density in Mpc⁻³
mock.box_volume.to(u.Mpc**3)
```

The unit is named `(Mpc/h)` for every mock, and it is the Mpc/h of that
mock's own h: the same box of 6770705.6 Mpc³ prints as
`2097152.0 (Mpc/h)3` for h = 0.6766 and as `4935844.4 (Mpc/h)3` for
h = 0.9. The two units are not equal, and astropy converts between them
when quantities of two mocks are combined, so no number is wrong; only the
printed name does not show which h it is. A quantity in `mock.Mpch` that is
given as an input (such as another mock's `box_size`, or
`kmin = 0.03 / mock.Mpch`) is written to a saved mock file in Mpc with all
digits, since astropy cannot read the name `(Mpc/h)` back.

Three things are without h, as in SIMPLE:

* the inputs `luminosity_function` (dn/dL in Mpc⁻³ per `luminosity_unit`)
  and `limit_ngal` (Mpc⁻³). A luminosity function table or function is
  plain numbers, so simple-jax cannot tell if it was meant in h³ Mpc⁻³:
  such a table is read as Mpc⁻³ and gives 1/h³ times too many galaxies
  (3.2 times for h = 0.6766). Multiply a dn/dL in h³ Mpc⁻³ by h³ before
  giving it;
* what `LognormalIntensityMock` derives from the luminosity function
  under SIMPLE's names: `luminosity_function`, `dn_dlogL`, `L_dn_dL`,
  `mean_selected_luminosity_moment` (Mpc⁻³) and
  `intensity_per_luminosity_density` (per erg/s/Mpc³);
* the cell volume in the intensity of a galaxy,
  c L / (4π λ₀ H(z) V_cell (1 + z)²) for I_λ: there V_cell is in Mpc³,
  because H(z) is in km/s/Mpc (`simple_jax.painting`). It is
  `mock.V_cell_Mpc3` = `mock.V_cell` / h³; `mock.intensity(L, z, V_cell_Mpc3)`
  takes it in Mpc³.

Distances from the observer (the luminosity distance of the fluxes,
`LognormalIntensityMock.get_comoving_distance_per_delta_z`, a quantity) are in Mpc and
fluxes in erg/s/cm². `validation/tests/test_little_h.py` runs one setup
given without h with h = 0.6766 and h = 0.9 and finds the same maps and
P(k) in units without h.

There are two ways to get them:

* SIMPLE's step methods and attributes of
  `simple_jax.simple_interface.LognormalIntensityMock` (`run`,
  `paint_intensity_mesh`, `cat`, `intensity_mesh`, `mean_intensity`, ...)
  hold astropy quantities in these units, as SIMPLE does.
* The pure steps of `simple_jax.mock.IntensityMock` (`run_from_catalog`,
  `simulate`, `run_batch`, `multipoles`, ...) take and return plain numbers
  (numpy or JAX arrays) in these units. A noise mesh given to
  `run_from_catalog` is an input and so a plain array in the map unit,
  like `sigma_noise`; the meshes given to `multipoles` are in the units
  of the table, as the steps return them.
  `mock.units()` gives the unit of each key with a fixed unit and `mock.numbers(...)` turns
  quantities into numbers; `lim.quantities(results)` (LognormalIntensityMock)
  turns results into quantities.

For the comparisons with SIMPLE, the validation converts simple-jax's I_ν
results to SIMPLE's unit, in numpy (`validation.backends.in_simple_units`).

### The power spectra are in units of the mean intensity

The intensity power spectrum is that of the intensity fluctuation
δI = I − ⟨I⟩, so it has the dimension of volume times intensity squared,
and the cross power spectrum volume times intensity (SIMPLE paper, Lujan
Niemeyer et al. 2023, ApJ 958, 4, Sec. 2.1, Eqs. 10, 12 and 14). As in
SIMPLE and in the paper's Figs. 3 and 4, simple-jax gives them in the unit
u_I = ⟨I⟩ = Ī, the mean intensity, and the galaxy power spectrum in
u_g = 1: the intensity P0 and P2 are in u_I² (Mpc/h)³, the cross P0 and P2
in u_I (Mpc/h)³ and the n_gal P0 and P2 in (Mpc/h)³. Multiply by
`mean_intensity`² (intensity) or `mean_intensity` (cross) to get them in
the map unit, in float64: Ī² of an I_λ map is about 1e-45
(erg/s/cm²/arcsec²/Å)², below float32's smallest normal number 1.2e-38.

`mock.in_physical_units(results)` does this and returns astropy
quantities: k in h/Mpc, the P0 and P2 in the map unit squared (intensity)
or the map unit (cross) times (Mpc/h)³, the intensity and noise maps in
the map unit (float64), and the other keys with their units. For results
of `run_batch` each mock is multiplied by its own Ī (every P(k) and map
then needs the axis of mocks in front; a ValueError names a key without
it). A value that is an astropy quantity already is converted with its own
unit and not multiplied by Ī again: the output of an earlier call comes
back unchanged, `lim.intensity_mesh` of a `LognormalIntensityMock` (unit
Ī, or the map unit after `.to(lim.unit)`) gives the map in the map unit,
and `mean_intensity`, `k` or `n_gal_mesh` in other units are converted. A
quantity whose unit does not fit (for example a cross P(k) given as the
intensity's) raises astropy's `UnitConversionError`. The end of
`examples/quickstart.py` prints the first bin of the intensity P0 of its
first mock in three units:

```python
results_0 = {key: value[0] for key, value in results.items()}  # the first mock
physical = mock.in_physical_units(results_0)
k, P0 = physical["k"], physical["intensity_P0"]
P0[0]                                # in mock.unit² (Mpc/h)³
P0.to(mock.unit**2 * u.Mpc**3)[0]    # in mock.unit² Mpc³: divided by h³
k.to(1 / u.Mpc)[0]                   # in 1/Mpc: times h
results_0["intensity_P0"][0]         # as returned: in Ī² (Mpc/h)³
```

The model's `get_model` returns plain numbers in the same units as the
mock's P(k); `P0 * model.mean_intensity**2 * model.Mpch**3` is the model
of the intensity as a quantity (`model.mean_intensity` for the cross),
and so is `model.in_physical_units({"k": k, "intensity_P0": P0,
"mean_intensity": model.mean_intensity})["intensity_P0"]`. The P(k) that
`lim.run()` and `lim.Pk_multipoles` of a `LognormalIntensityMock` return
have no `mean_intensity` entry; give it with them:
`lim.in_physical_units(dict(P, mean_intensity=lim.mean_intensity))`.

In the code this is done by dividing the intensity map by Ī (in the map
unit) when it is painted, and the galaxy map by the expected
n̄(z) of its slice. So the numbers do not depend on the map unit: the same
P(k) comes out for an I_ν map in Jy/sr or in SIMPLE's unit.

The power spectrum files keep the mean in their `unit` attribute, as
SIMPLE's `Pk_multipoles(save=True)` and `Power_Spectrum_Model` write it:
(Mpc/h)³ Ī² for the intensity, (Mpc/h)³ Ī for the cross and (Mpc/h)³ for
n_gal, with Ī written as a number times the map unit. For an I_ν map this
attribute is therefore written in Jy/sr; the numbers in the file are the
same as in SIMPLE's unit.

The attribute is one number times a unit without h, for example
`513.4477399041552 Mpc3 uK2` for the intensity P(k) of a T_b map: the
number is Ī² / h³ (with Ī in μK), since 1 (Mpc/h)³ = h⁻³ Mpc³. It is the
text of an astropy quantity, so astropy reads it as a unit, and the
dataset with it is the P(k) in physical units:

```python
with h5py.File("quickstart_seed1_pk.h5", "r") as f:
    P0 = u.Quantity(f["intensity/monopole"][()], f["intensity/monopole"].attrs["unit"])
P0.to(mock.unit**2 * mock.Mpch**3)   # what in_physical_units returns
P0.to(mock.unit**2 * u.Mpc**3)       # in Mpc³
```

`mean_k` has no unit attribute, as in SIMPLE's files; it is in h/Mpc.
(`validation/tests/test_physical_units.py` reads a file this way.)

## Files

`simple_jax.files` writes SIMPLE's file formats: each quantity with its
unit as text, `str(unit)`, in `attrs["unit"]` (or as the text of a
quantity, e.g. `"0.5 Jy / sr"`, for an attribute with one value), and
reads each one back with the unit written in the file, converted to its
own unit. An I_ν mock file that simple-jax writes has `mean_intensity`
and `sigma_noise` in Jy/sr.

The intensity and noise meshes of a mock file are in units of the mean
intensity, as SIMPLE writes them: the dataset holds the numbers of order
one, and its `unit` attribute is Ī as the text of a quantity, e.g.
`"3.6612345678901234e-23 erg / (Angstrom s arcsec2 cm2)"` (for an I_ν map
a number times Jy/sr). So the map in the map unit is the dataset times its
unit, as for every dataset, and it is also the dataset times the file's
`mean_intensity`. simple-jax writes all digits of Ī there; SIMPLE writes
six (`str(unit)` of astropy), so a mesh from a SIMPLE file is known to
1e-6 only. `simple_jax.files.from_file` returns the two meshes in units of
the file's `mean_intensity`, whatever unit the file has them in (a file
that simple-jax wrote before 2026-11-20 has them in the map unit).

The galaxy mesh of a mock file holds the numbers in (h/Mpc)³, and its
`unit` attribute is h³ Mpc⁻³ written as the number h³ with all its digits
times `Mpc-3`, e.g. `"0.30973906309599997 Mpc-3"` for h = 0.6766 (SIMPLE
writes the mesh in Mpc⁻³ with the unit `1 / Mpc3`). `from_file` returns
the mesh in (h/Mpc)³ from either form.

How the two codes read each other's I_ν files:

* **simple-jax reads its own I_ν files: tested.** `test_round_trip` in
  `validation/tests/test_files.py` saves the injection run
  `detected_nu_restframe` (an I_ν map) and loads it back: the meshes, mean
  intensity, catalog and every input of the mock come back exactly, the
  P(k) of the loaded meshes to 1e-12, and the file has the unit Jy/sr in
  the `unit` attribute of its intensity mesh and mean intensity.
* **simple-jax reads a file in SIMPLE's I_ν unit: checked, but not with a
  file written by SIMPLE.** In project files `units-docs/inu_file_units.py`
  (simple-jax 3b76b04), simple-jax saves the run `detected_nu_restframe`,
  its `intensity_mesh` (as float32, as SIMPLE writes it) and
  `mean_intensity` are rewritten in erg/s/cm²/arcsec²/Hz with that unit
  attribute, and `simple_jax.files.from_file` loads the file. The loaded
  mesh is in Jy/sr and differs from the run's by at most 9.2e-8 of its
  maximum (float32 rounding of the converted mesh), the mean intensity by
  2.2e-16. A file that SIMPLE writes has its mean intensity to about 1e-6
  only: SIMPLE saves `mean_intensity` as 1.0 in a scaled unit written with
  6 digits (`'3.37363e-34 erg / (Hz s arcsec2 cm2)'`; `simple/simple.py:2568`,
  `:1272-1273`), which reads into Jy/sr 1.2e-6 off (reviewer's
  `units-docs/review/review_checks_out.txt`), as for I_λ. The conversion runs in numpy, so the subnormal cells of a
  SIMPLE mesh are not set to 0. `validation/tests/test_files.py`
  (`test_jax_reads_simple_file`) loads files that SIMPLE writes, but has no
  I_ν run.
* **SIMPLE reads a file in Jy/sr: not required, and not verified.** Maja
  decided on 2026-11-04 that SIMPLE need not read simple-jax's Jy/sr files;
  simple-jax reading them is enough (above). No test or script has
  run SIMPLE on an I_ν file written by simple-jax:
  `test_simple_reads_jax_file` runs I_λ and T_b mocks only. From SIMPLE
  a064a48's code it is expected to work, because SIMPLE keeps the units
  and divides with them:
  `from_file` makes each mesh a quantity in the unit of the file
  (`simple/simple.py:1169-1181`) and each text attribute a quantity
  (`:736-742`); it computes its mean intensity again rather than reading
  it (from the luminosity function in its own unit, or, with a `min_flux`
  mesh, from the loaded mesh, `:3157-3160`); and it divides the
  meshes by it with units, `(intensity_map / weights_im).to(1)` and
  `(self.noise_mesh / weights_im).to(1)` (`:2773`, `:2786`), and converts
  sigma with `self.sigma_noise.to(self.mean_intensity)` (`:2645`). astropy
  8.0.2 does this division correctly for a Jy/sr mesh and a mean in
  SIMPLE's unit (at most 5.7e-8 from I / Ī, float32 rounding;
  `inu_file_units.py`), but SIMPLE runs an older astropy in Python 3.8,
  which was not tried. Adding `NU_RUN` to the runs of
  `test_simple_reads_jax_file` would check it.

Positions are written in Mpc/h, a unit with h; how astropy writes it
depends on its version (see "Saved mock files" in
[Differences from SIMPLE](differences_from_simple.md)).

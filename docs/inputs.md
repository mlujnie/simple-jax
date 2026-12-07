# Inputs

Every simple-jax class takes the same input: a Python dictionary, or the
name of a YAML file that holds it. This is SIMPLE's input dictionary, so an
input written for SIMPLE also works here. The classes are:

* `simple_jax.mock.IntensityMock`, the fast pipeline (`simulate`,
  `run_batch`);
* `simple_jax.simple_interface.LognormalIntensityMock`, SIMPLE's interface;
* `simple_jax.model.Power_Spectrum_Model`, the power spectrum model.

This page lists every key, grouped by topic. For each key it gives what the
key means, the forms it accepts, its unit, its default, and where simple-jax
reads it differently from SIMPLE. It was checked against the code of
simple-jax main baa717b (`IntensityMock.__init__` in `simple_jax/mock.py`)
and SIMPLE a064a48 (its class docstring and `docs/input_formats.rst`). The
defaults, required keys and errors described here were checked by running
`IntensityMock` on main baa717b.
The units are also listed in [Units](units.md), and the differences from
SIMPLE in [Differences from SIMPLE](differences_from_simple.md). Papers are
cited as the module docstrings of simple-jax cite them; they were not
re-opened for this page.

## How to write the inputs

As a dictionary:

```python
import astropy.units as u
import numpy as np
from astropy.cosmology import Planck18
from simple_jax.mock import IntensityMock

mock = IntensityMock({
    "cosmology": Planck18,
    "box_size": np.array([512, 512, 512]) * u.Mpc / Planck18.h,
    "Lmin": 1e41 * u.erg / u.s,
    # ... the other keys below
})
```

As a YAML file, `mock = IntensityMock("my_input.yaml")`:

```yaml
cosmology : Planck18
box_size : np.array([512, 512, 512]) * u.Mpc / cosmo.h
Lmin : 1e41 erg / s
galaxy_selection :
  intensity : all
  n_gal : detected
```

The rules, the same as in SIMPLE except where a rule says otherwise:

* **Quantities.** An input with a dimension, such as a length, a flux or an
  angle, must be an astropy quantity, or a string that gives one (see below).
  A plain number raises a `ValueError` that names the key, what it must
  be and the value given, for example `Lmin = 2e+41 must be a luminosity:
  an astropy quantity in a unit such as erg / s. It has no unit: ...`
  (an array of more than 6 numbers, such as a mesh, is shown by its shape
  and unit). The same holds for a function of z that returns a plain
  number or the wrong unit: the message names the key, the value returned
  and the redshift. A key that takes one value must get one: two values,
  or one value in a list (`Lmin: [2e41] * u.erg / u.s`), raise a
  `ValueError` that names the key; `box_size` takes three (an array, or a
  list or tuple of three quantities), `voxel_length` one or three, and
  `min_flux` and `sigma_noise` one value or a mesh of shape `N_mesh`. Any
  unit of the right dimension is accepted and converted, so Mpc and Mpc/h
  both work for `box_size`. The exceptions are `kmin`, `kmax` and `dk`, where
  a plain number is in h/Mpc.
* **Ranges.** A value of the right kind that is out of its range raises a
  `ValueError` that names the key, when the mock is made (not in SIMPLE
  25add5b, by reading `simple/simple.py`; not run). No value may be NaN.
  Above 0 and finite: `redshift`, `bias`, `box_size`, `voxel_length`,
  `luminosity_unit`, `Lmin`, `lambda_restframe`, `nu_restframe`,
  `footprint_radius`, `kmax`, `dk` and the L of a luminosity function. 0 or
  more and finite, where 0 has a meaning: `sigma_noise` (0: no noise, also
  in single cells of a mesh), `dlambda`, `dnu` and `sigma_beam` (0: no
  smoothing), `kmin` (0: the first bin holds the k = 0 mode), the entries of
  `obs_mask` (0: the cell is masked; weights above 1 are accepted), the
  dn/dL of a luminosity function (0: a cut), the redshifts of an ECSV table
  and the flux ratios of a `selection_function`, whose probabilities p are
  from 0 to 1. 0 or more, and infinity is allowed: `min_flux` (0: every
  galaxy is detected; infinity: none is) and `Lmax`, which must be above
  `Lmin`. This holds for each form of the input: a value, each entry of a
  mesh, each row of a table, and each value a function of z returns at the
  redshifts where it is called (the message gives the value and the
  redshift). For a mesh or a table the message counts the entries that are
  out of range. `limit_ngal` must be within 0 to n(>Lmin), see "Detection".
  `n_s` and `lnAs` have no range: any finite number is accepted.
* **Strings are expressions, read without `eval`** (not as in SIMPLE). A
  string value is an expression written as Python, such as
  `'1215.67 * u.angstrom'` or
  `'np.array([512, 512, 512]) * u.Mpc / cosmo.h'` (a box of 512 Mpc/h). An
  expression may hold:
  * numbers, `True`, `False` and `None`;
  * `+ - * / **` and parentheses. An exponent is a plain number of at
    most 100, and a power of a whole number is computed in floating point
    (`2**3` is 8.0), so that no power can take long (`9**9**9` is
    refused). Write a power as `**`, not `^`;
  * lists, and `np.array([...])` of a list. A list takes no arithmetic
    (`[32] * 3` and `[1, 2] + [3]` are refused; write
    `np.array([...])`), but times or divided by a unit or a quantity,
    where it is the array of its entries, as in Python:
    `[512, 512, 512] * u.Mpc / cosmo.h`;
  * `np.inf` and `np.pi`;
  * astropy's units as `u.<unit>` (`u.Mpc`, `u.erg`) and constants as
    `const.<constant>` (`const.c`);
  * `cosmo.h`, the h of the cosmology of the `cosmology` key, in any key
    (SIMPLE a064a48 knows `cosmo` only in `box_size`, `voxel_length` and
    `footprint_radius`, the keys it evaluates again after the cosmology is
    set).

  Anything else, such as another function, another attribute of `np`, `u`
  or `cosmo`, or a name, raises a `ValueError` that names the key and the
  string, when the mock is made. A string that is not such an expression
  is read as a quantity in astropy's own form, so `'9 arcmin'`,
  `'3e-17 erg / (s cm2)'` and `'1e-3 / Mpc**3'` work too (astropy's reader
  of quantities knows numbers and unit names and evaluates nothing); a
  misspelled unit raises the same `ValueError`. In
  `LognormalIntensityMock`, `seed_lognormal` as a string is read in the
  same way and must be a whole number or `None`. SIMPLE evaluates every string with Python's `eval`, which
  runs any code in it, and simple-jax did so up to 2fbc1e5. An input for
  SIMPLE with another Python expression in a string must be rewritten, or
  given as a Python dictionary with the value itself
  ([Differences from SIMPLE](differences_from_simple.md), entry 17).
* **Which strings are text.** The strings of `cosmology`,
  `input_pk_filename`, `f_growth_filename`, `luminosity_function`,
  `obs_mask`, `selection_function`, `out_dir` and `outfile_prefix` are
  names (of files, of a folder, of a cosmology) and are never read as
  expressions (SIMPLE evaluates them too). For `min_flux`, `limit_ngal` and
  `sigma_noise`, which take a file or a value, a string is the name of a
  file if a file of that name exists, and an expression or a quantity
  otherwise.
* **File names** are relative to the directory Python runs in.
* **Unknown keys raise an error** (not as in SIMPLE, which ignores them).
  A key that is not on this page, such as `nkbins` instead of `nkbin`,
  raises a `ValueError` that names it and the closest known key, when the
  mock is made. The same holds for the tracers in `run_pk` and the two maps
  in `galaxy_selection`. The keys that simple-jax dropped from SIMPLE
  (`verbose`, `calc_pk_lognormal`, `output_galidx`) are accepted, so that an
  input written for SIMPLE still loads; set to True they give a warning,
  since simple-jax does not do what they ask for
  ([Differences from SIMPLE](differences_from_simple.md), entry 16).
* **Switches are True or False.** `RSD`, `single_redshift`,
  `brightness_temperature`, the three `do_..._smooth` keys and the entries
  of `run_pk` must be booleans. Text such as `'no'` or `'false'` and the
  numbers 0 and 1 raise a `ValueError` (Python takes every non-empty string
  as true, so SIMPLE switches the option on for `RSD: 'no'`). In a YAML
  file write `RSD: False` without quotes; the top-level string `'False'`
  also works, since it is read as an expression.
* **A key that is given but not used gives a warning:** `dlambda` or `dnu`
  when `do_spectral_smooth` is not given, or the one of the two that does
  not belong to the way the line is given; `sigma_beam` when
  `do_angular_smooth` is not given (a smoothing switched off with
  `do_..._smooth: False` gives no warning);
  `do_spectral_tophat_smooth: True` unless `do_spectral_smooth` is True
  (the top-hat switch only chooses the shape of the smoothing that
  `do_spectral_smooth` switches on, so without it nothing is smoothed
  along the line of sight); `limit_ngal` together with `min_flux`;
  `nu_restframe` together with `lambda_restframe`; `selection_function`
  without a `min_flux` mesh. The mock is made as before. Loading a saved
  mock file (`from_file`) gives none of these warnings: a file holds both
  `limit_ngal` and the `min_flux` computed from it.
* **The settings are fixed.** An `IntensityMock` cannot be changed after it
  is made: setting an attribute raises an error. Make a new one for new
  inputs.
* **Axes.** The first axis of the box and of every mesh is the line of
  sight (LOS). Index 0 is closest to the observer.

## The smallest input

These keys must always be given:

| Key | What |
| --- | --- |
| `cosmology` | the cosmology |
| `redshift` | the redshift z_mid, the middle of the box in redshift |
| `box_size` | the box's three side lengths |
| `N_mesh` or `voxel_length` | the grid |
| `luminosity_function`, `luminosity_unit`, `Lmin` | the luminosity function |
| `galaxy_selection` | which galaxies go into the intensity map and the galaxy map |
| `lambda_restframe` or `nu_restframe` | the line |
| `bias` | the linear galaxy bias, above 0 |
| `n_s` and `lnAs` | the primordial power spectrum, unless `input_pk_filename` is given |

A missing one raises a `ValueError` that names it when the mock is made
(`bias`, `n_s` and `lnAs` too: up to simple-jax 2fbc1e5 the mock was made
without them and the first draw raised a `TypeError`). Without `run_pk`, no
power spectrum is computed.

## Cosmology and input P(k)

| Key | Accepted forms | Default | Meaning |
| --- | --- | --- | --- |
| `cosmology` | an astropy cosmology; the name of one in `astropy.cosmology` (e.g. `Planck18`); the name of an ECSV file written by astropy; a dict of `FlatwCDM`'s arguments | required | the background cosmology: distances, H(z), and the input P(k) and f(k) if they are not given as files |
| `n_s` | number | none | the spectral index of the primordial power spectrum; required unless `input_pk_filename` is given (the computed growth rate f(k) does not depend on `n_s` or `lnAs`) |
| `lnAs` | number | none | ln(10¹⁰ A_s), with A_s at the pivot 0.05/Mpc (**not as in SIMPLE**, see below) |
| `bias` | number above 0 | required | the linear galaxy bias b, constant in k and z. Only b² enters the mock, so the mock of −b would be the mock of b, while the model with RSD has b to the first power; 0 and negative values are refused ([Conventions](conventions.md)) |
| `input_pk_filename` | text file | computed | the linear matter P(k) |
| `f_growth_filename` | text file | computed | the linear growth rate f(k), used for the velocities with RSD |

What is taken from the cosmology:

* **Distances, H(z) and aH** (the factor that turns the generator's
  displacements into velocities) come from astropy for any astropy
  cosmology: flat or curved, w0waCDM, wpwaCDM, w0wzCDM or a class of your
  own. For the JAX code, `simple_jax.cosmology.from_astropy` evaluates
  astropy's H(z), D(z) and D_L(z) once per mock and interpolates them with
  cubic splines (see [Differences from SIMPLE](differences_from_simple.md),
  entry 7).
* **The input P(k) and f(k)**, when no table is given, are computed for a
  dark-energy equation of state w that does not change with redshift, in a
  flat or curved universe (`simple_jax.linear_power`: the growth equation
  there has a constant w). A cosmology whose w changes with redshift
  (w0waCDM with wa ≠ 0, wpwaCDM, w0wzCDM) raises an error when the mock is
  made, unless both `input_pk_filename` and `f_growth_filename` are given,
  for example from CAMB or CLASS. Both are asked for also without RSD,
  where f(k) is not used: the check does not look at the other inputs. SIMPLE computes them with w fixed at
  w(z) of the box (simple/simple.py, `run_lognormal_simulation_cpp`), which
  is not the growth of that cosmology: for w0 = −0.9, wa = −0.5, f is 1.1,
  2.3 and 0.9 % too large at z = 0.3, 1 and 2.2245, and P 1.6 % too small,
  1.1 % and 0.5 % too large (simple-jax 40e4496 against the growth equation
  with astropy's E(z); flat w0waCDM with H0 = 67.66 km/s/Mpc, Om0 = 0.31,
  no radiation; script `R1/t4_aH.py` of the pre-publication audit, finding
  W6).

* **A dict** is passed to astropy's `FlatwCDM`, with its defaults for
  missing parameters. In astropy 8.0.2 those include `Tcmb0 = 0 K`, which
  means no radiation and no neutrino masses (`m_nu` is `None`), and
  `Ob0 = 0` (`None` in astropy 5.2.2). Computing P(k) from the cosmology
  needs both, so a cosmology without `Ob0` or `Tcmb0` (a dict or an astropy
  object, e.g. `FlatLambdaCDM(H0=70, Om0=0.3)`) raises a `ValueError` that
  names what is missing when the mock is made, unless both tables
  (`input_pk_filename` and `f_growth_filename`) are given. (SIMPLE fails
  with an `AttributeError` for a missing `Tcmb0`, `simple/simple.py:1508`.)
  So give `Tcmb0` and `Ob0` whenever P(k) is computed, and `m_nu` if it
  matters. A cosmology with `Neff` < 1 has no neutrino species in astropy
  (`m_nu` is `None`, also if you gave one), and P(k) is then computed
  without massive neutrinos.
* **P(k) and f(k) from the cosmology.** If `input_pk_filename` or
  `f_growth_filename` is missing, both tables are computed by
  `simple_jax.linear_power` at the box's `redshift`, from the cosmology,
  `n_s` and `lnAs`. **This P(k) is a fitting formula, not the result of a
  Boltzmann code: we strongly recommend tables from CAMB or CLASS
  instead** (`input_pk_filename` and
  `f_growth_filename`). The formulae are those of Eisenstein & Hu for the
  transfer function (Eisenstein & Hu 1998, ApJ 496, 605; with massive
  neutrinos, Eisenstein & Hu 1999, ApJ 511, 5) and for the growth with
  massive neutrinos (Eisenstein & Hu 1999), put together as in
  lognormal_galaxies' `compute_pk`, which SIMPLE runs for the same purpose
  (Agrawal et al. 2017, JCAP 10, 003, arXiv:1706.09195, Sec. 3 and App.
  D.2.1); see the docstring of `simple_jax.linear_power`. From the
  cosmology they take H0, Om0 plus the massive neutrinos, Ode0, Ob0, the
  constant w, the summed mass and the number of the massive neutrino
  species, and Tcmb0. For species of unequal mass, the number of species
  with a mass above zero is simple-jax's own choice, which is not checked
  against a Boltzmann code (Eisenstein & Hu 1999 treat degenerate species
  only); this is one more reason for tables from CAMB or CLASS when the
  neutrinos have mass. One table from a file and one computed is allowed,
  but `n_s` and `lnAs` are then needed, even without RSD.
* **The pivot of A_s.** simple-jax takes `lnAs` at k₀ = 0.05/Mpc, where
  Planck quotes it (Planck 2018 VI, A&A 641, A6, Sec. 2.1), so a Planck
  value can be used as it is. SIMPLE (through `compute_pk`) takes it at
  0.002/Mpc. For the same `lnAs`, P(k) here is (0.05/0.002)^(1 − n_s) times
  SIMPLE's: 1.121 for n_s = 0.9645. To reproduce a SIMPLE run, give
  A_s(0.05/Mpc) = A_s (0.05/0.002)^(n_s − 1), with A_s the amplitude given
  to SIMPLE. Details: [Differences from SIMPLE](differences_from_simple.md),
  section 5.
* **The P(k) file** is a text file whose only header lines, if any, start
  with `#` (it is read with `np.loadtxt`). Its first column is k
  in h/Mpc and its second the linear *matter* P(k) in (Mpc/h)³; any other
  columns are ignored. P must be > 0 in every row, since it is
  interpolated in ln k and ln P. It is used as given, at the box's
  `redshift`: nothing rescales it to another redshift. The galaxies get b² times its
  correlation function. The table must reach k = 100 h/Mpc, the upper limit
  of the correlation function integral (`simple_jax.gaussian_power`), or a
  `ValueError` is raised; P(k) is taken as 0 below the file's first k.
* **The f(k) file** has the same layout: k in h/Mpc, then f(k). f(k) is
  used only with RSD, but if the file is missing, it is computed (see
  above).

## Box and grid

| Key | Accepted forms | Default | Meaning |
| --- | --- | --- | --- |
| `redshift` | number | required | the redshift z_mid, above 0: the middle of the box in redshift, not the redshift of its centre in distance ([Conventions](conventions.md)) |
| `box_size` | 3 lengths (quantity array) | required | the side lengths, converted to Mpc/h. The first one, along the line of sight, must be shorter than the comoving distance to 2 z_mid, unless `single_redshift` is set (see "Redshift along the LOS" below) |
| `N_mesh` | 3 integers | see `voxel_length` | the number of cells along each axis. The cells must be cubic: `box_size / N_mesh` the same along the three axes (see "The grid" below) |
| `voxel_length` | 3 lengths | none | used only without `N_mesh`: then N_mesh is box_size / voxel_length, rounded down (a ratio within 10⁻⁹ below a whole number, as a unit conversion can leave it, counts as that number). The cells are box_size / N_mesh, and must be cubic too |
| `single_redshift` | bool | False | put the whole box at z_mid |
| `RSD` | bool | False | redshift-space distortions along the LOS (**SIMPLE requires this key**) |

* **Redshift along the LOS.** The box spans z_mid − Δz to z_mid + Δz, with
  Δz chosen so that the comoving distance between the two ends is the box
  length along the LOS. So z_mid is the middle in redshift, not in
  distance. Each galaxy gets the redshift of its distance from the observer.
  The near end is at z > 0 only if the box is shorter along the LOS than
  the comoving distance D(2 z_mid): the distance between the two ends,
  D(z_mid + Δz) − D(z_mid − Δz), grows with Δz and reaches D(2 z_mid) at
  Δz = z_mid, where the near end is at z = 0. A longer box raises an error
  (for Planck18, D(2 z_mid) is 571 Mpc/h at z_mid = 0.1 and 60 Mpc/h at
  z_mid = 0.01, from astropy 8).
  With `single_redshift: True`, every galaxy and every slice is at z_mid,
  and the length is not limited. On such a mock,
  `LognormalIntensityMock.assign_redshift_along_axis()` and
  `IntensityMock.redshifts(..., single=False)`, which give each galaxy the
  redshift of its distance whatever `single_redshift` says, raise the same
  error if the box is too long, and `delta_redshift` is z_mid and
  `minimum_distance` 0 (the end of the table).
* **RSD.** Each galaxy is moved along the LOS by v_x (1 + z) / H(z), with
  the velocity v_x from the lognormal generator, and painted in the cell
  it is moved to (wrapped into the periodic box). Its redshift and flux
  stay those of its real-space position, and so does its flux limit,
  except for a `min_flux` mesh, whose S_lim is taken in the RSD cell, as in
  SIMPLE.
* **The grid** of `N_mesh` cells is used for every map, for the Fourier
  transforms and by the lognormal generator, which draws the density field
  and the galaxies on it. Its cells must be cubic: the three cell sizes
  `box_size / N_mesh` must agree to a relative 10⁻⁹
  (`simple_jax.lognormal_field.cubic_cell`). The box itself need not be
  cubic: 384 × 256 × 320 Mpc/h with `N_mesh = [48, 32, 40]` has cells of
  8 Mpc/h. Any other mesh raises an error that names the box, the mesh and
  the three cell sizes and says what to change. SIMPLE accepts any mesh and
  gives lognormal_galaxies max(N_mesh) cells along the longest side (see
  [Differences from SIMPLE](differences_from_simple.md), entry 13).

## Line and map unit

| Key | Accepted forms | Default | Meaning |
| --- | --- | --- | --- |
| `lambda_restframe` | length above 0 | one of the two is required | the line's rest-frame wavelength; the map is I_λ |
| `nu_restframe` | frequency above 0 | | used only without `lambda_restframe`: the line's rest-frame frequency; the map is I_ν |
| `brightness_temperature` | bool | False | make a brightness temperature map T_b instead |

The map is in erg/s/cm²/arcsec²/Å for I_λ, Jy/sr for I_ν (SIMPLE:
erg/s/cm²/arcsec²/Hz) and μK for T_b. T_b is the Rayleigh-Jeans
temperature of I_ν at the observed frequency, with ν_rest = c / λ_rest when
the line is given by its wavelength. Why I_ν is in Jy/sr: [Units](units.md).
Without either key, simple-jax raises a `ValueError` that names both
(SIMPLE raises a `ValueError` too).

## Luminosity function

| Key | Accepted forms | Default | Meaning |
| --- | --- | --- | --- |
| `luminosity_unit` | luminosity (quantity, e.g. `1e42 * u.erg / u.s`), or a unit (`u.Lsun` is `1 * u.Lsun`; not in SIMPLE) | required | the unit of L in the luminosity function |
| `luminosity_function` | CSV file name; a table or dict; a Python function | required | dn/dL, the number density of galaxies per unit luminosity: 0 or more and finite, at luminosities above 0 |
| `Lmin` | luminosity above 0 | required | the faintest galaxy that is drawn; must be below `Lmax` |
| `Lmax` | luminosity | infinity | the brightest galaxy that is drawn (infinity means 10¹⁰ Lmin, as in SIMPLE) |

* **The table** (CSV file, astropy table or dict) has a column `L`, in
  `luminosity_unit` as plain numbers, and a column `dn/dL` in Mpc⁻³ per
  `luminosity_unit` (Mpc, not Mpc/h, as in SIMPLE, although the outputs
  are in powers of Mpc/h: a dn/dL in h³ Mpc⁻³ must be multiplied by h³
  first, see [Units](units.md), "Where h is"). It is interpolated linearly in log L
  and log dn/dL, and extrapolated beyond its ends from its two end rows, as
  in SIMPLE. Rows with dn/dL ≤ 0 are dropped.
* **A function** takes L in `luminosity_unit` as a numpy array of plain
  numbers and returns dn/dL as plain numbers, in the units above. simple-jax
  calls it once, at 10⁵ luminosities spaced evenly in log L from Lmin to
  Lmax, and then uses that table. For the Schechter function of SIMPLE's
  tutorial, this changes the number and luminosity density of the galaxies
  above a luminosity L_lim by about 4.4e-9 L_lim/L*
  ([Differences from SIMPLE](differences_from_simple.md), "Input forms").
* The expected number of galaxies in the box is the integral of dn/dL from
  Lmin to Lmax times the box volume (`mock.N_gal`). Each galaxy's
  luminosity is drawn from dn/dL, independent of its position.

## Selection: which galaxies are detected

A galaxy with luminosity L at redshift z has the flux S = L / (4π D_L(z)²)
and is detected if S is above the flux limit S_lim. Its z is that of its
real-space position, also with RSD. The flux limit is set by `min_flux` or
by `limit_ngal`. If both are given, `min_flux` is used. If neither is given,
every galaxy is detected.

| Key | Accepted forms | Default | Meaning |
| --- | --- | --- | --- |
| `galaxy_selection` | dict with keys `intensity` and `n_gal`, values `all`, `detected` or `undetected` | required | which galaxies are painted into the intensity map and into the galaxy map |
| `min_flux` | flux; flux mesh; ECSV file of z; HDF5 file of a mesh; function of z | none | the flux limit S_lim, 0 or more (infinity is allowed: no galaxy is detected) |
| `limit_ngal` | number density; ECSV file of z; function of z | none | a target number density of detected galaxies, from which S_lim is derived |
| `selection_function` | CSV file name | none | a detection probability (0 to 1, at flux ratios of 0 or more), used only when `min_flux` is a mesh |

* **`galaxy_selection`** is checked when the mock is made. Each of these
  raises a `ValueError`: anything but a dictionary (such as the text
  `all`; the same holds for `run_pk`); a value other than `all`, `detected` or
  `undetected` (such as `detect`); a missing `intensity` or `n_gal` entry;
  `undetected` for either map without a flux limit (neither `min_flux` nor
  `limit_ngal`), since every galaxy is then detected and the map would be
  empty; and a flux limit that leaves the intensity map with exactly no
  galaxies in the whole box (next but one item). An input without
  `galaxy_selection` at all raises a `ValueError` that says it is
  required. SIMPLE raises for an unknown value when it paints the map, and
  makes the empty maps without an error.
* **`min_flux` as a flux** (e.g. `3e-17 * u.erg / u.s / u.cm**2`) is one
  S_lim for the whole box.
* **A flux limit beyond the mock's luminosities.** The galaxies have
  luminosities from `Lmin` to `Lmax`. Where S_lim is below the flux of a
  galaxy of `Lmin` at that redshift, Lmin / (4π D_L(z)²), every galaxy is
  detected; where it is above the flux of a galaxy of `Lmax`, none is. The
  expected n̄ and mean intensity follow this, for every form of `min_flux`
  and `limit_ngal`: the luminosity limit 4π D_L(z)² S_lim is clipped to
  [`Lmin`, `Lmax`] (SIMPLE 25add5b does not clip it for a number or a
  function of z, see [Differences from SIMPLE](differences_from_simple.md),
  entry 11). If the intensity map's selection then has no galaxies in the
  whole box (e.g. `undetected` with S_lim below the flux of `Lmin`
  everywhere), the mean intensity that the map is divided by would be 0,
  and making the mock raises a `ValueError`. The check catches a selection
  that is exactly empty in every slice (S_lim beyond the flux of `Lmin` or
  `Lmax` everywhere), not one that is nearly empty. It is not made for a
  `min_flux` mesh, where the mean is measured from the map: there
  `mean_intensity` is 0 and the intensity power spectra of the mock and of
  the model are NaN (0/0); `LognormalIntensityMock`'s
  `paint_intensity_mesh` raises a ValueError instead. The galaxy map is
  not checked when the mock is made. In the galaxy map of the mock, a
  slice with n̄ = 0 is set to δ = 0, as in SIMPLE (`simple/simple.py`,
  `Pk_multipoles`), so its power spectra stay finite; a galaxy map without galaxies in the whole box is δ = 0
  everywhere, and the mock returns an n_gal and a cross power spectrum of
  0 without an error. The model (`Power_Spectrum_Model`) does not describe
  a galaxy map with empty slices, since it divides by n̄ of each slice:
  `get_model` and `get_noise` raise a `ValueError` that says so for the
  n_gal, cross and sky-subtracted cross power spectra (the intensity
  models are not affected).
* **A velocity-integrated flux limit** (Jy km/s, as radio line surveys
  give it) is not a flux, and astropy refuses to convert it
  (`UnitConversionError`: 'Jy km / s' and 'erg / (s cm2)' are not
  convertible). Convert it first: a line of width Δv in velocity is
  Δν = ν_obs Δv / c wide in observed frequency, with
  ν_obs = ν_rest / (1 + z), so the flux is F = (S Δv) ν_obs / c. With
  astropy, for 1 Jy km/s of a line at ν_rest = 115.27 GHz and z = 2:

  ```python
  import astropy.constants as const
  nu_obs = 115.27 * u.GHz / (1 + 2.0)
  (1 * u.Jy * u.km / u.s * nu_obs / const.c).to(u.erg / u.s / u.cm**2)  # 1.2817e-18 erg / (s cm2)
  ```

  (By hand: 1e-23 erg/s/cm²/Hz × 3.8423e10 Hz × 1 km/s / 299792.458 km/s
  = 1.2817e-18 erg/s/cm².) Since ν_obs changes along the box, a limit
  that is constant in Jy km/s is a `min_flux` function of z.
* **`min_flux` as a function of z** takes one redshift and returns a flux
  quantity. simple-jax calls it at 1000 redshifts across the box (and a
  margin) and interpolates linearly; for S_lim ∝ 1/D_L(z)² in a 512 Mpc/h
  box at z = 2 this is off by at most 1.4e-7 relative
  ([Differences from SIMPLE](differences_from_simple.md), "Input forms").
* **`min_flux` as an ECSV file** has the columns `redshift` and `min_flux`,
  the latter with its unit (astropy writes it when it saves a table). It is
  interpolated linearly in z and constant beyond its ends.
* **`min_flux` as a mesh** has the shape `N_mesh`: one S_lim per cell, taken
  from the cell the galaxy is painted in (its RSD cell with RSD). Give it as
  a quantity array, or as an HDF5 file with the dataset `min_flux` and its
  unit as a string in `attrs["unit"]` (e.g. `"erg / (cm2 s)"`). A different
  shape raises a `ValueError`.
* **`limit_ngal` as a number density** (a quantity, e.g. `1e-4 * u.Mpc**-3`;
  it is converted to Mpc⁻³ without h, as in SIMPLE) gives one
  S_lim for the box: the one for which the density of detected galaxies,
  averaged over the slices along the LOS, is `limit_ngal`. The detected
  density then still changes with z, because S_lim is fixed.
* **`limit_ngal` as a function of z, or an ECSV file** (columns `redshift`
  and `limit_ngal`, with its unit) gives S_lim(z) such that the density of
  detected galaxies at z is `limit_ngal(z)`, computed at 100 redshifts and
  interpolated linearly, as in SIMPLE.
* A `limit_ngal` outside 0 to n(>Lmin), the density of all galaxies, raises
  a `ValueError` (SIMPLE raises only above n(>Lmin)).
* **`selection_function`** is a CSV file with the columns `flux_ratio` and
  `p`. A galaxy is then detected with probability p(S / S_lim), interpolated
  linearly in the table, 0 below it and 1 above it, and drawn from the
  seed. It is used only when `min_flux` is a mesh, and ignored otherwise, as
  in SIMPLE.

## Smoothing

The intensity map can be smoothed along the LOS (the spectral resolution)
and across it (the beam). The galaxy map is not smoothed. Both smoothing
lengths are computed at z_mid and used for the whole box.

| Key | Accepted forms | Default | Meaning |
| --- | --- | --- | --- |
| `do_spectral_smooth` | bool | False | smooth along the LOS |
| `dlambda` | wavelength, 0 or more | none | the observed-frame width of the spectral smoothing, for a line given by `lambda_restframe` |
| `dnu` | frequency, 0 or more | none | the same, for a line given by `nu_restframe` |
| `do_spectral_tophat_smooth` | bool | False | use a top-hat of full width `dlambda` (or `dnu`) along the LOS instead of a Gaussian with that σ |
| `do_angular_smooth` | bool | False | smooth across the LOS with a Gaussian beam |
| `sigma_beam` | angle, 0 or more | none | the Gaussian σ of the beam |

* The comoving smoothing lengths are s_∥ = c Δλ / (λ_rest H(z_mid)), or
  c Δν (1 + z_mid)² / (ν_rest H(z_mid)) for a frequency width, and
  s_⊥ = D(z_mid) σ_beam (`simple_jax.smoothing`). For example, Lyα
  (λ_rest = 1215.67 Å) at z_mid = 2 with Planck18 and `dlambda` 5 Å gives
  s_∥ = 4.09 Mpc/h, and `sigma_beam` 6 arcsec gives s_⊥ = 0.104 Mpc/h
  (simple-jax baa717b, astropy 8.0.2; Planck18 includes one 0.06 eV
  neutrino, which is not in Om0 and counts as matter at z = 2).
* simple-jax reads `dlambda`, `dnu` and `sigma_beam` only when their
  smoothing is switched on. SIMPLE reads them whenever the key
  `do_spectral_smooth` or `do_angular_smooth` is given, even as False.

## Noise

| Key | Accepted forms | Default | Meaning |
| --- | --- | --- | --- |
| `sigma_noise` | intensity; intensity mesh; ECSV file of z; HDF5 file of a mesh; function of z | none (no noise) | the standard deviation σ of the Gaussian pixel noise, 0 or more |

* The noise is drawn independently in every cell, as a Gaussian with
  standard deviation σ, from the seed. It is returned as its own mesh,
  `noise_mesh` (in units of the mean intensity, like the intensity map),
  and added to the intensity map only for the power spectra, as in SIMPLE.
* σ must be a quantity in a unit of the map's dimension, in any unit
  (e.g. SIMPLE's I_ν unit for an I_ν map, which is converted to Jy/sr). A
  plain number raises an error ([Units](units.md), "`sigma_noise` must have
  a unit").
* A mesh has the shape `N_mesh`; as an HDF5 file it is the dataset
  `sigma_noise` with its unit in `attrs["unit"]`.
* A function of z (one redshift in, a quantity out), or an ECSV file with the
  columns `redshift` and `sigma_noise`, gives σ at each slice's redshift, the
  same in every cell of the slice.

## Mask and sky subtraction

| Key | Accepted forms | Default | Meaning |
| --- | --- | --- | --- |
| `obs_mask` | array of shape `N_mesh`; HDF5 file with the dataset `mask` | none (all 1) | the survey mask, or weights per cell: 0 or more and finite |
| `footprint_radius` | angle above 0 | none | the radius of the circular footprint used for the sky subtraction |

* The mask multiplies the prepared intensity and galaxy maps before their
  power spectra. The meshes that are returned are not masked. A different
  shape raises a `ValueError`. `simple_jax.tools` has SIMPLE's helpers that
  make a cylinder mask and a checker mask.
* `footprint_radius` is needed for the tracers `sky_subtracted_intensity`
  and `sky_subtracted_cross`, and raises a `ValueError` if it is missing. The
  sky background of each cell is the average of the intensity map plus the
  noise over a disc of comoving radius D(z_mid) × `footprint_radius` across
  the LOS, and is subtracted from the intensity map
  (`simple_jax.prepare`).
* The model of `sky_subtracted_intensity` averages over 100 random noise
  maps for its pixel noise if both the mask and `sigma_noise` change within
  a slice along the LOS (a `sigma_noise` mesh with a mask). This takes about
  a minute for 311³ cells on a CPU and leaves a random error in that noise
  term: for 100 maps of 64 slices an rms of about 1 % of its P0 in the
  lowest k bins, and about 1.5 % of its P0 in the quadrupole there, which
  falls as 1 / √(number of maps × number of slices); the same seed gives the same
  model (`noise_maps` and `noise_maps_seed` of `Power_Spectrum_Model`).
  The model is exact and needs no maps if `sigma_noise` is a number or a
  function of redshift, or without a mask: see [Differences from SIMPLE](differences_from_simple.md), "The
  power spectrum model".

## Power spectra

| Key | Accepted forms | Default | Meaning |
| --- | --- | --- | --- |
| `run_pk` | dict of tracer: bool | none | which power spectra to compute |
| `kmin` | number in h/Mpc, or 1/length, 0 or more | w / 2 (w: below) | the lower edge of the first k bin |
| `kmax` | number in h/Mpc, or 1/length, finite | kmin + n w, the largest that is not above k_N | the upper edge of the last k bin |
| `nkbin` | whole number above 0 | (kmax − kmin) / w, rounded | the number of k bins, linear in k |
| `dk` | number in h/Mpc, or 1/length | none | deprecated: used only without `nkbin`, as nkbin = floor((kmax − kmin) / dk) − 1, with a `FutureWarning`; above 0, and small enough to leave one bin |

* The tracers in `run_pk` are `intensity`, `n_gal`, `cross` (intensity ×
  galaxies), `sky_subtracted_intensity` and `sky_subtracted_cross`. For
  each tracer set to True, the monopole P0 and the quadrupole P2 are
  computed.
* `kmin` must be below `kmax` (an error otherwise). A `kmax` above the
  Nyquist frequency of the mesh, k_N = π / (cell size), gives a warning:
  the bins above k_N hold only the modes towards the corners of the
  Fourier grid, and the bins above √3 k_N are empty (NaN).
* **The default bins** have the width w and the edges (i + ½) w for
  i = 0, 1, 2, ..., up to the largest edge that is not above the Nyquist
  frequency k_N. For a cubic box of side L with N cells per side, w is the
  fundamental mode k_F = 2π / L: the bins run from k_F / 2 to
  (N/2 − ½) k_F for even N, N/2 − 1 of them, and from k_F / 2 to
  (N/2) k_F = k_N for odd N, (N − 1)/2 of them; bin i holds the modes
  around (i + 1) k_F. The k = 0 mode is in no bin. No mode lies on an edge:
  every mode has |k|² / k_F² equal to a whole number, and (i + ½)² =
  i² + i + ¼ is never one. So round-off cannot move a mode from one bin to
  the next. These are not SIMPLE's default bins (kmin = 0, edges i k_F,
  where the modes on the axes lie; see
  [Differences from SIMPLE](differences_from_simple.md), entry 15). Give
  `kmin: 0` for SIMPLE's edges.
* **In a box that is not cubic** the modes have |k|² = K k_0² with whole
  K, where k_0 = 2π / (D M), D is the cell size and M the least common
  multiple of the three `N_mesh`. An edge (i + ½) w with w = m k_0 can hold
  a mode only if m is even (derivation in
  `simple_jax.power_spectrum.default_bin_width`). The fundamental mode of
  the shortest side is (M / min(N_mesh)) k_0; w is that if M / min(N_mesh)
  is odd and one k_0 less if it is even. Examples: 48 × 32 × 40 cells:
  M = 480, w = 15 k_0, the fundamental mode of the shortest side;
  64 × 32 × 32 cells: M = 64, the shortest side's fundamental mode is
  2 k_0, and w = k_0, the fundamental mode of the longest side. The cost
  of the narrower bins in such a box is fewer modes per bin: the first
  four default bins of a 64 × 32 × 32 mesh hold 2, 14, 30 and 54 modes of
  the full Fourier grid (half as many independent ones, since the modes k
  and −k of a real field are complex conjugates: the first bin is one
  independent mode), where bins of width 2 k_0 with edges
  (i + ½) 2 k_0 would hold 28, 112, 212 and 404 (with modes on their
  edges), and the first four default bins of a cubic box hold 18, 62, 98
  and 210. Give `kmin`, `kmax` and `nkbin` for wider bins.
* A given `kmin` that leaves no room for one bin of width w below k_N
  raises an error, unless `kmax` is given too.
* If `kmin` is given and `kmax` is not, the default `kmax` is `kmin` + n w
  with the largest whole n for which it is not above k_N. If `kmax` is
  given and `nkbin` is not, the bins are only about w wide.

## Seed, output files and logging

These keys are read by `LognormalIntensityMock` (and so
`Power_Spectrum_Model`). `IntensityMock` ignores them: its seed is the
argument of `simulate(seed)` or `run_batch(seeds)`, and it writes no files.

| Key | Accepted forms | Default | Meaning |
| --- | --- | --- | --- |
| `seed_lognormal` | integer | a random integer | the seed of the mock: the lognormal field, the luminosities, the noise and the probabilistic detections |
| `out_dir` | directory name | `./data` | where the files are written, in SIMPLE's layout |
| `outfile_prefix` | string | `example` | the start of every file name |
| `verbose` | bool | | dropped: simple-jax prints nothing. Accepted for SIMPLE's inputs; True gives a warning |
| `calc_pk_lognormal` | bool | | dropped: ignored, see [Differences from SIMPLE](differences_from_simple.md), "Dropped options". True gives a warning |
| `output_galidx` | bool | | dropped: ignored (in SIMPLE an argument of `run_lognormal_simulation`, not an input key). True gives a warning |

A seed gives a different mock than the same seed in SIMPLE, because the
random numbers come from `jax.random`
([Differences from SIMPLE](differences_from_simple.md), section 1).

`Power_Spectrum_Model` takes six more arguments, which are not part of the
input dictionary: `do_model_shot_noise`, `out_filename`, `galaxy_mask`,
`intensity_mask`, `lognormal_P` (default False; True models the grid-lognormal
P_LN of the generator in place of b² P_lin, in real space only; see its docstring
in `simple_jax/model.py`) and `rsd_cell_factor` (default True: with `RSD` the
velocity term f μ² of the Kaiser formula is multiplied by sinc(k_par Δ), Δ the
cell size along the line of sight, as in the mocks of the built-in generator;
False gives the Kaiser formula itself, e.g. for a catalog with its own
velocities; SIMPLE's model has the same argument since SIMPLE ee72018; see
[Redshift space](rsd.md)).

## Where simple-jax reads the inputs differently from SIMPLE

All of these are listed above. In short:

* `lnAs` is taken at the pivot 0.05/Mpc, not 0.002/Mpc.
* `RSD` is not required (default False); SIMPLE requires it. `bias` is
  required, and `n_s` and `lnAs` unless `input_pk_filename` is given; SIMPLE
  requires all three always.
* A wrong or missing input raises a `ValueError` that names the key.
  `N_mesh` must be three whole numbers above 0 (a number that is not whole
  was rounded down before), `nkbin` a whole number above 0, and `bias`,
  `box_size`, `voxel_length` and `luminosity_unit` above 0. `bias`, `n_s`,
  `lnAs` and `redshift` must be finite plain numbers (not True or False,
  and not a quantity with a unit).
* `dlambda`, `dnu` and `sigma_beam` are read only when their smoothing is on.
* The input P(k) file must reach k = 100 h/Mpc.
* A luminosity function or `min_flux` given as a Python function is turned
  into a table once, when the mock is made. A function of z is called with
  one redshift at a time.
* A `limit_ngal` below 0 raises an error.
* `galaxy_selection` is checked when the mock is made: an unknown value,
  `undetected` without a flux limit, and a flux limit (not a mesh) that
  leaves the intensity map with exactly no galaxies raise an error. An
  empty galaxy map does not: its power spectra are 0.
* A string is read as an expression of numbers, arithmetic, `np.array`,
  `np.inf`, `np.pi`, units, constants and `cosmo.h`, without `eval`;
  anything else in it raises an error. `cosmo.h` can be used in any key,
  and the names of files and folders are never read as expressions.
* `verbose` prints nothing, and `calc_pk_lognormal` is ignored; set to
  True they give a warning.
* An unknown key, an unknown tracer in `run_pk` and a switch that is not
  True or False raise an error, and a key that is given but not used gives
  a warning. SIMPLE ignores all of these.

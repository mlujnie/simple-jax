"""The JAX pipeline from a galaxy catalog to the power spectra, as SIMPLE's
LognormalIntensityMock.run (simple/simple.py) after the lognormal
catalog is made, and the JAX generator's catalog for a seed.

How to use it: IntensityMock takes SIMPLE's input dictionary, or the name of
a YAML file of it. Its methods are the pure steps below: functions of their
arguments and the inputs only, which change nothing in the instance and
return JAX arrays in the units below. Any of them can be chained inside one
jax.jit, and simulate(seed) and run_batch(seeds) are ready-made chains that
run whole mocks, the lognormal generator included, for one seed or for many
at once. The settings of an IntensityMock cannot be changed after it is
made (setting an attribute raises, and its arrays box_size, mask,
S_lim_mesh, S_lim_table, p_table and sigma_noise are read-only copies), so a
jitted step cannot miss a change: make a new IntensityMock for new inputs.
Python cannot freeze the dictionaries input_dict, lf and galaxy_selection or
the arrays in them, so do not change them either. SIMPLE's class, with its step methods that keep the results on
the instance and write files, is simple_jax.simple_interface.
LognormalIntensityMock; docs/classes.md compares the two classes step by
step.

It chains the simple_jax modules:

    1. catalog stage (catalog): each galaxy's redshift z along the line of
       sight (z_mid for all with single_redshift), luminosity L (drawn, or
       given), flux and cell. With velocities (as SIMPLE, with or without
       RSD), also its RSD position x + v_x (1 + z) / H(z) along the line of
       sight x (RSD_Position, not wrapped) and its observed redshift
       (1 + z)(1 + v_x / c) - 1 (RSD_redshift, which nothing else uses, as
       in SIMPLE); with RSD its RSD cell (RSD_indices, wrapped into the
       periodic box), where the maps are painted
    2. selection (selection): detected if the flux is above the flux limit
       S_lim: a table of S_lim(z), a number, or a 3D mesh with one S_lim per
       cell (the galaxy's cell, its RSD cell with RSD, as in SIMPLE). With a
       mesh and a selection_function table p(r), a galaxy is detected with
       probability p(flux / S_lim), drawn with jax.random from the seed
       (stage catalog.SELECTION_STAGE); SIMPLE ignores selection_function
       without a mesh, and so does this. Without min_flux, limit_ngal (a
       target density of detected galaxies, a quantity; SIMPLE means it in
       1/Mpc^3 without h, and a quantity in another density unit, such as
       self.Mpch**-3, is converted; one number for the box) gives one S_lim for
       the box: selection.flux_limit_for_mean_density over the slice
       redshifts, as SIMPLE does
    3. meshes (painting, smoothing): the intensity of the selected galaxies,
       smoothed, and their number density n_gal, painted in the galaxies'
       cells, the RSD cells with RSD. The redshift of the intensity weight
       and of the flux limit stays the real-space z, as in SIMPLE. The
       intensity is I_lambda (lambda_restframe given), I_nu (nu_restframe
       given) or the brightness temperature T_b (brightness_temperature:
       True), see painting
    4. means (noise.slice_redshifts, mean_intensity): the expected mean
       intensity I_mean and the expected n_bar(z) of each slice (all at z_mid
       with single_redshift). With a min_flux mesh, n_bar(z) is the expected
       mean of each slice from the mesh and p(r) (mesh_mean_per_slice, as
       SIMPLE), but I_mean is the measured mean of the intensity
       mesh, as SIMPLE's mean_intensity (use_mesh_means=True). The
       intensity mesh is then divided by I_mean
    5. noise (noise): the pixel noise, drawn or given
    6. power spectra (prepare, power_spectrum): the prepared maps and P0, P2
       of each tracer in run_pk, the sky-subtracted ones with the sky
       background of an angular top-hat of radius footprint_radius

The steps are: luminosities, redshifts, cells, catalog (steps 1-2), detect
(step 2), intensity_map (steps 3-4, jitted) and galaxy_map (step 3, jitted),
I_mean and n_bar (step 4), noise_cube (step 5), multipoles (steps 4 and 6,
jitted), padded_run (steps
1-6 on a padded catalog), run_from_catalog (steps 1-6 on a catalog of any
size), draw_catalog (the generator), simulate (draw_catalog and padded_run)
and run_batch (simulate for many seeds with jax.vmap).

JAX compiles each operation again for every new array shape, and the number
of galaxies N changes with the seed. So run_from_catalog (and SIMPLE's step
methods in simple_interface) give JAX the catalog padded to
catalog.padded_size(N) rows with copies of the last galaxy, which the maps
give zero weight (padded), and keep the first N rows of the results: those
are the same as without padding, and a new seed compiles nothing again
unless its N needs a new size. The other steps take catalogs of any number
of rows. simulate cannot wait for N, which JAX must know before it runs: its
catalog (draw_catalog) has a fixed number of rows, by default
lognormal_catalog.catalog_rows(N_gal) (a margin above N_gal that is too
small in some setups). If N is larger, simulate raises an error op by op
and, compiled, returns NaN maps and P(k); run_batch then runs again with
enough rows.

The mean intensity I(z) of a slice is the intensity that the luminosity
density rho_L(z) of the selected galaxies gives, i.e. a galaxy's painting
weight with L = rho_L and V_cell = 1 Mpc^3, as in SIMPLE's
intensity_per_luminosity_density.

It reads every input form of SIMPLE (SIMPLE a064a48's docs/input_formats.rst
and its class docstring; docs/inputs.md here lists every key): the cosmology
as an astropy cosmology, the name of one in astropy.cosmology (e.g.
Planck18), an ECSV file or a dict of FlatwCDM's parameters; the luminosity
function as a CSV file, a table or a Python function; the flux limit
min_flux as a number, a mesh (array or HDF5 file), an ECSV table of z or a
function of z; limit_ngal as a number, an ECSV table of z or a function of
z; sigma_noise as one quantity, a mesh (a quantity array or HDF5 file), an
ECSV table of z or a function of z; N_mesh or voxel_length; and kmin, kmax
and nkbin (or the deprecated dk), with defaults that are not SIMPLE's (see
the k bins in __init__). The functions and
tables are turned into the forms the JAX steps use, once, in __init__:

* the luminosity function f(L): the table of f at N_LF luminosities spaced
  evenly in log L from Lmin to Lmax (1e10 Lmin for Lmax = inf), interpolated
  in log L and log f as a CSV table is (simple_jax.mean_intensity), with
  zeros as the smallest float, so that a cut stays a cut;
* min_flux(z): the table of S_lim at N_Z redshifts spaced evenly from
  z_mid - dz - 0.01 to z_mid + dz + 0.1 (the box spans z_mid - dz to
  z_mid + dz; SIMPLE's range for limit_ngal), interpolated linearly as an
  ECSV table is;
* limit_ngal(z) or its table: SIMPLE's flux-limit table of 100 redshifts
  (selection.flux_limit_table_for_density);
* sigma_noise(z) or its table: sigma at each slice's redshift, the same in
  all cells of the slice, as SIMPLE draws the noise (exact, no table).

SIMPLE evaluates a function where it needs it; the two tables of functions
are the approximations here, see N_LF and N_Z for their accuracy. A function
of z is called with one redshift at a time and must return a quantity, as
SIMPLE's limit_ngal(z). A wrong or missing input raises a ValueError that
names the key (simple_jax.inputs: required, in_unit, number, three), and so
does a value out of its range (above_zero, not_negative; docs/inputs.md,
"Ranges"); the
bias is required, and n_s and lnAs unless input_pk_filename is given. A
string is read as an expression or a quantity
without Python's eval (simple_jax.inputs.evaluate; SIMPLE uses eval). A key
that is not known raises an error, a switch
(such as RSD) must be True or False, and a key that is given but not used
gives a warning (simple_jax.inputs). verbose, calc_pk_lognormal and
output_galidx are accepted, but ignored: simple-jax prints nothing.

Precision: the meshes, their Fourier transforms, the positions and
velocities and P(k) on the grid are float32; the other catalog columns, the
tables, the means and the binned k, P0 and P2 are float64. jax_enable_x64
stays on (set by every module), so that the float64 parts can be computed
in JAX. float32 holds numbers down to 1.2e-38, and XLA sets smaller ones to
0 (numpy, as in SIMPLE, keeps them).
SIMPLE's I_nu unit, erg/s/cm^2/arcsec^2/Hz, puts a line intensity map at
about 1e-34, too close to that limit, so I_nu maps are in Jy/sr here
(1e-34 erg/s/cm^2/arcsec^2/Hz = 0.43 Jy/sr).

Units: positions and box in Mpc/h, k in h/Mpc, P(k) in (Mpc/h)^3 times
I_mean^2 (intensity), I_mean (cross) or 1 (n_gal), with I_mean the mean
intensity that the maps are in units of (in_physical_units gives them as
astropy quantities in physical units),
velocities in km/s, luminosities in erg/s, fluxes in erg/s/cm^2, n_gal in
(h/Mpc)^3 (the luminosity function is in 1/Mpc^3, without h, as in
SIMPLE). The intensity and noise maps are returned in units of the mean
intensity I_mean (see I_mean), as SIMPLE's (which converts its meshes
with .to(self.mean_intensity)), so they are numbers of order one;
mean_intensity is returned next to them in self.unit, and a map times
mean_intensity is the map in self.unit:
erg/s/cm^2/arcsec^2/AA (I_UNIT) for I_lambda, Jy/sr (I_NU_UNIT; SIMPLE:
erg/s/cm^2/arcsec^2/Hz) for I_nu, or uK for T_b. A noise sigma needs a
unit, as in SIMPLE (a quantity, or a file or function with a unit; a plain
number raises an error); it is converted to self.unit,
so SIMPLE's inputs in its I_nu unit give the same map.
"""
import os
import warnings
from functools import partial

import astropy.constants as const
import astropy.units as u
import h5py
import jax
import numpy as np
from astropy.cosmology import Cosmology, FlatwCDM, realizations
from astropy.table import Table

from simple_jax import (catalog, cosmology, gaussian_power, inputs, linear_power, lognormal_catalog,
                        lognormal_field, mean_intensity, noise, painting, power_spectrum, prepare,
                        selection, smoothing, tools)

jax.config.update("jax_enable_x64", True)  # float64 by default; meshes are made float32 explicitly
import jax.numpy as jnp  # noqa: E402

I_UNIT = u.erg / (u.s * u.cm**2 * u.arcsec**2 * u.AA)
I_NU_UNIT = u.Jy / u.sr  # SIMPLE's I_nu unit is SIMPLE_I_NU_UNIT
SIMPLE_I_NU_UNIT = u.erg / (u.s * u.cm**2 * u.arcsec**2 * u.Hz)
FLUX_UNIT = u.erg / u.s / u.cm**2
TRACERS = ["intensity", "n_gal", "cross", "sky_subtracted_intensity", "sky_subtracted_cross"]
GALAXY_TRACERS = ["n_gal", "cross", "sky_subtracted_cross"]  # the tracers with the n_gal map
# Points of the tables made from functions (see the module docstring). Linear
# interpolation is off by at most h^2/8 times the second derivative, h the
# spacing. N_LF: h = 2.3e-4 in ln L over Lmin to 1e10 Lmin. For the Schechter
# function of SIMPLE's tutorial (the second derivative of ln f in ln L is
# -L/L*) the table is off by at most 6.6e-9 L/L* relative, 4.4e-9 L/L* on
# average over a table interval (h^2/12), so n_bar and rho_L of the galaxies
# above L_lim are off by about 4.4e-9 L_lim/L*: 2.6e-8 for L_lim = 5 L*,
# 9.2e-8 for 20 L* (9e-6 with 10^4 points).
# N_Z: h = 6e-4 in z for a 512 Mpc/h box at z = 2 (0.62 deep with the
# margins), where S_lim(z) = L_0 / (4 pi D_L(z)^2) is off by at most 1.4e-7
# relative. (Measured in the project files input-forms/*_accuracy.py.)
N_LF = 100000
N_Z = 1000


def values_of_z(function, z, unit, key, infinite=None):
    """The numbers in `unit` of a function of the redshift that returns
    quantities, at the redshifts z, calling it once per redshift. `key` is
    the input the function was given for: a value that is not one quantity
    of the unit's dimension raises a ValueError that names it. infinite:
    None for no check of the range; False or True: a value that is negative
    or NaN raises too, and with False an infinite one (inputs.not_negative)."""
    values = []
    for z_i in np.asarray(z):
        value = function(float(z_i))
        returned = f"(it returned this at z = {float(z_i):g})"
        values.append(inputs.in_unit(key, value, unit, f"a function of z that returns a quantity {returned}"))
        if infinite is not None:
            inputs.not_negative(key, value, values[-1], f"a function of z that returns a quantity {returned}",
                                infinite)
    return np.array(values)


def check_luminosity_function(table, of):
    """Raise a ValueError unless the luminosity function's L are above 0 and
    its dn/dL are 0 or more (0: a cut), all finite. `of` says where they
    are from ("the table", "the function"), for the message, which gives the
    first L that is refused. Before, the rows with a negative dn/dL or a
    NaN were left out without a word (mean_intensity.luminosity_function_table
    keeps dn/dL > 0), and an L that is not above 0 gave NaN in the
    interpolation in log L."""
    L, phi = np.asarray(table["L"], dtype=float), np.asarray(table["dn/dL"], dtype=float)
    bad_L = ~(np.isfinite(L) & (L > 0))
    if np.any(bad_L):
        raise ValueError(f"luminosity_function: the L of {of} must be above 0 (and not NaN or infinite); "
                         f"{np.sum(bad_L)} of {L.size} are not, the first is L = {L[bad_L][0]:g}")
    bad = ~(np.isfinite(phi) & (phi >= 0))
    if np.any(bad):
        raise ValueError(f"luminosity_function: the dn/dL of {of} must be 0 or more (and not NaN or infinite); "
                         f"{np.sum(bad)} of {phi.size} are not, the first is dn/dL = {phi[bad][0]:g} at "
                         f"L = {L[bad][0]:g} (in units of luminosity_unit)")


def table_of_z(filename, column):
    """The column of an ECSV table of z (column "redshift") as a function of
    z that returns quantities, as SIMPLE reads it: interpolated linearly and
    constant beyond the table's ends (the table sorted by z, see the min_flux
    table in __init__)."""
    table = Table.read(filename, format="ascii.ecsv")
    order = np.argsort(table["redshift"])
    z_table, values = table["redshift"].data[order], table[column].quantity[order]
    # each row, also those outside the box's redshifts: the redshifts, and the values
    # (sigma_noise or limit_ngal), must be 0 or more and finite
    inputs.not_negative(column, filename, z_table, "a table with redshifts")
    inputs.not_negative(column, filename, values.value, f"a table with values of {column}")
    return lambda z: np.interp(z, z_table, values.value) * values.unit

def read_only(value):
    """value with each numpy array in it (value itself, or the items of a
    tuple) as a read-only copy, so that changing it in place raises. The copy
    also keeps a change of the array given (which stays writable) out of the
    mock."""
    if isinstance(value, tuple):
        return tuple(read_only(v) for v in value)
    if isinstance(value, np.ndarray):
        value = value.copy()  # an astropy Quantity stays a Quantity
        value.flags.writeable = False
    return value


class IntensityMock:
    """The pure JAX pipeline of one setup, made from SIMPLE's input dictionary
    or the name of a YAML file of it (see the module docstring; every key is
    described in docs/inputs.md). Its settings
    cannot be changed after it is made: make a new IntensityMock instead."""

    def __init__(self, input_dict):
        if isinstance(input_dict, str):  # the name of a YAML file, as in SIMPLE
            input_dict = tools.yaml_file_to_dictionary(input_dict)
        d = dict(input_dict)
        inputs.check_keys(d)  # an unknown key (a misspelled one) raises

        # cosmology: an astropy cosmology, the name of one in astropy.cosmology
        # (e.g. Planck18), an ECSV file of one, or a dict of FlatwCDM's parameters
        astropy_cosmo = inputs.required(d, "cosmology")
        forms = ("an astropy cosmology, the name of one in astropy.cosmology (such as Planck18), the name of "
                 "an ECSV file of one, or a dictionary of the parameters of astropy's FlatwCDM")
        if isinstance(astropy_cosmo, dict):
            try:
                astropy_cosmo = FlatwCDM(**astropy_cosmo)
            except Exception as error:  # a parameter that FlatwCDM does not have, or a wrong value
                raise ValueError(f"cosmology = {astropy_cosmo!r} is not a dictionary of FlatwCDM's "
                                 f"parameters (astropy: {error})") from None
        elif isinstance(astropy_cosmo, str) and astropy_cosmo in realizations.available:
            astropy_cosmo = getattr(realizations, astropy_cosmo)
        elif isinstance(astropy_cosmo, str) and os.path.exists(astropy_cosmo):
            astropy_cosmo = Cosmology.read(astropy_cosmo, format="ascii.ecsv")
        elif isinstance(astropy_cosmo, str):  # a misspelled name was "a file that is not found"
            raise ValueError(f"cosmology = {astropy_cosmo!r} is neither a cosmology of astropy.cosmology ("
                             f"{', '.join(realizations.available)}) nor the name of an existing file")
        if not isinstance(astropy_cosmo, Cosmology):
            raise ValueError(f"cosmology = {astropy_cosmo!r} must be {forms}")
        self.astropy_cosmo = astropy_cosmo
        # the strings that are expressions or quantities, read without eval
        # (inputs.evaluate); the names of files and folders are kept as given
        d = {key: inputs.evaluate(key, value, astropy_cosmo) for key, value in d.items()}
        self.input_dict = d  # the evaluated inputs, which simple_jax.files saves
        # the switches and the tracers of run_pk must be True or False, and the tracers known
        inputs.check_switches(d)
        inputs.check_run_pk(d.get("run_pk"), TRACERS)
        # Mpc/h as a unit with the name "(Mpc/h)": in a recent astropy u.Mpc / h is a
        # quantity in Mpc, and def_unit makes it a unit, so that positions in Mpc/h
        # keep their values; the name is what a quantity in it prints, such as
        # "(Mpc/h)3" (u.Unit(u.Mpc / h), the same unit, prints "1.47798 Mpc")
        self.Mpch = Mpch = u.def_unit("(Mpc/h)", u.Mpc / astropy_cosmo.h)

        # the generator's inputs: the input P(k) and growth rate f(k) files (None: computed
        # from the cosmology with n_s and lnAs, see generator_inputs) and the bias
        self.input_pk_filename = d.get("input_pk_filename")
        self.f_growth_filename = d.get("f_growth_filename")
        self.n_s, self.lnAs = d.get("n_s"), d.get("lnAs")
        # the bias is needed for every mock and model; without it the first draw
        # failed in the generator. b = 0 would give no galaxy clustering to draw
        # A negative bias is refused too: the galaxy field is drawn with b^2 P(k),
        # so the mock of -b is the mock of b, while the model's redshift-space
        # terms have b to the first power, and mock and model would differ
        self.bias = inputs.number("bias", inputs.required(d, "bias"))
        if not self.bias > 0:
            raise ValueError(f"bias = {self.bias:g}: the bias must be above 0 (the galaxy field is drawn with "
                             "b^2 P(k), so 0 gives no clustering, and a negative bias the mock of the positive "
                             "one, which the model with redshift-space distortions does not describe)")
        if self.input_pk_filename is None or self.f_growth_filename is None:
            # an error now, not at the first mock, if they cannot be computed from this cosmology
            linear_power.check_cosmology(astropy_cosmo)
        for key in ("n_s", "lnAs"):
            # needed for the linear P(k) only: the growth rate f(k), which is computed
            # if f_growth_filename is not given, does not depend on them
            # (linear_power.compute_pk_simple)
            if d.get(key) is None and self.input_pk_filename is None:
                raise ValueError(f"the input '{key}' is required to compute the linear P(k) from the "
                                 "cosmology; give n_s and lnAs, or input_pk_filename")
            if d.get(key) is not None:  # a number, also where it is not used
                setattr(self, key, inputs.number(key, d[key]))

        # the box: z_mid, side lengths in Mpc/h (self.box as numbers, self.box_size as a
        # quantity, as in SIMPLE), cells, mask
        self.z_mid = self.redshift = inputs.number("redshift", inputs.required(d, "redshift"))
        if not self.z_mid > 0:
            raise ValueError(f"redshift = {self.z_mid:g} must be above 0")
        # H(z), D(z) and D_L(z) as tables from astropy, for the JAX code
        self.cosmo = cosmology.from_astropy(astropy_cosmo, self.z_mid)
        self.single_redshift = bool(d.get("single_redshift"))
        self.RSD = bool(d.get("RSD"))  # redshift-space distortions along x
        box = inputs.three("box_size", inputs.required(d, "box_size"), "lengths")
        self.box = tuple(float(b) for b in inputs.in_unit("box_size", box, Mpch, "three lengths", "Mpc",
                                                          shape=(3,)))
        inputs.above_zero("box_size", box, self.box, "three lengths")
        self.box_size = self.box * Mpch
        # the comoving distance to 2 z_mid in Mpc/h, the limit of check_box_length
        self.box_limit = float(cosmology.comoving_distance(2 * self.z_mid, self.cosmo)) * astropy_cosmo.h
        if not self.single_redshift:  # with it, the whole box is at z_mid, whatever its length
            self.check_box_length()
        if d.get("N_mesh") is not None:
            N_mesh = d["N_mesh"]
        elif d.get("voxel_length") is not None:  # cells per side rounded down, as SIMPLE
            # times 1 + 1e-9: a ratio that the unit conversion left just below
            # a whole number (59.99999999999999) is that number, not one less
            voxel = inputs.in_unit("voxel_length", d["voxel_length"], Mpch, "a length (or one per axis)", "Mpc",
                                   shape=None)  # raises if it is not a length
            if np.shape(voxel) not in [(), (3,)]:
                raise ValueError(f"voxel_length = {inputs.shown(d['voxel_length'])} must be one length or "
                                 "three, one per axis")
            inputs.above_zero("voxel_length", d["voxel_length"], voxel, "a length")
            ratio = (self.box_size / u.Quantity(d["voxel_length"])).to_value(1)
            N_mesh = np.floor(ratio * (1 + 1e-9))
            if N_mesh.min() < 1:  # the message names the key that was given, not N_mesh
                raise ValueError(f"voxel_length = {inputs.shown(d['voxel_length'])} is larger than the box "
                                 f"({self.box[0]:g}, {self.box[1]:g}, {self.box[2]:g} Mpc/h)")
        else:
            raise ValueError("You must give either 'N_mesh' or 'voxel_length' as input.")
        try:
            self.N_mesh = tuple(inputs.whole("N_mesh", n) for n in inputs.three("N_mesh", N_mesh, "numbers of cells"))
        except ValueError as error:  # one entry is not a whole number above 0: the message shows all three
            if "must have three" in str(error):
                raise
            raise ValueError(f"N_mesh = {inputs.shown(N_mesh)} must be three whole numbers above 0") from None
        # the cells must be cubic (raises if not): the generator draws the
        # galaxies on this mesh, with one cell size for the three axes
        lognormal_field.cubic_cell(self.box, self.N_mesh)
        # the volume of a cell: V_cell in (Mpc/h)^3, as the box, and V_cell_Mpc3 =
        # V_cell / h^3 in Mpc^3 for the intensity formula (painting), whose H(z) is in km/s/Mpc
        self.V_cell = float(np.prod(self.box) / np.prod(self.N_mesh))
        self.V_cell_Mpc3 = float(painting.cell_volume(self.N_mesh, self.box, astropy_cosmo.h))
        self.mask = d.get("obs_mask")  # None, an array, or an HDF5 file with the array "mask"
        if isinstance(self.mask, str):
            with h5py.File(self.mask, "r") as f:
                self.mask = f["mask"][:]
        if self.mask is not None:
            if np.shape(self.mask) != self.N_mesh:  # as SIMPLE asserts
                raise ValueError(f"obs_mask has shape {np.shape(self.mask)}, not N_mesh = {self.N_mesh}")
            # weights of 0 or more: a NaN went into every power spectrum
            inputs.not_negative("obs_mask", self.mask, self.mask, "a mask (0 or 1) or weights")

        # luminosity function: table of L (in luminosity_unit) and dn/dL in Mpc^-3 per unit,
        # from a CSV file, as an astropy Table, or a function of L tabulated (N_LF)
        L_unit = inputs.required(d, "luminosity_unit")
        if isinstance(L_unit, u.UnitBase):  # a bare unit, such as u.Lsun: one of it
            # also in the inputs (input_dict is d), which simple_jax.files can save as a quantity only
            L_unit = d["luminosity_unit"] = 1.0 * L_unit
        # one luminosity above 0 (raises if not): Lmin and Lmax are converted to it below
        inputs.above_zero("luminosity_unit", L_unit,
                          inputs.in_unit("luminosity_unit", L_unit, u.erg / u.s, "a luminosity"), "a luminosity")
        self.luminosity_unit = L_unit = u.Quantity(L_unit)
        self.Lmin = inputs.required(d, "Lmin")
        self.Lmax = d["Lmax"] if d.get("Lmax") is not None else np.inf * L_unit
        Lmin = inputs.in_unit("Lmin", self.Lmin, L_unit, "a luminosity", "erg / s")
        Lmax = inputs.in_unit("Lmax", self.Lmax, L_unit, "a luminosity", "erg / s")
        # Lmin = 0 has no logarithm, for the table of log L (a negative one gave a table of NaN)
        inputs.above_zero("Lmin", self.Lmin, Lmin, "a luminosity")
        self.Lmin, self.Lmax = u.Quantity(self.Lmin), u.Quantity(self.Lmax)
        if np.isnan(Lmax):  # the message below would start with Lmin
            raise ValueError(f"Lmax = {inputs.shown(self.Lmax)} must be a luminosity above Lmin (and not NaN)")
        if not Lmin < Lmax:
            raise ValueError(f"Lmin = {self.Lmin:.6g} must be below Lmax = {self.Lmax:.6g}")
        table = inputs.required(d, "luminosity_function")
        if isinstance(table, str):
            table = Table.read(table, format="csv")
        elif not callable(table) and not (hasattr(table, "keys") and {"L", "dn/dL"} <= set(table.keys())):
            raise ValueError(f"luminosity_function = {inputs.shown(table)} must be the name of a CSV file, a "
                             "function of L, or a table with the columns 'L' and 'dn/dL'")
        if callable(table):  # on Lmin to Lmax (1e10 Lmin if Lmax is inf, as SIMPLE)
            L = np.logspace(np.log10(Lmin), np.log10(Lmax if np.isfinite(Lmax) else 1e10 * Lmin), N_LF)
            # zeros (a cut, or an underflow) become the smallest float, so that the
            # table falls to ~0 there: luminosity_function_table drops zero rows,
            # and the log-log interpolation would carry the last slope past them
            table = {"L": L, "dn/dL": np.asarray(table(L), dtype=float)}
            check_luminosity_function(table, "the function")
            table["dn/dL"] = np.maximum(table["dn/dL"], np.finfo(float).tiny)
        else:
            check_luminosity_function(table, "the table")
        self.lf = mean_intensity.luminosity_function_table(
            table["L"], table["dn/dL"], Lmin, Lmax, L_unit.to_value(u.erg / u.s))

        # flux limit: None, a number in erg/s/cm^2 (a flux, as SIMPLE needs),
        # an ECSV table of S_lim(z) in erg/s/cm^2, sorted by z as SIMPLE's
        # interp1d sorts it, a function of z (tabulated, N_Z), or a mesh of
        # S_lim per cell (an HDF5 file or a quantity). Beyond the table S_lim
        # is that at its smallest or largest z; SIMPLE takes the first or last
        # row, which differs only for a table whose first and last rows are not
        # at its ends (realspace_paper's HETDEX table is unsorted, but its
        # first and last rows are its smallest and largest z)
        self.S_lim, self.S_lim_table, self.S_lim_mesh = None, None, None
        min_flux = d.get("min_flux")
        if isinstance(min_flux, str) and h5py.is_hdf5(min_flux):
            with h5py.File(min_flux, "r") as f:
                min_flux = f["min_flux"][:] * u.Unit(f["min_flux"].attrs["unit"])
        if np.prod(inputs.shape_of(min_flux)) > 1:  # more than one value: a mesh
            self.S_lim_mesh = inputs.in_unit("min_flux", min_flux, FLUX_UNIT, "a flux", shape=None)
            # 0 (every galaxy is detected) to infinity (none is), in each cell
            inputs.not_negative("min_flux", min_flux, self.S_lim_mesh, "a mesh of fluxes", infinite=True)
            if self.S_lim_mesh.shape != self.N_mesh:  # as SIMPLE asserts
                raise ValueError(f"min_flux has shape {self.S_lim_mesh.shape}, not N_mesh = {self.N_mesh}")
        elif isinstance(min_flux, str):
            table = Table.read(min_flux, format="ascii.ecsv")
            order = np.argsort(table["redshift"])
            self.S_lim_table = (table["redshift"].data[order],
                                table["min_flux"].quantity[order].to_value(FLUX_UNIT))
            inputs.not_negative("min_flux", min_flux, self.S_lim_table[0], "a table with redshifts")
            inputs.not_negative("min_flux", min_flux, self.S_lim_table[1], "a table of fluxes", infinite=True)
        elif callable(min_flux):  # on the redshifts of SIMPLE's limit_ngal table, but N_Z of them
            z = np.linspace(self.z_mid - self.delta_redshift - 0.01, self.z_mid + self.delta_redshift + 0.1, N_Z)
            self.S_lim_table = (z, values_of_z(min_flux, z, FLUX_UNIT, "min_flux", infinite=True))
        elif min_flux is not None:
            self.S_lim = float(inputs.in_unit("min_flux", min_flux, FLUX_UNIT, "a flux"))
            inputs.not_negative("min_flux", min_flux, self.S_lim, "a flux", infinite=True)
        elif isinstance(d.get("limit_ngal"), str) or callable(d.get("limit_ngal")):
            # a target density of z: SIMPLE's table of S_lim(z) (SIMPLE uses min_flux if both are given)
            n_lim = d["limit_ngal"]
            if isinstance(n_lim, str):
                n_lim = table_of_z(n_lim, "limit_ngal")
            self.S_lim_table = tuple(np.asarray(a) for a in selection.flux_limit_table_for_density(
                lambda z: jnp.asarray(values_of_z(n_lim, z, u.Mpc**-3, "limit_ngal")),
                self.z_mid, self.delta_redshift, self.lf, self.cosmo))
            if not np.all(np.isfinite(self.S_lim_table[1])):  # NaN outside [0, n(>Lmin)], SIMPLE raises above
                raise ValueError("limit_ngal(z) is outside [0, n(>Lmin)] on the box's redshifts")
        elif d.get("limit_ngal") is not None:  # a number
            n_lim = inputs.in_unit("limit_ngal", d["limit_ngal"], u.Mpc**-3, "a number density")
            self.S_lim = float(selection.flux_limit_for_mean_density(n_lim, self.slice_redshifts(),
                                                                     self.lf, self.cosmo))
            if not np.isfinite(self.S_lim):  # NaN outside [0, n(>Lmin)]; SIMPLE raises above n(>Lmin)
                raise ValueError(f"limit_ngal = {n_lim} Mpc^-3 is outside [0, n(>Lmin)]")
        self.galaxy_selection = dict(inputs.dictionary("galaxy_selection", inputs.required(d, "galaxy_selection")))  # a copy: a later change of the input is not seen
        # checked here, not when the maps are painted. Without a flux limit every
        # galaxy is detected, so a map of the undetected ones would be empty
        no_limit = self.S_lim is None and self.S_lim_table is None and self.S_lim_mesh is None
        for key in self.galaxy_selection:
            if key not in ("intensity", "n_gal"):
                raise inputs.unknown_key_error(key, ["intensity", "n_gal"], "galaxy_selection")
        for tracer in ("intensity", "n_gal"):
            if tracer not in self.galaxy_selection:
                raise ValueError(f"galaxy_selection needs the key '{tracer}'")
            choice = self.galaxy_selection[tracer]
            if choice not in ("all", "detected", "undetected"):
                raise ValueError(f"galaxy_selection['{tracer}'] is {choice!r}; "
                                 "it must be 'all', 'detected' or 'undetected'")
            if choice == "undetected" and no_limit:
                raise ValueError(f"galaxy_selection['{tracer}'] = 'undetected' needs a flux limit (min_flux or "
                                 "limit_ngal): without one every galaxy is detected and the map would be empty")
        # the intensity map is divided by the expected mean intensity of its
        # galaxies, which is 0 if the flux limit leaves it none in the whole box
        # (rho_L = 0 in every slice; with a mesh the mean is measured instead).
        # A NaN, from a flux limit that is NaN, is not "no galaxies"
        if self.S_lim_mesh is None:
            z = self.slice_redshifts()
            rho_L = mean_intensity.luminosity_density(z, self.galaxy_selection["intensity"], self.lf,
                                                      self.cosmo, self.flux_limit(z))  # erg/s/Mpc^3
            if np.all(np.asarray(rho_L) == 0):
                raise ValueError(f"galaxy_selection['intensity'] = '{self.galaxy_selection['intensity']}' has no "
                                 "galaxies in the whole box with this flux limit, so the intensity map would "
                                 "be empty: every galaxy is detected if the limit is below the flux of Lmin "
                                 "in every slice, and none if it is above the flux of Lmax")

        # detection probability p(r) of a galaxy with flux r S_lim, used only
        # with a mesh (as in SIMPLE): the CSV table, sorted by r, and its
        # thresholds r_g with weights w_g for the expected means
        self.p_table, self.thresholds = None, (jnp.ones(1), jnp.ones(1))
        if d.get("selection_function") is not None and self.S_lim_mesh is not None:
            table = Table.read(d["selection_function"], format="csv")
            order = np.argsort(table["flux_ratio"])
            self.p_table = (table["flux_ratio"].data[order], table["p"].data[order])
            name = d["selection_function"]
            inputs.not_negative("selection_function", name, self.p_table[0], "a table of flux ratios")
            inputs.not_negative("selection_function", name, self.p_table[1], "a table of probabilities p")
            if np.max(self.p_table[1]) > 1:
                raise ValueError(f"selection_function = {name!r} must be a table of probabilities p of at most "
                                 f"1; its largest is {np.max(self.p_table[1]):g}")
            self.thresholds = mean_intensity.detection_thresholds(*self.p_table)

        # the line, by its rest wavelength lambda_0 (AA) or, if that is not
        # given, its rest frequency nu_0 (Hz), and the map: I_lambda (lambda_0
        # given), I_nu (nu_0 given) or T_b (nu_0 = c / lambda_0 if lambda_0 is given)
        self.lambda_0, self.nu_0 = None, None
        if d.get("lambda_restframe") is not None:
            self.lambda_0 = inputs.in_unit("lambda_restframe", d["lambda_restframe"], u.AA, "a wavelength")
            inputs.above_zero("lambda_restframe", d["lambda_restframe"], self.lambda_0, "a wavelength")
            nu_0 = (const.c / u.Quantity(d["lambda_restframe"])).to_value(u.Hz)
        elif d.get("nu_restframe") is not None:
            self.nu_0 = nu_0 = inputs.in_unit("nu_restframe", d["nu_restframe"], u.Hz, "a frequency")
            inputs.above_zero("nu_restframe", d["nu_restframe"], nu_0, "a frequency")
        else:
            raise ValueError("the line is not given: give lambda_restframe (its rest wavelength) or "
                             "nu_restframe (its rest frequency)")
        self.brightness_temperature = bool(d.get("brightness_temperature"))
        if self.brightness_temperature:
            self.nu_0, self.unit = nu_0, u.uK
        else:
            self.unit = I_UNIT if self.lambda_0 is not None else I_NU_UNIT

        # smoothing lengths in Mpc/h (0: no smoothing), the LOS width from
        # dlambda if the line is given by lambda_0, else from dnu
        H_z = float(cosmology.hubble(self.z_mid, self.cosmo)) / astropy_cosmo.h  # km/s/(Mpc/h)
        self.s_par, self.s_perp = 0.0, 0.0
        if d.get("do_spectral_smooth") and self.lambda_0 is not None:
            dlambda = inputs.in_unit("dlambda", inputs.required(d, "dlambda"), u.AA, "a wavelength")
            inputs.not_negative("dlambda", d["dlambda"], dlambda, "a wavelength")  # 0: no smoothing
            self.s_par = float(smoothing.sigma_par_wavelength(dlambda, self.lambda_0, H_z))
        elif d.get("do_spectral_smooth"):
            dnu = inputs.in_unit("dnu", inputs.required(d, "dnu"), u.Hz, "a frequency")
            inputs.not_negative("dnu", d["dnu"], dnu, "a frequency")  # 0: no smoothing
            self.s_par = float(smoothing.sigma_par_frequency(dnu, nu_0, self.z_mid, H_z))
        if d.get("do_angular_smooth"):
            D_A = astropy_cosmo.angular_diameter_distance(self.z_mid).to_value(Mpch)  # Mpc/h
            sigma_beam = inputs.in_unit("sigma_beam", inputs.required(d, "sigma_beam"), u.rad, "an angle")
            inputs.not_negative("sigma_beam", d["sigma_beam"], sigma_beam, "an angle")  # 0: no smoothing
            self.s_perp = float(smoothing.sigma_perp(sigma_beam, self.z_mid, D_A))
        self.tophat = bool(d.get("do_spectral_tophat_smooth"))

        # pixel noise: None, or sigma converted to self.unit from one quantity, a
        # mesh (an HDF5 file or a quantity array), or sigma(z) (a function or an
        # ECSV table) at each slice's redshift, the same in all cells of the slice
        # (a read-only mesh), as SIMPLE; a number without a unit raises
        sigma = d.get("sigma_noise")
        if isinstance(sigma, str) and h5py.is_hdf5(sigma):
            with h5py.File(sigma, "r") as f:
                sigma = f["sigma_noise"][:] * u.Unit(f["sigma_noise"].attrs["unit"])
        elif isinstance(sigma, str):
            sigma = table_of_z(sigma, "sigma_noise")
        if callable(sigma):
            sigma = values_of_z(sigma, self.slice_redshifts(), self.unit, "sigma_noise", infinite=False)
            sigma = np.broadcast_to(sigma[:, None, None], self.N_mesh)
        elif sigma is not None:
            given = sigma
            sigma = inputs.in_unit("sigma_noise", sigma, self.unit, "an intensity (the map's dimension)",
                                   shape=None)
            if np.shape(sigma) not in [(), self.N_mesh]:  # before, the first simulate failed
                raise ValueError(f"sigma_noise = {inputs.shown(given)} must be one value or a mesh of shape "
                                 f"N_mesh = {self.N_mesh}")
            # 0: no noise (in that cell). A negative sigma gave the noise of the positive one
            inputs.not_negative("sigma_noise", given, sigma, "an intensity")
        self.sigma_noise = sigma

        # power spectra: tracers and nkbin k bins from kmin to kmax (h/Mpc;
        # the defaults below if not given); the sky radius R (Mpc/h) of the
        # footprint, if a tracer is sky-subtracted or footprint_radius is
        # given (for Pk_multipoles of a tracer not in run_pk)
        # (run_pk: None, which an empty "run_pk:" in a YAML file gives, is no tracer)
        self.tracers = tuple(t for t in TRACERS if (d.get("run_pk") or {}).get(t))
        self.sky_R = None
        sky = any(t.startswith("sky_subtracted") for t in self.tracers)
        if sky or d.get("footprint_radius") is not None:
            radius = inputs.in_unit("footprint_radius", inputs.required(d, "footprint_radius"), u.rad, "an angle")
            inputs.above_zero("footprint_radius", d["footprint_radius"], radius, "an angle")
            self.sky_R = float(prepare.sky_radius(self.z_mid, radius, self.cosmo))
        # the Nyquist frequency pi / (cell size); the cells are cubic
        k_N = np.pi * self.N_mesh[0] / self.box[0]
        # The default bins have the width w of power_spectrum.default_bin_width
        # (the fundamental mode 2 pi / L of a cubic box) and the edges
        # (i + 1/2) w, on which no mode lies: kmin = w / 2, so that the k = 0
        # mode is in no bin, and kmax = kmin + n w with the largest whole n
        # for which kmax is not above k_N (1e-9: round-off of the ratio)
        w = power_spectrum.default_bin_width(self.N_mesh, self.box)
        wavenumber = "a wavenumber (a number without a unit is in h/Mpc)"
        kmin = inputs.in_unit("kmin", d["kmin"] if d.get("kmin") is not None else w / 2, 1 / Mpch,
                              wavenumber, "1 / Mpc", plain_number=True)
        if d.get("kmin") is not None:  # kmin = 0 is allowed: the first bin then holds the k = 0 mode
            inputs.not_negative("kmin", d["kmin"], kmin, "a wavenumber")
        kmax = kmin + np.floor((k_N - kmin) / w + 1e-9) * w
        self.kmin = kmin
        self.kmax = inputs.in_unit("kmax", d["kmax"] if d.get("kmax") is not None else kmax, 1 / Mpch,
                                   wavenumber, "1 / Mpc", plain_number=True)
        if d.get("kmax") is not None:  # infinity gave bins of infinite width
            inputs.above_zero("kmax", d["kmax"], self.kmax, "a wavenumber")
        if d.get("kmax") is None and not self.kmin < self.kmax:  # n = 0 or below
            raise ValueError(
                f"kmin = {self.kmin:.6g} h/Mpc leaves no room for a default k bin of width "
                f"{w:.6g} h/Mpc below the Nyquist frequency of the mesh, k_N = {k_N:.6g} h/Mpc, "
                f"where the default kmax ends. Give a smaller kmin, or give kmax (and nkbin).")
        if not self.kmin < self.kmax:
            raise ValueError(f"kmin = {self.kmin:.6g} h/Mpc must be below kmax = {self.kmax:.6g} h/Mpc")
        if self.kmax > k_N * (1 + 1e-9):  # 1e-9: a kmax given as k_N is not above it by round-off
            warnings.warn(f"kmax = {self.kmax:.6g} h/Mpc is above the Nyquist frequency of the mesh, "
                          f"k_N = {k_N:.6g} h/Mpc. The bins above k_N hold only the modes towards the "
                          f"corners of the Fourier grid, and the bins above sqrt(3) k_N = "
                          f"{np.sqrt(3) * k_N:.6g} h/Mpc are empty (NaN).")
        if d.get("nkbin") is not None:
            self.nkbin = inputs.whole("nkbin", d["nkbin"])
        elif d.get("dk") is not None:  # deprecated, as SIMPLE: the old number of bins
            dk = inputs.in_unit("dk", d["dk"], 1 / Mpch, wavenumber, "1 / Mpc", plain_number=True)
            inputs.above_zero("dk", d["dk"], dk, "a wavenumber")  # 0 and NaN failed in int() below
            self.nkbin = int(np.floor((self.kmax - self.kmin) / dk)) - 1
            if self.nkbin < 1:  # before: a mock with 0 or -1 bins, which failed at its first power spectrum
                raise ValueError(f"dk = {inputs.shown(d['dk'])} leaves no k bin: floor((kmax - kmin) / dk) - 1 = "
                                 f"{self.nkbin} with kmin = {self.kmin:.6g} and kmax = {self.kmax:.6g} h/Mpc")
            warnings.warn(f"dk is deprecated, use nkbin. Using nkbin = floor((kmax - kmin) / dk) - 1 "
                          f"= {self.nkbin}.", FutureWarning)
        else:  # bins of the default width w (exactly, if kmax is the default too)
            self.nkbin = int(np.round((self.kmax - self.kmin) / w))

        # a key that is given but not used gives a warning
        inputs.warn_unused(d, flux_limit_mesh=self.S_lim_mesh is not None)
        # the values that steps compute on first use and keep (generator_grids, run_batch)
        self._cache = {}
        # the settings' numpy arrays as read-only copies, so that an in-place change raises
        for name in ["box_size", "mask", "S_lim_mesh", "S_lim_table", "p_table", "sigma_noise"]:
            setattr(self, name, read_only(getattr(self, name)))
        self._frozen = True  # from here on, __setattr__ raises

    def __setattr__(self, name, value):
        """Setting an attribute raises once __init__ is done: the jitted steps
        would not see a changed setting."""
        if getattr(self, "_frozen", False):
            raise AttributeError(f"cannot set {name}: an IntensityMock's settings cannot be changed "
                                 "after it is made; make a new IntensityMock with the new inputs")
        object.__setattr__(self, name, value)

    def __getstate__(self):
        """What copy.deepcopy and pickle keep: the settings without the cache,
        whose jitted functions belong to this instance (a copy makes its own)."""
        return dict(vars(self), _cache={})

    def slice_redshifts(self):
        """The redshift of each slice along the line of sight (SIMPLE's
        redshift_mesh_axis): z_mid in every slice with single_redshift."""
        if self.single_redshift:
            return jnp.full(self.N_mesh[0], self.z_mid)
        return noise.slice_redshifts(self.z_mid, self.box[0], self.N_mesh[0], self.cosmo)

    def flux_limit(self, z):
        """S_lim at redshifts z in erg/s/cm^2: the number, or the table's,
        constant beyond its ends; None without a flux limit."""
        if self.S_lim is not None:
            return jnp.full(jnp.shape(z), self.S_lim)
        if self.S_lim_table is None:
            return None
        return selection.flux_limit_of_redshift(z, *self.S_lim_table)

    def intensity(self, L, z, V_cell_Mpc3):
        """The map's weight (in self.unit) of galaxies with luminosity L (erg/s)
        at redshift z in a cell of the volume V_cell_Mpc3 (Mpc^3, without h:
        self.V_cell_Mpc3, not self.V_cell, which is in (Mpc/h)^3), see painting."""
        if self.brightness_temperature:
            return painting.brightness_temperature(L, z, self.nu_0, V_cell_Mpc3, self.cosmo)
        if self.lambda_0 is not None:
            return painting.intensity_lambda(L, z, self.lambda_0, V_cell_Mpc3, self.cosmo)
        # painting.intensity_nu is in SIMPLE's unit (about 1e-34 for a line), converted to Jy/sr
        return painting.intensity_nu(L, z, self.nu_0, V_cell_Mpc3, self.cosmo) * float(SIMPLE_I_NU_UNIT.to(I_NU_UNIT))

    def check_box_length(self):
        """Raises a ValueError if the box, laid along the line of sight around
        z_mid, would reach z <= 0. The box spans z_mid - dz to z_mid + dz with
        D(z_mid + dz) - D(z_mid - dz) = L_x (catalog.redshift_along_los). The
        left side grows with dz, so the near end is at z > 0 (dz < z_mid) only
        if L_x < D(2 z_mid) - D(0) = D(2 z_mid). The distance tables end at
        2 z_mid + 0.1, and catalog.redshift_along_los clamps beyond them
        without an error."""
        if self.box[0] >= self.box_limit:
            raise ValueError(
                f"the box is {self.box[0]:.6g} Mpc/h long along the line of sight (the first axis), "
                f"but a box around redshift {self.z_mid:g} lies at z > 0 only if it is shorter than the "
                f"comoving distance to z = {2 * self.z_mid:g}, {self.box_limit:.6g} Mpc/h. Use a shorter box or a "
                f"higher redshift, or put the whole box at one redshift with single_redshift.")

    def redshifts(self, position, velocity, single):
        """Step 1's redshifts of galaxies at `position` (N, 3), as a dictionary:
        cosmo_redshift, from the distance along the line of sight (z_mid for
        all if `single`), and, if `velocity` (N, 3) is given, RSD_Position and
        RSD_redshift. As SIMPLE, these two are made with or without RSD, but
        the maps are painted at RSD_Position only with RSD."""
        position = jnp.asarray(position, dtype=float)
        if single:  # as SIMPLE's assign_single_redshift
            z = jnp.full(len(position), self.z_mid)
        else:
            self.check_box_length()  # a mock made with single_redshift can have a longer box
            z, _ = catalog.redshift_along_los(position[:, 0], self.z_mid, self.box[0],
                                              self.N_mesh[0], self.cosmo)
        results = {"cosmo_redshift": z}
        if velocity is not None:  # move each galaxy along x by its velocity; z and flux stay
            x_RSD, z_RSD = catalog.rsd(position[:, 0], jnp.asarray(velocity, dtype=float)[:, 0],
                                       z, self.cosmo)
            results.update(RSD_Position=position.at[:, 0].set(x_RSD), RSD_redshift=z_RSD)
        return results

    def cells(self, position):
        """The cell of each galaxy at `position` (N, 3)."""
        return catalog.cell_indices(jnp.asarray(position, dtype=float), self.N_mesh, self.box)

    def catalog(self, position, luminosity, velocity=None, seed=None):
        """Steps 1-2 for galaxies at `position` (N, 3) with `luminosity` (N,)
        and `velocity` (N, 3; needed with RSD only). Returns the catalog as a
        dictionary of columns: Position and luminosity, Velocity if given
        (Position and Velocity rounded to float32), the redshifts (see
        redshifts), flux, the cell realspace_indices, with RSD the RSD cell
        RSD_indices, and detected. The seed is needed only
        for a detection probability (selection_function)."""
        # positions and velocities rounded to float32, as the generator makes
        # them, before every step, so that the stored Position gives the same
        # cells and redshifts; the steps below compute in float64
        position = jnp.asarray(position, jnp.float32)
        velocity = None if velocity is None else jnp.asarray(velocity, jnp.float32)
        results = {"Position": position, "luminosity": luminosity}
        if velocity is not None:
            results["Velocity"] = velocity
        results.update(self.redshifts(position, velocity, self.single_redshift))
        results["flux"] = catalog.flux(luminosity, results["cosmo_redshift"], self.cosmo)
        results["realspace_indices"] = self.cells(position)
        if self.RSD:
            results["RSD_indices"] = self.cells(results["RSD_Position"])
        results["detected"] = self.detect(results, seed)
        return results

    def detect(self, cat, seed=None):
        """Step 2: whether each galaxy of the catalog is detected (see the
        module docstring). A mesh's S_lim is that of the cell the galaxy is
        painted in, its RSD cell with RSD, as in SIMPLE."""
        flux = cat["flux"]
        if self.S_lim_mesh is None:
            S_lim = self.flux_limit(cat["cosmo_redshift"])  # S_lim at the real-space z
            return jnp.ones(len(flux), bool) if S_lim is None else selection.detected(flux, S_lim)
        S_lim = selection.flux_limit_in_cell(self.S_lim_mesh, self.indices(cat))
        if self.p_table is None:
            return selection.detected(flux, S_lim)
        if seed is None:
            raise ValueError("a detection probability (selection_function) needs a seed")
        key = catalog.stage_key(seed, catalog.SELECTION_STAGE)
        return selection.detected_probabilistic(key, flux / S_lim, *self.p_table)

    def indices(self, cat):
        """The cells the maps are painted in: the RSD cells with RSD, else the real-space ones."""
        return cat["RSD_indices"] if self.RSD else cat["realspace_indices"]

    def selected(self, cat, tracer):
        """Each galaxy's weight in the tracer's map: 1 if galaxy_selection[tracer]
        selects it, else 0, and 0 for the copies in a padded catalog
        (cat["real"] False, see padded)."""
        detected = cat["detected"].astype(float)
        return {"all": 1.0, "detected": detected, "undetected": 1 - detected}[
            self.galaxy_selection[tracer]] * cat.get("real", True)

    def intensity_map(self, cat, indices):
        """Steps 3 and 4: the smoothed intensity mesh of the catalog's
        galaxies in the intensity map, painted in the cells `indices`, in
        units of the mean intensity I_mean, and I_mean (self.unit; see
        I_mean): the mesh times I_mean is the map in self.unit. The mesh is
        painted and smoothed in self.unit and then divided by I_mean, both
        in float32."""
        I = self.intensity(cat["luminosity"], cat["cosmo_redshift"], self.V_cell_Mpc3)
        I = paint_and_smooth(indices, self.selected(cat, "intensity") * I,
                             self.N_mesh, self.box, self.s_par, self.s_perp, self.tophat)  # self.unit
        I_mean = self.I_mean(I)
        return I / I_mean.astype(jnp.float32), I_mean

    def galaxy_map(self, cat, indices):
        """Step 3: the n_gal mesh ((h/Mpc)^3: galaxies per cell over V_cell)
        of the catalog's galaxies in the galaxy map, painted in the cells
        `indices`."""
        return painting.paint(indices, self.selected(cat, "n_gal") / self.V_cell, self.N_mesh)

    def I_mean(self, I=None):
        """Step 4: the mean intensity I_mean (self.unit, float64) that the
        intensity and noise maps are given in units of. It is the expected
        intensity of each slice from the luminosity function, averaged over
        the slices, so the map of one mock has a mean near 1, not exactly 1.
        With a min_flux mesh it is the measured mean of the painted intensity
        mesh I (in self.unit), as in SIMPLE, so that map has the mean 1 (to
        float32 rounding); only then is I needed."""
        if self.S_lim_mesh is not None:
            return jnp.mean(I, dtype=jnp.float64)  # summed in float64
        z = self.slice_redshifts()
        rho_L = mean_intensity.luminosity_density(z, self.galaxy_selection["intensity"],
                                                  self.lf, self.cosmo, self.flux_limit(z))  # erg/s/Mpc^3
        return jnp.mean(self.intensity(rho_L, z, 1.0))  # the intensity of rho_L in 1 Mpc^3

    def n_bar(self):
        """Step 4: n_bar ((h/Mpc)^3, one per slice), the expected number
        density of the galaxy map's galaxies in each slice. The luminosity
        function gives it in 1/Mpc^3; n in (h/Mpc)^3 = n in 1/Mpc^3 / h^3."""
        z = self.slice_redshifts()
        if self.S_lim_mesh is not None:
            return self.mesh_n_bar(z)
        return mean_intensity.mean_per_redshift(z, "n_gal", self.galaxy_selection["n_gal"], self.lf,
                                                self.cosmo, self.flux_limit(z)) / self.astropy_cosmo.h**3

    def mesh_n_bar(self, z):
        """The expected n_bar ((h/Mpc)^3) of each slice, at the slice redshifts z,
        for the min_flux mesh and p(r): the mean over the slice's cells (one
        cell if they are all the same, which gives the same and is faster)."""
        S_lim = self.S_lim_mesh
        if np.all(S_lim == S_lim[:, :1, :1]):
            S_lim = S_lim[:, :1, :1]
        n_bar = mean_intensity.mesh_mean_per_slice(z, S_lim, "n_gal", self.galaxy_selection["n_gal"],
                                                   self.lf, self.cosmo, *self.thresholds)  # 1/Mpc^3
        return n_bar / self.astropy_cosmo.h**3

    def noise_cube(self, seed, I_mean):
        """Step 5: the drawn noise cube in units of I_mean (I_mean in self.unit);
        0 without sigma_noise, which then needs no seed."""
        if self.sigma_noise is None:
            return 0.0
        return noise.noise_cube(seed, self.sigma_noise / I_mean, self.N_mesh)

    def luminosities(self, seed, n_gal):
        """Step 1's draw: n_gal luminosities in erg/s from the luminosity function."""
        key = catalog.stage_key(seed, catalog.LUMINOSITY_STAGE)
        cells = catalog.luminosity_cells(np.asarray(self.lf["L"]), np.asarray(self.lf["phi"]),
                                         self.lf["Lmin"], self.lf["Lmax"])
        return catalog.draw_luminosity(key, n_gal, *cells) * self.lf["unit"]

    def run_from_catalog(self, position, luminosity=None, noise_mesh=None, seed=None, velocity=None):
        """All steps for galaxies at `position` (N, 3), moving with `velocity`
        (N, 3; needed with RSD only). The luminosities (erg/s) and the noise
        mesh are drawn with `seed` unless given, and so are the detections
        with a detection probability. A given `noise_mesh` is an input and so
        in self.unit, like sigma_noise; the noise_mesh that is returned is in
        units of mean_intensity, so multiply a returned one by its
        mean_intensity before giving it here again (nothing can tell the two
        apart; see docs/outputs.md).
        Returns a dictionary: the catalog() columns, as numpy arrays of N
        rows (the steps run on the padded catalog, see padded), and, as JAX
        arrays, intensity_mesh (smoothed, without noise) and noise_mesh (0
        without noise), both in units of mean_intensity, n_gal_mesh
        ((h/Mpc)^3), mean_intensity (self.unit; see I_mean), k and
        <tracer>_P0, _P2 (in the units of simulate's). simple_jax.files
        saves it in SIMPLE's file format. LognormalIntensityMock.run() does
        the same with SIMPLE's step methods (simple_interface)."""
        if seed is None and (luminosity is None or noise_mesh is None and self.sigma_noise is not None
                             or self.p_table is not None):
            raise ValueError("run_from_catalog needs a seed to draw the luminosities, the noise or the detections")
        if self.RSD and velocity is None:
            raise ValueError("run_from_catalog needs the velocities with RSD")
        N = len(position)
        cat = self.padded({"Position": position, "Velocity": velocity, "luminosity": luminosity},
                          ["Position", "Velocity", "luminosity"])
        results, maps, P = self.padded_run(cat, seed, noise_mesh)
        results = {key: np.asarray(value)[:N] for key, value in results.items()}
        return results | maps | P

    def padded_run(self, cat, seed=None, noise_mesh=None):
        """Steps 1-6 on a padded catalog `cat` (see padded): a dictionary with
        Position, "real" and, if not None, Velocity (needed with RSD only) and
        luminosity (drawn with `seed` if missing or None). The noise mesh is
        drawn with `seed` unless given (in self.unit). A pure function, so JAX can trace it
        with a traced seed (see simulate). Returns three dictionaries: the
        catalog() columns of all rows; the maps intensity_mesh, noise_mesh,
        n_gal_mesh and mean_intensity; and k and the P(k), as run_from_catalog."""
        luminosity = cat.get("luminosity")
        if luminosity is None:  # drawn for all rows: the first N are the same for any number of rows
            luminosity = self.luminosities(seed, len(cat["real"]))
        results = self.catalog(cat["Position"], jnp.asarray(luminosity, dtype=float), cat.get("Velocity"), seed)
        I, I_mean = self.intensity_map(dict(results, real=cat["real"]), self.indices(results))
        n_gal = self.galaxy_map(dict(results, real=cat["real"]), self.indices(results))
        # the noise mesh in units of I_mean (float32): drawn so, or the given
        # one (self.unit) divided by I_mean in float32
        if noise_mesh is None:
            noise_mesh = jnp.asarray(self.noise_cube(seed, I_mean), jnp.float32)
        else:
            noise_mesh = jnp.asarray(noise_mesh, jnp.float32) / I_mean.astype(jnp.float32)
        maps = dict(intensity_mesh=I, noise_mesh=noise_mesh, n_gal_mesh=n_gal, mean_intensity=I_mean)
        return results, maps, power_spectra(I, n_gal, noise_mesh, self.n_bar(), self.mask, self.box,
                                            self.kmin, self.kmax, self.nkbin, self.tracers, self.sky_R)

    def draw_catalog(self, seed, rows=None):
        """The JAX generator's catalog for seed_lognormal = seed, with a fixed
        number of rows, `rows` or by default
        lognormal_catalog.catalog_rows(N_gal): the dictionary {Position (Mpc/h),
        Velocity (km/s, with RSD; else None), real} of padded_run, whose rows
        after the N galaxies are copies of the last one, as in padded, and N.
        If N is larger than the rows, galaxies are dropped (see catalog_rows).
        A pure function of the seed, so JAX can jit it. The generator's tables
        are made on the first call (generator_grids)."""
        shape, box, inputs, N_gal = self.generator_grids()
        rows = lognormal_catalog.catalog_rows(N_gal) if rows is None else rows
        x, v, N, _ = lognormal_catalog.draw(seed, shape, box, inputs, N_gal, rows)
        last = jnp.minimum(jnp.arange(rows), N - 1)  # each row after the N galaxies: the last galaxy
        cat = {"Position": x[last], "Velocity": v[last] if self.RSD else None, "real": jnp.arange(rows) < N}
        return cat, N

    def simulate(self, seed, rows=None):
        """One mock for seed_lognormal = seed, all in JAX: the JAX generator's
        catalog (draw_catalog), then steps 1-6 (padded_run). Called op by op
        (not jitted), it gives what run_from_catalog on
        LognormalIntensityMock.run_lognormal_simulation's catalog gives for
        that seed. It is a pure function of the seed: it changes
        nothing in the instance and writes no files, so JAX can jit it and
        vmap it over many seeds (run_batch). Compiled (jax.jit, run_batch),
        a seed gave the same mock as op by op in every check (CPU, JAX
        0.12.0.1): run_batch at 64^3 (realspace_paper_small_all, seeds 1-50),
        and the generator's density field and counts under jax.jit at 311^3
        (seed 1). This holds because lognormal_field.lognormal is jitted on
        its own, so the float32 density field is rounded the same way in both;
        before, XLA rounded it differently compiled, which moved a cell's
        Poisson count by one in 3 of those 50 seeds and at 311^3, and gave
        every later galaxy another position (project files poisson-flips/).
        It is not guaranteed on other platforms or JAX versions, so
        test_jitted.py tests the compiled mocks' statistics. The catalog has `rows` rows (see
        draw_catalog). Returns a dictionary of JAX arrays (docs/outputs.md):
        intensity_mesh and noise_mesh (in units of mean_intensity; noise_mesh
        is 0 without sigma_noise), n_gal_mesh ((h/Mpc)^3), mean_intensity
        (self.unit; see I_mean), k
        (nkbin bin means, h/Mpc), <tracer>_P0 and <tracer>_P2 ((Mpc/h)^3
        times mean_intensity^2 for the intensity, mean_intensity for the
        cross and 1 for n_gal; in_physical_units multiplies them out)
        for each tracer in run_pk, and N_galaxies = N. If N is larger than
        the rows (galaxies dropped, see catalog_rows): op by op, where N is
        a number, a ValueError that says how many rows the seed needs;
        compiled (jax.jit, jax.vmap), where an error cannot depend on a
        value, every key but N_galaxies is NaN, so check N_galaxies or the
        NaN before you average such mocks (run_batch does, and runs again)."""
        cat, N = self.draw_catalog(seed, rows)
        rows = len(cat["real"])
        if not isinstance(N, jax.core.Tracer) and int(N) > rows:  # op by op: N is a number
            raise ValueError(
                f"seed {seed} draws {int(N)} galaxies, more than the {rows} rows of the padded catalog, so "
                f"galaxies would be dropped. Call simulate({seed}, rows={catalog.padded_size(int(N))}), or use "
                "run_batch, which runs again with enough rows.")
        _, maps, P = self.padded_run(cat, seed)
        results = {key: jnp.where(N <= len(cat["real"]), value, jnp.nan) for key, value in (maps | P).items()}
        return results | {"N_galaxies": N}

    def run_batch(self, seeds):
        """simulate for each seed in `seeds` in one call, with jax.vmap
        (jitted; compiled again only for a new number of seeds): a dictionary
        of simulate's results, each with a first axis of len(seeds), e.g.
        <tracer>_P0 of shape (len(seeds), nkbin) and the meshes of shape
        (len(seeds), *N_mesh) (docs/outputs.md). Being compiled, a seed's
        mock can differ from simulate's op by op (see simulate). If a
        catalog has more galaxies than the rows, the batch runs again with
        catalog.padded_size(N) rows for the largest N, which compiles once more, and
        later batches keep these rows. The compiled function is kept in self._cache.
        On a 4-core CPU, with 4 or 8 seeds per call, it took 1.3-1.4 s per
        mock at 64^3 cells and 1.4 s at 128^3, against 1.1 s and 1.5 s for
        jax.jit(simulate) one seed at a time (setup in docs/port_notes.md);
        no GPU was measured."""
        cache = self._cache
        if "batch" not in cache:  # kept, so that it compiles once per number of seeds and rows
            cache["batch"] = jax.jit(jax.vmap(self.simulate, in_axes=(0, None)), static_argnums=1)
            cache["rows"] = lognormal_catalog.catalog_rows(self.generator_grids()[3])
        results = cache["batch"](jnp.asarray(seeds), cache["rows"])
        N_max = int(np.max(results["N_galaxies"]))
        if N_max > cache["rows"]:  # galaxies dropped (see catalog_rows): again with rows for all
            cache["rows"] = catalog.padded_size(N_max)
            results = cache["batch"](jnp.asarray(seeds), cache["rows"])
        return results

    def generator_grids(self):
        """The generator's inputs that do not depend on the seed, as the tuple
        (shape, box, inputs) of lognormal_catalog.grids plus N_gal, on the
        mesh itself (N_mesh cells in box_size; __init__ has checked that its
        cells are cubic). The
        velocity factor is computed only with RSD, the only case in which the
        maps use the velocities. Made on the first call and kept in self._cache."""
        if "generator" not in self._cache:
            with jax.ensure_compile_time_eval():  # computed now, also while JAX traces simulate
                pk, f_table, aH, _ = self.generator_inputs()
                tables = gaussian_power.gaussian_power_tables(*pk, self.bias)
                self._cache["generator"] = lognormal_catalog.grids(
                    tables, self.N_mesh, self.box, f_table if self.RSD else None, aH) + (self.N_gal,)
        return self._cache["generator"]

    def multipoles(self, intensity_mesh, n_gal_mesh, noise_mesh=0.0, tracers=None):
        """Steps 4 and 6 on given meshes, such as those that
        simple_jax.files.from_file loads: k and <tracer>_P0, _P2 of each
        tracer in `tracers` (default: those in run_pk). The intensity and
        noise meshes are in units of the mean intensity, as the steps return
        them, and n_gal in (h/Mpc)^3."""
        return power_spectra(jnp.asarray(intensity_mesh, jnp.float32), n_gal_mesh,
                             jnp.asarray(noise_mesh, jnp.float32), self.n_bar(),
                             self.mask, self.box, self.kmin, self.kmax, self.nkbin,
                             self.tracers if tracers is None else tuple(tracers), self.sky_R)

    # what the steps need from the inputs: units, conversions, padding, the
    # expected number of galaxies, the generator's inputs

    def units(self):
        """The units of mean_intensity, the n_gal mesh and the catalog columns
        (see the module docstring). The intensity and noise meshes have no
        entry: they are numbers in units of mean_intensity."""
        return {"mean_intensity": self.unit,
                "n_gal_mesh": self.Mpch**-3, "Position": self.Mpch, "RSD_Position": self.Mpch,
                "Velocity": u.km / u.s, "luminosity": u.erg / u.s, "flux": FLUX_UNIT}

    def numbers(self, results):
        """The quantities of `results` as numbers in the units of self.units()."""
        unit = self.units()
        return {key: value.to_value(unit[key]) if isinstance(value, u.Quantity) else value
                for key, value in results.items()}

    def in_physical_units(self, results):
        """The results (of simulate, run_batch, run_from_catalog or
        multipoles, or some of their keys) as astropy quantities in physical
        units, in a new dictionary:
        * k in h/Mpc (1 / self.Mpch);
        * <tracer>_P0 and _P2 times I_mean^2 (intensity,
          sky_subtracted_intensity) or I_mean (cross, sky_subtracted_cross),
          in self.unit^2 (Mpc/h)^3 or self.unit (Mpc/h)^3, and those of n_gal
          in (Mpc/h)^3: the steps return them in units of the mean intensity
          I_mean = results["mean_intensity"] (see the module docstring);
        * intensity_mesh and noise_mesh times I_mean, in self.unit;
        * mean_intensity, n_gal_mesh and the catalog columns with the units of
          self.units().
        Other keys (N_galaxies, redshifts, ...) are numpy arrays. The products
        with I_mean are made in float64: I_mean^2 of an I_lambda map is about
        1e-45 (erg/s/cm^2/arcsec^2/AA)^2, below float32's smallest normal number
        1.2e-38 (see Precision in the module docstring). With a
        first axis of mocks (run_batch), each mock is multiplied by its own
        I_mean. P.to(self.unit**2 * u.Mpc**3) gives a P(k) in Mpc^3 without h.
        Values that are astropy quantities already (those of
        LognormalIntensityMock, or of an earlier call) are converted with
        their own unit and not multiplied again: a P(k) or a map to the
        physical unit above (an astropy UnitConversionError if its unit does
        not allow it), mean_intensity, k, n_gal_mesh and the catalog columns
        to the units of the steps. Raises a ValueError that names the key if
        a key needs mean_intensity and it is not in `results`, or if, with
        one mean per mock, its first axes are not those of mean_intensity."""
        unit = self.units()
        out = {}
        I_mean = results.get("mean_intensity")
        if isinstance(I_mean, u.Quantity):
            I_mean = I_mean.to_value(self.unit)
        if I_mean is not None:
            I_mean = np.asarray(I_mean, dtype=float)
        for key, value in results.items():
            is_P = key.endswith(("_P0", "_P2"))
            # the power of I_mean that the numbers are in units of
            n = 1 if key in ("intensity_mesh", "noise_mesh") else 0
            if is_P:
                n = 2 if key[:-3].endswith("intensity") else 1 if "cross" in key else 0
            # the unit of the result
            if is_P:
                target = self.unit**n * self.Mpch**3
            elif n > 0:
                target = self.unit
            else:
                target = 1 / self.Mpch if key == "k" else unit.get(key)
            if isinstance(value, u.Quantity):  # has a unit: convert, do not multiply by I_mean
                if target is not None:
                    value = value.astype(float).to(target) if n > 0 else value.to(target)
                out[key] = value
                continue
            value = np.asarray(value)
            if key == "mean_intensity":
                value = I_mean
            if n > 0 and I_mean is None:
                raise ValueError(f"{key} is in units of the mean intensity, so `results` must hold mean_intensity")
            if n > 0:  # float64; one mean per mock, along the first axes if there are any
                # (a noise_mesh without sigma_noise is the number 0 of each mock: no further axes)
                no_noise = key == "noise_mesh" and value.shape == I_mean.shape
                if not no_noise and (value.ndim <= I_mean.ndim or value.shape[:I_mean.ndim] != I_mean.shape):
                    raise ValueError(f"{key} has the shape {value.shape}; with mean_intensity of shape "
                                     f"{I_mean.shape} (one mean per mock) it must have that shape in front "
                                     "of its own axes")
                value = value.astype(float) * I_mean.reshape(I_mean.shape + (1,) * (value.ndim - I_mean.ndim))**n
            out[key] = value if target is None else value * target
        return out

    def padded(self, cat, keys):
        """The columns `keys` of the catalog `cat` of N galaxies (those that are
        in cat and not None) as numbers, each with copies of its last row
        added up to catalog.padded_size(N) rows, and the column "real": True
        for the N galaxies, False for the copies.
        Why: JAX compiles each operation again for every new number of rows;
        padded, most seeds give the same number of rows, so a new seed
        compiles nothing again. The steps work row by row, so their first N
        rows are the same as without the copies; the maps give the copies
        zero weight (selected), and the copies do not widen the redshift range
        of catalog.flux's distance table."""
        N = len(cat["Position"])
        size = catalog.padded_size(N)
        cat = {key: np.asarray(value) for key, value in self.numbers(cat).items()
               if key in keys and value is not None}
        cat = {key: np.concatenate([value, np.repeat(value[-1:], size - N, axis=0)])
               for key, value in cat.items()}
        cat["real"] = np.arange(size) < N
        return cat

    @property
    def box_volume(self):
        """The volume of the box, in (Mpc/h)^3."""
        return np.prod(self.box) * self.Mpch**3

    def lf_integral(self):
        """The integral of the luminosity function from Lmin to Lmax (on 10^5
        luminosities, as SIMPLE): the expected number density of all
        galaxies in 1/Mpc^3, the unit of the luminosity function."""
        return float(mean_intensity.integral(self.lf["Lmin"], self.lf["Lmax"], 0, self.lf, n=100000))

    @property
    def n_bar_gal(self):
        """The expected number density of all galaxies, in (h/Mpc)^3:
        lf_integral (1/Mpc^3) / h^3."""
        return self.lf_integral() / self.astropy_cosmo.h**3 * self.Mpch**-3

    @property
    def N_gal(self):
        """The expected number of galaxies, rounded down, as SIMPLE gives the
        generator: lf_integral (1/Mpc^3) times the box volume in Mpc^3,
        which is the volume in (Mpc/h)^3 / h^3."""
        return int(self.lf_integral() * (np.prod(self.box) / self.astropy_cosmo.h**3))

    @property
    def delta_redshift(self):
        """Half the redshift range dz of the box: D(z_mid + dz) - D(z_mid - dz)
        is the box length along the line of sight. For a mock with
        single_redshift whose box is not shorter than D(2 z_mid)
        (check_box_length), it is z_mid, the largest value of the table."""
        return float(catalog.redshift_along_los(0.0, self.z_mid, self.box[0], self.N_mesh[0], self.cosmo)[1])

    def generator_inputs(self):
        """The generator's inputs: the input P(k) table (k, P), the growth
        rate table (k, f), aH in km/s/(Mpc/h), and (k, P, f) computed from the
        cosmology if input_pk_filename or f_growth_filename is not given
        (else None; LognormalIntensityMock.run_lognormal_simulation saves
        them). With input_pk_filename and without n_s or lnAs, the computed
        P is NaN: only f(k) is used then, which needs neither."""
        pk_file, f_file = self.input_pk_filename, self.f_growth_filename
        computed = None
        if pk_file is None or f_file is None:
            computed = k, P, f = linear_power.compute_pk_simple(self.astropy_cosmo, self.n_s, self.lnAs, self.z_mid)
        pk = (k, P) if pk_file is None else np.loadtxt(pk_file, unpack=True)[:2]
        f_table = (k, f) if f_file is None else np.loadtxt(f_file, unpack=True)[:2]
        # aH = H(z_mid) / (1 + z_mid) of the cosmology. astropy's H is in
        # km/s/Mpc; dividing by h gives km/s/(Mpc/h), so that the generator's
        # displacements in Mpc/h become velocities in km/s. (SIMPLE's
        # 100 sqrt(Om0 (1 + z)^3 + Ode0) / (1 + z) holds for flat LambdaCDM
        # without radiation only, see docs/differences_from_simple.md,
        # "aH given to the generator".)
        H = self.astropy_cosmo.H(self.z_mid).to_value(u.km / u.s / u.Mpc)
        aH = H / self.astropy_cosmo.h / (1 + self.z_mid)
        return pk, f_table, aH, computed


@partial(jax.jit, static_argnums=(2, 3, 4, 5, 6))
def paint_and_smooth(indices, weights, N_mesh, box_size, s_par, s_perp, tophat):
    """The weights painted onto a mesh of N_mesh cells, then smoothed with
    lengths s_par and s_perp (Mpc/h) along and across the line of sight, by
    a Gaussian, or by a top-hat along it if tophat. 0 means no smoothing."""
    mesh = painting.paint(indices, weights, N_mesh)
    if s_par == 0 and s_perp == 0:  # SIMPLE smooths only if one of them is on
        return mesh
    k_par, k_perp = smoothing.wavevectors(N_mesh, box_size)
    D = (smoothing.aniso_filter if tophat else smoothing.aniso_filter_gaussian)(
        k_par, k_perp, s_par, s_perp)
    return smoothing.apply_filter(mesh, D)


@partial(jax.jit, static_argnums=(5, 6, 7, 8, 9, 10))
def power_spectra(I, n_gal, noise_I, n_bar, mask, box_size, kmin, kmax, nkbin, tracers, sky_R=None):
    """Step 6: k and P0, P2 of each tracer, from the intensity mesh I and the
    noise, both in units of the mean intensity, the n_gal mesh and n_bar per
    slice (same unit), the mask (None for none) and the sky radius sky_R
    (Mpc/h) of the sky-subtracted tracers."""
    I_mean = 1.0  # I is in units of the mean intensity
    delta_I = prepare.prepared_intensity(I, I_mean, box_size, noise_I, mask)
    delta_g = prepare.prepared_n_gal(n_gal, n_bar, mask)
    pairs = {"intensity": (delta_I, None), "n_gal": (delta_g, None), "cross": (delta_I, delta_g)}
    if sky_R is not None:  # the intensity map minus its sky background
        delta_sky = prepare.prepared_intensity(I, I_mean, box_size, noise_I, mask, sky_R)
        pairs.update(sky_subtracted_intensity=(delta_sky, None),
                     sky_subtracted_cross=(delta_sky, delta_g))
    results = {}
    for tracer in tracers:
        k, P0, P2 = power_spectrum.multipoles(*pairs[tracer], box_size, kmin, kmax, nkbin)
        results.update({"k": k, tracer + "_P0": P0, tracer + "_P2": P2})
    return results

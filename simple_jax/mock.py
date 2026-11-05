"""The JAX pipeline from a galaxy catalog to the power spectra, as SIMPLE's
LognormalIntensityMock.run (simple/simple.py) after the lognormal
catalog is made.

How to use it: LognormalIntensityMock takes SIMPLE's input dictionary, or
the name of a YAML file of it, and is used as SIMPLE's class of the same
name: run() does all steps, or the step methods (run_lognormal_simulation,
assign_*, paint_*, Pk_multipoles, ...) do them one at a time.
simulate(seed) and run_batch(seeds) run whole mocks, the lognormal
generator included, in JAX, for one seed or for many at once. Details below.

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
       target density of detected galaxies, a number) gives one S_lim for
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
       mesh, as SIMPLE's mean_intensity (use_mesh_means=True)
    5. noise (noise): the pixel noise, drawn or given
    6. power spectra (prepare, power_spectrum): the prepared maps and P0, P2
       of each tracer in run_pk, the sky-subtracted ones with the sky
       background of an angular top-hat of radius footprint_radius

LognormalIntensityMock (see run(), the step methods and SIMPLE's other
names at the end of the class) has two layers:

* the pure steps (catalog, detect, intensity_map, galaxy_map, means,
  noise_cube, padded_run, run_from_catalog, multipoles, simulate): functions
  of the inputs and the config only, which change nothing in the instance
  and return JAX arrays in the units below. The mesh steps (3 and 6) are
  jitted. simulate(seed) runs the JAX generator and all steps as one pure
  function of the seed, so that jax.vmap can run many seeds in one call
  (run_batch).
* SIMPLE's step methods (run_lognormal_simulation, assign_*,
  apply_selection_function, paint_*_mesh, get_intensity_noise_cube,
  Pk_multipoles, save_to_file, from_file, run, ...): each calls the pure
  steps and keeps the result on the instance, as SIMPLE's attributes, in CPU
  memory (numpy arrays and astropy quantities): self.cat (a dictionary of
  the catalog columns), self.intensity_mesh, self.noise_mesh, self.n_gal_mesh.
  The generator is the JAX one (simple_jax.lognormal_catalog), and the
  files are written in SIMPLE's out_dir layout (inputs/, lognormal/,
  lognormal/<rsd|realspace>/, pk/<rsd|realspace>/), all as HDF5.

JAX compiles each operation again for every new array shape, and the number
of galaxies N changes with the seed. So run_from_catalog and SIMPLE's step
methods give JAX the catalog padded to catalog.padded_size(N) rows with
copies of the last galaxy, which the maps give zero weight (padded), and keep
the first N rows of the results: those are the same as without padding, and
a new seed compiles nothing again unless its N needs a new size. The pure
steps take catalogs of any number of rows. simulate cannot wait for N, which
JAX must know before it runs: its catalog has a fixed number of rows, by
default lognormal_catalog.catalog_rows(N_gal) (a margin above N_gal that is
too small in some setups), and the maps and P(k) are NaN if N is larger;
run_batch then runs again with enough rows.

The mean intensity I(z) of a slice is the intensity that the luminosity
density rho_L(z) of the selected galaxies gives, i.e. a galaxy's painting
weight with L = rho_L and V_cell = 1 Mpc^3, as in SIMPLE's
intensity_per_luminosity_density.

It reads every input form of SIMPLE (docs/input_formats.rst and the
class docstring): the cosmology as an astropy cosmology, the name of one in
astropy.cosmology (e.g. Planck18), an ECSV file or a dict of FlatwCDM's
parameters; the luminosity function as a CSV file, a table or a Python
function; the flux limit min_flux as a number, a mesh (array or HDF5 file),
an ECSV table of z or a function of z; limit_ngal as a number, an ECSV table
of z or a function of z; sigma_noise as one quantity, a mesh (a quantity
array or HDF5 file), an ECSV table of z or a function of z; N_mesh or voxel_length; and
SIMPLE's defaults for kmin, kmax and nkbin (or the deprecated dk). The
functions and tables are turned into the forms the JAX steps use, once, in
__init__:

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
SIMPLE's limit_ngal(z). verbose is accepted, but simple-jax prints nothing.

Precision: the meshes, their Fourier transforms, the positions and
velocities and P(k) on the grid are float32; the other catalog columns, the
tables, the means and the binned k, P0 and P2 are float64. jax_enable_x64
stays on (set by every module), so that the float64 parts can be computed
in JAX. float32 holds numbers down to 1.2e-38, and XLA sets smaller ones to
0 (numpy, as in SIMPLE, keeps them).
SIMPLE's I_nu unit, erg/s/cm^2/arcsec^2/Hz, puts a line intensity map at
about 1e-34, too close to that limit, so I_nu maps are in Jy/sr here
(1e-34 erg/s/cm^2/arcsec^2/Hz = 0.43 Jy/sr).

Units: positions and box in Mpc/h, k in h/Mpc, P(k) in (Mpc/h)^3,
velocities in km/s, luminosities in erg/s, fluxes in erg/s/cm^2, n_gal in
1/Mpc^3, and the intensity (and the noise) in self.unit:
erg/s/cm^2/arcsec^2/AA (I_UNIT) for I_lambda, Jy/sr (I_NU_UNIT; SIMPLE:
erg/s/cm^2/arcsec^2/Hz) for I_nu, or uK for T_b. A noise sigma needs a
unit, as in SIMPLE (a quantity, or a file or function with a unit; a plain
number raises astropy's UnitConversionError); it is converted to self.unit,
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

from simple_jax import (catalog, cosmology, gaussian_power, linear_power, lognormal_catalog,
                        mean_intensity, noise, painting, power_spectrum, prepare, selection,
                        smoothing, tools)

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


def evaluate(value, cosmo):
    """A config entry written as Python, like '1215.67 * u.angstrom' or
    'np.array([512, 512, 512]) * u.Mpc / cosmo.h', or as a quantity, like
    '9 arcmin', evaluated as SIMPLE does. Other values, and strings that are
    neither (file names), are returned unchanged."""
    if not isinstance(value, str):
        return value
    try:
        return eval(value, {"np": np, "u": u, "const": const, "cosmo": cosmo})
    except Exception:
        try:
            return u.Quantity(value)
        except Exception:
            return value


def simple_input(key, default=None):
    """A property that gives the input `key` as given (evaluated), or
    `default` if it is not given: for SIMPLE's attributes of that name."""
    return property(lambda self: self.input_dict.get(key, default))


def values_of_z(function, z, unit):
    """The numbers in `unit` of a function of the redshift that returns
    quantities, at the redshifts z, calling it once per redshift."""
    return np.array([u.Quantity(function(float(z_i))).to_value(unit) for z_i in np.asarray(z)])


def table_of_z(filename, column):
    """The column of an ECSV table of z (column "redshift") as a function of
    z that returns quantities, as SIMPLE reads it: interpolated linearly and
    constant beyond the table's ends (the table sorted by z, see the min_flux
    table in __init__)."""
    table = Table.read(filename, format="ascii.ecsv")
    order = np.argsort(table["redshift"])
    z_table, values = table["redshift"].data[order], table[column].quantity[order]
    return lambda z: np.interp(z, z_table, values.value) * values.unit


def input_file(key):
    """A property that gives the file name given for the input `key` (None
    if it is not a file name): for SIMPLE's attributes <key>_file."""
    def file_name(self):
        value = self.input_dict.get(key)
        return value if isinstance(value, str) else None
    return property(file_name)


class LognormalIntensityMock:
    """SIMPLE's LognormalIntensityMock run with the JAX pipeline, made from
    SIMPLE's input dictionary or the name of a YAML file of it (see the module
    docstring)."""

    def __init__(self, input_dict):
        if isinstance(input_dict, str):  # the name of a YAML file, as in SIMPLE
            input_dict = tools.yaml_file_to_dictionary(input_dict)
        d = dict(input_dict)

        # SIMPLE's defaults for the output files and the seed, all kept in the inputs so
        # that save_to_file writes them (the file names as given, never evaluated as a
        # unit); the seed is drawn as in SIMPLE if not given
        self.out_dir = d.get("out_dir", "./data")
        self.outfile_prefix = d.get("outfile_prefix", "example")
        self.seed_lognormal = d.get("seed_lognormal")
        if self.seed_lognormal is None:
            self.seed_lognormal = np.random.randint(2**32 - 1)
        d["seed_lognormal"] = self.seed_lognormal

        # cosmology: an astropy cosmology, the name of one in astropy.cosmology
        # (e.g. Planck18), an ECSV file of one, or a dict of FlatwCDM's parameters
        astropy_cosmo = d["cosmology"]
        if isinstance(astropy_cosmo, dict):
            astropy_cosmo = FlatwCDM(**astropy_cosmo)
        elif isinstance(astropy_cosmo, str) and astropy_cosmo in realizations.available:
            astropy_cosmo = getattr(realizations, astropy_cosmo)
        elif isinstance(astropy_cosmo, str):
            astropy_cosmo = Cosmology.read(astropy_cosmo, format="ascii.ecsv")
        self.astropy_cosmo, self.cosmo = astropy_cosmo, cosmology.from_astropy(astropy_cosmo)
        d = {key: evaluate(value, astropy_cosmo) for key, value in d.items()}
        d.update(out_dir=self.out_dir, outfile_prefix=self.outfile_prefix)  # as given, not evaluated
        self.input_dict = d  # the evaluated inputs, which simple_jax.files saves
        # Mpc/h as a unit: in a recent astropy u.Mpc / h is a quantity in Mpc, and
        # u.Unit makes it a unit, so that positions in Mpc/h keep their values
        self.Mpch = Mpch = u.Unit(u.Mpc / astropy_cosmo.h)

        # the generator's inputs: the input P(k) and growth rate f(k) files (None: computed
        # from the cosmology with n_s and lnAs, see run_lognormal_simulation) and the bias
        self.input_pk_filename = d.get("input_pk_filename")
        self.f_growth_filename = d.get("f_growth_filename")
        self.n_s, self.lnAs, self.bias = d.get("n_s"), d.get("lnAs"), d.get("bias")

        # the box: z_mid, side lengths in Mpc/h (self.box as numbers, self.box_size as a
        # quantity, as in SIMPLE), cells, mask
        self.z_mid = self.redshift = float(d["redshift"])
        self.single_redshift = bool(d.get("single_redshift"))
        self.RSD = bool(d.get("RSD"))  # redshift-space distortions along x
        self.space = "rsd" if self.RSD else "realspace"  # the output subfolder
        self.box = tuple(float(b) for b in u.Quantity(d["box_size"]).to_value(Mpch))
        self.box_size = self.box * Mpch
        if d.get("N_mesh") is not None:
            N_mesh = d["N_mesh"]
        elif d.get("voxel_length") is not None:  # cells per side rounded down, as SIMPLE
            N_mesh = (self.box_size / u.Quantity(d["voxel_length"])).to_value(1).astype(int)
        else:
            raise ValueError("You must give either 'N_mesh' or 'voxel_length' as input.")
        self.N_mesh = tuple(int(n) for n in N_mesh)
        self.V_cell = float(painting.cell_volume(self.N_mesh, self.box, astropy_cosmo.h))
        self.mask = d.get("obs_mask")  # None, an array, or an HDF5 file with the array "mask"
        if isinstance(self.mask, str):
            with h5py.File(self.mask, "r") as f:
                self.mask = f["mask"][:]
        if self.mask is not None:
            if np.shape(self.mask) != self.N_mesh:  # as SIMPLE asserts
                raise ValueError(f"obs_mask has shape {self.mask.shape}, not N_mesh = {self.N_mesh}")

        # luminosity function: table of L (in luminosity_unit) and dn/dL in Mpc^-3 per unit,
        # from a CSV file, as an astropy Table, or a function of L tabulated (N_LF)
        self.luminosity_unit = L_unit = u.Quantity(d["luminosity_unit"])
        self.Lmin = d["Lmin"]
        self.Lmax = u.Quantity(d.get("Lmax", np.inf * L_unit))
        Lmin, Lmax = self.Lmin.to_value(L_unit), self.Lmax.to_value(L_unit)
        table = d["luminosity_function"]
        if isinstance(table, str):
            table = Table.read(table, format="csv")
        elif callable(table):  # on Lmin to Lmax (1e10 Lmin if Lmax is inf, as SIMPLE)
            L = np.logspace(np.log10(Lmin), np.log10(Lmax if np.isfinite(Lmax) else 1e10 * Lmin), N_LF)
            # zeros (a cut, or an underflow) become the smallest float, so that the
            # table falls to ~0 there: luminosity_function_table drops zero rows,
            # and the log-log interpolation would carry the last slope past them
            table = {"L": L, "dn/dL": np.maximum(np.asarray(table(L), dtype=float), np.finfo(float).tiny)}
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
        if np.size(min_flux) > 1:
            self.S_lim_mesh = u.Quantity(min_flux).to_value(FLUX_UNIT)
            if self.S_lim_mesh.shape != self.N_mesh:  # as SIMPLE asserts
                raise ValueError(f"min_flux has shape {self.S_lim_mesh.shape}, not N_mesh = {self.N_mesh}")
        elif isinstance(min_flux, str):
            table = Table.read(min_flux, format="ascii.ecsv")
            order = np.argsort(table["redshift"])
            self.S_lim_table = (table["redshift"].data[order],
                                table["min_flux"].quantity[order].to_value(FLUX_UNIT))
        elif callable(min_flux):  # on the redshifts of SIMPLE's limit_ngal table, but N_Z of them
            z = np.linspace(self.z_mid - self.delta_redshift - 0.01, self.z_mid + self.delta_redshift + 0.1, N_Z)
            self.S_lim_table = (z, values_of_z(min_flux, z, FLUX_UNIT))
        elif min_flux is not None:
            self.S_lim = float(u.Quantity(min_flux).to_value(FLUX_UNIT))
        elif isinstance(d.get("limit_ngal"), str) or callable(d.get("limit_ngal")):
            # a target density of z: SIMPLE's table of S_lim(z) (SIMPLE uses min_flux if both are given)
            n_lim = d["limit_ngal"]
            if isinstance(n_lim, str):
                n_lim = table_of_z(n_lim, "limit_ngal")
            self.S_lim_table = tuple(np.asarray(a) for a in selection.flux_limit_table_for_density(
                lambda z: jnp.asarray(values_of_z(n_lim, z, u.Mpc**-3)),
                self.z_mid, self.delta_redshift, self.lf, self.cosmo))
            if not np.all(np.isfinite(self.S_lim_table[1])):  # NaN outside [0, n(>Lmin)], SIMPLE raises above
                raise ValueError("limit_ngal(z) is outside [0, n(>Lmin)] on the box's redshifts")
        elif d.get("limit_ngal") is not None:  # a number
            n_lim = u.Quantity(d["limit_ngal"]).to_value(u.Mpc**-3)
            self.S_lim = float(selection.flux_limit_for_mean_density(n_lim, self.slice_redshifts(),
                                                                     self.lf, self.cosmo))
            if not np.isfinite(self.S_lim):  # NaN outside [0, n(>Lmin)]; SIMPLE raises above n(>Lmin)
                raise ValueError(f"limit_ngal = {n_lim} Mpc^-3 is outside [0, n(>Lmin)]")
        self.galaxy_selection = d["galaxy_selection"]

        # detection probability p(r) of a galaxy with flux r S_lim, used only
        # with a mesh (as in SIMPLE): the CSV table, sorted by r, and its
        # thresholds r_g with weights w_g for the expected means
        self.p_table, self.thresholds = None, (jnp.ones(1), jnp.ones(1))
        if d.get("selection_function") is not None and self.S_lim_mesh is not None:
            table = Table.read(d["selection_function"], format="csv")
            order = np.argsort(table["flux_ratio"])
            self.p_table = (table["flux_ratio"].data[order], table["p"].data[order])
            self.thresholds = mean_intensity.detection_thresholds(*self.p_table)

        # the line, by its rest wavelength lambda_0 (AA) or, if that is not
        # given, its rest frequency nu_0 (Hz), and the map: I_lambda (lambda_0
        # given), I_nu (nu_0 given) or T_b (nu_0 = c / lambda_0 if lambda_0 is given)
        self.lambda_0, self.nu_0 = None, None
        if d.get("lambda_restframe") is not None:
            self.lambda_0 = d["lambda_restframe"].to_value(u.AA)
            nu_0 = (const.c / d["lambda_restframe"]).to_value(u.Hz)
        else:
            self.nu_0 = nu_0 = d["nu_restframe"].to_value(u.Hz)
        self.brightness_temperature = bool(d.get("brightness_temperature"))
        if self.brightness_temperature:
            self.nu_0, self.unit = nu_0, u.uK
        else:
            self.unit = I_UNIT if self.lambda_0 is not None else I_NU_UNIT

        # smoothing lengths in Mpc/h (0: no smoothing), the LOS width from
        # dlambda if the line is given by lambda_0, else from dnu
        H_z = float(cosmology.hubble(self.z_mid, self.cosmo)) / astropy_cosmo.h  # km/s/(Mpc/h)
        D = float(cosmology.comoving_distance(self.z_mid, self.cosmo)) * astropy_cosmo.h  # Mpc/h
        self.s_par, self.s_perp = 0.0, 0.0
        if d.get("do_spectral_smooth") and self.lambda_0 is not None:
            self.s_par = float(smoothing.sigma_par_wavelength(
                d["dlambda"].to_value(u.AA), self.lambda_0, H_z))
        elif d.get("do_spectral_smooth"):
            self.s_par = float(smoothing.sigma_par_frequency(
                d["dnu"].to_value(u.Hz), nu_0, self.z_mid, H_z))
        if d.get("do_angular_smooth"):
            D_A = D / (1 + self.z_mid)  # angular diameter distance (flat universe)
            self.s_perp = float(smoothing.sigma_perp(d["sigma_beam"].to_value(u.rad), self.z_mid, D_A))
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
            sigma = np.broadcast_to(values_of_z(sigma, self.slice_redshifts(), self.unit)[:, None, None],
                                    self.N_mesh)
        elif sigma is not None:
            sigma = u.Quantity(sigma).to_value(self.unit)
        self.sigma_noise = sigma

        # power spectra: tracers and nkbin k bins from kmin to kmax (h/Mpc;
        # SIMPLE's defaults if not given); the sky radius R (Mpc/h) of the
        # footprint, if a tracer is sky-subtracted or footprint_radius is
        # given (for Pk_multipoles of a tracer not in run_pk)
        self.tracers = tuple(t for t in TRACERS if d.get("run_pk", {}).get(t))
        self.sky_R = None
        sky = any(t.startswith("sky_subtracted") for t in self.tracers)
        if sky or d.get("footprint_radius") is not None:
            self.sky_R = float(prepare.sky_radius(
                self.z_mid, d["footprint_radius"].to_value(u.rad), self.cosmo))
        defaults = {"kmin": 0.0, "kmax": np.pi * min(self.N_mesh) / max(self.box)}  # as SIMPLE
        self.kmin, self.kmax = [u.Quantity(d[key] if d.get(key) is not None else defaults[key],
                                           1 / Mpch).to_value(1 / Mpch) for key in ("kmin", "kmax")]
        if d.get("nkbin") is not None:
            self.nkbin = int(d["nkbin"])
        elif d.get("dk") is not None:  # deprecated, as SIMPLE: the old number of bins
            dk = u.Quantity(d["dk"], 1 / Mpch).to_value(1 / Mpch)
            self.nkbin = int(np.floor((self.kmax - self.kmin) / dk)) - 1
            warnings.warn(f"dk is deprecated, use nkbin. Using nkbin = floor((kmax - kmin) / dk) - 1 "
                          f"= {self.nkbin}.", FutureWarning)
        else:  # bins as wide as the fundamental mode 2 pi / (shortest side), as SIMPLE
            self.nkbin = int(np.round((self.kmax - self.kmin) / (2 * np.pi / min(self.box))))

        # the results of SIMPLE's step methods, kept on the instance (see the module docstring)
        self.cat, self.intensity_mesh, self.noise_mesh, self.n_gal_mesh = {}, None, None, None
        self.matter_mesh, self.velocity_mesh = None, None  # the generator's grids, on request
        self._generator, self._batch, self._rows = None, None, None  # kept by generator_grids and run_batch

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

    def intensity(self, L, z, V_cell):
        """The map's weight (in self.unit) of galaxies with luminosity L (erg/s)
        at redshift z in a cell of V_cell (Mpc^3), see painting."""
        if self.brightness_temperature:
            return painting.brightness_temperature(L, z, self.nu_0, V_cell, self.cosmo)
        if self.lambda_0 is not None:
            return painting.intensity_lambda(L, z, self.lambda_0, V_cell, self.cosmo)
        # painting.intensity_nu is in SIMPLE's unit (about 1e-34 for a line), converted to Jy/sr
        return painting.intensity_nu(L, z, self.nu_0, V_cell, self.cosmo) * float(SIMPLE_I_NU_UNIT.to(I_NU_UNIT))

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
        """Step 3: the smoothed intensity mesh (self.unit) of the catalog's
        galaxies in the intensity map, painted in the cells `indices`."""
        I = self.intensity(cat["luminosity"], cat["cosmo_redshift"], self.V_cell)
        return paint_and_smooth(indices, self.selected(cat, "intensity") * I,
                                self.N_mesh, self.box, self.s_par, self.s_perp, self.tophat)

    def galaxy_map(self, cat, indices):
        """Step 3: the n_gal mesh (1/Mpc^3) of the catalog's galaxies in the
        galaxy map, painted in the cells `indices`."""
        return painting.paint(indices, self.selected(cat, "n_gal") / self.V_cell, self.N_mesh)

    def means(self, I):
        """Step 4: I_mean (self.unit) and n_bar (1/Mpc^3, one per slice).
        I_mean is the mean over the slices of the expected intensity, or, with
        a min_flux mesh, the mean of the intensity mesh I. n_bar is the
        expected number density of the galaxy map's galaxies in each slice."""
        z = self.slice_redshifts()
        if self.S_lim_mesh is not None:
            return jnp.mean(I, dtype=jnp.float64), self.mesh_n_bar(z)  # summed in float64
        S_lim = self.flux_limit(z)
        rho_L = mean_intensity.luminosity_density(z, self.galaxy_selection["intensity"],
                                                  self.lf, self.cosmo, S_lim)  # erg/s/Mpc^3
        I = self.intensity(rho_L, z, 1.0)  # the intensity of rho_L in 1 Mpc^3
        n_bar = mean_intensity.mean_per_redshift(z, "n_gal", self.galaxy_selection["n_gal"],
                                                 self.lf, self.cosmo, S_lim)
        return jnp.mean(I), n_bar

    def mesh_n_bar(self, z):
        """The expected n_bar (1/Mpc^3) of each slice, at the slice redshifts z,
        for the min_flux mesh and p(r): the mean over the slice's cells (one
        cell if they are all the same, which gives the same and is faster)."""
        S_lim = self.S_lim_mesh
        if np.all(S_lim == S_lim[:, :1, :1]):
            S_lim = S_lim[:, :1, :1]
        return mean_intensity.mesh_mean_per_slice(z, S_lim, "n_gal", self.galaxy_selection["n_gal"],
                                                  self.lf, self.cosmo, *self.thresholds)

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
        mesh (self.unit) are drawn with `seed` unless given, and so are the
        detections with a detection probability.
        Returns a dictionary: the catalog() columns, as numpy arrays of N
        rows (the steps run on the padded catalog, see padded), and, as JAX
        arrays, intensity_mesh (self.unit, smoothed, without noise),
        noise_mesh (self.unit; 0 without noise), n_gal_mesh (1/Mpc^3),
        mean_intensity (self.unit), k and <tracer>_P0, _P2. simple_jax.files
        saves it in SIMPLE's file format. run() does the same with SIMPLE's
        step methods."""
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
        drawn with `seed` unless given. A pure function, so JAX can trace it
        with a traced seed (see simulate). Returns three dictionaries: the
        catalog() columns of all rows; the maps intensity_mesh, noise_mesh,
        n_gal_mesh and mean_intensity; and k and the P(k), as run_from_catalog."""
        luminosity = cat.get("luminosity")
        if luminosity is None:  # drawn for all rows: the first N are the same for any number of rows
            luminosity = self.luminosities(seed, len(cat["real"]))
        results = self.catalog(cat["Position"], jnp.asarray(luminosity, dtype=float), cat.get("Velocity"), seed)
        I = self.intensity_map(dict(results, real=cat["real"]), self.indices(results))
        n_gal = self.galaxy_map(dict(results, real=cat["real"]), self.indices(results))
        I_mean, n_bar = self.means(I)
        # the noise mesh in self.unit (float32); power_spectra gets it divided by
        # I_mean in float32, as in multipoles(), so that multipoles() on the
        # returned meshes gives the same P(k)
        I_mean32 = I_mean.astype(jnp.float32)
        noise_mesh = (self.noise_cube(seed, I_mean) * I_mean32 if noise_mesh is None
                      else jnp.asarray(noise_mesh, jnp.float32))
        maps = dict(intensity_mesh=I, noise_mesh=noise_mesh, n_gal_mesh=n_gal, mean_intensity=I_mean)
        return results, maps, power_spectra(I, n_gal, noise_mesh / I_mean32, I_mean, n_bar, self.mask,
                                            self.box, self.kmin, self.kmax, self.nkbin, self.tracers, self.sky_R)

    def simulate(self, seed, rows=None):
        """One mock for seed_lognormal = seed, all in JAX: the JAX generator's
        catalog, then steps 1-6 (padded_run). It gives what run(), or
        run_from_catalog on run_lognormal_simulation's catalog, gives for that
        seed. It is a pure function of the seed: it changes nothing in the
        instance and writes no files, so JAX can jit it and vmap it over many
        seeds (run_batch). The catalog has a fixed number of rows, `rows` or
        by default lognormal_catalog.catalog_rows(N_gal); the rows after its N
        galaxies are copies of the last one, as in padded. Returns, as JAX
        arrays, the maps and P(k) as run_from_catalog does (no catalog
        columns) and N_galaxies = N. If N is larger than the rows (galaxies
        dropped, see catalog_rows), the maps and P(k) are NaN. The generator's
        tables are made on the first call (generator_grids)."""
        shape, box, inputs, N_gal = self.generator_grids()
        rows = lognormal_catalog.catalog_rows(N_gal) if rows is None else rows
        x, v, N, _ = lognormal_catalog.draw(seed, shape, box, inputs, N_gal, rows)
        last = jnp.minimum(jnp.arange(rows), N - 1)  # each row after the N galaxies: the last galaxy
        cat = {"Position": x[last], "Velocity": v[last] if self.RSD else None, "real": jnp.arange(rows) < N}
        _, maps, P = self.padded_run(cat, seed)
        results = {key: jnp.where(N <= rows, value, jnp.nan) for key, value in (maps | P).items()}
        return results | {"N_galaxies": N}

    def run_batch(self, seeds):
        """simulate for each seed in `seeds` in one call, with jax.vmap
        (jitted; compiled again only for a new number of seeds): a dictionary
        of simulate's results, each with a first axis of len(seeds). If a
        catalog has more galaxies than the rows, the batch runs again with
        catalog.padded_size(N) rows for the largest N, which compiles once more, and
        later batches keep these rows. The compiled function is kept on the
        instance and holds the settings of the first call: a later change of
        an attribute (RSD, noise, mask, k bins, smoothing, the generator's
        inputs, ...) is ignored, so make a new instance for new settings.
        On a 4-core CPU, with 4 or 8 seeds per call, it took 1.3-1.4 s per
        mock at 64^3 cells and 1.4 s at 128^3, against 1.1 s and 1.5 s for
        jax.jit(simulate) one seed at a time (setup in docs/port_notes.md);
        no GPU was measured."""
        if self._batch is None:  # kept, so that it compiles once per number of seeds and rows
            self._batch = jax.jit(jax.vmap(self.simulate, in_axes=(0, None)), static_argnums=1)
            self._rows = lognormal_catalog.catalog_rows(self.generator_grids()[3])
        results = self._batch(jnp.asarray(seeds), self._rows)
        N_max = int(np.max(results["N_galaxies"]))
        if N_max > self._rows:  # galaxies dropped (see catalog_rows): again with rows for all
            self._rows = catalog.padded_size(N_max)
            results = self._batch(jnp.asarray(seeds), self._rows)
        return results

    def generator_grids(self):
        """The generator's inputs that do not depend on the seed, as the tuple
        (shape, box, inputs) of lognormal_catalog.grids plus N_gal. The
        velocity factor is computed only with RSD, the only case in which the
        maps use the velocities. Made on the first call and kept, so a later
        change of the generator's inputs is ignored."""
        if self._generator is None:
            with jax.ensure_compile_time_eval():  # computed now, also while JAX traces simulate
                pk, f_table, aH, _ = self.generator_inputs()
                tables = gaussian_power.gaussian_power_tables(*pk, self.bias)
                self._generator = lognormal_catalog.grids(tables, list(self.box), max(self.N_mesh),
                                                          f_table if self.RSD else None, aH) + (self.N_gal,)
        return self._generator

    def multipoles(self, intensity_mesh, n_gal_mesh, noise_mesh=0.0, tracers=None):
        """Steps 4 and 6 on given meshes, such as those that
        simple_jax.files.from_file loads: k and <tracer>_P0, _P2 of each
        tracer in `tracers` (default: those in run_pk). The intensity and
        noise meshes are in self.unit, n_gal in 1/Mpc^3."""
        I = jnp.asarray(intensity_mesh, jnp.float32)
        I_mean, n_bar = self.means(I)
        noise_I = jnp.asarray(noise_mesh, jnp.float32) / I_mean.astype(jnp.float32)
        return power_spectra(I, n_gal_mesh, noise_I, I_mean, n_bar,
                             self.mask, self.box, self.kmin, self.kmax, self.nkbin,
                             self.tracers if tracers is None else tuple(tracers), self.sky_R)


    # SIMPLE's interface: each step method calls the pure steps above and keeps
    # its result on the instance, in CPU memory, as SIMPLE's attributes

    def units(self):
        """The units of the meshes and catalog columns (see the module docstring)."""
        return {"intensity_mesh": self.unit, "noise_mesh": self.unit, "mean_intensity": self.unit,
                "n_gal_mesh": u.Mpc**-3, "Position": self.Mpch, "RSD_Position": self.Mpch,
                "Velocity": u.km / u.s, "luminosity": u.erg / u.s, "flux": FLUX_UNIT}

    def numbers(self, results):
        """The quantities of `results` as numbers in the units of self.units()."""
        unit = self.units()
        return {key: value.to_value(unit[key]) if isinstance(value, u.Quantity) else value
                for key, value in results.items()}

    def quantities(self, results):
        """The (JAX) arrays of `results` as numpy arrays, with the units of self.units()."""
        unit = self.units()
        return {key: np.asarray(value) * unit[key] if key in unit else np.asarray(value)
                for key, value in results.items()}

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

    def unpadded(self, results):
        """The first N rows of the arrays of `results` (N galaxies in self.cat), as quantities()."""
        N = len(self.cat["Position"])
        return self.quantities({key: np.asarray(value)[:N] for key, value in results.items()})

    def meshes(self, tracers):
        """The intensity, n_gal and noise meshes as numbers, for the P(k) of
        `tracers`: zeros for a mesh that none of them needs (and for no noise);
        an error if one of them needs a mesh that was not painted."""
        for mesh, needed, paint in [(self.intensity_mesh, any(t != "n_gal" for t in tracers),
                                     "paint_intensity_mesh"),
                                    (self.n_gal_mesh, any(t in GALAXY_TRACERS for t in tracers),
                                     "paint_galaxy_mesh")]:
            if needed and mesh is None:
                raise ValueError(f"the P(k) of {', '.join(tracers)} need {paint}() first")
        return [np.zeros(self.N_mesh) if mesh is None else mesh.to_value(unit) for mesh, unit in
                [(self.intensity_mesh, self.unit), (self.n_gal_mesh, u.Mpc**-3),
                 (self.noise_mesh, self.unit)]]

    @property
    def box_volume(self):
        """The volume of the box, in Mpc^3."""
        return np.prod(self.box) / self.astropy_cosmo.h**3 * u.Mpc**3

    @property
    def n_bar_gal(self):
        """The expected number density of all galaxies, the integral of the
        luminosity function from Lmin to Lmax (on 10^5 luminosities, as SIMPLE)."""
        return float(mean_intensity.integral(self.lf["Lmin"], self.lf["Lmax"], 0, self.lf,
                                             n=100000)) * u.Mpc**-3

    @property
    def N_gal(self):
        """The expected number of galaxies n_bar_gal V, rounded down, as SIMPLE gives the generator."""
        return int((self.n_bar_gal * self.box_volume).to_value(1))

    @property
    def N_gal_detected(self):
        """The number of detected galaxies in the catalog."""
        return int(np.sum(self.cat["detected"]))

    @property
    def mean_intensity(self):
        """The mean intensity I_mean of the maps (step 4), a quantity in self.unit."""
        I = 0.0 if self.intensity_mesh is None else self.intensity_mesh.to_value(self.unit)
        return float(self.means(jnp.asarray(I, jnp.float32))[0]) * self.unit

    def run_lognormal_simulation(self, output_velocity=False, output_matter=False):
        """Make the lognormal catalog with the JAX generator for seed_lognormal,
        with N_gal galaxies expected, and keep it in
        self.cat = {Position (Mpc/h), Velocity (km/s)}. The velocities are
        computed in every run, as SIMPLE's lognormal_galaxies does, though only
        RSD uses them.

        Without input_pk_filename or f_growth_filename, P(k) and f(k) are
        computed from the cosmology with n_s and lnAs (simple_jax.linear_power;
        A_s at 0.05/Mpc, not SIMPLE's 0.002/Mpc) and saved to
        out_dir/inputs/<outfile_prefix>_pk.h5.

        As lognormal_galaxies does for SIMPLE, it writes the generator's tables
        to out_dir/inputs/ (<outfile_prefix>_Rh_xi.h5, _pkG.h5 and _mpkG.h5;
        the galaxies' P_G is also kept in self.pkG). On request it also keeps
        and writes two fields on the generator's grid (cubic cells, max(N_mesh)
        along the longest side):
        * output_matter: the lognormal matter density delta_m, in
          self.matter_mesh and in
          out_dir/lognormal/<outfile_prefix>_density_lognormal_rlz0.h5;
        * output_velocity: the velocity field, of shape (n_0, n_1, n_2, 3) in
          km/s, in self.velocity_mesh and in
          out_dir/lognormal/<outfile_prefix>_velocity_lognormal_rlz0.h5.
        The file names are SIMPLE's, the files HDF5 (see
        simple_jax.files.save_datasets)."""
        from simple_jax import files  # here, since files imports this module

        pk, f_table, aH, computed = self.generator_inputs()
        if computed is not None:
            linear_power.save_tables(self.output_filename("inputs", "_pk.h5"), *computed)
        # the Gaussian tables, written as lognormal_galaxies writes them (h is astropy's littleh)
        (r, xi), self.pkG, mpkG = tables = gaussian_power.gaussian_power_tables(*pk, self.bias)
        files.save_datasets(self.output_filename("inputs", "_Rh_xi.h5"),
                            {"r": (r, "Mpc / littleh"), "xi": (xi, "")})
        for ending, (k_G, P_G) in [("_pkG.h5", self.pkG), ("_mpkG.h5", mpkG)]:
            files.save_datasets(self.output_filename("inputs", ending),
                                {"k": (k_G, "littleh / Mpc"), "P_G": (P_G, "Mpc3 / littleh3")})
        # the catalog, and the matter density and velocity grids only on request
        # (each grid is as large as one or three meshes). L_box in their files is
        # the generator's box D n_i, which can be larger than box_size (see
        # simple_jax.lognormal_field.grid); lognormal_galaxies writes the input lengths
        box, x, v, grids = lognormal_catalog.from_tables(tables, list(self.box), max(self.N_mesh),
                                                         self.N_gal, self.seed_lognormal, f_table, aH)
        self.cat = self.quantities({"Position": x, "Velocity": v})
        self.matter_mesh, self.velocity_mesh = None, None
        if output_matter:
            self.matter_mesh = np.asarray(grids["matter"])
            files.save_datasets(self.output_filename("lognormal", "_density_lognormal_rlz0.h5"),
                                {"L_box": (box, "Mpc / littleh"), "matter_mesh": (self.matter_mesh, "")})
        if output_velocity:
            self.velocity_mesh = np.asarray(grids["velocity"]) * u.km / u.s
            files.save_datasets(self.output_filename("lognormal", "_velocity_lognormal_rlz0.h5"),
                                {"L_box": (box, "Mpc / littleh"),
                                 "velocity_mesh": (self.velocity_mesh.value, "km / s")})

    def generator_inputs(self):
        """The generator's inputs: the input P(k) table (k, P), the growth
        rate table (k, f), aH in km/s/(Mpc/h), and (k, P, f) computed from the
        cosmology if input_pk_filename or f_growth_filename is not given
        (else None; see run_lognormal_simulation)."""
        pk_file, f_file = self.input_pk_filename, self.f_growth_filename
        computed = None
        if pk_file is None or f_file is None:
            computed = k, P, f = linear_power.compute_pk_simple(self.astropy_cosmo, self.n_s, self.lnAs, self.z_mid)
        pk = (k, P) if pk_file is None else np.loadtxt(pk_file, unpack=True)[:2]
        f_table = (k, f) if f_file is None else np.loadtxt(f_file, unpack=True)[:2]
        # aH in km/s/(Mpc/h) as SIMPLE gives it to lognormal_galaxies: with
        # Om0 and Ode0 only, without radiation and massive neutrinos (see
        # docs/differences_from_simple.md, "aH given to the generator")
        z, Om0, Ode0 = self.z_mid, self.astropy_cosmo.Om0, self.astropy_cosmo.Ode0
        aH = 100 * np.sqrt(Om0 * (1 + z)**3 + Ode0) / (1 + z)
        return pk, f_table, aH, computed

    def output_filename(self, folder, ending):
        """out_dir/<folder>/<outfile_prefix><ending>, SIMPLE's file layout, with the
        folder made if needed."""
        os.makedirs(os.path.join(self.out_dir, folder), exist_ok=True)
        return os.path.join(self.out_dir, folder, self.outfile_prefix + ending)

    def assign_redshift_along_axis(self, single=False):
        """Store in self.cat each galaxy's cosmo_redshift, from its distance
        along the line of sight (z_mid if single), and, if self.cat has
        Velocity, its RSD_Position and RSD_redshift (as SIMPLE, with or without
        RSD)."""
        cat = self.padded(self.cat, ["Position", "Velocity"])
        self.cat.update(self.unpadded(self.redshifts(cat["Position"], cat.get("Velocity"), single)))

    def assign_single_redshift(self):
        """As assign_redshift_along_axis, with z_mid for every galaxy."""
        self.assign_redshift_along_axis(single=True)

    def assign_luminosity(self):
        """Draw each galaxy's luminosity from the luminosity function with
        seed_lognormal, into self.cat["luminosity"]."""
        L = self.luminosities(self.seed_lognormal, catalog.padded_size(len(self.cat["Position"])))
        self.cat.update(self.unpadded({"luminosity": L}))  # the first N, as for N rows

    def assign_flux(self):
        """Compute each galaxy's flux from its luminosity and cosmo_redshift,
        into self.cat["flux"]."""
        cat = self.padded(self.cat, ["luminosity", "cosmo_redshift"])
        self.cat.update(self.unpadded({"flux": catalog.flux(cat["luminosity"], cat["cosmo_redshift"],
                                                            self.cosmo)}))

    def get_galaxy_indices(self, position, indices):
        """Store the cell of each galaxy at self.cat[position] (e.g.
        "RSD_Position") in self.cat[indices] (e.g. "RSD_indices")."""
        cat = self.padded(self.cat, [position])
        self.cat.update(self.unpadded({indices: self.cells(cat[position])}))

    def apply_selection_function(self):
        """Store whether each galaxy is detected (step 2) in
        self.cat["detected"]. With a min_flux mesh this needs the cells of
        get_galaxy_indices first."""
        cat = self.padded(self.cat, ["flux", "cosmo_redshift", "realspace_indices", "RSD_indices"])
        self.cat.update(self.unpadded({"detected": self.detect(cat, self.seed_lognormal)}))

    def paint_intensity_mesh(self, position=None):
        """Paint the smoothed intensity mesh of the galaxies at
        self.cat[position] (by default RSD_Position with RSD, else Position)
        into self.intensity_mesh, and return it."""
        position = position or ("RSD_Position" if self.RSD else "Position")
        cat = self.padded(self.cat, [position, "luminosity", "cosmo_redshift", "detected"])
        self.intensity_mesh = np.asarray(self.intensity_map(cat, self.cells(cat[position]))) * self.unit
        return self.intensity_mesh

    def paint_galaxy_mesh(self, position=None):
        """Paint the n_gal mesh of the galaxies at self.cat[position] (by
        default RSD_Position with RSD, else Position) into self.n_gal_mesh,
        and return it."""
        position = position or ("RSD_Position" if self.RSD else "Position")
        cat = self.padded(self.cat, [position, "detected"])
        self.n_gal_mesh = np.asarray(self.galaxy_map(cat, self.cells(cat[position]))) * u.Mpc**-3
        return self.n_gal_mesh

    def get_intensity_noise_cube(self):
        """Draw the pixel noise with seed_lognormal into self.noise_mesh
        (nothing is done without sigma_noise)."""
        if self.sigma_noise is not None:
            I_mean = float(self.mean_intensity.to_value(self.unit))  # float keeps the noise float32
            noise_I = self.noise_cube(self.seed_lognormal, I_mean)  # in units of I_mean
            self.noise_mesh = np.asarray(noise_I) * I_mean * self.unit

    def Pk_multipoles(self, tracer="intensity", save=False):
        """k (h/Mpc), P0 and P2 ((Mpc/h)^3, of the maps divided by their mean)
        of the tracer from the meshes on the instance; with save also added to
        out_dir/pk/<rsd|realspace>/<outfile_prefix>_pk.h5."""
        P = self.multipoles(*self.meshes([tracer]), tracers=[tracer])
        if save:
            self.save_power_spectra(P)
        return tuple(np.asarray(P[key]) for key in ["k", tracer + "_P0", tracer + "_P2"])

    def save_power_spectra(self, P):
        """Add the P(k) of `P` (as multipoles returns them) to SIMPLE's file of them,
        out_dir/pk/<rsd|realspace>/<outfile_prefix>_pk.h5."""
        from simple_jax import files  # here, since files imports this module

        files.save_power_spectra(self, dict(P, mean_intensity=self.mean_intensity.to_value(self.unit)),
                                 self.output_filename(os.path.join("pk", self.space), "_pk.h5"))

    def save_to_file(self, filename, catalog_filename=None):
        """Save the inputs and the meshes in SIMPLE's file format, and the
        catalog to catalog_filename if given (see simple_jax.files)."""
        from simple_jax import files

        results = dict(self.cat, intensity_mesh=self.intensity_mesh, noise_mesh=self.noise_mesh,
                       n_gal_mesh=self.n_gal_mesh, mean_intensity=self.mean_intensity)
        files.save_to_file(self, self.numbers(results), filename, catalog_filename)

    @classmethod
    def from_file(cls, filename, catalog_filename=None):
        """The mock of a file of save_to_file or of SIMPLE's save_to_file, with
        its meshes, and its catalog from catalog_filename if given. Only load
        files you trust: text attributes are evaluated with eval, as in SIMPLE."""
        from simple_jax import files

        mock, results = files.from_file(filename, catalog_filename)
        results = mock.quantities(results)
        results.pop("mean_intensity", None)  # computed from the inputs, see mean_intensity
        mock.intensity_mesh, mock.noise_mesh, mock.n_gal_mesh = [results.pop(key, None)
                                                                 for key in files.MESHES]
        mock.cat = results
        return mock

    def save_galaxy_catalog(self, cat=None, keys=("Position", "Velocity"), filename="{}_catalog.h5",
                            galaxy_selection="detected"):
        """Save the columns `keys` of the catalog (self.cat if cat is None) of
        all, the detected or the undetected galaxies, as SIMPLE; a {} in the
        filename is filled with galaxy_selection."""
        from simple_jax import files

        cat = self.numbers(self.cat if cat is None else cat)
        files.save_galaxy_catalog(self, cat, filename.format(galaxy_selection), galaxy_selection, keys)

    def read_galaxy_catalog(self, catalog_filename):
        """The catalog columns in a file of save_galaxy_catalog or SIMPLE's, as quantities."""
        from simple_jax import files

        return self.quantities(files.read_galaxy_catalog(self, catalog_filename))

    def run(self, skip_lognormal=False, save_meshes=False, save_results=True):
        """Run all steps, as SIMPLE's run:
        * unless skip_lognormal, the lognormal catalog and the catalog steps
          (with skip_lognormal, self.cat must already hold the catalog with
          its selection);
        * the meshes that the tracers in run_pk need (with the intensity mesh,
          also the noise);
        * with save_meshes, the mock, saved to
          out_dir/lognormal/<rsd|realspace>/<outfile_prefix>_lim_instance.h5,
          and its catalog, saved to out_dir/lognormal/<outfile_prefix>_lognormal_rlz0.h5;
        * the P(k) of each tracer in run_pk, saved by save_power_spectra if
          save_results.
        Returns the P(k) as multipoles does (SIMPLE returns nothing)."""
        position = "RSD_Position" if self.RSD else "Position"
        if not skip_lognormal:
            self.run_lognormal_simulation()
            self.assign_redshift_along_axis(single=self.single_redshift)
            self.assign_luminosity()
            self.assign_flux()
            self.get_galaxy_indices("Position", "realspace_indices")
            if self.RSD:
                self.get_galaxy_indices("RSD_Position", "RSD_indices")
            self.apply_selection_function()
        if any(t != "n_gal" for t in self.tracers):  # the tracers with the intensity map
            self.paint_intensity_mesh(position)
            self.get_intensity_noise_cube()
        if any(t in GALAXY_TRACERS for t in self.tracers):
            self.paint_galaxy_mesh(position)
        if save_meshes:
            self.catalog_filename = self.output_filename("lognormal", "_lognormal_rlz0.h5")
            self.save_to_file(self.output_filename(os.path.join("lognormal", self.space), "_lim_instance.h5"),
                              self.catalog_filename)
        P = self.multipoles(*self.meshes(self.tracers))
        P = {key: np.asarray(value) for key, value in P.items()}
        if save_results:
            self.save_power_spectra(P)
        return P

    # SIMPLE's other names (simple/simple.py), kept so that scripts written for
    # SIMPLE run: each gives what SIMPLE's attribute or method of that name
    # gives, from what this class already has. Units as in SIMPLE
    # (quantities), but as numpy arrays and floats (see
    # docs/differences_from_simple.md, "SIMPLE's names")

    # the inputs as SIMPLE keeps them: as given, or SIMPLE's default (None
    # where SIMPLE sets no attribute)
    lambda_restframe = simple_input("lambda_restframe")
    dlambda = simple_input("dlambda")
    dnu = simple_input("dnu")
    sigma_beam = simple_input("sigma_beam")
    do_spectral_smooth = simple_input("do_spectral_smooth", False)
    do_angular_smooth = simple_input("do_angular_smooth", False)
    do_spectral_tophat_smooth = simple_input("do_spectral_tophat_smooth", False)
    footprint_radius = simple_input("footprint_radius")
    verbose = simple_input("verbose", True)  # accepted; simple-jax prints nothing
    min_flux_file = input_file("min_flux")
    limit_ngal_file = input_file("limit_ngal")
    sigma_noise_file = input_file("sigma_noise")
    LOS = property(lambda self: np.array([1, 0, 0]))  # the line of sight is the x axis

    @property
    def run_pk(self):
        """{tracer: whether its P(k) is computed} for all five tracers (self.tracers)."""
        return {t: t in self.tracers for t in TRACERS}

    @property
    def obs_mask(self):
        """The mask (self.mask): None or an array of shape N_mesh."""
        return self.mask

    @property
    def nu_restframe(self):
        """The rest frequency nu_0 in Hz: None for an I_lambda map (SIMPLE sets
        it to c / lambda_0 for a T_b map only once it paints the map)."""
        return None if self.nu_0 is None else self.nu_0 * u.Hz

    @property
    def nuObs_mean(self):
        """The observed frequency nu_0 / (1 + z_mid) in Hz (None for an I_lambda map)."""
        return None if self.nu_0 is None else self.nu_0 / (1 + self.z_mid) * u.Hz

    @property
    def detection_probability(self):
        """p(r), the probability to detect a galaxy of flux r S_lim, linear in
        the table and 0 below it, 1 above it; None without it or without a
        min_flux mesh (SIMPLE keeps it without a mesh too, but uses it only with one)."""
        if self.p_table is None:
            return None
        return lambda r: np.interp(r, *self.p_table, left=0.0, right=1.0)

    @property
    def min_flux(self):
        """The flux limit S_lim in erg/s/cm^2: a number, a function of z (from
        a table), a mesh of shape N_mesh, or None. With limit_ngal it is the
        S_lim of the box (SIMPLE sets it in apply_selection_function)."""
        if self.S_lim_mesh is not None:
            return self.S_lim_mesh * FLUX_UNIT
        if self.S_lim_table is not None:
            return lambda z: np.asarray(self.flux_limit(jnp.asarray(z, dtype=float))) * FLUX_UNIT
        return None if self.S_lim is None else self.S_lim * FLUX_UNIT

    @property
    def min_flux_is_mesh(self):
        """Whether the flux limit is a mesh, one S_lim per cell."""
        return self.S_lim_mesh is not None

    def sigma_par(self):
        """The smoothing length along the line of sight, in Mpc/h (0: none)."""
        return self.s_par * self.Mpch

    def sigma_perp(self):
        """The smoothing length across the line of sight, in Mpc/h (0: none)."""
        return self.s_perp * self.Mpch

    def copy_info(self):
        """A new mock with the same inputs."""
        return type(self)(self.input_dict)

    def _convert_input_dictionary(self, data):
        """The string values of `data` evaluated, as in __init__ (in place, and returned)."""
        data.update({key: evaluate(value, self.astropy_cosmo) for key, value in data.items()})
        return data

    # the box
    @property
    def voxel_length(self):
        """The side lengths of a cell, in Mpc/h."""
        return self.box_size / np.array(self.N_mesh)

    @property
    def voxel_volume(self):
        """The volume of a cell, in (Mpc/h)^3 (V_cell is the same in Mpc^3)."""
        L = self.voxel_length
        return L[0] * L[1] * L[2]

    @property
    def k_Nyquist(self):
        """The Nyquist wavenumber pi / voxel_length along each axis, in h/Mpc."""
        return np.pi / self.voxel_length

    @property
    def redshift_mesh_axis(self):
        """The redshift of each slice along the line of sight (slice_redshifts)."""
        return np.asarray(self.slice_redshifts())

    @property
    def mean_redshift(self):
        """The mean of the slice redshifts."""
        return np.mean(self.redshift_mesh_axis)

    @property
    def delta_redshift(self):
        """Half the redshift range dz of the box: D(z_mid + dz) - D(z_mid - dz)
        is the box length along the line of sight."""
        return float(catalog.redshift_along_los(0.0, self.z_mid, self.box[0], self.N_mesh[0], self.cosmo)[1])

    @property
    def minimum_distance(self):
        """The comoving distance D(z_mid - dz) of the near side of the box, in Mpc/h."""
        return self.astropy_cosmo.comoving_distance(self.z_mid - self.delta_redshift).to(self.Mpch)

    def get_comoving_distance_per_delta_z(self, mean_z, delta_z):
        """D(mean_z + delta_z) - D(mean_z - delta_z), in Mpc."""
        D = self.astropy_cosmo.comoving_distance
        return D(mean_z + delta_z) - D(mean_z - delta_z)

    # the luminosity function and the input P(k)
    def luminosity_function(self, L):
        """dn/dL in Mpc^-3 per luminosity_unit at L (in luminosity_unit),
        interpolated in log L and log dn/dL, and extrapolated beyond the table."""
        return np.asarray(mean_intensity.luminosity_function(jnp.asarray(L, dtype=float), self.lf))

    def log10_luminosity_function(self, log10_L):
        """dn/dlog10(L) = ln(10) L dn/dL in Mpc^-3, at log10(L / luminosity_unit)."""
        L = 10.0 ** np.asarray(log10_L)
        return self.luminosity_function(L) * np.log(10) * L

    def luminosity_function_times_L(self, L):
        """L dn/dL in Mpc^-3, at L in luminosity_unit."""
        return self.luminosity_function(L) * L

    def input_power_spectrum(self, k):
        """The input P(k) in (Mpc/h)^3 at k (h/Mpc), linear in its table: the
        file input_pk_filename, or the one run_lognormal_simulation computed and
        saved (np.interp: constant beyond the table, where SIMPLE raises)."""
        if self.input_pk_filename is not None:
            k_table, P_table = np.loadtxt(self.input_pk_filename, unpack=True)[:2]
        else:
            with h5py.File(self.output_filename("inputs", "_pk.h5"), "r") as f:
                k_table, P_table = f["k"][:], f["P"][:]
        return np.interp(k, k_table, P_table) * self.Mpch**3

    # the means
    @property
    def n_bar_gal_mesh(self):
        """The mean of the n_gal mesh in 1/Mpc^3 (None without it)."""
        return None if self.n_gal_mesh is None else np.mean(self.n_gal_mesh).to(u.Mpc**-3)

    @property
    def n_gal_detected(self):
        """The number density of the detected galaxies in the catalog, in 1/Mpc^3."""
        return (self.N_gal_detected / self.box_volume).to(u.Mpc**-3)

    def intensity_per_luminosity_density(self, redshifts):
        """The map (self.unit) that a luminosity density of 1 erg/s/Mpc^3 gives at redshifts z."""
        z = jnp.asarray(redshifts, dtype=float)
        return np.asarray(self.intensity(1.0, z, 1.0)) * self.unit / (u.erg / u.s / u.Mpc**3)

    def mean_selected_luminosity_moment(self, L_limits, galaxy_selection, m):
        """For a min_flux mesh: int L^m dn/dL over the 'detected' or
        'undetected' galaxies, in Mpc^-3 luminosity_unit^m, averaged over
        cells with the luminosity limits L_limits (in luminosity_unit), with
        the detection probability (mean_intensity.mesh_moment_per_slice)."""
        L_lim = jnp.reshape(jnp.asarray(L_limits, dtype=float), (1, -1))  # one slice
        return float(mean_intensity.mesh_moment_per_slice(L_lim, galaxy_selection, m, self.lf,
                                                          *self.thresholds)[0])

    def mean_intensity_per_redshift(self, redshifts, galaxy_selection="all", tracer="intensity",
                                    use_mesh_means=True):
        """The expected mean intensity I(z) (tracer 'intensity', in self.unit) or
        n_bar(z) ('n_gal', in 1/Mpc^3) of the selection at `redshifts`. With a
        min_flux mesh it is the measured mean of each slice of the painted mesh
        if use_mesh_means, else the expected one from the mesh and p(r) (as
        step 4), and `redshifts` must be the slice redshifts."""
        if tracer not in ("intensity", "n_gal"):
            raise ValueError("tracer must be 'intensity' or 'n_gal'")
        if self.S_lim_mesh is not None and use_mesh_means:
            return np.mean(self.intensity_mesh if tracer == "intensity" else self.n_gal_mesh, axis=(1, 2))
        z = jnp.asarray(redshifts, dtype=float)
        if self.S_lim_mesh is not None and galaxy_selection != "all":
            if z.shape != (self.N_mesh[0],):  # as SIMPLE asserts
                raise ValueError("with a min_flux mesh, redshifts must be one per slice")
            S_lim = self.S_lim_mesh
            if np.all(S_lim == S_lim[:, :1, :1]):  # the same across each slice: one cell per slice
                S_lim = S_lim[:, :1, :1]  # (gives the same, much faster), as mesh_n_bar
            L_lim = mean_intensity.mesh_luminosity_limits(z, S_lim, self.lf, self.cosmo)
            m = 1 if tracer == "intensity" else 0  # rho_L or n_bar
            mean = mean_intensity.mesh_moment_per_slice(L_lim, galaxy_selection, m, self.lf, *self.thresholds)
            rho_L = mean * self.lf["unit"]  # erg/s/Mpc^3 (for the intensity)
        elif tracer == "n_gal":
            mean = mean_intensity.mean_per_redshift(z, "n_gal", galaxy_selection, self.lf, self.cosmo,
                                                    self.flux_limit(z))
        else:
            rho_L = mean_intensity.luminosity_density(z, galaxy_selection, self.lf, self.cosmo,
                                                      self.flux_limit(z))
        if tracer == "n_gal":
            return np.asarray(mean) * u.Mpc**-3
        return np.asarray(self.intensity(rho_L, z, 1.0)) * self.unit  # the intensity of rho_L in 1 Mpc^3

    @property
    def mean_intensity_per_redshift_mesh(self):
        """The expected I(z) of each slice (as mean_intensity_per_redshift), of shape (N_mesh[0], 1, 1)."""
        return self.mean_intensity_per_redshift(self.redshift_mesh_axis, self.galaxy_selection["intensity"],
                                                "intensity")[:, None, None]

    @property
    def mean_ngal_per_redshift_mesh(self):
        """The expected n_bar(z) of each slice (with a min_flux mesh, from the mesh
        and p(r), not measured), of shape (N_mesh[0], 1, 1)."""
        return self.mean_intensity_per_redshift(self.redshift_mesh_axis, self.galaxy_selection["n_gal"],
                                                "n_gal", use_mesh_means=False)[:, None, None]

    # SIMPLE's methods for its C++ generator, kept so that old scripts run
    lognormal_bin_filename = None  # no binary catalog is written

    def run_lognormal_simulation_cpp(self, output_velocity=0, output_matter=0, output_galidx=1):
        """Deprecated: runs run_lognormal_simulation (the JAX generator). output_galidx
        is ignored, as in SIMPLE (which does not pass it on to lognormal_galaxies)."""
        warnings.warn("run_lognormal_simulation_cpp is deprecated: simple-jax has no C++ generator, "
                      "so this runs run_lognormal_simulation.", FutureWarning)
        self.run_lognormal_simulation(bool(output_velocity), bool(output_matter))

    def load_lognormal_catalog_cpp(self, *args, **kwargs):
        """Deprecated: does nothing, since run_lognormal_simulation keeps the catalog in self.cat."""
        warnings.warn("load_lognormal_catalog_cpp is deprecated and does nothing: "
                      "run_lognormal_simulation keeps the catalog in self.cat.", FutureWarning)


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


@partial(jax.jit, static_argnums=(6, 7, 8, 9, 10, 11))
def power_spectra(I, n_gal, noise_I, I_mean, n_bar, mask, box_size, kmin, kmax, nkbin, tracers,
                  sky_R=None):
    """Step 6: k and P0, P2 of each tracer, from the intensity mesh I and its
    mean I_mean (same unit), the noise in units of I_mean, the n_gal mesh and
    n_bar per slice (same unit), the mask (None for none) and the sky radius
    sky_R (Mpc/h) of the sky-subtracted tracers."""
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

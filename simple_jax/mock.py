"""The JAX pipeline from a galaxy catalog to the power spectra, as SIMPLE
18264e6's LognormalIntensityMock.run (simple/simple.py) after the lognormal
catalog is made (RSD, limit_ngal and the min_flux mesh as SIMPLE a064a48).
It chains the simple_jax modules:

    1. catalog stage (catalog): each galaxy's redshift z along the line of
       sight (z_mid for all with single_redshift), luminosity L (drawn, or
       given), flux and cell. With RSD, also its RSD position
       x + v_x (1 + z) / H(z) along the line of sight x (RSD_Position, not
       wrapped), its cell (RSD_indices, wrapped into the periodic box) and
       its observed redshift (1 + z)(1 + v_x / c) - 1 (RSD_redshift, which
       nothing else uses, as in SIMPLE)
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
       and of the flux limit stays the real-space z, as in SIMPLE. The intensity is I_lambda
       (lambda_restframe given), I_nu (nu_restframe given) or the brightness
       temperature T_b (brightness_temperature: True), see painting
    4. means (noise.slice_redshifts, mean_intensity): the expected mean
       intensity I_mean and the expected n_bar(z) of each slice (all at z_mid
       with single_redshift). With a min_flux mesh, n_bar(z) is the expected
       mean of each slice from the mesh and p(r) (mesh_mean_per_slice, as
       SIMPLE since #21), but I_mean is the measured mean of the intensity
       mesh, as SIMPLE's mean_intensity (use_mesh_means=True)
    5. noise (noise): the pixel noise, drawn or given
    6. power spectra (prepare, power_spectrum): the prepared maps and P0, P2
       of each tracer in run_pk, the sky-subtracted ones with the sky
       background of an angular top-hat of radius footprint_radius

LognormalIntensityMock takes SIMPLE's input dictionary. Its methods change
nothing in the instance, so each step is a function of the inputs and the
config only. The mesh steps (3 and 6) are jitted.

The mean intensity I(z) of a slice is the intensity that the luminosity
density rho_L(z) of the selected galaxies gives, i.e. a galaxy's painting
weight with L = rho_L and V_cell = 1 Mpc^3, as in SIMPLE's
intensity_per_luminosity_density.

Of the input forms SIMPLE takes, only those of the validation configs and
of SIMPLE's saved files (simple_jax.files.from_file) are read: the
cosmology, luminosity function, mask, flux limit S_lim(z) or S_lim mesh,
selection_function and pixel noise sigma from files (ECSV, CSV, HDF5, ECSV
or HDF5, CSV and HDF5), the cosmology also as an astropy cosmology, the
luminosity function as an astropy Table, the mask, S_lim mesh and sigma as
arrays (quantities), the flux limit also as a number, limit_ngal as a number
(not as a table of z: NotImplementedError), the mask, flux limit and noise
optional, and kmin, kmax and nkbin given.

Units: positions and box in Mpc/h, k in h/Mpc, P(k) in (Mpc/h)^3,
velocities in km/s, luminosities in erg/s, fluxes in erg/s/cm^2, n_gal in 1/Mpc^3, and the
intensity (and the noise) in self.unit: erg/s/cm^2/arcsec^2/AA (I_UNIT) for
I_lambda, erg/s/cm^2/arcsec^2/Hz (I_NU_UNIT) for I_nu, or uK for T_b.
"""
from functools import partial

import astropy.constants as const
import astropy.units as u
import h5py
import jax
import numpy as np
from astropy.cosmology import Cosmology
from astropy.table import Table

from simple_jax import (catalog, cosmology, mean_intensity, noise, painting, power_spectrum,
                        prepare, selection, smoothing)

jax.config.update("jax_enable_x64", True)  # float64 everywhere
import jax.numpy as jnp  # noqa: E402

I_UNIT = u.erg / (u.s * u.cm**2 * u.arcsec**2 * u.AA)
I_NU_UNIT = u.erg / (u.s * u.cm**2 * u.arcsec**2 * u.Hz)
FLUX_UNIT = u.erg / u.s / u.cm**2
TRACERS = ["intensity", "n_gal", "cross", "sky_subtracted_intensity", "sky_subtracted_cross"]


def evaluate(value, cosmo):
    """A config entry written as Python, like '1215.67 * u.angstrom' or
    'np.array([512, 512, 512]) * u.Mpc / cosmo.h', or as a quantity, like
    '9 arcmin', evaluated as SIMPLE does. Other values, and strings that are
    neither (file names), are returned unchanged."""
    if not isinstance(value, str):
        return value
    try:
        return eval(value, {"np": np, "u": u, "cosmo": cosmo})
    except Exception:
        try:
            return u.Quantity(value)
        except Exception:
            return value


class LognormalIntensityMock:
    """The JAX pipeline for SIMPLE's input dictionary (see the module docstring)."""

    def __init__(self, input_dict):
        d = dict(input_dict)

        # cosmology from an ECSV file, or an astropy cosmology (as from_file in simple_jax.files gives)
        astropy_cosmo = d["cosmology"]
        if isinstance(astropy_cosmo, str):
            astropy_cosmo = Cosmology.read(astropy_cosmo, format="ascii.ecsv")
        self.astropy_cosmo, self.cosmo = astropy_cosmo, cosmology.from_astropy(astropy_cosmo)
        d = {key: evaluate(value, astropy_cosmo) for key, value in d.items()}
        self.input_dict = d  # the evaluated inputs, which simple_jax.files saves
        Mpch = u.Mpc / astropy_cosmo.h

        # the box: z_mid, side lengths in Mpc/h, cells, mask
        self.z_mid = float(d["redshift"])
        self.single_redshift = bool(d.get("single_redshift"))
        self.RSD = bool(d.get("RSD"))  # redshift-space distortions along x
        self.box_size = tuple(float(b) for b in u.Quantity(d["box_size"]).to_value(Mpch))
        self.N_mesh = tuple(int(n) for n in d["N_mesh"])
        self.V_cell = float(painting.cell_volume(self.N_mesh, self.box_size, astropy_cosmo.h))
        self.mask = d.get("obs_mask")  # None, an array, or an HDF5 file with the array "mask"
        if isinstance(self.mask, str):
            with h5py.File(self.mask, "r") as f:
                self.mask = f["mask"][:]
        if self.mask is not None:
            if np.shape(self.mask) != self.N_mesh:  # as SIMPLE asserts
                raise ValueError(f"obs_mask has shape {self.mask.shape}, not N_mesh = {self.N_mesh}")

        # luminosity function: table of L (in luminosity_unit) and dn/dL in Mpc^-3 per unit,
        # from a CSV file or as an astropy Table
        L_unit = u.Quantity(d["luminosity_unit"])
        table = d["luminosity_function"]
        if isinstance(table, str):
            table = Table.read(table, format="csv")
        Lmin = d["Lmin"].to_value(L_unit)
        Lmax = u.Quantity(d.get("Lmax", np.inf * L_unit)).to_value(L_unit)
        self.lf = mean_intensity.luminosity_function_table(
            table["L"], table["dn/dL"], Lmin, Lmax, L_unit.to_value(u.erg / u.s))

        # flux limit: None, a number in erg/s/cm^2 (a flux, as SIMPLE needs),
        # an ECSV table of S_lim(z) in erg/s/cm^2, sorted by z as SIMPLE's
        # interp1d sorts it, or a mesh of S_lim per cell (an HDF5 file or a
        # quantity). Beyond the table S_lim is that at its smallest or largest
        # z; SIMPLE takes the first or last row, which differs only for an
        # unsorted table (no config has one)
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
        elif min_flux is not None:
            self.S_lim = float(u.Quantity(min_flux).to_value(FLUX_UNIT))
        elif d.get("limit_ngal") is not None:  # SIMPLE uses min_flux if both are given
            if isinstance(d["limit_ngal"], str):
                raise NotImplementedError("limit_ngal as a table of redshift is not translated to JAX")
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

        # pixel noise: None, or sigma of each cell (an HDF5 mesh or a quantity) in self.unit
        self.sigma_noise = d.get("sigma_noise")
        if isinstance(self.sigma_noise, str):
            with h5py.File(self.sigma_noise, "r") as f:
                self.sigma_noise = f["sigma_noise"][:] * u.Unit(f["sigma_noise"].attrs["unit"])
        if self.sigma_noise is not None:
            self.sigma_noise = u.Quantity(self.sigma_noise).to_value(self.unit)

        # power spectra: tracers and nkbin k bins from kmin to kmax (h/Mpc);
        # the sky radius R (Mpc/h) of the footprint, if a tracer is sky-subtracted
        self.tracers = tuple(t for t in TRACERS if d.get("run_pk", {}).get(t))
        self.sky_R = None
        if any(t.startswith("sky_subtracted") for t in self.tracers):
            self.sky_R = float(prepare.sky_radius(
                self.z_mid, d["footprint_radius"].to_value(u.rad), self.cosmo))
        self.kmin, self.kmax = [u.Quantity(d[key], 1 / Mpch).to_value(1 / Mpch)
                                for key in ("kmin", "kmax")]
        self.nkbin = int(d["nkbin"])

    def slice_redshifts(self):
        """The redshift of each slice along the line of sight (SIMPLE's
        redshift_mesh_axis): z_mid in every slice with single_redshift."""
        if self.single_redshift:
            return jnp.full(self.N_mesh[0], self.z_mid)
        return noise.slice_redshifts(self.z_mid, self.box_size[0], self.N_mesh[0], self.cosmo)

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
        return painting.intensity_nu(L, z, self.nu_0, V_cell, self.cosmo)

    def catalog(self, position, luminosity, velocity=None, seed=None):
        """Steps 1-2 for galaxies at `position` (N, 3) with `luminosity` (N,)
        and, with RSD, `velocity` (N, 3): their redshift, flux, cell and
        detection, and with RSD their RSD position, redshift and cell. The
        seed is needed only for a detection probability (selection_function)."""
        position = jnp.asarray(position, dtype=float)
        if self.single_redshift:  # as SIMPLE's assign_single_redshift
            z = jnp.full(len(position), self.z_mid)
        else:
            z, _ = catalog.redshift_along_los(position[:, 0], self.z_mid, self.box_size[0],
                                              self.N_mesh[0], self.cosmo)
        results = {"Position": position, "luminosity": luminosity,
                   "cosmo_redshift": z, "flux": catalog.flux(luminosity, z, self.cosmo),
                   "realspace_indices": catalog.cell_indices(position, self.N_mesh, self.box_size)}
        if velocity is not None:
            results["Velocity"] = jnp.asarray(velocity, dtype=float)
        if self.RSD:  # move each galaxy along x by its velocity; z and flux stay
            x_RSD, z_RSD = catalog.rsd(position[:, 0], jnp.asarray(velocity, dtype=float)[:, 0],
                                       z, self.cosmo)
            results["RSD_Position"] = position.at[:, 0].set(x_RSD)
            results["RSD_redshift"] = z_RSD
            results["RSD_indices"] = catalog.cell_indices(results["RSD_Position"], self.N_mesh,
                                                          self.box_size)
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
        key = jax.random.fold_in(jax.random.key(seed), catalog.SELECTION_STAGE)
        return selection.detected_probabilistic(key, flux / S_lim, *self.p_table)

    def indices(self, cat):
        """The cells the maps are painted in: the RSD cells with RSD, else the real-space ones."""
        return cat["RSD_indices"] if self.RSD else cat["realspace_indices"]

    def selected(self, cat, tracer):
        """1 for the galaxies in the tracer's map (galaxy_selection), else 0."""
        detected = cat["detected"].astype(float)
        return {"all": 1.0, "detected": detected, "undetected": 1 - detected}[
            self.galaxy_selection[tracer]]

    def meshes(self, cat, luminosity):
        """Step 3: the smoothed intensity mesh (self.unit) and the n_gal mesh (1/Mpc^3)."""
        I = self.intensity(luminosity, cat["cosmo_redshift"], self.V_cell)
        I = paint_and_smooth(self.indices(cat), self.selected(cat, "intensity") * I,
                             self.N_mesh, self.box_size, self.s_par, self.s_perp, self.tophat)
        n_gal = jnp.broadcast_to(self.selected(cat, "n_gal") / self.V_cell, (len(luminosity),))
        return I, painting.paint(self.indices(cat), n_gal, self.N_mesh)

    def means(self, I):
        """Step 4: I_mean in self.unit, the mean over the slices of the expected
        intensity (with a min_flux mesh the mean of the intensity mesh I), and
        the expected n_bar (1/Mpc^3) of each slice."""
        z = self.slice_redshifts()
        if self.S_lim_mesh is not None:
            return jnp.mean(I), self.mesh_n_bar(z)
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
        key = jax.random.fold_in(jax.random.key(seed), catalog.LUMINOSITY_STAGE)
        cells = catalog.luminosity_cells(np.asarray(self.lf["L"]), np.asarray(self.lf["phi"]),
                                         self.lf["Lmin"], self.lf["Lmax"])
        return catalog.draw_luminosity(key, n_gal, *cells) * self.lf["unit"]

    def run(self, position, luminosity=None, noise_mesh=None, seed=None, velocity=None):
        """All steps for galaxies at `position` (N, 3), moving with `velocity`
        (N, 3; needed with RSD only). The luminosities (erg/s) and the noise
        mesh (self.unit) are drawn with `seed` unless given, and so are the
        detections with a detection probability.
        Returns a dictionary of JAX arrays: the catalog() entries,
        intensity_mesh (self.unit, smoothed, without noise), noise_mesh
        (self.unit; 0 without noise), n_gal_mesh (1/Mpc^3), mean_intensity
        (self.unit), k and <tracer>_P0, _P2. simple_jax.files saves it in
        SIMPLE's file format."""
        if seed is None and (luminosity is None or noise_mesh is None and self.sigma_noise is not None
                             or self.p_table is not None):
            raise ValueError("run needs a seed to draw the luminosities, the noise or the detections")
        if self.RSD and velocity is None:
            raise ValueError("run needs the velocities with RSD")
        if luminosity is None:
            luminosity = self.luminosities(seed, len(position))
        luminosity = jnp.asarray(luminosity, dtype=float)
        results = self.catalog(position, luminosity, velocity, seed)
        I, n_gal = self.meshes(results, luminosity)
        I_mean, n_bar = self.means(I)
        noise_I = self.noise_cube(seed, I_mean) if noise_mesh is None else noise_mesh / I_mean
        results.update(intensity_mesh=I, noise_mesh=noise_I * I_mean, n_gal_mesh=n_gal,
                       mean_intensity=I_mean)
        results.update(power_spectra(I, n_gal, noise_I, I_mean, n_bar, self.mask, self.box_size,
                                     self.kmin, self.kmax, self.nkbin, self.tracers, self.sky_R))
        return results

    def multipoles(self, intensity_mesh, n_gal_mesh, noise_mesh=0.0):
        """Steps 4 and 6 on given meshes, such as those that
        simple_jax.files.from_file loads, as SIMPLE's Pk_multipoles on a
        loaded instance: k and <tracer>_P0, _P2 of each tracer in run_pk.
        The intensity and noise meshes are in self.unit, n_gal in 1/Mpc^3."""
        I_mean, n_bar = self.means(jnp.asarray(intensity_mesh))
        return power_spectra(intensity_mesh, n_gal_mesh, noise_mesh / I_mean, I_mean, n_bar,
                             self.mask, self.box_size, self.kmin, self.kmax, self.nkbin,
                             self.tracers, self.sky_R)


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

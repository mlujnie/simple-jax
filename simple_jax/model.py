"""SIMPLE's Power_Spectrum_Model class (simple/pk_3d_model.py)
on top of the pure functions of simple_jax.pk_model.

Power_Spectrum_Model is a simple_jax.simple_interface.LognormalIntensityMock
with the same input dictionary, so it has the mock's inputs (box, masks,
flux limit, luminosity function, smoothing, noise, k bins). get_model(tracer) computes
the model of one tracer as SIMPLE's get_intensity_model, get_n_gal_model or
get_cross_model do: the per-slice means and noise from the luminosity
function (luminosity_moment), the windows from the masks, then the signal
and noise on the rfft half grid with simple_jax.pk_model, binned into the
monopole and quadrupole with simple_jax.power_spectrum.bin_multipoles, for
the fields divided by their mean: k in h/Mpc, P in (Mpc/h)^3 times u_I^2,
u_I or 1 (intensity, cross, n_gal; u_I = <I>, as in SIMPLE). The window
convolutions are float32 and the rest float64, see simple_jax.pk_model.

get_model and get_models write each tracer to out_filename (HDF5) as SIMPLE
does: the group <tracer> with monopole, quadrupole (signal plus noise),
k_bins (mean k of each bin), P_shot, S_bar (the Poisson and the pixel noise
term, S_bar times the box volume) and n_modes.

With do_model_shot_noise, the Poisson noise is instead that of random
catalogs painted like the mock (model_shot_noise), as in SIMPLE.

get_noise(tracer) returns the noise of the model: its monopole and
quadrupole per k bin and the levels P_shot and S_bar. slice_inputs() returns
what the model uses per slice along the line of sight (I(z) / <I>, the
Poisson noise of the intensity and of the cross power, n_bar and <I>).
The attributes im_shot_noise_model, ngal_shot_noise_model and
cross_shot_noise_model belong to do_model_shot_noise and are None without
it.

The pixel noise of sky_subtracted_intensity, for a mask and a sigma_noise
mesh that both change within a slice along the line of sight, is the average
power of random noise maps through the estimator
(simple_jax.pk_model.sky_subtracted_white_noise): the attributes noise_maps
(their number, 100) and noise_maps_seed (0) can be changed before the model
is computed. The same seed gives the same model.

With RSD the signal is the Kaiser (b + f mu^2 c)^2 P_lin with
c = sinc(k_par Delta), Delta the cell size along the line of sight, on the
velocity term (not in SIMPLE): the mocks of the built-in generator have this
factor, because every galaxy of a cell gets the cell's velocity and is
painted on the same grid (simple_jax.pk_model.rsd_cell_factor,
docs/rsd.md). rsd_cell_factor=False gives the Kaiser formula itself, as
SIMPLE's model, e.g. for a catalog with its own velocities.

With lognormal_P (real space only; not in SIMPLE), the signal uses the power
spectrum P_LN that the lognormal generator gives on its grid in place of
b^2 P_lin (simple_jax.pk_model.grid_lognormal_power). P_LN is a little below
b^2 P_lin at high k, so this is the model to compare the mocks with. See
docs/differences_from_simple.md for the differences from SIMPLE's class.
"""
from functools import partial

import astropy.units as u
import h5py
import jax
import numpy as np

from simple_jax import (catalog, gaussian_power, inputs, linear_power, lognormal_field, mean_intensity,
                        painting, pk_model, power_spectrum, smoothing)
from simple_jax.simple_interface import LognormalIntensityMock

import jax.numpy as jnp  # noqa: E402 (after simple_jax, which sets float64)


class Power_Spectrum_Model(LognormalIntensityMock):
    """The power spectrum model of the mock with the input dictionary
    input_dict, as SIMPLE's class of the same name (see the module docstring).
    galaxy_mask and intensity_mask multiply obs_mask in the galaxy and the
    intensity map (None: ones). The model of each tracer is written to
    out_filename (None: not written). With lognormal_P the signal uses the
    grid-lognormal P_LN in place of b^2 P_lin (real space only). With RSD
    and rsd_cell_factor, the velocity term f mu^2 is multiplied by
    sinc(k_par Delta), as in the mocks of the built-in generator (False:
    the Kaiser formula itself)."""

    def __init__(self, input_dict, do_model_shot_noise=None, out_filename=None,
                 galaxy_mask=None, intensity_mask=None, lognormal_P=False, rsd_cell_factor=True):
        LognormalIntensityMock.__init__(self, input_dict)
        self.own_init(do_model_shot_noise, out_filename, galaxy_mask, intensity_mask, lognormal_P,
                      rsd_cell_factor)

    @classmethod
    def from_file(cls, filename, out_filename, catalog_filename=None, only_params=False,
                  only_meshes=("noise_mesh", "obs_mask"), do_model_shot_noise=None,
                  galaxy_mask=None, intensity_mask=None, lognormal_P=False, rsd_cell_factor=True):
        """The model of a mock saved with save_to_file (simple-jax's or
        SIMPLE's). It gets the mock's inputs, including obs_mask (always,
        unlike SIMPLE, which drops the mask if "obs_mask" is not in
        only_meshes), its catalog (always, as SIMPLE), and those of the meshes
        intensity_mesh, noise_mesh and n_gal_mesh that are in only_meshes
        (none with only_params). The model itself needs only the inputs."""
        mock = LognormalIntensityMock.from_file(filename, catalog_filename)
        model = cls(mock.input_dict, do_model_shot_noise, out_filename, galaxy_mask, intensity_mask,
                    lognormal_P, rsd_cell_factor)
        model.cat = mock.cat
        for mesh in ["intensity_mesh", "noise_mesh", "n_gal_mesh"]:
            if mesh in only_meshes and not only_params:
                setattr(model, mesh, getattr(mock, mesh))
        return model

    def own_init(self, do_model_shot_noise, out_filename, galaxy_mask, intensity_mask,
                 lognormal_P=False, rsd_cell_factor=True):
        """Set the model's own inputs: the masks, the input P_lin(k) and, with
        RSD, the growth rate f(k), interpolated linearly in their tables (from
        input_pk_filename and f_growth_filename, or computed from the
        cosmology as run_lognormal_simulation does if not given), whether
        the signal uses P_LN (lognormal_P), and whether the velocity term of
        the RSD signal gets sinc(k_par Delta) (rsd_cell_factor)."""
        self.rsd_cell_factor = rsd_cell_factor
        # for the pixel noise of the sky-subtracted intensity (pk_model.sky_subtracted_white_noise)
        self.noise_maps, self.noise_maps_seed = 100, 0
        if lognormal_P and self.RSD:
            raise ValueError("lognormal_P is the power spectrum of the lognormal field in real space; "
                             "set RSD to False or lognormal_P to False")
        # P_LN is the painted map's power spectrum because the generator's grid
        # is the mesh (cubic cells, checked by IntensityMock.__init__)
        self.lognormal_P, self.P_LN = lognormal_P, None  # P_LN is computed when first needed
        self.do_model_shot_noise, self.out_filename = do_model_shot_noise, out_filename
        # the Poisson noise of model_shot_noise, (Mpc/h)^3 on the rfft half grid: set
        # only with do_model_shot_noise (get_noise gives the model's noise in every case)
        self.im_shot_noise_model = self.ngal_shot_noise_model = self.cross_shot_noise_model = None
        ones = np.ones(self.N_mesh)
        self.galaxy_mask = ones if galaxy_mask is None else np.asarray(galaxy_mask, dtype=float)
        self.intensity_mask = ones if intensity_mask is None else np.asarray(intensity_mask, dtype=float)
        # weights of 0 or more, as obs_mask
        inputs.not_negative("galaxy_mask", self.galaxy_mask, self.galaxy_mask, "a mask (0 or 1) or weights")
        inputs.not_negative("intensity_mask", self.intensity_mask, self.intensity_mask,
                            "a mask (0 or 1) or weights")
        pk_file, f_file = self.input_pk_filename, self.f_growth_filename
        if pk_file is None or (self.RSD and f_file is None):
            k, P, f = linear_power.compute_pk_simple(self.astropy_cosmo, self.n_s, self.lnAs, self.z_mid)
        pk = (k, P) if pk_file is None else np.loadtxt(pk_file, unpack=True)[:2]
        self.Plin = partial(pk_model.interpolate, x_table=pk[0], y_table=pk[1])  # P_lin(k), (Mpc/h)^3
        self.f_growth = None  # f(k), only with RSD
        if self.RSD:
            f_table = (k, f) if f_file is None else np.loadtxt(f_file, unpack=True)[:2]
            self.f_growth = partial(pk_model.interpolate, x_table=f_table[0], y_table=f_table[1])
        self.s_perp_sky = self.sky_R  # radius of the sky top-hat, Mpc/h (None without footprint_radius)

    def luminosity_moment(self, selection, m):
        """int L^m phi(L) dL (Mpc^-3 times the luminosity_unit to the m) over
        the galaxies of the selection in each slice, at the slice's redshift.
        For a min_flux mesh, the mean over the slice's cells and the
        detection probability p(r), as SIMPLE's mean_selected_luminosity_moment."""
        z = self.slice_redshifts()
        if self.S_lim_mesh is None or selection == "all":
            L_low, L_high = mean_intensity.luminosity_range(z, selection, self.lf, self.cosmo,
                                                            self.flux_limit(z))
            return mean_intensity.integral(L_low, L_high, m, self.lf)
        S_lim = self.S_lim_mesh
        if np.all(S_lim == S_lim[:, :1, :1]):  # the same across each slice: one cell per slice
            S_lim = S_lim[:, :1, :1]
        L_lim = mean_intensity.mesh_luminosity_limits(z, S_lim, self.lf, self.cosmo)
        return mean_intensity.mesh_moment_per_slice(L_lim, selection, m, self.lf, *self.thresholds)

    def mean_intensity_per_slice(self, selection):
        """The expected mean intensity (self.unit) of the galaxies of the
        selection in each slice: that of their luminosity density rho_L."""
        rho_L = self.luminosity_moment(selection, 1) * self.lf["unit"]  # erg/s/Mpc^3
        return self.intensity(rho_L, self.slice_redshifts(), 1.0)

    def mean_intensity_per_redshift(self, redshifts, galaxy_selection="all", tracer="intensity",
                                    use_mesh_means=False):
        """As LognormalIntensityMock.mean_intensity_per_redshift, but by
        default the expected mean also for a min_flux mesh, as SIMPLE's
        model: the model has no painted meshes to measure. The aliases
        mean_intensity_per_redshift_mesh and mean_ngal_per_redshift_mesh use it."""
        return super().mean_intensity_per_redshift(redshifts, galaxy_selection, tracer, use_mesh_means)

    @property
    def mean_intensity(self):
        """The expected mean intensity <I> of the intensity map (self.unit),
        the one the model divides by, also for a min_flux mesh (the mock's
        mean_intensity measures the mesh there)."""
        return float(jnp.mean(self.mean_intensity_per_slice(self.galaxy_selection["intensity"]))) * self.unit

    def slice_inputs(self):
        """The model's inputs per slice along the line of sight, as a tuple:
        * I(z) / <I> of the intensity map;
        * P_shot, its Poisson noise in (Mpc/h)^3
          (pk_model.intensity_shot_noise_per_slice);
        * c, the cross noise in (Mpc/h)^3: I(z) / <I> of the galaxies that are
          in both maps, divided by n_bar;
        * n_bar, the expected number density of the galaxy map in (h/Mpc)^3,
          the one the mock divides the n_gal map by (IntensityMock.n_bar);
        * <I>, the mean over the slices of I(z), in self.unit."""
        z, h, selection = self.slice_redshifts(), self.astropy_cosmo.h, self.galaxy_selection
        I = self.mean_intensity_per_slice(selection["intensity"])
        I_mean = jnp.mean(I)
        rho_L, rho_L2 = [self.luminosity_moment(selection["intensity"], m) for m in (1, 2)]
        P_shot = pk_model.intensity_shot_noise_per_slice(I / I_mean, rho_L, rho_L2) * h**3
        n_bar = self.n_bar()  # (h/Mpc)^3
        both = pk_model.common_selection(selection["intensity"], selection["n_gal"])
        c = jnp.zeros(len(z)) if both is None else self.mean_intensity_per_slice(both) / I_mean / n_bar
        return I / I_mean, P_shot, c, n_bar, I_mean

    def refuse_empty_slices(self, tracer, n_bar):
        """Raises a ValueError for a tracer with the galaxy map if its
        selection has no galaxies in some slice (n_bar = 0 there). The galaxy
        map's model divides by n_bar of each slice (its Poisson noise and the
        cross noise); the mock sets delta = 0 in a slice without galaxies,
        which this model does not describe."""
        empty = int(np.sum(np.asarray(n_bar) == 0))
        if empty and tracer in ("n_gal", "cross", "sky_subtracted_cross"):
            raise ValueError(f"galaxy_selection['n_gal'] = '{self.galaxy_selection['n_gal']}' has no galaxies in "
                             f"{empty} of the {self.N_mesh[0]} slices with this flux limit (n_bar = 0): the model "
                             "does not describe a galaxy map with empty slices")

    def tracer_model(self, tracer, I_over_mean, P_shot_I, c, n_bar, I_mean):
        """The model of `tracer` on the rfft half grid, as its signal and its
        noise (the model is their sum, in (Mpc/h)^3), and its P_shot and
        S_bar as SIMPLE writes them (get_noise describes them). The other
        arguments are the inputs per slice from slice_inputs."""
        k, mu, _ = power_spectrum.k_grid(self.N_mesh, self.box)
        k_par, k_perp = smoothing.wavevectors(self.N_mesh, self.box)
        W, W_g = self.windows()
        W_I = W * I_over_mean[:, None, None]  # the window of the intensity signal
        # signal: P_m times D^2 (intensity), D (cross) or 1 (n_gal), D with the
        # sky subtraction factor for a sky-subtracted tracer, through the windows
        f = None if self.f_growth is None else self.f_growth(k)
        cell_factor = 1.0  # on the velocity term f mu^2: sinc(k_par Delta), Delta the cell size along the LOS
        if self.RSD and self.rsd_cell_factor:
            cell_factor = pk_model.rsd_cell_factor(k_par, self.box[0] / self.N_mesh[0])
        if self.lognormal_P:
            P_m = self.grid_lognormal_power()
        else:
            P_m = pk_model.matter_power(self.Plin(k), mu, self.bias, f, cell_factor)
        D = pk_model.damping(k_par, k_perp, self.s_par, self.s_perp, self.tophat)
        base, sky = tracer.replace("sky_subtracted_", ""), None
        if base != tracer:
            sky = pk_model.sky_subtraction_factor(k_perp, self.s_perp_sky)
        T = D if sky is None else D * sky
        removed = pk_model.removed_modes(base, k, k_perp)
        signal = pk_model.signal(base, P_m, T, removed, W_I, W_g)
        # noise, and SIMPLE's P_shot and S_bar (times the box volume)
        S_bar = 0.0
        if base == "intensity":
            sigma = 0.0 if self.sigma_noise is None else self.sigma_noise  # self.unit
            a2_pixel = (sigma / I_mean)**2 * np.prod(self.box) / np.prod(self.N_mesh)
            S_bar = jnp.mean(W**2 * a2_pixel)
        if self.do_model_shot_noise:
            # SIMPLE's other noise model: the Poisson noise of the random
            # catalogs (model_shot_noise), damped as the signal, and the pixel
            # noise S_bar V (times (1 - D_sky)^2 with sky subtraction), both
            # added after the window
            if self.im_shot_noise_model is None:
                self.model_shot_noise()
            P_shot = {"intensity": self.im_shot_noise_model, "cross": self.cross_shot_noise_model,
                      "n_gal": self.ngal_shot_noise_model}[base]
            sky_sq = 1.0 if sky is None else sky**2
            damped = {"intensity": D**2 * sky_sq, "cross": T, "n_gal": 1.0}[base] * P_shot
            noise = jnp.where(removed, 0.0, S_bar * sky_sq + damped)
        elif base == "intensity":
            noise = pk_model.intensity_noise(D, sky, removed, W, P_shot_I, a2_pixel,
                                             self.noise_maps, self.noise_maps_seed)
            P_shot = jnp.mean(W**2 * P_shot_I[:, None, None])
        elif base == "cross":
            noise = pk_model.cross_noise(T, removed, W_g, W, c)
            P_shot = jnp.mean(W_g * W * c[:, None, None])
        else:
            noise = pk_model.galaxy_noise(removed, W_g, n_bar)
            P_shot = jnp.mean(W_g**2 / n_bar[:, None, None])
        return signal, noise, P_shot, S_bar

    def grid_lognormal_power(self):
        """P_LN of the galaxies on the rfft half grid, (Mpc/h)^3, computed
        once: the generator's P_G table (simple_jax.gaussian_power, from the
        same input P(k) and bias as the mock) on its grid, through
        pk_model.grid_lognormal_power. The generator's grid is the mesh
        (IntensityMock.generator_grids)."""
        if self.P_LN is None:
            shape, box = self.N_mesh, np.array(self.box)
            pk = self.mock.generator_inputs()[0]  # the input P(k) table, as the mock's
            k_G, P_G = gaussian_power.gaussian_power_tables(*pk, self.bias)[1]
            P_G_grid = lognormal_field.power_on_grid(k_G, P_G, shape, box)
            self.P_LN = pk_model.grid_lognormal_power(P_G_grid, shape, box)
        return self.P_LN

    def windows(self):
        """The windows of the intensity map (without I(z) / <I>) and of the
        galaxy map: obs_mask (ones if None) times intensity_mask or galaxy_mask."""
        obs_mask = 1.0 if self.mask is None else np.asarray(self.mask, dtype=float)
        return obs_mask * self.intensity_mask, obs_mask * self.galaxy_mask

    def model_shot_noise(self, N_real=10):
        """SIMPLE's model of the Poisson noise from random catalogs, used with
        do_model_shot_noise.

        1. N_gal galaxies at uniformly random positions get their luminosity
           (drawn with seed_lognormal, as SIMPLE, whose assign_luminosity
           seeds numpy with it), redshift, flux and selection as in the mock,
           with zero velocity.
        2. They are painted without smoothing into the intensity map (divided
           by the expected <I>) and the n_gal map.
        3. N_real times, the cells of each slice along the line of sight are
           shuffled, the same way in both maps, and the maps are prepared as
           the estimator does (intensity: minus the mean of each slice; n_gal:
           divided by n_bar(z), minus 1; both times their window).
        4. The mean of their auto and cross power over the N_real shuffles is
           kept in im_shot_noise_model, ngal_shot_noise_model and
           cross_shot_noise_model ((Mpc/h)^3, rfft half grid).
        The positions and shuffles are drawn with jax.random from
        seed_lognormal (stage catalog.SHOT_NOISE_STAGE); SIMPLE draws them from
        numpy's global state."""
        _, _, _, n_bar, I_mean = self.slice_inputs()
        key = catalog.stage_key(self.seed_lognormal, catalog.SHOT_NOISE_STAGE)
        key_position, key_shuffle = jax.random.split(key)
        N = self.N_gal
        position = jax.random.uniform(key_position, (N, 3)) * jnp.asarray(self.box)
        cat = self.catalog(position, self.luminosities(self.seed_lognormal, N), jnp.zeros((N, 3)),
                           self.seed_lognormal)
        cells = self.cells(position)
        I = self.intensity(cat["luminosity"], cat["cosmo_redshift"], self.V_cell_Mpc3)
        # divided by I_mean before painting, so that no float32 mesh is in SIMPLE's
        # I_nu unit (about 1e-34, near float32's smallest normal number 1.2e-38;
        # see "Precision" in the docstring of simple_jax.mock)
        I = painting.paint(cells, self.selected(cat, "intensity") * I / I_mean, self.N_mesh)
        n_gal = self.galaxy_map(cat, cells)  # in (h/Mpc)^3, as n_bar
        W, W_g = self.windows()
        n_slices, n_perp = self.N_mesh[0], self.N_mesh[1] * self.N_mesh[2]
        P = {"intensity": 0.0, "n_gal": 0.0, "cross": 0.0}
        for key in jax.random.split(key_shuffle, N_real):
            # a random order of the cells of each slice, the same for both maps
            order = jnp.argsort(jax.random.uniform(key, (n_slices, n_perp)), axis=1)
            I_shuffled, n_gal_shuffled = [
                jnp.take_along_axis(mesh.reshape(n_slices, n_perp), order, axis=1).reshape(self.N_mesh)
                for mesh in (I, n_gal)]
            delta_I = (I_shuffled - jnp.mean(I_shuffled, axis=(1, 2), keepdims=True)) * W
            delta_g = (n_gal_shuffled / n_bar[:, None, None] - 1) * W_g
            for tracer, fields in [("intensity", (delta_I, None)), ("n_gal", (delta_g, None)),
                                   ("cross", (delta_g, delta_I))]:
                P[tracer] = P[tracer] + power_spectrum.power(*fields, self.box) / N_real
        self.im_shot_noise_model, self.ngal_shot_noise_model, self.cross_shot_noise_model = [
            np.asarray(P[tracer]) for tracer in ("intensity", "n_gal", "cross")]

    def get_model(self, tracer, return_3d=False):
        """The model of `tracer` ('intensity', 'n_gal', 'cross',
        'sky_subtracted_intensity' or 'sky_subtracted_cross'): mean k (h/Mpc),
        monopole and quadrupole, preceded by the model on the rfft half grid
        if return_3d. Also written to out_filename if it is given.
        P0 and P2 are in (Mpc/h)^3 times <I>^2 (intensity), <I> (cross) or 1
        (n_gal), as the mock's: the model is of the maps divided by their
        mean, with <I> = self.mean_intensity. With astropy units:
            k, P0, P2 = model.get_model("intensity")
            P0 * model.mean_intensity**2 * model.Mpch**3"""
        if tracer not in ["intensity", "n_gal", "cross", "sky_subtracted_intensity",
                          "sky_subtracted_cross"]:
            raise ValueError("Tracer must be intensity, n_gal, cross, sky_subtracted_intensity "
                             "or sky_subtracted_cross.")
        inputs = self.slice_inputs()
        self.refuse_empty_slices(tracer, inputs[3])
        signal, noise, P_shot, S_bar = self.tracer_model(tracer, *inputs)
        model = signal + noise
        k, mu, w = power_spectrum.k_grid(self.N_mesh, self.box)
        mean_k, P0, P2, n_modes = [np.asarray(x) for x in power_spectrum.bin_multipoles(
            model, k, mu, w, self.kmin, self.kmax, self.nkbin)]
        if self.out_filename is not None:
            self.save_model(tracer, mean_k, P0, P2, np.asarray(P_shot), float(S_bar), n_modes,
                            float(inputs[-1]) * self.unit)
        if return_3d:
            return np.asarray(model), mean_k, P0, P2
        return mean_k, P0, P2

    def get_noise(self, tracer):
        """The noise in the model of `tracer` (as get_model's tracers), as a
        dictionary:
        * k: the mean k of each bin (h/Mpc), as get_model's;
        * P0, P2: the noise part of get_model's monopole and quadrupole in
          each k bin (get_model's are the signal plus these): the Poisson
          (shot) noise and, for the intensity, the pixel noise, with the
          smoothing, the sky subtraction and the masks applied (known to
          be wrong for sky_subtracted_intensity with a sigma_noise that
          changes from cell to cell within a slice, and with
          do_model_shot_noise and a mask: see "The sky-subtracted pixel
          noise of the model" in docs/differences_from_simple.md);
        * P_shot: the level of the Poisson noise before the smoothing, the
          mean over the cells of W^2 P_shot(z) (intensity), W_g W c(z)
          (cross) or W_g^2 / n_bar(z) (n_gal), with the masks W, W_g and
          the values per slice of slice_inputs;
        * S_bar: the level of the pixel noise, the mean over the cells of
          W^2 (sigma_noise / <I>)^2 V_cell, with V_cell the cell volume in
          (Mpc/h)^3; 0 for cross and n_gal and without sigma_noise.
        All are in the units of get_model's P0: (Mpc/h)^3 times <I>^2
        (intensity), <I> (cross) or 1 (n_gal); multiply by
        self.mean_intensity**2 or self.mean_intensity for the map unit.
        P_shot and S_bar are what get_model writes to out_filename. Without
        smoothing and mask the noise is P_shot + S_bar at every mode that the
        estimator keeps (see docs/conventions.md, section 3); the modes
        along the line of sight (k_perp = 0) of the intensity are not kept
        (the mean of each slice is subtracted), so P0 is below that level
        and P2 is not 0 (docs/outputs.md, "The noise in the power spectra").
        With do_model_shot_noise, P_shot is the Poisson noise of the random
        catalogs on the rfft half grid (an array; model_shot_noise), also
        kept in im_shot_noise_model, ngal_shot_noise_model and
        cross_shot_noise_model, which are None otherwise."""
        if tracer not in ["intensity", "n_gal", "cross", "sky_subtracted_intensity",
                          "sky_subtracted_cross"]:
            raise ValueError("Tracer must be intensity, n_gal, cross, sky_subtracted_intensity "
                             "or sky_subtracted_cross.")
        inputs = self.slice_inputs()
        self.refuse_empty_slices(tracer, inputs[3])
        _, noise, P_shot, S_bar = self.tracer_model(tracer, *inputs)
        k, mu, w = power_spectrum.k_grid(self.N_mesh, self.box)
        mean_k, P0, P2, _ = [np.asarray(x) for x in power_spectrum.bin_multipoles(
            noise, k, mu, w, self.kmin, self.kmax, self.nkbin)]
        P_shot = np.asarray(P_shot)
        return {"k": mean_k, "P0": P0, "P2": P2, "S_bar": float(S_bar),
                "P_shot": float(P_shot) if P_shot.ndim == 0 else P_shot}

    def save_model(self, tracer, mean_k, P0, P2, P_shot, S_bar, n_modes, I_mean):
        """Write the model of `tracer` to out_filename, replacing it if it is
        there, as SIMPLE: the group <tracer> with monopole, quadrupole, k_bins,
        P_shot, S_bar and n_modes, and their units as SIMPLE writes them (the
        maps are divided by their mean, so the unit of the intensity is the
        mean intensity <I>, written as a number times self.unit)."""
        I = I_mean.to(I_mean)  # SIMPLE's mean_intensity: 1 in a unit of <I>
        # Mpc/h written as a number times Mpc, which astropy reads back (not self.Mpch's name)
        Mpch = u.Unit(u.Mpc / self.astropy_cosmo.h)
        unit = {"intensity": I**2 * Mpch**3, "cross": I * Mpch**3,
                "n_gal": Mpch**3}[tracer.replace("sky_subtracted_", "")]
        with h5py.File(self.out_filename, "a") as f:
            if tracer in f:
                del f[tracer]
            for key, value in [("monopole", P0), ("quadrupole", P2), ("k_bins", mean_k),
                               ("P_shot", P_shot), ("S_bar", S_bar), ("n_modes", n_modes)]:
                f[f"{tracer}/{key}"] = value
                if key != "n_modes":
                    f[f"{tracer}/{key}"].attrs["unit"] = str(1 / Mpch if key == "k_bins" else unit)

    def get_intensity_model(self, sky_subtraction=False, return_3d=False):
        """get_model of the intensity, or with sky_subtraction of the sky-subtracted intensity."""
        return self.get_model("sky_subtracted_intensity" if sky_subtraction else "intensity", return_3d)

    def get_n_gal_model(self):
        """get_model of n_gal."""
        return self.get_model("n_gal")

    def get_cross_model(self, sky_subtraction=False, return_3d=False):
        """get_model of the cross power, or with sky_subtraction of the sky-subtracted cross power."""
        return self.get_model("sky_subtracted_cross" if sky_subtraction else "cross", return_3d)

    def get_models(self):
        """get_model of every tracer in run_pk (SIMPLE returns nothing)."""
        for tracer in self.tracers:
            self.get_model(tracer)

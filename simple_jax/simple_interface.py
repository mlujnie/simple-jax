"""SIMPLE's LognormalIntensityMock (simple/simple.py) on top of the JAX
pipeline simple_jax.mock.IntensityMock: SIMPLE's class name and interface,
so that a script written for SIMPLE runs after changing its import line to

    from simple_jax.simple_interface import LognormalIntensityMock

LognormalIntensityMock takes SIMPLE's input dictionary, or the name of a YAML
file of it, and makes the pipeline self.mock = IntensityMock(input_dict). It
adds only what SIMPLE's class has on top of the pipeline:

* its own inputs: seed_lognormal (drawn as in SIMPLE if not given), out_dir
  and outfile_prefix;
* the results of a mock, kept on the instance in CPU memory (numpy arrays and
  astropy quantities), as SIMPLE's attributes: self.cat (a dictionary of the
  catalog columns), self.intensity_mesh, self.noise_mesh, self.n_gal_mesh and,
  on request, self.matter_mesh and self.velocity_mesh. As in SIMPLE, the
  intensity and noise meshes are quantities in units of the mean intensity:
  their values are of order one and their unit is mean_intensity (e.g.
  3.7e-23 erg/s/cm^2/arcsec^2/AA), so mesh.value is the map divided by the
  mean intensity and mesh.to(lim.unit) the map in the map unit (float32, as
  the mesh: mesh.astype(np.float64).to(lim.unit) before squaring an I_lambda
  map, whose squares are below the float32 range);
* SIMPLE's step methods (run_lognormal_simulation, assign_*,
  get_galaxy_indices, apply_selection_function, paint_*_mesh,
  get_intensity_noise_cube, Pk_multipoles, run): each calls the pure steps of
  self.mock and keeps its result on the instance. The generator is the JAX
  one (simple_jax.lognormal_catalog);
* the files, in SIMPLE's out_dir layout (inputs/, lognormal/,
  lognormal/<rsd|realspace>/, pk/<rsd|realspace>/), all as HDF5
  (save_to_file, from_file, save_galaxy_catalog, read_galaxy_catalog,
  save_power_spectra; see simple_jax.files);
* SIMPLE's other names for what the pipeline has (see
  docs/differences_from_simple.md, "SIMPLE's names").

Every other name is read from the pipeline: lim.box, lim.RSD, lim.lf or
lim.simulate(seed) are lim.mock.box, ... (see __getattr__). The pipeline's
settings cannot be changed after the mock is made, here too: setting one,
e.g. lim.RSD = True, raises an AttributeError (SIMPLE allows it); make a new
mock with the new inputs. The pipeline, the steps and the units are
described in simple_jax.mock; docs/classes.md compares the two classes step
by step.
"""
import os
import warnings

import astropy.units as u
import h5py
import numpy as np

from simple_jax import catalog, gaussian_power, linear_power, lognormal_catalog, mean_intensity, tools
from simple_jax import inputs
from simple_jax.mock import FLUX_UNIT, GALAXY_TRACERS, TRACERS, IntensityMock

import jax.numpy as jnp  # noqa: E402 (after simple_jax, which sets float64)


def simple_input(key, default=None):
    """A property that gives the input `key` as given (evaluated), or
    `default` if it is not given: for SIMPLE's attributes of that name."""
    return property(lambda self: self.mock.input_dict.get(key, default))


def input_file(key):
    """A property that gives the file name given for the input `key` (None
    if it is not a file name): for SIMPLE's attributes <key>_file."""
    def file_name(self):
        value = self.mock.input_dict.get(key)
        return value if isinstance(value, str) else None
    return property(file_name)


class LognormalIntensityMock:
    """SIMPLE's LognormalIntensityMock on top of the pipeline self.mock (an
    IntensityMock), made from SIMPLE's input dictionary or the name of a YAML
    file of it (see the module docstring)."""

    def __init__(self, input_dict):
        if isinstance(input_dict, str):  # the name of a YAML file, as in SIMPLE
            input_dict = tools.yaml_file_to_dictionary(input_dict)
        # SIMPLE's defaults for the output files and the seed, all kept in the
        # inputs so that save_to_file writes them; the seed is drawn as in
        # SIMPLE if not given
        self.out_dir = input_dict.get("out_dir", "./data")
        self.outfile_prefix = input_dict.get("outfile_prefix", "example")
        self.seed_lognormal = input_dict.get("seed_lognormal")
        if isinstance(self.seed_lognormal, str):  # a YAML string: 'None' (as in SIMPLE's test file) or '7'
            seed = inputs.evaluate("seed_lognormal", self.seed_lognormal)
            if seed is not None and (isinstance(seed, bool) or not np.isscalar(seed) or not np.isfinite(seed)
                                     or seed != int(seed)):
                raise ValueError(f"seed_lognormal = {self.seed_lognormal!r} must be a whole number or None")
            self.seed_lognormal = None if seed is None else int(seed)
        if self.seed_lognormal is None:
            self.seed_lognormal = np.random.randint(2**32 - 1)
        self.mock = IntensityMock(dict(input_dict, seed_lognormal=self.seed_lognormal,
                                       out_dir=self.out_dir, outfile_prefix=self.outfile_prefix))
        self.space = "rsd" if self.mock.RSD else "realspace"  # the output subfolder

        # the results of SIMPLE's step methods, kept on the instance (see the module docstring)
        self.cat, self.intensity_mesh, self.noise_mesh, self.n_gal_mesh = {}, None, None, None
        # the intensity mesh that paint_intensity_mesh or from_file made, and its
        # mean intensity as a number in self.mock.unit (see mean_intensity)
        self._painted = (None, None)
        self.matter_mesh, self.velocity_mesh = None, None  # the generator's grids, on request

    @property
    def input_dict(self):
        """The inputs, with the current seed_lognormal, out_dir and
        outfile_prefix (which can be set on this class, unlike the pipeline's
        inputs): what save_to_file writes and copy_info copies, as SIMPLE."""
        return dict(self.mock.input_dict, seed_lognormal=self.seed_lognormal, out_dir=self.out_dir,
                    outfile_prefix=self.outfile_prefix)

    def __getattr__(self, name):
        """A name that this class does not have is read from the pipeline
        self.mock. (Python calls this only for such names, and also when a
        property of this class raises AttributeError: that error then shows
        as the pipeline's missing name.)"""
        # "mock" not made yet (e.g. while the object is copied): no recursion; and Python's
        # own __names__ (e.g. __getstate__ for copy) are this object's, not the pipeline's
        if name == "mock" or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.mock, name)

    def __setattr__(self, name, value):
        """Setting a name of the pipeline (a setting, a step) raises, as in
        IntensityMock: it would hide the pipeline's value, which the steps
        use. Other names (the results, seed_lognormal, out_dir, a subclass's
        own attributes) are set as usual."""
        if "mock" in vars(self) and hasattr(self.mock, name):
            raise AttributeError(f"cannot set {name}: it is a setting of the pipeline, which cannot be "
                                 "changed after the mock is made; make a new mock with the new inputs")
        object.__setattr__(self, name, value)

    # SIMPLE's interface: each step method calls the pure steps of self.mock and
    # keeps its result on the instance, in CPU memory, as SIMPLE's attributes

    def quantities(self, results):
        """The (JAX) arrays of `results` as numpy arrays, with the units of self.mock.units()."""
        unit = self.mock.units()
        return {key: np.asarray(value) * unit[key] if key in unit else np.asarray(value)
                for key, value in results.items()}

    def unpadded(self, results):
        """The first N rows of the arrays of `results` (N galaxies in self.cat), as quantities()."""
        N = len(self.cat["Position"])
        return self.quantities({key: np.asarray(value)[:N] for key, value in results.items()})

    def in_mean_intensity(self, mesh):
        """The intensity or noise mesh `mesh` (a quantity) as numbers in units
        of mean_intensity; None stays None. A mesh that is in that unit (as
        paint_intensity_mesh and get_intensity_noise_cube make it) keeps its
        values; one set by hand in another unit is converted to
        self.mock.unit and divided by the mean intensity in float32, as
        IntensityMock.padded_run does with a given noise mesh."""
        if mesh is None:
            return None
        I_mean = self.mean_intensity
        if not I_mean.value > 0:  # no unit can be made of it
            raise ValueError(f"the mean intensity is {I_mean}, so a mesh cannot be given in units of it: "
                             "with a min_flux mesh it is the mean of intensity_mesh, which must be painted "
                             "and not empty")
        if mesh.unit == u.Unit(I_mean):
            return mesh.value
        # the same JAX division as padded_run's, so that both give the same float32 numbers
        return np.asarray(jnp.asarray(mesh.to_value(self.mock.unit), jnp.float32)
                          / jnp.asarray(I_mean.value).astype(jnp.float32))

    def meshes(self, tracers):
        """The intensity, n_gal and noise meshes as numbers (the intensity and
        the noise in units of mean_intensity), for the P(k) of `tracers`:
        zeros for a mesh that none of them needs (and for no noise); an error
        if one of them needs a mesh that was not painted."""
        needs_I = any(t != "n_gal" for t in tracers)  # the tracers with the intensity map
        for mesh, needed, paint in [(self.intensity_mesh, needs_I, "paint_intensity_mesh"),
                                    (self.n_gal_mesh, any(t in GALAXY_TRACERS for t in tracers),
                                     "paint_galaxy_mesh")]:
            if needed and mesh is None:
                raise ValueError(f"the P(k) of {', '.join(tracers)} need {paint}() first")
        I, noise = [self.in_mean_intensity(mesh) if needs_I else None
                    for mesh in (self.intensity_mesh, self.noise_mesh)]
        n_gal = None if self.n_gal_mesh is None else self.n_gal_mesh.to_value(self.mock.Mpch**-3)
        return [np.zeros(self.mock.N_mesh) if mesh is None else mesh for mesh in [I, n_gal, noise]]

    @property
    def N_gal_detected(self):
        """The number of detected galaxies in the catalog."""
        return int(np.sum(self.cat["detected"]))

    @property
    def mean_intensity(self):
        """The mean intensity I_mean (step 4, IntensityMock.I_mean), a quantity
        in self.mock.unit: the expected one, or, with a min_flux mesh, the
        measured mean of the intensity mesh on the instance (0 without one).
        For the mesh that paint_intensity_mesh or from_file made, that is the
        mean it was divided by, which is kept, since the mean of the divided
        mesh is 1 only to float32 rounding. It is kept as long as
        self.intensity_mesh is that array: after a change of the array in
        place (lim.intensity_mesh[:8] = 0) this is still the painted mean,
        not the mean of the changed mesh; assign a new array
        (lim.intensity_mesh = ...) to have its mean measured."""
        if self.mock.S_lim_mesh is None:
            return float(self.mock.I_mean()) * self.mock.unit
        if self.intensity_mesh is None:
            return 0.0 * self.mock.unit
        if self.intensity_mesh is self._painted[0]:
            return self._painted[1] * self.mock.unit
        return float(np.mean(self.intensity_mesh.to_value(self.mock.unit), dtype=np.float64)) * self.mock.unit

    def run_lognormal_simulation(self, output_velocity=False, output_matter=False):
        """Make the lognormal catalog with the JAX generator for seed_lognormal,
        with N_gal galaxies expected, and keep it in
        self.cat = {Position (Mpc/h), Velocity (km/s)}. The velocities are
        computed in every run, as SIMPLE's lognormal_galaxies does, though only
        RSD uses them.

        Without input_pk_filename or f_growth_filename, P(k) and f(k) are
        computed from the cosmology with n_s and lnAs (simple_jax.linear_power;
        A_s at 0.05/Mpc, not SIMPLE's 0.002/Mpc) and saved to
        out_dir/inputs/<outfile_prefix>_pk.h5. With input_pk_filename, only
        the computed f(k) is used, and the saved P is NaN if n_s or lnAs is
        not given.

        As lognormal_galaxies does for SIMPLE, it writes the generator's tables
        to out_dir/inputs/ (<outfile_prefix>_Rh_xi.h5, _pkG.h5 and _mpkG.h5;
        the galaxies' P_G is also kept in self.pkG). On request it also keeps
        and writes two fields on the mesh (the generator's grid):
        * output_matter: the lognormal matter density delta_m, in
          self.matter_mesh and in
          out_dir/lognormal/<outfile_prefix>_density_lognormal_rlz0.h5;
        * output_velocity: the velocity field, of shape (n_0, n_1, n_2, 3) in
          km/s, in self.velocity_mesh and in
          out_dir/lognormal/<outfile_prefix>_velocity_lognormal_rlz0.h5.
        The file names are SIMPLE's, the files HDF5 (see
        simple_jax.files.save_datasets)."""
        from simple_jax import files  # here, since files imports this module

        pk, f_table, aH, computed = self.mock.generator_inputs()
        if computed is not None:
            linear_power.save_tables(self.output_filename("inputs", "_pk.h5"), *computed)
        # the Gaussian tables, written as lognormal_galaxies writes them (h is astropy's littleh)
        (r, xi), self.pkG, mpkG = tables = gaussian_power.gaussian_power_tables(*pk, self.mock.bias)
        files.save_datasets(self.output_filename("inputs", "_Rh_xi.h5"),
                            {"r": (r, "Mpc / littleh"), "xi": (xi, "")})
        for ending, (k_G, P_G) in [("_pkG.h5", self.pkG), ("_mpkG.h5", mpkG)]:
            files.save_datasets(self.output_filename("inputs", ending),
                                {"k": (k_G, "littleh / Mpc"), "P_G": (P_G, "Mpc3 / littleh3")})
        # the catalog, and the matter density and velocity grids only on request
        # (each grid is as large as one or three meshes), on the mesh itself:
        # N_mesh cells in box_size, which is L_box in their files
        box, x, v, grids = lognormal_catalog.from_tables(tables, self.mock.N_mesh, self.mock.box,
                                                         self.mock.N_gal, self.seed_lognormal, f_table, aH)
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
        cat = self.mock.padded(self.cat, ["Position", "Velocity"])
        self.cat.update(self.unpadded(self.mock.redshifts(cat["Position"], cat.get("Velocity"), single)))

    def assign_single_redshift(self):
        """As assign_redshift_along_axis, with z_mid for every galaxy."""
        self.assign_redshift_along_axis(single=True)

    def assign_luminosity(self):
        """Draw each galaxy's luminosity from the luminosity function with
        seed_lognormal, into self.cat["luminosity"]."""
        L = self.mock.luminosities(self.seed_lognormal, catalog.padded_size(len(self.cat["Position"])))
        self.cat.update(self.unpadded({"luminosity": L}))  # the first N, as for N rows

    def assign_flux(self):
        """Compute each galaxy's flux from its luminosity and cosmo_redshift,
        into self.cat["flux"]."""
        cat = self.mock.padded(self.cat, ["luminosity", "cosmo_redshift"])
        self.cat.update(self.unpadded({"flux": catalog.flux(cat["luminosity"], cat["cosmo_redshift"],
                                                            self.mock.cosmo)}))

    def get_galaxy_indices(self, position, indices):
        """Store the cell of each galaxy at self.cat[position] (e.g.
        "RSD_Position") in self.cat[indices] (e.g. "RSD_indices")."""
        cat = self.mock.padded(self.cat, [position])
        self.cat.update(self.unpadded({indices: self.mock.cells(cat[position])}))

    def apply_selection_function(self):
        """Store whether each galaxy is detected (step 2) in
        self.cat["detected"]. With a min_flux mesh this needs the cells of
        get_galaxy_indices first."""
        cat = self.mock.padded(self.cat, ["flux", "cosmo_redshift", "realspace_indices", "RSD_indices"])
        self.cat.update(self.unpadded({"detected": self.mock.detect(cat, self.seed_lognormal)}))

    def paint_intensity_mesh(self, position=None):
        """Paint the smoothed intensity mesh of the galaxies at
        self.cat[position] (by default RSD_Position with RSD, else Position)
        into self.intensity_mesh, and return it: a quantity in units of the
        mean intensity, as in SIMPLE (see the module docstring)."""
        position = position or ("RSD_Position" if self.mock.RSD else "Position")
        cat = self.mock.padded(self.cat, [position, "luminosity", "cosmo_redshift", "detected"])
        I, I_mean = self.mock.intensity_map(cat, self.mock.cells(cat[position]))
        if not float(I_mean) > 0:  # the mesh would be 0 / 0, and no unit can be made of 0
            raise ValueError(f"the mean intensity is {float(I_mean)} {self.mock.unit}, so the intensity mesh "
                             "cannot be given in units of it: no galaxy is in the intensity map "
                             "(see galaxy_selection and the flux limit)")
        self.intensity_mesh = np.asarray(I) * u.Unit(float(I_mean) * self.mock.unit)
        self._painted = (self.intensity_mesh, float(I_mean))
        return self.intensity_mesh

    def paint_galaxy_mesh(self, position=None):
        """Paint the n_gal mesh of the galaxies at self.cat[position] (by
        default RSD_Position with RSD, else Position) into self.n_gal_mesh,
        and return it."""
        position = position or ("RSD_Position" if self.mock.RSD else "Position")
        cat = self.mock.padded(self.cat, [position, "detected"])
        self.n_gal_mesh = np.asarray(self.mock.galaxy_map(cat, self.mock.cells(cat[position]))) * self.mock.Mpch**-3
        return self.n_gal_mesh

    def get_intensity_noise_cube(self):
        """Draw the pixel noise with seed_lognormal into self.noise_mesh, a
        quantity in units of the mean intensity, as the intensity mesh
        (nothing is done without sigma_noise)."""
        if self.mock.sigma_noise is not None:
            I_mean = self.mean_intensity
            if not I_mean.value > 0:  # no unit can be made of it
                raise ValueError(f"the mean intensity is {I_mean}, so the noise cannot be given in units of it: "
                                 "with a min_flux mesh it is the mean of intensity_mesh, so call "
                                 "paint_intensity_mesh first")
            noise_I = self.mock.noise_cube(self.seed_lognormal, I_mean.value)  # in units of I_mean
            self.noise_mesh = np.asarray(noise_I) * u.Unit(I_mean)

    def Pk_multipoles(self, tracer="intensity", save=False):
        """k (h/Mpc), P0 and P2 ((Mpc/h)^3 times u_I^2, u_I or 1 for intensity,
        cross or n_gal, with u_I = <I>: the maps are divided by their mean)
        of the tracer from the meshes on the instance; with save also added to
        out_dir/pk/<rsd|realspace>/<outfile_prefix>_pk.h5."""
        P = self.mock.multipoles(*self.meshes([tracer]), tracers=[tracer])
        if save:
            self.save_power_spectra(P)
        return tuple(np.asarray(P[key]) for key in ["k", tracer + "_P0", tracer + "_P2"])

    def save_power_spectra(self, P):
        """Add the P(k) of `P` (as multipoles returns them) to SIMPLE's file of them,
        out_dir/pk/<rsd|realspace>/<outfile_prefix>_pk.h5."""
        from simple_jax import files  # here, since files imports this module

        files.save_power_spectra(self, dict(P, mean_intensity=self.mean_intensity.to_value(self.mock.unit)),
                                 self.output_filename(os.path.join("pk", self.space), "_pk.h5"))

    def save_to_file(self, filename, catalog_filename=None):
        """Save the inputs and the meshes in SIMPLE's file format, and the
        catalog to catalog_filename if given (see simple_jax.files)."""
        from simple_jax import files

        results = self.mock.numbers(dict(self.cat, n_gal_mesh=self.n_gal_mesh, mean_intensity=self.mean_intensity))
        results.update(intensity_mesh=self.in_mean_intensity(self.intensity_mesh),
                       noise_mesh=self.in_mean_intensity(self.noise_mesh))
        files.save_to_file(self, results, filename, catalog_filename)

    @classmethod
    def from_file(cls, filename, catalog_filename=None):
        """The mock of a file of save_to_file or of SIMPLE's save_to_file, with
        its meshes, and its catalog from catalog_filename if given. Text
        attributes are read as numbers, quantities or file names, never as
        Python expressions (SIMPLE reads them with eval)."""
        from simple_jax import files

        lim, results = files.from_file(filename, catalog_filename)
        results = lim.quantities(results)
        # the file's mean intensity is the unit of its intensity and noise meshes
        I_mean = results.pop("mean_intensity", None)
        lim.intensity_mesh, lim.noise_mesh, lim.n_gal_mesh = [results.pop(key, None) for key in files.MESHES]
        if lim.intensity_mesh is not None:
            lim.intensity_mesh = lim.intensity_mesh * u.Unit(I_mean)
            lim._painted = (lim.intensity_mesh, I_mean.to_value(lim.mock.unit))
        if lim.noise_mesh is not None:
            lim.noise_mesh = lim.noise_mesh * u.Unit(I_mean)
        lim.cat = results
        return lim

    def save_galaxy_catalog(self, cat=None, keys=("Position", "Velocity"), filename="{}_catalog.h5",
                            galaxy_selection="detected"):
        """Save the columns `keys` of the catalog (self.cat if cat is None) of
        all, the detected or the undetected galaxies, as SIMPLE; a {} in the
        filename is filled with galaxy_selection."""
        from simple_jax import files

        cat = self.mock.numbers(self.cat if cat is None else cat)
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
        position = "RSD_Position" if self.mock.RSD else "Position"
        if not skip_lognormal:
            self.run_lognormal_simulation()
            self.assign_redshift_along_axis(single=self.mock.single_redshift)
            self.assign_luminosity()
            self.assign_flux()
            self.get_galaxy_indices("Position", "realspace_indices")
            if self.mock.RSD:
                self.get_galaxy_indices("RSD_Position", "RSD_indices")
            self.apply_selection_function()
        if any(t != "n_gal" for t in self.mock.tracers):  # the tracers with the intensity map
            self.paint_intensity_mesh(position)
            self.get_intensity_noise_cube()
        if any(t in GALAXY_TRACERS for t in self.mock.tracers):
            self.paint_galaxy_mesh(position)
        if save_meshes:
            self.catalog_filename = self.output_filename("lognormal", "_lognormal_rlz0.h5")
            self.save_to_file(self.output_filename(os.path.join("lognormal", self.space), "_lim_instance.h5"),
                              self.catalog_filename)
        P = self.mock.multipoles(*self.meshes(self.mock.tracers))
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
        """{tracer: whether its P(k) is computed} for all five tracers (self.mock.tracers)."""
        return {t: t in self.mock.tracers for t in TRACERS}

    @property
    def obs_mask(self):
        """The mask (self.mock.mask): None or an array of shape N_mesh."""
        return self.mock.mask

    @property
    def nu_restframe(self):
        """The rest frequency nu_0 in Hz: None for an I_lambda map (SIMPLE sets
        it to c / lambda_0 for a T_b map only once it paints the map)."""
        return None if self.mock.nu_0 is None else self.mock.nu_0 * u.Hz

    @property
    def nuObs_mean(self):
        """The observed frequency nu_0 / (1 + z_mid) in Hz (None for an I_lambda map)."""
        return None if self.mock.nu_0 is None else self.mock.nu_0 / (1 + self.mock.z_mid) * u.Hz

    @property
    def detection_probability(self):
        """p(r), the probability to detect a galaxy of flux r S_lim, linear in
        the table and 0 below it, 1 above it; None without it or without a
        min_flux mesh (SIMPLE keeps it without a mesh too, but uses it only with one)."""
        if self.mock.p_table is None:
            return None
        return lambda r: np.interp(r, *self.mock.p_table, left=0.0, right=1.0)

    @property
    def min_flux(self):
        """The flux limit S_lim in erg/s/cm^2: a number, a function of z (from
        a table), a mesh of shape N_mesh, or None. With limit_ngal it is the
        S_lim of the box (SIMPLE sets it in apply_selection_function)."""
        if self.mock.S_lim_mesh is not None:
            return self.mock.S_lim_mesh * FLUX_UNIT
        if self.mock.S_lim_table is not None:
            return lambda z: np.asarray(self.mock.flux_limit(jnp.asarray(z, dtype=float))) * FLUX_UNIT
        return None if self.mock.S_lim is None else self.mock.S_lim * FLUX_UNIT

    @property
    def min_flux_is_mesh(self):
        """Whether the flux limit is a mesh, one S_lim per cell."""
        return self.mock.S_lim_mesh is not None

    def sigma_par(self):
        """The smoothing length along the line of sight, in Mpc/h (0: none)."""
        return self.mock.s_par * self.mock.Mpch

    def sigma_perp(self):
        """The smoothing length across the line of sight, in Mpc/h (0: none)."""
        return self.mock.s_perp * self.mock.Mpch

    def copy_info(self):
        """A new mock with the same inputs."""
        return type(self)(self.input_dict)

    def _convert_input_dictionary(self, data):
        """The string values of `data` evaluated, as in __init__ (in place, and returned)."""
        data.update({key: inputs.evaluate(key, value, self.mock.astropy_cosmo) for key, value in data.items()})
        return data

    # the box
    @property
    def voxel_length(self):
        """The side lengths of a cell, in Mpc/h."""
        return self.mock.box_size / np.array(self.mock.N_mesh)

    @property
    def voxel_volume(self):
        """The volume of a cell, in (Mpc/h)^3 (the mock's V_cell with its unit)."""
        L = self.voxel_length
        return L[0] * L[1] * L[2]

    @property
    def k_Nyquist(self):
        """The Nyquist wavenumber pi / voxel_length along each axis, in h/Mpc."""
        return np.pi / self.voxel_length

    @property
    def redshift_mesh_axis(self):
        """The redshift of each slice along the line of sight (slice_redshifts)."""
        return np.asarray(self.mock.slice_redshifts())

    @property
    def mean_redshift(self):
        """The mean of the slice redshifts."""
        return np.mean(self.redshift_mesh_axis)

    @property
    def minimum_distance(self):
        """The comoving distance D(z_mid - dz) of the near side of the box, in Mpc/h."""
        return self.mock.astropy_cosmo.comoving_distance(self.mock.z_mid - self.mock.delta_redshift).to(self.mock.Mpch)

    def get_comoving_distance_per_delta_z(self, mean_z, delta_z):
        """D(mean_z + delta_z) - D(mean_z - delta_z), in Mpc."""
        D = self.mock.astropy_cosmo.comoving_distance
        return D(mean_z + delta_z) - D(mean_z - delta_z)

    # the luminosity function and the input P(k)
    def luminosity_function(self, L):
        """dn/dL in Mpc^-3 per luminosity_unit at L (in luminosity_unit),
        interpolated in log L and log dn/dL, and extrapolated beyond the table."""
        return np.asarray(mean_intensity.luminosity_function(jnp.asarray(L, dtype=float), self.mock.lf))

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
        if self.mock.input_pk_filename is not None:
            k_table, P_table = np.loadtxt(self.mock.input_pk_filename, unpack=True)[:2]
        else:
            with h5py.File(self.output_filename("inputs", "_pk.h5"), "r") as f:
                k_table, P_table = f["k"][:], f["P"][:]
        return np.interp(k, k_table, P_table) * self.mock.Mpch**3

    # the means
    @property
    def n_bar_gal_mesh(self):
        """The mean of the n_gal mesh in (h/Mpc)^3 (None without it)."""
        return None if self.n_gal_mesh is None else np.mean(self.n_gal_mesh).to(self.mock.Mpch**-3)

    @property
    def n_gal_detected(self):
        """The number density of the detected galaxies in the catalog, in (h/Mpc)^3."""
        return (self.N_gal_detected / self.mock.box_volume).to(self.mock.Mpch**-3)

    def intensity_per_luminosity_density(self, redshifts):
        """The map (self.mock.unit) that a luminosity density of 1 erg/s/Mpc^3 gives at redshifts z."""
        z = jnp.asarray(redshifts, dtype=float)
        return np.asarray(self.mock.intensity(1.0, z, 1.0)) * self.mock.unit / (u.erg / u.s / u.Mpc**3)

    def mean_selected_luminosity_moment(self, L_limits, galaxy_selection, m):
        """For a min_flux mesh: int L^m dn/dL over the 'detected' or
        'undetected' galaxies, in Mpc^-3 luminosity_unit^m, averaged over
        cells with the luminosity limits L_limits (in luminosity_unit), with
        the detection probability (mean_intensity.mesh_moment_per_slice)."""
        L_lim = jnp.reshape(jnp.asarray(L_limits, dtype=float), (1, -1))  # one slice
        return float(mean_intensity.mesh_moment_per_slice(L_lim, galaxy_selection, m, self.mock.lf,
                                                          *self.mock.thresholds)[0])

    def mean_intensity_per_redshift(self, redshifts, galaxy_selection="all", tracer="intensity",
                                    use_mesh_means=True):
        """The expected mean intensity I(z) (tracer 'intensity', in self.mock.unit) or
        n_bar(z) ('n_gal', in (h/Mpc)^3) of the selection at `redshifts`. With a
        min_flux mesh it is the measured mean of each slice of the painted mesh
        if use_mesh_means, else the expected one from the mesh and p(r) (as
        step 4), and `redshifts` must be the slice redshifts."""
        if tracer not in ("intensity", "n_gal"):
            raise ValueError("tracer must be 'intensity' or 'n_gal'")
        if self.mock.S_lim_mesh is not None and use_mesh_means:
            if tracer == "intensity":  # the mesh is in units of the mean intensity
                return np.mean(self.intensity_mesh.to(self.mock.unit), axis=(1, 2))
            return np.mean(self.n_gal_mesh, axis=(1, 2))
        z = jnp.asarray(redshifts, dtype=float)
        if self.mock.S_lim_mesh is not None and galaxy_selection != "all":
            if z.shape != (self.mock.N_mesh[0],):  # as SIMPLE asserts
                raise ValueError("with a min_flux mesh, redshifts must be one per slice")
            S_lim = self.mock.S_lim_mesh
            if np.all(S_lim == S_lim[:, :1, :1]):  # the same across each slice: one cell per slice
                S_lim = S_lim[:, :1, :1]  # (gives the same, much faster), as mesh_n_bar
            L_lim = mean_intensity.mesh_luminosity_limits(z, S_lim, self.mock.lf, self.mock.cosmo)
            m = 1 if tracer == "intensity" else 0  # rho_L or n_bar
            mean = mean_intensity.mesh_moment_per_slice(L_lim, galaxy_selection, m, self.mock.lf, *self.mock.thresholds)
            rho_L = mean * self.mock.lf["unit"]  # erg/s/Mpc^3 (for the intensity)
        elif tracer == "n_gal":
            mean = mean_intensity.mean_per_redshift(z, "n_gal", galaxy_selection, self.mock.lf, self.mock.cosmo,
                                                    self.mock.flux_limit(z))  # 1/Mpc^3
        else:
            rho_L = mean_intensity.luminosity_density(z, galaxy_selection, self.mock.lf, self.mock.cosmo,
                                                      self.mock.flux_limit(z))
        if tracer == "n_gal":
            # the luminosity function gives it in 1/Mpc^3; n in (h/Mpc)^3 = n in 1/Mpc^3 / h^3
            return np.asarray(mean) / self.mock.astropy_cosmo.h**3 * self.mock.Mpch**-3
        return np.asarray(self.mock.intensity(rho_L, z, 1.0)) * self.mock.unit  # the intensity of rho_L in 1 Mpc^3

    @property
    def mean_intensity_per_redshift_mesh(self):
        """The expected I(z) of each slice (as mean_intensity_per_redshift), of shape (N_mesh[0], 1, 1)."""
        return self.mean_intensity_per_redshift(self.redshift_mesh_axis, self.mock.galaxy_selection["intensity"],
                                                "intensity")[:, None, None]

    @property
    def mean_ngal_per_redshift_mesh(self):
        """The expected n_bar(z) of each slice (with a min_flux mesh, from the mesh
        and p(r), not measured), of shape (N_mesh[0], 1, 1)."""
        return self.mean_intensity_per_redshift(self.redshift_mesh_axis, self.mock.galaxy_selection["n_gal"],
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


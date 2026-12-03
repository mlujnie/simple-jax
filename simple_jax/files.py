"""Save and load the JAX pipeline's inputs and results in SIMPLE's file
formats (simple/simple.py), so that SIMPLE reads what simple-jax writes and
the other way round:

* save_to_file / from_file: the input parameters, the meshes and the mask in
  one HDF5 file, as LognormalIntensityMock.save_to_file / from_file,
* save_galaxy_catalog / read_galaxy_catalog: the catalog columns, as
  SIMPLE's save_galaxy_catalog / read_galaxy_catalog,
* save_power_spectra / read_power_spectra: k and P0, P2 of each tracer, as
  Pk_multipoles(save=True) writes them.

SIMPLE's mock file has
* as attributes: the parameters with one value, numbers and file names as
  they are, quantities as text ("1e+41 erg / s");
* as datasets with a "unit" attribute: the quantities with more values
  (box_size, the meshes, a min_flux or sigma_noise mesh, mean_intensity);
  the mask "obs_mask" without a unit. The intensity and noise meshes are
  in units of the mean intensity, as SIMPLE writes them: numbers of order
  one, whose "unit" attribute is the mean intensity as text (e.g.
  "3.66e-23 erg / (Angstrom s arcsec2 cm2)", here with all digits, in
  SIMPLE with six). So the map in the map unit is the dataset times its
  unit, as for every dataset, and also the dataset times mean_intensity;
* as groups: the cosmology "astropy_cosmo" (one dataset per parameter of
  astropy's table of it, with its unit and description, and the class in
  the group's attributes), the luminosity function "luminosity_function"
  (datasets "luminosity", in luminosity_unit, and "luminosity_function",
  dn/dL in Mpc^-3 per luminosity_unit), and the dictionaries
  "galaxy_selection" and "run_pk" (as attributes).

SIMPLE writes every attribute of its instance; here only the input
parameters are written, which is all SIMPLE's from_file reads, since it
makes a new instance from them. Units are written as text, str(unit). In
the astropy of SIMPLE's Python 3.8, Mpc/h is a unit with a scale, written
with 6 significant digits ("1.47798 Mpc"), so in SIMPLE's own files the
positions come back 1e-6 off. In a recent astropy, as next to the JAX code,
Mpc/h is the quantity 1.4779781259237363 Mpc, so positions are written in
Mpc and come back to the last digit (multiplied by 1/h and divided back:
3e-16).

Differences from SIMPLE's save_to_file, so that a loaded mock is the same mock:
* results holding NaN are not saved (refuse_nan), where SIMPLE saves them:
  a mesh, the mean intensity, a catalog column, or a P(k) in a k bin with
  modes (empty k bins are NaN in SIMPLE too, and are saved as they are);
* the luminosity function is written as the table it was given (L and
  dn/dL), not evaluated on 10,000 luminosities between Lmin and 1e10 Lmin;
  both are interpolated in log L and log dn/dL when read;
* selection_function (the detection probability p(flux / min_flux) of a
  min_flux mesh) is written as its file name. SIMPLE does not write it,
  so its from_file loses p, and the expected n_gal per slice that the
  n_gal map is divided by comes out about 4 % low (see docs/port_notes.md);
* the flux limit derived from a limit_ngal number is written as min_flux (a
  number), where SIMPLE writes it as a table <filename>_min_flux.ecsv; SIMPLE
  derives it only when it selects the galaxies, so from limit_ngal alone a
  loaded SIMPLE mock would have no flux limit;
* inputs given as Python functions are written as the tables or meshes the
  mock made of them (see simple_jax.mock): the luminosity function as its
  table, sigma_noise(z) as the sigma mesh, and a flux-limit table of z made
  from min_flux(z) or limit_ngal(z) as min_flux in the table file
  <filename>_min_flux.ecsv, as SIMPLE writes one from a limit_ngal table
  (SIMPLE cannot save these functions). A sigma_noise table of z is written
  as the sigma mesh too (SIMPLE writes its file name).

Units in the results dictionary are those of simple_jax.mock: the
intensity and noise meshes are numbers in units of mean_intensity.
"""
import os
import warnings

import astropy.units as u
import h5py
import numpy as np
from astropy.cosmology import Cosmology
from astropy.table import Table

from simple_jax.inputs import FILE_OR_VALUE_KEYS, KNOWN_KEYS, TEXT_KEYS
from simple_jax.mock import FLUX_UNIT, TRACERS
from simple_jax.simple_interface import LognormalIntensityMock

MESHES = ["intensity_mesh", "noise_mesh", "n_gal_mesh"]
CATALOG_KEYS = ["Position", "RSD_Position", "Velocity", "cosmo_redshift", "RSD_redshift",
                "luminosity", "detected", "flux", "realspace_indices", "RSD_indices"]


def write_quantity(f, key, quantity):
    """A quantity as a dataset with its unit (SIMPLE's form for more than one value)."""
    f[key] = quantity.value
    f[key].attrs["unit"] = str(quantity.unit)


def without_h(quantity):
    """The quantity in its unit with every mock.Mpch (the unit named
    "(Mpc/h)", which astropy cannot read back from text) replaced by Mpc:
    128 (Mpc/h) with h = 0.6766 is returned as 189.18... Mpc. Other
    quantities are returned as they are."""
    bases = [u.Mpc if getattr(base, "name", None) == "(Mpc/h)" else base for base in quantity.unit.bases]
    if bases == list(quantity.unit.bases):
        return quantity
    unit = u.dimensionless_unscaled
    for base, power in zip(bases, quantity.unit.powers):
        unit = unit * base**power
    return quantity.to(unit)


def read_quantity(dataset):
    """A dataset with a unit attribute as a quantity."""
    return u.Quantity(dataset[()], dataset.attrs["unit"])


def save_datasets(filename, datasets):
    """Write {name: (array, unit string)} to an HDF5 file in SIMPLE's layout, one
    dataset per quantity with its unit in attrs["unit"], as the generator's files
    (LognormalIntensityMock.run_lognormal_simulation). A unit with h is in
    astropy's littleh, as in simple_jax.linear_power.save_tables, so read it
    inside `with u.add_enabled_units(astropy.cosmology.units)`."""
    with h5py.File(filename, "w") as f:
        for key, (value, unit) in datasets.items():
            f[key] = np.asarray(value)
            f[key].attrs["unit"] = unit


def refuse_nan(arrays):
    """Raise a ValueError if an array of {name: array} holds NaN, before
    anything is written. A compiled simulate (jax.jit, or run_batch before it
    runs again) whose catalog had fewer rows than galaxies returns NaN maps
    and P(k) (simple_jax.mock.IntensityMock.simulate); a file of them would
    look like a mock but hold none. None (a mesh not made) is skipped."""
    for key, value in arrays.items():
        if value is not None and np.isnan(np.asarray(value)).any():
            raise ValueError(f"{key} holds NaN, so it is not saved. If it comes from a compiled "
                             "simulate, its catalog had too few rows: see IntensityMock.simulate.")


def units(mock):
    """The units of the results' meshes and catalog columns in the files:
    those of simple_jax.mock, with Mpc/h as the quantity in Mpc that a recent
    astropy makes of it, so that positions are written in Mpc (see above)."""
    Mpch = u.Mpc / mock.astropy_cosmo.h
    return dict(mock.units(), Position=Mpch, RSD_Position=Mpch)


def save_to_file(mock, results, filename, catalog_filename=None, seed=None):
    """Save the mock's inputs and the meshes of `results` (what
    mock.run_from_catalog returns) in SIMPLE's format, and the catalog to
    catalog_filename if given. `results` of a partial run may hold only some
    meshes: only what it holds is written; an intensity or noise mesh needs
    mean_intensity, which they are in units of (IntensityMock.intensity_map
    returns it with the mesh). `seed` is
    the seed_lognormal of the results, written instead of the inputs' one
    (IntensityMock takes the seed as an argument, so its inputs may hold
    another seed or none). Raises a ValueError, and writes nothing, if what
    it would write of `results` holds NaN (refuse_nan) or an intensity or
    noise mesh comes without mean_intensity."""
    written = ["mean_intensity"] + MESHES + (CATALOG_KEYS if catalog_filename is not None else [])
    refuse_nan({key: results[key] for key in written if key in results})
    for key in MESHES[:2]:  # checked before the file is opened, so that nothing is written
        if np.ndim(results.get(key)) == 3 and results.get("mean_intensity") is None:
            raise ValueError(f"{key} is in units of mean_intensity, so `results` must hold mean_intensity too")
    unit = units(mock)
    inputs = dict(mock.input_dict) if seed is None else dict(mock.input_dict, seed_lognormal=seed)
    with h5py.File(filename, "w") as f:
        for key, value in inputs.items():
            if value is None:
                continue
            elif key == "cosmology":  # astropy's table of the cosmology, as SIMPLE
                group = f.create_group("astropy_cosmo")
                table = Table(mock.astropy_cosmo)
                for name in table.colnames:
                    if table[name].dtype.kind in "OSU":  # the name: not needed to make it
                        continue
                    group[name] = np.asarray(table[name][0], dtype=float)
                    group[name].attrs["unit"] = str(table[name].unit)
                    group[name].attrs["description"] = str(table[name].description)
                group.attrs.update(table.meta)
            elif key == "luminosity_function":  # the table, L in luminosity_unit
                f["luminosity_function/luminosity"] = np.asarray(mock.lf["L"])
                f["luminosity_function/luminosity_function"] = np.asarray(mock.lf["phi"])
            elif key == "obs_mask":
                f["obs_mask"] = mock.mask
            elif key == "min_flux" and mock.S_lim_mesh is not None:
                write_quantity(f, key, mock.S_lim_mesh * FLUX_UNIT)
            elif key == "sigma_noise":  # a mesh as a dataset, a number as text, as SIMPLE
                sigma = mock.sigma_noise * mock.unit
                if np.size(sigma) > 1:
                    write_quantity(f, key, sigma)
                else:  # SIMPLE's from_file cannot read a dataset with one value
                    f.attrs[key] = str(sigma)
            elif callable(value):  # min_flux(z) or limit_ngal(z): their S_lim table below
                continue
            elif isinstance(value, dict):  # galaxy_selection, run_pk
                f.create_group(key).attrs.update(value)
            # a quantity in mock.Mpch (such as another mock's box_size) is written in Mpc
            elif isinstance(value, u.Quantity) and value.size > 1:
                write_quantity(f, key, without_h(value))
            elif isinstance(value, u.Quantity):
                f.attrs[key] = str(without_h(value))
            else:  # numbers, booleans, file names
                f.attrs[key] = value
        if mock.input_dict.get("min_flux") is None and mock.S_lim is not None:
            # the flux limit derived from limit_ngal, as SIMPLE's save_to_file writes its
            # table: SIMPLE derives it only when it selects the galaxies, so it needs it
            f.attrs["min_flux"] = str(mock.S_lim * FLUX_UNIT)
        if mock.S_lim_table is not None and not isinstance(mock.input_dict.get("min_flux"), str):
            # a table of S_lim(z) from min_flux(z) or limit_ngal(z), in SIMPLE's table file
            table_filename = os.path.splitext(filename)[0] + "_min_flux.ecsv"
            Table({"redshift": mock.S_lim_table[0], "min_flux": mock.S_lim_table[1] * FLUX_UNIT}).write(
                table_filename, format="ascii.ecsv", overwrite=True)
            f.attrs["min_flux"] = table_filename
        if "mean_intensity" in results:
            write_quantity(f, "mean_intensity", results["mean_intensity"] * unit["mean_intensity"])
        for key in MESHES:  # the noise mesh only if there is noise; SIMPLE also reads none
            if np.ndim(results.get(key)) != 3:
                continue
            if key == "n_gal_mesh":
                # the numbers as they are, in (h/Mpc)^3 = h^3 Mpc^-3; their unit is
                # written as the number h^3 with all its digits times Mpc-3, such
                # as "0.30973906309599997 Mpc-3", which astropy (also SIMPLE's)
                # reads back: str(unit) would keep six digits
                f[key] = np.asarray(results[key])
                f[key].attrs["unit"] = f"{mock.astropy_cosmo.h**3} Mpc-3"
                continue
            # the intensity and noise meshes are in units of the mean intensity:
            # that is their unit, written as text with all its digits
            # (str(unit) would keep six), as in save_power_spectra
            f[key] = np.asarray(results[key])
            f[key].attrs["unit"] = str(float(results["mean_intensity"]) * unit["mean_intensity"])
    if catalog_filename is not None:
        save_galaxy_catalog(mock, results, catalog_filename)


def text_attribute(key, value, filename):
    """The attribute `key` of a mock file as an input: a value that is not
    text, and the text of a key that takes text (inputs.TEXT_KEYS), as they
    are; other text as the number or the quantity it spells (save_to_file
    writes a quantity with one value as str(quantity), e.g. '1215.67
    Angstrom', which astropy's unit reader reads), or as the name of a table
    file that exists (min_flux, limit_ngal, sigma_noise). Any other text
    raises a ValueError: a data file holds values, so nothing in it is read
    as an expression (inputs.parse), and nothing can reach Python's eval."""
    if not isinstance(value, str) or key in TEXT_KEYS or key not in KNOWN_KEYS:
        return value
    try:
        return float(value)
    except ValueError:
        pass
    try:
        return u.Quantity(value)
    except Exception as error:
        if key in FILE_OR_VALUE_KEYS and os.path.exists(value):
            return value
        file = " nor the name of an existing file" if key in FILE_OR_VALUE_KEYS else ""
        raise ValueError(f"the attribute {key} = {value!r} of {filename} is neither a number nor a "
                         f"quantity{file}: {error}") from None


def from_file(filename, catalog_filename=None):
    """Load a file of save_to_file or of SIMPLE's save_to_file: returns the
    mock (simple_jax.simple_interface.LognormalIntensityMock) and a
    dictionary of the meshes and mean_intensity (and the catalog columns of
    catalog_filename) in the units of simple_jax.mock: the intensity and
    noise meshes in units of the file's mean_intensity, whatever unit the
    file has them in (SIMPLE's, or simple-jax's before 2026-11-20, which
    wrote them in the map unit). A text attribute is read as a number, a
    quantity or a file name (text_attribute), never as a Python expression
    (SIMPLE reads it with eval)."""
    with h5py.File(filename, "r") as f:
        # the parameters with one value
        d = {key: text_attribute(key, value, filename) for key, value in f.attrs.items()}
        for key, item in f.items():
            if key == "astropy_cosmo":
                table = Table()
                for name, dataset in item.items():
                    if dataset.attrs.get("unit") is None:  # SIMPLE's text entries (the name)
                        continue
                    value = np.asarray(dataset[()])[None]  # one row
                    table[name] = value if dataset.attrs["unit"] == "None" else \
                        u.Quantity(value, dataset.attrs["unit"])
                table.meta.update(item.attrs)
                d["cosmology"] = Cosmology.from_format(table, format="astropy.table")
            elif key == "luminosity_function":
                d[key] = Table({"L": item["luminosity"][:],
                                "dn/dL": item["luminosity_function"][:]})
            elif key in ["galaxy_selection", "run_pk"]:
                d[key] = dict(item.attrs)
            elif key == "obs_mask":
                d[key] = item[()]
            elif key not in MESHES + ["mean_intensity"] and "unit" in item.attrs:
                d[key] = read_quantity(item)  # box_size, a min_flux or sigma_noise mesh
        # SIMPLE's save_to_file also writes the attributes of its class that are
        # not inputs (the cell size, the output subfolder, ...), and its class
        # ignores them when the file is loaded. Here an unknown key raises
        # (simple_jax.inputs), so only the inputs are kept (without the keys
        # that simple-jax dropped, such as verbose, which do nothing)
        d = {key: value for key, value in d.items() if key in KNOWN_KEYS}
        # A file also holds values that the saved mock derived (the min_flux
        # that it computed from limit_ngal; in SIMPLE's files nu_restframe next
        # to lambda_restframe), so the warnings about keys that are given but
        # not used would blame the user for what the file's writer did: they
        # are switched off while the file's inputs are read. The errors (a
        # switch that is not a boolean, an unknown tracer) stay.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="the input '.*' is given but not used")
            mock = LognormalIntensityMock(d)
        unit = units(mock)
        results = {key: read_quantity(f[key]).to_value(unit[key])
                   for key in ["n_gal_mesh", "mean_intensity"] if key in f}
        if "n_gal_mesh" in results:  # float32 as it was written: the conversion is in float64
            results["n_gal_mesh"] = results["n_gal_mesh"].astype(f["n_gal_mesh"].dtype)
        for key in MESHES[:2]:  # the intensity and noise meshes, in units of the mean intensity
            if key in f:
                if "mean_intensity" not in f:
                    raise ValueError(f"{filename} has {key} but no mean_intensity, which it is returned in units of")
                results[key] = read_quantity(f[key]).to_value(u.Unit(read_quantity(f["mean_intensity"])))
    if catalog_filename is not None:
        results.update(read_galaxy_catalog(mock, catalog_filename))
    return mock, results


def save_galaxy_catalog(mock, catalog, filename, galaxy_selection="all", keys=CATALOG_KEYS):
    """Save the catalog columns `keys` of `catalog` (what mock.run_from_catalog
    returns; by default those SIMPLE's save_to_file saves) of all, the
    detected or the undetected galaxies. Raises a ValueError, and writes
    nothing, if a column holds NaN (refuse_nan)."""
    refuse_nan({key: catalog[key] for key in keys if key in catalog})
    keep = slice(None)  # all
    if galaxy_selection != "all":
        detected = np.asarray(catalog["detected"])
        keep = {"detected": detected, "undetected": ~detected}[galaxy_selection]
    unit = units(mock)
    with h5py.File(filename, "w") as f:
        for key in keys:
            if key not in catalog:
                continue
            value = np.asarray(catalog[key])[keep]
            if key in unit:
                write_quantity(f, key, value.astype(float) * unit[key])
            else:  # redshifts, detection and cell indices: no unit
                f[key] = value


def read_galaxy_catalog(mock, filename):
    """The catalog columns of a file of save_galaxy_catalog or SIMPLE's, in
    the units of simple_jax.mock."""
    unit = units(mock)
    with h5py.File(filename, "r") as f:
        return {key: read_quantity(f[key]).to_value(unit.get(key, u.one)) if "unit" in f[key].attrs
                else f[key][()] for key in f if key in CATALOG_KEYS}


def save_power_spectra(mock, results, filename):
    """Add k (mean_k), P0 (monopole) and P2 (quadrupole) of each tracer in
    `results` to the file, as SIMPLE's Pk_multipoles(save=True). The P(k)
    are in units of the mean intensity u_I = <I> (the maps are divided by
    their mean), and the "unit" attribute says so, as in SIMPLE: (Mpc/h)^3
    times u_I^2 (intensity), 1 (n_gal), or u_I (cross). Raises a
    ValueError, and writes nothing, if the mean intensity or a P(k) in a
    k bin with modes holds NaN (refuse_nan). An empty k bin, whose mean k and
    P(k) are NaN (power_spectrum.bin_multipoles, as SIMPLE's bin_scipy), is
    written as it is."""
    filled = ~np.isnan(np.asarray(results["k"]))  # the k bins with modes
    refuse_nan(dict({key: np.asarray(results[key])[filled] for key in results
                     if key.endswith(("_P0", "_P2"))}, mean_intensity=results["mean_intensity"]))
    Mpch3 = (u.Mpc / mock.astropy_cosmo.h)**3
    I_mean = float(results["mean_intensity"]) * mock.unit
    with h5py.File(filename, "a") as f:
        for tracer in [t for t in TRACERS if t + "_P0" in results]:
            if tracer in f:  # SIMPLE overwrites a tracer that is in the file
                del f[tracer]
            scale = I_mean**2 if tracer.endswith("intensity") else I_mean if "cross" in tracer else 1
            f[f"{tracer}/mean_k"] = np.asarray(results["k"])
            for key, P in [("monopole", "_P0"), ("quadrupole", "_P2")]:
                f[f"{tracer}/{key}"] = np.asarray(results[tracer + P])
                f[f"{tracer}/{key}"].attrs["unit"] = str(Mpch3 * scale)


def read_power_spectra(filename):
    """k, P0 and P2 of each tracer in a file of save_power_spectra or SIMPLE's Pk_multipoles."""
    with h5py.File(filename, "r") as f:
        return {tracer: tuple(f[tracer][key][()] for key in ["mean_k", "monopole", "quadrupole"])
                for tracer in f}

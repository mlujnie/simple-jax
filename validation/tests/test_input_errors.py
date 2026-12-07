"""Wrong or missing inputs raise an error that names the key (simple_jax.inputs:
required, in_unit, number, three; fix plan PR 6c, audit finding M13).

Before (simple-jax 2fbc1e5; audit of c48cfd5, project files
simple-jax-audit-fable/repro/R4/validation_inputs.py and table F8 of
findings/R4-design-usability.md), Lmin as a bare number raised
"AttributeError: 'float' object has no attribute 'to_value'", an input
without the line "KeyError: 'nu_restframe'", N_mesh with two entries
"TypeError: div got incompatible shapes for broadcasting", a missing bias
a TypeError and bias = 0 an IndexError in the first simulate, missing
n_s or lnAs a TypeError there, and the errors for a quantity without a unit
were astropy's, which do not name the key.

The setup is the audit's: Planck18, z = 2, a 128 Mpc/h box with 32^3 cells,
a Schechter luminosity function. No mock is drawn.

* test_error_names_the_key: each wrong input raises a ValueError when the
  mock is made, whose message starts as given: the key, and what it must be.
* test_message: one message in full (Lmin as a bare number).
* test_other_classes: a missing bias raises in LognormalIntensityMock and
  Power_Spectrum_Model too, when they are made.
* test_luminosity_unit_as_a_unit: luminosity_unit = u.Lsun is one solar
  luminosity, the same mock as 1 * u.Lsun.
* test_accepted: inputs that must keep working: a number for kmin, kmax in
  1/Mpc, voxel_length, Lmax not given or None, the line by its frequency,
  n_s and lnAs left out when both input files are given.
"""
import os
import warnings

import astropy.units as u
import numpy as np
import pytest
from astropy.cosmology import Planck18

from validation.configs import VALIDATION_DIR

pytestmark = pytest.mark.fast
pytest.importorskip("jax")  # skips this file without JAX (Python 3.8)

FLUX = u.erg / u.s / u.cm**2
I_LAMBDA = FLUX / u.angstrom / u.arcsec**2
DROP = object()


def schechter(L):
    """dn/dL in Mpc^-3 per 1e42 erg/s, L in 1e42 erg/s (the audit's function)."""
    L_star, phi_star, alpha = 4.87, 3.37e-4, -1.8
    return phi_star * (L / L_star)**alpha * np.exp(-L / L_star) / L_star


def inputs(**changes):
    """The audit's reference input with `changes`; a value DROP removes the key."""
    d = {"cosmology": Planck18, "n_s": 0.9645, "lnAs": 3.094, "redshift": 2.0,
         "box_size": np.array([128, 128, 128]) * u.Mpc / Planck18.h, "N_mesh": [32, 32, 32],
         "RSD": False, "bias": 1.5, "luminosity_function": schechter,
         "luminosity_unit": 1e42 * u.erg / u.s, "Lmin": 2e41 * u.erg / u.s,
         "lambda_restframe": 1215.67 * u.angstrom, "min_flux": 3e-17 * FLUX,
         "galaxy_selection": {"intensity": "all", "n_gal": "detected"},
         "sigma_noise": 2e-22 * I_LAMBDA,
         "run_pk": {"intensity": True, "n_gal": True, "cross": True},
         "kmin": 0.05, "kmax": 0.75, "nkbin": 7}
    d.update(changes)
    return {key: value for key, value in d.items() if value is not DROP}


def make(**changes):
    from simple_jax.mock import IntensityMock
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return IntensityMock(inputs(**changes))


NU_LINE = {"lambda_restframe": DROP, "nu_restframe": 115.27 * u.GHz, "sigma_noise": DROP}
# the changes of the reference input, and how the error message starts
WRONG = [
    # the plan's cases
    ({"Lmin": 2e41}, "Lmin = 2e+41 must be a luminosity: an astropy quantity in a unit such as erg / s. It has no unit"),
    ({"Lmin": 0.2}, "Lmin = 0.2 must be a luminosity"),
    ({"luminosity_unit": 1e42}, "luminosity_unit = 1e+42 must be a luminosity: an astropy quantity in a unit such "
                                "as erg / s. It has no unit"),
    ({"luminosity_unit": u.Mpc}, "luminosity_unit = <Quantity 1. Mpc> must be a luminosity"),
    ({"lambda_restframe": DROP}, "the line is not given: give lambda_restframe (its rest wavelength) or nu_restframe"),
    ({"N_mesh": [32, 32]}, "N_mesh = [32, 32] must have three numbers of cells, one per axis"),
    ({"bias": DROP}, "the input 'bias' is required (the linear galaxy bias), but it is not given"),
    ({"bias": None}, "the input 'bias' is required"),
    ({"bias": 0.0}, "bias = 0: the bias must be above 0"),
    ({"bias": 0}, "bias = 0: the bias must be above 0"),
    ({"bias": -1.5}, "bias = -1.5: the bias must be above 0"),  # the mock of -b is the mock of b, the model is not
    # the other shapes of N_mesh and box_size
    ({"N_mesh": 32}, "N_mesh = 32 must have three numbers of cells"),
    ({"N_mesh": [32, 32, 32, 32]}, "N_mesh = [32, 32, 32, 32] must have three numbers of cells"),
    ({"N_mesh": [32.5, 32, 32]}, "N_mesh = [32.5, 32, 32] must be three whole numbers above 0"),
    ({"N_mesh": [32, 0, 32]}, "N_mesh = [32, 0, 32] must be three whole numbers above 0"),
    ({"N_mesh": [32, -32, 32]}, "N_mesh = [32, -32, 32] must be three whole numbers above 0"),
    ({"box_size": 128 * u.Mpc}, "box_size = <Quantity 128. Mpc> must have three lengths, one per axis"),
    ({"box_size": [128, 128] * u.Mpc}, "box_size = <Quantity [128., 128.] Mpc> must have three lengths"),
    # quantities without a unit, or with the wrong one
    ({"box_size": np.array([128, 128, 128])}, "box_size = array([128, 128, 128]) must be three lengths: an astropy "
                                              "quantity in a unit such as Mpc. It has no unit"),
    ({"box_size": [1, 1, 1] * u.s}, "box_size = <Quantity [1., 1., 1.] s> must be three lengths"),
    ({"N_mesh": DROP, "voxel_length": 4.0}, "voxel_length = 4.0 must be a length (or one per axis)"),
    ({"Lmax": 1e44}, "Lmax = 1e+44 must be a luminosity"),
    ({"min_flux": 3e-17}, "min_flux = 3e-17 must be a flux: an astropy quantity in a unit such as erg / (s cm2). "
                          "It has no unit"),
    ({"min_flux": 3e-17 * u.erg / u.s}, "min_flux = <Quantity 3.e-17 erg / s> must be a flux"),
    ({"min_flux": np.full((32, 32, 32), 3e-17)}, "min_flux = an array of shape (32, 32, 32) without a unit must be a flux"),
    ({"min_flux": DROP, "limit_ngal": 1e-4}, "limit_ngal = 0.0001 must be a number density: an astropy quantity "
                                             "in a unit such as 1 / Mpc3. It has no unit"),
    ({"lambda_restframe": 1215.67}, "lambda_restframe = 1215.67 must be a wavelength"),
    ({"lambda_restframe": 115.27 * u.GHz}, "lambda_restframe = <Quantity 115.27 GHz> must be a wavelength"),
    (dict(NU_LINE, nu_restframe=115.27), "nu_restframe = 115.27 must be a frequency"),
    ({"sigma_noise": 2e-22}, "sigma_noise = 2e-22 must be an intensity (the map's dimension): an astropy quantity "
                             "in a unit such as erg / (Angstrom s arcsec2 cm2). It has no unit"),
    ({"sigma_noise": 2e-22 * I_LAMBDA * u.angstrom / u.Hz}, "sigma_noise = <Quantity 2.e-22 erg / (Hz s arcsec2 cm2)> "
                                                             "must be an intensity (the map's dimension)"),
    ({"do_spectral_smooth": True, "dlambda": 5}, "dlambda = 5 must be a wavelength"),
    (dict(NU_LINE, do_spectral_smooth=True, dnu=1), "dnu = 1 must be a frequency"),
    ({"do_angular_smooth": True, "sigma_beam": 6}, "sigma_beam = 6 must be an angle"),
    ({"do_angular_smooth": True, "sigma_beam": 3 * u.Mpc}, "sigma_beam = <Quantity 3. Mpc> must be an angle"),
    ({"footprint_radius": 9}, "footprint_radius = 9 must be an angle"),
    ({"kmin": 0.05 * u.Mpc}, "kmin = <Quantity 0.05 Mpc> must be a wavenumber (a number without a unit is in h/Mpc)"),
    ({"kmax": 0.75 * u.Mpc}, "kmax = <Quantity 0.75 Mpc> must be a wavenumber"),
    ({"nkbin": DROP, "dk": 0.1 * u.s}, "dk = <Quantity 0.1 s> must be a wavenumber"),
    # numbers
    ({"redshift": [2.0, 3.0]}, "redshift = [2.0, 3.0] must be a number"),
    ({"bias": [1.5, 2.0]}, "bias = [1.5, 2.0] must be a number"),
    ({"n_s": [1]}, "n_s = [1] must be a number"),
    # required keys
    ({"cosmology": DROP}, "the input 'cosmology' is required (the cosmology)"),
    ({"redshift": DROP}, "the input 'redshift' is required (the redshift of the middle of the box)"),
    ({"box_size": DROP}, "the input 'box_size' is required (the box's three side lengths)"),
    ({"luminosity_function": DROP}, "the input 'luminosity_function' is required"),
    ({"luminosity_unit": DROP}, "the input 'luminosity_unit' is required (the unit of L in the luminosity function)"),
    ({"Lmin": DROP}, "the input 'Lmin' is required (the luminosity of the faintest galaxies)"),
    ({"galaxy_selection": DROP}, "the input 'galaxy_selection' is required (which galaxies each map holds"),
    ({"do_spectral_smooth": True}, "the input 'dlambda' is required (the spectral smoothing length, with "
                                   "do_spectral_smooth)"),
    # dnu does not stand in for dlambda when the line is given by its wavelength (before: KeyError 'dlambda')
    ({"do_spectral_smooth": True, "dnu": 1 * u.GHz}, "the input 'dlambda' is required"),
    # a key that takes a dictionary (before: a TypeError without the key)
    ({"galaxy_selection": "all"}, "galaxy_selection = 'all' must be a dictionary such as {'intensity': 'all', "
                                  "'n_gal': 'detected'}"),
    ({"galaxy_selection": ["all", "detected"]}, "galaxy_selection = ['all', 'detected'] must be a dictionary"),
    ({"run_pk": "intensity"}, "run_pk = 'intensity' must be a dictionary such as {'intensity': True, 'n_gal': True}"),
    (dict(NU_LINE, do_spectral_smooth=True), "the input 'dnu' is required"),
    ({"do_angular_smooth": True}, "the input 'sigma_beam' is required (the beam's standard deviation, with "
                                  "do_angular_smooth)"),
    ({"run_pk": {"sky_subtracted_intensity": True}}, "the input 'footprint_radius' is required (the radius of the "
                                                     "footprint, for a sky-subtracted tracer)"),
    ({"n_s": DROP}, "the input 'n_s' is required to compute the linear P(k) from the cosmology; give n_s and "
                    "lnAs, or input_pk_filename"),
    ({"lnAs": DROP, "RSD": True}, "the input 'lnAs' is required to compute"),
    # without an input P(k), an input f(k) does not replace them
    ({"lnAs": DROP, "f_growth_filename": os.path.join(VALIDATION_DIR, "inputs", "example_fnu.txt")},
     "the input 'lnAs' is required to compute"),
    # checked also where it is not used (the text 'a' is refused before, where strings are read)
    ({"n_s": [1, 2], "input_pk_filename": os.path.join(VALIDATION_DIR, "inputs", "example_pk.dat")},
     "n_s = [1, 2] must be a number"),
    ({"lnAs": np.nan, "input_pk_filename": os.path.join(VALIDATION_DIR, "inputs", "example_pk.dat")},
     "lnAs = nan must be a number"),
]


ERG_S, MPC_H = u.erg / u.s, u.Mpc / Planck18.h
WRONG += [
    # the message names the key that is wrong, not the next one that is converted with it
    ({"luminosity_unit": [1e42] * ERG_S}, "luminosity_unit = <Quantity [1.e+42] erg / s> must be a luminosity: one "
                                          "value, not an array of shape (1,)"),
    ({"luminosity_unit": 0 * ERG_S}, "luminosity_unit = <Quantity 0. erg / s> must be a luminosity above 0"),
    ({"N_mesh": DROP, "voxel_length": 500 * MPC_H}, "voxel_length = <Quantity 738.98"),  # larger than the box
    ({"N_mesh": DROP, "voxel_length": -4 * MPC_H}, "voxel_length = <Quantity -5.91"),
    ({"N_mesh": DROP, "voxel_length": 0 * MPC_H}, "voxel_length = <Quantity 0. Mpc> must be a length above 0"),
    ({"N_mesh": DROP, "voxel_length": [4, 4] * MPC_H}, "voxel_length = <Quantity [5.91"),
    ({"cosmology": 0.7}, "cosmology = 0.7 must be an astropy cosmology, the name of one"),
    ({"cosmology": "Planck2018"}, "cosmology = 'Planck2018' is neither a cosmology of astropy.cosmology ("),
    ({"cosmology": {"H0": 70, "Om": 0.3}}, "cosmology = {'H0': 70, 'Om': 0.3} is not a dictionary of FlatwCDM's"),
    # a key that takes one value got two, or one in a list (before: an unrelated error, some only in simulate)
    ({"Lmin": [2e41] * ERG_S}, "Lmin = <Quantity [2.e+41] erg / s> must be a luminosity: one value, not an array"),
    ({"Lmin": [2e41, 3e41] * ERG_S}, "Lmin = <Quantity [2.e+41, 3.e+41] erg / s> must be a luminosity: one value"),
    ({"Lmax": [1e44, 2e44] * ERG_S}, "Lmax = "),
    ({"lambda_restframe": [1215.67, 1216] * u.AA}, "lambda_restframe = <Quantity [1215.67, 1216.  ] Angstrom> must "
                                                    "be a wavelength: one value, not an array of shape (2,)"),
    (dict(NU_LINE, nu_restframe=[115.27, 230.54] * u.GHz), "nu_restframe = "),
    ({"min_flux": [3e-17] * FLUX}, "min_flux = <Quantity [3.e-17] erg / (s cm2)> must be a flux: one value"),
    ({"min_flux": DROP, "limit_ngal": [1e-4, 2e-4] / u.Mpc**3}, "limit_ngal = "),
    ({"do_spectral_smooth": True, "dlambda": [5, 6] * u.AA}, "dlambda = "),
    (dict(NU_LINE, do_spectral_smooth=True, dnu=[1, 2] * u.GHz), "dnu = "),
    ({"do_angular_smooth": True, "sigma_beam": [6] * u.arcsec}, "sigma_beam = "),
    ({"footprint_radius": [1, 2] * u.deg}, "footprint_radius = "),
    ({"kmin": [0.05]}, "kmin = [0.05] must be a wavenumber"), ({"kmax": [0.7, 0.75]}, "kmax = "),
    ({"nkbin": DROP, "dk": [0.1, 0.2]}, "dk = "),
    ({"sigma_noise": np.full(32, 2e-22) * I_LAMBDA}, "sigma_noise = an array of shape (32,) in erg / (Angstrom s "
     "arcsec2 cm2) must be one value or a mesh of shape N_mesh = (32, 32, 32)"),
    # a list of quantities in the wrong unit: the message, not an error from writing it
    ({"min_flux": [3e-17 * ERG_S, 3e-17 * ERG_S]}, "min_flux = [<Quantity 3.e-17 erg / s>, <Quantity 3.e-17 erg / s>] "
                                                   "must be a flux"),
    # keys that were converted without the helpers
    ({"nkbin": [31]}, "nkbin = [31] must be a whole number above 0"), ({"nkbin": 31.5}, "nkbin = 31.5 must be"),
    ({"nkbin": 0}, "nkbin = 0 must be"), ({"nkbin": -7}, "nkbin = -7 must be"),
    ({"nkbin": np.nan}, "nkbin = nan must be"), ({"nkbin": 31 * u.Mpc}, "nkbin = <Quantity 31. Mpc> must be"),
    ({"N_mesh": [32, np.nan, 32]}, "N_mesh = [32, nan, 32] must be three whole numbers above 0"),
    ({"N_mesh": [32, np.inf, 32]}, "N_mesh = [32, inf, 32] must be three whole numbers above 0"),
    ({"N_mesh": np.ones((3, 1))}, "N_mesh = array("), ({"box_size": np.ones((3, 1)) * u.Mpc}, "box_size = "),
    ({"N_mesh": DROP, "voxel_length": np.nan * u.Mpc}, "voxel_length = <Quantity nan Mpc> must be a length above 0"),
    ({"redshift": np.inf}, "redshift = inf must be a number"), ({"redshift": True}, "redshift = True must be"),
    ({"box_size": [0, 128, 128] * MPC_H}, "box_size = <Quantity [  0."),
    ({"box_size": [np.nan, 128, 128] * MPC_H}, "box_size = "),
    ({"bias": 1.5 * u.Unit("2")}, "bias = <Quantity 1.5 2> must be a number"),  # the YAML text '1.5 2'
    ({"bias": True}, "bias = True must be a number"), ({"bias": np.nan}, "bias = nan must be a number"),
    ({"min_flux": lambda z: 3e-17}, "min_flux = 3e-17 must be a function of z that returns a quantity (it returned "
                                    "this at z = "),
    ({"sigma_noise": lambda z: 2e-22 * FLUX}, "sigma_noise = <Quantity 2.e-22 erg / (s cm2)> must be a function of "
                                              "z that returns a quantity (it returned this at z = "),
    ({"min_flux": DROP, "limit_ngal": lambda z: 1e-4}, "limit_ngal = 0.0001 must be a function of z"),
    ({"obs_mask": [[1, 0], [0, 1]]}, "obs_mask has shape (2, 2), not N_mesh = (32, 32, 32)"),
    ({"obs_mask": 1}, "obs_mask has shape (), not N_mesh"),
    ({"luminosity_function": 3.0}, "luminosity_function = 3.0 must be the name of a CSV file, a function of L, or "
                                   "a table with the columns 'L' and 'dn/dL'"),
]


@pytest.mark.parametrize("changes, message", WRONG)
def test_error_names_the_key(changes, message):
    with pytest.raises(ValueError) as error:
        make(**changes)
    assert str(error.value).startswith(message), str(error.value)


def test_message():
    with pytest.raises(ValueError) as error:
        make(Lmin=2e41)
    assert str(error.value) == (
        "Lmin = 2e+41 must be a luminosity: an astropy quantity in a unit such as erg / s. It has no unit: "
        "multiply it by an astropy unit. (astropy: '' (dimensionless) and '1e+42 erg / s' (power/radiant flux) "
        "are not convertible)")
    # the hint "It has no unit" only where there is none
    with pytest.raises(ValueError) as error:
        make(Lmin=2e41 * u.erg)
    assert "must be a luminosity" in str(error.value) and "It has no unit" not in str(error.value)
    # a mesh is shown by its shape and unit, not by its values
    with pytest.raises(ValueError, match=r"sigma_noise = an array of shape \(32, 32, 32\) without a unit must be"):
        make(sigma_noise=np.ones((32, 32, 32)))
    with pytest.raises(ValueError, match=r"sigma_noise = an array of shape \(32, 32, 32\) in K must be"):
        make(sigma_noise=np.ones((32, 32, 32)) * u.K)
    with pytest.raises(ValueError, match=r"N_mesh = an array of shape \(7,\) without a unit must have three"):
        make(N_mesh=np.arange(7))


def test_other_classes():
    from simple_jax.model import Power_Spectrum_Model
    from simple_jax.simple_interface import LognormalIntensityMock
    for cls in (LognormalIntensityMock, Power_Spectrum_Model):
        with pytest.raises(ValueError, match="the input 'bias' is required"):
            cls(inputs(bias=DROP))
        with pytest.raises(ValueError, match="bias = 0: the bias must be above 0"):
            cls(inputs(bias=0.0))


def test_luminosity_unit_as_a_unit():
    L_sun = u.Lsun.to(u.erg / u.s)

    def solar(L):  # the audit's function for L in solar luminosities
        return schechter(L * L_sun / 1e42) * L_sun / 1e42

    as_unit = make(luminosity_unit=u.Lsun, Lmin=5e7 * u.Lsun, luminosity_function=solar)
    as_quantity = make(luminosity_unit=1 * u.Lsun, Lmin=5e7 * u.Lsun, luminosity_function=solar)
    assert as_unit.luminosity_unit == as_quantity.luminosity_unit == 1 * u.Lsun
    for key in as_quantity.lf:
        np.testing.assert_array_equal(as_unit.lf[key], as_quantity.lf[key])
    # and the same galaxies as with erg/s: Lmin = 5e7 Lsun = 1.914e41 erg/s
    in_erg = make(Lmin=5e7 * L_sun * u.erg / u.s)
    assert as_unit.n_bar_gal.value == pytest.approx(in_erg.n_bar_gal.value, rel=1e-6)


def test_save_with_a_bare_unit(tmp_path):
    # the bare unit is kept in the inputs as a quantity, which a mock file can hold (before: save_to_file
    # raised "Object dtype dtype('O') has no native HDF5 equivalent" after the mock was drawn)
    files = pytest.importorskip("simple_jax.files")
    from simple_jax.simple_interface import LognormalIntensityMock
    L_sun = u.Lsun.to(u.erg / u.s)
    lim = LognormalIntensityMock(_solar_inputs(tmp_path, L_sun))
    assert lim.mock.input_dict["luminosity_unit"] == 1 * u.Lsun
    results = {key: np.asarray(value) for key, value in lim.mock.simulate(1).items()}
    files.save_to_file(lim, results, tmp_path / "mock.h5")
    new, loaded = files.from_file(tmp_path / "mock.h5")
    assert new.mock.luminosity_unit == 1 * u.Lsun and new.mock.Lmin == lim.mock.Lmin
    np.testing.assert_array_equal(loaded["n_gal_mesh"], results["n_gal_mesh"])


def _solar_inputs(tmp_path, L_sun):
    """The reference input on 16^3 cells with luminosities in the bare unit
    u.Lsun and the audit's luminosity function as a table (a mock file
    cannot hold a function)."""
    from astropy.table import Table
    L = np.logspace(7, 12, 200)  # solar luminosities
    Table({"L": L, "dn/dL": schechter(L * L_sun / 1e42) * L_sun / 1e42}).write(tmp_path / "lf.csv", format="csv")
    return inputs(luminosity_unit=u.Lsun, Lmin=5e7 * u.Lsun, luminosity_function=str(tmp_path / "lf.csv"),
                  N_mesh=[16, 16, 16], kmax=0.35, seed_lognormal=1, out_dir=str(tmp_path))


def test_accepted():
    k_h = make(kmin=0.05, kmax=0.75)
    assert (k_h.kmin, k_h.kmax) == (0.05, 0.75)  # plain numbers are in h/Mpc
    k_Mpc = make(kmin=0.05 * Planck18.h / u.Mpc, kmax=0.75 * Planck18.h / u.Mpc)
    assert (k_Mpc.kmin, k_Mpc.kmax) == pytest.approx((0.05, 0.75), rel=1e-12)
    assert make(N_mesh=DROP, voxel_length=4 * u.Mpc / Planck18.h).N_mesh == (32, 32, 32)
    assert make(N_mesh=DROP, voxel_length=np.array([4, 4, 4]) * u.Mpc / Planck18.h).N_mesh == (32, 32, 32)
    assert make(N_mesh=(32.0, 32.0, 32.0)).N_mesh == (32, 32, 32)
    assert make(N_mesh=np.array([32, 32, 32])).N_mesh == (32, 32, 32)
    assert np.isinf(make(Lmax=DROP).Lmax.value) and np.isinf(make(Lmax=None).Lmax.value)
    assert make(Lmax=1e44 * u.erg / u.s).Lmax == 1e44 * u.erg / u.s
    assert make(**NU_LINE).nu_0 == pytest.approx(115.27e9, rel=1e-12)
    # the box as a list or tuple of three quantities, as on main (numpy cannot take the shape of such a list)
    L = 128 * u.Mpc / Planck18.h
    assert make(box_size=[L, L, L]).box == make(box_size=(L, L, L)).box == make().box
    # a deprecated dk as a plain number is in h/Mpc, the form docs/inputs.md names
    with pytest.warns(FutureWarning, match="dk is deprecated"):
        from simple_jax.mock import IntensityMock
        assert IntensityMock(inputs(nkbin=DROP, dk=0.2)).nkbin == 2  # floor((0.75 - 0.05) / 0.2) - 1 = 3 - 1
    # number() gives floats, whatever number was given
    mock = make(bias=2, n_s=np.float32(1), lnAs=3, redshift="2")
    assert [type(x) for x in (mock.bias, mock.n_s, mock.lnAs, mock.z_mid)] == [float] * 4
    assert (mock.bias, mock.n_s, mock.lnAs, mock.z_mid) == (2.0, 1.0, 3.0, 2.0)
    # the smoothing length from dnu (a frequency in any unit) for a line given by its frequency:
    # sigma_par = c dnu (1 + z)^2 / (nu_0 H(z)) in Mpc/h, the formula of smoothing.sigma_par_frequency
    # (c dnu (1 + z) / (nu_obs H) with nu_obs = nu_0 / (1 + z)), with H(z) from astropy. The formula itself is
    # tested in test_smoothing.py; here the point is that dnu arrives in the unit of nu_0, whatever its own
    nu = make(do_spectral_smooth=True, dnu=0.05 * u.GHz, **NU_LINE)
    H_z = Planck18.H(2.0).to_value(u.km / u.s / u.Mpc) / Planck18.h
    expected = 299792.458 * 0.05 * 3**2 / (115.27 * H_z)
    assert nu.s_par == pytest.approx(expected, rel=1e-6)
    assert make(do_spectral_smooth=True, dnu=5e7 * u.Hz, **NU_LINE).s_par == pytest.approx(nu.s_par, rel=1e-12)
    assert make(run_pk=None).tracers == ()  # an empty "run_pk:" in a YAML file
    files = {"input_pk_filename": os.path.join(VALIDATION_DIR, "inputs", "example_pk.dat"),
             "f_growth_filename": os.path.join(VALIDATION_DIR, "inputs", "example_fnu.txt")}
    mock = make(n_s=DROP, lnAs=DROP, **files)  # nothing is computed from the cosmology
    assert mock.n_s is None and mock.lnAs is None


def test_input_pk_needs_no_n_s_and_lnAs():
    """With input_pk_filename, n_s and lnAs are not needed, also when the
    growth rate f(k) is computed (no f_growth_filename): f(k) does not
    depend on them. The generator's inputs are then the file's P(k) and the
    f(k) that the mock with n_s and lnAs computes (the same array), in the
    mock and in the model with RSD. Before (simple-jax 1148380), the mock
    raised "the input 'n_s' is required"."""
    from simple_jax.model import Power_Spectrum_Model
    pk_file = os.path.join(VALIDATION_DIR, "inputs", "example_pk.dat")
    for dropped in ({"n_s": DROP, "lnAs": DROP}, {"n_s": DROP}, {"lnAs": DROP}):
        without = make(input_pk_filename=pk_file, RSD=True, **dropped)
        assert without.n_s is None or without.lnAs is None
        with_them = make(input_pk_filename=pk_file, RSD=True)
        (k, P), (k_f, f), aH, computed = without.generator_inputs()
        (k_w, P_w), (k_fw, f_w), aH_w, computed_w = with_them.generator_inputs()
        np.testing.assert_array_equal(P, np.loadtxt(pk_file, unpack=True)[1])  # the file's P(k)
        np.testing.assert_array_equal(P, P_w)
        np.testing.assert_array_equal(k_f, k_fw)
        np.testing.assert_array_equal(f, f_w)  # f(k) is the same without n_s and lnAs
        assert np.all(np.isfinite(f)) and aH == aH_w
        # the computed P(k), which nothing uses, is NaN without them (and a table with them)
        assert np.all(np.isnan(computed[1])) and np.all(np.isfinite(computed_w[1]))
        np.testing.assert_array_equal(computed[2], f)
        # the model with RSD, which needs f(k), is made too, with the same f(k)
        model, model_w = (Power_Spectrum_Model(inputs(input_pk_filename=pk_file, RSD=True, **changes))
                          for changes in (dropped, {}))
        k_test = np.array([0.01, 0.1, 1.0])
        np.testing.assert_array_equal(model.f_growth(k_test), model_w.f_growth(k_test))
        np.testing.assert_array_equal(model.Plin(k_test), model_w.Plin(k_test))

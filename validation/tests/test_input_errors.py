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
    ({"bias": 0.0}, "bias = 0: the bias must not be 0"),
    ({"bias": 0}, "bias = 0: the bias must not be 0"),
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
    ({"n_s": DROP}, "the input 'n_s' is required to compute the linear P(k) and the growth rate f(k) from the "
                    "cosmology; give n_s and lnAs, or both input_pk_filename and f_growth_filename"),
    ({"lnAs": DROP, "RSD": True}, "the input 'lnAs' is required to compute"),
    ({"n_s": DROP, "input_pk_filename": os.path.join(VALIDATION_DIR, "inputs", "example_pk.dat")},
     "the input 'n_s' is required to compute"),  # the audit's case 14b: f(k) is still computed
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
        with pytest.raises(ValueError, match="bias = 0: the bias must not be 0"):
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
    assert make(bias=-1.5).bias == -1.5  # only b^2 enters; not refused
    files = {"input_pk_filename": os.path.join(VALIDATION_DIR, "inputs", "example_pk.dat"),
             "f_growth_filename": os.path.join(VALIDATION_DIR, "inputs", "example_fnu.txt")}
    mock = make(n_s=DROP, lnAs=DROP, **files)  # nothing is computed from the cosmology
    assert mock.n_s is None and mock.lnAs is None

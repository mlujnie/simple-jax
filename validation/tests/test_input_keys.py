"""Unknown input keys, switches that are not booleans, and keys that are
given but not used (simple_jax.inputs; fix plan PR 6a, audit finding M11).

Before (simple-jax 2fbc1e5), IntensityMock ignored every key it did not know,
so sigma_nosie, min_flx, Rsd, do_spectral_smoth and nkbins silently gave the
defaults (no noise, no flux limit, no RSD, no smoothing, the default bins),
a misspelled tracer in run_pk gave no power spectrum, and RSD: 'no' or
do_spectral_smooth: 'false' switched the option on, since bool('no') is
True (audit of c48cfd5, project files
simple-jax-audit-fable/repro/R4/validation_inputs.py, cases 9 to 9g and 18,
and validation_yaml.py).

The setup is the audit's: Planck18, z = 2, a 128 Mpc/h box with 32^3 cells,
a Schechter luminosity function. No mock is drawn; every test only makes the
IntensityMock (or SIMPLE's class, or the model, on top of it).

* test_unknown_key: each misspelled key of the audit raises a ValueError
  that names it and the key that was meant; a key unlike any known one
  raises too.
* test_unknown_key_other_classes: the same through LognormalIntensityMock,
  Power_Spectrum_Model and a YAML file.
* test_dropped_keys: verbose, calc_pk_lognormal and output_galidx are
  accepted; switched on they warn, switched off they do not.
* test_unknown_tracer, test_unknown_galaxy_selection_key: a misspelled
  tracer in run_pk or map in galaxy_selection raises and names the one meant.
* test_switch_must_be_boolean: text and numbers for a switch or for a tracer
  of run_pk raise; True, False, numpy's booleans, None and the YAML string
  'False' (which is evaluated to False) are accepted and have their meaning.
* test_unused_key_warns: dlambda or dnu without do_spectral_smooth (or for a
  line given the other way), sigma_beam without do_angular_smooth, limit_ngal
  with min_flux, nu_restframe with lambda_restframe and selection_function
  without a min_flux mesh each give a warning that names the key.
* test_used_keys_do_not_warn: the same keys where they are used, the audit's
  reference input, and dlambda, dnu and sigma_beam with their switch given
  as False give no warning and no error.
* test_validation_configs_load: every validation config loads without a
  warning.
"""
import os
import warnings

import astropy.units as u
import numpy as np
import pytest
from astropy.cosmology import Planck18

from validation.configs import VALIDATION_DIR, load_config

pytestmark = pytest.mark.fast
pytest.importorskip("jax")  # skips this file without JAX (Python 3.8)

FLUX = u.erg / u.s / u.cm**2
I_LAMBDA = FLUX / u.angstrom / u.arcsec**2
CONFIGS = sorted(name[:-5] for name in os.listdir(os.path.join(VALIDATION_DIR, "configs")))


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


DROP = object()


def make(**changes):
    from simple_jax.mock import IntensityMock
    return IntensityMock(inputs(**changes))


def make_without_warning(**changes):
    """The mock, with every warning turned into an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return make(**changes)


# the misspelled key, its value, and the key that was meant
TYPOS = [("sigma_nosie", 2e-22 * I_LAMBDA, "sigma_noise"),
         ("min_flx", 3e-17 * FLUX, "min_flux"),
         ("Rsd", True, "RSD"),
         ("rsd", True, "RSD"),  # found only without regard to upper and lower case
         ("LMIN", 1e41 * u.erg / u.s, "Lmin"),
         ("do_spectral_smoth", True, "do_spectral_smooth"),
         ("nkbins", 7, "nkbin"),
         ("lamda_restframe", 1215.67 * u.angstrom, "lambda_restframe"),
         ("single_redshfit", True, "single_redshift"),
         ("kmax_", 0.75, "kmax")]


@pytest.mark.parametrize("typo, value, meant", TYPOS)
def test_unknown_key(typo, value, meant):
    # the misspelled key in place of the one meant, as in the audit, and next to it
    for changes in ({meant: DROP, typo: value}, {typo: value}):
        with pytest.raises(ValueError, match=f"unknown input key '{typo}'. Did you mean '{meant}'"):
            make(**changes)


def test_unknown_key_without_a_close_one():
    with pytest.raises(ValueError, match="unknown input key 'xyz'. The known keys are: cosmology, .*RSD"):
        make(xyz=1)
    with pytest.raises(ValueError, match="unknown input key 'b'"):  # the audit's case 9g
        make(bias=DROP, b=1.5)


def test_unknown_key_other_classes(tmp_path):
    from simple_jax.mock import IntensityMock
    from simple_jax.model import Power_Spectrum_Model
    from simple_jax.simple_interface import LognormalIntensityMock
    for cls in (LognormalIntensityMock, Power_Spectrum_Model):
        with pytest.raises(ValueError, match="unknown input key 'Rsd'. Did you mean 'RSD'"):
            cls(inputs(Rsd=True))
    # a YAML file: config 1 with nkbin misspelled
    with open(os.path.join(VALIDATION_DIR, "configs", "realspace_unsmoothed.yaml")) as f:
        text = f.read().replace("inputs/", VALIDATION_DIR + "/inputs/")
    assert "\nnkbin :" in text
    filename = str(tmp_path / "typo.yaml")
    with open(filename, "w") as f:
        f.write(text.replace("\nnkbin :", "\nnkbins :"))
    with pytest.raises(ValueError, match="unknown input key 'nkbins'. Did you mean 'nkbin'"):
        IntensityMock(filename)


@pytest.mark.parametrize("key", ["verbose", "calc_pk_lognormal", "output_galidx"])
def test_dropped_keys(key):
    with pytest.warns(UserWarning, match=f"the input '{key}' is ignored"):
        make(**{key: True})
    make_without_warning(**{key: False})
    make_without_warning(**{key: None})
    # what is not a boolean raises, without the warning before it
    for value in ("no", 1):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match=f"{key} = {value!r} must be True or False"):
                make(**{key: value})


def test_unknown_tracer():
    with pytest.raises(ValueError, match="unknown run_pk key 'intensty'. Did you mean 'intensity'"):
        make(run_pk={"intensty": True, "n_gal": True})
    with pytest.raises(ValueError, match="unknown run_pk key 'galaxy'. The known keys are: intensity, n_gal"):
        make(run_pk={"intensity": True, "galaxy": True})
    with pytest.raises(ValueError, match="run_pk = \\['intensity'\\] must be a dictionary"):
        make(run_pk=["intensity"])
    assert make_without_warning(run_pk=DROP).tracers == ()  # no power spectrum, as before


def test_unknown_galaxy_selection_key():
    with pytest.raises(ValueError, match="unknown galaxy_selection key 'ngal'. Did you mean 'n_gal'"):
        make(galaxy_selection={"intensity": "all", "ngal": "detected"})
    with pytest.raises(ValueError, match="unknown galaxy_selection key 'ngal'"):
        make(galaxy_selection={"intensity": "all", "n_gal": "detected", "ngal": "detected"})


SWITCHES = ["RSD", "single_redshift", "brightness_temperature", "do_spectral_smooth",
            "do_spectral_tophat_smooth", "do_angular_smooth"]


@pytest.mark.parametrize("key", SWITCHES)
@pytest.mark.parametrize("value", ["no", "false", "off", "yes", 0, 1, 1.0, [True]])
def test_switch_must_be_boolean(key, value):
    with pytest.raises(ValueError, match=f"{key} = .* must be True or False"):
        make(dlambda=5 * u.angstrom, sigma_beam=6 * u.arcsec, **{key: value})


@pytest.mark.parametrize("value", ["no", "false", "False", 1])
def test_run_pk_value_must_be_boolean(value):
    with pytest.raises(ValueError, match="run_pk\\['n_gal'\\] = .* must be True or False"):
        make(run_pk={"intensity": True, "n_gal": value})


@pytest.mark.parametrize("off, on", [(False, True), (np.False_, np.True_), ("False", "True"),
                                     (None, None), (DROP, None)])
def test_switch_off_and_on(off, on):
    # every way to write "off", and the same for "on", has its meaning
    mock = make_without_warning(RSD=off, single_redshift=off, do_spectral_smooth=off, do_angular_smooth=off)
    assert (mock.RSD, mock.single_redshift, mock.s_par, mock.s_perp) == (False, False, 0.0, 0.0)
    if on is None:
        return
    mock = make_without_warning(RSD=on, single_redshift=on, do_spectral_smooth=on, do_angular_smooth=on,
                                dlambda=5 * u.angstrom, sigma_beam=6 * u.arcsec)
    assert (mock.RSD, mock.single_redshift) == (True, True) and mock.s_par > 0 and mock.s_perp > 0
    if not isinstance(on, str):  # inside run_pk nothing is evaluated: 'False' raises there
        assert make_without_warning(run_pk={"n_gal": on, "cross": off, "intensity": None}).tracers == ("n_gal",)


def mesh_inputs():
    """Inputs with a min_flux mesh and a detection probability (the files of
    config realspace_probabilistic, on its 64^3 mesh)."""
    config = load_config("realspace_probabilistic")
    return {"min_flux": config["min_flux"], "selection_function": config["selection_function"],
            "N_mesh": [64, 64, 64]}


# the changes of the reference input, the unused key, and a part of the reason
UNUSED = [({"dlambda": 5 * u.angstrom}, "dlambda", "do_spectral_smooth: True is not given"),
          ({"dlambda": 5 * u.angstrom, "do_spectral_smooth": None}, "dlambda", "do_spectral_smooth: True is not"),
          ({"dnu": 1 * u.GHz}, "dnu", "do_spectral_smooth: True is not given"),
          ({"dnu": 1 * u.GHz, "dlambda": 5 * u.angstrom, "do_spectral_smooth": True}, "dnu",
           "the line is given by lambda_restframe"),
          ({"lambda_restframe": DROP, "nu_restframe": 115.27 * u.GHz, "sigma_noise": DROP,
            "dnu": 1 * u.GHz, "dlambda": 5 * u.angstrom, "do_spectral_smooth": True}, "dlambda",
           "the line is given by nu_restframe"),
          ({"do_spectral_tophat_smooth": True}, "do_spectral_tophat_smooth", "do_spectral_smooth is not True"),
          ({"do_spectral_tophat_smooth": True, "do_spectral_smooth": False, "dlambda": 5 * u.angstrom},
           "do_spectral_tophat_smooth", "do_spectral_smooth is not True, so nothing is smoothed"),
          ({"sigma_beam": 6 * u.arcsec}, "sigma_beam", "do_angular_smooth: True is not given"),
          ({"limit_ngal": 1e-4 / u.Mpc**3}, "limit_ngal", "min_flux is given"),
          ({"nu_restframe": 115.27 * u.GHz}, "nu_restframe", "lambda_restframe is given"),
          ({"selection_function": os.path.join(VALIDATION_DIR, "inputs", "selection_function.csv")},
           "selection_function", "it is used only with a min_flux mesh")]


@pytest.mark.parametrize("changes, key, why", UNUSED)
def test_unused_key_warns(changes, key, why):
    with pytest.warns(UserWarning) as record:
        make(**changes)
    messages = [str(w.message) for w in record]
    assert len(messages) == 1, messages  # this key only
    assert f"the input '{key}' is given but not used: {why}" in messages[0]


def test_used_keys_do_not_warn():
    make_without_warning()
    make_without_warning(dlambda=5 * u.angstrom, do_spectral_smooth=True,
                         sigma_beam=6 * u.arcsec, do_angular_smooth=True)
    make_without_warning(lambda_restframe=DROP, nu_restframe=115.27 * u.GHz, sigma_noise=DROP,
                         dnu=1 * u.GHz, do_spectral_smooth=True)
    make_without_warning(min_flux=DROP, limit_ngal=1e-4 / u.Mpc**3)
    # the top-hat with its smoothing switched on, and switched off itself
    assert make_without_warning(dlambda=5 * u.angstrom, do_spectral_smooth=True,
                                do_spectral_tophat_smooth=True).s_par > 0
    make_without_warning(do_spectral_tophat_smooth=False)
    # a smoothing that is switched off with its switch
    make_without_warning(dlambda=5 * u.angstrom, dnu=1 * u.GHz, do_spectral_smooth=False,
                         sigma_beam=6 * u.arcsec, do_angular_smooth=False)
    mock = make_without_warning(**mesh_inputs())
    assert mock.p_table is not None  # the detection probability is used


@pytest.mark.parametrize("name", CONFIGS)
def test_validation_configs_load(name):
    # no error and no warning (the configs give dlambda and sigma_beam also
    # where they switch the smoothing off, with do_..._smooth: False)
    from simple_jax.mock import IntensityMock
    if name.startswith("realspace_paper_") and "small" not in name and not os.path.exists(
            os.path.join(VALIDATION_DIR, "inputs", "hetdex_like_mask_311.h5")):
        pytest.skip("the 311^3 inputs are not made (python -m validation.paper)")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        IntensityMock(load_config(name))

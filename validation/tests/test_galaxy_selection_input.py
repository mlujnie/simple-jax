"""Tests that galaxy_selection is checked when the mock is made (audit
finding M23): a value that is not 'all', 'detected' or 'undetected', a
missing 'intensity' or 'n_gal' entry, and 'undetected' without a flux limit
raise a ValueError in IntensityMock, and so in the classes built on it
(LognormalIntensityMock, Power_Spectrum_Model). Before, a misspelled value
raised a KeyError only when the maps were painted, and 'undetected' without
a flux limit gave an empty map and P(k) = 0 without an error.

The configs are the validation's: config 1 (realspace_unsmoothed) has no
flux limit; realspace_paper_small_undetected has a flux-limit table in z,
realspace_limit_ngal a limit_ngal number and realspace_probabilistic a
min_flux mesh, each with the undetected galaxies in the intensity map or
the detected ones in the galaxy map.
"""
import astropy.units as u
import pytest

from validation.configs import load_config

pytestmark = pytest.mark.fast

CLASSES = ["IntensityMock", "LognormalIntensityMock", "Power_Spectrum_Model"]


def make(config, cls="IntensityMock"):
    """An instance of the class `cls` for the config; skips without jax."""
    module = {"IntensityMock": "simple_jax.mock", "LognormalIntensityMock": "simple_jax.simple_interface",
              "Power_Spectrum_Model": "simple_jax.model"}[cls]
    return getattr(pytest.importorskip(module), cls)(config)


def with_selection(name, **selection):
    """The config `name` with the entries of galaxy_selection replaced."""
    config = load_config(name)
    return dict(config, galaxy_selection=dict(config["galaxy_selection"], **selection))


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("tracer", ["intensity", "n_gal"])
def test_unknown_selection(cls, tracer):
    with pytest.raises(ValueError, match=f"galaxy_selection\\['{tracer}'\\] is 'detect'"):
        make(with_selection("realspace_paper_small_undetected", **{tracer: "detect"}), cls)


@pytest.mark.parametrize("tracer", ["intensity", "n_gal"])
def test_missing_key(tracer):
    config = load_config("realspace_unsmoothed")
    selection = {key: value for key, value in config["galaxy_selection"].items() if key != tracer}
    with pytest.raises(ValueError, match=f"galaxy_selection needs the key '{tracer}'"):
        make(dict(config, galaxy_selection=selection))


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("tracer", ["intensity", "n_gal"])
def test_undetected_without_flux_limit(cls, tracer):
    """Config 1 has neither min_flux nor limit_ngal: every galaxy is detected,
    so a map of the undetected ones has no galaxies."""
    with pytest.raises(ValueError, match=f"galaxy_selection\\['{tracer}'\\] = 'undetected' needs a flux limit"):
        make(with_selection("realspace_unsmoothed", **{tracer: "undetected"}), cls)


@pytest.mark.parametrize("selection", ["all", "detected"])
def test_other_selections_without_flux_limit(selection):
    """Without a flux limit, 'all' and 'detected' are both all galaxies."""
    make(with_selection("realspace_unsmoothed", intensity=selection, n_gal=selection))


@pytest.mark.parametrize("name", ["realspace_paper_small_undetected", "realspace_limit_ngal",
                                  "realspace_probabilistic"])
def test_undetected_with_flux_limit(name):
    """'undetected' is accepted with each form of the flux limit: a table in z,
    limit_ngal, and a mesh."""
    mock = make(with_selection(name, intensity="undetected"))
    assert mock.galaxy_selection["intensity"] == "undetected"

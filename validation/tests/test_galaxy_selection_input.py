"""Tests that galaxy_selection is checked when the mock is made (audit
finding M23): a value that is not 'all', 'detected' or 'undetected', a
missing key, and a selection that leaves a map without galaxies raise a
ValueError in IntensityMock, and so in the classes built on it
(LognormalIntensityMock, Power_Spectrum_Model); and the model raises one
for a galaxy map with a slice without galaxies. Before, a misspelled value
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


@pytest.mark.parametrize("selection, min_flux", [("undetected", 1e-19), ("detected", 1e-13)])
def test_intensity_selection_without_galaxies(selection, min_flux):
    """A flux limit that leaves the intensity map without galaxies in the
    whole box: the expected mean intensity, which the map is divided by, is 0.
    Config 1 with Lmax = 1e44 erg/s (z = 2.0 to 2.45; a galaxy of
    Lmin = 1e41 erg/s has a flux of at least 2.0e-18 erg/s/cm^2 and one of
    Lmax at most 3.3e-15): min_flux = 1e-19 erg/s/cm^2 detects every galaxy,
    1e-13 none."""
    config = dict(with_selection("realspace_unsmoothed", intensity=selection),
                  min_flux=min_flux * u.erg / u.s / u.cm**2, Lmax=1e44 * u.erg / u.s)
    with pytest.raises(ValueError, match="no galaxies in the whole box"):
        make(config)
    # the same limit is accepted for the other selection
    other = {"undetected": "detected", "detected": "undetected"}[selection]
    make(dict(config, galaxy_selection=dict(config["galaxy_selection"], intensity=other)))


def test_model_refuses_empty_slices_of_the_galaxy_map():
    """A flux limit below the flux of Lmin on the near side of the box, with
    the undetected galaxies in the galaxy map: n_bar = 0 in the near slices.
    The mock sets delta = 0 there and its P(k) is finite; the model divides
    by n_bar of each slice, and raises instead of returning inf (n_gal) and
    NaN (cross). The intensity model does not use n_bar and is returned.
    Config 1 (z = 1.96 to 2.49 at the slice centres) with min_flux = 2.5e-18
    erg/s/cm^2, the flux of a galaxy of Lmin = 1e41 erg/s at z = 2.26."""
    model = pytest.importorskip("simple_jax.model")
    import numpy as np
    config = dict(with_selection("realspace_unsmoothed", n_gal="undetected"), min_flux=2.5e-18 * u.erg / u.s / u.cm**2)
    pk = model.Power_Spectrum_Model(config)
    n_bar = np.asarray(pk.slice_inputs()[3])
    assert 0 < np.sum(n_bar == 0) < len(n_bar)  # some slices without galaxies, not all
    for tracer in ["n_gal", "cross"]:
        with pytest.raises(ValueError, match="does not describe a galaxy map with empty slices"):
            pk.get_model(tracer)
    assert np.all(np.isfinite(pk.get_model("intensity")[1]))

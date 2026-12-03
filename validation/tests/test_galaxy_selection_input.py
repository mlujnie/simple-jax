"""Tests that galaxy_selection is checked when the mock is made (audit
finding M23): a value that is not 'all', 'detected' or 'undetected', a
missing 'intensity' or 'n_gal' entry, 'undetected' without a flux limit, and
a flux limit that leaves the intensity map without galaxies raise a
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
    Config 1 with Lmax = 1e44 erg/s (slice centres from z = 1.945 to 2.503;
    a galaxy of Lmin = 1e41 erg/s has a flux of at least 1.91e-18 erg/s/cm^2
    and one of Lmax at most 3.53e-15): min_flux = 1e-19 erg/s/cm^2 detects
    every galaxy, 1e-13 none. The limit is given as a number and as a
    function of z."""
    limit = min_flux * u.erg / u.s / u.cm**2
    for form in [limit, lambda z: limit]:
        config = dict(with_selection("realspace_unsmoothed", intensity=selection),
                      min_flux=form, Lmax=1e44 * u.erg / u.s)
        with pytest.raises(ValueError, match="no galaxies in the whole box"):
            make(config)
        # the same limit is accepted for the other selection
        other = {"undetected": "detected", "detected": "undetected"}[selection]
        make(dict(config, galaxy_selection=dict(config["galaxy_selection"], intensity=other)))


def test_intensity_selection_without_galaxies_with_a_table(tmp_path):
    """The same with the flux limit as an ECSV table in z: 1e-19 erg/s/cm^2
    at every redshift of the table (z = 1.8 to 2.7, wider than config 1's
    box), so that every galaxy is detected: 'undetected' in the intensity map
    raises, 'detected' is accepted."""
    from astropy.table import Table
    name = str(tmp_path / "flux_limit.ecsv")
    Table({"redshift": [1.8, 2.7], "min_flux": [1e-19, 1e-19] * u.erg / u.s / u.cm**2}).write(name, format="ascii.ecsv")
    with pytest.raises(ValueError, match="no galaxies in the whole box"):
        make(dict(with_selection("realspace_unsmoothed", intensity="undetected"), min_flux=name))
    make(dict(with_selection("realspace_unsmoothed", intensity="detected"), min_flux=name))


def test_nan_flux_limit_is_not_an_empty_selection():
    """A flux limit that is NaN gives a luminosity density that is NaN, not
    0: it is not reported as 'no galaxies in the whole box'."""
    import numpy as np
    config = dict(with_selection("realspace_unsmoothed", intensity="undetected"),
                  min_flux=np.nan * u.erg / u.s / u.cm**2)
    try:
        make(config)
    except ValueError as error:  # another check may refuse a NaN; not this one
        assert "no galaxies in the whole box" not in str(error)


def test_intensity_selection_without_galaxies_in_part_of_the_box():
    """Control: an intensity map whose selection has no galaxies in some
    slices only is accepted. Config 1 with min_flux = 2.5e-18 erg/s/cm^2 (the
    flux of a galaxy of Lmin at z = 2.24) and 'undetected': no galaxies in
    the 36 near slices of 64."""
    mock = make(dict(with_selection("realspace_unsmoothed", intensity="undetected"),
                     min_flux=2.5e-18 * u.erg / u.s / u.cm**2))  # skips without jax
    import numpy as np
    from simple_jax import mean_intensity
    z = mock.slice_redshifts()
    rho_L = np.asarray(mean_intensity.luminosity_density(z, "undetected", mock.lf, mock.cosmo, mock.flux_limit(z)))
    assert np.sum(rho_L == 0) == 36 and np.sum(rho_L > 0) == 28


def test_model_refuses_empty_slices_of_the_galaxy_map():
    """A flux limit below the flux of Lmin on the near side of the box, with
    the undetected galaxies in the galaxy map: n_bar = 0 in the near slices.
    The mock sets delta = 0 there and its P(k) is finite; the model divides
    by n_bar of each slice, and get_model and get_noise raise for n_gal,
    cross and sky_subtracted_cross (before: inf for n_gal, NaN for the two cross
    models, or finite and wrong if the maps share no galaxies). The intensity
    models do not use n_bar and are returned.
    Config 1 (z = 1.945 to 2.503 at the slice centres) with min_flux = 2.5e-18
    erg/s/cm^2, the flux of a galaxy of Lmin = 1e41 erg/s at z = 2.24: 36 of
    the 64 slices are empty."""
    model = pytest.importorskip("simple_jax.model")
    import numpy as np
    limit = 2.5e-18 * u.erg / u.s / u.cm**2
    N_mesh = load_config("realspace_unsmoothed")["N_mesh"]
    # the limit as a number and as a mesh with that value in every cell
    for min_flux in [limit, np.full(N_mesh, limit.value) * limit.unit]:
        config = dict(with_selection("realspace_unsmoothed", n_gal="undetected"), min_flux=min_flux)
        pk = model.Power_Spectrum_Model(config)
        n_bar = np.asarray(pk.slice_inputs()[3])
        assert np.sum(n_bar == 0) == 36 and len(n_bar) == 64  # some slices without galaxies, not all
        for tracer in ["n_gal", "cross", "sky_subtracted_cross"]:
            for function in [pk.get_model, pk.get_noise]:
                with pytest.raises(ValueError, match="does not describe a galaxy map with empty slices"):
                    function(tracer)
        for tracer in ["intensity", "sky_subtracted_intensity"]:
            assert np.all(np.isfinite(pk.get_model(tracer)[1]))
            assert np.all(np.isfinite(pk.get_noise(tracer)["P0"]))

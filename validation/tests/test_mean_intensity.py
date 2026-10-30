"""Tests of the expected mean intensity and galaxy density per redshift:
SIMPLE's mean_intensity_per_redshift and the JAX port's,
simple_jax.mean_intensity.

At redshift z, with phi(L) = dn/dL, both compute

    n_bar(z) = int phi(L) dL,  I(z) = c / (4 pi sr lambda_0 H(z) (1 + z)^2) int phi(L) L dL

over [Lmin, Lmax] (all galaxies), [L_lim, Lmax] (detected) or [Lmin, L_lim]
(undetected), L_lim = 4 pi D_L(z)^2 min_flux(z), by the trapezoid rule on
10^4 luminosities spaced evenly in log L (10^5 for n_bar of all galaxies),
with phi the table interpolated linearly in log L and log phi. When min_flux
is a 3D mesh, both return the mean of the painted mesh in each slice.

SIMPLE needs Python 3.8 and JAX a recent Python, so the two never run
together. Each is compared instead with numpy_copy, a copy of SIMPLE fb42ed3's
algorithm in numpy, scipy and astropy, to 1e-10. Run in two environments
(SIMPLE on Python 3.8, JAX on 3.13), SIMPLE and JAX differed from each other
by at most 7.2e-14 on these inputs.
"""
import astropy.constants as const
import astropy.units as u
import numpy as np
import pytest
from astropy.cosmology import Cosmology
from astropy.table import Table
from scipy.integrate import trapezoid
from scipy.interpolate import interp1d

from validation.backends import I_UNIT
from validation.configs import load_config
from validation.intensity import evaluate

pytestmark = pytest.mark.fast

# config 1 has no flux limit, so all three selections are all galaxies;
# config 3 has the flux-limit table in z (the same in its three configs)
CONFIGS = {"config 1": "realspace_unsmoothed", "config 3": "realspace_paper_small_detected"}
# redshifts in the box (z = 2.0 to 2.45) and beyond both ends of config 3's
# flux-limit table (z = 1.933 to 2.516), where min_flux is constant
Z = np.array([1.9, 2.0, 2.1, 2.224537598696936, 2.35, 2.45, 2.6])
CODES = ["simple", "jax"]
TRACERS = ["intensity", "n_gal"]
SELECTIONS = ["all", "detected", "undetected"]


def inputs(name):
    """The config, its luminosity unit in erg/s, its table L (in that unit)
    and dn/dL, Lmin and Lmax (in that unit), its astropy cosmology, and
    min_flux at Z in erg/s/cm^2 (None without a flux limit)."""
    config = load_config(CONFIGS[name])
    unit = evaluate(config["luminosity_unit"]).to_value(u.erg / u.s)
    table = Table.read(config["luminosity_function"], format="csv")
    Lmin, Lmax = [evaluate(config[key]).to_value(u.erg / u.s) / unit for key in ("Lmin", "Lmax")]
    cosmo = Cosmology.read(config["cosmology"], format="ascii.ecsv")
    S_lim = None
    if "min_flux" in config:
        flux_table = Table.read(config["min_flux"], format="ascii.ecsv")
        S = flux_table["min_flux"].quantity.to_value(u.erg / u.s / u.cm**2)
        S_lim = np.interp(Z, flux_table["redshift"], S)  # constant beyond the ends
    return config, unit, np.asarray(table["L"]), np.asarray(table["dn/dL"]), Lmin, Lmax, cosmo, S_lim


def numpy_copy(name, tracer, selection):
    """SIMPLE's mean_intensity_per_redshift at Z, in Mpc^-3 or I_UNIT."""
    config, unit, L_table, phi_table, Lmin, Lmax, cosmo, S_lim = inputs(name)
    log_phi = interp1d(np.log10(L_table), np.log10(phi_table), fill_value="extrapolate")
    Lmax = Lmax if np.isfinite(Lmax) else 1e10 * Lmin

    def integral(L_low, L_high, moment, n=10000):
        L = np.logspace(np.log10(L_low), np.log10(L_high), n)
        return trapezoid(10 ** log_phi(np.log10(L)) * L**moment, L)

    if selection == "all" or S_lim is None:
        if tracer == "n_gal":
            return np.full(len(Z), integral(Lmin, Lmax, 0, n=100000))
        L_low, L_high = np.full(len(Z), Lmin), np.full(len(Z), Lmax)
    else:
        L_lim = 4 * np.pi * cosmo.luminosity_distance(Z).to_value(u.cm)**2 * S_lim / unit
        L_low = L_lim if selection == "detected" else np.full(len(Z), Lmin)
        L_high = np.full(len(Z), Lmax) if selection == "detected" else L_lim
    moment = 0 if tracer == "n_gal" else 1
    result = np.array([integral(lo, hi, moment) for lo, hi in zip(L_low, L_high)])
    if tracer == "n_gal":
        return result
    rho_L = result * unit * u.erg / u.s / u.Mpc**3
    lambda_0 = evaluate(config["lambda_restframe"])
    I = const.c * rho_L / (4 * np.pi * u.sr * lambda_0 * cosmo.H(Z) * (1 + Z)**2)
    return I.to_value(I_UNIT)


def make_mock(name):
    """A LognormalIntensityMock of the config; skips if SIMPLE is not installed."""
    simple = pytest.importorskip("simple.simple")
    return simple.LognormalIntensityMock(dict(load_config(CONFIGS[name]), seed_lognormal=1))


def run(code, name, tracer, selection):
    """mean_intensity_per_redshift at Z from SIMPLE or simple_jax, in Mpc^-3 or I_UNIT."""
    if code == "simple":
        value = make_mock(name).mean_intensity_per_redshift(Z, galaxy_selection=selection,
                                                            tracer=tracer)
        return value.to_value(u.Mpc**-3 if tracer == "n_gal" else I_UNIT)
    mean_intensity = pytest.importorskip("simple_jax.mean_intensity")  # skips without jax
    from simple_jax.cosmology import from_astropy
    config, unit, L_table, phi_table, Lmin, Lmax, cosmo, S_lim = inputs(name)
    lf = mean_intensity.luminosity_function_table(L_table, phi_table, Lmin, Lmax, unit)
    lambda_0 = evaluate(config["lambda_restframe"]).to_value(u.AA)
    return np.asarray(mean_intensity.mean_per_redshift(Z, tracer, selection, lf,
                                                       from_astropy(cosmo), S_lim, lambda_0))


@pytest.mark.parametrize("selection", SELECTIONS)
@pytest.mark.parametrize("tracer", TRACERS)
@pytest.mark.parametrize("name", CONFIGS)
@pytest.mark.parametrize("code", CODES)
def test_matches_simple_algorithm(code, name, tracer, selection):
    np.testing.assert_allclose(run(code, name, tracer, selection),
                               numpy_copy(name, tracer, selection), rtol=1e-10)


@pytest.mark.parametrize("code", CODES)
def test_slice_means_for_a_flux_limit_mesh(code):
    # with min_flux a 3D mesh, the mean of each LOS slice of the painted
    # intensity and galaxy meshes (here random numbers)
    rng = np.random.default_rng(1)
    meshes = {tracer: rng.uniform(size=(64, 64, 64)) for tracer in TRACERS}
    expected = {tracer: meshes[tracer].mean(axis=(1, 2)) for tracer in TRACERS}
    for tracer in TRACERS:
        if code == "simple":
            lim = make_mock("config 3")
            lim.min_flux = np.full((64, 64, 64), 1e-17) * u.erg / u.s / u.cm**2
            lim.intensity_mesh, lim.n_gal_mesh = meshes["intensity"], meshes["n_gal"]
            result = lim.mean_intensity_per_redshift(Z, galaxy_selection="detected", tracer=tracer)
        else:
            mean_intensity = pytest.importorskip("simple_jax.mean_intensity")
            result = mean_intensity.slice_means(meshes[tracer])
        np.testing.assert_allclose(result, expected[tracer], rtol=1e-12)


def test_jit():
    # the same numbers when compiled with jax.jit (tracer and selection static)
    jax = pytest.importorskip("jax")
    mean_intensity = pytest.importorskip("simple_jax.mean_intensity")
    from simple_jax.cosmology import from_astropy
    config, unit, L_table, phi_table, Lmin, Lmax, cosmo, S_lim = inputs("config 3")
    lf = mean_intensity.luminosity_function_table(L_table, phi_table, Lmin, Lmax, unit)
    params = from_astropy(cosmo)
    for tracer in TRACERS:
        def f(z, S):
            return mean_intensity.mean_per_redshift(z, tracer, "detected", lf, params, S, 1215.67)
        np.testing.assert_allclose(jax.jit(f)(Z, S_lim), f(Z, S_lim), rtol=1e-14)

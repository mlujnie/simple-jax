"""Tests of the JAX background cosmology, simple_jax.cosmology, against astropy.

simple_jax.cosmology copies astropy's FlatLambdaCDM and FlatwCDM (see its
docstring), so E(z), H(z), D(z) and D_L(z) must agree with astropy to
rounding: on z = 0 to 6 the largest relative difference was 3.3e-14 (astropy
8.0.2), so the tests use 1e-12. Its gradients with respect to the parameters
are checked against central finite differences of astropy.
"""
import astropy.units as u
import numpy as np
import pytest
from astropy.cosmology import Cosmology, FlatLambdaCDM, Flatw0waCDM, FlatwCDM, LambdaCDM

from validation.configs import load_config

pytestmark = pytest.mark.fast

COSMOLOGIES = {
    # the validation cosmology: Planck18 with one 0.06 eV neutrino
    "example": lambda: Cosmology.read(load_config("realspace_unsmoothed")["cosmology"],
                                      format="ascii.ecsv"),
    "three massive neutrinos": lambda: FlatLambdaCDM(H0=68, Om0=0.3, Tcmb0=2.7255, Neff=3.046,
                                                     m_nu=[0.02, 0.03, 0.05] * u.eV),
    # floor(Neff) = 4 species, so that Neff is shared over len(m_nu), not over 3
    "four neutrino species": lambda: FlatLambdaCDM(H0=68, Om0=0.3, Tcmb0=2.7255, Neff=4.2,
                                                   m_nu=[0, 0.01, 0.02, 0.05] * u.eV),
    "massless neutrinos": lambda: FlatLambdaCDM(H0=68, Om0=0.3, Tcmb0=2.7255, Neff=3.046),
    # as SIMPLE makes it from a dict, with astropy's default Tcmb0 = 0 (no radiation)
    "wCDM without radiation": lambda: FlatwCDM(H0=70, Om0=0.3, w0=-0.9),
}


@pytest.mark.parametrize("name", COSMOLOGIES)
def test_matches_astropy(name):
    cosmology = pytest.importorskip("simple_jax.cosmology")
    astropy_cosmo = COSMOLOGIES[name]()
    params = cosmology.from_astropy(astropy_cosmo)
    z = np.linspace(0, 6, 601)
    np.testing.assert_allclose(cosmology.efunc(z, params), astropy_cosmo.efunc(z), rtol=1e-12)
    np.testing.assert_allclose(cosmology.hubble(z, params),
                               astropy_cosmo.H(z).to_value(u.km / u.s / u.Mpc), rtol=1e-12)
    np.testing.assert_allclose(cosmology.comoving_distance(z, params),
                               astropy_cosmo.comoving_distance(z).to_value(u.Mpc), rtol=1e-12)
    np.testing.assert_allclose(cosmology.luminosity_distance(z, params),
                               astropy_cosmo.luminosity_distance(z).to_value(u.Mpc), rtol=1e-12)


@pytest.mark.parametrize("parameter", ["H0", "Om0", "Neff", "w0", "m_nu"])
def test_gradient(parameter):
    # d D(z) / d parameter at the validation redshift, from jax.grad and from
    # a central finite difference of astropy with a relative step of 1e-5
    # (for m_nu: the third, massive species)
    jax = pytest.importorskip("jax")
    cosmology = pytest.importorskip("simple_jax.cosmology")
    z = 2.224537598696936
    base = dict(H0=67.66, Om0=0.30966, Tcmb0=2.7255, Neff=3.046, m_nu=[0.0, 0.0, 0.06], w0=-1.0)

    def astropy_cosmo(**change):
        p = dict(base, **change)
        return FlatwCDM(H0=p["H0"], Om0=p["Om0"], Tcmb0=p["Tcmb0"], Neff=p["Neff"],
                        m_nu=p["m_nu"] * u.eV, w0=p["w0"])

    def astropy_distance(**change):
        return astropy_cosmo(**change).comoving_distance(z).to_value(u.Mpc)

    params = cosmology.from_astropy(astropy_cosmo())
    gradient = jax.grad(cosmology.comoving_distance, argnums=1)(z, params)[parameter]
    if parameter == "m_nu":
        gradient, h = gradient[2], 0.06e-5
        expected = (astropy_distance(m_nu=[0, 0, 0.06 + h])
                    - astropy_distance(m_nu=[0, 0, 0.06 - h])) / (2 * h)
    else:
        h = 1e-5 * abs(base[parameter])
        expected = (astropy_distance(**{parameter: base[parameter] + h})
                    - astropy_distance(**{parameter: base[parameter] - h})) / (2 * h)
    np.testing.assert_allclose(gradient, expected, rtol=1e-6)


def test_scalar_redshift():
    # a scalar z gives a scalar, so jax.grad of H(z) works
    jax = pytest.importorskip("jax")
    cosmology = pytest.importorskip("simple_jax.cosmology")
    params = cosmology.from_astropy(COSMOLOGIES["example"]())
    assert cosmology.hubble(2.0, params).shape == ()
    assert cosmology.comoving_distance(2.0, params).shape == ()
    assert jax.grad(cosmology.hubble, argnums=1)(2.0, params)["Om0"] > 0


@pytest.mark.parametrize("astropy_cosmo", [Flatw0waCDM(H0=70, Om0=0.3, w0=-0.9, wa=0.1),
                                           LambdaCDM(H0=70, Om0=0.3, Ode0=0.6)],
                         ids=["w0waCDM", "curved"])
def test_unsupported_cosmology(astropy_cosmo):
    # other cosmologies are refused, not silently treated as flat LambdaCDM or wCDM
    cosmology = pytest.importorskip("simple_jax.cosmology")
    with pytest.raises(ValueError):
        cosmology.from_astropy(astropy_cosmo)


def test_jit():
    # the same numbers when compiled with jax.jit
    jax = pytest.importorskip("jax")
    cosmology = pytest.importorskip("simple_jax.cosmology")
    params = cosmology.from_astropy(COSMOLOGIES["example"]())
    z = np.linspace(0, 6, 61)
    np.testing.assert_allclose(jax.jit(cosmology.comoving_distance)(z, params),
                               cosmology.comoving_distance(z, params), rtol=1e-14)

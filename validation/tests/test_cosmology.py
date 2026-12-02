"""Tests of simple_jax.cosmology, the tables of H(z), D(z) and D_L(z) that
astropy computes for the JAX code, and of a mock made with a cosmology
other than flat LambdaCDM or wCDM.

The tables are cubic splines through astropy's values every 1e-3 in z
(see simple_jax.cosmology). For a box at the validation redshift
z_mid = 2.2245 (tables from z = -0.1 to 4.55), they agree with astropy to at most
1.7e-13 relative in H, D and D_L above z = 0.05, and to 5e-11 Mpc absolute
at all z (astropy 8.0.2, the cosmologies below), so the tests use
rtol = 1e-12 and atol = 1e-8 Mpc (1e-8 km/s/Mpc for H).
"""
import astropy.units as u
import numpy as np
import pytest
from astropy.cosmology import (Cosmology, FlatLambdaCDM, Flatw0waCDM, FlatwCDM, LambdaCDM, Planck18,
                               w0waCDM, w0wzCDM, wpwaCDM)

from validation.configs import load_config

pytestmark = pytest.mark.fast

Z_MID = load_config("realspace_unsmoothed")["redshift"]  # 2.2245
NU = [0.0, 0.0, 0.06] * u.eV  # one massive neutrino, as the validation cosmology
COSMOLOGIES = {
    # the validation cosmology: Planck18 with one 0.06 eV neutrino
    "example": lambda: Cosmology.read(load_config("realspace_unsmoothed")["cosmology"],
                                      format="ascii.ecsv"),
    "three massive neutrinos": lambda: FlatLambdaCDM(H0=68, Om0=0.3, Tcmb0=2.7255,
                                                     m_nu=[0.02, 0.03, 0.05] * u.eV),
    # as SIMPLE makes it from a dict, with astropy's default Tcmb0 = 0 (no radiation)
    "wCDM without radiation": lambda: FlatwCDM(H0=70, Om0=0.3, w0=-0.9),
    "flat w0waCDM": lambda: Flatw0waCDM(H0=67.7, Om0=0.31, w0=-0.9, wa=0.2, Tcmb0=2.7255, m_nu=NU),
    "open w0waCDM": lambda: w0waCDM(H0=67.7, Om0=0.31, Ode0=0.6, w0=-0.9, wa=0.2, Tcmb0=2.7255, m_nu=NU),
    "closed LambdaCDM": lambda: LambdaCDM(H0=70, Om0=0.3, Ode0=0.8, Tcmb0=2.7255),
    "wpwaCDM": lambda: wpwaCDM(H0=70, Om0=0.3, Ode0=0.7, wp=-0.9, wa=0.3, zp=0.5),
    "w0wzCDM": lambda: w0wzCDM(H0=70, Om0=0.3, Ode0=0.7, w0=-1.0, wz=0.1),
}


@pytest.mark.parametrize("name", COSMOLOGIES)
def test_matches_astropy(name):
    cosmology = pytest.importorskip("simple_jax.cosmology")  # skips the test without JAX
    astropy_cosmo = COSMOLOGIES[name]()
    cosmo = cosmology.from_astropy(astropy_cosmo, Z_MID)
    z = np.linspace(-0.1, 2 * Z_MID + 0.1, 7777)  # mostly between the tables' nodes
    for jax_f, astropy_f in [(cosmology.hubble, astropy_cosmo.H),
                             (cosmology.comoving_distance, astropy_cosmo.comoving_distance),
                             (cosmology.luminosity_distance, astropy_cosmo.luminosity_distance)]:
        np.testing.assert_allclose(jax_f(z, cosmo), astropy_f(z).value, rtol=1e-12, atol=1e-8)


def test_nan_outside_the_tables():
    cosmology = pytest.importorskip("simple_jax.cosmology")
    cosmo = cosmology.from_astropy(COSMOLOGIES["example"](), Z_MID)
    z_max = 2 * Z_MID + 0.1
    assert np.all(np.isnan(cosmology.comoving_distance([-0.1 - 1e-9, z_max + 1e-9], cosmo)))
    assert np.all(np.isfinite(cosmology.hubble([-0.1, z_max], cosmo)))


@pytest.mark.parametrize("z_mid, L_x", [(0.05, 64.0), (0.3, 1000.0), (Z_MID, 512.0)])
def test_redshift_along_los_at_low_z(z_mid, L_x):
    # the redshifts along the line of sight of a box of L_x Mpc/h at z_mid, also at
    # low z_mid (the tables start at z = -0.1): dz is SIMPLE's recipe with astropy's D,
    # and z is the redshift at the distance D(z_mid - dz) + x, so that astropy's D(z)
    # gives x back to 1e-7 Mpc
    catalog = pytest.importorskip("simple_jax.catalog")
    from simple_jax import cosmology
    astropy_cosmo = COSMOLOGIES["example"]()
    h, D = astropy_cosmo.h, lambda z: astropy_cosmo.comoving_distance(z).value
    x = np.linspace(0, L_x, 101)  # Mpc/h
    z, dz = catalog.redshift_along_los(x, z_mid, L_x, cosmology.from_astropy(astropy_cosmo, z_mid))
    dzs = np.linspace(0, z_mid, 1000)  # as catalog.redshift_along_los, with astropy's D
    expected_dz = np.interp(L_x / h, D(z_mid + dzs) - D(z_mid - dzs), dzs)
    np.testing.assert_allclose(dz, expected_dz, rtol=1e-12)
    np.testing.assert_allclose(D(np.asarray(z)) - D(z_mid - expected_dz), x / h, rtol=0, atol=1e-7)

@pytest.mark.parametrize("name", COSMOLOGIES)
@pytest.mark.parametrize("z_mid", [0.05, Z_MID, 6.0])
def test_redshift_at_distance(name, z_mid):
    # redshift_at_distance is the inverse of D(z). Against the D(z) spline: z -> D -> z
    # gives z back to 1e-12 on 20001 redshifts between the tables' nodes, over the whole
    # table for z_mid = 0.05 and 2.2245 and from z_mid / 2 to 3 z_mid / 2 for z_mid = 6
    # (measured at most 9e-14, and 4e-11 for z_mid = 6, where astropy's own D(z) is
    # accurate to about 1e-10, see the module docstring; so 1e-10 there). Against astropy:
    # its D at the returned z is the D asked for to 1e-7 Mpc (1e-10 in z; measured 2e-8 Mpc)
    cosmology = pytest.importorskip("simple_jax.cosmology")
    astropy_cosmo = COSMOLOGIES[name]()
    cosmo = cosmology.from_astropy(astropy_cosmo, z_mid)
    lo, hi = (-0.1, 2 * z_mid + 0.1) if z_mid < 6 else (z_mid / 2, 3 * z_mid / 2)
    z = np.linspace(lo, hi, 20001)
    z_back = np.asarray(cosmology.redshift_at_distance(cosmology.comoving_distance(z, cosmo), cosmo))
    np.testing.assert_allclose(z_back, z, rtol=0, atol=1e-12 if z_mid < 6 else 1e-10)
    D = astropy_cosmo.comoving_distance(z[::10]).to_value(u.Mpc)
    z_back = np.asarray(cosmology.redshift_at_distance(D, cosmo))
    np.testing.assert_allclose(astropy_cosmo.comoving_distance(z_back).to_value(u.Mpc), D, rtol=0, atol=1e-7)
    # NaN outside the tables, a scalar for a scalar, and the same under jax.jit (to rounding)
    import jax
    D_ends = np.asarray(cosmology.comoving_distance([-0.1, 2 * z_mid + 0.1], cosmo))
    assert np.all(np.isnan(cosmology.redshift_at_distance(D_ends + [-1e-6, 1e-6], cosmo)))
    assert cosmology.redshift_at_distance(D[5], cosmo).shape == ()
    np.testing.assert_allclose(jax.jit(cosmology.redshift_at_distance)(D, cosmo), z_back, rtol=0, atol=1e-14)


def test_derivative_and_jit():
    # jax.grad of D(z) is c / H(z), the integrand of D; a scalar z gives a
    # scalar; jax.jit gives the same numbers
    jax = pytest.importorskip("jax")
    cosmology = pytest.importorskip("simple_jax.cosmology")
    astropy_cosmo = COSMOLOGIES["open w0waCDM"]()
    cosmo = cosmology.from_astropy(astropy_cosmo, Z_MID)
    assert cosmology.hubble(2.0, cosmo).shape == ()
    for z in [0.5, 2.0, 2.2245, 4.0]:
        dD_dz = jax.grad(cosmology.comoving_distance)(z, cosmo)
        np.testing.assert_allclose(dD_dz, cosmology.C_KMS / astropy_cosmo.H(z).value, rtol=1e-9)
    z = np.linspace(0, 4.5, 61)
    np.testing.assert_allclose(jax.jit(cosmology.luminosity_distance)(z, cosmo),
                               cosmology.luminosity_distance(z, cosmo), rtol=1e-14, atol=1e-12)


def test_sky_radius_in_a_curved_universe():
    # the comoving radius of the footprint is the transverse comoving
    # distance times the angle, as SIMPLE's kpc_comoving_per_arcmin
    prepare = pytest.importorskip("simple_jax.prepare")
    from simple_jax import cosmology
    astropy_cosmo = COSMOLOGIES["open w0waCDM"]()
    R = prepare.sky_radius(Z_MID, 1e-3, cosmology.from_astropy(astropy_cosmo, Z_MID))
    expected = astropy_cosmo.comoving_transverse_distance(Z_MID).value * astropy_cosmo.h * 1e-3
    np.testing.assert_allclose(R, expected, rtol=1e-12)


# the cosmologies of test_aH, each with the E(z) = H(z) / H0 of the Friedmann
# equation written out here (None: astropy's, with photons and neutrinos)
AH_COSMOLOGIES = {
    "Planck18": (lambda: Planck18, None),
    "flat wCDM, w = -0.8": (lambda: FlatwCDM(H0=67.66, Om0=0.31, w0=-0.8),
                            lambda z: np.sqrt(0.31 * (1 + z)**3 + 0.69 * (1 + z)**(3 * (1 - 0.8)))),
    "flat wCDM, w = -1.2": (lambda: FlatwCDM(H0=67.66, Om0=0.31, w0=-1.2),
                            lambda z: np.sqrt(0.31 * (1 + z)**3 + 0.69 * (1 + z)**(3 * (1 - 1.2)))),
    # Omega_k = 1 - Om0 - Ode0 = +0.05 (open) and -0.05 (closed)
    "LambdaCDM, Omega_k = +0.05": (lambda: LambdaCDM(H0=67.66, Om0=0.31, Ode0=0.64),
                                   lambda z: np.sqrt(0.31 * (1 + z)**3 + 0.05 * (1 + z)**2 + 0.64)),
    "LambdaCDM, Omega_k = -0.05": (lambda: LambdaCDM(H0=67.66, Om0=0.31, Ode0=0.74),
                                   lambda z: np.sqrt(0.31 * (1 + z)**3 - 0.05 * (1 + z)**2 + 0.74)),
}


@pytest.mark.parametrize("name", AH_COSMOLOGIES)
def test_aH(name):
    # aH, which turns the generator's displacements into velocities, is
    # a H(z_mid) of the mock's cosmology in km/s per Mpc/h: 100 E(z_mid) /
    # (1 + z_mid), since H0 / h = 100 km/s/Mpc. With SIMPLE's
    # 100 sqrt(Om0 (1 + z)^3 + Ode0) / (1 + z), which holds for flat LambdaCDM
    # without radiation only, aH was 0.25 % too small for Planck18, 3.0 %
    # too small for w = -0.8, 1.6 % too large for w = -1.2, 2.3 % too small
    # for Omega_k = +0.05 and 2.4 % too large for Omega_k = -0.05 (z_mid =
    # 2.2245, simple-jax 40e4496, the cosmologies above), and the RSD
    # displacement v_x (1 + z) / H(z) with it.
    mock = pytest.importorskip("simple_jax.mock")
    make_cosmology, E = AH_COSMOLOGIES[name]
    astropy_cosmo = make_cosmology()
    lim = mock.IntensityMock(dict(open_w0wa_config(), cosmology=astropy_cosmo))
    if E is None:
        E = astropy_cosmo.efunc
    np.testing.assert_allclose(lim.generator_inputs()[2], 100 * E(lim.z_mid) / (1 + lim.z_mid), rtol=1e-12)


def open_w0wa_config():
    """The input dictionary of test_mock_with_open_w0wa_cosmology (also run
    compiled in test_batch.py)."""
    return dict(load_config("rsd_full"), cosmology=COSMOLOGIES["open w0waCDM"](), obs_mask=None,
                N_mesh=[16, 16, 16], box_size="np.array([128, 128, 128]) * u.Mpc / cosmo.h",
                do_angular_smooth=True, sigma_beam="2 * u.arcmin",
                sigma_noise="4.25e-12 * u.erg / u.s / u.cm**2 / u.sr / u.AA", kmin=None, kmax=None, nkbin=None)


def test_mock_with_open_w0wa_cosmology():
    # a small rsd_full mock with an open w0waCDM (as test_batch.py: 16^3
    # cells over 128 Mpc/h and a constant noise; the config's input P(k) and
    # f(k) files belong to the validation cosmology, not to this one): its
    # redshifts and fluxes are astropy's, its beam smoothing length is
    # (1 + z) D_A sigma_beam with astropy's D_A, and a mock from a seed is finite
    mock = pytest.importorskip("simple_jax.mock")
    astropy_cosmo = COSMOLOGIES["open w0waCDM"]()
    lim = mock.IntensityMock(open_w0wa_config())
    h, z_mid = astropy_cosmo.h, lim.z_mid
    np.testing.assert_allclose(lim.s_perp, (1 + z_mid) * astropy_cosmo.angular_diameter_distance(z_mid).value
                               * h * (2 * u.arcmin).to_value(u.rad), rtol=1e-12)
    # 100 galaxies at the cell centres along x (Mpc/h), at rest
    x = (np.arange(100) % 16 + 0.5) * 8.0
    position = np.stack([x, np.full(100, 4.0), np.full(100, 4.0)], axis=1)
    L = np.full(100, 1e43)  # erg/s
    cat = lim.catalog(position, L, velocity=np.zeros((100, 3)))
    # the box's half width dz: D(z_mid + dz) - D(z_mid - dz) is its length
    # (to SIMPLE's interpolation over 1000 dz, as test_catalog)
    dz, D = lim.delta_redshift, astropy_cosmo.comoving_distance
    np.testing.assert_allclose((D(z_mid + dz) - D(z_mid - dz)).value * h, 128.0, rtol=1e-6)
    # z is the redshift at the distance D(z_mid - dz) + x: astropy's D(z) gives x back to 1e-7 Mpc
    np.testing.assert_allclose(D(np.asarray(cat["cosmo_redshift"])).value - D(z_mid - dz).value, x / h,
                               rtol=0, atol=1e-7)
    D_L = astropy_cosmo.luminosity_distance(cat["cosmo_redshift"]).to_value(u.cm)
    np.testing.assert_allclose(cat["flux"], L / (4 * np.pi * D_L**2), rtol=1e-8)  # SIMPLE's D_L table, as test_catalog
    results = lim.simulate(1)
    assert all(np.all(np.isfinite(value)) for key, value in results.items() if "_P" not in key)

"""Tests of simple_jax.linear_power, the port of lognormal_galaxies'
eisensteinhubaonu/compute_pk (branch intensity-mapping, bb7334c): the linear
P(k) and growth rate f(k) that SIMPLE makes from the cosmology when a config
gives no input_pk_filename or f_growth_filename.

References (compute_pk prints 8 significant digits, so a table is rounded by
up to 5e-8 relative, and f by up to 5e-9 absolute):

* f(k): inputs/example_fnu.txt, compute_pk's _fnu.txt for config 1
  (Planck18 from inputs/example_cosmology.ecsv, z = 2.2245, n_s = 0.9645,
  ln(10^10 A_s) = 3.094, m_nu = 0.06 eV), made with the arguments SIMPLE
  passes (configs/generator_only.yaml). The port is within 5.0e-9.
* P(k): inputs/compute_pk_mnu0.2_z1.3.txt, lognormal_galaxies'
  eisensteinhubaonu/wavenumber_pk_mnu0.2_z1.3.txt copied unchanged: the P(k)
  of compute_pk at its first commit (e33c53f, 2016) for the cosmology then
  written in compute_pk.f90 (Om0 = 0.272, Ode0 = 0.728, Ob0 = 0.0456,
  h = 0.704, w = -1, n_s = 0.963, A_s = 2.46e-9 (0.809/0.8140756)^2,
  m_nu = 0.2 eV) at z = 1.3, the redshift in the file name. The P(k)
  calculation of e33c53f and bb7334c is the same line for line (bb7334c
  only adds the f(k) outputs and a branch for m_nu = 0). compute_pk takes
  A_s at k0 = 0.002/Mpc, the port at 0.05/Mpc, so the test moves A_s there,
  A_s(0.05/Mpc) = A_s(0.002/Mpc) (0.05 / 0.002)^(n_s - 1). The port is within
  5.8e-7: the Fortran writes many constants in single precision (e.g.
  0.0746, exp(1.)), which the port does not copy; with them in single
  precision the port is within 1.2e-7 (checked outside the tests).
  No P(k) table of bb7334c for config 1 is stored (no Fortran compiler here).
* sigma_8 at z = 0 for Planck18 against Planck 2018 VI (A&A 641, A6),
  Table 2, TT,TE,EE+lowE+lensing+BAO: sigma_8 = 0.8102, from
  ln(10^10 A_s) = 3.047 and n_s = 0.9665, with A_s at k = 0.05/Mpc (Sec.
  2.1), the pivot the port uses. The port gives 0.8121 (+0.23 %); the tolerance, 1 %, leaves room for the
  fitting formulae (EH98, EH99), whose accuracy is not checked here. It
  checks the amplitude and the arguments SIMPLE passes (compute_pk_simple),
  which no stored P(k) table of compute_pk covers.
* The growth g(z) = D(z)(1 + z) without neutrinos against Heath's (1977,
  MNRAS 179, 351) integral for w = -1, D(a) = 5/2 Om0 E(a) int_0^a da' /
  (a' E(a'))^3, with E = H/H0, as a check that does not come from
  compute_pk; and, for w != -1 (no stored compute_pk table has it),
  against the growth equation for D itself, D'' + (2 + dln H/dln a) D' =
  3/2 Omega_m(a) D in x = ln a, from the same start (D = D' = a at z = 147).
"""
import os

import h5py
import numpy as np
import pytest
from astropy import units as u
from astropy.cosmology import Cosmology, Flatw0waCDM, FlatwCDM, Planck18, w0wzCDM, wpwaCDM
from astropy.cosmology import units as cu
from scipy.integrate import quad, simpson, solve_ivp

from simple_jax import linear_power as lp

pytestmark = pytest.mark.fast

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Z1, N_S, LN_AS = 2.224537598696936, 0.9645, 3.094  # config 1 (configs/realspace_unsmoothed.yaml)


def test_f_matches_compute_pk_for_config1():
    """f(k) and the k grid of compute_pk for config 1, with SIMPLE's arguments (compute_pk_simple)."""
    cosmo = Cosmology.read(os.path.join(HERE, "inputs", "example_cosmology.ecsv"))
    k, P, f = lp.compute_pk_simple(cosmo, N_S, LN_AS, Z1)
    k_ref, f_ref = np.loadtxt(os.path.join(HERE, "inputs", "example_fnu.txt"), unpack=True)
    assert np.allclose(k, k_ref, rtol=1e-7, atol=0)  # 8 printed digits: 5e-8
    assert np.allclose(f, f_ref, rtol=0, atol=1e-8)  # 8 printed digits: 5e-9; the port is within 5.0e-9


def test_w_changing_with_redshift_needs_tables():
    """A cosmology whose dark-energy w changes with redshift (w0 = -0.9, wa = -0.5): P(k) and f(k) are
    not computed from it (the growth equation here holds w fixed; at simple-jax c48cfd5, with w fixed at
    w(z_mid), f was 1.1, 2.3 and 0.9 % too large and P 1.6 % too small, 1.1 and 0.5 % too large at
    z = 0.3, 1 and 2.2245 against the growth equation with astropy's E(z); the audit's finding W6 and
    its script R1/t4_aH.py, which gives the same numbers at 40e4496). The error
    names the two input keys; with both tables the mock runs, and a constant w is computed as before."""
    parameters = dict(H0=67.66, Om0=0.31, Ob0=0.049, Tcmb0=2.7255)
    w0wa = Flatw0waCDM(w0=-0.9, wa=-0.5, **parameters)
    # astropy's other classes with a w(z): wpwaCDM (w = wp + wa (a_p - a)) and w0wzCDM (w = w0 + wz z),
    # which have no attribute wa or another name for it, so the check must look at w(z) itself
    changing = [w0wa, wpwaCDM(Ode0=0.69, wp=-0.9, wa=0.2, zp=0.5, **parameters),
                w0wzCDM(Ode0=0.69, w0=-0.9, wz=0.1, **parameters)]
    for cosmo in changing:
        with pytest.raises(ValueError, match="input_pk_filename.*f_growth_filename"):
            lp.compute_pk_simple(cosmo, N_S, LN_AS, Z1)
    k, P, f = lp.compute_pk_simple(FlatwCDM(w0=-0.9, **parameters), N_S, LN_AS, Z1)  # a constant w
    assert np.all(np.isfinite(P)) and np.all(np.isfinite(f))

    # the mock: an error when it is made without one of the tables, and a finite mock with both
    # (the tables of the 16^3 rsd_full mock of test_cosmology.py, which belong to another cosmology)
    mock = pytest.importorskip("simple_jax.mock")  # skips the rest without JAX
    from validation.tests.test_cosmology import open_w0wa_config
    config = dict(open_w0wa_config(), cosmology=w0wa)
    for key in ["input_pk_filename", "f_growth_filename"]:
        with pytest.raises(ValueError, match="input_pk_filename.*f_growth_filename"):
            mock.IntensityMock({name: value for name, value in config.items() if name != key})
    results = mock.IntensityMock(config).simulate(1)
    assert all(np.all(np.isfinite(value)) for key, value in results.items() if "_P" not in key)
    assert results["N_galaxies"] > 0


def test_pk_matches_compute_pk_sample():
    """P(k) of compute_pk for its sample cosmology with m_nu = 0.2 eV at z = 1.3 (see the module docstring)."""
    k_ref, P_ref = np.loadtxt(os.path.join(HERE, "inputs", "compute_pk_mnu0.2_z1.3.txt"), unpack=True)
    As = 2.46e-9 * (0.809 / 0.8140756)**2 * (0.05 / 0.002)**(0.963 - 1)  # moved from 0.002/Mpc to 0.05/Mpc
    k, P, f = lp.compute_pk(0.272, 0.728, 0.0456, 0.704, -1.0, 0.963, As, 0.2, 1.3)
    assert np.allclose(k, k_ref, rtol=1e-7, atol=0)
    assert np.allclose(P, P_ref, rtol=1e-6, atol=0)  # the port is within 5.8e-7, see above


def test_sigma8_planck18():
    """sigma_8 at z = 0 for Planck18 (see the module docstring)."""
    k, P, f = lp.compute_pk_simple(Planck18, 0.9665, 3.047, 0.0)
    x = 8 * k  # R = 8 Mpc/h
    W = 3 * (np.sin(x) - x * np.cos(x)) / x**3  # Fourier transform of the top hat
    sigma8 = np.sqrt(simpson(k**3 * P / (2 * np.pi**2) * W**2, x=np.log(k)))
    assert abs(sigma8 / 0.8102 - 1) < 0.01


def heath(z, om0, ode0):
    """g = D/a and dln g/dln a for w = -1 from Heath's integral, D -> a in the matter era."""
    ok0 = 1 - om0 - ode0
    E = lambda a: np.sqrt(om0 / a**3 + ok0 / a**2 + ode0)
    a = 1 / (1 + z)
    I = quad(lambda b: 1 / (b * E(b))**3, 0, a, epsabs=0, epsrel=1e-13)[0]
    dlnE = (-3 * om0 / a**3 - 2 * ok0 / a**2) / (2 * E(a)**2)
    return 2.5 * om0 * E(a) * I / a, dlnE + 1 / (a**2 * E(a)**3 * I) - 1  # dln D/dln a = dln E/dln a + 1/(a^2 E^3 I)


@pytest.mark.parametrize("om0, ode0", [(1.0, 0.0), (0.3, 0.7), (0.30966, 0.6888463055445441), (0.3, 0.6)])
def test_growth_matches_heath(om0, ode0):
    """dln g/dln a agrees with Heath's integral (flat, SIMPLE's Planck18 with Omega_k = 1.5e-3, and
    Omega_k = 0.1). g agrees up to one constant: compute_pk starts at z = 147 with g = 1, g' = 0, which
    is the matter era only up to Omega_k(a), Omega_de(a) there (the constant is 1 + 2.9e-7 flat,
    1 + 2.6e-5 for Planck18 and 1 + 1.8e-3 for Omega_k = 0.1)."""
    ratios = []
    for z in [0.0, 1.0, Z1, 5.0]:
        g, dlng = lp.growth(z, om0, ode0, -1.0)
        g_h, dlng_h = heath(z, om0, ode0)
        assert abs(dlng - dlng_h) < 1e-6  # the port is within 4.4e-7
        ratios.append(g / g_h)
    # the decaying mode of that start moves the ratio by up to 1.7e-7 (Omega_k = 0.1, z = 5)
    assert np.allclose(ratios, ratios[0], rtol=1e-6, atol=0)
    assert abs(ratios[0] - 1) < 2e-3


def growth_of_D(z, om0, ode0, w):
    """g = D/a and dln g/dln a from the growth equation for D, with dln H/dln a written out."""
    ok0 = 1 - om0 - ode0

    def rhs(x, y):  # y = (D, dD/dx)
        a = np.exp(x)
        terms = np.array([om0 / a**3, ok0 / a**2, ode0 / a**(3 * (1 + w))])  # matter, curvature, dark energy
        om, ok, ode = terms / terms.sum()  # Omega_i(a)
        dlnH = -1.5 * om - ok - 1.5 * (1 + w) * ode  # dln H/dln a
        return [y[1], -(2 + dlnH) * y[1] + 1.5 * om * y[0]]

    a0 = np.exp(-5.0)
    sol = solve_ivp(rhs, (-5.0, -np.log1p(z)), [a0, a0], method="DOP853", rtol=1e-12, atol=1e-16)
    D, dD = sol.y[:, -1]
    a = 1 / (1 + z)
    return D / a, dD / D - 1


@pytest.mark.parametrize("om0, ode0, w", [(0.3, 0.7, -0.8), (0.3, 0.65, -1.2), (0.3, 0.7, -1.0)])
def test_growth_matches_growth_of_D(om0, ode0, w):
    """g and dln g/dln a for w != -1 (flat, and Omega_k = 0.05) against the equation for D."""
    for z in [0.0, 1.0, Z1]:
        g, dlng = lp.growth(z, om0, ode0, w)
        g_D, dlng_D = growth_of_D(z, om0, ode0, w)
        assert abs(g / g_D - 1) < 1e-9 and abs(dlng - dlng_D) < 1e-9


def test_bad_input_raises():
    """No baryons, no cold dark matter, or z beyond the start of the growth raise instead of giving NaN."""
    good = dict(om0=0.3, ode0=0.7, ob0=0.05, h0=0.7, w=-1.0, ns=0.96, As=2e-9, mnu=0.06, z=1.0)
    for bad in [dict(ob0=0.0), dict(ob0=0.3), dict(mnu=-0.1), dict(z=200.0)]:
        with pytest.raises(ValueError):
            lp.compute_pk(**{**good, **bad})


def test_massless_neutrino_limit():
    """m_nu = 0 takes its own branch (B(k) = 1, D = D1, f = 1 + g'/g); it is the limit of the general
    formulae. The difference goes as sqrt(f_nu) (alpha_nu), 1.05e-5 in P at m_nu = 1e-8 eV."""
    args = (0.30966, 0.6888463055445441, 0.04897, 0.6766, -1.0, N_S, np.exp(LN_AS) * 1e-10)
    k, P0, f0 = lp.compute_pk(*args, 0.0, Z1)
    k, P, f = lp.compute_pk(*args, 1e-8, Z1)
    assert np.allclose(P, P0, rtol=3e-5, atol=0)
    assert np.allclose(f, f0, rtol=0, atol=1e-9)  # 4.4e-10


def test_save_tables(tmp_path):
    """The HDF5 file has one dataset per quantity with an astropy unit string, as SIMPLE's files
    (h as astropy's littleh, which astropy parses with astropy.cosmology.units enabled)."""
    k, P, f = lp.compute_pk(0.272, 0.728, 0.0456, 0.704, -1.0, 0.963, 2.4e-9, 0.2, 1.3)
    name = str(tmp_path / "tables.h5")
    lp.save_tables(name, k, P, f, redshift=1.3)
    with h5py.File(name, "r") as ff:
        assert ff.attrs["redshift"] == 1.3
        for key, value, unit in [("k", k, cu.littleh / u.Mpc), ("P", P, (u.Mpc / cu.littleh)**3), ("f", f, u.one)]:
            assert np.array_equal(ff[key][()], value)
            with u.add_enabled_units(cu):
                assert u.Unit(ff[key].attrs["unit"]) == unit

"""Tests of simple_jax.linear_power: the linear P(k) and growth rate f(k)
that simple-jax makes from the cosmology when a config gives no
input_pk_filename or f_growth_filename. The module started as a port of
lognormal_galaxies' eisensteinhubaonu/compute_pk (branch intensity-mapping,
bb7334c) and differs from it on purpose in the points that its docstring
lists (the pivot of A_s, Om0 with the massive neutrinos, N_nu, EH99 Eq. 15,
T_CMB, c/H0 and pi).

References (compute_pk prints 8 significant digits, so a table is rounded by
up to 5e-8 relative, and f by up to 5e-9 absolute):

* f(k) of compute_pk: inputs/example_fnu.txt, compute_pk's _fnu.txt for
  config 1 (Planck18 from inputs/example_cosmology.ecsv, z = 2.2245,
  n_s = 0.9645, ln(10^10 A_s) = 3.094, m_nu = 0.06 eV), made with the
  arguments SIMPLE passes (configs/generator_only.yaml): astropy's Om0
  without the neutrinos, and compute_pk's N_nu = 3.046 and T_CMB = 2.726 K.
  With these arguments lp.compute_pk is within 5.0e-9. (f does not depend
  on alpha_nu, c/H0 or pi.)
* P(k) of compute_pk: inputs/compute_pk_mnu0.2_z1.3.txt, lognormal_galaxies'
  eisensteinhubaonu/wavenumber_pk_mnu0.2_z1.3.txt copied unchanged: the P(k)
  of compute_pk at its first commit (e33c53f, 2016) for the cosmology then
  written in compute_pk.f90 (Om0 = 0.272, Ode0 = 0.728, Ob0 = 0.0456,
  h = 0.704, w = -1, n_s = 0.963, A_s = 2.46e-9 (0.809/0.8140756)^2,
  m_nu = 0.2 eV) at z = 1.3, the redshift in the file name. The P(k)
  calculation of e33c53f and bb7334c is the same line for line (bb7334c
  only adds the f(k) outputs and a branch for m_nu = 0). The test undoes
  the intended differences: A_s moved to the pivot 0.05/Mpc, N_nu = 3.046
  and T_CMB = 2.726 K as arguments, alpha_nu with N_nu = 1 and T_nw with
  2.725 K (both replaced in the test), and P times (2998 / 2997.92458)^4
  (3.14159 / pi)^2. What is left is within 5.8e-7: the Fortran writes many
  constants in single precision (e.g. 0.0746, exp(1.)), which the port
  does not copy; with them in single precision the port is within 1.2e-7
  (checked outside the tests, simple-jax #66). This checks every coefficient
  of the transfer functions and of the growth with massive neutrinos, but
  not the intended differences, which have the tests below.
  No P(k) table of bb7334c for config 1 is stored (no Fortran compiler here).
* CAMB (test_against_camb, runs only where the package camb is installed:
  pip install camb; it is not a dependency): Planck18 of astropy (one
  0.06 eV neutrino, T_CMB = 2.7255 K), n_s = 0.9665, ln(10^10 A_s) = 3.047
  at 0.05/Mpc, linear P(k) at 61 k from 1e-3 to 1 h/Mpc. Measured with
  CAMB 2.0.5 and this module at the commit that added the test:
  P / P_CAMB - 1 at k = 1e-3 h/Mpc is -0.06 % at z = 0 and -0.02 % at
  z = 2.2245 (before: +1.13 % and +1.52 %), and f / f_CAMB - 1 at
  z = 2.2245 is between -0.04 % and +0.05 % (before: -0.17 % to -0.04 %),
  where f_CAMB = -dln P / (2 dln(1 + z)) from CAMB's P at z (1 +- 0.01).
  Near k = 0.1 h/Mpc the fitting formulae are up to 6.7 % above CAMB
  (before: 5.7 %), and 2.0 % below near k = 0.02 h/Mpc: this is the limit of
  the fitting formulae, so the test only bounds it by 8 %.
* sigma_8 at z = 0 for Planck18 against Planck 2018 VI (A&A 641, A6),
  Table 2, TT,TE,EE+lowE+lensing+BAO: sigma_8 = 0.8102, from
  ln(10^10 A_s) = 3.047 and n_s = 0.9665, with A_s at k = 0.05/Mpc (Sec.
  2.1), the pivot the module uses. The module gives 0.8176 (+0.92 %; CAMB
  2.0.5 gives 0.8100 for these inputs); the tolerance, 1 %, checks the
  amplitude and the arguments taken from the cosmology
  (compute_pk_simple), not the shape, where the fitting formulae are up
  to 6.7 % off (see CAMB above).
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
from astropy.cosmology import Cosmology, FlatLambdaCDM, Flatw0waCDM, FlatwCDM, Planck18, w0wzCDM, wpwaCDM
from astropy.cosmology import units as cu
from scipy.integrate import quad, simpson, solve_ivp

from simple_jax import linear_power as lp

pytestmark = pytest.mark.fast

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Z1, N_S, LN_AS = 2.224537598696936, 0.9645, 3.094  # config 1 (configs/realspace_unsmoothed.yaml)
COMPUTE_PK = dict(n_nu=3.046, T_cmb=2.726)  # N_nu and T_CMB as lognormal_galaxies' compute_pk has them


def test_f_matches_compute_pk_for_config1():
    """f(k) and the k grid of compute_pk for config 1, with the arguments SIMPLE gives compute_pk
    (astropy's Om0 without the neutrinos) and compute_pk's N_nu and T_CMB."""
    cosmo = Cosmology.read(os.path.join(HERE, "inputs", "example_cosmology.ecsv"))
    k, P, f = lp.compute_pk(cosmo.Om0, cosmo.Ode0, cosmo.Ob0, cosmo.h, -1.0, N_S, np.exp(LN_AS) * 1e-10,
                            0.06, Z1, **COMPUTE_PK)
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


def test_incomplete_cosmology_needs_Ob0_and_Tcmb0():
    """A cosmology without the baryon density or the CMB temperature, e.g. FlatLambdaCDM(H0=70, Om0=0.3)
    (astropy then has Ob0 = 0 or None and Tcmb0 = 0 K, which also means m_nu = None): P(k) and f(k)
    cannot be computed from it. The error names what is missing and the two table keys, when the P(k)
    is computed and when the mock is made (at 40e4496 an AttributeError at the first mock; the audit's
    finding M13). With both tables the mock is made, since the cosmology then only gives distances."""
    missing = {"Ob0.*Tcmb0": FlatLambdaCDM(H0=70, Om0=0.3),
               "Ob0": FlatLambdaCDM(H0=70, Om0=0.3, Tcmb0=2.7255),
               "Tcmb0": FlatLambdaCDM(H0=70, Om0=0.3, Ob0=0.049),
               "Tcmb0 ": FlatLambdaCDM(H0=70, Om0=0.3, Ob0=0.049, Tcmb0=-1.0)}  # astropy accepts it
    for names, cosmo in missing.items():
        with pytest.raises(ValueError, match=names.strip() + ".*input_pk_filename.*f_growth_filename") as error:
            lp.compute_pk_simple(cosmo, N_S, LN_AS, Z1)
        # the error names only what is missing
        assert ("Ob0" in str(error.value)) == ("Ob0" in names)
        assert ("Tcmb0" in str(error.value)) == ("Tcmb0" in names)
    complete = dict(H0=70, Om0=0.3, Ob0=0.049, Tcmb0=2.7255)
    k, P, f = lp.compute_pk_simple(FlatLambdaCDM(**complete), N_S, LN_AS, Z1)
    assert np.all(np.isfinite(P)) and np.all(np.isfinite(f))
    # astropy's m_nu is None also with Tcmb0 > 0 when Neff < 1 (no neutrino species): that is no
    # massive neutrinos, so compute_pk with m_nu = 0 and the cosmology's other parameters
    no_species = FlatLambdaCDM(Neff=0, **complete)
    assert no_species.m_nu is None
    k0, P0, f0 = lp.compute_pk_simple(no_species, N_S, LN_AS, Z1)
    k1, P1, f1 = lp.compute_pk(0.3, no_species.Ode0, 0.049, 0.7, -1.0, N_S, np.exp(LN_AS) * 1e-10, 0.0, Z1,
                               n_nu=0, T_cmb=2.7255)
    np.testing.assert_array_equal(P0, P1)
    np.testing.assert_array_equal(f0, f1)

    mock = pytest.importorskip("simple_jax.mock")  # skips the rest without JAX
    from validation.tests.test_cosmology import open_w0wa_config
    config = dict(open_w0wa_config(), cosmology=missing["Ob0.*Tcmb0"])
    for key in ["input_pk_filename", "f_growth_filename"]:
        with pytest.raises(ValueError, match="Ob0.*Tcmb0"):
            mock.IntensityMock({name: value for name, value in config.items() if name != key})
    mock.IntensityMock(config)  # with both tables: no error


def test_pk_matches_compute_pk_sample(monkeypatch):
    """P(k) of compute_pk for its sample cosmology with m_nu = 0.2 eV at z = 1.3, with the intended
    differences from compute_pk undone (see the module docstring)."""
    k_ref, P_ref = np.loadtxt(os.path.join(HERE, "inputs", "compute_pk_mnu0.2_z1.3.txt"), unpack=True)
    As = 2.46e-9 * (0.809 / 0.8140756)**2 * (0.05 / 0.002)**(0.963 - 1)  # moved from 0.002/Mpc to 0.05/Mpc
    alpha_nu, transfer_nowiggle = lp.alpha_nu, lp.transfer_nowiggle
    # power.f's alpha_nu has no N_nu (EH99 Eq. 15 with N_nu = 1), and eisensteinhu.f90 has T_CMB = 2.725 K
    monkeypatch.setattr(lp, "alpha_nu", lambda fnu, fb, y_d, n_nu: alpha_nu(fnu, fb, y_d, 1))
    monkeypatch.setattr(lp, "transfer_nowiggle", lambda k, omhh, fb, T_cmb: transfer_nowiggle(k, omhh, fb, 2.725))
    k, P, f = lp.compute_pk(0.272, 0.728, 0.0456, 0.704, -1.0, 0.963, As, 0.2, 1.3, **COMPUTE_PK)
    P = P * (2998.0 / lp.C_OVER_H0)**4 * (3.14159 / np.pi)**2  # compute_pk's c/H0 and pi
    assert np.allclose(k, k_ref, rtol=1e-7, atol=0)
    assert np.allclose(P, P_ref, rtol=1e-6, atol=0)  # within 5.8e-7, see above


def test_T_cmb_in_every_piece(monkeypatch):
    """T_CMB reaches every piece (T_EH98, T_nw, T_EH99, z_eq and q of the growth): at T_CMB = 3 K,
    far from 2.726 K, P(k) and f(k) of compute_pk's sample cosmology (m_nu = 0.2 eV, z = 1.3, as
    test_pk_matches_compute_pk_sample) equal those of the module at simple-jax 40e4496 with its two
    constants T_CMB and T_CMB_NW set to 3 K. That module had the temperature as a constant in each
    piece and was the port tested against compute_pk; its values at six k are stored here (made by
    importing simple_jax/linear_power.py of 40e4496 and setting the two constants). The other
    intended differences are undone as in test_pk_matches_compute_pk_sample. (Between 2.726 K and
    3 K in all pieces, P changes by 0.4 % at k = 1e-3 h/Mpc to 75 % at 1 h/Mpc. With 2.726 K, or
    2.725 K in T_nw, written back into any one of the five places the test fails: the reviewer's
    script pr-checks/simple-jax-pr127/mutate.py in the project files, run at this commit.)"""
    k = np.array([1e-3, 0.01, 0.05, 0.1, 0.3, 1.0])
    P_ref = np.array([1462.4897310445895, 6765.180774083738, 2649.2825539065107, 1001.9775155511634,
                      130.61314908612087, 9.201270110793892])
    f_ref = np.array([0.8967408009819027, 0.893614576487409, 0.8895717088794438, 0.8888574098148554,
                      0.8884638864822035, 0.8883709205594337])
    As = 2.46e-9 * (0.809 / 0.8140756)**2 * (0.05 / 0.002)**(0.963 - 1)
    alpha_nu = lp.alpha_nu
    monkeypatch.setattr(lp, "alpha_nu", lambda fnu, fb, y_d, n_nu: alpha_nu(fnu, fb, y_d, 1))
    _, P, f = lp.compute_pk(0.272, 0.728, 0.0456, 0.704, -1.0, 0.963, As, 0.2, 1.3, k, n_nu=3.046, T_cmb=3.0)
    P = P * (2998.0 / lp.C_OVER_H0)**4 * (3.14159 / np.pi)**2  # 40e4496's c/H0 and pi
    np.testing.assert_allclose(P, P_ref, rtol=1e-12)
    np.testing.assert_allclose(f, f_ref, rtol=1e-12)


def test_n_nu_reaches_alpha_nu(monkeypatch):
    """The N_nu given to compute_pk is the one in Eq. 15 inside T_EH99 (and not 1, power.f's form):
    alpha_nu is called with it, and P(k) is the P(k) with alpha_nu(N_nu) put in by hand."""
    calls = []
    alpha_nu = lp.alpha_nu

    def recorded(fnu, fb, y_d, n_nu):
        calls.append(n_nu)
        return alpha_nu(fnu, fb, y_d, n_nu)

    monkeypatch.setattr(lp, "alpha_nu", recorded)
    arguments = (0.272, 0.728, 0.0456, 0.704, -1.0, 0.963, 2.1e-9, 0.2, 1.3, np.array([0.01, 0.1, 1.0]))
    _, P, _ = lp.compute_pk(*arguments, n_nu=3, T_cmb=2.7255)
    assert calls == [3]
    # and it matters: with N_nu = 1 in Eq. 15 alone, P differs by more than 1 % at k = 1 h/Mpc
    monkeypatch.setattr(lp, "alpha_nu", lambda fnu, fb, y_d, n_nu: alpha_nu(fnu, fb, y_d, 1))
    _, P_1, _ = lp.compute_pk(*arguments, n_nu=3, T_cmb=2.7255)
    assert abs(P[-1] / P_1[-1] - 1) > 0.01


def test_alpha_nu_as_published():
    """EH99 Eq. 15 as published has N_nu in its denominator, 1 - 0.193 sqrt(f_nu N_nu) + 0.169 f_nu
    N_nu^0.2 (power.f, and simple-jax up to 40e4496: no N_nu). So for the same f_nu, f_b and y_d,
    alpha_nu(N_nu) / alpha_nu(1) is the ratio of the two denominators; and for one species, one value
    worked out by hand from the equation as printed in astro-ph/9710252."""
    fnu, fb, y_d = 0.02, 0.15, 3.0
    for n_nu in [2, 3]:
        ratio = (1 - 0.193 * np.sqrt(fnu) + 0.169 * fnu) / (1 - 0.193 * np.sqrt(fnu * n_nu) + 0.169 * fnu * n_nu**0.2)
        np.testing.assert_allclose(lp.alpha_nu(fnu, fb, y_d, n_nu) / lp.alpha_nu(fnu, fb, y_d, 1), ratio, rtol=1e-14)
    # Eq. 15 by hand for f_nu = 0.02, f_b = 0.15, y_d = 3, N_nu = 1: f_c = 0.83, f_cb = 0.98, f_nub = 0.17,
    # p_c = [5 - sqrt(1 + 24 f_c)] / 4 = 0.1065403 and p_cb = 0.0120582 (Eq. 11), and the six factors are
    #   f_c / f_cb                                              = 0.8469388
    #   [5 - 2 (p_c + p_cb)] / (5 - 4 p_cb)                     = 0.9618390
    #   1 - 0.553 f_nub + 0.126 f_nub^3                         = 0.9066090
    #   1 - 0.193 sqrt(f_nu N_nu) + 0.169 f_nu N_nu^0.2         = 0.9760857  (divides)
    #   (1 + y_d)^(p_cb - p_c)                                  = 0.8772352
    #   1 + (p_c - p_cb) / 2 [1 + 1 / ((3 - 4 p_c)(7 - 4 p_cb))] / (1 + y_d) = 1.0124703
    by_hand = 0.8469388 * 0.9618390 * 0.9066090 / 0.9760857 * 0.8772352 * 1.0124703  # 0.6720241
    np.testing.assert_allclose(lp.alpha_nu(fnu, fb, y_d, 1), by_hand, rtol=1e-6)


def test_arguments_from_the_cosmology():
    """compute_pk_simple gives compute_pk Om0 with the massive neutrinos (astropy's Om0 leaves them out),
    the number of massive species as N_nu and the cosmology's T_CMB (up to 40e4496: astropy's Om0,
    3.046 and 2.726 K, whatever the cosmology)."""
    k = np.geomspace(1e-3, 1.0, 31)
    A_s = np.exp(LN_AS) * 1e-10
    parameters = dict(H0=67.66, Om0=0.31, Ob0=0.049)
    for m_nu, Tcmb0, n_nu in [([0.0, 0.0, 0.06], 2.7255, 1), ([0.1, 0.1, 0.1], 2.5, 3), ([0.0, 0.0, 0.0], 2.7255, 0)]:
        cosmo = FlatwCDM(w0=-0.9, Tcmb0=Tcmb0, m_nu=m_nu * u.eV, **parameters)
        om0 = 0.31 + sum(m_nu) / 93.1 / 0.6766**2  # Omega_m with the massive neutrinos
        expected = lp.compute_pk(om0, cosmo.Ode0, 0.049, 0.6766, -0.9, N_S, A_s, sum(m_nu), Z1, k,
                                 n_nu=n_nu, T_cmb=Tcmb0)
        for value, value_expected in zip(lp.compute_pk_simple(cosmo, N_S, LN_AS, Z1, k), expected):
            np.testing.assert_allclose(value, value_expected, rtol=1e-13)
    # each of the three matters: P changes by more than 1e-4 somewhere if one of them is as before
    cosmo = FlatwCDM(w0=-0.9, Tcmb0=2.5, m_nu=[0.1, 0.1, 0.1] * u.eV, **parameters)
    P = lp.compute_pk_simple(cosmo, N_S, LN_AS, Z1, k)[1]
    new = dict(om0=0.31 + 0.3 / 93.1 / 0.6766**2, n_nu=3, T_cmb=2.5)
    for change in [dict(om0=0.31), dict(n_nu=3.046), dict(T_cmb=2.726)]:
        a = dict(new, **change)
        P_old = lp.compute_pk(a["om0"], cosmo.Ode0, 0.049, 0.6766, -0.9, N_S, A_s, 0.3, Z1, k,
                              n_nu=a["n_nu"], T_cmb=a["T_cmb"])[1]
        assert np.max(np.abs(P_old / P - 1)) > 1e-4, change


def test_normalisation_at_low_k():
    """At k = 1e-5 h/Mpc, where T = 1 - 7e-7, and without massive neutrinos (D = g / (1 + z)), P is the
    closed form A_s [2 k^2 (c/H0)^2 / (5 Om0)]^2 [g / (1 + z)]^2 (k h / k0)^(n_s - 1) 2 pi^2 / k^3 with the
    exact c/H0 = 2997.92458 Mpc/h and pi (the module is 1.4e-6 below it; with compute_pk's 2998 and
    3.14159, which the module had up to 40e4496, P would be 9.9e-5 above)."""
    om0, h, n_s, A_s, z, k = 0.3, 0.7, 0.96, 2e-9, 1.0, np.array([1e-5])
    g = lp.growth(z, om0, 0.7, -1.0)[0]
    P = lp.compute_pk(om0, 0.7, 0.05, h, -1.0, n_s, A_s, 0.0, z, k, n_nu=0, T_cmb=2.7255)[1]
    c_over_H0 = 299792.458 / 100  # Mpc/h: c in km/s over 100 km/s/Mpc
    closed = A_s * (2 * k**2 * c_over_H0**2 / (5 * om0))**2 * (g / (1 + z))**2 * (k * h / 0.05)**(n_s - 1) \
        * 2 * np.pi**2 / k**3
    np.testing.assert_allclose(P, closed, rtol=1e-5)


def camb_power(cosmo, n_s, lnAs, redshifts, k):
    """CAMB's linear matter P(k) in (Mpc/h)^3 at k (h/Mpc, within 1e-3 to 1) for each of the redshifts,
    for the astropy cosmology cosmo (flat LambdaCDM with one massive neutrino) and A_s at 0.05/Mpc."""
    import camb
    h = cosmo.h
    m_nu = cosmo.m_nu.to_value(u.eV)
    params = camb.CAMBparams()
    # astropy's Om0 is baryons plus cold dark matter; CAMB adds the neutrinos itself
    params.set_cosmology(H0=100 * h, ombh2=cosmo.Ob0 * h**2, omch2=(cosmo.Om0 - cosmo.Ob0) * h**2,
                         mnu=float(m_nu.sum()), num_massive_neutrinos=int(np.sum(m_nu > 0)), nnu=cosmo.Neff,
                         TCMB=cosmo.Tcmb0.to_value(u.K))
    params.InitPower.set_params(As=np.exp(lnAs) * 1e-10, ns=n_s, pivot_scalar=0.05)
    params.set_matter_power(redshifts=list(redshifts), kmax=5.0)
    params.NonLinear = camb.model.NonLinear_none
    k_camb, z_camb, P_camb = camb.get_results(params).get_matter_power_spectrum(minkh=1e-3, maxkh=1.0, npoints=400)
    # CAMB sorts the redshifts; interpolate in log k and log P to the k asked for
    rows = [int(np.argmin(np.abs(np.asarray(z_camb) - z))) for z in redshifts]
    return [np.exp(np.interp(np.log(k), np.log(k_camb), np.log(P_camb[row]))) for row in rows]


def test_against_camb():
    """P(k) and f(k) of compute_pk_simple against CAMB for Planck18 (see the module docstring for the
    setup and the measured numbers; the bounds leave about a factor of two)."""
    pytest.importorskip("camb")  # not a dependency: the test runs only where camb is installed
    n_s, lnAs, k = 0.9665, 3.047, np.logspace(-3, 0, 61)
    z_f = 2.2245
    P_camb_0, P_camb_z, P_above, P_below = camb_power(Planck18, n_s, lnAs, [0.0, z_f, 1.01 * z_f, 0.99 * z_f], k)
    for z, P_camb in [(0.0, P_camb_0), (z_f, P_camb_z)]:
        _, P, f = lp.compute_pk_simple(Planck18, n_s, lnAs, z, k)
        assert abs(P[0] / P_camb[0] - 1) < 1.5e-3  # the amplitude, at k = 1e-3 h/Mpc: -6e-4 and -2e-4
        assert np.max(np.abs(P / P_camb - 1)) < 0.08  # the shape: the fitting formulae, +6.7 % to -2.0 %
    # CAMB's growth rate f = -dln D / dln(1 + z) = -dln P / (2 dln(1 + z)), from P at z (1 +- 0.01)
    f_camb = -0.5 * np.log(P_above / P_below) / np.log((1 + 1.01 * z_f) / (1 + 0.99 * z_f))
    assert np.max(np.abs(f / f_camb - 1)) < 1e-3  # -4.4e-4 to +5.2e-4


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
    good = dict(om0=0.3, ode0=0.7, ob0=0.05, h0=0.7, w=-1.0, ns=0.96, As=2e-9, mnu=0.06, z=1.0, n_nu=1, T_cmb=2.7255)
    lp.compute_pk(**good)
    for bad in [dict(ob0=0.0), dict(ob0=0.3), dict(mnu=-0.1), dict(z=200.0), dict(T_cmb=0.0), dict(n_nu=0)]:
        with pytest.raises(ValueError):
            lp.compute_pk(**{**good, **bad})


def test_massless_neutrino_limit():
    """m_nu = 0 takes its own branch (B(k) = 1, D = D1, f = 1 + g'/g); it is the limit of the general
    formulae. The difference goes as sqrt(f_nu) (alpha_nu), 1.05e-5 in P at m_nu = 1e-8 eV."""
    args = (0.30966, 0.6888463055445441, 0.04897, 0.6766, -1.0, N_S, np.exp(LN_AS) * 1e-10)
    k, P0, f0 = lp.compute_pk(*args, 0.0, Z1, n_nu=0, T_cmb=2.7255)
    k, P, f = lp.compute_pk(*args, 1e-8, Z1, n_nu=1, T_cmb=2.7255)
    assert np.allclose(P, P0, rtol=3e-5, atol=0)
    assert np.allclose(f, f0, rtol=0, atol=1e-9)  # 4.4e-10


def test_growth_rate_needs_no_n_s_and_lnAs():
    """f(k) of compute_pk_simple is the same array for any n_s and lnAs,
    and for None, where P is returned as NaN: so an input P(k) table needs
    no n_s and lnAs for the growth rate (IntensityMock asks for them only
    without input_pk_filename). With and without massive neutrinos, where
    f depends on k."""
    for cosmo in (Planck18, Planck18.clone(m_nu=[0.1, 0.1, 0.1] * u.eV)):
        k, P, f = lp.compute_pk_simple(cosmo, N_S, LN_AS, Z1)
        k_2, P_2, f_2 = lp.compute_pk_simple(cosmo, 1.0, 3.0, Z1)
        assert np.max(np.abs(P_2 / P - 1)) > 0.1  # P(k) does depend on them
        np.testing.assert_array_equal(f_2, f)
        for n_s, lnAs in [(None, None), (N_S, None), (None, LN_AS)]:
            k_0, P_0, f_0 = lp.compute_pk_simple(cosmo, n_s, lnAs, Z1)
            np.testing.assert_array_equal(k_0, k)
            np.testing.assert_array_equal(f_0, f)
            assert np.all(np.isnan(P_0))
    assert np.ptp(f) > 0  # with the massive neutrinos f changes with k


def test_save_tables(tmp_path):
    """The HDF5 file has one dataset per quantity with an astropy unit string, as SIMPLE's files
    (h as astropy's littleh, which astropy parses with astropy.cosmology.units enabled)."""
    k, P, f = lp.compute_pk(0.272, 0.728, 0.0456, 0.704, -1.0, 0.963, 2.4e-9, 0.2, 1.3, n_nu=1, T_cmb=2.7255)
    name = str(tmp_path / "tables.h5")
    lp.save_tables(name, k, P, f, redshift=1.3)
    with h5py.File(name, "r") as ff:
        assert ff.attrs["redshift"] == 1.3
        for key, value, unit in [("k", k, cu.littleh / u.Mpc), ("P", P, (u.Mpc / cu.littleh)**3), ("f", f, u.one)]:
            assert np.array_equal(ff[key][()], value)
            with u.add_enabled_units(cu):
                assert u.Unit(ff[key].attrs["unit"]) == unit

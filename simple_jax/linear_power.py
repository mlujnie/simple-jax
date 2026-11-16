"""The linear matter power spectrum P(k) and growth rate f(k) from the cosmology.

A port of lognormal_galaxies' eisensteinhubaonu/compute_pk (branch
intensity-mapping; E. Komatsu 2015, f(k) added by A. Agrawal 2016;
Agrawal et al. 2017, JCAP 10, 003, arXiv:1706.09195, Sec. 3 and App. D.2.1),
which SIMPLE runs when a config gives no input_pk_filename or
f_growth_filename (simple/run_lognormal_galaxies.py, gen_inputs). SIMPLE
reads its two tables, P(k) (the _pk.txt file) and f(k) (the _fnu.txt file).
The other two files it writes (_gnu.txt, _dgnudlna.txt) are not used.

With k in h/Mpc and P in (Mpc/h)^3, compute_pk evaluates

    P(k, z) = A_s [2 k^2 (c/H0)^2 / (5 Om0)]^2 D(k, z)^2 T(k)^2
              (k h / k0)^(n_s - 1) 2 pi^2 / k^3,

with k0 = 0.002/Mpc: the linear P(k) of the comoving curvature perturbation R with dimensionless
spectrum A_s (k / k0)^(n_s - 1), through the Poisson equation in the matter
era, delta = -(2/5) k^2 (c/H0)^2 / Om0 R T(k) D. compute_pk cites Komatsu et
al. 2009 (ApJS 180, 330), Eq. 74 for it (not checked here: the paper was
not readable from this environment). Running of n_s is ignored: compute_pk
sets run = 0 after reading its arguments, and SIMPLE passes 0 anyway.

This module uses k0 = 0.05/Mpc instead, the pivot at which Planck quotes
A_s (Planck 2018 VI, A&A 641, A6, Sec. 2.1), so that a Planck
ln(10^10 A_s) can be given as it is. This is
the one intended difference from compute_pk: for the same A_s, P here =
P of compute_pk x (0.002 / 0.05)^(n_s - 1), 12.1 % higher for n_s =
0.9645. To reproduce SIMPLE, give A_s(0.05/Mpc) = A_s (0.05 /
0.002)^(n_s - 1), where A_s is the amplitude given to SIMPLE.

The pieces (k_M = k h is the wavenumber in 1/Mpc, as the fitting formulae
take it; omhh = Om0 h^2, f_b = Ob0 / Om0):

* T(k) = [T_EH98(k_M) - T_nw(k_M)] + T_EH99(k_M): the BAO wiggles of the
  massless-neutrino transfer function, T_EH98 - T_nw, added to the smooth
  transfer function with massive neutrinos, T_EH99.
  - T_EH98: Eisenstein & Hu 1998 (ApJ 496, 605), Eqs. 2-24, as in their
    code tf_fit.f (TFset_parameters, TFtransfer_function).
  - T_nw: the same paper's zero-baryon shape with Gamma_eff, Eqs. 26 and
    28-31 (eisensteinhu.f90).
  - T_EH99: Eisenstein & Hu 1999 (ApJ 511, 5), Eqs. 15-24 (master function
    times B(k)), as in Wayne Hu's power.f (tf_fit_nu.f, TF_master), with
    the same z_eq, z_d and sound horizon as EH98.
* D(k, z) = D_cbnu / (1 + z_eq): the growth of cold matter plus massive
  neutrinos, Eisenstein & Hu 1999 Eqs. 11-14,
      D_cbnu = [f_cb^(0.7/p_cb) + (D1 / (1 + y_fs))^0.7]^(p_cb/0.7) D1^(1 - p_cb),
      y_fs = 17.2 f_nu (1 + 0.488 f_nu^(-7/6)) (N_nu q / f_nu)^2,
      p_cb = [5 - sqrt(1 + 24 f_cb)] / 4,  f_cb = 1 - f_nu,
  with q = k / (Om0 h) (2.726/2.7)^2 (k in h/Mpc), f_nu = Omega_nu / Om0 and
  Omega_nu h^2 = m_nu / 93.1 eV. D1 = g(z) (1 + z_eq) / (1 + z) is the
  growth factor without neutrinos, normalised to 1 + z_eq in the matter era.
* g(z) = (1 + z) D(z) solves, with x = ln a and ' = d/dx,
      g'' + [5/2 + (Omega_k(a) - 3 w Omega_de(a)) / 2] g'
          + [2 Omega_k(a) + 3/2 (1 - w) Omega_de(a)] g = 0,
  g = 1, g' = 0 at x = -5 (z = 147), radiation ignored (growth.f90, citing
  Komatsu et al. 2009, Eq. 76, not checked here). This follows from
  D'' + (2 + dln H/dln a) D' = 3/2 Omega_m(a) D with D = a g and
  Omega_m(a) = 1 - Omega_k(a) - Omega_de(a), Omega_k0 = 1 - Om0 - Ode0.
* f(k) = dln D_cbnu / dln a. With dln D1/dln a = 1 + g'/g and y_fs
  independent of time,
      f = (1 - p_cb)(1 + g'/g) + p_cb X (1 + g'/g) / [f_cb^(0.7/p_cb) + X],
      X = (D1 / (1 + y_fs))^0.7,
  which is compute_pk's growth_nu (1 + dgnudlna / gnu).

Copied as compute_pk has them, although they differ from the exact values:
c/H0 = 2998 Mpc/h (2997.92458 Mpc/h would make P 1.0e-4 lower), pi =
3.14159 in 2 pi^2 (np.pi: P 1.7e-6 higher), T_CMB = 2.726 K (2.725 K in
T_nw), N_nu = 3.046 and Omega_nu h^2 = m_nu / 93.1 eV.

Neutrinos, as in compute_pk and SIMPLE (three simplifications, each
moving P by 1-2 % for config 1: Planck18 with m_nu = [0, 0, 0.06] eV,
z = 2.2245; unconfirmed numbers, see docs/port_notes.md):
* compute_pk wants Om0 including massive neutrinos, but compute_pk_simple
  passes astropy's Om0, as SIMPLE does, which leaves them out (astropy keeps
  Onu0 = 1.44e-3 apart). So Omega_k0 = 1 - Om0 - Ode0 = 1.49e-3 in the
  growth (the missing Omega_nu plus photons), and omhh and f_nu are computed
  from a too small Om0. Adding m_nu / 93.1 eV / h^2 to Om0 moves P by
  -0.7 % to +1.0 % (1e-3 < k < 1 h/Mpc) and f by 9e-4.
* N_nu in EH99 is the number of degenerate massive species (EH99 Sec. 2);
  compute_pk uses the effective number 3.046. N_nu = 1 (one massive
  species) moves P by -1.7 % to +0.7 % and f by 1.0e-3.
* alpha_nu: see below; with N_nu = 1 power.f and the printed EH99 Eq. 15
  agree.
Not copied: the single-precision Fortran constants of tf_fit.f and
tf_fit_nu.f (e.g. 0.0746, exp(1.) and 2./3. in single precision; they move
P by up to 5e-7, see the tests), dverk with tolerance 1e-8 and the spline
through g on a grid in ln a (here scipy's DOP853 to 1e-12 at z itself), and
the k grid summed step by step. compute_pk prints 8 digits; the tables here
are full float64.

The equations were checked against the published papers (EH98, EH99) as
far as their text could be read here (text extraction of the PDFs). Where
the codes differ from the printed equations, the codes are followed:
tf_fit.f has z_eq - 1 and 1 + z in R (EH98 Eqs. 2, 5), and power.f's
alpha_nu divides by 1 - 0.193 sqrt(f_nu) + 0.169 f_nu, where EH99 Eq. 15
has 1 - 0.193 sqrt(f_nu N_nu) + 0.169 f_nu N_nu^0.2 (arXiv version; the
published one read from garbled text). The two agree for N_nu = 1; with
compute_pk's N_nu = 3.046 the printed form would change P by up to 1.9 %
for config 1. EH99 Eqs. 20 and 22
as published (exponent 1.11, coefficient 1.2) agree with power.f; the arXiv
version has 1.08 and 1.24.

All numbers are float64 numpy: the tables are small and computed once per
cosmology, outside the random loop.
"""
import h5py
import numpy as np
from scipy.integrate import solve_ivp

C_OVER_H0 = 2998.0  # c/H0 in Mpc/h, as compute_pk
PI = 3.14159  # compute_pk's pi in 2 pi^2
K0 = 0.05  # 1/Mpc, pivot of A_s and n_s, as Planck (compute_pk: 0.002/Mpc)
T_CMB = 2.726  # K, in T_EH98, T_EH99 and q of the growth (compute_pk)
T_CMB_NW = 2.725  # K, in T_nw (eisensteinhu.f90)
N_NU = 3.046  # compute_pk's N_nu (EH99 means the number of degenerate massive species; see above)
EV_NU = 93.1  # eV; Omega_nu h^2 = m_nu / EV_NU
K_TABLE = 1e-5 * np.exp(0.02 * np.arange(1037))  # h/Mpc; compute_pk's grid, 1e-5 to < 1e4


def growth(z, om0, ode0, w):
    """g(z) = (1 + z) D(z) and dln g/dln a at z, without neutrinos (growth.f90)."""
    if not 0 <= z < np.expm1(5):
        raise ValueError("z must be in [0, 147), where the growth starts (growth.f90)")
    ok0 = 1 - om0 - ode0

    def rhs(x, y):  # y = (g, dg/dx), x = ln a
        a = np.exp(x)
        h2 = om0 / a**3 + ok0 / a**2 + ode0 / a**(3 * (1 + w))  # H^2 / H0^2
        ok, ode = ok0 / a**2 / h2, ode0 / a**(3 * (1 + w)) / h2  # Omega_k(a), Omega_de(a)
        return [y[1], -(2.5 + 0.5 * (ok - 3 * w * ode)) * y[1] - (2 * ok + 1.5 * (1 - w) * ode) * y[0]]

    sol = solve_ivp(rhs, (-5.0, -np.log1p(z)), [1.0, 0.0], method="DOP853", rtol=1e-12, atol=1e-14)
    g, dg = sol.y[:, -1]
    return g, dg / g


def pressureless(q, a, b):
    """EH98 Eqs. 19-20: T0~(k; alpha_c, beta_c)."""
    L = np.log(np.e + 1.8 * b * q)
    return L / (L + (14.2 / a + 386 / (1 + 69.9 * q**1.08)) * q**2)


def transfer_eh98(k, omhh, fb):
    """EH98 transfer function with BAO, Eqs. 2-24, line by line as tf_fit.f; k in 1/Mpc."""
    obhh, theta = omhh * fb, T_CMB / 2.7
    z_eq = 2.5e4 * omhh * theta**-4 - 1  # Eq. 2 (tf_fit.f subtracts 1)
    k_eq = 0.0746 * omhh * theta**-2  # Eq. 3, 1/Mpc
    b1 = 0.313 * omhh**-0.419 * (1 + 0.607 * omhh**0.674)
    b2 = 0.238 * omhh**0.223
    z_d = 1291 * omhh**0.251 / (1 + 0.659 * omhh**0.828) * (1 + b1 * obhh**b2)  # Eq. 4
    R_d = 31.5 * obhh * theta**-4 * 1000 / (1 + z_d)  # Eq. 5 (tf_fit.f: 1 + z)
    R_eq = 31.5 * obhh * theta**-4 * 1000 / (1 + z_eq)
    s = 2 / (3 * k_eq) * np.sqrt(6 / R_eq) * np.log((np.sqrt(1 + R_d) + np.sqrt(R_d + R_eq)) / (1 + np.sqrt(R_eq)))  # Eq. 6, Mpc
    k_silk = 1.6 * obhh**0.52 * omhh**0.73 * (1 + (10.4 * omhh)**-0.95)  # Eq. 7
    alpha_c = ((46.9 * omhh)**0.670 * (1 + (32.1 * omhh)**-0.532))**-fb \
        * ((12.0 * omhh)**0.424 * (1 + (45.0 * omhh)**-0.582))**-(fb**3)  # Eq. 11
    beta_c = 1 / (1 + 0.944 / (1 + (458 * omhh)**-0.708) * ((1 - fb)**((0.395 * omhh)**-0.0266) - 1))  # Eq. 12
    y = (1 + z_eq) / (1 + z_d)
    G = y * (-6 * np.sqrt(1 + y) + (2 + 3 * y) * np.log((np.sqrt(1 + y) + 1) / (np.sqrt(1 + y) - 1)))  # Eq. 15
    alpha_b = 2.07 * k_eq * s * (1 + R_d)**-0.75 * G  # Eq. 14
    beta_b = 0.5 + fb + (3 - 2 * fb) * np.sqrt((17.2 * omhh)**2 + 1)  # Eq. 24
    beta_node = 8.41 * omhh**0.435  # Eq. 23

    q, ks = k / (13.41 * k_eq), k * s  # Eq. 10
    f = 1 / (1 + (ks / 5.4)**4)  # Eq. 18
    T_c = f * pressureless(q, 1, beta_c) + (1 - f) * pressureless(q, alpha_c, beta_c)  # Eq. 17
    s_tilde = s / (1 + (beta_node / ks)**3)**(1 / 3)  # Eq. 22
    T_b = (pressureless(q, 1, 1) / (1 + (ks / 5.2)**2)
           + alpha_b / (1 + (beta_b / ks)**3) * np.exp(-(k / k_silk)**1.4)) * np.sinc(k * s_tilde / np.pi)  # Eq. 21
    return fb * T_b + (1 - fb) * T_c  # Eq. 8


def transfer_nowiggle(k, omhh, fb):
    """EH98 zero-baryon shape with Gamma_eff, Eqs. 26, 28-31, as eisensteinhu.f90; k in 1/Mpc."""
    alpha = 1 - 0.328 * np.log(431 * omhh) * fb + 0.38 * np.log(22.3 * omhh) * fb**2  # Eq. 31
    s = 44.5 * np.log(9.83 / omhh) / np.sqrt(1 + 10 * (fb * omhh)**0.75)  # Eq. 26, Mpc
    q = k * (T_CMB_NW / 2.7)**2 / (omhh * (alpha + (1 - alpha) / (1 + (0.43 * k * s)**4)))  # Eqs. 28, 30
    L = np.log(2 * np.e + 1.8 * q)
    return L / (L + (14.2 + 731 / (1 + 62.5 * q)) * q**2)  # Eq. 29


def transfer_eh99(k, omhh, fb, fnu):
    """EH99 smooth transfer function with massive neutrinos, Eqs. 15-24, as power.f (TF_master); k in 1/Mpc."""
    theta = T_CMB / 2.7
    obhh = omhh * fb
    # z_eq, k_eq, z_d and the sound horizon as in EH98 (power.f TFset_parameters)
    z_eq = 2.5e4 * omhh * theta**-4 - 1
    k_eq = 0.0746 * omhh * theta**-2
    b1 = 0.313 * omhh**-0.419 * (1 + 0.607 * omhh**0.674)
    b2 = 0.238 * omhh**0.223
    z_d = 1291 * omhh**0.251 / (1 + 0.659 * omhh**0.828) * (1 + b1 * obhh**b2)
    y_d = (1 + z_eq) / (1 + z_d)  # Eq. 3
    R_d = 31.5 * obhh * theta**-4 * 1000 / (1 + z_d)
    R_eq = 31.5 * obhh * theta**-4 * 1000 / (1 + z_eq)
    s = 2 / (3 * k_eq) * np.sqrt(6 / R_eq) * np.log((np.sqrt(1 + R_d) + np.sqrt(R_d + R_eq)) / (1 + np.sqrt(R_eq)))
    f_c, f_cb, f_nub = 1 - fnu - fb, 1 - fnu, fnu + fb
    p_c = -(5 - np.sqrt(1 + 24 * f_c)) / 4  # minus Eq. 11 (power.f's sign)
    p_cb = -(5 - np.sqrt(1 + 24 * f_cb)) / 4
    alpha_nu = (f_c / f_cb * (2 * (p_c + p_cb) + 5) / (4 * p_cb + 5)
                * (1 - 0.553 * f_nub + 0.126 * f_nub**3) / (1 - 0.193 * np.sqrt(fnu) + 0.169 * fnu)
                * (1 + y_d)**(p_c - p_cb)
                * (1 + (p_cb - p_c) / 2 * (1 + 1 / ((4 * p_c + 3) * (4 * p_cb + 7))) / (1 + y_d)))  # Eq. 15
    beta_c = 1 / (1 - 0.949 * f_nub)  # Eq. 21
    q = k * theta**2 / omhh  # Eq. 5
    gamma = np.sqrt(alpha_nu) + (1 - np.sqrt(alpha_nu)) / (1 + (0.43 * k * s)**4)  # Eq. 16 / omhh
    q_eff = q / gamma  # Eq. 17
    L = np.log(np.e + 1.84 * beta_c * np.sqrt(alpha_nu) * q_eff)  # Eq. 19
    T_sup = L / (L + q_eff**2 * (14.4 + 325 / (1 + 60.5 * q_eff**1.11)))  # Eqs. 18, 20
    if fnu == 0:
        return T_sup  # B(k) = 1 without neutrinos
    q_nu = 3.92 * q * np.sqrt(N_NU / fnu)  # Eq. 23
    return T_sup * (1 + 1.2 * fnu**0.64 * N_NU**(0.3 + 0.6 * fnu) / (q_nu**-1.6 + q_nu**0.8))  # Eqs. 22, 24


def compute_pk(om0, ode0, ob0, h0, w, ns, As, mnu, z, k=K_TABLE):
    """P(k) in (Mpc/h)^3 and f(k) at redshift z on k in h/Mpc, as compute_pk
    (see the module docstring).

    om0, ode0, ob0: Omega_m (incl. baryons and neutrinos), Omega_de, Omega_b
    today; h0 = H0 / (100 km/s/Mpc); w: dark-energy equation of state; ns:
    spectral index; As: amplitude of the curvature perturbation at
    k0 = 0.05/Mpc (compute_pk: 0.002/Mpc); mnu: total neutrino mass in eV.
    Returns (k, P, f).
    """
    omhh, fb = om0 * h0**2, ob0 / om0
    fnu = mnu / EV_NU / h0**2 / om0  # neutrino fraction of the matter
    if not (om0 > 0 and h0 > 0 and ob0 > 0 and mnu >= 0 and fb + fnu < 1):
        raise ValueError("need Om0 > 0, h > 0, Ob0 > 0, m_nu >= 0 and some cold dark matter (Ob0 + Omega_nu < Om0)")
    z_eq = 2.5e4 * omhh * (2.7 / T_CMB)**4  # compute_pk's zeq (no -1 here)
    g, dlng = growth(z, om0, ode0, w)
    D1 = g * (1 + z_eq) / (1 + z)

    # growth with massive neutrinos and f(k) (EH99 Eqs. 11-14; see the module docstring)
    if fnu == 0:
        D, f = D1 * np.ones_like(k), (1 + dlng) * np.ones_like(k)
    else:
        p_cb = (5 - np.sqrt(25 - 24 * fnu)) / 4
        q = k / (om0 * h0) * (T_CMB / 2.7)**2
        y_fs = 17.2 * fnu * (1 + 0.488 / fnu**(7 / 6)) * (N_NU * q / fnu)**2
        X = (D1 / (1 + y_fs))**0.7
        A = (1 - fnu)**(0.7 / p_cb) + X
        D = A**(p_cb / 0.7) * D1**(1 - p_cb)
        f = (1 - p_cb) * (1 + dlng) + p_cb * X * (1 + dlng) / A
    D = D / (1 + z_eq)

    kM = k * h0  # 1/Mpc
    T = transfer_eh98(kM, omhh, fb) - transfer_nowiggle(kM, omhh, fb) + transfer_eh99(kM, omhh, fb, fnu)
    P = As * (2 * k**2 * C_OVER_H0**2 / 5 / om0)**2 * D**2 * T**2 * (kM / K0)**(ns - 1) * 2 * PI**2 / k**3
    return k, P, f


def check_cosmology(cosmo):
    """Raise an error if P(k) and f(k) cannot be computed from the astropy
    cosmology `cosmo`: growth() solves the growth equation for a constant
    dark-energy equation of state w, so a w that changes with redshift (e.g.
    w0waCDM with wa != 0) is refused."""
    # w at z = 0 and at 30 redshifts up to z = 147, where the growth starts
    w = cosmo.w(np.append(0.0, np.geomspace(0.01, np.expm1(5), 30)))
    if np.ptp(w) > 1e-10:
        raise ValueError(
            "the dark-energy equation of state w of this cosmology changes with redshift "
            f"(w = {w[0]:.4g} at z = 0 and {w[-1]:.4g} at z = 147), and simple-jax computes the linear "
            "P(k) and the growth rate f(k) only for a constant w. Give both as tables, with the input "
            "keys input_pk_filename and f_growth_filename (for example from CAMB or CLASS).")


def compute_pk_simple(cosmo, n_s, lnAs, z, k=K_TABLE):
    """compute_pk with the arguments SIMPLE passes (simple.py,
    run_lognormal_simulation): an astropy cosmology, n_s, ln(10^10 A_s) and
    the redshift. A_s is taken at 0.05/Mpc, unlike SIMPLE; Om0 is astropy's,
    without massive neutrinos, as SIMPLE passes it (see the module docstring).
    The dark-energy equation of state w of the cosmology must not change
    with redshift (check_cosmology); SIMPLE passes w(z) then."""
    check_cosmology(cosmo)
    mnu = float(np.sum(cosmo.m_nu.to_value("eV")))  # total neutrino mass
    return compute_pk(cosmo.Om0, cosmo.Ode0, cosmo.Ob0, cosmo.h, float(cosmo.w(z)), n_s,
                      np.exp(lnAs) * 1e-10, mnu, z, k)


def save_tables(filename, k, P, f, **attrs):
    """Write the tables as HDF5 in SIMPLE's layout: one dataset per quantity,
    its astropy unit string in attrs["unit"]; extra keyword arguments (e.g.
    the cosmology) go to the file's attrs. h is astropy's littleh, so read the
    units inside `with u.add_enabled_units(astropy.cosmology.units)`."""
    with h5py.File(filename, "w") as ff:
        for key, value, unit in [("k", k, "littleh / Mpc"), ("P", P, "Mpc3 / littleh3"), ("f", f, "")]:
            ff[key] = value
            ff[key].attrs["unit"] = unit
        ff.attrs["description"] = "Linear P(k) and growth rate f(k) of simple_jax.linear_power (port of compute_pk)."
        for key, value in attrs.items():
            ff.attrs[key] = value

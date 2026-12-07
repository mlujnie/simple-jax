"""The linear matter power spectrum P(k) and growth rate f(k) from the cosmology.

P(k) here is a fitting formula (Eisenstein & Hu 1998, 1999), not the result
of a Boltzmann code. We strongly recommend tables from CAMB or CLASS
instead, with the input keys input_pk_filename and f_growth_filename.

The module started as a port of lognormal_galaxies' eisensteinhubaonu/compute_pk
(branch intensity-mapping; E. Komatsu 2015, f(k) added by A. Agrawal 2016;
Agrawal et al. 2017, JCAP 10, 003, arXiv:1706.09195, Sec. 3 and App. D.2.1),
which SIMPLE runs when a config gives no input_pk_filename or
f_growth_filename (simple/run_lognormal_galaxies.py, gen_inputs). It
differs from compute_pk where compute_pk or the arguments SIMPLE gives it
differ from the papers; these differences are listed at the end.

With k in h/Mpc and P in (Mpc/h)^3,

    P(k, z) = A_s [2 k^2 (c/H0)^2 / (5 Om0)]^2 D(k, z)^2 T(k)^2
              (k h / k0)^(n_s - 1) 2 pi^2 / k^3,

with k0 = 0.05/Mpc and c/H0 = 2997.92458 Mpc/h: the linear P(k) of the
comoving curvature perturbation R with dimensionless spectrum
A_s (k / k0)^(n_s - 1), through the Poisson equation in the matter era,
delta = -(2/5) k^2 (c/H0)^2 / Om0 R T(k) D (Komatsu et al. 2009, ApJS 180,
330, Eq. 74, which has this form with the pivot k_WMAP = 0.02/Mpc). No
running of n_s. Om0 includes the
baryons and the massive neutrinos.

k0 = 0.05/Mpc is the pivot at which Planck quotes A_s (Planck 2018 VI, A&A
641, A6, Sec. 2.1), so that a Planck ln(10^10 A_s) can be given as it is.
compute_pk, and so SIMPLE, take A_s at 0.002/Mpc (in its code; SIMPLE
25add5b): for the same A_s, the pivot alone makes P here (0.002 /
0.05)^(n_s - 1) times that of compute_pk, 12.1 % higher for n_s = 0.9645
(the other differences are listed at the end). To give SIMPLE's amplitude,
give A_s(0.05/Mpc) = A_s (0.05 / 0.002)^(n_s - 1), where A_s is the
amplitude given to SIMPLE.

The pieces (k_M = k h is the wavenumber in 1/Mpc, as the fitting formulae
take it; omhh = Om0 h^2, f_b = Ob0 / Om0, f_nu = Omega_nu / Om0 with
Omega_nu h^2 = m_nu / 93.1 eV for the summed mass m_nu of the massive
neutrinos, N_nu the number of massive neutrino species, T_CMB the
temperature of the CMB today):

* T(k) = [T_EH98(k_M) - T_nw(k_M)] + T_EH99(k_M): the BAO wiggles of the
  massless-neutrino transfer function, T_EH98 - T_nw, added to the smooth
  transfer function with massive neutrinos, T_EH99 (compute_pk's choice).
  - T_EH98: Eisenstein & Hu 1998 (ApJ 496, 605), Eqs. 2-24, as in their
    code tf_fit.f (TFset_parameters, TFtransfer_function).
  - T_nw: the same paper's zero-baryon shape with Gamma_eff, Eqs. 26 and
    28-31 (eisensteinhu.f90).
  - T_EH99: Eisenstein & Hu 1999 (ApJ 511, 5), Eqs. 15-24 (master function
    times B(k)), as in Wayne Hu's power.f (tf_fit_nu.f, TF_master) except
    Eq. 15, which is the published one (see the end).
* D(k, z) = D_cbnu / (1 + z_eq): the growth of cold matter plus massive
  neutrinos, Eisenstein & Hu 1999 Eqs. 11-14,
      D_cbnu = [f_cb^(0.7/p_cb) + (D1 / (1 + y_fs))^0.7]^(p_cb/0.7) D1^(1 - p_cb),
      y_fs = 17.2 f_nu (1 + 0.488 f_nu^(-7/6)) (N_nu q / f_nu)^2,
      p_cb = [5 - sqrt(1 + 24 f_cb)] / 4,  f_cb = 1 - f_nu,
  with q = k / (Om0 h) (T_CMB / 2.7 K)^2 (k in h/Mpc). D1 = g(z) (1 + z_eq) /
  (1 + z) is the growth factor without neutrinos, normalised to 1 + z_eq
  in the matter era.
* g(z) = (1 + z) D(z) solves, with x = ln a and ' = d/dx,
      g'' + [5/2 + (Omega_k(a) - 3 w Omega_de(a)) / 2] g'
          + [2 Omega_k(a) + 3/2 (1 - w) Omega_de(a)] g = 0,
  g = 1, g' = 0 at x = -5 (z = 147), radiation ignored (growth.f90; Komatsu
  et al. 2009, Eq. 76, with a constant w in place of their w_eff(a)). This
  is D'' + (2 + dln H/dln a) D' = 3/2 Omega_m(a) D for D = a g, with
  Omega_m(a) = 1 - Omega_k(a) - Omega_de(a) and Omega_k0 = 1 - Om0 - Ode0
  (validation/tests/test_linear_power.py compares the two numerically).
* f(k) = dln D_cbnu / dln a. With dln D1/dln a = 1 + g'/g and y_fs
  independent of time, the derivative of D_cbnu above is
      f = (1 - p_cb)(1 + g'/g) + p_cb X (1 + g'/g) / [f_cb^(0.7/p_cb) + X],
      X = (D1 / (1 + y_fs))^0.7,
  which is compute_pk's growth_nu (1 + dgnudlna / gnu).

The equations were compared with the papers' arXiv sources (EH98:
astro-ph/9709112; EH99: astro-ph/9710252; Komatsu et al. 2009:
arXiv:0803.0547, whose equation numbers are used here), and EH99 Eqs. 15,
20 and 22 with the journal version, by the pre-publication audit of
simple-jax (2026-11-13) and again for the pull request that wrote this
paragraph. EH99 Eqs. 20 and 22 as published (exponent 1.11, coefficient
1.2) are what power.f has; the arXiv version has 1.08 and 1.24.

Where the code follows Eisenstein & Hu's programs instead of the printed
equations:
* z_eq - 1 in tf_fit.f and tf_fit_nu.f, where EH98 Eq. 2 and EH99 Eq. 1
  have z_eq = 2.5e4 omhh (T_CMB / 2.7 K)^-4; and 1 + z in the baryon-to-
  photon ratio R, where EH98 Eq. 5 has z.
* T_EH99 takes the sound horizon of EH98 Eq. 6 (tf_fit_nu.f), where EH99
  Eq. 4 has the fit that T_nw uses (EH98 Eq. 26).

Differences from compute_pk as SIMPLE runs it (each has a test in
validation/tests/test_linear_power.py that fails when it is undone in any
one place; the sizes are for Planck18 with
m_nu = [0, 0, 0.06] eV, 1e-3 < k < 1 h/Mpc, and are in
docs/differences_from_simple.md, entry 5):
* the pivot k0 (above);
* Om0 includes the massive neutrinos, as compute_pk asks for
  ("Omega_m [incl. baryons and neutrinos]"). astropy's Om0 leaves them out,
  and SIMPLE passes astropy's Om0; compute_pk_simple adds
  Omega_nu = m_nu / 93.1 eV / h^2;
* N_nu is the number of massive neutrino species (EH99 Sec. 2: the species
  with "essentially equal masses"; 1 for Planck18), where compute_pk has
  the effective number of all species, 3.046. For species of unequal mass
  EH99 give no formula (they study only the case where "the most massive
  species have essentially equal masses", and N_nu is the number of
  these). compute_pk_simple then counts every species with a mass, as
  N_nu species that share the summed mass equally. This is a choice of
  simple-jax that was not checked against a Boltzmann code: for m_nu =
  [0, 0.009, 0.05] eV it gives N_nu = 2 where EH99's sentence gives 1, and
  the two differ by -0.4 % to +1.0 % in P (reviewer of simple-jax #127,
  2a5cb5d, Planck18's other parameters, z = 2.2245, 1e-3 <= k <= 1 h/Mpc);
* alpha_nu is EH99 Eq. 15 as published, with 1 - 0.193 sqrt(f_nu N_nu) +
  0.169 f_nu N_nu^0.2 in the denominator, where power.f has 1 - 0.193
  sqrt(f_nu) + 0.169 f_nu. The two are the same for N_nu = 1. For N_nu = 2
  and 3 the comparison with CAMB does not favour the published form (see
  docs/differences_from_simple.md, entry 5);
* T_CMB is the cosmology's (astropy's Tcmb0) in every piece, where
  compute_pk has 2.726 K, and 2.725 K in T_nw;
* c/H0 = 2997.92458 Mpc/h and pi are exact, where compute_pk has 2998 and
  3.14159 (P 1.0e-4 lower and 1.7e-6 higher);
* not copied either: the single-precision Fortran constants of tf_fit.f and
  tf_fit_nu.f (e.g. 0.0746, exp(1.) and 2./3. in single precision; they
  move P by up to 5e-7, see the tests), dverk with tolerance 1e-8 and the
  spline through g on a grid in ln a (here scipy's DOP853 to 1e-12 at z
  itself), and the k grid summed step by step. compute_pk prints 8 digits;
  the tables here are full float64.
Kept from compute_pk: Omega_nu h^2 = m_nu / 93.1 eV (EH99 Sec. 2 has 91.5 eV).

All numbers are float64 numpy: the tables are small and computed once per
cosmology, outside the random loop.
"""
import astropy.constants as const
import h5py
import numpy as np
from scipy.integrate import solve_ivp

C_OVER_H0 = const.c.to_value("km/s") / 100  # c/H0 in Mpc/h: c over 100 km/s/Mpc
K0 = 0.05  # 1/Mpc, pivot of A_s and n_s, as Planck (compute_pk: 0.002/Mpc)
EV_NU = 93.1  # eV; Omega_nu h^2 = m_nu / EV_NU (compute_pk)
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


def transfer_eh98(k, omhh, fb, T_cmb):
    """EH98 transfer function with BAO, Eqs. 2-24, line by line as tf_fit.f; k in 1/Mpc, T_cmb in K."""
    obhh, theta = omhh * fb, T_cmb / 2.7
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


def transfer_nowiggle(k, omhh, fb, T_cmb):
    """EH98 zero-baryon shape with Gamma_eff, Eqs. 26, 28-31, as eisensteinhu.f90; k in 1/Mpc, T_cmb in K."""
    alpha = 1 - 0.328 * np.log(431 * omhh) * fb + 0.38 * np.log(22.3 * omhh) * fb**2  # Eq. 31
    s = 44.5 * np.log(9.83 / omhh) / np.sqrt(1 + 10 * (fb * omhh)**0.75)  # Eq. 26, Mpc
    q = k * (T_cmb / 2.7)**2 / (omhh * (alpha + (1 - alpha) / (1 + (0.43 * k * s)**4)))  # Eqs. 28, 30
    L = np.log(2 * np.e + 1.8 * q)
    return L / (L + (14.2 + 731 / (1 + 62.5 * q)) * q**2)  # Eq. 29


def alpha_nu(fnu, fb, y_d, n_nu):
    """EH99 Eq. 15: the small-scale suppression alpha_nu, for the neutrino and baryon fractions fnu and
    fb of the matter, y_d = (1 + z_eq) / (1 + z_d) and n_nu massive neutrino species."""
    f_c, f_cb, f_nub = 1 - fnu - fb, 1 - fnu, fnu + fb
    p_c = (5 - np.sqrt(1 + 24 * f_c)) / 4  # Eq. 11
    p_cb = (5 - np.sqrt(1 + 24 * f_cb)) / 4
    return (f_c / f_cb * (5 - 2 * (p_c + p_cb)) / (5 - 4 * p_cb)
            * (1 - 0.553 * f_nub + 0.126 * f_nub**3) / (1 - 0.193 * np.sqrt(fnu * n_nu) + 0.169 * fnu * n_nu**0.2)
            * (1 + y_d)**(p_cb - p_c)
            * (1 + (p_c - p_cb) / 2 * (1 + 1 / ((3 - 4 * p_c) * (7 - 4 * p_cb))) / (1 + y_d)))


def transfer_eh99(k, omhh, fb, fnu, n_nu, T_cmb):
    """EH99 smooth transfer function with massive neutrinos, Eqs. 15-24, as power.f (TF_master) with
    Eq. 15 as published; k in 1/Mpc, n_nu massive neutrino species, T_cmb in K."""
    theta = T_cmb / 2.7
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
    a_nu = alpha_nu(fnu, fb, y_d, n_nu)  # Eq. 15
    beta_c = 1 / (1 - 0.949 * (fnu + fb))  # Eq. 21
    q = k * theta**2 / omhh  # Eq. 5
    gamma = np.sqrt(a_nu) + (1 - np.sqrt(a_nu)) / (1 + (0.43 * k * s)**4)  # Eq. 16 / omhh
    q_eff = q / gamma  # Eq. 17
    L = np.log(np.e + 1.84 * beta_c * np.sqrt(a_nu) * q_eff)  # Eq. 19
    T_sup = L / (L + q_eff**2 * (14.4 + 325 / (1 + 60.5 * q_eff**1.11)))  # Eqs. 18, 20
    if fnu == 0:
        return T_sup  # B(k) = 1 without neutrinos
    q_nu = 3.92 * q * np.sqrt(n_nu / fnu)  # Eq. 23
    return T_sup * (1 + 1.2 * fnu**0.64 * n_nu**(0.3 + 0.6 * fnu) / (q_nu**-1.6 + q_nu**0.8))  # Eqs. 22, 24


def compute_pk(om0, ode0, ob0, h0, w, ns, As, mnu, z, k=K_TABLE, *, n_nu, T_cmb):
    """P(k) in (Mpc/h)^3 and f(k) at redshift z on k in h/Mpc (see the module
    docstring).

    om0, ode0, ob0: Omega_m (incl. baryons and massive neutrinos), Omega_de,
    Omega_b today; h0 = H0 / (100 km/s/Mpc); w: dark-energy equation of state;
    ns: spectral index; As: amplitude of the curvature perturbation at
    k0 = 0.05/Mpc (compute_pk: 0.002/Mpc); mnu: summed mass of the massive
    neutrinos in eV; n_nu: the number of massive neutrino species (not used
    for mnu = 0); T_cmb: temperature of the CMB today in K. Returns (k, P, f).
    """
    omhh, fb = om0 * h0**2, ob0 / om0
    fnu = mnu / EV_NU / h0**2 / om0  # neutrino fraction of the matter
    if not (om0 > 0 and h0 > 0 and ob0 > 0 and mnu >= 0 and fb + fnu < 1):
        raise ValueError("need Om0 > 0, h > 0, Ob0 > 0, m_nu >= 0 and some cold dark matter (Ob0 + Omega_nu < Om0)")
    if not (T_cmb > 0 and (mnu == 0 or n_nu >= 1)):
        raise ValueError("need T_cmb > 0 and, with massive neutrinos, n_nu >= 1")
    z_eq = 2.5e4 * omhh * (2.7 / T_cmb)**4  # EH99 Eq. 1 (no -1 here, as compute_pk)
    g, dlng = growth(z, om0, ode0, w)
    D1 = g * (1 + z_eq) / (1 + z)

    # growth with massive neutrinos and f(k) (EH99 Eqs. 11-14; see the module docstring)
    if fnu == 0:
        D, f = D1 * np.ones_like(k), (1 + dlng) * np.ones_like(k)
    else:
        p_cb = (5 - np.sqrt(25 - 24 * fnu)) / 4
        q = k / (om0 * h0) * (T_cmb / 2.7)**2
        y_fs = 17.2 * fnu * (1 + 0.488 / fnu**(7 / 6)) * (n_nu * q / fnu)**2
        X = (D1 / (1 + y_fs))**0.7
        A = (1 - fnu)**(0.7 / p_cb) + X
        D = A**(p_cb / 0.7) * D1**(1 - p_cb)
        f = (1 - p_cb) * (1 + dlng) + p_cb * X * (1 + dlng) / A
    D = D / (1 + z_eq)

    kM = k * h0  # 1/Mpc
    T = (transfer_eh98(kM, omhh, fb, T_cmb) - transfer_nowiggle(kM, omhh, fb, T_cmb)
         + transfer_eh99(kM, omhh, fb, fnu, n_nu, T_cmb))
    P = As * (2 * k**2 * C_OVER_H0**2 / 5 / om0)**2 * D**2 * T**2 * (kM / K0)**(ns - 1) * 2 * np.pi**2 / k**3
    return k, P, f


def check_cosmology(cosmo):
    """Raise an error if P(k) and f(k) cannot be computed from the astropy
    cosmology `cosmo`: growth() solves the growth equation for a constant
    dark-energy equation of state w, so a w that changes with redshift (e.g.
    w0waCDM with wa != 0) is refused; and the transfer functions need the
    baryon density Ob0 and the CMB temperature Tcmb0, which astropy leaves
    at None or 0 when they are not given (e.g. FlatLambdaCDM(H0=70, Om0=0.3)).
    Neither check reads the neutrino masses m_nu, which astropy sets to None
    when Tcmb0 is 0."""
    tables = ("give P(k) and f(k) as tables, with the input keys input_pk_filename and "
              "f_growth_filename (for example from CAMB or CLASS).")
    # Ob0 is None (astropy 5) or 0 (astropy 8) when it was not given, and Tcmb0 is then 0 K;
    # both must be positive (astropy accepts a negative Tcmb0)
    missing = [name for name, value in [("Ob0", cosmo.Ob0), ("Tcmb0", cosmo.Tcmb0.value)]
               if value is None or not value > 0]
    if missing:
        raise ValueError(
            f"this cosmology has no positive {' and no positive '.join(missing)}, which simple-jax needs "
            f"to compute the linear P(k) and the growth rate f(k). Add {' and '.join(missing)} to the "
            "cosmology (and m_nu, if the neutrinos have mass), or " + tables)
    # w at z = 0 and at 30 redshifts up to z = 147, where the growth starts
    w = cosmo.w(np.append(0.0, np.geomspace(0.01, np.expm1(5), 30)))
    if np.ptp(w) > 1e-10:
        raise ValueError(
            "the dark-energy equation of state w of this cosmology changes with redshift "
            f"(w = {w[0]:.8g} at z = 0 and {w[-1]:.8g} at z = 147), and simple-jax computes the linear "
            "P(k) and the growth rate f(k) only for a constant w: " + tables)


def compute_pk_simple(cosmo, n_s, lnAs, z, k=K_TABLE):
    """compute_pk for an astropy cosmology, n_s, ln(10^10 A_s) at 0.05/Mpc
    and the redshift z (the arguments SIMPLE has, simple.py,
    run_lognormal_simulation). From the cosmology: Om0 plus the massive
    neutrinos, Ode0, Ob0, h, the constant w (check_cosmology), the summed
    mass and the number of the massive neutrino species, and Tcmb0.

    n_s or lnAs None: only f(k) is wanted (an input P(k) is given as a
    table, without the growth rate), and P is returned as NaN. f(k) does not
    need them: compute_pk makes f from the growth (dlng), the neutrino
    fraction and k, and n_s and A_s enter only its last line, P = A_s ...
    (k / k0)^(n_s - 1) ...; test_linear_power.py checks that f is the same
    array for two pairs of n_s and lnAs."""
    check_cosmology(cosmo)
    only_f = n_s is None or lnAs is None
    if only_f:
        n_s, lnAs = 1.0, 0.0  # any numbers: P is not returned
    # the mass of each neutrino species; astropy has m_nu = None for a cosmology
    # without neutrino species (Neff < 1), which has no massive neutrinos
    m_nu = np.zeros(1) if cosmo.m_nu is None else cosmo.m_nu.to_value("eV")
    mnu, n_nu = float(np.sum(m_nu)), int(np.sum(m_nu > 0))
    # astropy's Om0 is the matter without the neutrinos; the formulae want them included
    om0 = cosmo.Om0 + mnu / EV_NU / cosmo.h**2
    k, P, f = compute_pk(om0, cosmo.Ode0, cosmo.Ob0, cosmo.h, float(cosmo.w(z)), n_s, np.exp(lnAs) * 1e-10,
                         mnu, z, k, n_nu=n_nu, T_cmb=cosmo.Tcmb0.to_value("K"))
    return k, (np.full_like(P, np.nan) if only_f else P), f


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

"""Background cosmology in JAX: E(z), H(z), comoving and luminosity distance.

A copy of astropy's FlatLambdaCDM and FlatwCDM (astropy 8.0.2,
astropy/cosmology/_src/flrw/), the cosmologies SIMPLE reads, so that the JAX
code gives SIMPLE's distances, and can be differentiated with respect to the
cosmological parameters. For a flat universe with a constant dark-energy
equation of state w0 (w0 = -1 is LambdaCDM),

    E(z)^2 = Om0 (1+z)^3 + Ogamma0 [1 + f_nu(z)] (1+z)^4 + Ode0 (1+z)^(3 (1 + w0)),
    Ode0   = 1 - Om0 - Ogamma0 [1 + f_nu(0)],

where Om0 is the matter without neutrinos (astropy's convention),
Ogamma0 = a_B Tcmb0^4 / (c^2 rho_crit,0) the photons, rho_crit,0 = 3 H0^2 / (8 pi G),
and f_nu the neutrinos relative to the photons,

    f_nu(z) = 0.22710731766 (Neff / N_nu) sum_i [1 + (A y_i / (1+z))^p]^(1/p),
    y_i = m_i c^2 / (k_B T_nu0),  T_nu0 = (4/11)^(1/3) Tcmb0,  N_nu = number of masses,

with 0.22710731766 = (7/8) (4/11)^(4/3), A = 0.3173 and p = 1.83 (Komatsu et
al. 2011, ApJS 192, 18, Eqs. 24-26; the fit is good to 0.35% in f). A
massless species has y_i = 0 and adds 1 to the sum, as in astropy. Then

    H(z) = H0 E(z),  D(z) = (c / H0) int_0^z dz' / E(z'),  D_L(z) = (1 + z) D(z).

The integral is a Gauss-Legendre sum over N_GAUSS nodes in [0, z].

The cosmology is a dict of floats, so that jax.grad can differentiate with
respect to any of them: H0 in km/s/Mpc, Om0, Tcmb0 in K, Neff, m_nu in eV
(one entry per neutrino species, as astropy's m_nu) and w0. Distances are in
Mpc and H in km/s/Mpc.
"""
import astropy.constants as const
import astropy.units as u
import jax
import numpy as np
from astropy.cosmology import FlatLambdaCDM, FlatwCDM

jax.config.update("jax_enable_x64", True)  # float64 by default; meshes are made float32 explicitly
import jax.numpy as jnp  # noqa: E402

# constants, as astropy uses them
C_KMS = const.c.to_value(u.km / u.s)                     # speed of light in km/s
A_B_C2 = (4 * const.sigma_sb / const.c**3).cgs.value     # radiation constant / c^2, g cm^-3 K^-4
RHO_CRIT_PER_H0SQ = (3 / (8 * np.pi * const.G) * (u.km / u.s / u.Mpc) ** 2).cgs.value  # g cm^-3
K_B_EV = const.k_B.to_value(u.eV / u.K)                  # Boltzmann constant in eV/K
N_GAUSS = 64
T_GAUSS, W_GAUSS = np.polynomial.legendre.leggauss(N_GAUSS)  # nodes and weights on [-1, 1]


def from_astropy(cosmo):
    """The parameters of an astropy FlatLambdaCDM or FlatwCDM as a dict."""
    if type(cosmo) not in (FlatLambdaCDM, FlatwCDM):
        raise ValueError(f"only FlatLambdaCDM and FlatwCDM are implemented, not {type(cosmo).__name__}")
    m_nu = cosmo.m_nu.to_value(u.eV) if cosmo.m_nu is not None else np.zeros(3)
    return {"H0": cosmo.H0.to_value(u.km / u.s / u.Mpc), "Om0": cosmo.Om0,
            "Tcmb0": cosmo.Tcmb0.to_value(u.K), "Neff": cosmo.Neff,
            "m_nu": jnp.asarray(m_nu, dtype=float), "w0": getattr(cosmo, "w0", -1.0)}


def efunc(z, cosmo):
    """E(z) = H(z) / H0."""
    zp1 = 1 + jnp.asarray(z)
    Ogamma0 = A_B_C2 * cosmo["Tcmb0"]**4 / (RHO_CRIT_PER_H0SQ * cosmo["H0"]**2)
    # neutrinos relative to photons; Tcmb0 = 0 means no radiation (T is then
    # replaced by 1 K only to avoid a division by 0)
    T_nu0 = (4 / 11) ** (1 / 3) * jnp.where(cosmo["Tcmb0"] > 0, cosmo["Tcmb0"], 1.0)
    y = cosmo["m_nu"] / (K_B_EV * T_nu0)

    def f_nu(zp1):
        mass_factor = (1 + (0.3173 * y / zp1[..., None]) ** 1.83) ** (1 / 1.83)
        return 0.22710731766 * cosmo["Neff"] / len(y) * mass_factor.sum(-1)

    Or = Ogamma0 * (1 + f_nu(zp1))
    Ode0 = 1 - cosmo["Om0"] - Ogamma0 * (1 + f_nu(jnp.asarray(1.0)))
    return jnp.sqrt(zp1**3 * (Or * zp1 + cosmo["Om0"]) + Ode0 * zp1 ** (3 * (1 + cosmo["w0"])))


def hubble(z, cosmo):
    """H(z) in km/s/Mpc."""
    return cosmo["H0"] * efunc(z, cosmo)


def comoving_distance(z, cosmo):
    """D(z) in Mpc: (c / H0) times the Gauss-Legendre sum of 1 / E over [0, z]."""
    z = jnp.asarray(z)
    z_nodes = z[..., None] * (T_GAUSS + 1) / 2  # the nodes mapped to [0, z]
    integral = z / 2 * jnp.sum(W_GAUSS / efunc(z_nodes, cosmo), axis=-1)
    return C_KMS / cosmo["H0"] * integral


def luminosity_distance(z, cosmo):
    """D_L(z) = (1 + z) D(z) in Mpc (flat universe)."""
    return (1 + jnp.asarray(z)) * comoving_distance(z, cosmo)

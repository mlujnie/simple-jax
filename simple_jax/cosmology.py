"""Background cosmology for JAX code: H(z), comoving and luminosity distance
from tables that astropy computes.

simple-jax takes the cosmology as an astropy cosmology, as SIMPLE does, so
these tables can be made for any of astropy's cosmologies (e.g. Planck18,
w0waCDM, a curved universe, or a user's own subclass; the input P(k) and
f(k) are computed from it only for a constant w, see
simple_jax.linear_power). astropy cannot run inside jax.jit, so
from_astropy evaluates astropy's H(z), D(z) (comoving distance along the
line of sight) and D_L(z) (luminosity distance) once, on Z_STEP-spaced
redshifts from z_min = -0.1 to z_max = 2 z_mid + 0.1 for a box around z_mid
(SIMPLE's search for the box's half width dz in simple_jax.catalog keeps
dz <= z_mid and so stays in [0, 2 z_mid], and SIMPLE's z(D) table spans
z_mid - dz - 0.1 >= -0.1 to z_mid + dz + 0.1 <= 2 z_mid + 0.1; astropy gives
finite values for z < 0, e.g. D < 0, as SIMPLE uses them), and stores
the cubic spline through each (scipy's CubicSpline, "not-a-knot" ends).
The functions below evaluate those splines in JAX, so they work under
jax.jit and jax.vmap, and jax.grad works with respect to z (not with
respect to the cosmological parameters, which are fixed numbers in the
tables).

Accuracy: the splines agree with astropy to at most 1.7e-13 relative in H,
D and D_L above z = 0.05, and to 5e-11 Mpc absolute at all z, for z_mid =
2.2245 (measured with astropy 8.0.2 for the eight cosmologies of
validation/tests/test_cosmology.py); close to z = 0, where D -> 0, the
relative error of D and D_L grows. At larger z_mid the agreement is limited
by astropy's own integration error (about 1e-12 at z_mid = 4, 1e-10 at
z_mid = 6). Making the tables takes 0.04 to 0.14 s at z_mid = 2.2245.
A redshift outside [z_min, z_max] gives NaN, so that a table too short
never gives wrong numbers silently.

The cosmology is a dict: "H0" (km/s/Mpc), "z" (the nodes) and the spline
coefficients of "H" (km/s/Mpc), "D" and "D_L" (Mpc), each of shape (4, n - 1).
"""
import astropy.constants as const
import astropy.units as u
import jax
import numpy as np
from scipy.interpolate import CubicSpline

jax.config.update("jax_enable_x64", True)  # float64 by default; meshes are made float32 explicitly
import jax.numpy as jnp  # noqa: E402

C_KMS = const.c.to_value(u.km / u.s)  # speed of light in km/s
Z_STEP = 1e-3  # spacing of the tables in redshift
Z_MIN = -0.1  # the first redshift of the tables


def from_astropy(astropy_cosmo, z_mid):
    """The tables of H, D and D_L of an astropy cosmology for a box around
    z_mid: from z = Z_MIN = -0.1 to z_max = 2 z_mid + 0.1."""
    z_max = 2 * z_mid + 0.1
    z = np.linspace(Z_MIN, z_max, int(np.ceil((z_max - Z_MIN) / Z_STEP)) + 1)
    H = astropy_cosmo.H(z).to_value(u.km / u.s / u.Mpc)
    D = astropy_cosmo.comoving_distance(z).to_value(u.Mpc)
    D_L = astropy_cosmo.luminosity_distance(z).to_value(u.Mpc)
    return {"H0": astropy_cosmo.H0.to_value(u.km / u.s / u.Mpc), "z": jnp.asarray(z),
            "H": jnp.asarray(CubicSpline(z, H).c), "D": jnp.asarray(CubicSpline(z, D).c),
            "D_L": jnp.asarray(CubicSpline(z, D_L).c)}


def spline(z, nodes, c):
    """The cubic spline with evenly spaced nodes `nodes` and coefficients c
    at z (NaN outside the nodes)."""
    z = jnp.asarray(z, dtype=float)
    # the interval of each z, from the even spacing (rounding at a node only
    # picks the neighbouring cubic, which has the same value there)
    i = jnp.clip(jnp.floor((z - nodes[0]) / (nodes[1] - nodes[0])).astype(int), 0, len(nodes) - 2)
    dz = z - nodes[i]
    value = ((c[0, i] * dz + c[1, i]) * dz + c[2, i]) * dz + c[3, i]  # scipy's PPoly form
    return jnp.where((z >= nodes[0]) & (z <= nodes[-1]), value, jnp.nan)


def hubble(z, cosmo):
    """H(z) in km/s/Mpc."""
    return spline(z, cosmo["z"], cosmo["H"])


def comoving_distance(z, cosmo):
    """D(z), the comoving distance along the line of sight, in Mpc."""
    return spline(z, cosmo["z"], cosmo["D"])


def luminosity_distance(z, cosmo):
    """D_L(z) in Mpc."""
    return spline(z, cosmo["z"], cosmo["D_L"])


def redshift_at_distance(D, cosmo):
    """z at the comoving distance D (Mpc) along the line of sight: the
    inverse of comoving_distance(z, cosmo), to 2e-15 in z for z_mid = 2.2245
    and 1e-14 for z_mid = 6 (measured on 200001 redshifts over the tables,
    Planck18). NaN for a D outside the tables."""
    # first guess: z interpolated linearly between the tables' nodes, where
    # D is known (off by 8e-8 in z at most, since the nodes are 1e-3 apart)
    nodes = cosmo["z"]
    z = jnp.interp(D, comoving_distance(nodes, cosmo), nodes)
    # Newton steps for D(z) = D with dD/dz = c / H(z). One step brings the
    # error from 8e-8 to 2e-15; the second is a safety margin and costs little.
    for _ in range(2):
        z = z - (comoving_distance(z, cosmo) - D) * hubble(z, cosmo) / C_KMS
    return z

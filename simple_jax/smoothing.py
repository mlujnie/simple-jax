"""Smoothing of the intensity mesh in JAX, as SIMPLE's aniso_filter_gaussian,
aniso_filter, angular_tophat_filter, sigma_par and sigma_perp
(simple/simple.py, SIMPLE fb42ed3), in float64.

A field I(x) is smoothed by multiplying its Fourier transform by a real
transfer function D(k_par, k_perp), where x is the line of sight (LOS),
k_par = k_x and k_perp^2 = k_y^2 + k_z^2:

    I~_smoothed(k) = D(k_par, k_perp) I~(k),
    aniso_filter_gaussian:  D = exp(-k_par^2 s_par^2 / 2) exp(-k_perp^2 s_perp^2 / 2),
    aniso_filter:           D = sinc(k_par s_par / 2) exp(-k_perp^2 s_perp^2 / 2),
    angular_tophat_filter:  D = 2 J_1(k_perp R) / (k_perp R),

with sinc(y) = sin(y) / y. A smoothing length of 0 means no smoothing in that
direction. SIMPLE's logging and its warning for smoothing lengths below the
cell size are not translated.

All k are in h/Mpc and lengths in Mpc/h.
"""
import jax
import numpy as np
from scipy.special import j1

jax.config.update("jax_enable_x64", True)  # float64 everywhere
import jax.numpy as jnp  # noqa: E402

C = 299792.458  # speed of light in km/s


def sigma_par_wavelength(dlambda, lambda_restframe, H_z):
    """LOS smoothing length for an observed-frame wavelength width dlambda of
    a line at rest wavelength lambda_restframe (in the same units), with
    H_z = H(z) in km/s/(Mpc/h): c dlambda / (lambda_restframe H(z))."""
    return C * dlambda / (lambda_restframe * H_z)


def sigma_par_frequency(dnu, nu_restframe, z, H_z):
    """LOS smoothing length for an observed-frame frequency width dnu of a
    line at rest frequency nu_restframe (in the same units), with H_z = H(z)
    in km/s/(Mpc/h): c dnu (1 + z) / (nu_obs H(z)), nu_obs = nu_restframe / (1 + z)."""
    return C * dnu * (1 + z)**2 / (nu_restframe * H_z)


def sigma_perp(sigma_beam, z, D_A):
    """Comoving angular smoothing length (1 + z) D_A(z) sigma_beam, with
    sigma_beam in radians and the angular diameter distance D_A in Mpc/h."""
    return (1 + z) * D_A * sigma_beam


def wavevectors(N_mesh, box_size):
    """|k_par| = |k_x| and k_perp, on the rfft half grid of a mesh with
    N_mesh cells and side lengths box_size, broadcastable to its shape."""
    kx, ky, kz = [2 * np.pi * jnp.fft.fftfreq(n, d=l / n) for n, l in zip(N_mesh, box_size)]
    kz = kz[: N_mesh[2] // 2 + 1]  # the halved last axis (k_z = -k_N at N_mesh[2] / 2)
    return jnp.abs(kx)[:, None, None], jnp.sqrt(ky[None, :, None]**2 + kz[None, None, :]**2)


def aniso_filter_gaussian(k_par, k_perp, s_par, s_perp):
    """D for Gaussian spectral and angular smoothing."""
    return jnp.exp(-0.5 * k_perp**2 * s_perp**2) * jnp.exp(-0.5 * k_par**2 * s_par**2)


def aniso_filter(k_par, k_perp, s_par, s_perp):
    """D for top-hat spectral (of width s_par) and Gaussian angular smoothing."""
    # jnp.sinc(y) is sin(pi y) / (pi y), and 1 at y = 0
    return jnp.exp(-0.5 * k_perp**2 * s_perp**2) * jnp.sinc(0.5 * k_par * s_par / np.pi)


def angular_tophat_filter(k_perp, R):
    """D for an angular top-hat of comoving radius R (as SIMPLE's
    get_sky_background uses it), 1 at k_perp = 0. Computed with scipy, as
    SIMPLE does: jax.scipy.special has no accurate J_1 (in JAX 0.12,
    bessel_jn(x, v=1) gives nan at x = 0, errors above 1e-4 from x = 42 and
    up to 3 for x < 200)."""
    x = np.asarray(k_perp) * R
    return jnp.asarray(np.where(x != 0, 2 * j1(x) / np.where(x != 0, x, 1.0), 1.0))


def apply_filter(field, D):
    """The real field with its Fourier transform multiplied by D (on the rfft half grid)."""
    return jnp.fft.irfftn(jnp.fft.rfftn(jnp.asarray(field)) * D, s=field.shape)

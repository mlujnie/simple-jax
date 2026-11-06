"""Preparation of the intensity and galaxy meshes for the power spectrum in
JAX, as SIMPLE's get_sky_background, _get_prepared_intensity_mesh and
_get_prepared_n_gal_mesh (simple/simple.py). The prepared maps are float32;
the intensity is prepared in float32, n_gal / n_bar - 1 in float64. The
functions return the prepared real fields; their Fourier transforms are taken
in power_spectrum.multipoles.

The intensity map I (painted and smoothed, without noise) is prepared in
SIMPLE's order, with I_mean the mean intensity, n the pixel noise in units of
I_mean (as noise.noise_cube gives it; 0 without noise) and W the mask (1
without a mask):

    1. m = I / I_mean
    2. with sky subtraction: m = m - T[m + n], T the angular top-hat
       average of radius R (sky_background); the noise is in the sky estimate
    3. m = m + n
    4. m = m - the mean of m over each slice along the line of sight (axis 0)
    5. m = W m

The galaxy map n_gal is prepared as W (n_gal / n_bar(z) - 1), with n_bar(z)
the expected mean density of each slice (mean_intensity.mean_per_redshift at
noise.slice_redshifts) and the cells where this is not finite set to 0.

SIMPLE casts these maps to float32 pmesh fields (make_map), so the two agree
to float32 rounding only. SIMPLE's logging of the negative sky voxels is not
translated.
"""
import jax

from simple_jax import cosmology, smoothing

jax.config.update("jax_enable_x64", True)  # float64 by default; meshes are made float32 explicitly
import jax.numpy as jnp  # noqa: E402


def sky_radius(z, footprint_radius, cosmo):
    """The comoving radius R = (1 + z) D_A(z) theta in Mpc/h of the footprint
    radius theta (in radians) at the box's redshift z, with
    (1 + z) D_A(z) = D_L(z) / (1 + z) in any universe (as SIMPLE's
    kpc_comoving_per_arcmin)."""
    h = cosmo["H0"] / 100
    return cosmology.luminosity_distance(z, cosmo) / (1 + z) * h * footprint_radius


def sky_background(field, box_size, R):
    """The field averaged over a disk of radius R (Mpc/h) perpendicular to
    the line of sight: its Fourier transform times 2 J_1(k_perp R) / (k_perp R)."""
    _, k_perp = smoothing.wavevectors(field.shape, box_size)
    return smoothing.apply_filter(field, smoothing.angular_tophat_filter(k_perp, R))


def prepared_intensity(intensity, mean_intensity, box_size, noise=None, mask=None, sky_R=None):
    """Steps 1-5 above: intensity and mean_intensity in the same unit, noise
    in units of mean_intensity, box_size in Mpc/h and sky_R the sky radius
    R in Mpc/h (None for no sky subtraction)."""
    m = jnp.asarray(intensity, jnp.float32) / jnp.asarray(mean_intensity, jnp.float32)  # 1
    n = 0.0 if noise is None else jnp.asarray(noise, jnp.float32)
    if sky_R is not None:
        m = m - sky_background(m + n, box_size, sky_R)  # 2
    m = m + n  # 3
    m = m - jnp.mean(m, axis=(1, 2), keepdims=True)  # 4
    return m if mask is None else m * jnp.asarray(mask, jnp.float32)  # 5


def prepared_n_gal(n_gal, n_bar, mask=None):
    """W (n_gal / n_bar - 1), 0 where not finite, with n_bar one density per
    slice along the line of sight, in the unit of n_gal."""
    # n_gal / n_bar - 1 in float64, then rounded to float32 (as SIMPLE): in
    # float32 the rounding of n_bar would shift each slice by a constant of
    # up to 6e-8, which the mask spreads to low k
    delta = jnp.asarray(n_gal, jnp.float64) / jnp.asarray(n_bar)[:, None, None] - 1
    delta = jnp.where(jnp.isfinite(delta), delta, 0.0).astype(jnp.float32)
    return delta if mask is None else delta * jnp.asarray(mask, jnp.float32)

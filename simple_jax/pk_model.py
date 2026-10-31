"""The power spectrum model in JAX: the signal of SIMPLE's Power_Spectrum_Model.

A translation of kaiser_pkmu, Pm_kspec, D_sq_par_of_k, D_sq_perp_of_k,
sky_subtraction_factor, removed_modes, convolve_window and the signal part of
get_3d_pk_model (simple/pk_3d_model.py, SIMPLE cda6b27), as pure functions on
the rfft half grid, in float64. For the fields divided by their mean (k in
h/Mpc, lengths in Mpc/h, P in (Mpc/h)^3):

    P_m(k, mu)  = b^2 P_lin(k), or (b + f(k) mu^2)^2 P_lin(k) with RSD (Kaiser),
    P_X(k)      = P_m(k) T_X(k), 0 in the modes the estimator removes,
    model_X(k)  = P_X convolved with the windows W_1 and W_2 of the two fields,

with T_X = D^2 for the intensity, D for the cross power and 1 for n_gal,
where D is the smoothing of the intensity map (simple_jax.smoothing), times
1 - D_sky (cross) or (1 - D_sky)^2 (intensity) with sky subtraction (SIMPLE
paper, Lujan Niemeyer, Bernal & Komatsu 2023, ApJ 958, 4, Eqs. 11, 13 and
22-25). The windows are W_I = obs_mask intensity_mask I(z) / <I> for the
intensity and W_g = obs_mask galaxy_mask for n_gal (SIMPLE's masks; the
caller builds them). The model is binned with
simple_jax.power_spectrum.bin_multipoles.

One deviation from SIMPLE: for the cross power with top-hat smoothing along
the line of sight, SIMPLE's get_cross_model and get_cross_noise use
|D| = sqrt(D_sq_par D_sq_perp) up to SIMPLE 5b792a5 (being fixed in SIMPLE),
although SIMPLE smooths the map with the signed sinc(k_par s_par / 2). Here
D keeps its sign, as the smoothed map has it. The two differ only where
k_par s_par > 2 pi, which is beyond the Nyquist frequency unless s_par is
more than two cells.

Not translated: the noise (the next step), model_shot_noise (random), D_cic
(not used by any of SIMPLE's models), the output file and the units.
SIMPLE's pk_3d_model never derives the flux limit from limit_ngal
(simple-jax #42), so it models a limit_ngal mock as if no flux limit was
set. This is not fixed, since limit_ngal is not used. Here the windows come
from the caller, which has to pass the flux limit it uses.
"""
import jax

from simple_jax import smoothing

jax.config.update("jax_enable_x64", True)  # float64 everywhere
import jax.numpy as jnp  # noqa: E402


def interpolate(x, x_table, y_table):
    """y(x), linear between the two neighbouring table entries (x_table
    increasing) and beyond the table from its two end entries, as scipy's
    interp1d(..., fill_value="extrapolate") that SIMPLE uses for P_lin and f."""
    i = jnp.clip(jnp.searchsorted(x_table, x), 1, len(x_table) - 1)  # x_table[i - 1] < x <= x_table[i]
    slope = (y_table[i] - y_table[i - 1]) / (x_table[i] - x_table[i - 1])
    return slope * (x - x_table[i - 1]) + y_table[i - 1]


def matter_power(P_lin, mu, bias, f=None):
    """P_m on the k grid from P_lin = P_lin(k): b^2 P_lin without RSD
    (f None), and the Kaiser (b + f mu^2)^2 P_lin with the growth rate f = f(k)."""
    if f is None:
        return bias**2 * P_lin
    return (bias + f * mu**2)**2 * P_lin


def damping(k_par, k_perp, s_par, s_perp, tophat=False):
    """D of the intensity map's smoothing: Gaussian across the line of sight
    and Gaussian (or, if tophat, top-hat) along it. SIMPLE's D_sq_par_of_k
    and D_sq_perp_of_k are its square."""
    if tophat:
        return smoothing.aniso_filter(k_par, k_perp, s_par, s_perp)
    return smoothing.aniso_filter_gaussian(k_par, k_perp, s_par, s_perp)


def sky_subtraction_factor(k_perp, s_perp_sky):
    """1 - D_sky, D_sky = 2 J_1(k_perp s) / (k_perp s) the top-hat of radius
    s = s_perp_sky with which the sky is estimated (SIMPLE paper, Eqs. 22-25)."""
    return 1 - smoothing.angular_tophat_filter(k_perp, s_perp_sky)


def removed_modes(tracer, k, k_perp, min_flux_is_mesh=False):
    """True on the modes the estimator removes: k_perp = 0 for the intensity
    and cross (the slice means are subtracted), only k = 0 for n_gal, unless
    the flux limit is a 3D mesh (then n_gal is divided by the slice means, and
    loses k_perp = 0 too)."""
    if tracer == "n_gal" and not min_flux_is_mesh:
        return k == 0
    return k_perp == 0


def convolve_window(P, W1, W2=None):
    """P on the rfft half grid (or broadcastable to it, e.g. without the k_par
    axis) convolved with the windows W1 and W2 (meshes; W2 = W1 if None): the
    correlation function xi(r) is multiplied by the mean over x of
    W1(x + r) W2(x) and transformed back (SIMPLE paper,
    Eqs. 11 and 13). With W1 = W2 = 1 this returns P. SIMPLE does this with
    pmesh in float32; the result is the same up to that rounding."""
    shape = jnp.shape(W1)
    W1_tilde = jnp.fft.rfftn(W1)
    W2_tilde = W1_tilde if W2 is None else jnp.fft.rfftn(W2)
    # mean over x of W1(x + r) W2(x)
    window_correlation = jnp.fft.irfftn(W1_tilde * jnp.conj(W2_tilde), s=shape) / jnp.size(W1)
    P = jnp.broadcast_to(P, W1_tilde.shape)
    xi = jnp.fft.irfftn(P, s=shape)  # xi(r) / N, numpy's convention
    return jnp.real(jnp.fft.rfftn(xi * window_correlation))


def signal(tracer, P_m, D, removed, W_I, W_g):
    """The signal model of tracer ('intensity', 'n_gal' or 'cross') on the
    rfft half grid: P_m times D^2, 1 or D, 0 on the removed modes, convolved
    with the windows W_I W_I, W_g W_g or W_g W_I. For a sky-subtracted
    tracer, D includes sky_subtraction_factor."""
    T, W1, W2 = {"intensity": (D**2, W_I, None), "n_gal": (1.0, W_g, None),
                 "cross": (D, W_g, W_I)}[tracer]
    return convolve_window(jnp.where(removed, 0.0, P_m * T), W1, W2)

"""The power spectrum model in JAX: SIMPLE's Power_Spectrum_Model.

A translation of kaiser_pkmu, Pm_kspec, D_sq_par_of_k, D_sq_perp_of_k,
sky_subtraction_factor, removed_modes, convolve_window, get_3d_pk_model and
the noise (white_noise_through_window, get_intensity_noise, get_cross_noise,
the shot noise per slice and the n_gal shot noise of get_n_gal_model)
(simple/pk_3d_model.py), as pure functions on the rfft half grid. The
factors on the grid (P_m, D, ...) are computed in float64, the window
convolutions (FFTs) in float32, as SIMPLE's pmesh fields, and the binned
sums in float64 (simple_jax.power_spectrum). For the fields divided
by their mean (k in h/Mpc, lengths in Mpc/h, P in (Mpc/h)^3):

    P_m(k, mu)  = b^2 P_lin(k), or with RSD (b + f(k) mu^2 c)^2 P_lin(k), the
                  Kaiser formula with c = sinc(k_par Delta) on the velocity
                  term for the generator's catalogs (rsd_cell_factor; c = 1
                  is the Kaiser formula itself, SIMPLE's kaiser_pkmu),
                  or in real space optionally P_LN(k) (grid_lognormal_power),
    P_X(k)      = P_m(k) T_X(k), 0 in the modes the estimator removes,
    model_X(k)  = P_X convolved with the windows W_1 and W_2 of the two fields,

with T_X = D^2 for the intensity, D for the cross power and 1 for n_gal,
where D is the smoothing of the intensity map (simple_jax.smoothing), times
1 - D_sky (cross) or (1 - D_sky)^2 (intensity) with sky subtraction (SIMPLE
paper, Lujan Niemeyer, Bernal & Komatsu 2023, ApJ 958, 4, Eqs. 11, 13 and
22-25). The windows are W_I = obs_mask intensity_mask I(z) / <I> for the
intensity and W_g = obs_mask galaxy_mask for n_gal (SIMPLE's masks; the
caller builds them). The model is binned with
simple_jax.power_spectrum.bin_multipoles. The noise is added to the model on
the k grid; the noise functions below say how each part is computed.

For the cross power with top-hat smoothing along the line of sight, D keeps
its sign, the signed sinc(k_par s_par / 2) that the smoothed map has, as
SIMPLE does.

Not in this module: model_shot_noise (random, in simple_jax.model), D_cic (not
used by any of SIMPLE's models), the output file and the units. For a pixel
noise sigma(z) given as a function or table, SIMPLE's get_intensity_model
uses the standard deviation of the drawn noise mesh in every cell; here the
caller passes sigma per cell.

For min_flux given as a 3D mesh, with or without a detection probability
p(flux / min_flux) (SIMPLE's selection_function), the functions here are
the same: only their inputs per slice change. I(z), n_bar (which the
n_gal map is divided by) and the moments of the luminosity function for
P_shot and the cross noise are the expected values of each slice, averaged
over its cells and over p: mesh_mean_per_slice and mesh_moment_per_slice in
simple_jax.mean_intensity.

SIMPLE's pk_3d_model never derives the flux limit from limit_ngal, so it
models a limit_ngal mock as if no flux limit was set. This is not fixed in
SIMPLE, since limit_ngal is not used. Here the inputs per slice come from
the caller, which has to compute them with the flux limit it uses
(simple_jax.model uses the one derived from limit_ngal).
"""
import jax
import numpy as np

from simple_jax import smoothing

jax.config.update("jax_enable_x64", True)  # float64 by default; meshes are made float32 explicitly
import jax.numpy as jnp  # noqa: E402


def interpolate(x, x_table, y_table):
    """y(x), linear between the two neighbouring table entries (x_table
    increasing) and beyond the table from its two end entries, as scipy's
    interp1d(..., fill_value="extrapolate") that SIMPLE uses for P_lin and f."""
    i = jnp.clip(jnp.searchsorted(x_table, x), 1, len(x_table) - 1)  # x_table[i - 1] < x <= x_table[i]
    slope = (y_table[i] - y_table[i - 1]) / (x_table[i] - x_table[i - 1])
    return slope * (x - x_table[i - 1]) + y_table[i - 1]


def rsd_cell_factor(k_par, cell):
    """c = sinc(k_par Delta), sinc(x) = sin(x) / x, which multiplies the
    velocity term f mu^2 of the Kaiser formula for a catalog of the built-in
    generator; Delta = cell is the cell size along the line of sight (Mpc/h),
    k_par in h/Mpc.

    The generator gives every galaxy of a cell the velocity of that cell,
    and the galaxies are painted on the same grid in the nearest cell. A
    cell's galaxies fill the cell uniformly, so a shift by s (|s| < Delta)
    along the line of sight moves the fraction |s| / Delta of them into the
    next cell. The part of the painted map that is linear in s is then a
    centred difference of N s over two cells (N the cell's number of
    galaxies), [(N s)_{j-1} - (N s)_{j+1}] / (2 Delta), where the continuum
    has the derivative -d(N s)/dx. In Fourier space the derivative is a
    factor -i k_par and the centred difference
    -(e^{i k_par Delta} - e^{-i k_par Delta}) / (2 Delta)
    = -i sin(k_par Delta) / Delta; their ratio is sinc(k_par Delta). The
    steps, the part in |s| that this factor leaves out and the measured
    difference between mocks and model are in docs/rsd.md.

    The generator's grid is the mesh (IntensityMock.__init__ checks the cubic
    cells), which the derivation needs. The factor does not hold for a
    catalog with its own velocities (run_from_catalog)."""
    return jnp.sinc(k_par * cell / np.pi)  # jnp.sinc(x) is sin(pi x) / (pi x)


def matter_power(P_lin, mu, bias, f=None, c=1.0):
    """P_m on the k grid from P_lin = P_lin(k): b^2 P_lin without RSD
    (f None), and with the growth rate f = f(k) the Kaiser
    (b + f mu^2)^2 P_lin (Kaiser 1987, MNRAS 227, 1), with the velocity term
    f mu^2 times c (rsd_cell_factor; 1: the Kaiser formula itself)."""
    if f is None:
        return bias**2 * P_lin
    return (bias + f * mu**2 * c)**2 * P_lin


def grid_lognormal_power(P_G, shape, box):
    """P_LN: the expected power spectrum (without shot noise) of the lognormal
    field delta = exp(G - sigma^2/2) - 1 that the generator makes from a
    Gaussian field G of power spectrum P_G on its grid, on the rfft half grid.
    P_G is given on that half grid (0 at k = 0); shape is the grid's number
    of cells along each axis and box its lengths.

    The generator draws G only in the grid's Fourier modes, so G's
    correlation function on the grid is

        xi_G(r) = (1/V) sum_{k != 0} P_G(k) e^{ik.r}

    and that of delta is exp(xi_G(r)) - 1 (Coles & Jones 1991, MNRAS 248, 1,
    for a Gaussian G), whose Fourier transform is

        P_LN(k) = V_c sum_r [exp(xi_G(r)) - 1] e^{-ik.r},

    with V the box volume and V_c the cell volume. P_G is computed so that a
    field in continuous space would have b^2 P_lin, but the grid lacks the
    modes above the Nyquist frequency, so P_LN is a little below b^2 P_lin at
    high k (e.g. 1 % at k = 0.9 h/Mpc on SIMPLE's tutorial grid of 128^3 cells
    in 270.6 Mpc/h). The derivation is in the docstring of
    validation/expectation.py, which computes the same independently."""
    V, N_cells = float(np.prod(box)), int(np.prod(shape))
    # irfftn includes 1/N_cells: xi_G = (1/V) sum_k P_G e^{ik.r}
    xi_G = jnp.fft.irfftn(P_G, s=shape) * (N_cells / V)
    return jnp.fft.rfftn(jnp.expm1(xi_G)).real * (V / N_cells)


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


def removed_modes(tracer, k, k_perp):
    """True on the modes the estimator removes: k_perp = 0 for the intensity
    and cross (the slice means are subtracted), only k = 0 for n_gal (divided
    by the expected mean density; for a min_flux mesh too)."""
    if tracer == "n_gal":
        return k == 0
    return k_perp == 0


def convolve_window(P, W1, W2=None):
    """P on the rfft half grid (or broadcastable to it, e.g. without the k_par
    axis) convolved with the windows W1 and W2 (meshes; W2 = W1 if None): the
    correlation function xi(r) is multiplied by the mean over x of
    W1(x + r) W2(x) and transformed back (SIMPLE paper, Eqs. 11 and 13).
    With W1 = W2 = 1 this returns P. In float32 (P and the windows are
    rounded to float32), as SIMPLE does it with pmesh."""
    shape = jnp.shape(W1)
    P, W1 = jnp.asarray(P, jnp.float32), jnp.asarray(W1, jnp.float32)
    W1_tilde = jnp.fft.rfftn(W1)
    W2_tilde = W1_tilde if W2 is None else jnp.fft.rfftn(jnp.asarray(W2, jnp.float32))
    # mean over x of W1(x + r) W2(x)
    window_correlation = jnp.fft.irfftn(W1_tilde * jnp.conj(W2_tilde), s=shape) / jnp.size(W1)
    P = jnp.broadcast_to(P, W1_tilde.shape)
    xi = jnp.fft.irfftn(P, s=shape)  # xi(r) / N, numpy's convention
    return jnp.real(jnp.fft.rfftn(xi * window_correlation))


def signal(tracer, P_m, D, removed, W_I, W_g):
    """The signal model of `tracer` ('intensity', 'n_gal' or 'cross') on the
    rfft half grid: P_m times D^2, 1 or D, 0 on the removed modes, convolved
    with the windows W_I W_I, W_g W_g or W_g W_I. For a sky-subtracted
    tracer, D includes sky_subtraction_factor."""
    T, W1, W2 = {"intensity": (D**2, W_I, None), "n_gal": (1.0, W_g, None),
                 "cross": (D, W_g, W_I)}[tracer]
    return convolve_window(jnp.where(removed, 0.0, P_m * T), W1, W2)


def white_noise_through_window(W, a2):
    """Power on the rfft half grid of a noise that is white before the mask,
    with the power a2 (in each cell, broadcast to W's shape), after the mean
    of each slice along the line of sight is subtracted and the map is
    multiplied by the window W:

        N(k) = mean(W^2 a^2) - mean over the slices of
               [2 Re(tilde(W a^2) conj(tilde(W))) - mean_perp(a^2) |tilde(W)|^2](k_perp),

    tilde the 2D Fourier transform of a slice divided by its number of cells.
    For noise that is not smoothed, like the pixel noise. In float32."""
    W = jnp.asarray(W, jnp.float32)
    a2 = jnp.broadcast_to(jnp.asarray(a2, jnp.float32), jnp.shape(W))
    n_perp = W.shape[1] * W.shape[2]
    W_tilde = jnp.fft.rfft2(W) / n_perp  # each slice, on the k_perp half grid
    Wa2_tilde = jnp.fft.rfft2(W * a2) / n_perp
    a2_perp = jnp.mean(a2, axis=(1, 2))[:, None, None]
    correction = jnp.mean(2 * jnp.real(Wa2_tilde * jnp.conj(W_tilde)) - a2_perp * jnp.abs(W_tilde)**2, axis=0)
    return jnp.broadcast_to(jnp.mean(W**2 * a2) - correction, W_tilde.shape)


def intensity_shot_noise_per_slice(I_over_mean, rho_L, rho_L2):
    """Poisson noise power of the intensity map divided by its mean <I>, in
    each slice without the mask, in Mpc^3 for rho_L and rho_L2 (the first and
    second moments of the luminosity function, int L^m phi dL, of the
    galaxies in the map) in Mpc^-3 times a luminosity unit to the m.
    SIMPLE computes X(z)^2 rho_L2 / <I>^2, where I(z) = X(z) rho_L; this is
    the same as (I(z) / <I>)^2 rho_L2 / rho_L^2, which needs no line factor X.
    A slice without galaxies in the map (rho_L = rho_L2 = I = 0) gives 0, as
    in SIMPLE, not 0/0: rho_L = 0 is replaced by 1 in the denominator."""
    return I_over_mean**2 * rho_L2 / jnp.where(rho_L > 0, rho_L, 1.0)**2


def common_selection(selection_I, selection_g):
    """The selection of the galaxies that are in both the intensity and the
    galaxy map, None if no galaxy is in both (cross_shot_noise_per_slice)."""
    selections = {selection_I, selection_g}
    if selections == {"detected", "undetected"}:
        return None
    for selection in ("detected", "undetected"):
        if selection in selections:
            return selection
    return "all"


def intensity_noise(D, sky, removed, W, P_shot, a2_pixel):
    """The noise of the intensity on the rfft half grid, through the window
    (SIMPLE's get_intensity_noise). W is the mask without I(z) / <I>, P_shot the
    Poisson noise of each slice (intensity_shot_noise_per_slice), a2_pixel
    the pixel noise power (sigma / <I>)^2 V_cell in each cell, and sky the
    sky_subtraction_factor (None without sky subtraction). The Poisson noise
    is smoothed (D^2) and convolved with the window W sqrt(P_shot), which
    assumes that P_shot changes little within the LOS smoothing length. The
    pixel noise is not smoothed: white_noise_through_window, or with sky
    subtraction (1 - D_sky)^2 convolved with W sqrt(a2_pixel)."""
    sky_sq = 1.0 if sky is None else sky**2
    shot = convolve_window(jnp.where(removed, 0.0, D**2 * sky_sq), W * jnp.sqrt(P_shot)[:, None, None])
    if sky is None:
        return shot + white_noise_through_window(W, a2_pixel)
    a_pixel = jnp.sqrt(jnp.broadcast_to(a2_pixel, jnp.shape(W)))
    return shot + convolve_window(jnp.where(removed, 0.0, sky_sq), W * a_pixel)


def cross_noise(D, removed, W_g, W, c):
    """The Poisson noise of the cross power on the rfft half grid, through
    the windows (SIMPLE's get_cross_noise): D (times the sky_subtraction_factor with
    sky subtraction), 0 on the removed modes, convolved with the galaxy
    window W_g and the intensity mask W (without I(z) / <I>) times c, the
    cross noise of each slice: I(z) / <I> of the galaxies in both maps
    divided by the galaxy map's n_bar(z). The pixel noise does not correlate
    with the galaxies. As SIMPLE, this puts c on the intensity window; since
    only the intensity map is smoothed, the exact noise has c on the galaxy
    window (the Poisson noise of a galaxy at x correlates with the smoothed
    intensity at y as c(x) D(y - x)). The two are the same when the windows
    are the same in every slice, as in all current configs."""
    return convolve_window(jnp.where(removed, 0.0, D), W_g, W * c[:, None, None])


def galaxy_noise(removed, W_g, n_bar):
    """The Poisson noise of n_gal on the rfft half grid: mean(W_g^2 / n_bar),
    with n_bar the galaxy map's mean density in each slice, the same for every
    mode that is not removed (as SIMPLE's get_n_gal_model)."""
    return jnp.where(removed, 0.0, jnp.mean(W_g**2 / n_bar[:, None, None]))

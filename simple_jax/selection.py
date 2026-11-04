"""Selection by flux limit in JAX, as SIMPLE's apply_selection_function.

A galaxy with flux S is detected if S > S_lim, where the flux limit S_lim is

    a number          the same S_lim for every galaxy
    a function of z   S_lim(z) at the galaxy's cosmological redshift, from a
                      table interpolated linearly and constant beyond its ends
    a 3D mesh         S_lim[cell] in the galaxy's cell

or, with a 3D mesh and a selection-function table p(r), detected with
probability p(S / S_lim[cell]), interpolated linearly in the table, 0 below
and 1 above it. This is SIMPLE fb42ed3's apply_selection_function
(simple/simple.py) with min_flux, the table read in its __init__, and
get_fratio_by_position_use_indices and
apply_selection_function_by_position_use_indices (simple/tools.pyx). The
cell indices come from the catalog stage.

With limit_ngal instead, SIMPLE derives S_lim from a target density n_lim of
detected galaxies. With n(>L) = int_L^Lmax phi(L') dL' (n_above_table) and
the luminosity L_lim(n) at which n(>L_lim) = n (luminosity_limit),

    n_lim a number           a single S_lim, such that the mean over the
                             slice redshifts of n(>4 pi D_L(z)^2 S_lim) is
                             n_lim (flux_limit_for_mean_density)
    n_lim a function of z    S_lim(z) = L_lim(n_lim(z)) / (4 pi D_L(z)^2) on
                             a table of 100 redshifts
                             (flux_limit_table_for_density), interpolated
                             linearly with flux_limit_of_redshift.

This is the limit_ngal branch of the same function as of SIMPLE #22, which
made both exact: n(>L) from one fine running integral, and the root found
to rounding. Fluxes are in erg/s/cm^2, densities in Mpc^-3 and
luminosities in the luminosity function's unit (simple_jax.mean_intensity).
"""
import jax
import numpy as np

from simple_jax import cosmology, mean_intensity

jax.config.update("jax_enable_x64", True)  # float64 by default; meshes are made float32 explicitly
import jax.numpy as jnp  # noqa: E402


def detected(flux, S_lim):
    """True where flux > S_lim (strictly), for a number or one S_lim per galaxy."""
    return jnp.asarray(flux) > S_lim


def flux_limit_of_redshift(z, z_table, S_table):
    """S_lim at redshifts z, interpolated linearly in the table and constant
    beyond its ends, as SIMPLE's interp1d with fill_value = (first, last).
    z_table must be increasing (interp1d sorts it; jnp.interp does not).
    For a table from flux_limit_table_for_density, SIMPLE's interp1d raises
    an error beyond the ends instead. A NaN S_lim (a target out of range)
    silently leaves the galaxies undetected, since flux > NaN is False."""
    return jnp.interp(z, jnp.asarray(z_table), jnp.asarray(S_table))


def flux_limit_in_cell(S_lim_mesh, indices):
    """S_lim_mesh at each galaxy's cell; indices has shape (N_gal, 3), each
    within the mesh (the catalog stage wraps them into the box)."""
    i = jnp.asarray(indices)
    return jnp.asarray(S_lim_mesh)[i[:, 0], i[:, 1], i[:, 2]]


def detected_probabilistic(key, flux_ratio, r_table, p_table):
    """Detected with probability p(flux_ratio), p interpolated linearly in the
    table, 0 below it and 1 above it. r_table must be increasing. key is a
    jax.random key."""
    p = jnp.interp(flux_ratio, jnp.asarray(r_table), jnp.asarray(p_table), left=0.0, right=1.0)
    return jax.random.bernoulli(key, p)


N_L = 100001  # luminosities in SIMPLE's running integral of phi(L)

# Under jax.jit, lf must be closed over, not passed as an argument:
# n_above_table needs a concrete Lmin and Lmax.


def n_above_table(lf):
    """n(>L) = int_L^Lmax phi(L') dL' in Mpc^-3, as SIMPLE computes it: a
    running trapezoid integral of phi from Lmin on N_L luminosities spaced
    evenly in log L from Lmin to Lmax, subtracted from its total. Returns
    log L and n(>L) on that grid; in between, n(>L) is interpolated linearly
    in log L (relative error about 3e-8 for config 1's phi)."""
    L = jnp.logspace(np.log10(lf["Lmin"]), np.log10(lf["Lmax"]), N_L)
    phi = mean_intensity.luminosity_function(L, lf)
    running = jnp.append(0.0, jnp.cumsum((phi[1:] + phi[:-1]) / 2 * jnp.diff(L)))
    return jnp.log(L), running[-1] - running


def luminosity_limit(n_lim, lf):
    """The luminosity L_lim with n(>L_lim) = n_lim, for densities n_lim in
    Mpc^-3: the exact inverse of the interpolation of n_above_table. NaN for
    n_lim outside [0, n(>Lmin)] (SIMPLE raises a ValueError above n(>Lmin))."""
    log_L, n = n_above_table(lf)
    # n falls with L, jnp.interp needs it rising
    return jnp.exp(jnp.interp(n_lim, n[::-1], log_L[::-1], left=jnp.nan, right=jnp.nan))


def flux_limit_table_for_density(n_lim_of_z, z_mid, dz, lf, cosmo):
    """SIMPLE's flux-limit table for a target density n_lim_of_z(z) (a
    function of z, in Mpc^-3): S_lim = L_lim(n_lim(z)) / (4 pi D_L(z)^2) at
    100 redshifts from z_mid - dz - 0.01 to z_mid + dz + 0.1 (the box spans
    z_mid - dz to z_mid + dz). Returns the redshifts and S_lim, to be
    interpolated with flux_limit_of_redshift. For SIMPLE's limit_ngal table
    of z and n, n_lim_of_z is lambda z: jnp.interp(z, z_table, n_table)."""
    z = jnp.linspace(z_mid - dz - 0.01, z_mid + dz + 0.1, 100)
    D_L = cosmology.luminosity_distance(z, cosmo) * mean_intensity.MPC_CM
    return z, luminosity_limit(n_lim_of_z(z), lf) * lf["unit"] / (4 * np.pi * D_L**2)


def flux_limit_for_mean_density(n_lim, z_slices, lf, cosmo):
    """SIMPLE's single S_lim for a target density n_lim (Mpc^-3): the root of
    n_bar(S) = n_lim, where n_bar(S) is the mean over the slice redshifts
    z_slices of n(>4 pi D_L(z)^2 S) from n_above_table. n_bar falls with S,
    from n(>Lmin) for a limit below Lmin in every slice to 0 for one above
    Lmax in every slice, so the root is found by halving that range of log S
    100 times (SIMPLE uses brentq; both reach the root to rounding). NaN for
    n_lim outside [0, n(>Lmin)], where SIMPLE raises a ValueError above
    n(>Lmin). The bisection has no useful derivative with respect to n_lim."""
    log_L, n = n_above_table(lf)
    D_L = cosmology.luminosity_distance(z_slices, cosmo) * mean_intensity.MPC_CM
    log_L_per_S = jnp.log(4 * np.pi * D_L**2 / lf["unit"])  # log L_lim per slice for S = 1 erg/s/cm^2

    def halve(_, bounds):  # keep the half of [low, high] (in log S) that holds the root
        low, high = bounds
        mid = (low + high) / 2
        too_many = jnp.mean(jnp.interp(mid + log_L_per_S, log_L, n)) > n_lim  # S_lim is above mid
        return jnp.where(too_many, mid, low), jnp.where(too_many, high, mid)

    bounds = (log_L[0] - jnp.max(log_L_per_S), log_L[-1] - jnp.min(log_L_per_S))
    low, high = jax.lax.fori_loop(0, 100, halve, bounds)
    return jnp.where((n_lim >= 0) & (n_lim <= n[0]), jnp.exp((low + high) / 2), jnp.nan)

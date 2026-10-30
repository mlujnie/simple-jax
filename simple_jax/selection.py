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
detected galaxies. With n(>L) = int_L^Lmax phi(L') dL' and the luminosity
L_lim(n) at which n(>L_lim) = n (luminosity_limit),

    n_lim a number           a single S_lim, such that the mean over the
                             slice redshifts of n(>4 pi D_L(z)^2 S_lim) is
                             n_lim (flux_limit_for_mean_density)
    n_lim a function of z    S_lim(z) = L_lim(n_lim(z)) / (4 pi D_L(z)^2) on
                             a table of 100 redshifts
                             (flux_limit_table_for_density), interpolated
                             linearly with flux_limit_of_redshift.

This is the limit_ngal branch of the same function, with its integrals and
interpolations. Fluxes are in erg/s/cm^2, densities in Mpc^-3 and
luminosities in the luminosity function's unit (simple_jax.mean_intensity).
"""
import jax
import numpy as np

from simple_jax import cosmology, mean_intensity

jax.config.update("jax_enable_x64", True)  # float64 everywhere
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


def interpolation_Lmax(lf):
    """The upper end of SIMPLE's limit_ngal integrals: Lmax, or 1000 Lmin if
    Lmax is infinite (which luminosity_function_table, like SIMPLE's
    __init__, never leaves: it replaces Lmax = inf by 1e10 Lmin)."""
    return lf["Lmax"] if np.isfinite(lf["Lmax"]) else 1000 * lf["Lmin"]


# Under jax.jit, lf must be closed over, not passed as an argument:
# interpolation_Lmax needs a concrete Lmax.


def luminosity_limit(n_lim, lf):
    """The luminosity L_lim with n(>L_lim) = n_lim, for densities n_lim in
    Mpc^-3. As SIMPLE: on 1000 luminosities L_i spaced evenly in log L from
    Lmin to interpolation_Lmax, n(>L_i) is the trapezoid rule on L_i, ...,
    L_999, and L_lim is interpolated linearly in n(>L_i). NaN for n_lim
    outside [0, n(>Lmin)], where SIMPLE's interp1d raises an error."""
    L = jnp.logspace(np.log10(lf["Lmin"]), np.log10(interpolation_Lmax(lf)), 1000)
    phi = mean_intensity.luminosity_function(L, lf)
    trapezoids = (phi[1:] + phi[:-1]) / 2 * jnp.diff(L)  # one per interval
    n_above = jnp.append(jnp.cumsum(trapezoids[::-1])[::-1], 0.0)  # n(>L_i), 0 at the top
    # n_above falls with L, jnp.interp needs it rising
    return jnp.interp(n_lim, n_above[::-1], L[::-1], left=jnp.nan, right=jnp.nan)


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
    """SIMPLE's single S_lim for a target density n_lim (Mpc^-3) on average
    over the slice redshifts z_slices. A first guess
    S_0 = L_lim(n_lim) mean(D_L^-2) / (4 pi) sets 20 trial limits S from
    0.8 S_0 to 1.2 S_0. For each, n_bar(S) is the mean over z_slices of
    n(>4 pi D_L(z)^2 S), each by the trapezoid rule on 1000 luminosities
    spaced evenly in log L up to interpolation_Lmax. S_lim is interpolated
    linearly in n_bar(S); NaN if n_lim is outside the n_bar of the trial
    limits, where SIMPLE's interp1d raises an error."""
    D_L2 = (cosmology.luminosity_distance(z_slices, cosmo) * mean_intensity.MPC_CM) ** 2
    S_0 = luminosity_limit(n_lim, lf) * lf["unit"] / (4 * np.pi) * jnp.mean(1 / D_L2)
    S = jnp.linspace(0.8 * S_0, 1.2 * S_0, 20)
    L_low = 4 * np.pi * D_L2 * S[:, None] / lf["unit"]  # (trial limit, slice)
    L_high = jnp.full(L_low.shape, interpolation_Lmax(lf))
    n_bar = jnp.mean(mean_intensity.integral(L_low, L_high, 0, lf, n=1000), axis=1)
    # n_bar falls with S, jnp.interp needs it rising
    return jnp.interp(n_lim, n_bar[::-1], S[::-1], left=jnp.nan, right=jnp.nan)

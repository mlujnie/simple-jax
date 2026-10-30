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
cell indices come from the catalog stage. Fluxes are in erg/s/cm^2.
"""
import jax

jax.config.update("jax_enable_x64", True)  # float64 everywhere
import jax.numpy as jnp  # noqa: E402


def detected(flux, S_lim):
    """True where flux > S_lim (strictly), for a number or one S_lim per galaxy."""
    return jnp.asarray(flux) > S_lim


def flux_limit_of_redshift(z, z_table, S_table):
    """S_lim at redshifts z, interpolated linearly in the table and constant
    beyond its ends, as SIMPLE's interp1d with fill_value = (first, last).
    z_table must be increasing (interp1d sorts it; jnp.interp does not)."""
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

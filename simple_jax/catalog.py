"""The catalog stage in JAX: each galaxy's redshift, RSD position, flux and cell.

A copy of SIMPLE b7dbdf2's assign_redshift_along_axis, the RSD lines of
assign_redshift_along_axis and assign_single_redshift, assign_flux and
get_galaxy_indices (simple/simple.py, simple/tools.pyx), including SIMPLE's
interpolation tables, so that the results agree with SIMPLE's galaxy by
galaxy. A single redshift means calling rsd and flux with z = z_mid. x is the
line of sight (LOS), as SIMPLE's LOS = [1, 0, 0]; z_mid is the box's middle
redshift and L_x its length along x:

    dz      the half width with D(z_mid + dz) - D(z_mid - dz) = L_x, interpolated
            linearly over 1000 values of dz from 0 to z_mid
    z       z(D(z_mid - dz) + x), with z(D) interpolated linearly between n_x
            redshifts spaced evenly from z_mid - dz - 0.1 to z_mid + dz + 0.1,
            n_x = number of cells along x (exact z differs by up to 9e-6 for 64 cells)
    RSD     x + v_x (1 + z) / H(z) along x, and observed redshift (1 + z)(1 + v_x / c) - 1
    flux    L / (4 pi D_L(z)^2), with D_L interpolated linearly between 1000
            redshifts from the smallest to the largest z of the catalog
    cell    floor(x / cell length) in each axis, wrapped into the periodic box

Unlike SIMPLE's interp1d, which raises an error outside its tables,
jnp.interp clamps to the end values: a box longer than D(2 z_mid), or
positions beyond the 0.1 margin of the z(D) table, give wrong redshifts
without an error. Likewise, SIMPLE refuses NaN or infinite positions, while
cell_indices puts them in an arbitrary cell, so positions must be finite.

D and D_L come from simple_jax.cosmology. Positions are in Mpc/h, velocities
in km/s, luminosities in erg/s and fluxes in erg/s/cm^2.
"""
import astropy.units as u
import jax
import numpy as np

from simple_jax import cosmology

jax.config.update("jax_enable_x64", True)  # float64 everywhere
import jax.numpy as jnp  # noqa: E402

MPC_CM = u.Mpc.to(u.cm)  # one Mpc in cm


def redshift_along_los(x, z_mid, L_x, n_x, cosmo):
    """Redshift z of galaxies at LOS positions x (Mpc/h) in a box of length
    L_x (Mpc/h) and n_x cells along x around z_mid. Also returns dz."""
    h = cosmo["H0"] / 100
    # dz: invert D(z_mid + dz) - D(z_mid - dz) on a table of 1000 dz
    dzs = jnp.linspace(0.0, z_mid, 1000)
    D_width = (cosmology.comoving_distance(z_mid + dzs, cosmo)
               - cosmology.comoving_distance(z_mid - dzs, cosmo))
    dz = jnp.interp(L_x / h, D_width, dzs)
    # z(D) on a table of n_x redshifts, at the distance D_min + x, in Mpc
    zs = jnp.linspace(z_mid - dz - 0.1, z_mid + dz + 0.1, n_x)
    D_min = cosmology.comoving_distance(z_mid - dz, cosmo)
    return jnp.interp(D_min + x / h, cosmology.comoving_distance(zs, cosmo), zs), dz


def rsd(x, v_x, z, cosmo):
    """RSD position along x (Mpc/h) and observed redshift of galaxies at x
    (Mpc/h) and redshift z, moving with v_x (km/s) along the LOS."""
    H = cosmology.hubble(z, cosmo) / (cosmo["H0"] / 100)  # km/s/(Mpc/h)
    return x + v_x * (1 + z) / H, (1 + z) * (1 + v_x / cosmology.C_KMS) - 1


def flux(L, z, cosmo):
    """Flux L / (4 pi D_L(z)^2) in erg/s/cm^2 of luminosities L (erg/s) at redshifts z."""
    zs = jnp.linspace(jnp.min(z), jnp.max(z), 1000)
    D_L = jnp.interp(z, zs, cosmology.luminosity_distance(zs, cosmo)) * MPC_CM
    return L / (4 * np.pi * D_L**2)


def cell_indices(position, N_mesh, box_size):
    """Index of the cell of each position (N, 3) in Mpc/h, wrapped into the box."""
    cell = jnp.asarray(box_size) / jnp.asarray(N_mesh)
    return jnp.floor(position / cell).astype(int) % jnp.asarray(N_mesh)

"""Painting the galaxies onto the mesh in JAX, as SIMPLE's paint_intensity_mesh,
paint_galaxy_mesh and catalog_to_mesh_cython_use_indices (simple/simple.py,
simple/tools.pyx). The weights are computed in float64 and
painted in float32 (paint).

Each galaxy adds a weight to the cell it lies in (nearest grid point, NGP),
with the cell indices from simple_jax.catalog.cell_indices. A galaxy with
luminosity L at redshift z, in a cell of comoving volume V_cell, has the weight

    n_gal     1 / V_cell                                    in (h/Mpc)^3, V_cell in (Mpc/h)^3
    I_lambda  c L / (4 pi lambda_rest H(z) V_cell (1 + z)^2)   in erg/s/cm^2/arcsec^2/AA
    I_nu      c L / (4 pi nu_rest H(z) V_cell)                 in erg/s/cm^2/arcsec^2/Hz
    T_b       c^2 (1 + z)^2 I_nu / (2 k_B nu_rest^2)           in uK

In the intensities V_cell is in Mpc^3, without h, since H(z) is in km/s/Mpc
(cell_volume; the mock keeps both volumes, V_cell and V_cell_Mpc3).
I_lambda and I_nu are per arcsec^2; T_b is the Rayleigh-Jeans brightness
temperature of I_nu (per sr) at the observed frequency nu_rest / (1 + z). For
T_b with a line given by its wavelength, SIMPLE uses nu_rest = c / lambda_rest.
The galaxy selection (all, detected or undetected) is a weight of 1 or 0 per
galaxy, so the intensity mesh is paint(indices, selected * I, N_mesh) and the
galaxy mesh is paint(indices, selected / V_cell, N_mesh).

SIMPLE adds the weights in float64 and casts the mesh to float32 (make_map);
here they are added in float32. Not translated here: the
smoothing (simple_jax.smoothing), the division by the mean intensity, and
painting from positions (catalog_to_mesh_cython), which equals
cell_indices followed by paint. Unlike SIMPLE, paint does not check the
indices: JAX drops indices beyond the mesh and wraps negative ones.

Positions and box sizes are in Mpc/h, luminosities in erg/s, lambda_rest in
Angstrom and nu_rest in Hz. H(z) comes from simple_jax.cosmology.
"""
import astropy.constants as const
import astropy.units as u
import jax
import numpy as np

from simple_jax import cosmology
from simple_jax.catalog import MPC_CM  # one Mpc in cm

jax.config.update("jax_enable_x64", True)  # float64 by default; meshes are made float32 explicitly
import jax.numpy as jnp  # noqa: E402

C_CMS = const.c.cgs.value                 # speed of light in cm/s
K_B = const.k_B.cgs.value                 # Boltzmann constant in erg/K
SR_PER_ARCSEC2 = u.arcsec.to(u.rad) ** 2  # one arcsec^2 in sr


def paint(indices, weights, N_mesh):
    """Mesh of shape N_mesh (a tuple of ints) in which each galaxy adds its
    weight to its cell, given by its indices (N, 3). The mesh is float32: the
    weights are rounded to float32 and added in float32."""
    i, j, k = jnp.asarray(indices).T
    return jnp.zeros(tuple(N_mesh), jnp.float32).at[i, j, k].add(jnp.asarray(weights, jnp.float32))


def cell_volume(N_mesh, box_size, h):
    """Comoving volume of one cell in Mpc^3, for a box of box_size (Mpc/h)."""
    return jnp.prod(jnp.asarray(box_size) / h / jnp.asarray(N_mesh))


def intensity_lambda(L, z, lambda_rest, V_cell, cosmo):
    """I_lambda in erg/s/cm^2/arcsec^2/AA of galaxies with luminosity L
    (erg/s) at redshift z, for a line at lambda_rest (AA)."""
    H = cosmology.hubble(z, cosmo)  # km/s/Mpc
    I = cosmology.C_KMS * L / (4 * np.pi * lambda_rest * H * V_cell * (1 + z)**2)  # erg/s/AA/Mpc^2/sr
    return I / MPC_CM**2 * SR_PER_ARCSEC2


def intensity_nu(L, z, nu_rest, V_cell, cosmo):
    """I_nu in erg/s/cm^2/arcsec^2/Hz of galaxies with luminosity L (erg/s)
    at redshift z, for a line at nu_rest (Hz)."""
    H = cosmology.hubble(z, cosmo)  # km/s/Mpc
    I = cosmology.C_KMS * L / (4 * np.pi * nu_rest * H * V_cell)  # erg/s/Hz/Mpc^2/sr
    return I / MPC_CM**2 * SR_PER_ARCSEC2


def brightness_temperature(L, z, nu_rest, V_cell, cosmo):
    """Brightness temperature T_b in uK of galaxies with luminosity L (erg/s)
    at redshift z, for a line at nu_rest (Hz)."""
    I_nu = intensity_nu(L, z, nu_rest, V_cell, cosmo) / SR_PER_ARCSEC2  # erg/s/cm^2/Hz/sr
    return C_CMS**2 * (1 + z)**2 * I_nu / (2 * K_B * nu_rest**2) * 1e6

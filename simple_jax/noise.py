"""The pixel noise cube in JAX, as SIMPLE's get_intensity_noise_cube.

A copy of SIMPLE fb42ed3's get_intensity_noise_cube and redshift_mesh_axis
(simple/simple.py; unchanged in SIMPLE cda6b27, except that redshift_mesh_axis
there gives every slice z_mid in single-redshift mode: then pass
z = z_mid * jnp.ones(n_x) instead of slice_redshifts). The noise n(x) is Gaussian with mean 0 and standard
deviation sigma(x) in each cell, independent from cell to cell. SIMPLE adds
n / I_mean to the intensity map divided by its mean I_mean, so here both the
noise and sigma are in units of I_mean. sigma is

    None        no noise: the cube is 0
    a number    the same sigma in every cell
    a function  sigma(z) at the redshift z of each slice's centre along the
                line of sight x (slice_redshifts), the same in all cells of a slice
    an array    sigma of each cell, of shape N_mesh

SIMPLE also reads sigma(z) from an ECSV table and interpolates it linearly,
constant beyond the table's ends; here that is the function
lambda z: jnp.interp(z, z_table, sigma_table / I_mean), with z_table
increasing (jnp.interp does not sort it, unlike interp1d).

The random numbers come from jax.random with the key
fold_in(key(seed), NOISE_STAGE), so a seed gives the same cube on every run
with the same JAX version and platform. SIMPLE draws from dask's global
generator seeded with seed_lognormal, so the two agree only in distribution.
"""
import jax

from simple_jax import catalog, cosmology
from simple_jax.catalog import NOISE_STAGE  # one key per random step

jax.config.update("jax_enable_x64", True)  # float64 by default; meshes are made float32 explicitly
import jax.numpy as jnp  # noqa: E402


def slice_redshifts(z_mid, L_x, n_x, cosmo):
    """Redshift of the centre of each of the n_x slices along x in a box of
    length L_x (Mpc/h) around z_mid, as SIMPLE's redshift_mesh_axis: z at the
    comoving distance D(z_mid - dz) + (i + 1/2) L_x / n_x, with SIMPLE's dz.
    SIMPLE inverts D(z) with astropy's z_at_value (to about 1e-8 in z); here
    D(z) is interpolated linearly between 10^4 redshifts over the box."""
    _, dz = catalog.redshift_along_los(0.0, z_mid, L_x, n_x, cosmo)  # SIMPLE's dz
    h = cosmo["H0"] / 100
    D = cosmology.comoving_distance(z_mid - dz, cosmo) + (jnp.arange(n_x) + 0.5) * L_x / n_x / h  # Mpc
    zs = jnp.linspace(z_mid - dz, z_mid + dz, 10000)
    return jnp.interp(D, cosmology.comoving_distance(zs, cosmo), zs)


def sigma_mesh(sigma, N_mesh, z=None):
    """sigma (None, a number, a function of z or an N_mesh array, see the
    module docstring) as an array that broadcasts to N_mesh; z are the slice
    redshifts (slice_redshifts), needed only for a function."""
    if sigma is None:
        return jnp.zeros(())
    if callable(sigma):
        return jnp.asarray(sigma(z))[:, None, None]  # one sigma per slice along x
    sigma = jnp.asarray(sigma)
    if sigma.size > 1 and sigma.shape != tuple(N_mesh):
        raise ValueError(f"sigma has shape {sigma.shape}, not N_mesh = {tuple(N_mesh)}")
    return sigma


def noise_cube(seed, sigma, N_mesh, z=None):
    """The noise cube, in units of I_mean: standard normal numbers times sigma,
    in float32 (sigma rounded to float32). A float32 normal number lies
    between about -5.42 and 5.22 (see simple_jax.lognormal_field)."""
    key = jax.random.fold_in(jax.random.key(seed), NOISE_STAGE)
    sigma = jnp.asarray(sigma_mesh(sigma, N_mesh, z), jnp.float32)
    return jax.random.normal(key, tuple(N_mesh), jnp.float32) * sigma

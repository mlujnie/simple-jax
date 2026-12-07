"""The catalog stage in JAX: each galaxy's redshift, RSD position,
luminosity, flux and cell.

A copy of SIMPLE's assign_redshift_along_axis, the RSD lines of
assign_redshift_along_axis and assign_single_redshift, assign_luminosity,
assign_flux and get_galaxy_indices (simple/simple.py, simple/tools.pyx),
including SIMPLE's interpolation tables for dz and D_L, so that the results
agree with SIMPLE's galaxy by galaxy up to the error of SIMPLE's z(D) table
(see z below). A single redshift means calling rsd and flux
with z = z_mid. x is the line of sight (LOS), as SIMPLE's LOS = [1, 0, 0];
z_mid is the box's middle redshift and L_x its length along x:

    dz      the half width with D(z_mid + dz) - D(z_mid - dz) = L_x, interpolated
            linearly over 1000 values of dz from 0 to z_mid
    z       the redshift at the distance D(z_mid - dz) + x, from the inverse
            of the D(z) spline (cosmology.redshift_at_distance). Not SIMPLE's
            table: SIMPLE interpolates z(D) linearly between n_x redshifts
            spaced evenly from z_mid - dz - 0.1 to z_mid + dz + 0.1, n_x =
            number of cells along x, which is off by up to 8.7e-6 for 64
            cells over 512 Mpc/h at z_mid = 2.2245 and by more for fewer cells
            (docs/differences_from_simple.md, entry 19)
    RSD     x + v_x (1 + z) / H(z) along x, and observed redshift (1 + z)(1 + v_x / c) - 1
    flux    L / (4 pi D_L(z)^2), with D_L interpolated linearly between 1000
            redshifts from the smallest to the largest z of the catalog
    cell    floor(x / cell length) in each axis, wrapped into the periodic box
    L       drawn from dn/dlog10 L as SIMPLE's assign_luminosity: one cell out of
            10^4 cells of equal width in log10 L from Lmin to Lmax (10^10 Lmin
            if Lmax is infinite), with probability proportional to dn/dlog10 L
            at its centre, then a uniform offset within the cell

Unlike SIMPLE's interp1d, which raises an error outside its tables,
jnp.interp clamps to the end values: a box longer than D(2 z_mid) gives
wrong redshifts without an error from the functions of this module, and a
distance outside the cosmology tables gives the redshift NaN. Such a box
would reach z <= 0: IntensityMock.__init__ raises for it, unless
single_redshift is set, and IntensityMock.redshifts raises for it when
asked for the redshifts along the line of sight
(IntensityMock.check_box_length). Likewise, SIMPLE
refuses NaN or infinite positions, while cell_indices puts them in an
arbitrary cell, so positions must be finite.

D and D_L come from simple_jax.cosmology. The random numbers come from
jax.random, so a seed gives the same luminosities on every run with the same
JAX version and platform, but not SIMPLE's (which uses numpy's generator).
Across JAX versions only the distribution is kept (JAX's "API compatibility"
page, section "Numerics and randomness"; jax 0.5.0 changed the values).
Positions are in Mpc/h, velocities in km/s, luminosities in erg/s and fluxes
in erg/s/cm^2.
"""
import astropy.units as u
import jax
import numpy as np
from scipy.interpolate import interp1d

from simple_jax import cosmology

jax.config.update("jax_enable_x64", True)  # float64 by default; meshes are made float32 explicitly
import jax.numpy as jnp  # noqa: E402

MPC_CM = u.Mpc.to(u.cm)  # one Mpc in cm
# Each random step of a mock takes its own key, stage_key(seed, stage), so
# that adding a step never changes the numbers of another. Never renumber.
# All stage numbers are kept here, so that they stay distinct.
# With philox4x32, fold_in(K, d) equals split(K)[d], and the first draw with K
# is made from the same block of four 32-bit words as the key data of
# fold_in(K, 0) (with JAX 0.12.0.1 the first 64-bit draw equals that key
# data; since JAX 0.12.1 it is another combination of the four words): so a
# key is either drawn with or split/folded, never both.
LUMINOSITY_STAGE = 1
GAUSSIAN_MODES_STAGE = 2  # simple_jax.lognormal_field
NOISE_STAGE = 3  # simple_jax.noise
COUNTS_STAGE = 4  # simple_jax.lognormal_catalog
POSITIONS_STAGE = 5  # simple_jax.lognormal_catalog
SELECTION_STAGE = 6  # simple_jax.mock, the detection probability
SHOT_NOISE_STAGE = 7  # simple_jax.model, the random catalogs of model_shot_noise


def stage_key(seed, stage):
    """The key of one random step of the mock with seed_lognormal = seed:
    fold_in(key(seed), stage). The keys use JAX's philox4x32 generator,
    Philox4x32-10 of Salmon et al. 2011 (SC11, doi:10.1145/2063384.2063405),
    which passes TestU01's BigCrush. Compared with JAX's default,
    threefry2x32, it made jax.jit(simulate) 27-31 % faster per mock on a
    CPU (docs/port_notes.md). Philox4x32 has a 64-bit key, so the keys of
    different seeds and stages are unlikely to collide (probability about
    n^2 / 2^65 for n keys; test_lognormal_catalog.test_seeds finds the
    7 x 10^5 keys of seeds 0-99,999 distinct)."""
    return jax.random.fold_in(jax.random.key(seed, impl="philox4x32"), stage)


def padded_size(N):
    """The number of rows that the arrays of N galaxies get before JAX works
    on them: N rounded up to a multiple of 2^(k - 4), where 2^k <= N < 2^(k + 1).
    JAX compiles each operation again for every new array shape, and N
    changes with the seed; after rounding, all N in a range of width
    2^(k - 4) share one shape (16 shapes for the N above 2^k up to
    2^(k + 1)), at the cost of fewer than N / 16 extra rows."""
    step = 2 ** max(int(N).bit_length() - 5, 0)  # 2^(k - 4), and 1 for N < 32
    return -(-N // step) * step  # N rounded up to a multiple of step


def redshift_along_los(x, z_mid, L_x, cosmo):
    """Redshift z of galaxies at LOS positions x (Mpc/h) in a box of length
    L_x (Mpc/h) around z_mid. Also returns dz."""
    h = cosmo["H0"] / 100
    # dz: invert D(z_mid + dz) - D(z_mid - dz) on a table of 1000 dz
    dzs = jnp.linspace(0.0, z_mid, 1000)
    D_width = (cosmology.comoving_distance(z_mid + dzs, cosmo)
               - cosmology.comoving_distance(z_mid - dzs, cosmo))
    dz = jnp.interp(L_x / h, D_width, dzs)
    # z at the distance D_min + x, in Mpc (SIMPLE interpolates z(D) linearly
    # between N_mesh[0] redshifts instead; docs/differences_from_simple.md, entry 19)
    D_min = cosmology.comoving_distance(z_mid - dz, cosmo)
    return cosmology.redshift_at_distance(D_min + x / h, cosmo), dz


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


def luminosity_cells(L_table, phi_table, Lmin, Lmax, n_cells=10000):
    """SIMPLE's cells for the luminosity draw, in numpy: their centres in
    log10 L, their probabilities and their width in log10 L. phi = dn/dL is
    interpolated linearly in log L and log phi and extrapolated, as SIMPLE
    does, and dn/dlog10 L = ln(10) L phi. L_table, Lmin and Lmax are in the
    same unit, and draw_luminosity returns L in that unit (phi in any unit)."""
    log_Lmax = np.log10(Lmax if np.isfinite(Lmax) else 1e10 * Lmin)
    width = (log_Lmax - np.log10(Lmin)) / n_cells
    centres = np.log10(Lmin) + (np.arange(n_cells) + 0.5) * width
    keep = phi_table > 0
    log_phi = interp1d(np.log10(L_table[keep]), np.log10(phi_table[keep]), fill_value="extrapolate")
    probability = np.log(10) * 10 ** (centres + log_phi(centres))  # > 0, so no clip
    return centres, probability / probability.sum(), width


def draw_luminosity(key, n_gal, centres, probability, width):
    """n_gal luminosities: a cell drawn with its probability, plus a uniform
    offset within the cell, in log10 L (cells from luminosity_cells). key is
    a jax.random key; a mock passes stage_key(seed, LUMINOSITY_STAGE)."""
    key_cell, key_offset = jax.random.split(key)
    log_L = jax.random.choice(key_cell, jnp.asarray(centres), (n_gal,), p=jnp.asarray(probability))
    log_L = log_L + jax.random.uniform(key_offset, (n_gal,), minval=-width / 2, maxval=width / 2)
    return 10**log_L

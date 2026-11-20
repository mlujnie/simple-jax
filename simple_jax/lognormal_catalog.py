"""The galaxy catalog of lognormal_galaxies, in JAX: Poisson counts per cell,
positions within the cells, and the output arrays; generate() runs the whole
generator (simple_jax.gaussian_power, lognormal_field, then this module).
draw() is the part that depends on the seed, as a pure function of the seed
on arrays of a fixed number of rows (catalog_rows), so that JAX can jit it
and vmap it over seeds; grids() computes its other inputs once.

A copy of stages 6 and 7 of gen_Poisson_mock_LogNormal.cpp (branch
intensity-mapping; Agrawal et al. 2017, JCAP 10, 003), L620-802, with
output_gal = 1 as SIMPLE runs it. On the grid of simple_jax.lognormal_field,
with cubic cells of side D and N_cells cells:

counts      N(x) ~ Poisson(nbar (1 + delta_g(x))) in each cell, independently,
            with nbar = N_gal / N_cells, so the total is close to, not
            exactly, N_gal (drawn by inversion of the Poisson CDF, or by
            jax.random.poisson if a cell's mean is LAM_SPLIT or more)
positions   each galaxy at (i + u) D, with i the cell's index along each axis
            and u uniform in [0, 1), independently for the three axes
order       galaxies cell by cell, the cells in C order (the last axis
            fastest), as the C++ loop
velocity    each galaxy gets the velocity of its cell (no interpolation)
output      positions and velocities rounded to float32, as the C++ stores
            them; write() gives the C++ binary file

The C++ code computes i D + u D in float64 and stores it as float32, which can
round up to (i + 1) D, the lower edge of the next cell, or to the box length
D n at the far edge. The same happens here, on purpose.

Seeds. SIMPLE draws three seeds from seed_lognormal with Python's random
module (random.seed(seed_lognormal), then random.randint(1, 100000) three
times; simple/simple.py, run_lognormal_simulation_cpp): seed for the Gaussian
modes, Pseed for the positions and useed for the counts, each starting an
mt19937 stream. With only 10^5 values, two seed_lognormal values can share a
mode seed and so the density field. Here every random
step takes the key stage_key(seed_lognormal, stage) (philox4x32), with the stage numbers
of simple_jax.catalog, so no seeds are drawn in between. The random numbers
differ from the C++ streams; only their distribution is the same.

Lengths are in Mpc/h and velocities in km/s.
"""
import functools

import jax
import numpy as np

from simple_jax import gaussian_power, lognormal_field as lf
# the stages (one key per random step) and the padded number of rows
from simple_jax.catalog import COUNTS_STAGE, POSITIONS_STAGE, padded_size, stage_key

jax.config.update("jax_enable_x64", True)  # float64 by default; meshes are made float32 explicitly
import jax.numpy as jnp  # noqa: E402


# One sampler for the whole grid: inversion of the Poisson CDF if every cell's
# mean is below LAM_SPLIT, else jax.random.poisson. jax.random.poisson (jax
# 0.12) runs two loops over every cell (Knuth's multiplication method and
# Hormann's transformed rejection), each drawing new random numbers for all
# cells until the slowest cell is done, so its time hardly depends on the
# means. The inversion draws one uniform per cell, and its time grows with the
# largest mean in the grid. jax.random.poisson becomes faster above a largest
# mean of about 250-300 at 128^3 and above 700 at 64^3 and 256^3 (CPU,
# 4 cores, float64, median of 3 calls after compilation; not measured on a
# GPU; docs/port_notes.md). The float64 inversion cannot go much higher
# (exp(-lam) underflows near lam = 745), so the split is at 500.
LAM_SPLIT = 500.0
BLOCK = 16  # terms of the CDF added per pass over the grid
K_MAX = 704  # largest count of the inversion: P(N >= 704) < 2^-53 for a mean below 500


@jax.jit
def counts(key, delta_g, N_gal):
    """Number of galaxies in each cell, Poisson with mean nbar (1 + delta_g),
    nbar = N_gal / number of cells (C++ L684-719, gsl_ran_poisson)."""
    # the means in float64 although delta_g is float32: the float64 CDF of the
    # inversion is exact to 3.3e-15, while in float32 exp(-lam)
    # underflows above lam = 87 and F has only 6e-8 relative precision
    lam = N_gal / delta_g.size * (1 + delta_g.astype(jnp.float64))
    small = jnp.max(lam) < LAM_SPLIT  # inversion if True, else jax.random.poisson
    # Each sampler runs in a while_loop whose condition is False for a grid
    # that does not use it, so it runs zero times there. Why not lax.cond:
    # under jax.vmap (draw for many seeds) `small` differs between the seeds,
    # and vmap turns lax.cond into running both samplers on every grid (2.2 s
    # instead of 0.46 s per field at 128^3, CPU). A vmapped while_loop runs
    # while any grid of the batch needs it, so jax.random.poisson runs only in
    # a batch with a grid of max lam >= LAM_SPLIT. The optimization_barrier
    # ties lam to the loop's state: without it, XLA would compute
    # jax.random.poisson(key, lam), which does not change in the loop, once
    # before the loop, on every grid.
    def poisson(state):
        lam_in_loop = jax.lax.optimization_barrier((state[1], lam))[1]
        return False, jax.random.poisson(threefry_key(key), lam_in_loop)

    N_inversion = poisson_inversion(key, lam, small)
    N_poisson = jax.lax.while_loop(lambda state: state[0], poisson, (~small, jnp.zeros(lam.shape, int)))[1]
    return jnp.where(small, N_inversion, N_poisson)


def threefry_key(key):
    """A threefry2x32 key made of two random 32-bit words drawn with key, for
    jax.random.poisson, which accepts no other generator (jax 0.12). The
    inversion draws its uniforms with key itself; that is fine, as a grid
    keeps the counts of only one of the two samplers."""
    return jax.random.wrap_key_data(jax.random.bits(key, (2,), jnp.uint32), impl="threefry2x32")


def poisson_inversion(key, lam, run=True):
    """Poisson counts with means lam (all below LAM_SPLIT) by inversion of the
    CDF F with sequential search (Devroye 1986, Sec. X.3.3, p. 505): with one
    uniform u in [0, 1) per cell, the count is the smallest n with F(n) > u,
    i.e. the number of n >= 0 with F(n) <= u. F is summed from
    p(0) = exp(-lam), p(n) = p(n - 1) lam / n, BLOCK terms per pass, until
    F > u in every cell (or K_MAX terms, see K_MAX). With run False it
    adds no terms (see counts)."""
    u = jax.random.uniform(key, lam.shape)  # float64

    def add_terms(state):  # BLOCK more terms n = k, ..., k + BLOCK - 1
        k, p, F, N = state  # p = p(k), F = F(k), N = number of n < k with F(n) <= u
        for j in range(BLOCK):
            N = N + (F <= u)
            p = p * lam / (k + j + 1)  # p(k + j + 1)
            F = F + p
        return k + BLOCK, p, F, N

    def not_done(state):
        return run & (state[0] < K_MAX) & jnp.any(state[2] <= u)

    p0 = jnp.exp(-lam)
    return jax.lax.while_loop(not_done, add_terms, (0, p0, p0, jnp.zeros(lam.shape, int)))[3]


def positions(key, N_cell, cell):
    """Positions (N, 3) in float32, uniform within each galaxy's cell of side
    cell, cell by cell in C order (C++ L704-740), and the flat index of each
    galaxy's cell, as numpy arrays. N_cell is the number of galaxies per cell
    (counts). JAX makes padded_size(N) rows, so that it compiles once for
    many N, and numpy keeps the first N."""
    N = int(N_cell.sum())
    x, flat = padded_positions(key, N_cell, cell, padded_size(N))
    return np.asarray(x)[:N], np.asarray(flat)[:N]


@functools.partial(jax.jit, static_argnames="size")
def padded_positions(key, N_cell, cell, size):
    """positions() with size >= N rows, as JAX arrays. A jitted function needs
    array sizes that are known before it runs, and N is random, so the rows
    after the first N (in the last cell of the grid) are cut off by the caller
    (positions, galaxies, from_tables) or given zero weight (mock.simulate).
    With philox4x32 keys (catalog.stage_key) the first N rows are the same
    for any size (test_generator.py)."""
    flat = jnp.repeat(jnp.arange(N_cell.size), N_cell.ravel(), total_repeat_length=size)
    i = jnp.stack(jnp.unravel_index(flat, N_cell.shape), axis=1)  # (size, 3) cell indices
    u = jax.random.uniform(key, (size, 3))  # in [0, 1), as gsl_rng_uniform
    return (i * cell + u * cell).astype(jnp.float32), flat  # float64 sum, then float32 as the C++


def catalog_rows(N_gal):
    """The number of rows of the padded catalog for N_gal expected galaxies:
    room for N_gal + 1 % + 10 sqrt(N_gal) galaxies, rounded up by
    catalog.padded_size. The number of galaxies N is Poisson with mean
    N_gal (1 + mean of delta_g), so it scatters by sqrt(N_gal) and by N_gal
    times the scatter of the mean of delta_g, which is 6e-4 (largest 1.5e-3
    in 20 seeds) on the 64^3 to 256^3 grids of the validation box (512 Mpc/h,
    b = 1.5; measured, not derived). In other setups it can be
    much larger: with 5 times rsd_full's P_lin, b = 2, a 200 Mpc/h box and
    64^3 cells, N was above the rows in 4 of 20 seeds (up to 11 % above
    N_gal). So these rows are only a first guess: if N is
    larger, galaxies, from_tables and mock.run_batch draw again with
    padded_size(N) rows, and mock.simulate raises an error op by op and
    gives NaN compiled."""
    return padded_size(int(1.01 * N_gal + 10 * np.sqrt(N_gal)) + 1)


def padded_galaxies(seed, delta_g, velocity, N_gal, cell, rows):
    """The catalog for seed_lognormal = seed, as JAX arrays of a fixed number
    of rows, so that it can be jitted and vmapped over the seed: positions
    (rows, 3) and velocities (rows, 3), float32, of which the first N are the
    galaxies (the rest lie in the last cell, see padded_positions), and N.
    From the galaxy density delta_g and the velocity grid of shape
    delta_g.shape + (3,) in km/s. Galaxies beyond `rows` are dropped, so N
    must be checked against rows (catalog_rows gives enough rows)."""
    N_cell = counts(stage_key(seed, COUNTS_STAGE), delta_g, N_gal)
    x, flat = padded_positions(stage_key(seed, POSITIONS_STAGE), N_cell, cell, rows)
    v = jnp.asarray(velocity, jnp.float32).reshape(-1, 3)[flat]  # each galaxy gets its cell's velocity
    return x, v, jnp.sum(N_cell)


def galaxies(seed, delta_g, velocity, N_gal, cell):
    """padded_galaxies with catalog_rows(N_gal) rows, cut to the N galaxies:
    positions (N, 3) and velocities (N, 3), float32 numpy arrays. The first
    N rows of padded_positions do not depend on the number of rows."""
    x, v, N = padded_galaxies(seed, delta_g, velocity, N_gal, cell, catalog_rows(N_gal))
    if N > len(x):  # rare (see catalog_rows): again with rows for all N, the same first rows
        x, v, N = padded_galaxies(seed, delta_g, velocity, N_gal, cell, padded_size(int(N)))
    return np.asarray(x)[:N], np.asarray(v)[:N]


def write(filename, box, x, v):
    """The C++ binary catalog (L787-802): the box lengths D n_i (3 float64),
    the number of galaxies N (uint64), then N rows of x, y, z, v_x, v_y, v_z
    (float32), native byte order. SIMPLE reads it with transform_bin_to_h5."""
    with open(filename, "wb") as f:
        f.write(np.asarray(box, np.float64).tobytes())
        f.write(np.uint64(len(x)).tobytes())
        f.write(np.hstack([x, v]).astype(np.float32).tobytes())


def read(filename):
    """The box lengths (3,), positions (N, 3) and velocities (N, 3) of a C++
    binary catalog (the format of write), as SIMPLE's transform_bin_to_h5 reads it."""
    box = np.fromfile(filename, dtype=np.float64, count=3)
    N = int(np.fromfile(filename, dtype=np.uint64, count=1, offset=24)[0])  # after 3 float64
    rows = np.fromfile(filename, dtype=np.float32, count=6 * N, offset=32).reshape(N, 6)
    return box, rows[:, :3], rows[:, 3:]


def generate(k_in, P_in, bias, lengths, nmax, N_gal, seed, f_table=None, aH=None):
    """The whole JAX generator, the steps SIMPLE runs lognormal_galaxies for:
    from the input P(k) table (k_in in h/Mpc, P_in in (Mpc/h)^3), the bias,
    the box lengths (Mpc/h), the largest number of cells along an axis, the
    expected number of galaxies and seed_lognormal, to the catalog. The
    velocities need the growth rate table f_table = (k, f) and aH in
    km/s/(Mpc/h); without f_table they are 0 (SIMPLE uses them only with RSD).
    Returns the box (D n_i, Mpc/h), positions (N, 3) in Mpc/h and velocities
    (N, 3) in km/s, both float32, and the galaxies' Gaussian P_G table (k_G, P_G)."""
    # the Gaussian P(k) of the galaxies and the matter (the tables lognormal_galaxies writes)
    tables = gaussian_power.gaussian_power_tables(k_in, P_in, bias)
    shape, box = lf.grid(lengths, nmax)  # the C++ code's grid
    box, x, v, _ = from_tables(tables, shape, box, N_gal, seed, f_table, aH)
    return box, x, v, tables[1]


def from_tables(tables, shape, box, N_gal, seed, f_table=None, aH=None):
    """generate() from the tables of gaussian_power.gaussian_power_tables
    ((r, xi), the galaxies' (k, P_G) and the matter's (k, P_G)), on a grid of
    `shape` cubic cells in the box `box` (Mpc/h): a mock's mesh, or
    lognormal_field.grid(lengths, nmax). Returns the
    box, positions and velocities as generate(), and the grids that
    lognormal_galaxies can write (output_matter, output_velocity): the
    lognormal matter density delta_m, from which the velocities are made
    (None without f_table), and the velocity field, shape (n_0, n_1, n_2, 3)
    in km/s."""
    shape, box, inputs = grids(tables, shape, box, f_table, aH)
    x, v, N, fields = draw(seed, shape, box, inputs, N_gal, catalog_rows(N_gal))
    if N > len(x):  # rare (see catalog_rows): again with rows for all N, the same first rows
        x, v, N, fields = draw(seed, shape, box, inputs, N_gal, padded_size(int(N)))
    return box, np.asarray(x)[:N], np.asarray(v)[:N], fields


def grids(tables, shape, box, f_table=None, aH=None):
    """The generator's inputs that do not depend on the seed, computed once
    in numpy, for a grid of `shape` cubic cells in the box `box` (Mpc/h):
    the shape as a tuple, the box as an array, and a dictionary of P_G of
    the galaxies and of the matter on the rfft half grid and the velocity
    factor (None without f_table; the velocities are then 0)."""
    _, (k_g, P_g), (k_m, P_m) = tables
    shape, box = tuple(int(n) for n in shape), np.asarray(box, dtype=float)
    factor = None if f_table is None else lf.velocity_factor(*f_table, aH, shape, box)
    return shape, box, {"P_g": lf.power_on_grid(k_g, P_g, shape, box),
                        "P_m": lf.power_on_grid(k_m, P_m, shape, box), "velocity_factor": factor}


def draw(seed, shape, box, inputs, N_gal, rows):
    """The whole generator for seed_lognormal = seed, from the inputs of
    grids(), as a pure function of the seed (it can be jitted and vmapped
    over the seed): positions and velocities (rows, 3) and the number of
    galaxies N as padded_galaxies, and the grids {"matter": delta_m (None
    without velocities), "velocity": the velocity field}."""
    modes_g, modes_m = lf.gaussian_modes(seed, shape, box, inputs["P_g"], inputs["P_m"])
    delta_g = lf.lognormal(lf.gaussian_field(modes_g, shape, box))
    delta_m, velocity = None, jnp.zeros(shape + (3,), jnp.float32)
    if inputs["velocity_factor"] is not None:  # the velocities from the lognormal matter field
        delta_m = lf.lognormal(lf.gaussian_field(modes_m, shape, box))
        velocity = lf.velocity_field(lf.velocity_modes(delta_m, inputs["velocity_factor"], box), shape, box)
    x, v, N = padded_galaxies(seed, delta_g, velocity, N_gal, box[0] / shape[0], rows)
    return x, v, N, {"matter": delta_m, "velocity": velocity}

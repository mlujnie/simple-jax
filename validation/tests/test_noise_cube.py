"""Tests of the noise cube: SIMPLE's get_intensity_noise_cube (SIMPLE fb42ed3)
and its JAX port, simple_jax.noise.noise_cube.

SIMPLE draws a Gaussian pixel noise n(x) with mean 0 and standard deviation
sigma(x) in each cell, independently from cell to cell, and adds n / I_mean to
the intensity map divided by its mean I_mean before the power spectrum. The
config's sigma_noise gives sigma in one of three ways:

    scalar   an astropy quantity: the same sigma in every cell
    table    an ECSV table of sigma_noise against redshift: sigma(z) at the
             redshift of each slice's centre, interpolated linearly and
             constant beyond the table's ends
    HDF5     an HDF5 file with a sigma_noise mesh of N_mesh cells

The JAX port takes sigma in units of I_mean as a number, a function of z (here
the same interpolated table) or an N_mesh array (here the HDF5 mesh).

Each test draws the noise of config 1 (64^3 cells in a 512 Mpc/h box,
z = 2.22, no mask); SIMPLE's with an empty intensity map, so the generator
never runs. The expected sigma of each cell is computed here without SIMPLE's
or the JAX code.

Because the cells are independent, the expected power spectrum of n / I_mean
is white, P = mean(sigma^2) V_cell / I_mean^2: the noise term of Eq. 21 of
the SIMPLE paper (Lujan Niemeyer, Bernal & Komatsu 2023, ApJ 958, 4) with
w = 1, divided by the box volume (the estimator's normalization) and by
I_mean^2 (S_bar V in SIMPLE's pk_3d_model). The exception is that SIMPLE's
estimator subtracts the mean of each slice, which sets every k_perp = 0 mode
to 0 (expectation.slice_mean_white_noise); for the JAX cube the test does
the same before simple_jax.power_spectrum.multipoles.

SIMPLE's scalar and table give sigma in other units than I_UNIT, so that the
unit conversion is tested too.
"""
import astropy.units as u
import h5py
import numpy as np
import pytest
from astropy.cosmology import Cosmology
from astropy.table import Table
from scipy.stats import chi2, kstest, norm

from validation import expectation, intensity, stats
from validation.backends import I_UNIT
from validation.configs import load_config

pytestmark = pytest.mark.fast

CONFIG = load_config("realspace_unsmoothed")  # 64^3 cells, 512 Mpc/h, z = 2.22
N = 64
V_CELL = (512 / N) ** 3  # (Mpc/h)^3
KINDS = ["scalar", "table", "HDF5"]
BACKENDS = ["SIMPLE", "JAX"]
I_MEAN_JAX = 5e-22  # the I_mean (I_UNIT) that the JAX sigma is divided by; any value

# The table: sigma(z) in I_UNIT. The box spans z = 1.94 to 2.51, so the slices
# below z = 2.0 and above z = 2.45 take the end values, and the knots lie
# between slice centres, so that the interpolation is tested as well.
Z_TABLE = np.array([2.0, 2.2, 2.3, 2.45])
SIGMA_TABLE = np.array([1.0, 3.0, 1.5, 2.5]) * 1e-21


def expected_sigma(kind):
    """The sigma that each cell should get, an (N, N, N) array in I_UNIT."""
    if kind == "scalar":
        return np.full((N, N, N), 2e-21)
    if kind == "table":
        cosmo = Cosmology.read(CONFIG["cosmology"], format="ascii.ecsv")
        z = intensity.slice_redshifts(CONFIG, cosmo, n_sub=1)[:, 0]  # slice centres
        # np.interp is linear and constant beyond the ends, as SIMPLE's interp1d
        return np.interp(z, Z_TABLE, SIGMA_TABLE)[:, None, None] * np.ones((N, N, N))
    # config 3's mesh: sigma(z) / sqrt(IFUs in the cell), 0 off the mask
    with h5py.File(load_config("realspace_paper_small_all")["sigma_noise"], "r") as f:
        return (f["sigma_noise"][:] * u.Unit(f["sigma_noise"].attrs["unit"])).to_value(I_UNIT)


def noise_mock(backend, kind, tmp_path):
    """Functions draw(seed), the noise cube of config 1 in I_UNIT, and
    multipoles(), P0 and P2 of the last drawn cube divided by I_mean, from
    SIMPLE or simple_jax.noise with the given kind of sigma (None: no noise),
    and I_mean in I_UNIT."""
    if backend == "JAX":
        return jax_noise_mock(kind)
    simple = pytest.importorskip("simple.simple")  # skips the test if SIMPLE is not installed
    if kind == "scalar":
        sigma_noise = (2e-21 * I_UNIT).to(u.erg / (u.s * u.cm**2 * u.sr * u.AA))
    elif kind == "table":
        sigma_noise = str(tmp_path / "sigma_noise.ecsv")
        table_sigma = (SIGMA_TABLE * I_UNIT).to(u.W / (u.m**2 * u.sr * u.nm))
        Table({"redshift": Z_TABLE, "sigma_noise": table_sigma}).write(sigma_noise, format="ascii.ecsv")
    elif kind == "HDF5":
        sigma_noise = load_config("realspace_paper_small_all")["sigma_noise"]
    config = dict(CONFIG, seed_lognormal=1)
    if kind is not None:
        config["sigma_noise"] = sigma_noise
    lim = simple.LognormalIntensityMock(config)
    # an empty intensity map, so that get_intensity_noise_cube does not paint one
    lim.intensity_mesh = np.zeros((N, N, N)) * lim.mean_intensity.unit

    def draw(seed):
        lim.seed_lognormal = seed
        lim.get_intensity_noise_cube()
        lim.prepared_intensity_mesh_ft = None  # so that Pk_multipoles prepares the new map
        return lim.noise_mesh.to_value(I_UNIT)

    def multipoles():
        return lim.Pk_multipoles(tracer="intensity")[1:]

    return draw, multipoles, lim.mean_intensity.to_value(I_UNIT)


def jax_noise_mock(kind):
    """noise_mock for simple_jax.noise, with sigma in units of I_MEAN_JAX."""
    pytest.importorskip("jax")  # skips the test without JAX, but fails if simple_jax.noise is broken
    from simple_jax import cosmology, noise, power_spectrum

    cosmo = cosmology.from_astropy(Cosmology.read(CONFIG["cosmology"], format="ascii.ecsv"), CONFIG["redshift"])
    z = noise.slice_redshifts(CONFIG["redshift"], 512.0, N, cosmo)
    sigma = {None: None, "scalar": 2e-21 / I_MEAN_JAX,
             "table": lambda z: np.interp(z, Z_TABLE, SIGMA_TABLE / I_MEAN_JAX)}.get(kind)
    if kind == "HDF5":
        sigma = expected_sigma(kind) / I_MEAN_JAX
    last = {}

    def draw(seed):
        last["cube"] = np.asarray(noise.noise_cube(seed, sigma, (N, N, N), z))
        return last["cube"] * I_MEAN_JAX

    def multipoles():
        # subtract the mean of each slice along x, as SIMPLE's estimator does without a mask
        d = last["cube"] - last["cube"].mean(axis=(1, 2), keepdims=True)
        return power_spectrum.multipoles(d, None, (512.0,) * 3, CONFIG["kmin"], CONFIG["kmax"],
                                         CONFIG["nkbin"])[1:]

    return draw, multipoles, I_MEAN_JAX


@pytest.mark.parametrize("backend", BACKENDS)
def test_no_noise(backend, tmp_path):
    # without sigma_noise the noise cube is 0
    draw = noise_mock(backend, None, tmp_path)[0]
    noise = draw(1)
    assert noise.shape == (N, N, N) and np.all(noise == 0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", KINDS)
def test_sigma(backend, kind, tmp_path, monkeypatch):
    # With the normal draw replaced by 1 in every cell, the cube is sigma:
    # the deterministic part of the cube, to float precision. The table's
    # sigma also depends on the slice redshifts (test_slice_redshifts), which
    # differ by up to 7.4e-8, so sigma by up to 6.3e-7 (SIMPLE; 5.5e-7 JAX).
    if backend == "SIMPLE":
        da = pytest.importorskip("dask.array")
        monkeypatch.setattr(da.random, "normal", lambda loc, scale, size: loc + scale * da.ones(size))
    else:
        jax = pytest.importorskip("jax")
        monkeypatch.setattr(jax.random, "normal", lambda key, shape, dtype: jax.numpy.ones(shape, dtype))
    draw = noise_mock(backend, kind, tmp_path)[0]
    np.testing.assert_allclose(draw(1), expected_sigma(kind), rtol=2e-6, atol=0)


def test_jax_key():
    # the JAX cube is drawn with its own key, stage_key(seed, NOISE_STAGE),
    # so that it never repeats the numbers of another random step; float32
    jax = pytest.importorskip("jax")
    from simple_jax import catalog, noise
    key = catalog.stage_key(1, catalog.NOISE_STAGE)
    expected = 2.0 * jax.random.normal(key, (4, 4, 4), jax.numpy.float32)
    assert expected.dtype == jax.numpy.float32
    assert np.array_equal(noise.noise_cube(1, 2.0, (4, 4, 4)), expected)


@pytest.mark.parametrize("backend", BACKENDS)
def test_slice_redshifts(backend):
    # the redshift of each slice's centre, at which a sigma(z) is evaluated:
    # SIMPLE's redshift_mesh_axis and simple_jax.noise.slice_redshifts against
    # validation.intensity.slice_redshifts. SIMPLE takes dz from a table of
    # 1000 values and inverts D(z) with z_at_value (to about 1e-8), the JAX
    # code interpolates D(z), and the validation code uses an exact dz; they
    # differ by up to 7.4e-8 (SIMPLE) and 6.5e-8 (JAX), and by 1.8e-8 from each other.
    cosmo = Cosmology.read(CONFIG["cosmology"], format="ascii.ecsv")
    if backend == "SIMPLE":
        simple = pytest.importorskip("simple.simple")
        z = simple.LognormalIntensityMock(dict(CONFIG, seed_lognormal=1)).redshift_mesh_axis
    else:
        pytest.importorskip("jax")
        from simple_jax import cosmology, noise
        z = noise.slice_redshifts(CONFIG["redshift"], 512.0, N, cosmology.from_astropy(cosmo, CONFIG["redshift"]))
    expected = intensity.slice_redshifts(CONFIG, cosmo, n_sub=1)[:, 0]
    np.testing.assert_allclose(np.asarray(z), expected, rtol=0, atol=2e-7)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", KINDS)
def test_noise_per_slice(backend, kind, tmp_path):
    draw = noise_mock(backend, kind, tmp_path)[0]
    sigma = expected_sigma(kind)
    noise = draw(1)
    assert noise.shape == (N, N, N)
    assert np.all(noise[sigma == 0] == 0)  # no noise off the HDF5 mesh's mask

    # r = noise / sigma is standard normal in each cell with sigma > 0
    observed = sigma > 0
    r = np.where(observed, noise / np.where(observed, sigma, 1.0), 0.0)
    n = observed.sum(axis=(1, 2))  # cells with noise in each slice
    # For each slice, sum r^2 ~ chi^2(n) tests its standard deviation and
    # sum r / sqrt(n) ~ N(0, 1) its mean. The chi^2 is turned into an exactly
    # standard normal z. The slices are independent, so the sum of the 64 z^2
    # is chi^2(64) distributed.
    z_std = norm.isf(chi2.sf(np.sum(r**2, axis=(1, 2)), n))
    z_mean = np.sum(r, axis=(1, 2)) / np.sqrt(n)
    p = {"std": chi2.sf(np.sum(z_std**2), N), "mean": chi2.sf(np.sum(z_mean**2), N),
         "Gaussian": kstest(r[observed], "norm").pvalue}
    assert min(p.values()) > stats.ALPHA, p


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", KINDS)
def test_noise_power(backend, kind, tmp_path):
    # 50 noise cubes measured with SIMPLE's estimator (or the JAX one) against
    # the white noise with the slice means subtracted, in SIMPLE's 37 bins up
    # to 0.39 h/Mpc (k_N = 0.393 h/Mpc): the per-bin test of the monopole and
    # quadrupole and the amplitude test of the monopole (validation/stats.py)
    draw, multipoles, I_mean = noise_mock(backend, kind, tmp_path)
    P0, P2 = [], []
    # seeds of the noise only (da.random or the JAX noise key), not of the
    # generator, so they are not among the tracked lists of validation/seeds.py
    for seed in range(1, 51):
        draw(seed)
        P0_r, P2_r = multipoles()
        P0.append(np.asarray(P0_r))
        P2.append(np.asarray(P2_r))

    # sigma^2 V_cell of the field n / I_mean, in (Mpc/h)^3
    a2 = (expected_sigma(kind) / I_mean) ** 2 * V_CELL
    k, mu, _ = expectation.k_grid(512.0, N)
    P = expectation.slice_mean_white_noise(1.0, a2, N)
    _, E0, E2 = expectation.bin_multipoles(P, k, mu, CONFIG["kmin"], CONFIG["kmax"], CONFIG["nkbin"])
    p = {"per bin": stats.per_bin(np.hstack([P0, P2]), np.concatenate([E0, E2]))[1],
         "amplitude": stats.amplitude(P0, E0)[2]}
    assert min(p.values()) > stats.ALPHA, p

"""Tests of SIMPLE's noise cube (get_intensity_noise_cube, SIMPLE fb42ed3).

SIMPLE draws a Gaussian pixel noise n(x) with mean 0 and standard deviation
sigma(x) in each cell, independently from cell to cell, and adds n / I_mean to
the intensity map divided by its mean I_mean before the power spectrum. The
config's sigma_noise gives sigma in one of three ways:

    scalar   an astropy quantity: the same sigma in every cell
    table    an ECSV table of sigma_noise against redshift: sigma(z) at the
             redshift of each slice's centre, interpolated linearly and
             constant beyond the table's ends
    HDF5     an HDF5 file with a sigma_noise mesh of N_mesh cells

Each test draws the noise of config 1 (64^3 cells in a 512 Mpc/h box,
z = 2.22, no mask) with an empty intensity map, so the generator never runs.
The expected sigma of each cell is computed here without SIMPLE's code.

Because the cells are independent, the expected power spectrum of n / I_mean
is white, P = mean(sigma^2) V_cell / I_mean^2: the noise term of Eq. 21 of
the SIMPLE paper (Lujan Niemeyer, Bernal & Komatsu 2023, ApJ 958, 4) with
w = 1, divided by the box volume (the estimator's normalization) and by
I_mean^2 (S_bar V in SIMPLE's pk_3d_model). The exception is that SIMPLE's
estimator subtracts the mean of each slice, which sets every k_perp = 0 mode
to 0 (expectation.slice_mean_white_noise).

The scalar and the table give sigma in other units than I_UNIT, so that the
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

# The table: sigma(z) in I_UNIT. The box spans z = 1.94 to 2.51, so the slices
# below z = 2.0 and above z = 2.45 take the end values, and the knots lie
# between slice centres, so that the interpolation is tested as well.
Z_TABLE = np.array([2.0, 2.2, 2.3, 2.45])
SIGMA_TABLE = np.array([1.0, 3.0, 1.5, 2.5]) * 1e-21


def noise_mock(kind, tmp_path, seed=1):
    """A LognormalIntensityMock of config 1 with the given kind of sigma_noise,
    and the sigma it should give each cell, an (N, N, N) array in I_UNIT."""
    simple = pytest.importorskip("simple.simple")  # skips the test if SIMPLE is not installed
    if kind == "scalar":
        sigma_noise = (2e-21 * I_UNIT).to(u.erg / (u.s * u.cm**2 * u.sr * u.AA))
        sigma = np.full((N, N, N), 2e-21)
    elif kind == "table":
        sigma_noise = str(tmp_path / "sigma_noise.ecsv")
        table_sigma = (SIGMA_TABLE * I_UNIT).to(u.W / (u.m**2 * u.sr * u.nm))
        Table({"redshift": Z_TABLE, "sigma_noise": table_sigma}).write(sigma_noise, format="ascii.ecsv")
        cosmo = Cosmology.read(CONFIG["cosmology"], format="ascii.ecsv")
        z = intensity.slice_redshifts(CONFIG, cosmo, n_sub=1)[:, 0]  # slice centres
        # np.interp is linear and constant beyond the ends, as SIMPLE's interp1d
        sigma = np.interp(z, Z_TABLE, SIGMA_TABLE)[:, None, None] * np.ones((N, N, N))
    else:
        # config 3's mesh: sigma(z) / sqrt(IFUs in the cell), 0 off the mask
        sigma_noise = load_config("realspace_paper_small_all")["sigma_noise"]
        with h5py.File(sigma_noise, "r") as f:
            sigma = (f["sigma_noise"][:] * u.Unit(f["sigma_noise"].attrs["unit"])).to_value(I_UNIT)
    lim = simple.LognormalIntensityMock(dict(CONFIG, sigma_noise=sigma_noise, seed_lognormal=seed))
    # an empty intensity map, so that get_intensity_noise_cube does not paint one
    lim.intensity_mesh = np.zeros((N, N, N)) * lim.mean_intensity.unit
    return lim, sigma


def test_no_noise():
    # without sigma_noise the noise cube is 0
    simple = pytest.importorskip("simple.simple")
    lim = simple.LognormalIntensityMock(dict(CONFIG, seed_lognormal=1))
    lim.intensity_mesh = np.zeros((N, N, N)) * lim.mean_intensity.unit
    lim.get_intensity_noise_cube()
    assert lim.noise_mesh.shape == (N, N, N) and np.all(lim.noise_mesh.value == 0)


@pytest.mark.parametrize("kind", KINDS)
def test_noise_per_slice(kind, tmp_path):
    lim, sigma = noise_mock(kind, tmp_path)
    lim.get_intensity_noise_cube()
    noise = lim.noise_mesh.to_value(I_UNIT)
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


@pytest.mark.parametrize("kind", KINDS)
def test_noise_power(kind, tmp_path):
    # 50 noise cubes measured with SIMPLE's estimator against the white noise
    # with the slice means subtracted, in SIMPLE's 37 bins up to 0.39 h/Mpc
    # (k_N = 0.393 h/Mpc): the per-bin test of the monopole and quadrupole and
    # the amplitude test of the monopole (validation/stats.py)
    lim, sigma = noise_mock(kind, tmp_path)
    P0, P2 = [], []
    # seeds of the noise only (da.random), not of the generator, so they are
    # not among the tracked lists of validation/seeds.py
    for seed in range(1, 51):
        lim.seed_lognormal = seed
        lim.get_intensity_noise_cube()
        lim.prepared_intensity_mesh_ft = None  # so that Pk_multipoles prepares the new map
        _, P0_r, P2_r = lim.Pk_multipoles(tracer="intensity")
        P0.append(np.asarray(P0_r))
        P2.append(np.asarray(P2_r))

    # sigma^2 V_cell of the field n / I_mean, in (Mpc/h)^3
    a2 = (sigma / lim.mean_intensity.to_value(I_UNIT)) ** 2 * V_CELL
    k, mu, _ = expectation.k_grid(512.0, N)
    P = expectation.slice_mean_white_noise(1.0, a2, N)
    _, E0, E2 = expectation.bin_multipoles(P, k, mu, CONFIG["kmin"], CONFIG["kmax"], CONFIG["nkbin"])
    p = {"per bin": stats.per_bin(np.hstack([P0, P2]), np.concatenate([E0, E2]))[1],
         "amplitude": stats.amplitude(P0, E0)[2]}
    assert min(p.values()) > stats.ALPHA, p

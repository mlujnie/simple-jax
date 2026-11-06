"""Tests of the mask path of SIMPLE's power spectrum on fixed meshes:
_get_prepared_intensity_mesh, _get_prepared_n_gal_mesh and Pk_multipoles
(SIMPLE fb42ed3), with config 2's HETDEX-like mask W(x_perp)
(inputs/hetdex_like_mask_64.h5: 64^3 cells in a 512 Mpc/h box, the same mask
in every slice).

SIMPLE paints and smooths the intensity map I(x) (paint_intensity_mesh) and
then prepares it for the estimator in this order:

    1. smooth along and across the line of sight (LOS):  I~_s(k) = D(k) I~(k)
    2. divide by the mean intensity:                     m = I_s / I_mean
    3. subtract the mean of each slice (all cells of the slice, observed
       or not), which zeroes every k_perp = 0 mode:      m - <m>_slice
    4. multiply by the mask:                             W (m - <m>_slice)

The galaxy map is not smoothed and its slice means are not subtracted:
W (n_gal / n_mean(z) - 1). This order is the one Maja chose (handoff
masked-config-thread.md, Sect. 5; Masks tab of the grid-lognormal doc): the
mask acts on data that the instrument has already smoothed, and the slice
means are those of the whole slice. Neither step commutes with the mask:
W(x_perp) does not commute with the angular smoothing, nor with the slice
mean, which is an average over x_perp.

Each test paints a fixed field f(x) through SIMPLE (one galaxy at the centre
of each cell, all at the config's redshift, with luminosity proportional to
f), and computes steps 1-4 independently with numpy: D from the config with
astropy (as in test_smoothing.py), and the power spectra as V |FFT / N^3|^2
binned with expectation.bin_multipoles (SIMPLE's full-grid bin means,
checked against SIMPLE in test_estimator.py). The only number taken from
SIMPLE is the scale of the painted map, mean(I_s) / I_mean, since smoothing
keeps the mean. So the test does not check the division by I_mean itself
(an error in I_mean is absorbed by the scale); I_mean is tested in
test_mean_intensity.py and the full amplitude in test_injection.py. The
galaxy map n_gal = n_mean(z) (1 + f - mean(f)) is set directly, with
SIMPLE's n_mean(z) multiplied by a factor that varies along the LOS:
n_mean(z) is the same in every slice of this config, and the factor checks
that each slice is divided by its own n_mean(z).

The two fields:
    plane waves  a wave along the LOS (k_perp = 0, removed by step 3 before
                 the mask, so it must not appear at all) plus an oblique wave
    white noise  Gaussian, seed 1

SIMPLE's meshes are float32. Its meshes differ from numpy's by at most
5.2e-6 of their rms, and its multipoles by at most 4.4e-6 of their largest
value, so the test uses 3e-5. Changing the order or the mask in SIMPLE gives
0.02 or more: the slice mean after the mask, over the observed cells only,
or not at all; the mask before the smoothing, twice, or with its axes
swapped; and for the galaxy map, no mask, the mask twice or along the LOS,
a subtracted slice mean, or a division by one global n_mean (project file
mask-mesh/mutate.py).

This test replaces the planned comparison with a stored reference: an
independent calculation of the same steps needs no reference file.

The same tests run on the JAX port (simple_jax.prepare, with
simple_jax.power_spectrum for the multipoles), where it is installed. It is
given the smoothed map of step 1 (numpy's, with the D above), since painting
and smoothing are tested on their own (test_painting.py, test_smoothing.py),
and n_mean(z) directly. Its meshes are float32 since step P16 (before, as
float64, they differed from numpy's by at most 2.3e-14) and differ by at
most 2.4e-6 of their rms, its multipoles by at most 5.0e-6 of their largest
value, so the JAX tests use 1e-5. That is tight on purpose: with
n_gal / n_mean - 1 in float32 instead of float64, the rounding of n_mean
shifts each slice by a constant, which the mask spreads to low k (2.8e-5 in
the white-noise n_gal P2), and 1e-5 is what tests the float64 division.

test_injected_catalog compares the two codes on config 3's injected catalog
(test_injection.py's inputs): from the stored painted meshes and noise,
each code prepares the maps (with the mask and noise, without sky
subtraction, which config 3 does not use) and computes P0 and P2 of each
tracer, which must equal SIMPLE's stored ones to test_injection.MESH_RTOL
(1e-5, set by SIMPLE's float32 maps). The JAX code computes I_mean and
n_mean(z) itself (simple_jax.mean_intensity at simple_jax.noise's slice
redshifts). The largest JAX differences are 9.3e-7 (intensity P2 of
_undetected; float32 rounding in SIMPLE, as in test_injection.py) and 3.2e-9
in I_mean, from noise.slice_redshifts' interpolated D(z) instead of SIMPLE's
z_at_value, so I_mean is compared to 1e-7. SIMPLE starts from the same stored
meshes, which checks the test itself. The prepared maps themselves were
compared cell by cell in an unpublished check outside this repository
(SIMPLE and JAX need different Pythons; the project's scripts
prepare-port/dump_simple.py and compare_jax.py): at most 2.0e-7 of the
largest |value|, with and without sky subtraction.
"""
import astropy.constants as const
import astropy.units as u
import h5py
import numpy as np
import pytest
from astropy.cosmology import Cosmology
from astropy.table import Table

from validation import expectation
from validation.backends import I_UNIT, TRACERS
from validation.configs import load_config
from validation.intensity import evaluate
from validation.make_reference import INJECTION_CONFIGS
from validation.tests.test_injection import MESH_RTOL, load_injection

pytestmark = pytest.mark.fast

BOX = 512  # Mpc/h
N = 64
# Config 2 with config 3's Gaussian spectral and angular smoothing
# (s_par = 4.0 and s_perp = 2.0 Mpc/h at z = 2.22).
CONFIG = dict(load_config("realspace_masked"), do_spectral_smooth=True, dlambda=5.41 * u.angstrom,
              do_angular_smooth=True, sigma_beam=1.8076 * u.arcmin)
TOL = {"simple": 3e-5, "jax": 1e-5}  # of the rms (mesh) or maximum (P) of the numpy result
CODES = ["simple", "jax"]


def fixed_field(kind):
    """The fixed field f on the cell centres x = (i + 1/2) BOX / N, LOS along axis 0."""
    x = (np.arange(N) + 0.5) * BOX / N
    x, y, z = np.meshgrid(x, x, x, indexing="ij")
    k_f = 2 * np.pi / BOX  # fundamental frequency
    if kind == "plane waves":
        return 1 + 0.3 * np.cos(5 * k_f * x + 0.4) + 0.2 * np.cos(k_f * (3 * x + 7 * y - 2 * z) + 1.1)
    return 1 + 0.3 * np.random.default_rng(1).standard_normal((N, N, N))


def smoothing_filter():
    """D(k) = exp(-(k_par^2 s_par^2 + k_perp^2 s_perp^2) / 2) on the rfft half grid,
    with s_par = c dlambda / (lambda_0 H(z)) and s_perp = (1 + z) D_A(z) sigma_beam."""
    cosmo = Cosmology.read(CONFIG["cosmology"], format="ascii.ecsv")
    z, Mpch = CONFIG["redshift"], u.Mpc / cosmo.h
    lambda_0 = 1215.67 * u.angstrom  # the config's lambda_restframe
    s_par = (const.c * CONFIG["dlambda"] / (lambda_0 * cosmo.H(z))).to_value(Mpch)
    s_perp = ((1 + z) * cosmo.angular_diameter_distance(z)
              * CONFIG["sigma_beam"].to_value(u.rad)).to_value(Mpch)
    return expectation.gaussian_damping(BOX, N, s_par, s_perp)


def n_mean_factor():
    """The factor that varies n_mean(z) along the LOS (see the top)."""
    return 1.5 + np.sin(np.arange(N) / 7)


def mask(filename=CONFIG["obs_mask"]):
    """The mask W in the file (by default config 2's HETDEX-like mask)."""
    with h5py.File(filename, "r") as ff:
        return ff["mask"][:]


def jax_meshes(kind):
    """simple_jax's prepared intensity and galaxy meshes (real space) and
    its monopole and quadrupole of each tracer, for the fixed field f."""
    prepare = pytest.importorskip("simple_jax.prepare")  # skips the test if JAX is not installed
    from simple_jax.power_spectrum import multipoles
    f = fixed_field(kind)
    I_mean = 3.7  # any mean intensity and n_mean(z); the prepared meshes are in units of them
    I_s = I_mean * np.fft.irfftn(np.fft.rfftn(f) * smoothing_filter(), s=f.shape, axes=(0, 1, 2))  # step 1
    n_mean = 0.02 * n_mean_factor()
    meshes = {"intensity": prepare.prepared_intensity(I_s, I_mean, [BOX] * 3, mask=mask()),
              "n_gal": prepare.prepared_n_gal(n_mean[:, None, None] * (1 + f - np.mean(f)), n_mean, mask())}
    pairs = {"intensity": ("intensity", None), "n_gal": ("n_gal", None), "cross": ("intensity", "n_gal")}
    pk = {t: multipoles(meshes[a], None if b is None else meshes[b], [BOX] * 3, CONFIG["kmin"],
                        CONFIG["kmax"], CONFIG["nkbin"]) for t, (a, b) in pairs.items()}
    return {t: np.asarray(meshes[t]) for t in meshes}, pk, np.mean(I_s) / I_mean


def code_meshes(code, kind):
    """SIMPLE's or simple_jax's prepared intensity and galaxy meshes (real
    space) and its monopole and quadrupole of each tracer, for the fixed field
    f, and the scale mean(I_s) / I_mean."""
    if code == "jax":
        return jax_meshes(kind)
    simple = pytest.importorskip("simple.simple")  # skips the test if SIMPLE is not installed
    lim = simple.LognormalIntensityMock(dict(CONFIG))
    f = fixed_field(kind)
    centres = (np.indices((N, N, N)).reshape(3, -1).T + 0.5) * BOX / N
    lim.cat = {"Position": centres * lim.Mpch,
               "cosmo_redshift": np.full(N**3, lim.redshift),
               "luminosity": f.ravel() * 1e42 * u.erg / u.s}
    lim.paint_intensity_mesh(position="Position")
    scale = np.mean(lim.intensity_mesh / lim.mean_intensity).to_value(1)
    # vary n_mean(z) along the LOS (see the top); it is a cached property, so it can be set
    lim.mean_ngal_per_redshift_mesh = lim.mean_ngal_per_redshift_mesh * n_mean_factor()[:, None, None]
    lim.n_gal_mesh = lim.mean_ngal_per_redshift_mesh * (1 + f - np.mean(f))
    pk = {tracer: lim.Pk_multipoles(tracer) for tracer in ["intensity", "n_gal", "cross"]}
    meshes = {"intensity": np.array(lim.prepared_intensity_mesh_ft.c2r()),
              "n_gal": np.array(lim.prepared_n_gal_mesh_ft.c2r())}
    return meshes, pk, scale


def numpy_meshes(kind, scale):
    """Steps 1-4 (see the top) with numpy, and the multipoles of each tracer."""
    W = mask()
    f = fixed_field(kind)
    m = scale * np.fft.irfftn(np.fft.rfftn(f / np.mean(f)) * smoothing_filter(), s=f.shape, axes=(0, 1, 2))  # 1, 2
    m = m - np.mean(m, axis=(1, 2), keepdims=True)  # 3: whole-slice means
    meshes = {"intensity": W * m, "n_gal": W * (f - np.mean(f))}  # 4
    ft = {t: np.fft.rfftn(meshes[t]) / N**3 for t in meshes}
    k, mu, _ = expectation.k_grid(BOX, N)
    P = {"intensity": np.abs(ft["intensity"])**2, "n_gal": np.abs(ft["n_gal"])**2,
         "cross": np.real(ft["intensity"] * np.conj(ft["n_gal"]))}
    pk = {t: expectation.bin_multipoles(BOX**3 * P[t], k, mu, CONFIG["kmin"], CONFIG["kmax"],
                                        CONFIG["nkbin"]) for t in P}
    return meshes, pk


@pytest.mark.parametrize("code", CODES)
@pytest.mark.parametrize("kind", ["plane waves", "white noise"])
def test_mask_mesh(kind, code):
    meshes, pk, scale = code_meshes(code, kind)
    expected_meshes, expected_pk = numpy_meshes(kind, scale)
    for tracer in meshes:
        expected = expected_meshes[tracer]
        error = np.max(np.abs(meshes[tracer] - expected)) / np.sqrt(np.mean(expected**2))
        assert error < TOL[code], (tracer, error)
    for tracer in pk:
        for l, P, P_expected in zip([0, 2], pk[tracer][1:], expected_pk[tracer][1:]):
            error = np.max(np.abs(np.asarray(P) - P_expected)) / np.max(np.abs(P_expected))
            assert error < TOL[code], (tracer, l, error)


@pytest.mark.parametrize("code", CODES)
def test_empty_slice(code):
    """A slice with n_mean = 0 gives 0 / 0 in its empty cells and x / 0 in the
    others; all of them are set to 0. The other slices are W (n_gal / n_mean - 1)."""
    n_mean = 0.02 * n_mean_factor()
    n_mean[5] = 0.0
    n_gal = n_mean[:, None, None] * fixed_field("white noise")
    n_gal[5] = 0.01 * (np.arange(N * N).reshape(N, N) % 2)  # half the cells empty
    W = mask()
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = W * (n_gal / n_mean[:, None, None] - 1)
    expected[5] = 0.0
    if code == "jax":
        prepare = pytest.importorskip("simple_jax.prepare")  # skips the test if JAX is not installed
        delta = np.asarray(prepare.prepared_n_gal(n_gal, n_mean, W))
    else:
        simple = pytest.importorskip("simple.simple")  # skips the test if SIMPLE is not installed
        lim = simple.LognormalIntensityMock(dict(CONFIG))
        lim.mean_ngal_per_redshift_mesh = n_mean[:, None, None] * u.Mpc**-3
        lim.n_gal_mesh = n_gal * u.Mpc**-3
        with np.errstate(divide="ignore", invalid="ignore"):
            lim._get_prepared_n_gal_mesh()
        delta = np.array(lim.prepared_n_gal_mesh_ft.c2r())
    assert np.max(np.abs(delta - expected)) < TOL[code] * np.sqrt(np.mean(expected**2))


def jax_injected_fields(config_name):
    """simple_jax's prepared intensity and galaxy maps from the stored meshes
    and noise of the injected catalog, its mean intensity in I_UNIT and the
    box side lengths in Mpc/h, all for the config's grid and mask."""
    prepare = pytest.importorskip("simple_jax.prepare")  # skips the test if JAX is not installed
    from simple_jax import mean_intensity, noise
    from simple_jax.cosmology import from_astropy
    catalog, stored = load_injection()
    meshes, config = stored[config_name], load_config(config_name)
    astropy_cosmo = Cosmology.read(config["cosmology"], format="ascii.ecsv")
    cosmo = from_astropy(astropy_cosmo, config["redshift"])
    box = evaluate(config["box_size"], astropy_cosmo).to_value(u.Mpc / astropy_cosmo.h)
    W = mask(config["obs_mask"])
    # the luminosity function and the flux limit at the slice redshifts z, as test_mean_intensity.py
    unit = evaluate(config["luminosity_unit"]).to_value(u.erg / u.s)
    table = Table.read(config["luminosity_function"], format="csv")
    Lmin, Lmax = [evaluate(config[key]).to_value(u.erg / u.s) / unit for key in ("Lmin", "Lmax")]
    lf = mean_intensity.luminosity_function_table(table["L"], table["dn/dL"], Lmin, Lmax, unit)
    z = noise.slice_redshifts(config["redshift"], box[0], config["N_mesh"][0], cosmo)
    flux = Table.read(config["min_flux"], format="ascii.ecsv")
    S_lim = np.interp(z, flux["redshift"], flux["min_flux"].quantity.to_value(u.erg / u.s / u.cm**2))
    lambda_0 = evaluate(config["lambda_restframe"]).to_value(u.AA)
    selection = config["galaxy_selection"]
    I_mean = np.mean(mean_intensity.mean_per_redshift(z, "intensity", selection["intensity"], lf,
                                                      cosmo, S_lim, lambda_0))
    n_mean = mean_intensity.mean_per_redshift(z, "n_gal", selection["n_gal"], lf, cosmo, S_lim)
    delta_I = prepare.prepared_intensity(meshes["intensity_mesh"], I_mean, box,
                                         catalog["noise_mesh"] / I_mean, W)
    delta_g = prepare.prepared_n_gal(meshes["n_gal_mesh"], n_mean, W)
    return delta_I, delta_g, I_mean, box


def injected_spectra(code, config_name):
    """P0 and P2 of each tracer from the stored meshes and noise of the
    injected catalog, by SIMPLE or simple_jax, and the mean intensity in I_UNIT."""
    if code == "simple":
        simple = pytest.importorskip("simple.simple")  # skips the test if SIMPLE is not installed
        catalog, stored = load_injection()
        meshes = stored[config_name]
        lim = simple.LognormalIntensityMock(dict(load_config(config_name), seed_lognormal=0))
        lim.intensity_mesh = meshes["intensity_mesh"] * I_UNIT
        lim.noise_mesh = catalog["noise_mesh"] * I_UNIT
        lim.n_gal_mesh = meshes["n_gal_mesh"] * u.Mpc**-3
        pk = {t: lim.Pk_multipoles(t)[1:] for t in TRACERS}
        return pk, lim.mean_intensity.to_value(I_UNIT)
    delta_I, delta_g, I_mean, box = jax_injected_fields(config_name)  # skips without JAX
    from simple_jax.power_spectrum import multipoles
    config = load_config(config_name)
    pairs = {"intensity": (delta_I, None), "n_gal": (delta_g, None), "cross": (delta_I, delta_g)}
    pk = {t: multipoles(*pairs[t], box, config["kmin"], config["kmax"], config["nkbin"])[1:]
          for t in TRACERS}
    return pk, I_mean


@pytest.mark.parametrize("code", CODES)
@pytest.mark.parametrize("config_name", INJECTION_CONFIGS)
def test_injected_catalog(config_name, code):
    pk, I_mean = injected_spectra(code, config_name)
    stored = load_injection()[1][config_name]
    np.testing.assert_allclose(I_mean, stored["mean_intensity"], rtol=1e-7)
    for tracer in TRACERS:
        for l, P in zip("02", pk[tracer]):
            expected = stored[f"{tracer}_P{l}"]
            np.testing.assert_allclose(np.asarray(P), expected, rtol=MESH_RTOL,
                                       atol=MESH_RTOL * np.max(np.abs(expected)), err_msg=tracer + l)

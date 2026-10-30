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
"""
import astropy.constants as const
import astropy.units as u
import h5py
import numpy as np
import pytest
from astropy.cosmology import Cosmology

from validation import expectation
from validation.configs import load_config

pytestmark = pytest.mark.fast

BOX = 512  # Mpc/h
N = 64
# Config 2 with config 3's Gaussian spectral and angular smoothing
# (s_par = 4.0 and s_perp = 2.0 Mpc/h at z = 2.22).
CONFIG = dict(load_config("realspace_masked"), do_spectral_smooth=True, dlambda=5.41 * u.angstrom,
              do_angular_smooth=True, sigma_beam=1.8076 * u.arcmin)
TOL = 3e-5  # of the rms (mesh) or maximum (P) of the numpy result; SIMPLE's meshes are float32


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


def simple_meshes(kind):
    """SIMPLE's prepared intensity and galaxy meshes (real space) and its
    monopole and quadrupole of each tracer, for the fixed field f."""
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
    lim.mean_ngal_per_redshift_mesh = lim.mean_ngal_per_redshift_mesh * (1.5 + np.sin(np.arange(N) / 7))[:, None, None]
    lim.n_gal_mesh = lim.mean_ngal_per_redshift_mesh * (1 + f - np.mean(f))
    pk = {tracer: lim.Pk_multipoles(tracer) for tracer in ["intensity", "n_gal", "cross"]}
    meshes = {"intensity": np.array(lim.prepared_intensity_mesh_ft.c2r()),
              "n_gal": np.array(lim.prepared_n_gal_mesh_ft.c2r())}
    return meshes, pk, scale


def numpy_meshes(kind, scale):
    """Steps 1-4 (see the top) with numpy, and the multipoles of each tracer."""
    with h5py.File(CONFIG["obs_mask"], "r") as ff:
        W = ff["mask"][:]
    f = fixed_field(kind)
    m = scale * np.fft.irfftn(np.fft.rfftn(f / np.mean(f)) * smoothing_filter(), s=f.shape)  # 1, 2
    m = m - np.mean(m, axis=(1, 2), keepdims=True)  # 3: whole-slice means
    meshes = {"intensity": W * m, "n_gal": W * (f - np.mean(f))}  # 4
    ft = {t: np.fft.rfftn(meshes[t]) / N**3 for t in meshes}
    k, mu, _ = expectation.k_grid(BOX, N)
    P = {"intensity": np.abs(ft["intensity"])**2, "n_gal": np.abs(ft["n_gal"])**2,
         "cross": np.real(ft["intensity"] * np.conj(ft["n_gal"]))}
    pk = {t: expectation.bin_multipoles(BOX**3 * P[t], k, mu, CONFIG["kmin"], CONFIG["kmax"],
                                        CONFIG["nkbin"]) for t in P}
    return meshes, pk


@pytest.mark.parametrize("kind", ["plane waves", "white noise"])
def test_mask_mesh(kind):
    meshes, pk, scale = simple_meshes(kind)
    expected_meshes, expected_pk = numpy_meshes(kind, scale)
    for tracer in meshes:
        expected = expected_meshes[tracer]
        error = np.max(np.abs(meshes[tracer] - expected)) / np.sqrt(np.mean(expected**2))
        assert error < TOL, (tracer, error)
    for tracer in pk:
        for l, P, P_expected in zip([0, 2], pk[tracer][1:], expected_pk[tracer][1:]):
            error = np.max(np.abs(P - P_expected)) / np.max(np.abs(P_expected))
            assert error < TOL, (tracer, l, error)

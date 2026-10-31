"""The real-space configs:

realspace_unsmoothed  (config 1) all galaxies; no selection, noise, mask or smoothing
realspace_masked      (config 2) config 1 with a HETDEX-like mask
realspace_paper_small_all, _detected, _undetected  (config 3) config 2 with
                      a flux limit (detected galaxies in the galaxy map; all,
                      detected or undetected ones in the intensity map),
                      Gaussian smoothing of the intensity map and pixel noise
single_redshift       config 1 with every galaxy at the box's redshift
realspace_limit_ngal  realspace_paper_small_detected with a target density of
                      detected galaxies (limit_ngal) instead of the flux limit
realspace_brightness_temperature  config 1 with the map in brightness
                      temperature and the line given by its frequency
realspace_probabilistic  realspace_paper_small_detected with the flux limit as
                      a 3D mesh and a detection probability p(flux / limit)
                      (SIMPLE's selection_function) instead of a hard limit

The power spectra are tested against the grid-lognormal expectation
(validation/expectation.py), computed from the P_G table in the stored
reference, so that a wrong P_G in a new generator cannot hide itself. Only
the bins below half the Nyquist frequency are tested (18 bins): with 50
realizations, Hotelling's test fails a correct code too often when the number
of bins comes close to the number of realizations.

The mean intensity of a slice changes with its redshift along the line of
sight (validation/intensity.py). So the intensity and cross power spectra are
tested in physical units, against the model of the SIMPLE paper (Lujan
Niemeyer, Bernal & Komatsu 2023, ApJ 958, 4, Eqs. 11 and 13), whose window
function contains the mask and the mean intensity I(x) of each slice,
evaluated on the grid with the grid-lognormal P_LN.

SIMPLE smooths the intensity map, adds the pixel noise, subtracts the mean
of each slice and then multiplies the maps by the mask. So the expectation
damps the intensity signal and Poisson noise by D^2 (the cross by D),
removes the k_perp = 0 modes before the window, for the signal and for the
Poisson noise (see expectation.expected_multipoles), and adds the pixel noise
with the slice mean subtracted (expectation.slice_mean_white_noise). It
applies the weights I(x) after the smoothing, while SIMPLE smooths the map
that already has them. This is exact if I(x) is constant over the smoothing
length; for config 3 the difference is at most 1.2e-3 of the monopole and
1e-2 of the monopole in the quadrupole (undetected intensity, where I(x)
jumps by a factor 3.3 where the box wraps around along the line of sight;
estimated without the mask), below the errors of 50 realizations.

With a min_flux mesh (realspace_probabilistic), SIMPLE divides the n_gal map
by the measured mean of each slice, not by the expected one. To first order
this subtracts the slice means, so the n_gal signal and noise lose the
k_perp = 0 modes as well, and the noise of slice i has the power
V_slice / N_i of its N_i galaxies. To second order, the random factor
1 / (1 + slice mean of delta) lowers the n_gal and cross P0 by 2.5e-3 and
1.9e-3 (measured, not derived: SIMPLE's map against the same map divided by
the expected n_bar after subtracting the slice means, on the same
realizations, seeds 1-50, SIMPLE 5b792a5), which the expectation leaves out:
0.8 and 0.6 sigma of their amplitude tests.
"""
import astropy.units as u
import h5py
import numpy as np
import pytest

from validation import expectation, intensity, stats
from validation.backends import intensity_unit
from validation.configs import load_config
from validation.ensemble import load_reference

CONFIGS = ["realspace_unsmoothed", "realspace_masked", "realspace_paper_small_all",
           "realspace_paper_small_detected", "realspace_paper_small_undetected",
           "single_redshift", "realspace_limit_ngal", "realspace_brightness_temperature",
           "realspace_probabilistic"]


def window(config):
    """The config's mask (SIMPLE's obs_mask), or 1 if it has none."""
    if "obs_mask" not in config:
        return 1.0
    with h5py.File(config["obs_mask"], "r") as f:
        return f["mask"][:]


def pixel_noise_variance(config):
    """sigma^2 of the config's pixel noise in each cell, in intensity_unit^2, or 0."""
    if "sigma_noise" not in config:
        return 0.0
    with h5py.File(config["sigma_noise"], "r") as f:
        sigma = f["sigma_noise"][:] * u.Unit(f["sigma_noise"].attrs["unit"])
    return sigma.to_value(intensity_unit(config)) ** 2


@pytest.fixture(scope="module", params=CONFIGS)
def expected(request):
    return compute_expected(request.param)


def compute_expected(config_name):
    """For one config: the expected multipoles without noise of n_gal
    (n_gal_P0, n_gal_P2), intensity (intensity_P0, _P2, in intensity_unit^2
    (Mpc/h)^3) and cross (cross_P0, _P2, in intensity_unit (Mpc/h)^3; I_UNIT,
    or uK for a brightness temperature); the multipoles of their
    noise (noise_<tracer>_P0, _P2: Poisson noise, plus pixel noise for the
    intensity); the weights that give the n_gal noise of a realization from
    its galaxy counts per slice (noise_n_gal_weights, see n_gal_signal); the
    mean intensity of the box (I_mean) and of each slice after the smoothing
    (I_per_slice); the mean density of the galaxy map in each slice (n_bar);
    the grid-lognormal P_LN on the rfft half grid; and which bins are below
    half the Nyquist frequency (low_k)."""
    config = load_config(config_name)
    reference = load_reference(config_name)
    L = reference["box_size"][0][0]
    n = config["N_mesh"][0]
    bins = (config["kmin"], config["kmax"], config["nkbin"])
    P_G = expectation.gaussian_power(reference["k_G"], reference["P_G"])
    line = intensity.line_weights(config)
    I = line["I"][:, None, None]            # mean intensity of each slice
    shot_I = line["shot_I"][:, None, None]  # intensity Poisson noise of each slice
    c = line["cross"][:, None, None]        # cross Poisson noise of each slice
    W = window(config)
    k_grid, mu, k_perp = expectation.k_grid(L, n)
    P_LN = expectation.grid_lognormal_pk(P_G, L, n)
    white = np.ones_like(k_grid)
    # the smoothing of the intensity map: D(k) on each Fourier mode
    s_par, s_perp = intensity.smoothing_lengths(config)
    D = expectation.gaussian_damping(L, n, s_par, s_perp)

    def E(P, removed, W1, W2=None):
        return expectation.expected_multipoles(P, L, *bins, removed, W1, W2)

    # n_gal is divided by the expected mean density of its slice, so its
    # signal loses only k = 0 and its noise nothing (with a min_flux mesh by
    # the measured one: all k_perp = 0, see below); intensity and cross lose
    # all k_perp = 0. The intensity map is smoothed (D^2 for its signal and
    # Poisson noise, D for the cross); the pixel noise is added after the
    # smoothing and is white.
    measured_mean = intensity.min_flux_is_mesh(config)
    k, *n_gal = E(P_LN, (k_perp if measured_mean else k_grid) == 0, W)
    _, *intensity_P = E(P_LN * D**2, k_perp == 0, W * I)
    _, *noise_intensity = E(D**2, k_perp == 0, W * np.sqrt(shot_I))
    V_cell = (L / n) ** 3
    pixel = expectation.slice_mean_white_noise(W, pixel_noise_variance(config) * V_cell, n)
    noise_intensity = np.add(noise_intensity, expectation.bin_multipoles(pixel, k_grid, mu, *bins)[1:])
    _, *cross = E(P_LN * D, k_perp == 0, W * I, W)
    _, *noise_cross = E(D, k_perp == 0, W * c, W)
    # the mean of each slice after the smoothing along the line of sight
    k_par = 2 * np.pi * np.fft.rfftfreq(n, d=L / n)
    I_per_slice = np.fft.irfft(np.fft.rfft(line["I"]) * np.exp(-(k_par * s_par) ** 2 / 2), n=n)
    result = {"config": config_name, "I_mean": np.mean(I), "I_per_slice": I_per_slice,
              "n_bar": line["n_bar"], "P_LN": P_LN, "low_k": k < np.pi * n / L / 2,
              "noise_n_gal_weights": np.mean(np.broadcast_to(W, (n, n, n)) ** 2, axis=(1, 2)) / L**3}
    # the multipoles of a white noise of power 1 (on the grid its quadrupole is
    # not quite 0), and the expected n_gal noise, white with power mean(W^2 / n_bar)
    result["white_P0"], result["white_P2"] = expectation.bin_multipoles(white, k_grid, mu, *bins)[1:]
    noise_n_gal = np.mean(W**2 / line["n_bar"][:, None, None])
    result["noise_n_gal_P0"], result["noise_n_gal_P2"] = noise_n_gal * result["white_P0"], noise_n_gal * result["white_P2"]
    if measured_mean:
        # the n_gal noise per unit power in slice i: white noise in slice i
        # with its slice mean subtracted, through the window; shape (n, 2, bins)
        def slice_noise(i):
            a2 = np.zeros((n, 1, 1))
            a2[i] = 1.0
            return expectation.bin_multipoles(expectation.slice_mean_white_noise(W, a2, n),
                                              k_grid, mu, *bins)[1:]
        result["noise_n_gal_slices"] = np.array([slice_noise(i) for i in range(n)])
        # with the expected mean density n_bar_i the power is 1 / n_bar_i
        result["noise_n_gal_P0"], result["noise_n_gal_P2"] = np.einsum(
            "i,imb->mb", 1 / line["n_bar"], result["noise_n_gal_slices"])
    for name, P in [("n_gal", n_gal), ("intensity", intensity_P), ("cross", cross),
                    ("noise_intensity", noise_intensity), ("noise_cross", noise_cross)]:
        result[name + "_P0"], result[name + "_P2"] = P
    return result


def n_gal_signal(ens, expected):
    """n_gal monopole and quadrupole minus each realization's Poisson noise.
    The field is divided by the expected mean density n_bar_i of each slice
    i, so its noise is white: sum over slices of mean(W^2 in slice i) N_i /
    (n_bar_i^2 V), with N_i the realized number of galaxies in the slice.
    With a min_flux mesh the field is divided by the measured mean density
    N_i / V_slice, so the noise power of slice i is V_slice / N_i."""
    if "noise_n_gal_slices" in expected:
        V_slice = np.prod(ens["box_size"][0]) / len(expected["n_bar"])
        noise = np.einsum("ri,imb->mrb", V_slice / ens["n_gal_per_slice"], expected["noise_n_gal_slices"])
        return ens["n_gal_P0"] - noise[0], ens["n_gal_P2"] - noise[1]
    noise = ((ens["n_gal_per_slice"] / expected["n_bar"] ** 2) @ expected["noise_n_gal_weights"])[:, None]
    return (ens["n_gal_P0"] - noise * expected["white_P0"],
            ens["n_gal_P2"] - noise * expected["white_P2"])


def intensity_signal(ens, expected):
    """Intensity multipoles in physical units (times the squared intensity the
    map was divided by) minus the expected Poisson noise."""
    Ibar2 = ens["mean_intensity"][:, None] ** 2
    return (Ibar2 * ens["intensity_P0"] - expected["noise_intensity_P0"],
            Ibar2 * ens["intensity_P2"] - expected["noise_intensity_P2"])


def cross_signal(ens, expected):
    """Cross multipoles in physical units minus the expected Poisson noise."""
    Ibar = ens["mean_intensity"][:, None]
    return (Ibar * ens["cross_P0"] - expected["noise_cross_P0"],
            Ibar * ens["cross_P2"] - expected["noise_cross_P2"])


def p_values(X, mu, low_k, amplitude):
    """Hotelling, per-bin and (for monopoles) amplitude p-values in the low-k bins."""
    X, mu = X[:, low_k], mu[low_k]
    p = {"Hotelling": stats.hotelling(X, mu)[1], "per bin": stats.per_bin(X, mu)[1]}
    if amplitude:
        p["amplitude"] = stats.amplitude(X, mu)[2]
    return p


@pytest.mark.statistical
def test_galaxy_count(check):
    # the mean number of galaxies is the expected n_bar V (a t test); the mask
    # does not change the catalog, so config 1 is enough
    def test(ens):
        ratio = ens["N_gal"] / ens["N_exp"]
        return {"t test": stats.hotelling(ratio[:, None], [1.0])[1]}
    check("realspace_unsmoothed", test)


@pytest.mark.statistical
def test_mean_intensity(check, expected):
    # the mean of the intensity map over the box is the average of the slices' K(z) rho_L
    def test(ens):
        return {"t test": stats.hotelling(ens["intensity_mean"][:, None], [expected["I_mean"]])[1]}
    check(expected["config"], test)


@pytest.mark.fast
def test_stored_mean_intensity(expected):
    # SIMPLE divides the intensity map by mean_intensity, the mean over the
    # slices of K(z) rho_L, so the stored value must be the expected one (in
    # single-redshift mode it was 25% low before SIMPLE #17). With a min_flux
    # mesh it divides by the measured mean of each realization's map instead.
    reference = load_reference(expected["config"])
    stored = reference["mean_intensity"]
    if intensity.min_flux_is_mesh(load_config(expected["config"])):
        np.testing.assert_allclose(stored, reference["intensity_mean"], rtol=1e-6)
        return
    assert np.max(np.abs(stored / expected["I_mean"] - 1)) < 1e-4


def per_slice_p_values(X, mu):
    """Per-bin and amplitude p-values for one value per slice. With 64 slices
    and 50 realizations there are too few realizations for Hotelling's test."""
    return {"per bin": stats.per_bin(X, mu)[1], "amplitude": stats.amplitude(X, mu)[2]}


@pytest.mark.statistical
def test_galaxies_per_slice(check, expected):
    # the number of galaxies in the galaxy map (all or detected) in each
    # slice is the expected density n_bar of the slice times its volume
    def test(ens):
        V_slice = np.prod(ens["box_size"][0]) / len(expected["n_bar"])
        return per_slice_p_values(ens["n_gal_per_slice"], expected["n_bar"] * V_slice)
    check(expected["config"], test)


@pytest.mark.statistical
def test_mean_intensity_per_slice(check, expected):
    # the mean of the intensity map in each slice is K(z) rho_L averaged over
    # the slice, smoothed along the line of sight like the map
    def test(ens):
        return per_slice_p_values(ens["intensity_per_slice"], expected["I_per_slice"])
    check(expected["config"], test)


SIGNALS = {"n_gal": n_gal_signal, "intensity": intensity_signal, "cross": cross_signal}


@pytest.mark.statistical
@pytest.mark.parametrize("tracer", ["n_gal", "intensity", "cross"])
@pytest.mark.parametrize("multipole", [0, 2])
def test_multipole(check, expected, tracer, multipole):
    # In real space the quadrupoles are small, so there is no amplitude to fit.
    def test(ens):
        X = SIGNALS[tracer](ens, expected)[multipole // 2]
        return p_values(X, expected[f"{tracer}_P{multipole}"], expected["low_k"],
                        amplitude=multipole == 0)
    check(expected["config"], test)


def pk_3d_model_multipoles(expected, tracer, tmp_path, noise):
    """Monopole and quadrupole of SIMPLE's model (pk_3d_model.py), given P_LN
    instead of b^2 P_lin, in physical units; without Poisson and pixel noise
    if noise is False."""
    pk_3d_model = pytest.importorskip("simple.pk_3d_model")
    # the model reads a growth-rate table even without RSD; it is not used here
    np.savetxt(tmp_path / "fnu.txt", [[1e-5, 1.0], [10.0, 1.0]])
    config = dict(load_config(expected["config"]), out_dir=f"{tmp_path}/",
                  f_growth_filename=f"{tmp_path}/fnu.txt")
    model = pk_3d_model.Power_Spectrum_Model(config, out_filename=f"{tmp_path}/model.h5")
    model.get_kspec()
    if model.sigma_noise is None or not noise:
        model.sigma_noise = 0 * model.mean_intensity  # no pixel noise; None is not accepted
    model.Pm_kspec = expected["P_LN"] * model.Mpch**3
    if not noise:
        # a "modelled" Poisson noise of 0 for every tracer
        model.do_model_shot_noise = True
        model.im_shot_noise_model = model.ngal_shot_noise_model = 0 * model.Mpch**3
        model.cross_shot_noise_model = 0 * model.Mpch**3
    Ibar = model.mean_intensity.to_value(intensity_unit(config))
    unit = {"n_gal": 1, "intensity": Ibar**2, "cross": Ibar}[tracer]
    _, P0, P2 = getattr(model, f"get_{tracer}_model")()
    return unit * P0, unit * P2


# SIMPLE's model (19f81ce) ignores limit_ngal: it turns limit_ngal into a flux
# limit only in apply_selection_function, which the model does not call, so it
# models all galaxies instead of the detected ones. For realspace_limit_ngal
# the comparisons that depend on the selection are therefore expected to fail:
# the intensity and cross signal by 40 and 19 %, the n_gal and cross noise by
# 53 and 42 %, and the intensity noise raises a TypeError (min_flux is None).
# Not to be fixed in SIMPLE (decided 2026-10-30: limit_ngal is hardly used);
# strict, so that they fail if SIMPLE changes this.
LIMIT_NGAL_MODEL = pytest.mark.xfail(strict=True, raises=(AssertionError, TypeError),
                                     reason="pk_3d_model ignores limit_ngal (won't fix)")

# With a min_flux mesh (realspace_probabilistic) SIMPLE's mock divides the
# n_gal map by the measured slice means, which subtracts them before the mask,
# but SIMPLE's model (18264e6, PR #20) adds the n_gal Poisson noise as a flat
# P_shot after the window. So its n_gal noise is 2.7e-2 low in P0 at the
# lowest k (and 1.4e-1 of P0 in P2); with the slice means subtracted before
# the window it agrees to 3e-6. Open decision for Maja (divide the mock's
# n_gal by the expected n_bar instead, or model the slice means). Strict, so
# that it fails if SIMPLE changes this.
MESH_NGAL_NOISE = pytest.mark.xfail(strict=True, raises=AssertionError,
                                    reason="pk_3d_model's n_gal noise ignores the measured slice means")


@pytest.mark.fast
@pytest.mark.parametrize("tracer", ["n_gal", "intensity", "cross"])
def test_signal_matches_pk_3d_model(expected, tracer, tmp_path, request):
    # SIMPLE's own model, without noise, must give the expectation above.
    # The two differ only in the mean intensity and density of a slice:
    # SIMPLE takes them at the slice centre, intensity.py averages them over
    # the slice. For the undetected intensity, which falls by a factor 3.3
    # across the box, this changes P by 6e-5; elsewhere by less than 3e-5.
    # The n_gal signal does not depend on the selection.
    # For a min_flux mesh this needs SIMPLE #20 or later; before it, the model
    # stopped with an AxisError.
    if expected["config"] == "realspace_limit_ngal" and tracer != "n_gal":
        request.applymarker(LIMIT_NGAL_MODEL)
    P0, P2 = pk_3d_model_multipoles(expected, tracer, tmp_path, noise=False)
    E0, E2 = expected[f"{tracer}_P0"], expected[f"{tracer}_P2"]
    tolerance = 1e-4 if expected["config"] == "realspace_paper_small_undetected" else 3e-5
    assert np.max(np.abs(P0 - E0) / E0) < tolerance
    assert np.max(np.abs(P2 - E2) / E0) < tolerance


@pytest.mark.fast
@pytest.mark.parametrize("tracer", ["n_gal", "intensity", "cross"])
def test_noise_matches_pk_3d_model(expected, tracer, tmp_path, request):
    # The same for SIMPLE's noise (Poisson, and pixel noise for the
    # intensity). With a mask, the intensity and cross noise go through the
    # window after the k_perp = 0 modes are removed, as in the estimator
    # (SIMPLE b059471, PR #11, or later). For a T_b map this needs SIMPLE #18
    # or later; before it, the intensity Poisson noise stopped with a TypeError.
    # For a min_flux mesh it needs SIMPLE #20 or later.
    if expected["config"] == "realspace_limit_ngal":
        request.applymarker(LIMIT_NGAL_MODEL)
    if intensity.min_flux_is_mesh(load_config(expected["config"])) and tracer == "n_gal":
        request.applymarker(MESH_NGAL_NOISE)
    P0, P2 = np.subtract(pk_3d_model_multipoles(expected, tracer, tmp_path, noise=True),
                         pk_3d_model_multipoles(expected, tracer, tmp_path, noise=False))
    E0, E2 = expected[f"noise_{tracer}_P0"], expected[f"noise_{tracer}_P2"]
    # relative to the signal where the noise is 0 (undetected intensity x detected galaxies)
    scale = E0 if np.any(E0) else expected[f"{tracer}_P0"]
    assert np.max(np.abs(P0 - E0) / scale) < 3e-5
    assert np.max(np.abs(P2 - E2) / scale) < 3e-5

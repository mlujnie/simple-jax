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

SIMPLE divides the n_gal map by the expected mean density of each slice, for
every config. With a min_flux mesh (realspace_probabilistic) it divided by
the measured slice means up to SIMPLE 18264e6; since SIMPLE #21 (22eac18)
it divides by the expected ones, as here. It takes that density at the
slice centre, while the slice holds its average over the slice, so the
map's mean in slice i is r_i = n_bar_i / n_bar_map_i; the expectation has
W r as the galaxy map's window and n_bar_map in its noise. r_i - 1 is below
1e-4 for config 3's smooth flux limit; for the HETDEX table of the full
tier (test_paper.py) it raises the n_gal signal and noise by 3e-4. The
mean r_i - 1 that the window W r leaves in the map adds a fixed field
W (r - 1), whose power is left out: at most 2e-5 of the n_gal monopole and
9e-5 of it in the quadrupole there.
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


def compute_expected(config_name, reference=None):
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
    half the Nyquist frequency (low_k). The P_G table and the box come from
    the config's stored reference, or from `reference` (a dictionary with
    k_G, P_G and box_size as there) if it is given."""
    config = load_config(config_name)
    if reference is None:
        reference = load_reference(config_name)
    # the box (L_x, L_y, L_z) and the mesh (n_x, n_y, n_z), with cubic cells
    L, n = expectation.grid_of(reference["box_size"][0], config["N_mesh"])
    bins = (config["kmin"], config["kmax"], config["nkbin"])
    P_G = expectation.gaussian_power(reference["k_G"], reference["P_G"])
    line = intensity.line_weights(config)
    I = line["I"][:, None, None]            # mean intensity of each slice
    shot_I = line["shot_I"][:, None, None]  # intensity Poisson noise of each slice
    c = line["cross"][:, None, None]        # cross Poisson noise of each slice
    W = window(config)
    # the galaxy map is divided by n_bar at the slice centre, so its mean in
    # a slice is r = n_bar / n_bar_map instead of 1: its window is W r
    r = (line["n_bar"] / line["n_bar_map"])[:, None, None]
    k_grid, mu, k_perp = expectation.k_grid(L, n)
    P_LN = expectation.grid_lognormal_pk(P_G, L, n)
    white = np.ones_like(k_grid)
    # the smoothing of the intensity map: D(k) on each Fourier mode
    s_par, s_perp = intensity.smoothing_lengths(config)
    D = expectation.gaussian_damping(L, n, s_par, s_perp)

    def E(P, removed, W1, W2=None):
        return expectation.expected_multipoles(P, L, *bins, removed, W1, W2, n)

    # n_gal is divided by the expected mean density of its slice, so its
    # signal loses only k = 0 and its noise nothing; intensity and cross lose
    # all k_perp = 0. The intensity map is smoothed (D^2 for its signal and
    # Poisson noise, D for the cross); the pixel noise is added after the
    # smoothing and is white.
    k, *n_gal = E(P_LN, k_grid == 0, W * r)
    _, *intensity_P = E(P_LN * D**2, k_perp == 0, W * I)
    _, *noise_intensity = E(D**2, k_perp == 0, W * np.sqrt(shot_I))
    V_cell = np.prod(L / n)
    pixel = expectation.slice_mean_white_noise(W, pixel_noise_variance(config) * V_cell, n)
    noise_intensity = np.add(noise_intensity, expectation.bin_multipoles(pixel, k_grid, mu, *bins, n)[1:])
    _, *cross = E(P_LN * D, k_perp == 0, W * I, W * r)
    _, *noise_cross = E(D, k_perp == 0, W * c, W)  # c has the 1 / n_bar_map
    # the mean of each slice after the smoothing along the line of sight
    k_par = 2 * np.pi * np.fft.rfftfreq(n[0], d=L[0] / n[0])
    I_per_slice = np.fft.irfft(np.fft.rfft(line["I"]) * np.exp(-(k_par * s_par) ** 2 / 2), n=n[0])
    result = {"config": config_name, "I_mean": np.mean(I), "I_per_slice": I_per_slice,
              "n_bar": line["n_bar"], "n_bar_map": line["n_bar_map"], "P_LN": P_LN,
              "low_k": k < np.pi * n[0] / L[0] / 2,  # half the Nyquist frequency of the cubic cells
              "noise_n_gal_weights": np.mean(np.broadcast_to(W, n) ** 2, axis=(1, 2)) / np.prod(L)}
    # the multipoles of a white noise of power 1 (on the grid its quadrupole is
    # not quite 0), and the expected n_gal noise, white with power mean(W^2 n_bar / n_bar_map^2)
    result["white_P0"], result["white_P2"] = expectation.bin_multipoles(white, k_grid, mu, *bins, n)[1:]
    noise_n_gal = np.mean(W**2 * r / line["n_bar_map"][:, None, None])
    result["noise_n_gal_P0"], result["noise_n_gal_P2"] = noise_n_gal * result["white_P0"], noise_n_gal * result["white_P2"]
    for name, P in [("n_gal", n_gal), ("intensity", intensity_P), ("cross", cross),
                    ("noise_intensity", noise_intensity), ("noise_cross", noise_cross)]:
        result[name + "_P0"], result[name + "_P2"] = P
    return result


def n_gal_signal(ens, expected):
    """n_gal monopole and quadrupole minus each realization's Poisson noise.
    The field is divided by the expected mean density n_bar_map_i at the
    centre of each slice i, so its noise is white: sum over slices of
    mean(W^2 in slice i) N_i / (n_bar_map_i^2 V), with N_i the realized
    number of galaxies in the slice."""
    noise = ((ens["n_gal_per_slice"] / expected["n_bar_map"] ** 2) @ expected["noise_n_gal_weights"])[:, None]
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


@pytest.mark.fast
@pytest.mark.parametrize("tracer", ["n_gal", "intensity", "cross"])
def test_signal_matches_pk_3d_model(expected, tracer, tmp_path, request):
    # SIMPLE's own model, without noise, must give the expectation above.
    # The two differ only in the mean intensity and density of a slice:
    # SIMPLE takes them at the slice centre, intensity.py averages them over
    # the slice. For the undetected intensity, which falls by a factor 3.3
    # across the box, this changes P by 6e-5; elsewhere by less than 3e-5.
    # The n_gal signal depends on the selection only through the ratio r of
    # the slice-average to the slice-centre density (below 1e-4 here), so the
    # model's n_gal signal is right also for realspace_limit_ngal.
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
    # For a min_flux mesh it needs SIMPLE #20 or later, and for its n_gal
    # noise #21 or later (before it, the mock divided the n_gal map by the
    # measured slice means, which the model did not, and the model was 2.7e-2
    # low at the lowest k).
    if expected["config"] == "realspace_limit_ngal":
        request.applymarker(LIMIT_NGAL_MODEL)
    P0, P2 = np.subtract(pk_3d_model_multipoles(expected, tracer, tmp_path, noise=True),
                         pk_3d_model_multipoles(expected, tracer, tmp_path, noise=False))
    E0, E2 = expected[f"noise_{tracer}_P0"], expected[f"noise_{tracer}_P2"]
    # relative to the signal where the noise is 0 (undetected intensity x detected galaxies)
    scale = E0 if np.any(E0) else expected[f"{tracer}_P0"]
    assert np.max(np.abs(P0 - E0) / scale) < 3e-5
    assert np.max(np.abs(P2 - E2) / scale) < 3e-5


JAX_MODELS = {}  # (config, tracer): the multipoles of jax_model_multipoles


def jax_model_multipoles(expected, tracer):
    """Monopole and quadrupole of simple-jax's model (simple_jax.model.
    Power_Spectrum_Model), given P_LN instead of b^2 P_lin, in physical units:
    (signal P0, P2) and (noise P0, P2). The noise is the model with P_lin = 0,
    the signal the model with P_LN minus the noise."""
    pytest.importorskip("jax")  # skips the test without JAX
    from simple_jax.model import Power_Spectrum_Model

    key = (expected["config"], tracer)
    if key not in JAX_MODELS:
        model = Power_Spectrum_Model(load_config(expected["config"]))
        Ibar = float(model.slice_inputs()[-1])  # in intensity_unit, as model.unit
        unit = {"n_gal": 1, "intensity": Ibar**2, "cross": Ibar}[tracer]

        def multipoles(P):
            model.Plin = lambda k: P / model.bias**2  # P on the k grid
            return unit * np.array(model.get_model(tracer)[1:])

        noise = multipoles(0 * expected["P_LN"])
        JAX_MODELS[key] = multipoles(expected["P_LN"]) - noise, noise
    return JAX_MODELS[key]


@pytest.mark.fast
@pytest.mark.parametrize("tracer", ["n_gal", "intensity", "cross"])
def test_signal_matches_jax_model(expected, tracer):
    # simple-jax's model class, as test_signal_matches_pk_3d_model for
    # SIMPLE's, with the same tolerances. For realspace_limit_ngal it models
    # the flux limit that limit_ngal gives (SIMPLE's model ignores it, see
    # LIMIT_NGAL_MODEL), so it must pass there too.
    (P0, P2), _ = jax_model_multipoles(expected, tracer)
    E0, E2 = expected[f"{tracer}_P0"], expected[f"{tracer}_P2"]
    tolerance = 1e-4 if expected["config"] == "realspace_paper_small_undetected" else 3e-5
    assert np.max(np.abs(P0 - E0) / E0) < tolerance
    assert np.max(np.abs(P2 - E2) / E0) < tolerance


@pytest.mark.fast
@pytest.mark.parametrize("tracer", ["n_gal", "intensity", "cross"])
def test_noise_matches_jax_model(expected, tracer):
    # simple-jax's model class, as test_noise_matches_pk_3d_model for SIMPLE's
    _, (P0, P2) = jax_model_multipoles(expected, tracer)
    E0, E2 = expected[f"noise_{tracer}_P0"], expected[f"noise_{tracer}_P2"]
    scale = E0 if np.any(E0) else expected[f"{tracer}_P0"]
    assert np.max(np.abs(P0 - E0) / scale) < 3e-5
    assert np.max(np.abs(P2 - E2) / scale) < 3e-5


def jax_gaussian_power(config):
    """The P_G table of simple-jax's generator for the config (k_G, P_G, box
    in Mpc/h), in the form of a stored reference, for compute_expected."""
    from simple_jax import gaussian_power
    from simple_jax.simple_interface import LognormalIntensityMock

    mock = LognormalIntensityMock(config).mock
    pk = mock.generator_inputs()[0]
    k_G, P_G = gaussian_power.gaussian_power_tables(*pk, mock.bias)[1]
    return {"k_G": k_G, "P_G": P_G, "box_size": np.array([mock.box])}


@pytest.mark.fast
@pytest.mark.parametrize("config_name", ["realspace_unsmoothed", "realspace_paper_small_all",
                                         "realspace_non_cubic"])
def test_lognormal_P_model_matches_expectation(config_name):
    # Power_Spectrum_Model(..., lognormal_P=True) computes the grid-lognormal
    # P_LN itself, from the P_G table of simple-jax's generator, and uses it in
    # place of b^2 P_lin. Its multipoles (signal plus noise) must equal the
    # independent expectation of this module computed from the same table,
    # with the tolerances of test_signal_matches_jax_model. realspace_non_cubic
    # has three different box sides (384, 256, 320 Mpc/h), so a model that
    # mixes up the axes of the box fails here.
    pytest.importorskip("jax")
    from simple_jax.model import Power_Spectrum_Model

    config = load_config(config_name)
    E = compute_expected(config_name, jax_gaussian_power(config))
    model = Power_Spectrum_Model(config, lognormal_P=True)
    Ibar = float(model.slice_inputs()[-1])
    for tracer, unit in [("n_gal", 1), ("intensity", Ibar**2), ("cross", Ibar)]:
        _, P0, P2 = model.get_model(tracer)
        E0 = E[f"{tracer}_P0"] + E[f"noise_{tracer}_P0"]
        E2 = E[f"{tracer}_P2"] + E[f"noise_{tracer}_P2"]
        assert np.max(np.abs(unit * P0 - E0) / E0) < 3e-5, tracer
        assert np.max(np.abs(unit * P2 - E2) / E0) < 3e-5, tracer


@pytest.mark.fast
def test_lognormal_P_default_and_refused():
    # the default is b^2 P_lin, as SIMPLE's model; P_LN is the real-space
    # power spectrum of the lognormal field, so it is refused with RSD
    pytest.importorskip("jax")
    from simple_jax.model import Power_Spectrum_Model

    config = load_config("realspace_unsmoothed")
    assert Power_Spectrum_Model(config).lognormal_P is False
    with pytest.raises(ValueError, match="real space"):
        Power_Spectrum_Model(dict(config, RSD=True), lognormal_P=True)
    # P_LN is computed on the mesh, which is the generator's grid. A mesh
    # whose cells are not cubic is refused for every model, as for a mock
    # (test_box_geometry.py): 16 Mpc/h cells along z, and 0.49 L on 32 cells
    box_size = Power_Spectrum_Model(config).box_size * np.array([1, 1, 0.49])
    for changes in [dict(N_mesh=[64, 64, 32]), dict(box_size=box_size, N_mesh=[64, 64, 32])]:
        for lognormal_P in [False, True]:
            with pytest.raises(ValueError, match="cubic cells"):
                Power_Spectrum_Model(dict(config, **changes), lognormal_P=lognormal_P)

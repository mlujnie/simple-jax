"""The real-space configs, each with all galaxies and no selection, noise or
smoothing:

realspace_unsmoothed  (config 1) no mask
realspace_masked      (config 2) config 1 with a HETDEX-like mask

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

SIMPLE subtracts the mean of each slice from the intensity map and then
multiplies the maps by the mask. So the expectation removes the k_perp = 0
modes before the window, for the signal and for the Poisson noise (see
expectation.expected_multipoles).
"""
import h5py
import numpy as np
import pytest

from validation import expectation, intensity, stats
from validation.backends import I_UNIT
from validation.configs import load_config
from validation.ensemble import load_reference

CONFIGS = ["realspace_unsmoothed", "realspace_masked"]


def window(config):
    """The config's mask (SIMPLE's obs_mask), or 1 if it has none."""
    if "obs_mask" not in config:
        return 1.0
    with h5py.File(config["obs_mask"], "r") as f:
        return f["mask"][:]


@pytest.fixture(scope="module", params=CONFIGS)
def expected(request):
    """For one config: the expected multipoles without noise of n_gal
    (n_gal_P0, n_gal_P2), intensity (intensity_P0, _P2, in I_UNIT^2 (Mpc/h)^3)
    and cross (cross_P0, _P2, in I_UNIT (Mpc/h)^3); the multipoles of their
    Poisson noise (noise_<tracer>_P0, _P2), where that of n_gal is for a
    noise power of 1 (it is scaled per realization); the mean intensity of
    the box (I_mean); the mean galaxy density (n_bar); the grid-lognormal
    P_LN on the rfft half grid; and which bins are below half the Nyquist
    frequency (low_k)."""
    config = load_config(request.param)
    reference = load_reference(request.param)
    L = reference["box_size"][0][0]
    n = config["N_mesh"][0]
    bins = (config["kmin"], config["kmax"], config["nkbin"])
    P_G = expectation.gaussian_power(reference["k_G"], reference["P_G"])
    line = intensity.line_weights(config)
    I = line["I"][:, None, None]            # mean intensity of each slice
    shot_I = line["shot_I"][:, None, None]  # intensity Poisson noise of each slice
    W = window(config)
    k_grid, mu, k_perp = expectation.k_grid(L, n)
    P_LN = expectation.grid_lognormal_pk(P_G, L, n)
    white = np.ones_like(k_grid)

    def E(P, removed, W1, W2=None):
        return expectation.expected_multipoles(P, L, *bins, removed, W1, W2)

    # n_gal is divided by the expected mean density, so its signal loses only
    # k = 0 and its noise nothing; intensity and cross lose all k_perp = 0
    k, *n_gal = E(P_LN, k_grid == 0, W)
    _, *noise_n_gal = E(white, False, W)
    _, *intensity_P = E(P_LN, k_perp == 0, W * I)
    _, *noise_intensity = E(white, k_perp == 0, W * np.sqrt(shot_I))
    # the cross noise of each cell is I / n_bar
    _, *cross = E(P_LN, k_perp == 0, W * I, W)
    _, *noise_cross = E(white, k_perp == 0, W * I / line["n_bar"], W)
    result = {"config": request.param, "I_mean": np.mean(I), "n_bar": line["n_bar"], "P_LN": P_LN,
              "low_k": k < np.pi * n / L / 2}
    for name, P in [("n_gal", n_gal), ("intensity", intensity_P), ("cross", cross),
                    ("noise_n_gal", noise_n_gal), ("noise_intensity", noise_intensity),
                    ("noise_cross", noise_cross)]:
        result[name + "_P0"], result[name + "_P2"] = P
    return result


def n_gal_signal(ens, expected):
    """n_gal monopole and quadrupole minus each realization's Poisson noise
    V N_gal / N_exp^2 (the field is divided by the expected mean density),
    times the multipoles of a white noise of power 1 after the mask."""
    V = np.prod(ens["box_size"], axis=1)
    shot = (V * ens["N_gal"] / ens["N_exp"] ** 2)[:, None]
    return (ens["n_gal_P0"] - shot * expected["noise_n_gal_P0"],
            ens["n_gal_P2"] - shot * expected["noise_n_gal_P2"])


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
    instead of b^2 P_lin, in physical units; without Poisson noise if noise is False."""
    pk_3d_model = pytest.importorskip("simple.pk_3d_model")
    # the model reads a growth-rate table even without RSD; it is not used here
    np.savetxt(tmp_path / "fnu.txt", [[1e-5, 1.0], [10.0, 1.0]])
    config = dict(load_config(expected["config"]), out_dir=f"{tmp_path}/",
                  f_growth_filename=f"{tmp_path}/fnu.txt")
    model = pk_3d_model.Power_Spectrum_Model(config, out_filename=f"{tmp_path}/model.h5")
    model.get_kspec()
    model.sigma_noise = 0 * model.mean_intensity  # no noise; None is not accepted
    model.Pm_kspec = expected["P_LN"] * model.Mpch**3
    if not noise:
        # a "modelled" Poisson noise of 0 for every tracer
        model.do_model_shot_noise = True
        model.im_shot_noise_model = model.ngal_shot_noise_model = 0 * model.Mpch**3
        model.cross_shot_noise_model = 0 * model.Mpch**3
    Ibar = model.mean_intensity.to_value(I_UNIT)
    unit = {"n_gal": 1, "intensity": Ibar**2, "cross": Ibar}[tracer]
    _, P0, P2 = getattr(model, f"get_{tracer}_model")()
    return unit * P0, unit * P2


@pytest.mark.fast
@pytest.mark.parametrize("tracer", ["n_gal", "intensity", "cross"])
def test_signal_matches_pk_3d_model(expected, tracer, tmp_path):
    # SIMPLE's own model, without Poisson noise, must give the expectation
    # above. The two differ only in the mean intensity of a slice: SIMPLE
    # takes it at the slice centre, intensity.py averages it over the slice,
    # which changes P by about 1e-5.
    P0, P2 = pk_3d_model_multipoles(expected, tracer, tmp_path, noise=False)
    E0, E2 = expected[f"{tracer}_P0"], expected[f"{tracer}_P2"]
    assert np.max(np.abs(P0 - E0) / E0) < 3e-5
    assert np.max(np.abs(P2 - E2) / E0) < 3e-5


@pytest.mark.fast
@pytest.mark.parametrize("tracer", ["n_gal", "intensity", "cross"])
def test_noise_matches_pk_3d_model(expected, tracer, tmp_path, request):
    # The same for SIMPLE's Poisson noise. With a mask, SIMPLE's model adds the
    # intensity and cross noise after the window and sets it to zero at
    # k_perp = 0, but the estimator removes these modes before the mask; a
    # strict xfail, so that it shows when SIMPLE changes this.
    if expected["config"] == "realspace_masked" and tracer != "n_gal":
        request.applymarker(pytest.mark.xfail(strict=True, reason="pk_3d_model adds the noise after the window"))
    P0, P2 = np.subtract(pk_3d_model_multipoles(expected, tracer, tmp_path, noise=True),
                         pk_3d_model_multipoles(expected, tracer, tmp_path, noise=False))
    scale = 1 / expected["n_bar"] if tracer == "n_gal" else 1  # n_gal noise is for a power of 1
    E0, E2 = scale * expected[f"noise_{tracer}_P0"], scale * expected[f"noise_{tracer}_P2"]
    assert np.max(np.abs(P0 - E0) / E0) < 3e-5
    assert np.max(np.abs(P2 - E2) / E0) < 3e-5

"""Config 1 (realspace_unsmoothed): all galaxies in real space, with no
selection, noise, mask or smoothing.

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
function contains the mean intensity I(x) of each slice, evaluated on the grid
with the grid-lognormal P_LN.
"""
import numpy as np
import pytest

from validation import expectation, intensity, stats
from validation.backends import I_UNIT
from validation.configs import load_config
from validation.ensemble import load_reference

CONFIG = "realspace_unsmoothed"


@pytest.fixture(scope="module")
def expected():
    """The expected multipoles without shot noise of n_gal (n_gal_P0, n_gal_P2),
    intensity (intensity_P0, _P2, in I_UNIT^2 (Mpc/h)^3) and cross
    (cross_P0, _P2, in I_UNIT (Mpc/h)^3);
    the multipoles of a white noise of power 1 (W0, W2), and of one without
    the k_perp = 0 modes that the intensity estimator removes (Wp0, Wp2); the
    mean intensity of the box (I_mean) and the intensity Poisson noise
    (shot_I); the mean galaxy density (n_bar); the grid-lognormal P_LN on the
    rfft half grid; and which bins are below half the Nyquist frequency (low_k)."""
    config = load_config(CONFIG)
    reference = load_reference(CONFIG)
    L = reference["box_size"][0][0]
    n = config["N_mesh"][0]
    bins = (config["kmin"], config["kmax"], config["nkbin"])
    P_G = expectation.gaussian_power(reference["k_G"], reference["P_G"])
    line = intensity.line_weights(config)
    I = line["I"]

    k, E0, E2 = expectation.expected_multipoles(P_G, L, n, *bins)
    _, I0, I2 = expectation.expected_multipoles(P_G, L, n, *bins, remove_k_perp_0=True,
                                                w1=I, w2=I)
    _, X0, X2 = expectation.expected_multipoles(P_G, L, n, *bins, remove_k_perp_0=True,
                                                w1=I, w2=np.ones(n))
    k_grid, mu, k_perp = expectation.k_grid(L, n)
    _, W0, W2 = expectation.bin_multipoles(np.ones_like(k_grid), k_grid, mu, *bins)
    _, Wp0, Wp2 = expectation.bin_multipoles((k_perp > 0) * 1.0, k_grid, mu, *bins)
    k_Nyquist = np.pi * n / L
    return {"n_gal_P0": E0, "n_gal_P2": E2, "intensity_P0": I0, "intensity_P2": I2,
            "cross_P0": X0, "cross_P2": X2, "W0": W0, "W2": W2, "Wp0": Wp0, "Wp2": Wp2,
            "I_mean": np.mean(I), "shot_I": line["shot_I"], "n_bar": line["n_bar"],
            "P_LN": expectation.grid_lognormal_pk(P_G, L, n), "low_k": k < k_Nyquist / 2}


def n_gal_signal(ens, expected):
    """n_gal monopole and quadrupole minus each realization's Poisson noise
    V N_gal / N_exp^2 (the field is divided by the expected mean density). On
    the grid a white noise also has a small quadrupole, W2 times its power."""
    V = np.prod(ens["box_size"], axis=1)
    shot = (V * ens["N_gal"] / ens["N_exp"] ** 2)[:, None]
    return ens["n_gal_P0"] - shot * expected["W0"], ens["n_gal_P2"] - shot * expected["W2"]


def intensity_signal(ens, expected):
    """Intensity multipoles in physical units (times the squared intensity the
    map was divided by) minus the expected Poisson noise, the box average of
    K(z)^2 int L^2 phi dL (see intensity.line_weights)."""
    Ibar2 = ens["mean_intensity"][:, None] ** 2
    shot = expected["shot_I"]
    return (Ibar2 * ens["intensity_P0"] - shot * expected["Wp0"],
            Ibar2 * ens["intensity_P2"] - shot * expected["Wp2"])


def cross_signal(ens, expected):
    """Cross multipoles in physical units minus the expected Poisson noise
    I_mean / n_bar, where n_bar = N_exp / V is the density that the galaxy
    map is divided by."""
    Ibar = ens["mean_intensity"][:, None]
    V = np.prod(ens["box_size"], axis=1)
    shot = (expected["I_mean"] * V / ens["N_exp"])[:, None]
    return (Ibar * ens["cross_P0"] - shot * expected["Wp0"],
            Ibar * ens["cross_P2"] - shot * expected["Wp2"])


def p_values(X, mu, low_k, amplitude):
    """Hotelling, per-bin and (for monopoles) amplitude p-values in the low-k bins."""
    X, mu = X[:, low_k], mu[low_k]
    p = {"Hotelling": stats.hotelling(X, mu)[1], "per bin": stats.per_bin(X, mu)[1]}
    if amplitude:
        p["amplitude"] = stats.amplitude(X, mu)[2]
    return p


@pytest.mark.statistical
def test_galaxy_count(check):
    # the mean number of galaxies is the expected n_bar V (a t test)
    def test(ens):
        ratio = ens["N_gal"] / ens["N_exp"]
        return {"t test": stats.hotelling(ratio[:, None], [1.0])[1]}
    check(CONFIG, test)


@pytest.mark.statistical
def test_mean_intensity(check, expected):
    # the mean of the intensity map over the box is the average of the slices' K(z) rho_L
    def test(ens):
        return {"t test": stats.hotelling(ens["intensity_mean"][:, None], [expected["I_mean"]])[1]}
    check(CONFIG, test)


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
    check(CONFIG, test)


@pytest.mark.fast
@pytest.mark.parametrize("tracer", ["intensity", "cross"])
def test_expectation_matches_pk_3d_model(expected, tracer, tmp_path):
    # SIMPLE's own model (pk_3d_model.py), given P_LN instead of b^2 P_lin, must
    # give the expectation above, Poisson noise included. The two differ only
    # in the mean intensity of a slice: SIMPLE takes it at the slice centre,
    # intensity.py averages it over the slice, which changes P by about 1e-5.
    pk_3d_model = pytest.importorskip("simple.pk_3d_model")
    # the model reads a growth-rate table even without RSD; it is not used here
    np.savetxt(tmp_path / "fnu.txt", [[1e-5, 1.0], [10.0, 1.0]])
    config = dict(load_config(CONFIG), out_dir=f"{tmp_path}/", f_growth_filename=f"{tmp_path}/fnu.txt")
    model = pk_3d_model.Power_Spectrum_Model(config, out_filename=f"{tmp_path}/model.h5")
    model.get_kspec()
    model.sigma_noise = 0 * model.mean_intensity  # no noise; None is not accepted
    model.Pm_kspec = expected["P_LN"] * model.Mpch**3
    Ibar = model.mean_intensity.to_value(I_UNIT)

    if tracer == "intensity":
        _, P0, P2 = model.get_intensity_model()
        P0, P2, shot = Ibar**2 * P0, Ibar**2 * P2, expected["shot_I"]
    else:
        _, P0, P2 = model.get_cross_model()
        P0, P2, shot = Ibar * P0, Ibar * P2, expected["I_mean"] / expected["n_bar"]
    E0 = expected[f"{tracer}_P0"] + shot * expected["Wp0"]
    E2 = expected[f"{tracer}_P2"] + shot * expected["Wp2"]
    assert np.max(np.abs(P0 - E0) / E0) < 3e-5
    assert np.max(np.abs(P2 - E2) / E0) < 3e-5

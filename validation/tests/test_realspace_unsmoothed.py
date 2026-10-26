"""Config 1 (realspace_unsmoothed): all galaxies in real space, with no
selection, noise, mask or smoothing.

The n_gal power spectrum is tested against the grid-lognormal expectation
(validation/expectation.py), computed from the P_G table in the stored
reference, so that a wrong P_G in a new generator cannot hide itself. Only
the bins below half the Nyquist frequency are tested (18 bins): with 50
realizations, Hotelling's test fails a correct code too often when the number
of bins comes close to the number of realizations.
"""
import numpy as np
import pytest

from validation import expectation, stats
from validation.configs import load_config
from validation.ensemble import load_reference

pytestmark = pytest.mark.statistical

CONFIG = "realspace_unsmoothed"


@pytest.fixture(scope="module")
def expected():
    """The expected n_gal multipoles without shot noise (E0, E2), the
    multipoles of a white noise of power 1 in the same bins (W0, W2), and
    which bins are below half the Nyquist frequency (low_k)."""
    config = load_config(CONFIG)
    reference = load_reference(CONFIG)
    L = reference["box_size"][0][0]
    n = config["N_mesh"][0]
    bins = (config["kmin"], config["kmax"], config["nkbin"])
    P_G = expectation.gaussian_power(reference["k_G"], reference["P_G"])
    k, E0, E2 = expectation.expected_multipoles(P_G, L, n, *bins)
    k_grid, mu, _ = expectation.k_grid(L, n)
    _, W0, W2 = expectation.bin_multipoles(np.ones_like(k_grid), k_grid, mu, *bins)
    k_Nyquist = np.pi * n / L
    return {"E0": E0, "E2": E2, "W0": W0, "W2": W2, "low_k": k < k_Nyquist / 2}


def n_gal_signal(ens, expected):
    """n_gal monopole and quadrupole minus each realization's Poisson noise
    V N_gal / N_exp^2 (the field is divided by the expected mean density). On
    the grid a white noise also has a small quadrupole, W2 times its power."""
    V = np.prod(ens["box_size"], axis=1)
    shot = (V * ens["N_gal"] / ens["N_exp"] ** 2)[:, None]
    return ens["n_gal_P0"] - shot * expected["W0"], ens["n_gal_P2"] - shot * expected["W2"]


def test_galaxy_count(check):
    # the mean number of galaxies is the expected n_bar V (a t test)
    def p_values(ens):
        ratio = ens["N_gal"] / ens["N_exp"]
        return {"t test": stats.hotelling(ratio[:, None], [1.0])[1]}
    check(CONFIG, p_values)


def test_n_gal_monopole(check, expected):
    def p_values(ens):
        low_k = expected["low_k"]
        X, mu = n_gal_signal(ens, expected)[0][:, low_k], expected["E0"][low_k]
        return {"Hotelling": stats.hotelling(X, mu)[1],
                "per bin": stats.per_bin(X, mu)[1],
                "amplitude": stats.amplitude(X, mu)[2]}
    check(CONFIG, p_values)


def test_n_gal_quadrupole(check, expected):
    # In real space the quadrupole is small, so there is no amplitude to fit.
    def p_values(ens):
        low_k = expected["low_k"]
        X, mu = n_gal_signal(ens, expected)[1][:, low_k], expected["E2"][low_k]
        return {"Hotelling": stats.hotelling(X, mu)[1],
                "per bin": stats.per_bin(X, mu)[1]}
    check(CONFIG, p_values)

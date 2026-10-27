"""The expected line intensity of a config along the line of sight.

A galaxy of luminosity L at redshift z adds the specific intensity

    I_lambda = K(z) L / V_cell,   K(z) = c / (4 pi lambda_0 H(z) (1 + z)^2 sr)

to its cell, where lambda_0 is the rest-frame wavelength of the line
(Lujan Niemeyer, Bernal & Komatsu 2023, ApJ 958, 4, Eq. 4). So the mean
intensity at redshift z is K(z) rho_L, where rho_L = int L phi(L) dL is the
comoving luminosity density.

The box spans a range of redshifts along the line of sight (the x axis), so
the mean intensity changes from slice to slice: in config 1 by a factor 1.8.
The expected power spectrum then has this mean intensity in its window
function (same paper, Eqs. 11 and 13, as in SIMPLE's
pk_3d_model.get_intensity_model). Here it is evaluated on the grid with the
grid-lognormal P_LN (see grid_lognormal_pk). The mean intensities are computed
here without SIMPLE's code, so that the mean of SIMPLE's intensity map can be
tested against them.
"""
import astropy.constants as const
import astropy.units as u
import numpy as np
from astropy.cosmology import Cosmology
from scipy.integrate import trapezoid
from scipy.interpolate import interp1d
from scipy.optimize import brentq

from validation.backends import I_UNIT


def evaluate(value, cosmo=None):
    """A config entry written as Python, like '1215.67 * u.angstrom', as
    SIMPLE evaluates it. Other values are returned as they are."""
    if isinstance(value, str):
        return eval(value, {"np": np, "u": u, "cosmo": cosmo})
    return value


def luminosity_moments(config):
    """The integrals of L^m phi(L) dL from Lmin to Lmax for m = 0, 1, 2:
    n_bar, rho_L and rho_L2, in Mpc^-3 times (erg/s)^m.

    phi is the config's table, interpolated linearly in log L and log phi and
    extrapolated beyond the table, as SIMPLE does. Lmax = inf means
    1e10 Lmin, as in SIMPLE.
    """
    L_unit = evaluate(config["luminosity_unit"]).to_value(u.erg / u.s)
    L_table, phi_table = np.loadtxt(config["luminosity_function"], delimiter=",",
                                    skiprows=1, unpack=True)
    log_phi = interp1d(np.log(L_table), np.log(phi_table), fill_value="extrapolate")

    Lmin = evaluate(config["Lmin"]).to_value(u.erg / u.s) / L_unit
    Lmax = evaluate(config["Lmax"]).to_value(u.erg / u.s) / L_unit
    if not np.isfinite(Lmax):
        Lmax = 1e10 * Lmin
    # integrate over ln L, on a grid much finer than the table
    ln_L = np.linspace(np.log(Lmin), np.log(Lmax), 200001)
    phi = np.exp(log_phi(ln_L))
    return [trapezoid(np.exp((m + 1) * ln_L) * phi, ln_L) * L_unit**m for m in (0, 1, 2)]


def slice_redshifts(config, cosmo, n_sub=32):
    """Redshifts of n_sub points spread evenly over each slice along the line
    of sight, shape (n, n_sub). As in SIMPLE, the box spans the comoving
    distances from chi(z - dz) to chi(z + dz), with dz such that this is the
    length of the box."""
    z = config["redshift"]
    L = evaluate(config["box_size"], cosmo)[0].to_value(u.Mpc)
    n = config["N_mesh"][0]

    def chi(z):
        return cosmo.comoving_distance(z).to_value(u.Mpc)

    dz = brentq(lambda dz: chi(z + dz) - chi(z - dz) - L, 0.0, z)
    chi_points = chi(z - dz) + L / n * (np.arange(n)[:, None] + (np.arange(n_sub) + 0.5) / n_sub)
    z_grid = np.linspace(z - dz - 0.01, z + dz + 0.01, 10001)
    return np.interp(chi_points, chi(z_grid), z_grid)


def line_weights(config):
    """The expected intensity map of a config in physical units, I_UNIT:

    I       mean intensity of each slice along the line of sight, (n,): the
            average of K(z) rho_L over the slice, because the galaxies are
            spread evenly within their cells
    shot_I  Poisson noise power of the intensity map in each slice, (n,): the
            average of K(z)^2 over the slice times rho_L2, in I_UNIT^2 (Mpc/h)^3
    n_bar   mean galaxy density from the luminosity function, in (h/Mpc)^3
    """
    cosmo = Cosmology.read(config["cosmology"], format="ascii.ecsv")
    n_bar, rho_L, rho_L2 = luminosity_moments(config)
    lambda_0 = evaluate(config["lambda_restframe"])

    z = slice_redshifts(config, cosmo)
    # K(z) for a luminosity density of 1 erg/s/Mpc^3
    K = (const.c / (4 * np.pi * u.sr * lambda_0 * cosmo.H(z) * (1 + z) ** 2)
         * u.erg / u.s / u.Mpc**3).to_value(I_UNIT)
    h = cosmo.h
    return {
        "I": K.mean(axis=1) * rho_L,
        "shot_I": np.mean(K**2, axis=1) * rho_L2 * h**3,  # Mpc^3 = h^3 (Mpc/h)^3
        "n_bar": n_bar / h**3,
    }

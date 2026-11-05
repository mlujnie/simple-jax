"""The expected line intensity of a config along the line of sight.

A galaxy of luminosity L at redshift z adds the specific intensity

    I_lambda = K(z) L / V_cell,   K(z) = c / (4 pi lambda_0 H(z) (1 + z)^2 sr)

to its cell, where lambda_0 is the rest-frame wavelength of the line
(Lujan Niemeyer, Bernal & Komatsu 2023, ApJ 958, 4; Eq. 4 of arXiv:2307.08475
v3, which has the (1 + z)^-2; see also the erratum in SIMPLE's README). So the
mean intensity at redshift z is K(z) rho_L, where rho_L = int L phi(L) dL is
the comoving luminosity density. If the map is a brightness temperature, K(z)
is the temperature of rho_L = 1 instead (see line_factor).

The box spans a range of redshifts along the line of sight (the x axis), so
the mean intensity changes from slice to slice: in config 1 by a factor 1.8.
With single_redshift, SIMPLE puts every galaxy at the box's redshift, and the
mean intensity is the same in every slice.
The expected power spectrum then has this mean intensity in its window
function (same paper, Eqs. 11 and 13, as in SIMPLE's
pk_3d_model.get_intensity_model). Here it is evaluated on the grid with the
grid-lognormal P_LN (see grid_lognormal_pk). The mean intensities are computed
here without SIMPLE's code, so that the mean of SIMPLE's intensity map can be
tested against them.
"""
import os

import astropy.constants as const
import astropy.units as u
import h5py
import numpy as np
from astropy.cosmology import Cosmology
from astropy.table import Table
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import interp1d
from scipy.optimize import brentq

from validation.backends import I_UNIT, intensity_unit  # noqa: F401 (tests import I_UNIT from here)


def evaluate(value, cosmo=None):
    """A config entry written as Python, like '1215.67 * u.angstrom', as
    SIMPLE evaluates it. Other values are returned as they are."""
    if isinstance(value, str):
        return eval(value, {"np": np, "u": u, "cosmo": cosmo})
    return value


def luminosity_moments(config):
    """The integrals of L^m phi(L) dL for m = 0, 1, 2 over [L_low, L_high]:
    n_bar, rho_L and rho_L2, in Mpc^-3 times (erg/s)^m. Returns a function
    moments(L_low, L_high) of luminosities in erg/s (arrays of any shape),
    which clips them to [Lmin, Lmax] and returns the three integrals.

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
    # integrate over ln L from Lmin, on a grid much finer than the table, and
    # keep the running integral, so that any range is a difference of two values
    ln_L = np.linspace(np.log(Lmin), np.log(Lmax), 200001)
    phi = np.exp(log_phi(ln_L))
    running = [cumulative_trapezoid(np.exp((m + 1) * ln_L) * phi, ln_L, initial=0) * L_unit**m
               for m in (0, 1, 2)]

    def moments(L_low, L_high):
        ln_low = np.log(np.clip(np.asarray(L_low) / L_unit, Lmin, Lmax))
        ln_high = np.log(np.clip(np.asarray(L_high) / L_unit, Lmin, Lmax))
        return [np.interp(ln_high, ln_L, R) - np.interp(ln_low, ln_L, R) for R in running]
    return moments


def luminosity_limits(config, z, selection, r=1.0):
    """The range [L_low, L_high] in erg/s of the galaxies of a selection
    ('all', 'detected' or 'undetected') at redshifts z. SIMPLE detects a
    galaxy if its flux L / (4 pi D_L^2) is above the flux limit S_lim at its
    redshift, so the limit is L_lim = 4 pi D_L(z)^2 S_lim(z) (see flux_limit).
    With a flux ratio r (see detection_thresholds), the limit is r L_lim."""
    if selection == "all":
        return 0 * z, np.inf + 0 * z
    cosmo = Cosmology.read(config["cosmology"], format="ascii.ecsv")
    L_lim = 4 * np.pi * cosmo.luminosity_distance(z).to_value(u.cm) ** 2 * flux_limit(config, cosmo)(z) * r
    if selection == "detected":
        return L_lim, np.inf + 0 * z
    if selection == "undetected":
        return 0 * z, L_lim
    raise ValueError(f"unknown galaxy selection {selection!r}")


def flux_limit(config, cosmo):
    """The flux limit S_lim(z) in erg/s/cm^2 of the config, as a function of z.

    min_flux    a table of redshift and min_flux, interpolated linearly and
                constant beyond its ends, as in SIMPLE; or a 3D mesh (an HDF5
                file), one S_lim per cell. Only a mesh that is the same in
                every cell of a slice is supported: then z must have the
                slices along its first axis, and S_lim is the slice's value
    limit_ngal  a target density n_lim of detected galaxies (a number): one
                S_lim for the whole box, such that the density of galaxies
                with L > 4 pi D_L(z)^2 S_lim, averaged over the box, is n_lim.
                SIMPLE averages over the slice centres instead, which
                changes the mean by 3e-6 for realspace_limit_ngal
    """
    if min_flux_is_mesh(config):
        with h5py.File(config["min_flux"], "r") as f:
            S = (f["min_flux"][:] * u.Unit(f["min_flux"].attrs["unit"])).to_value(u.erg / u.s / u.cm**2)
        if np.any(S != S[:, :1, :1]):
            raise NotImplementedError("a min_flux mesh that changes across a slice")

        def S_lim(z):
            if np.shape(z)[:1] != S.shape[:1]:
                raise ValueError("z must have the slices of the min_flux mesh along its first axis")
            return S[:, 0, 0].reshape((-1,) + (1,) * (np.ndim(z) - 1)) + 0 * np.asarray(z)
        return S_lim
    if "min_flux" in config:
        table = Table.read(config["min_flux"], format="ascii.ecsv")
        S = table["min_flux"].quantity.to_value(u.erg / u.s / u.cm**2)
        return interp1d(table["redshift"], S, bounds_error=False, fill_value=(S[0], S[-1]))
    if os.path.isfile(str(config["limit_ngal"])):  # SIMPLE also takes a table of z
        raise NotImplementedError("limit_ngal as a table of redshift")
    n_lim = evaluate(config["limit_ngal"], cosmo).to_value(u.Mpc**-3)
    moments = luminosity_moments(config)
    # 4 pi D_L^2 at points spread evenly over the box, in cm^2
    area = 4 * np.pi * cosmo.luminosity_distance(slice_redshifts(config, cosmo)).to_value(u.cm) ** 2

    def excess(ln_S):  # box mean of n(>L_lim) minus n_lim, falls with S
        return np.mean(moments(area * np.exp(ln_S), np.inf)[0]) - n_lim
    # between a limit below Lmin everywhere (n = n(>Lmin)) and one above 1e10 Lmin (n = 0)
    L_min = evaluate(config["Lmin"]).to_value(u.erg / u.s)
    S_lim = np.exp(brentq(excess, np.log(L_min / area.max()), np.log(1e10 * L_min / area.min()),
                          xtol=1e-12))
    return lambda z: S_lim + 0 * np.asarray(z)


def min_flux_is_mesh(config):
    """Whether the config's min_flux is a 3D mesh (an HDF5 file)."""
    return str(config.get("min_flux", "")).endswith(".h5")


def detection_thresholds(config):
    """SIMPLE's probabilistic selection as a mixture of hard flux limits.

    With a selection_function table, SIMPLE detects a galaxy whose flux is r
    times the limit of its cell with probability p(r), interpolated linearly
    in the table, 0 below it and 1 above it. This is the same as giving each
    galaxy its own threshold r_g, drawn with the distribution function p, and
    detecting it if r > r_g: P(r_g < r) = p(r). So every expected density and
    intensity is the average, over r_g, of its value for the hard flux limit
    r_g S_lim. Returns the thresholds r_g and their weights w (summing to 1):
    the steps of p on 3000 intervals of the table's range, at their middles,
    plus the jumps of p at the table's ends, if any. Without a table, the one
    threshold 1 (detected if the flux is above S_lim).
    """
    if "selection_function" not in config:
        return np.ones(1), np.ones(1)
    if not min_flux_is_mesh(config):  # SIMPLE ignores the table then
        raise NotImplementedError("SIMPLE uses selection_function only with a min_flux mesh")
    table = Table.read(config["selection_function"], format="csv")
    if np.any(np.diff(table["flux_ratio"]) <= 0):  # np.interp needs it sorted
        raise ValueError("selection_function: flux_ratio must increase")
    r = np.linspace(table["flux_ratio"][0], table["flux_ratio"][-1], 3001)
    p = np.interp(r, table["flux_ratio"], table["p"])
    return np.r_[r[0], (r[1:] + r[:-1]) / 2, r[-1]], np.r_[p[0], np.diff(p), 1 - p[-1]]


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


def line_factor(config, cosmo, z):
    """K(z): the mean intensity, in intensity_unit(config), that a luminosity
    density of 1 erg/s/Mpc^3 gives at redshift z.

    For I_lambda (the line given by lambda_restframe = lambda_0):
        K = c / (4 pi lambda_0 H(z) (1 + z)^2 sr).
    For a brightness temperature (the line given by nu_restframe = nu_0),
    T_b = c^2 I_nu / (2 k_B nu_obs^2) (Rayleigh-Jeans) with
    I_nu = c rho_L / (4 pi nu_0 H(z) sr) and nu_obs = nu_0 / (1 + z):
        K = c^3 (1 + z)^2 / (8 pi k_B nu_0^3 H(z))
    (paper Eqs. 5 and 27). The sr of I_nu cancels, because the Rayleigh-Jeans
    B_nu = 2 nu^2 k_B T / c^2 is per sr too.
    """
    if config.get("brightness_temperature"):
        nu_0 = evaluate(config["nu_restframe"])
        K = const.c**3 * (1 + z) ** 2 / (8 * np.pi * const.k_B * nu_0**3 * cosmo.H(z))
    else:
        lambda_0 = evaluate(config["lambda_restframe"])
        K = const.c / (4 * np.pi * u.sr * lambda_0 * cosmo.H(z) * (1 + z) ** 2)
    return (K * u.erg / u.s / u.Mpc**3).to_value(intensity_unit(config))


def line_weights(config):
    """The expected maps of a config along the line of sight, (n,) arrays:

    I       mean intensity of each slice, in intensity_unit(config) (I_UNIT,
            or uK for a brightness temperature): the average over the slice
            of K(z) rho_L(z), with rho_L of the galaxies in the intensity map
            (config["galaxy_selection"]["intensity"]), because the galaxies are
            spread evenly within their cells
    shot_I  Poisson noise power of the intensity map in each slice, the average
            of K(z)^2 rho_L2(z), in intensity_unit^2 (Mpc/h)^3
    n_bar   mean density of the galaxies in the galaxy map
            (config["galaxy_selection"]["n_gal"]) in each slice, the average of
            n_bar(z), in (h/Mpc)^3
    n_bar_map  n_bar(z) at the centre of each slice, which SIMPLE divides
            the galaxy map by (SIMPLE takes the flux limit at the slice
            centre); it differs from n_bar where the flux limit changes
            within a slice: by up to 4e-2 for the HETDEX table of
            realspace_paper on its 2 Mpc/h slices, by less than 1e-4 for
            config 3's smooth cubic (test_paper_small.py)
    cross   Poisson noise of the cross power spectrum in each slice: the
            average of K(z) rho_L(z) of the galaxies that are in both maps,
            divided by n_bar_map (the galaxy map is divided by it), in
            intensity_unit (Mpc/h)^3; 0 if no galaxy is in both

    With config["single_redshift"], z is the box's redshift in every slice.
    With a selection_function, each value is averaged over the detection
    thresholds of detection_thresholds.
    """
    cosmo = Cosmology.read(config["cosmology"], format="ascii.ecsv")
    r, w = detection_thresholds(config)
    moments_of_range = luminosity_moments(config)

    def moments(L_low, L_high):  # averaged over the thresholds, the last axis
        return [np.sum(m * w, axis=-1) for m in moments_of_range(L_low, L_high)]
    selection = config["galaxy_selection"]

    # with single_redshift, SIMPLE gives every galaxy the redshift of the box
    # centre (assign_single_redshift), so each slice has the same weights
    if config.get("single_redshift", False):
        z = z_centre = np.full((config["N_mesh"][0], 1), config["redshift"])
    else:
        z, z_centre = slice_redshifts(config, cosmo), slice_redshifts(config, cosmo, n_sub=1)
    K = line_factor(config, cosmo, z)
    # the thresholds along a new last axis; the same threshold for a galaxy in both maps
    low_I, high_I = luminosity_limits(config, z[..., None], selection["intensity"], r)
    low_g, high_g = luminosity_limits(config, z[..., None], selection["n_gal"], r)
    _, rho_L, rho_L2 = moments(low_I, high_I)
    n_bar = moments(low_g, high_g)[0]
    # the galaxies in both maps have L in both ranges (none for detected and undetected)
    low = np.maximum(low_I, low_g)
    rho_L_both = moments(low, np.maximum(low, np.minimum(high_I, high_g)))[1]
    n_bar_map = moments(*luminosity_limits(config, z_centre[..., None], selection["n_gal"], r))[0]
    h = cosmo.h
    n_bar = n_bar.mean(axis=1) / h**3  # Mpc^-3 = h^-3 (h/Mpc)^3
    n_bar_map = n_bar_map[:, 0] / h**3
    return {
        "I": np.mean(K * rho_L, axis=1),
        "shot_I": np.mean(K**2 * rho_L2, axis=1) * h**3,  # Mpc^3 = h^3 (Mpc/h)^3
        "n_bar": n_bar,
        "n_bar_map": n_bar_map,
        "cross": np.mean(K * rho_L_both, axis=1) / n_bar_map,
    }


def smoothing_lengths(config):
    """The Gaussian smoothing lengths s_par and s_perp of the intensity map in
    Mpc/h (0 if that smoothing is off), as SIMPLE takes them at the central
    redshift z for the whole box: a wavelength width dlambda is the comoving
    length c dz / H(z) with dz = dlambda / lambda_0, and an angle sigma_beam is
    the comoving length chi_T(z) sigma_beam (chi_T = (1 + z) D_A, the
    transverse comoving distance). The smoothing multiplies the map's Fourier
    modes by D(k) = exp(-(k_par^2 s_par^2 + k_perp^2 s_perp^2) / 2)."""
    if config["do_spectral_tophat_smooth"]:
        raise NotImplementedError("only Gaussian smoothing along the line of sight")
    cosmo = Cosmology.read(config["cosmology"], format="ascii.ecsv")
    z = config["redshift"]
    # 0 without spectral smoothing; with it, the width is read as dlambda,
    # so a line given by nu_restframe cannot be smoothed here yet
    s_par = 0 * u.Mpc
    if config["do_spectral_smooth"]:
        s_par = const.c * evaluate(config["dlambda"]) / (evaluate(config["lambda_restframe"]) * cosmo.H(z))
    s_perp = 0 * u.Mpc  # sigma_beam is read only with angular smoothing
    if config["do_angular_smooth"]:
        s_perp = cosmo.comoving_transverse_distance(z) * evaluate(config["sigma_beam"]).to_value(u.rad)
    # a length in Mpc times h is the length in Mpc/h
    return s_par.to_value(u.Mpc) * cosmo.h, s_perp.to_value(u.Mpc) * cosmo.h

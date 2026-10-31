"""Expected mean intensity and galaxy density per redshift in JAX, as SIMPLE
fb42ed3's mean_intensity_per_redshift, luminosity_function_times_L and
n_bar_gal (simple/simple.py), with the luminosity function table read as in
its __init__ and log_interp1d (simple/tools_python.py).

With phi(L) = dn/dL, the mean galaxy density n_bar, luminosity density rho_L
and specific intensity I (per unit wavelength and solid angle) at redshift z are

    n_bar(z) = int_{L_low}^{L_high} phi(L) dL,
    rho_L(z) = int_{L_low}^{L_high} phi(L) L dL,
    I(z)     = c rho_L(z) / (4 pi sr lambda_0 H(z) (1 + z)^2),

where lambda_0 is the line's rest wavelength and [L_low, L_high] is

    all         [Lmin, Lmax]
    detected    [L_lim(z), Lmax]
    undetected  [Lmin, L_lim(z)],   L_lim(z) = 4 pi D_L(z)^2 S_lim(z),

with S_lim the flux limit. As in SIMPLE, L_lim is not clipped to
[Lmin, Lmax], and without a flux limit every selection is 'all'. Each
integral is the trapezoid rule on N luminosities spaced evenly in log L,
N = 10^4, except n_bar of all galaxies, which n_bar_gal integrates on 10^5.
phi is the table interpolated linearly in log10 L and log10 phi and
extrapolated linearly beyond its ends (scipy's interp1d). Lmax = inf means
1e10 Lmin.

When S_lim is a 3D mesh, SIMPLE does not integrate but returns the mean of
the painted mesh in each slice along the line of sight: slice_means.

The intensity here is I_lambda; for an I_nu or brightness temperature map,
multiply luminosity_density by that map's factor (simple_jax.mock does this
with the painting weights of simple_jax.painting). Not translated: SIMPLE's
logging. H and D_L come from simple_jax.cosmology. Luminosities are
in the table's unit, lf["unit"] in erg/s, fluxes in erg/s/cm^2, n_bar in
Mpc^-3, lambda_0 in Angstrom and I in erg/s/cm^2/Angstrom/arcsec^2 (the
validation's I_UNIT).
"""
import astropy.units as u
import jax
import numpy as np

from simple_jax import cosmology

jax.config.update("jax_enable_x64", True)  # float64 everywhere
import jax.numpy as jnp  # noqa: E402

MPC_CM = u.Mpc.to(u.cm)  # one Mpc in cm
SR_ARCSEC2 = u.sr.to(u.arcsec**2)  # one steradian in arcsec^2


def luminosity_function_table(L, phi, Lmin, Lmax, unit):
    """The luminosity function as a dict: the table L, phi (L in units of
    unit, phi in Mpc^-3 per unit), sorted by L and without phi <= 0, Lmin
    and Lmax (in units of unit; Lmax = inf becomes 1e10 Lmin) and unit (erg/s)."""
    L, phi = np.asarray(L, dtype=float), np.asarray(phi, dtype=float)
    keep = phi > 0
    order = np.argsort(L[keep])
    Lmax = Lmax if np.isfinite(Lmax) else 1e10 * Lmin
    return {"L": jnp.asarray(L[keep][order]), "phi": jnp.asarray(phi[keep][order]),
            "Lmin": Lmin, "Lmax": Lmax, "unit": unit}


def luminosity_function(L, lf):
    """phi(L), interpolated linearly in log10 L and log10 phi between the
    two neighbouring table entries, and beyond the table from its two end entries."""
    x, y, log_L = jnp.log10(lf["L"]), jnp.log10(lf["phi"]), jnp.log10(L)
    i = jnp.clip(jnp.searchsorted(x, log_L), 1, len(x) - 1)  # x[i - 1] < log_L <= x[i]
    slope = (y[i] - y[i - 1]) / (x[i] - x[i - 1])
    return 10.0 ** (y[i - 1] + slope * (log_L - x[i - 1]))


def integral(L_low, L_high, moment, lf, n=10000):
    """int phi(L) L^moment dL from L_low to L_high (arrays of the same shape),
    by the trapezoid rule on n luminosities spaced evenly in log L."""
    L = 10.0 ** jnp.linspace(jnp.log10(L_low), jnp.log10(L_high), n, axis=-1)
    return jnp.trapezoid(luminosity_function(L, lf) * L**moment, L, axis=-1)


def luminosity_range(z, selection, lf, cosmo, S_lim=None):
    """L_low and L_high (arrays of the shape of z, in lf's unit) of the
    selection ('all', 'detected' or 'undetected') at redshifts z, for flux
    limits S_lim (a number or one per z; None for no limit: every selection
    is 'all')."""
    z = jnp.asarray(z, dtype=float)
    if selection == "all" or S_lim is None:
        L_low, L_high = lf["Lmin"], lf["Lmax"]
    elif selection in ("detected", "undetected"):
        D_L = cosmology.luminosity_distance(z, cosmo) * MPC_CM
        L_lim = 4 * np.pi * D_L**2 * S_lim / lf["unit"]
        L_low, L_high = (L_lim, lf["Lmax"]) if selection == "detected" else (lf["Lmin"], L_lim)
    else:
        raise ValueError("selection must be 'all', 'detected' or 'undetected'")
    return jnp.broadcast_to(L_low, z.shape), jnp.broadcast_to(L_high, z.shape)


def luminosity_density(z, selection, lf, cosmo, S_lim=None):
    """rho_L(z) in erg/s/Mpc^3 of the selection at redshifts z, for flux
    limits S_lim (see luminosity_range)."""
    L_low, L_high = luminosity_range(z, selection, lf, cosmo, S_lim)
    return integral(L_low, L_high, 1, lf) * lf["unit"]


def mean_per_redshift(z, tracer, selection, lf, cosmo, S_lim=None, lambda_restframe=None):
    """n_bar(z) in Mpc^-3 (tracer 'n_gal') or I(z) in erg/s/cm^2/Angstrom/arcsec^2
    (tracer 'intensity') of the selection ('all', 'detected' or 'undetected')
    at redshifts z, for flux limits S_lim (a number or one per z; None for no
    limit) and the rest wavelength lambda_restframe in Angstrom."""
    z = jnp.asarray(z, dtype=float)
    if tracer not in ("intensity", "n_gal"):
        raise ValueError("tracer must be 'intensity' or 'n_gal'")
    if tracer == "intensity" and lambda_restframe is None:
        raise ValueError("the intensity needs lambda_restframe")
    L_low, L_high = luminosity_range(z, selection, lf, cosmo, S_lim)
    if tracer == "n_gal":
        if selection == "all" or S_lim is None:  # n_bar_gal, on 10^5 luminosities
            return jnp.full(z.shape, integral(lf["Lmin"], lf["Lmax"], 0, lf, n=100000))
        return integral(L_low, L_high, 0, lf)
    rho_L = luminosity_density(z, selection, lf, cosmo, S_lim)  # erg/s/Mpc^3
    c_over_H = cosmology.C_KMS / cosmology.hubble(z, cosmo)  # Mpc
    return c_over_H * rho_L / MPC_CM**2 / (4 * np.pi * SR_ARCSEC2 * lambda_restframe * (1 + z)**2)


def slice_means(mesh):
    """The mean of a mesh in each slice along the line of sight (axis 0), which
    SIMPLE returns instead of mean_per_redshift when S_lim is a 3D mesh."""
    return jnp.mean(jnp.asarray(mesh), axis=(1, 2))

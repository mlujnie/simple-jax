"""Expected mean intensity and galaxy density per redshift in JAX, as SIMPLE's
mean_intensity_per_redshift, luminosity_function_times_L and
n_bar_gal, and mean_selected_luminosity_moment
(simple/simple.py), with the luminosity function table read as in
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

with S_lim the flux limit. The mock has galaxies only from Lmin to Lmax,
so L_lim is clipped to [Lmin, Lmax] (clip_limit): a limit below Lmin detects
all galaxies, and n_bar and rho_L of the undetected ones are 0; a limit
above Lmax detects none. SIMPLE (25add5b) does not clip it for a flux limit
that is a number or a function of z, and so integrates phi outside
[Lmin, Lmax]. Without a flux limit every selection is 'all'. Each
integral is the trapezoid rule on N luminosities spaced evenly in log L,
N = 10^4, except n_bar of all galaxies, which n_bar_gal integrates on 10^5.
phi is the table interpolated linearly in log10 L and log10 phi and
extrapolated linearly beyond its ends (scipy's interp1d). Lmax = inf means
1e10 Lmin.

When S_lim is a 3D mesh (one flux limit per cell, SIMPLE's min_flux mesh),
the expected n_bar, rho_L and its second moment of each slice are the mean
over the cells of the slice of the integrals for each cell's limit, with
SIMPLE's detection probability p(r) for a galaxy whose flux is r times the
limit (selection_function): mesh_moment_per_slice and mesh_mean_per_slice,
as SIMPLE's mean_selected_luminosity_moment and its
mean_intensity_per_redshift with use_mesh_means=False (the model, and the
mock's n_gal map). The mock's intensity map is divided by
its measured mean, the mean over the slices of slice_means.

The intensity here is I_lambda; for an I_nu or brightness temperature map,
multiply luminosity_density by that map's factor (simple_jax.mock does this
with the painting weights of simple_jax.painting). Not translated: SIMPLE's
logging. H and D_L come from simple_jax.cosmology. Luminosities are
in the table's unit, lf["unit"] in erg/s, fluxes in erg/s/cm^2, n_bar in
Mpc^-3, lambda_0 in Angstrom and I in erg/s/cm^2/Angstrom/arcsec^2 (the
I_UNIT of simple_jax.mock).
"""
import astropy.units as u
import jax
import numpy as np

from simple_jax import cosmology

jax.config.update("jax_enable_x64", True)  # float64 by default; meshes are made float32 explicitly
import jax.numpy as jnp  # noqa: E402

MPC_CM = u.Mpc.to(u.cm)  # one Mpc in cm
SR_ARCSEC2 = u.sr.to(u.arcsec**2)  # one steradian in arcsec^2


def luminosity_function_table(L, phi, Lmin, Lmax, unit):
    """The luminosity function as a dict: the table L, phi (L in units of
    unit, phi in Mpc^-3 per unit), sorted by L and without phi <= 0, Lmin
    and Lmax (in units of unit; Lmax = inf becomes 1e10 Lmin) and unit (erg/s).
    Subnormal phi (below 2.2e-308, as in the table SIMPLE saves, which
    reaches 1e10 Lmin) are left out too, since JAX on a CPU sets them to 0,
    whose log is -inf."""
    L, phi = np.asarray(L, dtype=float), np.asarray(phi, dtype=float)
    keep = phi >= np.finfo(float).tiny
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
    by the trapezoid rule on n luminosities spaced evenly in log L. Exactly 0
    for L_low = L_high (a selection without galaxies), where the rounding of
    the n luminosities would leave a number of either sign (2e-33 Mpc^-3
    for the n_bar of test_flux_limit_range.py)."""
    L = 10.0 ** jnp.linspace(jnp.log10(L_low), jnp.log10(L_high), n, axis=-1)
    return jnp.where(L_low == L_high, 0.0, jnp.trapezoid(luminosity_function(L, lf) * L**moment, L, axis=-1))


def clip_limit(L_lim, Lmin, Lmax):
    """The luminosity limit L_lim clipped to [Lmin, Lmax], the luminosities
    the mock's galaxies have: the same galaxies are detected with a limit
    below Lmin as with Lmin (all), and with a limit above Lmax as with Lmax
    (none). Used for a flux limit that is a number or a function of z
    (luminosity_range) and for a mesh (mean_above)."""
    return jnp.clip(L_lim, Lmin, Lmax)


def luminosity_range(z, selection, lf, cosmo, S_lim=None):
    """L_low and L_high (arrays of the shape of z, in lf's unit) of the
    selection ('all', 'detected' or 'undetected') at redshifts z, for flux
    limits S_lim (erg/s/cm^2; a number or one per z; None for no limit:
    every selection is 'all'). L_lim = 4 pi D_L(z)^2 S_lim is clipped to
    [Lmin, Lmax] (clip_limit)."""
    z = jnp.asarray(z, dtype=float)
    if selection == "all" or S_lim is None:
        L_low, L_high = lf["Lmin"], lf["Lmax"]
    elif selection in ("detected", "undetected"):
        D_L = cosmology.luminosity_distance(z, cosmo) * MPC_CM
        L_lim = clip_limit(4 * np.pi * D_L**2 * S_lim / lf["unit"], lf["Lmin"], lf["Lmax"])  # in lf's unit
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
    return intensity_per_luminosity_density(z, cosmo, lambda_restframe) * rho_L


def intensity_per_luminosity_density(z, cosmo, lambda_restframe):
    """I / rho_L = c / (4 pi sr lambda_0 H(z) (1 + z)^2) at redshifts z, in
    erg/s/cm^2/Angstrom/arcsec^2 per erg/s/Mpc^3, for the rest wavelength
    lambda_restframe in Angstrom."""
    if lambda_restframe is None:
        raise ValueError("the intensity needs lambda_restframe")
    c_over_H = cosmology.C_KMS / cosmology.hubble(z, cosmo)  # Mpc
    return c_over_H / MPC_CM**2 / (4 * np.pi * SR_ARCSEC2 * lambda_restframe * (1 + z)**2)


def slice_means(mesh):
    """The mean of a mesh in each slice along the line of sight (axis 0), which
    SIMPLE returns instead of mean_per_redshift when S_lim is a 3D mesh."""
    return jnp.mean(jnp.asarray(mesh), axis=(1, 2))


def detection_thresholds(r_table, p_table, n=3000):
    """SIMPLE's detection probability p(r), r = flux / limit, as a mixture of
    hard limits: a galaxy is detected with probability p(r), which is the
    same as giving it its own threshold r_g, drawn with distribution function
    p (P(r_g < r) = p(r)), and detecting it if r > r_g. Returns the
    thresholds r_g and their weights w_g (summing to 1): the middles of n
    equal steps over the range of the table (p interpolated linearly in it)
    with the change of p over each step, plus the table's ends with the jumps
    of p there (p is 0 below the table and 1 above it). The table is sorted
    by r first, as SIMPLE's interp1d does."""
    order = np.argsort(r_table)
    r_table, p_table = jnp.asarray(r_table, dtype=float)[order], jnp.asarray(p_table, dtype=float)[order]
    r = jnp.linspace(r_table[0], r_table[-1], n + 1)
    p = jnp.interp(r, r_table, p_table)
    r_g = jnp.concatenate([r[:1], (r[1:] + r[:-1]) / 2, r[-1:]])
    w_g = jnp.concatenate([p[:1], jnp.diff(p), 1 - p[-1:]])
    return r_g, w_g


def mesh_moment_per_slice(L_lim, selection, moment, lf, r_g=jnp.ones(1), w_g=jnp.ones(1), n=100001):
    """For a flux-limit mesh: int L^moment phi(L) dL over the 'detected' or
    'undetected' galaxies, in Mpc^-3 times lf's unit to the moment, averaged
    over the cells of each slice along the line of sight (axis 0; an
    unweighted mean, without the mask). L_lim are the cells' luminosity
    limits 4 pi D_L^2 S_lim in lf's unit, of shape (slices, ...). A galaxy is
    detected if L > r_g L_lim, averaged over the thresholds r_g with the
    weights w_g (detection_thresholds; one threshold 1 without a detection
    probability):

        detected(cell) = sum_g w_g int_{r_g L_lim}^{Lmax} L^m phi(L) dL.

    The integral from any L to Lmax is the trapezoid rule on n luminosities
    spaced evenly in log L from Lmin to Lmax, as one running integral from
    Lmin, interpolated linearly in log L, at the limit r_g L_lim clipped to
    [Lmin, Lmax] (clip_limit): a limit below Lmin detects all galaxies, one
    above Lmax none."""
    L = jnp.logspace(jnp.log10(lf["Lmin"]), jnp.log10(lf["Lmax"]), n)
    f = luminosity_function(L, lf) * L**moment
    running = jnp.concatenate([jnp.zeros(1), jnp.cumsum((f[1:] + f[:-1]) / 2 * jnp.diff(L))])
    mean_detected = mean_above(jnp.asarray(L_lim, dtype=float), L, running, r_g, w_g)
    if selection == "detected":
        return mean_detected
    if selection == "undetected":  # all galaxies minus the detected ones
        return running[-1] - mean_detected
    raise ValueError("a flux-limit mesh needs the selection 'detected' or 'undetected'")


@jax.jit
def mean_above(L_lim, L, running, r_g, w_g):
    """mesh_moment_per_slice's mean over the cells of each slice (axis 0 of
    L_lim) of sum_g w_g int_{r_g L_lim}^{Lmax} L^m phi(L) dL, from the
    running integral of L^m phi(L) from Lmin (`running`, at the luminosities
    L). A jitted function of its own, so that it
    is compiled once for each shape of its inputs, not again in every call
    (jax.lax.map compiles the function it is given, which here would be new
    in every call of mesh_moment_per_slice)."""
    def detected(L_slice):  # mean over the cells of one slice
        L_low = clip_limit(jnp.ravel(L_slice)[:, None] * r_g, L[0], L[-1])  # each cell and threshold
        above = running[-1] - jnp.interp(jnp.log(L_low), jnp.log(L), running)
        return jnp.mean(above @ w_g)
    return jax.lax.map(detected, L_lim)  # one slice at a time


def mesh_luminosity_limits(z, S_lim, lf, cosmo):
    """The luminosity limits L_lim = 4 pi D_L(z)^2 S_lim in lf's unit of the
    cells of a flux-limit mesh S_lim (erg/s/cm^2, shape (slices, ...)), with
    z the redshift of each slice."""
    S_lim = jnp.asarray(S_lim, dtype=float)
    D_L = cosmology.luminosity_distance(jnp.asarray(z, dtype=float), cosmo) * MPC_CM  # cm
    return 4 * np.pi * D_L.reshape((-1,) + (1,) * (S_lim.ndim - 1))**2 * S_lim / lf["unit"]


def mesh_mean_per_slice(z, S_lim, tracer, selection, lf, cosmo, r_g=jnp.ones(1), w_g=jnp.ones(1),
                        lambda_restframe=None):
    """The expected n_bar in Mpc^-3 (tracer 'n_gal') or I in
    erg/s/cm^2/Angstrom/arcsec^2 (tracer 'intensity') of each slice along the
    line of sight, for a flux-limit mesh S_lim (erg/s/cm^2, shape
    (slices, ...)) with the slice redshifts z and the detection thresholds
    r_g, w_g (detection_thresholds): mesh_moment_per_slice of the cells'
    limits (mesh_luminosity_limits), times intensity_per_luminosity_density
    for the intensity. A mesh that is the same in every
    cell of a slice can be given with one cell per slice, shape (slices, 1, 1).
    For 'all' galaxies the mesh does not matter: mean_per_redshift."""
    z = jnp.asarray(z, dtype=float)
    if tracer not in ("intensity", "n_gal"):
        raise ValueError("tracer must be 'intensity' or 'n_gal'")
    if z.shape != jnp.shape(S_lim)[:1]:
        raise ValueError("z must have one redshift per slice of S_lim")
    if selection == "all":
        return mean_per_redshift(z, tracer, "all", lf, cosmo, None, lambda_restframe)
    L_lim = mesh_luminosity_limits(z, S_lim, lf, cosmo)
    if tracer == "n_gal":
        return mesh_moment_per_slice(L_lim, selection, 0, lf, r_g, w_g)
    rho_L = mesh_moment_per_slice(L_lim, selection, 1, lf, r_g, w_g) * lf["unit"]  # erg/s/Mpc^3
    return intensity_per_luminosity_density(z, cosmo, lambda_restframe) * rho_L

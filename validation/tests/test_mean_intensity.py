"""Tests of the expected mean intensity and galaxy density per redshift:
SIMPLE's mean_intensity_per_redshift and the JAX port's,
simple_jax.mean_intensity.

At redshift z, with phi(L) = dn/dL, both compute

    n_bar(z) = int phi(L) dL,  I(z) = c / (4 pi sr lambda_0 H(z) (1 + z)^2) int phi(L) L dL

over [Lmin, Lmax] (all galaxies), [L_lim, Lmax] (detected) or [Lmin, L_lim]
(undetected), L_lim = 4 pi D_L(z)^2 min_flux(z) clipped to [Lmin, Lmax] (not
clipped in SIMPLE 25add5b, see test_matches_simple_algorithm; a limit
outside [Lmin, Lmax] is tested in test_flux_limit_range.py), by the trapezoid rule on
10^4 luminosities spaced evenly in log L (10^5 for n_bar of all galaxies),
with phi the table interpolated linearly in log L and log phi. When min_flux
is a 3D mesh, both return the mean of the painted mesh in each slice
(slice_means), or, with use_mesh_means=False in SIMPLE (the model, and the
mock's n_gal map since SIMPLE #21), the expected mean of each slice: the
integrals for each cell's limit, with the detection probability p(r) of a
galaxy whose flux is r times that limit, averaged over the cells
(mesh_numpy_copy, a copy of SIMPLE a064a48's mean_selected_luminosity_moment).

SIMPLE needs Python 3.8 and JAX a recent Python, so the two never run
together. Each is compared instead with numpy_copy, a copy of SIMPLE fb42ed3's
algorithm in numpy, scipy and astropy, to 1e-10. The cases are the inputs of
configs 1 and 3, config 3 with min_flux as a number below the luminosity
table, and config 3 with an unsorted toy table holding phi <= 0 entries. Run
in two environments (SIMPLE on Python 3.8, JAX on 3.13), SIMPLE and JAX
differed from each other by at most 7.2e-14 on the inputs of configs 1 and 3.
"""
import astropy.constants as const
import astropy.units as u
import numpy as np
import pytest
from astropy.cosmology import Cosmology
from astropy.table import Table
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.interpolate import interp1d

from validation.backends import I_UNIT
from validation.configs import load_config
from validation.intensity import evaluate

pytestmark = pytest.mark.fast

# a toy luminosity function: a Schechter function on 12 luminosities from
# 3e41 to 1e44 erg/s (above Lmin, so the integrals extrapolate below it),
# unsorted and with two entries phi <= 0, which SIMPLE drops
TOY_L = np.logspace(-0.5, 2, 12)[[5, 0, 9, 3, 11, 7, 1, 10, 4, 8, 2, 6]]  # in 1e42 erg/s
TOY_PHI = 1e-3 * (TOY_L / 5) ** -1.6 * np.exp(-TOY_L / 5) / 5
TOY_PHI[[2, 7]] = [0.0, -1e-4]
# each case: a config and what replaces its inputs. Config 1 has no flux
# limit, so all three selections are all galaxies; config 3 has the
# flux-limit table in z (the same in its three configs). min_flux = 1e-19 as
# a number gives L_lim < Lmin, below the table, where L_lim is clipped to Lmin.
CASES = {"config 1": ("realspace_unsmoothed", {}),
         "config 3": ("realspace_paper_small_detected", {}),
         "config 3, min_flux 1e-19": ("realspace_paper_small_detected", {"min_flux": 1e-19}),
         "config 3, toy table": ("realspace_paper_small_detected", {"table": (TOY_L, TOY_PHI)})}
# redshifts in the box (z = 2.0 to 2.45) and beyond both ends of config 3's
# flux-limit table (z = 1.933 to 2.516), where min_flux is constant
Z = np.array([1.9, 2.0, 2.1, 2.224537598696936, 2.35, 2.45, 2.6])
CODES = ["simple", "jax"]
TRACERS = ["intensity", "n_gal"]
SELECTIONS = ["all", "detected", "undetected"]


def inputs(case):
    """The case's config, its luminosity unit in erg/s, its table L (in that
    unit) and dn/dL, Lmin and Lmax (in that unit), its astropy cosmology,
    and min_flux at Z in erg/s/cm^2 (a number, or None without a flux limit)."""
    name, change = CASES[case]
    config = load_config(name)
    unit = evaluate(config["luminosity_unit"]).to_value(u.erg / u.s)
    table = Table.read(config["luminosity_function"], format="csv")
    L_table, phi_table = change.get("table", (np.asarray(table["L"]), np.asarray(table["dn/dL"])))
    Lmin, Lmax = [evaluate(config[key]).to_value(u.erg / u.s) / unit for key in ("Lmin", "Lmax")]
    cosmo = Cosmology.read(config["cosmology"], format="ascii.ecsv")
    S_lim = change.get("min_flux")
    if S_lim is None and "min_flux" in config:
        flux_table = Table.read(config["min_flux"], format="ascii.ecsv")
        S = flux_table["min_flux"].quantity.to_value(u.erg / u.s / u.cm**2)
        S_lim = np.interp(Z, flux_table["redshift"], S)  # constant beyond the ends
    return config, unit, L_table, phi_table, Lmin, Lmax, cosmo, S_lim


def numpy_copy(case, tracer, selection, clip=True):
    """SIMPLE's mean_intensity_per_redshift at Z, in Mpc^-3 or I_UNIT, with
    L_lim clipped to [Lmin, Lmax], or not (clip False, as SIMPLE 25add5b)."""
    config, unit, L_table, phi_table, Lmin, Lmax, cosmo, S_lim = inputs(case)
    keep = phi_table > 0  # interp1d sorts the table
    log_phi = interp1d(np.log10(L_table[keep]), np.log10(phi_table[keep]), fill_value="extrapolate")
    Lmax = Lmax if np.isfinite(Lmax) else 1e10 * Lmin

    def integral(L_low, L_high, moment, n=10000):
        L = np.logspace(np.log10(L_low), np.log10(L_high), n)
        return trapezoid(10 ** log_phi(np.log10(L)) * L**moment, L)

    if selection == "all" or S_lim is None:
        if tracer == "n_gal":
            return np.full(len(Z), integral(Lmin, Lmax, 0, n=100000))
        L_low, L_high = np.full(len(Z), Lmin), np.full(len(Z), Lmax)
    else:
        L_lim = 4 * np.pi * cosmo.luminosity_distance(Z).to_value(u.cm)**2 * S_lim / unit
        if clip:  # the mock has galaxies from Lmin to Lmax only
            L_lim = np.clip(L_lim, Lmin, Lmax)
        L_low = L_lim if selection == "detected" else np.full(len(Z), Lmin)
        L_high = np.full(len(Z), Lmax) if selection == "detected" else L_lim
    moment = 0 if tracer == "n_gal" else 1
    result = np.array([integral(lo, hi, moment) for lo, hi in zip(L_low, L_high)])
    if tracer == "n_gal":
        return result
    rho_L = result * unit * u.erg / u.s / u.Mpc**3
    lambda_0 = evaluate(config["lambda_restframe"])
    I = const.c * rho_L / (4 * np.pi * u.sr * lambda_0 * cosmo.H(Z) * (1 + Z)**2)
    return I.to_value(I_UNIT)


def make_mock(case):
    """A LognormalIntensityMock of the case; skips if SIMPLE is not installed."""
    simple = pytest.importorskip("simple.simple")
    name, change = CASES[case]
    config = dict(load_config(name), seed_lognormal=1)
    if "min_flux" in change:
        config["min_flux"] = change["min_flux"] * u.erg / u.s / u.cm**2
    if "table" in change:
        config["luminosity_function"] = {"L": change["table"][0], "dn/dL": change["table"][1]}
    return simple.LognormalIntensityMock(config)


def run(code, case, tracer, selection):
    """mean_intensity_per_redshift at Z from SIMPLE or simple_jax, in Mpc^-3 or I_UNIT."""
    if code == "simple":
        value = make_mock(case).mean_intensity_per_redshift(Z, galaxy_selection=selection,
                                                            tracer=tracer)
        return value.to_value(u.Mpc**-3 if tracer == "n_gal" else I_UNIT)
    mean_intensity = pytest.importorskip("simple_jax.mean_intensity")  # skips without jax
    from simple_jax.cosmology import from_astropy
    config, unit, L_table, phi_table, Lmin, Lmax, cosmo, S_lim = inputs(case)
    lf = mean_intensity.luminosity_function_table(L_table, phi_table, Lmin, Lmax, unit)
    lambda_0 = evaluate(config["lambda_restframe"]).to_value(u.AA)
    return np.asarray(mean_intensity.mean_per_redshift(Z, tracer, selection, lf,
                                                       from_astropy(cosmo, config["redshift"]), S_lim, lambda_0))


@pytest.mark.parametrize("selection", SELECTIONS)
@pytest.mark.parametrize("tracer", TRACERS)
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("code", CODES)
def test_matches_simple_algorithm(code, case, tracer, selection):
    result, expected = run(code, case, tracer, selection), numpy_copy(case, tracer, selection)
    if code == "simple" and np.allclose(result, numpy_copy(case, tracer, selection, clip=False), rtol=1e-10, atol=0) \
            and not np.allclose(result, expected, rtol=1e-10, atol=0):
        pytest.xfail("this SIMPLE does not clip L_lim to [Lmin, Lmax] (SIMPLE 25add5b and before)")
    # atol 0: an empty selection (L_lim clipped to Lmin, undetected) must give exactly 0
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=0)


@pytest.mark.parametrize("code", CODES)
def test_slice_means_for_a_flux_limit_mesh(code):
    # with min_flux a 3D mesh, the mean of each LOS slice of the painted
    # intensity and galaxy meshes (here random numbers)
    rng = np.random.default_rng(1)
    meshes = {tracer: rng.uniform(size=(64, 64, 64)) for tracer in TRACERS}
    expected = {tracer: meshes[tracer].mean(axis=(1, 2)) for tracer in TRACERS}
    for tracer in TRACERS:
        if code == "simple":
            lim = make_mock("config 3")
            lim.min_flux = np.full((64, 64, 64), 1e-17) * u.erg / u.s / u.cm**2
            lim.intensity_mesh, lim.n_gal_mesh = meshes["intensity"], meshes["n_gal"]
            result = lim.mean_intensity_per_redshift(Z, galaxy_selection="detected", tracer=tracer)
        else:
            mean_intensity = pytest.importorskip("simple_jax.mean_intensity")
            result = mean_intensity.slice_means(meshes[tracer])
        np.testing.assert_allclose(result, expected[tracer], rtol=1e-12)


# detection probability tables p(r): realspace_probabilistic's (0 at its
# start, 1 at its end), and one with jumps of p at both ends
TABLES = ["realspace_probabilistic", "jumps"]
JUMPS = Table({"flux_ratio": [0.6, 1.0, 1.5], "p": [0.2, 0.5, 0.9]})


def selection_file(table, tmp_path):
    """The csv file of a detection probability table (TABLES)."""
    if table == "realspace_probabilistic":
        return load_config("realspace_probabilistic")["selection_function"]
    JUMPS.write(tmp_path / "jumps.csv", format="csv")
    return str(tmp_path / "jumps.csv")


def mesh_inputs():
    """A min_flux mesh at the slice redshifts Z, 3 x 2 cells per slice, in
    erg/s/cm^2. Slice 0 is the same in every cell, slice 1 has two equal rows
    (SIMPLE integrates each distinct limit once), and slice 2 has a cell whose
    limit is below Lmin even at r = 0.5 (all galaxies detected) and one above
    Lmax (none detected); the other limits are spread around config 3's flux limit."""
    S = 10 ** np.random.default_rng(2).uniform(-17.5, -16.5, size=(len(Z), 3, 2))
    S[0], S[1, 1], S[2, 0] = 1e-17, S[1, 0], [1e-19, 1e-5]
    return S


def mesh_numpy_copy(L_lim, selection, moment, table):
    """SIMPLE a064a48's mean_selected_luminosity_moment of each slice for the
    cells' luminosity limits L_lim (shape (len(Z), 3, 2), in config 3's
    luminosity unit) and a detection probability table, in Mpc^-3 times that
    unit to the moment."""
    _, _, L_table, phi_table, Lmin, Lmax, _, _ = inputs("config 3")
    log_phi = interp1d(np.log10(L_table), np.log10(phi_table), fill_value="extrapolate")
    Lmax = Lmax if np.isfinite(Lmax) else 1e10 * Lmin
    Ls = np.logspace(np.log10(Lmin), np.log10(Lmax), 100001)
    running = cumulative_trapezoid(10 ** log_phi(np.log10(Ls)) * Ls**moment, Ls, initial=0)
    r = np.linspace(table["flux_ratio"][0], table["flux_ratio"][-1], 3001)
    p = interp1d(table["flux_ratio"], table["p"])(r)
    r_g, w_g = np.r_[r[0], (r[1:] + r[:-1]) / 2, r[-1]], np.r_[p[0], np.diff(p), 1 - p[-1]]
    detected = np.array([np.mean([w_g @ (running[-1] - np.interp(np.log(r_g * L), np.log(Ls), running))
                                  for L in L_slice.ravel()]) for L_slice in L_lim])
    return detected if selection == "detected" else running[-1] - detected


def mesh_luminosity_limits():
    """4 pi D_L(Z)^2 S_lim of each cell of mesh_inputs, in config 3's luminosity unit."""
    _, unit, _, _, _, _, cosmo, _ = inputs("config 3")
    D_L = cosmo.luminosity_distance(Z).to_value(u.cm)[:, None, None]
    return 4 * np.pi * D_L**2 * mesh_inputs() / unit


def mesh_mean_numpy_copy(tracer, selection, table):
    """SIMPLE's expected n_bar (Mpc^-3) or I (I_UNIT) of each slice for mesh_inputs."""
    if selection == "all":  # the mesh does not matter
        return numpy_copy("config 3", tracer, "all")
    config, unit, _, _, _, _, cosmo, _ = inputs("config 3")
    if tracer == "n_gal":
        return mesh_numpy_copy(mesh_luminosity_limits(), selection, 0, table)
    rho_L = mesh_numpy_copy(mesh_luminosity_limits(), selection, 1, table) * unit * u.erg / u.s / u.Mpc**3
    lambda_0 = evaluate(config["lambda_restframe"])
    return (const.c * rho_L / (4 * np.pi * u.sr * lambda_0 * cosmo.H(Z) * (1 + Z)**2)).to_value(I_UNIT)


def mesh_mock(file):
    """config 3 _detected in SIMPLE with mesh_inputs (N_mesh = its shape) and
    the detection probability table in file."""
    simple = pytest.importorskip("simple.simple")
    S = mesh_inputs()
    config = load_config("realspace_paper_small_detected")
    del config["obs_mask"], config["sigma_noise"]  # 64^3 meshes; not used here
    config = dict(config, seed_lognormal=1, N_mesh=list(S.shape),
                  min_flux=S * u.erg / u.s / u.cm**2, selection_function=file)
    return simple.LognormalIntensityMock(config)


def jax_mesh_inputs(table):
    """simple_jax.mean_intensity, the luminosity function, cosmology and
    detection thresholds for a detection probability table; skips without JAX."""
    mean_intensity = pytest.importorskip("simple_jax.mean_intensity")
    from simple_jax.cosmology import from_astropy
    config, unit, L_table, phi_table, Lmin, Lmax, cosmo, _ = inputs("config 3")
    lf = mean_intensity.luminosity_function_table(L_table, phi_table, Lmin, Lmax, unit)
    r_g, w_g = mean_intensity.detection_thresholds(table["flux_ratio"], table["p"])
    return mean_intensity, lf, from_astropy(cosmo, config["redshift"]), r_g, w_g


@pytest.mark.parametrize("table", TABLES)
@pytest.mark.parametrize("selection", SELECTIONS)
@pytest.mark.parametrize("tracer", TRACERS)
@pytest.mark.parametrize("code", CODES)
def test_mesh_matches_simple_algorithm(code, tracer, selection, table, tmp_path):
    # the expected mean of each slice for a min_flux mesh that changes across
    # the slice, with a detection probability
    file = selection_file(table, tmp_path)
    if code == "simple":
        value = mesh_mock(file).mean_intensity_per_redshift(Z, galaxy_selection=selection,
                                                            tracer=tracer, use_mesh_means=False)
        result = value.to_value(u.Mpc**-3 if tracer == "n_gal" else I_UNIT)
    else:
        mean_intensity, lf, cosmo, r_g, w_g = jax_mesh_inputs(Table.read(file, format="csv"))
        lambda_0 = evaluate(load_config("realspace_paper_small_detected")["lambda_restframe"])
        result = mean_intensity.mesh_mean_per_slice(Z, mesh_inputs(), tracer, selection, lf, cosmo,
                                                    r_g, w_g, lambda_0.to_value(u.AA))
    expected = mesh_mean_numpy_copy(tracer, selection, Table.read(file, format="csv"))
    np.testing.assert_allclose(result, expected, rtol=1e-10)


@pytest.mark.parametrize("table", TABLES)
@pytest.mark.parametrize("selection", ["detected", "undetected"])
@pytest.mark.parametrize("code", CODES)
def test_mesh_second_moment(code, selection, table, tmp_path):
    # the second moment of the luminosity function for the intensity Poisson
    # noise, for the same luminosity limits
    file = selection_file(table, tmp_path)
    L_lim = mesh_luminosity_limits()
    if code == "simple":
        lim = mesh_mock(file)
        result = [lim.mean_selected_luminosity_moment(L_slice, selection, 2) for L_slice in L_lim]
    else:
        mean_intensity, lf, cosmo, r_g, w_g = jax_mesh_inputs(Table.read(file, format="csv"))
        result = mean_intensity.mesh_moment_per_slice(L_lim, selection, 2, lf, r_g, w_g)
    expected = mesh_numpy_copy(L_lim, selection, 2, Table.read(file, format="csv"))
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_unsorted_detection_probability_table():
    # SIMPLE's interp1d sorts the table by r; so does detection_thresholds
    mean_intensity = pytest.importorskip("simple_jax.mean_intensity")
    order = [2, 0, 1]
    unsorted = mean_intensity.detection_thresholds(JUMPS["flux_ratio"][order], JUMPS["p"][order])
    for got, expected in zip(unsorted, mean_intensity.detection_thresholds(JUMPS["flux_ratio"], JUMPS["p"])):
        np.testing.assert_array_equal(got, expected)


def test_mesh_refuses_bad_input():
    # as mean_per_redshift, a ValueError for an unknown tracer; and, as SIMPLE
    # asserts, for a number of redshifts that is not the number of slices
    mean_intensity, lf, cosmo, r_g, w_g = jax_mesh_inputs(JUMPS)
    for z, tracer in [(Z, "ngal"), (Z[:1], "n_gal"), (Z[:-1], "intensity")]:
        with pytest.raises(ValueError):
            mean_intensity.mesh_mean_per_slice(z, mesh_inputs(), tracer, "detected", lf, cosmo,
                                               r_g, w_g, 1215.67)


def test_mesh_without_detection_probability():
    # without a selection_function a cell's limit is hard: the one threshold 1,
    # the same as mean_per_redshift for a mesh that is the same across each
    # slice, up to their trapezoid errors (10^5 against 10^4 points; 1.3e-6)
    mean_intensity, lf, cosmo, _, _ = jax_mesh_inputs(JUMPS)
    S = np.full((len(Z), 1, 1), 1e-17) * np.linspace(0.5, 2, len(Z))[:, None, None]
    for tracer in TRACERS:
        for selection in ["detected", "undetected"]:
            np.testing.assert_allclose(
                mean_intensity.mesh_mean_per_slice(Z, S, tracer, selection, lf, cosmo,
                                                   lambda_restframe=1215.67),
                mean_intensity.mean_per_redshift(Z, tracer, selection, lf, cosmo, S[:, 0, 0], 1215.67),
                rtol=1e-5)


def test_jit():
    # the same numbers when compiled with jax.jit (tracer and selection static)
    jax = pytest.importorskip("jax")
    mean_intensity = pytest.importorskip("simple_jax.mean_intensity")
    from simple_jax.cosmology import from_astropy
    config, unit, L_table, phi_table, Lmin, Lmax, cosmo, S_lim = inputs("config 3")
    lf = mean_intensity.luminosity_function_table(L_table, phi_table, Lmin, Lmax, unit)
    params = from_astropy(cosmo, config["redshift"])
    for tracer in TRACERS:
        def f(z, S):
            return mean_intensity.mean_per_redshift(z, tracer, "detected", lf, params, S, 1215.67)
        np.testing.assert_allclose(jax.jit(f)(Z, S_lim), f(Z, S_lim), rtol=1e-14)
    # and the expected means for a min_flux mesh
    _, lf, params, r_g, w_g = jax_mesh_inputs(JUMPS)
    S_mesh = mesh_inputs()
    for tracer in TRACERS:
        def g(z, S):
            return mean_intensity.mesh_mean_per_slice(z, S, tracer, "detected", lf, params, r_g, w_g, 1215.67)
        np.testing.assert_allclose(jax.jit(g)(Z, S_mesh), g(Z, S_mesh), rtol=1e-14)


def test_intensity_needs_rest_wavelength():
    # as SIMPLE, a ValueError without lambda_restframe
    mean_intensity = pytest.importorskip("simple_jax.mean_intensity")
    from simple_jax.cosmology import from_astropy
    config, unit, L_table, phi_table, Lmin, Lmax, cosmo, S_lim = inputs("config 3")
    lf = mean_intensity.luminosity_function_table(L_table, phi_table, Lmin, Lmax, unit)
    with pytest.raises(ValueError):
        mean_intensity.mean_per_redshift(Z, "intensity", "all", lf, from_astropy(cosmo, config["redshift"]))


def test_subnormal_phi_is_left_out():
    # SIMPLE's saved luminosity function reaches 1e10 Lmin, where dn/dL falls to
    # subnormal numbers (< 2.2e-308). JAX on a CPU sets those to 0, whose log is
    # -inf, which made the integrals NaN; luminosity_function_table leaves them out.
    mean_intensity = pytest.importorskip("simple_jax.mean_intensity")  # skips without jax
    lf = mean_intensity.luminosity_function_table([1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 0.5, 0.2, 5e-324, 5e-324],
                                                  1.0, 5.0, 1.0)
    np.testing.assert_array_equal(lf["L"], [1.0, 2.0, 3.0])
    assert np.isfinite(mean_intensity.integral(1.0, 5.0, 1, lf))

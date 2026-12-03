"""SIMPLE's power spectrum model (pk_3d_model.py) on fixed inputs against the
stored references.

validation/references/pk_model_<setup>.h5 (made by python -m
validation.make_model_reference) holds, for each setup in
make_model_reference.SETUPS and each tracer, the signal and noise monopole
and quadrupole of get_models(), its k bins and mode counts, and its P_shot
and S_bar. The setups are configs 1, 2 and 3 (all three selections) and
config 3 with top-hat spectral smoothing, the sky-subtracted intensity and
cross, and all galaxies in the galaxy map but detected ones in the intensity,
realspace_probabilistic (min_flux a 3D mesh, with a detection probability)
and rsd_full (config 3 with RSD: the Kaiser P_m with the config's f(k)).
The RSD signal of SIMPLE a064a48, which made the stored references, is the
Kaiser formula itself (SIMPLE has the factor since ee72018), so the JAX model
is compared with the reference rsd_full with rsd_cell_factor=False, without
the factor sinc(k_par Delta) that it puts on the velocity term by default
(tests/test_rsd_model.py tests that factor against mocks).
Nothing is random, so the model must reproduce them to rounding error.

The window convolution (convolve_window) runs in float32, since make_map
makes float32 pmesh fields, so every multipole carries about 1e-7 of float32
rounding. With a float64 convolution, SIMPLE's multipoles move by at most
7.0e-7 of |signal P0| + |noise P0| in a bin (sky-subtracted intensity of
sky_subtracted_tophat; SIMPLE 19f81ce). So the multipoles are compared to
MULTIPOLE_RTOL = 1e-5 of that scale in each bin, a margin of about 14, and
relative to it because the quadrupoles and the noise can be 0 or cross zero.
k, P_shot and S_bar are float64 and compared to RTOL = 1e-10; the mode counts
exactly.

The JAX port (simple_jax.pk_model) is compared to the same references with
the same tolerances, its inputs computed from the config by the JAX modules
alone (jax_inputs), so the test also checks the chain from the config to the
model. In float64, its signal and noise agreed with SIMPLE's with a float64
window convolution, on the same inputs, to about 1e-14 (SIMPLE cda6b27 and
5b792a5; comparisons run outside this repository), so the 1e-5 here is set
by float32 rounding, not by the port's accuracy. Since step P16 the JAX
window convolution is float32 too; its signal is then within 3.7e-7 of the
stored one (7.0e-7 in float64). JAX's P_shot and S_bar
are compared to JAX_RTOL = 1e-7 instead of 1e-10: they depend on the slice
redshifts, which SIMPLE finds with astropy's z_at_value to about 1e-8
(9e-9 from the JAX ones), so they differ from SIMPLE's by up to 6e-9.
SIMPLE's class on top of it (simple_jax.model.Power_Spectrum_Model) is
compared to the same references with the same tolerances, from what its
get_models() writes to its output file.

One part of the JAX model differs from the stored SIMPLE model on purpose:
the pixel noise of the sky-subtracted intensity, for a sigma that changes
within a slice (setup sky_subtracted_tophat, with config 3's sigma mesh).
SIMPLE a064a48, which made the references, convolves (1 - D_sky)^2 with the
window W sigma; simple_jax.pk_model averages the power of 100 random noise
maps through the estimator (sky_subtracted_white_noise; tested in
test_sky_pixel_noise.py), an unbiased estimate of the exact sum over the
cells. For this tracer the JAX tests compare with the stored noise plus the
difference "exact sum minus SIMPLE's term" (sky_pixel_noise_change), both
computed here with numpy from validation/expectation.py, to
RANDOM_RTOL = 3e-2 of the scale instead of MULTIPOLE_RTOL, because the
average has a random error: over 16 seeds its rms is at most 3.7e-3 of the
scale in P0 and 6.2e-3 in P2 (both in the first bin), and the largest
difference 7.4e-3 and 1.2e-2 (simple-jax at this PR, JAX 0.12.0.1; seed 0,
which the tests use: 2.6e-3 and 1.2e-2). The change itself is much larger:
in this setup the exact pixel noise P0 is 2.05 times SIMPLE's term in the
first bin (k = 0.016 h/Mpc), 1.69 times at k = 0.098 h/Mpc and 1.03 times in
the last bin (k = 0.385 h/Mpc). That the average has no bias is tested in
test_sky_pixel_noise.py, to its much smaller standard error over 32 seeds.
"""
import functools

import astropy.units as u
import h5py
import numpy as np
import pytest
from astropy.cosmology import Cosmology
from astropy.table import Table

from validation import expectation
from validation.configs import load_config
from validation.backends import I_UNIT
from validation.intensity import evaluate, min_flux_is_mesh
from validation.make_model_reference import (SETUPS, model_config, model_reference_file,
                                             run_model)

pytestmark = pytest.mark.fast

RTOL = 1e-10
MULTIPOLE_RTOL = 1e-5
JAX_RTOL = 1e-7
MULTIPOLES = ["signal_P0", "signal_P2", "noise_P0", "noise_P2"]


def load_model_reference(setup):
    """The stored outputs of a setup: {tracer: {key: array}}, and the file's attributes."""
    with h5py.File(model_reference_file(setup), "r") as f:
        stored = {tracer: {key: f[tracer][key][()] for key in f[tracer]} for tracer in f}
        return stored, dict(f.attrs)


@pytest.mark.parametrize("setup", SETUPS)
def test_model_matches_reference(setup):
    pytest.importorskip("simple.pk_3d_model")  # skips the test if SIMPLE is not installed
    stored, _ = load_model_reference(setup)
    results = run_model(model_config(setup))
    assert sorted(results) == sorted(stored)
    for tracer, expected in stored.items():
        assert sorted(results[tracer]) == sorted(expected)
        scale = np.abs(expected["signal_P0"]) + np.abs(expected["noise_P0"])
        np.testing.assert_array_equal(results[tracer]["n_modes"], expected["n_modes"])
        for key in ["k", "P_shot", "S_bar"]:
            np.testing.assert_allclose(results[tracer][key], expected[key], rtol=RTOL,
                                       atol=0, err_msg=f"{tracer} {key}")
        for key in MULTIPOLES:
            assert np.all(np.abs(results[tracer][key] - expected[key]) <= MULTIPOLE_RTOL * scale), \
                f"{tracer} {key}"


def jax_inputs(config):
    """The inputs of simple_jax.pk_model for config, computed by the JAX
    modules: the k grid (k, mu, half-grid weights w, k_par, k_perp), P_lin on
    it, the bias, the growth rate f (None: no RSD), the smoothing lengths
    s_par, s_perp and s_perp_sky (Mpc/h, at the box's redshift), the slice
    redshifts z, I(z) / <I> per slice, the windows W_I and W_g, and for the
    noise: the mask, per slice the intensity Poisson noise P_shot_I and the
    cross noise c (both (Mpc/h)^3) and the galaxy map's n_bar ((h/Mpc)^3),
    and the pixel noise a2_pixel = (sigma / <I>)^2 V_cell per cell ((Mpc/h)^3).
    For a min_flux mesh the values per slice are the expected ones, averaged
    over the cells of the slice and the detection probability."""
    import jax.numpy as jnp
    from simple_jax import cosmology, mean_intensity, noise, pk_model, power_spectrum, smoothing

    astropy_cosmo = Cosmology.read(config["cosmology"], format="ascii.ecsv")
    cosmo = cosmology.from_astropy(astropy_cosmo, config["redshift"])
    h, z_mid, N_mesh = astropy_cosmo.h, config["redshift"], config["N_mesh"]
    box_size = evaluate(config["box_size"], astropy_cosmo).to_value(u.Mpc) * h  # Mpc/h
    k, mu, w = power_spectrum.k_grid(N_mesh, box_size)
    k_par, k_perp = smoothing.wavevectors(N_mesh, box_size)
    k_table, P_table = np.loadtxt(config["input_pk_filename"], unpack=True)
    f_k = None  # the growth rate f(k) on the grid, with RSD only
    if config["RSD"]:
        f_k = pk_model.interpolate(k, *np.loadtxt(config["f_growth_filename"], unpack=True)[:2])

    # the smoothing lengths at z_mid, in Mpc/h
    lambda_0 = evaluate(config["lambda_restframe"]).to_value(u.AA)
    H_mid = cosmology.hubble(z_mid, cosmo) / h  # km/s/(Mpc/h)
    D_M_mid = cosmology.luminosity_distance(z_mid, cosmo) / (1 + z_mid) * h  # Mpc/h, = (1 + z) D_A
    s_par = config["do_spectral_smooth"] * smoothing.sigma_par_wavelength(
        evaluate(config["dlambda"]).to_value(u.AA), lambda_0, H_mid)
    s_perp = config["do_angular_smooth"] * smoothing.sigma_perp(
        evaluate(config["sigma_beam"]).to_value(u.rad), z_mid, D_M_mid / (1 + z_mid))
    s_perp_sky = D_M_mid * evaluate(config["footprint_radius"]).to_value(u.rad)

    # the windows: the mask, times I(z) / <I> for the intensity
    mask = np.ones(N_mesh)
    if "obs_mask" in config:
        with h5py.File(config["obs_mask"], "r") as f:
            mask = f["mask"][()]
    z = noise.slice_redshifts(z_mid, box_size[0], N_mesh[0], cosmo)
    unit = evaluate(config["luminosity_unit"]).to_value(u.erg / u.s)
    lf_table = Table.read(config["luminosity_function"], format="csv")
    Lmin, Lmax = [evaluate(config[key]).to_value(u.erg / u.s) / unit for key in ("Lmin", "Lmax")]
    lf = mean_intensity.luminosity_function_table(lf_table["L"], lf_table["dn/dL"], Lmin, Lmax, unit)
    selection = config["galaxy_selection"]
    S_lim, mesh = None, min_flux_is_mesh(config)
    if mesh:  # one S_lim per cell, and the detection probability p(flux / S_lim)
        with h5py.File(config["min_flux"], "r") as f:
            S_lim = (f["min_flux"][()] * u.Unit(f["min_flux"].attrs["unit"])).to_value(u.erg / u.s / u.cm**2)
        if np.all(S_lim == S_lim[:, :1, :1]):  # the same across each slice: one cell per slice
            S_lim = S_lim[:, :1, :1]
        r_g, w_g = jnp.ones(1), jnp.ones(1)
        if "selection_function" in config:
            table = Table.read(config["selection_function"], format="csv")
            r_g, w_g = mean_intensity.detection_thresholds(table["flux_ratio"], table["p"])
    elif "min_flux" in config:  # a table of S_lim(z), constant beyond its ends
        table = Table.read(config["min_flux"], format="ascii.ecsv")
        S_lim = jnp.interp(z, jnp.asarray(table["redshift"]),
                           jnp.asarray(table["min_flux"].quantity.to_value(u.erg / u.s / u.cm**2)))

    def mean(tracer, selection):  # n_bar or I of each slice
        if mesh:
            return mean_intensity.mesh_mean_per_slice(z, S_lim, tracer, selection, lf, cosmo,
                                                      r_g, w_g, lambda_0)
        return mean_intensity.mean_per_redshift(z, tracer, selection, lf, cosmo, S_lim, lambda_0)

    I = mean("intensity", selection["intensity"])
    I_mean = I.mean()

    # the noise per slice: Poisson noise of the intensity, galaxy density and cross noise
    if mesh and selection["intensity"] != "all":
        L_lim = mean_intensity.mesh_luminosity_limits(z, S_lim, lf, cosmo)
        rho_L, rho_L2 = [mean_intensity.mesh_moment_per_slice(L_lim, selection["intensity"], m, lf,
                                                              r_g, w_g) for m in (1, 2)]
    else:
        L_low, L_high = mean_intensity.luminosity_range(z, selection["intensity"], lf, cosmo, S_lim)
        rho_L, rho_L2 = [mean_intensity.integral(L_low, L_high, m, lf) for m in (1, 2)]
    P_shot_I = pk_model.intensity_shot_noise_per_slice(I / I_mean, rho_L, rho_L2) * h**3
    n_bar = mean("n_gal", selection["n_gal"])
    both = pk_model.common_selection(selection["intensity"], selection["n_gal"])
    c = jnp.zeros(N_mesh[0]) if both is None else mean("intensity", both) / I_mean / n_bar * h**3
    sigma = 0.0  # the pixel noise, in the intensity unit
    if "sigma_noise" in config:  # a mesh
        with h5py.File(config["sigma_noise"], "r") as f:
            sigma = (f["sigma_noise"][()] * u.Unit(f["sigma_noise"].attrs["unit"])).to_value(I_UNIT)
    a2_pixel = (sigma / I_mean)**2 * np.prod(box_size) / np.prod(N_mesh)
    return dict(k=k, mu=mu, w=w, k_par=k_par, k_perp=k_perp, bias=config["bias"], f=f_k,
                P_lin=pk_model.interpolate(k, k_table, P_table), s_par=s_par, s_perp=s_perp,
                s_perp_sky=s_perp_sky, z=z, I_over_mean=I / I_mean,
                W_I=mask * (I / I_mean)[:, None, None], W_g=mask, mask=mask,
                P_shot_I=P_shot_I, c=c, n_bar=n_bar / h**3, a2_pixel=a2_pixel, box_size=box_size)


# the (setup, tracer) whose JAX noise differs from the stored SIMPLE model on
# purpose (see the module docstring)
SKY_PIXEL_NOISE_CHANGED = [("sky_subtracted_tophat", "sky_subtracted_intensity")]
RANDOM_RTOL = 3e-2


def multipole_rtol(setup, tracer):
    """The tolerance of the JAX multipoles, relative to the scale: for the
    noise of SKY_PIXEL_NOISE_CHANGED that of an average over noise maps."""
    return RANDOM_RTOL if (setup, tracer) in SKY_PIXEL_NOISE_CHANGED else MULTIPOLE_RTOL


@functools.lru_cache(maxsize=None)
def sky_pixel_noise_change(setup, tracer):
    """{"P0", "P2"}: the monopole and quadrupole of the exact pixel noise of
    the sky-subtracted intensity minus SIMPLE a064a48's term for it,
    (1 - D_sky)^2 without the k_perp = 0 modes convolved with the window
    W a, a^2 = (sigma / <I>)^2 V_cell, in the setup's bins; zeros for every
    other (setup, tracer). Computed with numpy (validation/expectation.py)
    from the mask, a^2 and sky radius of jax_inputs; 9 s, so kept for the
    second test that needs it."""
    config = model_config(setup)
    if (setup, tracer) not in SKY_PIXEL_NOISE_CHANGED:
        return {"P0": np.zeros(config["nkbin"]), "P2": np.zeros(config["nkbin"])}
    i = jax_inputs(config)
    n, box = config["N_mesh"][0], float(i["box_size"][0])  # a cubic mesh
    W, a2 = np.asarray(i["mask"], dtype=float), np.asarray(i["a2_pixel"], dtype=float)
    D_sky = expectation.sky_tophat(box, n, float(i["s_perp_sky"]))
    k, mu, k_perp = expectation.k_grid(box, n)
    exact = expectation.sky_subtracted_white_noise(W, a2, D_sky)
    simple = expectation.convolve_window(np.where(k_perp == 0, 0.0, (1 - D_sky)**2), W * np.sqrt(a2), W * np.sqrt(a2))
    _, P0, P2 = expectation.bin_multipoles(exact - simple, k, mu, config["kmin"], config["kmax"], config["nkbin"])
    return {"P0": P0, "P2": P2}


def jax_signal(config, inputs):
    """The signal of simple_jax.pk_model for config with inputs (jax_inputs):
    {tracer: {"model" (on the k grid), "k", "n_modes", "signal_P0", "signal_P2"}}."""
    from simple_jax import pk_model, power_spectrum

    i = inputs
    P_m = pk_model.matter_power(i["P_lin"], i["mu"], i["bias"], i["f"])
    D = pk_model.damping(i["k_par"], i["k_perp"], i["s_par"], i["s_perp"],
                         config["do_spectral_tophat_smooth"])
    results = {}
    for tracer, on in config["run_pk"].items():
        if not on:
            continue
        sky = tracer.startswith("sky_subtracted_")
        T = D * pk_model.sky_subtraction_factor(i["k_perp"], i["s_perp_sky"]) if sky else D
        base = tracer.replace("sky_subtracted_", "")
        removed = pk_model.removed_modes(base, i["k"], i["k_perp"])
        model = pk_model.signal(base, P_m, T, removed, i["W_I"], i["W_g"])
        mean_k, P0, P2, n_modes = power_spectrum.bin_multipoles(
            model, i["k"], i["mu"], i["w"], config["kmin"], config["kmax"], config["nkbin"])
        results[tracer] = {"model": model, "k": mean_k, "n_modes": n_modes,
                           "signal_P0": P0, "signal_P2": P2}
    return results


def jax_noise(config, inputs):
    """The noise of simple_jax.pk_model for config with inputs (jax_inputs):
    {tracer: {"model" (on the k grid), "noise_P0", "noise_P2", "P_shot", "S_bar"}},
    P_shot and S_bar (S_bar times the box volume) as SIMPLE writes them."""
    from simple_jax import pk_model, power_spectrum

    i = inputs
    D = pk_model.damping(i["k_par"], i["k_perp"], i["s_par"], i["s_perp"],
                         config["do_spectral_tophat_smooth"])
    W, P_shot_I, c = i["mask"], i["P_shot_I"][:, None, None], i["c"][:, None, None]
    results = {}
    for tracer, on in config["run_pk"].items():
        if not on:
            continue
        sky = None
        if tracer.startswith("sky_subtracted_"):
            sky = pk_model.sky_subtraction_factor(i["k_perp"], i["s_perp_sky"])
        base = tracer.replace("sky_subtracted_", "")
        removed = pk_model.removed_modes(base, i["k"], i["k_perp"])
        if base == "intensity":
            model = pk_model.intensity_noise(D, sky, removed, W, i["P_shot_I"], i["a2_pixel"])
            P_shot, S_bar = np.mean(W**2 * P_shot_I), np.mean(W**2 * i["a2_pixel"])
        elif base == "cross":
            model = pk_model.cross_noise(D if sky is None else D * sky, removed, i["W_g"], W, i["c"])
            P_shot, S_bar = np.mean(W**2 * c), 0.0
        else:
            model = pk_model.galaxy_noise(removed, i["W_g"], i["n_bar"])
            P_shot, S_bar = np.mean(i["W_g"]**2 / i["n_bar"][:, None, None]), 0.0
        _, P0, P2, _ = power_spectrum.bin_multipoles(
            model, i["k"], i["mu"], i["w"], config["kmin"], config["kmax"], config["nkbin"])
        results[tracer] = {"model": model, "noise_P0": P0, "noise_P2": P2,
                           "P_shot": P_shot, "S_bar": S_bar}
    return results


@pytest.mark.parametrize("setup", SETUPS)
def test_jax_signal_matches_reference(setup):
    pytest.importorskip("jax")  # skips the test without JAX
    stored, _ = load_model_reference(setup)
    config = model_config(setup)
    results = jax_signal(config, jax_inputs(config))
    assert sorted(results) == sorted(stored)
    for tracer, expected in stored.items():
        scale = np.abs(expected["signal_P0"]) + np.abs(expected["noise_P0"])
        np.testing.assert_array_equal(results[tracer]["n_modes"], expected["n_modes"])
        np.testing.assert_allclose(results[tracer]["k"], expected["k"], rtol=RTOL, atol=0)
        for key in ["signal_P0", "signal_P2"]:
            assert np.all(np.abs(results[tracer][key] - expected[key]) <= MULTIPOLE_RTOL * scale), \
                f"{tracer} {key}"


def test_jax_gradient():
    # jax.grad of the intensity signal P0 in one bin (config 3, all galaxies)
    # with respect to the bias and the smoothing lengths, against central
    # finite differences with steps of 1e-2 of each value. The window
    # convolution is float32 (step P16), so steps of 1e-4 would leave the
    # differences dominated by float32 rounding (up to 5e-4 of the
    # derivative); with 1e-2 they differ from the gradient by at most 1.6e-5
    # (rounding and truncation), and the exact d P0 / d bias = 2 P0 / bias by 4e-7
    jax = pytest.importorskip("jax")
    config = model_config("realspace_paper_small_all")
    inputs = jax_inputs(config)

    def P0(params):
        return jax_signal(config, dict(inputs, **params))["intensity"]["signal_P0"][10]

    params = {"bias": 1.5, "s_par": float(inputs["s_par"]), "s_perp": float(inputs["s_perp"])}
    grad = jax.grad(P0)(params)
    for key, value in params.items():
        step = 1e-2 * value
        finite = (P0(dict(params, **{key: value + step}))
                  - P0(dict(params, **{key: value - step}))) / (2 * step)
        assert grad[key] == pytest.approx(float(finite), rel=1e-4), key


@pytest.mark.parametrize("setup", SETUPS)
def test_jax_noise_matches_reference(setup):
    pytest.importorskip("jax")  # skips the test without JAX
    stored, _ = load_model_reference(setup)
    config = model_config(setup)
    results = jax_noise(config, jax_inputs(config))
    assert sorted(results) == sorted(stored)
    for tracer, expected in stored.items():
        scale = np.abs(expected["signal_P0"]) + np.abs(expected["noise_P0"])
        for key in ["P_shot", "S_bar"]:
            np.testing.assert_allclose(results[tracer][key], expected[key], rtol=JAX_RTOL, atol=0,
                                       err_msg=f"{tracer} {key}")
        change = sky_pixel_noise_change(setup, tracer)
        for key in ["noise_P0", "noise_P2"]:
            assert np.all(np.abs(results[tracer][key] - expected[key] - change[key[-2:]])
                          <= multipole_rtol(setup, tracer) * scale), f"{tracer} {key}"


@pytest.mark.parametrize("setup", SETUPS)
def test_model_class_matches_reference(setup, tmp_path):
    # simple_jax.model.Power_Spectrum_Model, SIMPLE's class on top of
    # simple_jax.pk_model: what get_models() writes to out_filename (the
    # monopole and quadrupole of signal plus noise, k_bins, n_modes, P_shot
    # and S_bar) against the references, with the tolerances above
    pytest.importorskip("jax")  # skips the test without JAX
    from simple_jax.model import Power_Spectrum_Model

    stored, _ = load_model_reference(setup)
    out_filename = str(tmp_path / "model.h5")
    # rsd_cell_factor=False: the stored models are those of SIMPLE a064a48, whose
    # RSD signal (setup rsd_full) is the Kaiser formula without sinc(k_par Delta)
    Power_Spectrum_Model(model_config(setup), out_filename=out_filename,
                         rsd_cell_factor=False).get_models()
    with h5py.File(out_filename, "r") as f:
        written = {tracer: {key: f[tracer][key][()] for key in f[tracer]} for tracer in f}
        # the units of the file are text that astropy reads back as a quantity
        # (Mpc/h as a number times Mpc, not the name of self.Mpch)
        for tracer in f:
            assert u.Quantity(f[tracer]["k_bins"].attrs["unit"]).unit.is_equivalent(1 / u.Mpc)
            for key in ["monopole", "quadrupole", "P_shot", "S_bar"]:
                unit = u.Quantity(f[tracer][key].attrs["unit"]).unit
                n = 0 if tracer == "n_gal" else 1 if "cross" in tracer else 2
                assert unit.is_equivalent(I_UNIT**n * u.Mpc**3), f"{tracer} {key} {unit}"
    assert sorted(written) == sorted(stored)
    for tracer, expected in stored.items():
        result = written[tracer]
        scale = np.abs(expected["signal_P0"]) + np.abs(expected["noise_P0"])
        np.testing.assert_array_equal(result["n_modes"], expected["n_modes"])
        np.testing.assert_allclose(result["k_bins"], expected["k"], rtol=RTOL, atol=0)
        for key in ["P_shot", "S_bar"]:
            np.testing.assert_allclose(result[key], expected[key], rtol=JAX_RTOL, atol=0,
                                       err_msg=f"{tracer} {key}")
        for written_key, ell in [("monopole", "P0"), ("quadrupole", "P2")]:
            total = expected["signal_" + ell] + expected["noise_" + ell] + sky_pixel_noise_change(setup, tracer)[ell]
            assert np.all(np.abs(result[written_key] - total) <= multipole_rtol(setup, tracer) * scale), \
                f"{tracer} {written_key}"


@pytest.mark.parametrize("setup", SETUPS)
def test_model_class_noise(setup):
    # Power_Spectrum_Model.get_noise(tracer), the documented way to the
    # model's noise (fix plan PR 7d): the noise monopole and quadrupole per k
    # bin and the levels P_shot and S_bar against the references, with the
    # tolerances above; get_model's monopole minus the noise is the stored
    # signal; and the three attributes of the other noise model stay None
    pytest.importorskip("jax")  # skips the test without JAX
    from simple_jax.model import Power_Spectrum_Model

    stored, _ = load_model_reference(setup)
    model = Power_Spectrum_Model(model_config(setup), rsd_cell_factor=False)  # as the stored models
    for tracer, expected in stored.items():
        noise = model.get_noise(tracer)
        assert sorted(noise) == ["P0", "P2", "P_shot", "S_bar", "k"]
        scale = np.abs(expected["signal_P0"]) + np.abs(expected["noise_P0"])
        np.testing.assert_allclose(noise["k"], expected["k"], rtol=RTOL, atol=0)
        for key in ["P_shot", "S_bar"]:
            assert isinstance(noise[key], float)
            np.testing.assert_allclose(noise[key], expected[key], rtol=JAX_RTOL, atol=0, err_msg=f"{tracer} {key}")
        change = sky_pixel_noise_change(setup, tracer)
        for ell in ["P0", "P2"]:
            assert np.all(np.abs(noise[ell] - expected["noise_" + ell] - change[ell])
                          <= multipole_rtol(setup, tracer) * scale), f"{tracer} {ell}"
        k, P0, P2 = model.get_model(tracer)
        assert np.all(np.abs(P0 - noise["P0"] - expected["signal_P0"]) <= MULTIPOLE_RTOL * scale), tracer
    assert model.im_shot_noise_model is None  # only set with do_model_shot_noise
    with pytest.raises(ValueError, match="Tracer must be"):
        model.get_noise("intensity_noise")


def test_model_class_noise_maps():
    # The attributes noise_maps and noise_maps_seed of Power_Spectrum_Model
    # reach the pixel noise of sky_subtracted_intensity (setup
    # sky_subtracted_tophat: a mask and a sigma mesh, so the model averages
    # over noise maps): the defaults are 100 and 0 and give the model of
    # pk_model.intensity_noise with n_maps=100, seed=0 (what jax_noise
    # computes); another seed or number of maps gives another noise P0, and
    # the defaults again the first one. The noise of intensity, without sky
    # subtraction, uses no noise maps and stays the same.
    pytest.importorskip("jax")  # skips the test without JAX
    from simple_jax.model import Power_Spectrum_Model

    config = model_config("sky_subtracted_tophat")
    model = Power_Spectrum_Model(config, rsd_cell_factor=False)
    assert (model.noise_maps, model.noise_maps_seed) == (100, 0)

    def noise(tracer, n_maps, seed):
        model.noise_maps, model.noise_maps_seed = n_maps, seed
        return model.get_noise(tracer)["P0"]

    default = noise("sky_subtracted_intensity", 100, 0)
    direct = jax_noise(config, jax_inputs(config))["sky_subtracted_intensity"]["noise_P0"]
    np.testing.assert_allclose(default, direct, rtol=1e-6, atol=0)
    other_seed, fewer_maps = noise("sky_subtracted_intensity", 100, 1), noise("sky_subtracted_intensity", 50, 0)
    for other in (other_seed, fewer_maps):
        # different, but only by the random error (below 3 % of the noise P0 in every bin)
        assert 1e-5 < np.max(np.abs(other / default - 1)) < 0.03
    np.testing.assert_array_equal(noise("sky_subtracted_intensity", 100, 0), default)
    np.testing.assert_array_equal(noise("intensity", 50, 1), noise("intensity", 100, 0))


def test_model_class_noise_of_random_catalogs():
    # get_noise with do_model_shot_noise (the Poisson noise of random
    # catalogs), on 16^3 cells in a 128 Mpc/h box (realspace_unsmoothed with
    # a scalar pixel noise, default k bins, seed_lognormal = 1): P_shot is
    # the array on the rfft half grid that model_shot_noise keeps in
    # im_shot_noise_model (n_gal: ngal_shot_noise_model), not 0; S_bar is
    # that of the default model; and get_model's P0 and P2 minus the noise
    # are those of the default model minus its noise (the same signal), to
    # 1e-6 of the largest P0 (the difference found is 1e-8: float32 sums)
    pytest.importorskip("jax")  # skips the test without JAX
    from simple_jax.model import Power_Spectrum_Model

    config = dict(load_config("realspace_unsmoothed"), box_size="np.array([128, 128, 128]) * u.Mpc / cosmo.h",
                  N_mesh=[16, 16, 16], kmin=None, kmax=None, nkbin=None, seed_lognormal=1,
                  sigma_noise="4.25e-12 * u.erg / u.s / u.cm**2 / u.sr / u.AA")
    default = Power_Spectrum_Model(config)
    model = Power_Spectrum_Model(config, do_model_shot_noise=True)
    for tracer, attribute in [("intensity", "im_shot_noise_model"), ("n_gal", "ngal_shot_noise_model")]:
        noise, expected = model.get_noise(tracer), default.get_noise(tracer)
        assert noise["P_shot"] is getattr(model, attribute)
        assert noise["P_shot"].shape == (16, 16, 9) and np.all(noise["P_shot"] > 0)
        assert noise["S_bar"] == expected["S_bar"] and (noise["S_bar"] > 0) == (tracer == "intensity")
        assert np.any(noise["P0"] != expected["P0"])  # another noise model
        k, P0, P2 = model.get_model(tracer)
        k_default, P0_default, P2_default = default.get_model(tracer)
        scale = 1e-6 * np.max(np.abs(P0_default))
        np.testing.assert_allclose(P0 - noise["P0"], P0_default - expected["P0"], rtol=0, atol=scale)
        np.testing.assert_allclose(P2 - noise["P2"], P2_default - expected["P2"], rtol=0, atol=scale)


@pytest.mark.parametrize("setup", ["realspace_paper_small_detected", "realspace_probabilistic"])
def test_model_class_means(setup):
    # the model's SIMPLE names for its means give the expected ones it uses
    # (slice_inputs), for a flux-limit table (config 3, detected) and for a
    # min_flux mesh (realspace_probabilistic),
    # where the mock measures the painted meshes, which the model does not
    # have: mean_intensity_per_redshift_mesh, mean_ngal_per_redshift_mesh
    # and mean_intensity, as SIMPLE's model (use_mesh_means=False)
    pytest.importorskip("jax")  # skips the test without JAX
    import astropy.units as u
    from simple_jax.model import Power_Spectrum_Model

    model = Power_Spectrum_Model(model_config(setup))
    I_over_mean, _, _, n_bar, I_mean = model.slice_inputs()
    h = model.astropy_cosmo.h
    I = model.mean_intensity_per_redshift_mesh[:, 0, 0].to_value(model.unit)
    n = model.mean_ngal_per_redshift_mesh[:, 0, 0].to_value(u.Mpc**-3) / h**3  # (h/Mpc)^3, converted here by hand
    np.testing.assert_allclose(I, np.asarray(I_over_mean * I_mean), rtol=1e-12)
    np.testing.assert_allclose(n, np.asarray(n_bar), rtol=1e-12)
    np.testing.assert_allclose(model.mean_intensity.to_value(model.unit), float(I_mean), rtol=1e-12)


def test_model_class_from_file(tmp_path):
    # Power_Spectrum_Model.from_file of a mock saved with save_to_file
    # (config 3, detected galaxies: mask, flux-limit table, sigma mesh) gives
    # the same model as the class made from the config, and keeps only the
    # meshes in only_meshes
    pytest.importorskip("jax")  # skips the test without JAX
    import astropy.units as u
    from simple_jax.simple_interface import LognormalIntensityMock
    from simple_jax.model import Power_Spectrum_Model

    config = model_config("realspace_paper_small_detected")
    mock = LognormalIntensityMock(config)
    mock.cat = {"Position": np.zeros((0, 3)) * mock.Mpch}  # no galaxies
    mock.intensity_mesh = mock.noise_mesh = np.ones(mock.N_mesh) * mock.unit
    mock.n_gal_mesh = np.ones(mock.N_mesh) / u.Mpc**3
    mock.save_to_file(str(tmp_path / "mock.h5"))
    loaded = Power_Spectrum_Model.from_file(str(tmp_path / "mock.h5"), str(tmp_path / "model.h5"))
    assert loaded.noise_mesh is not None and loaded.intensity_mesh is None
    model = Power_Spectrum_Model(config)
    for tracer in model.tracers:
        np.testing.assert_array_equal(loaded.get_model(tracer), model.get_model(tracer))


def test_model_class_from_file_lognormal_P(tmp_path):
    # from_file passes lognormal_P on: the loaded model with lognormal_P=True
    # is the model made from the config with lognormal_P=True
    pytest.importorskip("jax")  # skips the test without JAX
    from simple_jax.simple_interface import LognormalIntensityMock
    from simple_jax.model import Power_Spectrum_Model

    config = model_config("realspace_unsmoothed")
    mock = LognormalIntensityMock(config)
    mock.cat = {"Position": np.zeros((0, 3)) * mock.Mpch}  # no galaxies
    mock.save_to_file(str(tmp_path / "mock.h5"))
    loaded = Power_Spectrum_Model.from_file(str(tmp_path / "mock.h5"), None, only_meshes=(),
                                            lognormal_P=True)
    model = Power_Spectrum_Model(config, lognormal_P=True)
    assert loaded.lognormal_P is True
    np.testing.assert_array_equal(loaded.get_model("n_gal"), model.get_model("n_gal"))


def test_model_class_from_file_rsd_cell_factor(tmp_path):
    # from_file passes rsd_cell_factor on: with RSD the loaded model is the
    # model made from the config, with the factor (the default) and without,
    # and the two differ
    pytest.importorskip("jax")  # skips the test without JAX
    from simple_jax.simple_interface import LognormalIntensityMock
    from simple_jax.model import Power_Spectrum_Model

    config = model_config("rsd_full")
    mock = LognormalIntensityMock(config)
    mock.cat = {"Position": np.zeros((0, 3)) * mock.Mpch}  # no galaxies
    mock.save_to_file(str(tmp_path / "mock.h5"))
    quadrupoles = []
    for kwargs in ({}, {"rsd_cell_factor": False}):
        loaded = Power_Spectrum_Model.from_file(str(tmp_path / "mock.h5"), None, only_meshes=(), **kwargs)
        assert loaded.rsd_cell_factor is kwargs.get("rsd_cell_factor", True)
        loaded_model = loaded.get_model("n_gal")
        np.testing.assert_array_equal(loaded_model, Power_Spectrum_Model(config, **kwargs).get_model("n_gal"))
        quadrupoles.append(np.asarray(loaded_model[2]))
    assert np.max(np.abs(quadrupoles[0] / quadrupoles[1] - 1)) > 0.1


def test_model_class_masks():
    # galaxy_mask and intensity_mask: both equal to config 2's mask, without
    # obs_mask, give the model of config 2 (realspace_masked); the galaxy
    # mask alone gives its n_gal model and leaves the intensity as without a mask
    pytest.importorskip("jax")  # skips the test without JAX
    from simple_jax.model import Power_Spectrum_Model

    masked = model_config("realspace_masked")
    unmasked = {key: value for key, value in masked.items() if key != "obs_mask"}
    with h5py.File(masked["obs_mask"], "r") as f:
        mask = f["mask"][()]
    expected = {name: {tracer: Power_Spectrum_Model(config).get_model(tracer)
                       for tracer in ["intensity", "n_gal"]}
                for name, config in [("masked", masked), ("unmasked", unmasked)]}
    both = Power_Spectrum_Model(unmasked, galaxy_mask=mask, intensity_mask=mask)
    galaxy = Power_Spectrum_Model(unmasked, galaxy_mask=mask)
    for tracer in ["intensity", "n_gal"]:
        np.testing.assert_allclose(both.get_model(tracer), expected["masked"][tracer], rtol=1e-12)
    np.testing.assert_allclose(galaxy.get_model("n_gal"), expected["masked"]["n_gal"], rtol=1e-12)
    np.testing.assert_allclose(galaxy.get_model("intensity"), expected["unmasked"]["intensity"],
                               rtol=1e-12)


def test_model_class_masks_shot_noise():
    # the same with do_model_shot_noise: the random catalog and its shuffles
    # depend only on the seed and N_gal, not on the masks, so galaxy_mask
    # alone gives exactly the n_gal noise of config 2 (realspace_masked) and
    # the intensity noise without a mask (catches W and W_g swapped in
    # model_shot_noise). The configs have no seed_lognormal, so one is set:
    # without it each instance draws its own, as in SIMPLE.
    pytest.importorskip("jax")  # skips the test without JAX
    from simple_jax.model import Power_Spectrum_Model

    masked = dict(model_config("realspace_masked"), seed_lognormal=1)
    unmasked = {key: value for key, value in masked.items() if key != "obs_mask"}
    with h5py.File(masked["obs_mask"], "r") as f:
        mask = f["mask"][()]
    models = {"masked": Power_Spectrum_Model(masked, do_model_shot_noise=True),
              "unmasked": Power_Spectrum_Model(unmasked, do_model_shot_noise=True),
              "galaxy": Power_Spectrum_Model(unmasked, do_model_shot_noise=True, galaxy_mask=mask)}
    for model in models.values():
        model.model_shot_noise()
    noise = {name: {"intensity": model.im_shot_noise_model, "n_gal": model.ngal_shot_noise_model}
             for name, model in models.items()}
    for tracer, expected in [("n_gal", "masked"), ("intensity", "unmasked")]:
        np.testing.assert_allclose(noise["galaxy"][tracer], noise[expected][tracer], rtol=1e-12,
                                   atol=1e-12 * np.max(np.abs(noise[expected][tracer])))
        np.testing.assert_allclose(models["galaxy"].get_model(tracer),
                                   models[expected].get_model(tracer), rtol=1e-12)


def test_model_class_tables_from_the_cosmology(tmp_path):
    # without input_pk_filename and f_growth_filename, P_lin(k) and f(k) come
    # from the cosmology (simple_jax.linear_power at z_mid): setup rsd_full
    # without the files gives the same model as with files holding those tables
    pytest.importorskip("jax")  # skips the test without JAX
    from simple_jax import linear_power
    from simple_jax.model import Power_Spectrum_Model

    config = {key: value for key, value in model_config("rsd_full").items()
              if key not in ["input_pk_filename", "f_growth_filename"]}
    model = Power_Spectrum_Model(config)
    k, P, f = linear_power.compute_pk_simple(model.astropy_cosmo, model.n_s, model.lnAs, model.z_mid)
    np.savetxt(tmp_path / "pk.txt", np.column_stack([k, P]), fmt="%.18e")
    np.savetxt(tmp_path / "f.txt", np.column_stack([k, f]), fmt="%.18e")
    tables = Power_Spectrum_Model(dict(config, input_pk_filename=str(tmp_path / "pk.txt"),
                                       f_growth_filename=str(tmp_path / "f.txt")))
    for tracer in model.tracers:
        np.testing.assert_allclose(model.get_model(tracer), tables.get_model(tracer), rtol=1e-12)


def shot_noise_offsets(config):
    """For each tracer of config (seed 1): the noise monopole and quadrupole
    of do_model_shot_noise (P0, P2) and of the default noise model (A0, A2),
    and the number of modes per bin."""
    from simple_jax import power_spectrum
    from simple_jax.model import Power_Spectrum_Model

    analytic = Power_Spectrum_Model(dict(config, seed_lognormal=1))
    shuffled = Power_Spectrum_Model(dict(config, seed_lognormal=1), do_model_shot_noise=True)
    for model in (analytic, shuffled):
        model.Plin = lambda k: 0 * k  # the noise alone
    k, mu, w = power_spectrum.k_grid(analytic.N_mesh, analytic.box)
    n_modes = np.asarray(power_spectrum.bin_multipoles(
        0 * k, k, mu, w, analytic.kmin, analytic.kmax, analytic.nkbin)[3])
    results = {tracer: (*shuffled.get_model(tracer)[1:], *analytic.get_model(tracer)[1:])
               for tracer in analytic.tracers}
    return results, n_modes, shuffled


def test_model_shot_noise():
    # do_model_shot_noise: the Poisson noise of shuffled random catalogs
    # (model_shot_noise, N_real = 10 shuffles, seed 1) against the noise from
    # the luminosity function (the default).
    # 1. Setup sky_subtracted_tophat (all five tracers, top-hat and Gaussian
    # smoothing, detected galaxies in the intensity map, all in the galaxy
    # map) without the mask and with a pixel noise sigma that is the same in
    # every cell, where both noise models are exact (with a sigma that changes
    # across a slice the default sky-subtracted pixel noise is off; project
    # files model-class/sky-pixel-noise/). In each bin the monopoles must
    # agree to 10 standard errors A0 / sqrt(n_modes N_real); their means over
    # the bins, weighted by the modes, to 1 % (3 % for the cross power, whose
    # error is larger); the quadrupoles' weighted mean differences to 3 % of
    # the monopole. For seeds 1-10 the largest deviations were 6.5 standard
    # errors (cross), 0.48 % (1.3 % cross) and 1.0 % (project files
    # model-class/shot_noise_test_margins.py).
    # 2. Config 3 with detected galaxies, with its mask, where the two models
    # differ (the shuffled noise is damped after the window): their weighted
    # mean monopoles agree to 3 % (over 75 seeds, on average by 0.3 %,
    # -0.01 % and 0.6 % for the intensity, n_gal and cross;
    # model-class/shot_noise_compare_out.txt). This one checks the slice means
    # that the mask makes matter.
    # 3. The same seed gives the same noise.
    pytest.importorskip("jax")  # skips the test without JAX
    config = {key: value for key, value in model_config("sky_subtracted_tophat").items()
              if key != "obs_mask"}
    config["sigma_noise"] = "5.3e-23 * u.erg / u.s / u.cm**2 / u.arcsec**2 / u.AA"
    results, n_modes, shuffled = shot_noise_offsets(config)
    for tracer, (P0, P2, A0, A2) in results.items():
        tolerance = 0.03 if tracer.endswith("cross") else 0.01
        assert np.all(np.abs(P0 - A0) < 10 * A0 / np.sqrt(10 * n_modes)), tracer
        assert abs(np.sum(n_modes * (P0 / A0 - 1)) / np.sum(n_modes)) < tolerance, tracer
        assert abs(np.sum(n_modes * (P2 - A2) / A0) / np.sum(n_modes)) < 0.03, tracer
    first = shuffled.im_shot_noise_model
    shuffled.model_shot_noise()
    np.testing.assert_array_equal(shuffled.im_shot_noise_model, first)
    results, n_modes, _ = shot_noise_offsets(model_config("realspace_paper_small_detected"))
    for tracer, (P0, P2, A0, A2) in results.items():
        assert abs(np.sum(n_modes * (P0 / A0 - 1)) / np.sum(n_modes)) < 0.03, tracer


def test_jax_interpolate():
    # pk_model.interpolate against scipy's interp1d with extrapolation (as
    # SIMPLE reads P_lin and f), inside and beyond an uneven table; the
    # references do not reach beyond the P_lin table (k from 7.5e-5 to 1e4 h/Mpc)
    pytest.importorskip("jax")
    from scipy.interpolate import interp1d
    from simple_jax import pk_model

    x_table, y_table = np.array([0.1, 0.3, 0.4, 1.0]), np.array([2.0, -1.0, 5.0, 4.0])
    x = np.array([0.0, 0.1, 0.2, 0.3, 0.35, 0.9, 1.0, 1.7])
    np.testing.assert_allclose(pk_model.interpolate(x, x_table, y_table),
                               interp1d(x_table, y_table, fill_value="extrapolate")(x),
                               rtol=1e-14, atol=1e-14)


def test_jax_kaiser():
    # the RSD signal is (b + f mu^2)^2 P_lin, as SIMPLE's kaiser_pkmu (the
    # reference rsd_full checks it on the k grid of config 3), with the
    # velocity term f mu^2 times c if c is given
    pytest.importorskip("jax")
    from simple_jax import pk_model

    mu, f, P = np.linspace(0, 1, 5), np.linspace(0.9, 1.1, 5), np.linspace(1e3, 2e3, 5)
    np.testing.assert_allclose(pk_model.matter_power(P, mu, 1.5, f), (1.5 + f * mu**2)**2 * P,
                               rtol=1e-14)
    np.testing.assert_allclose(pk_model.matter_power(P, mu, 1.5, f, 0.5),
                               (1.5 + 0.5 * f * mu**2)**2 * P, rtol=1e-14)
    np.testing.assert_allclose(pk_model.matter_power(P, mu, 1.5), 1.5**2 * P, rtol=1e-14)


def test_jax_tophat_cross_keeps_the_sign():
    # Without a mask the cross signal is P_m D. With a top-hat along the line
    # of sight D = sinc(k_par s_par / 2) exp(-k_perp^2 s_perp^2 / 2) is
    # negative where 2 pi < k_par s_par < 4 pi, and the port keeps that sign
    # (SIMPLE uses |D| there; see the pk_model docstring). 8 cells of 1 Mpc/h
    # along the LOS and s_par = 3 Mpc/h reach k_par s_par = 3 pi.
    pytest.importorskip("jax")
    from simple_jax import pk_model, power_spectrum, smoothing

    N_mesh, box_size = (8, 4, 4), (8.0, 4.0, 4.0)
    k, mu, _ = power_spectrum.k_grid(N_mesh, box_size)
    k_par, k_perp = smoothing.wavevectors(N_mesh, box_size)
    D = pk_model.damping(k_par, k_perp, 3.0, 0.5, tophat=True)
    removed = pk_model.removed_modes("cross", k, k_perp)
    P_m = pk_model.matter_power(1e3 / (1 + k), mu, 1.5)
    model = pk_model.signal("cross", P_m, D, removed, np.ones(N_mesh), np.ones(N_mesh))
    expected = np.where(removed, 0.0, P_m * D)
    assert np.any(expected < 0)
    # to 1e-6: the window convolution is float32 (measured: 6.9e-8 and 1.6e-7 x 2 (Mpc/h)^3)
    np.testing.assert_allclose(model, expected, rtol=0, atol=1e-6 * np.max(np.abs(expected)))
    # the same for the cross noise, P_m replaced by a cross noise c = 2 (Mpc/h)^3
    noise = pk_model.cross_noise(D, removed, np.ones(N_mesh), np.ones(N_mesh), np.full(8, 2.0))
    np.testing.assert_allclose(noise, np.where(removed, 0.0, 2.0 * D), rtol=0, atol=1e-6 * 2.0)


def test_jax_galaxy_noise():
    # the n_gal Poisson noise is mean(W_g^2 / n_bar(z)) in every mode but k = 0
    pytest.importorskip("jax")
    from simple_jax import pk_model, power_spectrum, smoothing

    k, _, _ = power_spectrum.k_grid((4, 4, 4), (4.0, 4.0, 4.0))
    _, k_perp = smoothing.wavevectors((4, 4, 4), (4.0, 4.0, 4.0))
    W_g, n_bar = np.random.default_rng(2).uniform(size=(4, 4, 4)), np.array([1.0, 2.0, 3.0, 4.0])
    noise = pk_model.galaxy_noise(pk_model.removed_modes("n_gal", k, k_perp), W_g, n_bar)
    expected = np.where(k == 0, 0.0, np.mean(W_g**2 / n_bar[:, None, None]))
    np.testing.assert_allclose(noise, expected, rtol=1e-14)


def test_jax_intensity_shot_noise_empty_slice():
    # (I / <I>)^2 rho_L2 / rho_L^2 in each slice, and 0 (as in SIMPLE, which
    # computes X^2 rho_L2 / <I>^2) in a slice without galaxies in the map,
    # where I = rho_L = rho_L2 = 0, instead of 0/0; its gradient is finite too
    jax = pytest.importorskip("jax")
    from simple_jax import pk_model

    I, rho_L, rho_L2 = np.array([0.5, 0.0, 1.5]), np.array([2.0, 0.0, 6.0]), np.array([8.0, 0.0, 72.0])
    np.testing.assert_allclose(pk_model.intensity_shot_noise_per_slice(I, rho_L, rho_L2),
                               [0.5, 0.0, 4.5], rtol=1e-14)
    grad = jax.grad(lambda r: pk_model.intensity_shot_noise_per_slice(I, r, rho_L2).sum())(rho_L)
    assert np.all(np.isfinite(grad))


def test_jax_removed_modes():
    # n_gal loses only k = 0 (for a min_flux mesh too, since SIMPLE #21);
    # the intensity and cross lose k_perp = 0
    pytest.importorskip("jax")
    from simple_jax import pk_model, power_spectrum, smoothing

    k, _, _ = power_spectrum.k_grid((4, 4, 4), (4.0, 4.0, 4.0))
    _, k_perp = smoothing.wavevectors((4, 4, 4), (4.0, 4.0, 4.0))
    k_perp_0 = np.broadcast_to(k_perp == 0, k.shape)
    np.testing.assert_array_equal(pk_model.removed_modes("n_gal", k, k_perp), k == 0)
    for tracer in ["intensity", "cross"]:
        removed = np.broadcast_to(pk_model.removed_modes(tracer, k, k_perp), k.shape)
        np.testing.assert_array_equal(removed, k_perp_0)


def test_jax_convolve_window():
    # pk_model.convolve_window against the convolution written out on a small
    # grid of N cells: P_W(k) = Re sum_q P(q) W~_1(k - q) W~_2(k - q)^*, with
    # W~(k) = (1/N) sum_x W(x) e^{-ik.x}, for a random P with P(-q) = P(q) and
    # random W_1 != W_2 (the references' windows cannot tell W_1 from W_2: the
    # mask is the same in every slice and I(z) / <I> changes only along the
    # LOS, so the mean of W_g(x + r) W_I(x) is that of W_g(x + r) W_g(x))
    pytest.importorskip("jax")
    from simple_jax import pk_model

    shape = (4, 6, 5)  # non-cubic, odd last axis
    rng = np.random.default_rng(1)
    R = rng.normal(size=shape)
    P = (R + np.roll(R[::-1, ::-1, ::-1], 1, axis=(0, 1, 2))) / 2  # P(-q) = P(q) on the FFT grid
    W1, W2 = rng.uniform(size=shape), rng.uniform(size=shape)
    W1_tilde, W2_tilde = np.fft.fftn(W1) / W1.size, np.fft.fftn(W2) / W2.size
    expected = np.zeros(shape)
    for q in np.ndindex(shape):  # W~(k - q) on the grid is W~ rolled by q
        expected += P[q] * np.real(np.roll(W1_tilde * np.conj(W2_tilde), q, axis=(0, 1, 2)))
    # to 1e-6: convolve_window is float32 (measured: 2.3e-7)
    np.testing.assert_allclose(pk_model.convolve_window(P[:, :, :3], W1, W2), expected[:, :, :3],
                               rtol=0, atol=1e-6 * np.max(np.abs(expected)))
    # a P that depends only on k_perp may be passed without the k_par axis
    P_perp = np.broadcast_to(P[:1], shape)
    np.testing.assert_allclose(pk_model.convolve_window(P_perp[:1, :, :3], W1, W2),
                               pk_model.convolve_window(P_perp[:, :, :3], W1, W2), rtol=1e-14)


@pytest.mark.parametrize("setup", SETUPS)
def test_reference_is_complete(setup):
    # Checks of the stored file that do not need SIMPLE: one group per tracer
    # in the setup's run_pk, finite multipoles, and the code versions
    stored, attrs = load_model_reference(setup)
    run_pk = model_config(setup)["run_pk"]
    assert sorted(stored) == sorted(tracer for tracer, on in run_pk.items() if on)
    for values in stored.values():
        assert all(np.all(np.isfinite(values[key])) for key in MULTIPOLES)
    for key in ["simple_commit", "simple_jax_commit"]:
        assert attrs[key] != "unknown" and not attrs[key].endswith("dirty"), key

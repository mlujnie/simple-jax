"""The redshift-space model against mocks that do not come from SIMPLE.

test_rsd.py compares redshift-space mocks with a stored ensemble of SIMPLE,
which is made in the same way: every galaxy gets the velocity of its
generator cell and is painted in the nearest cell of the same grid. A
property of that construction is the same on both sides and cannot be seen
there. Here the mocks are compared with the model
(simple_jax.model.Power_Spectrum_Model), whose RSD signal is

    (b + f mu^2 sinc(k_par Delta))^2 P_lin,   Delta the cell size,

the Kaiser formula (Kaiser 1987, MNRAS 227, 1) with the factor of
simple_jax.pk_model.rsd_cell_factor on the velocity term (derivation:
docs/rsd.md; audit finding W2).

The setup, SETUP below: a box of 256 Mpc/h with 32^3 cells (Delta = 8 Mpc/h,
k_N = 0.393 h/Mpc), astropy's Planck18, one redshift z = 2 for all galaxies,
bias 1.5, all galaxies of a Schechter luminosity function above 2e41 erg/s in
the galaxy map (236,685 on average, 1/n_bar = 70.9 (Mpc/h)^3), no mask, no
smoothing, no noise. The input P(k) is the P_lin(k) that
simple_jax.linear_power computes for this cosmology (n_s = 0.9645,
ln(1e10 A_s) = 3.094) times 0.05, and f(k) is the table computed with it
(f = 0.955 to 0.956 at the k of the grid). The small amplitude keeps the lognormal field
nearly Gaussian and the shifts small (their standard deviation is 0.43 Mpc/h,
0.05 cells), which is where the linear model should hold. 8 bins in k from
k_F / 2 (k_F = 2 pi / 256 h/Mpc) to k_N, so that the mode k = 0 is in no bin.
240 mocks, seeds 1 to 240, from run_batch, 16 per call.

The tolerance in each bin is 3 standard errors of the ensemble mean plus 1 %
of the model's monopole, for the monopole and the quadrupole, in the bins
with mean k < k_N / 2 (4 bins). The 1 % is for what the model leaves out,
which is about 0.5 % of the monopole here (measured on 480 mocks at simple-jax
9c6dc4e, before simple-jax #127 changed P_lin by about 1 %: the mean
monopole is 0.3 to 1.1 % below the model in these bins): the part of the
painted map that depends on |s| (docs/rsd.md), and the lognormal field on
the grid (P_LN in place of b^2 P_lin). Above k_N / 2 the part in |s| grows:
the quadrupole of 480 mocks is 6, 12, 19 and 58 % above the model in the four
upper bins (3 to 5 standard errors), so these bins are not tested here.

Measured at simple-jax 4458c88 (CPU, JAX 0.12.0.1, Python 3.12), in the 4 bins
tested, as |mock - model| / tolerance: with the factor at most 0.38 (P0)
and 0.36 (P2); with the Kaiser formula itself (rsd_cell_factor=False) up to
2.6 (P0) and 3.9 (P2), so test_kaiser_formula_alone_fails shows that the
test sees the factor. The mocks do not tell sinc(k_par Delta) from
sinc(k Delta) at this level (found by the independent check of simple-jax
#130: test_linear_limit passes with that change); the argument of the sinc
is tested by test_model_uses_the_cell_factor.

Cost: 240 mocks of 32^3 cells, 14 s on a 4-core CPU.
"""
import numpy as np
import pytest

pytestmark = pytest.mark.fast
pytest.importorskip("jax")  # skips this file without JAX (Python 3.8)

BOX, N_CELLS, BIAS, AMPLITUDE = 256.0, 32, 1.5, 0.05  # Mpc/h, cells per side, b, factor on P_lin
SEEDS = np.arange(1, 241)
RESULTS = {}  # filled once per session by results()


def schechter(L):
    """dn/dL in Mpc^-3 per 1e42 erg/s, L in 1e42 erg/s."""
    L_star, phi_star, alpha = 4.87, 3.37e-4, -1.8
    return phi_star * (L / L_star)**alpha * np.exp(-L / L_star) / L_star


def setup(tmp_dir):
    """The input dictionary of the module docstring's setup; the P(k) and
    f(k) tables are written to tmp_dir."""
    import astropy.units as u
    from astropy.cosmology import Planck18
    from simple_jax.mock import IntensityMock

    k_F, k_N = 2 * np.pi / BOX, np.pi * N_CELLS / BOX
    inputs = {"cosmology": Planck18, "n_s": 0.9645, "lnAs": 3.094, "redshift": 2.0,
              "single_redshift": True, "RSD": True, "bias": BIAS,
              "box_size": np.array([BOX] * 3) * u.Mpc / Planck18.h, "N_mesh": [N_CELLS] * 3,
              "luminosity_function": schechter, "luminosity_unit": 1e42 * u.erg / u.s,
              "Lmin": 2e41 * u.erg / u.s, "Lmax": np.inf * u.erg / u.s,
              "lambda_restframe": 1215.67 * u.angstrom,
              "galaxy_selection": {"intensity": "all", "n_gal": "all"}, "run_pk": {"n_gal": True},
              "kmin": k_F / 2, "kmax": k_N, "nkbin": 8}
    # P_lin(k) and f(k) of the cosmology, as the mock would compute them, P_lin scaled down
    (k, P), (k_f, f), _, _ = IntensityMock(inputs).generator_inputs()
    np.savetxt(tmp_dir / "pk.txt", np.column_stack([k, AMPLITUDE * P]), fmt="%.18e")
    np.savetxt(tmp_dir / "f.txt", np.column_stack([k_f, f]), fmt="%.18e")
    return dict(inputs, input_pk_filename=str(tmp_dir / "pk.txt"),
                f_growth_filename=str(tmp_dir / "f.txt"))


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """k (mean of each bin), the n_gal P0 and P2 of every mock (240 x 8),
    and the model's P0 and P2 with and without the cell factor."""
    from simple_jax.mock import IntensityMock
    from simple_jax.model import Power_Spectrum_Model

    if not RESULTS:
        inputs = setup(tmp_path_factory.mktemp("rsd_model"))
        mock = IntensityMock(inputs)
        runs = [mock.run_batch(SEEDS[i:i + 16]) for i in range(0, len(SEEDS), 16)]
        RESULTS["k"] = np.asarray(runs[0]["k"][0])
        for ell in ("P0", "P2"):
            RESULTS[ell] = np.concatenate([np.asarray(run["n_gal_" + ell]) for run in runs])
        for name, factor in (("model", True), ("kaiser", False)):
            _, P0, P2 = Power_Spectrum_Model(inputs, rsd_cell_factor=factor).get_model("n_gal")
            RESULTS[name] = {"P0": P0, "P2": P2}
    return RESULTS


def deviations(results, model, ell):
    """(mean of the mocks - model) / tolerance of multipole `ell` in the bins
    below k_N / 2; the tolerance is 3 standard errors of the mean plus 1 %
    of the model's monopole."""
    tested = results["k"] < np.pi * N_CELLS / BOX / 2
    mocks = results[ell]
    mean, error = mocks.mean(axis=0), mocks.std(axis=0, ddof=1) / np.sqrt(len(mocks))
    tolerance = 3 * error + 0.01 * results[model]["P0"]
    return ((mean - results[model][ell]) / tolerance)[tested]


@pytest.mark.parametrize("ell", ["P0", "P2"])
def test_linear_limit(results, ell):
    # the mocks follow the model with sinc(k_par Delta) on the velocity term
    assert np.sum(results["k"] < np.pi * N_CELLS / BOX / 2) == 4
    d = deviations(results, "model", ell)
    assert np.all(np.abs(d) < 1), f"{ell}: (mock - model) / tolerance = {d}"


@pytest.mark.parametrize("ell", ["P0", "P2"])
def test_kaiser_formula_alone_fails(results, ell):
    # control: without the factor the same comparison fails, by more than
    # twice the tolerance in at least one bin
    d = deviations(results, "kaiser", ell)
    assert np.max(np.abs(d)) > 2, f"{ell}: (mock - Kaiser) / tolerance = {d}"


def test_rsd_cell_factor():
    # sinc(k_par Delta) = sin(k_par Delta) / (k_par Delta): 1 at k_par = 0,
    # 0 at the Nyquist frequency pi / Delta, where the generator's velocity
    # modes are 0 too
    from simple_jax import pk_model

    cell = BOX / N_CELLS
    k_par = np.array([0.0, 0.1, 0.2, np.pi / cell])
    expected = np.array([1.0, np.sin(0.8) / 0.8, np.sin(1.6) / 1.6, 0.0])
    np.testing.assert_allclose(pk_model.rsd_cell_factor(k_par, cell), expected, rtol=1e-14, atol=1e-16)


def test_model_uses_the_cell_factor(tmp_path):
    # the class's RSD signal on the k grid is (b + f mu^2 sinc(k_par Delta))^2 P_lin;
    # without RSD the argument changes nothing
    from simple_jax import power_spectrum, smoothing
    from simple_jax.model import Power_Spectrum_Model

    inputs = setup(tmp_path)
    model, kaiser = Power_Spectrum_Model(inputs), Power_Spectrum_Model(inputs, rsd_cell_factor=False)
    k, mu, _ = power_spectrum.k_grid(model.N_mesh, model.box)
    k_par, _ = smoothing.wavevectors(model.N_mesh, model.box)
    x = np.asarray(k_par) * BOX / N_CELLS
    sinc = np.where(x > 0, np.sin(x) / np.where(x > 0, x, 1.0), 1.0)
    f, P = model.f_growth(k), np.where(np.asarray(k) > 0, model.Plin(k), 0.0)  # the mode k = 0 is removed
    # the noise is the same in both, so it drops out of the difference
    difference = model.get_model("n_gal", return_3d=True)[0] - kaiser.get_model("n_gal", return_3d=True)[0]
    expected = ((BIAS + f * mu**2 * sinc)**2 - (BIAS + f * mu**2)**2) * P
    # float32 window convolution: 1e-6 of the signal, which is at most (b + f)^2 P
    atol = 1e-5 * np.max((BIAS + f)**2 * P)
    np.testing.assert_allclose(difference, expected, rtol=0, atol=atol)
    assert np.max(np.abs(expected)) > 1e3 * atol  # the difference is far above the tolerance
    real = dict(inputs, RSD=False)
    np.testing.assert_array_equal(Power_Spectrum_Model(real).get_model("n_gal"),
                                  Power_Spectrum_Model(real, rsd_cell_factor=False).get_model("n_gal"))


def test_alias_sums():
    # the two sums of the Fourier-space derivation in docs/rsd.md, over the
    # copies k_m = k + 2 pi m / Delta, i.e. y_m = k Delta / 2 + pi m:
    #   sum_m sinc^2(y_m) = 1   and   sum_m k_m sinc^2(y_m) = sin(k Delta) / Delta,
    # the second summed symmetrically (m from -M to M). The remainders after
    # M terms are of order 1 / M: 2 sin^2(y) / (pi^2 M) for the first sum
    # (at most 2e-7 here), and up to 1.7e-6 of the second sum here.
    cell, M = 8.0, 10**6
    m = np.arange(-M, M + 1)
    for k in (0.05, 0.2, 0.35):
        y = k * cell / 2 + np.pi * m
        sinc2 = (np.sin(y) / y)**2
        np.testing.assert_allclose(np.sum(sinc2), 1, rtol=0, atol=3e-7)
        np.testing.assert_allclose(np.sum(2 * y / cell * sinc2), np.sin(k * cell) / cell, rtol=1e-5)

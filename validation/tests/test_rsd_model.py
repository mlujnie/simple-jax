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

Three more tests (fix plan PR 5b). The last two do not use the model; the
first uses it in its main assertion and not in its control:

* test_two_grids: the same setup with 64^3 cells (Delta = 4 Mpc/h, 96
  mocks) in the same k bins. The mocks of the two grids differ by what the
  two models with the factor differ, in all 8 bins; and, without any model,
  they do differ, so one Kaiser formula cannot describe both.
* test_expected_counts: on one mock, the map painted in redshift space
  against equation (1) of docs/rsd.md, cell by cell, with the binomial
  variance of the galaxies that change cell (chi^2 per cell 1.007 for the
  29,526 cells with a variance of at least 0.1; 1.130 without the term in
  |s|; the standard deviation of chi^2 per cell is 0.012).
* test_plane_wave: the catalog stage alone, without the generator. Evenly
  spread galaxies with the velocity A sin(k x) give a density wave of the
  amplitude 2 J_1(s_0 k) sinc(k Delta / 2) with s_0 = A (1 + z) / H(z) from
  astropy, and of the sign of -ds/dx, for two cosmologies and three
  redshifts (to 6e-5). The velocity is not constant in a cell here, and
  there is no factor sinc(k Delta).

Cost: 240 mocks of 32^3 cells and 96 of 64^3, 46 s on a 4-core CPU for the
whole file.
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


@pytest.mark.parametrize("ell", ["P0", "P2"])
def test_two_grids(results, tmp_path, ell):
    # The same box and input P(k) with 64^3 cells (Delta = 4 Mpc/h, 96 mocks,
    # seeds 1 to 96) and the same k bins: all of their modes are on both
    # grids. The mocks of the two grids differ, and by what the two models
    # differ: sinc(k_par Delta) is 0.62 for Delta = 8 Mpc/h and 0.90 for
    # 4 Mpc/h at k_par = 0.2 h/Mpc. In all 8 bins,
    #   |(mean_32 - mean_64) - (model_32 - model_64)| < tolerance,
    # 3 standard errors of the difference of the means plus 1 % of the
    # 32^3 model's monopole (measured with the P_lin of main 499b0ed: at
    # most 0.67 of it for P0, 0.56 for P2). Control: the difference of the
    # means itself is more than 1.5 tolerances in at least one bin (measured:
    # up to 2.1 for P0, 3.1 for P2), so the mocks are not converged in the cell size, and the Kaiser
    # formula, the same for both grids, cannot describe both.
    from simple_jax.mock import IntensityMock
    from simple_jax.model import Power_Spectrum_Model

    if "fine" not in RESULTS:
        inputs = dict(setup(tmp_path), N_mesh=[2 * N_CELLS] * 3)
        mock = IntensityMock(inputs)
        runs = [mock.run_batch(SEEDS[i:i + 16]) for i in range(0, 96, 16)]
        np.testing.assert_allclose(runs[0]["k"][0], results["k"], rtol=2e-3)  # the same bins
        _, P0, P2 = Power_Spectrum_Model(inputs).get_model("n_gal")
        RESULTS["fine"] = {"model": {"P0": P0, "P2": P2}}
        for name in ("P0", "P2"):
            RESULTS["fine"][name] = np.concatenate([np.asarray(run["n_gal_" + name]) for run in runs])
    coarse, fine = results[ell], RESULTS["fine"][ell]
    difference = coarse.mean(axis=0) - fine.mean(axis=0)
    error = np.sqrt(coarse.var(axis=0, ddof=1) / len(coarse) + fine.var(axis=0, ddof=1) / len(fine))
    tolerance = 3 * error + 0.01 * results["model"]["P0"]
    model = results["model"][ell] - RESULTS["fine"]["model"][ell]
    assert np.all(np.abs(difference - model) < tolerance), (difference - model) / tolerance
    assert np.max(np.abs(difference / tolerance)) > 1.5, difference / tolerance  # control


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


def generator_catalog(inputs, seed):
    """The generator's catalog for the mock inputs and seed: positions and
    velocities (N, 3), the velocity grid (n, n, n, 3) in km/s and aH."""
    from simple_jax import gaussian_power, lognormal_catalog
    from simple_jax.mock import IntensityMock

    mock = IntensityMock(inputs)
    (k, P), f_table, aH, _ = mock.generator_inputs()
    tables = gaussian_power.gaussian_power_tables(k, P, BIAS)
    _, x, v, fields = lognormal_catalog.from_tables(tables, (N_CELLS,) * 3, [BOX] * 3, mock.N_gal,
                                                    seed, f_table, aH)
    return mock, x, v, np.asarray(fields["velocity"]), aH


def test_expected_counts(tmp_path):
    # Equation (1) of docs/rsd.md on one mock (seed 1 of the setup above, in
    # which every shift is smaller than a cell): the map painted in redshift
    # space against its expectation over the galaxies' positions in their
    # cells, given the generator's counts N and shifts s per cell,
    #   E[N'_j] = N_j + [(N s)_{j-1} - (N s)_{j+1}] / (2 Delta)
    #                 + [(N |s|)_{j-1} - 2 (N |s|)_j + (N |s|)_{j+1}] / (2 Delta),
    # j along the line of sight (periodic). A galaxy of cell i lands in cell
    # i + 1 or i - 1 with probability p = |s_i| / Delta, independently of
    # the others, so the count that leaves cell i is binomial and
    #   Var[N'_j] = sum over i = j - 1, j, j + 1 of the N_i p_i (1 - p_i) that
    #               concern j (cell j itself, and the neighbour that moves towards j).
    # chi^2 = sum_j (N'_j - E_j)^2 / Var_j over n cells has the mean n. The
    # counts that change cell are far from Gaussian (about 0.3 per cell), so
    # the standard deviation of chi^2 is not sqrt(2 n): a cell with the
    # variance v contributes (x - mean)^2 / v, whose variance is 2 + 1 / v
    # for a Poisson x (fourth central moment 3 v^2 + v). So
    #   sd = sqrt(sum_j (2 + 1 / Var_j)) / n
    # is taken as the standard deviation of chi^2 / n (an approximation: the
    # counts are sums of binomials, and neighbouring cells share galaxies),
    # and only the cells with Var_j >= 0.1 are used, since cells with a tiny
    # variance would dominate it (found by the independent check of
    # simple-jax #131). Measured for seeds 1 to 12 at simple-jax 04bb36e:
    # chi^2 / n from 0.988 to 1.020 (mean 1.007, standard deviation 0.010)
    # with sd = 0.012 and n = 29,100 to 30,500 of the 32,768 cells.
    # Over 60 seeds the independent check of #131 measured a standard
    # deviation of 0.0152, so sd is about a quarter too small. Tolerance:
    # 5 sd (0.06). Control: without the term in |s| chi^2 / n is 1.10 to
    # 1.14 for seeds 1 to 12; required: more than 1 + 5 sd (about 1.06).
    # Measured for seed 1 with the P_lin of main 499b0ed: chi^2 / n = 1.0067
    # for n = 29,526, sd = 0.0123; without the term in |s| 1.130.
    # The size of the shift is not tested here (a shift 2 % too large
    # passes); that is test_plane_wave's job.
    from astropy.cosmology import Planck18

    inputs = setup(tmp_path)
    mock, x, v, velocity, aH = generator_catalog(inputs, seed=1)
    cell = BOX / N_CELLS
    s = velocity[..., 0].astype(float) / aH  # the shift of each cell along the line of sight, Mpc/h
    assert np.max(np.abs(s)) < cell
    # the generator's counts: the galaxies' real-space cells
    index = np.floor(x.astype(float) / cell).astype(int) % N_CELLS
    # every galaxy of a cell has the cell's velocity. The exception are the
    # few galaxies whose float32 position was rounded up onto the cell's upper
    # edge, which floor() puts in the next cell (1 of 237,347 here): left out
    same = v[:, 0] == velocity[..., 0][tuple(index.T)]
    assert np.sum(~same) <= 3
    x, v, index = x[same], v[same], index[same]
    N = np.zeros((N_CELLS,) * 3)
    np.add.at(N, tuple(index.T), 1)
    # the painted map, as counts: n_gal_mesh is in (h/Mpc)^3, the cell side in Mpc/h
    result = mock.run_from_catalog(x, seed=1, velocity=v)
    V_cell = cell**3
    painted = np.asarray(result["n_gal_mesh"], float) * V_cell
    np.testing.assert_allclose(painted.sum(), N.sum(), rtol=1e-6)

    Ns, Na = N * s, N * np.abs(s)
    before, after = (lambda a: np.roll(a, 1, axis=0)), (lambda a: np.roll(a, -1, axis=0))  # a_{j-1}, a_{j+1}
    linear = (before(Ns) - after(Ns)) / (2 * cell)
    absolute = (before(Na) - 2 * Na + after(Na)) / (2 * cell)
    # variance: cell j's own leavers, and the neighbours' leavers that move towards j
    p = np.abs(s) / cell
    leavers = N * p * (1 - p)
    variance = leavers + before(leavers * (s > 0)) + after(leavers * (s < 0))
    ok = variance >= 0.1
    n = np.sum(ok)
    sd = np.sqrt(np.sum(2 + 1 / variance[ok])) / n  # of chi^2 / n, see above

    def chi2(expected):  # per cell
        return np.sum((painted - expected)[ok]**2 / variance[ok]) / n

    assert n > 28000 and sd < 0.015
    # where nothing can change cell, the painted counts are the generator's
    np.testing.assert_allclose((painted - N - linear - absolute)[variance == 0], 0, atol=1e-3)
    assert abs(chi2(N + linear + absolute) - 1) < 5 * sd, (chi2(N + linear + absolute), sd)
    assert chi2(N + linear) > 1 + 5 * sd, (chi2(N + linear), sd)  # control: without the term in |s|


def test_plane_wave():
    # The catalog stage alone, without the generator: galaxies spread evenly
    # along the line of sight x with the velocity v_x = A sin(k x), so that
    # the velocity is not constant in a cell. A galaxy at x moves to
    # x + s_0 sin(k x), s_0 = A (1 + z) / H(z). For a continuous density the
    # Fourier coefficient of the moved density at k is the mean of
    # e^{-i k (x + s_0 sin(k x))} over x, which is -J_1(s_0 k) (the Bessel
    # function's integral, J_n(a) = mean of e^{i (n t - a sin t)} over t,
    # with n = -1 and J_{-1} = -J_1), and painting in the nearest cell
    # multiplies it by the cell's window sinc(k Delta / 2). So the painted
    # density contrast is -a cos(k x) at the cell centres with
    #   a = 2 J_1(s_0 k) sinc(k Delta / 2)
    # (= s_0 k sinc(k Delta / 2) to first order; no sinc(k Delta)), and the
    # galaxies pile up where the velocity converges. This checks the size,
    # unit and sign of the shift against astropy's H(z), for two cosmologies
    # and three redshifts, with A = 30 km/s and k = 2 k_F. Measured a over
    # the expectation with 16 galaxies per cell along x: 1.00002, 0.99994,
    # 0.99996; tolerance 2e-4. With 8 per cell the regular spacing of the galaxies gives up to
    # 5e-4 (found by the independent check of simple-jax #131). A shift that
    # is 0.5 % too large fails this test; test_expected_counts does not see
    # 2 %.
    import astropy.units as u
    from astropy.cosmology import FlatwCDM, Planck18
    from scipy.special import j1
    from simple_jax.mock import IntensityMock

    sub, n, A = 16, 2, 30.0  # galaxies per cell along x, the wave's number of periods in the box, km/s
    cell, k = BOX / N_CELLS, 2 * np.pi * n / BOX
    for cosmo, z in [(Planck18, 2.0), (Planck18, 0.5),
                     (FlatwCDM(H0=80, Om0=0.25, w0=-0.7, Ob0=0.04, Tcmb0=2.7255), 1.0)]:
        h = cosmo.h
        inputs = {"cosmology": cosmo, "redshift": z, "single_redshift": True, "RSD": True, "bias": 1.0,
                  "box_size": np.array([BOX] * 3) * u.Mpc / h, "N_mesh": [N_CELLS] * 3,
                  "luminosity_function": schechter, "luminosity_unit": 1e42 * u.erg / u.s,
                  "Lmin": 2e41 * u.erg / u.s, "Lmax": np.inf * u.erg / u.s,
                  "lambda_restframe": 1215.67 * u.angstrom,
                  "galaxy_selection": {"intensity": "all", "n_gal": "all"}, "run_pk": {"n_gal": True},
                  "kmin": np.pi / BOX, "kmax": np.pi * N_CELLS / BOX, "nkbin": 8,
                  "input_pk_filename": "validation/inputs/example_pk.dat", "n_s": 0.96, "lnAs": 3.0}
        mock = IntensityMock(inputs)
        fine = (np.arange(N_CELLS * sub) + 0.5) * cell / sub
        x = np.stack(np.meshgrid(fine, fine[::sub], fine[::sub], indexing="ij"), -1).reshape(-1, 3)
        # each of the N_CELLS^2 lines along x is offset by another fraction of
        # the step, so that the galaxies fill the cells evenly along x
        line = np.tile(np.arange(N_CELLS**2), N_CELLS * sub)  # index of the line (y, z) of each galaxy
        x[:, 0] += ((line + 0.5) / N_CELLS**2 - 0.5) * cell / sub
        v = np.zeros_like(x)
        v[:, 0] = A * np.sin(k * x[:, 0])
        result = mock.run_from_catalog(x, np.full(len(x), 1e42), seed=1, velocity=v)
        counts = np.asarray(result["n_gal_mesh"], float)
        delta = counts / counts.mean() - 1
        # delta = -a cos(k x_j) at the centres x_j = (j + 1/2) Delta has the
        # coefficient -(a / 2) e^{+i k Delta / 2} at the wave number n (the
        # FFT's phase is e^{-i k j Delta}), so it is turned back by e^{-i k Delta / 2}
        coefficient = np.fft.fftn(delta)[n, 0, 0] / delta.size * np.exp(-1j * k * cell / 2)
        a = -2 * coefficient.real
        s_0 = A * (1 + z) / (cosmo.H(z).value / h)  # Mpc/h, from astropy alone
        expected = 2 * j1(s_0 * k) * np.sin(k * cell / 2) / (k * cell / 2)
        assert abs(coefficient.imag) < 1e-4 * expected
        np.testing.assert_allclose(a, expected, rtol=2e-4)

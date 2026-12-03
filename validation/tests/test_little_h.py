"""Test of fix plan PR 7b (decision D17 of the audit of 2026-11): what the
user sees of lengths, volumes and number densities is in powers of Mpc/h.

test_same_setup_two_h runs one physical setup, given without h, with two
values of h (0.6766 and 0.9) and requires the same maps and P(k) in units
without h. The setup: a 512 Mpc box of 32^3 cells at z = 2 (all galaxies at
z_mid, single_redshift), 3000 galaxies at fixed positions in Mpc with fixed
luminosities, all galaxies in the intensity map (I_lambda of Lyman alpha),
the detected ones in the galaxy map, pixel noise, no smoothing, no mask, no
RSD, k bins fixed in 1/Mpc, and a flat LambdaCDM cosmology with Om0 = 0.31
and no radiation or neutrinos, so that E(z) = H(z) / H0 does not depend on h.

What changes with h, with everything else fixed in units without h:

* lengths in Mpc/h are x_Mpc h, so volumes in (Mpc/h)^3 are V_Mpc3 h^3,
  number densities in (h/Mpc)^3 are n_Mpc-3 / h^3, k in h/Mpc is k_1/Mpc / h
  and P(k) in (Mpc/h)^3 is P_Mpc3 h^3;
* H(z) = 100 h E(z) km/s/Mpc, so the intensity of a galaxy,
  c L / (4 pi lambda_0 H(z) V_cell (1 + z)^2) with V_cell in Mpc^3
  (simple_jax.painting.intensity_lambda), is proportional to 1 / h, and so
  is the mean intensity; the map in units of the mean intensity is the same;
* the luminosity distance D_L = (1 + z) (c / (100 h km/s/Mpc)) int dz / E(z)
  is proportional to 1 / h, so the flux L / (4 pi D_L^2) is proportional to
  h^2. The test gives min_flux proportional to h^2, so that the same
  galaxies are detected, and sigma_noise proportional to 1 / h, so that the
  noise in units of the mean intensity is the same.

The luminosity function is in 1/Mpc^3 for both (simple-jax reads it without
h, as SIMPLE), so the expected number density n_bar in 1/Mpc^3 is the same.
The numbers are float32, so the comparisons allow 1e-5 (maps) and 1e-4 of
the largest |P0| (P(k)).
"""
import numpy as np
import pytest

from validation.configs import load_config

pytestmark = pytest.mark.fast

N, L = 32, 512.0  # cells per side, box side in Mpc


def physical_mock(h):
    """The mock of the module docstring for this h."""
    mock = pytest.importorskip("simple_jax.mock")  # skips the test if JAX is not installed
    import astropy.units as u
    config = dict(load_config("realspace_unsmoothed"),
                  cosmology={"H0": 100 * h, "Om0": 0.31},
                  # tables for the generator, which this test does not run (the mock asks
                  # for them, since P(k) and f(k) cannot be computed without Ob0 and Tcmb0)
                  f_growth_filename=load_config("rsd_full")["f_growth_filename"],
                  redshift=2.0, single_redshift=True, box_size=np.full(3, L) * u.Mpc, N_mesh=[N, N, N],
                  galaxy_selection={"intensity": "all", "n_gal": "detected"},
                  min_flux=2e-17 * h**2 * u.erg / u.s / u.cm**2,
                  sigma_noise=1e-22 / h * u.erg / u.s / u.cm**2 / u.arcsec**2 / u.AA,
                  kmin=0.01 / u.Mpc, kmax=0.18 / u.Mpc, nkbin=10)
    return mock.IntensityMock(config)


def test_same_setup_two_h():
    hs = [0.6766, 0.9]
    mocks = [physical_mock(h) for h in hs]
    # 3000 galaxies in random cells, at 0.2 to 0.8 of the cell's side from its corner
    # (so that rounding moves no galaxy to another cell), in Mpc
    rng = np.random.default_rng(5)
    x = (rng.integers(0, N, (3000, 3)) + rng.uniform(0.2, 0.8, (3000, 3))) * L / N
    luminosity = np.asarray(mocks[0].luminosities(7, len(x)))  # erg/s, the same for both
    a, b = [mock.run_from_catalog(x * h, luminosity, seed=7) for mock, h in zip(mocks, hs)]
    (ma, ha), (mb, hb) = zip(mocks, hs)

    # the attributes: in powers of Mpc/h, and the same without h
    for mock, h in zip(mocks, hs):
        assert mock.box == pytest.approx([L * h] * 3, rel=1e-14)
        assert mock.V_cell == pytest.approx((L * h / N)**3, rel=1e-14)
        assert mock.box_volume.to_value(mock.Mpch**3) == pytest.approx((L * h)**3, rel=1e-14)
        assert mock.box_volume.to_value("Mpc3") == pytest.approx(L**3, rel=1e-14)
        assert str(mock.box_volume.unit) == "(Mpc/h)3" and str(mock.units()["n_gal_mesh"]) == "1 / (Mpc/h)3"
        assert mock.n_bar_gal.unit == mock.Mpch**-3
    np.testing.assert_allclose(ma.n_bar_gal.to_value("Mpc-3"), mb.n_bar_gal.to_value("Mpc-3"), rtol=1e-14)
    np.testing.assert_allclose(np.asarray(ma.n_bar()) * ha**3, np.asarray(mb.n_bar()) * hb**3, rtol=1e-6)

    # the same galaxies are detected, and the galaxy map times V_cell is their number in each cell
    np.testing.assert_array_equal(a["detected"], b["detected"])
    assert 0 < a["detected"].sum() < len(x)
    cells = np.floor(x / (L / N)).astype(int)
    counts = np.zeros((N, N, N))
    np.add.at(counts, tuple(cells[np.asarray(a["detected"], bool)].T), 1)
    for results, mock in [(a, ma), (b, mb)]:
        np.testing.assert_allclose(np.asarray(results["n_gal_mesh"]) * mock.V_cell, counts, rtol=1e-6)

    # the maps in units of the mean intensity are the same; the mean intensity is proportional to 1 / h
    np.testing.assert_allclose(a["intensity_mesh"], b["intensity_mesh"], rtol=1e-5)
    np.testing.assert_allclose(a["noise_mesh"], b["noise_mesh"], rtol=1e-5, atol=1e-6)
    assert np.std(np.asarray(a["noise_mesh"])) > 0
    np.testing.assert_allclose(float(a["mean_intensity"]) * ha, float(b["mean_intensity"]) * hb, rtol=1e-12)

    # P(k): k h in 1/Mpc and P / h^3 in Mpc^3 are the same
    np.testing.assert_allclose(np.asarray(a["k"]) * ha, np.asarray(b["k"]) * hb, rtol=1e-6)
    for tracer in ["intensity", "n_gal", "cross"]:
        for ell in ["_P0", "_P2"]:
            Pa, Pb = np.asarray(a[tracer + ell]) / ha**3, np.asarray(b[tracer + ell]) / hb**3
            scale = np.max(np.abs(np.asarray(a[tracer + "_P0"]) / ha**3))
            np.testing.assert_allclose(Pa, Pb, rtol=0, atol=1e-4 * scale, err_msg=tracer + ell)

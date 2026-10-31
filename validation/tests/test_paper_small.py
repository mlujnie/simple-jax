"""The inputs of the realspace_paper_small configs (validation/paper_small.py),
the flux limit of realspace_limit_ngal and the detection thresholds of
realspace_probabilistic (validation/intensity.py)."""
import astropy.units as u
import h5py
import numpy as np
import pytest
from astropy.cosmology import Cosmology
from astropy.table import Table

from validation import intensity, paper_small
from validation.configs import load_config
from validation.intensity import I_UNIT

pytestmark = pytest.mark.fast


def test_stored_inputs():
    # the stored files are what paper_small.py makes (to rounding, which
    # differs between numpy versions)
    config = load_config("realspace_paper_small_all")
    smooth, sigma, unit, min_flux, selection = paper_small.make_inputs()
    stored = Table.read(config["min_flux"], format="ascii.ecsv")
    np.testing.assert_allclose(stored["redshift"], smooth["redshift"], rtol=1e-12)
    np.testing.assert_allclose(stored["min_flux"], smooth["min_flux"], rtol=1e-12)
    assert stored["min_flux"].unit == smooth["min_flux"].unit
    with h5py.File(config["sigma_noise"], "r") as f:
        np.testing.assert_allclose(f["sigma_noise"][:], sigma, rtol=1e-12)
        assert u.Unit(f["sigma_noise"].attrs["unit"]) == u.Unit(unit)
    config = load_config("realspace_probabilistic")
    with h5py.File(config["min_flux"], "r") as f:
        np.testing.assert_allclose(f["min_flux"][:], min_flux, rtol=1e-12)
        assert u.Unit(f["min_flux"].attrs["unit"]) == smooth["min_flux"].unit
    stored = Table.read(config["selection_function"], format="csv")
    for column in ["flux_ratio", "p"]:
        np.testing.assert_allclose(stored[column], selection[column], rtol=1e-12, atol=1e-15)


def test_slice_centre_is_slice_average():
    # With the smooth flux limit, the mean density and intensity of the
    # selected galaxies at a slice's centre (what SIMPLE uses) equal their
    # average over the slice to 2e-4. The undetected intensity, which falls
    # by a factor 3.3 across the box, differs most.
    for selection in ["detected", "undetected"]:
        config = load_config(f"realspace_paper_small_{selection}")
        cosmo = Cosmology.read(config["cosmology"], format="ascii.ecsv")
        z = intensity.slice_redshifts(config, cosmo)
        z_centre = intensity.slice_redshifts(config, cosmo, n_sub=1)
        moments = intensity.luminosity_moments(config)
        # n_bar and rho_L of each slice (the intensity also has K(z), which is smooth)
        average = np.mean(moments(*intensity.luminosity_limits(config, z, selection))[:2], axis=2)
        centre = np.array(moments(*intensity.luminosity_limits(config, z_centre, selection))[:2])[:, :, 0]
        np.testing.assert_allclose(centre, average, rtol=2e-4)


def test_noise_mesh():
    # sigma = 0 off the mask, and sigma^2 * (number of IFUs) the same in
    # every observed cell of a slice
    config = load_config("realspace_paper_small_all")
    with h5py.File(config["sigma_noise"], "r") as f:
        sigma = f["sigma_noise"][:]
    with h5py.File(config["obs_mask"], "r") as f:
        mask = f["mask"][:]
    assert np.all(sigma[mask == 0] == 0) and np.all(sigma[mask > 0] > 0)
    per_ifu = np.where(mask > 0, sigma**2 * 64 * mask, np.nan)
    np.testing.assert_allclose(per_ifu, np.nanmean(per_ifu, axis=(1, 2))[:, None, None] + 0 * per_ifu, rtol=1e-12)


def test_noise_scale():
    # NOISE_SCALE makes the pixel noise power after the mask,
    # mean(W^2 sigma^2) V_cell, equal to the Poisson noise power of the
    # intensity of all galaxies, mean(W^2 shot_I), to the rounding of 0.181
    config = load_config("realspace_paper_small_all")
    with h5py.File(config["sigma_noise"], "r") as f:
        sigma = (f["sigma_noise"][:] * u.Unit(f["sigma_noise"].attrs["unit"])).to_value(I_UNIT)
    with h5py.File(config["obs_mask"], "r") as f:
        W = f["mask"][:]
    V_cell = (512 / 64) ** 3  # (Mpc/h)^3
    pixel = np.mean(W**2 * sigma**2) * V_cell
    poisson = np.mean(W**2 * intensity.line_weights(config)["shot_I"][:, None, None])
    np.testing.assert_allclose(pixel, poisson, rtol=2e-3)


def test_limit_ngal_expectation():
    # the expected density of detected galaxies, averaged over the box, is
    # the config's limit_ngal (4e-3 Mpc^-3), and falls along the line of sight
    config = load_config("realspace_limit_ngal")
    h = Cosmology.read(config["cosmology"], format="ascii.ecsv").h
    n_bar = intensity.line_weights(config)["n_bar"] * h**3  # (h/Mpc)^3 to Mpc^-3
    np.testing.assert_allclose(np.mean(n_bar), 4e-3, rtol=1e-9)
    assert np.all(np.diff(n_bar) < 0)


def test_limit_ngal_matches_simple():
    # SIMPLE's flux limit for realspace_limit_ngal is the one derived in
    # intensity.flux_limit, to 1e-5. Since SIMPLE #22 it is exact to 3e-8 for
    # SIMPLE's own definition, the mean of n(>L_lim) over the 64 slice
    # centres; intensity.flux_limit averages over the box instead, which
    # gives a 3.5e-6 higher S_lim (both measured). Before SIMPLE #22 it was
    # 3.4e-4 higher (a trapezoid rule on 1000 L and a linear interpolation
    # between 20 trial limits).
    simple = pytest.importorskip("simple.simple")
    config = load_config("realspace_limit_ngal")
    lim = simple.LognormalIntensityMock(dict(config, seed_lognormal=1))
    # one galaxy is enough: the flux limit does not depend on the catalog
    lim.cat = {"Position": np.zeros((1, 3)) * lim.Mpch, "Velocity": np.zeros((1, 3)) * u.km / u.s,
               "RSD_redshift_factor": np.ones(1)}
    lim.assign_redshift_along_axis()
    lim.assign_luminosity()
    lim.assign_flux()
    lim.apply_selection_function()
    cosmo = Cosmology.read(config["cosmology"], format="ascii.ecsv")
    S_lim = intensity.flux_limit(config, cosmo)(config["redshift"])
    np.testing.assert_allclose(lim.min_flux.to_value(u.erg / u.s / u.cm**2), S_lim, rtol=1e-5)


def test_detection_thresholds(tmp_path):
    # The share of thresholds r_g below a flux ratio r is the detection
    # probability p(r) of SIMPLE's table (linear between its rows, 0 below
    # and 1 above it), to one step of the 3000 thresholds (p rises by at most
    # 5.4e-4 per step). Also for a table that does not start at p = 0 or end
    # at p = 1, where p jumps at its ends.
    config = load_config("realspace_probabilistic")
    table = Table.read(config["selection_function"], format="csv")
    r = np.linspace(0.3, 2.5, 1001)
    for p_table in [table["p"], 0.2 + 0.7 * table["p"]]:
        file = str(tmp_path / "selection_function.csv")
        Table({"flux_ratio": table["flux_ratio"], "p": p_table}).write(file, format="csv", overwrite=True)
        r_g, w = intensity.detection_thresholds(dict(config, selection_function=file))
        np.testing.assert_allclose(np.sum(w), 1, rtol=1e-12)
        share = np.sum(w * (r_g < r[:, None]), axis=1)
        p = np.interp(r, table["flux_ratio"], p_table, left=0, right=1)
        assert np.max(np.abs(share - p)) < 6e-4

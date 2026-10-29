"""The inputs of the realspace_paper_small configs (validation/paper_small.py)."""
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
    smooth, sigma, unit = paper_small.make_inputs()
    stored = Table.read(config["min_flux"], format="ascii.ecsv")
    np.testing.assert_allclose(stored["redshift"], smooth["redshift"], rtol=1e-12)
    np.testing.assert_allclose(stored["min_flux"], smooth["min_flux"], rtol=1e-12)
    assert stored["min_flux"].unit == smooth["min_flux"].unit
    with h5py.File(config["sigma_noise"], "r") as f:
        np.testing.assert_allclose(f["sigma_noise"][:], sigma, rtol=1e-12)
        assert u.Unit(f["sigma_noise"].attrs["unit"]) == u.Unit(unit)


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

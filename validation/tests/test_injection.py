"""The pipeline on a fixed, injected catalog against the stored reference.

validation/references/injection.h5 (made by python -m validation.make_reference
injection) holds one catalog of 20,000 galaxies (positions, velocities,
luminosities) and one noise mesh, and the results of SIMPLE's pipeline on them
with each config 3 setting (realspace_paper_small_all, _detected, _undetected):
each galaxy's redshift, flux, detection and cell, the intensity and n_gal
meshes, and P(k). Nothing is drawn at random, so a pipeline must reproduce
these to rounding error, without statistics.

The galaxies are placed uniformly, and there are 0.56% as many as config 3
expects (3.58 million), while SIMPLE divides the meshes by the expected mean.
The P(k) are therefore not physical (the n_gal P(k) is mostly the mask's
window at low k); they only test that two pipelines agree.

SIMPLE paints its meshes in float64, but make_map then casts them to float32
pmesh fields, so their arithmetic and FFTs are float32. The stored meshes and
P(k) therefore carry about 1e-6 of float32 rounding, and no port, float32 or
float64, can match them much better. The largest differences from the stored
values, relative to the largest |value| (SIMPLE fb42ed3, intensity P2 of
_undetected): 8.8e-7 for the same code with float64 meshes, and 9.3e-7 for
the unchanged code with another pmesh build (0.1.56 from conda instead of
0.1.59 from pip). The meshes and P(k) are compared to MESH_RTOL = 1e-5, a
margin of about 10. The per-galaxy values are float64 and compared to 1e-10;
detection and cells exactly.

At 1e-10, z and flux match only if a port copies SIMPLE's interpolations:
z(D) linear between N_mesh[0] redshifts (assign_redshift_along_axis) and
D_L(z) linear between 1000 redshifts spanning the catalog (assign_flux). Their
errors against astropy are at most 8.7e-6 in z and 4.9e-9 in flux (measured
for test_catalog.py on config 1's grid, which config 3 shares). This
is intended: the JAX port copies them, so that the detected flags agree galaxy
by galaxy (Maja's answer 2 in the catalog-stage plan, 2026-10-29).

A port matches the stored z and flux to 1e-10 only if it also computes the
distance D_min + x in float32, as SIMPLE does: the stored positions are
float32 (as lognormal_galaxies writes them), and numpy 1.x adds the float64
minimum_distance to them in float32. SIMPLE (5b792a5, numpy 1.24) with the
positions cast to float64 differs from the stored z by 5.6e-7 (2.3e-7 of the
largest z), and the JAX pipeline, which sums in float64, agrees with that
SIMPLE run to 8e-15 in z. The JAX z and flux are therefore compared to
2e-6, about 4 times their largest difference (flux: 4.5e-7); the copy of
the interpolations is tested to 1e-12 in test_catalog.py. The JAX mean
intensity is compared to 1e-7, as in test_mask_mesh.py: SIMPLE finds the
slice redshifts with astropy's z_at_value (to about 1e-8 in z), the JAX code
by interpolation (noise.slice_redshifts), and the two differ by up to 3.2e-9.
These tolerances are in JAX_RTOL.
"""
import h5py
import numpy as np
import pytest
from astropy.cosmology import Cosmology
from astropy.table import Table

from validation import backends
from validation.configs import load_config
from validation.ensemble import reference_file
from validation.make_reference import INJECTION_CONFIGS

pytestmark = pytest.mark.fast

MESH_RTOL = 1e-5
FLOAT64_RTOL = 1e-10
JAX_RTOL = {"cosmo_redshift": 2e-6, "flux": 2e-6, "mean_intensity": 1e-7}  # see above
FLOAT32_KEYS = ["intensity_mesh", "n_gal_mesh"] + [
    tracer + "_P" + ell for tracer in backends.TRACERS for ell in "02"]


def load_injection():
    """The stored catalog, and the stored results for each config."""
    with h5py.File(reference_file("injection"), "r") as f:
        catalog = {key: f["catalog"][key][()] for key in f["catalog"]}
        results = {name: {key: f[name][key][()] for key in f[name]}
                   for name in INJECTION_CONFIGS}
    return catalog, results


def assert_close(actual, expected, rtol, key=""):
    """Equal for booleans and integers; otherwise to rtol, relative to the
    largest |value|, since P2 and the cross P0 cross zero."""
    if expected.dtype.kind in "biu":
        np.testing.assert_array_equal(actual, expected, err_msg=key)
    else:
        np.testing.assert_allclose(actual, expected, rtol=rtol,
                                   atol=rtol * np.max(np.abs(expected)), err_msg=key)


@pytest.mark.parametrize("pipeline", ["reference", "jax"])
@pytest.mark.parametrize("config_name", INJECTION_CONFIGS)
def test_pipeline_matches_reference(pipeline, config_name):
    # skips the test if the pipeline's code (SIMPLE, or JAX) is not installed
    pytest.importorskip({"reference": "simple.simple", "jax": "simple_jax.mock"}[pipeline])
    catalog, stored = load_injection()
    results = backends.run_injected(load_config(config_name), catalog, pipeline)
    assert sorted(results) == sorted(stored[config_name])
    for key, expected in stored[config_name].items():
        rtol = MESH_RTOL if key in FLOAT32_KEYS else FLOAT64_RTOL
        if pipeline == "jax":
            rtol = JAX_RTOL.get(key, rtol)
        assert_close(results[key], expected, rtol, key)


def test_reference_is_consistent():
    # Checks of the stored file that do not need SIMPLE
    catalog, results = load_injection()
    config = load_config(INJECTION_CONFIGS[0])
    n = config["N_mesh"][0]
    all_, detected, undetected = (results[name] for name in INJECTION_CONFIGS)

    # every galaxy is in the cell floor(x / cell length) in each axis
    cell = 512 / n  # Mpc/h, config 3's box over the number of cells
    np.testing.assert_array_equal(all_["realspace_indices"],
                                  np.floor(catalog["Position"] / cell).astype(int))

    # the n_gal mesh (detected galaxies) is the number of galaxies per cell
    # over the cell volume in Mpc^3
    h = Cosmology.read(config["cosmology"], format="ascii.ecsv").h
    i, j, k = all_["realspace_indices"][all_["detected"]].T
    counts = np.zeros((n, n, n))
    np.add.at(counts, (i, j, k), 1)
    V_cell = (cell / h) ** 3
    np.testing.assert_allclose(all_["n_gal_mesh"], counts / V_cell, rtol=1e-6)

    # the intensity of all galaxies is that of the detected plus the undetected
    # ones, since painting and smoothing are linear
    assert_close(all_["intensity_mesh"],
                 detected["intensity_mesh"] + undetected["intensity_mesh"], MESH_RTOL)
    # the three configs share the catalog stage and the n_gal map
    for other in (detected, undetected):
        for key in ["cosmo_redshift", "flux", "detected", "realspace_indices", "n_gal_mesh",
                    "n_gal_P0", "n_gal_P2"]:
            np.testing.assert_array_equal(other[key], all_[key])


def test_jax_draws():
    # The random draws of the JAX mock, which the injection replaces: the
    # luminosities come from the config's luminosity function with the
    # luminosity key, and the noise is the config's sigma_noise (in I_UNIT)
    # in units of I_mean times normal numbers drawn with the noise key.
    mock = pytest.importorskip("simple_jax.mock")  # skips the test if JAX is not installed
    import jax
    from simple_jax import catalog, noise
    config = load_config(INJECTION_CONFIGS[0])
    lim = mock.LognormalIntensityMock(config)
    table = Table.read(config["luminosity_function"], format="csv")
    # config 3: L in units of 1e42 erg/s, Lmin = 1e41 erg/s, Lmax = inf
    cells = catalog.luminosity_cells(table["L"].data, table["dn/dL"].data, 0.1, np.inf)
    key = jax.random.fold_in(jax.random.key(5), catalog.LUMINOSITY_STAGE)
    np.testing.assert_allclose(lim.luminosities(5, 1000),
                               catalog.draw_luminosity(key, 1000, *cells) * 1e42, rtol=1e-12)
    with h5py.File(config["sigma_noise"], "r") as f:
        assert f["sigma_noise"].attrs["unit"] == "erg / (Angstrom arcsec2 cm2 s)"  # I_UNIT
        sigma = f["sigma_noise"][:]
    I_mean = 3e-22  # any number in I_UNIT
    np.testing.assert_allclose(lim.noise_cube(5, I_mean),
                               noise.noise_cube(5, sigma / I_mean, config["N_mesh"]), rtol=1e-12)
    # without sigma_noise (config 1) the noise is 0, and no seed is needed
    assert mock.LognormalIntensityMock(load_config("realspace_unsmoothed")).noise_cube(None, I_mean) == 0


def test_jax_mask_shape(tmp_path):
    # A mask that is not of shape N_mesh is refused, as SIMPLE refuses it,
    # instead of being broadcast over the slices
    mock = pytest.importorskip("simple_jax.mock")  # skips the test if JAX is not installed
    with h5py.File(tmp_path / "mask.h5", "w") as f:
        f["mask"] = np.ones((1, 64, 64))
    config = dict(load_config(INJECTION_CONFIGS[0]), obs_mask=str(tmp_path / "mask.h5"))
    with pytest.raises(ValueError, match="obs_mask"):
        mock.LognormalIntensityMock(config)

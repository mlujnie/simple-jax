"""The pipeline on a fixed, injected catalog against the stored reference.

validation/references/injection.h5 (made by python -m validation.make_reference
injection) holds one catalog of 20,000 galaxies (positions, velocities,
luminosities) and one noise mesh, and the results of SIMPLE's pipeline on them
with each config 3 setting (realspace_paper_small_all, _detected, _undetected)
and with the variants of _detected in make_reference.INJECTION_BRANCHES, which
reach the branches config 3 does not: single_redshift, a flux limit given as a
number, an I_nu map and a brightness temperature map (line given by its
frequency or its wavelength), the sky-subtracted tracers, RSD, limit_ngal,
and a flux-limit mesh (also with RSD). Stored are
each galaxy's redshift, flux, detection and cell (and with RSD its RSD
position, redshift and cell), the intensity and n_gal meshes, and P(k). Nothing is drawn at random, so a pipeline must reproduce these to
rounding error, without statistics.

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
for test_catalog.py on config 1's grid, which config 3 shares). The JAX port
copies the D_L table but not the z(D) table: it takes each galaxy's redshift
from the inverse of D(z) (simple_jax.cosmology.redshift_at_distance; Maja's
decision of 2026-12-02, which replaces her answer 2 in the catalog-stage plan
of 2026-10-29). So the JAX pipeline runs twice here:

* "jax", as it is: its z differs from the stored one by the error of SIMPLE's
  table, and the flux, the intensity meshes and their P(k) follow. See the
  tolerances of JAX_RTOL and JAX_MESH_RTOL below.
* "jax with SIMPLE's z(D) table": the same pipeline with
  catalog.redshift_along_los replaced by a copy of SIMPLE's table
  (simple_table_redshifts below), which tests every later step as sharply as
  before the decision (JAX_TABLE_RTOL, MESH_RTOL).

A port matches the stored z and flux to 1e-10 only if it also computes the
distance D_min + x in float32, as SIMPLE does: the stored positions are
float32 (as lognormal_galaxies writes them), and numpy 1.x adds the float64
minimum_distance to them in float32. SIMPLE (5b792a5, numpy 1.24) with the
positions cast to float64 differs from the stored z by 5.6e-7 (2.3e-7 of the
largest z), and the JAX pipeline, which sums in float64, agrees with that
SIMPLE run to 8e-15 in z (with SIMPLE's z(D) table, simple-jax up to
19eba7b). With SIMPLE's z(D) table, the JAX z, RSD redshift and flux are therefore
compared galaxy by galaxy to 2e-6, about 4 times their largest difference (z 2.3e-7, flux
5.5e-7 of the galaxy's value). The JAX mean
intensity is compared to 1e-7, as in test_mask_mesh.py: SIMPLE finds the
slice redshifts with astropy's z_at_value (to about 1e-8 in z), the JAX code
by interpolation (noise.slice_redshifts), and the two differ by up to 3.2e-9.
These tolerances are in JAX_TABLE_RTOL, and are relative to each value (all three
are positive). With a flux-limit mesh the mean intensity is instead the
measured mean of the intensity mesh, as in SIMPLE, which is float32 there:
the JAX mean differs by up to 1.9e-7 (detected_min_flux_mesh), so it is
compared to MESH_MEAN_RTOL = 1e-6.

The JAX pipeline as it is, with its own z (largest differences from the stored
values over the thirteen runs, simple-jax at this change, jax 0.12.1,
project files pr-checks/simple-jax-pkg3e/injection_diffs_*.log): z and the
RSD redshift 4.5e-6 of the galaxy's value (8.8e-6 absolute, the error of
SIMPLE's table), flux 1.1e-5, the RSD shift 1.1e-6, compared to JAX_RTOL =
1e-5, 3e-5 and 5e-6; the intensity meshes 9.3e-6 and their P(k) 8.8e-6 of the
largest |value|, compared to JAX_MESH_RTOL = 3e-5; the mean intensity 7.5e-10,
and with a flux-limit mesh (the measured mean of the mesh) 5.7e-6, compared to
1e-7 and JAX_MESH_MEAN_RTOL = 2e-5. Detection and cells are compared exactly:
no galaxy of the catalog is so close to a flux limit that the 1.1e-5 changes
its detection, and the n_gal meshes are equal.
"""
import h5py
import numpy as np
import pytest
import astropy.constants as const
import astropy.units as u
from astropy.cosmology import Cosmology
from astropy.table import Table

from validation import backends
from validation.configs import load_config
from validation.ensemble import reference_file
from validation.intensity import evaluate
from validation.make_reference import DETECTED, INJECTION_BRANCHES, INJECTION_CONFIGS, injection_config

pytestmark = pytest.mark.fast

MESH_RTOL = 1e-5
FLOAT64_RTOL = 1e-10
# the JAX pipeline with SIMPLE's z(D) table, and as it is (see above)
JAX_TABLE = "jax with SIMPLE's z(D) table"
JAX_TABLE_RTOL = {"cosmo_redshift": 2e-6, "RSD_redshift": 2e-6, "flux": 2e-6,
                  "mean_intensity": 1e-7, "RSD_Position_shift": 2e-6}
JAX_RTOL = {"cosmo_redshift": 1e-5, "RSD_redshift": 1e-5, "flux": 3e-5,
            "mean_intensity": 1e-7, "RSD_Position_shift": 5e-6}
JAX_MESH_RTOL = 3e-5
# the measured mean intensity with a flux-limit mesh, see above
MESH_MEAN_RTOL, JAX_MESH_MEAN_RTOL = 1e-6, 2e-5
FLOAT32_KEYS = ["intensity_mesh", "n_gal_mesh"] + [
    tracer + "_P" + ell for tracer in backends.TRACERS + backends.SKY_TRACERS for ell in "02"]


def load_injection():
    """The stored catalog, and the stored results for each config."""
    with h5py.File(reference_file("injection"), "r") as f:
        catalog = {key: f["catalog"][key][()] for key in f["catalog"]}
        results = {name: {key: f[name][key][()] for key in f[name]}
                   for name in INJECTION_CONFIGS + list(INJECTION_BRANCHES)}
    return catalog, results


def assert_close(actual, expected, rtol, key=""):
    """Equal for booleans and integers; otherwise to rtol, relative to the
    largest |value|, since P2 and the cross P0 cross zero."""
    if expected.dtype.kind in "biu":
        np.testing.assert_array_equal(actual, expected, err_msg=key)
    else:
        np.testing.assert_allclose(actual, expected, rtol=rtol,
                                   atol=rtol * np.max(np.abs(expected)), err_msg=key)


def simple_table_redshifts(n_x):
    """A replacement of simple_jax.catalog.redshift_along_los that copies
    SIMPLE's assign_redshift_along_axis: z(D) interpolated linearly between
    n_x redshifts spaced evenly from z_mid - dz - 0.1 to z_mid + dz + 0.1
    (simple-jax's own code up to 19eba7b). dz is not changed."""
    import jax.numpy as jnp
    from simple_jax import catalog, cosmology
    exact = catalog.redshift_along_los

    def redshift_along_los(x, z_mid, L_x, cosmo):
        _, dz = exact(x, z_mid, L_x, cosmo)
        zs = jnp.linspace(z_mid - dz - 0.1, z_mid + dz + 0.1, n_x)
        D_min = cosmology.comoving_distance(z_mid - dz, cosmo)  # Mpc
        h = cosmo["H0"] / 100
        return jnp.interp(D_min + x / h, cosmology.comoving_distance(zs, cosmo), zs), dz
    return redshift_along_los


@pytest.mark.parametrize("pipeline", ["reference", "jax", JAX_TABLE])
@pytest.mark.parametrize("config_name", INJECTION_CONFIGS + list(INJECTION_BRANCHES))
def test_pipeline_matches_reference(pipeline, config_name, monkeypatch):
    # skips the test if the pipeline's code (SIMPLE, or JAX) is not installed
    pytest.importorskip("simple.simple" if pipeline == "reference" else "simple_jax.mock")
    catalog, stored = load_injection()
    config = injection_config(config_name)
    if pipeline == JAX_TABLE:
        from simple_jax import catalog as jax_catalog
        monkeypatch.setattr(jax_catalog, "redshift_along_los", simple_table_redshifts(config["N_mesh"][0]))
    results = backends.run_injected(config, catalog, "reference" if pipeline == "reference" else "jax")
    assert_matches_reference(results, stored[config_name], catalog, config_name, pipeline)


def assert_matches_reference(results, stored, catalog, config_name, pipeline):
    """The results of a pipeline on the injected catalog equal the stored
    ones of config_name, to the tolerances of the module docstring."""
    assert sorted(results) == sorted(stored)
    jax = pipeline != "reference"
    # per galaxy, the measured mean of a mesh, and the float32 meshes and P(k)
    rtol, mean_rtol, mesh_rtol = {"reference": (None, None, MESH_RTOL),
                                  JAX_TABLE: (JAX_TABLE_RTOL, MESH_MEAN_RTOL, MESH_RTOL),
                                  "jax": (JAX_RTOL, JAX_MESH_MEAN_RTOL, JAX_MESH_RTOL)}[pipeline]
    for key, expected in stored.items():
        if jax and key == "mean_intensity" and "min_flux_mesh" in config_name:
            np.testing.assert_allclose(results[key], expected, rtol=mean_rtol, err_msg=key)
        elif jax and key in rtol:  # value by value
            np.testing.assert_allclose(results[key], expected, rtol=rtol[key], err_msg=key)
        elif jax and key == "RSD_Position":  # the RSD shift, galaxy by galaxy
            np.testing.assert_allclose(results[key] - catalog["Position"],
                                       expected - catalog["Position"], rtol=rtol[key + "_shift"])
        else:
            assert_close(results[key], expected, mesh_rtol if key in FLOAT32_KEYS else FLOAT64_RTOL, key)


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


def test_reference_rsd_is_consistent():
    # Checks of the stored RSD variant that do not need SIMPLE: each galaxy
    # moves along x by v_x (1 + z) / H(z), with H in km/s/(Mpc/h) and z its
    # stored real-space redshift; its RSD cell is that of the moved position,
    # wrapped into the box; the n_gal map counts the detected galaxies in
    # their RSD cells; and the catalog stage is that of real space
    catalog, results = load_injection()
    rsd, real = results["detected_rsd"], results[DETECTED]
    config = load_config(DETECTED)
    cosmo = Cosmology.read(config["cosmology"], format="ascii.ecsv")
    # (v_x in float64: numpy 1.x would divide the float32 velocities by c in float32)
    z, v_x = rsd["cosmo_redshift"], catalog["Velocity"][:, 0].astype(np.float64)
    H = cosmo.H(z).to_value(u.km / u.s / u.Mpc) / cosmo.h
    shift = rsd["RSD_Position"] - catalog["Position"]
    np.testing.assert_allclose(shift[:, 0], v_x * (1 + z) / H, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(shift[:, 1:], 0.0, atol=1e-10)
    np.testing.assert_allclose(rsd["RSD_redshift"], (1 + z) * (1 + v_x / const.c.to_value("km/s")) - 1,
                               rtol=1e-12)
    n = config["N_mesh"][0]
    cell = 512 / n  # Mpc/h, config 3's box over the number of cells
    np.testing.assert_array_equal(rsd["RSD_indices"], np.floor(rsd["RSD_Position"] / cell) % n)
    outside = np.any((rsd["RSD_Position"] < 0) | (rsd["RSD_Position"] >= 512), axis=1)
    assert outside.sum() > 50  # (85 galaxies, 0.4%, are moved out of the box and wrapped)
    i, j, k = rsd["RSD_indices"][rsd["detected"]].T
    counts = np.zeros((n, n, n))
    np.add.at(counts, (i, j, k), 1)
    np.testing.assert_allclose(rsd["n_gal_mesh"], counts / (cell / cosmo.h) ** 3, rtol=1e-6)
    for key in ["cosmo_redshift", "flux", "detected", "realspace_indices"]:
        np.testing.assert_array_equal(rsd[key], real[key])


def test_reference_mesh_is_consistent():
    # Checks of the stored flux-limit mesh variants that do not need SIMPLE:
    # a galaxy is detected if its flux is above the limit of its cell, its
    # RSD cell with RSD; with RSD the catalog stage is that of real space
    _, results = load_injection()
    with h5py.File(load_config("realspace_probabilistic")["min_flux"], "r") as f:
        assert f["min_flux"].attrs["unit"] == "erg / (s cm2)"
        S_lim = f["min_flux"][:]
    for name, cells in [("detected_min_flux_mesh", "realspace_indices"),
                        ("detected_min_flux_mesh_rsd", "RSD_indices")]:
        i, j, k = results[name][cells].T
        np.testing.assert_array_equal(results[name]["detected"], results[name]["flux"] > S_lim[i, j, k])
    rsd, real = results["detected_min_flux_mesh_rsd"], results["detected_min_flux_mesh"]
    assert np.sum(rsd["detected"] != real["detected"]) > 50  # (96 galaxies differ)
    for key in ["cosmo_redshift", "flux", "realspace_indices"]:
        np.testing.assert_array_equal(rsd[key], real[key])


def test_jax_draws():
    # The random draws of the JAX mock, which the injection replaces: the
    # luminosities come from the config's luminosity function with the
    # luminosity key, and the noise is the config's sigma_noise (in I_UNIT)
    # in units of I_mean times normal numbers drawn with the noise key.
    mock = pytest.importorskip("simple_jax.mock")  # skips the test if JAX is not installed
    import jax
    from simple_jax import catalog, noise
    config = load_config(INJECTION_CONFIGS[0])
    lim = mock.IntensityMock(config)
    table = Table.read(config["luminosity_function"], format="csv")
    # config 3: L in units of 1e42 erg/s, Lmin = 1e41 erg/s, Lmax = inf
    cells = catalog.luminosity_cells(table["L"].data, table["dn/dL"].data, 0.1, np.inf)
    key = catalog.stage_key(5, catalog.LUMINOSITY_STAGE)
    np.testing.assert_allclose(lim.luminosities(5, 1000),
                               catalog.draw_luminosity(key, 1000, *cells) * 1e42, rtol=1e-12)
    with h5py.File(config["sigma_noise"], "r") as f:
        assert f["sigma_noise"].attrs["unit"] == "erg / (Angstrom arcsec2 cm2 s)"  # I_UNIT
        sigma = f["sigma_noise"][:]
    I_mean = 3e-22  # any number in I_UNIT
    np.testing.assert_allclose(lim.noise_cube(5, I_mean),
                               noise.noise_cube(5, sigma / I_mean, config["N_mesh"]), rtol=1e-12)
    # without sigma_noise (config 1) the noise is 0, and no seed is needed
    assert mock.IntensityMock(load_config("realspace_unsmoothed")).noise_cube(None, I_mean) == 0


def test_jax_mask_shape(tmp_path):
    # A mask that is not of shape N_mesh is refused, as SIMPLE refuses it,
    # instead of being broadcast over the slices
    mock = pytest.importorskip("simple_jax.mock")  # skips the test if JAX is not installed
    with h5py.File(tmp_path / "mask.h5", "w") as f:
        f["mask"] = np.ones((1, 64, 64))
    config = dict(load_config(INJECTION_CONFIGS[0]), obs_mask=str(tmp_path / "mask.h5"))
    with pytest.raises(ValueError, match="obs_mask"):
        mock.IntensityMock(config)


def test_jax_config_reading():
    # What the JAX mock reads from a config, against astropy: config 1 has no
    # smoothing (although it gives dlambda), mask, flux limit or noise;
    # config 3 has s_par = c dlambda / (lambda_0 H(z)) and
    # s_perp = (1 + z) D_A(z) sigma_beam = D(z) sigma_beam, in Mpc/h
    mock = pytest.importorskip("simple_jax.mock")  # skips the test if JAX is not installed
    # (a beam width with do_angular_smooth False is not used either, as in SIMPLE)
    lim = mock.IntensityMock(dict(load_config("realspace_unsmoothed"),
                                  sigma_beam="1 * u.arcmin"))
    assert (lim.s_par, lim.s_perp) == (0.0, 0.0)
    assert lim.mask is None and lim.S_lim_table is None and lim.sigma_noise is None
    with pytest.raises(ValueError, match="seed"):  # the luminosities are drawn
        lim.run_from_catalog(np.zeros((1, 3)))
    config = load_config(INJECTION_CONFIGS[0])
    lim = mock.IntensityMock(config)
    cosmo = Cosmology.read(config["cosmology"], format="ascii.ecsv")
    z, Mpch = config["redshift"], u.Mpc / cosmo.h
    s_par = const.c * evaluate(config["dlambda"]) / (evaluate(config["lambda_restframe"]) * cosmo.H(z))
    s_perp = cosmo.comoving_distance(z) * evaluate(config["sigma_beam"]).to_value(u.rad)
    np.testing.assert_allclose([lim.s_par, lim.s_perp],
                               [s_par.to_value(Mpch), s_perp.to_value(Mpch)], rtol=1e-10)
    assert lim.mask.shape == lim.N_mesh and lim.sigma_noise.shape == lim.N_mesh
    assert np.all(np.diff(lim.S_lim_table[0]) > 0)


def test_jax_branch_config_reading():
    # What the JAX mock reads for the branches of INJECTION_BRANCHES, against
    # astropy: the line nu_0 = c / lambda_0 and the map's unit; s_par from a
    # frequency width, c dnu (1 + z) / (H(z) nu_obs) with nu_obs = nu_0 / (1 + z);
    # the sky radius D(z) theta of the footprint; a flux limit as a number
    mock = pytest.importorskip("simple_jax.mock")  # skips the test if JAX is not installed
    config = injection_config("detected_nu_restframe")
    lim = mock.IntensityMock(config)
    cosmo = Cosmology.read(config["cosmology"], format="ascii.ecsv")
    z, Mpch = config["redshift"], u.Mpc / cosmo.h
    nu_0 = evaluate(config["nu_restframe"])
    s_par = const.c * evaluate(config["dnu"]) * (1 + z) ** 2 / (cosmo.H(z) * nu_0)
    np.testing.assert_allclose(lim.s_par, s_par.to_value(Mpch), rtol=1e-10)
    assert (lim.lambda_0, lim.nu_0, lim.unit) == (None, nu_0.to_value(u.Hz), u.Jy / u.sr)  # SIMPLE: erg/s/cm^2/arcsec^2/Hz
    # with both lambda_restframe and nu_restframe given, lambda_restframe wins (as in SIMPLE)
    lim = mock.IntensityMock(dict(config, lambda_restframe="1215.67 * u.angstrom",
                                  dlambda="5.41 * u.angstrom"))
    assert (lim.lambda_0, lim.nu_0, lim.unit) == (1215.67, None, mock.I_UNIT)
    lim = mock.IntensityMock(injection_config("detected_brightness_temperature"))
    assert lim.unit == u.uK and lim.lambda_0 == 1215.67
    np.testing.assert_allclose(lim.nu_0, (const.c / (1215.67 * u.AA)).to_value(u.Hz), rtol=1e-12)
    config = injection_config("detected_sky_subtracted")
    R = cosmo.comoving_distance(z) * evaluate(config["footprint_radius"]).to_value(u.rad)
    np.testing.assert_allclose(mock.IntensityMock(config).sky_R, R.to_value(Mpch), rtol=1e-10)
    lim = mock.IntensityMock(injection_config("detected_min_flux_number"))
    np.testing.assert_array_equal(lim.flux_limit(np.array([2.0, 2.5])), [5e-18, 5e-18])


def test_jax_refuses_what_is_not_translated(tmp_path):
    # The JAX mock stops on a flux-limit mesh of another shape
    # than N_mesh, given as a file or as an array (as SIMPLE asserts),
    # on a limit_ngal outside [0, n(>Lmin)],
    # and on a noise sigma in another unit than the map, as SIMPLE does
    mock = pytest.importorskip("simple_jax.mock")  # skips the test if JAX is not installed
    detected = load_config(INJECTION_CONFIGS[1])
    with pytest.raises(ValueError, match="min_flux"):
        mock.IntensityMock(dict(detected, min_flux=np.full((64, 64, 32), 5e-18) * u.erg / u.s / u.cm**2))
    with h5py.File(tmp_path / "min_flux.h5", "w") as f:
        f["min_flux"] = np.full((64, 64, 32), 5e-18)
        f["min_flux"].attrs["unit"] = "erg / (s cm2)"
    with pytest.raises(ValueError, match="min_flux"):
        mock.IntensityMock(dict(detected, min_flux=str(tmp_path / "min_flux.h5")))
    # a target density above that of all galaxies (8.27e-3 Mpc^-3) or below 0, as SIMPLE refuses the first
    for n_lim in ["1e-2 / u.Mpc**3", "-1e-3 / u.Mpc**3"]:
        with pytest.raises(ValueError, match="limit_ngal"):
            mock.IntensityMock(dict(detected, min_flux=None, limit_ngal=n_lim))
    # sigma_noise is an I_lambda mesh, the map a T_b: the error names the key and the mesh's shape and unit,
    # not its values (fix plan PR 6c; before, astropy's UnitConversionError)
    with pytest.raises(ValueError, match=r"sigma_noise = an array of shape \(64, 64, 64\) in erg / .* must be an "
                                         r"intensity \(the map's dimension\): an astropy quantity in a unit such as uK"):
        mock.IntensityMock(dict(detected, brightness_temperature=True))


def test_reference_refuses_noise_in_another_unit():
    # The stored noise mesh is an I_lambda, so SIMPLE stops on a T_b map with
    # it (as SIMPLE's run() does in get_intensity_noise_cube)
    pytest.importorskip("simple.simple")  # skips the test if SIMPLE is not installed
    catalog, _ = load_injection()
    with pytest.raises(u.UnitConversionError):
        backends.run_injected(dict(load_config(INJECTION_CONFIGS[1]), brightness_temperature=True), catalog)


def test_jax_selection_reading():
    # What the JAX mock reads and derives for the selections of
    # realspace_limit_ngal and realspace_probabilistic, against
    # validation/intensity.py, which does not use the JAX code:
    # - limit_ngal: one S_lim with mean n(>4 pi D_L^2 S_lim) = limit_ngal.
    #   intensity.flux_limit averages over the box, SIMPLE and the JAX mock
    #   over the slice centres, which moves S_lim by about 3e-6
    # - min_flux mesh: S_lim per cell from the HDF5 file, and the expected
    #   n_bar of each slice from the mesh and p(r). intensity.line_weights
    #   averages over 32 points per slice, the mock (as SIMPLE) takes the
    #   slice centre: they differ by 3.7e-6 (3.6e-8 if line_weights also
    #   takes the slice centres)
    # - selection_function is read only with a mesh, as SIMPLE uses it only then
    mock = pytest.importorskip("simple_jax.mock")  # skips the test if JAX is not installed
    from validation import intensity
    config = load_config("realspace_limit_ngal")
    cosmo = Cosmology.read(config["cosmology"], format="ascii.ecsv")
    lim = mock.IntensityMock(config)
    np.testing.assert_allclose(lim.S_lim, intensity.flux_limit(config, cosmo)(2.0), rtol=1e-5)
    assert lim.S_lim_table is None and lim.S_lim_mesh is None
    # min_flux wins over limit_ngal, as in SIMPLE
    lim = mock.IntensityMock(dict(config, min_flux="5e-18 * u.erg / u.s / u.cm**2"))
    assert lim.S_lim == 5e-18

    config = load_config("realspace_probabilistic")
    lim = mock.IntensityMock(config)
    with h5py.File(config["min_flux"], "r") as f:
        assert f["min_flux"].attrs["unit"] == "erg / (s cm2)"
        np.testing.assert_array_equal(lim.S_lim_mesh, f["min_flux"][:])
    table = Table.read(config["selection_function"], format="csv")
    np.testing.assert_array_equal(lim.p_table, (table["flux_ratio"], table["p"]))
    n_bar = lim.mesh_n_bar(lim.slice_redshifts())  # (h/Mpc)^3, as line_weights
    np.testing.assert_allclose(n_bar, intensity.line_weights(config)["n_bar"], rtol=1e-5)
    without_mesh = dict(load_config(INJECTION_CONFIGS[1]), selection_function=config["selection_function"])
    assert mock.IntensityMock(without_mesh).p_table is None


def test_jax_mesh_n_bar_shortcut():
    # A flux-limit mesh that is the same in every cell of a slice gives the
    # same expected n_bar with one cell per slice (the mock's shortcut) as
    # with all cells; a mesh that differs across a slice is averaged over its cells
    mock = pytest.importorskip("simple_jax.mock")  # skips the test if JAX is not installed
    from simple_jax import mean_intensity

    def mesh_mock(S_lim_mesh):
        """realspace_probabilistic on 3 x 4 x 5 cubic cells (128 Mpc/h) with this
        flux-limit mesh (erg/s/cm^2)."""
        return mock.IntensityMock(dict(load_config("realspace_probabilistic"), N_mesh=[3, 4, 5],
                                       box_size="np.array([384, 512, 640]) * u.Mpc / cosmo.h", obs_mask=None, sigma_noise=None, min_flux=S_lim_mesh * mock.FLUX_UNIT))

    z = np.array([2.1, 2.2, 2.3])
    S_lim_mesh = np.array([3e-18, 5e-18, 8e-18])[:, None, None] * np.ones((3, 4, 5))
    lim = mesh_mock(S_lim_mesh)
    full = np.asarray(mean_intensity.mesh_mean_per_slice(z, lim.S_lim_mesh, "n_gal", "detected", lim.lf,
                                                         lim.cosmo, *lim.thresholds))
    h3 = lim.astropy_cosmo.h**3  # mesh_n_bar is in (h/Mpc)^3, mesh_mean_per_slice in 1/Mpc^3
    np.testing.assert_allclose(lim.mesh_n_bar(z) * h3, full, rtol=1e-12)
    S_lim_mesh[1, 0, 0] = 1e-17  # one cell of the second slice changes, and only its n_bar
    changed = np.asarray(mesh_mock(S_lim_mesh).mesh_n_bar(z)) * h3
    np.testing.assert_allclose(changed[[0, 2]], full[[0, 2]], rtol=1e-12)
    one_cell = mean_intensity.mesh_mean_per_slice(z[1:2], np.full((1, 1, 1), 1e-17), "n_gal",
                                                  "detected", lim.lf, lim.cosmo, *lim.thresholds)
    np.testing.assert_allclose(changed[1], (19 * full[1] + one_cell[0]) / 20, rtol=1e-12)


def test_jax_probabilistic_detection():
    # With realspace_probabilistic's mesh and detection probability p(r) on
    # the injected catalog, the JAX mock detects a galaxy with flux r S_lim
    # (S_lim of its cell; its RSD cell with RSD) with probability p(r),
    # drawn from the seed: the same detections for the same seed, others for
    # another, and as many as sum p(r) within 4 standard deviations, also in
    # bins of p. SIMPLE draws with numpy's global generator, so the draws
    # cannot be compared galaxy by galaxy; the statistical tests compare the
    # P(k) (test_realspace.py on realspace_probabilistic, --pipeline jax).
    mock = pytest.importorskip("simple_jax.mock")  # skips the test if JAX is not installed
    import jax
    from simple_jax import catalog as catalog_stage, selection
    with h5py.File(reference_file("injection"), "r") as f:
        catalog = {key: f["catalog"][key][()] for key in f["catalog"]}
    config = dict(load_config(INJECTION_CONFIGS[1]), **{
        key: load_config("realspace_probabilistic")[key] for key in ("min_flux", "selection_function")})
    for rsd in (False, True):
        lim = mock.IntensityMock(dict(config, RSD=rsd))
        cat = lim.catalog(catalog["Position"], catalog["luminosity"], catalog["Velocity"], seed=7)
        i, j, k = np.asarray(lim.indices(cat)).T
        p = np.interp(np.asarray(cat["flux"]) / lim.S_lim_mesh[i, j, k], *lim.p_table, left=0, right=1)
        detected = np.asarray(cat["detected"])
        # drawn with the selection key, stage_key(seed, SELECTION_STAGE)
        key = catalog_stage.stage_key(7, catalog_stage.SELECTION_STAGE)
        np.testing.assert_array_equal(detected, selection.detected_probabilistic(
            key, cat["flux"] / lim.S_lim_mesh[i, j, k], *lim.p_table))
        for in_bin in [p < 1 / 3, (p >= 1 / 3) & (p < 2 / 3), p >= 2 / 3, p >= 0]:
            expected, variance = p[in_bin].sum(), (p * (1 - p))[in_bin].sum()
            assert variance > 50  # a few hundred galaxies with 0 < p < 1 in each bin
            assert abs(detected[in_bin].sum() - expected) < 4 * np.sqrt(variance)
        assert np.all(detected[p == 0] == 0) and np.all(detected[p == 1] == 1)
        again = lim.catalog(catalog["Position"], catalog["luminosity"], catalog["Velocity"], seed=7)
        np.testing.assert_array_equal(again["detected"], detected)
        other = lim.catalog(catalog["Position"], catalog["luminosity"], catalog["Velocity"], seed=8)
        assert np.any(np.asarray(other["detected"]) != detected)
    with pytest.raises(ValueError, match="seed"):  # the detections are drawn
        lim.run_from_catalog(catalog["Position"], catalog["luminosity"], catalog["noise_mesh"],
                             velocity=catalog["Velocity"])

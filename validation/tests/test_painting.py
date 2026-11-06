"""Tests of the mesh painting on an injected catalog: SIMPLE's
paint_intensity_mesh and paint_galaxy_mesh, and the JAX port's,
simple_jax.painting.

Each galaxy adds a weight to its cell (nearest grid point). For a galaxy of
luminosity L at redshift z, the test computes the weight without SIMPLE's
formula, from the galaxy's flux and the cell's solid angle and bandwidth. A
cell of comoving lengths l_x (along the line of sight x) and l_y, l_z, at
comoving distance D(z), spans

    the solid angle      Omega = l_y l_z / D(z)^2,
    the redshifts        dz = H(z) l_x / c,
    the wavelengths      dlambda_obs = lambda_rest dz            (lambda_obs = lambda_rest (1 + z)),
    the frequencies      dnu_obs = nu_rest dz / (1 + z)^2         (nu_obs = nu_rest / (1 + z)),

so with the flux S = L / (4 pi D_L(z)^2) the expected weights are

    I_lambda = S / (Omega dlambda_obs),   I_nu = S / (Omega dnu_obs),
    T_b = c^2 I_nu / (2 k_B nu_obs^2)     (Rayleigh-Jeans),
    n_gal = 1 / (l_x l_y l_z).

With D_L = (1 + z) D these are SIMPLE's formulas (simple_jax/painting.py).

The redshifts and luminosities are drawn independently of the positions:
painting only adds per-galaxy values, so they need not be consistent.
SIMPLE needs Python 3.8 and JAX a recent Python, so the two never run in the
same test; both are compared with the same numpy expectation. SIMPLE paints
in float64 but casts the mesh to float32 (make_map), hence its rtol of 1e-6.
The JAX mesh is float32 too (step P16): each weight is rounded to float32 and
the weights of a cell are summed in float32, so a cell of n galaxies can be
off by about n times 6e-8 (here 50,000 galaxies in 32,768 or more
cells); also rtol 1e-6.
"""
import astropy.constants as const
import astropy.units as u
import numpy as np
import pytest
from astropy.cosmology import Cosmology

from validation.configs import load_config

pytestmark = pytest.mark.fast

CONFIG = load_config("realspace_unsmoothed")  # 64^3 cells, 512 Mpc/h, z = 2.22
N_GAL = 50000
LAMBDA_REST = 1215.67 * u.AA  # Ly alpha, as config 1
NU_REST = 1420.405751768 * u.MHz  # the 21 cm line, in MHz to test SIMPLE's units
UNITS = {"lambda": u.erg / (u.s * u.cm**2 * u.arcsec**2 * u.AA),
         "nu": u.erg / (u.s * u.cm**2 * u.arcsec**2 * u.Hz),
         "T_b": u.uK}
# SIMPLE's intensity branches: the line given by its wavelength or frequency, and the
# specific intensity or the brightness temperature
LINES = {"I_lambda": ("lambda", False), "I_nu": ("nu", False),
         "T_b-lambda": ("lambda", True), "T_b-nu": ("nu", True)}
CODES = ["simple-indices", "simple-positions", "jax"]
RTOL = {"simple-indices": 1e-6, "simple-positions": 1e-6, "jax": 1e-6}


def cosmology():
    """The config's cosmology, read here independently of SIMPLE."""
    return Cosmology.read(CONFIG["cosmology"], format="ascii.ecsv")


def injected_catalog():
    """Positions (Mpc/h) uniform in the box, their cells, and redshifts,
    luminosities (erg/s) and detected flags drawn independently."""
    rng = np.random.default_rng(3)
    position = rng.uniform(0, 512, size=(N_GAL, 3))
    indices = np.floor(position / 8.0).astype(int)  # 8 Mpc/h cells
    z = rng.uniform(1.9, 2.5, N_GAL)
    L = 10 ** rng.uniform(41, 44, N_GAL)
    detected = rng.random(N_GAL) < 0.5
    return position, indices, z, L, detected


def expected_weights(tracer, line, temperature, z, L):
    """Each galaxy's weight from its flux, solid angle and bandwidth (see above)."""
    cosmo = cosmology()
    l = 512 * u.Mpc / cosmo.h / 64  # cell length, the same along each axis
    if tracer == "n_gal":
        return np.full(len(z), (1 / l**3).to_value(u.Mpc**-3))
    S = L * u.erg / u.s / (4 * np.pi * cosmo.luminosity_distance(z)**2)
    Omega = l**2 / cosmo.comoving_distance(z)**2 * u.sr
    dz = cosmo.H(z) * l / const.c
    if line == "lambda":
        if not temperature:
            return (S / (Omega * LAMBDA_REST * dz)).to_value(UNITS["lambda"])
        nu_rest = const.c / LAMBDA_REST
    else:
        nu_rest = NU_REST
    I_nu = S / (Omega * nu_rest * dz / (1 + z)**2)
    if not temperature:
        return I_nu.to_value(UNITS["nu"])
    nu_obs = nu_rest / (1 + z)
    return (const.c**2 * I_nu * u.sr / (2 * const.k_B * nu_obs**2)).to_value(u.uK)  # I_nu per sr


def expected_mesh(indices, weights):
    """Each galaxy's weight summed in its cell, with numpy."""
    mesh = np.zeros((64, 64, 64))
    np.add.at(mesh, tuple(indices.T), weights)
    return mesh


def config_for(line, temperature, selection):
    """Config 1 with the line given by wavelength or frequency, and the selection."""
    config = dict(CONFIG, lambda_restframe=LAMBDA_REST, brightness_temperature=temperature,
                  galaxy_selection={"intensity": selection, "n_gal": selection})
    if line == "nu":
        del config["lambda_restframe"], config["dlambda"]
        config.update(nu_restframe=NU_REST, dnu=1 * u.MHz)
    return config


def paint(code, tracer, line, temperature, selection):
    """The mesh of the injected catalog painted by SIMPLE (from the stored
    indices or from the positions) or by simple_jax.painting, in UNITS or
    1/Mpc^3, and the expected mesh."""
    position, indices, z, L, detected = injected_catalog()
    selected = {"all": np.ones(N_GAL, bool), "detected": detected, "undetected": ~detected}[selection]
    weights = expected_weights(tracer, line, temperature, z, L)
    expected = expected_mesh(indices[selected], weights[selected])
    unit = u.Mpc**-3 if tracer == "n_gal" else UNITS["T_b" if temperature else line]
    if code.startswith("simple"):
        simple = pytest.importorskip("simple.simple")  # skips the test if SIMPLE is not installed
        lim = simple.LognormalIntensityMock(config_for(line, temperature, selection))
        lim.cat = {"Position": position * lim.Mpch, "cosmo_redshift": z,
                   "luminosity": (L * u.erg / u.s).to(lim.luminosity_unit), "detected": detected}
        if code == "simple-indices":
            lim.cat["realspace_indices"] = indices.astype(np.int32)
        if tracer == "n_gal":
            mesh = lim.paint_galaxy_mesh(position="Position")
        else:
            mesh = lim.paint_intensity_mesh(position="Position")
        return mesh.to_value(unit), expected
    painting = pytest.importorskip("simple_jax.painting")  # skips the test if JAX is not installed
    from simple_jax.cosmology import from_astropy
    cosmo = cosmology()
    params = from_astropy(cosmo, CONFIG["redshift"])
    V_cell = painting.cell_volume((64, 64, 64), (512.0, 512.0, 512.0), cosmo.h)
    if tracer == "n_gal":
        w = selected / V_cell
    elif line == "lambda" and not temperature:
        w = selected * painting.intensity_lambda(L, z, LAMBDA_REST.to_value(u.AA), V_cell, params)
    else:
        nu_rest = const.c / LAMBDA_REST if line == "lambda" else NU_REST
        signal = painting.brightness_temperature if temperature else painting.intensity_nu
        w = selected * signal(L, z, nu_rest.to_value(u.Hz), V_cell, params)
    return np.asarray(painting.paint(indices, w, (64, 64, 64))), expected


def test_cells_hold_several_galaxies():
    # so that the tests check the sum within a cell, not only the assignment
    _, indices, _, _, _ = injected_catalog()
    counts = expected_mesh(indices, np.ones(N_GAL))
    assert (counts >= 2).sum() > 3000 and counts.max() >= 4


@pytest.mark.parametrize("code", ["simple", "jax"])
def test_non_cubic(code):
    # the galaxy mesh of a few galaxies in a non-cubic box on a non-cubic grid,
    # which the cubic config 1 cannot tell apart from a wrong axis or a cubed
    # cell length; for JAX, painted from positions with cell_indices + paint
    box, N_mesh = np.array([512.0, 256.0, 384.0]), (64, 32, 16)
    h = cosmology().h
    position = np.array([[1.0, 2.0, 3.0], [500.0, 250.0, 380.0], [100.0, 10.0, 300.0],
                         [101.0, 11.0, 301.0]])  # the last two share a cell
    expected = np.zeros(N_mesh)
    np.add.at(expected, tuple(np.floor(position / (box / N_mesh)).astype(int).T),
              1 / np.prod(box / h / np.array(N_mesh)))  # 1/Mpc^3, l_x l_y l_z by hand
    if code == "simple":
        simple = pytest.importorskip("simple.simple")
        lim = simple.LognormalIntensityMock(dict(CONFIG, box_size=box * u.Mpc / h, N_mesh=N_mesh))
        lim.cat = {"Position": position * lim.Mpch}
        mesh = lim.paint_galaxy_mesh(position="Position").to_value(u.Mpc**-3)
    else:
        painting = pytest.importorskip("simple_jax.painting")
        from simple_jax.catalog import cell_indices
        indices = cell_indices(position, N_mesh, box)
        mesh = np.asarray(painting.paint(indices, np.ones(4) / painting.cell_volume(N_mesh, box, h), N_mesh))
    assert mesh.shape == N_mesh
    np.testing.assert_allclose(mesh, expected, rtol=RTOL["jax" if code == "jax" else "simple-indices"], atol=0)


@pytest.mark.parametrize("code", CODES)
@pytest.mark.parametrize("name", LINES)
def test_intensity_mesh(name, code):
    # each intensity branch, for the detected galaxies
    mesh, expected = paint(code, "intensity", *LINES[name], "detected")
    np.testing.assert_allclose(mesh, expected, rtol=RTOL[code], atol=0)


@pytest.mark.parametrize("code", CODES)
@pytest.mark.parametrize("selection", ["all", "detected", "undetected"])
@pytest.mark.parametrize("tracer", ["intensity", "n_gal"])
def test_selection(tracer, selection, code):
    # the intensity (I_lambda) and galaxy meshes of all, detected and undetected galaxies
    mesh, expected = paint(code, tracer, "lambda", False, selection)
    np.testing.assert_allclose(mesh, expected, rtol=RTOL[code], atol=0)

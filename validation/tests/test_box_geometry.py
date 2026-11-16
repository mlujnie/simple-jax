"""The box and its cells (IntensityMock.__init__, simple_jax.lognormal_field.cubic_cell).

The lognormal generator draws the galaxies on the mesh itself, so the mesh
must have cubic cells: box_size / N_mesh the same along the three axes.

Before, the generator's number of cells along axis i was
ceil(max(N_mesh) L_i / max(L)), computed in floating point (commit c48cfd5,
simple_jax/lognormal_field.py line 73). A box given in Mpc and converted to
Mpc/h can be off by one unit in the last place: 200 Mpc/h given as
200 * u.Mpc / Planck18.h is 200.00000000000006, and 50 * L / L is then
50.00000000000001, which ceil made 51 cells. The galaxies were drawn in a
box of 204 Mpc/h, and those beyond 200 Mpc/h were wrapped into the first
layer of cells, which got twice the mean density (audit findings W1 and
M24; project files simple-jax-audit-fable/repro/lead/c6_noncommensurate_box.py
and repro/R4/c6_density.py).

* test_generator_grid_is_the_mesh: for the two boxes of those scripts, the
  generator's grid is the mesh and its box is box_size.
* test_density_is_flat: the mean galaxy density of 8 mocks in each layer of
  cells, along each axis, is the expected one.
* test_non_cubic_cells_raise: a mesh whose cells are not cubic raises an
  error that names the box, the mesh and the cell sizes.
* test_voxel_length: N_mesh from voxel_length is not one cell short when
  box_size / voxel_length is a whole number up to round-off.
* test_lognormal_P_on_non_cubic_box: Power_Spectrum_Model(lognormal_P=True)
  accepts a non-cubic box with cubic cells.
"""
import astropy.units as u
import numpy as np
import pytest
from astropy.cosmology import Planck18

from validation.configs import load_config

pytestmark = pytest.mark.fast
pytest.importorskip("jax")  # skips this file without JAX (Python 3.8)

# (box in Mpc/h, N_mesh): cubic cells of 4 and of 5 Mpc/h. Given in Mpc with
# Planck18's h, as docs/inputs.md writes a box, they come back as
# 200.00000000000006 and (250.00000000000003, 150.00000000000003, ...) Mpc/h
BOXES = [([200, 200, 200], [50, 50, 50]), ([250, 150, 150], [50, 30, 30])]


def mock(box, N_mesh, **changes):
    """Config 1 (all galaxies, real space, no mask, noise or smoothing) with
    Planck18, the box in Mpc/h given in Mpc, and only the galaxy map's P(k)."""
    from simple_jax.mock import IntensityMock
    config = dict(load_config("realspace_unsmoothed"), cosmology=Planck18,
                  box_size=np.array(box) * u.Mpc / Planck18.h, N_mesh=N_mesh,
                  run_pk={"n_gal": True}, kmin=0.02, kmax=0.3, nkbin=7)
    config.update(changes)
    return IntensityMock(config)


@pytest.mark.parametrize("box, N_mesh", BOXES)
def test_generator_grid_is_the_mesh(box, N_mesh):
    m = mock(box, N_mesh)
    shape, generator_box = m.generator_grids()[:2]
    assert shape == tuple(N_mesh)
    assert np.array_equal(generator_box, m.box)
    np.testing.assert_allclose(m.box, box, rtol=1e-14)  # the round-off of the unit conversion


@pytest.mark.parametrize("box, N_mesh", BOXES)
def test_density_is_flat(box, N_mesh):
    # The mean over 8 mocks (seeds 1-8, run_batch) of the galaxy density in
    # each layer of cells, over the expected density. With the grid one cell too
    # large, the first layer along the affected axes was at 1.9 to 2.0
    # (c6_density.py). A layer of a correct mock scatters by the clustering and
    # the Poisson noise: over the layers of the two boxes the rms of
    # layer - 1 is 0.031 and 0.032 and the largest 0.071 and 0.088 (this
    # commit, JAX 0.12.0.1 on a CPU). The limit 0.25 is 8 times that rms
    m = mock(box, N_mesh)
    n = np.asarray(m.run_batch(np.arange(1, 9))["n_gal_mesh"]).mean(axis=0) / m.n_bar_gal.value
    assert n.mean() == pytest.approx(1, abs=0.01)
    for axis in range(3):
        layers = n.mean(axis=tuple(a for a in range(3) if a != axis))
        assert np.max(np.abs(layers - 1)) < 0.25, f"axis {axis}: {layers}"


@pytest.mark.parametrize("box, N_mesh", [([256, 256, 256], [32, 24, 24]),    # 8, 10.7, 10.7 Mpc/h
                                         ([250, 152, 152], [50, 30, 30]),    # 5, 5.07, 5.07 Mpc/h
                                         ([200, 200, 200.001], [50, 50, 50])])
def test_non_cubic_cells_raise(box, N_mesh):
    with pytest.raises(ValueError, match="cubic cells") as error:
        mock(box, N_mesh)
    message = str(error.value)
    # the box, the mesh and the three cell sizes, and what to change
    for value in N_mesh + [f"{L:.6g}" for L in box] + [f"{L / n:.6g}" for L, n in zip(box, N_mesh)]:
        assert str(value) in message, message
    assert "Change box_size or N_mesh" in message
    # a relative difference of 1e-12 between the cell sizes is round-off, not an error
    assert mock([200, 200, 200 * (1 + 1e-12)], [50, 50, 50]).N_mesh == (50, 50, 50)


def test_voxel_length():
    # With Planck15's h, a box of 30 Mpc / h is 30.000000000000004 Mpc/h and
    # box_size / (0.5 Mpc / h) is 59.99999999999999: rounded down it gave 59
    # cells of 0.508 Mpc/h. A ratio that is not a whole number is still
    # rounded down, as in SIMPLE, and then raises, because the cells are not cubic
    from astropy.cosmology import Planck15
    from simple_jax.mock import IntensityMock
    config = dict(load_config("realspace_unsmoothed"), N_mesh=None)
    voxel = 0.5 * u.Mpc / Planck15.h
    m = IntensityMock(dict(config, cosmology=Planck15, box_size=np.array([30, 30, 30]) * u.Mpc / Planck15.h,
                           voxel_length=voxel, kmin=0.5, kmax=5.0, nkbin=9))
    assert (m.box_size / voxel).to_value(1)[0] < 60  # the case described above
    assert m.N_mesh == (60, 60, 60)
    # config 1's own box, 512 Mpc/h: 512 / 8 = 64; 512 / 7 = 73.1 gives 73 cells
    # (of 7.01 Mpc/h), and 73 cells along one axis only are not cubic
    voxel = "np.array({}) * u.Mpc / cosmo.h"
    assert IntensityMock(dict(config, voxel_length=voxel.format([8, 8, 8]))).N_mesh == (64, 64, 64)
    assert IntensityMock(dict(config, voxel_length=voxel.format([7, 7, 7]))).N_mesh == (73, 73, 73)
    with pytest.raises(ValueError, match="cubic cells"):
        IntensityMock(dict(config, voxel_length=voxel.format([8, 8, 7])))


def test_lognormal_P_on_non_cubic_box():
    # refused before with "lognormal_P needs the generator's grid to be the
    # mesh: cubic cells", although the cells are cubic (audit finding M24)
    from simple_jax.model import Power_Spectrum_Model
    config = dict(load_config("realspace_unsmoothed"), cosmology=Planck18,
                  box_size=np.array([384, 256, 256]) * u.Mpc / Planck18.h, N_mesh=[96, 64, 64])
    model = Power_Spectrum_Model(config, lognormal_P=True)
    assert model.grid_lognormal_power().shape == (96, 64, 33)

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
  error that names the box, the mesh, the cell sizes and their relative
  difference, with enough digits to show a difference just above the limit.
* test_generate_grid: the grid of lognormal_catalog.generate
  (lognormal_field.grid), which keeps the C++ code's rule for
  lognormal_galaxies' arguments, does not get the extra cell either.
* test_voxel_length: N_mesh from voxel_length is not one cell short when
  box_size / voxel_length is a whole number up to round-off.
* test_lognormal_P_on_non_cubic_box: Power_Spectrum_Model(lognormal_P=True)
  accepts a non-cubic box with cubic cells.

The checks of the inputs' geometry (audit finding W7; project files
simple-jax-audit-fable/repro/R4/lowz.py and validation_inputs.py), which
commit c48cfd5 accepted or stopped on later with an unrelated message:

* test_box_below_redshift_zero: a box that is longer along the line of sight
  than the comoving distance from z = 0 to 2 z_mid would reach z <= 0 and
  the end of the distance tables; it raises, and so does redshift <= 0.
* test_empty_ranges: kmin >= kmax and Lmin >= Lmax raise.
* test_kmax_above_nyquist: kmax above the mesh's Nyquist frequency warns.
"""
import warnings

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
    # large, the first layer along the affected axes was at 1.84 to 1.99 for
    # the 200 Mpc/h box in the setup of c6_density.py (entry 13 of
    # docs/differences_from_simple.md). A layer of a correct mock scatters by the clustering and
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
    # the box, the mesh and the three cell sizes (12 digits), and what to change
    for value in N_mesh + [f"{L:.12g}" for L in box] + [f"{L / n:.12g}" for L, n in zip(box, N_mesh)]:
        assert str(value) in message, message
    assert "Change box_size or N_mesh" in message
    # a difference just above the limit of 1e-9 shows in the numbers, and is named
    with pytest.raises(ValueError, match="cubic cells") as error:
        mock([200, 200, 200.000001], [50, 50, 50])
    for text in ["(200, 200, 200.000001)", "(4, 4, 4.00000002)", "relative 5e-09 (the limit is 1e-9)"]:
        assert text in str(error.value), str(error.value)
    # a relative difference of 1e-12 between the cell sizes is round-off, not an error
    assert mock([200, 200, 200 * (1 + 1e-12)], [50, 50, 50]).N_mesh == (50, 50, 50)


def test_generate_grid():
    # lognormal_catalog.generate takes lognormal_galaxies' arguments (the box
    # lengths and nmax) and makes the C++ code's grid of n_i = ceil(nmax L_i /
    # max(L)) cells. For the two boxes of this file as IntensityMock holds them,
    # the ratio is one unit in the last place above 50 (first box), 30 (second
    # box, y and z) or 32 (third box, y), and the grid must still be the mesh,
    # not 51^3, 50 x 31 x 31 and 48 x 33 x 40 (the first two are also what the
    # C++ lines give when compiled on their own)
    from simple_jax import lognormal_field
    for box, N_mesh in BOXES + [([384, 256, 320], [48, 32, 40])]:  # the last: realspace_non_cubic's
        lengths = np.array(mock(box, N_mesh).box)  # in Mpc/h, with the round-off of the unit conversion
        assert np.any(max(N_mesh) * lengths / lengths.max() > N_mesh)  # the case described above
        shape, generator_box = lognormal_field.grid(lengths, max(N_mesh))
        assert shape == tuple(N_mesh)
        np.testing.assert_allclose(generator_box, box, rtol=1e-14)
    # a ratio that is not whole is rounded up, as in the C++ code: the odd grid
    # of test_lognormal_field.py (16 x 8.6 x 10.5 cells of 8.125 Mpc/h), and a
    # ratio 1e-6 above 12
    assert lognormal_field.grid([130.0, 70.0, 85.0], 16)[0] == (16, 9, 11)
    assert lognormal_field.grid([32.0, 24.000002, 24.0], 16)[0] == (16, 13, 12)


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


def test_box_below_redshift_zero():
    # The box spans z_mid - dz to z_mid + dz with D(z_mid + dz) - D(z_mid - dz)
    # = L_x, so it lies at z > 0 only if L_x < D(2 z_mid) - D(0). For Planck18,
    # D(0.2) is 570.8 Mpc/h and D(0.02) is 59.7 Mpc/h (lowz.py: the boxes below
    # were accepted, with the far slices all at z = 2 z_mid)
    D = Planck18.comoving_distance([0.2, 0.02]).to_value(u.Mpc) * Planck18.h
    assert D == pytest.approx([570.8, 59.7], abs=0.1)
    with pytest.raises(ValueError, match="line of sight") as error:
        mock([1000, 128, 128], [250, 32, 32], redshift=0.1)
    assert "1000 Mpc/h" in str(error.value) and "570.765 Mpc/h" in str(error.value)
    with pytest.raises(ValueError, match="line of sight"):
        mock([128, 128, 128], [32, 32, 32], redshift=0.01)
    # just inside and just outside the limit, 570.8 Mpc/h
    assert mock([568, 128, 128], [142, 32, 32], redshift=0.1).delta_redshift < 0.1
    with pytest.raises(ValueError, match="line of sight"):
        mock([572, 128, 128], [143, 32, 32], redshift=0.1)
    # the two sides across the line of sight are not limited
    assert mock([128, 1000, 1000], [32, 250, 250], redshift=0.1).delta_redshift < 0.1
    # with single_redshift the whole box is at z_mid, whatever its length. The
    # redshifts along the line of sight can still be asked of such a mock
    # (single=False; SIMPLE's assign_redshift_along_axis): the same error,
    # where 15 % of the galaxies got z = 0.3 before. With single=True, z_mid
    long_box = mock([1000, 128, 128], [250, 32, 32], redshift=0.1, single_redshift=True)
    position = np.array([[10.0, 5, 5], [900.0, 5, 5]])
    assert np.all(np.asarray(long_box.redshifts(position, None, True)["cosmo_redshift"]) == 0.1)
    with pytest.raises(ValueError, match="line of sight"):
        long_box.redshifts(position, None, False)
    assert long_box.delta_redshift == pytest.approx(0.1, abs=1e-12)  # the end of the table
    # on a box below the limit the same call works, with and without single_redshift
    for single_redshift in [False, True]:
        z = mock([568, 128, 128], [142, 32, 32], redshift=0.1, single_redshift=single_redshift).redshifts(
            position[:1], None, False)["cosmo_redshift"]
        assert 0 < float(z[0]) < 0.1
    for redshift in [0.0, -0.5]:  # -0.5 gave "Number of samples, -799, must be non-negative."
        for single_redshift in [False, True]:
            with pytest.raises(ValueError, match="redshift"):
                mock([128, 128, 128], [32, 32, 32], redshift=redshift, single_redshift=single_redshift)


def test_empty_ranges():
    # both gave "cannot convert float NaN to integer" in simulate
    box, N_mesh = [128, 128, 128], [32, 32, 32]
    for kmin, kmax in [(0.3, 0.1), (0.2, 0.2)]:
        with pytest.raises(ValueError, match="kmin"):
            mock(box, N_mesh, kmin=kmin, kmax=kmax)
    for Lmin, Lmax in [(1e43, 1e42), (1e42, 1e42)]:
        with pytest.raises(ValueError, match="Lmin"):
            mock(box, N_mesh, Lmin=Lmin * u.erg / u.s, Lmax=Lmax * u.erg / u.s)
    assert mock(box, N_mesh, Lmin=1e42 * u.erg / u.s, Lmax=1e43 * u.erg / u.s).nkbin == 7


def test_kmax_above_nyquist():
    # 4 Mpc/h cells: k_N = pi / 4 = 0.785 h/Mpc
    box, N_mesh = [128, 128, 128], [32, 32, 32]
    with pytest.warns(UserWarning, match="Nyquist") as record:
        mock(box, N_mesh, kmax=2.0)
    assert "kmax = 2 h/Mpc" in str(record[0].message) and "0.785398 h/Mpc" in str(record[0].message)
    with warnings.catch_warnings():  # no warning up to k_N, and none for the default kmax
        warnings.simplefilter("error")
        mock(box, N_mesh, kmax=0.78)
        mock(box, N_mesh, kmax=np.pi / 4)
        mock(box, N_mesh, kmin=None, kmax=None, nkbin=None)
        mock([256, 128, 128], [64, 32, 32], kmin=None, kmax=None, nkbin=None)
        # a box that is not cubic has the same k_N = pi / (4 Mpc/h), not
        # pi min(N_mesh) / max(box) = 0.393 or pi max(N_mesh) / min(box) = 1.57 h/Mpc
        mock([256, 128, 128], [64, 32, 32], kmax=0.78)
    with pytest.warns(UserWarning, match="Nyquist"):
        mock([256, 128, 128], [64, 32, 32], kmax=0.8)

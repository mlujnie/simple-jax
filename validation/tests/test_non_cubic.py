"""A whole mock in a non-cubic box, against the independent expectation.

Config realspace_non_cubic is config 1 (all galaxies in real space; no
selection, noise, mask or smoothing) on a 48 x 32 x 40 mesh in a
384 x 256 x 320 (Mpc/h)^3 box: cubic cells of 8 Mpc/h, three different
sides. A box may be non-cubic if its cells are cubic
(simple_jax.lognormal_field.cubic_cell; test_box_geometry.py).

The tests are those of test_realspace.py, with the same expectation
(test_realspace.compute_expected: the grid-lognormal P_LN of
validation/expectation.py on this grid, from the P_G table of the C++
lognormal_galaxies in config 1's stored reference, which depends only on the
input P(k) and the bias, the same here) and the same seed lists (seeds.TEST;
again with seeds.RERUN only if a check fails with them). As in
test_jitted.py, the mocks are made by IntensityMock.run_batch, five seeds
per call, so the tests run in the fast tier; they are fixed for a given JAX
version and platform.

Before the generator's grid was the mesh, it had 48 x 33 x 40 cells for this
config (simple_jax.lognormal_field.grid at commit c48cfd5: the box comes back
from the unit conversion as 384.00000000000006 x 256.00000000000006 x
320.00000000000006 Mpc/h, and ceil(48 * 256.00000000000006 /
384.00000000000006) is 33), and the galaxies of the 33rd layer were wrapped
into the first one (audit finding W1).

Cost: 50 mocks of 61,440 cells and 840,000 galaxies each.
"""
import pytest

from validation import seeds, stats
from validation.configs import load_config
from validation.ensemble import load_reference, run_ensemble
from validation.tests import test_realspace

CONFIG = "realspace_non_cubic"
BOX = [384.0, 256.0, 320.0]  # Mpc/h, as in the config
pytestmark = pytest.mark.fast
pytest.importorskip("jax")  # skips this file without JAX (Python 3.8)

ENSEMBLES = {}  # seed list -> the stacked results of run_ensemble


def ensemble(seed_list):
    """The run_batch mocks of CONFIG for seed_list, computed once per session."""
    key = tuple(seed_list)
    if key not in ENSEMBLES:
        ENSEMBLES[key] = run_ensemble(load_config(CONFIG), seed_list, "batch", "jax")
    return ENSEMBLES[key]


@pytest.fixture(scope="module")
def check():
    """check(config_name, p_values) of conftest.py, with the run_batch mocks."""
    # the two calls below use these lists, and the HTML report names them (validation/report.py)
    seed_lists = (seeds.TEST, seeds.RERUN)

    def check(config_name, p_values):
        first = p_values(ensemble(seed_lists[0]))
        if min(first.values()) >= stats.ALPHA:
            return
        again = p_values(ensemble(seed_lists[1]))
        assert min(again.values()) >= stats.ALPHA, (
            f"p < {stats.ALPHA:.4f} with both seed lists: {first}, then {again}")
    check.seed_lists = seed_lists
    return check


@pytest.fixture(scope="module")
def expected():
    # the C++ generator's P_G table of config 1, and this config's box
    reference = load_reference("realspace_unsmoothed")
    return test_realspace.compute_expected(
        CONFIG, {"k_G": reference["k_G"], "P_G": reference["P_G"], "box_size": [BOX]})


def test_box(expected):
    # the mocks' box is the config's, and the mesh has the config's cells
    ens = ensemble(seeds.TEST)
    assert ens["box_size"][0] == pytest.approx(BOX, rel=1e-14)
    assert ens["n_gal_per_slice"].shape == (len(seeds.TEST), 48)
    assert expected["P_LN"].shape == (48, 32, 21)


# The tests of test_realspace.py, with the check and expectation above. They
# are called, not imported, so that they do not keep its statistical mark.
def test_galaxy_count(check):
    # as test_realspace.test_galaxy_count
    def test(ens):
        return {"t test": stats.hotelling((ens["N_gal"] / ens["N_exp"])[:, None], [1.0])[1]}
    check(CONFIG, test)


def test_mean_intensity(check, expected):
    test_realspace.test_mean_intensity(check, expected)


def test_galaxies_per_slice(check, expected):
    test_realspace.test_galaxies_per_slice(check, expected)


def test_mean_intensity_per_slice(check, expected):
    test_realspace.test_mean_intensity_per_slice(check, expected)


@pytest.mark.parametrize("tracer", ["n_gal", "intensity", "cross"])
@pytest.mark.parametrize("multipole", [0, 2])
def test_multipole(check, expected, tracer, multipole):
    test_realspace.test_multipole(check, expected, tracer, multipole)

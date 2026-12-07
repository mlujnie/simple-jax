"""A statistical test of the compiled mock, in the fast tier, so that CI runs it.

The statistical tests (test_realspace.py and the others) run the JAX mock op
by op (backends.run_jax: run_lognormal_simulation, then run_from_catalog).
Users mostly run it compiled: IntensityMock.run_batch (jax.jit of jax.vmap
of simulate) or jax.jit(simulate). test_batch.py ties run_batch to the op by
op path by equality on 16^3 meshes, but compiled, a seed is not
guaranteed to give the same mock: XLA may round a float32 result
differently, and where that moves a cell's Poisson count by one, every
later galaxy gets another position. Before lognormal_field.lognormal was
jitted on its own, this happened at 311^3 for seed 1 and here, at 64^3, for
3 of the 50 seeds of seeds.TEST; since then all 50 are the op-by-op mocks
(CPU, JAX 0.12.0.1; project files poisson-flips/), but that is measured,
not guaranteed. So the equality does not carry the statistical tests over
to the compiled mock, and it gets its own test here.

The tests are those of test_realspace.py, with the same expectation
(test_realspace.compute_expected, from the stored C++ reference's P_G table)
and the same seed lists (seeds.TEST; again with seeds.RERUN only if a check
fails with them), on one config, realspace_paper_small_all (mask, flux
limit with the detected galaxies in the galaxy map and all in the intensity
map, smoothing and pixel noise; 64^3 cells, 3.6 million galaxies), with
every mock made by run_batch, five seeds per call
(ensemble.run_ensemble with pipeline "batch", as pytest -m statistical
--pipeline=batch --generator=jax runs all statistical tests).

For a given JAX version and platform the mocks, and so the p-values, are
fixed. A new version or platform can change them; a correct code then fails
a check with both seed lists rarely (no check failed both lists in the
calibration of the op by op path, see validation/stats.py).

Cost: 50 mocks, about 1 s each and 2.3 GB at the peak (4-core CPU, JAX
0.12.0.1), twice as long if a check needs the rerun.
"""
import pytest

from validation import seeds, stats
from validation.configs import load_config
from validation.ensemble import run_ensemble
from validation.tests import test_realspace

CONFIG = "realspace_paper_small_all"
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
    return test_realspace.compute_expected(CONFIG)


# The tests of test_realspace.py, with the check and expectation above. They
# are called, not imported, so that they do not keep its statistical mark.
def test_galaxy_count(check):
    # as test_realspace.test_galaxy_count (there on config 1, with the same catalogs)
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

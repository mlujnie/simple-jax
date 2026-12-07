"""The full tier: the SIMPLE paper's real-space validation at its own size.

realspace_paper_all, _detected, _undetected: a 622 Mpc/h box on 311^3 cells,
Planck18, the HETDEX flux limits / 5, the HETDEX-like mask, the unscaled
pixel noise and 2.38 A spectral smoothing (validation/configs/
realspace_paper_all.yaml; inputs made by python -m validation.paper).

The tests are those of test_realspace.py, with the same expectation
(test_realspace.compute_expected), on 100 realizations (seeds.FULL; again
with seeds.FULL_RERUN only if a check fails with them). Two things differ:

* No stored reference of SIMPLE exists for these configs, so the P_G table of
  the expectation is the generator's own (the same for every seed). In the
  statistical tier it comes from the stored C++ reference, so that a wrong
  P_G cannot hide itself; there the JAX P_G table is checked against the C++
  one (test_generator.py), on config 1's P(k).
* With 100 realizations and 24 bins, Hotelling's test needs no cut in k, so
  every bin is tested, up to kmax = 1 h/Mpc = 0.64 k_N.

The paper compares the mocks with pk_3d_model; here the model of
simple-jax (simple_jax.model.Power_Spectrum_Model) is compared with the
expectation, as in test_realspace.py, so the mocks are tested against it
too, to its tolerance (MODEL_TOLERANCE).

Each realization takes about 35 s and 7 GB (4-core CPU, JAX pipeline and
generator), so the three configs take about 3 hours. Run with

    pytest validation/tests/test_paper.py -m full --pipeline jax --generator jax
"""
import numpy as np
import pytest

from validation import seeds, stats
from validation.tests import test_realspace

CONFIGS = ["realspace_paper_all", "realspace_paper_detected", "realspace_paper_undetected"]
pytestmark = pytest.mark.full


@pytest.fixture(scope="module")
def check(ensemble):
    """check(config_name, p_values) of conftest.py, with seeds.FULL and seeds.FULL_RERUN."""
    # the two calls below use these lists, and the HTML report names them (validation/report.py)
    seed_lists = (seeds.FULL, seeds.FULL_RERUN)

    def check(config_name, p_values):
        first = p_values(ensemble(config_name, seed_lists[0]))
        if min(first.values()) >= stats.ALPHA:
            return
        again = p_values(ensemble(config_name, seed_lists[1]))
        assert min(again.values()) >= stats.ALPHA, (
            f"p < {stats.ALPHA:.4f} with both seed lists: {first}, then {again}")
    check.seed_lists = seed_lists
    return check


@pytest.fixture(scope="module", params=CONFIGS)
def expected(request, ensemble):
    # the generator's P_G table, the same in every realization
    ens = ensemble(request.param, seeds.FULL)
    assert np.all(ens["P_G"] == ens["P_G"][0]) and np.all(ens["k_G"] == ens["k_G"][0])
    reference = {"k_G": ens["k_G"][0], "P_G": ens["P_G"][0], "box_size": ens["box_size"]}
    result = test_realspace.compute_expected(request.param, reference)
    result["low_k"] = np.ones_like(result["low_k"])  # every bin
    return result


def test_galaxy_count(check):
    # the mean number of galaxies is n_bar V (t test); the same catalogs in all three configs
    def test(ens):
        return {"t test": stats.hotelling((ens["N_gal"] / ens["N_exp"])[:, None], [1.0])[1]}
    check(CONFIGS[0], test)


# The other tests of test_realspace.py, with the check and expectation above.
# They are called, not imported, so that they do not keep its fast and
# statistical marks.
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


# simple-jax's model, like SIMPLE's, takes the mean density and intensity of
# a slice at its centre (so r = 1 in test_realspace.py), while the expectation
# averages them over the slice. With the HETDEX table on 2 Mpc/h slices the
# model then differs from the expectation by at most 3.0e-4 (n_gal signal),
# 1.9e-4 (n_gal noise), 2.0e-4 (intensity signal, undetected) and 2.0e-4
# (cross signal, detected), against 3e-5 in the statistical tier, where the
# flux limit is smooth; hence a larger tolerance here.
MODEL_TOLERANCE = 5e-4


@pytest.mark.parametrize("tracer", ["n_gal", "intensity", "cross"])
def test_signal_matches_jax_model(expected, tracer):
    # as test_realspace.test_signal_matches_jax_model
    (P0, P2), _ = test_realspace.jax_model_multipoles(expected, tracer)
    E0, E2 = expected[f"{tracer}_P0"], expected[f"{tracer}_P2"]
    assert np.max(np.abs(P0 - E0) / E0) < MODEL_TOLERANCE
    assert np.max(np.abs(P2 - E2) / E0) < MODEL_TOLERANCE


@pytest.mark.parametrize("tracer", ["n_gal", "intensity", "cross"])
def test_noise_matches_jax_model(expected, tracer):
    # as test_realspace.test_noise_matches_jax_model
    _, (P0, P2) = test_realspace.jax_model_multipoles(expected, tracer)
    E0, E2 = expected[f"noise_{tracer}_P0"], expected[f"noise_{tracer}_P2"]
    scale = E0 if np.any(E0) else expected[f"{tracer}_P0"]
    assert np.max(np.abs(P0 - E0) / scale) < MODEL_TOLERANCE
    assert np.max(np.abs(P2 - E2) / scale) < MODEL_TOLERANCE

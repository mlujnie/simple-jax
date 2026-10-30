"""SIMPLE's power spectrum model (pk_3d_model.py) on fixed inputs against the
stored references.

validation/references/pk_model_<setup>.h5 (made by python -m
validation.make_model_reference) holds, for each setup in
make_model_reference.SETUPS and each tracer, the signal and noise monopole
and quadrupole of get_models(), its k bins and mode counts, and its P_shot
and S_bar. The setups are configs 1, 2 and 3 (all three selections) and
config 3 with top-hat spectral smoothing, the sky-subtracted intensity and
cross, and all galaxies in the galaxy map but detected ones in the intensity.
Nothing is random, so the model must reproduce them to rounding error.

The window convolution (convolve_window) runs in float32, since make_map
makes float32 pmesh fields, so every multipole carries about 1e-7 of float32
rounding. With a float64 convolution, SIMPLE's multipoles move by at most
7.0e-7 of |signal P0| + |noise P0| in a bin (sky-subtracted intensity of
sky_subtracted_tophat; SIMPLE 19f81ce). So the multipoles are compared to
MULTIPOLE_RTOL = 1e-5 of that scale in each bin, a margin of about 14, and
relative to it because the quadrupoles and the noise can be 0 or cross zero.
k, P_shot and S_bar are float64 and compared to RTOL = 1e-10; the mode counts
exactly.
"""
import h5py
import numpy as np
import pytest

from validation.make_model_reference import (SETUPS, model_config, model_reference_file,
                                             run_model)

pytestmark = pytest.mark.fast

RTOL = 1e-10
MULTIPOLE_RTOL = 1e-5
MULTIPOLES = ["signal_P0", "signal_P2", "noise_P0", "noise_P2"]


def load_model_reference(setup):
    """The stored outputs of a setup: {tracer: {key: array}}, and the file's attributes."""
    with h5py.File(model_reference_file(setup), "r") as f:
        stored = {tracer: {key: f[tracer][key][()] for key in f[tracer]} for tracer in f}
        return stored, dict(f.attrs)


@pytest.mark.parametrize("setup", SETUPS)
def test_model_matches_reference(setup):
    pytest.importorskip("simple.pk_3d_model")  # skips the test if SIMPLE is not installed
    stored, _ = load_model_reference(setup)
    results = run_model(model_config(setup))
    assert sorted(results) == sorted(stored)
    for tracer, expected in stored.items():
        assert sorted(results[tracer]) == sorted(expected)
        scale = np.abs(expected["signal_P0"]) + np.abs(expected["noise_P0"])
        np.testing.assert_array_equal(results[tracer]["n_modes"], expected["n_modes"])
        for key in ["k", "P_shot", "S_bar"]:
            np.testing.assert_allclose(results[tracer][key], expected[key], rtol=RTOL,
                                       atol=0, err_msg=f"{tracer} {key}")
        for key in MULTIPOLES:
            assert np.all(np.abs(results[tracer][key] - expected[key]) <= MULTIPOLE_RTOL * scale), \
                f"{tracer} {key}"


@pytest.mark.parametrize("setup", SETUPS)
def test_reference_is_complete(setup):
    # Checks of the stored file that do not need SIMPLE: one group per tracer
    # in the setup's run_pk, finite multipoles, and the code versions
    stored, attrs = load_model_reference(setup)
    run_pk = model_config(setup)["run_pk"]
    assert sorted(stored) == sorted(tracer for tracer, on in run_pk.items() if on)
    for values in stored.values():
        assert all(np.all(np.isfinite(values[key])) for key in MULTIPOLES)
    for key in ["simple_commit", "simple_jax_commit"]:
        assert attrs[key] != "unknown" and not attrs[key].endswith("dirty"), key

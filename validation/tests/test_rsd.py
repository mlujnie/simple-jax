"""The redshift-space config rsd_full: config 3 (realspace_paper_small_all)
with RSD.

There is no expectation for P(k) in redshift space here, so this is a
regression test: the ensemble of the tested code (seeds.TEST, or seeds.RERUN
if that fails) is compared with the stored reference ensemble of the current
SIMPLE (references/rsd_full.h5, seeds.REFERENCE), with the two-sample forms
of Hotelling's T^2, the per-bin and the amplitude test (validation/stats.py).
The amplitude test is the most sensitive of the three to an error in the
RSD displacement. With the displacement scaled by 1.05, it fails with both
seed lists for n_gal P2 and cross P2 (with seeds.TEST alone also for
intensity P0, with seeds.RERUN alone for n_gal P0), and the other two tests
fail for none; scaled by 1.1, Hotelling's and the amplitude test fail for
all six multipoles with both lists. As in
test_realspace.py, only the bins below half the Nyquist frequency are tested
(18 bins): with 50 + 50 realizations Hotelling's test needs fewer bins than
realizations.

The rerun with seeds.RERUN is not independent of the first try: both seed
lists are compared with the same reference ensemble, so with 50 + 50
realizations their differences from it are correlated with rho = 0.5. A
correct code then fails one p-value with both lists 1.6e-4 of the time
instead of 7e-6 (for a 3 sigma threshold), so at most about 0.3% of runs
over all 18 p-values of this file.

The power spectra are compared as run() returns them, divided by the mean
intensity and density and with their noise, since both ensembles come from
the same config.
"""
import numpy as np
import pytest

from validation import stats
from validation.configs import load_config
from validation.ensemble import load_reference

CONFIG = "rsd_full"


@pytest.mark.statistical
@pytest.mark.parametrize("tracer", ["n_gal", "intensity", "cross"])
@pytest.mark.parametrize("multipole", [0, 2])
def test_multipole_vs_reference(check, tracer, multipole):
    reference = load_reference(CONFIG)
    key = f"{tracer}_P{multipole}"
    # the bins below half the Nyquist frequency, pi n / L / 2
    n, L = load_config(CONFIG)["N_mesh"][0], reference["box_size"][0][0]
    low_k = reference["k"][0] < np.pi * n / L / 2

    def test(ens):
        X, Y = ens[key][:, low_k], reference[key][:, low_k]
        return {"Hotelling": stats.hotelling(X, Y)[1], "per bin": stats.per_bin(X, Y)[1],
                "amplitude": stats.amplitude(X, Y)[2]}
    check(CONFIG, test)

"""The HTML diagnostics report (validation/report.py): a pytest run with the
plugin lists every test with its outcome and description, and the statistical
section shows the p-values and plots of the recorded checks."""
import os
import subprocess
import sys

import numpy as np
import pytest

from validation import report, seeds, stats
from validation.backends import REPOSITORY_DIR
from validation.ensemble import load_reference


@pytest.mark.fast
def test_report_lists_every_test(tmp_path):
    # a pytest run of two small test files with the plugin writes a page
    # with each of their tests, its outcome and its description
    path = tmp_path / "report.html"
    files = ["validation/tests/test_stats.py", "validation/tests/test_seed_lists.py"]
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "validation.report",
                             "--html-report", str(path), "-p", "no:cacheprovider"] + files,
                            cwd=REPOSITORY_DIR, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    page = path.read_text()
    assert "pipeline / generator</td><td>reference / cpp" in page
    assert "--html-report" in page  # the command
    for name in ["test_p_values_are_uniform_for_a_correct_code", "test_seed_lists_are_disjoint"]:
        assert name in page
    # every test passed: the summary and one row per test say so
    passed = int(result.stdout.split(" passed")[0].split()[-1])
    assert f'<span class="passed">passed</span>: {passed}</p>' in page
    assert page.count('<span class="passed">passed</span>') == passed + 1
    # a description from a comment, and one from the test's name
    assert "42 and 501 share a mode seed, so the check would catch them" in page
    assert "seed lists are disjoint" in page


# A test file for test_report_records_checks: its own `check` and `expected`
# fixtures, in place of those of conftest.py and test_realspace.py. Each check
# gives p_values the first 20 realizations of the config's stored reference,
# then the other 30, as conftest's check gives seeds.TEST and then seeds.RERUN.
# The check of test_rsd names its seed lists, as conftest's does
# (check.seed_lists); the check of test_realspace names none.
RECORDED_TESTS = """
import pytest
from validation.ensemble import load_reference
from validation.tests.test_realspace import compute_expected


@pytest.fixture
def check(request):
    def check(config_name, p_values):
        reference = load_reference(config_name)
        first = p_values({key: value[:20] for key, value in reference.items()})
        again = p_values({key: value[20:] for key, value in reference.items()})
        assert first and again  # the recorder passes the p-values on
    if request.node.name == "test_rsd":
        check.seed_lists = ([7, 8, 9, 11], [20, 21])
    return check


@pytest.fixture
def expected():
    return compute_expected("single_redshift")


def test_realspace(check, expected):
    check(expected["config"], lambda ens: {"Hotelling": len(ens["k"]) / 100})


def test_rsd(check):
    check("rsd_full", lambda ens: {"per bin": len(ens["k"]) / 10000})
"""


@pytest.mark.fast
def test_report_records_checks(tmp_path):
    # the plugin hands a test's check a recorder: the page has the p-values of
    # both ensembles, in the columns of the first and the second seed list, and the
    # plots of the first ensemble against the expectation or the reference
    pytest.importorskip("matplotlib")
    (tmp_path / "test_recorded.py").write_text(RECORDED_TESTS)
    # and a test file skipped as a whole, as test_lognormal_field.py is without jax
    (tmp_path / "test_skipped_file.py").write_text("import pytest\npytest.importorskip('no_such_module')\n")
    path = tmp_path / "report.html"
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "validation.report",
                             "--html-report", str(path), "-p", "no:cacheprovider", "test_recorded.py", "test_skipped_file.py"],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    page = path.read_text()
    assert '<td>Hotelling <span class="">0.2</span></td><td>Hotelling <span class="">0.3</span></td>' in page
    # the check of test_realspace names no seed lists, so the page claims none for
    # its config; the recorder reads those that the check of test_rsd names
    assert "<th>p-values, the first seed list</th><th>p-values, the second seed list</th>" in page
    assert "<th>p-values, 7-9, 11</th><th>p-values, 20-21</th>" in page
    assert "seed lists</td><td>7-9, 11, then 20-21 (used only" in page and "1-50" not in page
    assert '<td>per bin <span class="low">0.002</span></td><td>per bin <span class="">0.003</span></td>' in page
    assert page.count("<img ") == 1 + 3 + 1 + 3  # p-value histogram, 3 tracers each, slices of single_redshift
    assert "the expected Poisson and pixel noise subtracted" in page  # single_redshift vs the expectation
    assert "No expectation: compared with the stored reference ensemble" in page  # rsd_full
    # the skipped file has one row with the reason, so the counts are pytest's
    assert "(the whole file)</td><td><span class=\"skipped\">skipped</span>" in page
    assert "could not import &#x27;no_such_module&#x27;" in page
    assert '<span class="passed">passed</span>: 2, <span class="skipped">skipped</span>: 1</p>' in page


@pytest.mark.fast
@pytest.mark.parametrize("pipeline, text", [
    ("jit", "compiled: jax.jit(IntensityMock.simulate), one seed per call"),
    ("batch", "compiled: IntensityMock.run_batch, 5 seeds per call")])  # backends.PER_CALL = 5
def test_run_names_compiled_pipeline(pipeline, text):
    # the run's setup says which compiled function made the mocks
    class Config:
        option = type("Options", (), {"pipeline": pipeline, "generator": "jax"})
        invocation_params = type("Params", (), {"args": ("--pipeline", pipeline)})
    assert dict(report.run_info(Config()))["pipeline / generator"] == f"{pipeline} / jax ({text})"


@pytest.mark.fast
def test_describe():
    def test_with_docstring():
        """First sentence. Second sentence."""

    def test_with_comment():
        x = 1
        # Not this one.
        return x

    @pytest.mark.parametrize("a", [1])
    def test_commented(a):
        # The comment above the first line, e.g. this one. Not the
        # second sentence.
        return a
    def test_decorated_first_line():
        # Above a decorated first statement.
        @pytest.mark.skip
        def inner():
            pass
        return inner
    assert report.describe(test_decorated_first_line) == "Above a decorated first statement."
    assert report.describe(test_with_docstring) == "First sentence."
    assert report.describe(test_with_comment) == "with comment"
    assert report.describe(test_commented) == "The comment above the first line, e.g. this one."


@pytest.mark.fast
def test_comparison_plots_mean_and_t():
    # the plotted mean, its error and the deviation t are those the tests use
    plt = pytest.importorskip("matplotlib.pyplot")
    rng = np.random.default_rng(1)
    X, mu, k = rng.normal(1.0, 0.1, (50, 5)), np.ones(5), np.linspace(0.1, 0.5, 5)
    figure, axes = plt.subplots(2)
    report.comparison(axes, k, X, mu, scale=k)
    mean_line = axes[0].containers[0].lines[0]
    np.testing.assert_allclose(mean_line.get_ydata(), k * X.mean(axis=0))
    np.testing.assert_allclose(axes[0].lines[-1].get_ydata(), k * mu)
    np.testing.assert_allclose(axes[1].lines[0].get_ydata(), stats.per_bin(X, mu)[0])
    # the dotted threshold of the per-bin test, for all 5 bins, or for the 2 tested ones
    assert axes[1].lines[-1].get_ydata()[0] == pytest.approx(stats.per_bin_threshold(5, 49))
    report.comparison(axes, k, X, mu, n_tested=2)
    assert axes[1].lines[-1].get_ydata()[0] == pytest.approx(stats.per_bin_threshold(2, 49))
    plt.close(figure)


@pytest.mark.fast
def test_statistical_section(tmp_path):
    # The statistical part of the page from recorded checks: a real-space
    # config against its expectation (the stored reference ensemble as the
    # run, with counts and intensities per slice drawn around their expected
    # values) and rsd_full against its reference (its first 25 realizations
    # as the run).
    pytest.importorskip("matplotlib")
    from validation.tests import test_realspace
    recorder = report.Recorder(str(tmp_path / "report.html"))
    expected = test_realspace.compute_expected("realspace_unsmoothed")
    ens = load_reference("realspace_unsmoothed")
    V_slice = np.prod(ens["box_size"][0]) / 64
    rng = np.random.default_rng(1)
    ens["n_gal_per_slice"] = rng.poisson(expected["n_bar"] * V_slice, (50, 64))
    ens["intensity_per_slice"] = expected["I_per_slice"] * rng.normal(1, 1e-3, (50, 64))
    rsd = {key: value[:25] for key, value in load_reference("rsd_full").items()}
    recorder.ensembles = {"realspace_unsmoothed": ens, "rsd_full": rsd}
    # no recorder.expected: the report computes it, as for a run of test_galaxy_count alone
    p = test_realspace.p_values(test_realspace.n_gal_signal(ens, expected)[0], expected["n_gal_P0"],
                                expected["low_k"], amplitude=True)
    recorder.checks = [{"nodeid": "test_realspace.py::test_multipole[0-n_gal-realspace_unsmoothed]",
                        "config": "realspace_unsmoothed", "p": [p], "seeds": (seeds.TEST, seeds.RERUN)},
                       {"nodeid": "test_rsd.py::test_multipole_vs_reference[0-n_gal]",
                        "config": "rsd_full", "p": [{"Hotelling": 1e-4}, {"Hotelling": 0.5}],
                        # the full tier's seed lists (test_paper.py), which are not 1-50 and 51-100
                        "seeds": (seeds.FULL, seeds.FULL_RERUN)}]
    for check in recorder.checks:
        recorder.tests[check["nodeid"]] = {"file": check["nodeid"].split("::")[0], "outcome": "passed",
                                           "name": check["nodeid"].split("::")[1], "message": "",
                                           "duration": 1.0, "description": "a test"}
        recorder.modules[check["nodeid"].split("::")[0]] = "a module"

    class Config:
        option = None
        invocation_params = type("Params", (), {"args": ()})
    report.write_report(recorder, Config())
    page = (tmp_path / "report.html").read_text()
    # p-value histogram, 3 tracers of each config, and the per-slice plot
    assert page.count("<img ") == 1 + 3 + 3 + 1
    assert f"Hotelling <span class=\"\">{p['Hotelling']:.3g}</span>" in page
    assert 'Hotelling <span class="low">0.0001</span>' in page  # below ALPHA, in red
    # each config's columns and caption name the seed lists of its own checks,
    # and the run's "seed lists" row names both pairs
    assert "<th>p-values, seeds.TEST = 1-50</th><th>p-values, seeds.RERUN = 51-100</th>" in page
    assert ("<th>p-values, seeds.FULL = 653-658, 660-753</th>"
            "<th>p-values, seeds.FULL_RERUN = 754-853</th>") in page
    assert "rsd_full, 25 realizations (seeds.FULL = 653-658, 660-753)" in page
    assert ("seed lists</td><td>seeds.TEST = 1-50, then seeds.RERUN = 51-100 (used only where a check fails "
            "with the first); seeds.FULL = 653-658, 660-753, then seeds.FULL_RERUN = 754-853") in page
    assert "validation/configs/rsd_full.yaml" in page
    assert "realspace_unsmoothed.h5, with the config's mask" in page  # against the expectation


@pytest.mark.fast
def test_seed_lists_named():
    # the report names the seed lists that the checks used: those of
    # conftest.py's check and of test_paper.py's, which differ
    assert report.seed_text(seeds.TEST) == "seeds.TEST = 1-50"
    assert report.seed_text(seeds.FULL) == "seeds.FULL = 653-658, 660-753"  # without 659
    assert report.seed_text([3, 4, 5, 9, 11, 12]) == "3-5, 9, 11-12"       # no name in seeds.py
    assert report.seed_lists_text([]) == "none (no statistical check ran)"
    assert report.seed_lists_text([{"seeds": None}]) == "not recorded"
    # each `check` fixture of the tests takes its two ensembles from the one
    # pair it names for the report (read from the source: test_jitted.py and
    # test_non_cubic.py need JAX to import, test_paper.py's ensembles hours)
    tests = os.path.dirname(__file__)
    for name, pair in [("conftest.py", "(seeds.TEST, seeds.RERUN)"), ("test_jitted.py", "(seeds.TEST, seeds.RERUN)"),
                       ("test_non_cubic.py", "(seeds.TEST, seeds.RERUN)"),
                       ("test_paper.py", "(seeds.FULL, seeds.FULL_RERUN)")]:
        with open(os.path.join(tests, name)) as f:
            fixture = f.read().split("def check(", 1)[1].split("    return check\n")[0]
        assert f"    seed_lists = {pair}" in fixture and "    check.seed_lists = seed_lists\n" in fixture, name
        assert "seed_lists[0]))" in fixture and "seed_lists[1]))" in fixture, name
        # and names no other list of seeds.py after that pair
        assert fixture.split("    seed_lists = ")[1].count("seeds.") == 2, name

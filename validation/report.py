"""HTML diagnostics report of a validation run, as a pytest plugin:

    pytest -m "fast or statistical" -p validation.report --html-report report.html

runs the tests as usual and then writes one self-contained HTML page with

* the run: date, command, pipeline and generator, seed lists, and the code
  with its commits (simple-jax, SIMPLE and lognormal_galaxies);
* every test that ran, with its outcome and a few words on what it checks
  (the first sentence of its docstring, or of the comment above its first
  line), grouped by test file;
* for each config of the statistical tests: its setup (the config file), how
  the expectation was computed, the p-values of each check with its first
  seed list (and with its second where it was needed; seeds.TEST and
  seeds.RERUN, or seeds.FULL and seeds.FULL_RERUN for the full tier), and plots of the
  ensemble mean against the expectation or the stored reference ensemble:
  the monopole and quadrupole of every tracer, and for the real-space configs
  the galaxies and the mean intensity per slice along the line of sight;
* a histogram of all p-values, which is flat for a correct code.

Nothing is computed twice: the plugin hands each statistical test a `check`
(tests/conftest.py) that records the ensembles and p-values the test uses.
The plots need matplotlib.
"""
import ast
import base64
import datetime
import html
import inspect
import io
import os
import platform
import re
import shlex
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from validation import backends, seeds, stats
from validation.backends import REPOSITORY_DIR, intensity_unit
from validation.configs import VALIDATION_DIR, load_config
from validation.ensemble import load_reference
from validation.make_reference import git_commit

TRACERS = ["n_gal", "intensity", "cross"]
MEASURED, EXPECTED, NOISE = "#2a78d6", "#eb6834", "#777777"  # plot colours


def pytest_addoption(parser):
    parser.addoption("--html-report", default=None, metavar="PATH",
                     help="write an HTML diagnostics report of this run to PATH")


def pytest_configure(config):
    path = config.getoption("--html-report")
    if path:
        config.pluginmanager.register(Recorder(path), "html-report-recorder")


class Recorder:
    """Records the tests of one pytest session and writes the report at its end."""

    def __init__(self, path):
        self.path = path
        self.tests = {}      # nodeid: {file, name, description, outcome, message, duration}
        self.modules = {}    # test file: the first paragraph of its docstring
        self.checks = []     # one entry per call of check: {nodeid, config, p: [p-values per seed list]}
        self.ensembles = {}  # config name: its ensemble of the first seed list
        self.expected = {}   # config name: its expectation (test_realspace.compute_expected)

    def pytest_collectreport(self, report):
        # a test file skipped as a whole (a module-level importorskip) has no
        # tests to list, so it gets one row
        if report.skipped and report.nodeid.endswith(".py"):
            self.modules[report.nodeid] = ""
            self.tests[report.nodeid] = {"file": report.nodeid, "name": "(the whole file)",
                                         "outcome": "skipped", "message": short_message(report),
                                         "duration": 0.0, "description": "skipped at collection"}

    def pytest_collection_finish(self, session):
        for item in session.items:  # the tests that will run, after -m and -k
            file = item.nodeid.split("::")[0]
            self.modules[file] = first_paragraph(item.module.__doc__)
            self.tests[item.nodeid] = {"file": file, "name": item.name, "outcome": "not run",
                                       "message": "", "duration": 0.0,
                                       "description": describe(item.function)}

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(self, item):
        # pytest calls the test with item.funcargs, so a statistical test gets
        # the recording check below instead of the one of conftest.py
        if "check" in item.funcargs:
            item.funcargs["check"] = self.recording_check(item.nodeid, item.funcargs["check"])
        if "expected" in item.funcargs:
            self.expected[item.funcargs["expected"]["config"]] = item.funcargs["expected"]
        yield

    def recording_check(self, nodeid, check):
        """check(config_name, p_values) of conftest.py, which also records the
        ensembles it is given (the first seed list, then the second if
        needed), their p-values, and the two seed lists if the check names
        them (check.seed_lists, as those of conftest.py and test_paper.py do)."""
        def recorded_check(config_name, p_values):
            record = {"nodeid": nodeid, "config": config_name, "p": [],
                      "seeds": getattr(check, "seed_lists", None)}
            self.checks.append(record)

            def recorded_p_values(ens):
                self.ensembles.setdefault(config_name, ens)
                record["p"].append(p_values(ens))
                return record["p"][-1]
            check(config_name, recorded_p_values)
        return recorded_check

    def pytest_runtest_logreport(self, report):
        # the outcome of the test itself, or of its setup or teardown if that
        # did not pass (a skip or an error)
        # (a failure is kept, though, if the teardown fails too)
        test = self.tests.get(report.nodeid)
        if test is None or not (report.when == "call" or not report.passed) or test["outcome"] == "failed":
            return
        outcome = report.outcome
        if hasattr(report, "wasxfail"):
            outcome = "xfailed" if report.skipped else "xpassed"
        elif report.failed and report.when != "call":
            outcome = "error"
        test.update(outcome=outcome, duration=test["duration"] + report.duration,
                    message=short_message(report))

    def pytest_sessionfinish(self, session):
        write_report(self, session.config)
        print(f"\nHTML diagnostics report: {os.path.abspath(self.path)}")


def first_paragraph(text):
    return " ".join((text or "").strip().split("\n\n")[0].split())


def first_sentence(text):
    """Up to the first full stop that is followed by a capital letter."""
    text = " ".join(text.split())
    end = re.search(r"\. (?=[A-Z])", text)
    return text[:end.start() + 1] if end else text


def describe(function):
    """A few words on what a test checks: the first sentence of its
    docstring, or of the comment block just above its first line, or else
    its name."""
    text = inspect.getdoc(function)
    if not text:
        lines = inspect.getsourcelines(function)[0]
        statement = ast.parse(textwrap.dedent("".join(lines))).body[0].body[0]
        # the first line of the first statement, or of its decorators
        first = min([statement.lineno] + [d.lineno for d in getattr(statement, "decorator_list", [])]) - 1
        comment = []
        while first > 0 and lines[first - 1].strip().startswith("#"):
            first -= 1
            comment.insert(0, lines[first].strip().lstrip("#"))
        text = " ".join(comment)
    return first_sentence(text) if text else function.__name__[5:].replace("_", " ")


def short_message(report):
    """The reason of a skip or xfail, or the error message of a failure."""
    if hasattr(report, "wasxfail"):
        return report.wasxfail
    if report.skipped and isinstance(report.longrepr, tuple):
        return report.longrepr[2]
    crash = getattr(report.longrepr, "reprcrash", None)
    return crash.message if crash else ""


# ---------------------------------------------------------------------------
# the code that ran

def commit(folder):
    """make_reference.git_commit of a folder that is the top of a git
    checkout, or "unknown" (e.g. for a package installed in site-packages,
    which may lie inside another checkout)."""
    top = subprocess.run(["git", "-C", folder, "rev-parse", "--show-toplevel"],
                         capture_output=True, text=True).stdout.strip() if os.path.isdir(folder) else ""
    return git_commit(folder) if top and os.path.samefile(top, folder) else "unknown"


def simple_folders():
    """The folders of SIMPLE and of lognormal_galaxies (from SIMPLE's
    config.py), found in this Python or else in SIMPLE_PYTHON; None if neither
    has SIMPLE."""
    script = ("import os, simple, simple.config; print(os.path.dirname(os.path.dirname(simple.__file__)));"
              " print(simple.config.Config().lognormal_galaxies_path)")
    for python in [sys.executable, os.environ.get("SIMPLE_PYTHON")]:
        if python:
            result = subprocess.run([python, "-c", script], capture_output=True, text=True)
            if result.returncode == 0:
                return python, *result.stdout.split("\n")[:2]
    return None


def pipeline_generator(options):
    """The run's pipeline and generator, and for a compiled pipeline the
    function that made the mocks, e.g. "batch / jax (compiled: ...)"."""
    pipeline = getattr(options, "pipeline", "?")
    text = f"{pipeline} / {getattr(options, 'generator', '?')}"
    if pipeline in backends.COMPILED:
        text += " (compiled: " + backends.COMPILED[pipeline].format(backends.PER_CALL) + ")"
    return text


def seed_text(seed_list):
    """A seed list as its name in validation/seeds.py, if it has one, and its
    ranges, e.g. "seeds.FULL = 653-658, 660-753"."""
    seed_list = list(seed_list)
    ranges, start = [], 0
    for i in range(1, len(seed_list) + 1):
        if i == len(seed_list) or seed_list[i] != seed_list[i - 1] + 1:  # the range ends at i - 1
            first, last = seed_list[start], seed_list[i - 1]
            ranges.append(str(first) if first == last else f"{first}-{last}")
            start = i
    names = [name for name, value in vars(seeds).items() if name.isupper() and value == seed_list]
    return (f"seeds.{names[0]} = " if names else "") + ", ".join(ranges)


def seed_lists_text(checks):
    """The pairs of seed lists that the recorded checks used, one per line of text."""
    pairs = []
    for check in checks:
        if check.get("seeds") is not None and check["seeds"] not in pairs:
            pairs.append(check["seeds"])
    if not pairs:
        return "not recorded" if checks else "none (no statistical check ran)"
    return "; ".join(f"{seed_text(first)}, then {seed_text(again)} (used only where a check fails with the first)"
                     for first, again in pairs)


def run_info(config, checks=()):
    """The run's setup as (name, value) rows. checks: the recorded checks
    (Recorder.checks), for the seed lists they used."""
    options = config.option
    rows = [("date (UTC)", datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M")),
            ("command", "pytest " + " ".join(shlex.quote(arg) for arg in config.invocation_params.args)),
            ("pipeline / generator", pipeline_generator(options)),
            ("seed lists", seed_lists_text(checks)),
            ("simple-jax", f"{REPOSITORY_DIR} at {commit(REPOSITORY_DIR)}")]
    folders = simple_folders()
    if folders:
        python, simple_dir, lognormal_dir = folders
        rows += [("SIMPLE", f"{simple_dir} at {commit(simple_dir)} (Python {python})"),
                 ("lognormal_galaxies", f"{lognormal_dir} at {commit(lognormal_dir)}")]
    else:
        rows.append(("SIMPLE", "not installed in this Python, and SIMPLE_PYTHON not set"))
    for name in ["SIMPLE_PYTHON", "SIMPLE_JAX_PYTHON"]:
        if os.environ.get(name):
            rows.append((name, os.environ[name]))
    versions = f"Python {platform.python_version()}, numpy {np.__version__}"
    try:
        import jax
        versions += f", jax {jax.__version__}"
    except ImportError:
        pass
    return rows + [("versions", versions)]


# ---------------------------------------------------------------------------
# plots

def image(figure):
    """The figure as an <img> with the PNG inside, so the page needs no other file."""
    import matplotlib.pyplot as plt
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=80, bbox_inches="tight")
    plt.close(figure)
    return '<img src="data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode() + '">'


def comparison(axes, x, X, reference, scale=1.0, noise=None, n_tested=None):
    """Plot an ensemble X (realizations x bins: its mean and the error of the
    mean) against the reference, the expected mean (one value per bin) or a
    reference ensemble (its mean and the error of its mean), all times scale,
    on axes[0]. On axes[1], the deviation t of each bin in units of its
    error (stats.per_bin), with the per-bin test's threshold for n_tested
    bins (default: all bins)."""
    reference = np.asarray(reference)
    axes[0].errorbar(x, scale * X.mean(axis=0), scale * X.std(axis=0, ddof=1) / np.sqrt(len(X)),
                     fmt="o", ms=3, color=MEASURED, label=f"this run, mean of {len(X)}")
    if reference.ndim == 1:
        axes[0].plot(x, scale * reference, color=EXPECTED, label="expected")
    else:
        mean, error = reference.mean(axis=0), reference.std(axis=0, ddof=1) / np.sqrt(len(reference))
        axes[0].fill_between(x, scale * (mean - error), scale * (mean + error), color=EXPECTED, alpha=0.3)
        axes[0].plot(x, scale * mean, color=EXPECTED, label=f"reference, mean of {len(reference)}")
    if noise is not None:
        axes[0].plot(x, scale * noise, "--", color=NOISE, label="expected noise (subtracted)")
    t, m = stats.per_bin(X, reference)[0], stats.difference(X, reference)[2]
    axes[1].plot(x, t, "o", ms=3, color=MEASURED)
    threshold = stats.per_bin_threshold(n_tested or len(x), m)
    for y in (-threshold, 0, threshold):
        axes[1].axhline(y, color=NOISE, lw=0.8, ls="-" if y == 0 else ":")
    axes[1].set_ylabel("t")
    axes[0].legend(fontsize=8)


def nyquist_lines(ax, k_N, labels):
    """Vertical lines at k_N, k_N/2 and k_N/3, labelled if labels is True."""
    for m in [1, 2, 3]:
        ax.axvline(k_N / m, color=NOISE, lw=0.5, alpha=0.6)
        if labels:
            ax.text(k_N / m, 1.0, "$k_N$" if m == 1 else f"$k_N/{m}$", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8)


def figure_with_residuals(columns):
    """A figure with `columns` panels, each with a residual panel below it."""
    import matplotlib.pyplot as plt
    return plt.subplots(2, columns, figsize=(5.5 * columns, 4.6), sharex="col", squeeze=False,
                        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})


def multipole_figure(title, X, reference, k, k_N, y_unit, noise=None):
    """k P_0 and k P_2 (X[0], X[1]: realizations x bins) against the
    reference (reference[0], reference[1]), with the Nyquist lines and the
    bins above k_N/2, which the tests leave out, shaded."""
    figure, axes = figure_with_residuals(2)
    for column, multipole in enumerate([0, 2]):
        ax = axes[:, column]
        # the multipole tests use the bins below k_N/2
        comparison(ax, k, X[column], reference[column], scale=k, noise=noise if multipole == 0 else None,
                   n_tested=np.sum(k < k_N / 2))
        for a in ax:
            a.axvspan(k_N / 2, k[-1] * 1.05, color=NOISE, alpha=0.12, lw=0)
            nyquist_lines(a, k_N, labels=a is ax[0])
        ax[0].set_ylabel(f"$k\\,P_{multipole}(k)$ [{y_unit}]")
        ax[0].set_title(f"{title} P{multipole}", fontsize=10, pad=14)
        ax[1].set_xlabel("k [h/Mpc]  (shaded: k > k_N/2, not tested)")
    return image(figure)


def slice_figure(config_name, ens, expected):
    """The galaxies of the galaxy map and the mean intensity in each slice
    along the line of sight against their expectations, as the tests
    test_galaxies_per_slice and test_mean_intensity_per_slice compare them."""
    L = ens["box_size"][0][0]
    n = len(expected["n_bar"])
    x = (np.arange(n) + 0.5) * L / n  # slice centres along the line of sight
    figure, axes = figure_with_residuals(2)
    comparison(axes[:, 0], x, ens["n_gal_per_slice"], expected["n_bar"] * np.prod(ens["box_size"][0]) / n)
    comparison(axes[:, 1], x, ens["intensity_per_slice"], expected["I_per_slice"])
    axes[0, 0].set_ylabel("galaxies in the galaxy map per slice")
    axes[0, 1].set_ylabel("mean intensity of the slice [I]")
    for ax in axes[1]:
        ax.set_xlabel("slice centre along the line of sight [Mpc/h]")
    axes[0, 0].set_title(f"{config_name}: galaxies per slice", fontsize=10)
    axes[0, 1].set_title(f"{config_name}: mean intensity per slice", fontsize=10)
    return image(figure)


def p_value_histogram(checks):
    """Histogram of all p-values with the first seed list, against the flat one of a correct code."""
    import matplotlib.pyplot as plt
    p = [value for check in checks if check["p"] for value in check["p"][0].values()]
    figure, ax = plt.subplots(figsize=(6, 3))
    ax.hist(p, bins=20, range=(0, 1), color=MEASURED, rwidth=0.9, label=f"{len(p)} p-values")
    ax.axhline(len(p) / 20, color=EXPECTED, label="expected for a correct code")
    ax.set_xlabel("p-value (first seed list)")
    ax.set_ylabel("number per bin of 0.05")
    ax.legend(fontsize=8)
    return image(figure)


# ---------------------------------------------------------------------------
# the page

REALSPACE_TEXT = """Compared with the expectation of tests/test_realspace.py (compute_expected; its
module docstring has the derivation and the references): the grid-lognormal P(k) on the config's
grid (validation/expectation.py), from the P_G table that lognormal_galaxies made, stored in
validation/references/{config}.h5, with the config's mask, the mean intensity and galaxy density of
each slice (validation/intensity.py) and the smoothing, binned as SIMPLE bins. The measured multipoles
are shown with the expected Poisson and pixel noise subtracted, as the tests compare them (n_gal: the
Poisson noise of each realization's galaxy counts per slice). Errors are those of the ensemble mean.
The intensity unit I is {I}; the slices are counted from the near side of the box."""

REFERENCE_TEXT = """No expectation: compared with the stored reference ensemble
validation/references/{config}.h5 (seeds.REFERENCE, made with the code and commits in
validation/references/CHANGELOG.md), with the two-sample tests. The power spectra are those of the maps
divided by their mean, with their noise, as backends.run returns them. Errors are those of the means."""

CSS = """body { font-family: sans-serif; max-width: 1150px; margin: 0 auto; padding: 0 16px;
  background: #ffffff; color: #1a1a19; }
table { border-collapse: collapse; margin: 8px 0; font-size: 13px; }
td, th { border: 1px solid #ccc; padding: 3px 6px; text-align: left; vertical-align: top; }
.passed, .xfailed { color: #006e00; } .failed, .error, .xpassed { color: #c62a28; font-weight: bold; }
.skipped, .not { color: #777; } .low { color: #c62a28; font-weight: bold; }
img { max-width: 100%; } pre { background: #f4f4f2; padding: 8px; overflow-x: auto; font-size: 12px; }
p.note { color: #555; font-size: 14px; }"""


def table(header, rows):
    """An HTML table; the cells are HTML already."""
    head = "".join(f"<th>{h}</th>" for h in header) if any(header) else ""
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f"<table>{head and f'<tr>{head}</tr>'}{body}</table>"


def outcome_cell(outcome):
    return f'<span class="{outcome.split()[0]}">{outcome}</span>'


def p_cell(p_values):
    return ", ".join(f'{name} <span class="{"low" if p < stats.ALPHA else ""}">{p:.3g}</span>'
                     for name, p in p_values.items())


def config_section(recorder, config_name, tests, run_line):
    """The setup, p-values and plots of one config."""
    ens = recorder.ensembles[config_name]
    with open(os.path.join(VALIDATION_DIR, "configs", config_name + ".yaml")) as f:
        config_text = f.read()
    rows = []
    # the seed lists of this config's checks, if they name them
    lists = [check["seeds"] for check in recorder.checks if check["config"] == config_name and check.get("seeds")]
    # one pair per config: the headers and the caption below name it for all the config's checks
    assert all(pair == lists[0] for pair in lists), f"the checks of {config_name} name different seed lists"
    first, again = [seed_text(s) for s in lists[0]] if lists else ["the first seed list", "the second seed list"]
    for check in recorder.checks:
        if check["config"] == config_name and check["p"]:
            rerun = p_cell(check["p"][1]) if len(check["p"]) > 1 else "not needed"
            rows.append([html.escape(check["nodeid"].split("::")[-1]), p_cell(check["p"][0]), rerun,
                         outcome_cell(tests[check["nodeid"]]["outcome"])])
    parts = [f'<h3 id="{config_name}">{config_name}</h3>',
             f"<details><summary>setup: validation/configs/{config_name}.yaml</summary>"
             f"<pre>{html.escape(config_text)}</pre></details>",
             table(["check", f"p-values, {first}", f"p-values, {again}", "outcome"], rows)]
    k, L, n = ens["k"][0], ens["box_size"][0][0], load_config(config_name)["N_mesh"][0]
    k_N = np.pi * n / L
    caption = (f"<p class='note'>{config_name}, {len(ens['k'])} realizations ({first}), "
               f"{run_line}. Lower panels: t = (mean - reference) / "
               "error per bin; dotted: the per-bin test's threshold, for the unshaded bins k < k_N/2 that the "
               "multipole tests use, and for all 64 slices. Vertical lines at k_N, k_N/2 and k_N/3.</p>")
    if config_name in recorder.expected:
        from validation.tests.test_realspace import SIGNALS
        expected = recorder.expected[config_name]
        units = {"n_gal": "(Mpc/h)^2", "intensity": "I^2 (Mpc/h)^2", "cross": "I (Mpc/h)^2"}
        I = intensity_unit(load_config(config_name)).to_string()
        text = REALSPACE_TEXT.format(config=config_name, I=I)
        parts.append(f"<p class='note'>{' '.join(text.split())}</p>")
        for tracer in TRACERS:
            parts.append(multipole_figure(f"{config_name}: {tracer}", SIGNALS[tracer](ens, expected),
                                          [expected[f"{tracer}_P0"], expected[f"{tracer}_P2"]], k, k_N,
                                          units[tracer], noise=expected[f"noise_{tracer}_P0"]))
        if "n_gal_per_slice" in ens and "intensity_per_slice" in ens:
            parts.append(slice_figure(config_name, ens, expected))
    else:
        reference = load_reference(config_name)
        parts.append(f"<p class='note'>{' '.join(REFERENCE_TEXT.format(config=config_name).split())}</p>")
        for tracer in TRACERS:
            if f"{tracer}_P0" in ens and f"{tracer}_P0" in reference:
                parts.append(multipole_figure(f"{config_name}: {tracer}",
                                              [ens[f"{tracer}_P{m}"] for m in (0, 2)],
                                              [reference[f"{tracer}_P{m}"] for m in (0, 2)], k, k_N,
                                              "(Mpc/h)^2, of the map divided by its mean"))
    return "\n".join(parts + [caption])


def write_report(recorder, config):
    if recorder.checks:
        import matplotlib
        matplotlib.use("Agg")  # plots without a display
    tests = recorder.tests
    info = run_info(config, recorder.checks)
    run_line = "; ".join(f"{name} {value}" for name, value in info
                         if name in ("pipeline / generator", "simple-jax", "SIMPLE", "lognormal_galaxies"))
    counts = {}
    for test in tests.values():
        counts[test["outcome"]] = counts.get(test["outcome"], 0) + 1
    bad = [(nodeid, test) for nodeid, test in tests.items() if test["outcome"] in ("failed", "error", "xpassed")]

    parts = ["<h1>Validation report</h1>", "<h2>Run</h2>",
             table(["", ""], [[name, html.escape(str(value))] for name, value in info]),
             "<h2>Summary</h2>",
             "<p>" + ", ".join(f"{outcome_cell(o)}: {n}" for o, n in sorted(counts.items())) + "</p>"]
    if bad:
        parts.append(table(["test", "outcome", "message"],
                           [[html.escape(nodeid), outcome_cell(t["outcome"]), html.escape(t["message"][:500])]
                            for nodeid, t in bad]))
    if recorder.checks:
        # a real-space config whose tests took no `expected` (only
        # test_galaxy_count) still gets its expectation for the plots
        from validation.tests import test_realspace
        for name in recorder.ensembles:
            if name in test_realspace.CONFIGS and name not in recorder.expected:
                recorder.expected[name] = test_realspace.compute_expected(name)
        parts += ["<h2>Statistical tests</h2>",
                  "<p class='note'>Each check fails if a p-value is below ALPHA = "
                  f"{stats.ALPHA:.5f} (two-sided 3 sigma) with its first seed list and again with its "
                  "second (\"seed lists\" above; tests/conftest.py, validation/stats.py). "
                  "p-values below ALPHA are in red. "
                  "Configs: " + ", ".join(f'<a href="#{c}">{c}</a>' for c in recorder.ensembles) + "</p>",
                  p_value_histogram(recorder.checks),
                  "<p class='note'>All p-values with the first seed list. They are flat for a correct code, but "
                  "not independent: the p-values of one config share its ensemble, and configs with "
                  "the same seeds share their galaxy catalogs (e.g. realspace_unsmoothed, "
                  "realspace_masked, single_redshift and realspace_brightness_temperature), so one "
                  "chance deviation shows up in several bars and the histogram scatters much more "
                  f"than for independent p-values. {run_line}.</p>"]
        parts += [config_section(recorder, name, tests, run_line) for name in recorder.ensembles]
    parts.append("<h2>All tests</h2>")
    for file, intro in recorder.modules.items():
        rows = [[html.escape(t["name"]), outcome_cell(t["outcome"]), f"{t['duration']:.1f}",
                 html.escape(t["description"]) + (f"<br><i>{html.escape(t['message'][:300])}</i>"
                                                   if t["message"] else "")]
                for t in tests.values() if t["file"] == file]
        parts += [f"<h3>{html.escape(file)}</h3>", f"<p class='note'>{html.escape(intro)}</p>",
                  table(["test", "outcome", "time [s]", "what it checks"], rows)]
    page = ("<!doctype html><html><head><meta charset='utf-8'><title>Validation report</title>"
            f"<style>{CSS}</style></head><body>" + "\n".join(parts) + "</body></html>")
    with open(recorder.path, "w") as f:
        f.write(page)

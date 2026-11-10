# Review guide

Every pull request to SIMPLE-JAX gets three checks before it is merged:

1. the fast tests in CI (`.github/workflows/tests.yml`),
2. an automated review by Claude (`.github/workflows/claude-review.yml`),
   which follows the instructions below,
3. a human review of the areas in the next table.

The automated review checks every area, including the ones the human
reviewer checks; it helps the human reviewer and does not replace them.

## While GitHub Actions is paused

The account's GitHub Actions minutes are used up until December 2026, so
both workflows run only when started by hand (2026-11-10), and a manual run
also fails until the minutes reset. Until they run on every pull request
again, checks 1 and 2 are done outside Actions:

1. **Fast tests, run by the author.** On the PR's head commit, run the
   steps of `.github/workflows/tests.yml` in an environment of each Python
   (SIMPLE need not be installed, as in CI), for example with uv, one
   environment per Python:

         uv venv --python 3.8 .venv38
         uv pip install --python .venv38 -e ".[validation]"
         .venv38/bin/python -m pytest -m fast     # numpy 1.x, no JAX
         uv venv --python 3.12 .venv312
         uv pip install --python .venv312 -e ".[validation]"
         .venv312/bin/python -m pytest -m fast    # with JAX

   In Python 3.12, also run the workflow's two other steps: import every `simple_jax` module, and
     install the library alone (`pip install .`, no extras) in its own
     environment and check, outside the repository, that it imports and
     that neither the validation nor pytest nor matplotlib is installed.

   Post the results as a comment on the PR: the commit, each Python's
   version and JAX version, whether SIMPLE was installed, the passed,
   skipped and failed counts, the run time and the machine. A failure is
   fixed before the PR is merged, as a red CI would be. If the stored
   references change, say so in the comment (the workflow's warning does
   not run).
2. **Review by an independent reviewer.** A reviewer who did not write the
   PR follows "Instructions for the automated reviewer" below and posts
   the summary on the PR. The reviewer checks that the posted test results
   are for the head commit; if later commits change only text (docs,
   comments, the PR description), the reviewer may accept the earlier run
   and says so on the PR.

To turn the workflows back on: in both workflow files, uncomment the
trigger lines under `on:` and delete the `# PAUSED until December 2026`
comment above it; delete this section; and in `CLAUDE.md` delete the
parenthesis at the end of the Python-versions rule and the last bullet of
"Pull requests".

## What the human reviewer checks

| Area | What to look at |
| --- | --- |
| Physics and maths | derivations, expectations, model choices |
| Test design | every planned test in `validation/TEST_PLAN.md` exists; thresholds, tolerances and seeds |
| Stored references | any change to `validation/references/` |
| Code readability | whether the code and its comments can be followed step by step |
| Review rules and CI | `REVIEW.md`, `CLAUDE.md`, `.github/` |
| Changes to SIMPLE | pull requests to [SIMPLE](https://github.com/mlujnie/simple) itself |

The automated reviewer checks these areas as well (changes to SIMPLE need
the same workflow in the SIMPLE repository). No human reviews the other
areas (correctness, citations, units, ported code, plots, numbers, JAX
numerics, plumbing, dependencies, public docs, speed), so for them the
automated review is the only check.

## Instructions for the automated reviewer

You review one pull request. You do not approve, merge, push or edit files.

Read the PR description, the diff, the files it touches and `CLAUDE.md`.
Then check the list below, and post:

* one inline comment per problem, on the line it concerns;
* one summary comment on the PR, in this order:
  1. if the PR changes anything in `validation/references/`, a first line
     **Stored references changed:** followed by the files;
  2. if the PR changes `REVIEW.md`, `CLAUDE.md` or `.github/`, a line
     **Review rules or CI changed:** followed by the files;
  3. the problems, most severe first, each with `file:line`;
  4. **Areas checked:** one line for each area in the checklist below,
     in both groups: no problems, problems found (see above), not touched
     by this PR, or could not check (and why);
  5. **For the human reviewer:** the physics, maths and test-design points
     they should look at, as a short list;
  6. **Not checked:** anything you could not verify, and why.

Say plainly when you are unsure. A finding you could not confirm is marked
as unconfirmed, not left out and not stated as fact.

### Sources to check the physics against

* the SIMPLE paper: [arXiv:2307.08475](https://arxiv.org/abs/2307.08475)
  ([ApJ 958 4](https://iopscience.iop.org/article/10.3847/1538-4357/acfef4));
* the SIMPLE code, especially `simple/pk_3d_model.py`:
  `git clone https://github.com/mlujnie/simple`;
* the lognormal_galaxies paper (Agrawal et al. 2017,
  [arXiv:1706.09195](https://arxiv.org/abs/1706.09195));
* this repository's README, the pages in `docs/`, docstrings and
  `validation/references/CHANGELOG.md`.

### When and how deep

Check an item only when the PR affects it: the PR changes the code, data or
text the item is about, or code that calls it or that it calls, or a test
about it fails. Report an area the PR does not affect as "not touched".
On request, a full review applies every item to the whole repository.

Each item is marked with how deep to check it:

* **(thorough)**: open the code and the sources and verify the item
  yourself; do not rely on the diff or the PR description alone.
* **(normal)**: read the diff and flag what is visibly wrong or missing.

### Checklist

#### Checked only by the automated review

* **Correctness**
  * (thorough) Bugs and edge cases, including wrong signs and integer
    division.
  * (thorough) Array shapes, axes and silent broadcasting.
  * (thorough) The Nyquist planes and off-by-one errors in k bins.
* **Citations**
  * (normal) The authors and year of each cited source.
  * (thorough) Open each cited source and check that the cited equation,
    section or page says what the code or text claims. Report each
    citation as verified, mismatched, or not opened.
* **Units and conventions**
  * (thorough) Follow each quantity through the changed code and write down
    its unit at each step: h/Mpc vs 1/Mpc, Mpc/h vs Mpc, FFT normalization,
    k_N = π N / L, luminosity and intensity units.
  * (normal) Flag unit conversions that have no comment.
* **Ported code and licences** (code translated from lognormal_galaxies,
  SIMPLE or another project)
  * (thorough) Compare it with the original line by line.
  * (normal) A comment names the original file and function.
  * (normal) The original's licence allows it (this repository is GPL-3.0).
* **Plots**
  * (normal) Axis labels with units.
  * (normal) Vertical lines at k_N, k_N/2 and k_N/3 (no other fractions)
    on P(k) comparisons.
  * (normal) A caption or nearby text with the full setup (see `CLAUDE.md`)
    and how the theory P(k) was computed. Not for the plots of the examples
    for users (`examples/`): they need only clear axis labels with units, a
    clear legend and the k_N lines above, no caption with the setup.
  * (thorough) The plotted quantity matches the code that makes it.
* **Numbers in the PR and the docs**
  * (normal) Each number states the code and commit, the tracers and the
    setup; no vague labels such as "unsmoothed power spectrum" on their own.
  * (thorough) Check the number itself from the code or the test output.
* **JAX numerics**
  * (thorough) float64 where precision matters (`jax_enable_x64`).
  * (thorough) Random keys are split and never reused.
  * (thorough) `jit` and `vmap` used correctly: no Python side effects or
    value-dependent Python control flow inside `jit`; static arguments and
    `vmap` axes correct.
  * (thorough) Results agree with the NumPy version to the stated
    tolerance.
* **Plumbing** (config loading, runners, file I/O, command-line options)
  * (normal) Every option reaches the code it is meant for; defaults match
    the docs.
  * (normal) No hard-coded paths; bad input raises an error instead of
    passing silently.
* **Dependencies**
  * (normal) Every new or changed dependency is named, installs in the
    Python versions its code must run in (see `CLAUDE.md`), and is listed
    in `pyproject.toml`.
  * (normal) Its licence is compatible with GPL-3.0.
* **Public docs**
  * (normal) The README and docs/, docstrings and comments match the code;
    the commands in the README and docs/ work as written.
  * (normal) Nothing private is added (local paths, internal notes,
    personal names).
* **Speed and GPU**
  * (normal) No accidental slowdowns: Python loops over cells or particles,
    repeated `jit` compilation, copies between host and device inside loops.
  * (normal) Any speed claim states the hardware and how it was measured.

#### Also reviewed by the human

In "For the human reviewer", list what the human should look at in these
areas, and what you found.

* **Physics and maths**
  * (thorough) Re-derive each new or changed formula step by step from the
    sources above.
  * (thorough) Compare it with SIMPLE's implementation (for example
    `pk_3d_model.py`).
  * (thorough) Check limiting cases (e.g. k → 0, the linear limit) and that
    both sides of each equation have the same units.
  * (normal) Anything that differs from the paper or from SIMPLE is
    explained in the PR.
* **Test design**
  * (thorough) `validation/TEST_PLAN.md` matches the tests: every test
    marked done exists and tests what its line says, and a test that is
    added or changed has its line updated.
  * (thorough) Each new test would fail if the code it tests were wrong;
    name a plausible bug it would miss.
  * (normal) Thresholds and tolerances are justified (for statistical
    tests, by how often a correct code fails).
  * (normal) The seed lists stay disjoint.
* **Stored references**
  * (normal) A change to `validation/references/` was made with
    `make_reference.py` and has a line in its CHANGELOG with the date,
    config, commits and reason.
  * (thorough) Every change in the stored values is explained.
* **Code readability and project rules** (`CLAUDE.md`)
  * (normal) Each step can be followed from the code and its comments; no
    abstraction or line that is not needed; tilde notation.
* **Review rules and CI**
  * (thorough) Flag every change to `REVIEW.md`, `CLAUDE.md` or `.github/`
    (summary line 2), say what it changes, and say plainly if it weakens a
    check: an area removed, a test skipped, or the reviewer given more
    permissions.

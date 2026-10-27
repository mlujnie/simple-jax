# Review guide

Every pull request to SIMPLE-JAX gets three checks before it is merged:

1. the fast tests in CI (`.github/workflows/tests.yml`),
2. an automated review by Claude (`.github/workflows/claude-review.yml`),
   which follows the instructions below,
3. a human review of the areas in the next table.

The automated review checks every area, including the ones the human
reviewer checks; it helps the human reviewer and does not replace them.

## What the human reviewer checks

| Area | What to look at |
| --- | --- |
| Physics and maths | derivations, expectations, model choices |
| Test design | every planned test in `validation/TEST_PLAN.md` exists; thresholds, tolerances and seeds |
| Stored references | any change to `validation/references/` |
| Code readability | whether the code and its comments can be followed step by step |
| Review rules and CI | `REVIEW.md`, `CLAUDE.md`, `.github/` |
| Changes to SIMPLE | pull requests to [SIMPLE](https://github.com/mlujnie/simple) itself |

The automated reviewer checks these areas thoroughly as well (changes to
SIMPLE need the same workflow in the SIMPLE repository). No human
reviews the other areas (correctness, citations, units, ported code,
plots, numbers, JAX numerics, plumbing, dependencies, public docs, speed),
so for them the automated review is the only check.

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
* this repository's README, docstrings and `validation/references/CHANGELOG.md`.

### Checklist

Check every area in both groups thoroughly: open the code and the
sources, and do not judge from memory or from the PR description.

#### Checked only by the automated review

* **Correctness.** Bugs, edge cases, array shapes and axes, the Nyquist
  planes, off-by-one errors in bins, wrong signs, integer division, silent
  broadcasting.
* **Citations.** Open every source cited in the diff. Check the authors,
  year, and that the cited equation, section or page says what the code or
  text claims. Report each citation as verified, mismatched, or not opened.
* **Units and conventions.** Follow each quantity through the changed code
  and write down its unit at each step: h/Mpc vs 1/Mpc, Mpc/h vs Mpc, FFT
  normalization, k_N = π N / L, k-bin edges, luminosity and intensity
  units. Flag every conversion that has no comment.
* **Ported code and licences.** When code translates lognormal_galaxies,
  SIMPLE or another project, compare it with the original line by line,
  check that a comment names the original file and function, and check that
  the original's licence allows this (this repository is GPL-3.0).
* **Plots.** For every plot added or changed: axis labels with units;
  vertical lines at k_N, k_N/2, k_N/3, ... on P(k) comparisons; a caption or
  nearby text with the full setup (see `CLAUDE.md`) and how the theory P(k)
  was computed; and the plotted quantity matches the code that makes it.
* **Numbers in the PR and the docs.** Every number states the code and
  commit, the tracers and the setup. Where the code or test output allows,
  check the number itself. Flag vague labels such as "unsmoothed power
  spectrum" on their own.
* **JAX numerics.** float64 where precision matters (enabled with
  `jax_enable_x64`); random keys split and never reused; no Python side
  effects or value-dependent Python control flow inside `jit`; static
  arguments and `vmap` axes correct; results agree with the NumPy version
  to the stated tolerance.
* **Plumbing.** Config loading, runners, file I/O and command-line options:
  every option reaches the code it is meant for; defaults match the docs;
  no hard-coded paths; bad input raises an error instead of passing
  silently.
* **Dependencies.** Name every new or changed dependency. It installs in
  the Python versions its code must run in (see `CLAUDE.md`), its licence
  is compatible with GPL-3.0, and `pyproject.toml` lists it.
* **Public docs.** The README, docstrings and comments match the code; the
  README's commands work as written; nothing private (local paths, internal
  notes, personal names) is added.
* **Speed and GPU.** No accidental slowdowns: Python loops over cells or
  particles, repeated `jit` compilation, copies between host and device
  inside loops. Any speed claim states the hardware and how it was measured.

#### Also reviewed by the human

Check these as thoroughly as the group above. In "For the human reviewer",
list what the human should look at, and what you found.

* **Physics and maths.** Re-derive each new or changed formula step by step
  from the sources above, and compare it with SIMPLE's implementation
  (for example `pk_3d_model.py`). Check limiting cases (e.g. k → 0, the
  linear limit) and that both sides of each equation have the same units.
  Anything that differs from the paper or from SIMPLE must be explained in
  the PR.
* **Test design.** Compare `validation/TEST_PLAN.md` with the tests: every
  test marked done exists and tests what its line says, and a test that is
  added or changed has its line updated. For each new test, ask whether it
  would fail if the code it tests were wrong; name a plausible bug it would
  miss. Thresholds and tolerances are justified (for statistical tests, by
  how often a correct code fails), and seed lists stay disjoint.
* **Stored references.** A change to `validation/references/` was made with
  `make_reference.py`, has a line in its CHANGELOG with the date, config,
  commits and reason, and every change in the stored values is explained.
* **Code readability and project rules** (`CLAUDE.md`). Each step can be
  followed from the code and its comments; no abstraction or line that is
  not needed; tilde notation.
* **Review rules and CI.** Flag every change to `REVIEW.md`, `CLAUDE.md` or
  `.github/` (summary line 2), say what it changes, and say plainly if it
  weakens a check: an area removed, a test skipped, or the reviewer given
  more permissions.

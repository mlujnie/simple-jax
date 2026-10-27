# Review guide

Every pull request to SIMPLE-JAX gets three checks before it is merged:

1. the fast tests in CI (`.github/workflows/tests.yml`),
2. an automated review by Claude (`.github/workflows/claude-review.yml`),
   which follows the instructions below,
3. a human review of the areas in the next table.

The automated review helps the human reviewer; it does not replace them.

## What the human reviewer checks

| Area | What to look at |
| --- | --- |
| Physics and maths | derivations, expectations, model choices |
| Test design | every planned test in `validation/TEST_PLAN.md` exists; thresholds, tolerances and seeds |
| Stored references | any change to `validation/references/` |
| Code readability | whether the code and its comments can be followed step by step |
| Review rules and CI | `REVIEW.md`, `CLAUDE.md`, `.github/` |
| Changes to SIMPLE | pull requests to [SIMPLE](https://github.com/mlujnie/simple) itself |

Everything else (citations, units, ported code, plots, numbers, JAX
numerics, plumbing, dependencies, docs, speed) is left to the automated
review and CI, with the checks marked "thorough" below.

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
  4. **For the human reviewer:** the physics, maths and test-design points
     they should look at, as a short list;
  5. **Not checked:** anything you could not verify, and why.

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

Thorough (open the sources; do not judge from memory):

* **Citations.** Open every source cited in the diff. Check the authors,
  year, and that the cited equation, section or page says what the code or
  text claims. Report each citation as verified, mismatched, or not opened.
* **Units and conventions.** Follow each quantity through the changed code:
  h/Mpc vs 1/Mpc, Mpc/h vs Mpc, FFT normalization, k_N = π N / L, k-bin
  edges, luminosity and intensity units.
* **Ported code and licences.** When code translates lognormal_galaxies,
  SIMPLE or another project, compare it with the original line by line,
  check that a comment names the original file and function, and check that
  the original's licence allows this (this repository is GPL-3.0).

Standard:

* **Correctness.** Bugs, edge cases, array shapes and axes, the Nyquist
  planes, off-by-one errors in bins.
* **Physics and maths.** Formulas against the sources above. Anything that
  differs from the paper or from SIMPLE must be explained in the PR.
* **Test design.** Each new behaviour has a test; each test checks what its
  name and docstring say; thresholds and tolerances are justified. A test
  that is added or changed has its line in `validation/TEST_PLAN.md` updated,
  and that line matches what the test does.
* **Stored references.** A change to `validation/references/` has a line in
  its CHANGELOG with the date, config, commits and reason.
* **Project rules** (`CLAUDE.md`): tilde notation, the full setup for every
  number and plot, Nyquist lines on P(k) plots, simple and commented code.
* **JAX numerics.** float64 where needed, random keys never reused, `jit`
  and `vmap` used correctly.
* **Dependencies.** Name every new dependency. Python 3.8 with numpy 1.x
  must keep working.
* **Docs.** The README and docstrings still match the code.

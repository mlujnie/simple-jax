# Notes for AI assistants

Rules for AI assistants (such as Claude) that write or review code in this
repository. How pull requests are reviewed is in `REVIEW.md`.

## Code and docs

* Quantities in Fourier space get a tilde, e.g. \tilde{\delta}(\mathbf{k}).
  The power spectrum P(k) is the exception and gets none.
* Every number or plot states the code and commit, the tracers, the setup
  (box, mesh, bins, cosmology, redshift, bias, mask, noise, smoothing) and
  how the theory P(k) was computed. "Unsmoothed power spectrum" on its own
  is not enough. The exception are the plots that the examples for users
  (`examples/`) make: they need only clear axis labels with units, a
  clear legend and the k_N lines below, no caption with the setup.
* Power spectrum comparison plots show vertical lines at the Nyquist
  frequency k_N and at k_N/2 and k_N/3, and at no other fraction of k_N.
* Cite a source wherever a journal article would, and only sources whose
  details you have checked. Mark anything uncertain, inferred or unverified
  as such.
* NEVER use phrases like "this becomes" or "for consistency" to skip steps.
  Either show the calculation or say "I don't know." This holds for
  derivations, code comments, docs, PR descriptions, reviews and chat
  replies.
* Keep the code as simple and short as possible, and comment what it does,
  so that a reader can follow every step.
* Python versions. The JAX code targets a recent Python with numpy 2. The
  validation code (`validation/`) must work in both Python 3.8 with numpy
  1.x, next to the current SIMPLE (which needs 3.8 for pmesh), and the
  recent Python, next to the JAX code. CI runs the fast tests in both
  (while GitHub Actions is paused, the PR's author runs them; see below).

## Pull requests

* One idea per pull request.
* Fill in every section of the PR template (`.github/pull_request_template.md`).
  "Human review" points the human reviewer to the areas listed in
  `REVIEW.md`; "AI review" says what the automated reviewer should check
  closely.
* A change to `validation/references/` is named in the PR title and in the
  template's "Stored references changed" line, and gets a line in
  `validation/references/CHANGELOG.md`.
* A PR that adds or changes a planned test updates its line in
  `validation/TEST_PLAN.md`. A new test that is not in the plan is added
  there too.
* Answer every finding of the automated reviewer on the PR: fix it, or say
  why not.
* While GitHub Actions is paused (until December 2026; see "While GitHub
  Actions is paused" in `REVIEW.md`), CI and the automated review do not
  run. The author runs the fast tests locally in Python 3.8 and 3.12 and
  posts the results on the PR, and an independent reviewer reviews the PR
  before it is merged.

# Sphinx configuration of the simple-jax docs.
# Build them with: pip install -e ".[docs]"; sphinx-build docs docs/_build/html
import simple_jax

project = "simple-jax"
release = simple_jax.__version__

extensions = [
    "sphinx.ext.apidoc",    # writes one page per module of simple_jax into api/
    "sphinx.ext.autodoc",   # fills each page with the docstrings
    "sphinx.ext.viewcode",  # links each function to its source code
    "myst_parser",          # reads the Markdown pages (differences_from_simple.md)
]
# Every module of simple_jax gets a page, also a new one, without editing the docs.
apidoc_modules = [{"path": "../simple_jax", "destination": "api", "separate_modules": True,
                   "module_first": True}]
autodoc_member_order = "bysource"  # functions in the order of the source file
exclude_patterns = ["_build", "api/modules.rst"]  # apidoc's list of packages; api.rst links to the one package
html_theme = "sphinx_rtd_theme"
html_show_copyright = False  # no copyright line in the footer


# The docstrings are plain text with formulas in ASCII (e.g. |k|, P0 = <P>_bin),
# not reStructuredText, so show each one exactly as it is written, as a
# preformatted block of plain text.
def show_as_written(app, what, name, obj, options, lines):
    if lines:
        lines[:] = [".. code-block:: text", ""] + ["    " + line for line in lines]


def setup(app):
    app.connect("autodoc-process-docstring", show_as_written)

"""Sphinx configuration for the Herschel documentation.

Build: python -m sphinx -b html docs docs/_build/html   (from the repository root, with the
python/ environment's `docs` extra installed).
"""

import herschel

project = "Herschel"
release = version = herschel.__version__
html_show_copyright = False  # the copyright line is added once the licence is chosen

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "numpydoc",
]
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
myst_heading_anchors = 3
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
exclude_patterns = ["_build", "README.md"]
root_doc = "index"
templates_path = ["_templates"]

autosummary_generate = True
autodoc_default_options = {
    "members": True,
    "inherited-members": False,
    # methods scikit-learn generates on every estimator
    "exclude-members": "set_fit_request, set_transform_request, set_score_request, "
                       "set_predict_request, set_output, get_metadata_routing, score",
}
numpydoc_show_class_members = False
numpydoc_show_inherited_class_members = False
numpydoc_validation_checks = set()

html_theme = "pydata_sphinx_theme"
html_title = "Herschel"
html_theme_options = {"navigation_depth": 2, "show_toc_level": 2}

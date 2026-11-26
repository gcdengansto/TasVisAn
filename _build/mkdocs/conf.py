from __future__ import annotations

import os
import sys
from pathlib import Path


DOCS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DOCS_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

# Make the src-layout package importable for autodoc/apidoc builds.
sys.path.insert(0, str(SRC_DIR))


project = "TasVisAn"
author = "Guochu Deng"
copyright = "2026, Guochu Deng"
release = "0.1.5"
version = release


extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

root_doc = "index"

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

autosummary_generate = True
autosummary_imported_members = False

autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
}

napoleon_google_docstring = True
napoleon_numpy_docstring = True

# MyST keeps the docs authoring friendly for Markdown-first docs.
myst_enable_extensions = [
    "colon_fence",
    "deflist",
]

html_theme = "furo"
html_title = "TasVisAn Documentation"
html_static_path = ["_static"]

# Helpful note:
# If autodoc later fails because some scientific or GUI dependencies are not
# available in the docs environment, install those dependencies in your
# Miniforge environment first before falling back to mocked imports.

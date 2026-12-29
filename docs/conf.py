# Configuration file for the Sphinx documentation builder.

import os
import re
from pathlib import Path

_about = Path(__file__).parent.parent / "src" / "pkynetics" / "__about__.py"

project = "Pkynetics"
copyright = "2024, Pablo Peitsch"
author = "Pablo Peitsch"
# Read from the package, so the docs cannot announce another version
release = re.search(r'__version__ = "(.+?)"', _about.read_text())[1]
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    # Lets docs/changelog.md include CHANGELOG.md directly, so the published
    # changelog cannot drift from the repository's (it had stopped at v0.3.6)
    "myst_parser",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "furo"
html_title = f"Pkynetics {release}"
html_static_path = ["_static"]
# Set by Read the Docs: tells search engines which copy of a page is the main one
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "")
html_theme_options = {
    "source_repository": "https://github.com/PPeitsch/pkynetics/",
    "source_branch": "main",
    "source_directory": "docs/",
}

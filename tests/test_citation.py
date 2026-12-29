"""The citation has to name the version that is released."""

import re
from pathlib import Path

import pytest

from pkynetics import __version__

ROOT = Path(__file__).parent.parent


@pytest.mark.parametrize(
    "name, pattern",
    [
        ("CITATION.cff", r"^version: (.+)$"),
        ("README.md", r"^  version = \{(.+)\},$"),
    ],
)
def test_the_citation_has_the_current_version(name, pattern):
    path = ROOT / name
    if not path.exists():
        pytest.skip(f"{name} is not in the source distribution")
    versions = re.findall(pattern, path.read_text(encoding="utf-8"), re.M)
    assert versions == [__version__]

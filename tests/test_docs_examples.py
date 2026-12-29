"""Run every Python example of the documentation and the README.

The examples of a page run in order and share their variables, as a reader would type
them. A page that starts from data it does not define gets it from SETUP.
"""

import re
import textwrap
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pytest

ROOT = Path(__file__).parent.parent
DOCS = ROOT / "docs"

RUN = """
from pkynetics.data import load_dilatometry_heating
data = load_dilatometry_heating()
temperature, strain = data["temperature"], data["relative_change"]
"""
SEVERAL_RATES = """
import numpy as np
from pkynetics.synthetic_data import generate_basic_kinetic_data
heating_rates = [5.0, 10.0, 20.0]
temperature_data, conversion_data = generate_basic_kinetic_data(
    120_000, 1e10, np.array(heating_rates), (350, 700)
)
"""
SETUP = {
    "modules/model_free_methods/friedman.rst": SEVERAL_RATES,
    "modules/model_free_methods/ozawa_flynn_wall.rst": SEVERAL_RATES,
    "modules/technique_analysis/dilatometry.rst": RUN
    + """
from types import SimpleNamespace
from pkynetics.technique_analysis.dilatometry import find_transformation_limits
runs = [SimpleNamespace(temperature=temperature, strain=strain)]
""",
    "modules/technique_analysis/dsc.rst": """
import shutil
from pkynetics.data import fetch
shutil.copy(fetch("dsc_tainstruments_eicosane.txt"), "sample.txt")
""",
    "modules/technique_analysis/index.rst": RUN,
    "modules/data_import/tga_importer.rst": """
from pathlib import Path
Path("run.txt").write_text(
    "METTLER TOLEDO\\nrun\\n"
    "Temperature [°C]\\tTime [min]\\tWeight [mg]\\tWeight [%]\\n"
    "25.0\\t0.0\\t10.0\\t100.0\\n35.0\\t1.0\\t9.5\\t95.0\\n",
    encoding="iso-8859-1",
)
""",
    "troubleshooting.rst": RUN
    + """
import numpy as np
alpha = np.linspace(0, 1, len(temperature))
""",
}


def _examples(path):
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".md":
        return re.findall(r"```python\n(.*?)```", text, re.S)
    blocks = re.findall(
        r"^( *)\.\. code-block:: python\n\n((?:\1 +\S.*\n|[ \t]*\n)+)", text, re.M
    )
    return [textwrap.dedent(block) for _, block in blocks]


def _pages():
    pages = [p for p in DOCS.rglob("*.rst") if "_build" not in p.parts]
    for path in [*sorted(pages), ROOT / "README.md"]:
        if not path.exists() or not _examples(path):
            continue
        name = path.relative_to(DOCS if DOCS in path.parents else ROOT).as_posix()
        code = [SETUP.get(name, ""), *_examples(path)]
        needs_data = any("pkynetics.data import" in block for block in code)
        yield pytest.param(
            code, id=name, marks=[pytest.mark.network] if needs_data else []
        )


@pytest.mark.parametrize("code", _pages())
def test_the_examples_of_the_page_run(code, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    matplotlib.use("Agg")
    namespace = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for block in code:
            exec(block, namespace)
    plt.close("all")

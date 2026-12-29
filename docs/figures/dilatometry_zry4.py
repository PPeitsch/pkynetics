"""Draw docs/_static/dilatometry_zry4.png, the figure of the README and the docs.

Run it again when the default dilatometry analysis changes:

    python docs/figures/dilatometry_zry4.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pkynetics.data import load_dilatometry_heating
from pkynetics.technique_analysis import DilatometryAnalyzer

OUTPUT = Path(__file__).parent.parent / "_static" / "dilatometry_zry4.png"

data = load_dilatometry_heating()
result = DilatometryAnalyzer().analyze(
    data["temperature"], data["relative_change"], method="lever"
)
temperature, strain = result["temperature"], result["strain"]
limits = [result["start_temperature"], result["end_temperature"]]

fig, (curve, fraction) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)

curve.plot(temperature, strain, color="#1f3a5f", lw=2, label="Zircaloy-4, 10 °C/s")
for line in ("before_extrapolation", "after_extrapolation"):
    curve.plot(temperature, result[line], color="#c26a1b", lw=1.2, ls="--")
curve.plot([], [], color="#c26a1b", lw=1.2, ls="--", label="Baselines")
curve.plot(
    limits,
    np.interp(limits, temperature, strain),
    "o",
    color="#b3261e",
    label=f"Start {limits[0]:.0f} °C, end {limits[1]:.0f} °C",
)
span = np.ptp(strain)
curve.set_ylim(strain.min() - 0.08 * span, strain.max() + 0.08 * span)
curve.set(xlabel="Temperature (°C)", ylabel="Relative length change (%)")
curve.legend(frameon=False)

fraction.plot(temperature, result["transformed_fraction"], color="#1f3a5f", lw=2)
fraction.plot(
    limits,
    np.interp(limits, temperature, result["transformed_fraction"]),
    "o",
    color="#b3261e",
)
fraction.set(xlabel="Temperature (°C)", ylabel="Transformed fraction")

for ax in (curve, fraction):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUTPUT)

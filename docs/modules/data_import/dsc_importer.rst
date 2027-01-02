DSC Importer
============

.. currentmodule:: pkynetics.data_import

Reads the differential scanning calorimetry exports of TA Instruments, Mettler Toledo, Netzsch and
Setaram into the same dictionary of arrays.

Usage
-----

.. code-block:: python

   from pkynetics.data import fetch
   from pkynetics.data_import import dsc_importer

   # A run from the example data; use the path to your own file
   path = fetch("dsc_tainstruments_eicosane.txt")
   data = dsc_importer(path)

   temperature = data["temperature"] + 273.15  # degC -> K
   heat_flow = data["heat_flow"]
   print(f"{temperature.min():.1f} to {temperature.max():.1f} K")

The manufacturer is detected from the file. Pass ``manufacturer="TA"``, ``"Mettler"``,
``"Netzsch"`` or ``"Setaram"`` when the detection fails.

Output
------

- ``temperature``: °C
- ``time``: s for Setaram; min for TA, Mettler and Netzsch
- ``heat_flow``: mW; mW/mg for Netzsch
- ``heat_capacity``: ``None`` when the export does not have it

.. important::

   The values come **in the units of the export**: nothing is converted. Temperature
   is in **°C**, and the analysis methods take kelvin, so add 273.15 on the way in.

API
---

.. autofunction:: dsc_importer

See Also
--------

- :doc:`../technique_analysis/dsc`: What to do with the curve
- :doc:`generic_txt_importer`: For other formats

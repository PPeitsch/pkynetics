TGA Importer
============

.. currentmodule:: pkynetics.data_import

Reads the thermogravimetry exports of TA Instruments, Mettler Toledo, Netzsch and
Setaram into the same dictionary of arrays.

Usage
-----

.. code-block:: python

   from pkynetics.data_import import tga_importer

   data = tga_importer("run.txt")

   temperature = data["temperature"] + 273.15  # degC -> K
   weight_percent = data["weight_percent"]

The manufacturer is detected from the file. Pass ``manufacturer="TA"``, ``"Mettler"``,
``"Netzsch"`` or ``"Setaram"`` when the detection fails.

Output
------

- ``temperature``: °C
- ``time``: in the unit of the export
- ``weight``: mg
- ``weight_percent``: relative to the initial weight when the export does not have it

.. important::

   The values come **in the units of the export**: nothing is converted. Temperature
   is in **°C**, and the analysis methods take kelvin, so add 273.15 on the way in.

API
---

.. autofunction:: tga_importer

See Also
--------

- :func:`~pkynetics.data_preprocessing.calculate_tga_transformed_fraction`: From the
  weight to the conversion the kinetic methods take
- :doc:`custom_importer`: For other formats

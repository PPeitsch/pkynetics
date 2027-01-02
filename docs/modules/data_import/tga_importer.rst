TGA Importer
============

.. currentmodule:: pkynetics.data_import

Reads the thermogravimetry exports of TA Instruments, Mettler Toledo, Netzsch and
Setaram into the same dictionary of arrays.

Usage
-----

.. code-block:: python

   from pkynetics.data import fetch
   from pkynetics.data_import import tga_importer

   # A simultaneous DSC-TGA run from the example data; use the path to your own file
   data = tga_importer(fetch("dsc_setaram_duran.txt"))

   temperature = data["temperature"] + 273.15  # degC -> K
   weight_percent = data["weight_percent"]

The manufacturer is detected from the file. Pass ``manufacturer="TA"``, ``"Mettler"``,
``"Netzsch"`` or ``"Setaram"`` when the detection fails.

Output
------

- ``temperature``: °C
- ``time``: s for Setaram; min for TA, Mettler and Netzsch
- ``weight``: mg
- ``weight_percent``: relative to the initial weight when the export does not have it

A signal the export does not have is ``None``. A file without any valid data raises
``ValueError``.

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
- :doc:`generic_txt_importer`: For other formats

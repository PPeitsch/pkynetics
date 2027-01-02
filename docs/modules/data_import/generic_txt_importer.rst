Generic Text Importer
=====================

.. currentmodule:: pkynetics.data_import

For the exports the other importers do not cover. You say which columns you want, and
the encoding, the separator, the decimal mark and the start of the data are found from
the file.

Usage
-----

.. code-block:: python

   from pkynetics.data import fetch
   from pkynetics.data_import import generic_txt_importer

   data = generic_txt_importer(
       fetch("cp_setaram_sample.txt"),
       columns={
           "time": "Time (s)",
           "temperature": "Sample Temperature (°C)",
           "heat_flow": "HeatFlow (mW)",
       },
   )
   temperature = data["temperature"] + 273.15  # degC -> K

On the left goes the name you want, and on the right the name of the column in the file.
When the file has no names, or they have spaces and so does the separator, use the
position of the column, counted from 0:

.. code-block:: python

   data = generic_txt_importer(
       fetch("dsc_setaram_duran.txt"),
       columns={"time": 1, "temperature": 3, "heat_flow": 5},
   )

To reuse a format, keep its description and pass it whole:

.. code-block:: python

   my_instrument = {
       "columns": {"time": "Time (s)", "heat_flow": "HeatFlow (mW)"},
       "separator": ";",
       "decimal": ".",
   }
   data = generic_txt_importer(fetch("cp_setaram_sample.txt"), **my_instrument)

Notes
-----

- The values come in the units of the file.
- A file that does not have those columns with numbers below raises ``ValueError``.
  Values that are not numbers are read as ``NaN``, with a warning that says how many.

API
---

.. autofunction:: generic_txt_importer

See Also
--------

- :doc:`custom_importer`: To give every detail of the format by hand

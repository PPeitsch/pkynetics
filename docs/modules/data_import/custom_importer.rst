Custom Importer
===============

.. currentmodule:: pkynetics.data_import

Reads a delimited text file from a full description of its format. It is the manual
alternative to :doc:`generic_txt_importer`, which finds most of it from the file.

Usage
-----

.. code-block:: python

   from pathlib import Path
   from pkynetics.data_import import CustomImporter

   Path("run.csv").write_text("temperature;signal\n25,0;1,50\n26,0;1,52\n")

   delimiter = CustomImporter.detect_delimiter("run.csv")
   columns = CustomImporter.suggest_column_names("run.csv", delimiter=delimiter)

   importer = CustomImporter(
       "run.csv", columns, separator=delimiter, decimal=",", skiprows=1
   )
   data = importer.import_data()
   print(data["temperature"])   # [25. 26.]

Check the ``decimal`` separator and the ``encoding``: a wrong one reads the numbers
as text.

API
---

.. autoclass:: CustomImporter
   :members:

See Also
--------

- :doc:`dsc_importer`
- :doc:`tga_importer`
- :doc:`dilatometry_importer`

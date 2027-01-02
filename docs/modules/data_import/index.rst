Data Import
===========

Each importer reads an instrument export into a dictionary of NumPy arrays with the
same names, whatever the manufacturer.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Importer
     - Formats
   * - :doc:`dsc_importer`
     - TA Instruments, Mettler Toledo, Netzsch, Setaram
   * - :doc:`tga_importer`
     - TA Instruments, Mettler Toledo, Netzsch, Setaram
   * - :doc:`dilatometry_importer`
     - Text export with time, temperature and length change
   * - :doc:`generic_txt_importer`
     - Any other delimited text file: you name the columns
   * - :doc:`custom_importer`
     - The same, giving every detail of the format by hand

.. important::

   Importers do not convert units. Temperatures come in **°C**, and the DSC and kinetic
   methods take **kelvin**; dilatometry is the exception and takes °C.

To try the library without a file of your own, see :doc:`../../example_data`.

.. toctree::
   :maxdepth: 1

   dsc_importer
   tga_importer
   dilatometry_importer
   generic_txt_importer
   custom_importer

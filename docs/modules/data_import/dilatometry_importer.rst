Dilatometry Importer
====================

.. currentmodule:: pkynetics.data_import

.. code-block:: python

   from pkynetics.data import fetch
   from pkynetics.data_import import dilatometry_importer

   data = dilatometry_importer(fetch("dilatometry_zry4_heating.asc"))

   temperature = data["temperature"]    # degC
   strain = data["relative_change"]

The dictionary has ``time``, ``temperature``, ``relative_change`` and
``differential_change``. The dilatometry analysis takes the temperature in **°C**, so
there is nothing to convert.

API
---

.. autofunction:: dilatometry_importer

See Also
--------

- :doc:`../technique_analysis/dilatometry`: What to do with the curve

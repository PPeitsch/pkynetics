Troubleshooting
===============

``ModuleNotFoundError: No module named 'pkynetics'``
----------------------------------------------------

The library is installed in another Python environment. Activate the one you use and
install it with that same interpreter::

    python -m pip install pkynetics

The importer does not recognize the file
----------------------------------------

The manufacturer is detected from the file. If the detection fails, pass
``manufacturer=`` with ``"TA"``, ``"Mettler"``, ``"Netzsch"`` or ``"Setaram"``. For any
other format, use :func:`~pkynetics.data_import.generic_txt_importer`.

An activation energy that makes no sense
----------------------------------------

Check the units first. The kinetic methods take temperatures in **kelvin**, and the
importers return them in **°C**:

.. code-block:: python

   temperature = data["temperature"] + 273.15

Heating rates go in K/min, and the conversion runs from 0 to 1.

``Alpha values must be between 0 and 1 (exclusive)``
----------------------------------------------------

Some methods take the logarithm of the conversion, which does not exist at exactly 0
or 1. Drop those points:

.. code-block:: python

   inside = (alpha > 0.001) & (alpha < 0.999)
   temperature, alpha = temperature[inside], alpha[inside]

A DSC enthalpy comes out as ``NaN``
-----------------------------------

:class:`~pkynetics.technique_analysis.dsc.DSCExperiment` needs ``mass`` and
``heating_rate`` to give it in J/g.

The example data does not download
----------------------------------

It comes from GitHub the first time it is used. On a machine without network, see
:doc:`example_data`.

Something else
--------------

Look for it in the `open issues <https://github.com/PPeitsch/pkynetics/issues>`_, or open
one with a short example that reproduces it, the full error and the versions of
pkynetics (``pkynetics.__version__``) and Python.

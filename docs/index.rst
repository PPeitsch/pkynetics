Pkynetics
=========

.. meta::
   :description: Python library for thermal analysis: DSC, TGA and dilatometry data, transformation temperatures, and kinetics with Kissinger, Friedman, KAS, OFW, Coats-Redfern and JMAK (Avrami).

Pkynetics is a Python library for thermal analysis. It reads the exports of DSC, TGA and
dilatometry instruments, finds transformation temperatures, enthalpies and heat
capacities, and calculates activation energies and the other kinetic parameters.

.. code-block:: bash

   pip install pkynetics

.. code-block:: python

   from pkynetics.data import load_dilatometry_heating
   from pkynetics.technique_analysis import DilatometryAnalyzer

   data = load_dilatometry_heating()  # Zircaloy-4 heating run, fetched on first use

   result = DilatometryAnalyzer().analyze(
       data["temperature"], data["relative_change"], method="lever"
   )
   print(f"{result['start_temperature']:.0f} to {result['end_temperature']:.0f} degC")
   # 836 to 939 degC

.. image:: _static/dilatometry_zry4.png
   :alt: Zircaloy-4 heating run with its two baselines, the start and end of the transformation, and the transformed fraction
   :width: 100%

What do you want to do?
-----------------------

.. list-table::
   :widths: 60 40

   * - Read a file from the instrument
     - :doc:`modules/data_import/index`
   * - Find transformation temperatures on a dilatometry curve
     - :doc:`modules/technique_analysis/dilatometry`
   * - Measure peaks, enthalpies, glass transitions or heat capacity by DSC
     - :doc:`modules/technique_analysis/dsc`
   * - Get the activation energy from three or more heating rates
     - :doc:`modules/model_free_methods/index`
   * - Fit a reaction model, or a JMAK (Avrami) curve
     - :doc:`modules/model_fitting_methods/index`
   * - Try a method on data with a known answer
     - :doc:`modules/synthetic_data/index`

.. toctree::
   :maxdepth: 2
   :caption: User Guide
   :hidden:

   installation
   usage
   example_data
   examples/index
   troubleshooting

.. toctree::
   :maxdepth: 2
   :caption: Modules
   :hidden:

   modules/data_import/index
   modules/data_preprocessing/index
   modules/technique_analysis/index
   modules/model_fitting_methods/index
   modules/model_free_methods/index
   modules/result_visualization/index
   modules/synthetic_data/index

.. toctree::
   :maxdepth: 1
   :caption: Development
   :hidden:

   changelog
   GitHub <https://github.com/PPeitsch/pkynetics>

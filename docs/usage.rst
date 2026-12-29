Usage
=====

A tour of the library: from a file to a transformation temperature, and from several
runs to an activation energy. The data is part of the :doc:`example data <example_data>`
or generated on the spot, so everything here runs as it is.

Units
-----

- The importers return what the export has: temperatures in **°C**.
- DSC and the kinetic methods take **kelvin**. Dilatometry takes **°C**.
- Heating rates go in **K/min**; activation energies come out in **J/mol**.

Read a run
----------

.. code-block:: python

   from pkynetics.data import fetch
   from pkynetics.data_import import dsc_importer

   data = dsc_importer(fetch("dsc_tainstruments_eicosane.txt"))
   temperature = data["temperature"] + 273.15  # degC -> K

See :doc:`modules/data_import/index` for the other techniques and formats.

Analyze a curve
---------------

The melting of eicosane by DSC: peak temperature and enthalpy.

.. code-block:: python

   from pkynetics.technique_analysis.dsc import (
       DSCAnalyzer,
       DSCExperiment,
       ThermalEventDetector,
   )

   experiment = DSCExperiment(
       temperature=temperature,       # K
       heat_flow=data["heat_flow"],   # mW
       time=data["time"] * 60,        # min -> s
       mass=9.0,                      # mg
       heating_rate=10.0,             # K/min
   )
   analyzer = DSCAnalyzer(experiment, event_detector=ThermalEventDetector(exo_up=True))
   results = analyzer.analyze(baseline_method="polynomial", degree=2)

   for peak in results["peaks"]:
       print(f"{peak.peak_temperature - 273.15:.1f} degC, {peak.enthalpy:.1f} J/g")

See :doc:`modules/technique_analysis/dsc` and :doc:`modules/technique_analysis/dilatometry`.

Calculate an activation energy
------------------------------

With runs at three or more heating rates, the model-free methods give it at each
conversion:

.. code-block:: python

   import numpy as np
   from pkynetics.model_free_methods import kas_method
   from pkynetics.result_visualization import plot_activation_energy_vs_conversion
   from pkynetics.synthetic_data import generate_basic_kinetic_data

   heating_rates = [5.0, 10.0, 20.0]
   temperatures, conversions = generate_basic_kinetic_data(
       e_a=120_000, a=1e10, heating_rates=np.array(heating_rates), t_range=(350, 700)
   )

   e_a, a, alpha, r_squared = kas_method(temperatures, conversions, heating_rates)
   print(f"{np.mean(e_a) / 1000:.1f} kJ/mol")   # 119.6, for a true 120

   plot_activation_energy_vs_conversion([alpha], [e_a], ["KAS"])

With your own runs, the conversion comes from
:func:`~pkynetics.data_preprocessing.calculate_tga_transformed_fraction` or
:func:`~pkynetics.data_preprocessing.calculate_dsc_transformed_fraction`.

With a single heating rate, or to fit a reaction model, see
:doc:`modules/model_fitting_methods/index`.

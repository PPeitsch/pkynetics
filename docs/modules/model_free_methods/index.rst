Model-Free Methods
==================

Isoconversional methods give the activation energy at each conversion, from runs at
three or more heating rates and without assuming a reaction model. An activation
energy that changes with the conversion is the sign of a multi-step process.

.. toctree::
   :maxdepth: 1

   friedman
   ozawa_flynn_wall

.. code-block:: python

   import numpy as np
   from pkynetics.model_free_methods import friedman_method, kas_method, ofw_method
   from pkynetics.synthetic_data import generate_basic_kinetic_data

   # First-order reaction with E_a = 120 kJ/mol; temperature in K
   heating_rates = [5.0, 10.0, 20.0]  # K/min
   temperatures, conversions = generate_basic_kinetic_data(
       e_a=120_000, a=1e10, heating_rates=np.array(heating_rates), t_range=(350, 700)
   )

   for method in (friedman_method, kas_method, ofw_method):
       e_a, a, alpha, r_squared = method(temperatures, conversions, heating_rates)
       print(f"{method.__name__}: {np.mean(e_a) / 1000:.1f} kJ/mol")

   # friedman_method: 120.1 kJ/mol
   # kas_method: 119.6 kJ/mol
   # ofw_method: 122.0 kJ/mol

:doc:`Friedman <friedman>` works on the derivative: it makes no approximation, but it
is sensitive to noise. :doc:`KAS and OFW <ozawa_flynn_wall>` work on the integral:
they are steadier on noisy data, and each carries the bias of its approximation. KAS
is the more accurate of the two.

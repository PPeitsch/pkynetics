Coats-Redfern Method
====================

.. currentmodule:: pkynetics.model_fitting_methods

An integral method for a single heating rate. It assumes a reaction order and
reads the activation energy and the pre-exponential factor off a straight line.

Theory
------

The Coats-Redfern method is an integral method used for the determination of kinetic parameters from thermogravimetric data. It is based on the following equation:

.. math::

   \ln\left(\frac{g(\alpha)}{T^2}\right) = \ln\left(\frac{AR}{\beta E_a}\right) - \frac{E_a}{RT}

where:
   - g(α) is the integral form of the reaction model
   - T is the temperature
   - β is the heating rate
   - E_a is the activation energy
   - A is the pre-exponential factor
   - R is the gas constant

Usage
-----

On a synthetic first-order run with a known answer, 120 kJ/mol:

.. code-block:: python

   import numpy as np
   from pkynetics.model_fitting_methods import coats_redfern_method
   from pkynetics.result_visualization import plot_coats_redfern
   from pkynetics.synthetic_data import generate_basic_kinetic_data

   # Temperature in K, A in 1/s, heating rate in K/min
   temperatures, conversions = generate_basic_kinetic_data(
       e_a=120_000, a=1e10, heating_rates=np.array([10.0]), t_range=(350, 700)
   )

   e_a, a, r_squared, x, y, x_fit, y_fit = coats_redfern_method(
       temperatures[0], conversions[0], heating_rate=10.0, n=1
   )
   print(f"E_a = {e_a / 1000:.1f} kJ/mol")   # 119.7
   print(f"A   = {a / 60:.1e} 1/s")          # 8.8e+09

   plot_coats_redfern(x, y, x_fit, y_fit, e_a, a, r_squared)

The method returns :math:`A` in 1/min, hence the division by 60.

Notes
-----

- The fit uses the points between 20 % and 80 % conversion.
- The reaction order ``n`` is an input, not a result: a wrong one still gives a
  good-looking line. When the order is unknown, start from a model-free method
  (:doc:`../model_free_methods/index`).

API
---

.. autofunction:: coats_redfern_method

.. autofunction:: coats_redfern_equation

See Also
--------

- :doc:`freeman_carroll`: Gives the reaction order as a result
- :func:`~pkynetics.result_visualization.plot_coats_redfern`: The plot of the fit

Freeman-Carroll Method
======================

.. currentmodule:: pkynetics.model_fitting_methods

A differential method for a single heating rate. It gives the activation energy
and the reaction order together, without assuming the order beforehand.

Theory
------

The Freeman-Carroll method is used for determining the activation energy and reaction order from thermogravimetric data. It is based on the following equation:

.. math::

   \frac{\Delta \ln(d\alpha/dt)}{\Delta \ln(1-\alpha)} = n - \frac{E_a}{R} \cdot \frac{\Delta(1/T)}{\Delta \ln(1-\alpha)}

where:
   - dα/dt is the rate of conversion
   - α is the conversion
   - T is the temperature
   - E_a is the activation energy
   - n is the reaction order
   - R is the gas constant

Usage
-----

.. code-block:: python

   from pkynetics.model_fitting_methods import freeman_carroll_method
   from pkynetics.result_visualization import plot_freeman_carroll
   from pkynetics.synthetic_data import generate_freeman_carroll_data

   # Temperature in K, conversion, and time in min
   temperature, alpha, time = generate_freeman_carroll_data(
       e_a=120_000, a=1e10, heating_rate=10.0, t_range=(350, 700), n=1.5
   )

   e_a, n, r_squared, x, y, x_fit, y_fit = freeman_carroll_method(
       temperature, alpha, time
   )
   print(f"E_a = {e_a / 1000:.1f} kJ/mol, n = {n:.2f}")

   plot_freeman_carroll(x, y, x_fit, y_fit, e_a, n, r_squared)

Notes
-----

- The method works on differences of a derivative, so it is sensitive to noise.
  The data is smoothed before differentiating, and outliers are removed with the
  interquartile range.
- The fit uses the points between 20 % and 80 % conversion.

API
---

.. autofunction:: freeman_carroll_method

.. autofunction:: freeman_carroll_equation

See Also
--------

- :doc:`coats_redfern`: An integral method, less sensitive to noise
- :func:`~pkynetics.result_visualization.plot_freeman_carroll`: The plot of the fit

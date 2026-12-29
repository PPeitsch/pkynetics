Horowitz-Metzger Method
=======================

.. currentmodule:: pkynetics.model_fitting_methods

A quick estimate from a single heating rate, read around the temperature of the
maximum rate.

.. warning::

   The approximation behind the method biases :math:`E_a` high: on exact
   first-order data it returns 133.6 kJ/mol for a true 120 kJ/mol (+11 %), and
   :math:`A` comes out over an order of magnitude high. Prefer a model-free method
   (:doc:`../model_free_methods/index`) when the absolute value matters.

Theory
------

The Horowitz-Metzger method is used for determining kinetic parameters from thermogravimetric data. It is based on the following equation:

.. math::

   \ln[-\ln(1-\alpha)] = \frac{E_a\theta}{RT_s^2}

where:
   - α is the conversion
   - E_a is the activation energy
   - θ is T - T_s
   - T_s is the temperature at the maximum rate of decomposition
   - R is the gas constant

The slope of that plot gives :math:`E_a`. The pre-exponential factor is not
given by the intercept: it follows from the rate being at its maximum at
:math:`T_s`, which is the Kissinger condition,

.. math::

   \frac{\beta E_a}{RT_s^2} = A \exp\left(-\frac{E_a}{RT_s}\right)

so :math:`A = \frac{\beta E_a}{RT_s^2} \exp\left(\frac{E_a}{RT_s}\right)`,
which is why the heating rate :math:`\beta` has to be supplied.

Usage
-----

.. code-block:: python

   import numpy as np
   from pkynetics.model_fitting_methods import horowitz_metzger_method
   from pkynetics.result_visualization import plot_horowitz_metzger
   from pkynetics.synthetic_data import generate_basic_kinetic_data

   temperatures, conversions = generate_basic_kinetic_data(
       e_a=120_000, a=1e10, heating_rates=np.array([10.0]), t_range=(350, 700)
   )

   # The conversion has to be strictly between 0 and 1
   inside = (conversions[0] > 0.001) & (conversions[0] < 0.999)
   temperature, alpha = temperatures[0][inside], conversions[0][inside]

   e_a, a, t_s, r_squared = horowitz_metzger_method(temperature, alpha, 10.0)
   print(f"E_a = {e_a / 1000:.1f} kJ/mol")   # 132.0, for a true 120
   print(f"T_s = {t_s:.1f} K")

   plot_horowitz_metzger(temperature, alpha, 10.0)

Notes
-----

- The fit uses the points between 20 % and 80 % conversion, or between 10 % and
  90 % when there are not enough.

API
---

.. autofunction:: horowitz_metzger_method

.. autofunction:: horowitz_metzger_equation

.. autofunction:: horowitz_metzger_plot

See Also
--------

- :doc:`kissinger`: Several heating rates, from the peak temperatures
- :func:`~pkynetics.result_visualization.plot_horowitz_metzger`: The plot of the fit

JMAK Method (Avrami)
====================

.. currentmodule:: pkynetics.model_fitting_methods

The Johnson-Mehl-Avrami-Kolmogorov equation describes phase transformations that
advance by nucleation and growth: crystallization, recrystallization, solid-state
phase changes. It is also known as the Avrami equation.

Theory
------

At constant temperature, the transformed fraction is

.. math::

   X(t) = 1 - \exp\left(-(kt)^n\right)

where:
   - X(t) is the transformed fraction at time t
   - k is the rate constant, in the inverse of the time unit
   - n is the JMAK (Avrami) exponent, which depends on the nucleation and the
     dimensions of the growth

Usage
-----

.. code-block:: python

   import numpy as np
   from pkynetics.model_fitting_methods import jmak_method
   from pkynetics.synthetic_data import generate_jmak_data

   time = np.linspace(0.1, 100, 200)
   fraction = generate_jmak_data(time, n=2.5, k=0.02, noise_level=0.0)

   n, k, r_squared = jmak_method(time, fraction)
   print(f"n = {n:.2f}, k = {k:.3f}")   # n = 2.50, k = 0.020

``t_range`` limits the fit to part of the curve, which helps when the end of the
transformation departs from the model.

API
---

.. autofunction:: jmak_method

.. autofunction:: jmak_equation

.. autofunction:: jmak_half_time

Modified JMAK
^^^^^^^^^^^^^

For runs at a constant heating rate instead of a constant temperature.

.. autofunction:: fit_modified_jmak

.. autofunction:: modified_jmak_equation

See Also
--------

- :func:`~pkynetics.result_visualization.plot_jmak_results`: The plot of the fit
- :doc:`kissinger`: For runs at several heating rates

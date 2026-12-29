Kissinger Method
================

.. currentmodule:: pkynetics.model_fitting_methods

Activation energy from how the peak temperature moves with the heating rate. It
needs only one number per run, the temperature of the peak.

Theory
------

The Kissinger method is used for determining the activation energy and pre-exponential factor in non-isothermal kinetic analysis. It is based on the following equation:

.. math::

   \ln\left(\frac{\beta}{T_p^2}\right) = \ln\left(\frac{AR}{E_a}\right) - \frac{E_a}{RT_p}

where:
   - β is the heating rate
   - T_p is the peak temperature
   - E_a is the activation energy
   - A is the pre-exponential factor
   - R is the gas constant

Usage
-----

.. code-block:: python

   import numpy as np
   from pkynetics.model_fitting_methods import kissinger_method
   from pkynetics.result_visualization import plot_kissinger

   t_p = np.array([508.4, 520.3, 532.5])   # peak temperatures, K
   beta = np.array([5.0, 10.0, 20.0])      # heating rates, K/min

   e_a, a, se_e_a, se_ln_a, r_squared = kissinger_method(t_p, beta)
   print(f"E_a = {e_a / 1000:.1f} +/- {se_e_a / 1000:.1f} kJ/mol")

   plot_kissinger(t_p, beta, e_a, a, r_squared)

Notes
-----

- Temperatures are in **kelvin**. Before 0.5.0 this function took °C.
- The method is exact for first-order reactions and an approximation for the rest.
- It gives a single activation energy. To see whether it changes with the
  conversion, use a model-free method (:doc:`../model_free_methods/index`).

API
---

.. autofunction:: kissinger_method

.. autofunction:: kissinger_equation

See Also
--------

- :doc:`../model_free_methods/index`: Activation energy at each conversion
- :func:`~pkynetics.result_visualization.plot_kissinger`: The plot of the fit

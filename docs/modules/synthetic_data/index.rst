Synthetic Data
==============

.. currentmodule:: pkynetics.synthetic_data

Curves with known kinetic parameters, to see how well a method recovers them before
trusting it on real data.

.. code-block:: python

   import numpy as np
   from pkynetics.synthetic_data import add_gaussian_noise, generate_basic_kinetic_data

   # E_a in J/mol, A in 1/s, heating rates in K/min, temperatures in K
   temperatures, conversions = generate_basic_kinetic_data(
       e_a=120_000,
       a=1e10,
       heating_rates=np.array([5.0, 10.0, 20.0]),
       t_range=(350, 700),
   )
   noisy = [add_gaussian_noise(alpha, 0.005) for alpha in conversions]

API
---

.. autofunction:: generate_basic_kinetic_data

.. autofunction:: generate_coats_redfern_data

.. autofunction:: generate_freeman_carroll_data

.. autofunction:: generate_jmak_data

.. autofunction:: generate_modified_jmak_data

.. autofunction:: add_gaussian_noise

.. autofunction:: add_outliers

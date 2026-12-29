Model Fitting Methods
=====================

These methods assume a reaction model and fit its parameters: the activation
energy, the pre-exponential factor and, in some of them, the reaction order.

.. list-table::
   :header-rows: 1
   :widths: 26 34 40

   * - Method
     - Data it needs
     - What it gives
   * - :doc:`jmak`
     - One isothermal run
     - Exponent n and rate constant k
   * - :doc:`kissinger`
     - Peak temperatures at several heating rates
     - E\ :sub:`a` and A, with their standard errors
   * - :doc:`coats_redfern`
     - One heating rate, and the reaction order
     - E\ :sub:`a` and A
   * - :doc:`freeman_carroll`
     - One heating rate
     - E\ :sub:`a` and the reaction order
   * - :doc:`horowitz_metzger`
     - One heating rate, and the reaction order
     - E\ :sub:`a` and A, as a quick estimate

With runs at three or more heating rates, the
:doc:`model-free methods <../model_free_methods/index>` avoid choosing a model.

All of them take temperatures in **kelvin** and heating rates in **K/min**, and
return E\ :sub:`a` in **J/mol** and A in **1/min**.

.. toctree::
   :maxdepth: 1

   jmak
   kissinger
   coats_redfern
   freeman_carroll
   horowitz_metzger

simple-jax
==========

simple-jax is a JAX port of `SIMPLE <https://github.com/mlujnie/simple>`_, the
Simple Intensity Map Producer for Line Emission (paper:
`ApJ 958 4 <https://iopscience.iop.org/article/10.3847/1538-4357/acfef4>`_,
`arXiv:2307.08475 <https://arxiv.org/abs/2307.08475>`_). It is used like SIMPLE:
``simple_jax.simple_interface.LognormalIntensityMock`` takes SIMPLE's input
dictionary. Its pipeline, ``simple_jax.mock.IntensityMock``, is a set of pure
JAX steps that can be jitted and run for many seeds at once.

* How to install and use it: the
  `README <https://github.com/mlujnie/simple-jax#readme>`_ and the
  `tutorial notebook <https://github.com/mlujnie/simple-jax/blob/main/examples/tutorial.ipynb>`_.
* Every key of the input dictionary: :doc:`inputs`.
* What each step of the two classes does, side by side with SIMPLE's
  methods: :doc:`classes`.
* What a mock returns (the results of ``run_batch`` and ``simulate``, the
  power spectra and the files): :doc:`outputs`.
* The units of the inputs and results, and why I_nu maps are in Jy/sr:
  :doc:`units`.
* What differs from SIMPLE: :doc:`differences_from_simple`.
* Which SIMPLE version each module comes from, and the port's decisions:
  :doc:`port_notes`.
* Every module, class and function: :doc:`api`.
* How simple-jax is validated against SIMPLE, and how to run the tests:
  :doc:`validation`.
* The layout of the repository, how to build these pages, and the rules for
  changes: :doc:`developer`.

.. toctree::
   :maxdepth: 1
   :hidden:

   inputs
   classes
   outputs
   units
   differences_from_simple
   port_notes
   api
   validation
   developer

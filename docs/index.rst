simple-jax
==========

simple-jax is a JAX port of `SIMPLE <https://github.com/mlujnie/simple>`_, the
Simple Intensity Map Producer for Line Emission (paper:
`ApJ 958 4 <https://iopscience.iop.org/article/10.3847/1538-4357/acfef4>`_,
`arXiv:2307.08475 <https://arxiv.org/abs/2307.08475>`_). It is used like SIMPLE:
``simple_jax.simple_interface.LognormalIntensityMock`` takes SIMPLE's input
dictionary. Its pipeline, ``simple_jax.mock.IntensityMock``, is a set of pure
JAX steps that can be jitted and run for many seeds at once.

**Using simple-jax**

* How to install it, the quickstart step by step, and what happens in a
  mock: :doc:`getting_started`.
* Every key of the input dictionary: :doc:`inputs`.
* What a mock returns (the results of ``run_batch`` and ``simulate``, the
  power spectra and the files): :doc:`outputs`.
* The units of the inputs and results, and why I_nu maps are in Jy/sr:
  :doc:`units`.
* Redshift space: why the mocks do not follow the Kaiser formula, the factor
  sinc(k_par Δ) in the model, and how far mocks and model agree:
  :doc:`rsd`.
* Five conventions that are easy to read differently (what ``redshift`` and
  ``mean_intensity`` mean, the Poisson noise in a light-cone box, the sign
  of the bias, the mean intensity with a flux-limit mesh): :doc:`conventions`.
* The main tutorial, full and partial runs with the jitted pipeline: the
  `simple-jax tutorial notebook <https://github.com/mlujnie/simple-jax/blob/main/examples/simple-jax-tutorial.ipynb>`_.
* SIMPLE's tutorial run with simple-jax's SIMPLE interface: the
  `SIMPLE-interface tutorial notebook <https://github.com/mlujnie/simple-jax/blob/main/examples/simple-interface-tutorial.ipynb>`_;
  every example in the
  `examples README <https://github.com/mlujnie/simple-jax/blob/main/examples/README.md>`_.

**For SIMPLE users and developers**

* How to move a SIMPLE script to simple-jax, and what catches people out:
  :doc:`migrating`.
* What each step of the two classes does, side by side with SIMPLE's
  methods: :doc:`classes`.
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
   :caption: Using simple-jax
   :hidden:

   getting_started
   inputs
   outputs
   units
   rsd
   conventions

.. toctree::
   :maxdepth: 1
   :caption: For SIMPLE users and developers
   :hidden:

   migrating
   classes
   differences_from_simple
   port_notes
   api
   validation
   developer

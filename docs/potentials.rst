Potentials
==========

``SCFPotential``, ``MiyamotoNagaiBasisPotential``, ``AzimuthalHarmonicPotential`` and
``MultiComponentPotential`` share a common
interface -- unit handling (``to_ho_state``, ``period_to_physical``), black-hole
bookkeeping (``add_black_hole``, ``n_black_holes``, and the ``binary``
properties of the snapshot's BH pair, see :mod:`lanfear.binary`), evaluation (``potential``,
``acceleration``, ``core`` for the orbit drivers), ``validate`` and
``plot_potential_plane`` -- implemented once and listed below on each class.

.. automodule:: lanfear.scf_potential
   :members:
   :inherited-members:
   :show-inheritance:

.. automodule:: lanfear.mn_basis_potential
   :members:
   :inherited-members:
   :show-inheritance:

.. automodule:: lanfear.azimuthal_harmonic_potential
   :members:
   :inherited-members:
   :show-inheritance:

.. automodule:: lanfear.multi_component_potential
   :members:
   :inherited-members:
   :show-inheritance:

.. automodule:: lanfear.binary
   :members:

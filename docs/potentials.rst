Potentials
==========

``SCFPotential``, ``MiyamotoNagaiBasisPotential``, ``AzimuthalHarmonicPotential`` and
``MultiComponentPotential`` share a common
interface -- unit handling (``to_ho_state``, ``period_to_physical``), black-hole
bookkeeping (``add_black_hole``, ``n_black_holes``, and the ``binary``
properties of the snapshot's BH pair, see :mod:`lanfear.binary`), evaluation (``potential``,
``acceleration``, ``core`` for the orbit drivers), ``validate`` and
``plot_potential_plane`` -- implemented once and listed below on each class.

Choosing a basis
----------------

.. list-table::
   :header-rows: 1
   :widths: 20 20 14 23 23

   * - Basis
     - Geometry
     - Non-axisymmetric?
     - Use it for
     - Avoid it for
   * - ``SCFPotential`` (Hernquist-Ostriker)
     - Roughly spherical to mildly flattened or triaxial
     - Yes (full l, m)
     - Dark-matter haloes, ellipticals, bulges, merger remnants
     - Thin discs (about 2.5% in-plane error on a thin disc, against about
       0.6% for the Miyamoto-Nagai basis)
   * - ``MiyamotoNagaiBasisPotential``
     - Flattened, axisymmetric
     - No (every term has m = 0)
     - Unbarred discs, axisymmetric disc components, cheap smooth fits
     - Bars, spirals, lopsided discs; profiles a sum of Miyamoto-Nagai terms
       cannot follow (holes, rings, sharp truncations)
   * - ``AzimuthalHarmonicPotential``
     - Anything the (R, z) grid covers
     - Yes (Fourier m <= ``m_max``, with symmetry options)
     - Bars in discs, spirals, gas, any non-axisymmetric flattened system
     - Very few particles, or when smoothness and fit cost matter more than
       freedom of shape (see below)
   * - ``MultiComponentPotential``
     - Mixes the above, one entry per species
     - Depends on its components
     - Real snapshots, e.g. stars ->
       ``azimuthal_harmonic_component(symmetry="bisymmetric")``, gas -> its own
       ``azimuthal_harmonic_component()``, dark matter -> ``scf_component()``
     - --

When the Miyamoto-Nagai basis beats the azimuthal-harmonic one
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For an axisymmetric disc the two are about equally accurate (exponential-disc
test: 1.20% for ``MiyamotoNagaiBasisPotential``, 1.17% for
``AzimuthalHarmonicPotential`` with ``symmetry="axisymmetric"``). The
Miyamoto-Nagai basis is still the better choice when:

- **Smoothness matters.** It is analytic everywhere, with no grid cells and no
  blend into an exterior multipole. The azimuthal-harmonic potential uses
  piecewise-cubic tables and needs tighter integrator tolerances (default
  1e-12 / 1e-11 instead of 1e-10 / 1e-9) for the same energy conservation.
  Quantities sensitive to higher derivatives of the potential, such as
  frequency analysis and chaos indicators, are likely cleaner in the analytic
  field.
- **N is small or the data are noisy.** About 24 coefficients (8 radial x 3
  vertical scales by default) regularise far more strongly than thousands of
  grid-node values.
- **You fit many times.** A fit is an N x 24 particle sum and a small linear
  solve; the azimuthal-harmonic fit costs N x N_nodes ring-kernel evaluations
  plus a k-d tree for the softening.
- **You want no resolution parameters.** There is no grid extent, ``m_max`` or
  softening to choose, so no edge or blend artefacts.
- **You need a strictly axisymmetric reference.** It cannot pick up an m != 0
  term, which makes it the natural null model for testing whether a bar
  changes an orbit-family census.

Use ``MiyamotoNagaiBasisPotential`` when the disc really is smooth and
axisymmetric, especially at low N or when fitting repeatedly; use
``AzimuthalHarmonicPotential`` as soon as a bar, spiral or lopsidedness
matters, or the radial profile is not Miyamoto-Nagai-like.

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

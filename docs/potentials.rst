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
  The tables themselves do not make orbits look chaotic, though: an exact
  barred model tabulated this way gives a 15 times lower median frequency
  drift than fits to a million particles, whose drift hardly depends on the
  grid or the softening (see :doc:`tuning`).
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

The azimuthal-harmonic potential
--------------------------------

``AzimuthalHarmonicPotential`` writes the potential as a Fourier series in
azimuth, ``Phi = sum_m [C_m(R, z) cos(m phi) + S_m(R, z) sin(m phi)]``, and
tabulates each coefficient on a grid in R and z (after Vasiliev 2019). The m = 0
term is the axisymmetric disc, m = 2 and its multiples are the bar and
two-armed spirals, and odd m is lopsidedness. No particles have to be labelled
as belonging to the bar.

.. code-block:: python

   pot = lf.AzimuthalHarmonicPotential.from_particles(
       ps, m_max=6, symmetry="bisymmetric"
   )
   pot.grid                            # nodes, scales and extents (physical units)
   pot.softening_statistics()          # per-particle softening used in the fit
   pot.validate(sampling="plane")      # in the mid-plane; also "particles", "shells"
   pot.harmonic_amplitudes().plot()    # A_m / A_0 and phase against radius
   pot.bar_strength()                  # strength, orientation, length

The series is measured about the z axis, so the disc must lie in the x-y plane
and be centred. In a massive halo that needs ``prepare(species="STAR")``; see "A disc in a massive halo needs its own alignment" in :doc:`preparation`.

**Symmetry.** Each option drops terms the galaxy is assumed not to have, which
also averages away their shot noise:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - ``symmetry``
     - Keeps
     - Use it for
   * - ``"none"`` (default)
     - Every m, cos and sin, both sides of the plane
     - Lopsided, warped or unknown systems
   * - ``"reflection_z"``
     - Every m, the part even in z
     - Most discs
   * - ``"bisymmetric"``
     - Even m, the part even in z
     - **Barred discs.** Sin terms are kept, for twists and spirals
   * - ``"triaxial"``
     - Even m, cos only, the part even in z
     - An idealised bar aligned with x
   * - ``"axisymmetric"``
     - m = 0 only, both sides of the plane
     - Comparison with ``MiyamotoNagaiBasisPotential``

Nothing is chosen for you, and dropping real structure is silent apart from one
case: a symmetry without odd m logs a warning if the particles have a significant
m = 1 term, which often means a wrong centre.

**Grid.** Nodes are evenly spaced in ``asinh(R / radial_scale)`` and
``asinh(z / vertical_scale)``: linear inside the scale, logarithmic beyond it. By
default the scales are a quarter of the median cylindrical radius and the median
``|z|``, and the grid reaches the 99.9th percentile of the spherical radius in
both directions. If you set the extents, keep the grid about as tall as it is
wide. Beyond it the field continues as a multipole expansion, which is only
valid outside the mass, so a low lid just above a disc gives a wrong field there.
Grid and multipole are blended over the last two cells, so the force is
continuous.

**Integration.** The tables are piecewise cubic, and orbits crossing cell
boundaries need tighter tolerances to conserve energy as well as in a smooth
basis. ``analyse_family`` applies them by default (1e-12 / 1e-11, also for a
composite with such a component); ``pot.integration_tolerances`` shows the values.

:doc:`tuning` covers the accuracy to expect and the choice of ``m_max``, grid and
softening. "Barred disc galaxies" in :doc:`usage` is a complete example.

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

Preparing the particle system
=============================

Centring and alignment
----------------------

``prepare()`` recentres on the central black holes by default
(``centre="bh_all"``), in both position and velocity:

1. The shrinking-sphere method is run on all particles (every species, BHs
   included) until the sphere holds 10% of them by number.
2. The BHs inside that sphere are selected. BHs outside it, such as wandering
   BHs or those of a satellite, are ignored for the centring (they are still
   part of the system and of the potential).
3. The origin is put at the centre of mass of the selected BHs. A warning is
   logged if there are more than two.

``centre="bh_massive"`` takes the same selection but centres on its most massive
BH alone (ties go to the first in particle order). Both raise ``ValueError`` if
there is no BH in the sphere, rather than silently falling back.

Systems with no central BH must pass an explicit alternative, typically
``centre="shrinking_sphere"`` (the field particles only, shrunk to 1% of them;
robust to a distant, mass-biasing stream or outlier population; see
``shrinking_sphere_centre()``), or ``centre="field"`` / a species label for a
plain mass-weighted centre. ``centre="BH"`` is the centre of mass of every BH,
wherever it is.

With two central BHs (an SMBH binary), the default ``centre="bh_all"`` puts the
binary's centre of mass at the origin. If the snapshot holds further BHs outside
the central sphere, the same two are treated as the binary when the potential is
built, and the others are attached as separate point masses.

Keep the binary at the origin if it matters to the analysis: orbit pericentres (``r_peri``), and hence the binary-interacting flag, are measured
from the origin, and a warning is logged if the binary's centre of mass is more
than one semimajor axis away from it (see "SMBH binaries" in :doc:`usage`).

``align()`` then rotates the field's principal axes onto x/y/z (longest axis to
x, shortest to z). It diagonalises the shape tensor ``sum m r g(r) u u^T`` of
every field particle (``u = x / r``), weighted by the smooth radial window
``g(r) = exp(-r^2 / 2R^2)``. ``R = window_radius`` defaults to the field
half-mass radius, e.g. ``ps.align(window_radius=5.0)``. The window keeps a
diffuse, often asymmetric envelope or tidal debris from biasing the shape. It
depends on position only, so the axes do not depend on the kinematics.
Earlier versions selected the most bound half of the field by an approximate
energy, which ties the axes to the velocities (and, in a tumbling figure, to
the sense of rotation). This is the same tensor the pattern-speed estimate
uses (see below), so after alignment its principal axes are x, y and z.

**A disc in a massive halo needs its own alignment.** The tensor weights every
field particle by mass, so a dark-matter halo that far outweighs the disc sets
the axes, through its own shape or, if it is round, through shot noise. In
synthetic barred galaxies with 10\ :sup:`5` halo particles, ``prepare()`` left the
disc within 0.1 degrees of the x-y plane when the halo was as massive as the
stars, but tilted it by 3 degrees at 10 times their mass and by 29--65 degrees at
100 times. The bar's pattern speed was then underestimated or not detected.
Everything that refers to z suffers, above all a disc basis. Measure the frame
from the stars instead:

.. code-block:: python

   ps.prepare(species="STAR")   # or several: species=("STAR", "GAS")

The axes and their signs, the pattern speed, the check for a tumbling figure and
the ``"shrinking_sphere"`` centre then use those species only. The whole system
is moved, and the scale radius remains that of all the matter. In the same tests
this left the disc 0.02 degrees from the plane, even at 100 times. ``align()``,
``orient_axes()`` and ``recentre()`` take the same option. The default uses every
field species, and nothing warns when a halo has set the axes, so choose the
species whenever a disc sits in a massive halo.

**A triaxial galaxy in a triaxial halo** needs the same choice, according to whose
orbits you study: ``species="STAR"`` for the stars, ``species="DM"`` for the halo. If
the two are aligned, the axes come out nearly the same either way, though the
pattern speed can still differ. If they are not, neither frame is perfect, because
orbit families follow the axes of the total potential, which then twist with
radius. To see which case applies, prepare the snapshot both ways and compare:

.. code-block:: python

   ps_all = lf.ParticleSystem.from_gadget_hdf5("snapshot.hdf5")
   ps_star = lf.ParticleSystem.from_gadget_hdf5("snapshot.hdf5")
   ps_all.prepare()
   ps_star.prepare(species="STAR")
   cosines = np.abs(np.sum(ps_all.frame.rotation * ps_star.frame.rotation, axis=1))
   np.degrees(np.arccos(np.minimum(cosines, 1.0)))   # between the x, y and z axes

Two axes of similar length are poorly defined, so a large angle between them means
little.

``align()`` fixes which axis is which, but not their signs: +z could point
either way along the short axis, so "prograde" would change meaning from run to
run. The last step of ``prepare()``, ``orient_axes()``, fixes them with half
turns (the frame stays right-handed):

- +z points along the pattern speed if the figure rotates (``reference="pattern"``),
  otherwise along the net angular momentum of the field (``"spin"``);
- +x points along the net ``L_x`` (any minor-axis rotation).

``"auto"`` (the default) picks ``"pattern"`` when the pattern speed has a z
component. The net angular momenta use the same smooth window as ``align()``.
If a net ``L_z`` (spin reference) or ``L_x`` is below 3 times its Poisson
uncertainty, a warning says the sign of that axis is arbitrary. The choice is
recorded as ``ps.orientation`` and carried into ``res.orientation``.
A pattern speed given to ``prepare()`` refers to the frame before this step and
is rotated with the particles, so its components can change sign.

.. code-block:: python

   ps.prepare()                    # orient="auto"
   ps.prepare(orient="spin")       # +z along the net spin even if rotating
   ps.prepare(orient=None)         # leave the axis signs arbitrary
   ps.orientation                  # "pattern", "spin" or None

Frame tracking
--------------

``ps.frame`` (an ``lf.Frame``) records how the current coordinates relate to the
input frame: the coordinates the system was created with, i.e. for a loaded
snapshot the ones read from the file in physical units. A point maps as
``x = R (x_in - c)`` and ``v = R (v_in - c_v)``. ``recentre()``, ``align()``
and ``orient_axes()`` update it as they move the particles, and ``select()``
carries it over. ``analyse_family()`` stores it as ``res.frame``, which is
saved with the results.

This lets quantities computed in separate sessions be checked to refer to the
same frame. That matters because ``align()`` picks the axis signs arbitrarily:
re-preparing a snapshot with different settings could flip the axes, and
prograde with them.

.. code-block:: python

   ps.frame.centre, ps.frame.velocity, ps.frame.rotation
   ps.frame.to_frame(pos_in, vel_in)       # input -> analysis frame
   ps.frame.from_frame(ps.pos, ps.vel)     # analysis -> input frame
   res.frame.matches(ps.frame)             # same frame (to a tolerance)?

Figure rotation
---------------

A non-axisymmetric figure (a bar, a tumbling triaxial remnant) may rotate as a
whole at a **pattern speed** ``Omega``. ``prepare()`` estimates it by default
and stores it on ``ps.pattern_speed``, a (3,) angular-velocity vector in the
aligned frame, in physical units (velocity unit / length unit, e.g. km/s/kpc).
Every potential built from the system inherits it (``pot.pattern_speed``), and
rotates rigidly at that rate during orbit integration:

.. code-block:: python

   ps.prepare()                          # pattern_speed="estimate" (default)
   ps.prepare(pattern_speed="none")      # static figure
   ps.prepare(pattern_speed=12.0)        # about the short axis, sense of input +z
   ps.prepare(pattern_speed=[0, 0, 12])  # angular-velocity vector, input frame

   est = ps.estimate_pattern_speed()     # the estimate and its diagnostics
   est["pattern_speed"], est["uncertainty"], est["significant"]

   pot = lf.SCFPotential.from_particles(ps, n_max=18, l_max=7)
   pot.pattern_speed                     # inherited; may be reassigned, e.g.
   pot.pattern_speed = "none"            # integrate in a static potential

A **given** pattern speed refers to the snapshot's own (input) frame, the only
frame whose axis signs you know: ``align()`` picks the sign of each principal
axis arbitrarily, so ``prepare()`` rotates the given value with the particles
and the figure keeps its sense of rotation relative to the matter. A number is
kept exactly along the aligned short axis, signed by whether the input +z
lands on aligned +z or -z (a warning is logged if the input z is more than 60
degrees from the short axis; give a vector then).

**Estimate.** ``estimate_pattern_speed()`` works from a single snapshot. It
uses **every** field particle, weighted by a smooth radial window
``g(r) = exp(-r^2 / 2R^2)`` (``R = window_radius``, by default the field
half-mass radius), through the shape tensor ``T = sum m r g(r) u u^T``
(``u = x / r``). The particle velocities give the tensor's exact instantaneous
rate of change ``dT/dt``, and a rigidly rotating figure has
``dT/dt = [Omega x, T]``. In the principal frame (eigenvalues ``lambda_i``)
each component follows as ``Omega_k = (dT/dt)_ij / (lambda_i - lambda_j)``, for
``(i, j, k)`` cyclic. This is the three-dimensional form of the moment method
of Dehnen, Semczuk & Schönrich (2023).

Two choices make the estimate unbiased for a steady figure:

- **No selection by velocity.** Splitting each velocity into ``Omega x x`` and
  the rotating-frame velocity, the estimate is ``Omega`` plus a streaming term.
  That term is the window-weighted divergence of the steady rotating-frame
  flow and averages to zero, but only if particles are not chosen by anything
  that depends on velocity. An earlier version used the most bound half by
  *inertial* energy. The inertial energy depends on velocity and is not
  conserved in a tumbling figure, and the selection favoured particles moving
  against the rotation, which biased the estimate low (by ~10-40% in steady
  tumbling test populations).
- **A smooth window, not a hard edge.** A hard aperture (``r < R``) leaves a
  flux term through its surface, which bar-like streaming does not cancel.
  The ``1/r`` factor in the weight makes each particle's contribution to
  ``dT/dt`` its mass times a velocity, bounded at both small and large radius.

Further properties:

- Ordered streaming in a figure that does not tumble leaves the density, and
  so ``T``, unchanged, and gives no signal.
- Each component has a Poisson uncertainty from the particle-to-particle
  scatter. A component below ``significance`` (default 3) times its
  uncertainty is set to zero. ``prepare()`` keeps the uncertainty of each
  component (in the aligned frame) as ``ps.pattern_speed_sigma``, also when
  every component was dropped, so it bounds an undetected rotation. The
  potentials inherit it as ``pot.pattern_speed_sigma`` (cleared if the pattern
  speed is reassigned) and the orbit results as ``res.pattern_speed_sigma``. It
  is ``None`` when the pattern speed was given rather than estimated.
- Rotation about an axis of symmetry (``lambda_i`` close to ``lambda_j``) is
  undefined, so it is always dropped. A spherical, axisymmetric or
  non-tumbling system therefore ends up with a zero pattern speed and a static
  potential.
- The estimate assumes steady, rigid rotation. When a pattern speed is found,
  it is compared with ``ps.pattern_speed_profile()``, the same estimator in
  overlapping log-normal radial shells (0.25, 0.5, 1 and 2 window radii by
  default). A ``WARNING`` is logged if any shell disagrees by more than
  ``significance`` times its uncertainty: the figure rotates differentially,
  or is still changing shape (e.g. a young merger remnant), so a single
  pattern speed is only an average. The profile is returned as
  ``est["profile"]``.

.. code-block:: python

   est = ps.estimate_pattern_speed(window_radius=5.0)   # explicit window scale
   prof = ps.pattern_speed_profile(radii=[1, 2, 4, 8])  # Omega in radial shells
   prof["radius"], prof["pattern_speed"], prof["uncertainty"]

**Is the figure rotating?** Measure the stars and the halo separately: in a
massive halo, an estimate from all the matter describes the halo. Use the tensor
estimate above, unless the galaxy is a barred disc (next paragraph).

.. code-block:: python

   ps.prepare(species="STAR")
   for species in ("STAR", "DM"):
       est = ps.select(ps.species_mask(species)).estimate_pattern_speed()
       print(species, est["pattern_speed"], est["pattern_speed_uncertainty"])
       print(est["significant"])   # about the long, intermediate and short axes
       if est["profile"] is not None:             # only if rotation was detected
           print(est["profile"]["pattern_speed"])   # in radial shells

- **Significant:** the speed should be similar in every shell. A strong trend with
  radius means that the figure does not rotate rigidly, that it is still settling,
  or only that the shells are noisy.
- **Not significant** does not prove that the figure is static. Three times the
  uncertainty is roughly the fastest rotation that could have been missed.
- Stars that stream around inside a static figure are not figure rotation, and do
  not produce a signal.

A second snapshot is the best test. Prepare both with the same species and see how
far the long axis has turned about the short one:

.. code-block:: python

   # ps1, ps2: the two snapshots, each after prepare(species="STAR")
   x1, x2, z = ps1.frame.rotation[0], ps2.frame.rotation[0], ps1.frame.rotation[2]
   angle = np.arctan2(np.cross(x1, x2) @ z, x1 @ x2)
   angle = (angle + np.pi / 2) % np.pi - np.pi / 2   # an axis has no direction
   omega = angle / dt   # km/s/kpc about ps1's z, for dt in kpc/(km/s) = 0.978 Gyr

This needs a clearly longest axis, a short axis that stays put, and snapshots
close enough that the figure turns by less than 90 degrees between them.

As an example, take a synthetic galaxy whose stellar figure turns at 6 km/s/kpc
inside a static triaxial halo, 30 times more massive and twisted by 40 degrees.
``prepare()`` put the long axis 41 degrees from that of the stars and found no
rotation. ``prepare(species="STAR")`` gave 9.4 +- 1.6, and its shells fell from 17 to
5 with radius although the true rotation was rigid. The two-snapshot angle gave
6.0, in a noise-free setting. Do not rely on one marginal detection.

To see whether the uncertainty matters for the classification, run
``lf.pattern_speed_sensitivity(pot, ps)``, which reports how many orbit labels change
when the pattern speed shifts by its uncertainty. If the stars and the halo turn at
clearly different speeds, only one can be modelled (see "One pattern speed only"
below): use the stars' for stellar orbits.

**Barred discs: the harmonic method.** ``estimate_pattern_speed()`` assumes one
rigid figure. In a barred disc the spiral arms beyond the bar usually rotate
more slowly, and the tensor estimate then blends the two speeds.
``prepare(pattern_speed_method="harmonic")`` instead measures the bar alone,
about the short axis:

.. code-block:: python

   ps.prepare(pattern_speed_method="harmonic")   # the bar's speed (z only)

   prof = ps.harmonic_pattern_speed(m=2)         # Omega_2 in cylindrical shells
   prof.radius, prof.pattern_speed, prof.uncertainty, prof.amplitude, prof.noise
   prof.plot()

   bar = ps.bar_region()                         # what prepare() uses
   bar.pattern_speed, bar.uncertainty, bar.plateau_radius, bar.phase_constant_radius

``harmonic_pattern_speed(m)`` applies the same continuity idea to the density
harmonic ``c_m = sum m w(R) exp(-i m phi)`` in smooth log-normal cylindrical
shells: its exact rate of change from the velocities gives the m-fold pattern's
speed ``Omega_m = -Im(dc_m/dt / c_m) / m`` and growth rate
``Re(dc_m/dt / c_m)`` in each shell, with Poisson uncertainties. Where the
amplitude ``A_m / A_0`` is not well above its shot-noise level there is no
pattern and the speed means nothing (``prof.significant()``). A bar gives a
plateau of constant ``Omega_2``, slower arms a lower ``Omega_2`` beyond it.

``bar_region()`` reads the bar off the m = 2 profile. From the shell where the
amplitude peaks it moves outwards while ``Omega_2`` stays the bar's (the
**plateau radius**) and, separately, while the m = 2 phase stays constant (the
**phase-constant radius**). Arms that start at the bar's end at its speed extend
the plateau but twist the phase, so both are reported. The bar's speed is the
mean over the plateau shells at or inside the amplitude peak: further out the
shells overlap the arms (on a synthetic bar with arms at half its speed, using
them biased the speed low by ~5%). Its uncertainty is the smallest shell's,
scaled up by the shells' excess scatter, if any.

With the harmonic method ``ps.pattern_speed`` is ``(0, 0, Omega_bar)`` and
``ps.pattern_speed_sigma`` is ``(NaN, NaN, sigma)``: only the z component is
measured. Without a significant rotating m = 2 pattern the pattern speed is
zero. The method measures about z, so the disc must lie in the x-y plane. In a
massive halo, use ``ps.prepare(species="STAR", pattern_speed_method="harmonic")``
("A disc in a massive halo" above), which also keeps the halo's noise out of the
measurement. Passing ``species="STAR"`` only to ``bar_region`` afterwards does not
repair a tilted frame.

**One pattern speed only.** A potential rotates rigidly at a single
``pattern_speed``, and in a ``MultiComponentPotential`` so does every component.
Whatever is not axisymmetric is carried round at that speed: the bar, but also
spiral arms, any response in the gas, and any triaxiality of the halo. The m = 0
part is unaffected, since it looks the same however it is turned. Orbits inside
the bar are therefore described well, while those that pass through slower arms
feel them at the wrong speed, most seriously near corotation and beyond. To see
how far the assumption holds, compare ``Omega_2`` beyond the bar with the bar's:

.. code-block:: python

   bar = ps.bar_region(species="STAR")
   prof = ps.harmonic_pattern_speed(m=2, species="STAR")
   beyond = prof.significant() & (prof.radius > bar.phase_constant_radius)
   prof.radius[beyond], prof.pattern_speed[beyond], prof.amplitude[beyond]

If the speeds differ there and the amplitude is not small, treat orbits that
reach those radii with caution. A bar that slows down or grows during the
integration is not represented either.

**Checking the halo.** A halo whose particles stream more slowly than the stars is
no problem: the potential depends only on where the mass is. What matters is
whether the halo's *shape* turns at a different speed. A halo that is round, or
symmetric about z, looks the same however it is turned, but a triaxial one is
carried round at the bar's speed. Measure its m = 2 pattern in the same way:

.. code-block:: python

   halo = ps.harmonic_pattern_speed(m=2, species="DM")
   ok = halo.significant()
   halo.radius[ok], halo.pattern_speed[ok], halo.amplitude[ok]   # against bar.pattern_speed

- **Nothing significant, or very small amplitudes:** there is no m = 2 shape to
  worry about.
- **Significant at the bar's speed:** probably the halo's response to the bar, which
  the single pattern speed describes correctly. Expect this near the bar.
- **Significant at another speed:** the halo's shape is carried round wrongly. This
  matters most at large radii, where the halo dominates, and for the orbits of
  the dark matter itself.

In the last case, fit only the axisymmetric part of the halo, which the rotation
leaves unchanged:

.. code-block:: python

   "DM": lf.azimuthal_harmonic_component(m_max=0, symmetry="axisymmetric")

This keeps the flattening of the halo and drops its triaxiality. That is a
reasonable approximation if the halo turns much more slowly than the bar, since
its shape then sweeps past in the bar's frame and largely averages out. For a
synthetic halo with ``b/a = 0.7`` the mean radial force in the plane stayed within
1% of the SCF fit's at 20--40 kpc and 3% at 5 kpc, while the 2--5% variation with
azimuth disappeared. The effect on orbits has not been tested. Pass ``subsample=``
if a halo with many particles makes the fit slow.

The check does not detect a halo that is tilted against the disc, whose tilt
would also be carried round at the bar's speed.

**Integration.** Orbits are always integrated in the inertial frame, in the
rotating potential ``Phi(R(t)^T x)``, so a zero pattern speed runs the very
same code as a static potential. Every orbit quantity is measured in the
**co-rotating frame** of the figure, where the potential is static and a
regular orbit is a steady 3-torus. This covers the summary columns, the
fundamental frequencies and ``ParticleTrajectory``:

- Positions are the body-frame ones; velocities are ``dx_b/dt``.
- Angular momenta are ``x_b x dx_b/dt``. The exception is the ``Lin_*``
  summary columns: the mean (``Lin_x_mean``, ...) and second moments
  (``Lin_xx``, ``Lin_xy``, ...) of the **inertial** angular momentum ``x x v``,
  in inertial components. Those match the aligned frame at t = 0, so the
  columns project exactly onto any fixed direction there, such as a net spin
  measured from the particles. For a static figure they equal ``L*_mean``.
- Resonances are resonances with the pattern.
- Some quantities convert exactly to the inertial frame. About the axis of
  the pattern speed (e.g. z), the planar spectrum ``res.planar_lines[:, 2]``
  (signal ``x_b + i y_b``) is the inertial one shifted by ``-|Omega|``, and the
  unwrapped azimuth ``phi_z_net`` is the inertial one minus
  ``|Omega| t_total``. The radial frequency (``radial_frequency``) is the same
  in both frames. ``res.azimuthal_frequency("inertial")`` and
  ``res.azimuth_net("inertial")`` apply these conversions (about the pattern
  axis only; ``res.pattern_axis()`` rejects a pattern speed more than 5 degrees
  from every principal axis).
- ``res.pattern_speed_ratio()`` gives each circulating orbit's own
  ``epsilon = |Omega| / |Omega_phi|``, with ``Omega_phi`` its inertial
  azimuthal frequency, and ``res.pattern_locked(tol=1e-3)`` flags orbits that
  are fixed in the inertial frame (``|Omega_phi| < tol |Omega|``). On rotating
  test models the locked and unlocked orbits are separated by a clear gap at
  about ``1e-3``.
- A box orbit in a tumbling figure precesses steadily, so over a long window
  it *winds* about the rotation axis (``res.winding_circulation()`` close to
  1) although it passes the centre on every oscillation; its precession is slow
  compared with its radial motion and it has no hole
  (``res.hole_fraction()``).
- The ``energy0``/``energy_mean``/``energy_drift`` columns and
  ``ParticleTrajectory.energy`` hold the **Jacobi integral**
  ``E_J = E - Omega . L``, which a rotating potential conserves. It reduces to
  the energy for a static one.

**Classification of a rotating figure.** ``classify()`` applies three
rotating-figure rules (none of them touches a static potential):

- **Precessing boxes.** A box precesses steadily about the rotation axis of a
  tumbling figure, so it winds about that axis and its angular momentum there
  keeps one sign most of the time (``circ_a`` up to ~0.8). It still passes
  close to the centre, so circulation about the rotation axis only counts if
  the orbit also keeps clear of it: ``res.hole_fraction()`` above
  ``hole_thresh`` (default 0.03). ``classify(hole_thresh=0)`` turns the cut
  off.
- **Rosettes** compare the inertial azimuthal frequency of a loop about the
  rotation axis with its out-of-plane frequency, because the frame rotation
  shifts the in-plane body-frame frequencies.
- **Pattern-locked orbits** (``res.pattern_locked()``) are never rosettes
  (``classify(pattern_lock_tol=None)`` disables the check).

On tumbling perfect ellipsoids (:doc:`tuning`) lanfear's families of the
regular orbits agree with the reference ones for 96% (corotation at 16
half-mass radii), 96% (8) and 88% (4) of orbits. Treat the families of a
strongly rotating figure, in particular near corotation, with care.

**Resonances with the pattern.** Orbits that go round the rotation axis
(loops about it, boxes winding steadily about it, ``winding_thresh`` 0.9,
such as a bar's x1 orbits, whose shape is a box because they pass close to
the centre, and librating orbits; not loops about another axis) get ``cls.pattern_resonance``
(``lf.PatternResonance``) from the radial frequency ``Omega_R`` and the
body-frame azimuthal frequency ``Omega_phi,body = Omega_phi - Omega``, each
condition accepted within ``pattern_tol`` (default 1) frequency resolutions
``2 pi / t_total``:

- ``corotation``: ``Omega_phi,body = 0``. For a librating orbit this means it
  is trapped around L4/L5 (``cls.corotation_trapped``); a loop tagged
  ``corotation`` is simply near-circular at the corotation radius.
- 2:1, ``Omega_R = 2 |Omega_phi,body|``: the closed loops of a bar-like figure
  and the orbits trapped around them. Prograde in the body frame they are
  ``x1`` (elongated along the long axis) or ``x2`` (across it); retrograde
  they are ``x4`` if retrograde in the inertial frame too, otherwise ``olr``
  (outer Lindblad resonance).
- ``ultraharmonic``: 4:1.
- ``unresolved``: ``Omega_R`` or ``Omega_phi,body`` completes fewer than
  ``pattern_cycles`` (3) cycles in the window.

On the rotating test models the ratio ``Omega_R / |Omega_phi,body|`` has a
sharp spike at exactly 2. Placing the same tolerance window at a non-resonant
ratio (2.12) suggests the 2:1 tags are 60--90% genuine (most at faster
rotation), but the 4:1 tag is close to chance level except in fast-rotating
triaxial figures; corotation-trapped (librating) orbits stand far above
chance. The tags are off for a static figure.

**Reliability flags.** Two per-orbit flags mark labels to treat with care:

- ``cls.unresolved``: a frequency one of the orbit's labels depends on (an
  active axis fundamental, the azimuthal frequency giving a loop's sense, or the
  frequencies of the pattern-resonance test) completes fewer than
  ``resolution_cycles`` (3) cycles in the window. On the rotating test models it
  grows from 3--4% (static) to roughly half of all orbits at a corotation radius
  of 1.2 half-mass radii.
- ``cls.near_corotation``: the orbit's own ``epsilon = |Omega| / |Omega_phi|``
  (``cls.pattern_speed_ratio``, from ``res.pattern_speed_ratio()``) lies in
  ``corotation_band`` (default ``(0.5, inf)``: at or beyond corotation, see
  :doc:`tuning`). ``epsilon`` is also
  available to ``cls.fractions_by(edges, quantity="pattern_speed_ratio")``.

``cls.regularity`` (``lf.Regularity``) keeps the reason an orbit's family label
is ``irregular``: ``irregular`` (more than three base frequencies) or
``diffusing`` (frequency diffusion above ``diffusion_threshold``).

**Sensitivity to the pattern speed.** The estimated pattern speed has an
uncertainty (``ps.pattern_speed_sigma``, inherited by the potential).
``lf.pattern_speed_sensitivity`` re-integrates a random subsample at
``Omega - n sigma``, ``Omega`` and ``Omega + n sigma`` about the rotation axis
and reports which labels change. When no rotation was detected (pattern speed
set to zero) it tests ``+-n sigma`` about z, i.e. whether an undetected rotation
would matter. It runs under MPI like ``analyse_family`` and restores the
potential's pattern speed afterwards.

.. code-block:: python

   sens = lf.pattern_speed_sensitivity(pot, ps, n_sigma=1.0, subsample=2000)
   sens.flip_fractions     # {"labels": ..., "shape": ..., "sense": ..., "any": ...}
   sens.flipped            # (n,) family label or runaway status changes
   sens.classifications    # the three classifications (minus, nominal, plus)

**Runaways.** Stars whose velocities do not suit the rotating potential
(typically beyond corotation) can leave the system altogether.
``res.runaway`` flags orbits whose maximum radius exceeds ``runaway_factor``
(default 10) times the larger of their initial radius and the system radius
(99.9th percentile of the initial radii). ``analyse_family`` logs a
``WARNING`` with their number. Their labels would be meaningless, so
``classify()`` and the probabilistic classifier leave them out **by default**.
The classification then holds fewer orbits than the results: match the two by
particle ID (``cls.ids``), or classify ``res.drop_runaways()`` so both hold the
same orbits. ``classify(drop_runaways=False)`` keeps every orbit (with a
warning). The flag works for static potentials too, where it catches unbound
stars.

.. code-block:: python

   res.runaway                                 # (N,) bool: r_max > factor * max(r0, system radius)
   res.runaway_factor = 20.0                   # may be changed after integration
   cls = res.classify()                        # runaways excluded (default)
   kept = res.drop_runaways()                  # results aligned with cls
   cls_all = res.classify(drop_runaways=False) # every orbit, one label each

**Integration length.** ``n_periods`` counts each orbit's local circular
period, but near corotation its frequencies in the co-rotating frame, where it
is analysed, tend to zero: its body-frame period
``2 pi / |Omega_c - |Omega||`` (summary column ``body_period``; the worst case,
a prograde circular orbit) can be many inertial periods long, and
``n_periods`` inertial periods would leave the frequency analysis unresolved.
For a rotating figure, ``analyse_family`` therefore lengthens each orbit's
window by the power of two nearest to ``body_period / period``, so that it
spans at least ``n_periods / sqrt(2)`` body-frame periods as well, with
``n_samples`` raised by the same factor (so the sampling interval is
unchanged), up to ``max_body_period_factor`` (default 8; 1 disables it).
Orbits with ``|Omega| / Omega_c`` below ~0.3 are not lengthened. The
``t_total`` column records the actual length, and
``res.body_periods_integrated`` the body-frame periods covered; orbits so close
to corotation that the cap was reached are logged with a ``WARNING``. The cost
grows with the fraction of orbits near corotation.

.. code-block:: python

   res = lf.analyse_family(pot, ps, n_periods=50, max_body_period_factor=8)
   res.body_periods_integrated                 # (N,) body-frame periods covered

Black holes are part of the figure. A combined binary at
the centre is unaffected, but an off-centre black hole co-rotates rigidly with
the figure (a warning is logged).

**Heuristic check.** If the pattern speed ends up zero (``"none"``, or no
significant rotation measured), ``prepare()`` runs the kinematic heuristic
``ps.detect_figure_rotation()``. It logs a ``WARNING`` if the figure
nevertheless looks like it is tumbling: a non-axisymmetric figure with
significant ordered rotation about its short axis. The method returns the axis
ratios, the rotation measure ``|v_rot|/sigma`` and the short axis. Skip it with
``ps.prepare(check_figure_rotation=False)``.

Units
-----

The SCF core works in Hernquist-Ostriker units: ``G = M_field = scale_radius =
1``. The scale radius is estimated from the field half-mass radius as
``r_half / (1 + sqrt(2))`` (exact for a Hernquist profile). The Python layer
converts physical coordinates to/from HO units; black-hole masses and positions
are supplied in physical units and normalised internally.

``MultiComponentPotential`` fits each species its own ``SCFPotential``,
``MiyamotoNagaiBasisPotential`` or ``AzimuthalHarmonicPotential`` (each with its own scale radius and field mass) and then
superposes them in one shared HO unit system -- by default the Hernquist-style
scale radius of every species' field particles combined, so a single-species
system reduces exactly to that component's own result. See the class
docstring for the full unit-reconciliation derivation; pass ``length_unit=``
to override the default.

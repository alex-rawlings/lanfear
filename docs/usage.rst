Usage
=====

This page walks through the full pipeline in one script. The central black hole
is handled specially: an SCF basis cannot represent a point mass, so the
potential is expanded over **everything except the BH**, and the BH is
re-attached afterwards as a softened point mass **at its actual position**
(which need not be the origin). A snapshot with two BHs may hold an SMBH
binary; see `SMBH binaries`_ below.

Everything is available on the top-level package (``import lanfear as lf``).
See :doc:`loading` for reading snapshots (selections by particle ID, physical
units, periodic boxes, parallel reading), :doc:`preparation` for centring,
alignment and units, :doc:`running` for
MPI, logging and progress output, :doc:`tuning` for choosing the potential
orders, the chaos threshold and the integration length, and
:doc:`probabilistic_classification` for the probability of each orbit's labels
under its measurement errors.

Quickstart
----------

.. code-block:: python

   import lanfear as lf

   ps = lf.ParticleSystem.from_gadget_hdf5("snapshot.hdf5")   # Gadget-3/4, physical units
   #   One halo of a snapshot too large for memory (e.g. a cosmological box),
   #   streamed in chunks by 16 processes and unwrapped across the box edges:
   #   ps = lf.ParticleSystem.from_gadget_hdf5("snap_099.hdf5", ids=halo_ids, n_workers=16)
   ps.prepare()             # recentre (CoM of the central BHs), align (windowed shape tensor of the field), scale radius, pattern speed
   #   ps.prepare(pattern_speed="none")   # static figure instead (see "Figure rotation" in the preparation docs)

   # Spherical-ish systems: Hernquist-Ostriker basis.
   pot = lf.SCFPotential.from_particles(ps, n_max=18, l_max=7)
   # Flattened / disc-like systems: Miyamoto-Nagai disc basis (same interface).
   #   pot = lf.MiyamotoNagaiBasisPotential.from_particles(ps, n_radial=10, n_vert=3)
   # Bars, spirals and other non-axisymmetric discs: azimuthal harmonics; see
   # "Barred disc galaxies" below.
   #   pot = lf.AzimuthalHarmonicPotential.from_particles(ps, m_max=6, symmetry="bisymmetric")
   #
   # A system built from physically distinct species -- e.g. a stellar disc
   # embedded in a dark-matter halo -- gets an independent fit PER SPECIES,
   # superposed into one potential (exact, since Poisson's equation is linear).
   # Every species present in the snapshot needs an explicit spec; there is no
   # default potential type, since guessing wrong would silently fit badly:
   #   pot = lf.MultiComponentPotential.from_particles(
   #       ps,
   #       components={
   #           "STAR": lf.mn_basis_component(n_radial=8, n_vert=3),
   #           "DM": lf.scf_component(n_max=18, l_max=7),
   #       },
   #   )
   #   pot.validate_component("DM")   # goodness-of-fit of one species alone
   #   pot.validate().for_species("STAR")  # composite error at STAR probes; the
   #   # direct sum softens each species at its own neighbour spacing
   #
   # Two distinct populations stored as one particle type (a classical bulge
   # among the stars) can be split first; see "Splitting a species" below:
   #   ps = ps.relabel_species(np.isin(ps.ids, bulge_ids), "BULGE")
   result = pot.validate()                       # analytic potential vs direct sum
   print(result)                                 # median / p90 / worst rel. error
   assert result.passed(tolerance=0.02)

   # Unsure how to pick n_max / l_max? Sweep them and watch the error converge:
   sweep = lf.SCFPotential.truncation_convergence(
       ps, n_max_values=[2, 6, 12, 18], l_max_values=[0, 2, 4, 6]
   )
   sweep.plot()                                  # median error vs n_max and vs l_max

   # Evaluate (HO units) at physical coordinates:
   phi = pot.potential([[1.0, 0.0, 0.0]])
   acc = pot.acceleration([[1.0, 0.0, 0.0]])

   # The potential is built from ALL particles, but integration can be restricted
   # to a spatial region: `radius_mask` composes with `select` like `species_mask`.
   inner = ps.select(ps.radius_mask(r_max=10.0))         # subset within r
   res = lf.analyse_family(pot, inner, family="STAR")    # only inner stars integrated
   #   combine masks: ps.select(ps.species_mask("STAR") & ps.radius_mask(10.0))

   # Integrate every star for 50 orbital periods and frequency-analyse it
   # (fundamentals + spectral lines per axis, in one pass; MPI-distributed if
   # launched under srun/mpirun, otherwise serial). The potential rotates at
   # pot.pattern_speed; everything is measured in the co-rotating frame:
   res = lf.analyse_family(pot, ps, family="STAR", n_periods=50, n_lines=4)
   if res is not None:                           # None on non-root MPI ranks
       res.pattern_speed                         # (3,) figure angular velocity used
       print(res.column("energy_drift"))         # per-orbit summary columns (E_J drift if rotating)
       print(res.column("r_peri"))               # pericentre (HO), resolved by every integrator step
       print(lf.SUMMARY_COLUMNS)                 # available quantities
       good = res.ok                             # status == 0
       res.runaway                               # (N,) bool: left the system (see preparation docs)
       res.body_periods_integrated               # (N,) co-rotating-frame periods covered

       res.fundamentals        # (N, 3) signed fundamental frequency per axis (HO)
       res.lines               # (N, 3, n_lines, 2) leading (freq, amp) per axis
       res.frequency_ratios    # (N, 2) |w_x|/|w_z|, |w_y|/|w_z|

       # Signed lines of the planar signals y+iz, z+ix, x+iy (about x, y, z):
       # positive for circulation in the sense of positive L about that axis.
       # About the pattern-speed axis, the inertial spectrum is this + |Omega_p|.
       res.planar_lines        # (N, 3, n_lines, 2) signed (freq, amp)
       res.column("phi_z_net")         # unwrapped azimuth swept about z (rad)
       res.column("phi_z_range")       # its max - min (< 2 pi: librating)
       res.column("radial_frequency")  # |w_R| from r + i v_r/w0 (frame-independent)
       res.column("radial_cycles")     # radial cycles in the window
       res.column("Lin_z_mean")        # inertial <L_z> (also Lin_xx, Lin_xy, ...: <L_i L_j>)
       res.frame                       # analysis frame vs snapshot (see preparation docs)

       # Co/counter-rotation relative to a chosen reference (see rotation_sense docs):
       res.add_reference(ps.reference_spin(family="STAR", radius=5.0, potential=pot))
       res.rotation_sense("STAR_r<5")  # (N,) RotationSense: co, counter, perpendicular, ...
       cls = res.classify(references="all")           # adds "rotation_sense:<name>" schemes
       cls.crosstab("family", "rotation_sense:STAR_r<5", particles=ps)  # mass per family/sense
       res.add_reference(ps.reference_spin_profile(family="STAR", potential=pot))  # local: "STAR_local"

       # Frame-aware diagnostics built on them (HO units; per axis x, y, z):
       res.winding_circulation()       # (N, 3) |phi_net| / phi_range: ~1 steady winding
       res.azimuthal_frequency()       # (N, 3) signed circulation frequency (body frame)
       res.azimuthal_frequency("inertial")  # about the pattern axis only (others NaN)
       res.hole_fraction()             # (N, 3) rho_min / r_mean
       res.frequency_resolution        # (N,) 2 pi / t_total
       res.resolved(res.column("radial_frequency"), k=3)   # >= 3 cycles in the window
       res.pattern_speed_ratio()       # (N,) |Omega_p| / |Omega_phi,inertial| (0 if static)
       res.pattern_locked()            # (N,) orbits fixed in the inertial frame

       # Laskar frequency diffusion |w2 - w1|/|w1| between the first and second
       # halves of each integration: ~0 for regular orbits, large for chaotic ones.
       res.diffusion           # (N, 3) per axis (NaN where not measurable)
       res.diffusion_rate()    # (N,) max over the axes that actually oscillate

       # Integration is expensive -- save the results and reload later without
       # re-integrating (a compact .npz holding everything OrbitResults needs):
       res.save("orbits.npz")
       res = lf.OrbitResults.load("orbits.npz")   # resume classification/plotting

       # Classify into orbit families (pi-box / tube / rosette / boxlet /
       # irregular ...). An orbit whose spectrum needs > 3 base frequencies is
       # labelled `irregular` (Frigo et al. 2021) -- a likely-chaotic candidate.
       # Orbits whose frequencies drift by more than `diffusion_threshold` (default
       # 0.1) between the two integration halves are also labelled `irregular`.
       # Check np.log10(res.diffusion_rate()) first: lower the cut (e.g. 1e-2) to
       # catch weakly chaotic orbits, or pass None to disable it.
       #   cls = res.classify(diffusion_threshold=1e-2)
       cls = res.classify()
       cls.labels              # (N,) lf.OrbitClass values
       cls.names               # (N,) family name strings
       cls.counts()            # {family_name: count}
       cls.shape               # (N,) lf.OrbitShape: box / tube type / rosette,
                               #   before the irregular override (chaotic orbits keep one)
       cls.shape_names         # (N,) shape name strings
       cls.sense               # (N,) lf.OrbitSense: prograde / retrograde for loops
                               #   (about their axis, in the frame fixed by
                               #   ps.orient_axes; see cls.orientation), none for
                               #   boxes; locked / librating in rotating figures
       cls.sense_names         # (N,) sense name strings
       cls.pattern_resonance   # (N,) lf.PatternResonance (rotating figures only):
                               #   corotation / x1 / x2 / x4 / olr / ultraharmonic /
                               #   unresolved / none
       cls.corotation_trapped  # (N,) librating at corotation (around L4/L5)
       cls.regularity          # (N,) lf.Regularity: regular / irregular / diffusing
       cls.unresolved          # (N,) a label rests on a frequency with < 3 cycles
       cls.near_corotation     # (N,) |Omega_p| / |Omega_phi| within corotation_band (>= 0.5)

       # Named families combine all the labels with an ordered rule table
       # (lf.FAMILY_TABLE; first match wins, "other" if none), e.g. "x1",
       # "banana", "prograde_short_axis_tube", "corotation_trapped":
       cls.family_name_array   # (N,) family names
       cls.counts("family")    # every method that takes `scheme` works on any
       cls.mask("x1", scheme="family")       # label: "class" (default), "family",
       cls.plot_class_fractions(edges, scheme="family")  # "shape", "sense",
       cls.view("sense").counts()             # "pattern_resonance", "regularity",
                                              # "boxlet"
       cls.inconsistencies()   # counts of impossible label combinations (all 0)

       # A custom table, e.g. one bar-supporting family:
       table = (lf.FamilyRule("bar", resonance=(lf.PatternResonance.X1,)),) + lf.FAMILY_TABLE
       cls = res.classify(family_table=table)

       # Boxlets are subdivided by their resonance n.w = 0 (lf.BoxletType):
       # banana 1:2, fish 2:3, pretzel 3:4 (two-axis, named by the in-plane
       # frequency ratio), other planar ratios, and spatial (three-axis) ones.
       cls.boxlet_type         # (N,) lf.BoxletType (NONE for non-boxlets)
       cls.boxlet_names        # (N,) e.g. "banana_xz", "1:3_xy", "resonant_1_-2_1"
       cls.boxlet_plane        # (N,) axis normal to a two-axis resonance (-1 otherwise)
       cls.boxlet_elongation   # (N,) long axis of the boxlet
       cls.boxlet_closed       # (N,) two independent resonances: a periodic orbit
       cls.boxlet_counts()     # {"banana": n, ...}; detailed=True by name
       bananas = cls.mask("banana")        # or lf.BoxletType.BANANA, or "banana_xz"
       cls.plot_frequency_map(by="boxlet", resonance_lines=True)
       z_tubes = cls.mask(lf.OrbitClass.SHORT_AXIS_TUBE)
       chaotic = cls.mask(lf.OrbitClass.IRREGULAR)
       z_tube_ids = cls.get_class_ids(lf.OrbitClass.SHORT_AXIS_TUBE)  # particle IDs

       # Condense the families, opening each group to a level of detail
       # (hierarchy in the classification guide; "full" = every family):
       fam = cls.condense()                  # box / loop / pattern / irregular / ...
       fam.counts()                          # {'box': ..., 'loop': ..., ...}
       loops = fam.mask("loop")       # tubes and rosettes
       cls.condense(loop_level=1)            # loops by axis: short_axis_tube,
                                             #   long_axis_tube, rosette, ...
       cls.condense(loop_level=2, box_level=1)   # inner/outer x-tubes; pibox / boxlet
       cls.condense(box_level="full").plot_class_fractions(edges)  # boxlet types

       # Radial profile of the orbit-class mix (returns a matplotlib Axes):
       import numpy as np
       ax = cls.plot_class_fractions(np.linspace(0, 20, 11))   # fraction within each bin
       ax.figure.savefig("class_fractions.png")
       #   per_bin=False normalises to the total orbit count instead.

       # Bin on energy or angular momentum instead of radius, and shade a
       # bootstrap confidence band (resampling orbits) on each curve:
       ax = cls.plot_class_fractions(
           np.linspace(-4, 0, 9), quantity="energy", n_bootstrap=200, seed=0
       )

       # The numbers behind the plot (fractions, counts, lower/upper bounds):
       frac = cls.fractions_by(np.linspace(0, 20, 11), quantity="radius", n_bootstrap=200)
       frac.fractions, frac.lower, frac.upper   # each (n_classes, n_bins)

       # Bar chart of the orbit count per class:
       ax = cls.plot_class_histograms()
       ax.figure.savefig("class_histogram.png")

       # Frequency map: scatter of (|w_x|/|w_z|, |w_y|/|w_z|) coloured by class,
       # where regular families cluster and resonances trace straight lines:
       ax = cls.plot_frequency_map()
       ax.figure.savefig("frequency_map.png")

       # Every orbit a single hard label -- but some sit within measurement
       # error of one of the thresholds above. For the probability of every
       # label under that error, see :doc:`probabilistic_classification`:
       #   prob = res.classify_probabilistic()

Barred disc galaxies
--------------------

The stars of a barred disc need no splitting into "bar" and "disc": one
azimuthal-harmonic component holds both, the axisymmetric part in its m = 0 term
and the bar in the even m >= 2 terms. Gas, thinner and clumpier than the stars,
gets a component of its own, and the dark matter an SCF one.

.. code-block:: python

   import numpy as np
   import lanfear as lf

   ps = lf.ParticleSystem.from_gadget_hdf5("snapshot.hdf5")

   # 1. Centre, align and measure the bar's pattern speed. species="STAR" takes
   #    the frame from the stars; a massive halo would otherwise set the axes.
   #    Without a central BH, add centre="shrinking_sphere".
   ps.prepare(species="STAR", pattern_speed_method="harmonic")

   # 2. Is there a bar, how long is it, and does what lies beyond it rotate
   #    with it? Only one pattern speed is modelled.
   bar = ps.bar_region(species="STAR")
   print(bar.significant, bar.pattern_speed, bar.uncertainty, bar.phase_constant_radius)
   ps.harmonic_pattern_speed(m=2, species="STAR").plot()

   # 3. Fit one component per species, and check each against the direct sum.
   pot = lf.MultiComponentPotential.from_particles(
       ps,
       components={
           "STAR": lf.azimuthal_harmonic_component(m_max=6, symmetry="bisymmetric"),
           "GAS": lf.azimuthal_harmonic_component(m_max=6),
           "DM": lf.scf_component(n_max=16, l_max=4),
       },
   )
   result = pot.validate()
   for species in pot.components:
       print(species, result.for_species(species))

   # 4. Integrate and classify the stars in the rotating potential.
   res = lf.analyse_family(pot, ps, family="STAR")
   if res is not None:                           # None on non-root MPI ranks
       res.save("orbits.npz")
       cls = res.classify()
       cls.counts(scheme="family")               # x1, x2, corotation, tubes, boxes, ...

Points to watch:

- **One pattern speed.** Spiral arms, gas response and halo triaxiality are all
  carried round at the bar's speed. See "One pattern speed only" and "Checking the
  halo" in :doc:`preparation` for how to check whether that matters.
- **Symmetry.** ``"bisymmetric"`` discards odd m. If a warning reports a
  significant m = 1, check the centre before anything else.
- **Orbit labels in a bar** are less certain than in a slowly tumbling
  elliptical: the classification thresholds are not calibrated against an exact
  reference for fast rotators, and only planar resonances are detected, so
  vertical ones (x1v1, the boxy/peanut families) are not identified. See
  "Calibrated defaults and validated range" and "Azimuthal-harmonic potential:
  accuracy and settings" in :doc:`tuning`.
- ``scripts/run_orbits_mpi.py`` fits an SCF potential only. For a barred disc run
  a script like the one above, under ``srun`` for MPI: only the root rank needs
  ``ps`` and ``pot``, so do steps 1--3 there and pass ``None`` on the others (see
  :doc:`running`).

Splitting a species
-------------------

``MultiComponentPotential`` gives each species one basis, but a particle type can
hold physically distinct populations: a classical bulge or a nuclear disc stored
with the disc stars. ``relabel_species`` gives such a population its own species label,
and so its own basis. Select it by whatever identifies it, such as a list of IDs
from the initial conditions:

.. code-block:: python

   ps = ps.relabel_species(np.isin(ps.ids, bulge_ids), "BULGE")   # returns a new system
   pot = lf.MultiComponentPotential.from_particles(
       ps,
       components={
           "STAR": lf.mn_basis_component(),
           "BULGE": lf.scf_component(n_max=12, l_max=4),
           "DM": lf.scf_component(n_max=18, l_max=7),
       },
   )
   res = lf.analyse_family(pot, ps, family=("STAR", "BULGE"))   # all the stars

- An integer array passed as the mask means positions in the arrays, as for
  ``select``. Use ``np.isin(ps.ids, ...)`` for particle IDs.
- ``"STAR"`` no longer includes the bulge. Name both labels wherever all the
  stars are meant (``family=``, ``species_mask``, ``bar_region(species=...)``).
- Relabelling to an existing label merges the two populations. Black holes
  cannot be relabelled, nor can particles be turned into black holes.

How much a split gains depends on the bases. For an exponential disc (scale
length 3 kpc) with a compact Hernquist bulge (scale 0.4 kpc, a third of the
mass), giving the bulge an SCF component cut the median force error at 0.2--1 kpc
from 18% to 3.9% with a Miyamoto-Nagai disc, but only from 3.3% to 2.9% with an
azimuthal-harmonic one, which follows both populations by itself.

**Do not split a bar from its disc this way.** Poisson's equation is linear, so
splitting the particles does not change their total field. A split helps only if
the parts need different bases, and one ``azimuthal_harmonic_component`` already
represents a bar and its disc together. Every component rotates at the same
pattern speed, so a split does not decouple the bar from the disc either. Bar
membership is also ambiguous, and a cut adds edges and noise to both parts.

SMBH binaries
-------------

When a snapshot holds exactly two BH particles, ``from_particles`` treats them as
a (possible) binary, wherever they are. When it holds more, the two *central* BHs
are the candidate pair: those in the shrinking sphere holding 10% of all particles,
the same selection ``prepare(centre="bh_all")`` centres on (see
:doc:`preparation`). Every other BH, e.g. a wandering one, is attached as its own
softened point mass, so a compact central binary plus one distant BH gives two
point masses. If the number of central BHs is not two, there is no pair and every
BH is attached separately.

``from_particles`` computes the pair's Keplerian semimajor axis ``a`` and
eccentricity from their relative position and velocity, and its influence
radius ``r_infl`` (the radius, about the binary's centre of mass, enclosing
twice the binary mass in field particles). These are stored on
``pot.binary``.

How the binary is attached is set by ``binary_treatment``:

- ``"auto"`` (default): a bound binary with ``a < r_infl`` is attached as **one
  point mass** ``M_1 + M_2`` at its centre of mass; a wider (or unbound) pair
  keeps **two separate softened masses** (each softened with ``bh_softening``).
- ``"point"``: always combine the pair.
- ``"separate"``: always keep the pair as two masses.

A bound binary orbits much faster than any field orbit outside it, so to those
orbits it acts like a single point mass. Freezing the two BHs at their snapshot
positions instead imposes a static two-centre field that no star experiences,
and makes the result depend on the binary's orbital phase at the snapshot.

A combined binary is softened with a spline softening length **equal to its
semimajor axis** ``a`` (its separation, if an unbound pair is forced with
``"point"``), overriding ``bh_softening``. The spline kernel is exactly
Newtonian beyond its softening length, so the field is exactly Keplerian outside
the binary, where a point mass is valid, and smooth and bounded inside it,
where no static model is right anyway. This also ties the resolution limit to
a physical scale instead of an arbitrary one, and avoids the stiff, deep well a
tiny softening would put at the centre.

An orbit whose pericentre reaches the binary cannot be represented by *any*
static potential: in reality it is scattered (slingshot) by the binary. So
``analyse_family`` flags every orbit whose pericentre ``r_peri`` (the minimum
radius over every integrator step, which resolves fast pericentre passages the
output samples can miss) comes within ``binary_interaction_factor`` (default 1)
binary semimajor axes of the centre. Pericentres are measured from the origin,
so recentre on the BHs (``prepare(centre="bh_all")``, the default) first. The
flagged orbits are kept, and can be dropped from any downstream step:

.. code-block:: python

   pot = lf.SCFPotential.from_particles(ps, n_max=18, l_max=7)     # binary_treatment="auto"
   pot.binary                          # BinaryProperties (a, e, r_infl, ...), or None
   pot.binary.compact                  # True -> attached as one point mass

   res = lf.analyse_family(pot, ps, family="STAR", binary_interaction_factor=1.0)
   res.binary_interacting              # (N,) bool: r_peri < factor * a
   res.column("r_peri")                # pericentre per orbit (HO units)

   cls = res.classify(drop_binary_interacting=True)              # flagged orbits excluded
   prob = res.classify_probabilistic(drop_binary_interacting=True)
   kept = res.drop_binary_interacting()                          # an OrbitResults without them

   # The factor can be changed after integration; the flag is recomputed.
   res.binary_interaction_factor = 3.0

The binary's semimajor axis and the interaction factor are saved with the
results, so a reloaded ``OrbitResults`` keeps the flag.

Mass-weighted results
---------------------

By default every orbit counts once. To weight by mass instead, pass the
``ParticleSystem`` the orbits come from as ``particles``: each classified orbit
is matched to the particle with its ID and counts with that particle's mass.
The particle system may hold more particles than were classified (e.g. the full
snapshot after integrating a subset); a classified ID missing from it, or
duplicate IDs in it, raise ``ValueError``. Masses are in the particle system's
physical units (e.g. 1e10 Msun for Gadget).

.. code-block:: python

   cls.counts(particles=ps)                         # {class: total mass}
   cls.counts("family", particles=ps)
   cls.boxlet_counts(particles=ps)
   cls.fractions_by(edges, particles=ps)            # mass fractions (and bootstrap)
   cls.plot_class_fractions(edges, particles=ps)    # radial mass fractions
   cls.plot_class_histograms(particles=ps)          # bars of mass per class
   cmp = before.compare(after)
   cmp.transition_matrix(particles=ps)              # mass moving between families
   cmp.plot_sankey(particles=ps)
   prob.counts("family", particles=ps)              # expected (probabilistic) masses
   lf.particle_weights(cls.ids, ps)                 # the (N,) masses themselves

The bootstrap of a mass-weighted ``fractions_by`` resamples the orbits with
their masses, so heavy particles carry their weight into the uncertainty too.

Comparing snapshots
-------------------

Compare two snapshots (e.g. before/after a perturbation) particle-by-particle,
matched by particle ID. Particles in only one snapshot are dropped, and it is up
to you which snapshot is the earlier one. ``compare(other, scheme="family")``
compares another label scheme. If the classifications had their axis signs
fixed differently (``cls.orientation``, see "Centring and alignment" in
:doc:`preparation`), prograde and retrograde do not mean the same in both. A
warning is then logged and labels that depend on the sense (families, or a
result condensed with ``loop_level=3`` or ``pattern_level >= 1``) are compared
condensed to ``loop_level`` at most 2 and ``pattern_level=0`` (the x1/x2 and
x4/OLR resonances differ by their sense too); the box level is kept. Labels
that never depend on the sense (class labels, shapes, boxlet types, regularity)
are compared as they are, and ``scheme="sense"`` or ``"pattern_resonance"``
raises ``ValueError``:

.. code-block:: python

   before = res_early.classify()
   after = res_late.classify()

   cmp = before.compare(after)          # `before` is the "before" state by convention
   cmp.n_matched                        # particles present in both
   cmp.fraction_changed                 # fraction that switched family at any stage
   cmp.changed                          # (M,) bool, per matched particle (by cmp.ids)
   rows, cols, matrix = cmp.transition_matrix()   # counts of before-class -> after-class

   # Sankey diagram of the family flow from `this` (before) to `other` (after):
   ax = cmp.plot_sankey()
   ax.figure.savefig("family_flow.png")

``compare()`` also accepts an iterable of classifications to compare more than
two snapshots in sequence (``self`` followed by each item, in order), producing
one stage per classification, e.g. ``before.compare([mid, after])``.
``transition_matrix(stage=i)`` then indexes the ``i``-th consecutive pair, and
``plot_sankey()`` draws every stage as one multi-column diagram.

Both classifications must use the same class scheme: condense both to the
same levels (``condense(loop_level=..., box_level=...)``) first, or compare
two full classifications.

Plotting a single trajectory
----------------------------

Storing every particle's full phase-space trajectory "just in case" is wasteful
when only a handful are ever inspected in detail, so ``ParticleTrajectory``
re-integrates just the one orbit you ask for (rather than reading it back out of
a batch ``analyse_family``/``analyse_states`` run) and plots it:

.. code-block:: python

   traj = lf.ParticleTrajectory.from_particles(pot, ps, particle_id=12345, n_periods=10)
   # or, without a ParticleSystem, from a physical position/velocity directly:
   #   traj = lf.ParticleTrajectory.integrate(pot, pos_phys, vel_phys, n_periods=10)

   axes = traj.plot()              # x-y, x-z, y-z projections, coloured by time (BuPu)
   axes[0].figure.savefig("trajectory.png")

The trajectory also keeps the sampled velocities (``traj.vel``) and the
specific orbital energy ``0.5 |v|^2 + Phi`` in physical units (``traj.energy``).
``plot_energy()`` plots it against time, as a check on energy conservation:
by default it shows the relative drift ``(E - E0) / |E0|``, whose maximum
magnitude is the ``energy_drift`` summary column; pass ``relative=False`` for
the energy itself.

If the potential rotates (a non-zero ``pot.pattern_speed``), the trajectory is
recorded in the co-rotating frame of the figure (``traj.pos``, and
``traj.vel = d traj.pos / dt``). ``traj.energy`` is then the conserved Jacobi
integral ``0.5 |vel|^2 + Phi - 0.5 |Omega x pos|^2``. See "Figure rotation"
in :doc:`preparation`.

.. code-block:: python

   ax = traj.plot_energy()         # relative energy drift against time
   ax.figure.savefig("trajectory_energy.png")

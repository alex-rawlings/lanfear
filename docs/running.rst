Running and monitoring
======================

Running in parallel (MPI)
-------------------------

Orbit integration is decomposed over MPI ranks; set ``OMP_NUM_THREADS`` for
per-rank threading (hybrid MPI+OpenMP).

.. code-block:: bash

   # inside a SLURM allocation:
   srun -n 64 python your_analysis.py
   # on an interactive node:
   mpirun -n 8 python your_analysis.py
   # serial / debugging (no launcher needed):
   python your_analysis.py

SLURM writes the job log itself, before Python starts, so where it goes is set in
the batch script rather than in ``run_orbits_mpi.py``. Send it to a
``slurm_output`` subdirectory with ``#SBATCH --output=slurm_output/slurm-%j.out``
(``%j`` is the job ID). SLURM does not create the directory, so run
``mkdir -p slurm_output`` in the submission directory before ``sbatch``.

``scripts/run_orbits_mpi.py`` is a runnable example and rank-count parity check.
mpi4py is required for parallel runs (``pip install mpi4py``); serial runs work
without it (the driver falls back automatically if MPI is unavailable). Its
``--pattern-speed`` option sets the figure rotation. It takes ``estimate``
(the default), ``none`` for a static potential, or a number. For a rotating
figure, ``--max-body-period-factor`` (default 8) caps how much longer orbits
near corotation are integrated to span ``--periods`` body-frame periods, and a
summary of the lengthening and the runaways is printed. ``--runaway-factor``
sets the runaway flag. Adaptive extension of drifting orbits
(``--max-extensions``, see :doc:`tuning`) is off by default, as in
``analyse_family``. See "Figure rotation" in :doc:`preparation`.
``--subsample N`` integrates ``N`` random particles of the family ``--fam``.
The axes and the pattern speed are measured from the integrated family (``--fam``,
by default ``STAR``), so stellar orbits are analysed in the stars' frame even in a
massive halo. ``--species`` picks other species (``--species STAR GAS``), and
``--species all`` uses every field particle, which is what ``prepare()`` does by
default. The potential is built from all the particles in any case. See "A disc in a
massive halo needs its own alignment" in :doc:`preparation`.
``scripts/trajectory.py`` takes the same ``--pattern-speed``, ``--species`` and
``--centre`` options, and by default uses the species of the particle it plots.
For snapshots too large to hold in memory, such as cosmological boxes,
``--ids FILE`` loads only the listed particle IDs (the potential is then built
from them alone) and ``--load-workers N`` reads the snapshot in ``N``
processes on the root rank, so ``N`` should match that rank's CPUs (e.g. its
``--cpus-per-task``). ``--periodic`` and ``--cosmological`` override the
detection of periodic boxes and comoving runs. Particle data are always
converted to physical units; see :doc:`loading`.
``--reference SPEC`` (repeatable) measures a rotation-sense reference from
every loaded particle, before integrating, and saves it with the results, e.g.
``--reference field --reference DM --reference STAR:5 --reference STAR:local``.
By default none is stored. The syntax is in "In the pipeline" in
:doc:`rotation_sense`. ``scripts/analyse.py`` then prints the co/counter
fractions relative to each saved reference, overall and per family, and plots
them against radius.
``--centre auto`` (the default) centres on the centre of mass of the central
black holes (``bh_all``) if the snapshot has any black holes, otherwise with the
shrinking sphere (the built-in test snapshot has none). ``--centre bh_massive``
centres on the most massive central black hole instead. Central black holes are
those in the shrinking sphere holding 10% of all particles (see
:doc:`preparation`); if the snapshot has black holes but none of them is
central, the run stops with an error and needs an explicit ``--centre``, e.g.
``shrinking_sphere``.
The snapshot is loaded, centred and fitted on the root rank only. If that fails
(for example the potential misses the 0.1% accuracy target), the failure is
broadcast and every rank exits with an error, rather than the other ranks
waiting for orbits that never arrive.

Under MPI, ``analyse_family`` shuffles the orbits with a fixed permutation
before splitting them across ranks and restores the input order after the
gather. Snapshots are usually stored in spatial (Peano-Hilbert) order, so
unshuffled contiguous blocks would be patches of the galaxy with very
different costs (most strongly near corotation, where orbits are integrated
for longer), and one rank could be left with several times the average work.
The results do not depend on the permutation. Note that the root rank's
progress messages count only its own share of the orbits.

Progress reporting
------------------

Orbit integration is the dominant cost, so the C++ core prints
``"<X>% of particles integrated"`` to the console at every 10% of orbits. This is
on by default for ``analyse_family`` (and ``analyse_states``); pass
``progress=False`` to silence it. Under MPI only the root rank reports, on its
own share of the orbits.

Logging
-------

lanfear logs through Python's ``logging`` module under the ``"lanfear"`` logger,
configured automatically on import (default level ``WARNING``). Set the
verbosity from your script:

.. code-block:: python

   import lanfear as lf

   lf.set_verbosity("INFO")   # or "DEBUG", "WARNING", ..., or a logging.* integer

``INFO`` reports the main pipeline steps (scale radius, estimated pattern speed,
potential build, SMBH-binary properties and how the binary was attached, validation,
integration timing, the number of binary-interacting orbits, classification
counts) and warns about failed orbits; ``DEBUG`` adds finer detail (recentring, alignment, Gram-matrix
conditioning, black-hole parameters). See :doc:`logging` for the API.

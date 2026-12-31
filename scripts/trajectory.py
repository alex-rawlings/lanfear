"""Integrate one particle of a snapshot and plot its trajectory.

As in ``run_orbits_mpi.py``, the axes and the pattern speed are measured from the
particle's own species by default (``--species``), so the plot is in the frame
its orbit was classified in, given the same ``--pattern-speed`` and ``--centre``.

    python scripts/trajectory.py snap.hdf5 123456
"""

import argparse
import os

import numpy as np

import lanfear as lf

from run_orbits_mpi import resolve_centre, resolve_species


def pattern_speed_arg(value):
    """Parse --pattern-speed: 'estimate', 'none', or a number (about z)."""
    if value.lower() in ("estimate", "none"):
        return value.lower()
    return float(value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(type=str, help="Gadget snapshot file", dest="file")
    ap.add_argument(type=int, help="particle ID", dest="id")
    ap.add_argument("--n-max", type=int, default=18)
    ap.add_argument("--l-max", type=int, default=8)
    ap.add_argument("--figdir", type=str, help="figure directory", default="figures")
    ap.add_argument(
        "--pattern-speed",
        type=pattern_speed_arg,
        default="estimate",
        help="figure pattern speed: 'estimate' (default), 'none' (static), or a "
        "number (velocity/length units, about the short axis; positive is "
        "the positive sense about the snapshot's z axis). The "
        "trajectory is plotted in the frame co-rotating with the figure.",
    )
    ap.add_argument(
        "--centre",
        type=str,
        default="auto",
        help="centring for ParticleSystem.prepare; 'auto' (default) centres on the "
        "central black holes if the snapshot has any, else by shrinking sphere",
    )
    ap.add_argument(
        "--species",
        type=str,
        nargs="+",
        default=None,
        help="species whose particles define the axes and the pattern speed, or "
        "'all' for every field particle (default: the particle's own species)",
    )
    args = ap.parse_args()

    # Load the particles and build the potential.
    particles = lf.ParticleSystem.from_gadget_hdf5(args.file)
    match = np.flatnonzero(particles.ids == args.id)
    if len(match) == 0:
        ap.error(f"no particle with ID {args.id} in {args.file}")
    species = resolve_species(args.species, str(particles.species[match[0]]))
    particles.prepare(
        centre=resolve_centre(particles, args.centre),
        pattern_speed=args.pattern_speed,
        species=species,
    )
    potential = lf.SCFPotential.from_particles(
        particles, n_max=args.n_max, l_max=args.l_max
    )

    # Integrate the trajectory and plot it.
    traj = lf.ParticleTrajectory.from_particles(potential, particles, args.id)
    ax = traj.plot()
    os.makedirs(args.figdir, exist_ok=True)
    ax[0].figure.savefig(
        os.path.join(args.figdir, f"trajectory_{args.id}.png"), dpi=300
    )


if __name__ == "__main__":
    main()

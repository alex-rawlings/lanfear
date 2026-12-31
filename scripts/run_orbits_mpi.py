"""Example / smoke test for MPI-parallel orbit integration.

Builds a synthetic Hernquist snapshot on the root rank, constructs the SCF
potential, and integrates + frequency-analyses all star orbits distributed
across MPI ranks. Prints a summary and a checksum; the checksum is independent of
the number of ranks, so running at several rank counts verifies the
decomposition is correct. The saved output carries the frequency data needed
for classification.

    # serial
    python scripts/run_orbits_mpi.py --n 20000

    # parallel (openmpi is loaded by load_py313)
    mpirun -n 4 python scripts/run_orbits_mpi.py --n 20000
    srun   -n 4 python scripts/run_orbits_mpi.py --n 20000

Set OMP_NUM_THREADS for per-rank threading (hybrid MPI+OpenMP).

Large snapshots: ``--ids FILE`` loads only the listed particle IDs, streaming
the snapshot in chunks. The potential is built from those particles alone, so
the list should hold the whole system (e.g. every member of one halo, with its
black holes). Periodic snapshots are unwrapped across the box edges and
cosmological ones converted to physical units; both are detected from the
snapshot, or forced with ``--periodic yes`` / ``--cosmological yes``.
``--load-workers N`` reads the snapshot in N processes on the root rank.

    python scripts/run_orbits_mpi.py --file snap_099.hdf5 --ids halo_ids.npy
    python scripts/run_orbits_mpi.py --file snap_099.hdf5 --load-workers 16

Rotating figures: by default the pattern speed is estimated from the snapshot
(``--pattern-speed estimate``; 'none' forces a static potential, a number sets
one). Orbits near corotation are integrated for longer, up to
``--max-body-period-factor`` times.

Frame: the axes and the pattern speed are measured from the family being
integrated, so stellar orbits (``--fam STAR``, the default) are analysed in the
stars' frame even inside a massive halo. ``--species`` chooses other species, and
``--species all`` uses every field particle. The potential is always built from
all of them.

Rotation-sense references (``--reference``, repeatable) are measured from the
whole prepared system, before integrating, and saved with the results, e.g.
``--reference field --reference DM --reference STAR:5 --reference STAR:local``
(see ``lf.ReferenceSpec.parse`` for the syntax). By default none are stored.
Label the orbits against them with
``lf.OrbitResults.load(path).classify(references="all")``.

Adaptive extension of drifting orbits (``--max-extensions``) is off by default.
Classify the saved results with ``lf.OrbitResults.load(path).classify()``.

The snapshot is loaded, centred and fitted on the root rank. If that fails,
every rank exits with an error; any other uncaught error aborts the whole MPI
job.
"""

import argparse
import os
import tempfile
import time
import numpy as np
import lanfear as lf

from mpi_helpers import abort_on_error, run_on_root


def make_dummy_snapshot(path, n, a=3.0, m_total=1e10, seed=5):
    import h5py

    rng = np.random.default_rng(seed)
    su = np.sqrt(rng.uniform(0, 1, n))
    r = a * su / (1 - su)
    mu = rng.uniform(-1, 1, n)
    az = rng.uniform(0, 2 * np.pi, n)
    st = np.sqrt(1 - mu**2)
    pos = np.stack([r * st * np.cos(az), r * st * np.sin(az), r * mu], axis=1)
    Menc = m_total * (r / (r + a)) ** 2
    vc = np.sqrt(lf.SCFPotential.DEFAULT_G * Menc / np.maximum(r, 1e-6))
    phi = np.arctan2(pos[:, 1], pos[:, 0])
    vel = np.stack([-vc * np.sin(phi), vc * np.cos(phi), np.zeros(n)], axis=1)
    with h5py.File(path, "w") as f:
        f.create_group("Header").attrs["MassTable"] = np.zeros(6)
        g = f.create_group("PartType4")
        g.create_dataset("Coordinates", data=pos)
        g.create_dataset("Velocities", data=vel)
        g.create_dataset("Masses", data=np.full(n, m_total / n))
        g.create_dataset("ParticleIDs", data=np.arange(n, dtype=np.int64))


def load_id_list(path):
    """Read the particle IDs for --ids.

    Parameters
    ----------
    path : str
        A ``.npy`` file holding an integer array, or a text file of integers
        separated by whitespace or newlines (``#`` starts a comment).

    Returns
    -------
    ids : numpy.ndarray
        The flattened IDs.
    """
    if path.endswith(".npy"):
        return np.load(path).ravel()
    return np.loadtxt(path, dtype=np.int64, ndmin=1)


def pattern_speed_arg(value):
    """Parse --pattern-speed: 'estimate', 'none', or a number (about z)."""
    if value.lower() in ("estimate", "none"):
        return value.lower()
    return float(value)


def reference_arg(value):
    """Parse --reference into a ReferenceSpec (see lf.ReferenceSpec.parse)."""
    try:
        return lf.ReferenceSpec.parse(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def resolve_centre(particles, centre):
    """Pick the centring method, resolving 'auto'.

    Parameters
    ----------
    particles : lanfear.ParticleSystem
        The loaded snapshot.
    centre : str
        ``--centre`` value.

    Returns
    -------
    centre : str
        'bh_all' if 'auto' and the snapshot holds a black hole,
        'shrinking_sphere'
        if 'auto' without one, otherwise ``centre`` unchanged.
    """
    if centre != "auto":
        return centre
    return "bh_all" if np.any(particles.species == "BH") else "shrinking_sphere"


def resolve_species(species, family):
    """Pick the species that define the frame.

    Parameters
    ----------
    species : sequence of str or None
        ``--species`` value.
    family : str
        The integrated family (``--fam``).

    Returns
    -------
    species : tuple of str or None
        For ``ParticleSystem.prepare(species=...)``: the integrated family if
        ``--species`` was not given, None (every field species) for 'all',
        otherwise the given labels.
    """
    if species is None:
        return (family,)
    if "all" in species:
        if len(species) > 1:
            raise ValueError("--species all cannot be combined with other species")
        return None
    return tuple(species)


def report_rotation(res):
    """Print the figure-rotation summary of an orbit run.

    Parameters
    ----------
    res : lanfear.OrbitResults
        The orbit results.
    """
    ok = res.ok & ~res.runaway
    # Periods each orbit was asked for (more if adaptively extended); the
    # body-frame lengthening is the factor on top of that.
    periods = res.n_periods if res.n_periods_used is None else res.n_periods_used
    periods = np.broadcast_to(periods, ok.shape)[ok]
    cycles = res.body_periods_integrated[ok]
    lengthening = res.column("t_total")[ok] / (periods * res.column("period")[ok])
    print(
        f"[root] figure rotates at {np.round(res.pattern_speed, 4)} "
        f"(|Omega_p| = {np.linalg.norm(res.pattern_speed):.4g})",
        flush=True,
    )
    print(
        f"[root] {100 * np.mean(lengthening > 1.5):.1f}% of orbits integrated "
        f"for longer to span body-frame periods (mean x{np.mean(lengthening):.2f}); "
        f"{100 * np.mean(cycles < periods / np.sqrt(2)):.1f}% still short "
        f"of their body-frame periods; "
        f"{int(res.runaway.sum())} runaway orbits",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=str, help="Gadget snapshot file")
    ap.add_argument("--n", type=int, default=20000, help="number of star particles")
    ap.add_argument(
        "--ids",
        type=str,
        default=None,
        help="file of particle IDs (.npy, or whitespace-separated text) to load "
        "from --file; only these particles are read into memory and the "
        "potential is built from them alone (default: all particles)",
    )
    ap.add_argument(
        "--periodic",
        type=str,
        default="auto",
        choices=["auto", "yes", "no"],
        help="whether --file is a periodic box whose particles are unwrapped "
        "across its edges; 'auto' (default) detects it from Gadget-4's PERIODIC "
        "option, or for Gadget-3 takes a cosmological snapshot to be periodic",
    )
    ap.add_argument(
        "--cosmological",
        type=str,
        default="auto",
        choices=["auto", "yes", "no"],
        help="whether --file comes from a comoving integration, converted to "
        "physical units on loading; 'auto' (default) detects it from Gadget-4's "
        "ComovingIntegrationOn parameter, or for Gadget-3 from the header's "
        "Time, Redshift and Omega0",
    )
    ap.add_argument(
        "--load-workers",
        type=int,
        default=1,
        help="processes reading --file concurrently on the root rank (default "
        "1: serial); worthwhile for large snapshots, up to the CPUs the root "
        "rank has (e.g. its --cpus-per-task)",
    )
    ap.add_argument("--periods", type=int, default=50)
    ap.add_argument("--samples", type=int, default=2048)
    ap.add_argument("--n-lines", type=int, default=4, help="spectral lines per axis")
    ap.add_argument("--n-max", type=int, default=16)
    ap.add_argument("--l-max", type=int, default=4)
    ap.add_argument(
        "--r-max",
        type=float,
        default=None,
        help="only integrate particles within this radius (HO/physical units of "
        "the recentred system); the potential is still built from all loaded "
        "particles",
    )
    ap.add_argument(
        "--subsample",
        type=int,
        default=None,
        help="integrate a random subset of this many particles of the family "
        "--fam, within --r-max if given (default: all); the potential is still built from all loaded particles",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=0,
        help="seed for the --subsample draw (kept fixed so the checksum stays "
        "independent of the rank count)",
    )
    ap.add_argument(
        "--fam",
        type=str,
        help="particle family to integrate",
        default="STAR",
        choices=["STAR", "DM"],
    )
    ap.add_argument(
        "--species",
        type=str,
        nargs="+",
        default=None,
        help="species whose particles define the axes, their signs, the pattern "
        "speed and the shrinking-sphere centre, e.g. '--species STAR GAS', or "
        "'all' for every field particle (default: the family given by --fam). "
        "The potential is built from all loaded particles either way",
    )
    ap.add_argument(
        "--centre",
        type=str,
        help="centre method; 'auto' (default) centres on the centre of mass of "
        "the central black hole(s) if the snapshot has any black holes, otherwise "
        "with the shrinking sphere; 'bh_all' centres on the centre of mass of the "
        "black holes in the central sphere holding 10%% of all particles and "
        "'bh_massive' on the most massive of them (an error if there are none)",
        default="auto",
        choices=[
            "auto",
            "bh_all",
            "bh_massive",
            "shrinking_sphere",
            "field",
            "STAR",
            "DM",
        ],
    )
    ap.add_argument(
        "--pattern-speed",
        type=pattern_speed_arg,
        default="estimate",
        help="figure pattern speed: 'estimate' (default) to measure it from the "
        "snapshot, 'none' for a static potential, or a number (velocity/length "
        "units, about the short axis; positive is the positive sense about the "
        "snapshot's z axis, which should lie within 60 degrees of the short axis)",
    )
    ap.add_argument(
        "--reference",
        type=reference_arg,
        action="append",
        default=None,
        help="rotation-sense reference to measure and save with the results "
        "(repeatable): FAMILY[:OPTION]..., e.g. 'field', 'DM', 'STAR:5' (within "
        "5 length units), 'STAR:2-8', 'STAR:5:cylindrical:z=1.0', 'STAR:local' "
        "(a radial profile). The aperture shape follows the fitted potential "
        "unless 'spherical' or 'cylindrical' is given. Default: none",
    )
    ap.add_argument(
        "--max-body-period-factor",
        type=int,
        default=lf.orbits.MAX_BODY_PERIOD_FACTOR,
        help="for a rotating figure, integrate orbits near corotation up to this "
        "many times longer (a power of two) so they span --periods body-frame "
        "periods; 1 disables. Multiplies with --max-extensions lengthening",
    )
    ap.add_argument(
        "--runaway-factor",
        type=float,
        default=10.0,
        help="flag orbits whose maximum radius exceeds this many times the larger "
        "of their initial radius and the system radius as runaways",
    )
    ap.add_argument(
        "--max-extensions",
        type=int,
        default=0,
        help="re-integrate orbits whose frequency drift exceeds "
        "--diffusion-threshold for --extension-factor times longer, up to this "
        "many times (default 0: off, as in analyse_family; longer windows do not "
        "make the families more accurate, see docs/tuning.rst)",
    )
    ap.add_argument(
        "--extension-factor",
        type=float,
        default=2.0,
        help="growth factor of the integration length per extension round",
    )
    ap.add_argument(
        "--diffusion-threshold",
        type=float,
        default=0.1,
        help="diffusion rate above which an orbit is extended",
    )
    ap.add_argument(
        "--diffusion-drop",
        type=float,
        default=0.5,
        help="an extended orbit whose rate is at least this fraction of its "
        "previous rate is judged chaotic",
    )
    args = ap.parse_args()
    if args.ids is not None and args.file is None:
        ap.error("--ids needs --file")
    try:
        frame_species = resolve_species(args.species, args.fam)
    except ValueError as exc:
        ap.error(str(exc))
    lf.set_verbosity("INFO")
    POT_TOL = 0.001  # 0.1% potential target agreement (median)

    try:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        rank, size = comm.Get_rank(), comm.Get_size()
    except Exception:
        comm, rank, size = None, 0, 1

    def setup():
        """Load, centre and fit the snapshot (root rank only)."""
        lf.print_package_info()
        d = tempfile.mkdtemp()
        outfile = f"lanfear_orbits/orbits_{args.fam}.npz"
        if args.file is not None:
            path = args.file
            _dname, _ext = os.path.splitext(outfile)
            outfile = os.path.join(
                os.path.dirname(path),
                f"{_dname}_{os.path.basename(path).replace('.hdf5', _ext)}",
            )
        else:
            path = os.path.join(d, "snap.hdf5")
            make_dummy_snapshot(path, args.n)
        os.makedirs(os.path.dirname(outfile), exist_ok=True)
        ids = None if args.ids is None else load_id_list(args.ids)
        switch = {"auto": None, "yes": True, "no": False}
        particles = lf.ParticleSystem.from_gadget_hdf5(
            path,
            ids=ids,
            periodic=switch[args.periodic],
            cosmological=switch[args.cosmological],
            n_workers=args.load_workers,
        )
        centre = resolve_centre(particles, args.centre)
        print(
            f"[root] centring with '{centre}'; frame from "
            f"{'all field particles' if frame_species is None else ' + '.join(frame_species)}",
            flush=True,
        )
        particles.prepare(
            centre=centre, pattern_speed=args.pattern_speed, species=frame_species
        )
        potential = lf.SCFPotential.from_particles(
            particles, n_max=args.n_max, l_max=args.l_max
        )
        pot_result = potential.validate()
        if not pot_result.passed(POT_TOL):
            raise RuntimeError(
                f"median relerr {pot_result.median:.3%} exceeds tolerance "
                f"{POT_TOL:.1%}"
            )
        print(f"\nPASS: median agreement {pot_result.median:.3%} < {POT_TOL:.1%}")
        # Integrate one family, optionally only within --r-max and a random subset
        # of it; the potential is still built from every particle. The family is
        # selected first, so that --subsample counts its particles alone.
        to_integrate = particles.select(particles.species_mask(args.fam))
        n_family = to_integrate.n_particles
        if n_family == 0:
            raise RuntimeError(f"the snapshot has no '{args.fam}' particles")
        if args.r_max is not None:
            to_integrate = to_integrate.select(to_integrate.radius_mask(args.r_max))
            print(
                f"[root] restricting integration to r < {args.r_max:g}: "
                f"{to_integrate.n_particles} of {n_family} {args.fam} particles",
                flush=True,
            )
        if args.subsample is not None:
            before = to_integrate.n_particles
            to_integrate = to_integrate.random_subset(
                args.subsample, rng=np.random.default_rng(args.seed)
            )
            print(
                f"[root] subsampling {to_integrate.n_particles} of {before} "
                f"{args.fam} particles for integration (seed={args.seed})",
                flush=True,
            )
        print(
            f"[root] {particles.n_particles} particles, scale_radius={particles.scale_radius:.3f}, "
            f"threads={os.environ.get('OMP_NUM_THREADS', '?')}",
            flush=True,
        )
        # References are measured from every loaded particle, not only the
        # integrated ones, and before integrating so a bad spec fails early.
        references = [
            spec.resolve(particles, potential=potential)
            for spec in args.reference or []
        ]
        for ref in references:
            print(f"[root] rotation-sense reference '{ref.name}'", flush=True)
        return potential, to_integrate, outfile, references

    setup_result = run_on_root(comm, rank, setup)
    potential, to_integrate, outfile, references = (
        setup_result if rank == 0 else (None, None, None, None)
    )

    t0 = time.perf_counter()
    res = lf.analyse_family(
        potential,
        to_integrate,
        family=args.fam,
        n_periods=args.periods,
        n_samples=args.samples,
        n_lines=args.n_lines,
        comm="auto",
        max_extensions=args.max_extensions,
        extension_factor=args.extension_factor,
        diffusion_threshold=args.diffusion_threshold,
        diffusion_drop=args.diffusion_drop,
        runaway_factor=args.runaway_factor,
        max_body_period_factor=args.max_body_period_factor,
        references=references,
    )
    dt = time.perf_counter() - t0

    if rank == 0:
        ok = res.ok
        # Checksum over the robust columns (exclude tiny-noise energy values) so
        # it is bit-reproducible across rank counts.
        checksum = float(np.sum(res.column("r_max")) + np.sum(res.column("period")))
        print(
            f"[{size} rank(s)] {len(res.ids)} orbits in {dt:.2f}s | "
            f"{np.mean(ok):.2%} ok | "
            f"median energy_drift={np.median(res.column('energy_drift')[ok]):.2e} | "
            f"checksum={checksum:.10e}",
            flush=True,
        )
        if np.any(res.pattern_speed):
            report_rotation(res)

        # Save the results.
        res.save(outfile)
        print(f"[root] saved {outfile}", flush=True)


if __name__ == "__main__":
    abort_on_error(main)

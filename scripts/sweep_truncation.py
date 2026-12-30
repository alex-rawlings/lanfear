"""Sweep the truncation of a potential to pick good values.

For the SCF potential (default) the grid is the radial order ``n_max`` and the
angular order ``l_max``; for the azimuthal-harmonic potential
(``--potential azimuthal_harmonic``) the azimuthal order ``m_max`` and the
number of radial nodes ``n_radial`` (vertical nodes scale with it). Too low
under-resolves the field, too high wastes time and amplifies shot noise. The
script builds and validates the potential against direct summation at every
grid point and recommends the cheapest one that is near-converged.

Under MPI each rank handles some of the combinations; an uncaught error on any
rank aborts the whole job.

    # serial
    python scripts/sweep_truncation.py --file snap.hdf5
    python scripts/sweep_truncation.py --file snap.hdf5 --potential azimuthal_harmonic \
        --symmetry bisymmetric

    # parallel: one rank per combination is ideal
    srun --mpi=pmix -n 16 python scripts/sweep_truncation.py --file snap.hdf5

    # a quick demo on a synthetic system (triaxial for the SCF, a barred disc
    # for the azimuthal-harmonic potential; no snapshot needed)
    python scripts/sweep_truncation.py --n 100000 --plot sweep.png

Set OMP_NUM_THREADS for per-rank threading (each build/validate uses OpenMP).
"""

import argparse
import os
import tempfile
import time
import numpy as np
import lanfear as lf

from mpi_helpers import abort_on_error


def make_dummy_snapshot(path, n, a=3.0, m_total=1e10, flatten=(1.0, 0.85, 0.7), seed=5):
    """Write a mildly triaxial Hernquist snapshot (so l > 0 actually matters)."""
    import h5py

    rng = np.random.default_rng(seed)
    su = np.sqrt(rng.uniform(0, 1, n))
    r = a * su / (1 - su)
    mu = rng.uniform(-1, 1, n)
    az = rng.uniform(0, 2 * np.pi, n)
    st = np.sqrt(1 - mu**2)
    pos = np.stack([r * st * np.cos(az), r * st * np.sin(az), r * mu], axis=1)
    pos *= np.asarray(flatten)
    vel = rng.normal(0, 50, (n, 3))
    with h5py.File(path, "w") as f:
        f.create_group("Header").attrs["MassTable"] = np.zeros(6)
        g = f.create_group("PartType4")
        g.create_dataset("Coordinates", data=pos)
        g.create_dataset("Velocities", data=vel)
        g.create_dataset("Masses", data=np.full(n, m_total / n))
        g.create_dataset("ParticleIDs", data=np.arange(n, dtype=np.int64))


def make_dummy_barred_snapshot(path, n, scale_length=3.0, m_total=1e10, seed=5):
    """Write an exponential disc with an m = 2 bar inside one scale length.

    A fifth of the particles form a compact Hernquist bulge, as in real barred
    galaxies; without a central concentration the disc's flat core leaves the
    centre poorly defined.
    """
    import h5py

    rng = np.random.default_rng(seed)
    n_bulge = n // 5
    su = np.sqrt(rng.uniform(0.0, 0.99, n_bulge))
    r_bulge = 0.15 * scale_length * su / (1.0 - su)
    mu = rng.uniform(-1.0, 1.0, n_bulge)
    az = rng.uniform(0.0, 2.0 * np.pi, n_bulge)
    st = np.sqrt(1.0 - mu**2)
    bulge = r_bulge[:, None] * np.c_[st * np.cos(az), st * np.sin(az), mu]
    n = n - n_bulge
    R = rng.gamma(2.0, scale_length, n)
    amplitude = np.where(R < scale_length, 0.3, 0.0)  # A_2 / A_0 of the bar
    azimuth = np.empty(n)
    todo = np.arange(n)
    while len(todo):
        trial = rng.uniform(-np.pi, np.pi, len(todo))
        a = amplitude[todo]
        accept = rng.uniform(0.0, 1.0 + 2.0 * a) < 1.0 + 2.0 * a * np.cos(2.0 * trial)
        azimuth[todo[accept]] = trial[accept]
        todo = todo[~accept]
    z = 0.1 * scale_length * np.arctanh(rng.uniform(-1.0, 1.0, n))
    pos = np.r_[bulge, np.stack([R * np.cos(azimuth), R * np.sin(azimuth), z], axis=1)]
    n = len(pos)
    vel = rng.normal(0, 50, (n, 3))
    with h5py.File(path, "w") as f:
        f.create_group("Header").attrs["MassTable"] = np.zeros(6)
        g = f.create_group("PartType4")
        g.create_dataset("Coordinates", data=pos)
        g.create_dataset("Velocities", data=vel)
        g.create_dataset("Masses", data=np.full(n, m_total / n))
        g.create_dataset("ParticleIDs", data=np.arange(n, dtype=np.int64))


def subsample(particles, cap, seed=0):
    """Cap the number of particles used for the sweep, for speed.

    Fewer particles make each build+validate much cheaper; the resulting error
    is a (slightly conservative) upper bound on the full-resolution error, so the
    recommended orders transfer to the full run. The draw is seeded so the sweep
    is reproducible.
    """
    if cap <= 0 or particles.n_particles <= cap:
        return particles
    return particles.random_subset(cap, rng=np.random.default_rng(seed))


def coeff_count(n_max, l_max):
    """Number of (n, l, m) coefficients (a proxy for build/eval cost)."""
    return (n_max + 1) * (l_max + 1) * (l_max + 2) // 2


def vertical_nodes(n_radial, symmetry):
    """Vertical node count scaled with n_radial, as truncation_convergence does."""
    from lanfear.azimuthal_harmonic_potential import (
        DEFAULT_N_RADIAL,
        DEFAULT_N_VERTICAL,
    )

    per_side = round(DEFAULT_N_VERTICAL * n_radial / DEFAULT_N_RADIAL)
    return per_side if lf.SYMMETRIES[symmetry].reflection_z else 2 * per_side - 1


def harmonic_cost(m_max, n_radial, symmetry):
    """Terms x nodes of an azimuthal-harmonic potential (a cost proxy)."""
    terms = len(lf.SYMMETRIES[symmetry].terms(m_max))
    return terms * n_radial * vertical_nodes(n_radial, symmetry)


def recommend(records, slack, cost):
    """Recommend the cheapest grid point that is near-converged.

    The recommendation is the cheapest point whose median error is within
    ``1 + slack`` of the *best* error measured on the grid -- i.e. the knee
    where extra resolution stops helping. An absolute tolerance is deliberately
    not used to drive the choice: the median potential error is dominated by the
    monopole (m = 0), so a loose tolerance would happily accept ``l_max = 0`` (or
    ``m_max = 0``) and throw away the non-spherical (or non-axisymmetric)
    structure that matters for orbits.

    Parameters
    ----------
    records : list of dict
        Each with keys ``a``, ``b`` (the two swept parameters) and ``median``.
    slack : float
        Fractional tolerance around the best grid error (e.g. 0.5 = within 50%).
    cost : callable
        ``cost(a, b)``, the relative cost of a grid point.

    Returns
    -------
    rec : dict
        The recommended record.
    best_error : float
        The lowest median error found on the grid.
    """
    best_error = min(r["median"] for r in records)
    threshold = best_error * (1.0 + slack)
    candidates = [r for r in records if r["median"] <= threshold]
    rec = min(candidates, key=lambda r: (cost(r["a"], r["b"]), r["median"]))
    return rec, best_error


def plot_sweep(grid, n_values, l_values, best, path, labels, title):
    """Save a heatmap of the median error over the grid (rows first parameter)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(1.1 * len(l_values) + 3, 0.9 * len(n_values) + 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        im = ax.imshow(np.log10(grid), origin="lower", aspect="auto", cmap="Reds")
    ax.set_xticks(range(len(l_values)))
    ax.set_xticklabels(l_values)
    ax.set_yticks(range(len(n_values)))
    ax.set_yticklabels(n_values)
    ax.set_xlabel(labels[1])
    ax.set_ylabel(labels[0])
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(r"$\log_{10}$ median relative error")
    for i in range(len(n_values)):
        for j in range(len(l_values)):
            if np.isfinite(grid[i, j]):
                ax.text(
                    j,
                    i,
                    f"{grid[i, j]:.3%}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=("w" if im.norm(np.log10(grid[i, j])) > 0.3 else "k"),
                )
    bi = int(np.where(n_values == best["a"])[0][0])
    bj = int(np.where(l_values == best["b"])[0][0])
    ax.scatter(
        [bj],
        [bi],
        marker="*",
        s=300,
        facecolors="#1187BD",
        edgecolors="k",
        linewidths=1.8,
        label="recommended",
        alpha=0.4,
    )
    ax.legend(loc="upper right")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    print(f"  saved heatmap to {path}", flush=True)


def main():
    ap = argparse.ArgumentParser(
        description="MPI sweep over the truncation of a potential: (n_max, l_max) "
        "for the SCF, (m_max, n_radial) for the azimuthal-harmonic potential."
    )
    ap.add_argument(
        "--potential",
        choices=["scf", "azimuthal_harmonic"],
        default="scf",
        help="potential type to sweep (default scf)",
    )
    ap.add_argument("--file", type=str, help="Gadget snapshot (else a dummy is used)")
    ap.add_argument(
        "--centre",
        type=str,
        default="auto",
        help="centring for ParticleSystem.prepare; 'auto' (default) centres on the "
        "black holes if the snapshot has any, else by shrinking sphere",
    )
    ap.add_argument("--n", type=int, default=100_000, help="dummy particle count")
    ap.add_argument(
        "--n-max-values", type=int, default=[4, 8, 12, 16, 18, 20], nargs="*"
    )
    ap.add_argument("--l-max-values", type=int, default=[0, 2, 4, 6, 8, 10], nargs="*")
    ap.add_argument(
        "--m-max-values",
        type=int,
        default=[0, 2, 4, 6, 8],
        nargs="*",
        help="azimuthal orders (azimuthal_harmonic)",
    )
    ap.add_argument(
        "--n-radial-values",
        type=int,
        default=[20, 30, 40, 60],
        nargs="*",
        help="radial node counts (azimuthal_harmonic)",
    )
    ap.add_argument(
        "--symmetry",
        choices=sorted(lf.SYMMETRIES),
        default="none",
        help="symmetry of the azimuthal-harmonic fit (default none)",
    )
    ap.add_argument(
        "--n-points",
        type=int,
        default=2000,
        help="validation probes at particle positions (azimuthal_harmonic)",
    )
    ap.add_argument(
        "--subsample",
        type=int,
        default=200_000,
        help="cap particles used for the sweep (0 = use all)",
    )
    ap.add_argument("--n-shells", type=int, default=16)
    ap.add_argument("--n-directions", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--slack",
        type=float,
        default=0.5,
        help="recommend the cheapest orders within (1+slack) of the best grid "
        "error (the convergence knee); default 0.5",
    )
    ap.add_argument(
        "--tol",
        type=float,
        default=0.001,
        help="absolute median-error target used only to annotate the "
        "recommendation (not to choose it)",
    )
    ap.add_argument("--plot", type=str, default=None, help="save a heatmap here")
    args = ap.parse_args()

    try:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        rank, size = comm.Get_rank(), comm.Get_size()
    except Exception:
        comm, rank, size = None, 0, 1

    harmonic = args.potential == "azimuthal_harmonic"
    if harmonic:
        names = ("m_max", "n_radial")
        labels = (r"$m_{\max}$", r"$n_{\rm radial}$")
        n_values = np.sort(args.m_max_values)
        l_values = np.sort(args.n_radial_values)

        def cost(m_max, n_radial):
            return harmonic_cost(m_max, n_radial, args.symmetry)

        def build_and_validate(particles, m_max, n_radial):
            pot = lf.AzimuthalHarmonicPotential.from_particles(
                particles,
                m_max=int(m_max),
                n_radial=int(n_radial),
                n_vertical=vertical_nodes(int(n_radial), args.symmetry),
                symmetry=args.symmetry,
                progress=False,
            )
            return pot.validate(n_points=args.n_points, seed=args.seed)

    else:
        names = ("n_max", "l_max")
        labels = (r"$n_{\max}$", r"$l_{\max}$")
        n_values = np.sort(args.n_max_values)
        l_values = np.sort(args.l_max_values)
        cost = coeff_count

        def build_and_validate(particles, n_max, l_max):
            pot = lf.SCFPotential.from_particles(particles, n_max=n_max, l_max=l_max)
            return pot.validate(
                n_shells=args.n_shells, n_directions=args.n_directions, seed=args.seed
            )

    combos = [(nv, lv) for nv in n_values for lv in l_values]

    # Root loads + prepares + subsamples once, then broadcasts to every rank.
    particles = None
    if rank == 0:
        if args.file is not None:
            path = args.file
        else:
            path = os.path.join(tempfile.mkdtemp(), "snap.hdf5")
            if harmonic:
                make_dummy_barred_snapshot(path, args.n)
            else:
                make_dummy_snapshot(path, args.n)
        particles = lf.ParticleSystem.from_gadget_hdf5(path)
        centre = args.centre
        if centre == "auto":
            centre = (
                "bh_all" if np.any(particles.species == "BH") else "shrinking_sphere"
            )
        particles.prepare(centre=centre)
        particles = subsample(particles, args.subsample, seed=args.seed)
        print(
            f"[root] sweeping {len(combos)} ({names[0]}, {names[1]}) combos across "
            f"{size} rank(s); {particles.n_particles} particles "
            f"(subsample={args.subsample or 'all'})",
            flush=True,
        )
    if comm is not None:
        particles = comm.bcast(particles, root=0)

    # Each rank builds and validates its share of the grid; the root prints
    # the results.
    sweep_start = time.perf_counter()
    my_records = []
    for a, b in combos[rank::size]:
        t0 = time.perf_counter()
        vr = build_and_validate(particles, a, b)
        my_records.append(
            {
                "a": a,
                "b": b,
                "median": float(vr.median),
                "seconds": time.perf_counter() - t0,
            }
        )

    gathered = comm.gather(my_records, root=0) if comm is not None else [my_records]
    if rank != 0:
        return
    wall = time.perf_counter() - sweep_start
    records = [r for chunk in gathered for r in chunk]

    # Assemble the error grid (rows first parameter, cols second) and print it.
    lookup = {(r["a"], r["b"]): r["median"] for r in records}
    grid = np.full((len(n_values), len(l_values)), np.nan)
    for i, nv in enumerate(n_values):
        for j, lv in enumerate(l_values):
            grid[i, j] = lookup.get((nv, lv), np.nan)

    print(
        f"\nmedian |Phi_fit - Phi_direct| / |Phi_direct|  "
        f"(rows {names[0]}, cols {names[1]})"
    )
    header = "      " + "".join(f"{lv:>9d}" for lv in l_values)
    print(header)
    print("-" * len(header))
    for i, nv in enumerate(n_values):
        cells = "".join(f"{grid[i, j]:>9.3%}" for j in range(len(l_values)))
        print(f"{nv:>5d} {cells}")
    build_seconds = sum(r["seconds"] for r in records)
    print(
        f"\n{len(records)} combinations in {wall:.1f}s wall "
        f"({build_seconds:.1f}s total build+validate across {size} rank(s))"
    )

    best, best_error = recommend(records, args.slack, cost)
    at_edge = best["a"] == n_values[-1] or best["b"] == l_values[-1]
    unit = "table values" if harmonic else "coefficients"
    print()
    print(
        f"Recommended: {names[0]}={best['a']} {names[1]}={best['b']} "
        f"(median error {best['median']:.3%}, within {args.slack:.0%} of the best "
        f"grid error {best_error:.3%}; {cost(best['a'], best['b'])} {unit})"
    )
    if best["median"] <= args.tol:
        print(f"  meets the absolute target tol {args.tol:.1%}.")
    else:
        advice = (
            "more particles"
            if harmonic
            else "more particles or a disc basis if it is strongly flattened"
        )
        print(
            f"  NOTE: above the absolute target tol {args.tol:.1%}; the field may "
            f"need {advice}."
        )
    if at_edge:
        print(
            "  NOTE: the recommendation sits at the edge of the grid, so the error "
            "is still improving -- extend the swept values to be sure."
        )
    if harmonic:
        print(
            f"  -> AzimuthalHarmonicPotential.from_particles(..., m_max={best['a']}, "
            f"n_radial={best['b']}, symmetry={args.symmetry!r})"
        )
    else:
        print(f"  -> run_orbits_mpi.py --n-max {best['a']} --l-max {best['b']}")

    if args.plot is not None:
        title = (
            "Azimuthal-harmonic truncation sweep"
            if harmonic
            else "SCF truncation sweep"
        )
        plot_sweep(grid, n_values, l_values, best, args.plot, labels, title)


if __name__ == "__main__":
    abort_on_error(main)

"""Barred-galaxy reference model with an exact potential, for validating lanfear.

Builds, with AGAMA (Vasiliev 2019), a model of a barred disc galaxy whose
potential is known exactly, and writes everything the azimuthal-harmonic
validation (``validate_barred_reference.py``) needs:

* ``static.hdf5``: a Gadget-4 HDF5 particle realisation of the density,
  stars (disc + bar, PartType4) and dark matter (PartType1), all at rest
  (positions only matter for the potential fit).
* ``probes.npz``: probe points in four regions -- inside the bar, the disc
  beyond the bar, off the mid-plane, and the outer halo -- with the exact
  potential and force of the whole model, of the stars and of the dark matter.
* ``exact_tables.npz``: the azimuthal harmonics of the exact potential (cos and
  sin, m = 0..m_max, value and d/dR, d/dz, d2/dR dz) at the nodes of an
  azimuthal-harmonic grid. Loaded into lanfear they give a noise-free
  ``AzimuthalHarmonicPotential`` of the exact model, the reference for the
  orbit-level comparison.
* ``rotating.hdf5``: a population steady in the frame rotating at the bar's
  pattern speed: orbits started from the stellar density with roughly circular
  velocities, integrated in the rotating frame (AGAMA's ``Omega``) and each
  sampled once at a random late time, after phase mixing. The validation
  checks that lanfear's pattern-speed estimators recover the known speed.
* ``meta.json``: model parameters, pattern speed, grid, and the accuracy of the
  disc's CylSpline potential (the only non-analytic component).

The model (units kpc, km/s, 1e10 Msun, so G matches lanfear's default):

* exponential disc, isothermal (sech^2) vertically: mass 4, scale radius 3,
  scale height 0.3; its potential is a fine CylSpline expansion of the density;
* Ferrers (n = 2) bar along x: mass 1, semi-axes 4 : 1.6 : 1; analytic;
* Dehnen (gamma = 1, i.e. Hernquist) halo: mass 100, scale radius 20; analytic.

AGAMA's rotating-frame orbits take and return inertial velocities in the
rotating coordinates, so a sample is a snapshot at the moment the two frames
coincide.

Run in the AGAMA environment (``module restore python313; source
~/.virtualenvs/agama/bin/activate``); see ``submit_barred_reference.sh``.

    python make_barred_reference.py --out-dir DIR
"""

import argparse
import json
import os
import time

import agama
import h5py
import numpy as np

MODEL = {
    "disc_mass": 4.0,
    "disc_scale_radius": 3.0,
    "disc_scale_height": 0.3,
    "bar_mass": 1.0,
    "bar_length": 4.0,
    "bar_axis_ratio_y": 0.4,
    "bar_axis_ratio_z": 0.25,
    "halo_mass": 100.0,
    "halo_scale_radius": 20.0,
}


def build_model(cylspline_grid=60):
    """The components: (disc density, disc potential, bar, halo)."""
    disc_density = agama.Density(
        type="Disk",
        mass=MODEL["disc_mass"],
        scaleRadius=MODEL["disc_scale_radius"],
        scaleHeight=-MODEL["disc_scale_height"],  # negative: sech^2 profile
    )
    disc = agama.Potential(
        type="CylSpline",
        density=disc_density,
        mmax=0,
        gridSizeR=cylspline_grid,
        gridSizez=cylspline_grid,
        Rmin=0.02,
        Rmax=400.0,
        zmin=0.005,
        zmax=400.0,
    )
    bar = agama.Potential(
        type="Ferrers",
        mass=MODEL["bar_mass"],
        scaleRadius=MODEL["bar_length"],
        axisRatioY=MODEL["bar_axis_ratio_y"],
        axisRatioZ=MODEL["bar_axis_ratio_z"],
    )
    halo = agama.Potential(
        type="Dehnen",
        gamma=1.0,
        mass=MODEL["halo_mass"],
        scaleRadius=MODEL["halo_scale_radius"],
    )
    return disc_density, disc, bar, halo


def sample(density, n, mass, rng_seed):
    """n positions from a density, each of mass mass / n (exact total)."""
    agama.setRandomSeed(rng_seed)
    xv, _ = density.sample(n)
    return np.asarray(xv)[:, :3], np.full(n, mass / n)


def write_gadget(path, groups):
    """Write a Gadget-4 HDF5 file; groups maps PartTypeN -> (pos, vel, mass, ids)."""
    with h5py.File(path, "w") as f:
        header = f.create_group("Header")
        header.attrs["MassTable"] = np.zeros(6)
        counts = np.zeros(6, dtype=np.int64)
        for name, (pos, vel, mass, ids) in groups.items():
            counts[int(name[-1])] = len(pos)
            g = f.create_group(name)
            g.create_dataset("Coordinates", data=pos)
            g.create_dataset("Velocities", data=vel)
            g.create_dataset("Masses", data=mass)
            g.create_dataset("ParticleIDs", data=ids)
        header.attrs["NumPart_ThisFile"] = counts
        header.attrs["NumPart_Total"] = counts


def probe_points(rng, n):
    """Probe points by region (kpc)."""
    a = MODEL["bar_length"]
    b, c = a * MODEL["bar_axis_ratio_y"], a * MODEL["bar_axis_ratio_z"]
    # Inside the bar: uniform in the ellipsoid shrunk to 0.9.
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    bar = 0.9 * u * rng.uniform(0.0, 1.0, (n, 1)) ** (1 / 3) * np.array([a, b, c])
    # Disc beyond the bar: R in [5, 15], |z| < 0.5.
    R = np.exp(rng.uniform(np.log(5.0), np.log(15.0), n))
    phi = rng.uniform(0.0, 2 * np.pi, n)
    disc = np.c_[R * np.cos(phi), R * np.sin(phi), rng.uniform(-0.5, 0.5, n)]
    # Off the mid-plane: R < 10, 2 < |z| < 10.
    R = np.sqrt(rng.uniform(0.0, 100.0, n))
    phi = rng.uniform(0.0, 2 * np.pi, n)
    z = rng.choice([-1.0, 1.0], n) * rng.uniform(2.0, 10.0, n)
    above = np.c_[R * np.cos(phi), R * np.sin(phi), z]
    # Outer halo: r in [30, 150], isotropic.
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    outer = u * np.exp(rng.uniform(np.log(30.0), np.log(150.0), (n, 1)))
    return {"bar": bar, "disc": disc, "above": above, "outer": outer}


def grid_nodes(spec):
    """Node radii and heights of an AzimuthalHarmonicPotential grid.

    Mirrors AzimuthalHarmonicPotential::radial_nodes / vertical_nodes (nodes
    uniform in asinh(R / R0) and asinh(z / z0)); the validation script checks
    that the two agree before loading the tables.
    """
    xi_max = np.arcsinh(spec["radial_extent"] / spec["radial_scale"])
    R = spec["radial_scale"] * np.sinh(
        np.arange(spec["n_radial"]) * xi_max / (spec["n_radial"] - 1)
    )
    R[-1] = spec["radial_extent"]
    zeta_max = np.arcsinh(spec["vertical_extent"] / spec["vertical_scale"])
    zeta_min = 0.0 if spec["reflection_z"] else -zeta_max
    zeta = zeta_min + np.arange(spec["n_vertical"]) * (zeta_max - zeta_min) / (
        spec["n_vertical"] - 1
    )
    z = spec["vertical_scale"] * np.sinh(zeta)
    z[-1] = spec["vertical_extent"]
    if not spec["reflection_z"]:
        z[0] = -spec["vertical_extent"]
    return R, z


def harmonic_tables(potential, spec, n_azimuth=64):
    """Azimuthal harmonics of a potential and their R, z, R-z derivatives at the nodes.

    For each node the potential, force and force derivatives are evaluated at
    n_azimuth azimuths; with dPhi/dR = -(F_x cos + F_y sin), dPhi/dz = -F_z and
    d2Phi/dR dz = -(dF_x/dz cos + dF_y/dz sin), a discrete Fourier transform in
    azimuth gives the cos and sin coefficients of every quantity.
    """
    R_nodes, z_nodes = grid_nodes(spec)
    R_nodes = np.maximum(R_nodes, 1e-6 * spec["radial_scale"])
    m_max = spec["m_max"]
    azimuth = 2 * np.pi * np.arange(n_azimuth) / n_azimuth
    RR, ZZ, PP = np.meshgrid(R_nodes, z_nodes, azimuth, indexing="ij")
    points = np.c_[(RR * np.cos(PP)).ravel(), (RR * np.sin(PP)).ravel(), ZZ.ravel()]
    phi, force, deriv = potential.eval(points, pot=True, acc=True, der=True)
    cos, sin = np.cos(PP).ravel(), np.sin(PP).ravel()
    # der columns: dFx/dx, dFy/dy, dFz/dz, dFx/dy, dFy/dz, dFz/dx; dFx/dz = dFz/dx.
    quantities = np.stack(
        [
            phi,
            -(force[:, 0] * cos + force[:, 1] * sin),
            -force[:, 2],
            -(deriv[:, 5] * cos + deriv[:, 4] * sin),
        ]
    ).reshape(4, len(R_nodes), len(z_nodes), n_azimuth)
    spectrum = (
        np.fft.rfft(quantities, axis=-1) / n_azimuth
    )  # (4, nR, nz, n_azimuth//2+1)
    tables = {}
    for m in range(m_max + 1):
        scale = 1.0 if m == 0 else 2.0
        # sum f e^{-i m phi} / N = (C_m - i S_m) / 2 for m > 0 (C_0 for m = 0).
        tables[f"cos_{m}"] = scale * spectrum[..., m].real
        if m > 0:
            tables[f"sin_{m}"] = -scale * spectrum[..., m].imag
    return R_nodes, z_nodes, tables


def circular_speed(potential, R):
    """Circular speed in the mid-plane along the bar's minor axis (y)."""
    force = potential.force(np.c_[np.zeros_like(R), R, np.zeros_like(R)])
    return np.sqrt(np.maximum(-force[:, 1] * R, 0.0))


def rotating_population(potential, positions, pattern_speed, n_rotations, seed):
    """Phase-mixed snapshot of orbits integrated in the rotating frame."""
    rng = np.random.default_rng(seed)
    R = np.maximum(np.hypot(positions[:, 0], positions[:, 1]), 1e-3)
    v_c = circular_speed(potential, R)
    tangential = np.c_[-positions[:, 1] / R, positions[:, 0] / R, np.zeros(len(R))]
    velocities = 0.9 * v_c[:, None] * tangential + 0.15 * v_c[:, None] * rng.normal(
        size=positions.shape
    )
    period = 2 * np.pi / abs(pattern_speed)
    trajsize = 41
    orbits = agama.orbit(
        potential=potential,
        ic=np.c_[positions, velocities],
        time=n_rotations * period,
        trajsize=trajsize,
        Omega=pattern_speed,
    )
    pick = rng.integers(
        trajsize // 2, trajsize, len(orbits)
    )  # second half: phase-mixed
    snapshot = np.array([traj[k] for (_, traj), k in zip(orbits, pick)])
    return snapshot[:, :3], snapshot[:, 3:]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-stars", type=int, default=1_000_000)
    ap.add_argument("--n-dm", type=int, default=1_000_000)
    ap.add_argument("--n-probes", type=int, default=4000, help="per region")
    ap.add_argument(
        "--n-rotating",
        type=int,
        default=300_000,
        help="orbits in the rotating population, drawn from the stars "
        "(at most --n-stars)",
    )
    ap.add_argument(
        "--corotation-radius",
        type=float,
        default=5.0,
        help="corotation radius (kpc) setting the pattern speed (default 5)",
    )
    ap.add_argument("--n-rotations", type=float, default=10.0)
    ap.add_argument("--m-max", type=int, default=12, help="exact tables")
    ap.add_argument("--n-radial", type=int, default=80, help="exact tables")
    ap.add_argument("--n-vertical", type=int, default=80, help="exact tables")
    ap.add_argument("--extent", type=float, default=150.0, help="exact tables (kpc)")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    if args.n_rotating > args.n_stars:
        ap.error(
            f"--n-rotating ({args.n_rotating}) must not exceed "
            f"--n-stars ({args.n_stars})"
        )
    os.makedirs(args.out_dir, exist_ok=True)
    agama.setUnits(length=1, velocity=1, mass=1e10)
    t0 = time.perf_counter()

    disc_density, disc, bar, halo = build_model()
    stars = agama.Potential(disc, bar)
    total = agama.Potential(disc, bar, halo)

    # Accuracy of the (only non-analytic) disc potential: compare with a finer one.
    rng = np.random.default_rng(args.seed)
    probes = probe_points(rng, args.n_probes)
    finer = build_model(cylspline_grid=90)[1]
    disc_error = {
        region: float(np.max(np.abs(disc.potential(p) / finer.potential(p) - 1.0)))
        for region, p in probes.items()
    }
    print(
        f"disc CylSpline vs finer grid, max relative difference: {disc_error}",
        flush=True,
    )

    # Particle realisation: disc and bar stars with equal particle masses.
    n_bar = int(
        round(
            args.n_stars * MODEL["bar_mass"] / (MODEL["bar_mass"] + MODEL["disc_mass"])
        )
    )
    disc_pos, disc_mass = sample(
        disc_density, args.n_stars - n_bar, MODEL["disc_mass"], args.seed
    )
    bar_pos, bar_mass = sample(bar, n_bar, MODEL["bar_mass"], args.seed + 1)
    dm_pos, dm_mass = sample(halo, args.n_dm, MODEL["halo_mass"], args.seed + 2)
    star_pos = np.r_[disc_pos, bar_pos]
    star_mass = np.r_[disc_mass, bar_mass]
    write_gadget(
        os.path.join(args.out_dir, "static.hdf5"),
        {
            "PartType4": (
                star_pos,
                np.zeros_like(star_pos),
                star_mass,
                np.arange(len(star_pos)),
            ),
            "PartType1": (
                dm_pos,
                np.zeros_like(dm_pos),
                dm_mass,
                np.arange(len(dm_pos)) + len(star_pos),
            ),
        },
    )
    print(
        f"static realisation: {len(star_pos)} stars, {len(dm_pos)} dark matter",
        flush=True,
    )

    # Exact potential and force at the probes.
    arrays = {}
    for region, points in probes.items():
        arrays[f"{region}_points"] = points
        for name, potential in (("total", total), ("stars", stars), ("dm", halo)):
            phi, force = potential.eval(points, pot=True, acc=True)
            arrays[f"{region}_{name}_potential"] = phi
            arrays[f"{region}_{name}_force"] = force
    np.savez(os.path.join(args.out_dir, "probes.npz"), **arrays)

    # Harmonic tables of the exact potential.
    spec = {
        "m_max": args.m_max,
        "n_radial": args.n_radial,
        "n_vertical": args.n_vertical,
        "radial_scale": 1.0,
        "vertical_scale": MODEL["disc_scale_height"],
        "radial_extent": args.extent,
        "vertical_extent": args.extent,
        "reflection_z": True,
    }
    R_nodes, z_nodes, tables = harmonic_tables(total, spec)
    np.savez(
        os.path.join(args.out_dir, "exact_tables.npz"),
        radial_nodes=R_nodes,
        vertical_nodes=z_nodes,
        **{
            f"{key}_{q}": tables[key][i]
            for key in tables
            for i, q in enumerate(("value", "d_R", "d_z", "d_Rz"))
        },
    )
    print("exact harmonic tables written", flush=True)

    # Steady rotating population.
    R_cr = args.corotation_radius
    pattern_speed = float(circular_speed(total, np.array([R_cr]))[0] / R_cr)
    chosen = rng.choice(len(star_pos), size=args.n_rotating, replace=False)
    rot_pos, rot_vel = rotating_population(
        total, star_pos[chosen], pattern_speed, args.n_rotations, args.seed + 3
    )
    rot_mass = np.full(len(rot_pos), MODEL["disc_mass"] + MODEL["bar_mass"]) / len(
        rot_pos
    )
    write_gadget(
        os.path.join(args.out_dir, "rotating.hdf5"),
        {"PartType4": (rot_pos, rot_vel, rot_mass, np.arange(len(rot_pos)))},
    )
    print(
        f"rotating population: {len(rot_pos)} orbits, pattern speed {pattern_speed:.4f}",
        flush=True,
    )

    meta = {
        "model": MODEL,
        "units": "kpc, km/s, 1e10 Msun",
        "pattern_speed": pattern_speed,
        "corotation_radius": R_cr,
        "n_rotations": args.n_rotations,
        "exact_table_grid": spec,
        "disc_cylspline_error": disc_error,
        "n_stars": len(star_pos),
        "n_dm": len(dm_pos),
        "seed": args.seed,
        "build_seconds": time.perf_counter() - t0,
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"done in {meta['build_seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()

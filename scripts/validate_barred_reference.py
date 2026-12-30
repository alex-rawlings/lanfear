"""Validate the azimuthal-harmonic potential on the AGAMA barred reference model.

Reads the output of ``make_barred_reference.py`` and runs six studies,
writing ``results.json``, ``summary.md`` and figures to the same directory:

* ``accuracy``: potential and force errors against the exact potential, by
  region (bar, disc, off-plane, outer halo), for three ways of fitting the
  realisation -- stars with ``AzimuthalHarmonicPotential`` (bisymmetric), with
  ``MiyamotoNagaiBasisPotential`` or with ``SCFPotential``, each plus an SCF
  halo -- at several particle numbers. The reference is the exact potential,
  not a direct sum, so there is no shot noise in the truth.
* ``softening``: the stellar fit's error by region for adaptive softening
  (factor x neighbour rank) and fixed softening lengths.
* ``orbits``: the same initial conditions (from the rotating population)
  integrated and classified in the exact model (a noise-free
  ``AzimuthalHarmonicPotential`` built from its harmonic tables) and in the
  fitted composites, all rotating at the bar's pattern speed: frequency
  differences and the fraction of orbits whose family label agrees.
* ``pattern_speed``: the bar's pattern speed from the rotating population with
  ``bar_region`` (harmonic) and ``estimate_pattern_speed`` (tensor), against
  the known value.
* ``benchmarks``: fit time against particle number and grid size, and
  accelerations per second per thread against m_max (with the SCF for scale).
* ``irregular``: how the fraction of orbits flagged irregular depends on the
  stellar fit's softening and grid (``IRREGULAR_VARIANTS``), against the same
  orbits in the exact model. Integrates the orbits once per variant.

    python validate_barred_reference.py --dir DIR [--studies accuracy orbits ...]

Run with the lanfear environment (``load_py313``); OpenMP uses every core.
The model frame is used as is (no ``prepare``): the realisation is centred and
the bar lies along x, as in the exact potential and tables.
"""

import argparse
import json
import os
import subprocess
import sys
import time

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402

import lanfear as lf  # noqa: E402
from lanfear import _core  # noqa: E402

REGIONS = ("bar", "disc", "above", "outer")
STUDIES = (
    "accuracy",
    "softening",
    "orbits",
    "pattern_speed",
    "benchmarks",
    "irregular",
)
# Variants of the stellar azimuthal-harmonic fit for the irregular-flag study.
IRREGULAR_VARIANTS = {
    "default": {},
    "fixed softening 0.1": {"softening": 0.1},
    "fixed softening 0.2": {"softening": 0.2},
    "adaptive f=0.5": {"softening_factor": 0.5},
    "n_radial 20": {"n_radial": 20, "n_vertical": 20},
    "n_radial 80": {"n_radial": 80, "n_vertical": 80},
}
G = lf.SCFPotential.DEFAULT_G
HALO = {"n_max": 16, "l_max": 4}
STAR_SCF = {"n_max": 16, "l_max": 8}
ORBIT_FITS = (
    "azimuthal_harmonic",
    "azimuthal_harmonic_triaxial",
    "miyamoto_nagai",
    "scf",
)


# ----------------------------------------------------------------- loading
def load(directory):
    with open(os.path.join(directory, "meta.json")) as f:
        meta = json.load(f)
    probes = dict(np.load(os.path.join(directory, "probes.npz")))
    return meta, probes


def load_particles(path, n_per_species=None, seed=0):
    """A ParticleSystem from a snapshot, optionally subsampled per species."""
    ps = lf.ParticleSystem.from_gadget_hdf5(path)
    if n_per_species is not None:
        rng = np.random.default_rng(seed)
        keep = np.zeros(ps.n_particles, dtype=bool)
        for label in np.unique(ps.species):
            members = np.flatnonzero(ps.species == label)
            take = min(n_per_species, len(members))
            keep[rng.choice(members, size=take, replace=False)] = True
        mass_scale = np.ones(ps.n_particles)
        for label in np.unique(ps.species):
            members = ps.species == label
            mass_scale[members] = ps.mass[members].sum() / ps.mass[members & keep].sum()
        ps = lf.ParticleSystem(
            pos=ps.pos[keep],
            vel=ps.vel[keep],
            mass=ps.mass[keep] * mass_scale[keep],
            ids=ps.ids[keep],
            species=ps.species[keep],
        )
    ps.estimate_scale_radius()
    return ps


# ------------------------------------------------------------------ errors
def physical(pot, points):
    """Potential and force (physical units) of a lanfear potential."""
    phi = pot.potential(points) * pot.velocity_unit**2
    force = pot.acceleration(points) * pot.velocity_unit**2 / pot.scale_radius
    return phi, force


def region_errors(pot, probes, which):
    """Median and 95th-percentile potential and force errors per region."""
    out = {}
    for region in REGIONS:
        points = probes[f"{region}_points"]
        phi, force = physical(pot, points)
        exact_phi = probes[f"{region}_{which}_potential"]
        exact_force = probes[f"{region}_{which}_force"]
        phi_error = np.abs(phi / exact_phi - 1.0)
        force_error = np.linalg.norm(force - exact_force, axis=1) / np.linalg.norm(
            exact_force, axis=1
        )
        out[region] = {
            "potential_median": float(np.median(phi_error)),
            "potential_p95": float(np.percentile(phi_error, 95)),
            "force_median": float(np.median(force_error)),
            "force_p95": float(np.percentile(force_error, 95)),
        }
    return out


def fit_composite(ps, stars):
    """Composite of a stellar component (by name) and an SCF halo."""
    star_spec = {
        "azimuthal_harmonic": lf.azimuthal_harmonic_component(
            symmetry="bisymmetric", progress=False
        ),
        "azimuthal_harmonic_triaxial": lf.azimuthal_harmonic_component(
            symmetry="triaxial", progress=False
        ),
        "miyamoto_nagai": lf.mn_basis_component(),
        "scf": lf.scf_component(**STAR_SCF),
    }[stars]
    return lf.MultiComponentPotential.from_particles(
        ps, components={"STAR": star_spec, "DM": lf.scf_component(**HALO)}
    )


# ----------------------------------------------------------------- studies
def study_accuracy(args, meta, probes):
    results = {}
    for n in args.n_values:
        ps = load_particles(args.static, n_per_species=n, seed=args.seed)
        for stars in ("azimuthal_harmonic", "miyamoto_nagai", "scf"):
            t0 = time.perf_counter()
            pot = fit_composite(ps, stars)
            seconds = time.perf_counter() - t0
            results[f"{stars}/{n}"] = {
                "n_per_species": n,
                "stars": stars,
                "fit_seconds": seconds,
                "total": region_errors(pot, probes, "total"),
                "stars_only": region_errors(
                    pot._sub_potentials["STAR"], probes, "stars"
                ),
            }
            print(f"accuracy {stars} N={n}: fitted in {seconds:.1f} s", flush=True)
    return results


def study_softening(args, meta, probes):
    ps = load_particles(args.static, n_per_species=args.softening_n, seed=args.seed)
    stars = ps.select(ps.species_mask("STAR"))
    variants = [
        (f"adaptive f={f} k={k}", {"softening_factor": f, "n_neighbours": k})
        for f in (0.1, 0.25, 0.5, 1.0)
        for k in (16, 32, 64)
    ]
    variants.append(("adaptive f=0.25 k=32 no cap", {"max_softening": np.inf}))
    variants += [(f"fixed {eps}", {"softening": eps}) for eps in (0.02, 0.05, 0.1, 0.2)]
    results = {}
    for label, options in variants:
        pot = lf.AzimuthalHarmonicPotential.from_particles(
            stars, symmetry="bisymmetric", progress=False, **options
        )
        results[label] = {
            "errors": region_errors(pot, probes, "stars"),
            "softening": pot.softening_statistics(),
        }
        print(f"softening {label}: done", flush=True)
    return results


def exact_potential(directory, meta):
    """The exact model as a noise-free AzimuthalHarmonicPotential.

    HO units are chosen equal to the physical ones (length 1 kpc, mass 1/G),
    so the tables (km^2/s^2) load directly.
    """
    spec = meta["exact_table_grid"]
    tables = np.load(os.path.join(directory, "exact_tables.npz"))
    core = _core.AzimuthalHarmonicPotential(
        spec["m_max"],
        spec["n_radial"],
        spec["n_vertical"],
        spec["radial_scale"],
        spec["vertical_scale"],
        spec["radial_extent"],
        spec["vertical_extent"],
        spec["reflection_z"],
        max(8, spec["m_max"]),
    )
    if not (
        np.allclose(core.radial_nodes, tables["radial_nodes"], rtol=1e-12, atol=1e-6)
        and np.allclose(core.vertical_nodes, tables["vertical_nodes"], rtol=1e-12)
    ):
        raise RuntimeError("exact tables were computed on different grid nodes")
    for m in range(0, spec["m_max"] + 1, 2):  # the model is bisymmetric
        for kind in ("cos", "sin") if m else ("cos",):
            key = f"{kind}_{m}"
            core.set_harmonic(
                m,
                kind,
                *(
                    np.ascontiguousarray(tables[f"{key}_{q}"])
                    for q in ("value", "d_R", "d_z", "d_Rz")
                ),
            )
    empty = np.zeros((0, 3))
    return lf.AzimuthalHarmonicPotential(
        core, 1.0, 1.0 / G, empty, np.zeros(0), np.zeros(0), "bisymmetric", G=G
    )


def study_orbits(args, meta, probes):
    exact = exact_potential(args.dir, meta)
    exact_check = region_errors(exact, probes, "total")
    print(f"exact tables vs exact potential: {exact_check}", flush=True)
    omega = np.array([0.0, 0.0, meta["pattern_speed"]])
    rotating = load_particles(os.path.join(args.dir, "rotating.hdf5"))
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(rotating.n_particles, size=args.n_orbits, replace=False)
    ics = rotating.select(np.isin(np.arange(rotating.n_particles), chosen))
    ps = load_particles(args.static, n_per_species=args.orbit_n, seed=args.seed)
    options = dict(
        family="STAR", n_periods=50, n_samples=4096, comm=None, progress=False
    )

    exact.pattern_speed = omega
    reference = lf.analyse_family(exact, ics, **options)
    reference_cls = reference.classify(drop_runaways=False)
    regular = reference_cls.names != "irregular"
    # Chaos floor: the exact model again at 10x looser tolerances. Orbits whose
    # label changes then are sensitive to any perturbation, fit or not.
    floor = lf.analyse_family(exact, ics, abs_tol=1e-11, rel_tol=1e-10, **options)
    floor_same = floor.classify(drop_runaways=False).names == reference_cls.names
    results = {
        "exact_tables_check": exact_check,
        "irregular_fraction_reference": float(np.mean(~regular)),
        "chaos_floor_agreement": float(np.mean(floor_same)),
        "chaos_floor_agreement_regular": float(np.mean(floor_same[regular])),
        "regular_fraction": float(np.mean(regular)),
    }
    for stars in ORBIT_FITS:
        pot = fit_composite(ps, stars)
        pot.pattern_speed = omega
        fitted = lf.analyse_family(pot, ics, **options)
        fitted_cls = fitted.classify(drop_runaways=False)
        ok = reference.ok & fitted.ok
        # Fundamentals are in each potential's own HO units: convert to physical.
        reference_freq = reference.fundamentals[ok] / reference.time_unit
        fitted_freq = fitted.fundamentals[ok] / fitted.time_unit
        freq_diff = np.abs(fitted_freq - reference_freq) / np.abs(reference_freq)
        same = fitted_cls.names == reference_cls.names
        results[stars] = {
            "n_orbits": int(len(ics.ids)),
            "both_ok": int(ok.sum()),
            "frequency_difference_median": float(
                np.nanmedian(np.max(freq_diff, axis=1))
            ),
            "frequency_difference_p90": float(
                np.nanpercentile(np.max(freq_diff, axis=1), 90)
            ),
            "family_agreement": float(np.mean(same)),
            "family_agreement_regular": float(np.mean(same[regular])),
            # Shape (box / tube axis / ...) ignores the regularity flag.
            "shape_agreement": float(np.mean(fitted_cls.shape == reference_cls.shape)),
            "irregular_fraction": float(np.mean(fitted_cls.names == "irregular")),
            "jacobi_drift_median": float(
                np.median(fitted.column("energy_drift")[fitted.ok])
            ),
            "families_reference": reference_cls.counts(),
            "families_fitted": fitted_cls.counts(),
        }
        print(f"orbits {stars}: agreement {np.mean(same):.1%}", flush=True)
    results["reference_jacobi_drift_median"] = float(
        np.median(reference.column("energy_drift")[reference.ok])
    )
    return results


def _regularity_summary(results, cls):
    """Irregular fractions by criterion and the diffusion-rate distribution."""
    from lanfear.classify import Regularity

    rate = results.diffusion_rate()
    finite = rate[np.isfinite(rate)]
    return {
        "irregular_fraction": float(np.mean(cls.names == "irregular")),
        "spectral_fraction": float(np.mean(cls.regularity == Regularity.IRREGULAR)),
        "diffusing_fraction": float(np.mean(cls.regularity == Regularity.DIFFUSING)),
        "diffusion_rate_median": float(np.median(finite)),
        "diffusion_rate_p90": float(np.percentile(finite, 90)),
    }


def study_irregular(args, meta, probes):
    """Why fitted azimuthal-harmonic potentials flag more orbits irregular.

    The same orbits in the exact model and in stellar fits that differ in
    smoothing (softening) and grid resolution: if grid-scale roughness from
    shot noise drives spurious frequency diffusion, smoothing should bring the
    irregular fraction down towards the exact model's.
    """
    exact = exact_potential(args.dir, meta)
    omega = np.array([0.0, 0.0, meta["pattern_speed"]])
    rotating = load_particles(os.path.join(args.dir, "rotating.hdf5"))
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(rotating.n_particles, size=args.n_orbits, replace=False)
    ics = rotating.select(np.isin(np.arange(rotating.n_particles), chosen))
    ps = load_particles(args.static, n_per_species=args.orbit_n, seed=args.seed)
    options = dict(
        family="STAR", n_periods=50, n_samples=4096, comm=None, progress=False
    )

    exact.pattern_speed = omega
    reference = lf.analyse_family(exact, ics, **options)
    reference_cls = reference.classify(drop_runaways=False)
    out = {"reference": _regularity_summary(reference, reference_cls)}
    print(f"irregular reference: {out['reference']}", flush=True)
    for label, star_options in IRREGULAR_VARIANTS.items():
        pot = lf.MultiComponentPotential.from_particles(
            ps,
            components={
                "STAR": lf.azimuthal_harmonic_component(
                    symmetry="bisymmetric", progress=False, **star_options
                ),
                "DM": lf.scf_component(**HALO),
            },
        )
        pot.pattern_speed = omega
        fitted = lf.analyse_family(pot, ics, **options)
        cls = fitted.classify(drop_runaways=False)
        regular = reference_cls.names != "irregular"
        ok = reference.ok & fitted.ok
        freq_diff = np.max(
            np.abs(
                fitted.fundamentals[ok] / fitted.time_unit
                - reference.fundamentals[ok] / reference.time_unit
            )
            / np.abs(reference.fundamentals[ok] / reference.time_unit),
            axis=1,
        )
        out[label] = {
            **_regularity_summary(fitted, cls),
            "family_agreement_regular": float(
                np.mean((cls.names == reference_cls.names)[regular])
            ),
            "shape_agreement": float(np.mean(cls.shape == reference_cls.shape)),
            "frequency_difference_median": float(np.nanmedian(freq_diff)),
            "stellar_force_error_bar": region_errors(
                pot._sub_potentials["STAR"], probes, "stars"
            )["bar"]["force_median"],
            "stellar_force_error_disc": region_errors(
                pot._sub_potentials["STAR"], probes, "stars"
            )["disc"]["force_median"],
        }
        print(f"irregular {label}: {out[label]}", flush=True)
    return out


def study_pattern_speed(args, meta, probes):
    ps = load_particles(os.path.join(args.dir, "rotating.hdf5"))
    true = meta["pattern_speed"]
    region = ps.bar_region()
    tensor = ps.estimate_pattern_speed(check_rigidity=False)
    profile = ps.harmonic_pattern_speed()
    axes = profile.plot()
    axes[0].axhline(true, color="k", lw=0.8)
    axes[0].figure.savefig(os.path.join(args.dir, "pattern_speed_profile.png"), dpi=200)
    return {
        "true": true,
        "harmonic": region.pattern_speed,
        "harmonic_uncertainty": region.uncertainty,
        "harmonic_pull": (region.pattern_speed - true) / region.uncertainty,
        "plateau_radius": region.plateau_radius,
        "phase_constant_radius": region.phase_constant_radius,
        "bar_length": meta["model"]["bar_length"],
        "tensor": float(tensor["pattern_speed"][2]),
        "tensor_uncertainty": float(tensor["pattern_speed_uncertainty"][2]),
    }


def throughput(m_max, n_points=300_000):
    """Accelerations per second (this process; run with OMP_NUM_THREADS=1)."""
    rng = np.random.default_rng(0)
    pos = rng.normal(scale=2.0, size=(200_000, 3))
    mass = np.full(len(pos), 1.0 / len(pos))
    points = rng.normal(scale=3.0, size=(n_points, 3))
    if m_max < 0:  # the SCF, for scale
        core = _core.SCFPotential(STAR_SCF["n_max"], STAR_SCF["l_max"], pos, mass)
    else:
        core = _core.AzimuthalHarmonicPotential(
            m_max, 40, 79, 0.5, 0.3, 20.0, 20.0, False, 8
        )
        terms = lf.SYMMETRIES["none"].terms(m_max)
        core.fit_from_particles(pos[:2000], mass[:2000], np.full(2000, 0.1), terms)
    t0 = time.perf_counter()
    core.acceleration_batch(points)
    return n_points / (time.perf_counter() - t0)


def study_benchmarks(args, meta, probes):
    results = {"fit_vs_n": {}, "fit_vs_grid": {}, "accelerations_per_second": {}}
    full = load_particles(args.static)
    stars = full.select(full.species_mask("STAR"))
    for n in args.benchmark_n:
        sub = stars.random_subset(
            min(n, stars.n_particles), rng=np.random.default_rng(0)
        )
        t0 = time.perf_counter()
        lf.AzimuthalHarmonicPotential.from_particles(
            sub, symmetry="bisymmetric", progress=False
        )
        results["fit_vs_n"][n] = time.perf_counter() - t0
    sub = stars.random_subset(100_000, rng=np.random.default_rng(0))
    for n_radial in (20, 40, 60, 80):
        t0 = time.perf_counter()
        lf.AzimuthalHarmonicPotential.from_particles(
            sub,
            symmetry="bisymmetric",
            n_radial=n_radial,
            n_vertical=n_radial,
            progress=False,
        )
        results["fit_vs_grid"][n_radial] = time.perf_counter() - t0
    for m_max in (-1, 2, 4, 6, 8, 12, 16):
        out = subprocess.run(
            [sys.executable, __file__, "--throughput", str(m_max)],
            capture_output=True,
            text=True,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
            check=True,
        )
        label = "scf" if m_max < 0 else f"m_max={m_max}"
        results["accelerations_per_second"][label] = float(
            out.stdout.strip().splitlines()[-1]
        )
    results["threads"] = int(os.environ.get("OMP_NUM_THREADS", os.cpu_count()))
    return results


# ----------------------------------------------------------------- summary
def write_summary(path, results):
    lines = ["# Barred reference validation\n"]
    if "accuracy" in results:
        lines.append(
            "## Accuracy against the exact potential (total, median / 95th pct)\n"
        )
        lines.append("| stars | N per species | " + " | ".join(REGIONS) + " |")
        lines.append("|---|---|" + "---|" * len(REGIONS))
        for entry in results["accuracy"].values():
            cells = [
                f"Φ {e['potential_median']:.1e}/{e['potential_p95']:.1e}, "
                f"F {e['force_median']:.1e}/{e['force_p95']:.1e}"
                for e in (entry["total"][r] for r in REGIONS)
            ]
            lines.append(
                f"| {entry['stars']} | {entry['n_per_species']} | "
                + " | ".join(cells)
                + " |"
            )
        lines.append("")
    if "softening" in results:
        lines.append("## Softening (stars only, median force error)\n")
        lines.append("| variant | median ε | " + " | ".join(REGIONS) + " |")
        lines.append("|---|---|" + "---|" * len(REGIONS))
        for label, entry in results["softening"].items():
            cells = [f"{entry['errors'][r]['force_median']:.2e}" for r in REGIONS]
            lines.append(
                f"| {label} | {entry['softening']['median']:.3f} | "
                + " | ".join(cells)
                + " |"
            )
        lines.append("")
    if "orbits" in results:
        lines.append("## Orbits against the exact model\n")
        o = results["orbits"]
        lines.append(
            f"Chaos floor (exact model at 10x looser tolerances): {o['chaos_floor_agreement']:.1%} "
            f"of labels agree ({o['chaos_floor_agreement_regular']:.1%} of the "
            f"{o['regular_fraction']:.0%} regular orbits).\n"
        )
        lines.append(
            "| stars | family agreement (all / regular) | shape agreement | irregular "
            f"(reference {o.get('irregular_fraction_reference', float('nan')):.1%}) | "
            "max-axis frequency diff (median / p90) | Jacobi drift |"
        )
        lines.append("|---|---|---|---|---|---|")
        for stars in ORBIT_FITS:
            if stars not in o:
                continue
            e = o[stars]
            lines.append(
                f"| {stars} | {e['family_agreement']:.1%} / {e['family_agreement_regular']:.1%} | "
                f"{e.get('shape_agreement', float('nan')):.1%} | "
                f"{e.get('irregular_fraction', float('nan')):.1%} | "
                f"{e['frequency_difference_median']:.1e} / {e['frequency_difference_p90']:.1e} | "
                f"{e['jacobi_drift_median']:.1e} |"
            )
        lines.append("")
    if "pattern_speed" in results:
        e = results["pattern_speed"]
        lines.append("## Pattern speed\n")
        lines.append(
            f"true {e['true']:.3f}; harmonic {e['harmonic']:.3f} ± {e['harmonic_uncertainty']:.3f} "
            f"(pull {e['harmonic_pull']:+.1f}); tensor {e['tensor']:.3f} ± {e['tensor_uncertainty']:.3f}; "
            f"plateau R {e['plateau_radius']:.2f}, phase R {e['phase_constant_radius']:.2f} "
            f"(bar length {e['bar_length']})\n"
        )
    if "irregular" in results:
        lines.append("## Irregular flags against smoothing and grid\n")
        lines.append(
            "| fit | irregular (spectral / diffusing) | diffusion rate median / p90 | "
            "family agreement (regular) | shape agreement | frequency diff | stellar force error bar / disc |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for label, e in results["irregular"].items():
            if label == "reference":
                lines.append(
                    f"| exact model | {e['irregular_fraction']:.1%} ({e['spectral_fraction']:.1%} / "
                    f"{e['diffusing_fraction']:.1%}) | {e['diffusion_rate_median']:.1e} / "
                    f"{e['diffusion_rate_p90']:.1e} | -- | -- | -- | -- |"
                )
                continue
            lines.append(
                f"| {label} | {e['irregular_fraction']:.1%} ({e['spectral_fraction']:.1%} / "
                f"{e['diffusing_fraction']:.1%}) | {e['diffusion_rate_median']:.1e} / "
                f"{e['diffusion_rate_p90']:.1e} | {e['family_agreement_regular']:.1%} | "
                f"{e['shape_agreement']:.1%} | {e['frequency_difference_median']:.1e} | "
                f"{e['stellar_force_error_bar']:.1e} / {e['stellar_force_error_disc']:.1e} |"
            )
        lines.append("")
    if "benchmarks" in results:
        e = results["benchmarks"]
        lines.append("## Benchmarks\n")
        lines.append(f"fit time vs N ({e['threads']} threads): {e['fit_vs_n']}\n")
        lines.append(f"fit time vs n_radial (N = 1e5): {e['fit_vs_grid']}\n")
        lines.append(
            f"accelerations per second per thread: {e['accelerations_per_second']}\n"
        )
    with open(path, "w") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", help="output directory of make_barred_reference.py")
    ap.add_argument("--studies", nargs="*", default=list(STUDIES), choices=STUDIES)
    ap.add_argument(
        "--n-values", type=int, nargs="*", default=[100_000, 300_000, 1_000_000]
    )
    ap.add_argument("--softening-n", type=int, default=300_000)
    ap.add_argument("--orbit-n", type=int, default=1_000_000)
    ap.add_argument("--n-orbits", type=int, default=4000)
    ap.add_argument(
        "--benchmark-n",
        type=int,
        nargs="*",
        default=[10_000, 30_000, 100_000, 300_000, 1_000_000],
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--throughput", type=int, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.throughput is not None:  # internal: single-thread benchmark
        print(throughput(args.throughput))
        return
    lf.set_verbosity("WARNING")
    args.static = os.path.join(args.dir, "static.hdf5")
    meta, probes = load(args.dir)

    results_path = os.path.join(args.dir, "results.json")
    results = {}
    if os.path.exists(results_path):
        with open(results_path) as f:
            results = json.load(f)
    runners = {
        "accuracy": study_accuracy,
        "softening": study_softening,
        "orbits": study_orbits,
        "pattern_speed": study_pattern_speed,
        "benchmarks": study_benchmarks,
        "irregular": study_irregular,
    }
    for study in args.studies:
        t0 = time.perf_counter()
        results[study] = runners[study](args, meta, probes)
        print(f"== {study} done in {time.perf_counter() - t0:.0f} s", flush=True)
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        write_summary(os.path.join(args.dir, "summary.md"), results)


if __name__ == "__main__":
    main()

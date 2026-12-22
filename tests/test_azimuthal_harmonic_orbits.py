"""Azimuthal-harmonic potential: orbit integration and composites.

Checks that ``AzimuthalHarmonicPotential`` works throughout the orbit API:

* energy is conserved in the static potential and the Jacobi integral in the
  rotating one (a pattern speed, as for a bar), over 50 periods. At the general
  integrator tolerances (1e-10 / 1e-9) the drift is ~1e-6 (median), about 100x
  the SCF's: the tables are piecewise cubic, and every cell boundary an orbit
  crosses costs the adaptive integrator a little accuracy. It falls in
  proportion to the tolerance, so this potential (and any composite containing
  it) defaults to 1e-12 / 1e-11, which matches the SCF in about the same run
  time (the forces are cheaper);
* ``analyse_family`` and ``classify`` run end to end on a two-Plummer bar;
  launched under MPI (``mpirun -n P``) the result must equal the serial one;
* a three-species composite (barred stars, gas, dark matter) builds,
  validates, pickles and integrates, and its components carry their geometry
  for rotation-sense apertures.

    python tests/test_azimuthal_harmonic_orbits.py              # serial
    mpirun -n 3 python tests/test_azimuthal_harmonic_orbits.py  # with MPI parity
"""

import os
import pickle
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lanfear as lf  # noqa: E402
from lanfear.rotation_sense import _auto_geometry  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_azimuthal_harmonic_fit import plummer_sample  # noqa: E402

N_PERIODS = 50
PATTERN_SPEED = 0.25  # HO units: corotation near R ~ 3, outside the bar


def circular_velocities(pos, mass, rng, dispersion=0.15):
    """Roughly circular prograde velocities from the enclosed mass (G = 1)."""
    r = np.linalg.norm(pos, axis=1)
    order = np.argsort(r)
    enclosed = np.empty_like(r)
    enclosed[order] = np.cumsum(mass[order])
    v_circ = np.sqrt(enclosed / np.maximum(r, 1e-3))
    R = np.maximum(np.hypot(pos[:, 0], pos[:, 1]), 1e-6)
    tangential = np.c_[-pos[:, 1] / R, pos[:, 0] / R, np.zeros(len(pos))]
    vel = v_circ[:, None] * tangential
    return vel + dispersion * v_circ[:, None] * rng.normal(size=pos.shape)


def bar_particles(n=16_000, seed=0):
    """Two-Plummer bar with roughly circular velocities, G = 1 units."""
    rng = np.random.default_rng(seed)
    pos = np.r_[
        plummer_sample(rng, n // 2, 0.5, [1.0, 0.0, 0.0]),
        plummer_sample(rng, n // 2, 0.5, [-1.0, 0.0, 0.0]),
    ]
    mass = np.full(len(pos), 1.0 / len(pos))
    ps = lf.ParticleSystem(
        pos=pos,
        vel=circular_velocities(pos, mass, rng),
        mass=mass,
        ids=np.arange(len(pos)),
        species=np.full(len(pos), "STAR"),
    )
    ps.scale_radius = 1.0
    return ps


@pytest.fixture(scope="module")
def bar():
    ps = bar_particles()
    pot = lf.AzimuthalHarmonicPotential.from_particles(
        ps, m_max=6, symmetry="bisymmetric", n_radial=30, progress=False, G=1.0
    )
    return ps, pot


def initial_states(ps, n=60, seed=1, r_min=1.0):
    """Random particles' phase-space states (HO units, G = 1) beyond r_min.

    Orbits starting near the centre of the two-Plummer bar are skipped: there the
    radial force points outwards (towards the two lumps), so the orbit period
    estimate is undefined and the integrator flags them (status 1), whatever the
    potential.
    """
    rng = np.random.default_rng(seed)
    outside = np.flatnonzero(np.linalg.norm(ps.pos, axis=1) > r_min)
    chosen = rng.choice(outside, size=n, replace=False)
    return np.ascontiguousarray(np.c_[ps.pos[chosen], ps.vel[chosen]])


def energy_drift(summary):
    """Fraction of orbits integrated cleanly and their energy (Jacobi) drifts."""
    columns = list(lf.SUMMARY_COLUMNS)
    ok = summary[:, columns.index("status")] == 0
    return ok.mean(), summary[ok, columns.index("energy_drift")]


def test_integration_tolerances(three_species):
    """Each potential's default tolerances; composites take the tightest."""
    from lanfear.orbits import _resolve_tolerances

    _, composite = three_species
    assert lf.AzimuthalHarmonicPotential.DEFAULT_ABS_TOL == 1e-12
    assert lf.AzimuthalHarmonicPotential.DEFAULT_REL_TOL == 1e-11
    assert lf.SCFPotential.DEFAULT_ABS_TOL == 1e-10
    assert lf.SCFPotential.DEFAULT_REL_TOL == 1e-9
    assert composite.integration_tolerances == (1e-12, 1e-11)
    assert composite._sub_potentials["DM"].integration_tolerances == (1e-10, 1e-9)
    assert _resolve_tolerances(composite, None, None) == (1e-12, 1e-11)
    assert _resolve_tolerances(composite, 1e-8, None) == (1e-8, 1e-11)


def test_energy_conserved_static(bar):
    ps, pot = bar
    states = initial_states(ps)
    ok, drift = energy_drift(
        pot.core.integrate_batch(
            states, n_periods=N_PERIODS, n_samples=2048, abs_tol=1e-10, rel_tol=1e-9
        )
    )
    print(
        f"  tolerance 1e-10:   median drift {np.median(drift):.1e}, max {drift.max():.1e}"
    )
    assert ok == 1.0
    assert np.median(drift) < 1e-5 and drift.max() < 1e-4
    ok, drift = energy_drift(
        pot.core.integrate_batch(
            states, n_periods=N_PERIODS, n_samples=2048, abs_tol=1e-12, rel_tol=1e-11
        )
    )
    print(
        f"  tolerance 1e-12:   median drift {np.median(drift):.1e}, max {drift.max():.1e}"
    )
    assert np.median(drift) < 1e-7 and drift.max() < 3e-6


def test_jacobi_integral_conserved_rotating(bar):
    ps, pot = bar
    states = initial_states(ps, seed=2)
    rotating = dict(
        n_periods=N_PERIODS, n_samples=2048, pattern_speed=(0.0, 0.0, PATTERN_SPEED)
    )
    ok, drift = energy_drift(
        pot.core.integrate_batch(states, abs_tol=1e-10, rel_tol=1e-9, **rotating)
    )
    print(
        f"  tolerance 1e-10:   median Jacobi drift {np.median(drift):.1e}, max {drift.max():.1e}"
    )
    assert ok == 1.0
    assert np.median(drift) < 1e-5 and drift.max() < 1e-4
    ok, drift = energy_drift(
        pot.core.integrate_batch(states, abs_tol=1e-12, rel_tol=1e-11, **rotating)
    )
    print(
        f"  tolerance 1e-12:   median Jacobi drift {np.median(drift):.1e}, max {drift.max():.1e}"
    )
    assert np.median(drift) < 1e-7 and drift.max() < 3e-6


def _mpi():
    try:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        return comm, comm.Get_rank(), comm.Get_size()
    except Exception:
        return None, 0, 1


def test_analyse_family_and_classify_on_bar():
    """The full pipeline on a rotating bar; under MPI it must equal serial."""
    comm, rank, size = _mpi()
    particles = potential = None
    if rank == 0:
        particles = bar_particles(n=4_000, seed=3)
        potential = lf.AzimuthalHarmonicPotential.from_particles(
            particles,
            m_max=6,
            symmetry="bisymmetric",
            n_radial=24,
            progress=False,
            G=1.0,
        )
        potential.pattern_speed = np.array([0.0, 0.0, PATTERN_SPEED])
    options = dict(family="STAR", n_periods=20, n_samples=1024)
    results = lf.analyse_family(potential, particles, comm="auto", **options)
    if rank != 0:
        return
    drift = results.column("energy_drift")[results.ok]
    print(
        f"  [{size} rank(s)] {len(results.ids)} orbits, {np.mean(results.ok):.1%} ok, "
        f"median Jacobi drift {np.median(drift):.1e}"
    )
    # Orbits starting in the bar centre fail the period estimate (see
    # initial_states), as they do with any potential. The potential's own
    # (tight) tolerances apply by default.
    assert np.mean(results.ok) > 0.75
    assert np.median(drift) < 1e-7
    np.testing.assert_allclose(results.pattern_speed, [0.0, 0.0, PATTERN_SPEED])
    classification = results.classify()
    assert len(classification.labels) > 0.9 * len(results.ids)
    print(f"  families: {classification.counts()}")
    if size > 1:
        serial = lf.analyse_family(potential, particles, comm=None, **options)
        assert np.array_equal(
            results.summary, serial.summary, equal_nan=True
        ), "MPI result differs from serial"
        print("  MPI parity: identical to serial")


@pytest.fixture(scope="module")
def three_species():
    """Barred stars, a thin gas disc and a Hernquist dark-matter halo."""
    rng = np.random.default_rng(4)
    stars = np.r_[
        plummer_sample(rng, 6_000, 0.5, [1.0, 0.0, 0.0]),
        plummer_sample(rng, 6_000, 0.5, [-1.0, 0.0, 0.0]),
    ]
    n_gas = 4_000
    R_gas = rng.gamma(2.0, 1.5, n_gas)
    phi_gas = rng.uniform(0.0, 2.0 * np.pi, n_gas)
    z_gas = 0.05 * np.arctanh(rng.uniform(-1.0, 1.0, n_gas))
    gas = np.c_[R_gas * np.cos(phi_gas), R_gas * np.sin(phi_gas), z_gas]
    n_dm = 20_000
    su = np.sqrt(rng.uniform(0.0, 0.995, n_dm))
    r_dm = 5.0 * su / (1.0 - su)
    mu = rng.uniform(-1.0, 1.0, n_dm)
    az = rng.uniform(0.0, 2.0 * np.pi, n_dm)
    st = np.sqrt(1.0 - mu**2)
    dm = r_dm[:, None] * np.c_[st * np.cos(az), st * np.sin(az), mu]
    pos = np.r_[stars, gas, dm]
    mass = np.r_[
        np.full(len(stars), 1.0 / len(stars)),
        np.full(n_gas, 0.2 / n_gas),
        np.full(n_dm, 5.0 / n_dm),
    ]
    species = np.r_[
        np.full(len(stars), "STAR"), np.full(n_gas, "GAS"), np.full(n_dm, "DM")
    ]
    ps = lf.ParticleSystem(
        pos=pos,
        vel=circular_velocities(pos, mass, rng),
        mass=mass,
        ids=np.arange(len(pos)),
        species=species,
    )
    ps.scale_radius = 1.0
    pot = lf.MultiComponentPotential.from_particles(
        ps,
        components={
            "STAR": lf.azimuthal_harmonic_component(
                m_max=6, symmetry="bisymmetric", n_radial=24, progress=False
            ),
            "GAS": lf.azimuthal_harmonic_component(
                m_max=4, n_radial=24, progress=False
            ),
            "DM": lf.scf_component(n_max=10, l_max=2),
        },
        G=1.0,
    )
    return ps, pot


def test_three_species_composite(three_species):
    ps, pot = three_species
    kinds = {label: info.kind for label, info in pot.components.items()}
    assert kinds == {
        "STAR": "AzimuthalHarmonicPotential",
        "GAS": "AzimuthalHarmonicPotential",
        "DM": "SCFPotential",
    }
    result = pot.validate(n_points=1500)
    print(f"  composite validation: median {result.median:.2%}, p90 {result.p90:.2%}")
    assert result.median < 0.01
    # Per component the direct-sum reference is grainier (the gas is only 4000
    # particles in a very thin disc), hence the looser bound.
    for label in ("STAR", "GAS"):
        component = pot.validate_component(label, n_points=500)
        print(f"  {label}: median {component.median:.2%}")
        assert component.median < 0.02

    restored = pickle.loads(pickle.dumps(pot.core))
    points = np.random.default_rng(5).normal(scale=4.0, size=(300, 3))
    np.testing.assert_array_equal(
        pot.core.potential_batch(points), restored.potential_batch(points)
    )

    rng = np.random.default_rng(6)
    chosen = rng.choice(ps.n_particles, size=40, replace=False)
    states = pot.to_ho_state(ps.pos[chosen], ps.vel[chosen])
    abs_tol, rel_tol = pot.integration_tolerances
    ok, drift = energy_drift(
        pot.core.integrate_batch(
            np.ascontiguousarray(states),
            n_periods=20,
            n_samples=1024,
            abs_tol=abs_tol,
            rel_tol=rel_tol,
            pattern_speed=(0.0, 0.0, PATTERN_SPEED),
        )
    )
    print(
        f"  composite orbits: {ok:.0%} ok, median Jacobi drift {np.median(drift):.1e}"
    )
    assert ok > 0.75 and np.median(drift) < 1e-7


def test_composite_validation_per_species(three_species):
    """Each species' direct sum is softened at its own spacing.

    The halo dominates the outer radii, so one softening for every particle
    (the old default, here about 1.5) smoothed the compact bar away and gave
    the stars a several-per-cent error. Per-species adaptive softening should
    leave every species no worse than its own validate_component.
    """
    _, pot = three_species
    result = pot.validate(n_points=2000)
    print(f"  composite: {result}")
    assert set(np.unique(result.species)) == {"STAR", "GAS", "DM"}
    for label in ("STAR", "GAS", "DM"):
        part = result.for_species(label)
        own = pot.validate_component(label)
        print(f"  {label}: composite {part}, own {own}")
        assert part.median < max(2.0 * own.median, 0.005)
        assert part.p90 < 0.02

    # A uniform softening reproduces the old single-softening behaviour, and
    # a per-species dict is applied species by species.
    uniform = pot.validate(n_points=2000, softening=1.46 / pot.scale_radius)
    assert uniform.for_species("STAR").median > 3.0 * result.for_species("STAR").median
    per_species = pot.validate(
        n_points=500, softening={"STAR": 0.005, "GAS": 0.02, "DM": 0.2}
    )
    assert per_species.median < 0.02
    with pytest.raises(KeyError):
        pot.validate(softening={"STAR": 0.005})
    with pytest.raises(ValueError):
        pot.validate_component("STAR").for_species("STAR")


def test_component_geometry(three_species):
    """Disc bases are cylindrical, the SCF halo spherical; mixing them is refused."""
    _, pot = three_species
    geometry = {label: info.geometry for label, info in pot.components.items()}
    assert geometry == {"STAR": "cylindrical", "GAS": "cylindrical", "DM": "spherical"}
    assert _auto_geometry(pot, ("STAR", "GAS")) == "cylindrical"
    assert _auto_geometry(pot, ("DM",)) == "spherical"
    with pytest.raises(ValueError):
        _auto_geometry(pot, ("STAR", "DM"))
    assert lf.AzimuthalHarmonicPotential.geometry == "cylindrical"
    assert lf.MiyamotoNagaiBasisPotential.geometry == "cylindrical"
    assert lf.SCFPotential.geometry == "spherical"


if __name__ == "__main__":
    comm, rank, _ = _mpi()
    if comm is not None and comm.Get_size() > 1:
        # Under MPI only the collective pipeline test is meaningful.
        test_analyse_family_and_classify_on_bar()
    else:
        sys.exit(pytest.main([__file__, "-v", "-s"]))

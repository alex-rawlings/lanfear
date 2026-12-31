"""Multi-component potential tests.

Covers MultiComponentPotential: the explicit-component-spec contract (no
default potential type per species), reduction to a single component's own
result when only one species is present, agreement with direct summation of a
two-species (disc + halo) system, per-component goodness-of-fit, pickling of
the composite C++ core, and interoperability with the orbit pipeline.

    python tests/test_multi_component.py
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lanfear as lf  # noqa: E402
from lanfear.orbits import OrbitResults  # noqa: E402


def exponential_disc_particles(n=20_000, Rd=3.0, z0=0.3, m_total=1e10, seed=7):
    """STAR-species exponential disc."""
    rng = np.random.default_rng(seed)
    R = rng.gamma(2.0, Rd, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    z = z0 * np.arctanh(rng.uniform(-1, 1, n))
    pos = np.stack([R * np.cos(phi), R * np.sin(phi), z], axis=1)
    return pos, np.full(n, m_total / n)


def hernquist_particles(n=100_000, a=20.0, m_total=1e11, seed=3):
    """DM-species Hernquist sphere."""
    rng = np.random.default_rng(seed)
    su = np.sqrt(rng.uniform(0, 1, n))
    r = a * su / (1.0 - su)
    mu = rng.uniform(-1, 1, n)
    az = rng.uniform(0, 2 * np.pi, n)
    st = np.sqrt(1 - mu**2)
    pos = np.stack([r * st * np.cos(az), r * st * np.sin(az), r * mu], axis=1)
    return pos, np.full(n, m_total / n)


def disc_plus_halo_system(seed=1, n_star=3_000, n_dm=15_000):
    """A STAR exponential disc embedded in a DM Hernquist halo, one ParticleSystem."""
    star_pos, star_mass = exponential_disc_particles(n=n_star, seed=seed)
    dm_pos, dm_mass = hernquist_particles(n=n_dm, seed=seed + 1)
    pos = np.concatenate([star_pos, dm_pos])
    mass = np.concatenate([star_mass, dm_mass])
    n = len(pos)
    ps = lf.ParticleSystem(
        pos=pos,
        vel=np.zeros((n, 3)),
        mass=mass,
        ids=np.arange(n),
        species=np.concatenate(
            [np.full(len(star_pos), "STAR"), np.full(len(dm_pos), "DM")]
        ),
    )
    ps.prepare(centre="shrinking_sphere")
    return ps


def test_missing_and_extra_component_raise():
    """Every present species needs an explicit spec; no stray specs either."""
    ps = disc_plus_halo_system()

    try:
        lf.MultiComponentPotential.from_particles(
            ps, components={"STAR": lf.mn_basis_component(n_radial=6, n_vert=2)}
        )
        raise AssertionError("missing DM component spec should have raised")
    except ValueError as exc:
        assert "DM" in str(exc)

    try:
        lf.MultiComponentPotential.from_particles(
            ps,
            components={
                "STAR": lf.mn_basis_component(n_radial=6, n_vert=2),
                "DM": lf.scf_component(n_max=6, l_max=4),
                "GAS": lf.scf_component(n_max=6, l_max=4),
            },
        )
        raise AssertionError("spec for absent species should have raised")
    except ValueError as exc:
        assert "GAS" in str(exc)

    try:
        lf.scf_component()
        raise AssertionError("scf_component without n_max/l_max should have raised")
    except TypeError:
        pass
    print("missing/extra component specs: OK")


def test_single_component_matches_standalone():
    """One-species composite must reduce exactly to that component alone.

    With a single species the composite's shared unit system collapses to the
    component's own (coord_scale = phi_weight = acc_weight = 1), so this is an
    exactness check on the C++ CompositePotential weighting, not just a
    goodness-of-fit tolerance.
    """
    star_pos, star_mass = exponential_disc_particles(n=5_000)
    n = len(star_pos)
    ps = lf.ParticleSystem(
        pos=star_pos,
        vel=np.zeros((n, 3)),
        mass=star_mass,
        ids=np.arange(n),
        species=np.full(n, "STAR"),
    )
    ps.prepare(centre="shrinking_sphere")

    disc = lf.MiyamotoNagaiBasisPotential.from_particles(ps, n_radial=6, n_vert=2)
    composite = lf.MultiComponentPotential.from_particles(
        ps, components={"STAR": lf.mn_basis_component(n_radial=6, n_vert=2)}
    )

    pts = ps.pos[:200]
    assert np.allclose(composite.potential(pts), disc.potential(pts), rtol=1e-10)
    assert np.allclose(composite.acceleration(pts), disc.acceleration(pts), rtol=1e-10)
    assert abs(composite.scale_radius - disc.scale_radius) / disc.scale_radius < 1e-10
    print("single-component composite == standalone MiyamotoNagaiBasisPotential: OK")


def test_components_use_own_scale_radius():
    """Each species' basis is scaled to that species, not to the whole system."""
    ps = disc_plus_halo_system()  # prepared: the global scale radius is cached
    pot = lf.MultiComponentPotential.from_particles(
        ps,
        components={
            "STAR": lf.mn_basis_component(n_radial=4, n_vert=2),
            "DM": lf.scf_component(n_max=4, l_max=2),
        },
    )
    cached = ps.scale_radius
    for label, info in pot.components.items():
        own = ps.select(ps.species_mask(label)).estimate_scale_radius()
        assert np.isclose(info.scale_radius, own)
        assert not np.isclose(info.scale_radius, cached, rtol=0.01)
    assert ps.scale_radius == cached


def test_two_component_matches_direct_sum():
    """A disc+halo composite reproduces direct summation of every particle."""
    ps = disc_plus_halo_system()
    pot = lf.MultiComponentPotential.from_particles(
        ps,
        components={
            "STAR": lf.mn_basis_component(n_radial=8, n_vert=3),
            "DM": lf.scf_component(n_max=10, l_max=6),
        },
    )
    result = pot.validate(n_points=2000)
    print(f"  composite vs direct sum: {result}")
    assert result.passed(tolerance=0.10)

    # Independent check: the direct-summation potential of both species,
    # computed from scratch in physical units, against pot.potential().
    rng = np.random.default_rng(0)
    field = ps.field
    probe = field.pos[rng.choice(field.n_particles, size=50, replace=False)]
    softening_phys = 0.02 * pot.scale_radius
    d = probe[:, None, :] - field.pos[None, :, :]
    r = np.sqrt(np.sum(d**2, axis=2) + softening_phys**2)
    direct_phys = -pot.G * np.sum(field.mass[None, :] / r, axis=1)
    direct_ho = direct_phys / pot.velocity_unit**2
    fit_ho = pot.potential(probe)
    rel = np.median(np.abs(fit_ho - direct_ho) / np.abs(direct_ho))
    print(f"  composite vs brute-force (independent check): median rel err={rel:.2%}")
    assert rel < 0.10


def test_direct_sum_per_particle_softening():
    """An (M,) softening array softens each source with its own length."""
    rng = np.random.default_rng(1)
    points = rng.normal(size=(200, 3))
    pos_a, pos_b = rng.normal(size=(300, 3)), 3.0 * rng.normal(size=(500, 3))
    mass_a, mass_b = np.full(300, 1e-3), np.full(500, 2e-3)
    separate = lf._core.direct_potential_batch(
        points, pos_a, mass_a, 0.05
    ) + lf._core.direct_potential_batch(points, pos_b, mass_b, 0.4)
    combined = lf._core.direct_potential_batch(
        points,
        np.r_[pos_a, pos_b],
        np.r_[mass_a, mass_b],
        np.r_[np.full(300, 0.05), np.full(500, 0.4)],
    )
    np.testing.assert_allclose(combined, separate, rtol=1e-12)
    # Scalar and length-1 softening are both accepted and agree.
    np.testing.assert_array_equal(
        lf._core.direct_potential_batch(points, pos_a, mass_a, 0.05),
        lf._core.direct_potential_batch(points, pos_a, mass_a, np.array([0.05])),
    )
    with pytest.raises(RuntimeError):
        lf._core.direct_potential_batch(points, pos_a, mass_a, np.full(7, 0.05))
    print("per-particle direct-sum softening: OK")


def test_validate_single_particle_species():
    """validate()'s adaptive default copes with a species of one particle."""
    rng = np.random.default_rng(2)
    n = 2_000
    ps = lf.ParticleSystem(
        pos=np.r_[rng.normal(size=(n, 3)), [[0.5, 0.0, 0.0]]],
        vel=np.zeros((n + 1, 3)),
        mass=np.full(n + 1, 1.0 / n),
        ids=np.arange(n + 1),
        species=np.r_[np.full(n, "STAR"), ["GAS"]],
    )
    spec = lf.scf_component(n_max=4, l_max=2)
    pot = lf.MultiComponentPotential.from_particles(
        ps, components={"STAR": spec, "GAS": spec}
    )
    softening = pot._direct_sum_softening(None, 32)
    assert np.all(np.isfinite(softening)) and np.all(softening > 0.0)
    assert np.isfinite(pot.validate(n_points=200).median)


def test_validate_component():
    """validate_component() checks each species' own fit in isolation."""
    ps = disc_plus_halo_system()
    pot = lf.MultiComponentPotential.from_particles(
        ps,
        components={
            "STAR": lf.mn_basis_component(n_radial=8, n_vert=3),
            "DM": lf.scf_component(n_max=10, l_max=6),
        },
    )
    star_result = pot.validate_component("STAR")
    dm_result = pot.validate_component("DM")
    print(f"  STAR component: {star_result}")
    print(f"  DM component: {dm_result}")
    assert star_result.passed(tolerance=0.10)
    assert dm_result.passed(tolerance=0.10)

    try:
        pot.validate_component("GAS")
        raise AssertionError("unknown component label should have raised")
    except KeyError:
        pass
    print("validate_component: OK")


def test_relabelled_bulge_gets_own_basis():
    """A compact bulge stored as STAR, split off with relabel_species, is fitted better."""
    n_disc, n_bulge = 8_000, 4_000
    disc_pos, disc_mass = exponential_disc_particles(n=n_disc)
    bulge_pos, bulge_mass = hernquist_particles(n=n_bulge, a=0.4, m_total=5e9)
    n = n_disc + n_bulge
    ps = lf.ParticleSystem(
        pos=np.concatenate([disc_pos, bulge_pos]),
        vel=np.zeros((n, 3)),
        mass=np.concatenate([disc_mass, bulge_mass]),
        ids=np.arange(n) + 1000,
        species=np.full(n, "STAR"),
    )
    bulge_ids = np.arange(n_disc, n) + 1000
    split = ps.relabel_species(np.isin(ps.ids, bulge_ids), "BULGE")

    disc_spec = lf.mn_basis_component()
    one = lf.MultiComponentPotential.from_particles(ps, {"STAR": disc_spec})
    two = lf.MultiComponentPotential.from_particles(
        split, {"STAR": disc_spec, "BULGE": lf.scf_component(n_max=10, l_max=2)}
    )
    assert {k: c.n_particles for k, c in two.components.items()} == {
        "STAR": n_disc,
        "BULGE": n_bulge,
    }
    assert np.isclose(two.field_mass, one.field_mass)
    error_one = one.validate(n_points=1000).median
    error_two = two.validate(n_points=1000).median
    print(f"  one basis {error_one:.2%}, bulge split off {error_two:.2%}")
    assert error_two < 0.7 * error_one


def test_splitting_a_species_keeps_the_field():
    """With one basis for both parts, a split changes nothing: the fit is linear."""
    pos, mass = exponential_disc_particles(n=2_000)
    ps = lf.ParticleSystem(
        pos=pos,
        vel=np.zeros_like(pos),
        mass=mass,
        ids=np.arange(len(pos)),
        species=np.full(len(pos), "STAR"),
    )
    spec = lf.azimuthal_harmonic_component(
        m_max=2,
        n_radial=12,
        n_vertical=13,
        radial_scale=1.0,
        vertical_scale=0.3,
        radial_extent=30.0,
        vertical_extent=30.0,
        softening=0.1,
        progress=False,
    )
    inner = ps.radius_mask(4.0)
    whole = lf.MultiComponentPotential.from_particles(ps, {"STAR": spec})
    parts = lf.MultiComponentPotential.from_particles(
        ps.relabel_species(inner, "INNER"), {"STAR": spec, "INNER": spec}
    )
    points = np.random.default_rng(2).normal(scale=6.0, size=(200, 3))
    np.testing.assert_allclose(
        parts.potential(points), whole.potential(points), rtol=1e-9
    )


def test_pickle_and_n_max_l_max():
    """Pickle round-trip of the composite core; n_max/l_max are None (not a bug)."""
    import pickle

    ps = disc_plus_halo_system()
    pot = lf.MultiComponentPotential.from_particles(
        ps,
        components={
            "STAR": lf.mn_basis_component(n_radial=6, n_vert=2),
            "DM": lf.scf_component(n_max=6, l_max=4),
        },
    )
    assert pot.n_max is None and pot.l_max is None

    core2 = pickle.loads(pickle.dumps(pot.core))
    pts = ps.pos[:20] / pot.scale_radius
    assert np.allclose(
        pot.core.potential_batch(pts), core2.potential_batch(pts), atol=1e-12
    )
    assert np.allclose(
        pot.core.acceleration_batch(pts),
        core2.acceleration_batch(pts),
        atol=1e-12,
    )
    print("pickle round-trip + n_max/l_max: OK")


def test_orbit_pipeline():
    """analyse_family/OrbitResults accept a MultiComponentPotential unchanged.

    Only pipeline plumbing is being checked here (does analyse_family run to
    completion and hand back something classify()-able), not fit quality or
    orbit statistics, so the system, basis orders, and integration length are
    all kept minimal -- orbit integration is by far the most expensive part of
    this test suite per orbit integrated.
    """
    ps = disc_plus_halo_system(n_star=300, n_dm=2_000)
    pot = lf.MultiComponentPotential.from_particles(
        ps,
        components={
            "STAR": lf.mn_basis_component(n_radial=4, n_vert=2),
            "DM": lf.scf_component(n_max=4, l_max=3),
        },
    )
    res = lf.analyse_family(
        pot,
        ps,
        family="STAR",
        n_periods=2,
        n_samples=128,
        comm=None,
        progress=False,
    )
    assert isinstance(res, OrbitResults)
    assert res.n_max is None and res.l_max is None
    assert np.mean(res.ok) > 0.8
    cl = res.classify()
    print(f"  orbit pipeline on MultiComponentPotential: families={cl.counts()}")
    print("orbit pipeline: OK")


if __name__ == "__main__":
    print("== missing/extra component specs ==")
    test_missing_and_extra_component_raise()
    print("== single component == standalone ==")
    test_single_component_matches_standalone()
    print("== components use their own scale radius ==")
    test_components_use_own_scale_radius()
    print("== two-component vs direct sum ==")
    test_two_component_matches_direct_sum()
    print("== per-particle direct-sum softening ==")
    test_direct_sum_per_particle_softening()
    print("== validate with a one-particle species ==")
    test_validate_single_particle_species()
    print("== validate_component ==")
    test_validate_component()
    print("== relabelled bulge ==")
    test_relabelled_bulge_gets_own_basis()
    print("== splitting a species keeps the field ==")
    test_splitting_a_species_keeps_the_field()
    print("== pickle + n_max/l_max ==")
    test_pickle_and_n_max_l_max()
    print("== orbit pipeline ==")
    test_orbit_pipeline()
    print("\nALL MULTI-COMPONENT TESTS PASSED")

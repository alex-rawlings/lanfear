"""Azimuthal-harmonic potential: fitting from particles.

Checks ``AzimuthalHarmonicPotential.fit_from_particles`` (C++) and
``lanfear.AzimuthalHarmonicPotential.from_particles``:

* one softened particle gives exactly the Plummer-sphere tables;
* the z-reflection and azimuthal symmetry options equal the general fit of the
  correspondingly symmetrised particle set;
* a particle realisation of a two-Plummer "bar" converges to its analytic
  potential as the particle number grows, with adaptive softening within a
  small factor of a well-chosen fixed softening;
* ``symmetry="axisymmetric"`` on an exponential disc matches the
  Miyamoto-Nagai basis;
* units, black holes, pattern speed, subsampling, validation modes and
  argument checks.

    python tests/test_azimuthal_harmonic_fit.py
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lanfear as lf  # noqa: E402
from lanfear import _core  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_azimuthal_harmonic import fill_plummer_tables  # noqa: E402
from test_mn_basis import exponential_disc  # noqa: E402

BAR_SCALE = 0.5  # Plummer scale of each half of the "bar"
BAR_OFFSET = 1.0  # the halves sit at (+-BAR_OFFSET, 0, 0)


def plummer_sample(rng, n, scale, centre):
    """n positions drawn from a Plummer sphere (radii capped at 60 scales)."""
    u = rng.uniform(0.0, 1.0, n)
    r = scale / np.sqrt(u ** (-2.0 / 3.0) - 1.0)
    r = np.minimum(r, 60.0 * scale)
    mu = rng.uniform(-1.0, 1.0, n)
    azimuth = rng.uniform(0.0, 2.0 * np.pi, n)
    st = np.sqrt(1.0 - mu**2)
    return np.c_[r * st * np.cos(azimuth), r * st * np.sin(azimuth), r * mu] + centre


def particle_system(pos, mass=None, species=None):
    """A ParticleSystem in G = 1 units with scale radius 1 (no preparation)."""
    n = len(pos)
    ps = lf.ParticleSystem(
        pos=pos,
        vel=np.zeros_like(pos),
        mass=np.full(n, 1.0 / n) if mass is None else mass,
        ids=np.arange(n),
        species=np.full(n, "STAR") if species is None else species,
    )
    ps.scale_radius = 1.0
    return ps


def bar_system(n, seed=0):
    """Two equal Plummer spheres at (+-BAR_OFFSET, 0, 0), total mass 1."""
    rng = np.random.default_rng(seed)
    pos = np.r_[
        plummer_sample(rng, n // 2, BAR_SCALE, [BAR_OFFSET, 0.0, 0.0]),
        plummer_sample(rng, n // 2, BAR_SCALE, [-BAR_OFFSET, 0.0, 0.0]),
    ]
    return particle_system(pos)


def bar_potential(points):
    """Exact potential of the two-Plummer bar (G = 1, total mass 1)."""
    phi = np.zeros(len(points))
    for sign in (1.0, -1.0):
        d2 = np.sum((points - [sign * BAR_OFFSET, 0.0, 0.0]) ** 2, axis=1)
        phi -= 0.5 / np.sqrt(d2 + BAR_SCALE**2)
    return phi


def probe_points(seed=9, n=3000, r_min=0.1, r_max=15.0):
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=(n, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    radius = np.exp(rng.uniform(np.log(r_min), np.log(r_max), n))
    return direction * radius[:, None]


GRID = dict(
    n_radial=24,
    radial_scale=0.3,
    vertical_scale=0.4,
    radial_extent=20.0,
    vertical_extent=20.0,
)


def test_harmonic_symmetry_terms():
    assert lf.SYMMETRIES["none"].terms(2) == [
        (0, "cos"),
        (1, "cos"),
        (1, "sin"),
        (2, "cos"),
        (2, "sin"),
    ]
    assert lf.SYMMETRIES["bisymmetric"].terms(4) == [
        (0, "cos"),
        (2, "cos"),
        (2, "sin"),
        (4, "cos"),
        (4, "sin"),
    ]
    assert lf.SYMMETRIES["triaxial"].terms(4) == [(0, "cos"), (2, "cos"), (4, "cos")]
    assert lf.SYMMETRIES["axisymmetric"].terms(6) == [(0, "cos")]


def test_single_particle_gives_plummer_tables():
    """One softened particle fits to exactly the tables of a Plummer sphere."""
    mass, R_s, phi_s, z_s, scale, m_max = 0.7, 1.3, 0.4, -0.2, 0.3, 6
    args = (m_max, 16, 31, 1.0, 0.5, 10.0, 10.0, False, 8)
    fitted, reference = (_core.AzimuthalHarmonicPotential(*args) for _ in range(2))
    terms = lf.SYMMETRIES["none"].terms(m_max)
    pos = np.array([[R_s * np.cos(phi_s), R_s * np.sin(phi_s), z_s]])
    fitted.fit_from_particles(pos, np.array([mass]), np.array([scale]), terms)
    fill_plummer_tables(reference, [(mass, R_s, phi_s, z_s)], scale, m_max)
    points = probe_points(n=500, r_max=14.0)
    np.testing.assert_allclose(
        fitted.potential_batch(points), reference.potential_batch(points), rtol=1e-12
    )


def test_reflection_fit_is_mirror_average():
    """A reflection_z fit equals the full fit of the particles plus their mirrors."""
    rng = np.random.default_rng(1)
    pos = plummer_sample(rng, 300, 0.5, [0.4, -0.2, 0.3])
    mass = rng.uniform(0.5, 1.5, len(pos))
    eps = rng.uniform(0.05, 0.2, len(pos))
    terms = lf.SYMMETRIES["none"].terms(4)
    n_half = 13
    half = _core.AzimuthalHarmonicPotential(4, 12, n_half, 1.0, 0.5, 8.0, 8.0, True, 8)
    full = _core.AzimuthalHarmonicPotential(
        4, 12, 2 * n_half - 1, 1.0, 0.5, 8.0, 8.0, False, 8
    )
    half.fit_from_particles(pos, mass, eps, terms)
    mirrored = np.r_[pos, pos * [1.0, 1.0, -1.0]]
    full.fit_from_particles(mirrored, np.r_[mass, mass] / 2, np.r_[eps, eps], terms)
    # Same nodes for z >= 0; compare inside the grid, clear of the blending band
    # (the multipole fits differ: the half grid keeps only even l + m).
    points = probe_points(n=1000, r_max=3.0)
    np.testing.assert_allclose(
        half.potential_batch(points), full.potential_batch(points), rtol=1e-12
    )


@pytest.mark.parametrize(
    "symmetry, flips",
    [
        ("bisymmetric", [(1, 1), (-1, -1)]),  # identity and the half turn
        ("triaxial", [(1, 1), (-1, 1), (1, -1), (-1, -1)]),  # x, y sign flips
    ],
)
def test_symmetry_equals_symmetrised_particles(symmetry, flips):
    """Dropping terms = fitting the particles together with their images."""
    rng = np.random.default_rng(2)
    pos = np.r_[
        plummer_sample(rng, 400, 0.4, [0.8, 0.3, 0.1]),
        plummer_sample(rng, 400, 0.6, [-0.5, -0.2, -0.2]),
    ]
    images = np.concatenate([pos * [fx, fy, 1.0] for fx, fy in flips])
    options = dict(GRID, m_max=6, softening=0.1, progress=False, G=1.0)
    folded = lf.AzimuthalHarmonicPotential.from_particles(
        particle_system(pos), symmetry=symmetry, **options
    )
    general = lf.AzimuthalHarmonicPotential.from_particles(
        particle_system(images), symmetry="reflection_z", **options
    )
    points = probe_points(n=1000, r_max=10.0)
    np.testing.assert_allclose(
        folded.core.potential_batch(points),
        general.core.potential_batch(points),
        rtol=1e-11,
    )


@pytest.fixture(scope="module")
def bar_errors():
    """Median errors of bar fits against the exact potential, by N and softening."""
    points = probe_points()
    exact = bar_potential(points)
    errors = {}
    for n in (4_000, 16_000, 64_000):
        ps = bar_system(n)
        for label, softening in (("adaptive", "adaptive"), ("fixed", 0.05)):
            pot = lf.AzimuthalHarmonicPotential.from_particles(
                ps,
                m_max=8,
                symmetry="bisymmetric",
                softening=softening,
                progress=False,
                G=1.0,
                **GRID,
            )
            error = np.abs(pot.core.potential_batch(points) / exact - 1.0)
            errors[n, label] = float(np.median(error))
            if label == "adaptive":
                errors[n, "softening"] = pot.softening_statistics()
    return errors


def test_bar_converges_with_particle_number(bar_errors):
    """The fit approaches the analytic bar as N grows."""
    adaptive = [bar_errors[n, "adaptive"] for n in (4_000, 16_000, 64_000)]
    print(f"  adaptive median errors {[f'{e:.1e}' for e in adaptive]}")
    assert adaptive[0] > adaptive[1] > adaptive[2]
    assert adaptive[2] < 1e-3


def test_adaptive_softening_comparable_to_best_fixed(bar_errors):
    """Adaptive softening (no scale to choose) is within 2x of a tuned fixed one."""
    for n in (16_000, 64_000):
        ratio = bar_errors[n, "adaptive"] / bar_errors[n, "fixed"]
        print(f"  N={n}: adaptive / fixed(0.05) = {ratio:.2f}")
        assert ratio < 2.0
    stats = bar_errors[64_000, "softening"]
    assert stats["min"] < stats["median"] < stats["max"]


def test_adaptive_softening_is_neighbour_distance():
    """The softening is the distance to the k-th neighbour, not counting itself."""
    pos = np.random.default_rng(11).normal(size=(300, 3))
    distance = np.linalg.norm(pos[:, None] - pos[None], axis=2)
    distance.sort(axis=1)
    for k in (1, 32):
        softening = lf.AzimuthalHarmonicPotential.adaptive_softening(
            pos, n_neighbours=k, softening_factor=0.5
        )
        np.testing.assert_allclose(softening, 0.5 * distance[:, k], rtol=1e-12)


def test_softening_limits():
    """A default limit gives way to a given one; inverted given limits are an error."""
    ps = bar_system(2_000, seed=10)
    options = dict(GRID, m_max=2, progress=False, G=1.0)

    def limits(**kwargs):
        statistics = lf.AzimuthalHarmonicPotential.from_particles(
            ps, **options, **kwargs
        ).softening_statistics()
        return statistics["min"], statistics["max"]

    # The default upper limit is half the vertical scale (0.2 here).
    np.testing.assert_allclose(limits(min_softening=0.3), 0.3)
    np.testing.assert_allclose(limits(max_softening=1e-4), 1e-4)
    with pytest.raises(ValueError, match="min_softening"):
        limits(min_softening=0.3, max_softening=0.1)
    with pytest.raises(ValueError, match="min_softening"):
        lf.AzimuthalHarmonicPotential.adaptive_softening(
            ps.pos, min_softening=1.0, max_softening=0.05
        )
    # On a coarse grid both defaults are inverted; the fit still works.
    coarse = dict(m_max=2, n_radial=12, n_vertical=13, progress=False, G=1.0)
    lf.AzimuthalHarmonicPotential.from_particles(ps, **coarse)


def test_axisymmetric_matches_mn_basis():
    """m = 0 only on an exponential disc does as well as the Miyamoto-Nagai basis."""
    ps = exponential_disc(n=30_000)
    mn = lf.MiyamotoNagaiBasisPotential.from_particles(ps, n_radial=10, n_vert=3)
    ah = lf.AzimuthalHarmonicPotential.from_particles(
        ps, m_max=0, symmetry="axisymmetric", n_radial=30, progress=False
    )
    mn_error = mn.validate(n_points=2000).median
    ah_error = ah.validate(n_points=2000).median
    print(
        f"  median error: Miyamoto-Nagai {mn_error:.2%}, azimuthal m=0 {ah_error:.2%}"
    )
    assert ah_error < 1.1 * mn_error
    # With harmonics the fit also follows the particles' non-axisymmetric noise.
    harmonic = lf.AzimuthalHarmonicPotential.from_particles(
        ps, m_max=4, symmetry="reflection_z", n_radial=30, progress=False
    )
    assert harmonic.validate(n_points=2000).median < 0.5 * mn_error


def test_physical_units_black_hole_and_pattern_speed():
    """Physical potential matches the direct sum far out; BH and Omega inherited."""
    rng = np.random.default_rng(3)
    n = 6_000
    pos = np.r_[plummer_sample(rng, n, 2.0, [0.0, 0.0, 0.0]), [[0.0, 0.0, 0.0]]]
    mass = np.r_[np.full(n, 1e10 / n), 1e8]
    species = np.r_[np.full(n, "STAR"), ["BH"]]
    ps = particle_system(pos, mass=mass, species=species)
    ps.scale_radius = 2.0
    ps.pattern_speed = np.array([0.0, 0.0, 5.0])
    pot = lf.AzimuthalHarmonicPotential.from_particles(
        ps, m_max=4, n_radial=20, progress=False, softening=0.01
    )
    assert pot.n_black_holes == 1
    np.testing.assert_allclose(pot.pattern_speed, [0.0, 0.0, 5.0])
    # Far from the particles softening is irrelevant: compare with the direct sum
    # (field + BH). potential() takes physical positions and returns HO units,
    # in which G * field mass / scale radius = 1.
    far = 300.0 * np.array([[1.0, 0.0, 0.0], [0.0, 0.6, 0.8], [-0.3, 0.4, -0.866]])
    distance = np.linalg.norm(far[:, None, :] - pos[None, :, :], axis=2)
    direct_ho = -np.sum(mass / distance, axis=1) / (1e10 / ps.scale_radius)
    np.testing.assert_allclose(pot.potential(far), direct_ho, rtol=2e-3)


def test_subsample_conserves_mass():
    """Subsampling fits fewer particles with the same total mass."""
    ps = bar_system(8_000, seed=4)
    pot = lf.AzimuthalHarmonicPotential.from_particles(
        ps, m_max=4, subsample=2_000, progress=False, G=1.0, **GRID
    )
    assert pot.softening_statistics()["n_particles"] == 2_000
    far = np.array([[0.0, 0.0, 200.0], [150.0, 0.0, 0.0]])
    np.testing.assert_allclose(
        pot.core.potential_batch(far), -1.0 / np.linalg.norm(far, axis=1), rtol=2e-3
    )


def test_validation_modes():
    ps = bar_system(8_000, seed=5)
    pot = lf.AzimuthalHarmonicPotential.from_particles(
        ps, m_max=6, symmetry="bisymmetric", progress=False, G=1.0, **GRID
    )
    for sampling in ("particles", "plane", "shells"):
        result = pot.validate(n_points=400, sampling=sampling)
        print(f"  {sampling}: median {result.median:.2%}")
        assert result.median < 0.01
    with pytest.raises(ValueError):
        pot.validate(sampling="cubes")


def test_argument_checks():
    ps = bar_system(1_000, seed=6)
    with pytest.raises(ValueError):
        lf.AzimuthalHarmonicPotential.from_particles(ps, symmetry="spherical")
    with pytest.raises(ValueError):
        lf.AzimuthalHarmonicPotential.from_particles(ps, softening="variable")
    for softening in (0.0, -0.1):
        with pytest.raises(ValueError, match="softening"):
            lf.AzimuthalHarmonicPotential.from_particles(ps, softening=softening)
    core = _core.AzimuthalHarmonicPotential(2, 8, 15, 1.0, 1.0, 5.0, 5.0, False, 4)
    pos = np.zeros((2, 3))
    with pytest.raises(ValueError):
        core.fit_from_particles(pos, np.ones(2), np.ones(2), [(0, "sin")])
    with pytest.raises(ValueError, match="softening"):
        core.fit_from_particles(pos, np.ones(2), np.zeros(2), [(0, "cos")])
    with pytest.raises(RuntimeError):
        core.fit_from_particles(pos, np.ones(3), np.ones(2), [(0, "cos")])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))

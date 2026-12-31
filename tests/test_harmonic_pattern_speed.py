"""Pattern speed per azimuthal harmonic (``ParticleSystem.harmonic_pattern_speed``).

The test model is a synthetic barred spiral with known pattern speeds: a bar
(uniform ellipse) rotating rigidly at BAR_SPEED inside BAR_RADIUS, two-armed
spirals beyond it rotating rigidly at a slower SPIRAL_SPEED, and an
axisymmetric disc in circular rotation. Every particle also gets an isotropic
velocity dispersion with zero mean everywhere, so the estimator's expectation
is exact while its noise is realistic. Checks:

* a rigidly rotating pattern without dispersion gives its speed exactly;
* the m = 2 speed is the bar's inside the bar and the spirals' far outside it,
  with honest uncertainties, and the phase is the bar's orientation;
* ``bar_region`` recovers the bar's speed and its extent (plateau and phase
  constancy, which separate when the arms rotate with the bar);
* ``prepare(pattern_speed_method="harmonic")`` sets the bar's pattern speed,
  and the default ("tensor") is unchanged;
* ``prepare(species="STAR")`` keeps the disc level and finds the bar in a halo
  massive enough to tilt the default alignment;
* no pattern gives no detection; argument checks and plot.

    python tests/test_harmonic_pattern_speed.py
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lanfear as lf  # noqa: E402

BAR_SPEED = 40.0  # km/s/kpc
SPIRAL_SPEED = 20.0
BAR_RADIUS = 3.0
BAR_ANGLE = 0.5  # radians


def barred_spiral(
    n_bar=60_000,
    n_spiral=60_000,
    n_disc=100_000,
    bar_speed=BAR_SPEED,
    spiral_speed=SPIRAL_SPEED,
    dispersion=30.0,
    seed=0,
):
    """Synthetic barred spiral with rigidly rotating bar and spiral patterns."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 1.0, n_bar)
    t = rng.uniform(0.0, 2.0 * np.pi, n_bar)
    x = BAR_RADIUS * np.sqrt(u) * np.cos(t)
    y = 0.35 * BAR_RADIUS * np.sqrt(u) * np.sin(t)
    c, s = np.cos(BAR_ANGLE), np.sin(BAR_ANGLE)
    bar = np.c_[c * x - s * y, s * x + c * y, rng.normal(0.0, 0.2, n_bar)]

    R = BAR_RADIUS * np.exp(rng.uniform(0.0, np.log(3.0), n_spiral))
    azimuth = np.empty(n_spiral)
    todo = np.arange(n_spiral)
    while len(todo):
        trial = rng.uniform(-np.pi, np.pi, len(todo))
        arms = 1.0 + np.cos(
            2.0 * (trial - BAR_ANGLE - 1.5 * np.log(R[todo] / BAR_RADIUS))
        )
        accept = rng.uniform(0.0, 2.0, len(todo)) < arms
        azimuth[todo[accept]] = trial[accept]
        todo = todo[~accept]
    spiral = np.c_[
        R * np.cos(azimuth), R * np.sin(azimuth), rng.normal(0.0, 0.2, n_spiral)
    ]

    R_disc = rng.gamma(2.0, 3.0, n_disc)
    phi_disc = rng.uniform(-np.pi, np.pi, n_disc)
    disc = np.c_[
        R_disc * np.cos(phi_disc),
        R_disc * np.sin(phi_disc),
        rng.normal(0.0, 0.3, n_disc),
    ]

    z_hat = np.array([0.0, 0.0, 1.0])
    v_circular = 200.0 / np.maximum(np.hypot(disc[:, 0], disc[:, 1]), 0.1)
    pos = np.r_[bar, spiral, disc]
    vel = np.r_[
        bar_speed * np.cross(z_hat, bar),
        spiral_speed * np.cross(z_hat, spiral),
        v_circular[:, None] * np.cross(z_hat, disc),
    ]
    vel = vel + rng.normal(0.0, dispersion, pos.shape)
    n = len(pos)
    return lf.ParticleSystem(
        pos=pos,
        vel=vel,
        mass=np.full(n, 1e10 / n),
        ids=np.arange(n),
        species=np.full(n, "STAR"),
    )


@pytest.fixture(scope="module")
def galaxy():
    return barred_spiral()


def test_rigid_pattern_exact():
    """Without dispersion every particle co-rotates: Omega exact, no growth."""
    ps = barred_spiral(n_spiral=0, n_disc=0, dispersion=0.0, seed=1)
    profile = ps.harmonic_pattern_speed(radii=np.geomspace(0.5, 2.5, 6))
    np.testing.assert_allclose(profile.pattern_speed, BAR_SPEED, rtol=1e-10)
    np.testing.assert_allclose(profile.growth_rate, 0.0, atol=1e-8)


def test_profile_separates_bar_and_spirals(galaxy):
    profile = galaxy.harmonic_pattern_speed(radii=np.geomspace(0.8, 9.0, 12))
    good = profile.significant()
    in_bar = good & (profile.radius < 1.3)
    outside = good & (profile.radius > 5.5)
    assert in_bar.sum() >= 2 and outside.sum() >= 2
    pull_bar = (profile.pattern_speed[in_bar] - BAR_SPEED) / profile.uncertainty[in_bar]
    pull_arms = (profile.pattern_speed[outside] - SPIRAL_SPEED) / profile.uncertainty[
        outside
    ]
    print(f"  pulls: bar {np.round(pull_bar, 1)}, arms {np.round(pull_arms, 1)}")
    assert np.all(np.abs(pull_bar) < 3.5) and np.all(np.abs(pull_arms) < 3.5)
    phase_error = (
        profile.phase[in_bar] - BAR_ANGLE + 0.5 * np.pi
    ) % np.pi - 0.5 * np.pi
    assert np.all(np.abs(phase_error) < np.radians(3))
    growth_pull = profile.growth_rate[in_bar] / profile.growth_uncertainty[in_bar]
    assert np.all(np.abs(growth_pull) < 3.5)


def test_bar_region(galaxy):
    region = galaxy.bar_region()
    pull = (region.pattern_speed - BAR_SPEED) / region.uncertainty
    print(
        f"  {region.pattern_speed:.2f} +- {region.uncertainty:.2f} (pull {pull:+.1f}); "
        f"plateau R {region.plateau_radius:.2f}, phase R {region.phase_constant_radius:.2f}"
    )
    assert region.significant
    assert abs(pull) < 3.0 and region.uncertainty < 0.05 * BAR_SPEED
    for radius in (region.plateau_radius, region.phase_constant_radius):
        assert 0.6 * BAR_RADIUS < radius < 1.3 * BAR_RADIUS


def test_bar_region_independent_of_radii_order(galaxy):
    radii = [0.5, 1.0, 1.5, 3.0]
    region = galaxy.bar_region(radii=radii)
    backwards = galaxy.bar_region(radii=radii[::-1])
    assert region.plateau_radius > 0.5  # not the innermost shell
    np.testing.assert_array_equal(backwards.profile.radius, radii)
    for name in ("pattern_speed", "plateau_radius", "phase_constant_radius"):
        assert getattr(backwards, name) == getattr(region, name)


def test_arms_at_bar_speed_extend_plateau_not_phase():
    """Arms rotating with the bar extend the plateau, but their phase twists."""
    region = barred_spiral(spiral_speed=BAR_SPEED, seed=4).bar_region()
    assert region.plateau_radius > 2.0 * BAR_RADIUS
    assert region.phase_constant_radius < 1.3 * BAR_RADIUS


def test_counter_rotating_pattern_is_negative():
    ps = barred_spiral(bar_speed=-BAR_SPEED, n_spiral=0, seed=5)
    region = ps.bar_region()
    assert (
        region.significant
        and abs(region.pattern_speed + BAR_SPEED) < 3 * region.uncertainty
    )


def test_no_pattern_not_significant():
    ps = barred_spiral(n_bar=0, n_spiral=0, seed=6)
    assert not ps.bar_region().significant


def test_prepare_harmonic_method():
    ps = barred_spiral(seed=7)
    ps.prepare(centre="shrinking_sphere", pattern_speed_method="harmonic")
    sigma = ps.pattern_speed_sigma
    print(f"  harmonic: {ps.pattern_speed} +- {sigma}")
    assert ps.pattern_speed[0] == 0.0 and ps.pattern_speed[1] == 0.0
    assert abs(ps.pattern_speed[2] - BAR_SPEED) < 3.0 * sigma[2]  # +z along the pattern
    assert np.isnan(sigma[0]) and np.isnan(sigma[1])

    default = barred_spiral(seed=7)
    default.prepare(centre="shrinking_sphere")  # tensor: one rigid figure
    print(f"  tensor (default): {default.pattern_speed}")
    assert abs(np.linalg.norm(default.pattern_speed) - BAR_SPEED) > 3.0  # a blend
    with pytest.raises(ValueError):
        barred_spiral(n_bar=100, n_spiral=0, n_disc=100).prepare(
            centre="shrinking_sphere", pattern_speed_method="moments"
        )


def tilted_galaxy_in_halo(halo_to_stars=50.0, n_dm=30_000, seed=8):
    """A tilted barred spiral in a round, much more massive halo.

    Returns the system and the (3,) unit normal of its disc.
    """
    stars = barred_spiral(n_bar=15_000, n_spiral=10_000, n_disc=20_000, seed=seed)
    rng = np.random.default_rng(seed)
    root = np.sqrt(rng.uniform(0.0, 0.9, n_dm))
    radius = 20.0 * root / (1.0 - root)
    direction = rng.normal(size=(n_dm, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    a, b = np.radians([35.0, 50.0])
    about_z = np.array(
        [[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]]
    )
    about_x = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(b), -np.sin(b)], [0.0, np.sin(b), np.cos(b)]]
    )
    tilt = about_x @ about_z
    n = stars.n_particles + n_dm
    ps = lf.ParticleSystem(
        pos=np.r_[stars.pos, radius[:, None] * direction] @ tilt.T + [5.0, -3.0, 2.0],
        vel=np.r_[stars.vel, rng.normal(0.0, 120.0, (n_dm, 3))] @ tilt.T,
        mass=np.r_[stars.mass, np.full(n_dm, halo_to_stars * 1e10 / n_dm)],
        ids=np.arange(n),
        species=np.r_[stars.species, np.full(n_dm, "DM")],
    )
    return ps, tilt[:, 2]


def test_prepare_species_keeps_disc_level_in_halo():
    """species="STAR" levels the disc and finds the bar where the halo swamps it."""

    def disc_tilt(system, normal):
        cosine = abs((system.frame.rotation @ normal)[2])
        return np.degrees(np.arccos(min(1.0, cosine)))

    options = dict(centre="shrinking_sphere", pattern_speed_method="harmonic")
    ps, normal = tilted_galaxy_in_halo()
    ps.prepare(species="STAR", **options)
    tilt = disc_tilt(ps, normal)
    sigma = ps.pattern_speed_sigma[2]
    print(
        f"  STAR: tilt {tilt:.2f} deg, Omega {ps.pattern_speed[2]:.1f} +- {sigma:.1f}"
    )
    assert tilt < 0.5
    assert abs(ps.pattern_speed[2] - BAR_SPEED) < 3.0 * sigma

    # The same frame as preparing the stars alone, applied to every particle.
    whole, _ = tilted_galaxy_in_halo()
    stars = whole.select(whole.species_mask("STAR"))
    stars.prepare(**options)
    assert ps.frame.matches(stars.frame)
    pos, vel = stars.frame.to_frame(whole.pos, whole.vel)
    np.testing.assert_allclose(ps.pos, pos, atol=1e-9)
    np.testing.assert_allclose(ps.vel, vel, atol=1e-9)
    np.testing.assert_allclose(ps.pattern_speed, stars.pattern_speed)
    assert ps.orientation == stars.orientation
    # The units still come from all the matter, not only the stars.
    assert ps.scale_radius > 2.0 * stars.scale_radius

    default, normal = tilted_galaxy_in_halo()
    default.prepare(**options)
    print(f"  default: tilt {disc_tilt(default, normal):.1f} deg")
    assert disc_tilt(default, normal) > 5.0


def test_prepare_species_default_and_errors():
    """Naming every field species is the default; bad labels move nothing."""
    options = dict(centre="shrinking_sphere")
    default, _ = tilted_galaxy_in_halo(halo_to_stars=1.0, n_dm=5_000)
    named, _ = tilted_galaxy_in_halo(halo_to_stars=1.0, n_dm=5_000)
    before = named.pos.copy()
    for bad in ("GAS", "BH", ("STAR", "GAS"), ()):
        for call in (named.prepare, named.align, named.orient_axes):
            with pytest.raises(ValueError):
                call(species=bad)
    np.testing.assert_array_equal(named.pos, before)
    default.prepare(**options)
    named.prepare(species=("STAR", "DM"), **options)
    np.testing.assert_array_equal(named.pos, default.pos)
    np.testing.assert_array_equal(named.vel, default.vel)
    np.testing.assert_array_equal(named.pattern_speed, default.pattern_speed)


def test_run_orbits_script_frame_species():
    """run_orbits_mpi.py takes the frame from the integrated family by default."""
    scripts = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"
    )
    sys.path.insert(0, scripts)
    try:
        from run_orbits_mpi import resolve_species
    finally:
        sys.path.remove(scripts)
    assert resolve_species(None, "STAR") == ("STAR",)
    assert resolve_species(None, "DM") == ("DM",)
    assert resolve_species(["STAR", "GAS"], "STAR") == ("STAR", "GAS")
    assert resolve_species(["all"], "STAR") is None
    with pytest.raises(ValueError):
        resolve_species(["all", "STAR"], "STAR")


def test_argument_checks_and_plot(galaxy):
    with pytest.raises(ValueError):
        galaxy.harmonic_pattern_speed(m=0)
    for species in ("STARS", ["STAR", "STARS"]):
        with pytest.raises(ValueError, match="STARS"):
            galaxy.harmonic_pattern_speed(species=species)
        with pytest.raises(ValueError, match="STARS"):
            galaxy.bar_region(radii=[1.0, 2.0], species=species)
    profile = galaxy.harmonic_pattern_speed(m=4, radii=[1.0, 2.0, 4.0])
    assert profile.m == 4 and len(profile.radius) == 3
    axes = profile.plot()
    assert len(axes) == 2
    axes = galaxy.harmonic_pattern_speed(m=12, radii=[1.0, 2.0]).plot()
    assert axes[1].lines[0].get_label() == "$A_{12}/A_0$"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))

"""Azimuthal-harmonic potential: evaluation (``azimuthal_harmonic_potential.hpp``).

The tables are filled from exact references: the azimuthal harmonics of
Plummer spheres placed anywhere, which are the ring kernel of
``ring_kernel.hpp`` (tested in ``test_ring_kernel.py``) with the Plummer scale
as softening. Checks:

* interpolation converges at fourth order in the grid spacing;
* the force is minus the gradient of the potential everywhere: inside the
  grid, in the blending band, outside it, near and exactly on the axis;
* potential and force are continuous across the grid edge and the axis;
* the exterior multipole reproduces a compact source far outside the grid;
* z-reflection and bisymmetric (even-m) tables agree with the general ones;
* pickling, black holes and argument checks.

    python tests/test_azimuthal_harmonic.py
"""

import os
import pickle
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lanfear import _core  # noqa: E402

# One Plummer sphere off the axis and off the mid-plane: every harmonic, both
# cos and sin terms, no symmetry. Entries are (mass, R, phi, z).
OFFSET_SOURCE = [(1.0, 1.0, 0.3, 0.2)]
PLUMMER_SCALE = 0.5
M_MAX = 10


def make_potential(n_radial=40, m_max=M_MAX, reflection_z=False, l_max=12):
    """Empty potential on the standard test grid (extent 20 in R and |z|)."""
    n_vertical = n_radial if reflection_z else 2 * n_radial
    return _core.AzimuthalHarmonicPotential(
        m_max, n_radial, n_vertical, 1.0, 0.5, 20.0, 20.0, reflection_z, l_max
    )


def fill_plummer_tables(pot, sources, scale, m_max, terms=None):
    """Set the exact harmonic tables of Plummer spheres (mass, R, phi, z).

    A source at (R_s, phi_s, z_s) contributes
    -(mass eps_m / pi) g_m(R, z; R_s, z_s) cos(m (phi - phi_s)), split into cos
    and sin terms. ``terms`` restricts which (m, kind) are set.
    """
    R_nodes = np.maximum(np.asarray(pot.radial_nodes), 1e-8 * pot.radial_scale)
    z_nodes = np.asarray(pot.vertical_nodes)
    RR, ZZ = np.meshgrid(R_nodes, z_nodes, indexing="ij")
    tables = {}
    for mass, R_s, phi_s, z_s in sources:
        kernel = _core.ring_kernel(
            RR.ravel(),
            ZZ.ravel(),
            np.full(RR.size, R_s),
            np.full(RR.size, z_s),
            scale,
            m_max,
        )
        for m in range(m_max + 1):
            eps = 1.0 if m == 0 else 2.0
            for kind, angular in (
                ("cos", np.cos(m * phi_s)),
                ("sin", np.sin(m * phi_s)),
            ):
                if m == 0 and kind == "sin":
                    continue
                factor = -mass * eps / np.pi * angular
                parts = [factor * k[:, m].reshape(RR.shape) for k in kernel]
                key = (m, kind)
                if key in tables:
                    parts = [t + p for t, p in zip(tables[key], parts)]
                tables[key] = parts
    for (m, kind), parts in tables.items():
        if terms is None or (m, kind) in terms:
            pot.set_harmonic(m, kind, *parts)


def plummer_potential(points, sources, scale):
    """Exact potential of the Plummer spheres (G = 1)."""
    phi = np.zeros(len(points))
    for mass, R_s, phi_s, z_s in sources:
        centre = np.array([R_s * np.cos(phi_s), R_s * np.sin(phi_s), z_s])
        phi -= mass / np.sqrt(np.sum((points - centre) ** 2, axis=1) + scale**2)
    return phi


def truncated_series(points, sources, scale, m_max):
    """The Plummer potential truncated at m_max: what the tables represent."""
    R = np.hypot(points[:, 0], points[:, 1])
    phi_angle = np.arctan2(points[:, 1], points[:, 0])
    phi = np.zeros(len(points))
    weights = np.full(m_max + 1, 2.0)
    weights[0] = 1.0
    for mass, R_s, phi_s, z_s in sources:
        g = _core.ring_kernel(
            R, points[:, 2], np.full(len(R), R_s), np.full(len(R), z_s), scale, m_max
        )[0]
        harmonics = np.cos(np.outer(phi_angle - phi_s, np.arange(m_max + 1)))
        phi -= mass / np.pi * (g * harmonics) @ weights
    return phi


def cylindrical_points(rng, n, R_range, z_range):
    R = rng.uniform(*R_range, n)
    phi = rng.uniform(-np.pi, np.pi, n)
    z = rng.uniform(*z_range, n)
    return np.c_[R * np.cos(phi), R * np.sin(phi), z]


def gradient_error(pot, points, h=1e-5):
    """Max |a + grad Phi| / |a| with grad Phi by central differences."""
    acc = pot.acceleration_batch(points)
    scale = np.linalg.norm(acc, axis=1)
    worst = 0.0
    for k in range(3):
        step = np.zeros(3)
        step[k] = h
        grad = (
            pot.potential_batch(points + step) - pot.potential_batch(points - step)
        ) / (2 * h)
        worst = max(worst, np.max(np.abs(acc[:, k] + grad) / scale))
    return worst


@pytest.fixture(scope="module")
def offset_potential():
    pot = make_potential()
    fill_plummer_tables(pot, OFFSET_SOURCE, PLUMMER_SCALE, M_MAX)
    return pot


def test_interpolation_converges_fourth_order():
    """Error against the truncated series falls ~16x per doubling of the grid."""
    rng = np.random.default_rng(1)
    points = cylindrical_points(rng, 3000, (0.05, 6.0), (-3.0, 3.0))
    reference = truncated_series(points, OFFSET_SOURCE, PLUMMER_SCALE, M_MAX)
    errors = []
    for n_radial in (20, 40, 80):
        pot = make_potential(n_radial)
        fill_plummer_tables(pot, OFFSET_SOURCE, PLUMMER_SCALE, M_MAX)
        errors.append(np.max(np.abs(pot.potential_batch(points) / reference - 1.0)))
    ratios = [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]
    print(
        "  max relative errors "
        + ", ".join(f"{e:.2e}" for e in errors)
        + "; ratios "
        + ", ".join(f"{r:.1f}" for r in ratios)
    )
    assert all(ratio > 10.0 for ratio in ratios)
    assert errors[-1] < 5e-6


def test_force_is_minus_gradient(offset_potential):
    """a = -grad Phi everywhere, to finite-difference precision."""
    rng = np.random.default_rng(3)
    regions = {
        "inside and outside": cylindrical_points(rng, 2000, (0.0, 30.0), (-30.0, 30.0)),
        "blending band": cylindrical_points(rng, 2000, (17.0, 21.0), (-21.0, 21.0)),
        "top and bottom bands": cylindrical_points(
            rng, 2000, (0.0, 21.0), (17.0, 21.0)
        ),
    }
    for name, points in regions.items():
        error = gradient_error(offset_potential, points)
        print(f"  {name}: {error:.2e}")
        assert error < 1e-7, name
    R = 10 ** rng.uniform(-9, -3, 2000)
    phi = rng.uniform(-np.pi, np.pi, 2000)
    near_axis = np.c_[R * np.cos(phi), R * np.sin(phi), rng.uniform(-25, 25, 2000)]
    on_axis = np.c_[np.zeros(50), np.zeros(50), np.linspace(-25, 25, 50)]
    for name, points in (("near axis", near_axis), ("on axis", on_axis)):
        error = gradient_error(offset_potential, points, h=1e-6)
        print(f"  {name}: {error:.2e}")
        assert error < 1e-7, name


def test_continuous_across_grid_edge(offset_potential):
    """Potential and force are continuous across the edge, sides and corners."""
    tiny = 1e-10
    edge = 20.0
    pairs = {
        "radial edge": ([edge - tiny, 0.3, 1.0], [edge + tiny, 0.3, 1.0]),
        "top edge": ([3.0, 1.0, edge - tiny], [3.0, 1.0, edge + tiny]),
        "bottom edge": ([3.0, 1.0, -edge + tiny], [3.0, 1.0, -edge - tiny]),
        "corner": ([edge - tiny, 0.0, edge - tiny], [edge + tiny, 0.0, edge + tiny]),
    }
    for name, (inside, outside) in pairs.items():
        points = np.array([inside, outside])
        phi = offset_potential.potential_batch(points)
        acc = offset_potential.acceleration_batch(points)
        d_phi = abs(phi[0] - phi[1]) / abs(phi[0])
        d_acc = np.max(np.abs(acc[0] - acc[1])) / np.linalg.norm(acc[0])
        print(f"  {name}: potential {d_phi:.1e}, force {d_acc:.1e}")
        assert d_phi < 1e-9 and d_acc < 1e-8, name


def test_axis_limit(offset_potential):
    """The force on the axis is the limit of the force approaching it."""
    z = np.linspace(-25.0, 25.0, 41)
    on_axis = np.c_[np.zeros_like(z), np.zeros_like(z), z]
    a0 = offset_potential.acceleration_batch(on_axis)
    scale = np.linalg.norm(a0, axis=1, keepdims=True)
    for angle in np.linspace(0.0, 2 * np.pi, 7):
        offset = 1e-9 * np.array([np.cos(angle), np.sin(angle), 0.0])
        a1 = offset_potential.acceleration_batch(on_axis + offset)
        assert np.max(np.abs(a1 - a0) / scale) < 1e-7


def test_exterior_multipole_reproduces_compact_source():
    """Far outside the grid, a near-point source is extrapolated accurately.

    (A wide Plummer sphere has mass beyond the grid edge, which no exterior
    multipole can represent, so the source here is nearly a point.)
    """
    source, scale = [(1.0, 1.0, 0.3, 0.2)], 0.01
    pot = make_potential(60)
    fill_plummer_tables(pot, source, scale, M_MAX)
    rng = np.random.default_rng(2)
    direction = rng.normal(size=(300, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    for radius in (30.0, 60.0, 200.0):
        points = radius * direction
        exact = plummer_potential(points, source, scale)
        error = np.max(np.abs(pot.potential_batch(points) / exact - 1.0))
        print(f"  r = {radius:5.0f}: {error:.2e}")
        assert error < 1e-6


def test_reflection_symmetric_tables():
    """Half-grid tables (reflection_z) match the series and are exactly even in z."""
    source = [(1.0, 1.2, -0.4, 0.0)]
    pot = make_potential(40, reflection_z=True)
    fill_plummer_tables(pot, source, PLUMMER_SCALE, M_MAX)
    rng = np.random.default_rng(4)
    points = cylindrical_points(rng, 2000, (0.05, 6.0), (0.0, 3.0))
    mirror = points * np.array([1.0, 1.0, -1.0])
    reference = truncated_series(points, source, PLUMMER_SCALE, M_MAX)
    assert np.max(np.abs(pot.potential_batch(points) / reference - 1.0)) < 1e-4
    np.testing.assert_array_equal(
        pot.potential_batch(points), pot.potential_batch(mirror)
    )
    a, a_mirror = pot.acceleration_batch(points), pot.acceleration_batch(mirror)
    np.testing.assert_array_equal(a[:, :2], a_mirror[:, :2])
    np.testing.assert_array_equal(a[:, 2], -a_mirror[:, 2])
    assert gradient_error(pot, np.r_[points, mirror]) < 1e-7


def test_bisymmetric_even_terms():
    """Two opposite spheres have only even harmonics: even-only tables suffice."""
    angle = 0.4
    sources = [(0.5, 1.5, angle, 0.0), (0.5, 1.5, angle + np.pi, 0.0)]
    full = make_potential(40)
    fill_plummer_tables(full, sources, PLUMMER_SCALE, M_MAX)
    even_terms = {(m, k) for m in range(0, M_MAX + 1, 2) for k in ("cos", "sin")}
    even = make_potential(40)
    fill_plummer_tables(even, sources, PLUMMER_SCALE, M_MAX, terms=even_terms)
    assert not even.is_active(1, "cos") and even.is_active(2, "sin")
    rng = np.random.default_rng(5)
    points = cylindrical_points(rng, 2000, (0.0, 25.0), (-25.0, 25.0))
    phi_full, phi_even = full.potential_batch(points), even.potential_batch(points)
    assert np.max(np.abs(phi_even / phi_full - 1.0)) < 1e-12


def test_pickle_round_trip(offset_potential):
    """Pickling preserves tables, multipoles and black holes bit for bit."""
    pot = make_potential(20)
    fill_plummer_tables(pot, OFFSET_SOURCE, PLUMMER_SCALE, M_MAX)
    pot.add_black_hole(0.1, 0.2, -0.1, 0.05, 0.01)
    restored = pickle.loads(pickle.dumps(pot))
    rng = np.random.default_rng(6)
    points = cylindrical_points(rng, 500, (0.0, 30.0), (-30.0, 30.0))
    np.testing.assert_array_equal(
        pot.potential_batch(points), restored.potential_batch(points)
    )
    np.testing.assert_array_equal(
        pot.acceleration_batch(points), restored.acceleration_batch(points)
    )
    assert restored.num_black_holes == 1
    assert restored.multipole_coefficients(3, "sin") == pot.multipole_coefficients(
        3, "sin"
    )


def test_black_hole_adds_point_mass():
    """A black hole adds its softened point-mass potential; empty tables give zero."""
    pot = make_potential(20)
    points = np.array([[1.0, 2.0, 3.0], [30.0, 0.0, 0.0]])
    np.testing.assert_array_equal(pot.potential_batch(points), 0.0)
    pot.add_black_hole(1.0, 0.0, 0.0, 0.0, 0.0)
    expected = -1.0 / np.linalg.norm(points, axis=1)
    np.testing.assert_allclose(pot.potential_batch(points), expected, rtol=1e-14)


def test_argument_checks():
    pot = make_potential(20)
    shape = (pot.n_radial, pot.n_vertical)
    zeros = np.zeros(shape)
    with pytest.raises(ValueError):
        pot.set_harmonic(0, "sin", zeros, zeros, zeros, zeros)
    with pytest.raises(ValueError):
        pot.set_harmonic(M_MAX + 1, "cos", zeros, zeros, zeros, zeros)
    with pytest.raises(RuntimeError):
        pot.set_harmonic(1, "tan", zeros, zeros, zeros, zeros)
    with pytest.raises(RuntimeError):
        pot.set_harmonic(1, "cos", np.zeros((3, 3)), zeros, zeros, zeros)
    for m in (-1, M_MAX + 1, 40):
        with pytest.raises(ValueError):
            pot.is_active(m, "cos")
        with pytest.raises(ValueError):
            pot.multipole_coefficients(m, "cos")
    with pytest.raises(ValueError):
        _core.AzimuthalHarmonicPotential(4, 2, 10, 1.0, 1.0, 10.0, 10.0, False, 8)
    with pytest.raises(ValueError):
        _core.AzimuthalHarmonicPotential(4, 10, 10, 1.0, 1.0, 10.0, 10.0, False, 64)


if __name__ == "__main__":
    shared = make_potential()
    fill_plummer_tables(shared, OFFSET_SOURCE, PLUMMER_SCALE, M_MAX)
    for test in (
        test_interpolation_converges_fourth_order,
        test_exterior_multipole_reproduces_compact_source,
        test_reflection_symmetric_tables,
        test_bisymmetric_even_terms,
        test_black_hole_adds_point_mass,
        test_argument_checks,
    ):
        print(f"== {test.__name__} ==")
        test()
    for test in (
        test_force_is_minus_gradient,
        test_continuous_across_grid_edge,
        test_axis_limit,
        test_pickle_round_trip,
    ):
        print(f"== {test.__name__} ==")
        test(shared)
    print("\nALL AZIMUTHAL HARMONIC TESTS PASSED")

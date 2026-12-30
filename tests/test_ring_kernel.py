"""Ring Green's function (``include/lanfear/ring_kernel.hpp``).

Checks the building block of the azimuthal-harmonic potential:

* the toroidal functions Q_{m-1/2}(chi) and their first two chi-derivatives
  against arbitrary-precision values from mpmath, from chi - 1 = 1e-12 (close
  pairs, logarithmic divergence) to 1e8 (distant pairs, deep underflow of the
  high orders);
* agreement of the upward and downward recurrence branches at the same chi,
  and independence of each order from the requested ``m_max``;
* brute-force azimuthal quadrature of the softened inverse distance;
* the ring kernel g_m = Q_{m-1/2}(chi) / sqrt(R R_s): its azimuthal sum
  reproduces the softened inverse distance, and its R, z and R-z derivatives
  match finite differences.

    python tests/test_ring_kernel.py
"""

import os
import sys
import warnings

import mpmath
import numpy as np
from scipy.integrate import IntegrationWarning, quad

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lanfear import _core  # noqa: E402

ETA_SWITCH_CAP = 0.9624236501192069  # acosh(1.5), as in ring_kernel.hpp


def _eta_switch(m_max):
    """Switch-over rapidity of ``toroidal_q`` (mirrors ``toroidal_eta_switch``)."""
    return min(2.3 / max(m_max, 1), ETA_SWITCH_CAP)


def _q_reference(m, delta, derivative=0):
    """Q_{m-1/2}(1 + delta) (or a chi-derivative of it) from mpmath at 40 digits."""
    with mpmath.workdps(40):
        chi = 1 + mpmath.mpf(delta)

        def q(x):
            return mpmath.re(mpmath.legenq(m - 0.5, 0, x, type=3))

        value = q(chi) if derivative == 0 else mpmath.diff(q, chi, derivative)
        return float(value)


def _relative_error(value, reference):
    return abs(value / reference - 1.0)


def test_toroidal_q_matches_mpmath():
    """Q_{m-1/2} to ~1e-12 relative over 20 decades of chi - 1, both branches."""
    deltas = np.logspace(-12, 8, 31)
    for m_max in (0, 3, 16, 32):
        q, _, _ = _core.toroidal_q(deltas, m_max)
        worst = 0.0
        for i, delta in enumerate(deltas):
            for m in range(m_max + 1):
                worst = max(worst, _relative_error(q[i, m], _q_reference(m, delta)))
        print(f"  m_max={m_max:2d}: max relative error {worst:.2e}")
        assert worst < 1e-11, f"m_max={m_max}: {worst:.2e}"


def test_toroidal_derivatives_match_mpmath():
    """First and second chi-derivatives against numerically differentiated mpmath."""
    deltas = np.logspace(-6, 4, 11)
    m_max = 8
    _, dq, d2q = _core.toroidal_q(deltas, m_max)
    worst_d1 = worst_d2 = 0.0
    for i, delta in enumerate(deltas):
        for m in range(m_max + 1):
            worst_d1 = max(
                worst_d1, _relative_error(dq[i, m], _q_reference(m, delta, 1))
            )
            worst_d2 = max(
                worst_d2, _relative_error(d2q[i, m], _q_reference(m, delta, 2))
            )
    print(f"  dQ/dchi {worst_d1:.2e}, d2Q/dchi2 {worst_d2:.2e}")
    assert worst_d1 < 1e-10, f"dQ: {worst_d1:.2e}"
    assert worst_d2 < 1e-10, f"d2Q: {worst_d2:.2e}"


def test_branches_agree_at_same_chi():
    """At eta = eta_switch(m), m_max = m runs upward and a larger m_max downward.

    The larger one is at least 3: the switch is capped at the same value for
    m_max = 1 and 2, so both of those run upward.
    """
    worst = 0.0
    for m_max in (1, 2, 4, 8, 16, 32):
        m_down = max(m_max + 1, 3)
        assert _eta_switch(m_down) < _eta_switch(m_max)
        delta = np.array([np.cosh(_eta_switch(m_max)) - 1.0])
        q_up, dq_up, d2q_up = _core.toroidal_q(delta, m_max)
        q_down, dq_down, d2q_down = _core.toroidal_q(delta, m_down)
        for up, down in ((q_up, q_down), (dq_up, dq_down), (d2q_up, d2q_down)):
            worst = max(worst, np.max(np.abs(up[0] / down[0, : m_max + 1] - 1.0)))
    print(f"  max upward/downward difference {worst:.2e}")
    assert worst < 1e-11


def test_orders_independent_of_m_max():
    """Each order is the same whichever m_max (hence branch) computes it."""
    deltas = np.logspace(-10, 6, 200)
    q_low, dq_low, _ = _core.toroidal_q(deltas, 2)
    q_high, dq_high, _ = _core.toroidal_q(deltas, 40)
    worst = max(
        np.max(np.abs(q_low / q_high[:, :3] - 1.0)),
        np.max(np.abs(dq_low / dq_high[:, :3] - 1.0)),
    )
    print(f"  max difference m_max=2 vs 40: {worst:.2e}")
    assert worst < 1e-11


def test_azimuthal_quadrature():
    """Q_m = integral_0^pi cos(m psi) / sqrt(2 (chi - cos psi)) dpsi.

    For high m at large chi, Q_m is many orders of magnitude below the integrand
    (oscillatory cancellation), so quadrature can only check it to a precision
    relative to integral |integrand|; mpmath covers relative accuracy there.
    """
    deltas = np.array([1e-3, 1e-2, 0.1, 0.5, 1.0, 3.0, 10.0])
    m_max = 8
    q, _, _ = _core.toroidal_q(deltas, m_max)
    worst = 0.0
    for i, delta in enumerate(deltas):
        chi = 1.0 + delta
        # integral |integrand| <= Q_0, attained for m = 0.
        magnitude = q[i, 0]
        for m in range(m_max + 1):
            with warnings.catch_warnings():
                # quad flags roundoff once it reaches the absolute floor; the
                # comparison below measures the actual agreement.
                warnings.simplefilter("ignore", IntegrationWarning)
                reference, _ = quad(
                    lambda psi: np.cos(m * psi) / np.sqrt(2.0 * (chi - np.cos(psi))),
                    0.0,
                    np.pi,
                    epsabs=1e-15 * magnitude,
                    epsrel=1e-13,
                    limit=400,
                )
            worst = max(worst, abs(q[i, m] - reference) / magnitude)
    print(f"  max error vs quadrature (relative to Q_0) {worst:.2e}")
    assert worst < 1e-12


def _random_pairs(rng, n):
    """Random field/source pairs in cylindrical coordinates, with softening."""
    R = rng.uniform(0.1, 5.0, n)
    Rs = rng.uniform(0.1, 5.0, n)
    z = rng.uniform(-2.0, 2.0, n)
    zs = rng.uniform(-2.0, 2.0, n)
    dphi = rng.uniform(-np.pi, np.pi, n)
    return R, z, Rs, zs, dphi


def test_kernel_reproduces_softened_inverse_distance():
    """(1/pi) sum_m eps_m g_m cos(m dphi) == 1 / sqrt(|x - x'|^2 + eps^2)."""
    rng = np.random.default_rng(11)
    R, z, Rs, zs, dphi = _random_pairs(rng, 2000)
    m_max = 150
    worst = 0.0
    for softening in (0.0, 0.05, 0.5):
        delta = ((R - Rs) ** 2 + (z - zs) ** 2 + softening**2) / (2.0 * R * Rs)
        keep = delta > 0.05  # series converges like e^{-m eta}; m_max suffices
        g, _, _, _ = _core.ring_kernel(
            R[keep], z[keep], Rs[keep], zs[keep], softening, m_max
        )
        weights = np.full(m_max + 1, 2.0)
        weights[0] = 1.0
        harmonics = np.cos(np.outer(dphi[keep], np.arange(m_max + 1)))
        series = (g * harmonics) @ weights / np.pi
        distance2 = R**2 + Rs**2 - 2.0 * R * Rs * np.cos(dphi) + (z - zs) ** 2
        exact = 1.0 / np.sqrt(distance2[keep] + softening**2)
        worst = max(worst, np.max(np.abs(series / exact - 1.0)))
    print(f"  max relative error of the azimuthal sum {worst:.2e}")
    assert worst < 1e-12


def test_kernel_derivatives_match_finite_differences():
    """g_R and g_z against central differences of g; g_Rz against those of g_z.

    Differencing the analytic g_z for g_Rz avoids a second difference, whose
    roundoff (~eps / h^2) would swamp the comparison.
    """
    rng = np.random.default_rng(5)
    R, z, Rs, zs, _ = _random_pairs(rng, 500)
    softening, m_max, h = 0.05, 12, 1e-5
    g, g_R, g_z, g_Rz = _core.ring_kernel(R, z, Rs, zs, softening, m_max)

    def kernel(dR, dz, which=0):
        return _core.ring_kernel(R + dR, z + dz, Rs, zs, softening, m_max)[which]

    fd_R = (kernel(h, 0) - kernel(-h, 0)) / (2 * h)
    fd_z = (kernel(0, h) - kernel(0, -h)) / (2 * h)
    fd_Rz = (kernel(h, 0, which=2) - kernel(-h, 0, which=2)) / (2 * h)
    for name, analytic, numeric in (
        ("g_R", g_R, fd_R),
        ("g_z", g_z, fd_z),
        ("g_Rz", g_Rz, fd_Rz),
    ):
        scale = np.max(np.abs(analytic), axis=0)  # per-order scale: zeros cross
        error = np.max(np.abs(analytic - numeric) / scale)
        print(f"  {name}: max error {error:.2e} (relative to per-order scale)")
        assert error < 1e-6, f"{name}: {error:.2e}"


def test_m_max_zero_and_invalid_delta():
    """m_max = 0 still gives dQ_{-1/2}; delta <= 0 gives NaN, not garbage."""
    delta = np.array([0.3])
    q, dq, d2q = _core.toroidal_q(delta, 0)
    assert q.shape == (1, 1)
    assert _relative_error(q[0, 0], _q_reference(0, 0.3)) < 1e-13
    assert _relative_error(dq[0, 0], _q_reference(0, 0.3, 1)) < 1e-10
    assert _relative_error(d2q[0, 0], _q_reference(0, 0.3, 2)) < 1e-10
    for bad in (0.0, -1.0, np.nan):
        q, dq, d2q = _core.toroidal_q(np.array([bad]), 4)
        assert np.all(np.isnan(q)) and np.all(np.isnan(dq)) and np.all(np.isnan(d2q))


if __name__ == "__main__":
    for test in (
        test_toroidal_q_matches_mpmath,
        test_toroidal_derivatives_match_mpmath,
        test_branches_agree_at_same_chi,
        test_orders_independent_of_m_max,
        test_azimuthal_quadrature,
        test_kernel_reproduces_softened_inverse_distance,
        test_kernel_derivatives_match_finite_differences,
        test_m_max_zero_and_invalid_delta,
    ):
        print(f"== {test.__name__} ==")
        test()
    print("\nALL RING KERNEL TESTS PASSED")

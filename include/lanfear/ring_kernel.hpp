#pragma once

// Ring Green's function for the azimuthal-harmonic potential.
//
// The Plummer-softened inverse distance between two points in cylindrical
// coordinates (R, phi, z) and (R', phi', z') expands in azimuthal harmonics
// (Cohl & Tohline 1999, ApJ 527, 86):
//
//   1 / sqrt(|x - x'|^2 + eps^2)
//       = (1 / (pi sqrt(R R'))) sum_{m=-inf}^{inf} Q_{|m|-1/2}(chi) e^{im(phi-phi')},
//   chi = (R^2 + R'^2 + (z - z')^2 + eps^2) / (2 R R')  >= 1,
//
// where Q_{m-1/2} is the Legendre function of the second kind of half-integer
// degree (a "toroidal function"). The expansion is exact for any eps, because
// softening only shifts chi. Summing the m-th term over particles gives the
// m-th azimuthal harmonic of the potential directly.
//
// Every function here takes delta = chi - 1 rather than chi: delta is computed
// without cancellation from the geometry (ring_chi_minus_one), and close pairs
// (delta -> 0), where Q_{m-1/2} diverges logarithmically, then keep full
// relative precision.
//
// Evaluation of Q_{m-1/2}, m = 0..m_max:
//
//   Q_{-1/2}(chi) = k K(k),                     k^2 = 2 / (chi + 1),
//   Q_{+1/2}(chi) = chi k K(k) - (2 / k) E(k),
//
// with K, E the complete elliptic integrals, both computed from the complementary
// modulus k' = sqrt(delta / (2 + delta)), which is exact for close pairs. K comes
// from the arithmetic-geometric mean (fast, no cancellation); E, needed only on
// the upward branch, from Carlson's R_D (E = K - (k^2/3) R_D(0, k'^2, 1)), because
// the AGM series for E cancels badly as k -> 1. Higher orders obey
//
//   (2m + 1) Q_{m+1/2} = 4 m chi Q_{m-1/2} - (2m - 1) Q_{m-3/2}.
//
// Q_{m-1/2} decays with m like e^{-m eta} (chi = cosh eta), so it is the minimal
// solution of this recurrence: running it upwards amplifies rounding errors by
// ~e^{2 m eta}. Two branches are therefore used:
//
//   * eta <= eta_switch: upward recurrence from the two elliptic seeds. The
//     amplification is bounded by e^{2 m_max eta_switch} ~ 100.
//   * eta >  eta_switch: the ratios r_m = Q_{m+1/2} / Q_{m-1/2} from the same
//     recurrence run downwards (a continued fraction, Gil, Segura & Temme 2000,
//     Comput. Phys. Commun. 124, 104), started from the large-order asymptotic
//     ratio e^{-eta} (N + 1/2) / (N + 1) deep enough that its error has decayed
//     below double precision, then normalised by Q_{-1/2} = k K(k). This avoids both the instability and the cancellation
//     in the elliptic form of Q_{+1/2} at large chi, and cannot overflow.
//
// Derivatives with respect to chi come from the standard Legendre relations
// (nu = m - 1/2, Q_{-3/2} = Q_{+1/2}):
//
//   (chi^2 - 1) Q'_nu  = nu (chi Q_nu - Q_{nu-1}),
//   (chi^2 - 1) Q''_nu = nu (nu + 1) Q_nu - 2 chi Q'_nu.

#include <algorithm>
#include <cmath>
#include <limits>

#include <boost/math/special_functions/ellint_rd.hpp>

namespace lanfear {

// Complete elliptic integral of the first kind K(k) from the complementary
// modulus k' = sqrt(1 - k^2), by the arithmetic-geometric mean (DLMF 19.8.5):
//   a_0 = 1, g_0 = k';  a_{n+1} = (a_n + g_n)/2, g_{n+1} = sqrt(a_n g_n);
//   K = pi / (2 a_inf).
// Convergence is quadratic: ~5 iterations for k' >= 1e-6, ~7 for k' ~ 1e-12.
// Taking k' (not k) as input keeps close pairs (k -> 1) accurate.
inline double elliptic_k(double kc) {
    double a = 1.0, g = kc;
    for (int it = 0; it < 64; ++it) {
        const double a_next = 0.5 * (a + g);
        const bool converged = std::abs(a - g) <= 1e-16 * a;
        g = std::sqrt(a * g);
        a = a_next;
        if (converged) break;
    }
    return M_PI / (2.0 * a);
}

// chi - 1 for the softened ring pair (R, z) -- (R_source, z_source), computed
// without cancellation:
//   chi - 1 = ((R - R_s)^2 + (z - z_s)^2 + eps^2) / (2 R R_s).
// Both radii must be > 0 (the axis is handled by the caller).
inline double ring_chi_minus_one(double R, double z, double R_source,
                                 double z_source, double softening_squared) {
    const double dR = R - R_source;
    const double dz = z - z_source;
    return (dR * dR + dz * dz + softening_squared) / (2.0 * R * R_source);
}

// Rapidity eta = acosh(1 + delta), accurate for small delta.
inline double toroidal_eta(double delta) {
    return std::log1p(delta + std::sqrt(delta * (2.0 + delta)));
}

// eta above which the downward (ratio) branch is used for a given m_max.
// Upward amplification is ~e^{2 m_max eta}; ln(100) / 2 = 2.3 keeps it <= 100.
// The cap at acosh(1.5) keeps the cancellation in the elliptic Q_{+1/2} seed
// below one digit for small m_max.
inline double toroidal_eta_switch(int m_max) {
    const double cap = 0.9624236501192069;  // acosh(1.5)
    return std::min(2.3 / std::max(m_max, 1), cap);
}

// Toroidal functions Q_{m-1/2}(1 + delta) for m = 0..m_max, and optionally their
// first and second derivatives with respect to chi.
//
// q (and dq, d2q when non-null) must hold m_max + 1 values. delta must be > 0;
// otherwise every output is set to NaN. Very large delta underflows the high
// orders to zero, which is harmless.
inline void toroidal_q(double delta, int m_max, double* q, double* dq = nullptr,
                       double* d2q = nullptr) {
    if (!(delta > 0.0) || m_max < 0) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        for (int m = 0; m <= std::max(m_max, 0); ++m) {
            q[m] = nan;
            if (dq) dq[m] = nan;
            if (d2q) d2q[m] = nan;
        }
        return;
    }

    const double chi = 1.0 + delta;
    const double chi2_minus_one = delta * (2.0 + delta);
    const double k2 = 2.0 / (2.0 + delta);
    const double kc = std::sqrt(delta / (2.0 + delta));  // complementary k'
    const double k = std::sqrt(k2);

    const double ell_k = elliptic_k(kc);
    const double q0 = k * ell_k;  // Q_{-1/2}
    double q1;                    // Q_{+1/2}, needed for every m_max (dQ_{-1/2})

    const double eta = toroidal_eta(delta);
    if (eta <= toroidal_eta_switch(m_max)) {
        // Upward recurrence from both elliptic seeds.
        const double ell_e =
            ell_k - (k2 / 3.0) * boost::math::ellint_rd(0.0, kc * kc, 1.0);
        q1 = chi * k * ell_k - (2.0 / k) * ell_e;
        q[0] = q0;
        if (m_max >= 1) q[1] = q1;
        for (int m = 1; m < m_max; ++m) {
            q[m + 1] = (4.0 * m * chi * q[m] - (2.0 * m - 1.0) * q[m - 1]) /
                       (2.0 * m + 1.0);
        }
    } else {
        // Downward ratio recurrence, r_{m-1} = (2m-1) / (4 m chi - (2m+1) r_m),
        // from the asymptotic r_top ~ e^{-eta} (top + 1/2) / (top + 1), good to
        // ~1e-2. Its error shrinks by ~e^{-2 eta} per step, so 16 / eta extra
        // steps put it below 1e-16.
        const int extra = static_cast<int>(std::ceil(16.0 / eta)) + 1;
        const int top = std::max(m_max, 1) + extra;
        double r = std::exp(-eta) * (top + 0.5) / (top + 1.0);
        for (int m = top; m >= 1; --m) {
            r = (2.0 * m - 1.0) / (4.0 * m * chi - (2.0 * m + 1.0) * r);
            // r is now r_{m-1}; keep it in q[m] until normalisation below.
            if (m <= m_max) q[m] = r;
        }
        q1 = q0 * r;  // r = r_0
        q[0] = q0;
        for (int m = 1; m <= m_max; ++m) q[m] *= q[m - 1];
    }

    if (!dq && !d2q) return;
    for (int m = 0; m <= m_max; ++m) {
        const double nu = m - 0.5;
        const double q_lower = (m == 0) ? q1 : q[m - 1];  // Q_{nu-1}
        const double d1 = nu * (chi * q[m] - q_lower) / chi2_minus_one;
        if (dq) dq[m] = d1;
        if (d2q) {
            d2q[m] = (nu * (nu + 1.0) * q[m] - 2.0 * chi * d1) / chi2_minus_one;
        }
    }
}

// Ring kernel g_m(R, z; R_s, z_s) = Q_{m-1/2}(chi) / sqrt(R R_s) and its
// derivatives with respect to the field-point coordinates R and z, for
// m = 0..m_max. With it,
//
//   1 / sqrt(|x - x_s|^2 + eps^2) = (1/pi) sum_{m>=0} eps_m g_m cos(m (phi - phi_s)),
//
// where eps_0 = 1 and eps_{m>0} = 2. The cross derivative d^2 g / dR dz is the
// fourth quantity a bicubic Hermite table needs at each node.
//
// Every output array must hold m_max + 1 values; derivative pointers may be
// null. All of R, R_s must be > 0. q_work, dq_work and d2q_work are scratch
// buffers of m_max + 1 values each, so that the hot loop does not allocate.
inline void ring_kernel(double R, double z, double R_source, double z_source,
                        double softening_squared, int m_max, double* g,
                        double* g_R, double* g_z, double* g_Rz, double* q_work,
                        double* dq_work, double* d2q_work) {
    const double delta =
        ring_chi_minus_one(R, z, R_source, z_source, softening_squared);
    const bool need_d1 = g_R || g_z || g_Rz;
    toroidal_q(delta, m_max, q_work, need_d1 ? dq_work : nullptr,
               g_Rz ? d2q_work : nullptr);

    const double h = 1.0 / std::sqrt(R * R_source);  // (R R_s)^{-1/2}
    const double h_R = -0.5 * h / R;
    const double dz = z - z_source;
    // dchi/dR = 1/R_s - chi/R, written without cancellation.
    const double chi_R =
        (R * R - R_source * R_source - dz * dz - softening_squared) /
        (2.0 * R * R * R_source);
    const double chi_z = dz / (R * R_source);
    const double chi_Rz = -chi_z / R;

    for (int m = 0; m <= m_max; ++m) {
        const double qm = q_work[m];
        g[m] = h * qm;
        if (!need_d1) continue;
        const double dqm = dq_work[m];
        if (g_R) g_R[m] = h_R * qm + h * dqm * chi_R;
        if (g_z) g_z[m] = h * dqm * chi_z;
        if (g_Rz) {
            g_Rz[m] = h_R * dqm * chi_z +
                      h * (d2q_work[m] * chi_R * chi_z + dqm * chi_Rz);
        }
    }
}

}  // namespace lanfear

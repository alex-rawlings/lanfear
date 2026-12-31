#pragma once

// Azimuthal-harmonic potential: a Fourier series in azimuth whose coefficients
// are bicubic Hermite tables in scaled cylindrical coordinates,
//
//   Phi(R, phi, z) = sum_{m=0}^{m_max} [ C_m(R, z) cos(m phi) + S_m(R, z) sin(m phi) ],
//
// after Vasiliev (2019, MNRAS 482, 1525; CylSpline in AGAMA), implemented
// independently. Unlike the HO SCF and Miyamoto-Nagai bases it assumes no
// shape, so it can represent a thin disc and a bar (even m >= 2) at once.
//
// Grid. Nodes are uniform in the scaled coordinates
//   xi = asinh(R / R0),  zeta = asinh(z / z0),
// so one grid resolves a thin disc (z0 ~ scale height) out to a large radius
// (R0 ~ scale length). xi runs over [0, xi_max] (the first column is the axis);
// zeta over [-zeta_max, zeta_max], or [0, zeta_max] when the potential is
// declared symmetric under z -> -z ("reflection_z"), in which case it is
// evaluated at |z|.
//
// Tables. Each active term (m, cos|sin) stores, per node, the value and the
// derivatives d/dxi, d/dzeta, d2/dxi dzeta, and is interpolated with a bicubic
// Hermite polynomial in (xi, zeta): C1, and the force is the analytic gradient
// of exactly what is interpolated (a = -grad Phi to rounding), so orbits
// conserve energy. set_harmonic takes physical derivatives (d/dR, d/dz,
// d2/dR dz) and converts them.
//
// Axis. A smooth potential has C_m, S_m ~ R^m near R = 0. set_harmonic enforces
// this at the axis nodes: m = 0 has zero radial slope; m = 1 zero value; m >= 2
// zero value and slope. The azimuthal force needs C_m / R, which is then finite;
// exactly on the axis it takes its limit (dC_1/dR for m = 1, zero otherwise).
//
// Outside the grid. Each term continues as an exterior multipole
//   f_out(R, z) = sum_l c_l (r_b / r)^{l+1} P_l^m(cos theta),  l = m..l_max,
// (only l + m even when reflection_z), fitted by least squares to the term's
// values at the outer boundary nodes when the table is set. In the last
// blend_cells cells inside the outer boundary the two are blended,
//   f = w f_grid + (1 - w) f_out,  w = s(t_xi) s(t_zeta),
// with the quintic smoothstep s (C2) running from 1 inside to 0 at the
// boundary. The gradient includes the (f_grid - f_out) grad w term, so the
// potential and force are continuous across the boundary and the force remains
// exactly -grad Phi everywhere. The multipole is evaluated in a regular form,
// f_out = (R/r)^m S(r, mu) with S a polynomial in mu = z / r, so it is finite on
// the z-axis above and below the grid.
//
// Fitting. fit_from_particles fills the chosen terms from softened point masses
// by summing the ring Green's function (ring_kernel.hpp) over particles at every
// node, which gives each harmonic and its node derivatives exactly for the
// softened particle set:
//   C_m(node) = -(eps_m / pi) sum_k m_k g_m(R, z; R_k, z_k) cos(m phi_k),
//   S_m(node) = -(eps_m / pi) sum_k m_k g_m(R, z; R_k, z_k) sin(m phi_k),
// eps_0 = 1, eps_{m>0} = 2, each particle with its own Plummer softening. With
// reflection_z each particle also contributes its mirror image (z -> -z) at
// half weight, i.e. the z-symmetric part is fitted. Restricting the terms (even
// m only, cos only) is the matching azimuthal symmetrisation and costs nothing.
//
// Units are whatever the caller uses (HO units in lanfear, so G = 1 in the
// fit); the class has no G.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "black_hole.hpp"
#include "ring_kernel.hpp"

namespace lanfear {

namespace detail {

// Quintic smoothstep s(t) = t^3 (10 - 15 t + 6 t^2) on [0, 1] (C2) and its
// derivative; clamped outside.
inline void smoothstep(double t, double& s, double& ds) {
    if (t <= 0.0) { s = 0.0; ds = 0.0; return; }
    if (t >= 1.0) { s = 1.0; ds = 0.0; return; }
    s = t * t * t * (10.0 + t * (-15.0 + 6.0 * t));
    ds = 30.0 * t * t * (1.0 - t) * (1.0 - t);
}

// Reduced associated Legendre functions Ptilde_l^m(mu) = P_l^m(mu) / (1 - mu^2)^{m/2}
// (polynomials; no Condon-Shortley phase) and their mu-derivatives, for
// l = m..l_max, written to p[l - m], dp[l - m]:
//   Ptilde_m^m = (2m - 1)!!,  Ptilde_{m+1}^m = (2m + 1) mu Ptilde_m^m,
//   (l - m) Ptilde_l^m = (2l - 1) mu Ptilde_{l-1}^m - (l + m - 1) Ptilde_{l-2}^m.
inline void reduced_legendre(int m, int l_max, double mu, double* p, double* dp) {
    if (l_max < m) return;
    double pmm = 1.0;
    for (int k = 1; k <= m; ++k) pmm *= (2.0 * k - 1.0);
    p[0] = pmm;
    dp[0] = 0.0;
    if (l_max == m) return;
    p[1] = (2.0 * m + 1.0) * mu * pmm;
    dp[1] = (2.0 * m + 1.0) * pmm;
    for (int l = m + 2; l <= l_max; ++l) {
        const int i = l - m;
        p[i] = ((2.0 * l - 1.0) * mu * p[i - 1] - (l + m - 1.0) * p[i - 2]) /
               (l - m);
        dp[i] = ((2.0 * l - 1.0) * (p[i - 1] + mu * dp[i - 1]) -
                 (l + m - 1.0) * dp[i - 2]) /
                (l - m);
    }
}

// Least-squares solution of A x = b (A is rows x cols, column-major, rows >=
// cols) by Householder QR. A and b are overwritten.
inline std::vector<double> least_squares(std::vector<double>& A,
                                         std::vector<double>& b, int rows,
                                         int cols) {
    for (int k = 0; k < cols; ++k) {
        double* col = &A[static_cast<std::size_t>(k) * rows];
        double norm = 0.0;
        for (int i = k; i < rows; ++i) norm += col[i] * col[i];
        norm = std::sqrt(norm);
        if (norm == 0.0) continue;
        const double alpha = (col[k] > 0.0) ? -norm : norm;
        // Householder vector v = x - alpha e_k, stored in col[k..].
        col[k] -= alpha;
        double vnorm2 = 0.0;
        for (int i = k; i < rows; ++i) vnorm2 += col[i] * col[i];
        if (vnorm2 > 0.0) {
            for (int j = k + 1; j < cols; ++j) {
                double* cj = &A[static_cast<std::size_t>(j) * rows];
                double dot = 0.0;
                for (int i = k; i < rows; ++i) dot += col[i] * cj[i];
                const double f = 2.0 * dot / vnorm2;
                for (int i = k; i < rows; ++i) cj[i] -= f * col[i];
            }
            double dot = 0.0;
            for (int i = k; i < rows; ++i) dot += col[i] * b[i];
            const double f = 2.0 * dot / vnorm2;
            for (int i = k; i < rows; ++i) b[i] -= f * col[i];
        }
        col[k] = alpha;  // R_kk; the rest of the column is no longer needed
    }
    std::vector<double> x(cols, 0.0);
    for (int k = cols - 1; k >= 0; --k) {
        double s = b[k];
        for (int j = k + 1; j < cols; ++j)
            s -= A[static_cast<std::size_t>(j) * rows + k] * x[j];
        const double rkk = A[static_cast<std::size_t>(k) * rows + k];
        x[k] = (rkk != 0.0) ? s / rkk : 0.0;
    }
    return x;
}

}  // namespace detail

class AzimuthalHarmonicPotential {
public:
    // Kinds of azimuthal term.
    static constexpr int kCos = 0;
    static constexpr int kSin = 1;
    // Highest exterior multipole degree (fixed-size Legendre buffers).
    static constexpr int kMaxMultipoleDegree = 63;

    // m_max: highest azimuthal order. n_radial, n_vertical: node counts.
    // radial_scale R0, vertical_scale z0: asinh scale lengths. radial_extent
    // R_max, vertical_extent z_max: grid edges. reflection_z: tables cover
    // z >= 0 only and the potential is even in z. multipole_l_max: highest
    // degree of the exterior multipole. blend_cells: width of the blending band
    // inside the outer boundary, in cells (0 disables blending: the multipole
    // then takes over abruptly at the boundary).
    AzimuthalHarmonicPotential(int m_max, int n_radial, int n_vertical,
                               double radial_scale, double vertical_scale,
                               double radial_extent, double vertical_extent,
                               bool reflection_z, int multipole_l_max,
                               int blend_cells = 2)
        : m_max_(m_max), n_radial_(n_radial), n_vertical_(n_vertical),
          radial_scale_(radial_scale), vertical_scale_(vertical_scale),
          radial_extent_(radial_extent), vertical_extent_(vertical_extent),
          reflection_z_(reflection_z), multipole_l_max_(multipole_l_max),
          blend_cells_(blend_cells) {
        if (m_max < 0) throw std::invalid_argument("m_max must be >= 0");
        if (n_radial < 3 || n_vertical < 3)
            throw std::invalid_argument("need at least 3 nodes in R and z");
        if (!(radial_scale > 0.0) || !(vertical_scale > 0.0))
            throw std::invalid_argument("scale lengths must be > 0");
        if (!(radial_extent > 0.0) || !(vertical_extent > 0.0))
            throw std::invalid_argument("grid extents must be > 0");
        if (multipole_l_max < 0 || multipole_l_max > kMaxMultipoleDegree)
            throw std::invalid_argument("multipole_l_max must be in 0..63");
        if (blend_cells < 0 || blend_cells > n_radial - 2 ||
            blend_cells > (reflection_z ? n_vertical - 2 : (n_vertical - 1) / 2 - 1))
            throw std::invalid_argument("blend_cells too large for the grid");

        xi_max_ = std::asinh(radial_extent_ / radial_scale_);
        zeta_max_ = std::asinh(vertical_extent_ / vertical_scale_);
        d_xi_ = xi_max_ / (n_radial_ - 1);
        zeta_min_ = reflection_z_ ? 0.0 : -zeta_max_;
        d_zeta_ = (zeta_max_ - zeta_min_) / (n_vertical_ - 1);
        boundary_radius_ = std::hypot(radial_extent_, vertical_extent_);

        const std::size_t n_terms = 2 * static_cast<std::size_t>(m_max_ + 1);
        active_.assign(n_terms, false);
        tables_.assign(n_terms, {});
        multipole_.assign(n_terms, {});
    }

    // --- geometry ---------------------------------------------------------
    int m_max() const { return m_max_; }
    int n_radial() const { return n_radial_; }
    int n_vertical() const { return n_vertical_; }
    double radial_scale() const { return radial_scale_; }
    double vertical_scale() const { return vertical_scale_; }
    double radial_extent() const { return radial_extent_; }
    double vertical_extent() const { return vertical_extent_; }
    bool reflection_z() const { return reflection_z_; }
    int multipole_l_max() const { return multipole_l_max_; }
    int blend_cells() const { return blend_cells_; }

    std::vector<double> radial_nodes() const {
        std::vector<double> R(n_radial_);
        for (int i = 0; i < n_radial_; ++i)
            R[i] = radial_scale_ * std::sinh(i * d_xi_);
        R[n_radial_ - 1] = radial_extent_;
        return R;
    }
    std::vector<double> vertical_nodes() const {
        std::vector<double> z(n_vertical_);
        for (int j = 0; j < n_vertical_; ++j)
            z[j] = vertical_scale_ * std::sinh(zeta_min_ + j * d_zeta_);
        z[n_vertical_ - 1] = vertical_extent_;
        if (!reflection_z_) z[0] = -vertical_extent_;
        return z;
    }

    bool is_active(int m, int kind) const {
        check_term(m, kind);
        return active_[term_index(m, kind)];
    }

    // --- tables -----------------------------------------------------------

    // Set one term from physical node data: value, d/dR, d/dz, d2/dR dz, each
    // n_radial * n_vertical values, radial index slowest (value[i * n_vertical
    // + j] at R_i, z_j as given by radial_nodes()/vertical_nodes()). Enforces
    // the axis (and, with reflection_z, mid-plane) conditions, then fits the
    // exterior multipole. A sin term with m = 0 is rejected.
    void set_harmonic(int m, int kind, const std::vector<double>& value,
                      const std::vector<double>& d_R,
                      const std::vector<double>& d_z,
                      const std::vector<double>& d_Rz) {
        check_term(m, kind);
        if (m == 0 && kind == kSin)
            throw std::invalid_argument("there is no sin term for m = 0");
        const std::size_t n_nodes =
            static_cast<std::size_t>(n_radial_) * n_vertical_;
        if (value.size() != n_nodes || d_R.size() != n_nodes ||
            d_z.size() != n_nodes || d_Rz.size() != n_nodes)
            throw std::invalid_argument(
                "table arrays must have n_radial * n_vertical values");

        std::vector<double> table(4 * n_nodes);
        for (int i = 0; i < n_radial_; ++i) {
            const double dR_dxi = radial_scale_ * std::cosh(i * d_xi_);
            for (int j = 0; j < n_vertical_; ++j) {
                const double dz_dzeta =
                    vertical_scale_ * std::cosh(zeta_min_ + j * d_zeta_);
                const std::size_t node =
                    static_cast<std::size_t>(i) * n_vertical_ + j;
                double f = value[node], f_R = d_R[node], f_z = d_z[node],
                       f_Rz = d_Rz[node];
                if (i == 0) {  // axis: C_m ~ R^m
                    if (m == 0) {
                        f_R = 0.0;
                        f_Rz = 0.0;
                    } else {
                        f = 0.0;
                        f_z = 0.0;
                        if (m >= 2) { f_R = 0.0; f_Rz = 0.0; }
                    }
                }
                if (reflection_z_ && j == 0) {  // mid-plane: even in z
                    f_z = 0.0;
                    f_Rz = 0.0;
                }
                double* t = &table[4 * node];
                t[0] = f;
                t[1] = f_R * dR_dxi;
                t[2] = f_z * dz_dzeta;
                t[3] = f_Rz * dR_dxi * dz_dzeta;
            }
        }
        const int index = term_index(m, kind);
        tables_[index] = std::move(table);
        multipole_[index] = fit_multipole(m, tables_[index]);
        active_[index] = true;
    }

    // Restore a term from its stored (scaled) table and multipole coefficients,
    // as returned by term_table()/multipole_coefficients(); used for pickling.
    void restore_term(int m, int kind, std::vector<double> table,
                      std::vector<double> multipole) {
        check_term(m, kind);
        const std::size_t n_nodes =
            static_cast<std::size_t>(n_radial_) * n_vertical_;
        if (table.size() != 4 * n_nodes)
            throw std::invalid_argument("stored table has the wrong size");
        if (multipole.size() != multipole_degrees(m).size())
            throw std::invalid_argument("stored multipole has the wrong size");
        const int index = term_index(m, kind);
        tables_[index] = std::move(table);
        multipole_[index] = std::move(multipole);
        active_[index] = true;
    }

    const std::vector<double>& term_table(int m, int kind) const {
        check_term(m, kind);
        return tables_[term_index(m, kind)];
    }
    const std::vector<double>& multipole_coefficients(int m, int kind) const {
        check_term(m, kind);
        return multipole_[term_index(m, kind)];
    }

    // Degrees l used by the exterior multipole of order m.
    std::vector<int> multipole_degrees(int m) const {
        std::vector<int> degrees;
        for (int l = m; l <= multipole_l_max_; ++l)
            if (!reflection_z_ || (l + m) % 2 == 0) degrees.push_back(l);
        return degrees;
    }

    // Fill the given terms ((m, kind) pairs) from point masses at (x, y, z) with
    // masses `mass` and per-particle Plummer softening lengths `softening` > 0
    // (G = 1). Every term is replaced; terms not listed stay as they were. With
    // progress, prints "<X>% of grid nodes fitted" every 10% of nodes.
    void fit_from_particles(const std::vector<double>& x,
                            const std::vector<double>& y,
                            const std::vector<double>& z,
                            const std::vector<double>& mass,
                            const std::vector<double>& softening,
                            const std::vector<std::pair<int, int>>& terms,
                            bool progress = false) {
        const std::size_t n_particles = x.size();
        if (y.size() != n_particles || z.size() != n_particles ||
            mass.size() != n_particles || softening.size() != n_particles)
            throw std::invalid_argument(
                "position, mass and softening arrays must match");
        if (terms.empty()) throw std::invalid_argument("no terms to fit");
        for (const auto& [m, kind] : terms) {
            check_term(m, kind);
            if (m == 0 && kind == kSin)
                throw std::invalid_argument("there is no sin term for m = 0");
        }

        // Particles in cylindrical coordinates. Radii are floored at a tiny
        // fraction of R0 (the kernel needs R > 0); a particle on the axis then
        // contributes to m >= 1 only at that negligible level, as it should.
        const double radius_floor = 1e-8 * radial_scale_;
        std::vector<double> R_k(n_particles), cos_k(n_particles),
            sin_k(n_particles), eps2_k(n_particles), weight_k(n_particles);
        const double image_weight = reflection_z_ ? 0.5 : 1.0;
        for (std::size_t k = 0; k < n_particles; ++k) {
            const double R = std::hypot(x[k], y[k]);
            R_k[k] = std::max(R, radius_floor);
            cos_k[k] = R > 0.0 ? x[k] / R : 1.0;
            sin_k[k] = R > 0.0 ? y[k] / R : 0.0;
            // Unsoftened, a particle on a grid node would put a NaN in the table.
            if (!(softening[k] > 0.0))
                throw std::invalid_argument("softening must be > 0");
            eps2_k[k] = softening[k] * softening[k];
            weight_k[k] = image_weight * mass[k];
        }

        const std::vector<double> R_nodes = radial_nodes();
        const std::vector<double> z_nodes = vertical_nodes();
        const std::size_t n_nodes =
            static_cast<std::size_t>(n_radial_) * n_vertical_;
        const std::size_t n_terms = terms.size();
        const int width = m_max_ + 1;
        // out[(term * 4 + q) * n_nodes + node], q = value, d_R, d_z, d_Rz.
        std::vector<double> out(n_terms * 4 * n_nodes, 0.0);
        std::atomic<std::size_t> completed{0};

        #pragma omp parallel
        {
            std::vector<double> g(4 * width), work(3 * width), sums(4 * n_terms);
            std::vector<double> cos_m(width), sin_m(width);
            #pragma omp for schedule(dynamic, 1)
            for (std::size_t node = 0; node < n_nodes; ++node) {
                const std::size_t i = node / n_vertical_;
                const std::size_t j = node % n_vertical_;
                const double R = std::max(R_nodes[i], radius_floor);
                const double zn = z_nodes[j];
                std::fill(sums.begin(), sums.end(), 0.0);
                for (std::size_t k = 0; k < n_particles; ++k) {
                    // Azimuthal factors cos(m phi_k), sin(m phi_k).
                    cos_m[0] = 1.0;
                    sin_m[0] = 0.0;
                    for (int m = 1; m <= m_max_; ++m) {
                        cos_m[m] = cos_m[m - 1] * cos_k[k] - sin_m[m - 1] * sin_k[k];
                        sin_m[m] = sin_m[m - 1] * cos_k[k] + cos_m[m - 1] * sin_k[k];
                    }
                    for (int image = 0; image < (reflection_z_ ? 2 : 1); ++image) {
                        const double zk = image == 0 ? z[k] : -z[k];
                        ring_kernel(R, zn, R_k[k], zk, eps2_k[k], m_max_, g.data(),
                                    g.data() + width, g.data() + 2 * width,
                                    g.data() + 3 * width, work.data(),
                                    work.data() + width, work.data() + 2 * width);
                        for (std::size_t t = 0; t < n_terms; ++t) {
                            const int m = terms[t].first;
                            const double angular =
                                terms[t].second == kCos ? cos_m[m] : sin_m[m];
                            const double f = weight_k[k] * angular;
                            double* acc = &sums[4 * t];
                            acc[0] += f * g[m];
                            acc[1] += f * g[width + m];
                            acc[2] += f * g[2 * width + m];
                            acc[3] += f * g[3 * width + m];
                        }
                    }
                }
                for (std::size_t t = 0; t < n_terms; ++t) {
                    const int m = terms[t].first;
                    const double scale = -(m == 0 ? 1.0 : 2.0) / M_PI;
                    for (int q = 0; q < 4; ++q)
                        out[(t * 4 + q) * n_nodes + node] = scale * sums[4 * t + q];
                }
                if (progress) {
                    const std::size_t done = completed.fetch_add(1) + 1;
                    const int decile = static_cast<int>((done * 10) / n_nodes);
                    if (decile != static_cast<int>(((done - 1) * 10) / n_nodes)) {
                        #pragma omp critical(lanfear_progress)
                        {
                            std::printf("%d%% of grid nodes fitted\n", decile * 10);
                            std::fflush(stdout);
                        }
                    }
                }
            }
        }

        for (std::size_t t = 0; t < n_terms; ++t) {
            auto column = [&](int q) {
                const double* start = &out[(t * 4 + q) * n_nodes];
                return std::vector<double>(start, start + n_nodes);
            };
            set_harmonic(terms[t].first, terms[t].second, column(0), column(1),
                         column(2), column(3));
        }
    }

    // --- black holes ------------------------------------------------------
    void add_black_hole(double mass, double x, double y, double z,
                        double softening) {
        bh_.add_black_hole(mass, x, y, z, softening);
    }
    std::size_t num_black_holes() const { return bh_.num_black_holes(); }
    const std::vector<BlackHole>& black_holes() const { return bh_.black_holes(); }

    // --- evaluation -------------------------------------------------------
    double potential(double x, double y, double z) const {
        double phi;
        evaluate(x, y, z, phi, nullptr);
        return phi + bh_.potential(x, y, z);
    }

    std::array<double, 3> acceleration(double x, double y, double z) const {
        double phi;
        std::array<double, 3> acc{0.0, 0.0, 0.0};
        evaluate(x, y, z, phi, &acc);
        bh_.add_acceleration(x, y, z, acc);
        return acc;
    }

private:
    // Per-term field in (R, z): value, d/dR, d/dz and value / R.
    struct TermField {
        double f = 0.0, f_R = 0.0, f_z = 0.0, f_over_R = 0.0;
    };

    int term_index(int m, int kind) const { return 2 * m + kind; }

    void check_term(int m, int kind) const {
        if (m < 0 || m > m_max_)
            throw std::invalid_argument("m out of range 0..m_max");
        if (kind != kCos && kind != kSin)
            throw std::invalid_argument("kind must be 0 (cos) or 1 (sin)");
    }

    // Bicubic Hermite basis on [0, 1]: h0 (value at 0), h1 (value at 1),
    // g0 (slope at 0), g1 (slope at 1), and their derivatives.
    static void hermite(double t, double h[4], double dh[4]) {
        const double t2 = t * t, t3 = t2 * t;
        h[0] = 2.0 * t3 - 3.0 * t2 + 1.0;
        h[1] = -2.0 * t3 + 3.0 * t2;
        h[2] = t3 - 2.0 * t2 + t;
        h[3] = t3 - t2;
        dh[0] = 6.0 * t2 - 6.0 * t;
        dh[1] = -6.0 * t2 + 6.0 * t;
        dh[2] = 3.0 * t2 - 4.0 * t + 1.0;
        dh[3] = 3.0 * t2 - 2.0 * t;
    }

    // Exterior multipole of order m in the regular form f = s^m S(r, mu),
    // s = R / r, mu = z / r, S = sum_l c_l (r_b / r)^{l+1} Ptilde_l^m(mu).
    TermField multipole_field(int m, const std::vector<double>& coeff, double R,
                              double z, bool need_derivatives) const {
        TermField out;
        if (coeff.empty()) return out;
        const double r = std::hypot(R, z);
        const double mu = z / r, s = R / r;
        const int lmax = multipole_l_max_;
        double p[kMaxMultipoleDegree + 1], dp[kMaxMultipoleDegree + 1];
        detail::reduced_legendre(m, lmax, mu, p, dp);
        const std::vector<int> degrees = multipole_degrees(m);
        const double rho = boundary_radius_ / r;
        double S = 0.0, S_r = 0.0, S_mu = 0.0;
        for (std::size_t k = 0; k < degrees.size(); ++k) {
            const int l = degrees[k];
            const double radial = coeff[k] * std::pow(rho, l + 1);
            S += radial * p[l - m];
            if (need_derivatives) {
                S_r -= (l + 1.0) / r * radial * p[l - m];
                S_mu += radial * dp[l - m];
            }
        }
        const double sm = (m == 0) ? 1.0 : std::pow(s, m);
        out.f = sm * S;
        if (!need_derivatives) return out;
        const double sm1 = (m == 0) ? 0.0 : std::pow(s, m - 1);  // s^{m-1}
        const double A = S_r - m * S / r;
        out.f_R = m * sm1 * S / r + sm * s * (A - S_mu * mu / r);
        out.f_z = sm * (A * mu + S_mu * s * s / r);
        out.f_over_R = (m == 0) ? 0.0 : sm1 * S / r;
        return out;
    }

    // Least-squares fit of the exterior multipole to a term's values at the
    // outer boundary nodes (R = R_max for every z; |z| = z_max for every R).
    std::vector<double> fit_multipole(int m, const std::vector<double>& table) const {
        const std::vector<int> degrees = multipole_degrees(m);
        const int cols = static_cast<int>(degrees.size());
        if (cols == 0) return {};
        const std::vector<double> Rn = radial_nodes(), zn = vertical_nodes();
        std::vector<std::pair<int, int>> nodes;
        for (int j = 0; j < n_vertical_; ++j) nodes.push_back({n_radial_ - 1, j});
        for (int i = 0; i < n_radial_ - 1; ++i) {
            nodes.push_back({i, n_vertical_ - 1});
            if (!reflection_z_) nodes.push_back({i, 0});
        }
        const int rows = static_cast<int>(nodes.size());
        if (rows < cols)
            throw std::invalid_argument(
                "too few boundary nodes for the multipole degree");

        // Unit-coefficient basis values, column-normalised for conditioning.
        std::vector<double> A(static_cast<std::size_t>(rows) * cols), b(rows);
        std::vector<double> column_scale(cols, 0.0);
        for (int c = 0; c < cols; ++c) {
            std::vector<double> unit(cols, 0.0);
            unit[c] = 1.0;
            for (int row = 0; row < rows; ++row) {
                const auto [i, j] = nodes[row];
                const double v =
                    multipole_field(m, unit, Rn[i], zn[j], false).f;
                A[static_cast<std::size_t>(c) * rows + row] = v;
                column_scale[c] = std::max(column_scale[c], std::abs(v));
            }
            const double sc = column_scale[c] > 0.0 ? column_scale[c] : 1.0;
            column_scale[c] = sc;
            for (int row = 0; row < rows; ++row)
                A[static_cast<std::size_t>(c) * rows + row] /= sc;
        }
        for (int row = 0; row < rows; ++row) {
            const auto [i, j] = nodes[row];
            b[row] = table[4 * (static_cast<std::size_t>(i) * n_vertical_ + j)];
        }
        std::vector<double> x = detail::least_squares(A, b, rows, cols);
        for (int c = 0; c < cols; ++c) x[c] /= column_scale[c];
        return x;
    }

    // Potential (phi) and, if acc is non-null, acceleration of the tables plus
    // multipoles (black holes excluded).
    void evaluate(double x, double y, double z, double& phi,
                  std::array<double, 3>* acc) const {
        const bool need_force = acc != nullptr;
        const double R = std::hypot(x, y);
        const bool on_axis = R <= 1e-14 * radial_scale_;
        const double cos_phi = on_axis ? 1.0 : x / R;
        const double sin_phi = on_axis ? 0.0 : y / R;
        const double z_eval = reflection_z_ ? std::abs(z) : z;
        const double z_sign = (reflection_z_ && z < 0.0) ? -1.0 : 1.0;

        const double xi = std::asinh(R / radial_scale_);
        const double zeta = std::asinh(z_eval / vertical_scale_);
        const bool inside = xi <= xi_max_ && zeta <= zeta_max_ &&
                            zeta >= zeta_min_;
        // Chain-rule factors d xi / dR and d zeta / dz.
        const double dxi_dR =
            1.0 / (radial_scale_ * std::sqrt(1.0 + (R / radial_scale_) *
                                                       (R / radial_scale_)));
        const double dzeta_dz =
            1.0 / (vertical_scale_ *
                   std::sqrt(1.0 + (z_eval / vertical_scale_) *
                                       (z_eval / vertical_scale_)));

        // Blending weight w (1 deep inside, 0 at and beyond the boundary).
        double w = 0.0, w_R = 0.0, w_z = 0.0;
        if (inside) {
            if (blend_cells_ == 0) {
                w = 1.0;
            } else {
                const double band_xi = blend_cells_ * d_xi_;
                const double band_zeta = blend_cells_ * d_zeta_;
                double s_xi, ds_xi, s_zeta, ds_zeta;
                detail::smoothstep((xi_max_ - xi) / band_xi, s_xi, ds_xi);
                // Distance to the nearer vertical edge (both edges are outer
                // boundaries unless reflection_z, where z = 0 is not).
                double dist_zeta = zeta_max_ - zeta;
                double sign_zeta = -1.0;
                if (!reflection_z_ && zeta - zeta_min_ < dist_zeta) {
                    dist_zeta = zeta - zeta_min_;
                    sign_zeta = 1.0;
                }
                detail::smoothstep(dist_zeta / band_zeta, s_zeta, ds_zeta);
                w = s_xi * s_zeta;
                w_R = -ds_xi / band_xi * s_zeta * dxi_dR;
                w_z = sign_zeta * s_xi * ds_zeta / band_zeta * dzeta_dz;
            }
        }

        // Hermite basis for the cell (only when the grid contributes).
        int i0 = 0, j0 = 0;
        double hx[4], dhx[4], hz[4], dhz[4];
        if (w > 0.0) {
            const double u = xi / d_xi_;
            i0 = std::min(static_cast<int>(u), n_radial_ - 2);
            const double v = (zeta - zeta_min_) / d_zeta_;
            j0 = std::min(std::max(static_cast<int>(v), 0), n_vertical_ - 2);
            hermite(u - i0, hx, dhx);
            hermite(v - j0, hz, dhz);
        }

        phi = 0.0;
        double a_R = 0.0, a_phi = 0.0, a_z = 0.0;
        // cos(m phi), sin(m phi) by recurrence.
        double cos_m = 1.0, sin_m = 0.0;
        for (int m = 0; m <= m_max_; ++m) {
            if (m > 0) {
                const double c = cos_m * cos_phi - sin_m * sin_phi;
                sin_m = sin_m * cos_phi + cos_m * sin_phi;
                cos_m = c;
            }
            for (int kind = 0; kind < 2; ++kind) {
                const int index = term_index(m, kind);
                if (!active_[index]) continue;
                TermField grid, outer;
                if (w > 0.0)
                    grid = grid_field(index, m, i0, j0, hx, dhx, hz, dhz, R,
                                      dxi_dR, dzeta_dz, on_axis, need_force);
                if (w < 1.0)
                    outer = multipole_field(m, multipole_[index], R, z_eval,
                                            need_force);
                const double f = w * grid.f + (1.0 - w) * outer.f;
                const double angular = (kind == kCos) ? cos_m : sin_m;
                phi += f * angular;
                if (!need_force) continue;
                const double diff = grid.f - outer.f;
                const double f_R =
                    w * grid.f_R + (1.0 - w) * outer.f_R + diff * w_R;
                const double f_z =
                    w * grid.f_z + (1.0 - w) * outer.f_z + diff * w_z;
                const double f_over_R =
                    w * grid.f_over_R + (1.0 - w) * outer.f_over_R;
                // d(angular)/dphi.
                const double d_angular =
                    (kind == kCos) ? -m * sin_m : m * cos_m;
                a_R -= f_R * angular;
                a_z -= f_z * angular;
                a_phi -= f_over_R * d_angular;
            }
        }
        if (!need_force) return;
        (*acc)[0] = a_R * cos_phi - a_phi * sin_phi;
        (*acc)[1] = a_R * sin_phi + a_phi * cos_phi;
        (*acc)[2] = z_sign * a_z;
    }

    // Hermite interpolation of one term in its cell, converted to (R, z).
    TermField grid_field(int index, int m, int i0, int j0, const double hx[4],
                         const double dhx[4], const double hz[4],
                         const double dhz[4], double R, double dxi_dR,
                         double dzeta_dz, bool on_axis, bool need_derivatives) const {
        const double* table = tables_[index].data();
        double f = 0.0, f_xi = 0.0, f_zeta = 0.0;
        for (int a = 0; a < 2; ++a) {
            for (int b = 0; b < 2; ++b) {
                const double* t =
                    table + 4 * (static_cast<std::size_t>(i0 + a) * n_vertical_ +
                                 j0 + b);
                // Basis indices: value at end a -> h[a]; slope at end a -> h[2 + a].
                const double vx = hx[a], sx = hx[2 + a] * d_xi_;
                const double vz = hz[b], sz = hz[2 + b] * d_zeta_;
                f += t[0] * vx * vz + t[1] * sx * vz + t[2] * vx * sz +
                     t[3] * sx * sz;
                if (need_derivatives) {
                    const double dvx = dhx[a] / d_xi_, dsx = dhx[2 + a];
                    const double dvz = dhz[b] / d_zeta_, dsz = dhz[2 + b];
                    f_xi += t[0] * dvx * vz + t[1] * dsx * vz + t[2] * dvx * sz +
                            t[3] * dsx * sz;
                    f_zeta += t[0] * vx * dvz + t[1] * sx * dvz + t[2] * vx * dsz +
                              t[3] * sx * dsz;
                }
            }
        }
        TermField out;
        out.f = f;
        if (!need_derivatives) return out;
        out.f_R = f_xi * dxi_dR;
        out.f_z = f_zeta * dzeta_dz;
        if (m >= 1) {
            // On the axis C_1 / R -> dC_1/dR; higher orders vanish faster.
            out.f_over_R = on_axis ? (m == 1 ? out.f_R : 0.0) : f / R;
        }
        return out;
    }

    int m_max_, n_radial_, n_vertical_;
    double radial_scale_, vertical_scale_, radial_extent_, vertical_extent_;
    bool reflection_z_;
    int multipole_l_max_, blend_cells_;

    double xi_max_ = 0.0, zeta_max_ = 0.0, zeta_min_ = 0.0;
    double d_xi_ = 0.0, d_zeta_ = 0.0, boundary_radius_ = 0.0;

    std::vector<bool> active_;
    std::vector<std::vector<double>> tables_;     // 4 * n_nodes per term
    std::vector<std::vector<double>> multipole_;  // one coefficient per degree
    BlackHoleSet bh_;
};

}  // namespace lanfear

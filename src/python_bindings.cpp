#include <algorithm>
#include <array>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "lanfear/azimuthal_harmonic_potential.hpp"
#include "lanfear/centring.hpp"
#include "lanfear/composite_potential.hpp"
#include "lanfear/direct_sum.hpp"
#include "lanfear/mn_basis_potential.hpp"
#include "lanfear/orbit_analysis.hpp"
#include "lanfear/orbit_integrator.hpp"
#include "lanfear/ring_kernel.hpp"
#include "lanfear/scf_potential.hpp"

namespace py = pybind11;
using lanfear::AzimuthalHarmonicPotential;
using lanfear::CompositePotential;
using lanfear::MiyamotoNagaiBasisPotential;
using lanfear::SCFPotential;

namespace {

using CArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

// Build an SCFPotential from numpy arrays (N,3) positions and (N,) masses.
SCFPotential make_scf(int n_max, int l_max, CArray pos, CArray mass) {
    if (pos.ndim() != 2 || pos.shape(1) != 3)
        throw std::runtime_error("pos must have shape (N, 3)");
    if (mass.ndim() != 1 || mass.shape(0) != pos.shape(0))
        throw std::runtime_error("mass must have shape (N,) matching pos");
    const std::size_t n = static_cast<std::size_t>(pos.shape(0));
    std::vector<double> x(n), y(n), z(n), m(n);
    auto p = pos.unchecked<2>();
    auto mm = mass.unchecked<1>();
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = p(i, 0); y[i] = p(i, 1); z[i] = p(i, 2); m[i] = mm(i);
    }
    return SCFPotential(n_max, l_max, x, y, z, m);
}

// Shrinking-sphere centre from (N,3) positions, (N,3) velocities and (N,) mass.
py::dict shrinking_sphere_centre_py(CArray pos, CArray vel, CArray mass,
                                    double enclose_frac, double shrink_factor,
                                    double stop_frac) {
    if (pos.ndim() != 2 || pos.shape(1) != 3)
        throw std::runtime_error("pos must have shape (N, 3)");
    if (vel.ndim() != 2 || vel.shape(1) != 3 || vel.shape(0) != pos.shape(0))
        throw std::runtime_error("vel must have shape (N, 3) matching pos");
    if (mass.ndim() != 1 || mass.shape(0) != pos.shape(0))
        throw std::runtime_error("mass must have shape (N,) matching pos");
    const std::size_t n = static_cast<std::size_t>(pos.shape(0));

    lanfear::CentreResult res;
    {
        py::gil_scoped_release release;
        res = lanfear::shrinking_sphere_centre(pos.data(), vel.data(), mass.data(),
                                               n, enclose_frac, shrink_factor,
                                               stop_frac);
    }

    py::array_t<double> position(3), velocity(3);
    for (int a = 0; a < 3; ++a) {
        position.mutable_data()[a] = res.position[a];
        velocity.mutable_data()[a] = res.velocity[a];
    }
    py::dict out;
    out["position"] = position;
    out["velocity"] = velocity;
    out["radius"] = res.final_radius;
    out["n_final"] = res.n_final;
    out["n_iterations"] = res.n_iterations;
    return out;
}

// --- generic (potential-type-agnostic) orbit API ----------------------------

template <class Pot>
py::array_t<double> potential_batch(const Pot& self, CArray pts) {
    if (pts.ndim() != 2 || pts.shape(1) != 3)
        throw std::runtime_error("points must have shape (N, 3)");
    const py::ssize_t n = pts.shape(0);
    auto p = pts.unchecked<2>();
    py::array_t<double> out(n);
    auto o = out.mutable_unchecked<1>();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(dynamic, 256)
        for (py::ssize_t i = 0; i < n; ++i)
            o(i) = self.potential(p(i, 0), p(i, 1), p(i, 2));
    }
    return out;
}

template <class Pot>
py::array_t<double> acceleration_batch(const Pot& self, CArray pts) {
    if (pts.ndim() != 2 || pts.shape(1) != 3)
        throw std::runtime_error("points must have shape (N, 3)");
    const py::ssize_t n = pts.shape(0);
    auto p = pts.unchecked<2>();
    py::array_t<double> out({n, static_cast<py::ssize_t>(3)});
    auto o = out.mutable_unchecked<2>();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(dynamic, 256)
        for (py::ssize_t i = 0; i < n; ++i) {
            const auto a = self.acceleration(p(i, 0), p(i, 1), p(i, 2));
            o(i, 0) = a[0]; o(i, 1) = a[1]; o(i, 2) = a[2];
        }
    }
    return out;
}

template <class Pot>
py::array_t<double> integrate_batch_py(const Pot& self, CArray states,
                                       int n_periods, int n_samples,
                                       double abs_tol, double rel_tol,
                                       bool progress,
                                       const lanfear::Vec3& pattern_speed,
                                       int max_body_period_factor) {
    if (states.ndim() != 2 || states.shape(1) != 6)
        throw std::runtime_error("states must have shape (N, 6)");
    const py::ssize_t n = states.shape(0);
    const double* sp = states.data();
    py::array_t<double> out({n, static_cast<py::ssize_t>(lanfear::kSummaryCols)});
    double* op = out.mutable_data();
    {
        py::gil_scoped_release release;
        lanfear::integrate_batch(self, sp, static_cast<std::size_t>(n),
                                 n_periods, n_samples, abs_tol, rel_tol,
                                 pattern_speed, op, progress,
                                 max_body_period_factor);
    }
    return out;
}

template <class Pot>
py::tuple integrate_orbit_py(const Pot& self, CArray state, int n_periods,
                             int n_samples, double abs_tol, double rel_tol,
                             bool return_trajectory,
                             const lanfear::Vec3& pattern_speed,
                             int max_body_period_factor) {
    if (state.size() != 6)
        throw std::runtime_error("state must have 6 elements");
    lanfear::OrbitState s;
    for (int j = 0; j < 6; ++j) s[j] = state.data()[j];
    std::vector<double> traj;
    const lanfear::OrbitSummary summary = lanfear::integrate_orbit(
        self, s, n_periods, n_samples, abs_tol, rel_tol, pattern_speed,
        return_trajectory ? &traj : nullptr, max_body_period_factor);
    py::array_t<double> summ(static_cast<py::ssize_t>(lanfear::kSummaryCols));
    lanfear::write_summary(summary, summ.mutable_data());
    if (!return_trajectory) return py::make_tuple(summ, py::none());
    const py::ssize_t rows = static_cast<py::ssize_t>(traj.size() / 6);
    py::array_t<double> tarr({rows, static_cast<py::ssize_t>(6)});
    std::copy(traj.begin(), traj.end(), tarr.mutable_data());
    return py::make_tuple(summ, tarr);
}

template <class Pot>
py::tuple analyse_batch_py(const Pot& self, CArray states, int n_periods,
                           int n_samples, double abs_tol, double rel_tol,
                           int n_lines, bool progress,
                           const lanfear::Vec3& pattern_speed,
                           int max_body_period_factor) {
    if (states.ndim() != 2 || states.shape(1) != 6)
        throw std::runtime_error("states must have shape (N, 6)");
    if (n_lines < 1) throw std::runtime_error("n_lines must be >= 1");
    const py::ssize_t n = states.shape(0);
    const double* sp = states.data();
    py::array_t<double> summary(
        {n, static_cast<py::ssize_t>(lanfear::kSummaryCols)});
    py::array_t<double> fundamental({n, static_cast<py::ssize_t>(3)});
    py::array_t<double> diffusion({n, static_cast<py::ssize_t>(3)});
    py::array_t<double> lines({n, static_cast<py::ssize_t>(3),
                              static_cast<py::ssize_t>(n_lines),
                              static_cast<py::ssize_t>(2)});
    py::array_t<double> planar_lines({n, static_cast<py::ssize_t>(3),
                                     static_cast<py::ssize_t>(n_lines),
                                     static_cast<py::ssize_t>(2)});
    {
        py::gil_scoped_release release;
        lanfear::analyse_batch(self, sp, static_cast<std::size_t>(n), n_periods,
                               n_samples, abs_tol, rel_tol, pattern_speed,
                               n_lines,
                               summary.mutable_data(), fundamental.mutable_data(),
                               lines.mutable_data(), diffusion.mutable_data(),
                               planar_lines.mutable_data(), progress,
                               max_body_period_factor);
    }
    return py::make_tuple(summary, fundamental, lines, diffusion, planar_lines);
}

template <class Pot>
py::tuple analyse_orbit_py(const Pot& self, CArray state, int n_periods,
                           int n_samples, double abs_tol, double rel_tol,
                           int n_lines, const lanfear::Vec3& pattern_speed,
                           int max_body_period_factor) {
    if (state.size() != 6)
        throw std::runtime_error("state must have 6 elements");
    if (n_lines < 1) throw std::runtime_error("n_lines must be >= 1");
    lanfear::OrbitState s;
    for (int j = 0; j < 6; ++j) s[j] = state.data()[j];
    std::array<double, 3> fund, diff;
    std::vector<lanfear::SpectralLine> lines, planar;
    const lanfear::OrbitSummary summary = lanfear::analyse_orbit(
        self, s, n_periods, n_samples, abs_tol, rel_tol, pattern_speed, n_lines,
        fund, lines, diff, planar, max_body_period_factor);
    py::array_t<double> summ(static_cast<py::ssize_t>(lanfear::kSummaryCols));
    lanfear::write_summary(summary, summ.mutable_data());
    py::array_t<double> fundamental(3);
    for (int a = 0; a < 3; ++a) fundamental.mutable_data()[a] = fund[a];
    py::array_t<double> diffusion(3);
    for (int a = 0; a < 3; ++a) diffusion.mutable_data()[a] = diff[a];
    py::array_t<double> larr({static_cast<py::ssize_t>(3),
                             static_cast<py::ssize_t>(n_lines),
                             static_cast<py::ssize_t>(2)});
    double* lp = larr.mutable_data();
    for (std::size_t k = 0; k < lines.size(); ++k) {
        lp[2 * k] = lines[k].frequency;
        lp[2 * k + 1] = lines[k].amplitude;
    }
    py::array_t<double> parr({static_cast<py::ssize_t>(3),
                             static_cast<py::ssize_t>(n_lines),
                             static_cast<py::ssize_t>(2)});
    double* pp = parr.mutable_data();
    for (std::size_t k = 0; k < planar.size(); ++k) {
        pp[2 * k] = planar[k].frequency;
        pp[2 * k + 1] = planar[k].amplitude;
    }
    return py::make_tuple(summ, fundamental, larr, diffusion, parr);
}

// Register the shared orbit/analysis API onto any potential class.
template <class Pot>
void register_orbit_api(py::class_<Pot>& cls) {
    cls.def("potential",
            [](const Pot& s, double x, double y, double z) {
                return s.potential(x, y, z);
            },
            py::arg("x"), py::arg("y"), py::arg("z"),
            "Potential at a single Cartesian point (HO units).")
        .def("acceleration",
             [](const Pot& s, double x, double y, double z) {
                 const auto a = s.acceleration(x, y, z);
                 return std::array<double, 3>{a[0], a[1], a[2]};
             },
             py::arg("x"), py::arg("y"), py::arg("z"),
             "Acceleration at a single Cartesian point (HO units).")
        .def("potential_batch", &potential_batch<Pot>, py::arg("points"),
             "Potential at points (N,3) -> (N,).")
        .def("acceleration_batch", &acceleration_batch<Pot>, py::arg("points"),
             "Acceleration at points (N,3) -> (N,3).")
        .def("integrate_batch", &integrate_batch_py<Pot>, py::arg("states"),
             py::arg("n_periods") = 50, py::arg("n_samples") = 8192,
             py::arg("abs_tol") = 1e-10, py::arg("rel_tol") = 1e-9,
             py::arg("progress") = false,
             py::arg("pattern_speed") = lanfear::Vec3{0.0, 0.0, 0.0},
             py::arg("max_body_period_factor") = lanfear::kMaxBodyPeriodFactor,
             "Integrate a batch of inertial states (N,6) -> summaries "
             "(N, len(summary_columns)). OpenMP over orbits, GIL released. "
             "pattern_speed (3,) is the figure's angular velocity in HO units "
             "(zero: static potential); the summaries are then measured in "
             "the co-rotating frame. For a rotating figure each window is "
             "lengthened (by a power of two, at most max_body_period_factor; "
             "1 disables) to span n_periods body-frame periods, with "
             "n_samples scaled alike; see the body_period and t_total columns. "
             "Set progress=True to print '<X>% of particles integrated' every "
             "10% of orbits.")
        .def("integrate_orbit", &integrate_orbit_py<Pot>, py::arg("state"),
             py::arg("n_periods") = 50, py::arg("n_samples") = 8192,
             py::arg("abs_tol") = 1e-10, py::arg("rel_tol") = 1e-9,
             py::arg("return_trajectory") = false,
             py::arg("pattern_speed") = lanfear::Vec3{0.0, 0.0, 0.0},
             py::arg("max_body_period_factor") = lanfear::kMaxBodyPeriodFactor,
             "Integrate one orbit; returns (summary, trajectory|None). The "
             "trajectory is in the co-rotating frame of a figure rotating at "
             "pattern_speed (HO units; the inertial frame if zero).")
        .def("analyse_batch", &analyse_batch_py<Pot>, py::arg("states"),
             py::arg("n_periods") = 50, py::arg("n_samples") = 8192,
             py::arg("abs_tol") = 1e-10, py::arg("rel_tol") = 1e-9,
             py::arg("n_lines") = 4, py::arg("progress") = false,
             py::arg("pattern_speed") = lanfear::Vec3{0.0, 0.0, 0.0},
             py::arg("max_body_period_factor") = lanfear::kMaxBodyPeriodFactor,
             "Integrate + frequency-analyse a batch (N,6). Returns "
             "(summary (N,kCols), "
             "fundamentals (N,3), lines (N,3,n_lines,2), "
             "diffusion (N,3) = Laskar |dw|/|w| between the two integration "
             "halves per axis, planar_lines (N,3,n_lines,2) = signed (freq, amp) "
             "lines of the planar signals y+iz, z+ix, x+iy about x, y, z), "
             "all measured in the co-rotating frame of a "
             "figure rotating at pattern_speed (HO units; zero if static). "
             "Set progress=True to print '<X>% of particles integrated' every "
             "10% of orbits.")
        .def("analyse_orbit", &analyse_orbit_py<Pot>, py::arg("state"),
             py::arg("n_periods") = 50, py::arg("n_samples") = 8192,
             py::arg("abs_tol") = 1e-10, py::arg("rel_tol") = 1e-9,
             py::arg("n_lines") = 4,
             py::arg("pattern_speed") = lanfear::Vec3{0.0, 0.0, 0.0},
             py::arg("max_body_period_factor") = lanfear::kMaxBodyPeriodFactor,
             "Integrate + frequency-analyse one orbit -> "
             "(summary (kCols,), fundamentals (3,), lines (3,n_lines,2), "
             "diffusion (3,), planar_lines (3,n_lines,2)), in the co-rotating "
             "frame of pattern_speed.")
        .def_property_readonly("num_black_holes", &Pot::num_black_holes)
        .def("add_black_hole", &Pot::add_black_hole, py::arg("mass"),
             py::arg("x"), py::arg("y"), py::arg("z"), py::arg("softening"),
             "Add a softened point mass at an arbitrary position (HO units).");
}

// --- MiyamotoNagaiBasisPotential construction / SCF sum -----------------------------------

MiyamotoNagaiBasisPotential make_disc(CArray a, CArray b) {
    return MiyamotoNagaiBasisPotential(
        std::vector<double>(a.data(), a.data() + a.size()),
        std::vector<double>(b.data(), b.data() + b.size()));
}

py::array_t<double> disc_scf_sum(const MiyamotoNagaiBasisPotential& self, CArray pos,
                                 CArray mass) {
    if (pos.ndim() != 2 || pos.shape(1) != 3)
        throw std::runtime_error("pos must have shape (N, 3)");
    if (mass.ndim() != 1 || mass.shape(0) != pos.shape(0))
        throw std::runtime_error("mass must have shape (N,) matching pos");
    const std::size_t n = static_cast<std::size_t>(pos.shape(0));
    std::vector<double> x(n), y(n), z(n), m(n);
    auto p = pos.unchecked<2>();
    auto mm = mass.unchecked<1>();
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = p(i, 0); y[i] = p(i, 1); z[i] = p(i, 2); m[i] = mm(i);
    }
    std::vector<double> b;
    {
        py::gil_scoped_release release;
        b = self.scf_sum(x, y, z, m);
    }
    return py::cast(b);
}

// --- AzimuthalHarmonicPotential tables / pickling -----------------------------

int harmonic_kind(const std::string& kind) {
    if (kind == "cos") return AzimuthalHarmonicPotential::kCos;
    if (kind == "sin") return AzimuthalHarmonicPotential::kSin;
    throw std::runtime_error("kind must be 'cos' or 'sin'");
}

std::vector<double> node_table(const AzimuthalHarmonicPotential& self, CArray a,
                               const char* name) {
    if (a.ndim() != 2 || a.shape(0) != self.n_radial() ||
        a.shape(1) != self.n_vertical())
        throw std::runtime_error(std::string(name) +
                                 " must have shape (n_radial, n_vertical)");
    return std::vector<double>(a.data(), a.data() + a.size());
}

void azimuthal_set_harmonic(AzimuthalHarmonicPotential& self, int m,
                            const std::string& kind, CArray value, CArray d_R,
                            CArray d_z, CArray d_Rz) {
    self.set_harmonic(m, harmonic_kind(kind), node_table(self, value, "value"),
                      node_table(self, d_R, "d_R"), node_table(self, d_z, "d_z"),
                      node_table(self, d_Rz, "d_Rz"));
}

void azimuthal_fit(AzimuthalHarmonicPotential& self, CArray pos, CArray mass,
                   CArray softening, py::list terms, bool progress) {
    if (pos.ndim() != 2 || pos.shape(1) != 3)
        throw std::runtime_error("pos must have shape (N, 3)");
    const py::ssize_t n = pos.shape(0);
    if (mass.ndim() != 1 || mass.shape(0) != n)
        throw std::runtime_error("mass must have shape (N,) matching pos");
    if (softening.ndim() != 1 || softening.shape(0) != n)
        throw std::runtime_error("softening must have shape (N,) matching pos");
    std::vector<double> x(n), y(n), z(n);
    auto p = pos.unchecked<2>();
    for (py::ssize_t i = 0; i < n; ++i) {
        x[i] = p(i, 0); y[i] = p(i, 1); z[i] = p(i, 2);
    }
    std::vector<double> m(mass.data(), mass.data() + n);
    std::vector<double> eps(softening.data(), softening.data() + n);
    std::vector<std::pair<int, int>> term_list;
    for (auto item : terms) {
        auto t = item.cast<py::tuple>();
        term_list.push_back({t[0].cast<int>(), harmonic_kind(t[1].cast<std::string>())});
    }
    py::gil_scoped_release release;
    self.fit_from_particles(x, y, z, m, eps, term_list, progress);
}

py::tuple azimuthal_getstate(const AzimuthalHarmonicPotential& p) {
    py::list terms;
    for (int m = 0; m <= p.m_max(); ++m)
        for (int kind : {AzimuthalHarmonicPotential::kCos,
                         AzimuthalHarmonicPotential::kSin})
            if (p.is_active(m, kind))
                terms.append(py::make_tuple(m, kind, py::cast(p.term_table(m, kind)),
                                            py::cast(p.multipole_coefficients(m, kind))));
    py::list bhs;
    for (const auto& bh : p.black_holes())
        bhs.append(py::make_tuple(bh.mass, bh.pos[0], bh.pos[1], bh.pos[2],
                                  bh.softening));
    return py::make_tuple(p.m_max(), p.n_radial(), p.n_vertical(),
                          p.radial_scale(), p.vertical_scale(), p.radial_extent(),
                          p.vertical_extent(), p.reflection_z(),
                          p.multipole_l_max(), p.blend_cells(), terms, bhs);
}

AzimuthalHarmonicPotential azimuthal_setstate(py::tuple t) {
    if (t.size() != 12)
        throw std::runtime_error("invalid AzimuthalHarmonicPotential state");
    AzimuthalHarmonicPotential pot(
        t[0].cast<int>(), t[1].cast<int>(), t[2].cast<int>(), t[3].cast<double>(),
        t[4].cast<double>(), t[5].cast<double>(), t[6].cast<double>(),
        t[7].cast<bool>(), t[8].cast<int>(), t[9].cast<int>());
    for (auto item : t[10].cast<py::list>()) {
        auto term = item.cast<py::tuple>();
        pot.restore_term(term[0].cast<int>(), term[1].cast<int>(),
                         term[2].cast<std::vector<double>>(),
                         term[3].cast<std::vector<double>>());
    }
    for (auto item : t[11].cast<py::list>()) {
        auto bh = item.cast<py::tuple>();
        pot.add_black_hole(bh[0].cast<double>(), bh[1].cast<double>(),
                           bh[2].cast<double>(), bh[3].cast<double>(),
                           bh[4].cast<double>());
    }
    return pot;
}

// --- CompositePotential construction / pickling -----------------------------

// A component is described from python as a 5-tuple:
//   (core, coord_scale, phi_weight, acc_weight, label)
// where `core` is a built SCFPotential, MiyamotoNagaiBasisPotential or
// AzimuthalHarmonicPotential.
lanfear::CompositeComponent component_from_tuple(py::tuple t) {
    if (t.size() != 5)
        throw std::runtime_error(
            "component tuple must be (core, coord_scale, phi_weight, "
            "acc_weight, label)");
    py::object core = t[0];
    const double coord_scale = t[1].cast<double>();
    const double phi_weight = t[2].cast<double>();
    const double acc_weight = t[3].cast<double>();
    const std::string label = t[4].cast<std::string>();
    // Constructed from the cast value, as the variant has no default state.
    if (py::isinstance<SCFPotential>(core)) {
        return lanfear::CompositeComponent{
            lanfear::PotentialVariant(core.cast<SCFPotential>()), coord_scale,
            phi_weight, acc_weight, label};
    }
    if (py::isinstance<MiyamotoNagaiBasisPotential>(core)) {
        return lanfear::CompositeComponent{
            lanfear::PotentialVariant(core.cast<MiyamotoNagaiBasisPotential>()), coord_scale,
            phi_weight, acc_weight, label};
    }
    if (py::isinstance<AzimuthalHarmonicPotential>(core)) {
        return lanfear::CompositeComponent{
            lanfear::PotentialVariant(core.cast<AzimuthalHarmonicPotential>()),
            coord_scale, phi_weight, acc_weight, label};
    }
    throw std::runtime_error(
        "component core must be an SCFPotential, MiyamotoNagaiBasisPotential or "
        "AzimuthalHarmonicPotential");
}

CompositePotential make_composite(py::list components) {
    std::vector<lanfear::CompositeComponent> comps;
    comps.reserve(components.size());
    for (auto item : components)
        comps.push_back(component_from_tuple(item.cast<py::tuple>()));
    return CompositePotential(std::move(comps));
}

// --- Ring Green's function (azimuthal-harmonic potential building blocks) ----

// Q_{m-1/2}(1 + delta) and its first two chi-derivatives for each delta.
py::tuple toroidal_q_batch(CArray delta, int m_max) {
    if (delta.ndim() != 1) throw std::runtime_error("delta must have shape (N,)");
    if (m_max < 0) throw std::runtime_error("m_max must be >= 0");
    const py::ssize_t n = delta.shape(0);
    const py::ssize_t width = m_max + 1;
    py::array_t<double> q({n, width}), dq({n, width}), d2q({n, width});
    const double* d = delta.data();
    double* qp = q.mutable_data();
    double* dqp = dq.mutable_data();
    double* d2qp = d2q.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static)
        for (py::ssize_t i = 0; i < n; ++i)
            lanfear::toroidal_q(d[i], m_max, qp + i * width, dqp + i * width,
                                d2qp + i * width);
    }
    return py::make_tuple(q, dq, d2q);
}

// Ring kernel g_m = Q_{m-1/2}(chi)/sqrt(R R_s) and its R, z, R-z derivatives
// for each (R, z, R_s, z_s) quadruple.
py::tuple ring_kernel_batch(CArray R, CArray z, CArray R_source, CArray z_source,
                            double softening, int m_max) {
    if (R.ndim() != 1 || z.ndim() != 1 || R_source.ndim() != 1 ||
        z_source.ndim() != 1)
        throw std::runtime_error("R, z, R_source, z_source must be 1-D");
    const py::ssize_t n = R.shape(0);
    if (z.shape(0) != n || R_source.shape(0) != n || z_source.shape(0) != n)
        throw std::runtime_error("R, z, R_source, z_source must have equal length");
    if (m_max < 0) throw std::runtime_error("m_max must be >= 0");
    const py::ssize_t width = m_max + 1;
    py::array_t<double> g({n, width}), g_R({n, width}), g_z({n, width}),
        g_Rz({n, width});
    const double *Rp = R.data(), *zp = z.data(), *Rsp = R_source.data(),
                 *zsp = z_source.data();
    double *gp = g.mutable_data(), *gRp = g_R.mutable_data(),
           *gzp = g_z.mutable_data(), *gRzp = g_Rz.mutable_data();
    const double eps2 = softening * softening;
    {
        py::gil_scoped_release release;
        #pragma omp parallel
        {
            std::vector<double> work(3 * static_cast<std::size_t>(width));
            #pragma omp for schedule(static)
            for (py::ssize_t i = 0; i < n; ++i) {
                const py::ssize_t o = i * width;
                lanfear::ring_kernel(Rp[i], zp[i], Rsp[i], zsp[i], eps2, m_max,
                                     gp + o, gRp + o, gzp + o, gRzp + o,
                                     work.data(), work.data() + width,
                                     work.data() + 2 * width);
            }
        }
    }
    return py::make_tuple(g, g_R, g_z, g_Rz);
}

// Direct-summation (softened point-mass) potential of (source_pos, source_mass)
// evaluated at `points`, OpenMP-parallel over the points. The softening is one
// length for every source, or one per source.
py::array_t<double> direct_potential_batch(CArray points, CArray source_pos,
                                           CArray source_mass,
                                           CArray softening) {
    if (points.ndim() != 2 || points.shape(1) != 3)
        throw std::runtime_error("points must have shape (N, 3)");
    if (source_pos.ndim() != 2 || source_pos.shape(1) != 3)
        throw std::runtime_error("source_pos must have shape (M, 3)");
    if (source_mass.ndim() != 1 || source_mass.shape(0) != source_pos.shape(0))
        throw std::runtime_error(
            "source_mass must have shape (M,) matching source_pos");

    const std::size_t m = static_cast<std::size_t>(source_pos.shape(0));
    // A scalar (or length-1 array) softening applies to every source;
    // otherwise one softening per source.
    const bool uniform = softening.ndim() == 0 ||
                         (softening.ndim() == 1 && softening.shape(0) == 1);
    if (!uniform && (softening.ndim() != 1 ||
                     static_cast<std::size_t>(softening.shape(0)) != m))
        throw std::runtime_error(
            "softening must be a scalar or have shape (M,) matching source_pos");
    const double* eps = softening.data();

    std::vector<double> sx(m), sy(m), sz(m), sm(m), se(m);
    auto sp = source_pos.unchecked<2>();
    auto smass = source_mass.unchecked<1>();
    for (std::size_t k = 0; k < m; ++k) {
        sx[k] = sp(k, 0); sy[k] = sp(k, 1); sz[k] = sp(k, 2); sm[k] = smass(k);
        se[k] = uniform ? eps[0] : eps[k];
    }

    const py::ssize_t n = points.shape(0);
    auto p = points.unchecked<2>();
    py::array_t<double> out(n);
    auto o = out.mutable_unchecked<1>();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(dynamic, 256)
        for (py::ssize_t i = 0; i < n; ++i)
            o(i) = lanfear::direct_potential(p(i, 0), p(i, 1), p(i, 2),
                                             sx.data(), sy.data(), sz.data(),
                                             sm.data(), se.data(), m);
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() =
        "lanfear C++ core: SCF potentials (Hernquist-Ostriker spheroidal and "
        "Miyamoto-Nagai disc bases) with softened black holes, orbit "
        "integration and frequency analysis.";

    // --- SCFPotential (spheroidal HO basis) ---
    py::class_<SCFPotential> scf(m, "SCFPotential");
    scf.def(py::init(&make_scf), py::arg("n_max"), py::arg("l_max"),
            py::arg("pos"), py::arg("mass"),
            "Build the HO/SCF expansion from field particles (BH removed). "
            "pos (N,3) and mass (N,) in HO units.")
        .def_property_readonly("n_max", &SCFPotential::n_max)
        .def_property_readonly("l_max", &SCFPotential::l_max)
        .def(py::pickle(
            [](const SCFPotential& p) {
                py::list bhs;
                for (const auto& bh : p.black_holes())
                    bhs.append(py::make_tuple(bh.mass, bh.pos[0], bh.pos[1],
                                              bh.pos[2], bh.softening));
                return py::make_tuple(p.n_max(), p.l_max(),
                                      py::cast(p.coefficients_cos()),
                                      py::cast(p.coefficients_sin()), bhs);
            },
            [](py::tuple t) {
                if (t.size() != 5)
                    throw std::runtime_error("invalid SCFPotential state");
                auto pot = SCFPotential(t[0].cast<int>(), t[1].cast<int>(),
                                        t[2].cast<std::vector<double>>(),
                                        t[3].cast<std::vector<double>>());
                for (auto item : t[4].cast<py::list>()) {
                    auto bh = item.cast<py::tuple>();
                    pot.add_black_hole(bh[0].cast<double>(), bh[1].cast<double>(),
                                       bh[2].cast<double>(), bh[3].cast<double>(),
                                       bh[4].cast<double>());
                }
                return pot;
            }));
    register_orbit_api(scf);

    // --- MiyamotoNagaiBasisPotential (Miyamoto-Nagai disc basis) ---
    py::class_<MiyamotoNagaiBasisPotential> disc(m, "MiyamotoNagaiBasisPotential");
    disc.def(py::init(&make_disc), py::arg("a"), py::arg("b"),
             "Disc basis with Miyamoto-Nagai scales a[i] (radial) and b[i] "
             "(thickness). Coefficients are set after solving the Galerkin "
             "system (see the python MiyamotoNagaiBasisPotential wrapper).")
        .def("scf_sum", &disc_scf_sum, py::arg("pos"), py::arg("mass"),
             "SCF particle sum b_a = sum_k m_k Phi_a(x_k) -> (M,).")
        .def("set_coefficients",
             [](MiyamotoNagaiBasisPotential& s, std::vector<double> c) {
                 s.set_coefficients(std::move(c));
             },
             py::arg("coefficients"))
        .def_property_readonly("coefficients", &MiyamotoNagaiBasisPotential::coefficients)
        .def_property_readonly("basis_a", &MiyamotoNagaiBasisPotential::basis_a)
        .def_property_readonly("basis_b", &MiyamotoNagaiBasisPotential::basis_b)
        .def_property_readonly("size", &MiyamotoNagaiBasisPotential::size)
        .def(py::pickle(
            [](const MiyamotoNagaiBasisPotential& p) {
                py::list bhs;
                for (const auto& bh : p.black_holes())
                    bhs.append(py::make_tuple(bh.mass, bh.pos[0], bh.pos[1],
                                              bh.pos[2], bh.softening));
                return py::make_tuple(py::cast(p.basis_a()), py::cast(p.basis_b()),
                                      py::cast(p.coefficients()), bhs);
            },
            [](py::tuple t) {
                if (t.size() != 4)
                    throw std::runtime_error("invalid MiyamotoNagaiBasisPotential state");
                auto pot = MiyamotoNagaiBasisPotential(t[0].cast<std::vector<double>>(),
                                         t[1].cast<std::vector<double>>());
                pot.set_coefficients(t[2].cast<std::vector<double>>());
                for (auto item : t[3].cast<py::list>()) {
                    auto bh = item.cast<py::tuple>();
                    pot.add_black_hole(bh[0].cast<double>(), bh[1].cast<double>(),
                                       bh[2].cast<double>(), bh[3].cast<double>(),
                                       bh[4].cast<double>());
                }
                return pot;
            }));
    register_orbit_api(disc);

    // --- AzimuthalHarmonicPotential (Fourier in phi x Hermite tables in R, z) ---
    py::class_<AzimuthalHarmonicPotential> azimuthal(m, "AzimuthalHarmonicPotential");
    azimuthal
        .def(py::init<int, int, int, double, double, double, double, bool, int,
                      int>(),
             py::arg("m_max"), py::arg("n_radial"), py::arg("n_vertical"),
             py::arg("radial_scale"), py::arg("vertical_scale"),
             py::arg("radial_extent"), py::arg("vertical_extent"),
             py::arg("reflection_z"), py::arg("multipole_l_max"),
             py::arg("blend_cells") = 2,
             "Empty azimuthal-harmonic potential on a grid uniform in "
             "asinh(R/radial_scale) over [0, radial_extent] and asinh(z/"
             "vertical_scale) over [-vertical_extent, vertical_extent] ([0, "
             "vertical_extent] if reflection_z). Fill it with set_harmonic.")
        .def("set_harmonic", &azimuthal_set_harmonic, py::arg("m"),
             py::arg("kind"), py::arg("value"), py::arg("d_R"), py::arg("d_z"),
             py::arg("d_Rz"),
             "Set the cos or sin term of order m from node data, each "
             "(n_radial, n_vertical) at radial_nodes x vertical_nodes: the value "
             "and its d/dR, d/dz and d2/dR dz. Enforces the axis (and mid-plane) "
             "conditions and fits the exterior multipole.")
        .def("fit_from_particles", &azimuthal_fit, py::arg("pos"), py::arg("mass"),
             py::arg("softening"), py::arg("terms"), py::arg("progress") = false,
             "Fill the listed terms [(m, 'cos'|'sin'), ...] from softened point "
             "masses: pos (N,3), mass (N,), per-particle Plummer softening (N,), "
             "G = 1. Sums the ring Green's function over particles at every node "
             "(OpenMP over nodes, GIL released). With reflection_z each particle "
             "also counts as its z-mirror at half weight. progress=True prints "
             "'<X>% of grid nodes fitted' every 10% of nodes.")
        .def_property_readonly("radial_nodes",
                               &AzimuthalHarmonicPotential::radial_nodes)
        .def_property_readonly("vertical_nodes",
                               &AzimuthalHarmonicPotential::vertical_nodes)
        .def_property_readonly("m_max", &AzimuthalHarmonicPotential::m_max)
        .def_property_readonly("n_radial", &AzimuthalHarmonicPotential::n_radial)
        .def_property_readonly("n_vertical",
                               &AzimuthalHarmonicPotential::n_vertical)
        .def_property_readonly("radial_scale",
                               &AzimuthalHarmonicPotential::radial_scale)
        .def_property_readonly("vertical_scale",
                               &AzimuthalHarmonicPotential::vertical_scale)
        .def_property_readonly("radial_extent",
                               &AzimuthalHarmonicPotential::radial_extent)
        .def_property_readonly("vertical_extent",
                               &AzimuthalHarmonicPotential::vertical_extent)
        .def_property_readonly("reflection_z",
                               &AzimuthalHarmonicPotential::reflection_z)
        .def_property_readonly("multipole_l_max",
                               &AzimuthalHarmonicPotential::multipole_l_max)
        .def_property_readonly("blend_cells",
                               &AzimuthalHarmonicPotential::blend_cells)
        .def("is_active",
             [](const AzimuthalHarmonicPotential& s, int m, const std::string& kind) {
                 return s.is_active(m, harmonic_kind(kind));
             },
             py::arg("m"), py::arg("kind"))
        .def("multipole_degrees", &AzimuthalHarmonicPotential::multipole_degrees,
             py::arg("m"))
        .def("multipole_coefficients",
             [](const AzimuthalHarmonicPotential& s, int m, const std::string& kind) {
                 return s.multipole_coefficients(m, harmonic_kind(kind));
             },
             py::arg("m"), py::arg("kind"),
             "Exterior multipole coefficients of a term, one per "
             "multipole_degrees(m).")
        .def(py::pickle(&azimuthal_getstate, &azimuthal_setstate));
    register_orbit_api(azimuthal);

    // --- CompositePotential (multi-species linear superposition) ---
    py::class_<CompositePotential> composite(m, "CompositePotential");
    composite
        .def(py::init(&make_composite), py::arg("components"),
             "Build from a list of (core, coord_scale, phi_weight, "
             "acc_weight, label) tuples, one per species component; core is "
             "an already-built SCFPotential, MiyamotoNagaiBasisPotential or "
             "AzimuthalHarmonicPotential. See "
             "lanfear.MultiComponentPotential, which computes the weights.")
        .def_property_readonly("size", &CompositePotential::size)
        .def(py::pickle(
            [](const CompositePotential& p) {
                py::list comps;
                for (const auto& c : p.components()) {
                    py::object core = std::visit(
                        [](const auto& pot) { return py::cast(pot); }, c.pot);
                    comps.append(py::make_tuple(core, c.coord_scale,
                                                c.phi_weight, c.acc_weight,
                                                c.label));
                }
                py::list bhs;
                for (const auto& bh : p.black_holes())
                    bhs.append(py::make_tuple(bh.mass, bh.pos[0], bh.pos[1],
                                              bh.pos[2], bh.softening));
                return py::make_tuple(comps, bhs);
            },
            [](py::tuple t) {
                if (t.size() != 2)
                    throw std::runtime_error("invalid CompositePotential state");
                std::vector<lanfear::CompositeComponent> comps;
                for (auto item : t[0].cast<py::list>())
                    comps.push_back(component_from_tuple(item.cast<py::tuple>()));
                CompositePotential pot(std::move(comps));
                for (auto item : t[1].cast<py::list>()) {
                    auto bh = item.cast<py::tuple>();
                    pot.add_black_hole(bh[0].cast<double>(), bh[1].cast<double>(),
                                       bh[2].cast<double>(), bh[3].cast<double>(),
                                       bh[4].cast<double>());
                }
                return pot;
            }));
    register_orbit_api(composite);

    // Miyamoto-Nagai primitives (unit mass) for building the Gram matrix.
    m.def("mn_potential", &lanfear::mn_potential, py::arg("x"), py::arg("y"),
          py::arg("z"), py::arg("a"), py::arg("b"));
    m.def("mn_density", &lanfear::mn_density, py::arg("R"), py::arg("z"),
          py::arg("a"), py::arg("b"));

    m.def("toroidal_q", &toroidal_q_batch, py::arg("delta"), py::arg("m_max"),
          "Toroidal functions Q_{m-1/2}(1 + delta), m = 0..m_max, for delta (N,) "
          "> 0. Returns (q, dq, d2q), each (N, m_max + 1); dq and d2q are the "
          "first and second derivatives with respect to chi = 1 + delta.");
    m.def("ring_kernel", &ring_kernel_batch, py::arg("R"), py::arg("z"),
          py::arg("R_source"), py::arg("z_source"), py::arg("softening"),
          py::arg("m_max"),
          "Plummer-softened ring kernel g_m = Q_{m-1/2}(chi) / sqrt(R R_source) "
          "for equal-length (N,) arrays. Returns (g, g_R, g_z, g_Rz), each "
          "(N, m_max + 1): the kernel and its derivatives with respect to the "
          "field-point R, z and R-z. 1/sqrt(|x-x'|^2+eps^2) = (1/pi) sum_m eps_m "
          "g_m cos(m dphi), eps_0 = 1, eps_m = 2.");

    m.def("direct_potential_batch", &direct_potential_batch, py::arg("points"),
          py::arg("source_pos"), py::arg("source_mass"), py::arg("softening"),
          "Direct-summation spline-softened point-mass potential of source_pos "
          "(M,3)/source_mass (M,) evaluated at points (N,3); returns (N,). "
          "softening is a scalar applied to every source or an (M,) array, "
          "one softening length per source. OpenMP-parallel over points.");

    m.def("shrinking_sphere_centre", &shrinking_sphere_centre_py,
          py::arg("pos"), py::arg("vel"), py::arg("mass"),
          py::arg("enclose_frac") = 0.80, py::arg("shrink_factor") = 0.93,
          py::arg("stop_frac") = 0.01,
          "Shrinking-sphere centre of (N,3) pos, (N,3) vel, (N,) mass. Returns a "
          "dict with 'position', 'velocity', 'radius', 'n_final', 'n_iterations'.");

    m.def("summary_columns", []() {
        std::vector<std::string> cols;
        for (std::size_t i = 0; i < lanfear::kSummaryCols; ++i)
            cols.emplace_back(lanfear::summary_columns()[i]);
        return cols;
    }, "Column names for the integrate/analyse summary rows.");
}

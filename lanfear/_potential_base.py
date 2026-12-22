"""Shared base of the potential classes (:class:`~lanfear.SCFPotential`,
:class:`~lanfear.MiyamotoNagaiBasisPotential`, :class:`~lanfear.AzimuthalHarmonicPotential`,
:class:`~lanfear.MultiComponentPotential`).

A subclass sets ``self._core`` (the C++ potential), calls
:meth:`_PotentialBase._set_units` with its length and mass units, and sets
``self._field_pos_ho``/``self._field_mass_ho`` (the field particles in HO
units, for validation). Units, black holes, the pattern speed, evaluation,
validation and plotting are handled here.

A potential may rotate rigidly at :attr:`pattern_speed`. :meth:`potential` and
:meth:`acceleration` always describe the figure in its own (body) frame; the
rotation is applied only by the orbit integrator (see :mod:`lanfear.orbits`).
"""

from __future__ import annotations

import time
from typing import Optional, Tuple, Union

import numpy as np
import matplotlib.pyplot as plt

from . import _core
from ._logging import get_logger
from .binary import binary_properties, resolve_binary_treatment
from .particle_system import _as_pattern_speed

logger = get_logger(__name__)


class _PotentialBase:
    """Mixin providing the API shared by every potential class.

    Not instantiated directly; see :class:`~lanfear.SCFPotential`,
    :class:`~lanfear.MiyamotoNagaiBasisPotential` and :class:`~lanfear.MultiComponentPotential`.
    """

    # Gravitational constant in the default Gadget unit system
    # (kpc, 1e10 Msun, km/s): G = 4.30091e-6 kpc (km/s)^2 / Msun * 1e10.
    DEFAULT_G = 43009.1

    # Default absolute and relative tolerances of the adaptive orbit integrator
    # for this kind of potential (see integration_tolerances).
    DEFAULT_ABS_TOL = 1e-10
    DEFAULT_REL_TOL = 1e-9

    # Shape the basis is built for: "spherical" or "cylindrical". Used where an
    # aperture must follow a component's shape (rotation-sense references with
    # geometry="auto"). None for a composite, whose components each have one.
    geometry: Optional[str] = None

    # SCF truncation orders, recorded on the orbit results. Only a single SCF
    # potential has them.
    n_max: Optional[int] = None
    l_max: Optional[int] = None

    def _set_units(self, scale_radius: float, field_mass: float, G: float) -> None:
        """Derive and store the length/mass/velocity/time unit system.

        Parameters
        ----------
        scale_radius : float
            Physical length used as this potential's HO length unit.
        field_mass : float
            Physical mass used as this potential's HO mass unit.
        G : float
            Gravitational constant in the physical unit system.
        """
        self.scale_radius = scale_radius
        self.field_mass = field_mass
        self.G = G
        # Physical G sets the HO velocity/time units (G = M = a = 1):
        #   V = sqrt(G * M / a),  T = a / V.
        self.velocity_unit = np.sqrt(G * field_mass / scale_radius)
        self.time_unit = scale_radius / self.velocity_unit
        self._bh_params: list = []  # each: (mass_ho, np.array([x,y,z]), soft)
        # BinaryProperties of the snapshot's BH pair (physical units), set by
        # _attach_black_holes; None otherwise.
        self.binary = None
        self._pattern_speed = np.zeros(3)  # static until set
        # (3,) 1-sigma uncertainty of the pattern speed; reset when the pattern
        # speed is set.
        self.pattern_speed_sigma: Optional[np.ndarray] = None

    # ------------------------------------------------------ integration
    @property
    def integration_tolerances(self) -> Tuple[float, float]:
        """Default ``(abs_tol, rel_tol)`` of the orbit integrator for this potential.

        Used by :func:`~lanfear.analyse_family` and
        :meth:`~lanfear.ParticleTrajectory.integrate` when no tolerances are
        given. Smooth basis expansions use ``(1e-10, 1e-9)``; potentials
        interpolated from tables need tighter ones for the same energy
        conservation (see :class:`~lanfear.AzimuthalHarmonicPotential`).

        Returns
        -------
        tolerances : tuple of float
            ``(abs_tol, rel_tol)``.
        """
        return (self.DEFAULT_ABS_TOL, self.DEFAULT_REL_TOL)

    # ------------------------------------------------------ figure rotation
    @property
    def pattern_speed(self) -> np.ndarray:
        """Angular velocity at which the figure rotates (physical units).

        Inherited from ``particles.pattern_speed`` by ``from_particles`` (see
        :meth:`lanfear.ParticleSystem.prepare`), together with its uncertainty
        :attr:`pattern_speed_sigma`, and may be reassigned (which clears the
        uncertainty): ``None``
        or ``"none"`` makes the potential static, a number rotates it about z,
        and a (3,) vector sets the full angular velocity (velocity unit /
        length unit, e.g. km/s/kpc). Orbits are integrated in the inertial
        frame in the potential rotating at this rate, and analysed in the
        co-rotating frame (see :func:`lanfear.analyse_family`).

        Returns
        -------
        omega : numpy.ndarray
            (3,) angular velocity; all zero for a static potential.
        """
        return self._pattern_speed.copy()

    @pattern_speed.setter
    def pattern_speed(self, value) -> None:
        """Set the pattern speed (see the getter for the accepted forms).

        Parameters
        ----------
        value : None, str, float or array-like of float
            The new pattern speed.
        """
        self._pattern_speed = _as_pattern_speed(value)
        self.pattern_speed_sigma = None
        if not self.rotating:
            return
        # Black holes are part of the rotating figure, so an off-centre one
        # co-rotates with it rather than following its own orbit.
        for mass_ho, pos_ho, soft in self._bh_params:
            if np.linalg.norm(pos_ho) > max(soft, 1e-6):
                logger.warning(
                    f"Black hole at {np.round(pos_ho * self.scale_radius, 4)} "
                    f"is off-centre and will co-rotate rigidly with the figure "
                    f"at the pattern speed"
                )

    @property
    def pattern_speed_ho(self) -> np.ndarray:
        """The pattern speed in HO units (rad / HO time), for the C++ core.

        Returns
        -------
        omega_ho : numpy.ndarray
            (3,) angular velocity in HO units.
        """
        return self._pattern_speed * self.time_unit

    @property
    def rotating(self) -> bool:
        """Whether the figure rotates (a non-zero :attr:`pattern_speed`).

        Returns
        -------
        rotating : bool
            True if any component of the pattern speed is non-zero.
        """
        return bool(np.any(self._pattern_speed != 0.0))

    @property
    def core(self):
        """The underlying picklable C++ potential (for the orbit drivers).

        Returns
        -------
        core : lanfear._core.SCFPotential, MiyamotoNagaiBasisPotential, AzimuthalHarmonicPotential or CompositePotential
            The wrapped C++ potential object.
        """
        return self._core

    # ---------------------------------------------------------- black holes
    @property
    def n_black_holes(self) -> int:
        """Number of black holes attached to the potential.

        Returns
        -------
        n : int
            The number of softened point masses.
        """
        return self._core.num_black_holes

    def add_black_hole(self, mass, position, softening: float = 1e-3) -> None:
        """Add a softened point mass to the potential.

        Parameters
        ----------
        mass : float
            Black-hole mass in *physical* units.
        position : array-like of float
            (3,) black-hole position in *physical* units.
        softening : float, optional
            Spline (Gadget4) softening length in scale-radius (HO) units.
        """
        pos_ho = np.asarray(position, dtype=np.float64) / self.scale_radius
        mass_ho = mass / self.field_mass
        self._core.add_black_hole(
            mass_ho,
            float(pos_ho[0]),
            float(pos_ho[1]),
            float(pos_ho[2]),
            softening,
        )
        self._bh_params.append((mass_ho, pos_ho, softening))
        logger.debug(
            f"Added black hole: mass_ho={mass_ho:.3g} "
            f"pos_ho={np.round(pos_ho, 4)} softening={softening:.3g}"
        )

    def _attach_black_holes(
        self,
        particles,
        softening: float,
        binary_treatment: str = "auto",
    ) -> None:
        """Attach the snapshot's black holes as softened point masses.

        Called by every ``from_particles`` builder once the field expansion is
        built. The two BHs of the snapshot, or the two central ones if it
        holds more, are first characterised as a binary
        (:func:`lanfear.binary.binary_properties`, stored on :attr:`binary`),
        and ``binary_treatment`` decides whether the pair is attached as one
        combined point mass at its centre of mass or as two separate ones
        (:func:`lanfear.binary.resolve_binary_treatment`). Every BH that is not
        part of a combined pair is attached as its own point mass.

        A combined binary is softened with a spline softening length equal to
        its semimajor axis (its separation, if an unbound pair is forced to
        combine), so its field is exactly Keplerian outside the binary and
        smooth inside it; ``softening`` is not used for it.

        Parameters
        ----------
        particles : ParticleSystem
            The (prepared) system whose BH particles are attached.
        softening : float
            Spline (Gadget4) softening length of each separately attached point
            mass, in this potential's HO length units.
        binary_treatment : {"auto", "point", "separate"}, optional
            How to represent the BH pair (see
            :func:`lanfear.binary.resolve_binary_treatment`). ``"auto"``
            (default) combines a bound binary with semimajor axis below its
            influence radius and keeps a wider pair as two masses.
        """
        bh = particles.black_holes
        self.binary = binary_properties(particles, G=self.G)
        combine = resolve_binary_treatment(self.binary, binary_treatment)
        if bh.n_particles > 2 and self.binary is None and binary_treatment == "point":
            logger.warning(
                f"binary_treatment='point' needs exactly two central BHs; "
                f"attaching all {bh.n_particles} BHs separately"
            )

        if self.binary is not None:
            b = self.binary
            logger.info(
                f"BH binary: a={b.semimajor_axis:.4g}, e={b.eccentricity:.3g}, "
                f"separation={b.separation:.4g}, "
                f"r_infl={b.influence_radius:.4g}"
                + ("" if b.bound else " (unbound pair)")
            )
            # r_peri is measured from the origin, so the binary-interacting
            # flag assumes the binary sits there (prepare(centre="bh_all")).
            offset = float(np.linalg.norm(b.centre_of_mass))
            if b.bound and offset > b.semimajor_axis:
                logger.warning(
                    f"Binary centre of mass is {offset:.4g} from the origin "
                    f"(> a={b.semimajor_axis:.4g}); orbit pericentres are "
                    f"measured from the origin, so recentre on the BHs "
                    f"(prepare(centre='bh_all')) before flagging binary-interacting "
                    f"orbits"
                )

        if combine:
            # Soften the combined mass on the binary's scale (the semimajor
            # axis, or the separation of an unbound pair): the field stays
            # Keplerian outside and bounded inside.
            b = self.binary
            length = b.semimajor_axis if b.bound else b.separation
            binary_softening = length / self.scale_radius
            self.add_black_hole(
                mass=b.total_mass,
                position=b.centre_of_mass,
                softening=binary_softening,
            )
            logger.info(
                "Attached the BH binary as one point mass at its centre of mass "
                f"with softening {length:.4g} "
                f"({'a' if b.bound else 'separation'}; "
                f"binary_treatment='{binary_treatment}')"
            )
            bh = bh.select(np.delete(np.arange(bh.n_particles), b.indices))

        for i in range(bh.n_particles):
            self.add_black_hole(
                mass=float(bh.mass[i]), position=bh.pos[i], softening=softening
            )
        if bh.n_particles:
            logger.info(
                f"Attached {bh.n_particles} separate black hole(s) to the potential"
                + (
                    f" (binary kept as two masses, "
                    f"binary_treatment='{binary_treatment}')"
                    if self.binary is not None and not combine
                    else ""
                )
            )

    def _bh_potential_ho(self, points_ho: np.ndarray) -> np.ndarray:
        """Black-hole-only potential (HO units), for isolating the field.

        Uses the same spline (Gadget4) softening kernel as the C++ core, so
        subtracting it from the full potential leaves exactly the field
        expansion, including within the softening length of a BH.

        Parameters
        ----------
        points_ho : numpy.ndarray
            (N, 3) evaluation points in HO units.

        Returns
        -------
        phi : numpy.ndarray
            (N,) summed softened point-mass potential of the black holes.
        """
        points_ho = np.ascontiguousarray(points_ho, dtype=np.float64)
        out = np.zeros(len(points_ho))
        for mass_ho, pos_ho, soft in self._bh_params:
            out += _core.direct_potential_batch(
                points_ho,
                np.ascontiguousarray(pos_ho, dtype=np.float64).reshape(1, 3),
                np.array([mass_ho], dtype=np.float64),
                soft,
            )
        return out

    # ------------------------------------------------------------- units
    def to_ho_state(self, pos_phys: np.ndarray, vel_phys: np.ndarray) -> np.ndarray:
        """Convert physical positions/velocities to HO integration states.

        Parameters
        ----------
        pos_phys : numpy.ndarray
            (N, 3) positions in physical length units.
        vel_phys : numpy.ndarray
            (N, 3) velocities in physical velocity units (km/s for the default
            Gadget system).

        Returns
        -------
        states : numpy.ndarray
            (N, 6) ``(x, y, z, vx, vy, vz)`` states in HO units, ready for
            ``integrate_batch``/``analyse_batch``.
        """
        pos = np.atleast_2d(np.asarray(pos_phys, dtype=np.float64))
        vel = np.atleast_2d(np.asarray(vel_phys, dtype=np.float64))
        states = np.empty((len(pos), 6))
        states[:, :3] = pos / self.scale_radius
        states[:, 3:] = vel / self.velocity_unit
        return states

    def period_to_physical(self, period_ho: np.ndarray) -> np.ndarray:
        """Convert an HO-unit period/time to physical time units.

        Parameters
        ----------
        period_ho : array-like of float
            Time(s) in HO units.

        Returns
        -------
        period_phys : numpy.ndarray
            The same time(s) in physical units.
        """
        return np.asarray(period_ho) * self.time_unit

    # ---------------------------------------------------------- evaluation
    def potential(self, points: np.ndarray) -> np.ndarray:
        """Evaluate the potential at physical Cartesian points.

        Parameters
        ----------
        points : numpy.ndarray
            (N, 3) points in physical length units.

        Returns
        -------
        phi : numpy.ndarray
            (N,) potential values in HO units.
        """
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64)) / self.scale_radius
        return self._core.potential_batch(pts)

    def acceleration(self, points: np.ndarray) -> np.ndarray:
        """Evaluate the acceleration at physical Cartesian points.

        Parameters
        ----------
        points : numpy.ndarray
            (N, 3) points in physical length units.

        Returns
        -------
        acc : numpy.ndarray
            (N, 3) accelerations in HO units.
        """
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64)) / self.scale_radius
        return self._core.acceleration_batch(pts)

    def _potential_ho(self, points_ho: np.ndarray) -> np.ndarray:
        """Evaluate the potential at points already given in HO units.

        Parameters
        ----------
        points_ho : numpy.ndarray
            (N, 3) points in HO units.

        Returns
        -------
        phi : numpy.ndarray
            (N,) potential values in HO units.
        """
        return self._core.potential_batch(np.ascontiguousarray(points_ho))

    # ---------------------------------------------------------- validation
    def _direct_potential_ho(
        self, points_ho: np.ndarray, softening: Union[float, np.ndarray]
    ) -> np.ndarray:
        """Direct-summation potential of the field particles (HO units).

        This is the "actual" simulation potential the analytic fit is checked
        against. An O(n_points * n_field) brute-force sum, computed in the C++
        core (OpenMP-parallel over evaluation points) rather than in Python --
        see ``_core.direct_potential_batch``.

        Parameters
        ----------
        points_ho : numpy.ndarray
            (N, 3) evaluation points in HO units.
        softening : float or numpy.ndarray
            Spline (Gadget4) softening length (HO units) applied to the direct
            sum: one length for every field particle, or an (N_field,) array
            giving each field particle its own.

        Returns
        -------
        phi : numpy.ndarray
            (N,) direct-summation potential in HO units.
        """
        t0 = time.perf_counter()
        phi = _core.direct_potential_batch(
            np.ascontiguousarray(points_ho, dtype=np.float64),
            self._field_pos_ho,
            self._field_mass_ho,
            np.ascontiguousarray(softening, dtype=np.float64),
        )
        elapsed = time.perf_counter() - t0
        logger.info(f"True potential calculated in {elapsed:.2f} s")
        return phi

    def _default_softening(self, r_reference_ho: float) -> float:
        """Mean interparticle-spacing softening estimate (HO units).

        Used as the default direct-summation softening in :meth:`validate`
        implementations: a local estimate ``r / N(<r)^(1/3)`` at a reference
        radius, which tames Poisson noise without biasing the reference low.

        Parameters
        ----------
        r_reference_ho : float
            Reference radius (HO units) at which to estimate the local
            interparticle spacing.

        Returns
        -------
        softening : float
            The estimated softening length (HO units).
        """
        r_field = np.linalg.norm(self._field_pos_ho, axis=1)
        n_in = max(1, int(np.sum(r_field < r_reference_ho)))
        return float(r_reference_ho / n_in ** (1.0 / 3.0))

    def _validate_points(
        self,
        pts_ho: np.ndarray,
        radii: np.ndarray,
        softening: Union[float, np.ndarray],
        include_bh: bool,
        group_size: Optional[int] = None,
        species: Optional[np.ndarray] = None,
    ):
        """Shared tail of every ``validate()``: evaluate, compare, summarise.

        Subclasses build ``pts_ho`` however suits their geometry (isotropic
        shells for :class:`~lanfear.SCFPotential`, field-particle probes for
        :class:`~lanfear.MiyamotoNagaiBasisPotential` and :class:`~lanfear.MultiComponentPotential`)
        and hand the points to this method, which does the actual fit-vs-direct-sum
        comparison and builds the :class:`~lanfear.ValidationResult`.

        Parameters
        ----------
        pts_ho : numpy.ndarray
            (n_points, 3) evaluation points in HO units (``n_points =
            len(radii) * group_size`` when ``group_size`` is given, else
            ``len(radii)``).
        radii : numpy.ndarray
            Radii reported on the result: one row per shell when
            ``group_size`` is given, otherwise one per point.
        softening : float or numpy.ndarray
            Direct-summation softening (HO units): one length, or one per
            field particle (see :meth:`_direct_potential_ho`).
        include_bh : bool
            If True the analytic side includes the black-hole term.
        group_size : int, optional
            When given, ``pts_ho`` is treated as ``len(radii)`` groups of this
            many points each (e.g. isotropic directions per shell), and the
            reported per-``radii`` error is the median over each group.
            Omit for one point per radius.
        species : numpy.ndarray, optional
            (n_points,) species label of each point, stored on the result so
            :meth:`~lanfear.ValidationResult.for_species` can split it. Only
            for one point per radius (no ``group_size``).

        Returns
        -------
        result : lanfear.ValidationResult
            The per-``radii`` and aggregate relative errors.
        """
        from .scf_potential import ValidationResult

        phi_fit = self._potential_ho(pts_ho)
        if not include_bh and self.n_black_holes > 0:
            phi_fit = phi_fit - self._bh_potential_ho(pts_ho)
        phi_direct = self._direct_potential_ho(pts_ho, softening)

        rel = np.abs(phi_fit - phi_direct) / np.abs(phi_direct)
        if group_size is not None:
            rel_report = np.median(rel.reshape(len(radii), group_size), axis=1)
        else:
            rel_report = rel
        result = ValidationResult(
            radii=radii,
            rel_error=rel_report,
            median=float(np.median(rel)),
            p90=float(np.percentile(rel, 90)),
            worst=float(np.max(rel)),
            species=species,
        )
        logger.info(
            f"Validation vs direct sum: median={100 * result.median:.2f}% "
            f"p90={100 * result.p90:.2f}% worst={100 * result.worst:.2f}%"
        )
        return result

    # ------------------------------------------------------------ plotting
    def plot_potential_plane(
        self,
        centre,
        box_size,
        plane: str = "xy",
        n_grid: int = 150,
        softening: float = 1e-3,
        axes=None,
        cmap: str = "bone",
        residual_cmap: str = "RdBu_r",
    ):
        """Filled-contour plot of the potential in a thin planar slice.

        Evaluates the potential on a regular grid spanning ``box_size`` about
        ``centre``, in the requested coordinate plane, at zero thickness (a
        true 2-D slice with the third coordinate held fixed at ``centre``'s
        component, not a projection or column sum). Produces a 1x2 figure:
        the left panel is the fitted potential (the analytic expansion plus
        any black holes, i.e. what :meth:`potential` returns); the right
        panel is the residual ``fitted - true``, where "true" is the direct-
        summation potential of the field particles plus the same analytic
        black-hole term(s) (see :meth:`validate`).

        Parameters
        ----------
        centre : array-like of float
            (3,) physical-unit centre of the slice.
        box_size : tuple of float
            ``(length_1, length_2)`` physical-unit side lengths of the box
            along the plane's two in-plane axes.
        plane : {"xy", "xz", "yz"}, optional
            Coordinate plane to slice (default ``"xy"``); the third
            coordinate is held fixed at the corresponding component of
            ``centre``.
        n_grid : int, optional
            Number of grid points per side (default 150).
        softening : float, optional
            Spline (Gadget4) softening length (scale-radius/HO units) applied
            to the direct-summation "true" potential (default 1e-3, matching
            the default softening of a separately attached black hole).
        axes : pair of matplotlib.axes.Axes, optional
            The ``(ax_fit, ax_residual)`` axes to draw into. A new 1x2 figure
            is created if omitted.
        cmap : str, optional
            Colormap for the fitted-potential panel.
        residual_cmap : str, optional
            Diverging colormap for the residual panel (centred on zero).

        Returns
        -------
        axes : numpy.ndarray of matplotlib.axes.Axes
            The ``(ax_fit, ax_residual)`` axes drawn on.

        Raises
        ------
        ValueError
            If ``plane`` is not one of ``"xy"``, ``"xz"``, ``"yz"``.
        """
        axis_indices = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}
        if plane not in axis_indices:
            raise ValueError(
                f"plane must be one of {sorted(axis_indices)}, got '{plane}'"
            )
        i, j, k = axis_indices[plane]

        centre = np.asarray(centre, dtype=np.float64)
        length_1, length_2 = box_size
        u = np.linspace(-0.5 * length_1, 0.5 * length_1, n_grid) + centre[i]
        v = np.linspace(-0.5 * length_2, 0.5 * length_2, n_grid) + centre[j]
        grid_u, grid_v = np.meshgrid(u, v)

        points = np.empty((grid_u.size, 3))
        points[:, i] = grid_u.ravel()
        points[:, j] = grid_v.ravel()
        points[:, k] = centre[k]

        phi_fit = self.potential(points).reshape(grid_u.shape)

        points_ho = points / self.scale_radius
        phi_true_ho = self._direct_potential_ho(points_ho, softening)
        if self.n_black_holes:
            phi_true_ho = phi_true_ho + self._bh_potential_ho(points_ho)
        phi_true = phi_true_ho.reshape(grid_u.shape)

        residual = (phi_fit - phi_true) / phi_true

        if axes is None:
            _, axes = plt.subplots(1, 2, figsize=(10, 4))
        ax_fit, ax_res = axes

        cf = ax_fit.contourf(grid_u, grid_v, phi_fit, levels=32, cmap=cmap)
        ax_fit.figure.colorbar(cf, ax=ax_fit, label=r"$\Phi_{\rm fit}$ (HO units)")
        ax_fit.set_title("Fitted potential")

        lim = float(np.max(np.abs(residual))) or 1e-12
        levels_res = np.linspace(-lim, lim, 33)
        rf = ax_res.contourf(
            grid_u, grid_v, residual, levels=levels_res, cmap=residual_cmap
        )
        ax_res.figure.colorbar(
            rf,
            ax=ax_res,
            label=r"$(\Phi_{\rm fit} - \Phi_{\rm true}) / \Phi_{\rm true}$",
        )
        ax_res.set_title("Relative residual")

        xlabel, ylabel = plane[0], plane[1]
        for ax in (ax_fit, ax_res):
            ax.set_xlabel(rf"${xlabel}$")
            ax.set_ylabel(rf"${ylabel}$")
            ax.set_aspect("equal")
            ax.grid(False)
        ax_fit.figure.tight_layout()
        return np.asarray([ax_fit, ax_res], dtype=object)

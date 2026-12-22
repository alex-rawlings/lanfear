"""Azimuthal-harmonic potential for discs, bars and other flattened systems.

Wraps :class:`lanfear._core.AzimuthalHarmonicPotential`: the potential is a
Fourier series in azimuth,

    Phi(R, phi, z) = sum_{m=0}^{m_max} [C_m(R, z) cos(m phi) + S_m(R, z) sin(m phi)],

whose coefficients are bicubic Hermite tables on a grid uniform in
``asinh(R / radial_scale)`` and ``asinh(z / vertical_scale)`` (after Vasiliev
2019, the CylSpline potential of AGAMA). Unlike
:class:`~lanfear.SCFPotential` (spherical basis) and
:class:`~lanfear.MiyamotoNagaiBasisPotential` (axisymmetric), it assumes no
shape: the m = 0 term holds the axisymmetric disc and the even m >= 2 terms a
bar or spiral arms, so a bar inside a disc made of the same particle type is
represented without labelling any particles.

The tables are computed from the field particles directly: at every grid node,
the exact azimuthal harmonics of each particle's Plummer-softened potential
(the ring Green's function, Cohl & Tohline 1999) are summed. By default each
particle is softened adaptively, by the distance to its k-th nearest neighbour,
so dense regions (the bar, the centre) keep their resolution while sparse ones
(the outer disc) are smoothed instead of carrying shot noise into the tables.
Outside the grid each term continues as a fitted exterior multipole. Black
holes are re-attached as softened point masses, as for the other potentials.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np
from scipy.spatial import cKDTree

from . import _core
from ._logging import get_logger
from ._potential_base import _PotentialBase
from .binary import check_binary_treatment
from .particle_system import ParticleSystem

logger = get_logger(__name__)


@dataclass(frozen=True)
class HarmonicSymmetry:
    """Which azimuthal terms, and which half of the z range, a symmetry keeps.

    Parameters
    ----------
    even_only : bool
        Keep only even azimuthal orders m (invariant under a half turn about
        the z-axis, as a bar is).
    cos_only : bool
        Keep only the cos terms (invariant under y -> -y; with ``even_only``,
        a figure aligned with the x-axis).
    reflection_z : bool
        Fit the part even in z (tables over z >= 0 only).
    axisymmetric : bool
        Keep only m = 0.
    """

    even_only: bool = False
    cos_only: bool = False
    reflection_z: bool = False
    axisymmetric: bool = False

    def terms(self, m_max: int) -> list:
        """The (m, kind) terms kept up to ``m_max``."""
        orders = [0] if self.axisymmetric else range(m_max + 1)
        kept = []
        for m in orders:
            if self.even_only and m % 2:
                continue
            kept.append((m, "cos"))
            if m > 0 and not self.cos_only:
                kept.append((m, "sin"))
        return kept


#: The symmetry options of :meth:`AzimuthalHarmonicPotential.from_particles`.
SYMMETRIES = {
    "none": HarmonicSymmetry(),
    "reflection_z": HarmonicSymmetry(reflection_z=True),
    "bisymmetric": HarmonicSymmetry(even_only=True, reflection_z=True),
    "triaxial": HarmonicSymmetry(even_only=True, cos_only=True, reflection_z=True),
    "axisymmetric": HarmonicSymmetry(axisymmetric=True),
}

#: Default number of radial nodes, and of vertical nodes on each side of the
#: mid-plane.
DEFAULT_N_RADIAL = 40
DEFAULT_N_VERTICAL = 40

#: Default multiplier on the neighbour distance for adaptive softening. Larger
#: values bias the potential in dense regions (Plummer softening flattens it
#: there); smaller ones leave shot noise at the nodes. 0.2-0.3 gave the best
#: accuracy on a two-Plummer bar and an exponential disc; 1.0 was several times
#: worse in the centre.
DEFAULT_SOFTENING_FACTOR = 0.25

#: Fraction of the field particles (by spherical radius) that the default grid
#: encloses. An exterior multipole cannot represent mass beyond the grid, so the
#: grid should contain nearly all of it.
DEFAULT_EXTENT_PERCENTILE = 99.9


class AzimuthalHarmonicPotential(_PotentialBase):
    """Azimuthal-harmonic (Fourier x 2D spline) potential plus softened black holes."""

    DEFAULT_G = _PotentialBase.DEFAULT_G
    geometry = "cylindrical"
    # The tables are piecewise cubic: each cell boundary an orbit crosses costs
    # the adaptive integrator a little accuracy, so at the general defaults
    # (1e-10, 1e-9) energy drifts ~100x more than in the SCF (~2e-6 against
    # ~2e-8 over 50 periods). The drift falls in proportion to the tolerance;
    # these values restore SCF-level conservation in about the SCF's run time,
    # since the forces are several times cheaper to evaluate.
    DEFAULT_ABS_TOL = 1e-12
    DEFAULT_REL_TOL = 1e-11

    def __init__(
        self,
        core,
        scale_radius,
        field_mass,
        field_pos_ho,
        field_mass_ho,
        softening_ho,
        symmetry,
        G=DEFAULT_G,
    ):
        """Wrap a built C++ azimuthal-harmonic potential and record its units.

        Most callers should use :meth:`from_particles` rather than constructing
        this directly.

        Parameters
        ----------
        core : lanfear._core.AzimuthalHarmonicPotential
            The built C++ potential (tables already set).
        scale_radius : float
            Physical length used as the HO length unit.
        field_mass : float
            Total physical mass of the field particles; the HO mass unit.
        field_pos_ho : numpy.ndarray
            (N, 3) field-particle positions in HO units (kept for validation).
        field_mass_ho : numpy.ndarray
            (N,) field-particle masses in HO units (kept for validation).
        softening_ho : numpy.ndarray
            (N_fit,) Plummer softening of each particle used in the fit, HO units.
        symmetry : str
            Name of the symmetry the tables were fitted with (a key of
            :data:`SYMMETRIES`).
        G : float, optional
            Gravitational constant in the physical unit system (default Gadget).
        """
        self._core = core
        self._set_units(scale_radius, field_mass, G)
        self._field_pos_ho = field_pos_ho
        self._field_mass_ho = field_mass_ho
        self._softening_ho = softening_ho
        self.symmetry = symmetry

    # --------------------------------------------------------- properties
    @property
    def m_max(self) -> int:
        """Highest azimuthal order of the expansion."""
        return self._core.m_max

    @property
    def grid(self) -> dict:
        """Grid geometry in physical units: node counts, scales and extents."""
        a = self.scale_radius
        return {
            "n_radial": self._core.n_radial,
            "n_vertical": self._core.n_vertical,
            "radial_scale": self._core.radial_scale * a,
            "vertical_scale": self._core.vertical_scale * a,
            "radial_extent": self._core.radial_extent * a,
            "vertical_extent": self._core.vertical_extent * a,
            "reflection_z": self._core.reflection_z,
            "multipole_l_max": self._core.multipole_l_max,
        }

    # ------------------------------------------------------------ defaults
    @staticmethod
    def default_grid(pos_ho: np.ndarray) -> dict:
        """Grid scales and extents from the particle distribution (HO units).

        * ``radial_scale``: a quarter of the median cylindrical radius, so
          nodes are linearly spaced across the bar and centre and
          logarithmically beyond;
        * ``vertical_scale``: the median ``|z|``, about the disc's scale
          height;
        * ``radial_extent`` and ``vertical_extent``: both the
          :data:`DEFAULT_EXTENT_PERCENTILE` percentile of the spherical radius.
          The grid is as tall as it is wide so that its boundary surrounds the
          mass on every side, which the exterior multipole beyond it needs;
          the asinh spacing keeps the nodes concentrated near the mid-plane.

        Parameters
        ----------
        pos_ho : numpy.ndarray
            (N, 3) positions in HO units.

        Returns
        -------
        grid : dict
            ``radial_scale``, ``vertical_scale``, ``radial_extent`` and
            ``vertical_extent`` in HO units.
        """
        R = np.hypot(pos_ho[:, 0], pos_ho[:, 1])
        abs_z = np.abs(pos_ho[:, 2])
        r = np.linalg.norm(pos_ho, axis=1)
        extent = float(np.percentile(r, DEFAULT_EXTENT_PERCENTILE))
        radial_scale = max(0.25 * float(np.median(R)), 1e-3 * extent)
        vertical_scale = max(float(np.median(abs_z)), 1e-4 * extent)
        return {
            "radial_scale": radial_scale,
            "vertical_scale": vertical_scale,
            "radial_extent": extent,
            "vertical_extent": extent,
        }

    @staticmethod
    def adaptive_softening(
        pos: np.ndarray,
        n_neighbours: int = 32,
        softening_factor: float = DEFAULT_SOFTENING_FACTOR,
        min_softening: float = 0.0,
        max_softening: float = np.inf,
    ) -> np.ndarray:
        """Per-particle softening from the distance to the k-th nearest neighbour.

        ``eps_k = softening_factor * d_k(n_neighbours)``, clipped to
        ``[min_softening, max_softening]``. Neighbours come from a k-d tree.

        Parameters
        ----------
        pos : numpy.ndarray
            (N, 3) positions.
        n_neighbours : int, optional
            Which neighbour sets the local length (the particle itself is not
            counted).
        softening_factor : float, optional
            Multiplier on the neighbour distance.
        min_softening, max_softening : float, optional
            Clipping limits, in the units of ``pos``.

        Returns
        -------
        softening : numpy.ndarray
            (N,) softening lengths, in the units of ``pos``.
        """
        n = len(pos)
        k = min(n_neighbours, n - 1)
        if k < 1:
            raise ValueError("adaptive softening needs at least two particles")
        distance, _ = cKDTree(pos).query(pos, k=k + 1)  # column 0 is the particle
        return np.clip(softening_factor * distance[:, k], min_softening, max_softening)

    # ------------------------------------------------------------- builder
    @classmethod
    def from_particles(
        cls,
        particles: ParticleSystem,
        m_max: int = 6,
        symmetry: str = "none",
        n_radial: int = DEFAULT_N_RADIAL,
        n_vertical: Optional[int] = None,
        radial_scale: Optional[float] = None,
        vertical_scale: Optional[float] = None,
        radial_extent: Optional[float] = None,
        vertical_extent: Optional[float] = None,
        softening: Union[str, float] = "adaptive",
        n_neighbours: int = 32,
        softening_factor: float = DEFAULT_SOFTENING_FACTOR,
        min_softening: Optional[float] = None,
        max_softening: Optional[float] = None,
        multipole_l_max: Optional[int] = None,
        subsample: Optional[int] = None,
        seed: int = 0,
        progress: bool = True,
        bh_softening: float = 1e-3,
        G: float = DEFAULT_G,
        binary_treatment: str = "auto",
    ) -> "AzimuthalHarmonicPotential":
        """Build the azimuthal-harmonic potential from a prepared ParticleSystem.

        Parameters
        ----------
        particles : ParticleSystem
            A system that has already been :meth:`~ParticleSystem.prepare`\\ d
            (recentred, aligned, scale radius and pattern speed estimated). Its
            :attr:`~ParticleSystem.pattern_speed` is inherited as the
            potential's :attr:`pattern_speed`. For a bar, ``prepare`` aligns
            its long axis with x, which the ``"triaxial"`` symmetry assumes.
        m_max : int, optional
            Highest azimuthal order.
        symmetry : str, optional
            One of :data:`SYMMETRIES`:

            * ``"none"`` (default): every order, cos and sin, both signs of z;
            * ``"reflection_z"``: every order, the part even in z;
            * ``"bisymmetric"``: even orders, even in z -- recommended for a
              barred disc (sin terms kept for spirals and bar twists);
            * ``"triaxial"``: even orders, cos terms only, even in z -- an
              idealised bar aligned with x;
            * ``"axisymmetric"``: m = 0 only, both signs of z.

            Dropping terms symmetrises the fit (e.g. even m = the average of the
            particles and their half-turn images), which also halves its shot
            noise. Nothing is chosen for you.
        n_radial : int, optional
            Number of radial nodes.
        n_vertical : int, optional
            Number of vertical nodes. Defaults to :data:`DEFAULT_N_VERTICAL`
            over z >= 0 when the symmetry is even in z, otherwise
            ``2 * DEFAULT_N_VERTICAL - 1`` over both signs of z (so that the
            mid-plane is a node).
        radial_scale, vertical_scale : float, optional
            asinh scale lengths of the grid (physical units); nodes are linearly
            spaced inside them and logarithmically beyond. Default from
            :meth:`default_grid`.
        radial_extent, vertical_extent : float, optional
            Grid edges in R and ``|z|`` (physical units). Default from
            :meth:`default_grid`: both enclose
            :data:`DEFAULT_EXTENT_PERCENTILE` % of the field particles.
        softening : {"adaptive"} or float, optional
            ``"adaptive"`` (default) softens each particle by its
            ``n_neighbours``-th neighbour distance times ``softening_factor``,
            clipped to ``[min_softening, max_softening]``. A float gives every
            particle that Plummer softening (physical units). In tests the
            adaptive default and a well-chosen fixed softening were comparable
            (each up to ~2x better, depending on the model and grid); the
            adaptive one needs no choice of scale, which differs from model to
            model.
        n_neighbours : int, optional
            Neighbour rank for adaptive softening.
        softening_factor : float, optional
            Multiplier on the neighbour distance for adaptive softening (default
            :data:`DEFAULT_SOFTENING_FACTOR`).
        min_softening : float, optional
            Lower limit of the adaptive softening (physical units). Default: half
            the finest node spacing, below which the grid cannot follow the
            field anyway.
        max_softening : float, optional
            Upper limit of the adaptive softening (physical units). Default: half
            the vertical scale, so that sparse outer parts of a thin disc are
            not puffed up.
        multipole_l_max : int, optional
            Highest degree of the exterior multipole beyond the grid. Default
            ``max(8, m_max)``.
        subsample : int, optional
            Fit to a random subset of this many field particles, with masses
            scaled up to conserve the total (the cost is proportional to the
            particle count). Validation still uses every particle.
        seed : int, optional
            Seed of the subsample.
        progress : bool, optional
            Print ``<X>% of grid nodes fitted`` every 10% of nodes.
        bh_softening : float, optional
            Spline (Gadget4) softening length for each separately attached
            black hole, in scale-radius units. A combined SMBH binary (see
            ``binary_treatment``) is softened with its semimajor axis instead.
        G : float, optional
            Gravitational constant in the physical unit system (default Gadget).
        binary_treatment : {"auto", "point", "separate"}, optional
            How to represent the snapshot's BH pair; see
            :meth:`lanfear.MiyamotoNagaiBasisPotential.from_particles`.

        Returns
        -------
        potential : AzimuthalHarmonicPotential
            The fitted potential with any black holes re-attached.
        """
        check_binary_treatment(binary_treatment)
        if symmetry not in SYMMETRIES:
            raise ValueError(
                f"symmetry must be one of {sorted(SYMMETRIES)}, got {symmetry!r}"
            )
        if isinstance(softening, str) and softening != "adaptive":
            raise ValueError(
                f"softening must be 'adaptive' or a length, got {softening!r}"
            )
        sym = SYMMETRIES[symmetry]
        if particles.scale_radius is None:
            particles.estimate_scale_radius()
        a_unit = particles.scale_radius

        field = particles.field
        field_mass = float(np.sum(field.mass))
        pos_ho = field.pos / a_unit
        mass_ho = field.mass / field_mass

        # Particles used in the fit.
        fit_pos, fit_mass = pos_ho, mass_ho
        if subsample is not None and subsample < len(pos_ho):
            rng = np.random.default_rng(seed)
            chosen = rng.choice(len(pos_ho), size=subsample, replace=False)
            fit_pos = pos_ho[chosen]
            fit_mass = mass_ho[chosen] * (1.0 / np.sum(mass_ho[chosen]))

        # Grid.
        grid = cls.default_grid(pos_ho)
        for key, value in (
            ("radial_scale", radial_scale),
            ("vertical_scale", vertical_scale),
            ("radial_extent", radial_extent),
            ("vertical_extent", vertical_extent),
        ):
            if value is not None:
                grid[key] = value / a_unit
        if n_vertical is None:
            n_vertical = (
                DEFAULT_N_VERTICAL if sym.reflection_z else 2 * DEFAULT_N_VERTICAL - 1
            )
        if multipole_l_max is None:
            multipole_l_max = max(8, m_max)
        core = _core.AzimuthalHarmonicPotential(
            m_max,
            n_radial,
            n_vertical,
            grid["radial_scale"],
            grid["vertical_scale"],
            grid["radial_extent"],
            grid["vertical_extent"],
            sym.reflection_z,
            multipole_l_max,
        )

        # Softening.
        if softening == "adaptive":
            node_spacing = min(
                np.diff(core.radial_nodes)[0], np.diff(core.vertical_nodes).min()
            )
            low = (
                0.5 * node_spacing if min_softening is None else min_softening / a_unit
            )
            high = (
                0.5 * grid["vertical_scale"]
                if max_softening is None
                else max_softening / a_unit
            )
            softening_ho = cls.adaptive_softening(
                fit_pos, n_neighbours, softening_factor, low, high
            )
        else:
            softening_ho = np.full(len(fit_pos), float(softening) / a_unit)

        t0 = time.perf_counter()
        core.fit_from_particles(
            np.ascontiguousarray(fit_pos),
            np.ascontiguousarray(fit_mass),
            np.ascontiguousarray(softening_ho),
            sym.terms(m_max),
            progress,
        )
        elapsed = time.perf_counter() - t0
        logger.info(
            f"Built azimuthal-harmonic potential (m_max={m_max}, symmetry={symmetry}, "
            f"{n_radial}x{n_vertical} grid) from {len(fit_pos)} field particles "
            f"in {elapsed:.2f} s"
        )

        pot = cls(
            core, a_unit, field_mass, pos_ho, mass_ho, softening_ho, symmetry, G=G
        )
        logger.debug(f"Grid (physical units): {pot.grid}")
        logger.debug(f"Softening (physical units): {pot.softening_statistics()}")
        pot._attach_black_holes(particles, bh_softening, binary_treatment)
        pot.pattern_speed = particles.pattern_speed
        pot.pattern_speed_sigma = particles.pattern_speed_sigma
        return pot

    # ---------------------------------------------------------- diagnostics
    def softening_statistics(self) -> dict:
        """Distribution of the per-particle softening used in the fit.

        Returns
        -------
        statistics : dict
            ``min``, ``p5``, ``median``, ``p95`` and ``max`` softening (physical
            units) and ``n_particles`` (the number fitted).
        """
        eps = self._softening_ho * self.scale_radius
        p5, median, p95 = np.percentile(eps, [5, 50, 95])
        return {
            "min": float(eps.min()),
            "p5": float(p5),
            "median": float(median),
            "p95": float(p95),
            "max": float(eps.max()),
            "n_particles": int(len(eps)),
        }

    # ---------------------------------------------------------- validation
    def validate(
        self,
        n_points: int = 2000,
        sampling: str = "particles",
        r_range: Optional[Tuple[float, float]] = None,
        softening: Optional[float] = None,
        include_bh: bool = False,
        seed: int = 0,
    ):
        """Compare the potential to direct summation over the field particles.

        Parameters
        ----------
        n_points : int, optional
            Number of probe points.
        sampling : {"particles", "plane", "shells"}, optional
            Where to probe: ``"particles"`` at randomly chosen field-particle
            positions (follows the mass, so suits any geometry);
            ``"plane"`` in the mid-plane at log-spaced radii and random
            azimuths (what a thin disc's in-plane orbits feel);
            ``"shells"`` on isotropic random directions at log-spaced radii.
        r_range : tuple of float, optional
            ``(r_min, r_max)`` (physical) for ``"plane"`` and ``"shells"``.
            Defaults to the 1st-99th percentile of the field-particle radius
            (cylindrical for ``"plane"``, spherical for ``"shells"``).
        softening : float, optional
            Softening for the direct sum, in HO units. Defaults to a mean
            interparticle-spacing estimate.
        include_bh : bool, optional
            If True the fitted side includes the black-hole term. Off by
            default so the check targets the field.
        seed : int, optional
            Seed for the probe points.

        Returns
        -------
        result : ValidationResult
            The per-point and aggregate relative errors.
        """
        rng = np.random.default_rng(seed)
        pos = self._field_pos_ho
        if sampling == "particles":
            idx = rng.choice(len(pos), size=min(n_points, len(pos)), replace=False)
            points = pos[idx]
        elif sampling in ("plane", "shells"):
            if sampling == "plane":
                radius_of = np.hypot(pos[:, 0], pos[:, 1])
            else:
                radius_of = np.linalg.norm(pos, axis=1)
            if r_range is None:
                r_min, r_max = np.percentile(radius_of, [1, 99])
            else:
                r_min, r_max = np.asarray(r_range, dtype=float) / self.scale_radius
            radius = np.exp(rng.uniform(np.log(r_min), np.log(r_max), n_points))
            azimuth = rng.uniform(0.0, 2.0 * np.pi, n_points)
            if sampling == "plane":
                points = np.c_[
                    radius * np.cos(azimuth),
                    radius * np.sin(azimuth),
                    np.zeros(n_points),
                ]
            else:
                mu = rng.uniform(-1.0, 1.0, n_points)
                st = np.sqrt(1.0 - mu**2)
                points = (
                    radius[:, None]
                    * np.c_[st * np.cos(azimuth), st * np.sin(azimuth), mu]
                )
        else:
            raise ValueError(
                f"sampling must be 'particles', 'plane' or 'shells', got {sampling!r}"
            )

        if softening is None:
            r_hi = np.percentile(np.linalg.norm(pos, axis=1), 90)
            softening = self._default_softening(r_hi)
        return self._validate_points(
            points, np.linalg.norm(points, axis=1), softening, include_bh
        )

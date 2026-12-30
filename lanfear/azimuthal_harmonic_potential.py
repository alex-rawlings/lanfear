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

The harmonics are taken about the z-axis, so the disc must be centred and lie in
the x-y plane. The whole potential rotates rigidly at one pattern speed: spiral
arms slower than the bar are carried round at the bar's speed (compare them with
:meth:`~lanfear.ParticleSystem.harmonic_pattern_speed`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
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


@dataclass
class HarmonicAmplitudes:
    """Azimuthal Fourier amplitudes and phases of a particle distribution.

    In each cylindrical annulus, with ``c_m = sum_k m_k exp(i m phi_k)``,
    ``amplitude = |c_m| / c_0`` (the standard bar-strength measure A_m / A_0) and
    ``phase = arg(c_m) / m``: the azimuth of the m-fold density maximum, in
    ``(-pi/m, pi/m]``. Shot noise alone gives amplitudes of about ``noise =
    sqrt(sum m_k^2) / sum m_k`` (the rms for random azimuths), so amplitudes
    several times ``noise`` are real structure.

    Parameters
    ----------
    edges : numpy.ndarray
        (n_bins + 1,) annulus edges in cylindrical radius (physical units).
    radius : numpy.ndarray
        (n_bins,) mass-weighted mean radius of each annulus (the geometric
        centre when an annulus is empty).
    m_values : numpy.ndarray
        (n_m,) azimuthal orders.
    amplitude : numpy.ndarray
        (n_bins, n_m) A_m / A_0 (NaN in empty annuli).
    phase : numpy.ndarray
        (n_bins, n_m) phase of each order in radians (NaN in empty annuli).
    noise : numpy.ndarray
        (n_bins,) expected amplitude of pure shot noise.
    n_particles : numpy.ndarray
        (n_bins,) particles in each annulus.
    """

    edges: np.ndarray
    radius: np.ndarray
    m_values: np.ndarray
    amplitude: np.ndarray
    phase: np.ndarray
    noise: np.ndarray
    n_particles: np.ndarray

    def of(self, m: int) -> Tuple[np.ndarray, np.ndarray]:
        """Amplitude and phase profiles of one order.

        Parameters
        ----------
        m : int
            Azimuthal order (one of :attr:`m_values`).

        Returns
        -------
        amplitude, phase : numpy.ndarray
            (n_bins,) A_m / A_0 and phase (radians).
        """
        matches = np.flatnonzero(self.m_values == m)
        if len(matches) == 0:
            raise ValueError(f"m = {m} was not measured (have {list(self.m_values)})")
        return self.amplitude[:, matches[0]], self.phase[:, matches[0]]

    def plot(self, axes=None, m_values: Optional[Sequence[int]] = None):
        """Plot amplitude and phase against radius, one line per order.

        Parameters
        ----------
        axes : pair of matplotlib.axes.Axes, optional
            ``(ax_amplitude, ax_phase)``. A new 1x2 figure is created if omitted.
        m_values : sequence of int, optional
            Orders to plot (default all).

        Returns
        -------
        axes : numpy.ndarray of matplotlib.axes.Axes
            The ``(ax_amplitude, ax_phase)`` axes drawn on.
        """
        if axes is None:
            _, axes = plt.subplots(1, 2, figsize=(10, 4))
        ax_amplitude, ax_phase = axes
        for m in self.m_values if m_values is None else m_values:
            amplitude, phase = self.of(int(m))
            (line,) = ax_amplitude.plot(
                self.radius, amplitude, "o-", ms=3, label=f"$m={m}$"
            )
            ax_phase.plot(
                self.radius, np.degrees(phase), "o-", ms=3, color=line.get_color()
            )
        ax_amplitude.plot(self.radius, self.noise, "k--", lw=1, label="shot noise")
        ax_amplitude.set_xscale("log")
        ax_amplitude.set_xlabel("$R$")
        ax_amplitude.set_ylabel("$A_m / A_0$")
        ax_amplitude.legend()
        ax_phase.set_xscale("log")
        ax_phase.set_xlabel("$R$")
        ax_phase.set_ylabel(r"$\phi_m$ [deg]")
        ax_amplitude.figure.tight_layout()
        return np.asarray([ax_amplitude, ax_phase], dtype=object)


def harmonic_amplitudes(
    pos: np.ndarray,
    mass: np.ndarray,
    edges: np.ndarray,
    m_values: Sequence[int] = (1, 2, 3, 4, 5, 6),
    z_max: Optional[float] = None,
) -> HarmonicAmplitudes:
    """Azimuthal Fourier amplitudes of particles in cylindrical annuli.

    The azimuth is measured about the z-axis of ``pos`` (after
    :meth:`~lanfear.ParticleSystem.prepare`, the short axis or spin axis).

    Parameters
    ----------
    pos : numpy.ndarray
        (N, 3) positions.
    mass : numpy.ndarray
        (N,) masses.
    edges : numpy.ndarray
        (n_bins + 1,) increasing annulus edges in cylindrical radius.
    m_values : sequence of int, optional
        Azimuthal orders (>= 1) to measure.
    z_max : float, optional
        Only use particles with ``|z| < z_max`` (e.g. to exclude a halo).

    Returns
    -------
    amplitudes : HarmonicAmplitudes
        Amplitude, phase and shot-noise level per annulus and order.
    """
    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("edges must be an increasing 1-D array of >= 2 radii")
    m_values = np.asarray(m_values, dtype=int)
    if np.any(m_values < 1):
        raise ValueError("m_values must be >= 1")
    pos = np.asarray(pos, dtype=float)
    mass = np.asarray(mass, dtype=float)
    if z_max is not None:
        keep = np.abs(pos[:, 2]) < z_max
        pos, mass = pos[keep], mass[keep]
    R = np.hypot(pos[:, 0], pos[:, 1])
    azimuth = np.arctan2(pos[:, 1], pos[:, 0])
    which = np.digitize(R, edges) - 1  # annulus index; outside -> -1 or n_bins
    n_bins = len(edges) - 1
    inside = (which >= 0) & (which < n_bins)
    which, R, azimuth, mass = which[inside], R[inside], azimuth[inside], mass[inside]

    c0 = np.bincount(which, weights=mass, minlength=n_bins)
    m2 = np.bincount(which, weights=mass**2, minlength=n_bins)
    counts = np.bincount(which, minlength=n_bins)
    mean_R = np.bincount(which, weights=mass * R, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        radius = np.where(c0 > 0, mean_R / c0, 0.5 * (edges[:-1] + edges[1:]))
        noise = np.where(c0 > 0, np.sqrt(m2) / c0, np.nan)
    amplitude = np.full((n_bins, len(m_values)), np.nan)
    phase = np.full((n_bins, len(m_values)), np.nan)
    filled = c0 > 0
    for j, m in enumerate(m_values):
        re = np.bincount(which, weights=mass * np.cos(m * azimuth), minlength=n_bins)
        im = np.bincount(which, weights=mass * np.sin(m * azimuth), minlength=n_bins)
        amplitude[filled, j] = np.hypot(re, im)[filled] / c0[filled]
        phase[filled, j] = np.arctan2(im, re)[filled] / m
    return HarmonicAmplitudes(
        edges=edges,
        radius=radius,
        m_values=m_values,
        amplitude=amplitude,
        phase=phase,
        noise=noise,
        n_particles=counts,
    )


@dataclass(frozen=True)
class BarStrength:
    """Strength, orientation and extent of the m = 2 (bar) structure.

    Parameters
    ----------
    strength : float
        Maximum of A_2 / A_0 over the annuli where it is significant (over all
        annuli if there are none).
    radius : float
        Radius of that maximum (physical units).
    phase : float
        m = 2 phase at that radius (radians): the bar's major-axis azimuth.
    phase_constant_radius : float
        Outermost radius, moving out from :attr:`radius`, up to which the m = 2
        phase stays within the tolerance of :attr:`phase` -- the extent of a
        rigid bar, before the phase twists into spiral arms or noise.
    half_maximum_radius : float
        Radius beyond :attr:`radius` where A_2 / A_0 first falls below half of
        :attr:`strength` (linearly interpolated, skipping empty annuli); another
        common bar-length measure. NaN if it never does inside the annuli.
    significant : bool
        Whether :attr:`strength` exceeds ``significance`` times the shot-noise
        level there. If not, there is no measurable bar and the radii are not
        meaningful.
    amplitudes : HarmonicAmplitudes
        The m = 2 profile the measures were taken from.
    """

    strength: float
    radius: float
    phase: float
    phase_constant_radius: float
    half_maximum_radius: float
    significant: bool
    amplitudes: HarmonicAmplitudes


def bar_strength(
    amplitudes: HarmonicAmplitudes,
    phase_tolerance: float = 10.0,
    significance: float = 3.0,
) -> BarStrength:
    """Bar strength and extent from an m = 2 amplitude profile.

    Parameters
    ----------
    amplitudes : HarmonicAmplitudes
        Must include m = 2.
    phase_tolerance : float, optional
        Largest deviation (degrees) of the m = 2 phase from its value at the
        amplitude maximum that still counts as the same (rigid) bar.
    significance : float, optional
        How many times its shot-noise level an annulus's amplitude must exceed
        to count as a bar. The maximum is taken among those annuli only, so a
        sparse annulus with a large amplitude from noise does not hide a bar.

    Returns
    -------
    bar : BarStrength
        Strength, orientation and two extent measures.
    """
    amplitude, phase = amplitudes.of(2)
    if np.all(np.isnan(amplitude)):
        raise ValueError("no particles in any annulus")
    # A sparse annulus can have a large amplitude from shot noise alone, so look
    # for the peak among the annuli that stand above their own noise.
    candidate = amplitude > significance * amplitudes.noise
    if not np.any(candidate):
        candidate = np.isfinite(amplitude)
    peak = int(np.argmax(np.where(candidate, amplitude, -np.inf)))
    strength = float(amplitude[peak])
    reference = phase[peak]
    # Phase differences of an m = 2 pattern are defined modulo pi.
    tolerance = np.radians(phase_tolerance)
    phase_constant = amplitudes.radius[peak]
    for i in range(peak + 1, len(amplitude)):
        if np.isnan(phase[i]):
            break
        difference = (phase[i] - reference + 0.5 * np.pi) % np.pi - 0.5 * np.pi
        if abs(difference) > tolerance:
            break
        phase_constant = amplitudes.radius[i]
    half_maximum = np.nan
    previous = peak  # last annulus that holds particles
    for i in range(peak + 1, len(amplitude)):
        if np.isnan(amplitude[i]):
            continue
        if amplitude[i] < 0.5 * strength:
            r0, r1 = amplitudes.radius[previous], amplitudes.radius[i]
            a0, a1 = amplitude[previous], amplitude[i]
            half_maximum = float(r0 + (0.5 * strength - a0) * (r1 - r0) / (a1 - a0))
            break
        previous = i
    return BarStrength(
        strength=strength,
        radius=float(amplitudes.radius[peak]),
        phase=float(reference),
        phase_constant_radius=float(phase_constant),
        half_maximum_radius=half_maximum,
        significant=bool(strength > significance * amplitudes.noise[peak]),
        amplitudes=amplitudes,
    )


#: m = 1 amplitude (A_1 / A_0 inside the half-mass radius) above which a
#: symmetry that drops odd orders warns, provided it is also well above noise.
LOPSIDEDNESS_WARNING = 0.05


def _warn_discarded_lopsidedness(
    pos: np.ndarray, mass: np.ndarray, symmetry: str
) -> None:
    """Warn if a symmetry drops odd orders from particles with real m = 1 structure.

    Measured inside the half-mass cylindrical radius, where a centring error
    shows most. Significant m = 1 there is either genuine lopsidedness or a
    centre offset; an even-m symmetry discards it either way.
    """
    R = np.hypot(pos[:, 0], pos[:, 1])
    order = np.argsort(R)
    half_mass = R[order[np.searchsorted(np.cumsum(mass[order]), 0.5 * mass.sum())]]
    amplitudes = harmonic_amplitudes(pos, mass, np.array([0.0, half_mass]), (1,))
    a1 = float(amplitudes.amplitude[0, 0])
    noise = float(amplitudes.noise[0])
    if a1 > LOPSIDEDNESS_WARNING and a1 > 5.0 * noise:
        logger.warning(
            f"symmetry={symmetry!r} drops odd azimuthal orders, but inside the "
            f"half-mass radius the particles have A_1/A_0 = {a1:.3f} ({a1 / noise:.0f}x "
            f"shot noise): real lopsidedness, or a centring offset. Check the centre "
            f"(ParticleSystem.prepare), or fit with a symmetry that keeps odd orders."
        )


@dataclass
class HarmonicTruncationSweep:
    """Validation error vs azimuthal order and grid size (a convergence sweep).

    The azimuthal-harmonic counterpart of :class:`~lanfear.TruncationSweep`:
    ``m_max`` is varied at the largest ``n_radial``, and ``n_radial`` (with the
    number of vertical nodes scaled in proportion) at the largest ``m_max``. The
    error should flatten once the expansion resolves the field; continued
    improvement means more orders or nodes are needed.

    Parameters
    ----------
    m_max_values : numpy.ndarray
        Azimuthal orders tested (at ``n_radial = n_radial_at_m``).
    n_radial_at_m : int
        The ``n_radial`` used for the ``m_max`` sweep.
    median_error_vs_m : numpy.ndarray
        Median relative error at each ``m_max``.
    n_radial_values : numpy.ndarray
        Radial node counts tested (at ``m_max = m_max_at_n``).
    m_max_at_n : int
        The ``m_max`` used for the ``n_radial`` sweep.
    median_error_vs_n : numpy.ndarray
        Median relative error at each ``n_radial``.
    """

    m_max_values: np.ndarray
    n_radial_at_m: int
    median_error_vs_m: np.ndarray
    n_radial_values: np.ndarray
    m_max_at_n: int
    median_error_vs_n: np.ndarray

    def plot(self, axes=None):
        """Plot the median validation error against ``m_max`` and ``n_radial``.

        Parameters
        ----------
        axes : pair of matplotlib.axes.Axes, optional
            The ``(ax_m, ax_n)`` axes to draw into. A new 1x2 figure is created
            if omitted.

        Returns
        -------
        axes : numpy.ndarray of matplotlib.axes.Axes
            The ``(ax_m, ax_n)`` axes drawn on.
        """
        if axes is None:
            _, axes = plt.subplots(1, 2, figsize=(9, 4))
        ax_m, ax_n = axes
        ax_m.semilogy(self.m_max_values, self.median_error_vs_m, "o-")
        ax_m.set_xlabel(r"$m_{\max}$")
        ax_m.set_ylabel("median relative error")
        ax_m.set_title(rf"$n_{{\rm radial}} = {self.n_radial_at_m}$")
        ax_n.semilogy(self.n_radial_values, self.median_error_vs_n, "o-")
        ax_n.set_xlabel(r"$n_{\rm radial}$")
        ax_n.set_ylabel("median relative error")
        ax_n.set_title(rf"$m_{{\max}} = {self.m_max_at_n}$")
        ax_m.figure.tight_layout()
        return np.asarray([ax_m, ax_n], dtype=object)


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

        Raises
        ------
        ValueError
            If ``min_softening > max_softening``, or there are fewer than two
            particles.
        """
        if min_softening > max_softening:
            raise ValueError(
                f"min_softening ({min_softening:.4g}) must not exceed "
                f"max_softening ({max_softening:.4g})"
            )
        n = len(pos)
        k = min(n_neighbours, n - 1)
        if k < 1:
            raise ValueError("adaptive softening needs at least two particles")
        # The nearest "neighbour" is the particle itself, so the k-th is number
        # k + 1; a list returns that one alone, not all k + 1 (much less memory).
        distance, _ = cKDTree(pos).query(pos, k=[k + 1])
        return np.clip(softening_factor * distance[:, 0], min_softening, max_softening)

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
            particle that Plummer softening (physical units, > 0). In tests the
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
            field anyway, or ``max_softening`` if that is given and smaller.
        max_softening : float, optional
            Upper limit of the adaptive softening (physical units). Default: half
            the vertical scale, so that sparse outer parts of a thin disc are
            not puffed up, or the lower limit if that is larger.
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
        if not isinstance(softening, str) and not softening > 0.0:
            raise ValueError(f"softening must be > 0, got {softening!r}")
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
            # A default limit gives way to the other one; two given limits in the
            # wrong order are an error (raised by adaptive_softening).
            if max_softening is None:
                high = max(high, low)
            elif min_softening is None:
                low = min(low, high)
            softening_ho = cls.adaptive_softening(
                fit_pos, n_neighbours, softening_factor, low, high
            )
        else:
            softening_ho = np.full(len(fit_pos), float(softening) / a_unit)

        if sym.even_only:
            _warn_discarded_lopsidedness(fit_pos, fit_mass, symmetry)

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

    def harmonic_amplitudes(
        self,
        edges: Optional[np.ndarray] = None,
        n_bins: int = 30,
        m_values: Optional[Sequence[int]] = None,
        z_max: Optional[float] = None,
    ) -> HarmonicAmplitudes:
        """Azimuthal Fourier amplitudes A_m / A_0 of the fitted particles' density.

        Measured from the field particles in cylindrical annuli (see
        :func:`harmonic_amplitudes`), not from the potential tables: the
        density's harmonics are the standard bar and spiral strength measures,
        and the potential's are smoother versions of them.

        Parameters
        ----------
        edges : numpy.ndarray, optional
            Annulus edges (physical units). Default ``n_bins`` log-spaced
            annuli between the 1st and 99th percentiles of the cylindrical
            radius.
        n_bins : int, optional
            Number of default annuli.
        m_values : sequence of int, optional
            Orders to measure (default 1..``m_max``, at least 1..2).
        z_max : float, optional
            Only use particles with ``|z| < z_max`` (physical units).

        Returns
        -------
        amplitudes : HarmonicAmplitudes
            Amplitude, phase and shot-noise level per annulus (radii physical).
        """
        pos = self._field_pos_ho * self.scale_radius
        mass = self._field_mass_ho * self.field_mass
        if edges is None:
            R = np.hypot(pos[:, 0], pos[:, 1])
            low, high = np.percentile(R[R > 0], [1, 99])
            edges = np.geomspace(low, high, n_bins + 1)
        if m_values is None:
            m_values = range(1, max(self.m_max, 2) + 1)
        return harmonic_amplitudes(pos, mass, edges, m_values, z_max)

    def bar_strength(
        self,
        edges: Optional[np.ndarray] = None,
        n_bins: int = 30,
        z_max: Optional[float] = None,
        phase_tolerance: float = 10.0,
        significance: float = 3.0,
    ) -> BarStrength:
        """Strength, orientation and extent of the bar (m = 2) in the fitted particles.

        Parameters
        ----------
        edges, n_bins, z_max
            Annuli and vertical cut, as for :meth:`harmonic_amplitudes`.
        phase_tolerance : float, optional
            Phase deviation (degrees) that ends the rigid bar.
        significance : float, optional
            Multiple of the shot-noise level the maximum must exceed.

        Returns
        -------
        bar : BarStrength
            See :func:`bar_strength`.
        """
        amplitudes = self.harmonic_amplitudes(edges, n_bins, (2,), z_max)
        return bar_strength(amplitudes, phase_tolerance, significance)

    @classmethod
    def truncation_convergence(
        cls,
        particles: ParticleSystem,
        m_max_values: Sequence[int],
        n_radial_values: Sequence[int],
        G: float = DEFAULT_G,
        build_kwargs: Optional[dict] = None,
        **validate_kwargs,
    ) -> HarmonicTruncationSweep:
        """Validation-error-vs-truncation sweep (rebuilds the potential).

        Rebuilds the potential over a range of azimuthal orders ``m_max`` (at
        the largest ``n_radial``) and grid sizes ``n_radial`` (at the largest
        ``m_max``), recording the median error against direct summation. The
        number of vertical nodes scales with ``n_radial`` (in the ratio of the
        defaults) unless ``build_kwargs`` fixes it. Each point is a full fit plus
        :meth:`validate`, so keep the sweep modest (or pass ``subsample`` in
        ``build_kwargs``).

        Parameters
        ----------
        particles : ParticleSystem
            The (prepared) system to fit.
        m_max_values : sequence of int
            Azimuthal orders to test.
        n_radial_values : sequence of int
            Radial node counts to test.
        G : float, optional
            Gravitational constant in the physical unit system.
        build_kwargs : dict, optional
            Further arguments for :meth:`from_particles` (e.g. ``symmetry``,
            ``softening``, ``subsample``). ``progress`` defaults to False.
        **validate_kwargs
            Passed to :meth:`validate` (e.g. ``n_points``, ``sampling``,
            ``seed``).

        Returns
        -------
        sweep : HarmonicTruncationSweep
            The median error along each of the two sweeps.
        """
        build = {"progress": False, **(build_kwargs or {})}
        symmetry = SYMMETRIES[build.get("symmetry", "none")]
        m_values = np.asarray(sorted(int(v) for v in m_max_values))
        n_values = np.asarray(sorted(int(v) for v in n_radial_values))
        m_ref, n_ref = int(m_values[-1]), int(n_values[-1])

        def error(m_max: int, n_radial: int) -> float:
            options = dict(build)
            if "n_vertical" not in options:
                per_side = round(DEFAULT_N_VERTICAL * n_radial / DEFAULT_N_RADIAL)
                options["n_vertical"] = (
                    per_side if symmetry.reflection_z else 2 * per_side - 1
                )
            potential = cls.from_particles(
                particles, m_max=m_max, n_radial=n_radial, G=G, **options
            )
            return potential.validate(**validate_kwargs).median

        logger.info(
            f"Truncation sweep: m_max in {list(m_values)} (n_radial={n_ref}), "
            f"n_radial in {list(n_values)} (m_max={m_ref})"
        )
        return HarmonicTruncationSweep(
            m_max_values=m_values,
            n_radial_at_m=n_ref,
            median_error_vs_m=np.array([error(int(m), n_ref) for m in m_values]),
            n_radial_values=n_values,
            m_max_at_n=m_ref,
            median_error_vs_n=np.array([error(m_ref, int(n)) for n in n_values]),
        )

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

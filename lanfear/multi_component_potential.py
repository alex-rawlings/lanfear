"""Multi-species potential: an independently-fit basis per particle species,
linearly superposed -- e.g. a stellar disc embedded in a dark-matter halo.

A single basis fits one shape well, but a galaxy made of distinct components
(say a flattened disc inside a round halo) is not well fitted by either alone.
:class:`MultiComponentPotential` fits each species its own basis and adds the
results, which is exact since Poisson's equation is linear.

Units
-----
Each component works in its own HO units (``G`` = its field mass = its scale
radius = 1). This class uses one shared unit system, with length unit ``L0``
(by default the half-mass radius of all species) and mass unit ``M0`` (the
combined field mass), and rescales each component ``i`` (scale radius ``a_i``,
field mass ``M_i``) into it:

    coord_scale_i = L0 / a_i
    phi_weight_i  = (M_i / M0) * coord_scale_i
    acc_weight_i  = (M_i / M0) * coord_scale_i ** 2

so that, writing ``x_h`` for a composite-HO coordinate,

    phi_h(x_h)   = sum_i phi_weight_i * component_i.potential(x_h * coord_scale_i)
    accel_h(x_h) = sum_i acc_weight_i * component_i.acceleration(x_h * coord_scale_i)

give the summed field in the shared units. The sum itself is evaluated in C++
(``include/lanfear/composite_potential.hpp``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple, Union

import numpy as np

from . import _core
from ._logging import get_logger
from ._potential_base import _PotentialBase
from .binary import check_binary_treatment
from .azimuthal_harmonic_potential import AzimuthalHarmonicPotential
from .mn_basis_potential import MiyamotoNagaiBasisPotential
from .particle_system import ParticleSystem
from .scf_potential import SCFPotential, ValidationResult

logger = get_logger(__name__)


@dataclass(frozen=True)
class ComponentSpec:
    """Which potential type (and build kwargs) to fit to one species.

    Not constructed directly; use :func:`scf_component`,
    :func:`mn_basis_component` or :func:`azimuthal_harmonic_component`.

    Parameters
    ----------
    builder : type
        :class:`~lanfear.SCFPotential`, :class:`~lanfear.MiyamotoNagaiBasisPotential`
        or :class:`~lanfear.AzimuthalHarmonicPotential` -- the class whose
        ``from_particles`` builds this component.
    kwargs : dict
        Keyword arguments forwarded to ``builder.from_particles`` (excluding
        ``particles`` and ``G``, which :class:`MultiComponentPotential`
        supplies itself).
    """

    builder: Callable
    kwargs: dict

    def build(self, particles: ParticleSystem, G: float):
        """Fit this component to one species' particles.

        Parameters
        ----------
        particles : ParticleSystem
            The (single-species) particles to fit.
        G : float
            Gravitational constant in the physical unit system.

        Returns
        -------
        component : SCFPotential or MiyamotoNagaiBasisPotential
            The fitted single-species potential.
        """
        return self.builder.from_particles(particles, G=G, **self.kwargs)


def scf_component(**kwargs) -> ComponentSpec:
    """A Hernquist-Ostriker SCF component spec, for a spherical-ish species.

    Parameters
    ----------
    **kwargs
        Forwarded to :meth:`SCFPotential.from_particles`; ``n_max`` and ``l_max``
        are required -- there is no default truncation order.

    Returns
    -------
    spec : ComponentSpec
        Declarative spec for :meth:`MultiComponentPotential.from_particles`.

    Raises
    ------
    TypeError
        If ``n_max`` or ``l_max`` is not given.
    """
    if "n_max" not in kwargs or "l_max" not in kwargs:
        raise TypeError("scf_component requires explicit n_max and l_max")
    return ComponentSpec(builder=SCFPotential, kwargs=kwargs)


def mn_basis_component(**kwargs) -> ComponentSpec:
    """A Miyamoto-Nagai disc-basis component spec, for a flattened species.

    Parameters
    ----------
    **kwargs
        Forwarded to :meth:`MiyamotoNagaiBasisPotential.from_particles` (e.g. ``n_radial``,
        ``n_vert``, or explicit ``a_scales``/``b_scales``).

    Returns
    -------
    spec : ComponentSpec
        Declarative spec for :meth:`MultiComponentPotential.from_particles`.
    """
    return ComponentSpec(builder=MiyamotoNagaiBasisPotential, kwargs=kwargs)


def azimuthal_harmonic_component(**kwargs) -> ComponentSpec:
    """An azimuthal-harmonic component spec, for a disc, bar or other flattened species.

    The choice for a species that is not axisymmetric (a barred stellar disc,
    gas with a nuclear ring or offset dust lanes); see
    :class:`~lanfear.AzimuthalHarmonicPotential`. Each species gets its own grid
    and softening, so give gas its own component rather than merging it with
    the stars.

    Parameters
    ----------
    **kwargs
        Forwarded to :meth:`AzimuthalHarmonicPotential.from_particles` (e.g.
        ``m_max``, ``symmetry``, ``n_radial``, ``softening``).

    Returns
    -------
    spec : ComponentSpec
        Declarative spec for :meth:`MultiComponentPotential.from_particles`.
    """
    return ComponentSpec(builder=AzimuthalHarmonicPotential, kwargs=kwargs)


@dataclass(frozen=True)
class ComponentInfo:
    """Provenance of one fitted species component.

    Parameters
    ----------
    kind : str
        The component class name (``"SCFPotential"``,
        ``"MiyamotoNagaiBasisPotential"`` or ``"AzimuthalHarmonicPotential"``).
    geometry : str
        The shape the component's basis is built for, ``"spherical"`` or
        ``"cylindrical"`` (its class's ``geometry``).
    scale_radius : float
        The component's own (physical) scale radius.
    field_mass : float
        The component's own (physical) field mass.
    n_particles : int
        Number of particles of this species that were fit.
    """

    kind: str
    geometry: str
    scale_radius: float
    field_mass: float
    n_particles: int


class MultiComponentPotential(_PotentialBase):
    """Linear superposition of an independently-fit potential per species.

    Build with :meth:`from_particles`, giving one :class:`ComponentSpec` (see
    :func:`scf_component`, :func:`mn_basis_component`,
    :func:`azimuthal_harmonic_component`) per particle species present
    in the snapshot; there is no default type. The result works like any
    single-component potential throughout lanfear.

    Example
    -------
    ::

        pot = lf.MultiComponentPotential.from_particles(
            ps,
            components={
                "STAR": lf.mn_basis_component(n_radial=8, n_vert=3),
                "DM": lf.scf_component(n_max=18, l_max=7),
            },
        )

    A barred disc with gas::

        pot = lf.MultiComponentPotential.from_particles(
            ps,
            components={
                "STAR": lf.azimuthal_harmonic_component(symmetry="bisymmetric"),
                "GAS": lf.azimuthal_harmonic_component(),
                "DM": lf.scf_component(n_max=18, l_max=7),
            },
        )
    """

    def __init__(
        self,
        core: "_core.CompositePotential",
        length_unit: float,
        field_mass: float,
        field_pos_ho: np.ndarray,
        field_mass_ho: np.ndarray,
        G: float,
        components: Dict[str, ComponentInfo],
        sub_potentials: Dict[str, _PotentialBase],
    ) -> None:
        """Wrap a built C++ composite potential and record its unit system.

        Most callers should use :meth:`from_particles` rather than
        constructing this directly.

        Parameters
        ----------
        core : lanfear._core.CompositePotential
            The built C++ composite (each component already weighted).
        length_unit : float
            Physical length used as the shared (composite) HO length unit.
        field_mass : float
            Total physical mass of every species' field particles combined;
            the shared HO mass unit.
        field_pos_ho : numpy.ndarray
            (N, 3) every species' field-particle positions, in the composite's
            HO units (kept for validation), concatenated species by species in
            the order of ``sub_potentials``.
        field_mass_ho : numpy.ndarray
            (N,) every species' field-particle masses, in the composite's HO
            units (kept for validation).
        G : float, optional
            Gravitational constant in the physical unit system.
        components : dict of str to ComponentInfo
            Per-species build provenance, for introspection/logging.
        sub_potentials : dict of str to (SCFPotential, MiyamotoNagaiBasisPotential or AzimuthalHarmonicPotential)
            The fitted per-species potentials, kept so :meth:`validate_component`
            can delegate to each one's own :meth:`~SCFPotential.validate`.
        """
        self._core = core
        self._set_units(length_unit, field_mass, G)
        self._field_pos_ho = field_pos_ho
        self._field_mass_ho = field_mass_ho
        self.components = components
        self._sub_potentials = sub_potentials
        # Species label of each field particle (same order as field_pos_ho).
        self._field_species = np.repeat(
            list(sub_potentials),
            [len(sub._field_pos_ho) for sub in sub_potentials.values()],
        )
        if len(self._field_species) != len(field_pos_ho):
            raise ValueError(
                f"{len(field_pos_ho)} field particles but the components hold "
                f"{len(self._field_species)}"
            )

    @property
    def integration_tolerances(self) -> Tuple[float, float]:
        """Tightest ``(abs_tol, rel_tol)`` among the components' own defaults.

        One component that needs tight tolerances (an
        :class:`~lanfear.AzimuthalHarmonicPotential`) needs them for the whole
        sum.

        Returns
        -------
        tolerances : tuple of float
            ``(abs_tol, rel_tol)``.
        """
        tolerances = [p.integration_tolerances for p in self._sub_potentials.values()]
        return (min(t[0] for t in tolerances), min(t[1] for t in tolerances))

    # ------------------------------------------------------------- builders
    @classmethod
    def from_particles(
        cls,
        particles: ParticleSystem,
        components: Dict[str, ComponentSpec],
        bh_softening: float = 1e-3,
        G: float = _PotentialBase.DEFAULT_G,
        length_unit: Optional[float] = None,
        binary_treatment: str = "auto",
    ) -> "MultiComponentPotential":
        """Fit one component per species and superpose them.

        Parameters
        ----------
        particles : ParticleSystem
            A system that has already been :meth:`~ParticleSystem.prepare`\\ d
            (recentred, aligned, pattern speed estimated). Its own
            :attr:`~ParticleSystem.scale_radius` is not used -- each component
            estimates its own from its species subset. Its
            :attr:`~ParticleSystem.pattern_speed` (estimated from every species
            together) is inherited as the composite's :attr:`pattern_speed`:
            all components rotate together as one figure.
        components : dict of str to ComponentSpec
            One :func:`scf_component`/:func:`mn_basis_component`/
            :func:`azimuthal_harmonic_component` per species
            present in ``particles.field``. Every present species must have an
            entry, and every entry must match a present species -- there is no
            default potential type.
        bh_softening : float, optional
            Spline (Gadget4) softening length for each separately attached
            black hole, in composite length-unit units. Black holes are
            attached once, at the composite level, not per-component. A combined SMBH binary (see ``binary_treatment``) is
            softened with its semimajor axis instead.
        G : float, optional
            Gravitational constant in the physical unit system (default Gadget).
        length_unit : float, optional
            Physical length used as the shared HO length unit. Defaults to the
            Hernquist-style scale radius (``r_half / (1 + sqrt(2))``, see
            :meth:`ParticleSystem.estimate_scale_radius`) of every species'
            field particles combined -- the same convention each individual
            component uses for its own scale radius, so a single-species
            system reduces exactly to that component's own result.
        binary_treatment : {"auto", "point", "separate"}, optional
            How to represent the snapshot's BH pair: its two BHs, or the two
            central ones if it holds more (see
            :func:`lanfear.binary.binary_properties`); any other BH is
            attached as its own point mass. ``"auto"``
            (default) attaches a bound binary whose semimajor axis is below its
            influence radius as one point mass at its centre of mass, and a
            wider pair as two separate softened masses; ``"point"`` and
            ``"separate"`` force either representation. A combined binary is
            softened with a softening length equal to its semimajor axis (not
            ``bh_softening``). The binary's properties are stored on
            :attr:`binary`.

        Returns
        -------
        potential : MultiComponentPotential
            The superposed potential with any black holes re-attached.

        Raises
        ------
        ValueError
            If a species present in ``particles.field`` has no entry in
            ``components``, if ``components`` has an entry for a species not
            present, if a species subset is empty, or if
            ``binary_treatment`` is not recognised.
        """
        check_binary_treatment(binary_treatment)
        field = particles.field
        present = set(str(s) for s in np.unique(field.species))
        specified = set(components)
        missing = present - specified
        if missing:
            raise ValueError(
                f"no ComponentSpec given for species present in the snapshot: "
                f"{sorted(missing)} (lanfear requires an explicit potential "
                f"type per species -- see lanfear.scf_component/mn_basis_component/"
                f"azimuthal_harmonic_component)"
            )
        extra = specified - present
        if extra:
            raise ValueError(
                f"ComponentSpec given for species not present in the "
                f"snapshot: {sorted(extra)}"
            )

        built: Dict[str, _PotentialBase] = {}
        for label, spec in components.items():
            sub = particles.select(particles.species_mask(label))
            if sub.n_particles == 0:
                raise ValueError(f"species '{label}' has no particles")
            # select() copies the whole system's scale radius; clear it so that
            # the builder estimates this species' own.
            sub.scale_radius = None
            t0 = time.perf_counter()
            built[label] = spec.build(sub, G=G)
            elapsed = time.perf_counter() - t0
            logger.info(
                f"Built {type(built[label]).__name__} component for species "
                f"'{label}' from {sub.n_particles} particles in {elapsed:.2f} s"
            )

        field_mass = float(sum(c.field_mass for c in built.values()))
        if length_unit is None:
            # As ParticleSystem.estimate_scale_radius(), without modifying
            # `particles`.
            length_unit = field.half_mass_radius() / (1.0 + np.sqrt(2.0))
        length_unit = float(length_unit)

        core_components = []
        info: Dict[str, ComponentInfo] = {}
        pos_ho_parts, mass_ho_parts = [], []
        for label, comp in built.items():
            coord_scale = length_unit / comp.scale_radius
            mass_fraction = comp.field_mass / field_mass
            phi_weight = mass_fraction * coord_scale
            acc_weight = phi_weight * coord_scale
            core_components.append(
                (comp.core, coord_scale, phi_weight, acc_weight, label)
            )
            n_label = int(np.sum(field.species == label))
            info[label] = ComponentInfo(
                kind=type(comp).__name__,
                geometry=type(comp).geometry,
                scale_radius=comp.scale_radius,
                field_mass=comp.field_mass,
                n_particles=n_label,
            )
            # Convert to the shared units for validate().
            pos_ho_parts.append(comp._field_pos_ho * comp.scale_radius / length_unit)
            mass_ho_parts.append(comp._field_mass_ho * comp.field_mass / field_mass)

        core = _core.CompositePotential(core_components)
        pos_ho = np.concatenate(pos_ho_parts)
        mass_ho = np.concatenate(mass_ho_parts)

        pot = cls(core, length_unit, field_mass, pos_ho, mass_ho, G, info, built)

        pot._attach_black_holes(particles, bh_softening, binary_treatment)
        pot.pattern_speed = particles.pattern_speed
        pot.pattern_speed_sigma = particles.pattern_speed_sigma
        return pot

    # ---------------------------------------------------------- validation
    def validate(
        self,
        n_points: int = 2000,
        softening: Optional[Union[float, Dict[str, float]]] = None,
        include_bh: bool = False,
        seed: int = 0,
        n_neighbours: int = 32,
    ) -> ValidationResult:
        """Compare the composite potential to direct summation.

        Probes a random subset of every species' field-particle positions
        combined (the general-purpose scheme, appropriate regardless of the
        composite's overall shape) and reports the fractional agreement
        against the direct-summation potential of every species together --
        the physically correct "truth", since real gravity does not know
        about the species split. Split the result by species with
        :meth:`ValidationResult.for_species`; to check one species' own fit in
        isolation, use :meth:`validate_component`.

        Each field particle in the direct sum carries its own softening, so
        species of very different density (a compact bar inside an extended
        halo) are each softened at their own interparticle spacing. A single
        softening cannot do this: one set by the halo smooths the bar's
        potential away, and one set by the bar leaves the halo reference
        dominated by shot noise.

        Parameters
        ----------
        n_points : int, optional
            Number of probe points sampled from the combined field particles.
        softening : float or dict of str to float, optional
            Spline (Gadget4) softening for the direct sum, in composite HO
            units. None (default) gives each particle the distance to its
            ``n_neighbours``-th nearest neighbour *of the same species*
            (adaptive, per species); a species of one particle, which has no
            neighbour, gets the composite's mean interparticle spacing. A float
            softens every particle equally; a dict gives each species label its
            own fixed softening and must cover every species.
        include_bh : bool, optional
            If True the analytic side includes the black-hole term. Left off
            by default so the check targets the field components.
        seed : int, optional
            Seed for the random probe-point selection.
        n_neighbours : int, optional
            Neighbour rank of the adaptive default (ignored when ``softening``
            is given).

        Returns
        -------
        result : ValidationResult
            The per-point and aggregate relative errors, with the species of
            each probe point.

        Raises
        ------
        KeyError
            If ``softening`` is a dict that misses a species.
        """
        rng = np.random.default_rng(seed)
        n = len(self._field_pos_ho)
        idx = rng.choice(n, size=min(n_points, n), replace=False)
        pts = self._field_pos_ho[idx]

        result = self._validate_points(
            pts,
            np.linalg.norm(pts, axis=1),
            self._direct_sum_softening(softening, n_neighbours),
            include_bh,
            species=self._field_species[idx],
        )
        for label in self._sub_potentials:
            if np.any(result.species == label):
                part = result.for_species(label)
                logger.info(
                    f"  species '{label}' ({len(part.rel_error)} probes): "
                    f"median={100 * part.median:.2f}% p90={100 * part.p90:.2f}% "
                    f"worst={100 * part.worst:.2f}%"
                )
        return result

    def _direct_sum_softening(
        self,
        softening: Optional[Union[float, Dict[str, float]]],
        n_neighbours: int,
    ) -> Union[float, np.ndarray]:
        """Softening of each field particle for :meth:`validate`'s direct sum.

        Parameters
        ----------
        softening : None, float or dict of str to float
            See :meth:`validate`.
        n_neighbours : int
            Neighbour rank of the adaptive (``softening=None``) rule.

        Returns
        -------
        softening : float or numpy.ndarray
            One softening for every particle (float input), otherwise an
            (N_field,) array in composite HO units.

        Raises
        ------
        KeyError
            If ``softening`` is a dict that misses a species.
        """
        if softening is not None and not isinstance(softening, dict):
            return float(softening)
        if isinstance(softening, dict):
            missing = sorted(set(self._sub_potentials) - set(softening))
            if missing:
                raise KeyError(f"softening dict has no entry for species {missing}")
        eps = np.empty(len(self._field_pos_ho))
        for label in self._sub_potentials:
            mask = self._field_species == label
            if softening is not None:
                eps[mask] = float(softening[label])
            elif np.sum(mask) < 2:  # no neighbour to measure a distance to
                radius = np.linalg.norm(self._field_pos_ho, axis=1)
                eps[mask] = self._default_softening(float(np.median(radius)))
            else:
                eps[mask] = AzimuthalHarmonicPotential.adaptive_softening(
                    self._field_pos_ho[mask], n_neighbours, softening_factor=1.0
                )
            logger.debug(
                f"Direct-sum softening of species '{label}': "
                f"median {np.median(eps[mask]):.3g} (composite HO units)"
            )
        return eps

    def validate_component(self, label: str, **kwargs) -> ValidationResult:
        """Goodness-of-fit of one species' own basis, in isolation.

        Delegates to that species' own fitted potential's ``validate()``,
        which compares it against direct summation of *that species alone* --
        useful for diagnosing which component is driving a poor composite fit
        (see :meth:`validate` for the combined, physically correct check).

        Parameters
        ----------
        label : str
            Species label (a key of the ``components`` dict passed to
            :meth:`from_particles`).
        **kwargs
            Passed through to that component's own ``validate()``
            (``SCFPotential``, ``MiyamotoNagaiBasisPotential`` or
            ``AzimuthalHarmonicPotential``, depending on which basis was used).

        Returns
        -------
        result : ValidationResult
            That component's own per-point/shell and aggregate relative errors.

        Raises
        ------
        KeyError
            If ``label`` is not one of this potential's components.
        """
        if label not in self._sub_potentials:
            raise KeyError(
                f"no component for species '{label}' "
                f"(have {sorted(self._sub_potentials)})"
            )
        return self._sub_potentials[label].validate(**kwargs)

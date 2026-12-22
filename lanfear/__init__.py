"""lanfear: orbit analysis for galaxy simulations.

Reads a Gadget-3/4 HDF5 snapshot, fits an analytical potential (an SCF
expansion, a disc basis, or one per species) with any black holes, validates
it against direct summation, integrates and frequency-analyses the orbits
(MPI-parallel), and classifies them into families, optionally with the
probability of each label.

Typical use::

    import lanfear as lf

    ps = lf.ParticleSystem.from_gadget_hdf5("snap.hdf5")
    ps.prepare()                       # recentre, align, set scale radius
    pot = lf.SCFPotential.from_particles(ps, n_max=18, l_max=7)
    result = pot.validate()
    assert result.passed(tolerance=0.02)

For a system of distinct species, such as a disc inside a dark-matter halo,
fit each species its own basis with :class:`MultiComponentPotential`::

    pot = lf.MultiComponentPotential.from_particles(
        ps,
        components={
            "STAR": lf.mn_basis_component(n_radial=8, n_vert=3),
            "DM": lf.scf_component(n_max=18, l_max=7),
        },
    )
"""

from ._logging import configure as _configure, get_logger, set_verbosity
from ._package_info import print_package_info
from . import _core
from .particle_system import (
    BarRegion,
    Frame,
    HarmonicPatternSpeed,
    ParticleSystem,
)
from .binary import BinaryProperties, binary_properties, influence_radius
from .scf_potential import SCFPotential, TruncationSweep, ValidationResult
from .mn_basis_potential import MiyamotoNagaiBasisPotential
from .azimuthal_harmonic_potential import (
    SYMMETRIES,
    AzimuthalHarmonicPotential,
    BarStrength,
    HarmonicAmplitudes,
    HarmonicSymmetry,
    HarmonicTruncationSweep,
    bar_strength,
    harmonic_amplitudes,
)
from .multi_component_potential import (
    ComponentInfo,
    ComponentSpec,
    MultiComponentPotential,
    azimuthal_harmonic_component,
    mn_basis_component,
    scf_component,
)
from .orbits import (
    OrbitResults,
    SUMMARY_COLUMNS,
    analyse_family,
    analyse_states,
    ParticleTrajectory,
)
from .classify import (
    CLASS_NAMES,
    CONDENSE_MAX_LEVELS,
    DEFAULT_HATCHING,
    DEFAULT_LINESTYLE,
    DEFAULT_PALETTE,
    FAMILY_HIERARCHY,
    ClassificationComparison,
    ClassFractions,
    OrbitClass,
    OrbitClassification,
    OrbitShape,
    SHAPE_NAMES,
    BoxletType,
    BOXLET_TYPE_NAMES,
    OrbitSense,
    SENSE_NAMES,
    PatternResonance,
    PATTERN_RESONANCE_NAMES,
    Regularity,
    REGULARITY_NAMES,
    FamilyRule,
    FAMILY_TABLE,
    assign_families,
    particle_weights,
    adaptive_inner_outer_cut,
    DEFAULT_INNER_OUTER_RATIO,
    classify_orbits,
)
from .sensitivity import PatternSpeedSensitivity, pattern_speed_sensitivity
from .rotation_sense import (
    DEFAULT_COHERENCE_MIN,
    DEFAULT_PERPENDICULAR,
    ROTATION_SENSE_NAMES,
    ProfileReference,
    ReferenceSpec,
    RotationSense,
    SpinReference,
    reference_spin,
    reference_spin_profile,
)
from .probabilistic_classify import (
    ProbabilisticOrbitClassification,
    classify_orbits_probabilistic,
    measurement_uncertainties,
)

# Set up the package logger as soon as lanfear is imported (default WARNING).
# Control it from a calling script with lanfear.set_verbosity("INFO").
_configure()

__all__ = [
    "ParticleSystem",
    "HarmonicPatternSpeed",
    "BarRegion",
    "Frame",
    "SpinReference",
    "ProfileReference",
    "reference_spin_profile",
    "ReferenceSpec",
    "RotationSense",
    "ROTATION_SENSE_NAMES",
    "DEFAULT_COHERENCE_MIN",
    "DEFAULT_PERPENDICULAR",
    "reference_spin",
    "BinaryProperties",
    "binary_properties",
    "influence_radius",
    "SCFPotential",
    "MiyamotoNagaiBasisPotential",
    "AzimuthalHarmonicPotential",
    "HarmonicSymmetry",
    "HarmonicAmplitudes",
    "HarmonicTruncationSweep",
    "BarStrength",
    "harmonic_amplitudes",
    "bar_strength",
    "SYMMETRIES",
    "MultiComponentPotential",
    "ComponentSpec",
    "ComponentInfo",
    "scf_component",
    "mn_basis_component",
    "azimuthal_harmonic_component",
    "ValidationResult",
    "TruncationSweep",
    "OrbitResults",
    "ParticleTrajectory",
    "SUMMARY_COLUMNS",
    "analyse_family",
    "analyse_states",
    "classify_orbits",
    "OrbitClass",
    "OrbitShape",
    "BoxletType",
    "OrbitSense",
    "PatternResonance",
    "Regularity",
    "FamilyRule",
    "FAMILY_TABLE",
    "assign_families",
    "particle_weights",
    "adaptive_inner_outer_cut",
    "DEFAULT_INNER_OUTER_RATIO",
    "OrbitClassification",
    "ClassificationComparison",
    "ClassFractions",
    "CLASS_NAMES",
    "FAMILY_HIERARCHY",
    "DEFAULT_PALETTE",
    "DEFAULT_LINESTYLE",
    "DEFAULT_HATCHING",
    "CONDENSE_MAX_LEVELS",
    "SHAPE_NAMES",
    "BOXLET_TYPE_NAMES",
    "SENSE_NAMES",
    "PATTERN_RESONANCE_NAMES",
    "REGULARITY_NAMES",
    "ProbabilisticOrbitClassification",
    "classify_orbits_probabilistic",
    "measurement_uncertainties",
    "pattern_speed_sensitivity",
    "PatternSpeedSensitivity",
    "set_verbosity",
    "get_logger",
    "print_package_info",
    "_core",
]

__version__ = "1.5.1"

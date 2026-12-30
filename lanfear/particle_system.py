"""Particle data container and Gadget-3/4 HDF5 reader.

A :class:`ParticleSystem` holds positions, velocities, masses, IDs and a
per-particle species label. It knows how to load a Gadget-3/4 HDF5 snapshot
(whole, or only a list of particle IDs, streamed in chunks so a selection from
a snapshot too large for memory still loads; a selection from a periodic box is
unwrapped across the box edges; everything is converted to physical units),
recentre and align the system, estimate the pattern speed of a tumbling figure,
and hand off the field (non-BH) particles to the SCF potential in
Hernquist-Ostriker (HO) units.

HO units: ``G = M_field = scale_radius = 1``. The scale radius is estimated from
the field half-mass radius as ``r_half / (1 + sqrt(2))`` (exact for a Hernquist
profile), and the mass unit is the total field (non-BH) mass.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterator, Optional, Tuple

import numpy as np

from . import _core
from ._logging import get_logger

logger = get_logger(__name__)

# Gravitational constant in the default Gadget unit system (kpc, 1e10 Msun,
# km/s); matches SCFPotential.DEFAULT_G in potential.py.
_DEFAULT_G = 43009.1

# Fraction of all particles in the central sphere searched for black holes, to
# centre on them (ParticleSystem.recentre) and to find the central binary
# (lanfear.binary.binary_properties).
_BH_SPHERE_FRAC = 0.10

# Gadget PartType -> species label used throughout the code.
_PARTTYPE_TO_SPECIES = {
    "PartType0": "GAS",
    "PartType1": "DM",
    "PartType2": "DISK",
    "PartType3": "BULGE",
    "PartType4": "STAR",
    "PartType5": "BH",
}

# Rows read from the snapshot per chunk (about 200 MB of positions and
# velocities).
_READ_CHUNK = 1 << 22


# Default (a, h) exponents converting a Gadget field to physical units, for
# datasets without their own a_scaling/h_scaling attributes.
_PHYSICAL_SCALING = {
    "Coordinates": (1.0, -1.0),
    "Velocities": (0.5, 0.0),
    "Masses": (0.0, -1.0),
}


@dataclass(frozen=True)
class _Cosmology:
    """Scale factor and Hubble parameter of a snapshot.

    Both are 1 for a non-cosmological snapshot, which makes the conversion to
    physical units the identity.

    Parameters
    ----------
    scale_factor : float, optional
        Cosmological scale factor ``a`` of the snapshot.
    hubble_param : float, optional
        Dimensionless Hubble parameter ``h``.
    """

    scale_factor: float = 1.0
    hubble_param: float = 1.0

    def factor(self, name: str, attrs=None) -> float:
        """Factor converting a stored field to physical units.

        Parameters
        ----------
        name : str
            ``"Coordinates"``, ``"Velocities"`` or ``"Masses"``.
        attrs : h5py.AttributeManager, optional
            The dataset's attributes; their ``a_scaling`` and ``h_scaling``
            exponents (written by Gadget-4; Gadget-3 has none) override the
            defaults.

        Returns
        -------
        factor : float
            ``a**a_scaling * h**h_scaling``.
        """
        a_exp, h_exp = _PHYSICAL_SCALING[name]
        if attrs is not None:
            a_exp = float(attrs.get("a_scaling", a_exp))
            h_exp = float(attrs.get("h_scaling", h_exp))
        return self.scale_factor**a_exp * self.hubble_param**h_exp


def _header_is_comoving(header: dict, filename: str) -> bool:
    """Whether a Gadget-2/3 header describes a comoving integration.

    These headers have no ``ComovingIntegrationOn`` flag. A comoving run writes
    ``Redshift = 1 / Time - 1`` and a non-comoving one ``Redshift = 0`` (with
    ``Time`` a time), and cosmological runs have ``Omega0 > 0``; a run is taken
    to be comoving when both hold. ``Time = 1`` with ``Redshift = 0`` fits
    either and is taken as comoving (with a warning).

    Parameters
    ----------
    header : dict
        The ``Header`` attributes.
    filename : str
        Snapshot path, for the log messages.

    Returns
    -------
    comoving : bool
        Whether the snapshot is from a comoving integration.
    """
    a = header.get("Time", None)
    z = header.get("Redshift", None)
    if a is None or z is None or float(a) <= 0.0:
        return False
    if float(header.get("Omega0", 1.0)) <= 0.0:
        return False
    if not np.isclose(float(z), 1.0 / float(a) - 1.0, rtol=1e-6, atol=1e-8):
        return False
    if float(z) == 0.0:
        logger.warning(
            f"{filename}: Time = 1 and Redshift = 0 fit both a comoving run at "
            f"a = 1 and a non-comoving one at t = 1; taking it as comoving (pass "
            f"cosmological=False otherwise)"
        )
    return True


def _read_header(
    filename: str,
    periodic: Optional[bool],
    cosmological: Optional[bool],
) -> Tuple[Optional[np.ndarray], Optional[_Cosmology]]:
    """Read the periodic box size and cosmology of a Gadget-3/4 HDF5 snapshot.

    Parameters
    ----------
    filename : str
        Path to the Gadget-3/4 HDF5 snapshot file.
    periodic : bool, optional
        Whether the snapshot is periodic. ``None`` detects it from the
        ``PERIODIC`` compile-time option Gadget-4 records in the ``Config``
        group. A snapshot without that group (e.g. Gadget-3) is taken to be
        periodic if it is cosmological and has a positive ``BoxSize``.
    cosmological : bool, optional
        Whether the snapshot comes from a comoving integration. ``None``
        detects it from the ``ComovingIntegrationOn`` run-time parameter
        Gadget-4 records in the ``Parameters`` group. A snapshot without that
        group (e.g. Gadget-3) is taken to be comoving if its header has
        ``Redshift = 1 / Time - 1`` and ``Omega0 > 0``.

    Returns
    -------
    box_size : numpy.ndarray or None
        (3,) physical box side lengths from the header ``BoxSize`` (a scalar is
        applied to every axis), or ``None`` if the snapshot is not periodic.
    cosmology : _Cosmology or None
        The scale factor (header ``Time``) and Hubble parameter
        (``HubbleParam``) of a cosmological snapshot, or ``None`` if the
        snapshot is not cosmological.

    Raises
    ------
    ValueError
        If the snapshot is periodic but the header has no positive ``BoxSize``,
        or cosmological but has no ``Time`` or ``HubbleParam``.
    """
    import h5py

    with h5py.File(filename, "r") as f:
        header = dict(f["Header"].attrs) if "Header" in f else {}
        parameters = dict(f["Parameters"].attrs) if "Parameters" in f else None
        config = dict(f["Config"].attrs) if "Config" in f else None
    box = header.get("BoxSize", None)
    if cosmological is None:
        if parameters is not None and "ComovingIntegrationOn" in parameters:
            cosmological = bool(parameters["ComovingIntegrationOn"])
        else:
            cosmological = _header_is_comoving(header, filename)
            logger.debug(
                f"{filename} has no ComovingIntegrationOn parameter; inferred "
                f"cosmological={cosmological} from the header"
            )
    if periodic is None:
        if config is not None:
            periodic = "PERIODIC" in config
        else:
            periodic = bool(
                cosmological
                and box is not None
                and np.all(np.asarray(box, dtype=np.float64) > 0.0)
            )
            logger.debug(
                f"{filename} has no Config group; inferred periodic={periodic}"
            )
    cosmology = None
    if cosmological:
        # Gadget-4 keeps HubbleParam in Parameters; Gadget-3 in the Header.
        a = header.get("Time", None)
        h = (parameters or {}).get("HubbleParam", header.get("HubbleParam", None))
        if a is None or h is None:
            raise ValueError(
                f"Cosmological snapshot {filename} has no Time (scale factor) "
                f"or HubbleParam"
            )
        cosmology = _Cosmology(scale_factor=float(a), hubble_param=float(h))
        logger.info(
            f"Converting to physical units: a = {cosmology.scale_factor:.6g}, "
            f"h = {cosmology.hubble_param:.6g}"
        )
    if not periodic:
        return None, cosmology
    if box is None or np.any(np.asarray(box, dtype=np.float64) <= 0.0):
        raise ValueError(f"Periodic snapshot {filename} has no positive BoxSize")
    box = np.broadcast_to(np.asarray(box, dtype=np.float64), (3,)).copy()
    if cosmology is not None:
        box *= cosmology.factor("Coordinates")
    return box, cosmology


def _unwrap_periodic(pos: np.ndarray, mass: np.ndarray, box_size: np.ndarray) -> None:
    """Make a selection from a periodic box contiguous, in place.

    Each axis is wrapped to within half a box of the mass-weighted circular
    mean of the positions, which, unlike the plain mean, is not dragged
    towards the box centre by particles split across an edge. A system smaller
    than half the box then has no particle on the far side of an edge, so
    distances, centring and the potential fit need no minimum-image
    convention. Positions keep their snapshot frame (modulo the box size).

    Parameters
    ----------
    pos : numpy.ndarray
        (N, 3) positions, modified in place.
    mass : numpy.ndarray
        (N,) masses weighting the circular mean.
    box_size : numpy.ndarray
        (3,) box side lengths.
    """
    phase = 2.0 * np.pi * pos / box_size
    angle = np.arctan2(mass @ np.sin(phase), mass @ np.cos(phase))
    reference = np.mod(angle * box_size / (2.0 * np.pi), box_size)
    pos -= reference
    pos += 0.5 * box_size
    np.mod(pos, box_size, out=pos)
    pos += reference - 0.5 * box_size
    logger.debug(f"Unwrapped the periodic box about {reference}")
    extent = np.ptp(pos, axis=0)
    if np.any(extent > 0.5 * box_size):
        logger.warning(
            f"The particles span {np.round(extent / box_size, 3)} of the box "
            f"along each axis; a system wider than half the box cannot be "
            f"unwrapped unambiguously"
        )


def _read_physical(grp, name: str, start: int, stop: int, keep, to_physical: dict):
    """Read the kept rows of one block of a dataset, in physical units.

    Parameters
    ----------
    grp : h5py.Group
        The ``PartTypeX`` group.
    name : str
        Dataset name.
    start, stop : int
        Row range of the block.
    keep : numpy.ndarray or slice
        Rows of the block to keep.
    to_physical : dict
        Physical-unit conversion factor of each dataset.

    Returns
    -------
    values : numpy.ndarray
        The kept rows as float64, in physical units.
    """
    values = np.asarray(grp[name][start:stop], dtype=np.float64)[keep]
    if to_physical[name] != 1.0:
        values *= to_physical[name]
    return values


def _read_block(
    grp,
    start: int,
    stop: int,
    wanted: Optional[np.ndarray],
    const: Optional[float],
    to_physical: dict,
    label: str,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Read the selected rows of one block of a particle group.

    The ``ParticleIDs`` of the block are read first, so the other datasets are
    only read for blocks holding a requested particle.

    Parameters
    ----------
    grp : h5py.Group
        The ``PartTypeX`` group.
    start, stop : int
        Row range of the block.
    wanted : numpy.ndarray or None
        Sorted requested IDs, in the group's ID dtype; ``None`` keeps every row.
    const : float or None
        Physical mass of every particle of a group without ``Masses``; ``None``
        if the group has per-particle masses.
    to_physical : dict
        Physical-unit conversion factor of each dataset.
    label : str
        Species label of the group.

    Returns
    -------
    block : tuple of numpy.ndarray or None
        ``(pos, vel, mass, ids, species)`` of the kept rows in physical units,
        or ``None`` if no row of the block was requested.
    """
    if "ParticleIDs" in grp:
        chunk_ids = np.asarray(grp["ParticleIDs"][start:stop])
    else:
        chunk_ids = np.arange(start, stop, dtype=np.int64)
    keep = slice(None)
    if wanted is not None:
        # Membership by binary search in the sorted request.
        at = np.searchsorted(wanted, chunk_ids)
        at[at == len(wanted)] = 0
        keep = np.flatnonzero(wanted[at] == chunk_ids)
        if keep.size == 0:
            return None
    if const is None:
        m = _read_physical(grp, "Masses", start, stop, keep, to_physical)
    else:
        m = np.full(stop - start, const, dtype=np.float64)[keep]
    return (
        _read_physical(grp, "Coordinates", start, stop, keep, to_physical),
        _read_physical(grp, "Velocities", start, stop, keep, to_physical),
        m,
        chunk_ids[keep],
        np.full(len(m), label),
    )


# Per-process state of a parallel reader: its file handle and requested IDs.
_READ_WORKER_STATE: dict = {}


def _init_read_worker(filename: str, wanted: dict) -> None:
    """Open the snapshot in a parallel-reader worker process.

    Parameters
    ----------
    filename : str
        Path to the snapshot.
    wanted : dict
        Sorted requested IDs (or ``None``) of each ``PartTypeX`` group.
    """
    import h5py

    _READ_WORKER_STATE["file"] = h5py.File(filename, "r")
    _READ_WORKER_STATE["wanted"] = wanted


def _read_block_in_worker(key, start, stop, const, to_physical, label):
    """Read one block in a parallel-reader worker; see :func:`_read_block`."""
    grp = _READ_WORKER_STATE["file"][key]
    wanted = _READ_WORKER_STATE["wanted"][key]
    return _read_block(grp, start, stop, wanted, const, to_physical, label)


def _iter_blocks_parallel(
    filename: str, tasks: list, wanted: dict, n_workers: int
) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Read blocks in worker processes, yielding them in snapshot order.

    h5py serialises every call, so separate processes (each with its own
    read-only handle) are used instead of threads. Results are yielded in task
    order, so the output matches a serial read. Workers are spawned rather
    than forked, since a fork can copy a held lock into the child. At most
    ``2 * n_workers`` blocks are in flight.

    Parameters
    ----------
    filename : str
        Path to the snapshot.
    tasks : list of tuple
        ``(key, start, stop, const, to_physical, label)`` of each block, in
        snapshot order.
    wanted : dict
        Sorted requested IDs (or ``None``) of each group.
    n_workers : int
        Number of worker processes.

    Yields
    ------
    pos, vel, mass, ids, species : numpy.ndarray
        As in :func:`_iter_gadget_hdf5`.
    """
    import itertools
    import multiprocessing
    from collections import deque
    from concurrent.futures import ProcessPoolExecutor

    todo = iter(tasks)
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_read_worker,
        initargs=(filename, wanted),
    ) as pool:
        pending = deque(
            pool.submit(_read_block_in_worker, *task)
            for task in itertools.islice(todo, 2 * n_workers)
        )
        try:
            while pending:
                block = pending.popleft().result()
                task = next(todo, None)
                if task is not None:
                    pending.append(pool.submit(_read_block_in_worker, *task))
                if block is not None:
                    yield block
        finally:
            # Abandoned early (consumer stopped or a worker raised): drop the
            # queued blocks; the pool then waits for the running ones.
            for future in pending:
                future.cancel()


def _iter_gadget_hdf5(
    filename: str,
    ids: Optional[np.ndarray] = None,
    chunk_size: int = _READ_CHUNK,
    cosmology: Optional[_Cosmology] = None,
    n_workers: int = 1,
) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Yield the particles of a Gadget-3/4 HDF5 snapshot chunk by chunk.

    Each ``PartTypeX`` group with ``Coordinates`` is read in blocks of
    ``chunk_size`` rows. If ``ids`` is given, the ``ParticleIDs`` of a block
    are read first and only the matching rows are kept, so the full snapshot is
    never held in memory: the cost is one block per reader plus the selected
    particles. Positions, velocities and masses are converted to physical
    units. With ``n_workers > 1`` the blocks are read by that many processes
    (see :func:`_iter_blocks_parallel`), with the same output.

    Parameters
    ----------
    filename : str
        Path to the Gadget-3/4 HDF5 snapshot file.
    ids : numpy.ndarray, optional
        Sorted, unique particle IDs to keep. ``None`` keeps every particle.
    chunk_size : int, optional
        Rows read per block.
    cosmology : _Cosmology, optional
        Scale factor and Hubble parameter converting the stored values to
        physical units; ``None`` (default) for a non-cosmological snapshot,
        which is already physical.
    n_workers : int, optional
        Number of processes reading blocks (default 1: read serially).

    Yields
    ------
    pos, vel, mass, ids, species : numpy.ndarray
        The selected rows of one block (blocks without any are skipped), in
        physical units and snapshot order, as in :class:`ParticleSystem`.
    """
    import h5py

    if cosmology is None:
        cosmology = _Cosmology()
    tasks, wanted = [], {}
    with h5py.File(filename, "r") as f:
        mass_table = None
        if "Header" in f:
            mass_table = f["Header"].attrs.get("MassTable", None)
        for key in f.keys():
            if not key.startswith("PartType"):
                continue
            grp = f[key]
            if "Coordinates" not in grp:
                continue
            n = grp["Coordinates"].shape[0]
            label = _PARTTYPE_TO_SPECIES.get(key, key)
            has_ids = "ParticleIDs" in grp
            const = None
            if "Masses" not in grp:
                ptype = int(key.replace("PartType", ""))
                const = mass_table[ptype] if mass_table is not None else 0.0
                const *= cosmology.factor("Masses")
            to_physical = {
                name: cosmology.factor(name, grp[name].attrs)
                for name in ("Coordinates", "Velocities", "Masses")
                if name in grp
            }
            wanted[key] = None
            if ids is not None:
                # Compare in the snapshot's own ID dtype (often uint32/uint64),
                # dropping requested IDs that dtype cannot hold.
                cast = ids.astype(grp["ParticleIDs"].dtype if has_ids else np.int64)
                wanted[key] = np.sort(cast[cast.astype(ids.dtype) == ids])
            for start in range(0, n, chunk_size):
                stop = min(start + chunk_size, n)
                tasks.append((key, start, stop, const, to_physical, label))

        n_workers = max(1, min(n_workers, len(tasks)))
        if n_workers == 1:
            for key, start, stop, const, to_physical, label in tasks:
                block = _read_block(
                    f[key], start, stop, wanted[key], const, to_physical, label
                )
                if block is not None:
                    yield block
            return
    # The parent's handle is closed before the workers open their own.
    yield from _iter_blocks_parallel(filename, tasks, wanted, n_workers)


def _as_pattern_speed(value) -> np.ndarray:
    """Normalise a user-supplied pattern speed to an angular-velocity vector.

    Parameters
    ----------
    value : None, str, float or array-like of float
        ``None`` or ``"none"`` (any case) for no figure rotation; a scalar for
        rotation about the z axis;
        or a (3,) angular-velocity vector. Physical units (velocity unit /
        length unit, e.g. km/s/kpc).

    Returns
    -------
    omega : numpy.ndarray
        (3,) angular-velocity vector (all zero for no rotation).

    Raises
    ------
    ValueError
        If ``value`` is an unrecognised string, has the wrong shape, or is not
        finite.
    """
    if value is None:
        return np.zeros(3)
    if isinstance(value, str):
        if value.lower() == "none":
            return np.zeros(3)
        raise ValueError(
            f"pattern_speed must be 'estimate', 'none', a number or a (3,) "
            f"vector, got {value!r}"
        )
    omega = np.asarray(value, dtype=np.float64)
    if omega.ndim == 0:
        omega = np.array([0.0, 0.0, float(omega)])
    if omega.shape != (3,) or not np.all(np.isfinite(omega)):
        raise ValueError(
            f"pattern_speed must be a finite number or (3,) vector, got {value!r}"
        )
    return omega.copy()


def _gaussian_window(r: np.ndarray, radius: float) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth radial window ``g(r) = exp(-r^2 / (2 R^2))`` and its slope.

    Depends on position only, and falls smoothly to zero rather than cutting
    particles off at a hard edge (see :func:`_windowed_pattern_speed`).

    Parameters
    ----------
    r : numpy.ndarray
        (N,) radii from the origin.
    radius : float
        Window scale ``R``, in the same units as ``r``.

    Returns
    -------
    window : numpy.ndarray
        (N,) ``g(r)``.
    slope : numpy.ndarray
        (N,) ``dg/dr``.
    """
    s = r / radius
    window = np.exp(-0.5 * s**2)
    return window, -s / radius * window


def _windowed_principal_axes(
    unit: np.ndarray, weight: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Principal axes of the weighted shape tensor ``sum weight u u^T``.

    Parameters
    ----------
    unit : numpy.ndarray
        (N, 3) unit position vectors ``u = x / r``.
    weight : numpy.ndarray
        (N,) weights (``m r g(r)`` for the windowed tensor).

    Returns
    -------
    eigenvalues : numpy.ndarray
        (3,) of the tensor normalised to unit trace, descending.
    axes : numpy.ndarray
        (3, 3) principal axes as columns (long, intermediate, short),
        forming a proper rotation so that angular velocities stay vectors.
    """
    tensor = np.einsum("k,ki,kj->ij", weight / weight.sum(), unit, unit)
    vals, vecs = np.linalg.eigh(tensor)
    order = np.argsort(vals)[::-1]  # long, intermediate, short
    vals, vecs = vals[order], vecs[:, order]
    if np.linalg.det(vecs) < 0:
        vecs[:, 2] *= -1
    return vals, vecs


def _windowed_pattern_speed(
    pos: np.ndarray,
    vel: np.ndarray,
    mass: np.ndarray,
    window: np.ndarray,
    window_slope: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Pattern speed from the rate of change of a radially windowed tensor.

    The tensor is ``T = sum m r g(r) u u^T`` (``u = x / r``) with the given
    window ``g``. For a steady figure rotating rigidly at ``Omega``, splitting
    each velocity into ``Omega x x`` plus the rotating-frame velocity ``v'``
    gives ``dT/dt = [Omega x, T] + sum m v' . grad(r g u u^T)``. The second term
    is minus the window-weighted divergence of the steady rotating-frame mass
    flux, and vanishes on average. That needs two things: no particle may be
    selected by its velocity (or by any quantity not conserved in the rotating
    frame, such as the inertial energy), and the window must fall smoothly to
    zero rather than cut particles off at a hard edge, where a flux would cross.

    Parameters
    ----------
    pos, vel : numpy.ndarray
        (N, 3) positions and velocities about the (recentred) origin.
    mass : numpy.ndarray
        (N,) particle masses.
    window : numpy.ndarray
        (N,) smooth window ``g(r)`` at each particle, depending on position only.
    window_slope : numpy.ndarray
        (N,) its radial derivative ``dg/dr`` at each particle.

    Returns
    -------
    omega : numpy.ndarray
        (3,) angular velocity about each principal axis (NaN where undefined).
    sigma : numpy.ndarray
        (3,) Poisson uncertainty of each component.
    eigenvalues : numpy.ndarray
        (3,) of the normalised tensor, descending.
    axes : numpy.ndarray
        (3, 3) principal axes as columns (long, intermediate, short), forming
        a proper rotation.
    n : int
        Number of particles with non-negligible weight.
    """
    r = np.linalg.norm(pos, axis=1)
    # Skip particles where the window is negligible.
    keep = (r > 0) & (window > 1e-10)
    n = int(np.sum(keep))
    nan3 = np.full(3, np.nan)
    if n < 10:
        return nan3, nan3.copy(), nan3.copy(), np.eye(3), n
    p, v, m, r = pos[keep], vel[keep], mass[keep], r[keep]
    g, dg_dr = window[keep], window_slope[keep]
    weight = m * r * g
    weight_sum = weight.sum()  # normalise so the eigenvalues sum to 1
    u = p / r[:, None]

    vals, vecs = _windowed_principal_axes(u, weight)

    # Unit vectors, radial and transverse velocities in the principal frame.
    u_p = u @ vecs
    v_p = v @ vecs
    v_radial = np.sum(u_p * v_p, axis=1)
    v_transverse = v_p - u_p * v_radial[:, None]
    radial_factor = m * (g + r * dg_dr) * v_radial / weight_sum
    transverse_factor = m * g / weight_sum

    omega = nan3.copy()
    sigma = nan3.copy()
    for i, j, k in ((1, 2, 0), (2, 0, 1), (0, 1, 2)):
        contribution = radial_factor * u_p[:, i] * u_p[:, j] + transverse_factor * (
            v_transverse[:, i] * u_p[:, j] + u_p[:, i] * v_transverse[:, j]
        )
        rate = contribution.sum()
        rate_error = np.sqrt(n * np.var(contribution, ddof=1))
        gap = vals[i] - vals[j]
        if gap != 0.0:
            omega[k] = rate / gap
            sigma[k] = rate_error / abs(gap)
    return omega, sigma, vals, vecs, n


def _rotate_uncertainty(rotation: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Per-component uncertainty of a rotated vector with independent errors.

    For ``y = R x`` with independent component errors ``sigma_x``,
    ``sigma_y,i = sqrt(sum_j R_ij^2 sigma_x,j^2)``. A NaN (undefined) input
    component propagates to every output component it contributes to.

    Parameters
    ----------
    rotation : numpy.ndarray
        (3, 3) rotation matrix ``R``.
    sigma : numpy.ndarray
        (3,) 1-sigma uncertainties of the components of ``x``.

    Returns
    -------
    sigma_rotated : numpy.ndarray
        (3,) 1-sigma uncertainties of the components of ``R x``.
    """
    weights = np.asarray(rotation, dtype=np.float64) ** 2
    sigma_sq = np.asarray(sigma, dtype=np.float64) ** 2
    # Exactly-zero weights must not turn an undefined component into NaN.
    terms = np.where(weights > 0.0, weights * sigma_sq[None, :], 0.0)
    return np.sqrt(terms.sum(axis=1))


@dataclass
class HarmonicPatternSpeed:
    """Pattern speed of one azimuthal harmonic of the density, shell by shell.

    From :meth:`ParticleSystem.harmonic_pattern_speed`. In each smooth
    cylindrical shell ``w(R)``, the harmonic ``c_m = sum mu w e^{-i m phi}`` and
    its exact rate of change (from the velocities) give the angular speed and
    growth rate of the m-fold pattern there.

    Parameters
    ----------
    m : int
        Azimuthal order.
    radius : numpy.ndarray
        (n,) shell radii (physical units, cylindrical).
    pattern_speed : numpy.ndarray
        (n,) angular speed ``Omega_m`` of the m-fold pattern about +z
        (physical units; positive is counter-clockwise seen from +z).
    uncertainty : numpy.ndarray
        (n,) Poisson 1-sigma uncertainty of ``pattern_speed``.
    growth_rate : numpy.ndarray
        (n,) ``d ln |c_m| / dt``: positive while the pattern strengthens.
    growth_uncertainty : numpy.ndarray
        (n,) its Poisson 1-sigma uncertainty.
    amplitude : numpy.ndarray
        (n,) windowed ``|c_m| / c_0`` (A_m / A_0 in the shell).
    noise : numpy.ndarray
        (n,) amplitude expected from shot noise alone. Where ``amplitude`` is
        not well above it the pattern, and so its speed, is not defined.
    phase : numpy.ndarray
        (n,) azimuth of the m-fold density maximum (radians, in
        ``(-pi/m, pi/m]``).
    n_particles : numpy.ndarray
        (n,) particles with non-negligible weight in each shell.
    """

    m: int
    radius: np.ndarray
    pattern_speed: np.ndarray
    uncertainty: np.ndarray
    growth_rate: np.ndarray
    growth_uncertainty: np.ndarray
    amplitude: np.ndarray
    noise: np.ndarray
    phase: np.ndarray
    n_particles: np.ndarray

    def significant(self, significance: float = 3.0) -> np.ndarray:
        """Shells whose pattern stands above shot noise (``amplitude > significance * noise``)."""
        return np.isfinite(self.pattern_speed) & (
            self.amplitude > significance * self.noise
        )

    def plot(self, axes=None, significance: float = 3.0):
        """Plot the pattern speed (with errors) and the amplitude against radius.

        Shells below ``significance`` times the noise are drawn hollow.

        Parameters
        ----------
        axes : pair of matplotlib.axes.Axes, optional
            ``(ax_speed, ax_amplitude)``. A new 1x2 figure is created if omitted.
        significance : float, optional
            Threshold for drawing a shell filled.

        Returns
        -------
        axes : numpy.ndarray of matplotlib.axes.Axes
        """
        import matplotlib.pyplot as plt

        if axes is None:
            _, axes = plt.subplots(1, 2, figsize=(10, 4))
        ax_speed, ax_amplitude = axes
        good = self.significant(significance)
        for mask, face in ((good, None), (~good, "none")):
            ax_speed.errorbar(
                self.radius[mask],
                self.pattern_speed[mask],
                yerr=self.uncertainty[mask],
                fmt="o",
                mfc=face,
                color="C0",
                capsize=2,
            )
        ax_speed.set_xscale("log")
        ax_speed.set_xlabel("$R$")
        ax_speed.set_ylabel(rf"$\Omega_{{{self.m}}}$")
        ax_amplitude.plot(
            self.radius, self.amplitude, "o-", label=rf"$A_{{{self.m}}}/A_0$"
        )
        ax_amplitude.plot(self.radius, self.noise, "k--", lw=1, label="shot noise")
        ax_amplitude.set_xscale("log")
        ax_amplitude.set_xlabel("$R$")
        ax_amplitude.legend()
        ax_speed.figure.tight_layout()
        return np.asarray([ax_speed, ax_amplitude], dtype=object)


@dataclass
class BarRegion:
    """The bar's pattern speed and extent from the m = 2 pattern-speed profile.

    From :meth:`ParticleSystem.bar_region`.

    Parameters
    ----------
    pattern_speed : float
        The bar's angular speed about +z (physical units): the
        inverse-variance mean of ``Omega_2`` over the plateau shells at or
        inside the amplitude peak, where the bar dominates. Shells further out
        overlap the (usually slower) spiral arms beyond the bar's end.
    uncertainty : float
        Its 1-sigma uncertainty: the smallest single-shell uncertainty among
        those shells (the shells overlap, so combining them as independent
        would understate it), scaled up by ``sqrt(chi^2 / dof)`` of the shells
        about the mean when they disagree by more than their errors allow (so
        a residual trend with radius shows up here).
    plateau_radius : float
        Outermost radius, moving out from the m = 2 amplitude maximum, where
        ``Omega_2`` still agrees with the bar's -- the end of the rigidly
        rotating region (beyond it, spiral arms rotate more slowly).
    phase_constant_radius : float
        Outermost radius, moving out from the maximum, where the m = 2 phase
        stays within the tolerance -- the geometric end of the bar.
    peak_radius : float
        Radius of the m = 2 amplitude maximum.
    strength : float
        Windowed A_2 / A_0 there.
    significant : bool
        Whether a bar was detected: the maximum stands above shot noise and the
        pattern speed above its uncertainty (both by ``significance``). If not,
        the other fields are not meaningful.
    profile : HarmonicPatternSpeed
        The profile the region was read from.
    """

    pattern_speed: float
    uncertainty: float
    plateau_radius: float
    phase_constant_radius: float
    peak_radius: float
    strength: float
    significant: bool
    profile: HarmonicPatternSpeed


def _harmonic_shell(
    R: np.ndarray,
    azimuth: np.ndarray,
    v_R: np.ndarray,
    v_phi: np.ndarray,
    mass: np.ndarray,
    window: np.ndarray,
    window_slope: np.ndarray,
    m: int,
) -> Tuple[float, float, float, float, float, float, float, int]:
    """Pattern speed and growth of the m-th harmonic in one smooth shell.

    With ``c = sum mu w e^{-i m phi}``, the exact rate of change is
    ``dc/dt = sum mu [w' v_R - i m w v_phi / R] e^{-i m phi}``. For a pattern
    rotating rigidly at ``Omega`` and growing at ``gamma``,
    ``dc/dt / c = gamma - i m Omega``. Each particle's share of
    ``dc/dt / c`` gives the Poisson uncertainties. No particle is selected by
    its velocity and the window is smooth, so (as for
    :func:`_windowed_pattern_speed`) the rotating-frame flux averages away.

    Returns
    -------
    omega, sigma_omega, growth, sigma_growth, amplitude, noise, phase : float
    n : int
    """
    keep = (window > 1e-10) & (R > 0)
    n = int(np.sum(keep))
    if n < 10:
        nan = float("nan")
        return nan, nan, nan, nan, nan, nan, nan, n
    R, azimuth, v_R, v_phi = R[keep], azimuth[keep], v_R[keep], v_phi[keep]
    mw = mass[keep] * window[keep]
    phase_factor = np.exp(-1j * m * azimuth)
    c = np.sum(mw * phase_factor)
    c0 = mw.sum()
    rate = mass[keep] * (window_slope[keep] * v_R - 1j * m * window[keep] * v_phi / R)
    share = rate * phase_factor / c  # each particle's share of dc/dt / c
    omega_k = -share.imag / m
    growth_k = share.real
    return (
        float(omega_k.sum()),
        float(np.sqrt(n * np.var(omega_k, ddof=1))),
        float(growth_k.sum()),
        float(np.sqrt(n * np.var(growth_k, ddof=1))),
        float(abs(c) / c0),
        float(np.sqrt(np.sum(mw**2)) / c0),
        float(-np.angle(c) / m),
        n,
    )


@dataclass(frozen=True, eq=False)
class Frame:
    """The analysis frame of a :class:`ParticleSystem`, relative to its input.

    The input frame is the coordinates the system was created with (for a
    loaded snapshot, as read and converted to physical units). A point in the
    input frame maps to the analysis frame as::

        x = rotation @ (x_input - centre)
        v = rotation @ (v_input - velocity)

    :meth:`ParticleSystem.recentre`, :meth:`~ParticleSystem.align` and
    :meth:`~ParticleSystem.orient_axes` update it as they move the particles,
    so quantities computed in different sessions can be checked to refer to
    the same frame (:meth:`matches`).

    Parameters
    ----------
    centre : numpy.ndarray
        (3,) input-frame position of the analysis-frame origin.
    velocity : numpy.ndarray
        (3,) input-frame velocity of the analysis-frame origin.
    rotation : numpy.ndarray
        (3, 3) proper rotation from input-frame to analysis-frame components.
    """

    centre: np.ndarray
    velocity: np.ndarray
    rotation: np.ndarray

    def __post_init__(self) -> None:
        """Store the arrays as read-only float64 copies."""
        for name, shape in (("centre", (3,)), ("velocity", (3,)), ("rotation", (3, 3))):
            value = np.array(getattr(self, name), dtype=np.float64)
            if value.shape != shape:
                raise ValueError(
                    f"Frame.{name} must have shape {shape}, got {value.shape}"
                )
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    @classmethod
    def identity(cls) -> "Frame":
        """The input frame itself.

        Returns
        -------
        frame : Frame
            Zero centre and velocity, identity rotation.
        """
        return cls(np.zeros(3), np.zeros(3), np.eye(3))

    def shifted(self, position: np.ndarray, velocity: np.ndarray) -> "Frame":
        """The frame after subtracting a shift given in this frame.

        Parameters
        ----------
        position, velocity : numpy.ndarray
            (3,) shift subtracted from positions and velocities, in this
            frame's components.

        Returns
        -------
        frame : Frame
            The shifted frame.
        """
        return Frame(
            self.centre + self.rotation.T @ np.asarray(position, dtype=np.float64),
            self.velocity + self.rotation.T @ np.asarray(velocity, dtype=np.float64),
            self.rotation,
        )

    def rotated(self, rotation: np.ndarray) -> "Frame":
        """The frame after rotating its components by ``rotation``.

        Parameters
        ----------
        rotation : numpy.ndarray
            (3, 3) rotation applied to this frame's components.

        Returns
        -------
        frame : Frame
            The rotated frame.
        """
        return Frame(self.centre, self.velocity, np.asarray(rotation) @ self.rotation)

    def to_frame(self, pos: np.ndarray, vel: Optional[np.ndarray] = None):
        """Map input-frame positions (and velocities) into this frame.

        Parameters
        ----------
        pos : numpy.ndarray
            (..., 3) input-frame positions.
        vel : numpy.ndarray, optional
            (..., 3) input-frame velocities.

        Returns
        -------
        pos : numpy.ndarray
            (..., 3) positions in this frame.
        vel : numpy.ndarray
            (..., 3) velocities in this frame; only returned if ``vel`` is
            given.
        """
        out = (np.asarray(pos) - self.centre) @ self.rotation.T
        if vel is None:
            return out
        return out, (np.asarray(vel) - self.velocity) @ self.rotation.T

    def from_frame(self, pos: np.ndarray, vel: Optional[np.ndarray] = None):
        """Map positions (and velocities) in this frame back to the input frame.

        Parameters
        ----------
        pos : numpy.ndarray
            (..., 3) positions in this frame.
        vel : numpy.ndarray, optional
            (..., 3) velocities in this frame.

        Returns
        -------
        pos : numpy.ndarray
            (..., 3) input-frame positions.
        vel : numpy.ndarray
            (..., 3) input-frame velocities; only returned if ``vel`` is given.
        """
        out = np.asarray(pos) @ self.rotation + self.centre
        if vel is None:
            return out
        return out, np.asarray(vel) @ self.rotation + self.velocity

    def matches(self, other: "Frame", rtol: float = 1e-6, atol: float = 1e-9) -> bool:
        """Whether ``other`` is the same frame, to within a tolerance.

        Parameters
        ----------
        other : Frame
            The frame to compare with.
        rtol, atol : float, optional
            Relative and absolute tolerances (see :func:`numpy.allclose`),
            applied to the centre, velocity and rotation separately.

        Returns
        -------
        same : bool
            True if every part agrees.
        """
        return all(
            np.allclose(getattr(self, name), getattr(other, name), rtol=rtol, atol=atol)
            for name in ("centre", "velocity", "rotation")
        )


@dataclass
class ParticleSystem:
    """A collection of simulation particles.

    All arrays are indexed consistently: ``pos``/``vel`` have shape ``(N, 3)``
    and ``mass``/``ids``/``species`` have shape ``(N,)``.

    Parameters
    ----------
    pos : numpy.ndarray
        (N, 3) particle positions.
    vel : numpy.ndarray
        (N, 3) particle velocities.
    mass : numpy.ndarray
        (N,) particle masses.
    ids : numpy.ndarray
        (N,) particle IDs.
    species : numpy.ndarray
        (N,) species labels (e.g. ``"STAR"``, ``"DM"``, ``"BH"``).
    scale_radius : float, optional
        Cached HO scale radius; populated by :meth:`estimate_scale_radius`.
    source_file : str, optional
        Path the system was loaded from; populated by :meth:`from_gadget_hdf5`.
    centring : str, optional
        The ``on``/``centre`` selector last used by :meth:`recentre`; ``None``
        if the system has not been recentred.
    pattern_speed : numpy.ndarray, optional
        (3,) angular velocity of the figure (its pattern speed), in physical
        units (velocity unit / length unit, e.g. km/s/kpc) and in the current
        coordinate frame. Set by :meth:`prepare` (estimated by default, see
        :meth:`estimate_pattern_speed`) and inherited by the potentials built
        from this system, which then rotate rigidly at this rate. ``None``
        (not set) and all-zero both mean a static figure.
    pattern_speed_sigma : numpy.ndarray, optional
        (3,) 1-sigma uncertainty of each component of :attr:`pattern_speed`
        (same units and frame), propagated from the estimator's per-principal-
        axis uncertainties assuming independent errors. Set by :meth:`prepare`
        when the pattern speed is estimated, including when every component was
        below the significance cut and the pattern speed was set to zero (the
        uncertainty then bounds the undetected rotation). ``None`` when the
        pattern speed was given explicitly or not set. NaN components are
        undefined (rotation about an axis of symmetry).
    orientation : str, optional
        The reference :meth:`orient_axes` fixed the axis signs by:
        ``"pattern"`` (+z along the pattern speed) or ``"spin"`` (+z along the
        net angular momentum), and +x along the net ``L_x`` in both cases.
        ``None`` if the axis signs were not fixed (they are then arbitrary).
    box_size : numpy.ndarray, optional
        (3,) side lengths of the periodic box the particles were loaded from,
        along the snapshot's axes; populated by :meth:`from_gadget_hdf5`, which
        has already unwrapped the positions across the box edges. ``None`` for
        a non-periodic snapshot.
    scale_factor : float, optional
        Cosmological scale factor of the snapshot the particles were loaded
        from; populated by :meth:`from_gadget_hdf5`. ``None`` for a
        non-cosmological snapshot.
    frame : Frame, optional
        The current coordinate frame relative to the input frame, kept up to
        date by :meth:`recentre`, :meth:`align` and :meth:`orient_axes`.
        Defaults to the input frame itself (:meth:`Frame.identity`).
    """

    pos: np.ndarray
    vel: np.ndarray
    mass: np.ndarray
    ids: np.ndarray
    species: np.ndarray
    scale_radius: Optional[float] = field(default=None)
    source_file: Optional[str] = field(default=None)
    centring: Optional[str] = field(default=None)
    pattern_speed: Optional[np.ndarray] = field(default=None)
    pattern_speed_sigma: Optional[np.ndarray] = field(default=None)
    orientation: Optional[str] = field(default=None)
    box_size: Optional[np.ndarray] = field(default=None)
    scale_factor: Optional[float] = field(default=None)
    frame: Frame = field(default_factory=Frame.identity)

    # ------------------------------------------------------------------ IO
    @classmethod
    def from_gadget_hdf5(
        cls,
        filename: str,
        ids=None,
        chunk_size: int = _READ_CHUNK,
        periodic: Optional[bool] = None,
        cosmological: Optional[bool] = None,
        n_workers: int = 1,
    ) -> "ParticleSystem":
        """Load a Gadget-3/4 HDF5 snapshot, optionally only the given particle IDs.

        Reads every ``PartTypeX`` group present, taking ``Coordinates``,
        ``Velocities``, ``ParticleIDs`` and masses (per-particle ``Masses`` if
        present, otherwise the constant from the header ``MassTable``).

        Everything is converted to physical units on loading. For a
        cosmological snapshot (scale factor ``a`` = header ``Time``, Hubble
        parameter ``h`` = ``HubbleParam``) each field is multiplied by
        ``a**a_scaling * h**h_scaling``, with the exponents Gadget-4 records on
        each dataset. Gadget-3 records none, so the defaults apply: positions
        comoving in length/h, ``(1, -1)``; velocities stored as
        ``v_pec / sqrt(a)``, ``(0.5, 0)``; masses in mass/h, ``(0, -1)``.
        Velocities are peculiar velocities, without the Hubble flow. A
        non-cosmological snapshot is left as stored. Units stay those of the
        simulation, e.g. kpc, 1e10 Msun and km/s for the Gadget defaults.

        The snapshot is streamed in blocks of ``chunk_size`` rows. With ``ids``,
        only the matching particles are kept from each block, so the memory
        needed is the selection plus one block.

        With ``n_workers > 1`` the blocks are read by that many worker
        processes and reassembled in order, giving the same result as a serial
        read. Peak memory grows by about ``3 * n_workers`` blocks, and starting
        the workers takes about a second, so this pays off for large snapshots,
        especially with ``ids``.

        For a periodic snapshot the positions are unwrapped across the box
        edges, so a system straddling an edge (e.g. a halo near the boundary of
        a cosmological box) comes out contiguous. Each axis is wrapped to
        within half a box of the mass-weighted circular mean of the loaded
        particles, so the selection must be smaller than half the box (a
        warning is logged otherwise). Velocities are unchanged. The box size
        is converted to physical units like the positions.

        Parameters
        ----------
        filename : str
            Path to the Gadget-3/4 HDF5 snapshot file.
        ids : array_like, optional
            Particle IDs to load: values of the ``ParticleIDs`` datasets, not
            positions in the per-type arrays (which halo finders such as Caesar
            often store). Any species; include the black holes' IDs to centre
            on them. Duplicates are ignored and the particles keep
            their snapshot order. ``None`` (default) loads every particle.
        chunk_size : int, optional
            Rows read per block (default ``2**22``).
        periodic : bool, optional
            Whether the snapshot is a periodic box, with side lengths from the
            header ``BoxSize``. ``None`` (default) detects it from the
            ``PERIODIC`` option Gadget-4 records in the ``Config`` group. A
            snapshot without that group (e.g. Gadget-3) is taken to be periodic
            if it is cosmological and has a positive ``BoxSize``.
        cosmological : bool, optional
            Whether the snapshot comes from a comoving integration and needs
            converting to physical units. ``None`` (default) detects it from
            the ``ComovingIntegrationOn`` parameter Gadget-4 records in the
            ``Parameters`` group. A snapshot without that group (e.g. Gadget-3)
            is taken to be comoving if its header has
            ``Redshift = 1 / Time - 1`` and ``Omega0 > 0``, as Gadget-2/3 write
            for comoving runs (``Redshift = 0`` otherwise). The detected
            setting is logged at debug level; pass ``True``/``False`` to
            override it.
        n_workers : int, optional
            Number of processes reading blocks concurrently (default 1: read
            serially in this process). Capped at the number of blocks.

        Returns
        -------
        system : ParticleSystem
            All (selected) particle groups concatenated into a single system.

        Raises
        ------
        ValueError
            If the file contains no particle group with ``Coordinates``, if
            ``ids`` is given but empty, or if none of ``ids`` is in the
            snapshot, if the snapshot is periodic but has no positive
            ``BoxSize``, or if it is cosmological but has no ``Time`` or
            ``HubbleParam``.
        """
        box_size, cosmology = _read_header(filename, periodic, cosmological)
        if ids is not None:
            ids = np.unique(np.asarray(ids).ravel())
            if ids.size == 0:
                raise ValueError("ids is empty; pass None to load every particle")
        chunks = list(
            _iter_gadget_hdf5(
                filename,
                ids=ids,
                chunk_size=chunk_size,
                cosmology=cosmology,
                n_workers=n_workers,
            )
        )

        if not chunks:
            if ids is not None:
                raise ValueError(
                    f"None of the {ids.size} requested IDs are in {filename}"
                )
            raise ValueError(f"No particle groups with Coordinates in {filename}")

        pos, vel, mass, pids, species = zip(*chunks)
        system = cls(
            pos=np.concatenate(pos),
            vel=np.concatenate(vel),
            mass=np.concatenate(mass),
            ids=np.concatenate(pids),
            species=np.concatenate(species),
            source_file=str(filename),
            box_size=box_size,
            scale_factor=None if cosmology is None else cosmology.scale_factor,
        )
        logger.info(f"Loaded {system.n_particles} particles from {filename}")
        if box_size is not None:
            _unwrap_periodic(system.pos, system.mass, box_size)
        if ids is not None and system.n_particles < ids.size:
            logger.warning(
                f"{ids.size - system.n_particles} of the {ids.size} requested IDs "
                f"are not in {filename}"
            )
        labels, counts = np.unique(system.species, return_counts=True)
        breakdown = {str(s): int(c) for s, c in zip(labels, counts)}
        logger.debug(f"Species breakdown: {breakdown}")
        return system

    # -------------------------------------------------------------- slicing
    @property
    def n_particles(self) -> int:
        """Number of particles in the system.

        Returns
        -------
        n : int
            Total particle count.
        """
        return len(self.mass)

    def select(self, mask) -> "ParticleSystem":
        """Return a new ParticleSystem containing the masked particles.

        Parameters
        ----------
        mask : numpy.ndarray or slice
            Boolean mask, integer index array, or slice selecting particles.

        Returns
        -------
        system : ParticleSystem
            A new system holding only the selected particles (carrying over the
            current scale radius, source file, centring, pattern speed and its
            uncertainty, orientation, box size, scale factor and frame).
        """
        # np.asarray would turn a slice into an unusable object array.
        if not isinstance(mask, slice):
            mask = np.asarray(mask)
        return ParticleSystem(
            pos=self.pos[mask],
            vel=self.vel[mask],
            mass=self.mass[mask],
            ids=self.ids[mask],
            species=self.species[mask],
            scale_radius=self.scale_radius,
            source_file=self.source_file,
            centring=self.centring,
            pattern_speed=self.pattern_speed,
            pattern_speed_sigma=self.pattern_speed_sigma,
            orientation=self.orientation,
            box_size=self.box_size,
            scale_factor=self.scale_factor,
            frame=self.frame,
        )

    def random_subset(
        self,
        n: int,
        rng: Optional[np.random.Generator] = None,
    ) -> "ParticleSystem":
        """Return a new ParticleSystem with ``n`` randomly-chosen particles.

        Particles are drawn without replacement and the original ordering is
        preserved. If ``n`` is at least the particle count the whole system is
        returned.

        Parameters
        ----------
        n : int
            Number of particles to keep.
        rng : numpy.random.Generator, optional
            Random generator to draw with. Defaults to a fresh
            ``numpy.random.default_rng()`` (unseeded) if not provided.

        Returns
        -------
        system : ParticleSystem
            A new system holding the sampled particles (carrying over the
            current scale radius).

        Raises
        ------
        ValueError
            If ``n`` is negative.
        """
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}")
        if rng is None:
            rng = np.random.default_rng()
        if n >= self.n_particles:
            return self.select(np.arange(self.n_particles))
        idx = np.sort(rng.choice(self.n_particles, size=int(n), replace=False))
        return self.select(idx)

    def species_mask(self, *labels: str) -> np.ndarray:
        """Boolean mask selecting the given species labels.

        Parameters
        ----------
        *labels : str
            One or more species labels (e.g. ``"STAR"``, ``"DM"``, ``"BH"``).

        Returns
        -------
        mask : numpy.ndarray
            (N,) boolean array, True where the particle species is in ``labels``.
        """
        want = set(labels)
        return np.array([s in want for s in self.species])

    def relabel_species(self, mask, label: str) -> "ParticleSystem":
        """Return a new ParticleSystem with the masked particles' species changed.

        Splits a physically distinct population off a particle type, so that
        :class:`~lanfear.MultiComponentPotential` can fit it with its own basis,
        and it can be integrated or measured as a family of its own. For
        example, to give a classical bulge tagged in the initial conditions an
        SCF component::

            ps = ps.relabel_species(np.isin(ps.ids, bulge_ids), "BULGE")
            pot = lf.MultiComponentPotential.from_particles(
                ps,
                components={
                    "STAR": lf.azimuthal_harmonic_component(symmetry="bisymmetric"),
                    "BULGE": lf.scf_component(n_max=12, l_max=4),
                    "DM": lf.scf_component(n_max=18, l_max=7),
                },
            )

        The new label replaces the old one: ``"STAR"`` no longer includes the
        bulge, so pass ``family=("STAR", "BULGE")`` to
        :func:`~lanfear.analyse_family` to integrate all the stars.

        This is not the way to separate a bar from its disc. Splitting the
        particles does not change their total field, one
        :class:`~lanfear.AzimuthalHarmonicPotential` represents both, all
        components rotate at the same pattern speed, and bar membership is
        ambiguous: a cut only adds edges and noise to both parts.

        Parameters
        ----------
        mask : numpy.ndarray or slice
            Boolean mask, integer index array, or slice selecting particles, as
            for :meth:`select`. Integers are positions in the arrays, not
            particle IDs; select by ID with ``np.isin(ps.ids, ids)``.
        label : str
            The new species label. An existing label merges the particles into
            that species.

        Returns
        -------
        system : ParticleSystem
            A new system with the same particles in the same order, sharing
            this one's other arrays and attributes. This system is unchanged.

        Raises
        ------
        ValueError
            If ``label`` is not a non-empty string, no particles are selected,
            or black holes are involved: ``"BH"`` marks the point masses that
            are kept out of the field, so particles cannot be relabelled to or
            from it.
        """
        if not isinstance(label, str) or not label:
            raise ValueError(f"label must be a non-empty string, got {label!r}")
        if label == "BH":
            raise ValueError("cannot relabel particles as 'BH' (black holes)")
        chosen = np.zeros(self.n_particles, dtype=bool)
        chosen[mask if isinstance(mask, slice) else np.asarray(mask)] = True
        if not chosen.any():
            raise ValueError(f"no particles selected to relabel as '{label}'")
        if np.any(self.species[chosen] == "BH"):
            raise ValueError("cannot relabel black holes ('BH')")
        # np.where widens the string dtype; assigning into the existing array
        # would cut a longer label short ("BULGE" -> "BULG" in a <U4 array).
        species = np.where(chosen, label, self.species)
        old, counts = np.unique(self.species[chosen], return_counts=True)
        breakdown = ", ".join(f"{n} {name}" for name, n in zip(old, counts))
        logger.info(f"Relabelled {breakdown} particles as '{label}'")
        return replace(self, species=species)

    def radius_mask(
        self,
        r_max: float,
        r_min: float = 0.0,
        centre=None,
    ) -> np.ndarray:
        """Boolean mask selecting particles in a radial range.

        Combine with :meth:`select` to integrate only part of the system while
        the potential is built from all of it. For example, to integrate only
        the stars inside ``r``::

            pot = lf.SCFPotential.from_particles(ps)          # all particles
            inner = ps.select(ps.radius_mask(r))           # subset within r
            res = lf.analyse_family(pot, inner, family="STAR")

        Masks combine with the usual boolean operators, e.g.
        ``ps.select(ps.species_mask("STAR") & ps.radius_mask(r))``.

        Parameters
        ----------
        r_max : float
            Upper radius; particles with ``|r - centre| < r_max`` are selected.
        r_min : float, optional
            Lower radius for a shell selection (default 0). Particles with
            ``|r - centre| >= r_min`` are selected.
        centre : array-like of float, optional
            The (3,) reference point. Defaults to the origin (the centre after
            :meth:`prepare`/:meth:`recentre`).

        Returns
        -------
        mask : numpy.ndarray
            (N,) boolean array, True where ``r_min <= |r - centre| < r_max``.
        """
        r = self.radii(centre)
        return (r >= r_min) & (r < r_max)

    def reference_spin(self, family=None, radius=None, **kwargs):
        """Net spin of a set of particles, as a rotation-sense reference.

        Shorthand for :func:`lanfear.rotation_sense.reference_spin` on this
        system; see there for every option. For example, the stars within
        5 length units::

            ref = ps.reference_spin(family="STAR", radius=5.0, potential=pot)

        Parameters
        ----------
        family : str or sequence of str, optional
            Species to select; ``None`` for the whole field.
        radius : float or (float, float), optional
            Aperture radius, or ``(inner, outer)``.
        **kwargs
            Passed to :func:`lanfear.rotation_sense.reference_spin`
            (``geometry``, ``z_max``, ``window``, ``mask``, ``name``,
            ``potential``, ``significance``, ``max_iterations``).

        Returns
        -------
        reference : lanfear.SpinReference
            The measured reference.
        """
        from .rotation_sense import reference_spin

        return reference_spin(self, family=family, radius=radius, **kwargs)

    def reference_spin_profile(self, family=None, radii=None, **kwargs):
        """Net spin of a set of particles in radial shells (a local reference).

        Shorthand for :func:`lanfear.rotation_sense.reference_spin_profile` on
        this system; see there for every option.

        Parameters
        ----------
        family : str or sequence of str, optional
            Species to select; ``None`` for the whole field.
        radii : array-like of float, optional
            Shell radii.
        **kwargs
            Passed to :func:`lanfear.rotation_sense.reference_spin_profile`.

        Returns
        -------
        reference : lanfear.ProfileReference
            The measured profile.
        """
        from .rotation_sense import reference_spin_profile

        return reference_spin_profile(self, family=family, radii=radii, **kwargs)

    @property
    def field(self) -> "ParticleSystem":
        """The field particles: everything except black holes.

        Returns
        -------
        system : ParticleSystem
            A new system containing all non-BH particles.
        """
        return self.select(self.species != "BH")

    @property
    def black_holes(self) -> "ParticleSystem":
        """The black-hole particles.

        Returns
        -------
        system : ParticleSystem
            A new system containing only the BH particles.
        """
        return self.select(self.species == "BH")

    # ----------------------------------------------------------- geometry
    def radii(self, centre=None) -> np.ndarray:
        """Distance of each particle from a reference point.

        Parameters
        ----------
        centre : array-like of float, optional
            The (3,) reference point. Defaults to the origin.

        Returns
        -------
        r : numpy.ndarray
            (N,) radial distances.
        """
        centre = np.zeros(3) if centre is None else np.asarray(centre)
        return np.linalg.norm(self.pos - centre, axis=1)

    def centre_of_mass(
        self, species: Optional[str] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Mass-weighted centre of mass and mean velocity.

        Parameters
        ----------
        species : str, optional
            If given, restrict the average to this species label; otherwise use
            all particles.

        Returns
        -------
        pos_com : numpy.ndarray
            (3,) mass-weighted mean position.
        vel_com : numpy.ndarray
            (3,) mass-weighted mean velocity.
        """
        if species is None:
            p, m = self.pos, self.mass
        else:
            mask = self.species == species
            p, m = self.pos[mask], self.mass[mask]
        pos_com = np.average(p, weights=m, axis=0)
        vel_com = np.average(
            self.vel if species is None else self.vel[self.species == species],
            weights=m,
            axis=0,
        )
        return pos_com, vel_com

    def half_mass_radius(self) -> float:
        """Spherical half-(field-)mass radius about the current origin.

        Returns
        -------
        r_half : float
            Radius enclosing half of the total field (non-BH) mass.
        """
        fld = self.field
        r = fld.radii()
        order = np.argsort(r)
        cumulative = np.cumsum(fld.mass[order])
        half = cumulative[-1] / 2.0
        idx = np.searchsorted(cumulative, half)
        return float(r[order][min(idx, len(r) - 1)])

    def estimate_scale_radius(self) -> float:
        """Estimate and cache the Hernquist scale radius.

        Uses ``r_half / (1 + sqrt(2))`` (exact for a Hernquist profile) and
        stores the result in :attr:`scale_radius`.

        Returns
        -------
        scale_radius : float
            The estimated scale radius.
        """
        self.scale_radius = self.half_mass_radius() / (1.0 + np.sqrt(2.0))
        logger.info(f"Estimated scale radius: {self.scale_radius:.4g}")
        return self.scale_radius

    # --------------------------------------------------------- preparation
    def _frame_particles(self, species=None) -> "ParticleSystem":
        """The particles a frame property is measured from.

        Parameters
        ----------
        species : str or sequence of str, optional
            Species label(s). None (default) for every field particle.

        Returns
        -------
        system : ParticleSystem
            The matching particles, a new system in the current frame.

        Raises
        ------
        ValueError
            If a label matches no particles, or is ``"BH"`` (black holes are not
            part of the field).
        """
        if species is None:
            return self.field
        labels = (species,) if isinstance(species, str) else tuple(species)
        present = set(np.unique(self.field.species).tolist())
        unknown = [label for label in labels if label not in present]
        if unknown or not labels:
            raise ValueError(
                f"species must name field species of this system "
                f"({sorted(present)}), got {species!r}"
            )
        return self.select(self.species_mask(*labels))

    def shrinking_sphere_centre(
        self,
        enclose_frac: float = 0.80,
        shrink_factor: float = 0.93,
        stop_frac: float = 0.01,
        use: str = "field",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Locate the centre by the shrinking-sphere method (C++ core).

        Starting from the naive mass-weighted centre of mass and a sphere
        enclosing ``enclose_frac`` of the particles, the centre is iteratively
        recomputed as the mass-weighted COM of the particles inside the sphere
        while the sphere radius shrinks by ``shrink_factor`` each step, until the
        sphere holds no more than ``stop_frac`` of the particles. This is robust
        to substructure and asymmetric outskirts that bias a single global COM
        (Power et al. 2003). The velocity centre is the mass-weighted mean
        velocity of the particles in the final sphere.

        Parameters
        ----------
        enclose_frac : float, optional
            Fraction of particles enclosed by the initial sphere (default 0.80).
        shrink_factor : float, optional
            Factor the sphere radius is multiplied by each step (default 0.93).
        stop_frac : float, optional
            Iteration stops once the sphere holds no more than this fraction of
            the particles (default 0.01); at least one particle is required.
        use : str, optional
            Which subset defines the centre: ``"field"`` (non-BH particles, the
            default), ``"all"``, or a species label such as ``"STAR"``.

        Returns
        -------
        pos_centre : numpy.ndarray
            (3,) refined spatial centre.
        vel_centre : numpy.ndarray
            (3,) bulk velocity (COM velocity of the final sphere).

        Raises
        ------
        ValueError
            If no particles match the ``use`` selection.
        """
        if use == "field":
            mask = self.species != "BH"
        elif use == "all":
            mask = np.ones(self.n_particles, dtype=bool)
        else:
            mask = self.species == use
        if not np.any(mask):
            raise ValueError(f"No particles matched centre selection '{use}'")
        result = _core.shrinking_sphere_centre(
            np.ascontiguousarray(self.pos[mask], dtype=np.float64),
            np.ascontiguousarray(self.vel[mask], dtype=np.float64),
            np.ascontiguousarray(self.mass[mask], dtype=np.float64),
            enclose_frac,
            shrink_factor,
            stop_frac,
        )
        pos_centre = np.asarray(result["position"])
        vel_centre = np.asarray(result["velocity"])
        logger.debug(
            f"Shrinking-sphere centre ({use}): pos={np.round(pos_centre, 4)} "
            f"vel={np.round(vel_centre, 4)} ({result['n_iterations']} iterations, "
            f"{result['n_final']} particles in final sphere of radius "
            f"{result['radius']:.4g})"
        )
        return pos_centre, vel_centre

    def _central_black_holes(self) -> Tuple[np.ndarray, np.ndarray, float]:
        """Find the black holes in the central sphere.

        The shrinking-sphere method is run on all particles (black holes
        included) until the sphere holds 10% of them. The search sphere is
        centred on the result, with the radius that encloses 10% of the
        particles (rounded up).

        Returns
        -------
        indices : numpy.ndarray
            Particle indices of the black holes inside the sphere, in particle
            order; empty if there are none.
        centre : numpy.ndarray
            (3,) centre of the sphere.
        radius : float
            Radius of the sphere.
        """
        centre, _ = self.shrinking_sphere_centre(stop_frac=_BH_SPHERE_FRAC, use="all")
        # The iteration shrinks in discrete steps and so ends somewhat below
        # the target occupancy; take the radius enclosing it exactly.
        r = self.radii(centre)
        n_sphere = int(np.ceil(_BH_SPHERE_FRAC * self.n_particles))
        radius = float(np.partition(r, n_sphere - 1)[n_sphere - 1])
        indices = np.flatnonzero((self.species == "BH") & (r <= radius))
        logger.debug(
            f"{len(indices)} black hole(s) lie in the central sphere of "
            f"radius {radius:.4g} about {np.round(centre, 4)}"
        )
        return indices, centre, radius

    def _centring_black_holes(self, on: str) -> np.ndarray:
        """Indices of the black holes that define the centre.

        Parameters
        ----------
        on : {"bh_all", "bh_massive"}
            The centre selection: every central black hole (see
            :meth:`_central_black_holes`; a warning is logged if there are
            more than two), or only the most massive of them.

        Returns
        -------
        indices : numpy.ndarray
            Particle indices of the selected black holes.

        Raises
        ------
        ValueError
            If the system has no black holes, or none in the central sphere.
        """
        bh = self.black_holes
        if bh.n_particles == 0:
            raise ValueError(f"No particles matched centre selection '{on}'")
        indices, centre, radius = self._central_black_holes()
        if len(indices) == 0:
            raise ValueError(
                f"Cannot centre on '{on}': none of the {bh.n_particles} black hole(s) "
                f"lie in the central sphere holding {_BH_SPHERE_FRAC:.0%} of the "
                f"particles (centre {np.round(centre, 4)}, radius {radius:.4g}); the "
                f"nearest is {bh.radii(centre).min():.4g} from its centre. Choose "
                f"another centre, e.g. 'shrinking_sphere'"
            )
        if on == "bh_massive":
            return indices[[np.argmax(self.mass[indices])]]
        if len(indices) > 2:
            logger.warning(
                f"Centring on the centre of mass of {len(indices)} black holes "
                f"in the central sphere (more than a binary); it may not "
                f"mark the centre of the system"
            )
        return indices

    def recentre(self, on: str = "bh_all", species=None) -> None:
        """Shift positions/velocities so the chosen centre is the origin.

        Modifies the system in place, including :attr:`frame`.

        The black-hole selections only consider the central black holes: the
        shrinking-sphere method is run on all particles until the sphere holds
        10% of them, and black holes outside that sphere (e.g. wandering, or
        in a satellite) are ignored.

        Parameters
        ----------
        on : str, optional
            How to define the centre:

            - ``"bh_all"`` (default): COM of the central black holes. A
              warning is logged if there are more than two.
            - ``"bh_massive"``: the most massive central black hole; ties go
              to the first in particle order.
            - ``"shrinking_sphere"``: the shrinking-sphere centre of the field
              particles (see :meth:`shrinking_sphere_centre`).
            - ``"field"``: COM of the field particles.
            - a species label such as ``"STAR"``: COM of that species.
              ``"BH"`` is the COM of every black hole, wherever it is.

            Systems with no central black hole must pass an explicit
            alternative (e.g. ``"shrinking_sphere"``) rather than relying on
            the default.
        species : str or sequence of str, optional
            Field species that ``"shrinking_sphere"`` uses (default all). The
            other selections ignore it.

        Raises
        ------
        ValueError
            If no particles match the requested centre selection, including
            when a black-hole selection finds none in the central sphere, or
            ``species`` names a species the field does not have.
        """
        if on == "shrinking_sphere":
            pos_com, vel_com = self._frame_particles(species).shrinking_sphere_centre()
        else:
            if on in ("bh_all", "bh_massive"):
                chosen = self._centring_black_holes(on)
            else:
                chosen = self.species != "BH" if on == "field" else self.species == on
                if not np.any(chosen):
                    raise ValueError(f"No particles matched centre selection '{on}'")
            pos_com = np.average(self.pos[chosen], weights=self.mass[chosen], axis=0)
            vel_com = np.average(self.vel[chosen], weights=self.mass[chosen], axis=0)
        self.pos = self.pos - pos_com
        self.vel = self.vel - vel_com
        self.frame = self.frame.shifted(pos_com, vel_com)
        self.centring = on
        logger.debug(
            f"Recentred on '{on}'; shifted position COM by {np.round(pos_com, 4)}"
        )

    def align(self, window_radius: Optional[float] = None, species=None) -> np.ndarray:
        """Rotate so the field principal axes align with x, y, z (in place).

        Diagonalises the shape tensor ``T = sum m r g(r) u u^T`` of every field
        particle (``u = x / r``), weighted by the smooth radial window
        ``g(r) = exp(-r^2 / (2 R^2))`` with ``R = window_radius``: the longest
        axis maps to x and the shortest to z. This is the tensor that
        :meth:`estimate_pattern_speed` uses (with the same default window), so
        after alignment its principal axes are the x, y, z axes.

        The window keeps the diffuse, often asymmetric outskirts and tidal
        debris from biasing the shape. It depends on position only: no particle
        is selected by its velocity (e.g. by energy), which would make the axes
        depend on the kinematics and, in a tumbling figure, on the sense of
        rotation. Assumes the system has already been recentred.

        Particles are weighted by mass, so a dark-matter halo much more massive
        than a disc sets the axes and can leave the disc tilted. Pass
        ``species="STAR"`` to measure the axes from the disc instead. The whole
        system is rotated either way.

        Parameters
        ----------
        window_radius : float, optional
            Scale ``R`` of the radial window (physical length units). Defaults
            to the half-mass radius, about the origin, of the particles used.
        species : str or sequence of str, optional
            Field species to measure the axes from (default all).

        Returns
        -------
        rotation : numpy.ndarray
            The (3, 3) rotation matrix applied to positions and velocities
            (and to :attr:`pattern_speed` and :attr:`pattern_speed_sigma`, if
            already set). :attr:`frame` is updated to match.

        Raises
        ------
        ValueError
            If ``species`` names a species the field does not have.
        """
        fld = self._frame_particles(species)
        if window_radius is None:
            window_radius = fld.half_mass_radius()
        r = np.linalg.norm(fld.pos, axis=1)
        good = r > 0
        window, _ = _gaussian_window(r[good], float(window_radius))
        _, axes = _windowed_principal_axes(
            fld.pos[good] / r[good, None], fld.mass[good] * r[good] * window
        )
        rot = axes.T  # rows: long, intermediate, short axes -> x, y, z
        self.pos = self.pos @ rot.T
        self.vel = self.vel @ rot.T
        self.frame = self.frame.rotated(rot)
        if self.pattern_speed is not None:
            self.pattern_speed = rot @ self.pattern_speed
        if self.pattern_speed_sigma is not None:
            self.pattern_speed_sigma = _rotate_uncertainty(
                rot, self.pattern_speed_sigma
            )
        # The new axes have arbitrary signs again (see orient_axes).
        self.orientation = None
        logger.debug(
            f"Aligned principal axes with x, y, z using {fld.n_particles} "
            f"particles ({'all field' if species is None else species}; window "
            f"radius {float(window_radius):.4g})"
        )
        return rot

    def _windowed_angular_momentum(self, window_radius: float):
        """Net angular momentum of the field particles in a smooth window.

        Parameters
        ----------
        window_radius : float
            Scale of the Gaussian radial window (physical length units).

        Returns
        -------
        total : numpy.ndarray
            (3,) window-weighted ``sum m g(r) (x x v)``.
        sigma : numpy.ndarray
            (3,) its Poisson uncertainty from the particle-to-particle scatter.
        """
        fld = self.field
        window, _ = _gaussian_window(np.linalg.norm(fld.pos, axis=1), window_radius)
        contribution = (fld.mass * window)[:, None] * np.cross(fld.pos, fld.vel)
        n = len(contribution)
        sigma = (
            np.sqrt(n * np.var(contribution, axis=0, ddof=1))
            if n > 1
            else np.full(3, np.inf)
        )
        return contribution.sum(axis=0), sigma

    def orient_axes(
        self,
        reference: Optional[str] = "auto",
        window_radius: Optional[float] = None,
        significance: float = 3.0,
        species=None,
    ) -> dict:
        """Fix the signs of the aligned axes by half-turn rotations.

        :meth:`align` makes x, y, z the long, intermediate and short axes but
        leaves the sign of each arbitrary, so "prograde" would mean different
        things from run to run. This fixes them, keeping the frame
        right-handed:

        1. a half turn about x (``y, z -> -y, -z``) if the z reference is
           negative: the pattern speed's z component (``"pattern"``) or the
           field's net ``L_z`` (``"spin"``). It leaves ``L_x`` unchanged.
        2. a half turn about z (``x, y -> -x, -y``) if the net ``L_x`` is
           negative. It leaves ``L_z`` unchanged.

        Afterwards a positive ``L_z`` (and a positive azimuthal frequency about
        z) means rotating with the pattern, or with the net spin, and a
        positive ``L_x`` means rotating with any minor-axis rotation. Positions,
        velocities, :attr:`pattern_speed`, :attr:`pattern_speed_sigma` and
        :attr:`frame` are rotated together. The net angular momenta use all field particles
        in the smooth radial window of :meth:`align`.

        Parameters
        ----------
        reference : {"auto", "pattern", "spin"} or None, optional
            What +z points along. ``"auto"`` (default) uses the pattern speed
            if it has a non-zero z component and the net spin otherwise. None
            leaves the axes as they are.
        window_radius : float, optional
            Scale of the Gaussian window (physical length units). Defaults to
            the half-mass radius of the particles used.
        significance : float, optional
            A net ``L_z`` (spin reference) or ``L_x`` below this many times its
            Poisson uncertainty is reported as insignificant, with a warning:
            its sign, and so the orientation of that axis, is then arbitrary.
        species : str or sequence of str, optional
            Field species whose net angular momentum is used (default all).

        Returns
        -------
        result : dict
            ``"rotation"`` (numpy.ndarray, (3, 3) proper rotation applied),
            ``"reference"`` (str or None, the z reference used),
            ``"net_angular_momentum"`` and ``"uncertainty"`` (numpy.ndarray,
            (3,) windowed net ``L`` after orienting and its uncertainty), and
            ``"significant"`` (dict with bool entries ``"z"`` and ``"x"``).

        Raises
        ------
        ValueError
            If ``reference`` is not recognised, or is ``"pattern"`` without a
            pattern speed about z, or ``species`` names a species the field
            does not have.
        """
        if reference not in ("auto", "pattern", "spin", None):
            raise ValueError(
                f"reference must be 'auto', 'pattern', 'spin' or None, got {reference!r}"
            )
        rotation = np.eye(3)
        if reference is None:
            self.orientation = None
            return {
                "rotation": rotation,
                "reference": None,
                "net_angular_momentum": None,
                "uncertainty": None,
                "significant": {"z": False, "x": False},
            }
        omega_z = 0.0 if self.pattern_speed is None else float(self.pattern_speed[2])
        if reference == "auto":
            reference = "pattern" if omega_z != 0.0 else "spin"
        if reference == "pattern" and omega_z == 0.0:
            raise ValueError("reference='pattern' needs a pattern speed about z")
        source = self._frame_particles(species)
        if window_radius is None:
            window_radius = source.half_mass_radius()
        window_radius = float(window_radius)

        def half_turn(axis):
            flip = np.ones(3)
            flip[[a for a in range(3) if a != axis]] = -1.0
            return np.diag(flip)

        def apply(rot):
            self.pos = self.pos @ rot.T
            self.vel = self.vel @ rot.T
            self.frame = self.frame.rotated(rot)
            if self.pattern_speed is not None:
                self.pattern_speed = rot @ self.pattern_speed
            # Sign flips leave per-component uncertainties unchanged.

        total, sigma = source._windowed_angular_momentum(window_radius)
        z_value = omega_z if reference == "pattern" else total[2]
        significant_z = (
            reference == "pattern" or abs(total[2]) > significance * sigma[2]
        )
        if z_value < 0:
            rot = half_turn(0)
            apply(rot)
            rotation = rot @ rotation
            total = rot @ total
        significant_x = bool(abs(total[0]) > significance * sigma[0])
        if total[0] < 0:
            rot = half_turn(2)
            apply(rot)
            rotation = rot @ rotation
            total = rot @ total
        self.orientation = reference
        for name, ok in (("z (net spin)", significant_z), ("x", significant_x)):
            if not ok:
                logger.warning(
                    f"The net L_{name[0]} of the field is consistent with zero "
                    f"(< {significance:g} sigma in the window of radius "
                    f"{window_radius:.4g}); the sign of the {name} axis, and so "
                    f"prograde/retrograde about it, is arbitrary"
                )
        logger.debug(
            f"Oriented axes by {reference!r}: net L = {np.round(total, 4)} "
            f"+/- {np.round(sigma, 4)}"
        )
        return {
            "rotation": rotation,
            "reference": reference,
            "net_angular_momentum": total,
            "uncertainty": sigma,
            "significant": {"z": bool(significant_z), "x": significant_x},
        }

    def detect_figure_rotation(
        self,
        axis_ratio_threshold: float = 0.9,
        rotation_threshold: float = 0.3,
    ) -> dict:
        """Heuristically flag likely figure rotation (a tumbling figure).

        A cheap kinematic check, used by :meth:`prepare` when the potential is
        to be static, that warns when a static potential would likely
        mis-assign families: a non-axisymmetric field (in-plane axis ratio
        ``b/a`` below ``axis_ratio_threshold``) with significant ordered
        rotation about its short axis (``|v_rot| / sigma`` above
        ``rotation_threshold``). :meth:`estimate_pattern_speed` measures the
        rotation properly. The system does not need to be aligned first.

        Parameters
        ----------
        axis_ratio_threshold : float, optional
            The field counts as non-axisymmetric when the intermediate-to-long
            axis ratio ``b/a`` is below this value.
        rotation_threshold : float, optional
            Ordered rotation counts as significant when ``|v_rot| / sigma``
            (mean rotation speed about the short axis over the 1-D velocity
            dispersion) exceeds this value.

        Returns
        -------
        result : dict
            Diagnostics with keys ``"detected"`` (bool), ``"b_over_a"`` and
            ``"c_over_a"`` (float axis ratios), ``"rotation_measure"`` (float,
            ``|v_rot| / sigma``), ``"short_axis"`` (numpy.ndarray, the short
            principal axis), and ``"L_short_fraction"`` (float, fraction of the
            angular momentum aligned with the short axis).
        """
        fld = self.field
        nan_result = {
            "detected": False,
            "b_over_a": float("nan"),
            "c_over_a": float("nan"),
            "rotation_measure": float("nan"),
            "short_axis": np.array([0.0, 0.0, 1.0]),
            "L_short_fraction": float("nan"),
        }
        if fld.n_particles < 100:
            logger.debug("Too few field particles to assess figure rotation")
            return nan_result

        # Robust centre: the median, refined by the mean of the inner 90%.
        centre = np.median(fld.pos, axis=0)
        r = np.linalg.norm(fld.pos - centre, axis=1)
        sel = r <= np.percentile(r, 90)
        centre = np.average(fld.pos[sel], weights=fld.mass[sel], axis=0)
        r = np.linalg.norm(fld.pos - centre, axis=1)
        sel = r <= np.percentile(r, 90)

        # Everything below uses only the inner particles.
        m = fld.mass[sel]
        m_tot = m.sum()
        pos = fld.pos[sel] - centre
        vel = fld.vel[sel] - np.average(fld.vel[sel], weights=m, axis=0)

        # Shape tensor -> principal axes (descending: long, int, short).
        shape = np.einsum("k,ki,kj->ij", m, pos, pos) / m_tot
        vals, vecs = np.linalg.eigh(shape)
        order = np.argsort(vals)[::-1]
        vals, vecs = vals[order], vecs[:, order]
        a2, b2, c2 = np.maximum(vals, 0.0)
        b_over_a = float(np.sqrt(b2 / max(a2, 1e-300)))
        c_over_a = float(np.sqrt(c2 / max(a2, 1e-300)))
        short = vecs[:, 2]

        # Angular momentum and its alignment with the short axis.
        ell_vec = np.cross(pos, vel)  # specific angular momentum per particle
        L = np.einsum("k,ki->i", m, ell_vec)
        L_mag = np.linalg.norm(L)
        L_short_frac = float(abs(np.dot(L, short)) / L_mag) if L_mag > 0 else 0.0

        # Ordered rotation about the short axis vs velocity dispersion.
        ell_short = ell_vec @ short  # R * v_phi per particle
        r_perp = pos - np.outer(pos @ short, short)
        R = np.linalg.norm(r_perp, axis=1)
        good = R > 0
        denom = np.sum(m[good] * R[good])
        v_rot = float(np.sum(m[good] * ell_short[good]) / denom) if denom > 0 else 0.0
        sigma = float(np.sqrt(np.sum(m * np.sum(vel**2, axis=1)) / (3.0 * m_tot)))
        rotation_measure = abs(v_rot) / sigma if sigma > 0 else 0.0

        non_axisymmetric = b_over_a < axis_ratio_threshold
        detected = bool(non_axisymmetric and rotation_measure > rotation_threshold)
        result = {
            "detected": detected,
            "b_over_a": b_over_a,
            "c_over_a": c_over_a,
            "rotation_measure": rotation_measure,
            "short_axis": short,
            "L_short_fraction": L_short_frac,
        }
        if detected:
            logger.warning(
                f"Possible figure rotation: non-axisymmetric field "
                f"(b/a={b_over_a:.2f}) with significant ordered rotation about "
                f"its short axis (v_rot/sigma={rotation_measure:.2f}). With no "
                f"pattern speed set, orbits are integrated in a STATIC potential "
                f"and families will be mis-assigned if the figure is tumbling; "
                f"estimate the pattern speed (prepare(pattern_speed='estimate'), "
                f"see estimate_pattern_speed()) or set it explicitly."
            )
        else:
            logger.debug(
                f"Figure-rotation check: b/a={b_over_a:.2f} c/a={c_over_a:.2f} "
                f"v_rot/sigma={rotation_measure:.2f} -> not flagged"
            )
        return result

    def estimate_pattern_speed(
        self,
        window_radius: Optional[float] = None,
        significance: float = 3.0,
        check_rigidity: bool = True,
    ) -> dict:
        """Estimate the figure's pattern speed from a single snapshot.

        Uses every field particle, weighted by the smooth radial window
        ``g(r) = exp(-r^2 / (2 R^2))`` with ``R = window_radius``, through the
        shape tensor::

            T = sum m r g(r) u u^T,   u = x / r,  r = |x|.

        The snapshot gives both the tensor and its exact instantaneous rate of
        change::

            dT/dt = sum m [(g + r g') v_r u u^T + g (w u^T + u w^T)],

        with ``v_r = u . v`` and ``w = v - u v_r``. Each particle contributes
        ``m`` times a velocity, bounded at both small and large radius. A
        figure rotating rigidly at angular velocity ``Omega`` has
        ``dT/dt = [Omega x, T]``. In the principal frame (eigenvalues
        ``lambda_i``) the off-diagonal rates therefore give every component:

            Omega_k = (dT/dt)_ij / (lambda_i - lambda_j),   (i, j, k) cyclic.

        This is the three-dimensional form of the single-snapshot moment method
        of Dehnen, Semczuk & Schoenrich (2023). It is a continuity-equation
        estimator, and it is unbiased for a figure rotating rigidly and
        steadily because no particle is selected by its velocity (see
        :func:`_windowed_pattern_speed`). The estimate is then ``Omega`` plus
        the rotating-frame streaming term, whose expectation vanishes.
        Streaming in a figure that does not tumble (ordered rotation of the
        stars) therefore gives no signal.

        Each component's Poisson uncertainty is estimated from the scatter of
        the per-particle contributions to ``(dT/dt)_ij``. A component is kept
        only if it exceeds ``significance`` times its uncertainty; otherwise it
        is set to zero. Rotation about an axis of symmetry (``lambda_i`` close
        to ``lambda_j``) is undefined: the uncertainty then diverges and the
        component is dropped. A spherical, axisymmetric or non-tumbling figure
        therefore gets a zero pattern speed, and its orbits are integrated in
        a static potential.

        The estimate assumes the figure rotates rigidly and steadily. With
        ``check_rigidity`` it is compared with :meth:`pattern_speed_profile`,
        and a warning is logged if the shells disagree (differential rotation,
        or a figure that is still changing shape). The system should already be
        recentred in position and velocity (see :meth:`recentre`).

        Parameters
        ----------
        window_radius : float, optional
            Scale ``R`` of the radial window (physical length units). Defaults
            to the field half-mass radius about the origin.
        significance : float, optional
            A component is used only if ``|Omega_k|`` exceeds this many times
            its uncertainty (default 3).
        check_rigidity : bool, optional
            If True (default) and a pattern speed is detected, compute
            :meth:`pattern_speed_profile` and warn if any shell disagrees with
            the estimate by more than ``significance`` times its uncertainty.

        Returns
        -------
        result : dict
            ``"pattern_speed"`` (numpy.ndarray, (3,) angular velocity in the
            current frame, physical units, insignificant components zeroed);
            ``"principal_axes"`` (numpy.ndarray, (3, 3), columns are the long,
            intermediate and short axes of the windowed tensor in the current
            frame); ``"principal_pattern_speed"`` and ``"uncertainty"``
            (numpy.ndarray, (3,) raw estimate and its 1-sigma uncertainty about
            each principal axis); ``"pattern_speed_uncertainty"``
            (numpy.ndarray, (3,) 1-sigma uncertainty of each component of
            ``"pattern_speed"`` in the current frame, propagated from
            ``"uncertainty"`` assuming independent errors and kept for dropped
            components too, so it bounds an undetected rotation; NaN where
            undefined); ``"significant"`` (numpy.ndarray of bool,
            (3,)); ``"eigenvalues"`` (numpy.ndarray, (3,) of the normalised
            tensor, descending); ``"window_radius"`` (float); ``"n_particles"``
            (int, particles with non-negligible weight); and ``"profile"``
            (the :meth:`pattern_speed_profile` result, or None if not computed).
        """
        fld = self.field
        result = {
            "pattern_speed": np.zeros(3),
            "principal_axes": np.eye(3),
            "principal_pattern_speed": np.full(3, np.nan),
            "uncertainty": np.full(3, np.nan),
            "pattern_speed_uncertainty": np.full(3, np.nan),
            "significant": np.zeros(3, dtype=bool),
            "eigenvalues": np.full(3, np.nan),
            "window_radius": float("nan"),
            "n_particles": 0,
            "profile": None,
        }
        if fld.n_particles < 100:
            logger.warning(
                "Too few field particles to estimate the pattern speed; "
                "assuming a static figure"
            )
            return result

        if window_radius is None:
            window_radius = self.half_mass_radius()
        window_radius = float(window_radius)
        g, dg_dr = _gaussian_window(np.linalg.norm(fld.pos, axis=1), window_radius)
        omega_p, sigma_p, vals, vecs, n = _windowed_pattern_speed(
            fld.pos, fld.vel, fld.mass, g, dg_dr
        )
        significant = np.isfinite(omega_p) & (np.abs(omega_p) > significance * sigma_p)
        omega = vecs @ np.where(significant, omega_p, 0.0)

        result.update(
            pattern_speed=omega,
            principal_axes=vecs,
            principal_pattern_speed=omega_p,
            uncertainty=sigma_p,
            pattern_speed_uncertainty=_rotate_uncertainty(vecs, sigma_p),
            significant=significant,
            eigenvalues=vals,
            window_radius=window_radius,
            n_particles=n,
        )
        for name, k in (("long", 0), ("intermediate", 1), ("short", 2)):
            logger.debug(
                f"Pattern speed about the {name} axis: {omega_p[k]:.4g} +/- "
                f"{sigma_p[k]:.2g} ({'kept' if significant[k] else 'dropped'})"
            )
        if not significant.any():
            logger.info(
                f"No significant figure rotation detected from {n} field "
                f"particles (window radius {window_radius:.4g}; pattern speed "
                f"set to zero)"
            )
            return result

        logger.info(
            f"Estimated pattern speed {np.round(omega, 4)} "
            f"(|Omega|={np.linalg.norm(omega):.4g}, velocity/length units) from "
            f"{n} field particles (window radius {window_radius:.4g})"
        )
        if check_rigidity:
            profile = self.pattern_speed_profile(
                radii=window_radius * np.array([0.25, 0.5, 1.0, 2.0])
            )
            result["profile"] = profile
            speed = np.linalg.norm(omega)
            axis = omega / speed
            deviant = []
            for radius, omega_s, sigma_s, axes_s in zip(
                profile["radius"],
                profile["pattern_speed"],
                profile["uncertainty"],
                profile["principal_axes"],
            ):
                # Uncertainty of the shell's rate about the estimated axis.
                weights = (axes_s.T @ axis) ** 2
                sigma_along = np.sqrt(
                    np.sum(weights * np.nan_to_num(sigma_s, nan=np.inf) ** 2)
                )
                along = float(omega_s @ axis)
                if (
                    np.isfinite(sigma_along)
                    and abs(along - speed) > significance * sigma_along
                ):
                    deviant.append(f"r={radius:.3g}: {along:.4g} +/- {sigma_along:.2g}")
            if deviant:
                logger.warning(
                    f"The pattern speed varies with radius (estimate {speed:.4g}; "
                    f"{'; '.join(deviant)}): the figure does not rotate rigidly, "
                    f"or is still changing shape, so a single pattern speed is "
                    f"only an average -- see pattern_speed_profile()"
                )
        return result

    def pattern_speed_profile(self, radii=None, width: float = 0.35) -> dict:
        """Pattern speed measured in a set of overlapping radial shells.

        Applies the estimator of :meth:`estimate_pattern_speed` with a smooth
        log-normal shell window ``g(r) = exp(-ln(r / r_s)^2 / (2 width^2))``
        about each radius ``r_s``, in place of the central Gaussian. A rigidly
        rotating figure gives the same pattern speed in every shell (within the
        uncertainties); a trend with radius means differential rotation or a
        figure that is changing shape. Shells where the figure is nearly
        spherical or axisymmetric have large uncertainties, as the rotation is
        undefined there. No significance cut is applied.

        Parameters
        ----------
        radii : array-like of float, optional
            Shell radii (physical length units). Defaults to 0.25, 0.5, 1 and 2
            times the field half-mass radius.
        width : float, optional
            Width of each shell in ``ln r`` (default 0.35, so shells a factor
            of two apart overlap).

        Returns
        -------
        profile : dict
            ``"radius"`` (numpy.ndarray, (n,)); ``"pattern_speed"``
            (numpy.ndarray, (n, 3) raw angular velocity in the current frame);
            ``"principal_pattern_speed"`` and ``"uncertainty"`` (numpy.ndarray,
            (n, 3) about each shell's principal axes); ``"principal_axes"``
            (numpy.ndarray, (n, 3, 3)); and ``"n_particles"`` (numpy.ndarray,
            (n,) particles with non-negligible weight).
        """
        fld = self.field
        if radii is None:
            radii = self.half_mass_radius() * np.array([0.25, 0.5, 1.0, 2.0])
        radii = np.atleast_1d(np.asarray(radii, dtype=np.float64))
        r = np.linalg.norm(fld.pos, axis=1)
        log_r = np.log(np.where(r > 0, r, np.nan))

        n_shells = len(radii)
        omega = np.full((n_shells, 3), np.nan)
        omega_principal = np.full((n_shells, 3), np.nan)
        sigma = np.full((n_shells, 3), np.nan)
        axes = np.tile(np.eye(3), (n_shells, 1, 1))
        counts = np.zeros(n_shells, dtype=np.int64)
        for s, radius in enumerate(radii):
            offset = (log_r - np.log(radius)) / width
            g = np.nan_to_num(np.exp(-0.5 * offset**2))
            dg_dr = np.nan_to_num(-offset / (width * r) * g)
            omega_p, sigma_p, _, vecs, n = _windowed_pattern_speed(
                fld.pos, fld.vel, fld.mass, g, dg_dr
            )
            omega_principal[s], sigma[s], axes[s], counts[s] = omega_p, sigma_p, vecs, n
            omega[s] = vecs @ np.nan_to_num(omega_p)
        return {
            "radius": radii,
            "pattern_speed": omega,
            "principal_pattern_speed": omega_principal,
            "uncertainty": sigma,
            "principal_axes": axes,
            "n_particles": counts,
        }

    def harmonic_pattern_speed(
        self,
        m: int = 2,
        radii=None,
        width: float = 0.35,
        species=None,
    ) -> HarmonicPatternSpeed:
        """Angular speed of the m-fold density pattern in cylindrical shells.

        A single-snapshot estimator in the spirit of Dehnen, Semczuk &
        Schoenrich (2023): in each smooth log-normal shell
        ``w(R) = exp(-ln(R / R_s)^2 / (2 width^2))`` the density harmonic
        ``c_m = sum mu w e^{-i m phi}`` and its exact rate of change from the
        particle velocities give the pattern's speed and growth rate,

            Omega_m = -Im(dc_m/dt / c_m) / m,   growth = Re(dc_m/dt / c_m).

        Unlike :meth:`estimate_pattern_speed` (one rigid figure, any axis) it is
        measured shell by shell about the z-axis, so it separates a bar
        (Omega_2 flat across it) from slower spiral arms beyond. It assumes
        the pattern rotates about z (after :meth:`prepare`, the short axis).
        Where the amplitude is not well above shot noise there is no pattern
        and the speed is meaningless; see :meth:`HarmonicPatternSpeed.significant`.

        Parameters
        ----------
        m : int, optional
            Azimuthal order (default 2, a bar or two-armed spiral).
        radii : array-like of float, optional
            Shell radii (physical length units). Default: shells spaced by 0.25
            in ln R between the 5th and 95th percentiles of the cylindrical
            radius.
        width : float, optional
            Shell width in ln R (default 0.35, as :meth:`pattern_speed_profile`).
        species : str or sequence of str, optional
            Species to use (default every field particle). A dark-matter halo
            with no m-fold structure only adds noise; select the disc species
            to avoid it.

        Returns
        -------
        profile : HarmonicPatternSpeed
            Speed, growth, amplitude, noise and phase per shell.

        Raises
        ------
        ValueError
            If ``m < 1``, or a requested species has no particles.
        """
        if m < 1:
            raise ValueError(f"m must be >= 1, got {m}")
        if species is None:
            system = self.field
        else:
            labels = [str(label) for label in np.atleast_1d(species)]
            present = sorted(str(label) for label in np.unique(self.species))
            missing = sorted(set(labels) - set(present))
            if missing:
                raise ValueError(f"no particles of species {missing} (have {present})")
            system = self.select(self.species_mask(*labels))
        pos, vel, mass = system.pos, system.vel, system.mass
        R = np.hypot(pos[:, 0], pos[:, 1])
        if radii is None:
            low, high = np.percentile(R[R > 0], [5, 95])
            n_shells = max(2, int(np.ceil(np.log(high / low) / 0.25)) + 1)
            radii = np.geomspace(low, high, n_shells)
        radii = np.atleast_1d(np.asarray(radii, dtype=np.float64))
        azimuth = np.arctan2(pos[:, 1], pos[:, 0])
        safe_R = np.where(R > 0, R, 1.0)
        v_R = (pos[:, 0] * vel[:, 0] + pos[:, 1] * vel[:, 1]) / safe_R
        v_phi = (pos[:, 0] * vel[:, 1] - pos[:, 1] * vel[:, 0]) / safe_R
        log_R = np.log(np.where(R > 0, R, np.nan))

        columns = np.full((len(radii), 7), np.nan)
        counts = np.zeros(len(radii), dtype=np.int64)
        for s, radius in enumerate(radii):
            offset = (log_R - np.log(radius)) / width
            window = np.nan_to_num(np.exp(-0.5 * offset**2))
            slope = np.nan_to_num(-offset / (width * R) * window)
            *values, counts[s] = _harmonic_shell(
                R, azimuth, v_R, v_phi, mass, window, slope, m
            )
            columns[s] = values
        return HarmonicPatternSpeed(
            m=m,
            radius=radii,
            pattern_speed=columns[:, 0],
            uncertainty=columns[:, 1],
            growth_rate=columns[:, 2],
            growth_uncertainty=columns[:, 3],
            amplitude=columns[:, 4],
            noise=columns[:, 5],
            phase=columns[:, 6],
            n_particles=counts,
        )

    def bar_region(
        self,
        radii=None,
        width: float = 0.2,
        species=None,
        speed_tolerance: float = 0.1,
        phase_tolerance: float = 10.0,
        significance: float = 3.0,
    ) -> BarRegion:
        """The bar's pattern speed and extent from the m = 2 pattern-speed profile.

        Starting from the shell where the m = 2 amplitude peaks, moves outwards
        while the shells still rotate with the bar: ``Omega_2`` within the
        larger of ``significance`` times the combined uncertainty and
        ``speed_tolerance`` times the bar's speed (the plateau), and the m = 2
        phase within ``phase_tolerance`` degrees (the phase-constant radius).
        Both radii are reported: they coincide for a bar that ends cleanly,
        while spiral arms that start at the bar's end at its speed extend the
        plateau but twist the phase. The bar's speed is the inverse-variance
        mean of ``Omega_2`` over the plateau shells at or inside the peak:
        A_2 usually peaks before the bar's end, and shells outside the peak
        overlap the spiral arms (on a synthetic bar with arms at half its
        speed, using them biased the speed low by ~5%).

        Parameters
        ----------
        radii, species
            As for :meth:`harmonic_pattern_speed` (with ``m = 2``). ``radii``
            may be in any order; the returned profile is in increasing order.
        width : float, optional
            Shell width in ln R (default 0.2, narrower than for
            :meth:`harmonic_pattern_speed` to limit leakage from the arms).
        speed_tolerance : float, optional
            Fractional speed difference still counted as the bar's.
        phase_tolerance : float, optional
            Phase difference (degrees) still counted as the bar's.
        significance : float, optional
            Multiple of the shot noise (amplitude) and of the uncertainty
            (speed) required.

        Returns
        -------
        region : BarRegion
            Pattern speed, its uncertainty, the two radii and the profile.
        """
        if radii is not None:  # the walks below step outwards by index
            radii = np.sort(np.atleast_1d(np.asarray(radii, dtype=np.float64)))
        profile = self.harmonic_pattern_speed(2, radii, width, species)
        good = profile.significant(significance) & np.isfinite(profile.uncertainty)
        nan = float("nan")
        if not good.any():
            return BarRegion(nan, nan, nan, nan, nan, nan, False, profile)
        peak = int(np.flatnonzero(good)[np.argmax(profile.amplitude[good])])
        omega, sigma = profile.pattern_speed, profile.uncertainty

        def same_speed(i: int) -> bool:
            allowed = max(
                significance * np.hypot(sigma[i], sigma[peak]),
                speed_tolerance * abs(omega[peak]),
            )
            return bool(good[i] and abs(omega[i] - omega[peak]) <= allowed)

        plateau = [peak]
        for step in (1, -1):
            i = peak + step
            while 0 <= i < len(omega) and same_speed(i):
                plateau.append(i)
                i += step
        plateau = np.array(sorted(plateau))
        inner = plateau[plateau <= peak]
        weights = 1.0 / sigma[inner] ** 2
        bar_speed = float(np.sum(weights * omega[inner]) / np.sum(weights))
        bar_sigma = float(np.min(sigma[inner]))
        if len(inner) > 1:
            reduced_chi2 = np.sum(weights * (omega[inner] - bar_speed) ** 2) / (
                len(inner) - 1
            )
            bar_sigma *= float(np.sqrt(max(1.0, reduced_chi2)))

        tolerance = np.radians(phase_tolerance)
        phase_end = peak
        for i in range(peak + 1, len(omega)):
            twist = (profile.phase[i] - profile.phase[peak] + 0.5 * np.pi) % np.pi
            if not good[i] or abs(twist - 0.5 * np.pi) > tolerance:
                break
            phase_end = i
        return BarRegion(
            pattern_speed=bar_speed,
            uncertainty=bar_sigma,
            plateau_radius=float(profile.radius[plateau[-1]]),
            phase_constant_radius=float(profile.radius[phase_end]),
            peak_radius=float(profile.radius[peak]),
            strength=float(profile.amplitude[peak]),
            significant=bool(abs(bar_speed) > significance * bar_sigma),
            profile=profile,
        )

    def prepare(
        self,
        centre: str = "bh_all",
        check_figure_rotation: bool = True,
        pattern_speed="estimate",
        orient: Optional[str] = "auto",
        pattern_speed_method: str = "tensor",
        species=None,
    ) -> None:
        """Recentre, align, estimate the scale radius and the pattern speed.

        Convenience wrapper that runs :meth:`recentre`, :meth:`align` and
        :meth:`estimate_scale_radius` in sequence, then sets
        :attr:`pattern_speed`, which the potentials built from this system
        inherit, and finally fixes the axis signs with :meth:`orient_axes`. By
        default the pattern speed is estimated with
        :meth:`estimate_pattern_speed`, and its uncertainty is stored as
        :attr:`pattern_speed_sigma` (``None`` for a given pattern speed).

        The alignment weights every field particle by mass, so a dark-matter
        halo much more massive than a disc sets the axes and can leave the disc
        tilted. For a disc in such a halo, pass ``species="STAR"``.

        Parameters
        ----------
        centre : str, optional
            How to define the centre, passed to :meth:`recentre` (default
            ``"bh_all"``, the COM of the black holes in the central sphere
            holding 10% of the particles; ``"bh_massive"`` centres on the most
            massive of them).
        check_figure_rotation : bool, optional
            If True (default) and the resulting pattern speed is zero (so
            orbits will be integrated in a static potential), run
            :meth:`detect_figure_rotation` and log a warning if the figure
            nevertheless looks like it is tumbling.
        pattern_speed : str, float or array-like of float, optional
            ``"estimate"`` (default) to measure it with
            :meth:`estimate_pattern_speed`; ``"none"`` for a static figure; a
            number for rotation about the short axis, positive for rotation
            in the positive sense about the input frame's +z; or a (3,)
            angular-velocity vector in the input frame. Physical units
            (velocity unit / length unit, e.g. km/s/kpc). A given value is
            rotated with the particles by :meth:`align` and
            :meth:`orient_axes` (so components may change sign), which keeps
            its sense relative to the matter: :meth:`align` picks the sign
            of each axis arbitrarily, so a value in the aligned frame would
            have an arbitrary sense. A number is kept exactly along the
            aligned short axis; a warning is logged if the input z axis is
            more than 60 degrees from it (the sense is then ill-defined).
        orient : {"auto", "pattern", "spin"} or None, optional
            Reference passed to :meth:`orient_axes` (default ``"auto"``: +z
            along the pattern speed if the figure rotates, else along the net
            spin). None leaves the axis signs arbitrary.
        pattern_speed_method : {"tensor", "harmonic"}, optional
            How ``pattern_speed="estimate"`` measures it. ``"tensor"`` (default)
            uses :meth:`estimate_pattern_speed`: one rigid figure tumbling about
            any axis, suited to ellipsoidal galaxies. ``"harmonic"`` uses
            :meth:`bar_region`: the speed of the m = 2 pattern over the bar's
            plateau, about the short axis, suited to a barred disc whose
            spiral arms rotate more slowly. Its uncertainty is stored for the
            z component only (x and y are NaN: not measured).
        species : str or sequence of str, optional
            Field species that define the frame (default all): the axes, their
            signs, the pattern speed, the check for unmodelled figure rotation
            and, with ``centre="shrinking_sphere"``, the centre are measured from
            them alone. The whole system is moved, and the scale radius is still
            that of the whole field.

        Raises
        ------
        ValueError
            If ``pattern_speed`` is not one of the accepted forms, or
            :meth:`recentre` finds no particles for ``centre`` (e.g. no black
            hole in the central sphere), or ``species`` names a species the
            field does not have.
        """
        self._frame_particles(species)  # reject a bad label before moving anything
        if pattern_speed_method not in ("tensor", "harmonic"):
            raise ValueError(
                f"pattern_speed_method must be 'tensor' or 'harmonic', got "
                f"{pattern_speed_method!r}"
            )
        estimate = (
            isinstance(pattern_speed, str) and pattern_speed.lower() == "estimate"
        )
        omega = None if estimate else _as_pattern_speed(pattern_speed)
        about_short_axis = not estimate and np.ndim(pattern_speed) == 0

        self.pattern_speed = None
        self.pattern_speed_sigma = None
        self.recentre(on=centre, species=species)
        rotation = self.align(species=species)
        self.estimate_scale_radius()
        source = self._frame_particles(species)
        sigma = None
        if estimate and pattern_speed_method == "harmonic":
            region = source.bar_region()
            sigma = np.array([np.nan, np.nan, region.uncertainty])
            if region.significant:
                omega = np.array([0.0, 0.0, region.pattern_speed])
                logger.info(
                    f"Bar pattern speed {region.pattern_speed:.4g} +/- "
                    f"{region.uncertainty:.2g} about z (m = 2 plateau out to "
                    f"R = {region.plateau_radius:.3g}, phase constant to "
                    f"R = {region.phase_constant_radius:.3g})"
                )
            else:
                omega = np.zeros(3)
                logger.info(
                    "No significant rotating m = 2 pattern (bar) detected; "
                    "pattern speed set to zero"
                )
        elif estimate:
            result = source.estimate_pattern_speed()
            omega = result["pattern_speed"]
            sigma = result["pattern_speed_uncertainty"]
        elif np.any(omega):
            # Carry the given value (input frame) through align()'s rotation.
            if about_short_axis:
                # rotation[2, 2] is the cosine between the input and aligned z.
                if abs(rotation[2, 2]) < 0.5:
                    logger.warning(
                        f"The input z axis is {np.degrees(np.arccos(abs(rotation[2, 2]))):.0f} "
                        f"degrees from the short axis, so the sense of the given pattern "
                        f"speed about it is ill-defined; give an angular-velocity vector instead"
                    )
                omega = np.sign(rotation[2, 2]) * omega
            else:
                omega = rotation @ omega
            logger.info(
                f"Using the given pattern speed {np.round(omega, 4)} (aligned frame)"
            )
        self.pattern_speed = omega
        self.pattern_speed_sigma = sigma
        self.orientation = None
        self.orient_axes(orient, species=species)
        if check_figure_rotation and not np.any(omega):
            source.detect_figure_rotation()

<p align="center">
<img src="logo/lanfear.png" width="300">
</p>

# LANFEAR: Light-weight Analytic N-body Field Expansion to Ascertain Resonances

Orbit analysis for galaxy simulations. A C++ core (SCF potentials, orbit
integration, frequency analysis) with a thin Python interface.

The pipeline is:

1. **Read** a Gadget-3/4 HDF5 snapshot: whole, or only a list of particle IDs
   streamed (optionally by several processes) from a snapshot too large for
   memory. Particles are always converted to physical units and unwrapped
   across the edges of a periodic box.
2. **Build** an analytical potential from the particles — a Hernquist-Ostriker
   (HO) SCF basis for spherical-ish systems, a disc basis for flattened
   axisymmetric systems, an azimuthal-harmonic expansion
   (`AzimuthalHarmonicPotential`) for bars, spirals and other non-axisymmetric
   discs, or, for a system built from physically distinct species (e.g. a
   stellar disc embedded in a dark-matter halo), an independent fit per
   species superposed into one `MultiComponentPotential` — and **check** it
   agrees with the simulation potential to `< X%`. Black holes are attached as
   softened point masses; a bound SMBH binary inside its sphere of influence
   is attached as one point mass at its centre of mass.
3. **Integrate** the orbits of chosen particle families in that potential for
   `N` orbital periods. A tumbling figure is handled by rotating the potential
   rigidly at its pattern speed, which is estimated from the snapshot by default.
   Orbits are integrated in the inertial frame and analysed in the frame
   co-rotating with the figure.
4. **Fourier-transform** each orbit to find resonances along the principal axes.
5. **Classify** orbits: a geometric shape (box, short-axis tube, inner/outer
   long-axis tube, rosette, …), boxlet type (banana, fish, pretzel, …), sense
   (prograde/retrograde), regularity (chaotic or not) and, in a rotating
   figure, resonances with the pattern (x1, x2, corotation, …), combined into
   one named family per orbit, with reliability flags. The thresholds are
   calibrated on exact orbit families of static and slowly tumbling perfect
   ellipsoids. Orbits flagged as interacting with a central SMBH binary
   (pericentre within its semimajor axis) can be dropped. Optionally, each
   orbit can also be labelled co- or counter-rotating relative to a chosen
   reference spin (the whole field, a family, or a family within a radius).
6. **Store** each particle's classification and orbit properties.

Usage, configuration guides and the API reference are on the
[wiki](https://github.com/alex-rawlings/lanfear/wiki).

## Requirements

- Python ≥ 3.11 (developed against 3.13), NumPy, SciPy, h5py,
  matplotlib.
- To build the C++ extension (`.[build]`): pybind11 ≥ 2.10, CMake ≥ 3.15,
  Boost ≥ 1.70.
- Optional: mpi4py for MPI-parallel orbit integration (`.[mpi]`); ruff, pytest,
  mpmath, pre-commit for development (`.[dev]`); Sphinx, furo to build the
  docs site (`.[docs]`, only needed if previewing it locally — see the
  [wiki](https://github.com/alex-rawlings/lanfear/wiki)).

## Building

```bash
./build.sh
```

This produces `lanfear/_core*.so` in place. Add the repository root to
`PYTHONPATH` (or `cd` here) so `import lanfear` works.

### Installing into a virtual environment

After building the extension with `./build.sh`, install the package with pip so
`import lanfear` works from anywhere in the environment:

```bash
pip install -e .          # editable: picks up the in-place _core*.so
# or
pip install .             # regular install (bundles the built _core*.so)

pip install -e ".[mpi]"   # also install mpi4py for parallel runs
pip install -e ".[dev]"   # ruff, pre-commit, pytest, pytest-cov, mpmath
pip install -e ".[docs]"  # sphinx, furo -- only if previewing the docs site locally
pip install -e ".[all]"   # every optional dependency (mpi + build + dev + docs)
```

The compiled extension is ABI-specific to the Python it was built against, so build and install in the same environment; the wheel
is not portable across machines/Python versions.

## Testing

```bash
pytest tests                                   # run the test suite
pytest tests --cov=lanfear --cov-report=term-missing   # with coverage
```

GitHub Actions runs ruff ([ruff.yml](.github/workflows/ruff.yml)) and the test
suite with a coverage report ([tests.yml](.github/workflows/tests.yml)) on every
pull request and push to `main`.

## AI Policy  
Herein, AI refers to generative artifical intelligence tools, such as Large Language Models (LLMs), that can generate, edit, or communicate text/code in a human-like format.

In general, usage of AI is accepted for developing the LANFEAR project, provided it is meaningful and has been performed with human supervision. 
Please note however that the addition of "Coauthored by" tags for AI models is prohibited.
Code from fully-autonomous agents or unreviewed 'AI dumps' are not permitted.
All code must be reviewed by, and hence responsibility taken by, the human submitter, and not an AI agent. 
Code that has been generated with the assistance of AI agents should disclose this in the submitted pull request. 

We align with similar policies adopted by many major open-source projects (numpy, scipy, django, etc), which have identified unverified AI-generated contributions as disruptive, counterproductive, and a drain on limited maintainer time.
We acknowledge in particular the developers at numpy and django, which has largely served as the base for this AI policy statement.


## References

- Hernquist & Ostriker 1992, ApJ 386, 375 (SCF / HO basis).
- Miyamoto & Nagai 1975, PASJ 27, 533 (disc density-potential pair).
- Vasiliev 2019, MNRAS 482, 1525 (AGAMA; azimuthal-harmonic potential).
- Cohl & Tohline 1999, ApJ 527, 86 (azimuthal harmonics of a point mass's potential).
- Laskar 1990, Icarus 88, 266 (frequency-map analysis and diffusion rate); Valluri & Merritt 1998 (NAFF frequency analysis).
- Carpintero & Aguilar 1998, MNRAS 298, 1 (frequency-based classification).
- Frigo et al. 2021, MNRAS 508, 4610 (irregular/chaotic orbit classification).
- Dehnen, Semczuk & Schönrich 2023, MNRAS (single-snapshot pattern speed).

[![Ruff PR Check](https://github.com/alex-rawlings/lanfear/actions/workflows/ruff.yml/badge.svg)](https://github.com/alex-rawlings/lanfear/actions/workflows/ruff.yml)
[![Tests](https://github.com/alex-rawlings/lanfear/actions/workflows/tests.yml/badge.svg)](https://github.com/alex-rawlings/lanfear/actions/workflows/tests.yml)

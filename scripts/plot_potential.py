"""Plot a slice of a fitted potential and check it against direct summation.

For the azimuthal-harmonic potential it also plots the azimuthal Fourier
amplitudes and phases of the fitted particles (A_m / A_0 against radius, with
the shot-noise level) and prints the bar strength and length.

    python scripts/plot_potential.py snap.hdf5
    python scripts/plot_potential.py snap.hdf5 --potential azimuthal_harmonic \\
        --symmetry bisymmetric --m-max 6
"""

import argparse
import os

import numpy as np

import lanfear as lf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(type=str, help="Gadget snapshot file", dest="file")
    ap.add_argument(
        "--potential",
        choices=["scf", "azimuthal_harmonic"],
        default="scf",
        help="potential type to fit (default scf)",
    )
    ap.add_argument("--n-max", type=int, default=10, help="SCF radial order")
    ap.add_argument("--l-max", type=int, default=4, help="SCF angular order")
    ap.add_argument("--m-max", type=int, default=6, help="azimuthal order")
    ap.add_argument(
        "--symmetry",
        choices=sorted(lf.SYMMETRIES),
        default="none",
        help="symmetry of the azimuthal-harmonic fit (default none)",
    )
    ap.add_argument(
        "--centre",
        type=str,
        default="auto",
        help="centring for ParticleSystem.prepare; 'auto' (default) centres on the "
        "black holes if the snapshot has any, else by shrinking sphere",
    )
    ap.add_argument("--slice-centre", type=float, nargs="+", default=[0, 0, 0])
    ap.add_argument("--length", type=float, nargs="+", default=[10, 10])
    ap.add_argument("--plane", type=str, choices=["xy", "xz", "yz"], default="xy")
    ap.add_argument("--figdir", type=str, help="figure directory", default="figures")
    args = ap.parse_args()
    lf.set_verbosity("INFO")

    assert len(args.slice_centre) == 3 and len(args.length) == 2

    particles = lf.ParticleSystem.from_gadget_hdf5(args.file)
    centre = args.centre
    if centre == "auto":
        centre = "bh_all" if np.any(particles.species == "BH") else "shrinking_sphere"
    particles.prepare(centre=centre)
    print(f"BH positions:\n{particles.black_holes.pos}")
    if args.potential == "azimuthal_harmonic":
        potential = lf.AzimuthalHarmonicPotential.from_particles(
            particles, m_max=args.m_max, symmetry=args.symmetry
        )
    else:
        potential = lf.SCFPotential.from_particles(
            particles, n_max=args.n_max, l_max=args.l_max
        )

    os.makedirs(args.figdir, exist_ok=True)
    axes = potential.plot_potential_plane(
        centre=args.slice_centre, box_size=args.length, plane=args.plane
    )
    axes[0].figure.savefig(os.path.join(args.figdir, "potential_slice.png"), dpi=300)

    if args.potential == "azimuthal_harmonic":
        amplitudes = potential.harmonic_amplitudes()
        axes = amplitudes.plot()
        axes[0].figure.savefig(
            os.path.join(args.figdir, "harmonic_amplitudes.png"), dpi=300
        )
        bar = potential.bar_strength()
        if bar.significant:
            print(
                f"Bar: A2/A0 = {bar.strength:.3f} at R = {bar.radius:.3g}, major axis "
                f"at {np.degrees(bar.phase):.1f} deg; length {bar.phase_constant_radius:.3g} "
                f"(phase constant) / {bar.half_maximum_radius:.3g} (half maximum)"
            )
        else:
            print(f"No significant m = 2 structure (max A2/A0 = {bar.strength:.3f})")

    POT_TOL = 0.01
    pot_result = potential.validate()
    assert pot_result.passed(
        POT_TOL
    ), f"median relerr {pot_result.median:.3%} exceeds tolerance {POT_TOL:.1%}"
    print(f"PASS: median agreement {pot_result.median:.3%} < {POT_TOL:.1%}")


if __name__ == "__main__":
    main()

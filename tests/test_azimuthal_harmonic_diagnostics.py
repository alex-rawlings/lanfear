"""Azimuthal-harmonic potential: diagnostics and truncation.

* ``harmonic_amplitudes`` recovers the amplitude and phase of a known m = 2
  density perturbation, and an axisymmetric disc gives amplitudes at the
  shot-noise level it reports;
* ``bar_strength`` measures a bar's strength, orientation and length (phase
  constancy and half maximum) in a disc whose bar gives way to twisting spiral
  arms;
* fitting with a symmetry that drops odd orders warns when the particles have
  significant m = 1 (here a centring offset), and stays quiet otherwise;
* ``truncation_convergence`` returns a sweep whose error falls with m_max on a
  bar and plots;
* ``scripts/sweep_truncation.py --potential azimuthal_harmonic`` runs.

    python tests/test_azimuthal_harmonic_diagnostics.py
"""

import contextlib
import logging
import os
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pytest  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import lanfear as lf  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_azimuthal_harmonic_fit import bar_system, particle_system  # noqa: E402

BAR_AMPLITUDE = 0.3
BAR_RADIUS = 2.0
BAR_PHASE = 0.4  # radians
SPIRAL_AMPLITUDE = 0.1


def perturbed_disc(
    n, seed=0, bar_amplitude=BAR_AMPLITUDE, spiral_amplitude=SPIRAL_AMPLITUDE
):
    """Exponential disc with A_2/A_0 = bar_amplitude at fixed phase inside BAR_RADIUS
    and spiral_amplitude with a phase twisting by 1.5 rad per unit radius beyond.

    The azimuthal density is 1 + 2 A cos(2 (phi - phase)), so A_2/A_0 = A.
    """
    rng = np.random.default_rng(seed)
    R = rng.gamma(2.0, 1.0, n)
    inside = R < BAR_RADIUS
    amplitude = np.where(inside, bar_amplitude, spiral_amplitude)
    phase = np.where(inside, BAR_PHASE, BAR_PHASE + 1.5 * (R - BAR_RADIUS))
    azimuth = np.empty(n)
    todo = np.arange(n)
    while len(todo):
        trial = rng.uniform(-np.pi, np.pi, len(todo))
        a = amplitude[todo]
        accept = rng.uniform(0.0, 1.0 + 2.0 * a, len(todo)) < 1.0 + 2.0 * a * np.cos(
            2.0 * (trial - phase[todo])
        )
        azimuth[todo[accept]] = trial[accept]
        todo = todo[~accept]
    z = 0.1 * np.arctanh(rng.uniform(-1.0, 1.0, n))
    return np.c_[R * np.cos(azimuth), R * np.sin(azimuth), z]


@pytest.fixture(scope="module")
def barred_disc():
    pos = perturbed_disc(200_000)
    return pos, np.full(len(pos), 1.0 / len(pos))


def test_amplitudes_recover_known_perturbation(barred_disc):
    pos, mass = barred_disc
    amplitudes = lf.harmonic_amplitudes(
        pos, mass, np.geomspace(0.3, 1.8, 8), m_values=(1, 2, 3, 4)
    )
    a2, p2 = amplitudes.of(2)
    noise = amplitudes.noise
    print(f"  A2 {np.round(a2, 3)}; noise {np.round(noise, 3)}")
    assert np.all(np.abs(a2 - BAR_AMPLITUDE) < 4 * noise)
    phase_error = (p2 - BAR_PHASE + 0.5 * np.pi) % np.pi - 0.5 * np.pi
    assert np.all(np.abs(phase_error) < np.radians(5))
    for m in (1, 3, 4):  # absent orders sit at the shot-noise level
        assert np.all(amplitudes.of(m)[0] < 4 * noise)
    assert amplitudes.n_particles.sum() > 0
    with pytest.raises(ValueError):
        amplitudes.of(6)


def test_axisymmetric_disc_is_at_noise_level():
    rng = np.random.default_rng(1)
    n = 50_000
    R = rng.gamma(2.0, 1.0, n)
    azimuth = rng.uniform(-np.pi, np.pi, n)
    pos = np.c_[R * np.cos(azimuth), R * np.sin(azimuth), np.zeros(n)]
    amplitudes = lf.harmonic_amplitudes(pos, np.ones(n), np.geomspace(0.3, 5, 10))
    ratio = amplitudes.amplitude / amplitudes.noise[:, None]
    print(f"  amplitude / noise: median {np.median(ratio):.2f}, max {ratio.max():.2f}")
    assert 0.5 < np.median(ratio) < 1.5 and ratio.max() < 4.0


def test_bar_strength_and_length(barred_disc):
    pos, mass = barred_disc
    amplitudes = lf.harmonic_amplitudes(pos, mass, np.geomspace(0.2, 6.0, 25), (2,))
    bar = lf.bar_strength(amplitudes)
    print(
        f"  strength {bar.strength:.3f}, phase {np.degrees(bar.phase):.1f} deg, "
        f"phase-constant radius {bar.phase_constant_radius:.2f}, "
        f"half-maximum radius {bar.half_maximum_radius:.2f}"
    )
    assert bar.significant
    assert abs(bar.strength - BAR_AMPLITUDE) < 0.04
    assert abs(bar.phase - BAR_PHASE) < np.radians(8)
    bin_width = np.log(6.0 / 0.2) / 25  # in log radius
    for length in (bar.phase_constant_radius, bar.half_maximum_radius):
        assert abs(np.log(length / BAR_RADIUS)) < 1.5 * bin_width


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bar_strength_ignores_sparse_annuli(seed):
    """Outer annuli holding a few particles do not hide the bar."""
    pos = perturbed_disc(20_000, seed=seed)
    amplitudes = lf.harmonic_amplitudes(
        pos, np.ones(len(pos)), np.geomspace(0.3, 12.0, 31), (2,)
    )
    bar = lf.bar_strength(amplitudes)
    assert bar.significant
    assert bar.radius < BAR_RADIUS
    assert bar.strength < 2 * BAR_AMPLITUDE


def test_half_maximum_radius_skips_empty_annulus():
    """An empty annulus is interpolated across, from the last filled one."""
    amplitude = np.array([0.4, np.nan, 0.1, 0.1])
    amplitudes = lf.HarmonicAmplitudes(
        edges=np.arange(5.0),
        radius=np.arange(4.0) + 0.5,
        m_values=np.array([2]),
        amplitude=amplitude[:, None],
        phase=np.where(np.isnan(amplitude), np.nan, 0.0)[:, None],
        noise=np.full(4, 0.01),
        n_particles=np.array([100, 0, 100, 100]),
    )
    # 0.4 at R = 0.5 falls to 0.1 at R = 2.5, crossing 0.2 two thirds of the way.
    expected = 0.5 + 2.0 * 2.0 / 3.0
    assert np.isclose(lf.bar_strength(amplitudes).half_maximum_radius, expected)


def test_no_bar_is_not_significant():
    pos = perturbed_disc(20_000, seed=2, bar_amplitude=0.0, spiral_amplitude=0.0)
    amplitudes = lf.harmonic_amplitudes(pos, np.ones(len(pos)), np.geomspace(0.5, 4, 6))
    assert not lf.bar_strength(amplitudes, significance=5.0).significant


def test_potential_methods_and_plot(barred_disc):
    pos, mass = barred_disc
    ps = particle_system(pos[:30_000], mass=mass[:30_000] * len(mass) / 30_000)
    pot = lf.AzimuthalHarmonicPotential.from_particles(
        ps, m_max=4, symmetry="bisymmetric", n_radial=20, progress=False, G=1.0
    )
    amplitudes = pot.harmonic_amplitudes(n_bins=12)
    assert list(amplitudes.m_values) == [1, 2, 3, 4]
    assert len(amplitudes.radius) == 12
    bar = pot.bar_strength(edges=np.geomspace(0.3, 5.0, 15))
    assert bar.significant and abs(bar.strength - BAR_AMPLITUDE) < 0.06
    axes = amplitudes.plot(m_values=(2, 4))
    assert len(axes) == 2 and len(axes[0].lines) == 3  # m = 2, 4 and the noise


@contextlib.contextmanager
def captured_warnings():
    """Collect the warnings logged by lanfear.azimuthal_harmonic_potential."""
    messages = []
    handler = logging.Handler(level=logging.WARNING)
    handler.emit = lambda record: messages.append(record.getMessage())
    log = logging.getLogger("lanfear.azimuthal_harmonic_potential")
    log.addHandler(handler)
    try:
        yield messages
    finally:
        log.removeHandler(handler)


def test_lopsidedness_warning():
    """An even-m symmetry warns about real m = 1, e.g. from an offset centre."""
    ps = bar_system(8_000, seed=8)
    options = dict(m_max=2, n_radial=12, progress=False, G=1.0, softening=0.1)
    with captured_warnings() as messages:
        lf.AzimuthalHarmonicPotential.from_particles(
            ps, symmetry="bisymmetric", **options
        )
    assert not messages
    shifted = particle_system(ps.pos + [0.5, 0.0, 0.0])
    with captured_warnings() as messages:
        lf.AzimuthalHarmonicPotential.from_particles(
            shifted, symmetry="bisymmetric", **options
        )
        assert len(messages) == 1 and "A_1/A_0" in messages[0]
        lf.AzimuthalHarmonicPotential.from_particles(
            shifted, symmetry="none", **options
        )
        assert len(messages) == 1  # odd orders kept: nothing discarded, no warning


def test_truncation_convergence():
    """Error falls once m_max reaches the bar's m = 2."""
    ps = bar_system(8_000, seed=7)
    sweep = lf.AzimuthalHarmonicPotential.truncation_convergence(
        ps,
        m_max_values=[0, 2, 4],
        n_radial_values=[12, 20],
        G=1.0,
        build_kwargs={"symmetry": "bisymmetric"},
        n_points=500,
    )
    print(
        f"  error vs m_max {sweep.median_error_vs_m}; vs n_radial {sweep.median_error_vs_n}"
    )
    assert sweep.n_radial_at_m == 20 and sweep.m_max_at_n == 4
    assert sweep.median_error_vs_m[1] < 0.3 * sweep.median_error_vs_m[0]
    assert len(sweep.plot()) == 2


def test_sweep_script(tmp_path):
    """The sweep script runs for the azimuthal-harmonic potential."""
    plot = tmp_path / "sweep.png"
    result = subprocess.run(
        [
            sys.executable,
            os.path.join(ROOT, "scripts", "sweep_truncation.py"),
            "--potential",
            "azimuthal_harmonic",
            "--n",
            "6000",
            "--m-max-values",
            "0",
            "2",
            "--n-radial-values",
            "12",
            "16",
            "--n-points",
            "300",
            "--plot",
            str(plot),
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "4")},
        timeout=600,
    )
    print(result.stdout[-800:])
    assert result.returncode == 0, result.stderr[-2000:]
    assert "Recommended: m_max=" in result.stdout
    assert plot.exists()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))

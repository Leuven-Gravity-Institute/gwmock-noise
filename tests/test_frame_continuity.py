"""A stream cut into frames is the stream generated in one call, whatever the frame length."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from gwmock_noise import ColoredNoiseSimulator
from gwmock_noise.simulators import CorrelatedNoiseSimulator, NoiseSimulator, SchumannNoiseSimulator
from gwmock_noise.simulators._stitching import OverlapAddStitcher
from gwmock_noise.simulators.autoregressive import ARNoiseSimulator
from gwmock_noise.simulators.overlap_save import OverlapSaveFirSimulator
from gwmock_noise.simulators.spectral_lines import SpectralLine, SpectralLineSimulator

SAMPLING_FREQUENCY = 64.0
WINDOW_DURATION = 4.0
STEP = 128  # samples each window adds: half of 4 s at 64 Hz
DETECTORS = ["H1", "L1"]
SEED = 42

# Frame lengths in samples: a multiple of the step, shorter than it, longer, and mixed, including
# frames served wholly from what the frame before left over.
FRAMES = {
    "one step": [STEP] * 6,
    "two steps": [2 * STEP] * 3,
    "half a step": [STEP // 2] * 9,
    "shorter": [50] * 11,
    "longer": [300] * 4,
    "one sample over": [STEP + 1] * 5,
    "mixed": [7, 1, 300, 20, STEP, 1, 255, 90],
}


def _table(path: Path, scale: float) -> Path:
    frequencies = np.linspace(0.0, SAMPLING_FREQUENCY / 2.0, 257)
    np.savetxt(path, np.column_stack((frequencies, scale / (1.0 + frequencies**2))))
    return path


def _colored(tmp_path: Path) -> NoiseSimulator:
    return ColoredNoiseSimulator(
        psd_file=_table(tmp_path / "psd.txt", 1.0),
        detectors=DETECTORS,
        sampling_frequency=SAMPLING_FREQUENCY,
        window_duration=WINDOW_DURATION,
        seed=SEED,
    )


def _scheduled(tmp_path: Path) -> NoiseSimulator:
    schedule = [(0.0, _table(tmp_path / "quiet.txt", 1.0)), (12.0, _table(tmp_path / "loud.txt", 9.0))]
    return ColoredNoiseSimulator(
        psd_schedule=schedule,
        detectors=DETECTORS,
        sampling_frequency=SAMPLING_FREQUENCY,
        window_duration=WINDOW_DURATION,
        seed=SEED,
    )


def _odd_window(tmp_path: Path) -> NoiseSimulator:
    return ColoredNoiseSimulator(
        psd_file=_table(tmp_path / "psd.txt", 1.0),
        detectors=DETECTORS,
        sampling_frequency=SAMPLING_FREQUENCY,
        window_duration=257 / SAMPLING_FREQUENCY,
        seed=SEED,
    )


def _correlated(tmp_path: Path) -> NoiseSimulator:
    psd = _table(tmp_path / "psd.txt", 1.0)
    return CorrelatedNoiseSimulator(
        psd_files=dict.fromkeys(DETECTORS, psd),
        csd_files={("H1", "L1"): _table(tmp_path / "csd.txt", 0.3)},
        detectors=DETECTORS,
        sampling_frequency=SAMPLING_FREQUENCY,
        window_duration=WINDOW_DURATION,
        seed=SEED,
    )


def _schumann(tmp_path: Path) -> NoiseSimulator:
    coupling = _table(tmp_path / "coupling.txt", 1.0)
    return SchumannNoiseSimulator(
        detectors=DETECTORS,
        positions={"H1": (46.455, -119.408), "L1": (30.563, -90.774)},
        coupling_files=dict.fromkeys(DETECTORS, coupling),
        sampling_frequency=SAMPLING_FREQUENCY,
        low_frequency_cutoff=2.0,
        high_frequency_cutoff=30.0,
        window_duration=WINDOW_DURATION,
        seed=SEED,
    )


STITCHED: dict[str, Callable[[Path], NoiseSimulator]] = {
    "colored": _colored,
    "colored, scheduled": _scheduled,
    "colored, odd window": _odd_window,
    "correlated": _correlated,
    "schumann": _schumann,
}


def _generate(simulator: NoiseSimulator, frames: list[int], *, start: bool = True) -> np.ndarray:
    """Return the frames of *simulator* joined end to end, one row per detector."""
    joined = []
    for index, samples in enumerate(frames):
        seed = SEED if start and index == 0 else None
        strain = simulator.generate(samples / SAMPLING_FREQUENCY, SAMPLING_FREQUENCY, DETECTORS, seed)
        joined.append(np.array([strain[detector] for detector in DETECTORS]))
    return np.concatenate(joined, axis=1)


@pytest.mark.parametrize("frames", FRAMES.values(), ids=FRAMES)
@pytest.mark.parametrize("make", STITCHED.values(), ids=STITCHED)
def test_frames_equal_one_uninterrupted_draw(tmp_path: Path, make: Callable, frames: list[int]) -> None:
    """No sample is dropped or repeated where one frame ends and the next begins."""
    np.testing.assert_array_equal(_generate(make(tmp_path), frames), _generate(make(tmp_path), [sum(frames)]))


@pytest.mark.parametrize("frames", FRAMES.values(), ids=FRAMES)
@pytest.mark.parametrize("make", [_colored, _scheduled, _odd_window], ids=["one PSD", "scheduled", "odd window"])
def test_a_stream_resumed_after_any_frame_continues_unchanged(
    tmp_path: Path, make: Callable, frames: list[int]
) -> None:
    """The snapshot recovers the samples left over from the last step, without storing any."""
    whole = _generate(make(tmp_path), [sum(frames)])
    ends = np.cumsum(frames)
    for stop in range(1, len(frames)):
        stopped = make(tmp_path)
        _generate(stopped, frames[:stop])
        snapshot = json.loads(json.dumps(stopped.export_state()))

        resumed = make(tmp_path)
        resumed.import_state(snapshot)
        tail = _generate(resumed, frames[stop:], start=False)

        np.testing.assert_array_equal(tail, whole[:, ends[stop - 1] :])


def test_a_resumed_stream_can_be_stopped_and_resumed_again(tmp_path: Path) -> None:
    """A snapshot taken right after an import, before any draw, still recovers the left-over samples."""
    frames = [50, 100, 77]
    whole = _generate(_colored(tmp_path), [sum(frames)])
    simulator = _colored(tmp_path)
    parts = [_generate(simulator, frames[:1])]
    for samples in frames[1:]:
        for _ in range(2):
            snapshot = simulator.export_state()
            simulator = _colored(tmp_path)
            simulator.import_state(snapshot)
        parts.append(_generate(simulator, [samples], start=False))
    np.testing.assert_array_equal(np.concatenate(parts, axis=1), whole)


def _fail_once(simulator: NoiseSimulator, call: int, *, after: int) -> None:
    """Make the *call*-th window fail once, *after* that many detectors used their generators."""
    draw = simulator._generate_single_realization
    calls = []

    def fail(detector: str) -> np.ndarray:
        calls.append(detector)
        if len(calls) == (call - 1) * len(DETECTORS) + after + 1:
            raise OSError("not now")
        return draw(detector)

    simulator._generate_single_realization = fail


@pytest.mark.parametrize("make", [_colored, _scheduled])
@pytest.mark.parametrize("call", [1, 2])
@pytest.mark.parametrize("after", [0, 1])
def test_a_call_that_failed_can_be_repeated(tmp_path: Path, make: Callable, call: int, after: int) -> None:
    """The stream goes on as if nothing had failed, and so does one resumed from a later state."""
    frames = [50] * 3 + [300] * 3
    whole = _generate(make(tmp_path), [sum(frames)])
    simulator = make(tmp_path)
    before = _generate(simulator, frames[:3])
    _fail_once(simulator, call, after=after)
    with pytest.raises(OSError, match="not now"):
        _generate(simulator, frames[3:4], start=False)
    again = _generate(simulator, frames[3:4], start=False)
    state = json.loads(json.dumps(simulator.export_state()))
    rest = _generate(simulator, frames[4:], start=False)
    np.testing.assert_array_equal(np.concatenate([before, again, rest], axis=1), whole)

    resumed = make(tmp_path)
    resumed.import_state(state)
    np.testing.assert_array_equal(_generate(resumed, frames[4:], start=False), rest)


@pytest.mark.parametrize("call", [1, 2])
@pytest.mark.parametrize("after", [0, 1])
def test_a_resume_that_failed_changes_nothing(tmp_path: Path, call: int, after: int) -> None:
    """The simulator continues its own stream, or resumes at the second attempt."""
    stopped = _colored(tmp_path)
    _generate(stopped, [300])
    state = stopped.export_state()
    expected = _generate(stopped, [300], start=False)

    simulator = _colored(tmp_path)
    own = _generate(_colored(tmp_path), [50, 200])
    head = _generate(simulator, [50])
    exported = simulator.export_state()
    _fail_once(simulator, call, after=after)
    with pytest.raises(OSError, match="not now"):
        simulator.import_state(state)
    assert simulator.export_state() == exported
    np.testing.assert_array_equal(np.concatenate([head, _generate(simulator, [200], start=False)], axis=1), own)
    simulator.import_state(state)
    np.testing.assert_array_equal(_generate(simulator, [300], start=False), expected)


def test_generators_bound_during_a_failed_draw_are_dropped() -> None:
    """The error that stopped the draw is the one raised, and the first generators go on where they were."""
    rng = np.random.default_rng(SEED)
    expected = np.random.default_rng(SEED).standard_normal(8)
    stitcher = OverlapAddStitcher(["H1"], window_size=8, overlap_size=4)
    stitcher.bind_rngs({"H1": rng})

    def bind_others() -> dict[str, np.ndarray]:
        rng.standard_normal(3)
        stitcher.bind_rngs({"H1": np.random.Generator(np.random.MT19937(1))})
        raise OSError("not now")

    with pytest.raises(OSError, match="not now"):
        stitcher.stitch(n_samples=4, chunk_generator=bind_others)
    assert stitcher._rngs == {"H1": rng}
    np.testing.assert_array_equal(rng.standard_normal(8), expected)


def test_a_new_seed_starts_a_new_stream(tmp_path: Path) -> None:
    """Samples left over from one stream never open the next."""
    simulator = _colored(tmp_path)
    first = _generate(simulator, [50])
    np.testing.assert_array_equal(_generate(simulator, [50]), first)


def test_a_snapshot_from_before_left_over_samples_were_kept_still_resumes(tmp_path: Path) -> None:
    """Version 1 snapshots of streams that stopped on a step boundary continue as before."""
    stopped = _colored(tmp_path)
    _generate(stopped, [2 * STEP])
    snapshot = stopped.export_state()
    snapshot["last_chunk_midpoint"] = STEP
    snapshot["stitcher"]["format_version"] = 1
    del snapshot["stitcher"]["remainder_samples"]

    resumed = _colored(tmp_path)
    resumed.import_state(snapshot)

    np.testing.assert_array_equal(
        _generate(resumed, [STEP], start=False), _generate(_colored(tmp_path), [3 * STEP])[:, 2 * STEP :]
    )


@pytest.mark.parametrize("remainder", [-1, 4])
def test_a_snapshot_with_an_impossible_remainder_is_refused(remainder: int) -> None:
    """The step here is 4 samples, so at most 3 can be left over."""
    stitcher, state = _stopped_stitcher()
    state["remainder_samples"] = remainder
    with pytest.raises(ValueError, match="impossible number of samples"):
        stitcher.import_state(state, lambda: {"H1": np.zeros(8)})


def test_a_snapshot_missing_the_state_behind_its_remainder_is_refused() -> None:
    """Without it the left-over samples cannot be regenerated, and dropping them would break the stream."""
    stitcher, state = _stopped_stitcher()
    assert state["remainder_samples"] == 1
    del state["previous_rng_state"]
    with pytest.raises(ValueError, match="left-over samples"):
        stitcher.import_state(state, lambda: {"H1": np.zeros(8)})


def _stopped_stitcher() -> tuple[OverlapAddStitcher, dict]:
    rng = np.random.default_rng(1)
    stitcher = OverlapAddStitcher(["H1"], window_size=8, overlap_size=4)
    stitcher.bind_rngs({"H1": rng})
    stitcher.stitch(n_samples=3, chunk_generator=lambda: {"H1": rng.standard_normal(8)})
    return stitcher, stitcher.export_state()


def _autoregressive(tmp_path: Path) -> NoiseSimulator:
    return ARNoiseSimulator(
        psd_file=_table(tmp_path / "psd.txt", 1.0),
        order=16,
        detectors=DETECTORS,
        sampling_frequency=SAMPLING_FREQUENCY,
        seed=SEED,
    )


def _overlap_save(tmp_path: Path) -> NoiseSimulator:
    return OverlapSaveFirSimulator(
        psd_file=_table(tmp_path / "psd.txt", 1.0),
        filter_length=256,
        detectors=DETECTORS,
        sampling_frequency=SAMPLING_FREQUENCY,
        seed=SEED,
    )


def _spectral_lines(tmp_path: Path) -> NoiseSimulator:
    return SpectralLineSimulator(
        lines=[SpectralLine(frequency=5.3, amplitude=2.0)],
        detectors=DETECTORS,
        sampling_frequency=SAMPLING_FREQUENCY,
        seed=SEED,
    )


@pytest.mark.parametrize("make", [_autoregressive, _overlap_save, _spectral_lines])
def test_generators_without_windows_are_continuous_too(tmp_path: Path, make: Callable) -> None:
    """These carry filter memory or phase, so frames agree to rounding."""
    frames = FRAMES["mixed"]
    whole = _generate(make(tmp_path), [sum(frames)])
    np.testing.assert_allclose(
        _generate(make(tmp_path), frames), whole, rtol=0.0, atol=1.0e-9 * float(np.abs(whole).max())
    )

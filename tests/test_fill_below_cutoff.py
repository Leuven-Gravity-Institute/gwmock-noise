"""Coloured noise that fills the band below its lower cutoff, so nothing added to it stands out there."""

from __future__ import annotations

import numpy as np
import pytest

from gwmock_noise.config import NoiseComponentConfig, NoiseConfig
from gwmock_noise.simulators import ColoredNoiseSimulator, CorrelatedNoiseSimulator
from gwmock_noise.spectral import load_spectral_series

_PSD = "ET2026a_10km_psd"
_RATE = 2048.0
_CUTOFF = 2.5
_SEGMENT = 16  # s, of the averaged spectra


def _simulator(**settings) -> ColoredNoiseSimulator:
    settings = {"psd_file": _PSD, "low_frequency_cutoff": _CUTOFF, "fill_below_cutoff": True, **settings}
    return ColoredNoiseSimulator(detectors=["A"], sampling_frequency=_RATE, duration=64.0, seed=3, **settings)


def _noise(duration: float, **settings) -> np.ndarray:
    return _simulator(**settings).generate(duration, _RATE, ["A"], seed=3)["A"]


def _envelope(strain: np.ndarray, low: float, high: float) -> np.ndarray:
    """Amplitude of *strain* in a band over time, without the ends of the data."""
    n, ramp = strain.size, int(16 * _RATE)
    window = np.ones(n)
    window[:ramp] = np.sin(np.linspace(0.0, np.pi / 2, ramp)) ** 4
    window[-ramp:] = window[:ramp][::-1]
    frequencies = np.fft.rfftfreq(n, 1 / _RATE)
    band = (frequencies >= low) & (frequencies <= high)
    analytic = np.zeros(n, dtype=complex)
    weight = np.sin(np.pi * (frequencies[band] - low) / (high - low)) ** 2
    analytic[: frequencies.size][band] = 2 * np.fft.rfft(strain * window)[band] * weight
    return np.abs(np.fft.ifft(analytic))[2 * ramp : -2 * ramp]


def _psd(frequencies: np.ndarray) -> np.ndarray:
    return np.interp(frequencies, *load_spectral_series(_PSD, kind="PSD"))


def _burst(n: int, snr: float, frequency: float = 70.0, quality: float = 3.0) -> np.ndarray:
    """A sine-Gaussian in the middle of the data, of the given signal-to-noise ratio above the cutoff."""
    time = (np.arange(n) - n // 2) / _RATE
    burst = np.sin(2 * np.pi * frequency * time) * np.exp(-((2 * np.pi * frequency * time / quality) ** 2) / 2)
    frequencies = np.fft.rfftfreq(n, 1 / _RATE)
    band = (frequencies >= _CUTOFF) & (frequencies < _RATE / 2)
    spectrum = np.fft.rfft(burst)[band] / _RATE
    return burst * snr / np.sqrt(4 * np.sum(np.abs(spectrum) ** 2 / _psd(frequencies[band])) * _RATE / n)


def test_without_the_setting_the_noise_is_unchanged():
    """The default leaves the band empty and every sample as before."""
    without = ColoredNoiseSimulator(
        psd_file=_PSD, low_frequency_cutoff=_CUTOFF, detectors=["A"], sampling_frequency=_RATE, duration=64.0, seed=3
    ).generate(64.0, _RATE, ["A"], seed=3)["A"]
    np.testing.assert_array_equal(without, _noise(64.0, fill_below_cutoff=False))
    simulator = _simulator(fill_below_cutoff=False)
    assert not simulator._psd[simulator._frequency_grid < _CUTOFF].any()


def test_the_band_below_the_cutoff_is_at_the_level_of_the_cutoff_and_the_band_above_follows_the_psd():
    """The averaged spectrum is flat below the cutoff and is the PSD above it."""
    n, count = int(_SEGMENT * _RATE), 128
    segments = _noise(_SEGMENT * count).reshape(count, n)
    window = np.hanning(n)
    power = np.mean(np.abs(np.fft.rfft(segments * window)) ** 2, axis=0) * 2 / (_RATE * np.sum(window**2))
    frequencies = np.fft.rfftfreq(n, 1 / _RATE)
    level = _psd(np.array([_CUTOFF]))[0]
    # Averages of 128 segments over at least 20 bins scatter by about 2 %; the PSD is steep, so it is compared by ratio.
    for low, high, target in (
        (0.5, 2.0, level),
        (3.0, 5.0, None),
        (10.0, 40.0, None),
        (100.0, 900.0, None),
        (1022.0, 1023.9, None),
    ):
        band = (frequencies >= low) & (frequencies <= high)
        expected = _psd(frequencies[band]) if target is None else target
        assert np.mean(power[band] / expected) == pytest.approx(1.0, abs=0.1), (low, high)


@pytest.mark.parametrize(("low", "high"), [(0.0, 0.5), (0.5, 1.0), (0.9, 1.9), (1.9, 2.4)])
def test_a_burst_of_snr_5_is_far_below_the_noise_in_every_band_at_the_edges(low, high):
    """A weak burst cannot be seen below the cutoff, nor at the Nyquist frequency."""
    noise = _noise(192.0)
    typical = np.median(_envelope(noise, low, high))
    assert _envelope(_burst(noise.size, 5.0), low, high).max() < 0.01 * typical


def test_a_burst_at_the_nyquist_frequency_does_not_stand_out_in_a_thin_edge():
    """The last hertz keeps its noise, so a burst there is as hard to see as one of the same SNR elsewhere."""
    low, high = 1023.9, 1024.0
    burst = _envelope(_burst(int(192 * _RATE), 5.0, 1023.95, quality=16000.0), low, high).max()
    on, off = (_envelope(_noise(192.0, fill_below_cutoff=fill), low, high) for fill in (True, False))
    assert burst < 5 * np.median(on)
    assert burst > 10 * np.median(off)


def test_a_band_that_ends_below_the_nyquist_frequency_keeps_its_upper_taper():
    """There the noise ends, and the taper is what keeps the end from ringing."""
    filled, plain = (_simulator(fill_below_cutoff=fill, high_frequency_cutoff=100.0) for fill in (True, False))
    upper = filled._frequency_grid > 50.0
    np.testing.assert_allclose(filled._psd[upper], plain._psd[upper], rtol=1e-9, atol=0.0)


def test_without_the_setting_the_same_burst_stands_out():
    """The defect the setting removes."""
    noise = _noise(192.0, fill_below_cutoff=False)
    typical = np.median(_envelope(noise, 0.9, 1.9))
    assert _envelope(_burst(noise.size, 5.0), 0.9, 1.9).max() > 100 * typical


def test_the_joins_of_the_noise_windows_do_not_show_below_the_cutoff():
    """The envelope of Gaussian noise passes 6 times its median once in 7e10 independent samples."""
    assert np.max(peaks := _envelope(_noise(256.0), 0.9, 1.9)) < 6 * np.median(peaks)
    empty = _envelope(_noise(256.0, fill_below_cutoff=False), 0.9, 1.9)
    assert np.max(empty) > 100 * np.median(empty)


def test_an_array_target_and_a_schedule_are_filled_too():
    """Every way of giving the PSD is filled."""
    grid = np.fft.rfftfreq(int(64 * _RATE), 1 / _RATE)
    array = np.where(grid > 0, 1.0 / np.maximum(grid, 0.1), 0.0)
    simulator = _simulator(psd_file=None, psd_array=array, frequencies=grid)
    below = grid < _CUTOFF
    assert np.all(simulator._psd[below] == array[np.flatnonzero(~below)[0]])
    np.testing.assert_array_equal(simulator._psd[~below], array[~below])
    scheduled = _simulator(psd_file=None, psd_schedule=[(0.0, _PSD), (100.0, "ET2026a_15km_psd")])
    for _, psd in scheduled._psd_anchors:
        assert np.all(psd[below] == psd[0])
        assert psd[0] > 0


def test_frames_and_a_resumed_stream_equal_one_long_stretch():
    """The filled noise is one continuous stream."""
    whole = _noise(96.0)
    simulator = _simulator()
    first = simulator.generate(40.0, _RATE, ["A"])["A"]
    resumed = _simulator()
    resumed.import_state(simulator.export_state())
    np.testing.assert_array_equal(np.concatenate([first, resumed.generate(56.0, _RATE, ["A"])["A"]]), whole)


@pytest.mark.parametrize("filled", [True, False])
def test_a_stream_saved_with_the_other_setting_is_refused(filled):
    """Resuming it would continue a different stream; a snapshot older than the setting was not filled."""
    saved = _simulator(fill_below_cutoff=filled)
    saved.generate(40.0, _RATE, ["A"])
    state = saved.export_state()
    with pytest.raises(ValueError, match=f"fill_below_cutoff={filled}"):
        _simulator(fill_below_cutoff=not filled).import_state(state)
    del state["fill_below_cutoff"]
    if filled:
        with pytest.raises(ValueError, match="fill_below_cutoff=False"):
            _simulator().import_state(state)
    else:
        _simulator(fill_below_cutoff=False).import_state(state)


def test_a_noise_configuration_takes_the_setting_and_its_metadata_says_so():
    """The setting is an option of the colored component and is recorded."""
    options = {"psd_file": _PSD, "low_frequency_cutoff": _CUTOFF, "fill_below_cutoff": True}
    config = NoiseConfig(
        detectors=["A"],
        duration=64.0,
        sampling_frequency=_RATE,
        seed=3,
        components=[NoiseComponentConfig(simulator="colored", options=options)],
    )
    built = ColoredNoiseSimulator.from_component(config.components[0], config)
    assert built.metadata["colored_noise"]["fill_below_cutoff"] is True
    np.testing.assert_array_equal(built.generate(64.0, _RATE, ["A"])["A"], _noise(64.0))


@pytest.mark.parametrize(
    ("samples", "low", "high", "expected"),
    [
        (16, 2.5, None, [4, 4, 4, 4, 5, 6, 7, 8, 9]),
        (16, 3.0, None, [4, 4, 4, 4, 5, 6, 7, 8, 9]),
        (16, 2.5, 2.6, [4, 4, 4, 0, 0, 0, 0, 0, 0]),  # the bin that gives the level lies above the band
        (17, 7.8, None, [9] * 9),  # no bin at or above the cutoff: the last one is at 7.53 Hz
    ],
)
def test_an_array_fills_from_its_first_bin_at_or_above_the_cutoff(samples, low, high, expected):
    """An array may be zero below the cutoff, so nothing is interpolated across it."""
    frequencies = np.fft.rfftfreq(samples, 1 / 16.0)
    psd = np.where(np.arange(9) >= 3, np.arange(9) + 1.0, 0.0)
    simulator = ColoredNoiseSimulator(
        psd_array=psd,
        frequencies=frequencies,
        detectors=["A"],
        sampling_frequency=16.0,
        window_duration=samples / 16.0,
        low_frequency_cutoff=low,
        high_frequency_cutoff=high,
        fill_below_cutoff=True,
    )
    np.testing.assert_array_equal(simulator._array_psd_on_grid(), expected)


def test_what_cannot_be_filled_is_refused():
    """A wrong type, a PSD without a level at the cutoff, and simulators without the setting."""
    with pytest.raises(TypeError, match="fill_below_cutoff must be true or false"):
        _simulator(fill_below_cutoff="yes")
    with pytest.raises(ValueError, match=r"positive at low_frequency_cutoff \(0\.5 Hz\)"):
        _simulator(low_frequency_cutoff=0.5)  # the table starts at 1 Hz
    with pytest.raises(ValueError, match="cannot be combined with fill_below_cutoff"):
        ColoredNoiseSimulator(psd_file=_PSD, covariance_tolerance=0.1, fill_below_cutoff=True)
    setting = {"fill_below_cutoff": True}
    with pytest.raises(TypeError, match="fill_below_cutoff"):
        CorrelatedNoiseSimulator(psd_files={"A": _PSD}, csd_files={}, detectors=["A"], **setting)

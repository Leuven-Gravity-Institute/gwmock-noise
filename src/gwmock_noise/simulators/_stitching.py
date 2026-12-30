"""Shared overlap-add stitching for detector noise simulators."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import numpy as np

# Default synthesis window expressed as a fixed duration (seconds). A
# duration-based window keeps the frequency resolution ``df = 1 / window_duration``
# invariant to the sampling frequency. 64 s (df = 1/64 ~= 0.016 Hz) resolves ET
# PSD features (narrowest known: 0.092 Hz wide, at 14.964 Hz) and avoids the
# 16-32 s partial-resolution danger zone for sharp peaks.
DEFAULT_WINDOW_DURATION = 64

# Smallest window (samples) that still yields a positive overlap (>= 1).
MIN_WINDOW_SIZE = 2

# Version tag written into exported resume state so a payload from an
# incompatible layout is rejected instead of silently misread. Version 2 added
# the samples left over from the last step; a version 1 payload has none.
RESUME_STATE_FORMAT_VERSION = 2
_READABLE_RESUME_STATE_FORMATS = (1, RESUME_STATE_FORMAT_VERSION)

WINDOW_SIZE = 2048
OVERLAP_SIZE = WINDOW_SIZE // 2


def resolve_window_sizes(window_duration: float, sampling_frequency: float) -> tuple[int, int]:
    """Resolve a seconds-based window into ``(window_size, overlap_size)`` samples.

    Args:
        window_duration: Synthesis window length in seconds.
        sampling_frequency: Sampling frequency in Hz.

    Returns:
        A tuple of ``(window_size, overlap_size)`` in samples, with a half-window
        overlap.

    Raises:
        ValueError: If ``window_duration`` is not positive or is too short to span
            at least ``MIN_WINDOW_SIZE`` samples at the given sampling frequency.

    Note:
        A ``window_duration`` that puts ``df = 1 / window_duration`` within a
        factor of a few of a PSD feature's width can *partially* resolve that
        feature: only 1-3 grid points fall across it, so the sampled amplitude
        varies from chunk to chunk instead of converging. Prefer a
        ``window_duration`` that puts ``df`` either much coarser than the
        feature (fully smeared) or much finer (fully resolved) than one that
        lands in between.
    """
    if window_duration <= 0:
        raise ValueError("window_duration must be greater than zero.")
    window_size = round(window_duration * sampling_frequency)
    if window_size < MIN_WINDOW_SIZE:
        raise ValueError(
            "window_duration is too short for the sampling frequency: it must span "
            f"at least {MIN_WINDOW_SIZE} samples (got {window_size})."
        )
    overlap_size = window_size // 2
    return window_size, overlap_size


def warn_if_underresolved(
    *,
    delta_frequency: float,
    low_frequency_cutoff: float,
    reference_spacing: float | None = None,
    logger: logging.Logger,
    context: str = "",
) -> None:
    """Warn when the synthesis grid is too coarse to capture the target spectrum.

    Two conditions trigger a warning (see #139):

    * ``delta_frequency`` is coarser than ``low_frequency_cutoff`` — the band of
      interest is spanned by too few bins to shape it reliably.
    * ``delta_frequency`` is coarser than ``reference_spacing`` — the input
      spectrum is sampled (or varies) more finely than the synthesis grid, so its
      structure is lost.

    The warning is informational; generation proceeds regardless.
    """
    prefix = f"{context}: " if context else ""
    if low_frequency_cutoff > 0 and delta_frequency > low_frequency_cutoff:
        logger.warning(
            "%sfrequency resolution df=%.4g Hz is coarser than the low-frequency "
            "cutoff %.4g Hz; consider increasing window_duration.",
            prefix,
            delta_frequency,
            low_frequency_cutoff,
        )
    if reference_spacing is not None and reference_spacing > 0 and delta_frequency > reference_spacing:
        logger.warning(
            "%sfrequency resolution df=%.4g Hz is coarser than the input spectrum "
            "scale %.4g Hz; fine structure will be lost. Consider increasing window_duration.",
            prefix,
            delta_frequency,
            reference_spacing,
        )


class OverlapAddStitcher:
    """Blend adjacent noise chunks into a continuous time series."""

    def __init__(
        self,
        detectors: list[str],
        *,
        window_size: int = WINDOW_SIZE,
        overlap_size: int = OVERLAP_SIZE,
    ) -> None:
        self.window_size = window_size
        self.overlap_size = overlap_size
        if self.window_size <= 0:
            raise ValueError("window_size must be a positive integer.")
        if self.overlap_size <= 0:
            raise ValueError("overlap_size must be a positive integer.")
        # The pairwise blend preserves the process variance only while each sample
        # lies in at most two chunks; a longer overlap triple-covers samples and
        # damps the whole output.
        if 2 * self.overlap_size > self.window_size:
            raise ValueError("overlap_size must be at most half of window_size.")
        self.previous_strain: dict[str, np.ndarray] = {}
        self.chunk_counter = 0
        self._rngs: dict[str, np.random.Generator] | None = None
        self._pre_chunk_rng_states: dict[str, Any] | None = None
        self._pre_previous_chunk_rng_states: dict[str, Any] | None = None
        self._remainder: dict[str, np.ndarray] = {}
        self._window_out = np.cos(np.linspace(0.0, np.pi / 2.0, overlap_size))
        self._window_in = np.sin(np.linspace(0.0, np.pi / 2.0, overlap_size))
        self._blend_norm = np.sqrt(self._window_out**2 + self._window_in**2)
        self.configure_detectors(detectors)

    def configure_detectors(self, detectors: list[str]) -> None:
        """Update detector ordering and clear continuity state."""
        self.detectors = list(detectors)
        self.reset()

    def reset(self) -> None:
        """Clear any cached overlap history and stream bookkeeping."""
        self.previous_strain.clear()
        self._remainder = {}
        self.chunk_counter = 0
        self._pre_chunk_rng_states = None
        self._pre_previous_chunk_rng_states = None

    def bind_rngs(self, rngs: Mapping[str, np.random.Generator]) -> None:
        """Bind the per-detector bit generators checkpointed with each chunk.

        Args:
            rngs: One random-number generator per configured detector.

        Raises:
            ValueError: If the keys do not match the configured detectors.
        """
        if set(rngs) != set(self.detectors):
            raise ValueError("rngs keys must exactly match the configured detectors.")
        self._rngs = dict(rngs)

    def draw_chunk(self, chunk_generator: Callable[[], dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        """Draw one raw chunk, advancing the counter and checkpointing RNG state.

        The bit-generator states captured immediately before the last two draws
        are what :meth:`export_state` persists; restoring one and drawing again
        reproduces the chunks exactly, so no strain needs to be cached. During
        the draw ``chunk_counter`` is the index of the chunk being drawn, which a
        generator whose spectrum changes with time can read.

        Args:
            chunk_generator: Callable returning one chunk per detector.

        Returns:
            The generated chunk map.
        """
        if self._rngs is not None:
            self._pre_previous_chunk_rng_states = self._pre_chunk_rng_states
            self._pre_chunk_rng_states = self._rng_states()
        chunk = chunk_generator()
        self._validate_chunk_map(chunk)
        self.chunk_counter += 1
        return chunk

    def _rng_states(self) -> dict[str, Any]:
        """Return the state of every bound generator."""
        return {detector: rng.bit_generator.state for detector, rng in (self._rngs or {}).items()}

    @contextmanager
    def _unchanged_on_failure(self) -> Iterator[None]:
        """Put the stream and its bound generators back when the block raises.

        A block can draw several chunks, and a draw can fail after some detectors used their
        generators. Trying the same call again then continues the stream as if nothing had failed.
        """
        rngs = self._rngs
        rng_states = [(rng, rng.bit_generator.state) for rng in (rngs or {}).values()]
        previous_strain = dict(self.previous_strain)
        remainder = self._remainder
        chunk_counter = self.chunk_counter
        pre_chunk = self._pre_chunk_rng_states
        pre_previous_chunk = self._pre_previous_chunk_rng_states
        try:
            yield
        except BaseException:
            # The generators bound at the start, should the block have bound others.
            self._rngs = rngs
            for rng, rng_state in rng_states:
                rng.bit_generator.state = rng_state
            self.previous_strain.clear()
            self.previous_strain.update(previous_strain)
            self._remainder = remainder
            self.chunk_counter = chunk_counter
            self._pre_chunk_rng_states = pre_chunk
            self._pre_previous_chunk_rng_states = pre_previous_chunk
            raise

    def export_state(self) -> dict[str, Any]:
        """Return the resume metadata for the current stream boundary.

        The payload is the chunk counter, the per-detector bit-generator state
        captured immediately before the most recently drawn chunk, and the number
        of samples already blended but not yet returned. When there are any, the
        state before the chunk they fade out of is included too. It contains no
        strain, so a stopped stream resumes by regenerating those chunks instead
        of reloading a cached window.
        """
        remainder_samples = self._remainder_samples
        state = {
            "format_version": RESUME_STATE_FORMAT_VERSION,
            "detectors": list(self.detectors),
            "chunk_counter": self.chunk_counter,
            "rng_state": self._pre_chunk_rng_states,
            "remainder_samples": remainder_samples,
        }
        if remainder_samples:
            state["previous_rng_state"] = self._pre_previous_chunk_rng_states
        return state

    def import_state(
        self,
        state: Mapping[str, Any],
        chunk_generator: Callable[[], dict[str, np.ndarray]],
    ) -> None:
        """Resume a stopped stream from :meth:`export_state` metadata.

        The bound generators are rewound to their state before the last drawn
        chunk, that chunk is regenerated through ``chunk_generator`` and
        installed as the continuity history, and the generators are left in
        their post-chunk state ready for the next draw. When the stream stopped
        with samples left over, the chunk before it is regenerated first and the
        two are blended again to recover them. An import that raises changes nothing.

        Args:
            state: Resume metadata from a stream with the same detectors.
            chunk_generator: The same callable that produced the stopped stream.

        Raises:
            ValueError: If the payload does not match this stitcher or no
                generators have been bound.
        """
        if state.get("format_version") not in _READABLE_RESUME_STATE_FORMATS:
            raise ValueError("Unsupported resume state format version.")
        if list(state.get("detectors", [])) != self.detectors:
            raise ValueError("resume state detectors do not match this stitcher.")

        chunk_counter = int(state.get("chunk_counter", 0))
        rng_states = state.get("rng_state")
        if chunk_counter == 0 and not rng_states:
            self.reset()
            return

        if self._rngs is None:
            raise ValueError("RNGs must be bound before importing resume state.")
        if rng_states is None or set(rng_states) != set(self.detectors):
            raise ValueError("resume state does not contain a bit-generator state per detector.")

        remainder_samples = int(state.get("remainder_samples", 0))
        if not 0 <= remainder_samples < self.frame_step:
            raise ValueError("resume state leaves over an impossible number of samples for this stitcher.")
        first_states = rng_states
        if remainder_samples:
            first_states = state.get("previous_rng_state")
            if first_states is None or set(first_states) != set(self.detectors):
                raise ValueError("resume state does not contain the state its left-over samples are regenerated from.")

        with self._unchanged_on_failure():
            for detector in self.detectors:
                self._rngs[detector].bit_generator.state = first_states[detector]

            self._remainder = {}
            before_previous = None
            if remainder_samples:
                self.chunk_counter = chunk_counter - 2
                before_previous = self.draw_chunk(chunk_generator)
            self.chunk_counter = chunk_counter - 1
            previous = self.draw_chunk(chunk_generator)
            if before_previous is not None:
                step = self._blend(before_previous, previous)
                self._remainder = {detector: step[detector][-remainder_samples:].copy() for detector in self.detectors}
            self._keep_previous(previous)

    @property
    def frame_step(self) -> int:
        """Samples each newly drawn chunk adds to the output."""
        return self.window_size - self.overlap_size

    @property
    def _remainder_samples(self) -> int:
        """Samples blended but not yet returned, always fewer than ``frame_step``."""
        return next(iter(self._remainder.values())).size if self._remainder else 0

    def _keep_previous(self, chunk: Mapping[str, np.ndarray]) -> None:
        """Keep *chunk* as the one the next draw is blended with."""
        kept = {detector: chunk[detector].copy() for detector in self.detectors}
        self.previous_strain.clear()
        self.previous_strain.update(kept)

    def _blend(self, current: Mapping[str, np.ndarray], following: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Return the ``frame_step`` samples from the end of *current*'s fade-in to the end of its fade-out."""
        overlap = self.overlap_size
        return {
            detector: np.concatenate(
                [
                    # Samples between the two crossfades belong to neither overlap. Empty when
                    # the overlap is half the window.
                    current[detector][overlap:-overlap],
                    (current[detector][-overlap:] * self._window_out + following[detector][:overlap] * self._window_in)
                    / self._blend_norm,
                ]
            )
            for detector in self.detectors
        }

    def _validate_chunk_map(self, chunks: dict[str, np.ndarray]) -> None:
        expected = set(self.detectors)
        actual = set(chunks)
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            details = []
            if missing:
                details.append(f"missing={missing}")
            if extra:
                details.append(f"extra={extra}")
            raise ValueError(f"chunk generator must return exactly the configured detectors ({', '.join(details)}).")

        for detector in self.detectors:
            if chunks[detector].shape != (self.window_size,):
                raise ValueError(f"chunk for {detector} must have shape ({self.window_size},).")

    def stitch(
        self,
        *,
        n_samples: int,
        chunk_generator: Callable[[], dict[str, np.ndarray]],
        discarded_chunks: int = 1,
    ) -> dict[str, np.ndarray]:
        """Return the next ``n_samples`` samples of one continuous realization.

        Chunks are drawn until every returned sample lies in a fully blended
        region. Each draw completes ``frame_step`` samples; those beyond the
        request are kept and returned first by the next call. Consecutive calls
        therefore equal one call for all their samples, whatever their lengths. A
        call that raises changes nothing when the generators are bound
        (:meth:`bind_rngs`), so it can be repeated.

        Args:
            n_samples: Number of samples to return per detector.
            chunk_generator: Callable returning one chunk per detector.
            discarded_chunks: Chunks drawn and dropped when the stream starts.

        Returns:
            One array of ``n_samples`` samples per detector.

        Raises:
            ValueError: If ``n_samples`` is not positive or a chunk map is invalid.
        """
        if n_samples <= 0:
            raise ValueError("n_samples must be positive.")

        with self._unchanged_on_failure():
            if self.previous_strain:
                current = dict(self.previous_strain)
                self._validate_chunk_map(current)
            else:
                for _ in range(discarded_chunks):
                    self.draw_chunk(chunk_generator)
                current = self.draw_chunk(chunk_generator)

            steps = [self._remainder] if self._remainder else []
            available = self._remainder_samples
            while available < n_samples:
                following = self.draw_chunk(chunk_generator)
                steps.append(self._blend(current, following))
                available += self.frame_step
                current = following

            realization = {detector: np.concatenate([step[detector] for step in steps]) for detector in self.detectors}
            self._remainder = (
                {detector: realization[detector][n_samples:].copy() for detector in self.detectors}
                if available > n_samples
                else {}
            )
            self._keep_previous(current)
            return {detector: realization[detector][:n_samples] for detector in self.detectors}

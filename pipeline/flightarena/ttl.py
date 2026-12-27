"""Edges and pulses of TTL-like channels."""
from __future__ import annotations

import numpy as np


def rising_edges(x, threshold: float = 1.5, min_interval: int = 0) -> np.ndarray:
    """Index of every sample at or above `threshold` whose predecessor was below it. A signal that
    starts high counts as an edge at sample 0. With `min_interval` (samples), an edge closer than
    that to the last kept edge is dropped (debounce)."""
    high = np.asarray(x) >= threshold
    idx = np.flatnonzero(np.diff(high.astype(np.int8), prepend=0) == 1)
    if min_interval > 1 and len(idx) > 1:
        keep = [idx[0]]
        for i in idx[1:]:
            if i - keep[-1] >= min_interval:
                keep.append(i)
        idx = np.asarray(keep)
    return idx


def falling_edges(x, threshold: float = 1.5) -> np.ndarray:
    """Index of every sample below `threshold` whose predecessor was at or above it."""
    high = np.asarray(x) >= threshold
    return np.flatnonzero(np.diff(high.astype(np.int8), prepend=high[:1].astype(np.int8)) == -1)


def runs(mask) -> tuple[np.ndarray, np.ndarray]:
    """Start and stop (exclusive) index of every run of True."""
    d = np.diff(np.concatenate(([0], np.asarray(mask, dtype=np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def pulse_trains(x, threshold: float, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Start and stop (exclusive) index of every train of pulses: runs of high samples, merged when
    the low gap between them is at most `max_gap` samples. A continuous pulse is a train of one."""
    start, stop = runs(np.asarray(x) >= threshold)
    if len(start) == 0:
        return start, stop
    new = np.concatenate(([True], start[1:] - stop[:-1] > max_gap))      # a gap too long starts a new train
    last = np.concatenate((new[1:], [True]))
    return start[new], stop[last]


def clock_debounce(edges: np.ndarray, fs: float, debounce_ms: float) -> int:
    """Debounce interval in samples: `debounce_ms`, but never more than half the clock period."""
    limit = int(debounce_ms * fs / 1000)
    if len(edges) > 2:
        limit = min(limit, int(0.5 * np.median(np.diff(edges))))
    return limit

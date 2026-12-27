"""Wingbeats counted from the raw Hutchen signals: when each one happened, how far each side
swung, and whether the fly was flying.

The Hutchen channels (one per wing) swing once per wingbeat. Their sum is filtered down to its
fundamental, the phase of that fundamental is followed through the recording, and every upward
zero crossing is one wingbeat. Nothing here uses the analyzer's frequency or amplitude outputs."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal
from scipy.fft import next_fast_len
from scipy.ndimage import uniform_filter1d

TRACK_HZ = 2000        # the Hutchen sum is brought down to about this rate before it is followed
EDGE_BEATS = 5         # crossings dropped at each end of a block: the filters cannot place them well


# ------------------------------------------------------------------------- finding the beats
def band_edges(lo: float, hi: float, width: float = 1.8, step: float = 1.35) -> list[tuple[float, float]]:
    """Overlapping pass bands that together cover lo to hi Hz. Each is narrower than an octave, so
    a band that holds the wingbeat frequency cannot also hold its second harmonic or its half."""
    edges, low = [], float(lo)
    while not edges or edges[-1][1] < hi:
        edges.append((low, low * width))
        low *= step
    return edges


def _analytic(x, fs: float, band) -> np.ndarray:
    """x restricted to a band (no delay), as a complex signal: amplitude and phase at every sample."""
    y = signal.sosfiltfilt(signal.butter(4, band, btype="band", fs=fs, output="sos"), x)
    return signal.hilbert(y, N=next_fast_len(len(y)))[:len(y)]


def _choose_band(amplitude: np.ndarray, strong: float = 0.6, keep: float = 0.7) -> np.ndarray:
    """Which band holds the fundamental at every step. `amplitude` is (bands, steps). The fundamental
    is the lowest strong component: the lowest band reaching `strong` x the largest amplitude, or
    the band above it if that one holds it better. A band is kept until it clearly loses out."""
    n_bands, n = amplitude.shape
    steps = np.arange(n)
    lowest = np.argmax(amplitude >= strong * amplitude.max(axis=0), axis=0)
    above = np.minimum(lowest + 1, n_bands - 1)
    pick = np.where(amplitude[above, steps] > amplitude[lowest, steps], above, lowest)
    out, current = np.empty(n, dtype=int), pick[0]
    for j in range(n):
        if amplitude[current, j] < keep * amplitude[pick[j], j] or current > pick[j] + 1:
            current = pick[j]
        out[j] = current
    return out


def fundamental_phase(x, fs: float, lo: float, hi: float) -> np.ndarray:
    """Phase (rad, running on without wrapping) of the fundamental of x: cos(phase) follows the
    swing. Read from a bank of narrow bands so that it holds for any wingbeat frequency between
    lo and hi; where the band changes, the phase is carried over without losing or adding a turn."""
    edges = [e for e in band_edges(lo, hi) if e[1] < 0.45 * fs]
    hop, smooth = max(1, round(0.005 * fs)), max(1, round(0.05 * fs))      # band chosen every 5 ms, on a 50 ms average
    amplitude = np.array([uniform_filter1d(np.abs(_analytic(x, fs, e)), smooth, mode="nearest")[::hop] for e in edges])
    band = np.repeat(_choose_band(amplitude), hop)[:len(x)]
    raw = {b: np.unwrap(np.angle(_analytic(x, fs, edges[b]))) for b in np.unique(band)}
    phase = np.empty(len(x))
    starts = np.flatnonzero(np.diff(band, prepend=-1))                     # first sample of every stretch read from one band
    for a, b in zip(starts, np.append(starts[1:], len(x))):
        turns = 0.0 if a == 0 else np.round((phase[a - 1] - raw[band[a]][a - 1]) / (2 * np.pi))
        phase[a:b] = raw[band[a]][a:b] + 2 * np.pi * turns
    return phase


def crossings(phase, fs: float) -> np.ndarray:
    """Times (s) at which cos(phase) passes zero going up: one per wingbeat."""
    turns = (np.asarray(phase) + np.pi / 2) / (2 * np.pi)
    whole = np.floor(turns)
    i = np.flatnonzero(whole[1:] > whole[:-1])
    return (i + (whole[i] + 1 - turns[i]) / (turns[i + 1] - turns[i])) / fs


def swing(x, index) -> np.ndarray:
    """Peak-to-peak of x between consecutive sample indices."""
    index = np.minimum(index, len(x) - 1)
    return (np.maximum.reduceat(x, index) - np.minimum.reduceat(x, index))[:-1]


# ------------------------------------------------------------------------- flying or not
def _runs(mask) -> tuple[np.ndarray, np.ndarray]:
    d = np.diff(np.concatenate(([0], np.asarray(mask, dtype=np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def classify(beats: pd.DataFrame, rule) -> dict:
    """Add `regular` and `flying` to the candidate beats of one block. A beat is flight when its
    period is close to that of the beat before it and it swings far enough on either wing (or on
    both, rule.wings); flight is a stretch of such beats lasting at least rule.min_flight_s, and an
    interruption shorter than rule.min_stop_s is not a stop."""
    period, start = beats["period_s"].to_numpy(), beats["time_s"].to_numpy()
    stop = start + period
    change = np.abs(np.diff(period)) / period[:-1]
    regular = np.concatenate((change[:1], change)) <= rule.max_period_change if len(period) > 1 else np.zeros(len(period), dtype=bool)

    # the reference amplitude of each wing: its upper range over stretches of regular beats long enough to be flight
    a, b = _runs(regular)
    steady = np.zeros(len(regular), dtype=bool)
    for i, j in zip(a, b):
        steady[i:j] = stop[j - 1] - start[i] >= rule.min_flight_s
    sides = [c for c in beats.columns if c.startswith("amplitude_")]
    reference = {c: float(np.percentile(beats.loc[steady, c], 90)) if steady.any() else np.inf for c in sides}
    passes = [(beats[c] >= rule.min_amplitude * reference[c]) & (beats[c] >= rule.min_amplitude_v) for c in sides]
    large = np.all(passes, axis=0) if rule.wings == "both" else np.any(passes, axis=0)

    flying = regular & large
    a, b = _runs(~flying)
    for i, j in zip(a, b):                    # an interruption too short to be a stop, next to flight
        if stop[j - 1] - start[i] < rule.min_stop_s and (i > 0 or j < len(flying)):
            flying[i:j] = True
    a, b = _runs(flying)
    for i, j in zip(a, b):                    # too short to be flight
        if stop[j - 1] - start[i] < rule.min_flight_s:
            flying[i:j] = False
    beats["regular"], beats["flying"] = regular.astype(int), flying.astype(int)

    a, b = _runs(~flying)
    report = {"candidate_beats": len(beats), "wingbeats": int(flying.sum()), "reference_amplitude_v": reference,
              "stops": [[float(start[i]), float(stop[j - 1])] for i, j in zip(a, b)]}
    if flying.any():
        relative = np.max([beats.loc[flying, c] / reference[c] for c in sides], axis=0)     # the better wing of every beat
        report.update(frequency_hz={"median": float(np.median(1 / period[flying])), "min": float(np.min(1 / period[flying])),
                                    "max": float(np.max(1 / period[flying]))},
                      smallest_amplitude_of_reference=float(relative.min()),
                      largest_period_change=float(np.concatenate((change[:1], change))[flying].max()))
    return report


# ------------------------------------------------------------------------- one session
def channel_names(sess, cfg) -> list[str]:
    names = cfg.channels.hutchen
    return [c for c in ([names] if isinstance(names, str) else list(names)) if sess.has(c)]


def detect(sess, cfg) -> tuple[pd.DataFrame | None, dict]:
    """Every candidate wingbeat of a session: `time_s` (its upward zero crossing), `period_s`,
    `frequency_hz`, the swing of each Hutchen channel during it, and whether it is `regular` and
    `flying`. Rows with flying = 1 are the wingbeats; the others are what the counter found while
    the fly was not flying. Returns (None, {}) for a session without Hutchen channels."""
    names = channel_names(sess, cfg)
    if not names:
        return None, {}
    fs, (lo, hi) = sess.fs, cfg.wingbeats.range_hz
    q = max(1, int(fs // TRACK_HZ))
    tables, report = [], {"channels": names, "range_hz": [lo, hi], "blocks": [], "warnings": []}
    for block in range(1, sess.n_blocks + 1):
        raw = {name: sess.ch(name, block) for name in names}
        total = np.sum(list(raw.values()), axis=0)
        x = signal.decimate(total, q, ftype="fir", zero_phase=True) if q > 1 else total
        z = crossings(fundamental_phase(x - x.mean(), fs / q, lo, hi), fs / q)[EDGE_BEATS:-EDGE_BEATS or None]
        if len(z) < 3:
            report["warnings"].append(f"block {block}: no wingbeats found")
            continue
        table = pd.DataFrame({"time_s": sess.block_offset(block) + z[:-1], "block": block, "period_s": np.diff(z)})
        table["frequency_hz"] = 1 / table["period_s"]
        index = np.round(z * fs).astype(int)
        for name in names:
            table[f"amplitude_{name.replace('hutchen_', '')}_v"] = swing(raw[name], index)
        info = classify(table, cfg.flying)
        flown = float(table.loc[table["flying"] == 1, "period_s"].sum())
        info.update(block=block, share_flying=min(1.0, flown / (z[-1] - z[0])), n_stops=len(info["stops"]))
        if info["wingbeats"] == 0:
            report["warnings"].append(f"block {block}: no flight detected in the Hutchen signals")
        report["blocks"].append(info)
        tables.append(table)
    if not tables:
        return None, report
    beats = pd.concat(tables, ignore_index=True)
    beats.insert(0, "beat", np.arange(1, len(beats) + 1))
    return beats, report


# ------------------------------------------------------------------------- beats on a time grid
def _bouts(beats: pd.DataFrame) -> list[np.ndarray]:
    """The crossing times of every uninterrupted stretch of flight (one more than its beats)."""
    start, period = beats["time_s"].to_numpy(), beats["period_s"].to_numpy()
    a, b = _runs(beats["flying"].to_numpy() == 1)
    return [np.append(start[i:j], start[j - 1] + period[j - 1]) for i, j in zip(a, b)]


def _reach(beats: pd.DataFrame, t0: float, t1: float) -> list[tuple[np.ndarray, float, float]]:
    """Flight bouts of one block with the stretch of time each one stands for. A bout that begins
    with the first counted beat, or ends with the last, reaches to the edge of the block (t0, t1):
    the few beats at the edges are not counted, but the fly did not stop there."""
    first, last = beats["time_s"].iat[0], beats["time_s"].iat[-1] + beats["period_s"].iat[-1]
    return [(c, t0 if c[0] == first else c[0], t1 if c[-1] == last else c[-1]) for c in _bouts(beats)]


def frequency_on(time, beats: pd.DataFrame, k: int, t0: float = -np.inf, t1: float = np.inf) -> np.ndarray:
    """Wingbeat frequency (Hz) at the given times: k beats divided by the time they took, centred;
    empty where the fly is not flying. `beats` are those of one block, spanning t0 to t1."""
    time, out = np.asarray(time, dtype=float), np.full(len(time), np.nan)
    for c, begin, end in _reach(beats, t0, t1):
        inside = (time >= begin) & (time < end)
        if len(c) > k + 3:              # the beat on which the wings start or stop is not a good clock: leave it out
            c = c[1:-1]
        n = min(k, len(c) - 1)
        out[inside] = np.interp(time[inside], (c[n:] + c[:-n]) / 2, n / (c[n:] - c[:-n]))
    return out


def flying_on(time, beats: pd.DataFrame, t0: float = -np.inf, t1: float = np.inf) -> np.ndarray:
    """1 where the fly is flying at the given times, else 0."""
    time, out = np.asarray(time, dtype=float), np.zeros(len(time), dtype=int)
    for _, begin, end in _reach(beats, t0, t1):
        out[(time >= begin) & (time < end)] = 1
    return out


# ------------------------------------------------------------------------- checks against other signals
def clock_check(beats: pd.DataFrame, edges) -> dict:
    """A frame clock that fires once per wingbeat, against the counted wingbeats: how many beats
    got no pulse or several, and how long after the counted crossing the pulse comes."""
    b = beats[beats["flying"] == 1]
    start, stop = b["time_s"].to_numpy(), (b["time_s"] + b["period_s"]).to_numpy()
    edges = np.asarray(edges, dtype=float)
    inside = (start >= edges[0]) & (stop <= edges[-1]) if len(edges) > 1 else np.zeros(len(b), dtype=bool)
    if inside.sum() < 10:
        return {}
    start, stop = start[inside], stop[inside]
    count = np.searchsorted(edges, stop, side="left") - np.searchsorted(edges, start, side="left")
    first = edges[np.minimum(np.searchsorted(edges, start, side="left"), len(edges) - 1)]
    delay = (first - start)[count == 1]
    return {"wingbeats_compared": int(inside.sum()), "pulses_per_wingbeat": float(count.mean()),
            "wingbeats_without_pulse": int((count == 0).sum()), "wingbeats_with_several_pulses": int((count > 1).sum()),
            "times_without_pulse_s": [float(v) for v in start[count == 0][:20]],
            "pulse_delay_ms": {"median": float(1000 * np.median(delay)), "p01": float(1000 * np.percentile(delay, 1)),
                               "p99": float(1000 * np.percentile(delay, 99))} if len(delay) else None}


def frame_phase(times, beats: pd.DataFrame) -> tuple[np.ndarray | None, dict]:
    """Where in its wingbeat every frame was taken (degrees from the mean), for a frame clock that
    runs once per wingbeat. Frames outside flight get no phase."""
    b = beats[beats["flying"] == 1]
    times = np.asarray(times, dtype=float)
    if len(b) < 10 or len(times) < 10:
        return None, {"locked": False}
    start, period = b["time_s"].to_numpy(), b["period_s"].to_numpy()
    i = np.clip(np.searchsorted(start, times, side="right") - 1, 0, len(start) - 1)
    turn = (times - start[i]) / period[i]
    turn[(turn < 0) | (turn >= 1)] = np.nan
    seen = np.isfinite(turn)
    spanned = np.searchsorted(start, times[-1]) - np.searchsorted(start, times[0])
    per_beat = (len(times) - 1) / spanned if spanned > 0 else np.nan
    if seen.sum() < 10 or not 0.9 < per_beat < 1.1:
        return None, {"locked": False, "frames_per_wingbeat": float(per_beat)}
    unit = np.exp(2j * np.pi * turn[seen])
    mean = unit.mean()
    deviation = np.full(len(times), np.nan)
    deviation[seen] = np.degrees(np.angle(unit / (mean / abs(mean))))
    return deviation, {"locked": True, "frames_per_wingbeat": float(per_beat),
                       "circular_sd_deg": float(np.degrees(np.sqrt(-2 * np.log(abs(mean))))),
                       "share_beyond_30_deg": float(np.mean(np.abs(deviation[seen]) > 30))}


def analyzer_check(analyzer_hz, fs: float, beats: pd.DataFrame, k: int, t0: float = 0.0) -> dict:
    """The analyzer's frequency output against the counted wingbeats of one block (which starts at
    t0): its gain (output over count) and how far it lags (peak of the cross-correlation, within
    half a second)."""
    grid = np.arange(0, len(analyzer_hz) / fs, 0.001)
    counted = frequency_on(t0 + grid, beats, k)
    analyzer = np.interp(grid, np.arange(len(analyzer_hz)) / fs, analyzer_hz)
    a, b = _runs(np.isfinite(counted))
    if not len(a) or (b - a).max() < 2000:                  # two seconds of uninterrupted flight
        return {}
    i, j = a[np.argmax(b - a)], b[np.argmax(b - a)]
    counted, analyzer = counted[i:j], analyzer[i:j]
    out = {"analyzer_over_count": float(analyzer.mean() / counted.mean()), "analyzer_lag_ms": None}
    if counted.std() > 0.3:                                 # a lag shows only if the frequency moves
        reach, middle = 500, counted[500:-500]              # lags up to half a second, compared over the same stretch
        match = lambda lag: np.corrcoef(analyzer[reach + lag:len(analyzer) - reach + lag], middle)[0, 1]
        coarse = max(range(-reach, reach + 1, 5), key=match)
        out["analyzer_lag_ms"] = int(max(range(max(-reach, coarse - 5), min(reach, coarse + 5) + 1), key=match))
    return out

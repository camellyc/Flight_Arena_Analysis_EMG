"""Step 2: every signal of a session on one uniform time grid."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .sync import arena_y_velocity


def moving_average(x, n: int) -> np.ndarray:
    """Sliding mean over n samples, same length as x. Near the two ends the mean is taken over the
    samples that exist, so the trace does not dip towards zero there."""
    x = np.asarray(x, dtype=float)
    if n <= 1:
        return x
    window = np.ones(n)
    return np.convolve(x, window, mode="same") / np.convolve(np.ones(len(x)), window, mode="same")


def interp_irregular(t, y, tq, max_gap_s: float | None = None) -> np.ndarray:
    """Linear interpolation of the samples (t, y) at the times tq. Non-finite samples are skipped,
    nothing is extrapolated, and a hole between samples longer than `max_gap_s` is left empty."""
    t, y, tq = np.asarray(t, dtype=float), np.asarray(y, dtype=float), np.asarray(tq, dtype=float)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    if t.size < 2:
        return np.full(tq.shape, np.nan)
    order = np.argsort(t)
    t, y = t[order], y[order]
    keep = np.concatenate(([True], np.diff(t) > 1e-15))
    t, y = t[keep], y[keep]
    if t.size < 2:
        return np.full(tq.shape, np.nan)
    out = np.interp(tq, t, y, left=np.nan, right=np.nan)
    if max_gap_s is not None:
        i = np.clip(np.searchsorted(t, tq, side="right"), 1, len(t) - 1)
        out[(t[i] - t[i - 1] > max_gap_s) & (tq > t[i - 1]) & (tq < t[i])] = np.nan
    return out


def flight_power(amplitude, frequency, c_pro: float = 1.44e-7, c_ind: float = 10.5, scale: float = 10 / 3) -> np.ndarray:
    """Inferred flight power (W/kg) from stroke amplitude (rad) and wingbeat frequency (Hz):
    (profile power + induced power) x scale; empty where either input is missing or not positive."""
    phi, n = np.asarray(amplitude, dtype=float), np.asarray(frequency, dtype=float)
    out = np.full(phi.shape, np.nan)
    ok = np.isfinite(phi) & np.isfinite(n) & (phi > 0) & (n > 0)
    out[ok] = (c_pro * (phi[ok] / 2) ** 3 * n[ok] ** 3 + c_ind * (phi[ok] / 2) ** -0.5) * scale
    return out


def combined_table(sess, cfg, events, spiracle=None, wings=None, visual=None) -> pd.DataFrame:
    """All signals of a session on one grid (cfg.signals.grid_hz). Camera signals are interpolated
    between frames and left empty outside their coverage; a modality that is absent has no column."""
    sg, ch, fs = cfg.signals, cfg.channels, sess.fs
    n_smooth = max(1, round(sg.smooth_ms * fs / 1000))
    zero = {b["block"]: b["zero_s"] for b in (visual or {}).get("blocks", [])}
    parts = []
    for b in range(1, sess.n_blocks + 1):
        s = sess.block_slice(b)
        t_native = np.arange(s.stop - s.start) / fs
        t = t_native if sg.grid_hz is None else np.arange(round((s.stop - s.start) / fs * sg.grid_hz)) / sg.grid_hz
        daq = lambda name, smooth=True: np.interp(t, t_native, moving_average(sess.ch(name, b), n_smooth) if smooth else sess.ch(name, b))
        df = pd.DataFrame({"time_s": sess.block_offset(b) + t, "block": b})
        for column, table in (("rescaled_intensity", spiracle), ("wingbeat_amplitude", wings)):
            if table is not None:
                rows = table[table["block"] == b]
                df[column] = interp_irregular(rows["time_s"], rows[column], df["time_s"], sg.max_gap_s)
        if sess.has(ch.wbf):
            df["wingbeat_frequency"] = daq(ch.wbf) * sg.wbf_hz_per_volt
        if "wingbeat_amplitude" in df and "wingbeat_frequency" in df:
            df["inferred_flight_power"] = flight_power(df["wingbeat_amplitude"], df["wingbeat_frequency"], **dict(sg.power))
        if sess.has(ch.wba_left) and sess.has(ch.wba_right):
            df["wba_left_v"], df["wba_right_v"] = daq(ch.wba_left), daq(ch.wba_right)
            df["wba_v"] = (df["wba_left_v"] + df["wba_right_v"]) / 2
        light = events[(events["kind"] == "opto") & ~events["sham"].astype(bool)]
        df["opto_on"] = np.any([(df["time_s"] >= e.onset_s) & (df["time_s"] < e.offset_s) for e in light.itertuples()], axis=0).astype(int) if len(light) else 0
        if sess.has(ch.arena_x):
            df["arena_x"] = daq(ch.arena_x, smooth=False)
        if b in zero:
            v = arena_y_velocity(sess.ch(ch.arena_y, b), fs, cfg.visual.y_frames, cfg.visual.velocity_window_s)
            df["stimulus_velocity"] = np.interp(t, t_native, v)
            df["stimulus_sine"] = np.sin(2 * np.pi * (t - zero[b]) / visual["period_s"])
        parts.append(df)
    return pd.concat(parts, ignore_index=True)

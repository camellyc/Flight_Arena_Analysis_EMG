"""Numbers measured on one stretch of signal: lock-in to a periodic stimulus, correlation,
peak and trough, rise and fall. Definitions follow the earlier Step 2B / 3B notebooks."""
from __future__ import annotations

import warnings

import numpy as np
from scipy import stats

NAN = float("nan")


def wrap_to_pi(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def lockin(t, y, f_hz: float, zero_s: float = 0.0) -> dict:
    """Amplitude and phase of y at frequency f, relative to the stimulus sin(2 pi f (t - zero_s)).
    A least-squares fit of [1, cos, sin]: for a complete cycle it equals the classic projection
    a = 2 mean(y cos), b = 2 mean(y sin); with missing samples it stays unbiased.
    phi = atan2(a, b) is 0 for a response in phase with the stimulus; delay_s > 0 means it lags.
    var_explained = R^2 / (2 var(y)): about 0 for noise, 1 for a clean sinusoid at f."""
    t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(t) & np.isfinite(y)
    out = {"R": NAN, "phi_rad": NAN, "phi_deg": NAN, "delay_s": NAN, "var_explained": NAN, "n_finite": int(ok.sum())}
    if ok.sum() < 3:
        return out
    w = 2 * np.pi * f_hz
    tau = t[ok] - zero_s
    _, a, b = np.linalg.lstsq(np.column_stack([np.ones_like(tau), np.cos(w * tau), np.sin(w * tau)]), y[ok], rcond=None)[0]
    phi, var = wrap_to_pi(np.arctan2(a, b)), np.var(y[ok])
    out.update(R=float(np.hypot(a, b)), phi_rad=float(phi), phi_deg=float(np.degrees(phi)), delay_s=float(-phi / w),
               var_explained=float(np.hypot(a, b) ** 2 / (2 * var)) if var > 0 else NAN)
    return out


def circular_mean(phi_rad, f_hz: float) -> dict:
    """Circular mean and SD of phases (NaN ignored), also expressed as delays."""
    phi = np.asarray(phi_rad, dtype=float)
    phi = phi[np.isfinite(phi)]
    if len(phi) == 0:
        return {"phi_mean_rad": NAN, "phi_mean_deg": NAN, "phi_circstd_deg": NAN, "delay_mean_s": NAN, "delay_circstd_s": NAN, "n": 0}
    mean = wrap_to_pi(stats.circmean(phi, high=np.pi, low=-np.pi))
    sd, w = stats.circstd(phi, high=np.pi, low=-np.pi), 2 * np.pi * f_hz
    return {"phi_mean_rad": float(mean), "phi_mean_deg": float(np.degrees(mean)), "phi_circstd_deg": float(np.degrees(sd)),
            "delay_mean_s": float(-mean / w), "delay_circstd_s": float(sd / w), "n": len(phi)}


def rayleigh_p(phi_rad) -> float:
    """Rayleigh test that phases are not uniformly spread around the circle (p value; small means
    the phases agree). Approximation of Zar, as in CircStat's circ_rtest; NaN below 3 phases."""
    phi = np.asarray(phi_rad, dtype=float)
    phi = phi[np.isfinite(phi)]
    n = len(phi)
    if n < 3:
        return NAN
    resultant = np.abs(np.sum(np.exp(1j * phi)))
    return float(min(1.0, np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - resultant ** 2)) - (1 + 2 * n))))


def xcorr_delay(y, stim, dt: float, period_s: float) -> tuple[float, float]:
    """Delay of y behind stim from the circular cross-correlation over one cycle (positive = lags),
    and the normalised peak. Needs a cycle without missing samples."""
    y0, s0 = np.asarray(y) - np.mean(y), np.asarray(stim) - np.mean(stim)
    corr = np.fft.ifft(np.fft.fft(y0) * np.conj(np.fft.fft(s0))).real
    k = int(np.argmax(corr))
    if k > len(corr) / 2:
        k -= len(corr)
    delay = k * dt
    if delay >= period_s / 2:
        delay -= period_s
    if delay < -period_s / 2:
        delay += period_s
    return float(delay), float(np.max(corr) / (np.linalg.norm(y0) * np.linalg.norm(s0)))


def pearson(x, y, min_n: int = 3) -> tuple[float, int]:
    """Pearson r over the samples where both are finite, and how many there were."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < min_n or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return NAN, n
    return float(np.corrcoef(x[ok], y[ok])[0, 1]), n


def top_bottom(y, pct: float = 10.0, min_samples: int = 3) -> dict:
    """Mean of the top `pct` % of samples (peak), of the bottom `pct` % (trough), and their difference."""
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    out = {"top_mean": NAN, "bottom_mean": NAN, "swing": NAN}
    if len(y) < min_samples:
        return out
    top, bottom = y[y >= np.percentile(y, 100 - pct)], y[y <= np.percentile(y, pct)]
    if len(top) >= min_samples:
        out["top_mean"] = float(top.mean())
    if len(bottom) >= min_samples:
        out["bottom_mean"] = float(bottom.mean())
    out["swing"] = out["top_mean"] - out["bottom_mean"]
    return out


def crossing_times(x, y, level: float, direction: str) -> np.ndarray:
    """Times at which y crosses `level` going 'up' or 'down', linearly interpolated."""
    y0, y1 = y[:-1], y[1:]
    idx = np.flatnonzero((y0 < level) & (y1 >= level) if direction == "up" else (y0 > level) & (y1 <= level))
    idx = idx[y1[idx] != y0[idx]]
    return x[idx] + (level - y0[idx]) * (x[idx + 1] - x[idx]) / (y1[idx] - y0[idx])


def rise_fall(phase_t, y_avg, period_s: float) -> dict:
    """Rise and fall timing of a cycle-averaged response. Levels are 10, 50 and 90 % of its own
    min-max range; each crossing is the one nearest the stimulus rise (0) or fall (period / 2),
    searched on the trace repeated one period either side."""
    keys = ["response_min", "response_max", "dt_rise_50_s", "dt_fall_50_s", "rise_time_10_90_s", "fall_time_90_10_s",
            "fall_minus_rise_time_s", "fall_delay_minus_rise_delay_s"]
    lo, hi = np.min(y_avg), np.max(y_avg)
    if not np.isfinite(lo + hi):
        return dict.fromkeys(keys, NAN)
    x = np.concatenate([phase_t - period_s, phase_t, phase_t + period_s])
    y = np.concatenate([y_avg, y_avg, y_avg])

    def nearest(fraction, event, direction):
        times = crossing_times(x, y, lo + fraction * (hi - lo), direction)
        return times[np.argmin(np.abs(times - event))] if len(times) else NAN

    rise, fall = 0.0, period_s / 2
    t10r, t50r, t90r = (nearest(q, rise, "up") for q in (0.1, 0.5, 0.9))
    t90f, t50f, t10f = (nearest(q, fall, "down") for q in (0.9, 0.5, 0.1))
    out = {"response_min": float(lo), "response_max": float(hi), "dt_rise_50_s": t50r - rise, "dt_fall_50_s": t50f - fall,
           "rise_time_10_90_s": t90r - t10r, "fall_time_90_10_s": t10f - t90f}
    out["fall_minus_rise_time_s"] = out["fall_time_90_10_s"] - out["rise_time_10_90_s"]
    out["fall_delay_minus_rise_delay_s"] = out["dt_fall_50_s"] - out["dt_rise_50_s"]
    return {k: float(v) for k, v in out.items()}


def cycle_metrics(tau, y, period_s: float, min_finite: float = 0.9) -> dict:
    """Everything measured on one stimulus cycle. `tau` is time since the cycle began, where the
    stimulus sine rises through zero. A cycle with too few finite samples keeps its amplitude
    numbers but gets no phase, so it cannot pull on the phase of its trial."""
    tau, y = np.asarray(tau, dtype=float), np.asarray(y, dtype=float)
    f = 1 / period_s
    finite = float(np.isfinite(y).mean()) if len(y) else 0.0
    usable = finite >= min_finite
    lock, second = lockin(tau, y, f), lockin(tau, y, 2 * f)
    out = {"usable": float(usable), "finite_fraction": finite, "R": lock["R"], "var_explained": lock["var_explained"],
           "phi_rad": lock["phi_rad"] if usable else NAN, "phi_deg": lock["phi_deg"] if usable else NAN,
           "delay_s": lock["delay_s"] if usable else NAN, "xcorr_delay_s": NAN, "xcorr_peak": NAN, "R_2f": second["R"],
           "P2f_over_Pf": second["R"] ** 2 / lock["R"] ** 2 if np.isfinite(lock["R"]) and lock["R"] != 0 else NAN}
    if finite == 1.0 and len(y) > 2:
        out["xcorr_delay_s"], out["xcorr_peak"] = xcorr_delay(y, np.sin(2 * np.pi * f * tau), float(np.median(np.diff(tau))), period_s)
    return out


def aggregate(rows, traces, phase_t, period_s: float, gate: float = 0.05) -> tuple[dict, np.ndarray]:
    """Combine the cycles of one trial, or the trials of one fly, for one signal.

    `rows` has one row per cycle (or per trial) with the columns phi_rad, var_explained, R,
    xcorr_delay_s and P2f_over_Pf; `traces` are the same rows' responses on the grid phase_t.
    The result uses the same column names, so trial rows can be combined again into a fly.
    Phase: circular mean of the rows that have one. Everything else: plain mean. The response
    counts as tracking the stimulus when its mean var_explained reaches `gate`; rise and fall are
    measured on the mean trace, and only for a tracking response. Returns (numbers, mean trace)."""
    circ = circular_mean(rows["phi_rad"], 1 / period_s)
    mean = lambda col: float(np.nanmean(rows[col])) if np.isfinite(np.asarray(rows[col], dtype=float)).any() else NAN
    explained = mean("var_explained")
    tracking = bool(np.isfinite(explained) and explained >= gate and circ["n"] >= 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)             # a phase no row covers stays NaN
        trace = np.nanmean(np.vstack(traces), axis=0)
    timing = rise_fall(phase_t, trace if tracking else np.full(len(phase_t), NAN), period_s)
    return {"n": len(rows), "n_with_phase": circ["n"], "tracking": float(tracking), "var_explained": explained,
            "phi_rad": circ["phi_mean_rad"], "phi_deg": circ["phi_mean_deg"], "phi_circstd_deg": circ["phi_circstd_deg"],
            "delay_s": circ["delay_mean_s"], "delay_circstd_s": circ["delay_circstd_s"], "R": mean("R"),
            "xcorr_delay_s": mean("xcorr_delay_s"), "P2f_over_Pf": mean("P2f_over_Pf"), **timing}, trace

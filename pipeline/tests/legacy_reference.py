"""The calculations of the earlier analysis notebooks, kept unchanged as a reference.

Copied from Spiracle_Imaging (step1_phantom_video_analysis, step2B ..._oscillation,
step3B_sinewave_analysis) and spiracle_helper_functions.py. Code that ran inline in a notebook
cell is wrapped in a function here; the statements are the same. test_parity.py checks that the
pipeline gives the same numbers.
"""
import numpy as np
import pandas as pd
from scipy import stats


# ---- step 1: TTL edges, occlusion filter, rescaling, interpolation, flight power ------------
def rising_edges_debounced(ttl, sample_rate, THRESHOLD=1.5, DEADTIME_S=0.002):
    binary = (ttl >= THRESHOLD).astype(np.int8)
    diff_sig = np.diff(binary, prepend=0)
    all_rise_idx = np.where(diff_sig == 1)[0]
    if len(all_rise_idx) > 0:
        deadtime_samples = int(DEADTIME_S * sample_rate)
        keep = [all_rise_idx[0]]
        for idx in all_rise_idx[1:]:
            if idx - keep[-1] >= deadtime_samples:
                keep.append(idx)
        all_rise_idx = np.array(keep)
    return all_rise_idx


def occlusion_outliers(df, ROLL_WIN=51, REL_THRESH=0.075, MIN_MEDIAN=50.0):
    med_B = df["raw_B"].rolling(ROLL_WIN, center=True, min_periods=1).median()
    med_D = df["raw_D"].rolling(ROLL_WIN, center=True, min_periods=1).median()
    with np.errstate(divide="ignore", invalid="ignore"):
        dev_B = np.where(med_B >= MIN_MEDIAN,
                         np.abs(df["raw_B"].values - med_B.values) / med_B.values,
                         0.0)
        dev_D = np.where(med_D >= MIN_MEDIAN,
                         np.abs(df["raw_D"].values - med_D.values) / med_D.values,
                         0.0)
    already_nan = df["normalized_intensity"].isna().values
    flag_B = dev_B > REL_THRESH
    flag_D = dev_D > REL_THRESH
    outlier = (flag_B | flag_D) & ~already_nan
    return outlier


def rescale_percentile(raw_y):
    p_low = np.nanpercentile(raw_y, 1.0)
    p_high = np.nanpercentile(raw_y, 99.0)
    return (raw_y - p_low) / (p_high - p_low)


def interp_irregular(t, y, xq):
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(t) & np.isfinite(y)
    t = t[m]
    y = y[m]
    if t.size == 0:
        return np.full(xq.shape, np.nan)
    order = np.argsort(t)
    t = t[order]
    y = y[order]
    uniq = np.concatenate([[True], np.diff(t) > 1e-15])
    t = t[uniq]
    y = y[uniq]
    if t.size < 2:
        return np.full(xq.shape, np.nan)
    return np.interp(xq, t, y, left=np.nan, right=np.nan)


def inferred_flight_power(Phi, n, C_PRO=1.44e-7, C_IND=10.5):
    inferred_power = np.full_like(Phi, np.nan, dtype=float)
    ok = np.isfinite(Phi) & np.isfinite(n) & (Phi > 0) & (n > 0)
    P_pro_ok = C_PRO * ((Phi[ok] / 2) ** 3) * (n[ok] ** 3)
    P_ind_ok = C_IND * ((Phi[ok] / 2) ** (-0.5))
    inferred_power[ok] = (P_pro_ok + P_ind_ok) * 10 / 3
    return inferred_power


def smooth_data(data, window_size=100):
    return np.convolve(data, np.ones(window_size) / window_size, mode='same')


# ---- step 2B / 3A: mean and SEM, Pearson r, peak and trough, paired statistics --------------
def mean_sem(arr2d):
    if arr2d.size == 0:
        n_cols = arr2d.shape[1] if arr2d.ndim == 2 and arr2d.shape[1] > 0 else 0
        nan = np.full(n_cols, np.nan)
        return nan, nan, np.zeros(n_cols)
    mu = np.nanmean(arr2d, axis=0)
    n_eff = np.sum(np.isfinite(arr2d), axis=0).astype(float)
    sd = np.nanstd(arr2d, axis=0, ddof=1)
    sem = sd / np.sqrt(np.maximum(n_eff, 1.0))
    sem[~np.isfinite(sem)] = np.nan
    return mu, sem, n_eff


def _pearson(x, y):
    """Pearson r on finite-pair samples. Returns (r, n_pairs)."""
    m = np.isfinite(x) & np.isfinite(y)
    n = int(m.sum())
    if n < 3:
        return np.nan, n
    xs = x[m]
    ys = y[m]
    if np.std(xs) == 0 or np.std(ys) == 0:
        return np.nan, n
    return float(np.corrcoef(xs, ys)[0, 1]), n


PERCENT_LO = 10.0
PERCENT_HI = 90.0
MIN_SAMPLES = 3
METRIC_TYPES = ["top10_mean", "bottom10_mean", "top10_minus_bottom10"]


def compute_window_metrics(df, abs_t0, abs_t1):
    """Three numbers for spiracle aperture in [abs_t0, abs_t1] of one trial."""
    out = {m: np.nan for m in METRIC_TYPES}
    mask = (df["time_s"] >= abs_t0) & (df["time_s"] <= abs_t1)
    sub = df.loc[mask]
    if len(sub) == 0:
        return out
    y = pd.to_numeric(sub["rescaled_intensity"], errors="coerce").values.astype(float)
    valid_y = np.isfinite(y)
    if valid_y.sum() < MIN_SAMPLES:
        return out

    p_lo = float(np.nanpercentile(y[valid_y], PERCENT_LO))
    p_hi = float(np.nanpercentile(y[valid_y], PERCENT_HI))
    top_mask = valid_y & (y >= p_hi)
    bot_mask = valid_y & (y <= p_lo)
    if top_mask.sum() >= MIN_SAMPLES:
        out["top10_mean"] = float(np.nanmean(y[top_mask]))
    if bot_mask.sum() >= MIN_SAMPLES:
        out["bottom10_mean"] = float(np.nanmean(y[bot_mask]))
    if np.isfinite(out["top10_mean"]) and np.isfinite(out["bottom10_mean"]):
        out["top10_minus_bottom10"] = out["top10_mean"] - out["bottom10_mean"]
    return out


def _paired_stats(x, y, label):
    """Paired t + Wilcoxon for x (20-40 s) vs y (60-80 s). diff = y - x."""
    _stats = stats
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = len(x)
    diff = y - x

    if n >= 2:
        t_stat, t_p = _stats.ttest_rel(y, x)
    else:
        t_stat, t_p = (np.nan, np.nan)

    if n >= 1 and np.any(diff != 0):
        try:
            method = "exact" if n <= 25 else "auto"
            w_stat, w_p = _stats.wilcoxon(y, x, zero_method="wilcox",
                                          alternative="two-sided", method=method)
        except ValueError:
            w_stat, w_p = (np.nan, np.nan)
    else:
        w_stat, w_p = (np.nan, np.nan)

    mean_diff = float(np.mean(diff)) if n else np.nan
    sd_diff   = float(np.std(diff, ddof=1)) if n > 1 else np.nan
    sem_diff  = sd_diff / np.sqrt(n) if n > 1 else np.nan
    tcrit     = _stats.t.ppf(0.975, df=n - 1) if n > 1 else np.nan
    ci_lo     = mean_diff - tcrit * sem_diff if n > 1 else np.nan
    ci_hi     = mean_diff + tcrit * sem_diff if n > 1 else np.nan
    cohen_dz  = mean_diff / sd_diff if (sd_diff and sd_diff > 0) else np.nan

    return {
        "comparison":      label,
        "n":               n,
        "mean_w1":         float(np.mean(x))                    if n else np.nan,
        "sem_w1":          float(np.std(x, ddof=1) / np.sqrt(n)) if n > 1 else np.nan,
        "mean_w2":         float(np.mean(y))                    if n else np.nan,
        "sem_w2":          float(np.std(y, ddof=1) / np.sqrt(n)) if n > 1 else np.nan,
        "mean_diff":       mean_diff,
        "sem_diff":        sem_diff,
        "ci95_low":        ci_lo,
        "ci95_high":       ci_hi,
        "cohen_dz":        cohen_dz,
        "t_stat":          t_stat,
        "t_pvalue":        t_p,
        "wilcoxon_stat":   w_stat,
        "wilcoxon_pvalue": w_p,
    }


# ---- step 3B: lock-in, circular statistics, cross-correlation, rise and fall ----------------
def wrap_to_pi(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def lockin_phase(t, y, f_hz):
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = np.isfinite(t) & np.isfinite(y)
    t = t[mask]
    y = y[mask]

    n_finite = len(y)

    if n_finite < 3:
        return {
            "a": np.nan, "b": np.nan, "R": np.nan,
            "phi_rad": np.nan, "phi_deg": np.nan,
            "delay_s": np.nan,
            "var_explained_f": np.nan,
            "n_finite": n_finite,
        }

    w = 2 * np.pi * f_hz

    a = 2 * np.mean(y * np.cos(w * t))
    b = 2 * np.mean(y * np.sin(w * t))

    R = np.hypot(a, b)
    phi = wrap_to_pi(np.arctan2(a, b))

    var_y = np.var(y, ddof=0)
    if var_y > 0:
        var_explained_f = (R ** 2) / (2 * var_y)
    else:
        var_explained_f = np.nan

    return {
        "a": a,
        "b": b,
        "R": R,
        "phi_rad": phi,
        "phi_deg": np.degrees(phi),
        "delay_s": -phi / w,
        "var_explained_f": var_explained_f,
        "n_finite": n_finite,
    }


def lockin_significance(t, y, f_hz, n_surrogates=500, seed=0):
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = np.isfinite(t) & np.isfinite(y)
    t = t[mask]
    y = y[mask]

    if len(y) < 8:
        return np.nan

    R_obs = lockin_phase(t, y, f_hz)["R"]
    if not np.isfinite(R_obs):
        return np.nan

    rng = np.random.default_rng(seed)

    Y = np.fft.rfft(y - np.mean(y))
    mag = np.abs(Y)

    R_null = np.empty(n_surrogates)
    n = len(y)

    for i in range(n_surrogates):
        rand_phase = rng.uniform(-np.pi, np.pi, size=mag.shape)
        rand_phase[0] = 0.0
        if n % 2 == 0:
            rand_phase[-1] = 0.0
        Y_s = mag * np.exp(1j * rand_phase)
        y_s = np.fft.irfft(Y_s, n=n)
        R_null[i] = lockin_phase(t, y_s, f_hz)["R"]

    return float(np.mean(R_null >= R_obs))


def circular_mean_phase(phi_rad, f_hz):
    phi_rad = np.asarray(phi_rad, dtype=float)
    phi_rad = phi_rad[np.isfinite(phi_rad)]

    if len(phi_rad) == 0:
        return {
            "phi_mean_rad": np.nan,
            "phi_mean_deg": np.nan,
            "phi_circstd_rad": np.nan,
            "phi_circstd_deg": np.nan,
            "delay_mean_s": np.nan,
            "delay_circstd_s": np.nan,
            "n_phase_values": 0,
        }

    phi_mean = stats.circmean(phi_rad, high=np.pi, low=-np.pi)
    phi_std = stats.circstd(phi_rad, high=np.pi, low=-np.pi)

    phi_mean = wrap_to_pi(phi_mean)

    w = 2 * np.pi * f_hz

    return {
        "phi_mean_rad": phi_mean,
        "phi_mean_deg": np.degrees(phi_mean),
        "phi_circstd_rad": phi_std,
        "phi_circstd_deg": np.degrees(phi_std),
        "delay_mean_s": -phi_mean / w,
        "delay_circstd_s": phi_std / w,
        "n_phase_values": len(phi_rad),
    }


def circular_crosscorr_delay(y, stim, dt, period_s):
    y0 = y - np.mean(y)
    s0 = stim - np.mean(stim)

    corr = np.fft.ifft(np.fft.fft(y0) * np.conj(np.fft.fft(s0))).real

    k = int(np.argmax(corr))
    n = len(corr)

    if k > n / 2:
        k = k - n

    delay_s = k * dt

    if delay_s >= period_s / 2:
        delay_s -= period_s
    if delay_s < -period_s / 2:
        delay_s += period_s

    peak_corr = np.max(corr) / (np.linalg.norm(y0) * np.linalg.norm(s0))

    return delay_s, peak_corr


def harmonic_ratio(t, y, f_hz):
    r1 = lockin_phase(t, y, f_hz)
    r2 = lockin_phase(t, y, 2 * f_hz)

    if not np.isfinite(r1["R"]) or r1["R"] == 0:
        ratio = np.nan
    else:
        ratio = (r2["R"] ** 2) / (r1["R"] ** 2)

    return r2["R"], ratio


def crossing_time(x, y, level, direction):
    if direction == "up":
        idx = np.where((y[:-1] < level) & (y[1:] >= level))[0]
    elif direction == "down":
        idx = np.where((y[:-1] > level) & (y[1:] <= level))[0]
    else:
        raise ValueError("direction must be 'up' or 'down'")

    times = []

    for i in idx:
        x0, x1 = x[i], x[i + 1]
        y0, y1 = y[i], y[i + 1]

        if y1 != y0:
            xc = x0 + (level - y0) * (x1 - x0) / (y1 - y0)
            times.append(xc)

    return np.array(times)


def nearest_crossing_to_event(phase_t, y, level, event_t, direction, PERIOD_S):
    x_ext = np.concatenate([
        phase_t - PERIOD_S,
        phase_t,
        phase_t + PERIOD_S,
    ])

    y_ext = np.concatenate([y, y, y])

    xs = crossing_time(x_ext, y_ext, level, direction)

    if len(xs) == 0:
        return np.nan

    return xs[np.argmin(np.abs(xs - event_t))]


def measure_asymmetry(phase_t, y_avg, PERIOD_S):
    y_min = np.min(y_avg)
    y_max = np.max(y_avg)
    amp = y_max - y_min

    level10 = y_min + 0.10 * amp
    level50 = y_min + 0.50 * amp
    level90 = y_min + 0.90 * amp

    stim_rise_t = 0.0
    stim_fall_t = PERIOD_S / 2.0

    t50_rise = nearest_crossing_to_event(phase_t, y_avg, level50, stim_rise_t, "up", PERIOD_S)
    t50_fall = nearest_crossing_to_event(phase_t, y_avg, level50, stim_fall_t, "down", PERIOD_S)
    t10_rise = nearest_crossing_to_event(phase_t, y_avg, level10, stim_rise_t, "up", PERIOD_S)
    t90_rise = nearest_crossing_to_event(phase_t, y_avg, level90, stim_rise_t, "up", PERIOD_S)
    t90_fall = nearest_crossing_to_event(phase_t, y_avg, level90, stim_fall_t, "down", PERIOD_S)
    t10_fall = nearest_crossing_to_event(phase_t, y_avg, level10, stim_fall_t, "down", PERIOD_S)

    dt_rise_50_s = t50_rise - stim_rise_t
    dt_fall_50_s = t50_fall - stim_fall_t

    rise_time_10_90_s = t90_rise - t10_rise
    fall_time_90_10_s = t10_fall - t90_fall

    return {
        "response_min": y_min,
        "response_max": y_max,
        "level10": level10,
        "level50": level50,
        "level90": level90,

        "dt_rise_50_s": dt_rise_50_s,
        "dt_fall_50_s": dt_fall_50_s,

        "rise_time_10_90_s": rise_time_10_90_s,
        "fall_time_90_10_s": fall_time_90_10_s,

        "fall_minus_rise_time_s": fall_time_90_10_s - rise_time_10_90_s,
        "fall_delay_minus_rise_delay_s": dt_fall_50_s - dt_rise_50_s,
    }

"""Step 3: cut the combined table of a session into epochs, and measure each one.

Three kinds of epoch:
  event   around every opto event or cue beep, time relative to its onset
  cycle   every period of an oscillating visual stimulus, time within the cycle
  window  named absolute windows from the config (and, for oscillating sessions, the windows
          'all_cycles', 'first_cycle' and 'last_cycle': the analysed cycles together, the first
          and the last, which are measured but not stored a second time)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics

SIGNALS = ["rescaled_intensity", "wingbeat_amplitude", "wingbeat_frequency", "inferred_flight_power", "wba_v"]
SPIRACLE = "rescaled_intensity"
HELD = ["block", "opto_on", "flying", "flying_hutchen", "flying_benifly"]      # columns that step: never interpolated


def present(table: pd.DataFrame) -> list[str]:
    """The signals a table holds data for."""
    return [s for s in SIGNALS if s in table and table[s].notna().any()]


def cut(combined, start: float, stop: float, zero: float, **labels) -> pd.DataFrame:
    """The stretch start <= time < stop of a combined table, on a regular grid of time relative to
    `zero`: t_rel_s = k / rate with 0 exactly at `zero`, so that epochs line up sample by sample.
    When `zero` lies on a sample of the table the rows are copied as they are; when it lies
    between two samples (a measured cycle start, say) every value is interpolated linearly between
    its two neighbours. Nothing is taken from beyond the table."""
    time = combined["time_s"].to_numpy()
    part = pd.DataFrame({"t_rel_s": np.zeros(0), "time_s": np.zeros(0)})
    if len(time) > 1:
        rate = (len(time) - 1) / (time[-1] - time[0])
        k = np.arange(np.ceil((start - zero) * rate - 1e-6), np.ceil((stop - zero) * rate - 1e-6))
        f = (zero - time[0]) * rate + k                                 # position in the table, in samples
        k, f = k[(f > -1e-6) & (f < len(time) - 1 + 1e-6)], f[(f > -1e-6) & (f < len(time) - 1 + 1e-6)]
        i = np.clip(np.floor(f + 1e-6).astype(int), 0, len(time) - 1)
        w = np.where(np.abs(f - np.round(f)) < 1e-6, 0.0, f - i)         # 0: on a sample
        j = np.minimum(i + 1, len(time) - 1)
        part = pd.DataFrame({"t_rel_s": k / rate, "time_s": zero + k / rate})
        for column in combined.columns.drop("time_s"):
            y = combined[column].to_numpy()
            part[column] = y[i] if column in HELD else np.where(w == 0, y[i], y[i] * (1 - w) + y[j] * w)
    for name, value in reversed(labels.items()):
        part.insert(0, name, value)
    return part


def phase_trace(cycle: pd.DataFrame, signal: str, phase_t) -> np.ndarray:
    """One cycle epoch on the common grid phase_t (seconds since the cycle began)."""
    return np.interp(phase_t, cycle["t_rel_s"], cycle[signal])


def flown(epoch: pd.DataFrame) -> float:
    """Share of an epoch during which the fly was flying (1 when that is not known)."""
    return float(epoch["flying"].mean()) if "flying" in epoch and len(epoch) else 1.0


def _rows(epoch_id, kind, label, signal, values: dict) -> list[dict]:
    return [{"epoch_id": epoch_id, "kind": kind, "label": label, "signal": signal, "metric": m, "value": v} for m, v in values.items()]


def event_epochs(combined, events, cfg, left_out: list) -> tuple[list, list]:
    """Windows around opto events and cue beeps, with the wingbeat signals normalised to baseline:
    delta_wbf = frequency - baseline mean, wba_pct = analyzer amplitude as % of its baseline mean.
    An epoch with too little flight (cfg.epochs.min_flying) is noted in `left_out` and not kept."""
    parts, rows = [], []
    for ev in events[events["kind"].isin(["opto", "cue"])].itertuples():
        e = cfg.epochs[ev.kind]
        ep = cut(combined[combined["block"] == ev.block], ev.onset_s - e["pre_s"], ev.offset_s + e["post_s"], ev.onset_s,
                 epoch_id=f"{ev.kind}{ev.event_id}", kind=ev.kind, label=ev.role, event_id=ev.event_id)
        if ep.empty:
            continue
        if flown(ep) < cfg.epochs.min_flying:
            left_out.append({"epoch_id": ep["epoch_id"].iat[0], "share_flying": flown(ep)})
            continue
        duration = ev.offset_s - ev.onset_s
        base = (ep["t_rel_s"] >= e["baseline_s"][0]) & (ep["t_rel_s"] < e["baseline_s"][1])
        during = (ep["t_rel_s"] >= 0) & (ep["t_rel_s"] < duration)
        after = (ep["t_rel_s"] >= duration) & (ep["t_rel_s"] <= duration + e["post_s"])
        if "wingbeat_frequency" in ep:
            ep["delta_wbf"] = ep["wingbeat_frequency"] - ep.loc[base, "wingbeat_frequency"].mean()
        if "wba_v" in ep:
            ep["wba_pct"] = 100 * ep["wba_v"] / ep.loc[base, "wba_v"].mean()
        for signal in present(ep):
            m = {"baseline_mean": ep.loc[base, signal].mean(), "stim_mean": ep.loc[during, signal].mean(),
                 "post_mean": ep.loc[after, signal].mean()}
            m["response"] = m["stim_mean"] - m["baseline_mean"]
            rows += _rows(ep["epoch_id"].iat[0], ev.kind, ev.role, signal, m)
        parts.append(ep)
    return parts, rows


def chosen_cycles(combined, events, cfg) -> pd.DataFrame:
    """The stimulus periods to analyse (cfg.epochs.cycles): by default those the spiracle recording
    covers, or all of them when there is no spiracle signal."""
    cycles = events[events["kind"] == "visual_cycle"].sort_values("onset_s")
    rule = cfg.epochs.cycles
    if cycles.empty:
        return cycles
    if rule != "auto":
        return cycles[(cycles["onset_s"] >= rule[0] - 1e-9) & (cycles["offset_s"] <= rule[1] + 1e-9)]
    if SPIRACLE not in present(combined):
        return cycles
    time, seen = combined["time_s"], combined[SPIRACLE].notna()
    covered = [seen[(time >= c.onset_s) & (time < c.offset_s)].mean() >= cfg.metrics.min_finite for c in cycles.itertuples()]
    return cycles[covered]


def window_metrics(win, cfg) -> dict[str, dict]:
    """Per signal: mean, peak, trough and swing of a window, Pearson r with the spiracle aperture
    and with the stimulus sine."""
    out = {}
    for signal in present(win):
        m = {"mean": float(win[signal].mean()), **metrics.top_bottom(win[signal], cfg.metrics.peak_trough_pct)}
        if signal != SPIRACLE and SPIRACLE in win:
            m["r_vs_spiracle"] = metrics.pearson(win[SPIRACLE], win[signal])[0]
        if "stimulus_sine" in win:
            m["r_vs_stimulus"] = metrics.pearson(win["stimulus_sine"], win[signal])[0]
        out[signal] = m
    return out


def cycle_epochs(combined, events, cfg, left_out: list) -> tuple[list, list]:
    """Stimulus cycles with their lock-in numbers, the trial-level summary of each signal, and the
    windows spanning all cycles, the first and the last. A cycle with too little flight
    (cfg.epochs.min_flying) is noted in `left_out` and takes no part in any of them."""
    cycles = chosen_cycles(combined, events, cfg)
    if cycles.empty:
        return [], []
    period = float(cycles["offset_s"].iat[0] - cycles["onset_s"].iat[0])
    parts, rows, per_cycle = [], [], {}
    for k, c in enumerate(cycles.itertuples(), start=1):
        ep = cut(combined[combined["block"] == c.block], c.onset_s, c.offset_s, c.onset_s,
                 epoch_id=f"cycle{k}", kind="cycle", label=c.source, event_id=c.event_id)
        if flown(ep) < cfg.epochs.min_flying:
            left_out.append({"epoch_id": f"cycle{k}", "share_flying": flown(ep)})
            continue
        for signal in present(combined):
            m = metrics.cycle_metrics(ep["t_rel_s"], ep[signal], period, cfg.metrics.min_finite)
            per_cycle.setdefault(signal, []).append((m, ep[signal].to_numpy()))
            rows += _rows(f"cycle{k}", "cycle", c.source, signal, m)
        parts.append(ep)
    if not parts:
        return [], []
    phase_t = parts[0]["t_rel_s"].to_numpy()        # every cycle is on this grid
    for signal, items in per_cycle.items():      # the cycles of this trial, combined
        trial, _ = metrics.aggregate(pd.DataFrame([m for m, _ in items]), [tr for _, tr in items], phase_t, period,
                                     cfg.metrics.gate_var_explained)
        rows += _rows("trial", "trial", "", signal, trial)
    spans = {"all_cycles": pd.concat(parts), "first_cycle": parts[0], "last_cycle": parts[-1]}
    for name, window in spans.items():
        for signal, m in window_metrics(window, cfg).items():
            rows += _rows(name, "window", name, signal, m)
    return parts, rows


def named_windows(combined, cfg) -> tuple[list, list]:
    """The absolute windows named in cfg.epochs.windows: stored, and measured like the cycle windows."""
    parts, rows = [], []
    for name, (start, stop) in dict(cfg.epochs.windows).items():
        ep = cut(combined, start, stop, start, epoch_id=name, kind="window", label=name, event_id=np.nan)
        if ep.empty:
            continue
        for signal, m in window_metrics(ep, cfg).items():
            rows += _rows(name, "window", name, signal, m)
        parts.append(ep)
    return parts, rows


def build(combined, events, cfg) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """All epochs of a session as one long table, their measurements as (epoch, signal, metric,
    value), and for the report: the share of flight in every epoch and the epochs left out."""
    parts, rows, left_out = [], [], []
    for p, r in (event_epochs(combined, events, cfg, left_out), cycle_epochs(combined, events, cfg, left_out),
                 named_windows(combined, cfg)):
        parts += p
        rows += r
    empty = pd.DataFrame(columns=["epoch_id", "kind", "label", "event_id", "t_rel_s", "time_s"])
    epochs = pd.concat(parts, ignore_index=True) if parts else empty
    table = pd.DataFrame(rows, columns=["epoch_id", "kind", "label", "signal", "metric", "value"])
    flying = {p["epoch_id"].iat[0]: flown(p) for p in parts} if "flying" in combined else {}
    return epochs, table, {"share_flying": flying, "left_out": left_out}

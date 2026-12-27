"""Step 4: across trials and flies. Reads the step-3 files of every included session and writes
tables, statistics and figures under 4_summary/<group>/.

One n is a fly by default: epochs are averaged within a trial, trials within a fly, and the
mean and SEM are taken across flies (cfg.summary.unit = 'trial' makes every trial one n)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics, plots
from .epochs import SIGNALS, SPIRACLE, phase_trace
from .signals import interp_irregular
from .stats import mean_sem, nanmean, paired, plural, unit_means

WINDOWS = ["all_cycles", "first_cycle", "last_cycle"]
# Pairs (a, b) of signals compared within a unit; the difference reported is b - a.
PAIRS = [(SPIRACLE, "wingbeat_amplitude"), ("inferred_flight_power", "wingbeat_amplitude"), (SPIRACLE, "inferred_flight_power")]
RISE_FALL = ["dt_rise_50_s", "dt_fall_50_s", "rise_time_10_90_s", "fall_time_90_10_s", "fall_minus_rise_time_s"]


# ------------------------------------------------------------------------------- loading
def read_session(cfg, row: dict):
    """Step-1 events and step-3 epochs and measurements of one session (None if step 3 has not run)."""
    from .steps import out_path
    base = row["base"]
    if not out_path(cfg, 3, base, "_epochs.json").exists():
        return None
    return {"row": row, "base": base, "fly": row["fly_id"], "events": pd.read_csv(out_path(cfg, 1, base, "_events.csv")),
            "epochs": pd.read_csv(out_path(cfg, 3, base, "_epochs.csv")),
            "metrics": pd.read_csv(out_path(cfg, 3, base, "_epoch_metrics.csv"))}


def safe(text) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(text)).strip("-") or "all"


def measured(group, kind: str) -> pd.DataFrame:
    """The measurements of one kind from every session, with the fly and session they belong to."""
    parts = [s["metrics"][s["metrics"]["kind"] == kind].assign(fly=s["fly"], base=s["base"]) for s in group]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def wide(table: pd.DataFrame, index: list[str]) -> pd.DataFrame:
    """Long (..., metric, value) rows -> one column per metric."""
    return table.set_index([*index, "metric"])["value"].unstack("metric").reset_index().rename_axis(columns=None)


def per_unit(table: pd.DataFrame, unit: str, by: list[str]) -> pd.DataFrame:
    """Average a long measurement table to one value per unit: over the epochs of a trial, then
    (unit = 'fly') over the trials of a fly."""
    trial = table.groupby(["fly", "base", *by], sort=False)["value"].mean().reset_index()
    if unit == "trial":
        return trial.rename(columns={"base": "unit"}).drop(columns="fly")
    return trial.groupby(["fly", *by], sort=False)["value"].mean().reset_index().rename(columns={"fly": "unit"})


def stack(records, signal: str, grid, unit: str):
    """(mean, sem, n, unit rows) of one signal over epochs given as (fly, base, table) records."""
    rows = [interp_irregular(ep["t_rel_s"], ep[signal], grid) if signal in ep else np.full(len(grid), np.nan) for _, _, ep in records]
    units, _ = unit_means(rows, [r[0] for r in records], [r[1] for r in records], unit)
    return (*mean_sem(units), units)


def traces_table(records, signals, grid, unit, time_name="t_rel_s") -> tuple[pd.DataFrame, dict]:
    """Mean, SEM and n of every signal on a grid, as a table and as {signal: (mean, sem, unit rows)}."""
    table, curves = pd.DataFrame({time_name: grid}), {}
    for signal in signals:
        mean, sem, n, units = stack(records, signal, grid, unit)
        table[f"{signal}_mean"], table[f"{signal}_sem"], table[f"{signal}_n"] = mean, sem, n.astype(int)
        curves[signal] = (mean, sem, units)
    return table, curves


def common_grid(records, hz: float) -> np.ndarray:
    """Uniform grid, 1 / hz apart, over the time range every record covers."""
    lo = max(ep["t_rel_s"].min() for _, _, ep in records)
    hi = min(ep["t_rel_s"].max() for _, _, ep in records)
    return lo + np.arange(int(np.floor((hi - lo) * hz + 1e-9)) + 1) / hz


def recorded(records, columns) -> list[str]:
    """The columns that hold data in at least one record."""
    return [c for c in columns if any(c in ep and ep[c].notna().any() for _, _, ep in records)]


def n_text(records, unit, what="epochs") -> str:
    return (f"n = {len({r[0] for r in records})} flies, {len({r[1] for r in records})} trials, {len(records)} {what}; "
            f"one n = one {unit}")


# ------------------------------------------------------------------------------- 4A events
def event_summary(cfg, group, out: Path) -> list[str]:
    """Mean ± SEM traces around opto events and cue beeps, one folder per kind of stimulus."""
    unit, found = cfg.summary.unit, {}
    for s in group:
        events = s["events"].set_index("event_id")
        for _, ep in s["epochs"][s["epochs"]["kind"].isin(["opto", "cue"])].groupby("epoch_id", sort=False):
            e = events.loc[int(ep["event_id"].iat[0])]
            if e["kind"] == "opto" and e["role"] not in cfg.summary.roles:
                continue
            name = e["role"] if e["kind"] == "cue" else (f"opto_{e['duration_ms']:g}ms_{e['amplitude_V']:g}V" + ("_sham" if e["sham"] else "")
                                                         + ("" if e["role"] == "stimulus" else f"_{e['role']}"))
            found.setdefault(name, []).append((s, e, ep))
    for name, items in found.items():
        folder = out / safe(name)
        folder.mkdir(parents=True, exist_ok=True)
        records = [(s["fly"], s["base"], ep) for s, _, ep in items]
        grid = common_grid(records, cfg.summary.grid_hz)
        signals = recorded(records, SIGNALS + ["delta_wbf", "wba_pct", "opto_on"])
        table, curves = traces_table(records, signals, grid, unit)
        table.to_csv(folder / "traces.csv", index=False, float_format="%.8g")
        duration = float(np.median([e["offset_s"] - e["onset_s"] for _, e, _ in items]))
        color = plots.stim_color(cfg, " ".join(str(v) for v in items[0][0]["row"].values()))
        title = f"{name}: {n_text(records, unit)}"
        plots.traces_figure(grid, {s: curves[s] for s in signals if s in SIGNALS}, folder / "traces", cfg,
                            "Time from onset (s)", title, shade=(0, duration, color) if duration > 0 else None)
        if "delta_wbf" in curves and "wba_pct" in curves:
            plots.wingbeat_figure(grid, curves["delta_wbf"], curves["wba_pct"], folder / "wingbeat", duration, color, title)
        # one row per unit and signal: baseline, stimulus and post means, and baseline against stimulus
        ids = pd.concat([s["metrics"][s["metrics"]["epoch_id"] == ep["epoch_id"].iat[0]].assign(fly=s["fly"], base=s["base"]) for s, _, ep in items])
        scalars = wide(per_unit(ids, unit, ["signal", "metric"]), ["unit", "signal"])
        scalars.to_csv(folder / "scalars.csv", index=False, float_format="%.8g")
        tests = [{"signal": sig, "a": "baseline_mean", "b": "stim_mean", **paired(g["baseline_mean"], g["stim_mean"], cfg.summary.min_pairs)}
                 for sig, g in scalars.groupby("signal", sort=False)]
        pd.DataFrame(tests).to_csv(folder / "scalars_stats.csv", index=False, float_format="%.8g")
    return list(found)


# ------------------------------------------------------------------------------- windows
def window_summary(cfg, group, out: Path) -> list[str]:
    """Named windows: mean ± SEM traces, and every window measurement per unit."""
    unit, done = cfg.summary.unit, []
    table = measured(group, "window")
    if table.empty:
        return done
    out.mkdir(parents=True, exist_ok=True)
    wide(per_unit(table, unit, ["epoch_id", "signal", "metric"]), ["unit", "epoch_id", "signal"]).rename(
        columns={"epoch_id": "window"}).to_csv(out / "window_metrics.csv", index=False, float_format="%.8g")
    done.append("window_metrics")
    for name in dict(cfg.epochs.windows):
        records = [(s["fly"], s["base"], ep) for s in group if len(ep := s["epochs"][(s["epochs"]["kind"] == "window") & (s["epochs"]["epoch_id"] == name)])]
        if not records:
            continue
        grid = common_grid(records, cfg.summary.grid_hz)
        traces, curves = traces_table(records, recorded(records, SIGNALS), grid, unit)
        traces.to_csv(out / f"window_{safe(name)}_traces.csv", index=False, float_format="%.8g")
        plots.traces_figure(grid, curves, out / f"window_{safe(name)}_traces", cfg, "Time from window start (s)", f"window {name}: {n_text(records, unit)}")
        done.append(f"window_{name}")
    return done


# ------------------------------------------------------------------------------- 4B oscillation
def oscillation_summary(cfg, group, out: Path) -> list[str]:
    """Oscillating visual stimulus, one folder per stimulus period found in the group."""
    period_of = lambda s: round(float(s["events"].loc[s["events"]["kind"] == "visual_cycle", "duration_ms"].iat[0]) / 1000, 6)
    group = [s for s in group if (s["epochs"]["kind"] == "cycle").any()]
    periods = sorted({period_of(s) for s in group})
    for period in periods:
        _oscillation(cfg, [s for s in group if period_of(s) == period], period, out if len(periods) == 1 else out / f"period_{period:g}s")
    return [f"oscillation ({period:g} s)" for period in periods]


def _oscillation(cfg, group, period: float, out: Path) -> None:
    """Cycle-averaged and whole-window traces, lock-in tables, delay and rise/fall statistics,
    correlations and peak/trough between the first and last cycle."""
    out.mkdir(parents=True, exist_ok=True)
    unit, mt = cfg.summary.unit, cfg.metrics
    sine = lambda t: np.sin(2 * np.pi * t / period)
    cycles = {s["base"]: [ep for _, ep in s["epochs"][s["epochs"]["kind"] == "cycle"].groupby("epoch_id", sort=False)] for s in group}
    phase_t = min((c[0]["t_rel_s"].to_numpy() for c in cycles.values()), key=len)       # time in cycle, on the grid of the epochs
    records = [(s["fly"], s["base"], ep) for s in group for ep in cycles[s["base"]]]
    signals = recorded(records, SIGNALS)
    text = n_text(records, unit, "cycles")

    # traces in their own units: one cycle (folded), and the analysed cycles in a row
    grid = np.linspace(0, period, int(period * cfg.summary.grid_hz), endpoint=False)
    table, curves = traces_table(records, signals, grid, unit, "time_in_cycle_s")
    table.to_csv(out / "cycle_avg.csv", index=False, float_format="%.8g")
    plots.traces_figure(grid, curves, out / "cycle_avg", cfg, "Time in cycle (s)", f"cycle average: {text}", sine=sine(grid))
    n_cyc = min(len(c) for c in cycles.values())
    long = [(s["fly"], s["base"], pd.concat([ep.assign(t_rel_s=ep["t_rel_s"] + k * period) for k, ep in enumerate(cycles[s["base"]][:n_cyc])]))
            for s in group]
    grid_all = np.linspace(0, n_cyc * period, int(n_cyc * period * cfg.summary.grid_hz), endpoint=False)
    table, curves = traces_table(long, signals, grid_all, unit, "time_s")
    table.to_csv(out / "all_cycles_traces.csv", index=False, float_format="%.8g")
    plots.traces_figure(grid_all, curves, out / "all_cycles_traces", cfg, "Time from the first analysed cycle (s)",
                        f"{n_cyc} cycles: {text}", sine=sine(grid_all))

    # lock-in per cycle and per trial (as step 3 measured them), then per unit
    wide(measured(group, "cycle"), ["fly", "base", "epoch_id", "signal"]).rename(columns={"epoch_id": "cycle"}).to_csv(
        out / "lockin_per_cycle.csv", index=False, float_format="%.8g")
    per_trial = wide(measured(group, "trial"), ["fly", "base", "signal"])
    per_trial.to_csv(out / "lockin_per_trial.csv", index=False, float_format="%.8g")
    on_grid = lambda s, sig: np.vstack([phase_trace(ep, sig, phase_t) if sig in ep else np.full(len(phase_t), np.nan) for ep in cycles[s["base"]]])
    raw = {(s["base"], sig): nanmean(on_grid(s, sig), axis=0) for s in group for sig in signals}       # trial-averaged cycle
    if unit == "trial":
        units = per_trial.rename(columns={"base": "unit"}).drop(columns="fly")
    else:           # the trials of a fly, combined the way the cycles of a trial are
        units = pd.DataFrame([{"unit": fly, "signal": sig, **metrics.aggregate(g, [raw[(b, sig)] for b in g["base"]], phase_t, period,
                                                                               mt.gate_var_explained)[0]}
                              for (fly, sig), g in per_trial.groupby(["fly", "signal"], sort=False)])
    units.to_csv(out / "lockin_per_unit.csv", index=False, float_format="%.8g")
    summary = []
    for sig, g in units.groupby("signal", sort=False):
        gated = g[g["tracking"] == 1]
        row = {"signal": sig, "n_units": len(g), "n_tracking": len(gated), "var_explained_mean": g["var_explained"].mean(),
               "var_explained_sem": g["var_explained"].sem()}
        for tag, sub in (("all", g), ("tracking", gated)):
            c = metrics.circular_mean(sub["phi_rad"], 1 / period)
            row.update({f"phi_deg_{tag}": c["phi_mean_deg"], f"phi_circstd_deg_{tag}": c["phi_circstd_deg"],
                        f"delay_s_{tag}": c["delay_mean_s"], f"delay_circstd_s_{tag}": c["delay_circstd_s"],
                        f"rayleigh_p_{tag}": metrics.rayleigh_p(sub["phi_rad"])})
        for col in ("R", "xcorr_delay_s", "P2f_over_Pf"):
            row.update({f"{col}_mean": g[col].mean(), f"{col}_sem": g[col].sem()})
        for col in RISE_FALL:
            row.update({f"{col}_mean": gated[col].mean(), f"{col}_sem": gated[col].sem()})
        summary.append(row)
    pd.DataFrame(summary).to_csv(out / "lockin_summary_by_response.csv", index=False, float_format="%.8g")

    # shape of the response: every trial z-scored by its own mean and SD over its cycles, then averaged
    z_table, z_curves = pd.DataFrame({"time_in_cycle_s": phase_t, "stimulus_sine": sine(phase_t)}), {}
    for sig in signals:
        rows = []
        for s in group:
            a = on_grid(s, sig)
            sd = np.nanstd(a) if np.isfinite(a).any() else np.nan
            if np.isfinite(sd) and sd > 0:
                rows.append((s["fly"], s["base"], nanmean((a - np.nanmean(a)) / sd, axis=0)))
        if rows:
            per, _ = unit_means([r[2] for r in rows], [r[0] for r in rows], [r[1] for r in rows], unit)
            mean, sem, n = mean_sem(per)
            z_table[f"{sig}_mean"], z_table[f"{sig}_sem"], z_table[f"{sig}_n"] = mean, sem, n.astype(int)
            z_curves[sig] = (mean, sem, per)
    z_table.to_csv(out / "phase_averaged_response.csv", index=False, float_format="%.8g")
    plots.traces_figure(phase_t, z_curves, out / "phase_averaged_response", cfg, "Time in cycle (s)",
                        f"cycle-averaged response, z-scored within trial: {text}", sine=sine(phase_t), ylim=False)

    # delay of every unit (no gate), with paired comparisons between signals
    delay = units.pivot(index="unit", columns="signal", values="delay_s").reindex(columns=signals)
    delay.to_csv(out / "delay_per_unit.csv", float_format="%.8g")
    plots.raincloud_figure([(plots.label_of(s), delay[s], plots.color_of(s)) for s in signals], out / "delay_raincloud",
                           "Delay behind the stimulus (s)", f"lock-in delay per {unit}, all {plural(unit)}", ylim=(-period / 2, period / 2))
    pd.DataFrame([{"a": a, "b": b, **paired(delay[a], delay[b], cfg.summary.min_pairs)} for a, b in PAIRS if a in delay and b in delay]).to_csv(
        out / "delay_pairwise_stats.csv", index=False, float_format="%.8g")

    # rise against fall, tracking units only; wingbeat frequency is left out, as before
    rf = [s for s in (SPIRACLE, "wingbeat_amplitude", "inferred_flight_power") if s in signals]
    gated = units[units["tracking"] == 1]
    rise, fall = (gated.pivot(index="unit", columns="signal", values=c).reindex(columns=rf) for c in ("rise_time_10_90_s", "fall_time_90_10_s"))
    plots.raincloud_figure([(f"{plots.label_of(s)}\n{name}", t[s], plots.color_of(s)) for s in rf for name, t in (("rise", rise), ("fall", fall))],
                           out / "rise_fall_raincloud", "Time (s)", f"rise (10→90 %) and fall (90→10 %) per {unit}, tracking {plural(unit)}",
                           zero=False, seed=2)
    pd.DataFrame([{"signal": s, "a": "rise", "b": "fall", **paired(rise[s], fall[s], cfg.summary.min_pairs)} for s in rf]).to_csv(
        out / "rise_vs_fall_stats.csv", index=False, float_format="%.8g")
    pd.DataFrame([{"metric": name, "a": a, "b": b, **paired(t[a], t[b], cfg.summary.min_pairs)} for name, t in (("rise", rise), ("fall", fall))
                  for a, b in PAIRS if a in t and b in t]).to_csv(out / "rise_fall_between_signal_stats.csv", index=False, float_format="%.8g")

    # correlations and spiracle peak/trough per window; first against last cycle
    win = per_unit(measured(group, "window"), unit, ["epoch_id", "signal", "metric"])
    win = win[win["epoch_id"].isin(WINDOWS)]
    r = win[win["metric"].isin(["r_vs_spiracle", "r_vs_stimulus"])].copy()
    r["column"] = r["metric"] + "_" + r["signal"] + "_" + r["epoch_id"]
    corr = r.pivot(index="unit", columns="column", values="value")
    corr.to_csv(out / "pearson_correlations.csv", float_format="%.8g")
    panels, tests = [], []
    for metric in ("r_vs_spiracle", "r_vs_stimulus"):
        for sig in signals:
            a, b = f"{metric}_{sig}_first_cycle", f"{metric}_{sig}_last_cycle"
            if a in corr and b in corr:
                st = paired(corr[a], corr[b], cfg.summary.min_pairs)
                tests.append({"correlation": metric, "signal": sig, "a": "first_cycle", "b": "last_cycle", **st})
                panels.append((f"{plots.label_of(sig)}\n{metric.replace('_', ' ')}", corr[a], corr[b], st))
    pd.DataFrame(tests).to_csv(out / "pearson_first_vs_last_stats.csv", index=False, float_format="%.8g")
    if panels:
        plots.paired_figure(panels, ("first cycle", "last cycle"), out / "pearson_first_vs_last", f"Pearson r, first against last cycle ({plural(unit)})")
    stim = [(plots.label_of(s), corr[c], plots.color_of(s)) for s in signals if (c := f"r_vs_stimulus_{s}_all_cycles") in corr]
    if stim:
        plots.raincloud_figure(stim, out / "pearson_r_raincloud", "Pearson r with the stimulus", f"all analysed cycles, per {unit}", ylim=(-1, 1), seed=3)
    pt = win[(win["signal"] == SPIRACLE) & win["metric"].isin(["top_mean", "bottom_mean", "swing"]) & win["epoch_id"].isin(WINDOWS[1:])].copy()
    if len(pt):
        pt["column"] = pt["epoch_id"] + "_" + pt["metric"]
        peak = pt.pivot(index="unit", columns="column", values="value")
        peak.to_csv(out / "spiracle_peak_trough_first_vs_last.csv", float_format="%.8g")
        pd.DataFrame([{"metric": m, "a": "first_cycle", "b": "last_cycle", **paired(peak[f"first_cycle_{m}"], peak[f"last_cycle_{m}"], cfg.summary.min_pairs)}
                      for m in ("top_mean", "bottom_mean", "swing")]).to_csv(out / "spiracle_peak_trough_stats.csv", index=False, float_format="%.8g")


# ------------------------------------------------------------------------------- 4C comparison
def compare(cfg, sessions, root: Path) -> list[str]:
    """Paired comparison of two conditions (cfg.summary.compare): the measurements of one named
    window, per animal, under condition a against condition b. Several sessions of an animal under
    the same condition are averaged first."""
    c = dict(cfg.summary.compare)
    column, a, b, window = c["column"], str(c["a"]), str(c["b"]), c["window"]
    pair_by = c.get("pair_by", ["date", "genotype", "fly"])
    rows = []
    for s in sessions:
        cond = str(s["row"].get(column))
        if cond in (a, b):
            m = s["metrics"][(s["metrics"]["kind"] == "window") & (s["metrics"]["epoch_id"] == window)]
            rows.append(m.assign(condition=cond, animal="_".join(str(s["row"][k]) for k in pair_by)))
    if not rows or pd.concat(rows).empty:
        print(f"  compare: no session has '{column}' equal to {a} or {b} and the window '{window}'")
        return []
    out = root / safe(f"compare_{column}_{a}_vs_{b}")
    out.mkdir(parents=True, exist_ok=True)
    table = pd.concat(rows).groupby(["animal", "signal", "metric", "condition"])["value"].mean().unstack("condition").reindex(columns=[a, b]).reset_index()
    table.to_csv(out / "values.csv", index=False, float_format="%.8g")
    tests, panels = [], []
    for (metric, signal), g in table.groupby(["metric", "signal"], sort=False):
        st = paired(g[a], g[b], cfg.summary.min_pairs)
        tests.append({"metric": metric, "signal": signal, "a": a, "b": b, **st})
        if metric == "mean":
            panels.append((plots.label_of(signal), g[a], g[b], st))
    pd.DataFrame(tests).to_csv(out / "paired_stats.csv", index=False, float_format="%.8g")
    if panels:
        plots.paired_figure(panels, (a, b), out / "paired_means", f"{column}: {a} against {b}, window '{window}', paired by {'+'.join(pair_by)}",
                            ncols=min(4, len(panels)))
    return [out.name]


# ------------------------------------------------------------------------------- runner
def run(cfg, manifest) -> dict:
    """Every summary the included sessions allow. Returns {group: [what was written]}."""
    included = manifest[manifest["include"]].to_dict("records")
    sessions = [s for row in included if (s := read_session(cfg, row)) is not None]
    print(f"summary of {len(sessions)} session(s)" + (f"; {len(included) - len(sessions)} included session(s) have no step-3 result" if len(sessions) < len(included) else ""))
    root = Path(cfg.out_dir) / "4_summary"
    root.mkdir(parents=True, exist_ok=True)
    groups, written = {}, {}
    for s in sessions:
        groups.setdefault(safe("_".join(str(s["row"].get(k, "")) for k in cfg.summary.group_by if str(s["row"].get(k, "")))), []).append(s)
    for label, group in groups.items():
        out = root / label
        written[label] = event_summary(cfg, group, out) + window_summary(cfg, group, out) + oscillation_summary(cfg, group, out)
        print(f"  {label}: {len(group)} session(s) -> {', '.join(written[label]) or 'nothing to summarise'}")
    if cfg.summary.compare:
        written["compare"] = compare(cfg, sessions, root)
    (root / "summary.json").write_text(json.dumps({"unit": cfg.summary.unit, "n_sessions": len(sessions), "sessions": {g: [s["base"] for s in grp] for g, grp in groups.items()},
                                                   "written": written}, indent=1), encoding="utf-8")
    return written

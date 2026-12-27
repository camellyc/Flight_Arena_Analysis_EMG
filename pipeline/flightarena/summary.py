"""Step 4: across trials and flies. Reads the step-3 files of every included session and writes
tables, statistics and figures under 4_summary/<group>/.

One n is a fly by default: epochs are averaged within a trial, trials within a fly, and the
mean and SEM are taken across flies (cfg.summary.unit = 'trial' makes every trial one n).
In every statistics table the difference is b - a, with a and b named in the row."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics, plots
from .epochs import SIGNALS, SPIRACLE, phase_trace
from .signals import interp_irregular
from .stats import mean_sem, nanmean, paired, plural, unit_means

WINDOWS = ["all_cycles", "first_cycle", "last_cycle"]
# Signals compared with each other within a unit, as (a, b).
PAIRS = [(SPIRACLE, "wingbeat_amplitude"), ("inferred_flight_power", "wingbeat_amplitude"), (SPIRACLE, "inferred_flight_power")]
RISE_FALL_SIGNALS = [SPIRACLE, "wingbeat_amplitude", "inferred_flight_power"]     # wingbeat frequency left out, as before
RISE_FALL_COLUMNS = ["dt_rise_50_s", "dt_fall_50_s", "rise_time_10_90_s", "fall_time_90_10_s", "fall_minus_rise_time_s"]


# ------------------------------------------------------------------------------- helpers
def read_session(cfg, row: dict):
    """Step-1 events and step-3 epochs and measurements of one session (None if step 3 has not run)."""
    from .steps import out_path
    base = row["base"]
    if not out_path(cfg, 3, base, "_epochs.json").exists():
        return None
    return {"row": row, "base": base, "fly": row["fly_id"],
            "events": pd.read_csv(out_path(cfg, 1, base, "_events.csv")),
            "epochs": pd.read_csv(out_path(cfg, 3, base, "_epochs.csv")),
            "metrics": pd.read_csv(out_path(cfg, 3, base, "_epoch_metrics.csv"))}


def safe(text) -> str:
    """A string that can be a folder name."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(text)).strip("-") or "all"


def save(table: pd.DataFrame, path: Path, index: bool = False) -> None:
    table.to_csv(path, index=index, float_format="%.8g")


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


def traces_table(records, signals, grid, unit, time_name="t_rel_s") -> tuple[pd.DataFrame, dict]:
    """Mean, SEM and n of every signal on a time grid. `records` are epochs as (fly, session, table).
    Returns the table and, for plotting, {signal: (mean, sem, one row per unit)}."""
    table, curves = pd.DataFrame({time_name: grid}), {}
    flies, trials = [r[0] for r in records], [r[1] for r in records]
    for signal in signals:
        rows = [interp_irregular(ep["t_rel_s"], ep[signal], grid) if signal in ep else np.full(len(grid), np.nan)
                for _, _, ep in records]
        units, _ = unit_means(rows, flies, trials, unit)
        mean, sem, n = mean_sem(units)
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
    flies, trials = {r[0] for r in records}, {r[1] for r in records}
    return f"n = {len(flies)} flies, {len(trials)} trials, {len(records)} {what}; one n = one {unit}"


# ------------------------------------------------------------------------------- 4A events
def event_name(event) -> str:
    """Folder name for one kind of event: opto_2000ms_5V, opto_0ms_5V_sham, cue1, ..."""
    if event["kind"] == "cue":
        return event["role"]
    name = f"opto_{event['duration_ms']:g}ms_{event['amplitude_V']:g}V"
    return name + ("_sham" if event["sham"] else "") + ("" if event["role"] == "stimulus" else f"_{event['role']}")


def event_summary(cfg, group, out: Path) -> list[str]:
    """Mean ± SEM traces around opto events and cue beeps, one folder per kind of event."""
    unit, found = cfg.summary.unit, {}
    for s in group:
        events = s["events"].set_index("event_id")
        epochs = s["epochs"][s["epochs"]["kind"].isin(["opto", "cue"])]
        for _, ep in epochs.groupby("epoch_id", sort=False):
            event = events.loc[int(ep["event_id"].iat[0])]
            if event["kind"] == "cue" or event["role"] in cfg.summary.roles:
                found.setdefault(event_name(event), []).append((s, event, ep))
    for name, items in found.items():
        folder = out / safe(name)
        folder.mkdir(parents=True, exist_ok=True)
        records = [(s["fly"], s["base"], ep) for s, _, ep in items]
        grid = common_grid(records, cfg.summary.grid_hz)
        signals = recorded(records, SIGNALS + ["delta_wbf", "wba_pct", "opto_on"])
        table, curves = traces_table(records, signals, grid, unit)
        save(table, folder / "traces.csv")

        duration = float(np.median([event["offset_s"] - event["onset_s"] for _, event, _ in items]))
        color = plots.stim_color(cfg, " ".join(str(v) for v in items[0][0]["row"].values()))
        title = f"{name}: {n_text(records, unit)}"
        plots.traces_figure(grid, {s: curves[s] for s in signals if s in SIGNALS}, folder / "traces", cfg,
                            "Time from onset (s)", title, shade=(0, duration, color) if duration > 0 else None)
        if "delta_wbf" in curves and "wba_pct" in curves:
            plots.wingbeat_figure(grid, curves["delta_wbf"], curves["wba_pct"], folder / "wingbeat", duration, color, title)

        # one row per unit and signal: baseline, stimulus and post means; then baseline against stimulus
        numbers = pd.concat([s["metrics"][s["metrics"]["epoch_id"] == ep["epoch_id"].iat[0]].assign(fly=s["fly"], base=s["base"])
                             for s, _, ep in items])
        scalars = wide(per_unit(numbers, unit, ["signal", "metric"]), ["unit", "signal"])
        save(scalars, folder / "scalars.csv")
        tests = [{"signal": signal, "a": "baseline_mean", "b": "stim_mean",
                  **paired(g["baseline_mean"], g["stim_mean"], cfg.summary.min_pairs)}
                 for signal, g in scalars.groupby("signal", sort=False)]
        save(pd.DataFrame(tests), folder / "scalars_stats.csv")
    return list(found)


# ------------------------------------------------------------------------------- windows
def window_summary(cfg, group, out: Path) -> list[str]:
    """Named windows: mean ± SEM traces, and every window measurement per unit."""
    unit, done = cfg.summary.unit, []
    table = measured(group, "window")
    if table.empty:
        return done
    out.mkdir(parents=True, exist_ok=True)
    numbers = wide(per_unit(table, unit, ["epoch_id", "signal", "metric"]), ["unit", "epoch_id", "signal"])
    save(numbers.rename(columns={"epoch_id": "window"}), out / "window_metrics.csv")
    done.append("window_metrics")
    for name in dict(cfg.epochs.windows):
        records = []
        for s in group:
            ep = s["epochs"][(s["epochs"]["kind"] == "window") & (s["epochs"]["epoch_id"] == name)]
            if len(ep):
                records.append((s["fly"], s["base"], ep))
        if not records:
            continue
        grid = common_grid(records, cfg.summary.grid_hz)
        traces, curves = traces_table(records, recorded(records, SIGNALS), grid, unit)
        save(traces, out / f"window_{safe(name)}_traces.csv")
        plots.traces_figure(grid, curves, out / f"window_{safe(name)}_traces", cfg, "Time from window start (s)",
                            f"window {name}: {n_text(records, unit)}")
        done.append(f"window_{name}")
    return done


# ------------------------------------------------------------------------------- 4B oscillation
@dataclass
class Oscillation:
    """The sessions of one group that share a stimulus period, and what every table below needs."""
    cfg: dict
    group: list
    out: Path
    period: float

    def __post_init__(self):
        self.unit = self.cfg.summary.unit
        self.cycles = {s["base"]: [ep for _, ep in s["epochs"][s["epochs"]["kind"] == "cycle"].groupby("epoch_id", sort=False)]
                       for s in self.group}
        self.records = [(s["fly"], s["base"], ep) for s in self.group for ep in self.cycles[s["base"]]]
        self.signals = recorded(self.records, SIGNALS)
        self.phase_t = min((c[0]["t_rel_s"].to_numpy() for c in self.cycles.values()), key=len)     # time in cycle
        self.text = n_text(self.records, self.unit, "cycles")

    def sine(self, t):
        return np.sin(2 * np.pi * np.asarray(t) / self.period)

    def on_grid(self, session, signal) -> np.ndarray:
        """The cycles of one trial as rows, on the common time-in-cycle grid."""
        empty = np.full(len(self.phase_t), np.nan)
        return np.vstack([phase_trace(ep, signal, self.phase_t) if signal in ep else empty for ep in self.cycles[session["base"]]])


def oscillation_summary(cfg, group, out: Path) -> list[str]:
    """Oscillating visual stimulus. Sessions with different stimulus periods are kept apart."""
    def period_of(s):
        cycles = s["events"][s["events"]["kind"] == "visual_cycle"]
        return round(float(cycles["duration_ms"].iat[0]) / 1000, 6)

    group = [s for s in group if (s["epochs"]["kind"] == "cycle").any()]
    periods = sorted({period_of(s) for s in group})
    for period in periods:
        folder = out if len(periods) == 1 else out / f"period_{period:g}s"
        folder.mkdir(parents=True, exist_ok=True)
        o = Oscillation(cfg, [s for s in group if period_of(s) == period], folder, period)
        cycle_traces(o)
        units = lockin_tables(o)
        response_shape(o)
        delays(o, units)
        rise_and_fall(o, units)
        first_against_last(o)
    return [f"oscillation ({period:g} s)" for period in periods]


def cycle_traces(o: Oscillation) -> None:
    """Traces in their own units: one cycle (all cycles folded), and the analysed cycles in a row."""
    hz = o.cfg.summary.grid_hz
    grid = np.linspace(0, o.period, int(o.period * hz), endpoint=False)
    table, curves = traces_table(o.records, o.signals, grid, o.unit, "time_in_cycle_s")
    save(table, o.out / "cycle_avg.csv")
    plots.traces_figure(grid, curves, o.out / "cycle_avg", o.cfg, "Time in cycle (s)", f"cycle average: {o.text}", sine=o.sine(grid))

    n = min(len(c) for c in o.cycles.values())                      # as many cycles as every trial has
    in_a_row = [(s["fly"], s["base"], pd.concat([ep.assign(t_rel_s=ep["t_rel_s"] + k * o.period)
                                                  for k, ep in enumerate(o.cycles[s["base"]][:n])])) for s in o.group]
    grid = np.linspace(0, n * o.period, int(n * o.period * hz), endpoint=False)
    table, curves = traces_table(in_a_row, o.signals, grid, o.unit, "time_s")
    save(table, o.out / "all_cycles_traces.csv")
    plots.traces_figure(grid, curves, o.out / "all_cycles_traces", o.cfg, "Time from the first analysed cycle (s)",
                        f"{n} cycles: {o.text}", sine=o.sine(grid))


def lockin_tables(o: Oscillation) -> pd.DataFrame:
    """Lock-in per cycle and per trial (as step 3 measured them), per unit, and across units.
    Returns the per-unit table."""
    per_cycle = wide(measured(o.group, "cycle"), ["fly", "base", "epoch_id", "signal"])
    save(per_cycle.rename(columns={"epoch_id": "cycle"}), o.out / "lockin_per_cycle.csv")
    per_trial = wide(measured(o.group, "trial"), ["fly", "base", "signal"])
    save(per_trial, o.out / "lockin_per_trial.csv")

    if o.unit == "trial":
        units = per_trial.rename(columns={"base": "unit"}).drop(columns="fly")
    else:           # the trials of a fly are combined the way the cycles of a trial are
        trial_trace = {(s["base"], signal): nanmean(o.on_grid(s, signal), axis=0) for s in o.group for signal in o.signals}
        rows = []
        for (fly, signal), trials in per_trial.groupby(["fly", "signal"], sort=False):
            numbers, _ = metrics.aggregate(trials, [trial_trace[(base, signal)] for base in trials["base"]], o.phase_t,
                                           o.period, o.cfg.metrics.gate_var_explained)
            rows.append({"unit": fly, "signal": signal, **numbers})
        units = pd.DataFrame(rows)
    save(units, o.out / "lockin_per_unit.csv")

    summary = []
    for signal, g in units.groupby("signal", sort=False):
        tracking = g[g["tracking"] == 1]
        row = {"signal": signal, "n_units": len(g), "n_tracking": len(tracking),
               "var_explained_mean": g["var_explained"].mean(), "var_explained_sem": g["var_explained"].sem()}
        for tag, rows in (("all", g), ("tracking", tracking)):
            circ = metrics.circular_mean(rows["phi_rad"], 1 / o.period)
            row.update({f"phi_deg_{tag}": circ["phi_mean_deg"], f"phi_circstd_deg_{tag}": circ["phi_circstd_deg"],
                        f"delay_s_{tag}": circ["delay_mean_s"], f"delay_circstd_s_{tag}": circ["delay_circstd_s"],
                        f"rayleigh_p_{tag}": metrics.rayleigh_p(rows["phi_rad"])})
        for column in ("R", "xcorr_delay_s", "P2f_over_Pf"):
            row.update({f"{column}_mean": g[column].mean(), f"{column}_sem": g[column].sem()})
        for column in RISE_FALL_COLUMNS:            # measured on tracking responses only
            row.update({f"{column}_mean": tracking[column].mean(), f"{column}_sem": tracking[column].sem()})
        summary.append(row)
    save(pd.DataFrame(summary), o.out / "lockin_summary_by_response.csv")
    return units


def response_shape(o: Oscillation) -> None:
    """Shape of the response over one cycle: every trial z-scored by its own mean and SD over its
    cycles, so that a fly with a large response does not dominate; then averaged."""
    table, curves = pd.DataFrame({"time_in_cycle_s": o.phase_t, "stimulus_sine": o.sine(o.phase_t)}), {}
    for signal in o.signals:
        flies, trials, rows = [], [], []
        for s in o.group:
            cycles = o.on_grid(s, signal)
            sd = np.nanstd(cycles) if np.isfinite(cycles).any() else np.nan
            if np.isfinite(sd) and sd > 0:
                flies.append(s["fly"])
                trials.append(s["base"])
                rows.append(nanmean((cycles - np.nanmean(cycles)) / sd, axis=0))
        if rows:
            units, _ = unit_means(rows, flies, trials, o.unit)
            mean, sem, n = mean_sem(units)
            table[f"{signal}_mean"], table[f"{signal}_sem"], table[f"{signal}_n"] = mean, sem, n.astype(int)
            curves[signal] = (mean, sem, units)
    save(table, o.out / "phase_averaged_response.csv")
    plots.traces_figure(o.phase_t, curves, o.out / "phase_averaged_response", o.cfg, "Time in cycle (s)",
                        f"cycle-averaged response, z-scored within trial: {o.text}", sine=o.sine(o.phase_t), ylim=False)


def delays(o: Oscillation, units: pd.DataFrame) -> None:
    """Delay of every unit behind the stimulus (all units, tracking or not), and signal against signal."""
    delay = units.pivot(index="unit", columns="signal", values="delay_s").reindex(columns=o.signals)
    save(delay, o.out / "delay_per_unit.csv", index=True)
    plots.raincloud_figure([(plots.label_of(s), delay[s], plots.color_of(s)) for s in o.signals], o.out / "delay_raincloud",
                           "Delay behind the stimulus (s)", f"lock-in delay per {o.unit}, all {plural(o.unit)}",
                           ylim=(-o.period / 2, o.period / 2))
    tests = [{"a": a, "b": b, **paired(delay[a], delay[b], o.cfg.summary.min_pairs)} for a, b in PAIRS if a in delay and b in delay]
    save(pd.DataFrame(tests), o.out / "delay_pairwise_stats.csv")


def rise_and_fall(o: Oscillation, units: pd.DataFrame) -> None:
    """Rise against fall time within a signal, and each of them between signals; tracking units only."""
    signals = [s for s in RISE_FALL_SIGNALS if s in o.signals]
    tracking, pairs = units[units["tracking"] == 1], o.cfg.summary.min_pairs
    rise = tracking.pivot(index="unit", columns="signal", values="rise_time_10_90_s").reindex(columns=signals)
    fall = tracking.pivot(index="unit", columns="signal", values="fall_time_90_10_s").reindex(columns=signals)
    clouds = [(f"{plots.label_of(s)}\n{name}", table[s], plots.color_of(s))
              for s in signals for name, table in (("rise", rise), ("fall", fall))]
    plots.raincloud_figure(clouds, o.out / "rise_fall_raincloud", "Time (s)",
                           f"rise (10→90 %) and fall (90→10 %) per {o.unit}, tracking {plural(o.unit)}", zero=False, seed=2)
    within = [{"signal": s, "a": "rise", "b": "fall", **paired(rise[s], fall[s], pairs)} for s in signals]
    save(pd.DataFrame(within), o.out / "rise_vs_fall_stats.csv")
    between = [{"metric": name, "a": a, "b": b, **paired(table[a], table[b], pairs)}
               for name, table in (("rise", rise), ("fall", fall)) for a, b in PAIRS if a in table and b in table]
    save(pd.DataFrame(between), o.out / "rise_fall_between_signal_stats.csv")


def first_against_last(o: Oscillation) -> None:
    """Correlations (with the spiracle, with the stimulus) and the spiracle's peak and trough, per
    unit, over all analysed cycles, the first and the last; and the first against the last."""
    pairs = o.cfg.summary.min_pairs
    windows = per_unit(measured(o.group, "window"), o.unit, ["epoch_id", "signal", "metric"])
    windows = windows[windows["epoch_id"].isin(WINDOWS)]

    r = windows[windows["metric"].isin(["r_vs_spiracle", "r_vs_stimulus"])].copy()
    r["column"] = r["metric"] + "_" + r["signal"] + "_" + r["epoch_id"]
    corr = r.pivot(index="unit", columns="column", values="value")
    save(corr, o.out / "pearson_correlations.csv", index=True)
    panels, tests = [], []
    for kind in ("r_vs_spiracle", "r_vs_stimulus"):
        for signal in o.signals:
            a, b = f"{kind}_{signal}_first_cycle", f"{kind}_{signal}_last_cycle"
            if a in corr and b in corr:
                result = paired(corr[a], corr[b], pairs)
                tests.append({"correlation": kind, "signal": signal, "a": "first_cycle", "b": "last_cycle", **result})
                panels.append((f"{plots.label_of(signal)}\n{kind.replace('_', ' ')}", corr[a], corr[b], result))
    save(pd.DataFrame(tests), o.out / "pearson_first_vs_last_stats.csv")
    if panels:
        plots.paired_figure(panels, ("first cycle", "last cycle"), o.out / "pearson_first_vs_last",
                            f"Pearson r, first against last cycle ({plural(o.unit)})")
    with_stimulus = [(plots.label_of(s), corr[column], plots.color_of(s)) for s in o.signals
                     if (column := f"r_vs_stimulus_{s}_all_cycles") in corr]
    if with_stimulus:
        plots.raincloud_figure(with_stimulus, o.out / "pearson_r_raincloud", "Pearson r with the stimulus",
                               f"all analysed cycles, per {o.unit}", ylim=(-1, 1), seed=3)

    measures = ["top_mean", "bottom_mean", "swing"]
    peak = windows[(windows["signal"] == SPIRACLE) & windows["metric"].isin(measures) & windows["epoch_id"].isin(WINDOWS[1:])].copy()
    if len(peak):
        peak["column"] = peak["epoch_id"] + "_" + peak["metric"]
        peak = peak.pivot(index="unit", columns="column", values="value")
        save(peak, o.out / "spiracle_peak_trough_first_vs_last.csv", index=True)
        tests = [{"metric": m, "a": "first_cycle", "b": "last_cycle", **paired(peak[f"first_cycle_{m}"], peak[f"last_cycle_{m}"], pairs)}
                 for m in measures]
        save(pd.DataFrame(tests), o.out / "spiracle_peak_trough_stats.csv")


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
        condition = str(s["row"].get(column))
        if condition in (a, b):
            numbers = s["metrics"][(s["metrics"]["kind"] == "window") & (s["metrics"]["epoch_id"] == window)]
            rows.append(numbers.assign(condition=condition, animal="_".join(str(s["row"][k]) for k in pair_by)))
    if not rows or pd.concat(rows).empty:
        print(f"  compare: no session has '{column}' equal to {a} or {b} and the window '{window}'")
        return []
    out = root / safe(f"compare_{column}_{a}_vs_{b}")
    out.mkdir(parents=True, exist_ok=True)
    table = pd.concat(rows).groupby(["animal", "signal", "metric", "condition"])["value"].mean().unstack("condition")
    table = table.reindex(columns=[a, b]).reset_index()
    save(table, out / "values.csv")
    tests, panels = [], []
    for (metric, signal), g in table.groupby(["metric", "signal"], sort=False):
        result = paired(g[a], g[b], cfg.summary.min_pairs)
        tests.append({"metric": metric, "signal": signal, "a": a, "b": b, **result})
        if metric == "mean":
            panels.append((plots.label_of(signal), g[a], g[b], result))
    save(pd.DataFrame(tests), out / "paired_stats.csv")
    if panels:
        plots.paired_figure(panels, (a, b), out / "paired_means",
                            f"{column}: {a} against {b}, window '{window}', paired by {'+'.join(pair_by)}", ncols=min(4, len(panels)))
    return [out.name]


# ------------------------------------------------------------------------------- runner
def run(cfg, manifest) -> dict:
    """Every summary the included sessions allow. Returns {group: [what was written]}."""
    included = manifest[manifest["include"]].to_dict("records")
    sessions = [s for row in included if (s := read_session(cfg, row)) is not None]
    missing = len(included) - len(sessions)
    print(f"summary of {len(sessions)} session(s)" + (f"; {missing} included session(s) have no step-3 result" if missing else ""))
    root = Path(cfg.out_dir) / "4_summary"
    root.mkdir(parents=True, exist_ok=True)
    groups, written = {}, {}
    for s in sessions:              # a group = the sessions that share the group_by columns
        label = safe("_".join(str(s["row"].get(k, "")) for k in cfg.summary.group_by if str(s["row"].get(k, ""))))
        groups.setdefault(label, []).append(s)
    for label, group in groups.items():
        out = root / label
        written[label] = event_summary(cfg, group, out) + window_summary(cfg, group, out) + oscillation_summary(cfg, group, out)
        print(f"  {label}: {len(group)} session(s) -> {', '.join(written[label]) or 'nothing to summarise'}")
    if cfg.summary.compare:
        written["compare"] = compare(cfg, sessions, root)
    record = {"unit": cfg.summary.unit, "n_sessions": len(sessions),
              "sessions": {label: [s["base"] for s in group] for label, group in groups.items()}, "written": written}
    (root / "summary.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return written

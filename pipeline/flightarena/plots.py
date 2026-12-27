"""Plot style and the standard figures of every step."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SIGNALS = {   # column -> (label, unit, colour)
    "rescaled_intensity": ("Spiracle aperture", "", "#0072B2"),
    "wingbeat_amplitude": ("Wingbeat amplitude", "rad", "#D55E00"),
    "wingbeat_frequency": ("Wingbeat frequency", "Hz", "#009E73"),
    "inferred_flight_power": ("Inferred flight power", "W/kg", "#CC79A7"),
    "wba_v": ("Analyzer amplitude", "V", "#E69F00"),
}
ROLE_COLORS = {"stimulus": "crimson", "reference": "0.45"}
EPOCH_TITLES = {"opto": "around opto events", "cue": "around cue beeps", "cycle": "stimulus cycles", "window": "named windows"}
EPOCH_XLABELS = {"cycle": "Time in cycle (s)", "window": "Time from window start (s)"}


def set_style() -> None:
    """Arial, editable text in SVG and PDF, 300 dpi (the style of the earlier notebooks)."""
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.dpi": 100, "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})


def label_of(signal: str) -> str:
    name, unit, _ = SIGNALS.get(signal, (signal, "", "k"))
    return f"{name} ({unit})" if unit else name


def color_of(signal: str) -> str:
    return SIGNALS.get(signal, (signal, "", "0.2"))[2]


def stim_color(cfg, text: str) -> str:
    """Colour of the stimulus shading, from the first effector name found in `text`."""
    colors = dict(cfg.plots.stim_colors)
    return next((c for key, c in colors.items() if key != "default" and key in text), colors.get("default", "lightgray"))


def save(fig, path, formats=("png",)) -> None:
    for ext in formats:
        fig.savefig(str(path) + "." + ext, dpi=120 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def shade_events(ax, events, t0=0.0) -> None:
    """Shade the light-on time of every opto event (stimulus crimson, reference grey)."""
    for ev in events[(events["kind"] == "opto") & ~events["sham"].astype(bool)].itertuples():
        ax.axvspan(ev.onset_s - t0, ev.offset_s - t0, color=ROLE_COLORS.get(ev.role, "crimson"), alpha=0.18, lw=0)


# ------------------------------------------------------------------------------- step 1
def sync_figure(sess, cfg, events, phantom, ph_report, basler, bs_report, path, warnings=(), wb_report=None, beats=None) -> None:
    """One page to check the timing of a session by eye."""
    set_style()
    fig, ax = plt.subplots(2, 3, figsize=(17, 8))
    t, fs = sess.time, sess.fs
    step = max(1, int(fs / 200))
    a = ax[0, 0]
    if sess.has(cfg.channels.wbf):
        a.plot(t[::step], sess.ch(cfg.channels.wbf)[::step] * cfg.signals.wbf_hz_per_volt, lw=0.6, color="0.65", label="analyzer")
    if beats is not None:
        flight = beats[beats["flying"] == 1]
        a.plot(flight["time_s"], flight["frequency_hz"].rolling(5, center=True, min_periods=1).mean(), lw=0.6,
               color=color_of("wingbeat_frequency"), label="counted wingbeats")
    shade_events(a, events)
    for b in range(2, sess.n_blocks + 1):
        a.axvline(sess.block_offset(b), color="0.5", ls=":", lw=0.8)
    a.set(xlabel="s", ylabel="Hz")
    a.set_title("Wingbeat frequency; red: stimulus, grey: reference, blue: Phantom", fontsize=9)
    a.legend(fontsize=7, loc="lower left")
    blocks = ph_report.get("blocks", [])
    for rep in blocks:
        a.axvspan(rep["first_frame_s"], rep["last_frame_s"], color="C0", alpha=0.08, lw=0)

    if phantom is not None and blocks:
        rep, clock = blocks[0], ph_report["clock"]
        frames = phantom[phantom["block"] == rep["block"]]
        off = sess.block_offset(rep["block"])
        half = 6 * rep.get("median_interval_ms", 1000 / rep.get("fps", 100)) / 1000
        for a, centre, title in ((ax[0, 1], rep["first_frame_s"], "start of the Phantom recording"),
                                 (ax[0, 2], rep["last_frame_s"], "end of the Phantom recording")):
            lo, hi = centre - half - 0.01, centre + half + 0.01
            if a is ax[0, 2] and 0 < centre - rep["trigger_s"] < 1:        # show the trigger and the frames after it
                lo = rep["trigger_s"] - half / 2
            s = slice(max(0, int((lo - off) * fs)), int((hi - off) * fs))
            tt = off + np.arange(s.start, s.stop) / fs
            for name, shift in ((cfg.channels.phantom_fsync, 0), (cfg.channels.phantom_recording, 6)):
                if sess.has(name):
                    a.plot(tt, sess.ch(name, rep["block"])[s] + shift, lw=0.8, label=name + (" (+6 V)" if shift else ""))
            sel = frames[(frames["time_s"] >= lo) & (frames["time_s"] <= hi)]
            a.plot(sel["time_s"], np.full(len(sel), 5.5), "rv", ms=5, label=f"saved frames ({clock})")
            if np.isfinite(rep["trigger_s"]) and lo <= rep["trigger_s"] <= hi:
                a.axvline(rep["trigger_s"], color="k", ls=":", lw=1, label="trigger")
            a.set(title=title, xlabel="s", ylabel="V", xlim=(lo, hi))
            a.legend(fontsize=7, loc="upper left" if a is ax[0, 2] else "upper right")
        ax[1, 0].plot(phantom["time_s"], phantom["ifi_ms"], ".", ms=1.5)
        ax[1, 0].set(title="Phantom inter-frame interval", xlabel="s", ylabel="ms")
        if "wb_phase_deg" in phantom:
            ax[1, 1].plot(phantom["time_s"], phantom["wb_phase_deg"], ".", ms=1.5)
            shade_events(ax[1, 1], events)
            ax[1, 1].set(title="Wingbeat phase of every frame (deg from the mean)", xlabel="s", ylim=(-180, 180))
        else:
            ax[1, 1].text(0.5, 0.5, "frame clock is not locked to the wingbeat:\nno phase check", ha="center", va="center")
            ax[1, 1].set_axis_off()
    else:
        for a in (ax[0, 1], ax[0, 2], ax[1, 0], ax[1, 1]):
            a.set_axis_off()
        ax[0, 1].text(0.5, 0.5, "no Phantom recording", ha="center", va="center")

    lines = [f"{sess.n_blocks} block(s) x {sess.trial_length:g} s at {fs:g} Hz", ""]
    kinds = events["kind"].value_counts().to_dict() if len(events) else {}
    lines.append("events: " + (", ".join(f"{n} {k}" for k, n in kinds.items()) or "none"))
    for rep in blocks:
        lines += ["", f"Phantom block {rep['block']} ({ph_report['clock']}): {rep['n_frames']} frames",
                  f"  count from: {rep['n_frames_source']}",
                  f"  {rep['first_frame_s']:.4f} s to {rep['last_frame_s']:.4f} s"]
        if "post_trigger_edges" in rep:
            lines += [f"  edges after trigger: {rep['post_trigger_edges']} (camera: {rep['post_trigger_frames_camera']})",
                      f"  doubled / skipped pulses: {rep['doubled_pulses']} / {rep['skipped_pulses']}"]
        check = rep.get("clock_vs_wingbeats")
        if check:
            lines.append(f"  wingbeats without a clock pulse: {check['wingbeats_without_pulse']} of {check['wingbeats_compared']}")
    for info in (wb_report or {}).get("blocks", []):
        lines += ["", f"Wingbeats block {info['block']}: {info['wingbeats']} counted,",
                  f"  flying {100 * info['share_flying']:.1f} % of the time, {info['n_stops']} stop(s)"]
        analyzer = info.get("analyzer") or {}
        if analyzer:
            lag = analyzer["analyzer_lag_ms"]
            lines.append(f"  analyzer reads x {analyzer['analyzer_over_count']:.4f}" + ("" if lag is None else f", {lag} ms late"))
    if bs_report:
        lines += ["", f"Basler ({bs_report['camera']}): {bs_report['n_trigger_edges']} trigger edges,",
                  f"  {bs_report['n_video_frames']} video frames, status: {bs_report['status']}"]
    lines += ["", f"warnings: {len(warnings)}"] + ["  " + w[:95] for w in list(warnings)[:6]]
    ax[1, 2].text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=8)
    ax[1, 2].set_axis_off()
    fig.suptitle(sess.base, fontsize=9)
    fig.tight_layout()
    save(fig, path)


# ------------------------------------------------------------------------------- step 2
def combined_figure(combined, events, spiracle, path, title="") -> None:
    """Every signal of a session against time, stimuli shaded; occluded frames and stretches
    without flight (hatched) marked."""
    set_style()
    columns = [c for c in list(SIGNALS) + ["stimulus_velocity"] if c in combined and combined[c].notna().any()]
    fig, axes = plt.subplots(len(columns), 1, figsize=(14, 2.2 * len(columns) + 0.6), sharex=True, squeeze=False)
    stops = []
    if "flying" in combined:
        d = np.diff(np.concatenate(([0], (combined["flying"].to_numpy() == 0).astype(int), [0])))
        time = combined["time_s"].to_numpy()
        stops = [(time[a], time[b - 1]) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]
        title += f"   (not flying: {100 * (combined['flying'] == 0).mean():.1f} % of the time, hatched)" if stops else ""
    for ax, column in zip(axes[:, 0], columns):
        ax.plot(combined["time_s"], combined[column], lw=0.7, color=color_of(column))
        shade_events(ax, events)
        for start, stop in stops:
            ax.axvspan(start, stop, facecolor="none", edgecolor="0.55", hatch="////", lw=0)
        ax.set_ylabel(label_of(column) if column in SIGNALS else "Stimulus velocity (frames/s)", fontsize=8)
        if column == "rescaled_intensity" and spiracle is not None:
            hidden = spiracle[spiracle["occluded"] == 1]
            ax.plot(hidden["time_s"], np.full(len(hidden), ax.get_ylim()[0]), "|", color="0.4", ms=4,
                    label=f"{len(hidden)} occluded frames")
            ax.legend(fontsize=7, loc="upper right")
    axes[-1, 0].set_xlabel("Time (s)")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    save(fig, path)


# ------------------------------------------------------------------------------- step 3
def epochs_figure(epochs, events, path, title="") -> None:
    """Every epoch of a session: one column per kind (opto, cue, cycle, window), one row per signal."""
    set_style()
    kinds = [k for k in ("opto", "cue", "cycle", "window") if (epochs["kind"] == k).any()]
    signals = [s for s in SIGNALS if s in epochs and epochs[s].notna().any()]
    fig, axes = plt.subplots(len(signals), len(kinds), figsize=(6.5 * len(kinds), 2.1 * len(signals) + 0.8), squeeze=False, sharex="col")
    duration = (events.set_index("event_id")["offset_s"] - events.set_index("event_id")["onset_s"]).to_dict()
    for j, kind in enumerate(kinds):
        groups = list(epochs[epochs["kind"] == kind].groupby("epoch_id", sort=False))
        for i, signal in enumerate(signals):
            ax = axes[i, j]
            for n, (epoch_id, ep) in enumerate(groups):
                label = ep["label"].iat[0]
                shade = plt.cm.viridis(n / max(1, len(groups) - 1)) if len(groups) > 1 else color_of(signal)
                color = ROLE_COLORS.get(label, shade)
                ax.plot(ep["t_rel_s"], ep[signal], lw=0.8, color=color, label=epoch_id if kind == "cycle" else f"{epoch_id} ({label})")
                if kind == "opto" and i == 0 and duration.get(ep["event_id"].iat[0], 0) > 0:
                    for a in axes[:, j]:
                        a.axvspan(0, duration[ep["event_id"].iat[0]], color=color, alpha=0.08, lw=0)
            if kind in ("opto", "cue"):
                ax.axvline(0, color="k", ls="--", lw=0.6)
            if j == 0:
                ax.set_ylabel(label_of(signal), fontsize=8)
            if i == 0:
                ax.set_title(EPOCH_TITLES[kind], fontsize=9)
                if len(groups) <= 8:
                    ax.legend(fontsize=6, loc="best")
        axes[-1, j].set_xlabel(EPOCH_XLABELS.get(kind, "Time from onset (s)"))
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    save(fig, path)


# ------------------------------------------------------------------------------- step 4
def traces_figure(t, curves, path, cfg, xlabel, title="", shade=None, sine=None, ylim=True) -> None:
    """Stacked panels of mean ± SEM. `curves` maps a signal to (mean, sem, unit rows); the unit rows
    are drawn faintly behind the mean. `shade` = (start, stop, colour) marks the stimulus;
    `sine` = values of the stimulus sine, drawn dashed on a second axis; `ylim` = False ignores
    the fixed y ranges of the config."""
    set_style()
    fig, axes = plt.subplots(len(curves), 1, figsize=(10, 2.3 * len(curves) + 0.8), sharex=True, squeeze=False)
    for ax, (signal, (mean, sem, rows)) in zip(axes[:, 0], curves.items()):
        color = color_of(signal)
        for row in rows:
            ax.plot(t, row, lw=0.5, color=color, alpha=0.25)
        ax.fill_between(t, mean - sem, mean + sem, color=color, alpha=0.25, lw=0)
        ax.plot(t, mean, lw=1.4, color=color)
        if shade:
            ax.axvspan(shade[0], shade[1], color=shade[2], alpha=0.15, lw=0)
        if sine is not None:
            twin = ax.twinx()
            twin.plot(t, sine, "--", lw=0.8, color="0.5")
            twin.set_yticks([])
            twin.spines["right"].set_visible(False)
        if ylim and dict(cfg.plots.ylim).get(signal):
            ax.set_ylim(*dict(cfg.plots.ylim)[signal])
        ax.set_ylabel(label_of(signal), fontsize=8)
    axes[0, 0].set_title(title, fontsize=9)
    axes[-1, 0].set_xlabel(xlabel)
    fig.tight_layout()
    save(fig, path, ("svg", "png"))


def wingbeat_figure(t, dwbf, wba, path, duration, color, title="") -> None:
    """Change of wingbeat frequency (left axis) and of analyzer amplitude in % (right axis) around a
    stimulus. `dwbf` and `wba` are (mean, sem, unit rows); amplitude is given as % of baseline."""
    set_style()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axvspan(0, duration, color=color, alpha=0.3, lw=0)
    ax.axhline(0, color="k", ls="--", lw=0.6, alpha=0.4)
    ax.fill_between(t, dwbf[0] - dwbf[1], dwbf[0] + dwbf[1], color="royalblue", alpha=0.2, lw=0)
    ax.plot(t, dwbf[0], color="royalblue", lw=1.6, label="ΔWBF")
    ax.set(xlabel="Time from stimulus onset (s)", title=title)
    ax.set_ylabel("ΔWBF (Hz)", color="royalblue")
    twin = ax.twinx()
    twin.spines["right"].set_visible(True)
    twin.fill_between(t, wba[0] - 100 - wba[1], wba[0] - 100 + wba[1], color="orange", alpha=0.2, lw=0)
    twin.plot(t, wba[0] - 100, color="orange", lw=1.6, label="WBA (Δ%)")
    twin.set_ylabel("Analyzer WBA (Δ% of baseline)", color="orange")
    fig.tight_layout()
    save(fig, path, ("svg", "png"))


def raincloud(ax, x, values, color, rng) -> None:
    """A jittered strip of points with a narrow box beside it, at position x."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return
    ax.scatter(x - 0.18 + rng.uniform(-0.08, 0.08, len(values)), values, s=14, alpha=0.7, linewidths=0, color=color, zorder=2)
    box = ax.boxplot([values], positions=[x + 0.22], widths=0.18, showfliers=False, patch_artist=True, zorder=3)
    for patch in box["boxes"]:
        patch.set(facecolor=color, edgecolor="none")
    for part in ("whiskers", "caps", "medians"):
        for line in box[part]:
            line.set(color="black", linewidth=1.0)


def raincloud_figure(categories, path, ylabel, title="", ylim=None, zero=True, seed=1) -> None:
    """One raincloud per (label, values, colour)."""
    set_style()
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(max(5.0, 1.4 * len(categories) + 1.5), 5.0))
    for x, (label, values, color) in enumerate(categories):
        raincloud(ax, x, values, color, rng)
    if zero:
        ax.axhline(0, color="gray", lw=0.8, ls=":")
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels([c[0] for c in categories], rotation=30, ha="right", fontsize=8)
    ax.set(xlim=(-0.6, len(categories) - 0.4), ylabel=ylabel, title=title)
    if ylim:
        ax.set_ylim(*ylim)
    fig.tight_layout()
    save(fig, path, ("svg", "png"))


def paired_figure(panels, names, path, title="", ncols=4, seed=0) -> None:
    """One panel per (label, a, b, stats): boxes, jittered points and a line joining each pair."""
    from .stats import stars
    set_style()
    rng = np.random.default_rng(seed)
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.7 * ncols, 3.6 * nrows), squeeze=False)
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]
    for ax in axes.ravel()[len(panels):]:
        ax.set_axis_off()
    for i, (ax, (label, a, b, st)) in enumerate(zip(axes.ravel(), panels)):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        ok = np.isfinite(a) & np.isfinite(b)
        a, b, color = a[ok], b[ok], palette[i % len(palette)]
        if len(a):
            box = ax.boxplot([a, b], positions=[0, 1], widths=0.55, showfliers=False, patch_artist=True,
                             medianprops=dict(color="black", linewidth=1.2))
            for patch in box["boxes"]:
                patch.set(facecolor=color, alpha=0.35, edgecolor="black", linewidth=0.8)
            xa, xb = rng.uniform(-0.08, 0.08, len(a)), 1 + rng.uniform(-0.08, 0.08, len(b))
            ax.plot([xa, xb], [a, b], color="gray", alpha=0.4, lw=0.7, zorder=2)
            ax.scatter(np.concatenate([xa, xb]), np.concatenate([a, b]), color=color, edgecolor="black", linewidth=0.5, s=28, zorder=3)
        text = "\n".join(f"{name} = {p:.3g} {stars(p)}" if np.isfinite(p) else f"{name} = n/a"
                         for name, p in (("p_w", st["wilcoxon_p"]), ("p_t", st["t_p"]))) + f"\nn = {st['n']}"
        ax.text(0.02, 0.98, text, transform=ax.transAxes, va="top", fontsize=7, family="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="lightgray"))
        ax.set_xticks([0, 1])
        ax.set_xticklabels(names, fontsize=8)
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(label, fontsize=8)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.25 * (hi - lo))
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    save(fig, path, ("svg", "png"))

"""Step 1: when did everything happen. Stimulus events, and the time of every camera frame."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import butter, hilbert, sosfiltfilt

from . import ttl
from .session import Session, per_block

EVENT_COLUMNS = ["event_id", "kind", "role", "block", "source", "onset_s", "offset_s",
                 "duration_ms", "amplitude_V", "sham", "led_onset_s", "led_offset_s"]


# ------------------------------------------------------------------------------- events
def opto_events(sess: Session, cfg) -> tuple[pd.DataFrame, list[str]]:
    """Every row of stimTable as an event in global time, checked against the LED monitor."""
    st, warnings = sess.stim_table, []
    offset = (st["block"] - 1) * sess.trial_length
    ev = pd.DataFrame({
        "kind": "opto", "role": "stimulus", "block": st["block"].astype(int),
        "source": st["source"].map({1: "randomized", 2: "window"}),
        "onset_s": st["onset_s"] + offset, "offset_s": st["offset_s"] + offset,
        "duration_ms": st["duration_ms"], "amplitude_V": st["amplitude_V"]})
    ev["sham"] = (ev["duration_ms"] <= 0) | (ev["amplitude_V"] == 0)
    ev["led_onset_s"] = ev["led_offset_s"] = np.nan
    real = ev.index[~ev["sham"]]
    if len(real) and sess.has(cfg.channels.led):
        threshold = min(cfg.ttl.threshold_v, 0.5 * ev.loc[real, "amplitude_V"].min())
        trains = _led_trains(sess, cfg, threshold)
        used = set()
        for i in real:
            overlap = [min(b, ev.offset_s[i]) - max(a, ev.onset_s[i]) for a, b in trains]
            if not trains or max(overlap) <= 0:
                warnings.append(f"event at {ev.onset_s[i]:g} s: no light on the LED monitor")
                continue
            k = int(np.argmax(overlap))
            used.add(k)
            ev.loc[i, ["led_onset_s", "led_offset_s"]] = trains[k]
            err = 1000 * max(abs(trains[k][0] - ev.onset_s[i]), abs(trains[k][1] - ev.offset_s[i]))
            if err > cfg.events.led_tolerance_ms:
                warnings.append(f"event at {ev.onset_s[i]:g} s: LED monitor differs from stimTable by {err:.1f} ms")
        extra = [f"{a:.3f}-{b:.3f} s" for k, (a, b) in enumerate(trains) if k not in used]
        if extra:
            warnings.append("light on the LED monitor outside stimTable: " + ", ".join(extra))
    _mark_reference(ev, sess, cfg)
    return ev, warnings


def _led_trains(sess, cfg, threshold) -> list[tuple[float, float]]:
    gap = int(cfg.events.led_gap_ms * sess.fs / 1000)
    out = []
    for b in range(1, sess.n_blocks + 1):
        on, off = ttl.pulse_trains(sess.ch(cfg.channels.led, b), threshold, gap)
        out += [(sess.block_offset(b) + i / sess.fs, sess.block_offset(b) + j / sess.fs) for i, j in zip(on, off)]
    return out


def _mark_reference(ev, sess, cfg) -> None:
    """Set role = 'reference' on the events picked by cfg.events.reference."""
    sel, real = cfg.events.reference, ev[~ev["sham"]]
    if sel in (None, "none") or real.empty:
        return
    if sel == "auto":       # a pulse that ends with the Phantom recording has no frames after it
        ends = [e for e in (_recording_end(sess, b) for b in range(1, sess.n_blocks + 1)) if np.isfinite(e)]
        picked = [i for i in real.index if any(abs(real.offset_s[i] - e) <= 0.5 for e in ends)]
    else:
        keep = np.ones(len(real), dtype=bool)
        for key, value in dict(sel).items():
            if key != "index":
                keep &= np.isclose(real[key], value) if isinstance(value, (int, float)) else (real[key] == value).to_numpy()
        picked = list(real.index[keep])
        if "index" in sel and picked:
            picked = [picked[sel["index"]]]
    ev.loc[picked, "role"] = "reference"


def _recording_end(sess, block) -> float:
    """Global time at which the Phantom stopped recording in a block (NaN if it did not record)."""
    ph = sess.phantom
    if not ph or not bool(per_block(ph.get("attempted", False), block)):
        return np.nan
    end = per_block(ph.get("rec_off_time_s", np.nan), block)
    if not np.isfinite(end) and ph.get("trigger_at", "end") == "end":
        end = (per_block(ph.get("trigger_sample_idx", np.nan), block) - 1) / sess.fs
    return sess.block_offset(block) + end


def cue_events(sess: Session) -> pd.DataFrame:
    """Cue beeps (prompts for something done by hand) as events; the time is when the beep started."""
    played = np.asarray(sess.params.get("cue_beep_played_s", []), dtype=float)
    played = played.reshape(sess.n_blocks, -1) if played.size else np.zeros((0, 0))
    rows = [{"kind": "cue", "role": f"cue{k + 1}", "block": b + 1, "source": "beep",
             "onset_s": sess.block_offset(b + 1) + t, "offset_s": sess.block_offset(b + 1) + t,
             "duration_ms": 0.0, "amplitude_V": np.nan, "sham": False}
            for b, row in enumerate(played) for k, t in enumerate(row) if np.isfinite(t)]
    return pd.DataFrame(rows)


def arena_y_velocity(y, fs: float, n_frames: int = 8, win_s: float = 0.5) -> np.ndarray:
    """Velocity of the arena pattern (frames/s) from its Y position voltage. The controller outputs
    10 V x frame / n_frames, a staircase that wraps after the last frame; wraps are undone and the
    velocity is the slope over a centred window (as in session_overview.m). Within half a window of
    either end there is no estimate (NaN)."""
    y = np.asarray(y, dtype=float)
    level = np.round(median_filter(y, size=max(3, 2 * round(fs / 1000) + 1), mode="nearest") / (10 / n_frames))
    d = np.diff(level)
    d[d < -n_frames / 2] += n_frames
    d[d > n_frames / 2] -= n_frames
    pos = np.concatenate(([level[0]], level[0] + np.cumsum(d)))
    h = max(1, round(win_s * fs / 2))
    v = np.full(len(y), np.nan)
    if len(y) > 2 * h:
        v[h:-h] = (pos[2 * h:] - pos[:-2 * h]) / (2 * h / fs)
    return v


def visual_cycles(sess: Session, cfg) -> tuple[pd.DataFrame, dict]:
    """Stimulus periods of an oscillating visual session. The phase is measured by fitting a sine to
    the decoded arena Y velocity; if that fit is poor, the modelled sine is used instead."""
    vis = sess.params.get("visual", {})
    if vis.get("mode") != "closed_loop_oscillating":
        return pd.DataFrame(), {}
    periods = {int(k): float(v) for k, v in dict(cfg.visual.period_s).items()}
    period = periods.get(int(vis.get("velfunc_id", -1)))
    if period is None:
        return pd.DataFrame(), {"warnings": [f"no period known for velocity function {vis.get('velfunc_id')}"]}
    w, rows, report = 2 * np.pi / period, [], {"period_s": period, "blocks": []}
    for b in range(1, sess.n_blocks + 1):
        zero, fit, source = cfg.visual.model_zero_s % period, np.nan, "model"
        if cfg.visual.reference == "measured" and sess.has(cfg.channels.arena_y):
            v = arena_y_velocity(sess.ch(cfg.channels.arena_y, b), sess.fs, cfg.visual.y_frames, cfg.visual.velocity_window_s)
            t = np.arange(len(v)) / sess.fs
            X = np.column_stack([np.ones_like(t), np.cos(w * t), np.sin(w * t)])
            ok = np.isfinite(v)
            coef = np.linalg.lstsq(X[ok], v[ok], rcond=None)[0]
            total = np.var(v[ok])
            fit = 1 - np.var(v[ok] - X[ok] @ coef) / total if total > 0 else 0.0
            if fit >= cfg.visual.min_fit:       # v = A sin(w (t - zero))
                zero, source = (-np.arctan2(coef[1], coef[2]) / w) % period, "measured"
        n_block = (sess.block_slice(b).stop - sess.block_slice(b).start) / sess.fs
        starts = zero + period * np.arange(-1, int(n_block / period) + 1)
        starts = starts[(starts >= -1e-9) & (starts + period <= n_block + 1e-9)]
        rows += [{"kind": "visual_cycle", "role": "cycle", "block": b, "source": source,
                  "onset_s": sess.block_offset(b) + s, "offset_s": sess.block_offset(b) + s + period,
                  "duration_ms": 1000 * period, "amplitude_V": np.nan, "sham": False} for s in starts]
        model = cfg.visual.model_zero_s % period
        report["blocks"].append({"block": b, "source": source, "zero_s": float(zero), "fit": float(fit),
                                 "measured_minus_model_s": float((zero - model + period / 2) % period - period / 2)})
    return pd.DataFrame(rows), report


def events(sess: Session, cfg) -> tuple[pd.DataFrame, dict]:
    """All events of a session in one table, and what the checks found."""
    opto, warnings = opto_events(sess, cfg)
    cycles, visual = visual_cycles(sess, cfg)
    parts = [p for p in (opto, cue_events(sess), cycles) if len(p)]
    ev = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=EVENT_COLUMNS[1:])
    ev = ev.sort_values(["onset_s", "kind"], kind="stable").reset_index(drop=True)
    ev.insert(0, "event_id", np.arange(1, len(ev) + 1))
    return ev.reindex(columns=EVENT_COLUMNS), {"n_events": ev["kind"].value_counts().to_dict(),
                                                 "visual": visual, "warnings": warnings + visual.get("warnings", [])}


# ------------------------------------------------------------------------ Phantom frames
def phantom_clock(sess: Session, cfg) -> str:
    """Which rule gives the Phantom frame times: 'fsync', 'fixed_fps' or 'none'."""
    ph = sess.phantom
    if not ph or not np.any(ph.get("attempted", False)):
        return "none"
    if cfg.phantom.clock != "auto":
        return cfg.phantom.clock
    return "fsync" if ph.get("mode") == "framesync" else "fixed_fps"


def phantom_frames(sess: Session, cfg, n_frames=None) -> tuple[pd.DataFrame | None, dict]:
    """Time of every saved Phantom frame. The number of saved frames is `n_frames` (a number, or
    {block: number}) or cfg.phantom.n_frames when given, else the count of saved files recorded in
    the session, else an estimate from the Recording gate."""
    clock = phantom_clock(sess, cfg)
    if clock == "none":
        return None, {"clock": "none"}
    ph, tables, report = sess.phantom, [], {"clock": clock, "blocks": [], "warnings": []}
    for b in range(1, sess.n_blocks + 1):
        if not bool(per_block(ph.get("attempted", False), b)):
            continue
        m, source = (n_frames.get(b) if isinstance(n_frames, dict) else n_frames), "given"
        if m is None and cfg.phantom.n_frames != "auto":
            m, source = int(cfg.phantom.n_frames), "config"
        saved = per_block(ph.get("file_count", np.nan), b)
        if m is None and np.isfinite(saved) and saved > 0:
            m, source = int(saved), "saved file count"
        frames, rep = (_fsync_frames if clock == "fsync" else _fixed_fps_frames)(sess, cfg, b, None if m is None else int(m))
        rep.update(block=b, n_frames=len(frames), n_frames_source=source if m is not None else "Recording gate (estimate)")
        report["warnings"] += [f"block {b}: {w}" for w in rep.pop("warnings")]
        report["blocks"].append(rep)
        tables.append(frames)
    return pd.concat(tables, ignore_index=True), report


def _times(sess, block) -> dict:
    """Recording gate and trigger of a block, in global time (NaN where unknown)."""
    ph, off = sess.phantom, sess.block_offset(block)
    get = lambda key: float(per_block(ph.get(key, np.nan), block))
    return {"rec_on": off + get("rec_on_time_s"), "rec_off": off + get("rec_off_time_s"),
            "trigger": off + (get("trigger_sample_idx") - 1) / sess.fs}


def _fsync_frames(sess, cfg, block, m):
    """External frame clock: the saved frames are the last `m` clock edges up to the end of the
    recording (end-anchored), because the camera keeps the frames before its trigger."""
    fs, off, tm, warn = sess.fs, sess.block_offset(block), _times(sess, block), []
    x = sess.ch(cfg.channels.phantom_fsync, block)
    edges = ttl.rising_edges(x, cfg.ttl.threshold_v)
    edges = ttl.rising_edges(x, cfg.ttl.threshold_v, ttl.clock_debounce(edges, fs, cfg.ttl.debounce_ms))
    t = off + edges / fs
    pt = (sess.phantom.get("aqParams_readback") or {}).get("PTFrames")
    if np.isfinite(tm["rec_off"]):
        n_cand = int(np.searchsorted(t, tm["rec_off"] + 1 / fs, side="right"))
    elif pt is not None and np.isfinite(tm["trigger"]):
        n_cand = int(np.searchsorted(t, tm["trigger"], side="right")) + int(pt)
        warn.append("no Recording gate: the end of the recording was taken from the trigger and the post-trigger frames")
    else:
        raise ValueError("neither a Recording gate nor a trigger time: the Phantom frames cannot be placed")
    # the gate rises during the first saved frame, so it holds the edges inside it plus the one before
    in_gate = n_cand - int(np.searchsorted(t, tm["rec_on"], side="left")) + 1 if np.isfinite(tm["rec_on"]) else None
    if m is None:
        if in_gate is None:
            raise ValueError("no saved-frame count and no Recording gate: set phantom.n_frames for this session")
        m = in_gate
        warn.append("no saved-frame count in the session: the number of frames was estimated from the Recording gate")
    elif in_gate is not None and m != in_gate:
        warn.append(f"{m} saved frames, but the Recording gate holds {in_gate} (clock edges inside the gate plus the one before it)")
    if m > n_cand:
        raise ValueError(f"{m} saved frames but only {n_cand} clock edges before the end of the recording: "
                         "frames cannot be placed (is the clock missing pulses, or the frame count wrong?)")
    idx = edges[n_cand - m:n_cand]
    time = off + idx / fs
    ifi = np.diff(time)
    med = float(np.median(ifi)) if len(ifi) else np.nan
    rep = {"first_frame_s": float(time[0]), "last_frame_s": float(time[-1]), "rec_on_s": tm["rec_on"],
           "rec_off_s": tm["rec_off"], "trigger_s": tm["trigger"],
           "first_frame_before_rec_on_ms": 1000 * (tm["rec_on"] - float(time[0])),
           "median_interval_ms": 1000 * med, "mean_rate_hz": (len(time) - 1) / (time[-1] - time[0]) if len(time) > 1 else np.nan,
           "doubled_pulses": int(np.sum(ifi < 0.5 * med)), "skipped_pulses": int(np.sum(ifi > 1.5 * med)),
           "post_trigger_edges": int(np.sum((time > tm["trigger"]))) if np.isfinite(tm["trigger"]) else None,
           "post_trigger_frames_camera": None if pt is None else int(pt)}
    if pt is not None and rep["post_trigger_edges"] is not None and rep["post_trigger_edges"] != int(pt):
        warn.append(f"{rep['post_trigger_edges']} clock edges after the trigger, but the camera was set to {int(pt)} post-trigger frames")
    frames = pd.DataFrame({"frame": np.arange(1, m + 1), "time_s": time, "block": block, "clock": "fsync",
                           "ifi_ms": np.concatenate(([np.nan], 1000 * ifi))})
    if cfg.phantom.phase_check and sess.has(cfg.channels.hutchen) and m > 10:
        phase, info = wingbeat_phase(sess.ch(cfg.channels.hutchen, block), fs, idx)
        rep["wingbeat_phase"] = info
        if phase is not None:
            frames["wb_phase_deg"] = phase
            if sess.has(cfg.channels.wbf):      # one frame per wingbeat: the frame rate is the wingbeat frequency
                channel = float(sess.ch(cfg.channels.wbf, block)[idx[0]:idx[-1] + 1].mean() * cfg.signals.wbf_hz_per_volt)
                rep["wbf_check"] = {"clock_rate_hz": rep["mean_rate_hz"], "wbf_channel_hz": channel,
                                    "channel_over_clock": channel / rep["mean_rate_hz"]}
    rep["warnings"] = warn
    return frames, rep


def _fixed_fps_frames(sess, cfg, block, m):
    """Internal frame clock: no edge is recorded per frame, so frame times are counted from the
    trigger at the nominal rate. They are uncertain by up to one frame period."""
    ph, tm, warn = sess.phantom, _times(sess, block), []
    fps, at_end = float(ph["fps"]), ph.get("trigger_at", "end") == "end"
    if m is None:
        m = int(round((tm["rec_off"] - tm["rec_on"]) * fps))
        warn.append("frame count estimated from the Recording gate")
    post = int(ph.get("pt_frames_set", ph.get("pt_frames", 0))) if at_end else m
    i_trigger = m - post if at_end else 0
    time = tm["trigger"] + (np.arange(m) - i_trigger) / fps
    rep = {"first_frame_s": float(time[0]), "last_frame_s": float(time[-1]), "rec_on_s": tm["rec_on"],
           "rec_off_s": tm["rec_off"], "trigger_s": tm["trigger"], "fps": fps, "post_trigger_frames": post,
           "timing_uncertainty_ms": 1000 / fps}
    if np.isfinite(tm["rec_off"]) and abs(time[-1] - tm["rec_off"]) > 2 / fps:
        warn.append(f"last frame at {time[-1]:.3f} s but the Recording gate fell at {tm['rec_off']:.3f} s")
    rep["warnings"] = warn
    return pd.DataFrame({"frame": np.arange(1, m + 1), "time_s": time, "block": block, "clock": "fixed_fps",
                         "ifi_ms": np.concatenate(([np.nan], np.full(m - 1, 1000 / fps)))}), rep


def wingbeat_phase(hutchen, fs: float, frame_idx) -> tuple[np.ndarray | None, dict]:
    """Phase of the wingbeat (degrees from the mean phase) at every frame, from the oscillating
    Hutchen signal. Returned only when the frame clock runs once per wingbeat."""
    rate = (len(frame_idx) - 1) * fs / (frame_idx[-1] - frame_idx[0])
    band = [0.5 * rate, min(1.5 * rate, 0.45 * fs)]
    if band[0] >= band[1]:
        return None, {"locked": False}
    phase = np.unwrap(np.angle(hilbert(sosfiltfilt(butter(3, band, btype="band", fs=fs, output="sos"), hutchen))))
    beats = (phase[frame_idx[-1]] - phase[frame_idx[0]]) / (2 * np.pi)
    per_beat = (len(frame_idx) - 1) / beats if beats > 0 else np.nan
    if not 0.9 < per_beat < 1.1:
        return None, {"locked": False, "frames_per_wingbeat": float(per_beat)}
    z = np.exp(1j * phase[frame_idx])
    dev = np.degrees(np.angle(z / (z.mean() / abs(z.mean()))))
    return dev, {"locked": True, "frames_per_wingbeat": float(per_beat),
                 "circular_sd_deg": float(np.degrees(np.sqrt(-2 * np.log(abs(z.mean()))))),
                 "share_beyond_30_deg": float(np.mean(np.abs(dev) > 30))}


# ------------------------------------------------------------------------- Basler frames
def basler_frames(sess: Session, cfg, n_video: int | None = None) -> tuple[pd.DataFrame | None, dict]:
    """Time of the video frames of a Basler camera: frame k is the k-th trigger edge. `n_video` is
    the number of frames in the video (default: what the session recorded for cfg.wings.camera)."""
    name = cfg.channels.basler_trigger
    if not sess.has(name):
        return None, {}
    fs, thr = sess.fs, cfg.ttl.threshold_v
    per_block_edges = []
    for b in range(1, sess.n_blocks + 1):
        x = sess.ch(name, b)
        e = ttl.rising_edges(x, thr)
        per_block_edges.append(ttl.rising_edges(x, thr, ttl.clock_debounce(e, fs, cfg.ttl.debounce_ms)))
    n_edges = sum(len(e) for e in per_block_edges)
    if n_edges == 0:
        return None, {}
    info = sess.basler.get(cfg.wings.camera) or {}
    if n_video is None and np.isfinite(info.get("frames", np.nan)):
        n_video = int(info["frames"])
    tail = None if n_video is None else n_video - n_edges
    status, warn, tables, first = "ok", [], [], 1
    for b, e in enumerate(per_block_edges, start=1):
        if tail is not None and tail < 0 and sess.n_blocks == 1:      # fewer frames than triggers
            exposed = _exposed(sess, cfg, b, e)
            if exposed is not None and exposed.sum() == n_video:
                e, status = e[exposed], "shutter"
            else:
                e, status = e[:n_video], "count_mismatch"
                warn.append(f"{n_video} video frames for {n_edges} trigger edges and the shutter line does not explain it: "
                            "frames were matched to the first edges")
        tables.append(pd.DataFrame({"frame": first + np.arange(len(e)), "time_s": sess.block_offset(b) + e / fs, "block": b}))
        first += len(e) + (round(max(tail or 0, 0) / sess.n_blocks) if sess.n_blocks > 1 else 0)
    if sess.n_blocks > 1 and tail:
        status = "approximate"
        warn.append(f"{tail} video frames lie between or after the blocks and their number per block is not recorded: "
                    "frames after block 1 are placed to within a frame or two")
    frames = pd.concat(tables, ignore_index=True)
    interval = np.median(np.diff(per_block_edges[0])) / fs if len(per_block_edges[0]) > 1 else np.nan
    return frames, {"camera": cfg.wings.camera, "n_trigger_edges": n_edges, "n_video_frames": n_video,
                    "tail_frames": tail, "status": status, "measured_fps": float(1 / interval), "warnings": warn}


def _exposed(sess, cfg, block, edges):
    """Which trigger edges were followed by an exposure, from the shutter line (None without it).
    Exposure starts are the edges of the shutter line that follow the trigger most closely."""
    name = cfg.channels.basler_shutter
    if not sess.has(name) or len(edges) < 2:
        return None
    x, period = sess.ch(name, block), np.median(np.diff(edges))

    def next_after(e):
        j = np.searchsorted(e, edges)
        lat = np.where(j < len(e), e[np.minimum(j, len(e) - 1)] - edges, np.inf) if len(e) else np.full(len(edges), np.inf)
        return lat

    lat_rise, lat_fall = next_after(ttl.rising_edges(x, cfg.ttl.threshold_v)), next_after(ttl.falling_edges(x, cfg.ttl.threshold_v))
    lat = lat_rise if np.median(lat_rise) <= np.median(lat_fall) else lat_fall
    return lat < period

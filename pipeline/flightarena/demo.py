"""Synthetic sessions with known answers, laid out like the files of run_session_unified.
Used by the tests, and by `python -m flightarena demo <folder>` to try the pipeline without data."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml
from scipy.signal import lfilter

ROWS = ["time_s", "LED_driver", "WBF", "WBA_left", "WBA_right", "hutchen_left", "hutchen_right", "arena_x",
        "arena_y", "EMG", "basler_trigger", "phantom_fsync", "basler_shutter", "phantom_recording"]
STIM_COLUMNS = ["block", "stim_idx", "onset_s", "offset_s", "duration_ms", "amplitude_V", "onset_global_s",
                "source_1randomized_2window"]


def write_mat(path, variables: dict) -> None:
    """Store variables the way MATLAB v7.3 does (as far as session.read_mat needs)."""
    with h5py.File(path, "w") as f:
        refs, count = f.create_group("#refs#"), [0]

        def empty(parent, name, cls):
            d = parent.create_dataset(name, data=np.array([0, 0], dtype=np.uint64))
            d.attrs["MATLAB_empty"], d.attrs["MATLAB_class"] = 1, np.bytes_(cls)
            return d

        def put(parent, name, value):
            if isinstance(value, dict):
                g = parent.create_group(name)
                g.attrs["MATLAB_class"] = np.bytes_("struct")
                for k, v in value.items():
                    put(g, k, v)
                return g
            if isinstance(value, str):
                if not value:
                    return empty(parent, name, "char")
                d = parent.create_dataset(name, data=np.array([ord(c) for c in value], dtype=np.uint16).reshape(-1, 1))
                d.attrs["MATLAB_class"] = np.bytes_("char")
                return d
            if isinstance(value, list):                              # cell array
                if not value:
                    return empty(parent, name, "cell")
                items = []
                for v in value:
                    count[0] += 1
                    items.append(put(refs, f"r{count[0]}", v).ref)
                d = parent.create_dataset(name, data=np.array(items, dtype=h5py.ref_dtype).reshape(-1, 1))
                d.attrs["MATLAB_class"] = np.bytes_("cell")
                return d
            a = np.asarray(value)
            if a.size == 0:
                d = parent.create_dataset(name, data=np.array(a.shape if a.ndim == 2 else (0, 0), dtype=np.uint64))
                d.attrs["MATLAB_empty"], d.attrs["MATLAB_class"] = 1, np.bytes_("double")
                return d
            cls = "logical" if a.dtype == bool else "single" if a.dtype == np.float32 else "double"
            d = parent.create_dataset(name, data=np.atleast_2d(a.astype(np.uint8) if a.dtype == bool else a).T)
            d.attrs["MATLAB_class"] = np.bytes_(cls)
            return d

        for k, v in variables.items():
            put(f, k, v)


def make_session(folder, *, experiment="demo_ChR", genotype="DEMO_ChR", fly=1, trial=1, date="2027-01-04", clock="120000",
                 fs=10000, trial_length=60.0, blocks=1, windows=((25.0, 35.0),), randomized=(), visual="closed_X",
                 phantom="wingbeat", phantom_window=(15.0, 45.0), phantom_fps=500.0, phantom_blocks=(1,), basler=True,
                 tables=True, co2="OFF", cues=(), seed=0, gain=1.0, delays=(2.0, 1.0, 0.5), occluded_share=0.01,
                 tail_frames=40, stops=(), analyzer_gain=1.0, analyzer_lag_s=0.0) -> dict:
    """Write one synthetic session (<base>.mat) and, with `tables`, its ImageJ-style xlsx and
    Benifly-style csv. Returns what a correct analysis must recover.

    phantom: 'wingbeat' (frame clock once per wingbeat), 'fsync' (regular external clock),
             'fixed_fps' (internal clock) or None; recorded over `phantom_window` of each of `phantom_blocks`.
    windows: opto windows per block [(on, off), ...]; randomized: durations in ms, evenly spaced, 0 = sham.
    visual:  'closed_X' or 'closed_X_open_Y' (20 s sine on the Y axis; responses lag it by `delays`
             seconds for aperture, wing amplitude and wingbeat frequency).
    stops:   [(start, stop), ...] in session time: the fly stops flying, the Hutchen signals fall to
             hum and noise, and a wingbeat-driven frame clock falls silent.
    analyzer_gain, analyzer_lag_s: how the analyzer's frequency output misreads the true frequency."""
    rng = np.random.default_rng(seed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    n_block, n = int(round(trial_length * fs)), int(round(trial_length * fs)) * blocks
    t = np.arange(n) / fs                                           # global time; blocks are laid end to end
    t_block = np.tile(np.arange(n_block) / fs, blocks)
    oscillating, period, zero = visual == "closed_X_open_Y", 20.0, 0.25

    # ---- stimuli
    stim, light = [], np.zeros(n)
    for b in range(blocks):
        order = rng.permutation(list(randomized)) if len(randomized) else []
        rows = [(trial_length / (len(order) + 1) * (i + 1), d / 1000, d, 1) for i, d in enumerate(order)]
        rows += [(on, off - on, 1000 * (off - on), 2) for on, off in windows]
        for i, (on, dur, ms, source) in enumerate(rows, start=1):
            stim.append([b + 1, i, on, on + dur, ms, 5.0, on + b * trial_length, source])
            light[b * n_block + int(round(on * fs)):b * n_block + int(round((on + dur) * fs))] = 1.0
    drive = lfilter([1 / (0.5 * fs)], [1, -(1 - 1 / (0.5 * fs))], light)       # response to light, 0.5 s time constant

    # ---- what the fly does (the truth)
    lag = lambda d: np.sin(2 * np.pi * (t_block - zero - d) / period) if oscillating else 0.0
    drift = 0.0 if oscillating else 1.0          # slow wander, left out where it would bias a lock-in
    aperture = 0.65 + drift * 0.05 * np.sin(2 * np.pi * t / 47 + seed) - gain * 0.6 * drive + 0.25 * lag(delays[0])
    amplitude = 4.6 + drift * 0.05 * np.sin(2 * np.pi * t / 13) - gain * 0.8 * drive + 0.4 * lag(delays[1])
    frequency = 225 + drift * 2 * np.sin(2 * np.pi * t / 17) - gain * 20 * drive + 8 * lag(delays[2])
    beating = np.ones(n)
    for start, stop in stops:
        beating[int(round(start * fs)):int(round(stop * fs))] = 0.0
    theta = 2 * np.pi * np.cumsum(frequency * beating) / fs         # the wings stand still during a stop
    width = int(0.02 * fs)
    fade = np.clip(np.convolve(beating, np.ones(width) / width, mode="same"), 0, 1) if len(stops) else beating

    data = {name: np.zeros(n) for name in ROWS}
    data["time_s"] = t_block
    data["LED_driver"] = 5.0 * light
    heard = frequency * beating                                     # what the analyzer makes of it: gain error, sluggish
    if analyzer_lag_s:
        a = np.exp(-1 / (analyzer_lag_s * fs))
        heard = lfilter([1 - a], [1, -a], heard - heard[0]) + heard[0]
    data["WBF"] = analyzer_gain * heard / 100
    data["WBA_left"] = 8 + 4 * (amplitude - 4.6) + 0.2 * np.sin(2 * np.pi * t / 5)       # steering: left and right
    data["WBA_right"] = 8 + 4 * (amplitude - 4.6) - 0.2 * np.sin(2 * np.pi * t / 5)      # differ, their mean does not
    swing = lambda th: np.sin(th) + 0.5 * np.sin(2 * th + 0.6)    # once per wingbeat, with the strong second harmonic of real signals
    hum = 0.03 * np.sin(2 * np.pi * 60 * t) + 0.02 * np.sin(2 * np.pi * 180 * t)
    data["hutchen_left"], data["hutchen_right"] = 3 * fade * swing(theta) + hum, 3 * fade * swing(theta + 0.05) + hum
    data["arena_x"] = 5 + 3 * np.sin(2 * np.pi * t / 7)
    data["arena_y"] = np.full(n, 10.0)
    if oscillating:                                                 # staircase of the wrapping Y frame
        position = np.cumsum(20 * np.sin(2 * np.pi * (t_block - zero) / period)) / fs
        data["arena_y"] = 10 * (np.floor(position) % 8) / 8
    data["EMG"] = 0.002 * rng.standard_normal(n)

    truth = {"aperture": aperture, "amplitude": amplitude, "frequency": np.where(beating > 0, frequency, np.nan), "time": t,
             "delays": delays, "zero_s": zero, "period_s": period, "flying": beating > 0,
             "beat_times": np.interp(2 * np.pi * np.arange(1, int((theta[-1] + 0.025) / (2 * np.pi)) + 1) - 0.025, theta, t)}
    phantom_struct, tables_written = {"enable": False, "attempted": np.zeros(blocks, dtype=bool)}, {}

    # ---- Basler cameras: 100 Hz trigger from 0.05 s of every block; the video also holds tail frames
    basler_info = {}
    if basler:
        fps, edge_times = 100.0, []
        for b in range(blocks):
            e = b * n_block + int(0.05 * fs) + np.arange(int((trial_length - 0.05) * fps)) * int(fs / fps)
            for i in e:
                data["basler_trigger"][i:i + int(fs / fps / 2)] = 5.0
            edge_times.append(np.append(e / fs, e[-1] / fs + (1 + np.arange(tail_frames)) / fps))   # with the tail
        starts = np.diff(data["basler_trigger"] > 2.5, prepend=0) > 0
        exposing = np.clip(lfilter(np.ones(int(0.009 * fs)), [1], starts), 0, 1)           # 9 ms from every trigger
        data["basler_shutter"] = 4.2 * (1 - exposing)                                      # idle high, low while exposing
        video_times = np.concatenate(edge_times)
        truth["video_times"] = video_times
        n_video = len(video_times)
        basler_info = {cam: {"frames": float(n_video), "frames_acquired": float(n_video),
                             "expected_frames": blocks * trial_length * fps, "label": cam} for cam in ("top", "side")}

    # ---- Phantom: frame clock, recording gate, trigger
    if phantom:
        pt, recorded = 10, sorted(phantom_blocks)                   # 10 post-trigger frames
        if phantom == "wingbeat":
            edges = np.flatnonzero(np.diff(np.floor((theta - 1.0) / (2 * np.pi))) > 0) + 1
            width = int(0.0032 * fs)
        else:                                                       # a regular generator on the F-Sync line
            edges, width = np.arange(0, n, int(fs / phantom_fps)), int(fs / phantom_fps / 2)
        for i in edges:
            data["phantom_fsync"][i:i + width] = 4.9
        frames, per = {}, {key: np.full(blocks, np.nan) for key in ("trigger_sample_idx", "file_count", "rec_on_time_s", "rec_off_time_s")}
        for b in recorded:
            first_sample = (b - 1) * n_block
            trigger = first_sample + int(round(phantom_window[1] * fs))           # sample of the trigger pulse onset
            start = first_sample + int(round((phantom_window[0] - 0.44) * fs))
            if phantom == "fixed_fps":
                m = int(round((phantom_window[1] - phantom_window[0] + 0.44) * phantom_fps)) + pt
                times = trigger / fs + (np.arange(m) - (m - pt)) / phantom_fps
            else:
                first = np.searchsorted(edges, start)
                last = np.searchsorted(edges, trigger, side="right") + pt - 1     # the pt-th edge after the trigger
                times = edges[first:last + 1] / fs
            rec_on, rec_off = times[0] + 0.002, times[-1] + 0.001                 # the gate rises during the first frame
            data["phantom_recording"][int(round(rec_on * fs)):int(round(rec_off * fs))] = 5.0
            frames[b] = times
            per["trigger_sample_idx"][b - 1], per["file_count"][b - 1] = trigger - first_sample + 1, len(times)
            per["rec_on_time_s"][b - 1], per["rec_off_time_s"][b - 1] = rec_on - first_sample / fs, rec_off - first_sample / fs
        phantom_struct = {
            "enable": True, "attempted": np.isin(np.arange(1, blocks + 1), recorded),
            "mode": "fixed_fps" if phantom == "fixed_fps" else "framesync", "fps": phantom_fps, "trigger_at": "end",
            "pt_frames": float(pt), "window_s": np.array(phantom_window), **{k: v if blocks > 1 else float(v[0]) for k, v in per.items()},
            "aqParams_readback": {"PTFrames": float(pt)}, "init_error": "", "record_each_block": len(recorded) > 1}
        if phantom == "fixed_fps":
            phantom_struct["pt_frames_set"] = float(pt)
        truth.update(frame_times=np.concatenate(list(frames.values())), frame_times_by_block=frames)

    # ---- file name and metadata, as the acquisition script builds them
    regime = "none" if not stim else f"{int(stim[0][4])}ms"
    stamp = f"{date[:4]}_{date[5:7]}{date[8:10]}_{clock}"
    base = f"{stamp}_{experiment}_Fly{fly}_Trial{trial}_{regime}_thorax_sp1_{visual}_{co2}"
    params = {
        "acq": {"SampleRate": float(fs), "TrialLength": float(trial_length), "blocks": float(blocks)},
        "meta": {"experiment_name": experiment, "genotype": genotype, "flyNumber": str(fly), "trialNum": str(trial),
                 "stimulus_regime": regime, "stimulus_position": "thorax", "phantom_position": "sp1" if phantom else "",
                 "visual_stim_type": visual, "carbon_dioxide": co2, "notes": ""},
        "opto": {"mode": "windows" if windows else "randomized" if len(randomized) else "none", "amplitude_V": 5.0},
        "visual": {"mode": "closed_loop_oscillating" if oscillating else "closed_loop_stripe", "velfunc_id": 5.0},
        "basler": {"fps": 100.0, "Exposure_time": 9000.0},
        "blockStartIdx": 1.0 + n_block * np.arange(blocks), "start_time": f"{date} {clock[:2]}:{clock[2:4]}:{clock[4:]}",
        "data_rows": ROWS, "stimTable_columns": STIM_COLUMNS, "baseFileName": base,
        "cue_beep_played_s": np.tile(np.asarray(cues, dtype=float), (blocks, 1)) if len(cues) else np.zeros((0, 0))}
    noise = 0.002 * rng.standard_normal((len(ROWS), n))
    noise[0] = 0
    write_mat(folder / f"{base}.mat", {
        "Data": (np.vstack([data[name] for name in ROWS]) + noise).astype(np.float32), "params": params,
        "stimTable": np.array(stim) if stim else np.zeros((0, 8)), "phantom": phantom_struct, "baslerInfo": basler_info,
        "allRandomizedStimOrders": [np.array([s[4] for s in stim if s[0] == b + 1 and s[7] == 1]) for b in range(blocks)]})

    # ---- the tables ImageJ and Benifly would give
    if tables and phantom:
        occluded, ratios, tables_written["spiracle"] = [], [], []
        for b, times in truth["frame_times_by_block"].items():
            at = np.interp(times, t, aperture)
            ref = 1000 + 5 * rng.standard_normal(len(at))
            roi = ref * (0.2 + 0.6 * at)
            covered = rng.random(len(at)) < occluded_share          # a wing or leg in front: both raw values drop
            number = np.arange(1, len(at) + 1)
            table = pd.DataFrame({"frame": number, "roi": np.where(covered, 0.65 * roi, roi), "frame2": number,
                                  "ref": np.where(covered, 0.65 * ref, ref), "ratio": roi / ref})
            name = f"{base}_PhantomCamera.xlsx" if len(truth["frame_times_by_block"]) == 1 else f"{base}_PhantomCamera_block{b}.xlsx"
            table.to_excel(folder / name, index=False)
            tables_written["spiracle"].append(folder / name)
            occluded.append(covered)
            ratios.append(roi / ref)
        truth.update(occluded=np.concatenate(occluded), ratio=np.concatenate(ratios))
    if tables and basler:
        wing = (np.interp(truth["video_times"], t, amplitude) - 3.1416) / 2
        tables_written["wings"] = folder / f"{base}_TopCamera.csv"
        pd.DataFrame({"Frame": np.arange(1, len(wing) + 1), "LeftWing": wing, "RightWing": wing,
                      "Head": 0.0}).to_csv(tables_written["wings"], index=False)
    return {"base": base, "mat": folder / f"{base}.mat", "tables": tables_written, **truth}


def make_demo(folder) -> dict:
    """A small made-up dataset of each kind, with a config file for each. Returns {name: config path}."""
    folder, configs = Path(folder), {}
    plans = {
        "opto": dict(experiment="demo_opto", windows=((25.0, 35.0),), trial_length=60.0, phantom_window=(15.0, 45.0)),
        "oscillation": dict(experiment="demo_oscillation", windows=(), visual="closed_X_open_Y", trial_length=62.0,
                            phantom_window=(20.0, 60.0)),
    }
    for name, plan in plans.items():
        for fly in (1, 2, 3):
            for trial in (1, 2):
                seed = 10 * fly + trial
                jitter = 0.2 * np.random.default_rng(seed).standard_normal(3)
                make_session(folder / name / "data", fly=fly, trial=trial, clock=f"1{fly}{trial}000", seed=seed,
                             gain=1 - 0.1 * fly, delays=tuple(np.array([2.0, 1.0, 0.5]) + jitter), **plan)
        cfg = {"data_dir": "data", "out_dir": "analysis"}
        configs[name] = folder / name / "config.yaml"
        configs[name].write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return configs

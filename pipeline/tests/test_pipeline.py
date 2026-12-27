"""The whole pipeline on synthetic sessions whose true answers are known (flightarena.demo)."""
import numpy as np
import pandas as pd
import pytest

from flightarena import load_config, steps, sync
from flightarena.session import Session

SHORT = dict(trial_length=30.0, phantom_window=(5.0, 25.0))


def metric(table, epoch, signal, name):
    return table[(table.epoch_id == epoch) & (table.signal == signal) & (table.metric == name)]["value"].iat[0]


# ================================================================== opto, wingbeat-locked clock
@pytest.fixture(scope="module")
def opto(make_run):
    return make_run(dict(windows=((12.0, 17.0),), randomized=(0, 2000), cues=(22.0,), seed=1, **SHORT))


def test_manifest(opto):
    row = pd.read_csv(opto.cfg.out_dir + "/0_manifest.csv").iloc[0]
    assert row["base"] == opto.base and row["genotype"] == "DEMO_ChR" and row["fly"] == 1 and row["trial"] == 1
    assert row["fly_id"] == "2027-01-04_demo_ChR_DEMO_ChR_Fly1" and bool(row["include"])
    assert bool(row["spiracle_table"]) and bool(row["wing_table"]) and row["phantom_frames"] == len(opto.truth["frame_times"])
    assert opto.status.iloc[0].tolist() == [opto.base, "ok", "ok", "ok"]


def test_frame_times_are_exact(opto):
    phantom, basler = opto.csv(1, "_frames_phantom.csv"), opto.csv(1, "_frames_basler.csv")
    np.testing.assert_allclose(phantom["time_s"], opto.truth["frame_times"], atol=1e-9)
    assert phantom["frame"].tolist() == list(range(1, len(phantom) + 1)) and (phantom["clock"] == "fsync").all()
    video = opto.truth["video_times"]                                   # the video holds 40 frames more than there are trigger edges
    np.testing.assert_allclose(basler["time_s"], video[:len(basler)], atol=1e-9)
    report = opto.report(1)
    assert report["warnings"] == []
    block = report["phantom"]["blocks"][0]
    assert block["n_frames_source"] == "saved file count" and block["post_trigger_edges"] == 10 == block["post_trigger_frames_camera"]
    assert block["doubled_pulses"] == 0 and block["wingbeat_phase"]["locked"] and block["wingbeat_phase"]["circular_sd_deg"] < 10
    assert report["basler"]["status"] == "ok" and report["basler"]["tail_frames"] == 40 and report["basler"]["n_video_frames"] == len(video)


def test_events(opto):
    ev = opto.csv(1, "_events.csv")
    assert ev["kind"].tolist() == ["opto", "opto", "opto", "cue"] and ev["event_id"].tolist() == [1, 2, 3, 4]
    opto_ev = ev[ev.kind == "opto"]
    assert sorted(opto_ev["duration_ms"]) == [0, 2000, 5000] and (opto_ev["role"] == "stimulus").all()
    assert opto_ev["sham"].tolist() == (opto_ev["duration_ms"] == 0).tolist()
    real = opto_ev[~opto_ev["sham"]]
    np.testing.assert_allclose(real["led_onset_s"], real["onset_s"], atol=2e-4)       # the LED monitor agrees with stimTable
    np.testing.assert_allclose(real["led_offset_s"], real["offset_s"], atol=2e-4)
    assert opto_ev[opto_ev["sham"]]["led_onset_s"].isna().all()
    window = opto_ev[opto_ev["source"] == "window"].iloc[0]
    assert (window.onset_s, window.offset_s) == (12.0, 17.0)
    cue = ev[ev.kind == "cue"].iloc[0]
    assert cue.onset_s == 22.0 and cue.role == "cue1"


def test_spiracle_frames(opto):
    frames, truth, report = opto.csv(2, "_spiracle_frames.csv"), opto.truth, opto.report(2)["spiracle"]
    np.testing.assert_array_equal(frames["occluded"].astype(bool), truth["occluded"])              # covered frames found, no others
    np.testing.assert_allclose(frames["normalized_intensity"], truth["ratio"], rtol=1e-6)
    ok = ~truth["occluded"]
    low, high = np.percentile(truth["ratio"][ok], [1, 99])
    assert report["zero_level"] == pytest.approx(low) and report["one_level"] == pytest.approx(high) and report["n_occluded"] == truth["occluded"].sum()
    np.testing.assert_allclose(frames["rescaled_intensity"][ok], (truth["ratio"][ok] - low) / (high - low), atol=1e-6)
    assert frames["rescaled_intensity"][~ok].isna().all()


def test_combined_table_matches_the_truth(opto):
    c, truth, report = opto.csv(2, "_combined.csv"), opto.truth, opto.report(2)
    assert report["warnings"] == [] and report["grid_hz"] == 1000
    np.testing.assert_allclose(c["time_s"], np.arange(30000) / 1000, atol=1e-9)
    at = lambda key: np.interp(c["time_s"], truth["time"], truth[key])
    low, high = report["spiracle"]["zero_level"], report["spiracle"]["one_level"]
    seen = c["rescaled_intensity"].notna()
    frames = truth["frame_times"]
    assert c["time_s"][seen].min() == pytest.approx(np.ceil(frames[0] * 1000) / 1000) and c["time_s"][seen].max() == pytest.approx(np.floor(frames[-1] * 1000) / 1000)
    assert np.abs(c["rescaled_intensity"][seen] - ((0.2 + 0.6 * at("aperture")[seen]) - low) / (high - low)).max() < 0.01
    seen = c["wingbeat_amplitude"].notna()
    assert c["time_s"][seen].min() == pytest.approx(0.05) and np.abs(c["wingbeat_amplitude"][seen] - at("amplitude")[seen]).max() < 0.002
    assert np.abs(c["wingbeat_frequency"] - at("frequency")).max() < 0.2                           # Hz; ends included
    np.testing.assert_allclose(c["wba_v"], (c["wba_left_v"] + c["wba_right_v"]) / 2)
    assert np.abs(c["wba_v"] - (8 + 4 * (at("amplitude") - 4.6))).max() < 0.01                      # steering cancels in the mean
    phi, n = c["wingbeat_amplitude"][seen], c["wingbeat_frequency"][seen]
    np.testing.assert_allclose(c["inferred_flight_power"][seen], (1.44e-7 * (phi / 2) ** 3 * n ** 3 + 10.5 * (phi / 2) ** -0.5) * 10 / 3, rtol=1e-6)
    ev = opto.csv(1, "_events.csv")
    lit = np.zeros(len(c), dtype=bool)
    for e in ev[(ev.kind == "opto") & ~ev.sham].itertuples():
        lit |= (c["time_s"] >= e.onset_s) & (c["time_s"] < e.offset_s)
    np.testing.assert_array_equal(c["opto_on"].astype(bool), lit)


def test_epochs_around_events(opto):
    e, m, ev = opto.csv(3, "_epochs.csv"), opto.csv(3, "_epoch_metrics.csv"), opto.csv(1, "_events.csv")
    assert opto.report(3)["epochs"] == {"cue": 1, "opto": 3}
    for event in ev.itertuples():
        ep = e[e.event_id == event.event_id]
        pre, post = (5, 5) if event.kind == "opto" else (5, 15)
        assert ep["t_rel_s"].min() == pytest.approx(-pre) and ep["t_rel_s"].max() == pytest.approx(min(event.offset_s + post, 30) - event.onset_s - 0.001)
        np.testing.assert_allclose(ep["time_s"] - ep["t_rel_s"], event.onset_s, atol=1e-9)
        base = ep[(ep.t_rel_s >= -2) & (ep.t_rel_s < 0)]
        assert base["delta_wbf"].mean() == pytest.approx(0, abs=1e-6) and base["wba_pct"].mean() == pytest.approx(100, abs=1e-6)
        assert (ep["label"] == event.role).all()
    window = ev[ev.source == "window"].iloc[0]
    name = f"opto{window.event_id}"
    ep = e[e.epoch_id == name]
    for signal in ("rescaled_intensity", "wingbeat_amplitude", "wingbeat_frequency", "inferred_flight_power", "wba_v"):
        base, during = ep[(ep.t_rel_s >= -2) & (ep.t_rel_s < 0)][signal].mean(), ep[(ep.t_rel_s >= 0) & (ep.t_rel_s < 5)][signal].mean()
        assert metric(m, name, signal, "baseline_mean") == pytest.approx(base) and metric(m, name, signal, "stim_mean") == pytest.approx(during)
        assert metric(m, name, signal, "response") == pytest.approx(during - base) and during < base        # the light closes and slows
    sham = f"opto{ev[ev.sham].event_id.iat[0]}"
    assert np.isnan(metric(m, sham, "wingbeat_frequency", "stim_mean")) and np.isfinite(metric(m, sham, "wingbeat_frequency", "baseline_mean"))


def test_nothing_reruns_until_something_changes(opto):
    assert opto.run().iloc[0].tolist() == [opto.base, "up to date", "up to date", "up to date"]
    opto.config["epochs"] = {"opto": {"pre_s": 3, "post_s": 5, "baseline_s": [-2, 0]}}            # a step-3 setting
    assert opto.run().iloc[0].tolist() == [opto.base, "up to date", "up to date", "ok"]
    assert opto.csv(3, "_epochs.csv").query("kind == 'opto'")["t_rel_s"].min() == pytest.approx(-3)
    table = steps.table_path(opto.cfg, opto.base, "wings")
    table.write_text(table.read_text())                                                           # an input file was replaced
    assert opto.run().iloc[0].tolist() == [opto.base, "up to date", "ok", "ok"]
    opto.config["ttl"] = {"threshold_v": 2.0}                                                     # a step-1 setting: everything after it follows
    assert opto.run().iloc[0].tolist() == [opto.base, "ok", "ok", "ok"]
    assert opto.run(force=True).iloc[0].tolist() == [opto.base, "ok", "ok", "ok"]
    del opto.config["epochs"], opto.config["ttl"]
    opto.run()


def test_manifest_keeps_what_you_typed_and_overrides_one_session(opto):
    path = opto.cfg.out_dir + "/0_manifest.csv"
    m = pd.read_csv(path, dtype=str, keep_default_na=False)
    m["spiracle.occlusion.enabled"], m["my_note"] = "false", "kept"
    m.to_csv(path, index=False)
    assert opto.run().iloc[0].tolist() == [opto.base, "up to date", "ok", "ok"]                   # only what the setting touches
    assert opto.report(2)["spiracle"]["n_occluded"] == 0
    again = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert again["my_note"].tolist() == ["kept"] and again["spiracle.occlusion.enabled"].tolist() == ["false"]
    again["include"], again["exclude_reason"] = "False", "fly stopped"
    again.drop(columns="spiracle.occlusion.enabled").to_csv(path, index=False)
    assert len(opto.run()) == 0                                                                   # excluded sessions are not processed
    kept = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert kept["include"].tolist() == ["False"] and kept["exclude_reason"].tolist() == ["fly stopped"]
    kept["include"] = "True"
    kept.to_csv(path, index=False)
    opto.run()
    assert opto.report(2)["spiracle"]["n_occluded"] > 0


def test_a_table_that_does_not_cover_all_frames(opto):
    table = steps.table_path(opto.cfg, opto.base, "spiracle")
    full = pd.read_excel(table)
    try:
        full.iloc[:-7].to_excel(table, index=False)                                               # the last 7 frames were not measured
        with pytest.raises(ValueError, match="rows in the spiracle table but .* saved frames"):
            opto.run()
        assert "ERROR" in opto.run(strict=False)["signals"].iat[0]                                # without strict: reported, not raised
        opto.config["spiracle"] = {"covers": "first"}
        status = opto.run()
        assert status["signals"].iat[0] == "ok, 1 warning(s)"
        frames = opto.csv(2, "_spiracle_frames.csv")
        np.testing.assert_allclose(frames["time_s"], opto.truth["frame_times"][:-7], atol=1e-9)
        full.iloc[7:].to_excel(table, index=False)                                                # or the first 7 were dropped
        opto.config["spiracle"] = {"covers": "last"}
        opto.run()
        np.testing.assert_allclose(opto.csv(2, "_spiracle_frames.csv")["time_s"], opto.truth["frame_times"][7:], atol=1e-9)
    finally:
        full.to_excel(table, index=False)
        opto.config.pop("spiracle", None)
        opto.run()


# ================================================================== oscillating visual stimulus
@pytest.fixture(scope="module")
def oscillation(make_run):
    return make_run(dict(windows=(), visual="closed_X_open_Y", trial_length=62.0, phantom_window=(20.0, 60.0), delays=(2.0, 1.0, 0.5), seed=3))


def test_stimulus_phase_is_measured(oscillation):
    visual = oscillation.report(1)["events"]["visual"]
    block = visual["blocks"][0]
    assert visual["period_s"] == 20 and block["source"] == "measured" and block["fit"] > 0.99
    assert block["zero_s"] == pytest.approx(oscillation.truth["zero_s"], abs=0.005)               # within 5 ms: one-frame steps
    cycles = oscillation.csv(1, "_events.csv").query("kind == 'visual_cycle'")
    np.testing.assert_allclose(cycles["onset_s"], block["zero_s"] + 20 * np.arange(3), atol=1e-6)
    np.testing.assert_allclose(cycles["offset_s"] - cycles["onset_s"], 20)
    combined = oscillation.csv(2, "_combined.csv")
    expected = np.sin(2 * np.pi * (combined["time_s"] - block["zero_s"]) / 20)
    np.testing.assert_allclose(combined["stimulus_sine"], expected, atol=1e-6)
    assert combined["stimulus_velocity"].abs().max() == pytest.approx(20, abs=2.5)


def test_cycles_and_delays(oscillation):
    e, m = oscillation.csv(3, "_epochs.csv"), oscillation.csv(3, "_epoch_metrics.csv")
    cycles = e[e.kind == "cycle"]
    assert cycles["epoch_id"].unique().tolist() == ["cycle1", "cycle2"]          # the first period has no spiracle data: not analysed
    assert cycles["t_rel_s"].min() == 0 and cycles["t_rel_s"].max() == pytest.approx(19.999) and len(cycles) == 40000
    trial = m[m.epoch_id == "trial"].pivot(index="signal", columns="metric", values="value")
    for signal, delay in (("rescaled_intensity", 2.0), ("wingbeat_amplitude", 1.0), ("wba_v", 1.0), ("wingbeat_frequency", 0.5)):
        row = trial.loc[signal]
        assert row["delay_s"] == pytest.approx(delay, abs=0.01), signal                            # 10 ms
        assert row["xcorr_delay_s"] == pytest.approx(delay, abs=0.01)
        assert row["var_explained"] > 0.98 and row["tracking"] == 1 and row["n"] == 2 and row["n_with_phase"] == 2
        # 10-90 % of a sine with a 20 s period takes 5.903 s; channel noise moves the 10 and 90 % levels a little
        assert row["rise_time_10_90_s"] == pytest.approx(5.903, abs=0.08) and row["fall_time_90_10_s"] == pytest.approx(5.903, abs=0.08)
        assert row["dt_rise_50_s"] == pytest.approx(delay, abs=0.02)
    per_cycle = m[(m.kind == "cycle") & (m.signal == "rescaled_intensity")].pivot(index="epoch_id", columns="metric", values="value")
    assert per_cycle["usable"].tolist() == [1, 1] and per_cycle.loc["cycle1", "finite_fraction"] == 1 and 0.98 < per_cycle.loc["cycle2", "finite_fraction"] < 1
    assert np.isnan(per_cycle.loc["cycle2", "xcorr_delay_s"])                    # a few samples missing: no cross-correlation
    assert trial.loc["rescaled_intensity", "xcorr_delay_s"] == per_cycle.loc["cycle1", "xcorr_delay_s"]


def test_first_and_last_cycle_windows(oscillation):
    m, e = oscillation.csv(3, "_epoch_metrics.csv"), oscillation.csv(3, "_epochs.csv")
    first, last = e[e.epoch_id == "cycle1"], e[e.epoch_id == "cycle2"]
    for name, w in {"all_cycles": pd.concat([first, last]), "first_cycle": first, "last_cycle": last}.items():
        assert metric(m, name, "wingbeat_amplitude", "mean") == pytest.approx(w["wingbeat_amplitude"].mean())
        both = w[["rescaled_intensity", "wingbeat_amplitude"]].dropna()
        assert metric(m, name, "wingbeat_amplitude", "r_vs_spiracle") == pytest.approx(np.corrcoef(both["rescaled_intensity"], both["wingbeat_amplitude"])[0, 1])
        assert metric(m, name, "wingbeat_frequency", "r_vs_stimulus") == pytest.approx(np.corrcoef(w["stimulus_sine"], w["wingbeat_frequency"])[0, 1])
        y = w["rescaled_intensity"].dropna()
        assert metric(m, name, "rescaled_intensity", "top_mean") == pytest.approx(y[y >= np.percentile(y, 90)].mean())
        assert metric(m, name, "rescaled_intensity", "swing") == pytest.approx(y[y >= np.percentile(y, 90)].mean() - y[y <= np.percentile(y, 10)].mean())


def test_cycles_start_where_the_stimulus_does(oscillation):
    """A cycle starts at the measured zero crossing of the stimulus, which is not on a sample of the
    combined table: the cycle is put on its own grid, by interpolation between neighbouring samples."""
    e, c = oscillation.csv(3, "_epochs.csv"), oscillation.csv(2, "_combined.csv")
    onset = oscillation.csv(1, "_events.csv").query("kind == 'visual_cycle'")["onset_s"].to_numpy()
    for name, start in (("cycle1", onset[1]), ("cycle2", onset[2])):
        cycle = e[e.epoch_id == name]
        np.testing.assert_allclose(cycle["t_rel_s"], np.arange(20000) / 1000, atol=1e-9)             # 0 ... 19.999 s, every cycle alike
        np.testing.assert_allclose(cycle["time_s"], start + np.arange(20000) / 1000, atol=1e-6)
        for column in ("wingbeat_frequency", "wingbeat_amplitude", "stimulus_sine"):
            np.testing.assert_allclose(cycle[column], np.interp(cycle["time_s"], c["time_s"], c[column]), rtol=1e-6, atol=1e-6)
        assert abs(cycle["stimulus_sine"].iat[0]) < 1e-6 and cycle["stimulus_sine"].iat[5000] == pytest.approx(1)


def test_cycles_can_be_chosen_by_hand(oscillation):
    oscillation.config["epochs"] = {"cycles": [0, 45]}
    try:
        oscillation.run()
        assert oscillation.csv(3, "_epochs.csv").query("kind == 'cycle'")["epoch_id"].unique().tolist() == ["cycle1", "cycle2"]
        m = oscillation.csv(3, "_epoch_metrics.csv")                               # now the uncovered first period is in
        first = m[(m.epoch_id == "cycle1") & (m.signal == "rescaled_intensity")].set_index("metric")["value"]
        assert first["usable"] == 0 and np.isnan(first["phi_rad"])
        assert metric(m, "cycle1", "wingbeat_frequency", "delay_s") == pytest.approx(0.5, abs=0.01)
    finally:
        del oscillation.config["epochs"]
        oscillation.run()


def test_modelled_stimulus_phase(oscillation):
    cfg = load_config({**oscillation.config, "visual": {"reference": "model", "model_zero_s": 0.25}})
    events, report = sync.events(Session.load(oscillation.truth["mat"]), cfg)
    assert report["visual"]["blocks"][0]["source"] == "model" and report["visual"]["blocks"][0]["zero_s"] == 0.25
    np.testing.assert_allclose(events.query("kind == 'visual_cycle'")["onset_s"], [0.25, 20.25, 40.25])


# ================================================================== other ways of recording
def test_internal_frame_clock(make_run):
    run = make_run(dict(phantom="fixed_fps", phantom_fps=400.0, windows=((12.0, 17.0),), **SHORT))
    frames, block = run.csv(1, "_frames_phantom.csv"), run.report(1)["phantom"]["blocks"][0]
    np.testing.assert_allclose(frames["time_s"], run.truth["frame_times"], atol=1e-9)             # counted back from the trigger
    assert (frames["clock"] == "fixed_fps").all() and block["timing_uncertainty_ms"] == pytest.approx(2.5) and block["post_trigger_frames"] == 10
    assert run.report(1)["phantom"]["clock"] == "fixed_fps" and run.report(1)["warnings"] == []
    c = run.csv(2, "_combined.csv")
    assert c["rescaled_intensity"].notna().sum() > 19000


def test_regular_external_frame_clock(make_run):
    run = make_run(dict(phantom="fsync", phantom_fps=500.0, windows=((12.0, 17.0),), **SHORT))
    frames, block = run.csv(1, "_frames_phantom.csv"), run.report(1)["phantom"]["blocks"][0]
    np.testing.assert_allclose(frames["time_s"], run.truth["frame_times"], atol=1e-9)
    assert "wb_phase_deg" not in frames and block["wingbeat_phase"]["locked"] is False            # 500 Hz is not once per wingbeat
    assert block["median_interval_ms"] == pytest.approx(2.0) and run.report(1)["warnings"] == []


def test_no_cameras_at_all(make_run):
    run = make_run(dict(phantom=None, basler=False, windows=((8.0, 12.0),), trial_length=20.0), run_steps=(0, 1, 2, 3, 4))
    assert not run.path(1, "_frames_phantom.csv").exists() and not run.path(1, "_frames_basler.csv").exists()
    c = run.csv(2, "_combined.csv")
    assert {"wingbeat_frequency", "wba_v", "opto_on"} <= set(c.columns) and not {"rescaled_intensity", "wingbeat_amplitude", "inferred_flight_power"} & set(c.columns)
    assert run.report(2)["warnings"] == [] and run.status.iloc[0].tolist() == [run.base, "ok", "ok", "ok"]
    traces = pd.read_csv(next((run.folder / "out/4_summary").glob("*/opto_4000ms_5V/traces.csv")))
    assert {"delta_wbf_mean", "wba_pct_mean", "wingbeat_frequency_mean"} <= set(traces.columns) and "rescaled_intensity_mean" not in traces


def test_cameras_without_tables(make_run):
    run = make_run(dict(tables=False, windows=((8.0, 12.0),), trial_length=20.0, phantom_window=(4.0, 16.0)))
    assert run.status["signals"].iat[0] == "ok, 2 warning(s)"
    assert any("no spiracle table" in w for w in run.report(2)["warnings"]) and any("no wing table" in w for w in run.report(2)["warnings"])
    assert "rescaled_intensity" not in run.csv(2, "_combined.csv") and len(run.csv(1, "_frames_phantom.csv")) == len(run.truth["frame_times"])
    row = pd.read_csv(run.cfg.out_dir + "/0_manifest.csv").iloc[0]
    assert not row["spiracle_table"] and not row["wing_table"]


def test_several_blocks(make_run):
    run = make_run(dict(blocks=2, trial_length=15.0, windows=((10.0, 13.0),), randomized=(1000,), phantom_window=(3.0, 12.0)))
    ev = run.csv(1, "_events.csv")
    assert ev["block"].tolist() == [1, 1, 2, 2] and ev["onset_s"].tolist() == [7.5, 10.0, 22.5, 25.0]     # one clock: block 2 starts at 15 s
    assert ev["source"].tolist() == ["randomized", "window"] * 2 and (ev["role"] == "stimulus").all()
    np.testing.assert_allclose(ev["led_onset_s"], ev["onset_s"], atol=2e-4)
    assert (run.csv(1, "_frames_phantom.csv")["block"] == 1).all()
    np.testing.assert_allclose(run.csv(1, "_frames_phantom.csv")["time_s"], run.truth["frame_times"], atol=1e-9)
    basler, report = run.csv(1, "_frames_basler.csv"), run.report(1)["basler"]
    assert report["status"] == "approximate" and any("between or after the blocks" in w for w in report["warnings"])
    first = basler[basler.block == 1]
    np.testing.assert_allclose(first["time_s"], run.truth["video_times"][:len(first)], atol=1e-9)         # block 1 is exact
    c = run.csv(2, "_combined.csv")
    assert c["block"].unique().tolist() == [1, 2] and c["time_s"].iat[-1] == pytest.approx(29.999) and len(c) == 30000
    assert c[c.block == 2]["rescaled_intensity"].isna().all()                                             # the Phantom recorded block 1 only
    assert run.report(3)["epochs"] == {"opto": 4}


def test_phantom_recording_in_every_block(make_run):
    run = make_run(dict(blocks=2, phantom_blocks=(1, 2), trial_length=15.0, windows=((6.0, 9.0),), phantom_window=(3.0, 12.0)), run_steps=(0, 1, 2, 3, 4))
    names = sorted(f.name for f in (run.folder / "data").glob("*PhantomCamera*"))
    assert [n.split("_PhantomCamera")[1] for n in names] == ["_block1.xlsx", "_block2.xlsx"]              # one table per recording
    frames, report = run.csv(1, "_frames_phantom.csv"), run.report(1)
    assert report["warnings"] == [w for w in report["warnings"] if "between or after the blocks" in w]    # only the Basler note
    assert [b["block"] for b in report["phantom"]["blocks"]] == [1, 2]
    for block, times in run.truth["frame_times_by_block"].items():
        mine = frames[frames.block == block]
        np.testing.assert_allclose(mine["time_s"], times, atol=1e-9)
        assert mine["frame"].tolist() == list(range(1, len(times) + 1))                                   # frames are numbered per recording
    assert frames[frames.block == 2]["time_s"].min() > 15
    spiracle = run.csv(2, "_spiracle_frames.csv")
    np.testing.assert_array_equal(spiracle["occluded"].astype(bool), run.truth["occluded"])
    np.testing.assert_allclose(spiracle["normalized_intensity"], run.truth["ratio"], rtol=1e-6)
    assert set(run.report(2)["spiracle"]) == {"block 1", "block 2"}                                       # each recording is rescaled on its own
    c = run.csv(2, "_combined.csv")
    assert c[c.block == 1]["rescaled_intensity"].notna().sum() > 9000 and c[c.block == 2]["rescaled_intensity"].notna().sum() > 9000
    e = run.csv(3, "_epochs.csv")
    assert e.groupby("epoch_id")["block"].first().to_dict() == {"opto1": 1, "opto2": 2} and e.groupby("epoch_id")["rescaled_intensity"].count().min() > 8000
    traces = pd.read_csv(next((run.folder / "out/4_summary").glob("*/opto_3000ms_5V/traces.csv")))
    covered = traces["t_rel_s"].between(-3.4, 6.0)                                                        # the Phantom ran from 2.6 to 12 s of each block
    assert (traces["rescaled_intensity_n"][covered] == 1).all() and (traces["wingbeat_frequency_n"] == 1).all()   # two events, one trial, one fly
    assert bool(pd.read_csv(run.cfg.out_dir + "/0_manifest.csv")["spiracle_table"].iat[0])


# ================================================================== the closing reference pulse
@pytest.fixture(scope="module")
def reference(make_run):
    """A light pulse that ends with the Phantom recording: the closed-spiracle reference."""
    return make_run(dict(windows=((10.0, 13.0), (23.0, 25.0)), seed=5, **SHORT), run_steps=(0, 1, 2, 3, 4))


def test_reference_pulse_is_recognised(reference):
    ev = reference.csv(1, "_events.csv")
    assert ev["role"].tolist() == ["stimulus", "reference"] and ev["onset_s"].tolist() == [10.0, 23.0]
    e = reference.csv(3, "_epochs.csv")
    assert e.groupby("epoch_id")["label"].first().to_dict() == {"opto1": "stimulus", "opto2": "reference"}
    folders = sorted(p.name for p in (reference.folder / "out/4_summary").glob("*/opto_*"))
    assert folders == ["opto_3000ms_5V"]                                          # the reference is not summarised as a response
    report = reference.report(2)["spiracle"]
    assert report["zero_from"] == "percentile 1" and report["reference_pulse_median"] is not None and abs(report["reference_pulse_on_scale"]) < 0.1


def test_reference_pulse_can_set_zero(reference):
    reference.config["spiracle"] = {"rescale": {"zero": "reference"}}
    reference.config["events"] = {"reference": "none"}
    try:
        reference.run()                                                           # told not to look for one: an ordinary stimulus
        assert reference.csv(1, "_events.csv")["role"].tolist() == ["stimulus", "stimulus"]
        assert reference.report(2)["spiracle"]["zero_from"] == "percentile 1"
        reference.config["events"] = {"reference": {"source": "window", "index": -1}}      # picked by hand instead of by the rule
        reference.run()
        assert reference.csv(1, "_events.csv")["role"].tolist() == ["stimulus", "reference"]
        report, frames = reference.report(2)["spiracle"], reference.csv(2, "_spiracle_frames.csv")
        closed = frames[(frames.time_s >= 24.0) & (frames.time_s <= 25.0) & (frames.occluded == 0)]
        assert report["zero_from"] == "reference pulse" and report["zero_level"] == pytest.approx(closed["normalized_intensity"].median())
        assert closed["rescaled_intensity"].median() == pytest.approx(0, abs=1e-9) and report["reference_pulse_on_scale"] == pytest.approx(0, abs=1e-9)
    finally:
        del reference.config["spiracle"], reference.config["events"]
        reference.run()


# ================================================================== saved-frame count
def test_frame_count_cross_checks(make_run):
    run = make_run(dict(windows=((12.0, 17.0),), **SHORT), run_steps=())
    sess, cfg, truth = Session.load(run.truth["mat"]), run.cfg, run.truth["frame_times"]
    frames, report = sync.phantom_frames(sess, cfg)
    assert len(frames) == len(truth) and report["warnings"] == []
    sess.phantom["file_count"] = float("nan")                                     # no count stored: estimated from the gate
    frames, report = sync.phantom_frames(sess, cfg)
    np.testing.assert_allclose(frames["time_s"], truth, atol=1e-9)
    assert report["blocks"][0]["n_frames_source"] == "Recording gate (estimate)" and "estimated from the Recording gate" in report["warnings"][0]
    frames, report = sync.phantom_frames(sess, cfg, n_frames=len(truth) - 3)      # a wrong count is end-anchored, and flagged
    np.testing.assert_allclose(frames["time_s"], truth[3:], atol=1e-9)
    assert "but the Recording gate holds" in report["warnings"][0]
    with pytest.raises(ValueError, match="clock edges before the end of the recording"):
        sync.phantom_frames(sess, cfg, n_frames=10 ** 6)
    frames, _ = sync.phantom_frames(sess, load_config({**run.config, "phantom": {"n_frames": len(truth) - 1}}))
    assert len(frames) == len(truth) - 1
    assert sync.phantom_frames(sess, load_config({**run.config, "phantom": {"clock": "none"}}))[0] is None


def test_led_monitor_disagreement_is_reported(make_run):
    run = make_run(dict(windows=((8.0, 12.0),), trial_length=20.0, phantom=None, basler=False), run_steps=())
    sess, cfg = Session.load(run.truth["mat"]), run.cfg
    led = sess.rows.index("LED_driver")
    assert sync.events(sess, cfg)[1]["warnings"] == []
    sess.data[led, 150000:151000] = 5.0                                           # light the table does not know about
    assert "outside stimTable: 15.000-15.100 s" in sync.events(sess, cfg)[1]["warnings"][0]
    sess.data[led, 150000:151000] = 0.0
    sess.data[led, 80000:80200] = 0.0                                             # the light came on 20 ms late
    assert "differs from stimTable by 20.0 ms" in sync.events(sess, cfg)[1]["warnings"][0]
    sess.data[led] = 0.0
    assert "no light on the LED monitor" in sync.events(sess, cfg)[1]["warnings"][0]


# ================================================================== wingbeats counted from the Hutchen signals
@pytest.fixture(scope="module")
def stop(make_run):
    """The fly stops flying from 14 to 16.5 s; the analyzer reads 1.3 % high and 0.1 s late."""
    return make_run(dict(windows=((12.0, 17.0),), stops=((14.0, 16.5),), analyzer_gain=1.013, analyzer_lag_s=0.1, seed=2, **SHORT))


def test_wingbeats_are_listed(stop):
    beats, truth = stop.csv(1, "_wingbeats.csv"), stop.truth
    assert beats.columns.tolist() == ["beat", "time_s", "block", "period_s", "frequency_hz", "amplitude_left_v", "amplitude_right_v", "regular", "flying"]
    real = beats[beats.flying == 1]["time_s"].to_numpy()
    true = truth["beat_times"]
    true = true[(true > real[0] - 1e-3) & (true < real[-1] + 1e-3)]
    np.testing.assert_allclose(real, true, atol=5e-4)                              # the same beats, each within 0.5 ms
    assert np.median(np.abs(real - true)) < 2e-5                                   # (the largest error is the first beat after the stop)
    block = stop.report(1)["wingbeats"]["blocks"][0]
    assert block["n_stops"] == 1 and block["stops"][0] == pytest.approx([14.0, 16.5], abs=0.03)
    assert block["share_flying"] == pytest.approx(1 - 2.5 / 30, abs=0.003) and block["wingbeats"] == len(real)
    assert block["analyzer"]["analyzer_over_count"] == pytest.approx(1.013, abs=1e-3) and 50 <= block["analyzer"]["analyzer_lag_ms"] <= 130
    clock = stop.report(1)["phantom"]["blocks"][0]["clock_vs_wingbeats"]            # the frame clock ran once per wingbeat
    assert clock["wingbeats_without_pulse"] == 0 and clock["wingbeats_with_several_pulses"] == 0
    assert clock["pulses_per_wingbeat"] == pytest.approx(1, abs=1e-3) and stop.report(1)["warnings"] == []


def test_frequency_comes_from_the_counted_wingbeats(stop):
    c, truth = stop.csv(2, "_combined.csv"), stop.truth
    report = stop.report(2)
    assert report["wingbeat_frequency_from"] == "hutchen" and report["share_flying"] == pytest.approx(1 - 2.5 / 30, abs=0.003)
    assert any("not flying for 8." in w for w in report["warnings"])
    true = np.interp(c["time_s"], truth["time"], np.nan_to_num(truth["frequency"]))
    flight = (c.time_s < 13.9) | (c.time_s > 16.6)
    np.testing.assert_array_equal(c["wingbeat_frequency"], c["wbf_hutchen"])
    assert np.abs(c["wingbeat_frequency"] - true)[flight].max() < 0.3              # Hz, against the true frequency
    quiet = (c.time_s > 14.03) & (c.time_s < 16.47)
    assert c["wingbeat_frequency"][quiet].isna().all() and (c["flying"][quiet] == 0).all() and (c["flying"][flight] == 1).all()
    assert c["inferred_flight_power"][quiet].isna().all()                          # no frequency, no power
    assert c["wbf_analyzer"].notna().all() and (c["wbf_analyzer"] / c["wbf_hutchen"])[(c.time_s > 5) & (c.time_s < 11)].mean() == pytest.approx(1.013, abs=2e-3)
    assert c["wba_v"][quiet].notna().all()                                         # the flag only marks, unless asked to blank
    # the frame clock is silent while the wings are: no frames, and no aperture drawn across the hole
    frames = stop.csv(1, "_frames_phantom.csv")
    assert not frames["time_s"].between(14.05, 16.45).any() and c["rescaled_intensity"][quiet].isna().all()


def test_too_little_flight_can_leave_an_epoch_out(stop):
    report = stop.report(3)
    assert report["share_flying"]["opto1"] == pytest.approx(1 - 2.5 / 15, abs=0.01) and report["left_out"] == []      # 15 s epoch, 2.5 s stop
    assert "flying" in stop.csv(3, "_epochs.csv")
    stop.config["epochs"] = {"min_flying": 0.9}
    stop.config["signals"] = {"blank_not_flying": True}
    try:
        status = stop.run()
        assert status.iloc[0].tolist() == [stop.base, "ok", "ok, 1 warning(s)", "ok, 2 warning(s)"]
        report = stop.report(3)
        assert report["left_out"] == [{"epoch_id": "opto1", "share_flying": pytest.approx(1 - 2.5 / 15, abs=0.01)}] and report["epochs"] == {}
        assert any("1 epoch(s) left out" in w for w in report["warnings"])
        c = stop.csv(2, "_combined.csv")
        quiet = (c.time_s > 14.03) & (c.time_s < 16.47)
        assert c["wba_v"][quiet].isna().all() and c["wingbeat_amplitude"][quiet].isna().all() and c["wba_v"][~quiet & (c.time_s < 13.9)].notna().all()
    finally:
        del stop.config["epochs"], stop.config["signals"]
        stop.run()


def test_the_analyzer_can_still_be_the_source(stop):
    stop.config["signals"] = {"wbf_source": "analyzer"}
    try:
        assert stop.run().iloc[0].tolist()[:3] == [stop.base, "ok", "ok, 1 warning(s)"]        # step 1 lists signals among its settings
        c = stop.csv(2, "_combined.csv")
        np.testing.assert_array_equal(c["wingbeat_frequency"], c["wbf_analyzer"])
        assert c["wingbeat_frequency"].notna().all() and stop.report(2)["wingbeat_frequency_from"] == "analyzer"
        assert "wbf_hutchen" in c and (c["flying"] == 0).any()                                   # the count and the flag are still there
        stop.config["channels"] = {"hutchen": []}                                                  # a recording without Hutchen channels
        stop.run()
        c = stop.csv(2, "_combined.csv")
        assert "wbf_hutchen" not in c and "flying" not in c and not stop.path(1, "_wingbeats.csv").exists()
        stop.config["signals"] = {"wbf_source": "hutchen"}
        with pytest.raises(ValueError, match="no wingbeats were counted"):
            stop.run()
    finally:
        stop.config.pop("signals", None), stop.config.pop("channels", None)
        stop.run()

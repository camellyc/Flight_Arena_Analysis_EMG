"""Small pieces, one at a time."""
import numpy as np
import pandas as pd
import pytest

from flightarena import demo, load_config, signals, stats, streams, sync, ttl
from flightarena.__main__ import parse_steps
from flightarena.config import with_overrides
from flightarena.session import Session, read_mat

BASE = {"data_dir": "d", "out_dir": "o"}


# ---- settings --------------------------------------------------------------------------------
def test_defaults_and_overrides():
    cfg = load_config({**BASE, "signals": {"grid_hz": 500}})
    assert cfg.signals.grid_hz == 500 and cfg.signals.smooth_ms == 5          # the rest keeps its default
    assert cfg.tables_dir == cfg.data_dir
    assert cfg.spiracle.occlusion.rel_thresh == 0.075 and cfg.ttl.threshold_v == 1.5


def test_a_misspelled_setting_is_an_error():
    with pytest.raises(KeyError, match="Did you mean 'grid_hz'"):
        load_config({**BASE, "signals": {"grid_hx": 500}})
    with pytest.raises(ValueError, match="data_dir"):
        load_config({"out_dir": "o"})


def test_free_form_sections_take_new_keys():
    cfg = load_config({**BASE, "epochs": {"windows": {"flight": [10, 70]}}, "visual": {"period_s": {9: 2.5}}})
    assert cfg.epochs.windows["flight"] == [10, 70] and cfg.visual.period_s[9] == 2.5 and cfg.visual.period_s[5] == 20


def test_folders_are_relative_to_the_config_file(tmp_path):
    (tmp_path / "cfg").mkdir()
    (tmp_path / "cfg" / "c.yaml").write_text("data_dir: ../raw\nout_dir: results\n")
    cfg = load_config(tmp_path / "cfg" / "c.yaml")
    assert cfg.data_dir == str((tmp_path / "raw").resolve()) and cfg.out_dir == str((tmp_path / "cfg" / "results").resolve())


def test_manifest_columns_override_settings_per_session():
    cfg = load_config(BASE)
    row = {"base": "x", "genotype": "g", "spiracle.occlusion.rel_thresh": "0.2", "phantom.n_frames": "", "epochs.windows.flight": "[10, 70]"}
    out = with_overrides(cfg, row)
    assert out.spiracle.occlusion.rel_thresh == 0.2 and out.phantom.n_frames == "auto" and out.epochs.windows["flight"] == [10, 70]
    assert cfg.spiracle.occlusion.rel_thresh == 0.075                          # the shared settings are untouched
    with pytest.raises(KeyError, match="does not name a setting"):
        with_overrides(cfg, {"spiracle.occlusion.threshold": "0.2"})


def test_step_ranges():
    assert parse_steps("0-4") == (0, 1, 2, 3, 4) and parse_steps("1,3") == (1, 3) and parse_steps("2") == (2,)


# ---- TTL -------------------------------------------------------------------------------------
def test_pulse_trains_merge_short_gaps():
    x = np.zeros(1000)
    for start in (100, 130, 160, 500):                 # three pulses 20 samples apart, then one alone
        x[start:start + 10] = 5
    on, off = ttl.pulse_trains(x, 1.5, max_gap=25)
    assert list(on) == [100, 500] and list(off) == [170, 510]
    on, off = ttl.pulse_trains(x, 1.5, max_gap=5)
    assert len(on) == 4


def test_debounce_never_thins_a_fast_clock():
    edges = np.arange(0, 10000, 10)                    # 1 kHz clock at 10 kHz sampling
    assert ttl.clock_debounce(edges, 10000, 2.0) == 5  # 2 ms would drop every second edge
    assert ttl.clock_debounce(np.arange(0, 10000, 100), 10000, 2.0) == 20
    x = np.zeros(10000)
    x[edges] = 5
    assert len(ttl.rising_edges(x, 1.5, ttl.clock_debounce(edges, 10000, 2.0))) == len(edges)


def test_falling_edges():
    x = np.array([5, 5, 0, 0, 5, 0, 5.0])
    assert list(ttl.falling_edges(x)) == [2, 5] and list(ttl.rising_edges(x)) == [0, 4, 6]


# ---- signals ---------------------------------------------------------------------------------
def test_interpolation_leaves_long_holes_empty():
    t = np.array([0.0, 0.1, 0.2, 1.2, 1.3])
    y = np.array([0.0, 1.0, 2.0, 12.0, 13.0])
    tq = np.array([-0.1, 0.05, 0.2, 0.7, 1.2, 1.25, 1.4])
    filled = signals.interp_irregular(t, y, tq)
    assert np.isnan(filled[[0, -1]]).all() and filled[3] == pytest.approx(7.0)                 # nothing outside the samples
    held = signals.interp_irregular(t, y, tq, max_gap_s=0.5)
    assert np.isnan(held[3]) and held[2] == 2.0 and held[4] == 12.0 and held[5] == pytest.approx(12.5)
    for few in ([], [0.5]):                                              # nothing to interpolate between
        assert np.isnan(signals.interp_irregular(few, few, tq)).all()


def test_moving_average_does_not_dip_at_the_ends():
    out = signals.moving_average(np.full(200, 3.0), 50)
    np.testing.assert_allclose(out, 3.0)
    assert signals.moving_average(np.arange(5.0), 1).tolist() == [0, 1, 2, 3, 4]


def test_arena_velocity_from_the_wrapping_staircase():
    fs, period = 10000, 20.0
    t = np.arange(int(40 * fs)) / fs
    velocity = 20 * np.sin(2 * np.pi * t / period)                       # frames per second
    y = 10 * (np.floor(np.cumsum(velocity) / fs) % 8) / 8                # what the controller outputs
    v = sync.arena_y_velocity(y, fs, n_frames=8, win_s=0.5)
    inner = slice(int(0.5 * fs), -int(0.5 * fs))
    assert np.isnan(v[:10]).all() and np.isnan(v[-10:]).all()            # no estimate at the very ends
    assert np.max(np.abs(v[inner] - velocity[inner])) < 2.5              # one frame over half a second = 2 frames/s
    assert np.corrcoef(v[inner], velocity[inner])[0, 1] > 0.995          # limited by the one-frame steps


# ---- averaging -------------------------------------------------------------------------------
def test_one_n_is_one_fly():
    rows = np.array([[1.0, 10], [3, 30], [5, 50], [100, 1000]])         # fly A: trial 1 (two epochs), trial 2; fly B
    fly, trial = ["A", "A", "A", "B"], ["A1", "A1", "A2", "B1"]
    per_fly, names = stats.unit_means(rows, fly, trial, "fly")
    assert names == ["A", "B"]
    np.testing.assert_allclose(per_fly, [[3.5, 35], [100, 1000]])        # A = mean(mean(1, 3), 5), not mean(1, 3, 5)
    per_trial, names = stats.unit_means(rows, fly, trial, "trial")
    np.testing.assert_allclose(per_trial, [[2, 20], [5, 50], [100, 1000]])
    mean, sem, n = stats.mean_sem(per_fly)
    assert mean[0] == pytest.approx(51.75) and n.tolist() == [2, 2] and sem[0] == pytest.approx(np.std([3.5, 100], ddof=1) / np.sqrt(2))


def test_paired_tests_need_enough_pairs():
    a, b = np.array([1.0, 2, 3, 4]), np.array([2.0, 3.5, 3.9, 6])
    out = stats.paired(a, b, min_pairs=5)
    assert out["n"] == 4 and np.isnan(out["t_p"]) and out["mean_diff"] == pytest.approx(np.mean(b - a))      # difference is b - a
    assert np.isfinite(stats.paired(a, b, min_pairs=4)["t_p"])
    assert stats.stars(0.0005) == "***" and stats.stars(0.03) == "*" and stats.stars(np.nan) == "n.s."


# ---- tables from ImageJ and Benifly ----------------------------------------------------------
def test_spiracle_table_from_xlsx_and_csv(tmp_path):
    cfg = load_config(BASE)
    table = pd.DataFrame({"slice": [1, 2, 3], "roi": [500.0, 510, 520], "slice2": [1, 2, 3], "ref": [1000.0, 1000, 1040], "ratio": [0.5, 0.51, 0.5]})
    table.to_excel(tmp_path / "t.xlsx", index=False)
    notes = pd.concat([table, pd.DataFrame({"slice": ["note"], "roi": [None], "slice2": [None], "ref": [None], "ratio": [None]}),
                       pd.DataFrame({"slice": [9], "roi": [1.0], "slice2": [9], "ref": [1.0], "ratio": [1.0]})])
    notes.to_excel(tmp_path / "notes.xlsx", index=False)                 # reading stops at the first empty ratio
    table.to_csv(tmp_path / "t.csv", index=False)
    for name in ("t.xlsx", "notes.xlsx", "t.csv"):
        got = streams.read_spiracle_table(tmp_path / name, cfg)
        assert got.columns.tolist() == ["raw_roi", "raw_ref", "normalized_intensity"] and len(got) == 3, name
        np.testing.assert_allclose(got["normalized_intensity"], [0.5, 0.51, 0.5])
    no_ratio = load_config({**BASE, "spiracle": {"columns": {"roi": "B", "ref": "D", "ratio": None}}})
    np.testing.assert_allclose(streams.read_spiracle_table(tmp_path / "t.csv", no_ratio)["normalized_intensity"], [0.5, 0.51, 0.5])


def test_wing_table_columns_and_frame_numbering(tmp_path):
    cfg = load_config(BASE)
    frames = pd.DataFrame({"frame": [1, 2, 3], "time_s": [0.05, 0.06, 0.07], "block": 1})
    for first in (0, 1):                                                 # Benifly may count from 0 or from 1
        pd.DataFrame({"Frame": np.arange(first, first + 4), "Head": 0.0, "RightWing": [0.5, 0.6, 0.7, 0.8], "LeftWing": [0.1, 0.2, 0.3, 0.4]}).to_csv(tmp_path / "w.csv", index=False)
        table = streams.read_wing_table(tmp_path / "w.csv", cfg)
        out, report = streams.wing_frames(table, frames, cfg)
        np.testing.assert_allclose(out["wingbeat_amplitude"], np.array([0.6, 0.8, 1.0]) + 3.1416)
        assert report["frame_base"] == first and report["n_rows_without_time"] == 1 and report["n_frames_without_row"] == 0
    pd.DataFrame({"Frame": [1], "Head": [0.0]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="no left/right wing columns"):
        streams.read_wing_table(tmp_path / "bad.csv", cfg)


def test_rescale_to_a_reference_level():
    y = np.linspace(0.2, 0.8, 601)
    scaled, low, high = streams.rescale(y, zero=0.1)
    assert low == 0.1 and high == pytest.approx(np.percentile(y, 99)) and scaled[0] == pytest.approx((0.2 - 0.1) / (high - 0.1))
    valid = y < 0.5                                                      # percentiles come from the valid frames only
    assert streams.rescale(y, valid)[2] == pytest.approx(np.percentile(y[valid], 99))


# ---- the session file ------------------------------------------------------------------------
def test_mat_file_round_trip(tmp_path):
    content = {"params": {"name": "abc", "empty": "", "flag": True, "n": 3.0, "vector": np.array([1.0, 2, 3]), "matrix": np.arange(6.0).reshape(2, 3),
                          "cells": ["one", "two"], "nested": {"mask": np.array([True, False]), "nothing": np.zeros((0, 0))}}}
    demo.write_mat(tmp_path / "m.mat", content)
    p = read_mat(tmp_path / "m.mat")["params"]
    assert p["name"] == "abc" and p["empty"] == "" and p["flag"] is True and p["n"] == 3.0 and p["cells"] == ["one", "two"]
    np.testing.assert_array_equal(p["vector"], [1, 2, 3])
    np.testing.assert_array_equal(p["matrix"], np.arange(6.0).reshape(2, 3))
    assert p["nested"]["mask"].tolist() == [True, False] and p["nested"]["nothing"].size == 0


def test_session_channels_by_name(tmp_path):
    truth = demo.make_session(tmp_path, trial_length=4.0, blocks=2, phantom=None, basler=False, windows=((1.0, 2.0),))
    sess = Session.load(truth["mat"])
    assert sess.fs == 10000 and sess.n_blocks == 2 and sess.n_samples == 80000 and sess.phantom_blocks == []
    assert sess.ch("WBF", 2).shape == (40000,) and sess.block_offset(2) == 4.0
    np.testing.assert_allclose(sess.time[[0, 39999, 40000, -1]], [0, 3.9999, 4.0, 7.9999])       # one clock across blocks
    with pytest.raises(KeyError, match="Recorded: time_s, LED_driver"):
        sess.ch("no_such_channel")
    assert Session.load(truth["mat"], data=False).data is None

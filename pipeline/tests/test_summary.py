"""Step 4: averages across trials and flies, on small synthetic datasets."""
import json

import numpy as np
import pandas as pd
import pytest

from flightarena import stats
from flightarena.__main__ import main
from flightarena.signals import interp_irregular


def group_folder(run):
    return next(p for p in (run.folder / "out/4_summary").iterdir() if p.is_dir() and not p.name.startswith("compare"))


# ================================================================== opto: 3 flies, 2 + 2 + 1 trials
@pytest.fixture(scope="module")
def opto(make_run):
    plan = [(1, 1), (1, 2), (2, 1), (2, 2), (3, 1)]
    sessions = [dict(fly=fly, trial=trial, clock=f"1{fly}{trial}000", seed=10 * fly + trial, gain=1 - 0.2 * fly - 0.05 * trial,
                     trial_length=20.0, phantom_window=(4.0, 16.0), windows=((8.0, 12.0),)) for fly, trial in plan]
    return make_run(*sessions, config={"summary": {"min_pairs": 3}}, run_steps=(0, 1, 2, 3, 4))


def by_hand(run, column, unit):
    """Mean and SEM of the epochs around the stimulus, averaged the long way round."""
    grid, rows, fly, trial = -5 + np.arange(1400) / 100, [], [], []              # 10 ms steps from 5 s before to 5 s after
    manifest = pd.read_csv(run.cfg.out_dir + "/0_manifest.csv")
    for row in manifest.itertuples():
        ep = run.csv(3, "_epochs.csv", row.base).query("kind == 'opto'")
        rows.append(interp_irregular(ep["t_rel_s"], ep[column], grid))
        fly.append(row.fly_id)
        trial.append(row.base)
    frame = pd.DataFrame(rows)
    per_trial = frame.groupby([fly, trial]).mean()
    units = per_trial if unit == "trial" else per_trial.groupby(level=0).mean()
    return grid, units.mean().to_numpy(), (units.std(ddof=1) / np.sqrt(len(units))).to_numpy(), len(units)


@pytest.mark.parametrize("unit", ["fly", "trial"])
def test_traces_average_trials_within_flies(opto, unit):
    opto.config["summary"] = {"min_pairs": 3, "unit": unit}
    opto.run((4,))
    folder = group_folder(opto) / "opto_4000ms_5V"
    traces = pd.read_csv(folder / "traces.csv")
    for column in ("rescaled_intensity", "wingbeat_amplitude", "wingbeat_frequency", "inferred_flight_power", "wba_v", "delta_wbf", "wba_pct"):
        grid, mean, sem, n = by_hand(opto, column, unit)
        np.testing.assert_allclose(traces["t_rel_s"], grid, atol=1e-9)
        np.testing.assert_allclose(traces[f"{column}_mean"], mean, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(traces[f"{column}_sem"], sem, rtol=1e-5, atol=1e-6)
        assert n == {"fly": 3, "trial": 5}[unit]
        covered = traces["t_rel_s"].between(-4.4, 8.0) if column == "rescaled_intensity" else slice(None)    # the Phantom ran from 3.6 to 16 s
        assert (traces[f"{column}_n"][covered] == n).all() and set(traces[f"{column}_n"]) <= {0, n}
    for name in ("traces.svg", "traces.png", "wingbeat.svg", "wingbeat.png", "scalars.csv", "scalars_stats.csv"):
        assert (folder / name).stat().st_size > 0
    assert "<text" in (folder / "traces.svg").read_text()                        # text stays editable in the SVG
    assert json.loads((opto.folder / "out/4_summary/summary.json").read_text())["unit"] == unit


def test_scalars_and_their_test(opto):
    opto.config["summary"] = {"min_pairs": 3}
    opto.run((4,))
    folder = group_folder(opto) / "opto_4000ms_5V"
    scalars, tests = pd.read_csv(folder / "scalars.csv"), pd.read_csv(folder / "scalars_stats.csv")
    assert scalars["unit"].nunique() == 3 and set(scalars.columns) >= {"baseline_mean", "stim_mean", "post_mean", "response"}
    fly1 = [b for b in pd.read_csv(opto.cfg.out_dir + "/0_manifest.csv")["base"] if "_Fly1_" in b]
    per_trial = []
    for base in fly1:
        m = opto.csv(3, "_epoch_metrics.csv", base)
        per_trial.append(m[(m.signal == "wingbeat_frequency") & (m.metric == "response")]["value"].iat[0])
    got = scalars[scalars["unit"].str.endswith("Fly1") & (scalars.signal == "wingbeat_frequency")]["response"].iat[0]
    assert got == pytest.approx(np.mean(per_trial))                               # the two trials of fly 1, averaged
    for row in tests.itertuples():
        s = scalars[scalars.signal == row.signal]
        expect = stats.paired(s["baseline_mean"], s["stim_mean"], 3)
        assert row.n == 3 and row.mean_diff < 0                                   # the table holds 8 digits, hence the tolerance
        assert row.mean_diff == pytest.approx(expect["mean_diff"], rel=1e-5) and row.t_p == pytest.approx(expect["t_p"], rel=1e-4)


def test_an_excluded_session_leaves_the_summary(opto):
    path = opto.cfg.out_dir + "/0_manifest.csv"
    m = pd.read_csv(path, dtype=str, keep_default_na=False)
    m.loc[m["base"].str.contains("_Fly3_"), "include"] = "False"
    m.to_csv(path, index=False)
    try:
        opto.run((0, 4))
        traces = pd.read_csv(group_folder(opto) / "opto_4000ms_5V" / "traces.csv")
        assert (traces["wingbeat_frequency_n"] == 2).all()
    finally:
        m["include"] = "True"
        m.to_csv(path, index=False)
        opto.run((0, 4))


def test_command_line(opto, capsys):
    config = opto.folder / "config.yaml"
    config.write_text("data_dir: data\nout_dir: out\nsummary: {min_pairs: 3}\n")
    main(["run", str(config), "--steps", "1-3", "--only", "*Fly2*"])
    out = capsys.readouterr().out
    assert "2 session(s) to process of 5" in out and out.count("up to date") == 6


# ================================================================== oscillation: 2 flies, 2 + 1 trials
DELAYS = {(1, 1): (2.0, 1.0, 0.5), (1, 2): (2.4, 1.2, 0.7), (2, 1): (1.6, 0.8, 0.3)}


@pytest.fixture(scope="module")
def oscillation(make_run):
    sessions = [dict(fly=fly, trial=trial, clock=f"1{fly}{trial}000", seed=10 * fly + trial, delays=delays, windows=(), visual="closed_X_open_Y",
                     trial_length=62.0, phantom_window=(20.0, 60.0)) for (fly, trial), delays in DELAYS.items()]
    return make_run(*sessions, run_steps=(0, 1, 2, 3, 4))


def test_lockin_tables(oscillation):
    folder = group_folder(oscillation)
    per_cycle, per_trial, per_unit = (pd.read_csv(folder / f"lockin_per_{level}.csv") for level in ("cycle", "trial", "unit"))
    assert len(per_cycle) == 3 * 2 * 5 and len(per_trial) == 3 * 5 and len(per_unit) == 2 * 5       # sessions x cycles x signals ...
    for (fly, trial), delays in DELAYS.items():
        rows = per_trial[per_trial["base"].str.contains(f"_Fly{fly}_Trial{trial}_")].set_index("signal")
        for signal, delay in zip(("rescaled_intensity", "wingbeat_amplitude", "wingbeat_frequency"), delays):
            assert rows.loc[signal, "delay_s"] == pytest.approx(delay, abs=0.01)
    unit = per_unit.set_index(["unit", "signal"])
    fly1, fly2 = sorted(per_unit["unit"].unique())
    assert unit.loc[(fly1, "rescaled_intensity"), "delay_s"] == pytest.approx(2.2, abs=0.01)         # the two trials of fly 1 combined
    assert unit.loc[(fly1, "rescaled_intensity"), "n"] == 2 and unit.loc[(fly2, "rescaled_intensity"), "n"] == 1
    assert unit.loc[(fly2, "wingbeat_frequency"), "delay_s"] == pytest.approx(0.3, abs=0.01)
    assert (per_unit["tracking"] == 1).all()
    # the rise time of fly 1 is measured on the mean of its two trial-averaged cycles: two sines 0.4 s apart
    assert unit.loc[(fly1, "rescaled_intensity"), "dt_rise_50_s"] == pytest.approx(2.2, abs=0.03)


def test_summary_by_response(oscillation):
    folder = group_folder(oscillation)
    summary = pd.read_csv(folder / "lockin_summary_by_response.csv").set_index("signal")
    assert (summary["n_units"] == 2).all() and (summary["n_tracking"] == 2).all()
    assert summary.loc["rescaled_intensity", "delay_s_all"] == pytest.approx((2.2 + 1.6) / 2, abs=0.01)
    assert summary.loc["wingbeat_amplitude", "delay_s_tracking"] == pytest.approx((1.1 + 0.8) / 2, abs=0.01)
    assert summary.loc["wingbeat_frequency", "rise_time_10_90_s_mean"] == pytest.approx(5.9, abs=0.1)
    assert summary["rayleigh_p_all"].isna().all()                                 # two flies are too few for the test
    delay = pd.read_csv(folder / "delay_per_unit.csv")
    assert delay.columns.tolist() == ["unit", "rescaled_intensity", "wingbeat_amplitude", "wingbeat_frequency", "inferred_flight_power", "wba_v"]
    pairs = pd.read_csv(folder / "delay_pairwise_stats.csv")
    first = pairs.iloc[0]
    assert (first.a, first.b) == ("rescaled_intensity", "wingbeat_amplitude") and first.n == 2
    assert first.mean_diff == pytest.approx((delay["wingbeat_amplitude"] - delay["rescaled_intensity"]).mean())     # b - a


def test_cycle_traces(oscillation):
    folder = group_folder(oscillation)
    folded = pd.read_csv(folder / "cycle_avg.csv")
    assert len(folded) == 2000 and (folded["rescaled_intensity_n"] == 2).all() and folded["time_in_cycle_s"].iat[-1] == pytest.approx(19.99)
    peak = folded.loc[folded["wingbeat_frequency_mean"].idxmax(), "time_in_cycle_s"]
    assert peak == pytest.approx(5 + (0.6 + 0.3) / 2, abs=0.3)                    # a quarter period after the mean delay
    whole = pd.read_csv(folder / "all_cycles_traces.csv")
    assert len(whole) == 4000 and whole["time_s"].iat[-1] == pytest.approx(39.99)
    z = pd.read_csv(folder / "phase_averaged_response.csv")
    assert abs(z["wingbeat_amplitude_mean"].mean()) < 0.01 and z["wingbeat_amplitude_mean"].std() == pytest.approx(1, abs=0.1)
    np.testing.assert_allclose(z["stimulus_sine"], np.sin(2 * np.pi * z["time_in_cycle_s"] / 20), atol=1e-6)


def test_first_against_last_cycle(oscillation):
    folder = group_folder(oscillation)
    corr = pd.read_csv(folder / "pearson_correlations.csv")
    assert len(corr) == 2 and "r_vs_stimulus_wingbeat_frequency_all_cycles" in corr and "r_vs_spiracle_wingbeat_amplitude_first_cycle" in corr
    assert (corr["r_vs_stimulus_wingbeat_frequency_all_cycles"] > 0.95).all()
    tests = pd.read_csv(folder / "pearson_first_vs_last_stats.csv")
    assert set(tests["correlation"]) == {"r_vs_spiracle", "r_vs_stimulus"} and (tests["a"] == "first_cycle").all() and (tests["n"] == 2).all()
    peak = pd.read_csv(folder / "spiracle_peak_trough_first_vs_last.csv")
    assert {"first_cycle_top_mean", "last_cycle_bottom_mean", "first_cycle_swing"} <= set(peak.columns)
    assert pd.read_csv(folder / "spiracle_peak_trough_stats.csv")["metric"].tolist() == ["top_mean", "bottom_mean", "swing"]
    for name in ("cycle_avg", "all_cycles_traces", "phase_averaged_response", "delay_raincloud", "rise_fall_raincloud", "pearson_first_vs_last", "pearson_r_raincloud"):
        assert (folder / f"{name}.svg").stat().st_size > 0 and (folder / f"{name}.png").stat().st_size > 0
    assert pd.read_csv(folder / "rise_vs_fall_stats.csv")["signal"].tolist() == ["rescaled_intensity", "wingbeat_amplitude", "inferred_flight_power"]


def test_every_trial_as_one_n(oscillation):
    oscillation.config["summary"] = {"unit": "trial"}
    try:
        oscillation.run((4,))
        folder = group_folder(oscillation)
        per_trial, per_unit = pd.read_csv(folder / "lockin_per_trial.csv"), pd.read_csv(folder / "lockin_per_unit.csv")
        assert len(per_unit) == len(per_trial) == 15
        np.testing.assert_allclose(per_unit["delay_s"], per_trial["delay_s"])
        assert (pd.read_csv(folder / "lockin_summary_by_response.csv")["n_units"] == 3).all()
        assert (pd.read_csv(folder / "cycle_avg.csv")["wba_v_n"] == 3).all()
    finally:
        del oscillation.config["summary"]
        oscillation.run((4,))


# ================================================================== two conditions, paired by fly
def test_paired_comparison_of_two_conditions(make_run):
    sessions = [dict(fly=fly, trial=1 + (co2 == "ON"), clock=f"1{fly}{int(co2 == 'ON')}000", co2=co2, gain=(1.0 if co2 == "ON" else 0.4) + 0.05 * fly,
                     seed=fly, phantom=None, basler=False, trial_length=12.0, windows=((4.0, 8.0),)) for fly in (1, 2, 3, 4, 5) for co2 in ("OFF", "ON")]
    run = make_run(*sessions, config={"epochs": {"windows": {"flight": [2, 10]}}, "summary": {"compare": {"column": "co2", "a": "OFF", "b": "ON", "window": "flight"}}},
                   run_steps=(0, 1, 2, 3, 4))
    folder = run.folder / "out/4_summary/compare_co2_OFF_vs_ON"
    values, tests = pd.read_csv(folder / "values.csv"), pd.read_csv(folder / "paired_stats.csv")
    assert values["animal"].nunique() == 5 and set(values["signal"]) == {"wingbeat_frequency", "wba_v"}
    manifest = pd.read_csv(run.cfg.out_dir + "/0_manifest.csv")
    for row in manifest.itertuples():                                              # every value is that session's window mean
        c = run.csv(2, "_combined.csv", row.base)
        mean = c[(c.time_s >= 2) & (c.time_s < 10)]["wingbeat_frequency"].mean()
        cell = values[(values.animal == f"{row.date}_{row.genotype}_{row.fly}") & (values.signal == "wingbeat_frequency") & (values.metric == "mean")][row.co2].iat[0]
        assert cell == pytest.approx(mean, rel=1e-6)
    wbf = values[(values.signal == "wingbeat_frequency") & (values.metric == "mean")]
    expect = stats.paired(wbf["OFF"], wbf["ON"], 5)
    got = tests[(tests.signal == "wingbeat_frequency") & (tests.metric == "mean")].iloc[0]
    assert got.n == 5 and got.mean_diff == pytest.approx(expect["mean_diff"]) and got.t_p == pytest.approx(expect["t_p"]) and got.wilcoxon_p == pytest.approx(0.0625)
    assert got.mean_diff < -1 and got.t_p < 0.001                                  # more light effect with CO2 "ON" in this made-up data
    assert (folder / "paired_means.svg").exists()
    groups = sorted(p.name for p in (run.folder / "out/4_summary").iterdir() if p.is_dir())
    assert len(groups) == 3 and any(g.endswith("_OFF") for g in groups) and any(g.endswith("_ON") for g in groups)     # co2 also separates the groups
    assert (run.folder / "out/4_summary" / groups[1] / "window_flight_traces.csv").exists()

"""The pipeline against the earlier notebooks: same inputs, same numbers."""
import numpy as np
import pandas as pd
import pytest

import legacy_reference as old
from flightarena import metrics, signals, stats, streams, ttl

RNG = np.random.default_rng(7)
PERIOD = 20.0
T = np.arange(0, PERIOD, 0.001)                      # one stimulus cycle at 1 kHz


def response(delay=1.3, noise=0.3, harmonic=0.2):
    return (2 + np.sin(2 * np.pi * (T - delay) / PERIOD) + harmonic * np.sin(4 * np.pi * T / PERIOD)
            + noise * RNG.standard_normal(len(T)))


def test_rising_edges_with_debounce():
    fs = 10000
    x = np.zeros(200_000)
    for start in np.sort(RNG.integers(0, len(x) - 200, 600)):       # pulses, some closer than the dead time
        x[start:start + RNG.integers(2, 80)] = 5.0
    x[:30] = 5.0                                                    # a line that starts high counts as an edge at 0
    np.testing.assert_array_equal(ttl.rising_edges(x, 1.5, int(0.002 * fs)), old.rising_edges_debounced(x, fs))
    np.testing.assert_array_equal(ttl.rising_edges(x, 1.5), old.rising_edges_debounced(x, fs, DEADTIME_S=0))


def test_occlusion_filter():
    n = 5000
    ref = 1000 + 20 * RNG.standard_normal(n)
    roi = ref * (0.5 + 0.2 * np.sin(np.arange(n) / 300))
    hit = RNG.random(n) < 0.03
    roi[hit] *= RNG.uniform(0.5, 1.2, hit.sum())
    ref[hit] *= RNG.uniform(0.5, 1.2, hit.sum())
    roi[:40] = 20.0                                                 # medians below 50 are not tested
    ratio = roi / ref
    df = pd.DataFrame({"raw_B": roi, "raw_D": ref, "normalized_intensity": ratio})
    expected = old.occlusion_outliers(df)
    assert 50 < expected.sum() < n / 2
    np.testing.assert_array_equal(streams.occlusion_mask(roi, ref), expected)


def test_rescale():
    y = RNG.normal(0.5, 0.2, 3000)
    scaled, low, high = streams.rescale(y)
    np.testing.assert_allclose(scaled, old.rescale_percentile(y), rtol=0, atol=1e-12)
    assert scaled.min() < 0 and scaled.max() > 1                    # not clipped


def test_interpolation():
    t = np.sort(RNG.uniform(5, 60, 2000))
    y = np.sin(t)
    y[RNG.random(len(y)) < 0.05] = np.nan
    t[10] = t[9]                                                    # a repeated time
    order = RNG.permutation(len(t))
    xq = np.linspace(0, 65, 7000)
    np.testing.assert_array_equal(signals.interp_irregular(t[order], y[order], xq), old.interp_irregular(t[order], y[order], xq))


def test_flight_power():
    phi = RNG.uniform(-0.5, 6.5, 2000)
    n = RNG.uniform(-10, 300, 2000)
    phi[::50], n[::70] = np.nan, np.nan
    np.testing.assert_allclose(signals.flight_power(phi, n), old.inferred_flight_power(phi, n), rtol=1e-13, equal_nan=True)


def test_smoothing_matches_away_from_the_ends():
    x = RNG.standard_normal(4000)
    for n in (50, 101):
        new, ref = signals.moving_average(x, n), old.smooth_data(x, n)
        np.testing.assert_allclose(new[n:-n], ref[n:-n], rtol=0, atol=1e-12)
        assert abs(new[0] - x[:n - n // 2].mean()) < 1e-12 or abs(new[0] - x[:n // 2 + 1].mean()) < 1e-12   # ends: mean of what exists


@pytest.mark.filterwarnings("ignore::RuntimeWarning")           # the old function warns on an all-empty column
def test_mean_and_sem():
    a = RNG.standard_normal((7, 300))
    a[RNG.random(a.shape) < 0.1] = np.nan
    a[:, 5] = np.nan
    a[1:, 6] = np.nan
    for new, ref in zip(stats.mean_sem(a), old.mean_sem(a)):
        np.testing.assert_allclose(new, ref, rtol=1e-13, equal_nan=True)


@pytest.mark.parametrize("delay", [-3.0, 0.0, 1.3, 6.5])
def test_lockin_on_a_complete_cycle(delay):
    y = response(delay)
    new, ref = metrics.lockin(T, y, 1 / PERIOD), old.lockin_phase(T, y, 1 / PERIOD)
    for key, old_key in (("R", "R"), ("phi_rad", "phi_rad"), ("phi_deg", "phi_deg"), ("delay_s", "delay_s"), ("var_explained", "var_explained_f")):
        assert new[key] == pytest.approx(ref[old_key], rel=1e-9, abs=1e-9)
    assert new["n_finite"] == ref["n_finite"]


def test_lockin_with_missing_samples_is_closer_to_the_truth():
    """Deliberate change: a least-squares fit instead of the projection. With a hole in the cycle the
    projection is biased; the fit is not."""
    y = 2 + np.sin(2 * np.pi * (T - 1.3) / PERIOD)
    y[3000:4500] = np.nan                                           # 7.5 % of the cycle missing
    new, ref = metrics.lockin(T, y, 1 / PERIOD), old.lockin_phase(T, y, 1 / PERIOD)
    assert abs(new["delay_s"] - 1.3) < 1e-6 and abs(new["R"] - 1) < 1e-6
    assert abs(ref["delay_s"] - 1.3) > 0.05


def test_cycle_metrics():
    y = response()
    new = metrics.cycle_metrics(T, y, PERIOD)
    ref = old.lockin_phase(T, y, 1 / PERIOD)
    r2f, ratio = old.harmonic_ratio(T, y, 1 / PERIOD)
    delay, peak = old.circular_crosscorr_delay(y, np.sin(2 * np.pi * T / PERIOD), np.median(np.diff(T)), PERIOD)
    expected = {"R": ref["R"], "var_explained": ref["var_explained_f"], "phi_rad": ref["phi_rad"], "delay_s": ref["delay_s"],
                "R_2f": r2f, "P2f_over_Pf": ratio, "xcorr_delay_s": delay, "xcorr_peak": peak, "usable": 1.0, "finite_fraction": 1.0}
    for key, value in expected.items():
        assert new[key] == pytest.approx(value, rel=1e-9, abs=1e-9), key


def test_unusable_cycle_keeps_amplitude_but_no_phase():
    y = response()
    y[:2500] = np.nan                                               # 12.5 % missing: below min_finite = 0.9
    new = metrics.cycle_metrics(T, y, PERIOD)
    assert new["usable"] == 0 and np.isnan(new["phi_rad"]) and np.isnan(new["delay_s"]) and np.isnan(new["xcorr_delay_s"])
    assert np.isfinite(new["R"]) and np.isfinite(new["var_explained"])


def test_the_old_phase_shuffle_p_value_was_degenerate():
    """Why the optional phase-shuffle test of the old step 3B is not carried over: shuffling the
    phases keeps the amplitude at every frequency, so on a complete cycle each surrogate has the
    same lock-in amplitude as the data and the p value is decided by rounding error."""
    t, y = T[::20], response(noise=3.0)[::20]
    observed = old.lockin_phase(t, y, 1 / PERIOD)["R"]
    rng, mag, n = np.random.default_rng(3), np.abs(np.fft.rfft(y - np.mean(y))), len(y)
    for _ in range(20):
        phase = rng.uniform(-np.pi, np.pi, size=mag.shape)
        phase[0] = phase[-1] = 0.0
        surrogate = np.fft.irfft(mag * np.exp(1j * phase), n=n)
        assert old.lockin_phase(t, surrogate, 1 / PERIOD)["R"] == pytest.approx(observed, rel=1e-9)


def test_rayleigh_test():
    """What replaces it: do the phases of the flies agree? Reference value from Zar's formula by hand."""
    phi = np.concatenate([np.zeros(7), [np.pi, np.pi / 2, -np.pi / 2]])     # n = 10, resultant = 6
    assert metrics.rayleigh_p(phi) == pytest.approx(np.exp(np.sqrt(1 + 40 + 4 * (100 - 36)) - 21))
    assert metrics.rayleigh_p(np.full(8, 0.3)) < 1e-3                         # all the same phase
    assert metrics.rayleigh_p(np.linspace(-np.pi, np.pi, 12, endpoint=False)) == 1.0     # evenly spread
    assert np.isnan(metrics.rayleigh_p([0.1, np.nan, 0.2]))


def test_circular_mean():
    phi = RNG.uniform(-np.pi, np.pi, 9)
    phi[2] = np.nan
    new, ref = metrics.circular_mean(phi, 1 / PERIOD), old.circular_mean_phase(phi, 1 / PERIOD)
    for key, old_key in (("phi_mean_rad", "phi_mean_rad"), ("phi_mean_deg", "phi_mean_deg"), ("phi_circstd_deg", "phi_circstd_deg"),
                         ("delay_mean_s", "delay_mean_s"), ("delay_circstd_s", "delay_circstd_s"), ("n", "n_phase_values")):
        assert new[key] == pytest.approx(ref[old_key], rel=1e-12)
    assert metrics.circular_mean([np.nan], 1 / PERIOD)["n"] == 0


@pytest.mark.parametrize("delay", [-2.0, 0.4, 3.0])
def test_rise_and_fall(delay):
    y = np.tanh(3 * np.sin(2 * np.pi * (T - delay) / PERIOD)) + 0.3 * np.sin(4 * np.pi * T / PERIOD)     # asymmetric response
    new, ref = metrics.rise_fall(T, y, PERIOD), old.measure_asymmetry(T, y, PERIOD)
    for key, value in new.items():
        assert value == pytest.approx(ref[key], rel=1e-12, abs=1e-12), key
    assert new["dt_rise_50_s"] == pytest.approx(delay, abs=0.5)


def test_aggregation_of_cycles_into_a_trial():
    """Block 6 of the old step 3B: circular mean of the phases, mean var_explained, the gate, and
    rise and fall on the mean trace."""
    cycles, traces = [], []
    for k, delay in enumerate((1.1, 1.5, 1.3)):
        y = response(delay)
        if k == 1:
            y[:3000] = np.nan                                       # an unusable cycle
        cycles.append(metrics.cycle_metrics(T, y, PERIOD))
        traces.append(y)
    table = pd.DataFrame(cycles)
    new, trace = metrics.aggregate(table, traces, T, PERIOD, gate=0.05)
    circ = old.circular_mean_phase(table["phi_rad"], 1 / PERIOD)
    y_avg = np.nanmean(np.vstack(traces), axis=0)
    asym = old.measure_asymmetry(T, y_avg, PERIOD)
    np.testing.assert_allclose(trace, y_avg)
    assert new["n"] == 3 and new["n_with_phase"] == 2 and new["tracking"] == 1
    assert new["var_explained"] == pytest.approx(table["var_explained"].mean())
    assert new["phi_rad"] == pytest.approx(circ["phi_mean_rad"]) and new["delay_s"] == pytest.approx(circ["delay_mean_s"])
    assert new["R"] == pytest.approx(table["R"].mean()) and new["P2f_over_Pf"] == pytest.approx(table["P2f_over_Pf"].mean())
    assert new["xcorr_delay_s"] == pytest.approx(table["xcorr_delay_s"].mean())
    for key in ("dt_rise_50_s", "dt_fall_50_s", "rise_time_10_90_s", "fall_time_90_10_s", "fall_minus_rise_time_s"):
        assert new[key] == pytest.approx(asym[key]), key
    noise, _ = metrics.aggregate(pd.DataFrame([metrics.cycle_metrics(T, RNG.standard_normal(len(T)), PERIOD)]), [RNG.standard_normal(len(T))], T, PERIOD)
    assert noise["tracking"] == 0 and np.isnan(noise["rise_time_10_90_s"])                 # no rise or fall for a non-tracking response


def test_pearson():
    x, y = RNG.standard_normal(500), RNG.standard_normal(500)
    y += 0.5 * x
    x[::9], y[::11] = np.nan, np.nan
    assert metrics.pearson(x, y) == pytest.approx(old._pearson(x, y), nan_ok=True)
    assert np.isnan(metrics.pearson(x[:2], y[:2])[0]) and np.isnan(metrics.pearson(np.ones(50), y[:50])[0])


def test_peak_and_trough():
    df = pd.DataFrame({"time_s": np.arange(0, 60, 0.01)})
    df["rescaled_intensity"] = 0.5 + 0.4 * np.sin(df["time_s"]) + 0.05 * RNG.standard_normal(len(df))
    df.loc[RNG.random(len(df)) < 0.1, "rescaled_intensity"] = np.nan
    ref = old.compute_window_metrics(df, 20.0, 40.0)
    window = df[(df["time_s"] >= 20.0) & (df["time_s"] <= 40.0)]
    new = metrics.top_bottom(window["rescaled_intensity"], 10)
    assert new == pytest.approx({"top_mean": ref["top10_mean"], "bottom_mean": ref["bottom10_mean"], "swing": ref["top10_minus_bottom10"]})


@pytest.mark.parametrize("n", [5, 12, 30])
def test_paired_statistics(n):
    x = RNG.standard_normal(n)
    y = x + 0.4 + 0.5 * RNG.standard_normal(n)
    x[0] = np.nan                                                   # a pair with a missing value is dropped
    new, ref = stats.paired(x, y, min_pairs=2), old._paired_stats(x, y, "")
    names = {"n": "n", "mean_a": "mean_w1", "sem_a": "sem_w1", "mean_b": "mean_w2", "sem_b": "sem_w2", "mean_diff": "mean_diff",
             "sem_diff": "sem_diff", "ci95_low": "ci95_low", "ci95_high": "ci95_high", "cohen_dz": "cohen_dz", "t_stat": "t_stat",
             "t_p": "t_pvalue", "wilcoxon_stat": "wilcoxon_stat", "wilcoxon_p": "wilcoxon_pvalue"}
    for key, old_key in names.items():
        assert new[key] == pytest.approx(ref[old_key], rel=1e-12), key
    few = stats.paired(x, y, min_pairs=n)                           # below min_pairs: descriptive numbers only
    assert np.isnan(few["t_p"]) and np.isnan(few["wilcoxon_p"]) and few["mean_diff"] == pytest.approx(ref["mean_diff"])

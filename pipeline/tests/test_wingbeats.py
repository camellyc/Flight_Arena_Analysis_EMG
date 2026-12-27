"""Counting wingbeats in the raw Hutchen signals, and telling flight from no flight."""
import numpy as np
import pytest

from flightarena import load_config, wingbeats

FS = 10000
T = np.arange(20 * FS) / FS
HUM = 0.03 * np.sin(2 * np.pi * 60 * T) + 0.02 * np.sin(2 * np.pi * 180 * T)        # mains and its third harmonic


def hutchen(frequency, amplitude=3.0, second=0.55, alternate=0.0, noise=0.02, seed=0):
    """A Hutchen-like signal for a frequency track: one swing per wingbeat with a strong second
    harmonic, as in real recordings. Returns the signal and the true times of the beats (upward
    zero crossings of its fundamental)."""
    theta = 2 * np.pi * np.cumsum(np.broadcast_to(frequency, T.shape)) / FS
    every_other = 1 + alternate * np.where(np.floor(theta / (2 * np.pi)) % 2 == 0, 1, -1)
    x = amplitude * every_other * (np.sin(theta) + second * np.sin(2 * theta + 0.6))
    beats = np.interp(2 * np.pi * np.arange(1, int(theta[-1] / (2 * np.pi)) + 1), theta, T)
    return x + noise * np.random.default_rng(seed).standard_normal(len(T)), beats


class Recording:
    """Just enough of a session for wingbeats.detect: the two Hutchen channels of one block."""
    fs, n_blocks = float(FS), 1

    def __init__(self, left, right=None):
        self.data = {"hutchen_left": left, "hutchen_right": left if right is None else right}

    def has(self, name):
        return name in self.data

    def ch(self, name, block=None):
        return self.data[name]

    def block_offset(self, block):
        return 0.0


def detect(left, right=None, **flying):
    cfg = load_config({"data_dir": ".", "out_dir": ".", "flying": flying})
    beats, report = wingbeats.detect(Recording(left, right), cfg)
    return beats, report["blocks"][0]


def fade(start, stop, low=0.0, ramp=0.02):
    """1 everywhere, `low` between start and stop, changing over `ramp` seconds."""
    return 1 - (1 - low) * np.clip(np.minimum(T - start, stop - T) / ramp + 0.5, 0, 1)


# ---- counting --------------------------------------------------------------------------------
def test_bands_are_narrower_than_an_octave_and_cover_the_range():
    edges = wingbeats.band_edges(30, 420)
    assert edges[0][0] == 30 and edges[-1][1] >= 420
    assert all(hi / lo < 2 for lo, hi in edges)                         # never the frequency and its double together
    assert all(nxt[0] < cur[1] for cur, nxt in zip(edges, edges[1:]))   # neighbours overlap: no frequency is lost between them


@pytest.mark.parametrize("name, frequency, options", [
    ("steady 230 Hz", 230.0, {}),
    ("250 down to 45 Hz and back", 147.5 + 102.5 * np.cos(2 * np.pi * T / 20), {}),
    ("the same, four times faster", 147.5 + 102.5 * np.cos(2 * np.pi * T / 5), {}),
    ("second harmonic larger than the fundamental", 147.5 + 102.5 * np.cos(2 * np.pi * T / 20), {"second": 1.3}),
    ("every other beat much weaker", 147.5 + 102.5 * np.cos(2 * np.pi * T / 20), {"alternate": 0.4}),
    ("noisy", 147.5 + 102.5 * np.cos(2 * np.pi * T / 20), {"noise": 0.9}),
])
def test_every_wingbeat_is_counted_once(name, frequency, options):
    x, true = hutchen(frequency, **options)
    beats, report = detect(x)
    counted = beats["time_s"].to_numpy()
    inner = true[(true > counted[0] - 1e-3) & (true < counted[-1] + 1e-3)]
    assert len(counted) == len(inner), name                              # none missed, none counted twice
    assert np.abs(counted - inner).max() < 0.6e-3                       # each within 0.6 ms of the true crossing
    assert report["share_flying"] == pytest.approx(1) and report["n_stops"] == 0 and (beats["flying"] == 1).all()
    np.testing.assert_allclose(beats["frequency_hz"], 1 / beats["period_s"])


def test_frequency_over_several_beats():
    x, true = hutchen(180 + 40 * np.sin(2 * np.pi * T / 7))
    beats, _ = detect(x)
    grid = np.arange(0, 20, 0.001)
    truth = 180 + 40 * np.sin(2 * np.pi * grid / 7)
    five = wingbeats.frequency_on(grid, beats, 5, 0.0, 20.0)
    inner = (grid > 0.1) & (grid < 19.9)
    assert np.isfinite(five).all() and np.abs(five - truth)[inner].max() < 0.25  # Hz
    assert np.abs(five - truth).max() < 2            # the first and last 40 ms hold the nearest value (here it moves 36 Hz/s)
    one = wingbeats.frequency_on(grid, beats, 1, 0.0, 20.0)                      # every single beat
    assert np.abs(one - truth)[inner].max() < 0.5
    c = beats["time_s"].to_numpy()                                               # by hand: 5 beats over the time they took
    at = (c[100] + c[105]) / 2
    assert wingbeats.frequency_on([at], beats, 5)[0] == pytest.approx(5 / (c[105] - c[100]))
    assert wingbeats.frequency_on([(c[100] + c[101]) / 2], beats, 1)[0] == pytest.approx(beats["frequency_hz"].iat[100])


# ---- flying or not ---------------------------------------------------------------------------
def test_a_stop_is_found():
    x, true = hutchen(225.0, amplitude=3 * fade(8, 10.5))
    beats, report = detect(x + HUM)
    assert report["n_stops"] == 1
    start, stop = report["stops"][0]
    assert start == pytest.approx(8.0, abs=0.03) and stop == pytest.approx(10.5, abs=0.03)
    assert report["share_flying"] == pytest.approx(1 - 2.5 / 20, abs=0.005)
    inside = beats[(beats.time_s > 8.05) & (beats.time_s < 10.45)]
    assert len(inside) > 100 and (inside["flying"] == 0).all()          # the counter still finds crossings in the hum: none is flight
    grid = np.arange(0, 20, 0.001)
    flying, frequency = wingbeats.flying_on(grid, beats, 0.0, 20.0), wingbeats.frequency_on(grid, beats, 5, 0.0, 20.0)
    quiet = (grid > 8.03) & (grid < 10.47)
    assert (flying[quiet] == 0).all() and np.isnan(frequency[quiet]).all()
    assert (flying[(grid < 7.97) | (grid > 10.53)] == 1).all()          # flight reaches both ends of the recording
    assert frequency[(grid < 7.9) | (grid > 10.6)] == pytest.approx(225, abs=0.3)


def test_a_smaller_swing_is_still_flight():
    """A drop in amplitude alone is not a stop: the beats stay regular."""
    x, _ = hutchen(225.0, amplitude=3 * fade(8, 12, low=0.3))           # both wings at 30 % for four seconds
    beats, report = detect(x + HUM)
    assert report["n_stops"] == 0 and report["share_flying"] == pytest.approx(1)
    assert report["smallest_amplitude_of_reference"] == pytest.approx(0.3, abs=0.05)
    beats, report = detect(x + HUM, min_amplitude=0.5)                   # the threshold is a setting
    assert report["n_stops"] == 1


def test_flight_can_be_slow():
    """No lower limit at 100 Hz: what counts is that the wings beat regularly."""
    x, true = hutchen(225 + np.interp(T, [0, 6, 8, 12, 14, 20], [0, 0, -165, -165, 0, 0]))       # down to 60 Hz for four seconds
    beats, report = detect(x + HUM)
    assert report["frequency_hz"]["min"] == pytest.approx(60, abs=1) and report["n_stops"] == 0
    assert report["share_flying"] == pytest.approx(1)


def test_both_wings_are_used():
    """The wings beat together, so a weak signal on one side is not a stop."""
    strong, _ = hutchen(225.0)
    weak, _ = hutchen(225.0, amplitude=3 * fade(8, 12, low=0.04), seed=1)        # the left signal almost vanishes
    beats, report = detect(weak + HUM, strong + HUM)
    assert report["n_stops"] == 0
    assert beats.loc[beats.time_s.between(9, 11), "amplitude_left_v"].median() < 0.1 * beats["amplitude_right_v"].median()
    beats, report = detect(weak + HUM, strong + HUM, wings="both")              # asked to see it on both sides
    assert report["n_stops"] == 1 and report["stops"][0][0] == pytest.approx(8, abs=0.05)


def test_regular_hum_is_not_flight():
    """Mains hum is as regular as a wingbeat and inside its frequency range; it is too small."""
    x, _ = hutchen(225.0, amplitude=3 * fade(8, 12))
    hum = 0.2 * np.sin(2 * np.pi * 180 * T)                              # a clean 180 Hz, 0.4 V peak to peak
    beats, report = detect(x + hum)
    during = beats[beats.time_s.between(8.2, 11.8)]
    assert (during["regular"] == 1).mean() > 0.99 and during["frequency_hz"].median() == pytest.approx(180, abs=0.5)
    assert (during["flying"] == 0).all() and report["n_stops"] == 1


def test_short_interruptions_and_short_bursts():
    beating = fade(5.00, 5.02, ramp=0.004) * fade(10, 15) + (1 - fade(12.00, 12.04, ramp=0.004))         # 20 ms gap; 40 ms burst in a stop
    x, _ = hutchen(225.0, amplitude=3 * beating)
    beats, report = detect(x + HUM)
    assert [round(a, 1) for a, b in report["stops"]] == [10.0] and report["stops"][0][1] == pytest.approx(15, abs=0.03)
    grid = np.arange(0, 20, 0.001)
    flying = wingbeats.flying_on(grid, beats, 0.0, 20.0)
    assert flying[(grid > 4.9) & (grid < 5.1)].all()                     # 20 ms without beats: not a stop
    assert not flying[(grid > 11.9) & (grid < 12.1)].any()               # 40 ms of beats inside a stop: not flight


def test_nothing_but_noise():
    beats, report = detect(0.05 * np.random.default_rng(0).standard_normal(len(T)) + HUM)
    assert report["wingbeats"] == 0 and report["share_flying"] == 0
    grid = np.arange(0, 20, 0.01)
    assert not wingbeats.flying_on(grid, beats, 0.0, 20.0).any() and np.isnan(wingbeats.frequency_on(grid, beats, 5, 0.0, 20.0)).all()


# ---- checks against the frame clock and the analyzer ------------------------------------------
def test_frame_clock_against_the_counted_beats():
    x, true = hutchen(225 + 10 * np.sin(2 * np.pi * T / 9))
    beats, _ = detect(x)
    pulses = np.delete(true + 0.0013, 2000)                              # one pulse 1.3 ms after every beat; one is missing
    check = wingbeats.clock_check(beats, pulses)
    assert check["wingbeats_without_pulse"] == 1 and check["wingbeats_with_several_pulses"] == 0
    assert check["times_without_pulse_s"][0] == pytest.approx(true[2000], abs=1e-3)
    assert check["pulse_delay_ms"]["median"] == pytest.approx(1.3, abs=0.02) and check["pulses_per_wingbeat"] == pytest.approx(1, abs=1e-3)
    phase, info = wingbeats.frame_phase(pulses[500:3000], beats)
    assert info["locked"] and info["circular_sd_deg"] < 5 and np.nanmax(np.abs(phase)) < 10      # a fixed delay at 215 to 235 Hz
    assert wingbeats.frame_phase(np.arange(1, 10, 0.002), beats)[1]["locked"] is False          # a 500 Hz clock is not once per beat


def test_analyzer_against_the_counted_beats():
    from scipy.signal import lfilter
    frequency = 225 + 15 * np.sin(2 * np.pi * T / 3) + 8 * np.sin(2 * np.pi * T / 0.9)
    x, _ = hutchen(frequency)
    beats, _ = detect(x)
    a = np.exp(-1 / (0.1 * FS))
    analyzer = 1.013 * (lfilter([1 - a], [1, -a], frequency - frequency[0]) + frequency[0])     # reads 1.3 % high, 0.1 s sluggish
    check = wingbeats.analyzer_check(analyzer, FS, beats, 5)
    assert check["analyzer_over_count"] == pytest.approx(1.013, abs=5e-4) and 60 <= check["analyzer_lag_ms"] <= 110
    exact = wingbeats.analyzer_check(frequency, FS, beats, 5)
    assert exact["analyzer_over_count"] == pytest.approx(1, abs=1e-4) and abs(exact["analyzer_lag_ms"]) <= 2
    steady, _ = detect(hutchen(225.0)[0])
    assert wingbeats.analyzer_check(np.full(len(T), 228.0), FS, steady, 5)["analyzer_lag_ms"] is None    # nothing moves: no lag to see

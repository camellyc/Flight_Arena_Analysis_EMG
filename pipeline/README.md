# flightarena: analysis pipeline for flight-arena sessions

Turns the session files written by `run_session_unified.m`
([flight_arena_matlab](https://github.com/camellyc/flight_arena_matlab)) into checked tables and
figures: wingbeat frequency and amplitude always, spiracle aperture and camera wing amplitude
when their per-frame tables exist. It replaces the Step 1-3 notebooks of
[Spiracle_Imaging](https://github.com/camellyc/Spiracle_Imaging) and the wingbeat-only notebooks
of this repository for sessions recorded with the unified acquisition script. The EMG notebooks
at the repository root are untouched.

The pipeline never opens a video or an image. Spiracle size comes from ImageJ and wing angles
from Benifly, each as a table with one row per frame; the pipeline gives every row its time.

## The five steps

Each step reads the files of the step before it and writes plain CSV, a check figure and a JSON
report. You can stop after any step, look, and carry on.

| Step | Reads | Writes (under `out_dir`) |
|---|---|---|
| 0 index | the folder of `<base>.mat` | `0_manifest.csv`: one row per session; you edit `include` |
| 1 sync | `<base>.mat` | `1_sync/`: stimulus events, the time of every Phantom and Basler frame |
| 2 signals | step 1, `<base>.mat`, the ImageJ and Benifly tables | `2_signals/`: frame tables with times, and every signal on one time grid |
| 3 epochs | step 2 and the events | `3_epochs/`: the stretches around stimuli, stimulus cycles and named windows, and what was measured on each |
| 4 summary | step 3 of every included session | `4_summary/<group>/`: mean ± SEM traces, tables, statistics, figures |

## Quick start

```bash
pip install -e pipeline
```

Try it on made-up data (two small datasets with known answers):

```bash
python -m flightarena demo demo_data
```

```bash
python -m flightarena run demo_data/opto/config.yaml
```

On your data, write a config file with two lines (see `configs/` for fuller examples):

```yaml
data_dir: D:/flight_arena/2027_01_opto            # the <base>.mat files and their tables
out_dir: D:/flight_arena/2027_01_opto_analysis    # everything the pipeline writes
```

```bash
python -m flightarena run my_config.yaml
```

Useful options: `--steps 1-2` (only some steps), `--only "*Fly3*"` (only some sessions),
`--force` (redo steps that are up to date), `--strict` (stop at the first error). The same from
Python or a notebook: `flightarena.run("my_config.yaml", steps=(1, 2, 3))`. Two notebooks are in
`notebooks/`: `run_pipeline.ipynb` (one cell per step, shows the check figures) and
`inspect_session.ipynb` (raw channels of one session in any time window).

A step is skipped when it already ran with the same settings on the same input files. Change a
setting or replace a table and only the steps that depend on it run again.

## What a session needs

| File | From | Needed |
|---|---|---|
| `<base>.mat` | `run_session_unified.m` | always |
| `<base>_PhantomCamera.xlsx` (or `.csv`) | ImageJ: ROI intensity in column B, reference in D, ratio in E, data from row 2, one row per saved frame | for spiracle aperture |
| `<base>_TopCamera.csv` | Benifly: columns `Frame`, `LeftWing`, `RightWing` | for camera wing amplitude and flight power |

Tables sit next to the `.mat` files, or in `tables_dir`. A session without a table, or without
a camera, runs all the same: what is absent has no column, and the step report says so. If the
Phantom recorded in several blocks, the tables are named `<base>_PhantomCamera_block<N>.xlsx`.

Sample rate, channel order, stimulus times, camera settings and the fly's metadata are read
from the `.mat`. Nothing is taken from the file name.

## What comes out

```
out_dir/
  0_manifest.csv            sessions, metadata, what was acquired, problems, include
  status.csv, errors.log    what the last run did; tracebacks of failed sessions
  1_sync/<base>_events.csv           every stimulus, cue and stimulus cycle
         <base>_frames_phantom.csv   frame, time_s, block, clock, ifi_ms, wb_phase_deg
         <base>_frames_basler.csv    frame, time_s, block
         <base>_sync.json, _sync.png counts, checks, warnings; one page to check timing by eye
  2_signals/<base>_spiracle_frames.csv  ImageJ rows with time_s, occluded, rescaled_intensity
            <base>_wing_frames.csv      Benifly rows with time_s, wingbeat_amplitude
            <base>_combined.csv         all signals on one grid (1 kHz)
            <base>_signals.json, _combined.png
  3_epochs/<base>_epochs.csv         epoch_id, kind, label, event_id, t_rel_s, time_s, signals
           <base>_epoch_metrics.csv  epoch_id, kind, label, signal, metric, value
           <base>_epochs.json, _epochs.png
  4_summary/<group>/...              see "Step 4" below
```

`<base>_combined.csv` keeps the column names of the old pipeline: `time_s`,
`rescaled_intensity` (spiracle aperture, 0-1), `wingbeat_amplitude` (rad, from the camera),
`wingbeat_frequency` (Hz), `inferred_flight_power` (W/kg), `stimulus_sine`; and adds `block`,
`wba_left_v`, `wba_right_v`, `wba_v` (analyzer amplitudes, V), `opto_on`, `arena_x`,
`stimulus_velocity`. Camera columns are empty outside what the camera recorded.

**Events** (`_events.csv`) have a `kind` (`opto`, `cue`, `visual_cycle`) and a `role`. Opto
events come from `stimTable` (windows, randomized pulses and shams alike), in one clock across
blocks, each checked against the LED monitor channel. An opto event that ends together with the
Phantom recording gets the role `reference` instead of `stimulus`: it is the pulse that closes
the spiracle at the end of a trial, not a response to analyse (`events.reference` changes the
rule or switches it off).

**Epochs** (`_epochs.csv`) are on a regular grid of time relative to their event (`t_rel_s`,
with 0 exactly at the stimulus onset or the start of the cycle), so epochs line up sample by
sample. Around events they carry two more columns: `delta_wbf` (frequency minus its baseline
mean) and `wba_pct` (analyzer amplitude as % of its baseline mean).

**Measurements** (`_epoch_metrics.csv`), by kind of epoch:

| Epoch | Metrics |
|---|---|
| around an opto event or cue | `baseline_mean`, `stim_mean`, `post_mean`, `response` (= stimulus − baseline) |
| one stimulus cycle | `R`, `var_explained`, `phi_rad`, `phi_deg`, `delay_s`, `xcorr_delay_s`, `xcorr_peak`, `R_2f`, `P2f_over_Pf`, `usable`, `finite_fraction` |
| `trial` (its cycles combined) | `delay_s`, `phi_*`, `var_explained`, `tracking`, `rise_time_10_90_s`, `fall_time_90_10_s`, `dt_rise_50_s`, `dt_fall_50_s`, `n`, `n_with_phase`, ... |
| a window (`all_cycles`, `first_cycle`, `last_cycle`, or one you name) | `mean`, `top_mean`, `bottom_mean`, `swing`, `r_vs_spiracle`, `r_vs_stimulus` |

### Step 4

Sessions that share the manifest columns in `summary.group_by` form a group. One n is one fly:
epochs are averaged within a trial, trials within a fly, and mean and SEM are taken across flies
(`summary.unit: trial` makes every trial one n). Whatever the sessions contain is summarised;
nothing needs switching on.

| What | Files in `4_summary/<group>/` |
|---|---|
| Opto stimuli and cues, one folder per kind (`opto_2000ms_5V/`, `opto_0ms_5V_sham/`, `cue1/`) | `traces.csv/.svg/.png` (mean ± SEM of every signal, single flies behind), `wingbeat.svg/.png` (ΔWBF and WBA change), `scalars.csv` and `scalars_stats.csv` (baseline, stimulus and post means per fly; baseline against stimulus) |
| Named windows | `window_metrics.csv`, `window_<name>_traces.*` |
| Oscillating stimulus | `cycle_avg.*` (one cycle), `all_cycles_traces.*`, `phase_averaged_response.*` (z-scored), `lockin_per_cycle.csv`, `lockin_per_trial.csv`, `lockin_per_unit.csv`, `lockin_summary_by_response.csv`, `delay_per_unit.csv`, `delay_raincloud.*`, `delay_pairwise_stats.csv`, `rise_fall_raincloud.*`, `rise_vs_fall_stats.csv`, `rise_fall_between_signal_stats.csv`, `pearson_correlations.csv`, `pearson_first_vs_last.*`, `pearson_first_vs_last_stats.csv`, `pearson_r_raincloud.*`, `spiracle_peak_trough_first_vs_last.csv`, `spiracle_peak_trough_stats.csv` |
| Two conditions, paired by fly (`summary.compare`) | `4_summary/compare_<column>_<a>_vs_<b>/values.csv`, `paired_stats.csv`, `paired_means.*` |

Every figure has its numbers in a CSV beside it. In every statistics table the difference is
`b − a`, with `a` and `b` named in the row. Paired tests are filled in from `summary.min_pairs`
pairs (5) upward; the descriptive columns always are.

## Kinds of experiment

| Situation | What the pipeline does |
|---|---|
| No Phantom, or no ImageJ table | analyzer signals only; no aperture column |
| No Benifly table | no camera amplitude, no flight power; the analyzer amplitude still gives % change |
| Phantom on an external frame clock (`framesync`), regular or once per wingbeat | frame time = its clock edge; the saved frames are the last edges up to the end of the recording, because the camera keeps what came before its trigger |
| Clock once per wingbeat | additionally: the wingbeat phase of every frame (from the Hutchen signal), and the analyzer's frequency reading against the frame rate |
| Phantom on its internal clock (`fixed_fps`) | frame times counted from the trigger at the nominal rate; uncertain by one frame, and the report says so |
| Opto windows, randomized pulses, shams, several per trial | every one is an event with its own epoch; summaries are per duration and amplitude, shams separately |
| A closing pulse at the end of the recording | role `reference`: kept out of the stimulus summaries; can set the zero of the aperture scale (`spiracle.rescale.zero: reference`) |
| Cue beeps | epochs around each beep, summarised like stimuli |
| Oscillating visual stimulus | the stimulus phase is measured from the recorded arena Y signal; each period is a cycle; by default the cycles the Phantom covered are analysed |
| Several blocks | one clock across blocks; events, frames and signals carry `block` |
| Immobilised fly | `configs/example_immobilized.yaml`; the analyzer columns are still written and mean nothing |

## Settings

Every setting, with its default and a comment, is in
[`flightarena/defaults.yaml`](flightarena/defaults.yaml). A config file holds only what differs.
A misspelled setting is an error, not a silently ignored default.

The ones most likely to be changed:

| Setting | Default | Meaning |
|---|---|---|
| `spiracle.occlusion.rel_thresh` | 0.075 | a frame is occluded when the raw ROI or reference deviates this much from its rolling median |
| `spiracle.rescale.zero` | `percentile` | what aperture 0 means: the 1st percentile, or the `reference` pulse |
| `signals.grid_hz` | 1000 | rate of `_combined.csv`; `null` keeps the acquisition rate |
| `signals.max_gap_s` | 0.5 | a hole in a camera signal longer than this is left empty, not bridged |
| `signals.wbf_hz_per_volt` | 100 | wingbeat frequency per volt of the analyzer |
| `epochs.opto` | 5 s before to 5 s after, baseline −2 to 0 s | window around each stimulus |
| `epochs.cycles` | `auto` | which stimulus periods to analyse; or `[t0, t1]` |
| `epochs.windows` | none | named windows, e.g. `{flight: [10, 70]}` |
| `metrics.gate_var_explained` | 0.05 | from here on a response counts as tracking the stimulus |
| `summary.unit` | `fly` | what one n is |
| `summary.group_by` | experiment, genotype, positions, visual type, CO2 | which sessions are averaged together |
| `summary.roles` | `[stimulus]` | add `reference` to also summarise the closing pulse |

**One session differently.** Add a column to `0_manifest.csv` named like the setting, for example
`spiracle.occlusion.rel_thresh`, and fill it in for the sessions that need it. Empty cells keep
the shared value.

**Leaving a session out.** Set `include` to FALSE in `0_manifest.csv` (and say why in
`exclude_reason`). Nothing is deleted or renamed. Running step 0 again adds new sessions and
keeps what you typed, including columns you added (a condition to compare, notes).

## Definitions

Carried over from the earlier notebooks unchanged, and tested against their code
(`tests/test_parity.py`):

| Quantity | Definition |
|---|---|
| TTL edge | sample at or above 1.5 V whose predecessor was below; an edge within 2 ms of the last kept one is dropped (for frame clocks: never more than half the clock period) |
| Wingbeat frequency | analyzer volts × 100, 5 ms moving average |
| Occluded frame | raw ROI or raw reference deviates by more than 7.5 % from its centred 51-frame rolling median (medians below 50 not tested); the frame's aperture is dropped |
| Spiracle aperture | `(ratio − p1) / (p99 − p1)` over the valid frames of the recording, not clipped |
| Camera wing amplitude | `LeftWing + RightWing + 3.1416` rad |
| Inferred flight power | `(1.44e-7 (Φ/2)³ n³ + 10.5 (Φ/2)^−0.5) × 10/3` W/kg, Φ amplitude in rad, n frequency in Hz |
| Baseline normalisation | baseline −2 to 0 s before onset; ΔWBF = WBF − baseline mean; WBA % = 100 × WBA / baseline mean |
| Mean ± SEM | NaN ignored; SEM = sample SD / √n, with n counted at each time point |
| Lock-in | amplitude `R` and phase `φ` of the response at the stimulus frequency; `φ = 0` in phase with the stimulus sine, `delay_s = −φ/ω` positive when the response lags; `var_explained = R² / (2 var y)` |
| Cycle usable | at least 90 % of its samples finite; otherwise it keeps its amplitude but gives no phase |
| Trial phase | circular mean of its cycles' phases; the trial tracks the stimulus when its mean `var_explained` ≥ 0.05 |
| Rise and fall | on the cycle-averaged trace of a tracking response: 10→90 % rise and 90→10 % fall times, and the delay of the 50 % crossings from the stimulus zero crossings; levels from the trace's own minimum and maximum |
| Cross-correlation delay | lag of the peak of the circular cross-correlation with the stimulus sine (complete cycles only) |
| Harmonic ratio | lock-in power at twice the stimulus frequency over the power at the stimulus frequency |
| Pearson r | over samples where both signals are finite (at least 3) |
| Peak, trough, swing | mean of the top 10 % of samples, of the bottom 10 %, and their difference |
| Paired statistics | mean difference, SEM, 95 % CI, Cohen's dz, paired t, Wilcoxon signed-rank (exact up to 25 pairs), Shapiro-Wilk on the differences |

## What differs from the earlier notebooks

Agreed in the plan (`docs/pipeline_plan.md`, section 6):

1. Stimulus times come from `stimTable`, checked against the LED monitor; every event is analysed.
2. Wingbeat frequency is the full-rate analyzer channel, smoothed over 5 ms, for the whole trial.
3. The combined table is at 1 kHz instead of 20 kHz. The `.mat` keeps the acquisition rate,
   and the EMG channel is never resampled by the pipeline.
4. Signals cover the whole recording, not only the Phantom window.
5. One n is one fly, with epochs → trial → fly averaging; SEM uses the sample SD.
6. The oscillation reference is measured from the arena Y signal; "first against last cycle"
   replaces the fixed 20-40 s and 60-80 s windows.
7. The lock-in is a least-squares fit of constant + cosine + sine. On a complete cycle it equals
   the old projection; with missing samples it is no longer biased.
8. Holes longer than `max_gap_s` in a camera signal are left empty instead of bridged.
9. Sessions are excluded in the manifest, not by deleting or renaming files.

Found while building, and worth knowing:

- **The optional phase-shuffle p-value of Step 3B is not carried over.** Shuffling the phases of
  a signal keeps its amplitude at every frequency, so on a complete cycle every surrogate had
  exactly the lock-in amplitude of the data and the p-value was decided by rounding error
  (`tests/test_parity.py` shows it). It was off by default. In its place the summary gives a
  Rayleigh test of whether the phases of the flies agree (`rayleigh_p_*`).
- **The ImageJ table must have one row per saved frame.** The number of saved frames is taken
  from the session (and checked against the Recording gate); a table with another number of rows
  stops that session with a message, because the pipeline cannot know which frames are missing.
  `spiracle.covers: first` or `last` says so explicitly.
- One threshold for paired tests (`summary.min_pairs`, 5). The notebooks used 2, 5 or 6
  depending on the cell.
- Smoothing near the two ends of a recording averages the samples that exist; the old moving
  average padded with zeros there, which pulled the first and last 2.5 ms towards zero.
- Group traces are on an exact 10 ms grid around the event.

## What has been checked, and what has not

- `tests/` (81 tests, about 100 s): every carried-over calculation against the code of the
  earlier notebooks; and the whole pipeline on synthetic sessions with known answers. Frame times
  are recovered exactly, response delays to within 10 ms, for a wingbeat-locked clock, a regular
  clock, a fixed frame rate, several blocks, no cameras, missing tables, a reference pulse, cue
  beeps and an oscillating stimulus.
- Two real sessions (80 s, wingbeat-locked Phantom clock, both Basler cameras): steps 0 and 1 on
  the real files. Events agree with the LED monitor to one sample; the saved frame count equals
  what the Recording gate holds; exactly as many clock edges follow the trigger as the camera
  was set to keep.

Not yet checked on real data:

- **Real ImageJ and Benifly tables.** None existed for the two sessions, so steps 2-4 ran there
  on stand-in tables. The column layout and Benifly's frame numbering (from 0 or from 1, detected
  from the table) are as described to me, not as seen in a file.
- A real oscillating-stimulus session, a fixed-frame-rate session, a session with several blocks.

Known limits:

- With several blocks, the Basler videos hold frames between blocks whose number per block is
  not recorded. Frames of block 1 are exact; later blocks are placed to within a frame or two
  and the session is flagged. Storing each camera's `FramesAcquired` at every block boundary in
  `run_session_unified.m` would remove this.
- In the two real sessions the analyzer's frequency reading (volts × 100) was 1.3 % above the
  wingbeat rate counted from the frame clock (`wbf_check` in `_sync.json` reports it for every
  such session). The default factor stays 100, as before; `signals.wbf_hz_per_volt: 98.7` would
  correct it if that holds across your sessions.
- The analyzer amplitude channels exceeded the nominal 10 V input range in up to about 1 % of
  the samples of those sessions and clip near 10.9 V.

## Changing things

| To change | Look in |
|---|---|
| how the `.mat` is read, channel access | `session.py` |
| events, frame times, visual-stimulus decoding | `sync.py`, `ttl.py` |
| reading the ImageJ / Benifly tables, occlusion, rescaling | `streams.py` |
| what goes into the combined table; the power model | `signals.py` |
| which epochs are cut and what is measured on them | `epochs.py`, `metrics.py` |
| group averages, statistics, which files step 4 writes | `summary.py`, `stats.py` |
| figures, colours, fonts | `plots.py` |
| the order of work, file names, what triggers a rerun | `steps.py` |
| defaults | `defaults.yaml` |

A new signal: add a column in `signals.combined_table`, and its name to `SIGNALS` in `epochs.py`
(and a label and colour in `plots.py`); steps 3 and 4 then treat it like the others. A new
per-epoch measurement: add it in `epochs.py`; it lands in `_epoch_metrics.csv` and in the
per-fly tables of step 4.

The spiracle functions also work on a recording that has no session file:

```python
import numpy as np, pandas as pd
from flightarena import load_config, streams

cfg = load_config({"data_dir": ".", "out_dir": ".", "spiracle": {"occlusion": {"rel_thresh": 0.05}}})
table = streams.read_spiracle_table("video_PhantomCamera.xlsx", cfg)
frames = pd.DataFrame({"frame": np.arange(1, len(table) + 1), "time_s": np.arange(len(table)) / 500.0, "block": 1})
aperture, report = streams.spiracle_frames(table, frames, cfg)
```

Tests:

```bash
pip install -e "pipeline[dev]"
```

```bash
python -m pytest pipeline/tests
```

## EMG

Nothing here analyses EMG yet. The reader gives the `EMG` channel at the acquisition rate
(`Session.load(path).ch("EMG")`) and no step resamples it. Spike detection would be one new
module working on that raw trace and writing spike times as a table in step 2, plus a spike-rate
column in the combined table; steps 3 and 4 would then handle it like any other signal.

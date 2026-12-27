# Flight-arena analysis pipeline: plan

Status: approved and built (2026-12-27). The code is in [`pipeline/`](../pipeline) and its
[README](../pipeline/README.md) describes what it does now. This document is the plan as it
was reviewed; where the build departed from it, section 12 says how and why.

## 1. Goal

One pipeline for sessions recorded with `run_session_unified.m`
([flight_arena_matlab](https://github.com/camellyc/flight_arena_matlab)): wingbeat-analyzer
signals always, plus spiracle measurements (ImageJ, from the Phantom frames) and wing
tracking (Benifly, from the top-camera video) when they exist. Both arrive as a table
with one row per frame; the pipeline never opens a video or an image.
It replaces the Step 1-3 notebooks of
[Spiracle_Imaging](https://github.com/camellyc/Spiracle_Imaging) and the wingbeat-only
notebooks of this repository. The EMG notebooks stay exactly as they are; EMG gets a
reserved place (section 8) and no code for now. Sessions recorded in September 2026 or
earlier are out of scope and stay with the old notebooks.

Design rules:

- A small importable package, one module per job. Steps are thin functions that call it.
- Every step reads only the files of the step before it (plus the raw `.mat` in steps 0-2)
  and writes plain CSV, a QC figure and a JSON report, so each stage can be checked by eye
  and rerun on its own.
- Nothing is taken from file names or hard-coded: sample rate, channel rows, stimulus
  times and camera settings come from the `.mat`. Analysis choices live in one YAML config
  per dataset.
- A modality that is absent is skipped and reported, never an error.

## 2. What the new acquisition file changes

| Old analysis assumed | `run_session_unified` writes | Consequence |
|---|---|---|
| MAT v5/v7, read with `scipy.io.loadmat` | MAT v7.3 (HDF5) | reader built on `h5py` |
| 9 rows in a fixed order, 20 kHz, double | 14 rows named in `params.data_rows`, rate in `params.acq.SampleRate` (10 kHz now), single | rows resolved by name; every window given in ms |
| row 1 = absolute time | row 1 = time within the block, restarting each block | global time rebuilt from `params.blockStartIdx` |
| stimulus found by detecting LED pulse trains, or from `allRandomizedStimOrders` | `stimTable`: block, onset, offset, duration, amplitude, randomized or window, shams included | events are read; the LED monitor channel becomes a check |
| Phantom TTL on a patchable channel | `phantom_fsync` (frame clock) and `phantom_recording` (gate) channels; `phantom` struct with mode, window, trigger sample, gate on/off, files, file count | frame times computed per mode (step 1) |
| Basler trigger in row 9 | `basler_trigger`, `basler_shutter`; `baslerInfo` with frames written, dropped, expected | frame counts reconciled before any frame gets a time |
| visual stimulus assumed (`sin(2*pi*0.05*t)`) | `arena_x`, `arena_y` recorded; `params.visual` | stimulus measured |
| metadata in the file name | `params.meta`: experiment, genotype, fly, trial, regime, positions, visual type, CO2, notes | manifest built from metadata |

## 3. The pipeline at a glance

```
<base>.mat ──► 0 index ───► 0_manifest.csv              one row per session; you edit `include`
           ──► 1 sync ────► 1_sync/<base>_events.csv
                            1_sync/<base>_frames_phantom.csv     if the Phantom recorded
                            1_sync/<base>_frames_basler.csv      if the Basler cameras ran
<base>_PhantomCamera.xlsx ┐
<base>_TopCamera.csv ─────┴► 2 signals ► 2_signals/<base>_spiracle_frames.csv
                                         2_signals/<base>_wing_frames.csv
                                         2_signals/<base>_combined.csv    all signals, one grid
                             3 epochs ─► 3_epochs/<base>_epochs.csv
                                         3_epochs/<base>_epoch_metrics.csv
                             4 summary ► 4_summary/<analysis>/<group>/*.csv, *.svg, *.png
```

Each step also writes `<base>_<step>.json` (counts, warnings, parameters used, code
version) and one PNG for a quick visual check. A step is skipped when its outputs are
newer than its inputs; `--force` reruns it.

How each situation is handled:

| Situation | What happens |
|---|---|
| No Phantom, or the recording failed | all steps run on the analyzer signals; spiracle columns absent |
| Phantom in `framesync`, regular external clock | frame time = its F-Sync edge |
| Phantom in `framesync`, device-triggered (irregular) clock | same rule; gaps longer than `max_gap_s` are left empty, not interpolated |
| Phantom in `fixed_fps` (internal clock) | frame time from trigger time, fps and post-trigger frames |
| No wing-tracking file | camera amplitude and flight power absent; analyzer WBA still gives % change |
| Immobilised fly (`visual.mode = none`) | flight signals ignored, spiracle only |
| Opto randomized, windows, both, shams | every `stimTable` row is an event; the config selects and groups them |
| Oscillating visual stimulus | cycles taken from the measured arena Y signal |
| Several blocks | one global time axis; events and frames carry `block` |
| Phantom recorded in several blocks | one frame table per recorded block |

## 4. The steps

### Step 0: index

In: the folder of `<base>.mat` files. Out: `0_manifest.csv`.

One row per session with the metadata (`params.meta`), a `fly_id` (date + experiment +
genotype + fly number, all from the metadata: the genotype is no longer in the file
name), what was acquired (rate, blocks, opto mode and durations, visual mode, Phantom
mode and window, Basler frames written vs expected), which companion files were found, and
the acquisition problems that can be derived from the file (too few camera frames, a
Phantom recording that is missing or empty). Two columns are yours: `include` and
`exclude_reason`. They replace deleting bout files and renaming folders with `_Y`.
Per-trial parameter overrides (for example the occlusion threshold) are extra columns here.
Re-running the step adds new sessions and keeps your edits.

### Step 1: sync (when did everything happen)

In: `.mat` only. Out: `1_sync/`.

**Events** (`_events.csv`: `event_id, kind, block, source, onset_s, offset_s, duration_ms,
amplitude_V, sham, led_onset_s, led_offset_s`). Opto events come from `stimTable`,
converted to global time. Each is checked against the LED monitor channel; a disagreement
is reported, not silently fixed. For oscillating visual sessions the arena Y voltage is
decoded (unwrap the stepped position, slope = velocity, as `session_overview.m` does), a
sinusoid is fitted, and each stimulus period becomes a `visual_cycle` event. Cue beeps
(`params.cue_beep_played_s`, the prompts for switching CO2 by hand) become `cue` events,
so windows can be cut around them like around any other event; their time is when the
beep started, not when the hand acted.

**Phantom frame clock** (`_frames_phantom.csv`: `frame, time_s, block, clock, ifi_ms`),
chosen from `phantom.mode`, overridable in the config:

- `fsync` (framesync, regular or device-triggered): rising edges of `phantom_fsync`
  (threshold 1.5 V; debounce 2 ms, capped at half the median edge interval so fast clocks
  are not thinned). Edges up to `rec_off` are candidates and the saved frames are the
  **last M** of them: the end-anchored rule of the old Step 1. M is the row count of the
  measurement file when it exists, else `phantom.file_count`. Three checks go into the
  report: the number of edges between the trigger and `rec_off` must equal the camera's
  post-trigger frames (`aqParams_readback.PTFrames`); the first kept frame must lie no
  more than one frame interval before `rec_on`; and the interval distribution is listed
  with the count of doubled and skipped pulses. More frames than edges stops the session
  with a message, since no rule can then place the frames.
- `fixed_fps` (internal clock): no per-frame edge is recorded, so
  `t_i = t_trigger + (i - i_trigger) / fps`, with `i_trigger = M - post_trigger_frames`
  for a trigger at the end (the old immobilised-fly rule) or 0 for a trigger at the start,
  and `t_trigger` from `phantom.trigger_sample_idx`. The one-frame uncertainty is stated
  in the report and `rec_off` is used as a cross-check.

**Basler frame clock** (`_frames_basler.csv`: `frame, time_s, block`): frame k is the k-th
rising edge of `basler_trigger` (old rule). The video normally holds more frames than
there are recorded edges, because the trigger counter keeps running for about 0.4 s
after the analog recording of a block has ended (8,035 frames against 7,995 edges in the
sessions of section 9). Those tail frames have no recorded time and are dropped. In a
one-block session this is exact. With several blocks the tail frames sit between blocks
and their number per block is not recorded, so frames of later blocks could be placed
only to within a frame or two; such sessions are flagged until the acquisition script
records the frame count at each block boundary (a small change, see section 9). Fewer
frames than edges means frames were dropped: the `basler_shutter` pulses (one per
exposure actually taken) are used when their count matches the video, and anything else
is flagged rather than guessed.

### Step 2: signals (one table per session)

In: step-1 files, the `.mat`, and the measurement files that exist. Out: `2_signals/`.

- `_spiracle_frames.csv` (`frame, time_s, raw_roi, raw_ref, normalized_intensity,
  occluded, rescaled_intensity`): the ImageJ measurements (`<base>_PhantomCamera.xlsx`)
  joined to their frame times, occlusion filter, rescaling (definitions in section 5).
- `_wing_frames.csv` (`frame, time_s, left, right, wingbeat_amplitude`): the Benifly
  output (`<base>_TopCamera.csv`) joined to its frame times.
- `_combined.csv`: every signal on one uniform grid (`grid_hz`, default 1 kHz) covering the
  whole session. It keeps the old column names so old notebooks can still read it:
  `time_s, rescaled_intensity, wingbeat_amplitude, wingbeat_frequency,
  inferred_flight_power, stimulus_sine`, and adds `block, wba_left_v, wba_right_v, wba_v,
  opto_on, stimulus_velocity, arena_x`. Camera-derived columns are empty outside their
  coverage and missing altogether when the modality is absent.

### Step 3: epochs (cut and measure, still per session)

In: `_combined.csv` and `_events.csv`. Out: `3_epochs/`.

`_epochs.csv` is a long table (`epoch_id, kind, t_rel_s`, signals). Three kinds:

- `opto`: for every selected event, onset - `pre_s` to offset + `post_s` (5 s and 5 s),
  time relative to onset, plus the baseline-normalised wingbeat columns.
- `cycle`: every complete stimulus period inside the analysis window, time within cycle.
- `window`: named absolute windows from the config (for example 10 to 70 s, or first and
  last cycle), used for means, correlations and peak/trough.

`_epoch_metrics.csv` holds every number that depends on one session only: per opto event
the baseline, stimulus and post means of each signal; per cycle and signal the lock-in
amplitude, phase, delay, variance explained, cross-correlation delay and harmonic ratio;
per window the means, Pearson r values and top/bottom-10 % statistics; per trial the
circular-mean phase, coherence gate and rise/fall times.

### Step 4: summaries (across trials and flies)

In: all step-3 files and the manifest (only rows with `include`). Out: `4_summary/`.
Each analysis is one function registered by name; the config lists which to run.

- **4A opto**: grouped by genotype, duration, amplitude, source and any manifest column
  you name. Mean ± SEM traces on a 100 Hz grid over the range common to all traces,
  fraction of traces with the stimulus on, n. Figures: the stacked peristimulus figure
  (stimulus strip + one panel per available signal) and the dual-axis wingbeat figure
  (WBF with WBA change in %), individual traces drawn faintly behind the mean.
- **4B oscillation**: window summary, cycle-folded summary, correlation table and paired
  window comparison, peak/trough comparison, lock-in tables (`per_cycle`, `per_trial`,
  `summary_by_response`), rise/fall statistics, phase-averaged figure and the three
  raincloud figures.
- **4C comparison**: two conditions defined by any manifest column (30 vs 60 min, CO2 on
  vs off, sp1 vs sp2), paired by fly: window means, paired tests, spiracle-flight
  correlations, trace overlays.

## 5. Analyses carried over, with their definitions

| # | Analysis (old location) | Definition kept | New home |
|---|---|---|---|
| 1 | TTL edges (Step 1, blocks 2 and 5) | rising edge of `V >= 1.5`, 2 ms debounce | step 1 |
| 2 | Phantom frame times (block 2) | last M edges at or before `rec_off` (+1 sample) | step 1 |
| 3 | Wingbeat frequency | 100 × volts = Hz | step 2 |
| 4 | Occlusion filter (block 2.5) | centred rolling median over 51 frames (`min_periods = 1`); frame flagged when `abs(raw - median) / median > 0.075` on the ROI or the reference trace; medians below 50 skipped; flagged frames set to NaN | step 2, threshold overridable per trial |
| 5 | Aperture rescaling (block 3) | `(x - p1) / (p99 - p1)` over the valid frames of the session, no clipping | step 2 |
| 6 | Camera wingbeat amplitude (block 5) | `LeftWing + RightWing + 3.1416` rad | step 2 |
| 7 | Grid merge (block 6) | linear interpolation, empty outside coverage | step 2 |
| 8 | Inferred flight power (block 6) | `(C_pro (Φ/2)^3 n^3 + C_ind (Φ/2)^-0.5) × 10/3`, `C_pro = 1.44e-7`, `C_ind = 10.5`, empty where Φ or n is missing or ≤ 0 | step 2 |
| 9 | Peristimulus window (Step 2A) | onset - 5 s to offset + 5 s, time relative to onset, `opto_on` | step 3 |
| 10 | Wingbeat baseline normalisation (wingbeat-only notebooks) | baseline -2 to 0 s; ΔWBF = WBF - baseline mean; WBA % = WBA / baseline mean × 100, plotted as change from 100 | step 3 |
| 11 | Peristimulus summary (Step 3A) | 100 Hz grid over the intersection of ranges; mean ± SEM; shading to the median offset | 4A |
| 12 | Oscillation summary (Step 2B, block 8) | window mean ± SEM, 100 Hz grid | 4B |
| 13 | Cycle folding (2B, block 9) | each period folded onto 0 to period | 4B |
| 14 | Pearson r (2B, block 10) | spiracle vs amplitude, frequency, power; stimulus vs each of the four signals; per window; needs ≥ 3 finite pairs | step 3 → 4B |
| 15 | Paired window comparison (2B, block 10b) | paired t, Wilcoxon (exact for n ≤ 25), mean difference, SEM, 95 % CI, Cohen's dz | 4B |
| 16 | Peak, trough, swing (2B, block 11) | mean of the top 10 % and of the bottom 10 % of samples, and their difference | step 3 → 4B |
| 17 | Lock-in (Step 3B, block 4) | `a = 2 mean(y cos ωt)`, `b = 2 mean(y sin ωt)`, `R = hypot(a, b)`, `φ = atan2(a, b)`, delay `= -φ/ω`, variance explained `= R^2 / (2 var y)`; cycle usable when ≥ 90 % finite; circular cross-correlation delay; `P(2f)/P(f)`; optional phase-shuffle p | step 3 |
| 18 | Trial aggregation and gate (3B, block 6) | circular mean of cycle phases; trial counts as tracking when mean variance explained ≥ 0.05; rise (10→90 %) and fall (90→10 %) times on the cycle-averaged trace, levels from its own min and max | step 3 |
| 19 | Phase-averaged figure, rainclouds, tests (3B, blocks 8-11) | z-score within trial; delay raincloud on all trials; rise/fall on gated trials, frequency excluded; paired t, Wilcoxon (n ≥ 6), Shapiro on the differences | 4B |
| 20 | Condition comparison (Step 2C) | per-trial mean in a window (10 to 70 s), paired by fly, Wilcoxon and paired t (n ≥ 5), spiracle-flight r (≥ 10 samples), overlays | 4C, any two conditions |
| 21 | Immobilised-fly peristimulus | -2 to +5 s around each onset, epochs averaged per fly, grand mean ± SEM; rescaling without the occlusion filter | 4A with `fixed_fps` timing and `occlusion: off` |
| 22 | Internally-triggered video cleaner | occlusion filter (threshold 0.05) and rescaling, time = frame / fps | the same spiracle functions, callable on a recording that has no `.mat` |
| 23 | Plot style | Arial, editable SVG text, 300 dpi; stimulus colour by effector | `plots.py` |

Not carried over unless you ask: the 10-30 s vs 50-70 s correlation/AUC table of the
legacy notebook, and the MATLAB `summarize_*` "approximate power" `(WBA × WBF)^3`.

## 6. Deliberate changes from the old behaviour (please confirm each)

1. **Stimulus timing** comes from `stimTable`, verified against the LED monitor. All events
   are analysed: window stimuli (which the MATLAB `summarize_*` scripts excluded and which
   are now the standard opto stimulus), randomized stimuli and shams. Old Step 2A kept only
   the longest pulse train of a trial.
2. **Wingbeat frequency** is the full-rate analyzer channel with a 5 ms moving average
   (the rule of the wingbeat-only notebooks), available for the whole trial. Old Step 1
   sampled it at the Phantom frames and interpolated.
3. **Grid rate** of `_combined.csv`: 1 kHz by default instead of 20 kHz. This is the rate
   of the analysis table only, chosen so the files are small and can be opened; the `.mat`
   keeps the full acquisition rate. Every signal in the table is slow: spiracle frames
   arrive about 230 times a second, wing frames 100 times, and wingbeat frequency changes
   over tens of milliseconds. I expect the numbers that follow (lock-in, r, percentiles)
   to be unchanged within rounding; milestone 2 measures that instead of assuming it.
   `grid_hz: null` keeps the acquisition rate. EMG never passes through this table as a
   waveform: spikes are to be detected on the raw trace at the acquisition rate
   (section 8).
4. **Whole-trial coverage**: analyzer and camera amplitude signals are kept for the whole
   recording, not only inside the Phantom window.
5. **N is flies.** Events are averaged within a trial, trials within a fly, flies within a
   group; SEM uses the sample SD (ddof = 1). Old Step 3A used N = trials; the wingbeat-only
   notebooks used ddof = 0 and treated every `.mat` as a separate fly. The fly identity now
   comes from the metadata. `unit: trial` restores the old count.
6. **Oscillation reference** is the measured arena Y velocity, and cycles are whichever
   complete periods lie inside the analysis window. The old code assumed a sine with zeros
   at 20, 40, 60, 80 s and fixed windows 20-40 and 60-80 s; the current standard trial
   (62 s, Phantom 20-60 s) holds two cycles, so "first vs last cycle" replaces those windows.
   The modelled sine stays available as a fallback and its offset from the measured one is
   reported.
7. **Lock-in** is computed as a least-squares fit of `[1, cos, sin]`. For a complete cycle
   it equals the old projection; for a cycle with occluded gaps it removes the leakage of
   the mean into the estimate.
8. **Gaps**: camera signals exist only at frame times, so to sit in one table with the
   DAQ signals the values between frames are filled in with straight lines between
   neighbouring frames (the old Step 1 did the same). Frames removed as occluded are
   bridged the same way. New: a hole longer than `max_gap_s` (default 0.5 s) is left empty
   instead of bridged, so a long run of occluded frames, or a stretch in which the
   wingbeat-driven frame clock stopped, cannot appear as a straight line that looks like
   data.
9. **Trial exclusion** through the manifest `include` column instead of deleting files or
   renaming folders.

New, optional, off unless useful to you: a `flying` flag from the analyzer frequency to
mark flight stops; a per-fly scalar table for opto (baseline, stimulus, post means) to
support statistics; for device-triggered sessions, the wingbeat phase of every Phantom
frame from the Hutchen channel, as a check that frames stayed phase-locked.

## 7. Where the code lives

Proposed: this repository, new folder `pipeline/`, developed on branch
`claude/wizardly-cerf-mjqbp3` until you have reviewed it. The existing EMG notebooks stay
at the repository root, untouched. (Note that `.gitignore` here ignores any folder named
`legacy/`, so nothing kept in the repository may be given that name.)

```
pipeline/
  README.md          install, run, file formats
  pyproject.toml     `pip install -e pipeline`, so notebooks import it from anywhere
  flightarena/
    config.py        defaults, YAML loading, per-trial overrides; unknown keys are errors
    session.py       read <base>.mat: data by channel name, rate, blocks, stimTable, phantom, baslerInfo, meta
    ttl.py           edges, debounce, gates, pulse trains
    sync.py          events, Phantom and Basler frame clocks, visual-stimulus decoding
    streams.py       per-frame tables (spiracle xlsx, wing csv): read, clean, attach to a clock
    signals.py       analyzer signals, power model, uniform-grid merge
    epochs.py        opto / cycle / window epochs, baseline normalisation
    metrics.py       lock-in, correlations, peak/trough, rise/fall
    stats.py         mean ± SEM, hierarchical averaging, paired tests, circular statistics
    plots.py         plot style and the standard figures
    steps.py         step0_index ... step4_summary, and run(config, steps)
  configs/           example_opto.yaml, example_oscillation.yaml, example_wingbeat_only.yaml
  notebooks/         run_pipeline.ipynb (one cell per step), inspect_session.ipynb (interactive zoom)
  tests/             unit tests, old-vs-new parity tests, synthetic session generator
```

Run from a terminal (`python -m flightarena run config.yaml --steps 0-4`) or from
`run_pipeline.ipynb`. Dependencies: numpy, scipy, pandas, matplotlib, h5py, pyyaml,
openpyxl.

On your computers: clone the repository to a local disk and update it with `git pull`.
Keeping the working copy inside Google Drive and copying it into git (the current
`sync_from_drive.ps1` route) is slow and can overwrite newer work. Raw data stays where it
is; pipeline output goes to a separate `out_dir` so the raw folders remain read-only.

GitHub pages to update once the pipeline is merged:

1. `README.md` of this repository (its front page): add the unified pipeline at the top
   with a link to `pipeline/README.md`, and keep the EMG instructions below as the
   published version. Its "Repository contents" table is out of step with the repository
   and should be corrected at the same time: it names six files that are not there
   (`Step4_averaging_and_plot.ipynb`, `Step4_no_EMG_plotting.ipynb`,
   `step_mat_to_summary_no_EMG.ipynb`, `analyze_paired_6col.ipynb`,
   `append_stimulus_sine.ipynb`, `tiff_trace_overlay.ipynb`) and omits seven that are
   (`Step4A_`, `Step4B_`, `Step5_`, `Step6_` notebooks, `convert_binary_to_mat.ipynb`,
   `mat_to_summary_noEMG_step1.ipynb`, `spiracle_helper_functions_legacyEMG.py`).
2. `README.md` of Spiracle_Imaging, section "Related repository": say that sessions from
   `run_session_unified` are analysed with the new pipeline and that its notebooks remain
   the published version for the 9-channel, 20 kHz data.
3. flight_arena_matlab has no README: add a short one naming the output files and linking
   here, and update the header comment of `run_session_unified.m` that says window stimuli
   are excluded from analysis.
4. The "About" line of this repository on GitHub.

## 8. Room for later

- **EMG**: the reader already exposes the `EMG` channel at the acquisition rate, and
  nothing in the pipeline resamples it. Spike detection would be one new module that works
  on that raw trace and writes spike times and amplitudes as a table (`_spikes.csv`) in
  step 2, plus a spike-rate column in `_combined.csv`; steps 3 and 4 then work on it
  unchanged. How faithfully a spike is recorded is decided at acquisition
  (`acq.SampleRate`: 10 kHz now, up to 19.2 kHz with 13 channels), not by the pipeline.
- **Other per-frame measurements** (side camera, a second ROI): one entry in the config
  naming the file suffix, the clock it belongs to and its columns.
- **ROI intensity straight from the TIFF folder** instead of the manual measure-and-export
  step.

## 9. Checked against two real sessions

Two sessions of 2026-12-25 (80 s, one block, opto window at 73-75 s, Phantom in
`framesync` on the wingbeat-driven clock, both Basler cameras) were read with a prototype
of the reader.

- **File format**: as section 2 describes. The files were written by a newer acquisition
  script than the one on GitHub (its text is stored in `params.script_text`): the genotype
  is no longer part of the file name, cue beeps are recorded, and the TIFFs are named
  `<time stamp>_PhantomCamera_<frame>.tif` (`phantom.file_stem`).
- **Stimulus**: `stimTable` and the LED monitor agree to one sample.
- **Phantom frame clock**: pulses 3.2 ms wide, one per wingbeat. In one session 18,306
  clock intervals span 18,306 wingbeats counted from the Hutchen signal; in the other one
  beat was skipped; neither has a doubled pulse. Exactly 10 pulses fall between the
  trigger and the end of the Recording gate, equal to the camera's post-trigger setting,
  which confirms the end-anchored rule. The folders hold one file more than there are
  pulses inside the gate (16,175 vs 16,174 and 15,798 vs 15,797): anchored from the end,
  the first frame sits on the pulse 1 to 2 ms before the gate rises. The row count of the
  measurement table decides whether that first frame exists; every later frame gets the
  same time either way.
- **Frame clock vs wingbeat phase**: locked to within about 5 degrees (circular SD), with
  shifts of 20 to 50 degrees whenever the wingbeat amplitude drops, including during the
  opto pulse. The optional phase check of section 6 would report this per frame.
- **Basler**: 8,035 frames in each video, 7,995 trigger pulses recorded (see step 1). The
  shutter line is high when idle and low while the camera exposes: it falls with the
  trigger and rises 9 ms later, so exposures are counted on its falling edge.
- **Wingbeat frequency channel**: `100 × volts` reads 1.29 % above the wingbeat rate
  counted from the Hutchen signal, by the same factor in both sessions. The conversion
  factor becomes a config value (default 100, the old rule).
- **Analyzer amplitude channels** go above the nominal 10 V input range in up to about
  1 % of the samples of a session, and clip at 10.89 V in a few hundredths of a percent.
- **EMG channel**: no electrode in these sessions, so spike shape could not be measured.

Suggested change to `run_session_unified.m`: store each camera's `FramesAcquired` at the
start and end of every block. Frames can then be placed exactly in sessions with more
than one block.

## 10. Verification and order of work

- Unit tests on synthetic signals for every module.
- Parity tests: the old functions (occlusion filter, rescaling, power, lock-in, rise/fall,
  mean ± SEM, paired statistics) are copied verbatim into the tests and the new code must
  reproduce them on the same input wherever section 6 does not announce a change.
- End-to-end test on the two sessions of section 9, and on further examples as they
  arrive (section 11).

Milestones, each pushed to the branch for you to look at:

1. Reader, step 0 and step 1, with the sync QC figure.
2. Step 2 and the parity tests.
3. Step 3 and 4A (opto).
4. 4B (oscillation) and 4C (comparison).
5. README, example configs, notebooks.

## 11. What I need from you

Settled in the first review round:

- The companion files are unchanged: `<base>_PhantomCamera.xlsx` from ImageJ (ROI in
  column B, reference in D, ratio in E) and `<base>_TopCamera.csv` from Benifly (`Frame`,
  `LeftWing`, `RightWing`).
- Sessions recorded in September 2026 or earlier do not go through the new pipeline.
- The frame-clock pulses are wide (3.2 ms measured) and frames are taken on the rising edge.

Answered in the second round:

1. Home of the code: this repository, under `pipeline/`.
2. The nine points of section 6: all accepted.
3. The opto pulse at the end of the Phantom recording is a reference that closes the
   spiracle completely, not a response to analyse. Such a pulse now gets the role
   `reference` (section 12).
4. Section 5: no change was requested.
5. No ImageJ or Benifly tables exist yet for the new sessions. Steps 2 to 4 were built and
   tested on synthetic sessions and on stand-in tables; real tables remain to be tried.

## 12. As built: where the code departs from this plan

- **Number of Phantom frames (step 1).** The plan took it from the rows of the ImageJ
  table. Built: from the count of saved files stored in the session, cross-checked against
  the Recording gate (the gate holds the clock edges inside it plus the one before it, as in
  both real sessions). Step 1 therefore reads only the `.mat`. Step 2 requires the table to
  have one row per saved frame and stops the session with a message otherwise, because
  which frames are missing cannot be known; `spiracle.covers: first` or `last` states it.
- **Reference pulse.** The events table has a `role` column. An opto event that ends
  together with the Phantom recording is a `reference`: kept out of the stimulus summaries
  (`summary.roles`), and usable as the zero of the aperture scale
  (`spiracle.rescale.zero: reference`). The default zero stays the 1st percentile.
- **When a step reruns.** Not "outputs older than inputs" but: its settings, or the size or
  time stamp of an input file, differ from what its report recorded. This also notices a
  table that was copied in with an old date.
- **Epochs are on a regular grid** of time relative to their event, 0 exactly at the event.
  A measured cycle start rarely falls on a sample; cutting rows would have left the first
  point of every cycle average without data.
- **Step 4 runs whatever the sessions allow**; there is no list of analyses to switch on.
  Output folders are `4_summary/<group>/...`, not `4_summary/<analysis>/<group>/`.
- **Fly-level lock-in** combines the trials of a fly the way a trial combines its cycles
  (circular mean of phases, mean variance explained, rise and fall on the mean trace).
- **The phase-shuffle p-value is not carried over** (row 17 of section 5). Shuffling phases
  keeps the amplitude at the stimulus frequency, so on a complete cycle every surrogate
  equals the data and the p-value was rounding noise; a test demonstrates it. A Rayleigh
  test of the units' phases is reported instead.
- **One threshold for paired tests** (`summary.min_pairs`, default 5) in place of the 2, 5
  or 6 of the individual notebook cells (rows 15, 19, 20).
- **Condition comparison (4C)** compares every measurement of the named window, including
  the correlations with the spiracle; it draws paired means, not trace overlays (group
  traces per condition come from adding the condition to `summary.group_by`).
- **Not built:** the optional `flying` flag; special handling of the analyzer columns for
  an immobilised fly (they are written and can be ignored). Built from the optional list:
  the per-fly scalar table for opto, and the wingbeat phase of every frame, to which a
  check of the analyzer's frequency reading against the frame rate was added.
- **Multi-block Basler frames** remain approximate after block 1, as section 4 describes;
  the suggested change to `run_session_unified.m` (section 9) still stands.

## 13. Added after the first build (version 0.2): wingbeats from the raw Hutchen signals

Checking the two real sessions showed that the analyzer's frequency output reads 1.3 % above
the true wingbeat frequency and follows it about 0.13 s late, while wingbeats counted from the
raw Hutchen signals match the wingbeat-driven frame clock beat for beat. Decided in review:

- **Wingbeat frequency** is counted from the Hutchen signals by default (5 beats over the time
  they took); the analyzer reading stays selectable (`signals.wbf_source`) and both are written.
  Step 1 lists every wingbeat in `<base>_wingbeats.csv`.
- **Flying flag** from the same beats: regular beats with enough swing on either wing. No lower
  frequency limit at 100 Hz; a smaller swing alone is not a stop; both wings are used. The flag
  only marks, with two optional settings to blank signals or leave out epochs.
- A wing-tracking verdict will be combined with it (flying only if both agree) once it is
  known how the Benifly output marks such frames.
- Sessions with several blocks are, in practice, not recorded; the approximate placing of
  Basler frames after block 1 (section 4) therefore has no practical weight.

What is still needed from the rig is listed in `pipeline/README.md` ("Still needed to finish
checking").

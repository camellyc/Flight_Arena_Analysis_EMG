"""The steps of the pipeline. Each reads the files of the step before it and writes its own
under out_dir, with a JSON report beside them."""
from __future__ import annotations

import datetime
import fnmatch
import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots, sync, wingbeats
from .config import Config, load_config, with_overrides
from .session import Session, per_block

FOLDERS = {1: "1_sync", 2: "2_signals", 3: "3_epochs", 4: "4_summary"}
NAMES = {1: "sync", 2: "signals", 3: "epochs"}
# The settings each step reads. A step runs again when one of them, or one of its input files, changes.
SETTINGS = {1: ["channels", "ttl", "events", "phantom", "visual", "wings", "signals", "wingbeats", "flying"],
            2: ["channels", "spiracle", "wings", "signals", "visual"],
            3: ["epochs", "metrics"]}
USER_COLUMNS = ["include", "exclude_reason"]


# ------------------------------------------------------------------------------- files
def out_path(cfg, step: int, base: str, suffix: str) -> Path:
    folder = Path(cfg.out_dir) / FOLDERS[step]
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{base}{suffix}"


def table_path(cfg, base: str, which: str, block: int | None = None) -> Path:
    """The ImageJ ('spiracle') or Benifly ('wings') table of a session. With `block`, the table of
    one of several Phantom recordings: <base>_PhantomCamera_block<N>.xlsx."""
    suffix = Path(cfg[which]["suffix"])
    tag = "" if block is None else f"_block{block}"
    return Path(cfg.tables_dir) / f"{base}{suffix.stem}{tag}{suffix.suffix}"


def spiracle_tables(cfg, sess: Session) -> dict[int, Path]:
    """{block: path} of the spiracle table of every block the Phantom recorded (existing or not)."""
    blocks = sess.phantom_blocks
    return {b: table_path(cfg, sess.base, "spiracle", b if len(blocks) > 1 else None) for b in blocks}


def inputs(cfg, step: int, base: str) -> list[Path]:
    """The files a step reads."""
    mat = Path(cfg.data_dir) / f"{base}.mat"
    if step == 1:
        return [mat]
    if step == 2:
        tables = list(Path(cfg.tables_dir).glob(f"{base}{Path(cfg.spiracle.suffix).stem}*")) + [table_path(cfg, base, "wings")]
        return [mat, *sorted(tables), out_path(cfg, 1, base, "_sync.json")]
    return [out_path(cfg, 2, base, "_signals.json")]


def _clean(obj):
    """Make a report JSON-safe: numpy types to Python, NaN to null."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def depends_on(cfg, step: int, base: str) -> dict:
    """What the result of a step depends on: the version of this package, the step's settings, and
    the size and time stamp of its inputs."""
    from . import __version__
    files = {f.name: [f.stat().st_size, f.stat().st_mtime_ns] if f.exists() else None for f in inputs(cfg, step, base)}
    return _clean({"flightarena": __version__, "settings": {k: cfg[k] for k in SETTINGS[step]}, "inputs": files})


def write_report(cfg, step: int, base: str, **content) -> None:
    """<base>_<step>.json: what the step found, and what it depended on."""
    report = {"created": datetime.datetime.now().isoformat(timespec="seconds"), "step": step, "base": base,
              **_clean(content), "depends_on": depends_on(cfg, step, base)}
    out_path(cfg, step, base, f"_{NAMES[step]}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


def is_current(cfg, step: int, base: str) -> bool:
    """True when the step has already run with this version, the same settings and the same input files."""
    report = out_path(cfg, step, base, f"_{NAMES[step]}.json")
    try:
        return json.loads(report.read_text(encoding="utf-8")).get("depends_on") == depends_on(cfg, step, base)
    except (OSError, json.JSONDecodeError):
        return False


# ------------------------------------------------------------------------------- step 0
def describe(sess: Session, cfg) -> dict:
    """One manifest row: who, what was acquired, which tables exist, what went wrong."""
    p, meta, ph = sess.params, sess.meta, sess.phantom
    date = str(p.get("start_time", ""))[:10]
    stims = ", ".join(f"{'window' if r.source == 2 else 'randomized'} {r.duration_ms:g} ms at {r.onset_global_s:g} s"
                      for r in sess.stim_table.itertuples())
    problems, recorded = [], sess.phantom_blocks
    if ph and str(ph.get("init_error", "")):
        problems.append(f"Phantom init failed: {ph['init_error']}")
    for b in recorded:
        count = per_block(ph.get("file_count", np.nan), b)
        if not np.isfinite(count) or count == 0:
            problems.append(f"Phantom block {b}: nothing saved")
        if not np.isfinite(per_block(ph.get("rec_on_time_s", np.nan), b)):
            problems.append(f"Phantom block {b}: Recording gate never rose")
    frames = {}
    for cam, info in sess.basler.items():
        if isinstance(info, dict) and "frames" in info:
            frames[cam] = int(info["frames"])
            if info["frames"] < 0.9 * info.get("expected_frames", 0):
                problems.append(f"{cam} camera: {int(info['frames'])} of {int(info['expected_frames'])} frames")
    tables = spiracle_tables(cfg, sess)
    return {
        "base": sess.base, "date": date, "experiment": meta.get("experiment_name", ""), "genotype": meta.get("genotype", ""),
        "fly": str(meta.get("flyNumber", "")), "trial": str(meta.get("trialNum", "")),
        "fly_id": f"{date}_{meta.get('experiment_name', '')}_{meta.get('genotype', '')}_Fly{meta.get('flyNumber', '')}",
        "stimulus_regime": meta.get("stimulus_regime", ""), "stimulus_position": meta.get("stimulus_position", ""),
        "phantom_position": meta.get("phantom_position", ""), "visual_stim_type": meta.get("visual_stim_type", ""),
        "co2": meta.get("carbon_dioxide", ""), "notes": meta.get("notes", ""),
        "fs_hz": sess.fs, "blocks": sess.n_blocks, "trial_length_s": sess.trial_length,
        "opto_mode": p.get("opto", {}).get("mode", ""), "stimuli": stims, "visual_mode": p.get("visual", {}).get("mode", ""),
        "phantom": f"{ph.get('mode', '')} {np.round(np.atleast_1d(ph.get('window_s', [])), 3).tolist()}" if recorded else "",
        "phantom_frames": int(np.nansum(np.atleast_1d(ph.get("file_count", np.nan)))) if recorded else 0,
        "top_frames": frames.get("top", 0), "side_frames": frames.get("side", 0),
        "spiracle_table": bool(tables) and all(t.exists() for t in tables.values()),
        "wing_table": table_path(cfg, sess.base, "wings").exists(),
        "problems": "; ".join(problems), "include": True, "exclude_reason": "",
    }


def step0_index(cfg) -> pd.DataFrame:
    """List the sessions of data_dir in 0_manifest.csv. Rows already there keep what you typed:
    `include`, `exclude_reason` and any column you added (per-session settings, conditions)."""
    patterns = [cfg.sessions] if isinstance(cfg.sessions, str) else list(cfg.sessions)
    files = sorted({f for pat in patterns for f in Path(cfg.data_dir).glob(pat) if not f.name.startswith("._")})
    if not files:
        raise FileNotFoundError(f"No sessions matching {patterns} in {cfg.data_dir}")
    rows = []
    for f in files:
        try:
            rows.append(describe(Session.load(f, data=False), cfg))
        except Exception as err:                       # not a session of this kind: list it, excluded
            rows.append({"base": f.stem, "problems": f"unreadable: {err}", "include": False, "exclude_reason": "unreadable"})
    new = pd.DataFrame(rows).set_index("base")
    path = Path(cfg.out_dir) / "0_manifest.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("base")
        for column in USER_COLUMNS + [c for c in old.columns if c not in new.columns]:
            kept = old[column].reindex(new.index)
            new[column] = kept.where(kept.notna(), new[column] if column in new else "")
    new.to_csv(path)
    return read_manifest(cfg)


def read_manifest(cfg) -> pd.DataFrame:
    path = Path(cfg.out_dir) / "0_manifest.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run step 0 first.")
    m = pd.read_csv(path, dtype=str, keep_default_na=False)
    m["include"] = m["include"].str.strip().str.lower().isin(["true", "1", "yes", "y"])
    return m


# ------------------------------------------------------------------------------- step 1
def step1_sync(cfg, base: str) -> dict:
    """Events, wingbeats and frame times of one session -> 1_sync/. Reads only the session file."""
    sess = Session.load(Path(cfg.data_dir) / f"{base}.mat")
    events, ev_report = sync.events(sess, cfg)
    beats, wb_report = wingbeats.detect(sess, cfg)
    if beats is not None and sess.has(cfg.channels.wbf):        # what the analyzer reads against the counted beats
        for info in wb_report["blocks"]:
            b = info["block"]
            info["analyzer"] = wingbeats.analyzer_check(sess.ch(cfg.channels.wbf, b) * cfg.signals.wbf_hz_per_volt, sess.fs,
                                                        beats[beats["block"] == b], cfg.wingbeats.frequency_beats, sess.block_offset(b))
    phantom, ph_report = sync.phantom_frames(sess, cfg, beats=beats)
    basler, bs_report = sync.basler_frames(sess, cfg)
    events.to_csv(out_path(cfg, 1, base, "_events.csv"), index=False, float_format="%.9g")
    for table, name in ((beats, "_wingbeats.csv"), (phantom, "_frames_phantom.csv"), (basler, "_frames_basler.csv")):
        path = out_path(cfg, 1, base, name)
        if table is not None:
            table.to_csv(path, index=False, float_format="%.9g")
        elif path.exists():
            path.unlink()
    warnings = ev_report["warnings"] + wb_report.get("warnings", []) + ph_report.get("warnings", []) + bs_report.get("warnings", [])
    plots.sync_figure(sess, cfg, events, phantom, ph_report, basler, bs_report, out_path(cfg, 1, base, "_sync"), warnings, wb_report, beats)
    write_report(cfg, 1, base, events=ev_report, wingbeats=wb_report, phantom=ph_report, basler=bs_report, warnings=warnings)
    return {"warnings": warnings}


# ------------------------------------------------------------------------------- step 2
def step2_signals(cfg, base: str) -> dict:
    """The ImageJ and Benifly tables on their frame times, and all signals on one grid -> 2_signals/."""
    from . import signals, streams
    sess = Session.load(Path(cfg.data_dir) / f"{base}.mat")
    sync_report = json.loads(out_path(cfg, 1, base, "_sync.json").read_text(encoding="utf-8"))
    events = pd.read_csv(out_path(cfg, 1, base, "_events.csv"))
    read = lambda name: pd.read_csv(f) if (f := out_path(cfg, 1, base, name)).exists() else None
    phantom, basler, beats = read("_frames_phantom.csv"), read("_frames_basler.csv"), read("_wingbeats.csv")
    report, warnings, spiracle, wings = {}, [], None, None

    tables = {b: f for b, f in spiracle_tables(cfg, sess).items() if f.exists()}
    if tables and phantom is not None:
        reference = [(e.onset_s, e.offset_s) for e in events[events["role"] == "reference"].itertuples()]
        parts = {b: streams.spiracle_frames(streams.read_spiracle_table(f, cfg), phantom[phantom["block"] == b], cfg, reference)
                 for b, f in tables.items()}
        spiracle = pd.concat([part[0] for part in parts.values()], ignore_index=True)
        report["spiracle"] = next(iter(parts.values()))[1] if len(parts) == 1 else {f"block {b}": part[1] for b, part in parts.items()}
        warnings += [f"block {b}: {w}" for b, part in parts.items() for w in part[1].pop("warnings")]
        spiracle.to_csv(out_path(cfg, 2, base, "_spiracle_frames.csv"), index=False, float_format="%.9g")
    elif phantom is not None:
        warnings.append("the Phantom recorded but there is no spiracle table: no aperture")

    wing_table = table_path(cfg, base, "wings")
    if wing_table.exists() and basler is not None:
        wings, report["wings"] = streams.wing_frames(streams.read_wing_table(wing_table, cfg), basler, cfg)
        wings.to_csv(out_path(cfg, 2, base, "_wing_frames.csv"), index=False, float_format="%.9g")
        expected = sync_report["basler"].get("n_video_frames")
        if expected is not None and report["wings"]["n_table_rows"] != expected:
            warnings.append(f"{report['wings']['n_table_rows']} rows in the wing table but {expected} frames in the video")
    elif basler is not None:
        warnings.append("the cameras ran but there is no wing table: no camera amplitude, no flight power")

    for name, table in (("_spiracle_frames.csv", spiracle), ("_wing_frames.csv", wings)):     # nothing stale left behind
        if table is None and (stale := out_path(cfg, 2, base, name)).exists():
            stale.unlink()
    combined = signals.combined_table(sess, cfg, events, spiracle, wings, sync_report["events"]["visual"], beats)
    combined.to_csv(out_path(cfg, 2, base, "_combined.csv"), index=False, float_format="%.8g")
    report["wingbeat_frequency_from"] = cfg.signals.wbf_source
    if "flying" in combined:
        report["share_flying"] = float(combined["flying"].mean())
        if report["share_flying"] < 1:
            warnings.append(f"the fly was not flying for {100 * (1 - report['share_flying']):.1f} % of the recording")
    plots.combined_figure(combined, events, spiracle, out_path(cfg, 2, base, "_combined"), base)
    write_report(cfg, 2, base, columns=list(combined.columns), grid_hz=cfg.signals.grid_hz or sess.fs, warnings=warnings, **report)
    return {"warnings": warnings}


# ------------------------------------------------------------------------------- step 3
def step3_epochs(cfg, base: str) -> dict:
    """Epochs of one session and their measurements -> 3_epochs/."""
    from . import epochs
    combined = pd.read_csv(out_path(cfg, 2, base, "_combined.csv"))
    events = pd.read_csv(out_path(cfg, 1, base, "_events.csv"))
    table, measured, flight = epochs.build(combined, events, cfg)
    table.to_csv(out_path(cfg, 3, base, "_epochs.csv"), index=False, float_format="%.8g")
    measured.to_csv(out_path(cfg, 3, base, "_epoch_metrics.csv"), index=False, float_format="%.8g")
    counts = table.groupby("kind")["epoch_id"].nunique().to_dict()
    warnings = [] if counts else ["no epochs: the session has no opto event, cue, visual cycle or named window"]
    if flight["left_out"]:
        warnings.append(f"{len(flight['left_out'])} epoch(s) left out, the fly flew for less than {cfg.epochs.min_flying:g} of them: "
                        + ", ".join(e["epoch_id"] for e in flight["left_out"]))
    if counts:
        plots.epochs_figure(table, events, out_path(cfg, 3, base, "_epochs"), base)
    write_report(cfg, 3, base, epochs=counts, warnings=warnings, **flight)
    return {"warnings": warnings}


# ------------------------------------------------------------------------------- runner
def run(config, steps=(0, 1, 2, 3, 4), force: bool = False, only: str | None = None, strict: bool = False) -> pd.DataFrame:
    """Run the given steps for every included session. `only` is a glob on the session name.
    A step that already ran with the same settings on the same inputs is skipped unless `force`.
    An error in one session is reported and the others carry on, unless `strict`.
    Returns the status table (also written to out_dir/status.csv)."""
    cfg = config if isinstance(config, Config) else load_config(config)
    manifest = step0_index(cfg) if 0 in steps else read_manifest(cfg)
    rows = manifest[manifest["include"]]
    if only:
        rows = rows[[fnmatch.fnmatch(b, only) for b in rows["base"]]]
    funcs = {1: step1_sync, 2: step2_signals, 3: step3_epochs}
    per_session = [s for s in (1, 2, 3) if s in steps]
    if per_session:
        print(f"{len(rows)} session(s) to process of {len(manifest)} in the manifest")
    status = []
    for row in rows.to_dict("records") if per_session else []:
        base, cfg_s, line = row["base"], with_overrides(cfg, row), {"base": row["base"]}
        for step in per_session:
            if not force and is_current(cfg_s, step, base):
                line[NAMES[step]] = "up to date"
                continue
            try:
                n = len(funcs[step](cfg_s, base)["warnings"])
                line[NAMES[step]] = "ok" if n == 0 else f"ok, {n} warning(s)"
            except Exception as err:
                if strict:
                    raise
                line[NAMES[step]] = f"ERROR: {err}"
                now = datetime.datetime.now().isoformat(timespec="seconds")
                with (Path(cfg.out_dir) / "errors.log").open("a", encoding="utf-8") as log:
                    log.write(f"\n=== {now} step {step} {base} ===\n{traceback.format_exc()}")
                break
        status.append(line)
        print("  " + base + "  " + "  ".join(f"{k}: {v}" for k, v in line.items() if k != "base"))
    status = pd.DataFrame(status)
    if len(status):
        status.to_csv(Path(cfg.out_dir) / "status.csv", index=False)
    if 4 in steps:
        from . import summary
        summary.run(cfg, manifest)
    return status

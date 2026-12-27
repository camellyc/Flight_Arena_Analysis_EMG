"""Per-frame tables from other programs: the ImageJ spiracle table and the Benifly wing table."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _column_index(letter: str) -> int:
    """Spreadsheet column letter -> 0-based position (A = 0)."""
    n = 0
    for c in str(letter).upper():
        n = n * 26 + ord(c) - 64
    return n - 1


def read_spiracle_table(path, cfg) -> pd.DataFrame:
    """ImageJ measurements, one row per saved Phantom frame: raw_roi, raw_ref and their ratio.
    Reading stops at the first empty ratio cell, so trailing notes in the sheet are ignored."""
    path, sp = Path(path), cfg.spiracle
    cols = {k: _column_index(v) for k, v in dict(sp.columns).items() if v}
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook
        wb = load_workbook(path, read_only=True, data_only=True)
        rows = list(wb.active.iter_rows(min_row=sp.first_row, max_col=max(cols.values()) + 1, values_only=True))
        wb.close()
        raw = pd.DataFrame(rows)
    else:
        raw = pd.read_csv(path, header=None, skiprows=sp.first_row - 1)
    raw = raw.reindex(columns=range(max(cols.values()) + 1))
    out = pd.DataFrame({name: pd.to_numeric(raw[i], errors="coerce") for name, i in cols.items()})
    if "ratio" not in out:
        out["ratio"] = out["roi"] / out["ref"]
    empty = np.flatnonzero(out["ratio"].isna().to_numpy())
    if len(empty):
        out = out.iloc[:empty[0]]
    if out.empty:
        raise ValueError(f"{path.name}: no measurements found from row {sp.first_row}")
    return out.rename(columns={"roi": "raw_roi", "ref": "raw_ref", "ratio": "normalized_intensity"}).reset_index(drop=True)


def occlusion_mask(raw_roi, raw_ref, window: int = 51, rel_thresh: float = 0.075, min_median: float = 50.0) -> np.ndarray:
    """Frames in which a wing or leg covers the spiracle: the raw ROI or the raw reference deviates
    from its centred rolling median by more than `rel_thresh` (relative). Both raw traces drop
    together in such a frame, so their ratio alone would not show it. Medians below `min_median`
    are not tested."""
    def deviates(x):
        x = np.asarray(x, dtype=float)
        med = pd.Series(x).rolling(window, center=True, min_periods=1).median().to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(med >= min_median, np.abs(x - med) / med, 0.0) > rel_thresh
    return deviates(raw_roi) | deviates(raw_ref)


def rescale(x, valid=None, low_pct: float = 1.0, high_pct: float = 99.0, zero: float | None = None):
    """(x - low) / (high - low), with low and high the given percentiles of the valid values
    (no clipping). `zero` replaces the low percentile when given. Returns (rescaled, low, high)."""
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x) if valid is None else (np.asarray(valid) & np.isfinite(x))
    low = float(np.nanpercentile(x[ok], low_pct)) if zero is None else float(zero)
    high = float(np.nanpercentile(x[ok], high_pct))
    return (x - low) / (high - low), low, high


def spiracle_frames(table: pd.DataFrame, frames: pd.DataFrame, cfg, reference=None) -> tuple[pd.DataFrame, dict]:
    """Join the ImageJ table to its frame times, flag occluded frames, rescale the aperture to 0-1.
    `reference` is a list of (start, stop) times of reference pulses, for rescale.zero = reference."""
    sp = cfg.spiracle
    m, k = len(table), len(frames)
    if m > k or (m < k and sp.covers == "all"):
        raise ValueError(
            f"{m} rows in the spiracle table but {k} saved frames. If the table holds only the first or the last "
            f"frames of the recording, set spiracle.covers to 'first' or 'last' for this session; if {m} is the "
            f"true number of saved frames, set phantom.n_frames to {m}.")
    frames = frames.iloc[:m] if sp.covers == "first" else frames.iloc[k - m:]
    warnings = [f"{m} rows in the spiracle table for {k} saved frames: matched to the {sp.covers} {m} frames"] if m < k else []
    out = pd.concat([frames.reset_index(drop=True), table.reset_index(drop=True)], axis=1)
    ratio = out["normalized_intensity"].to_numpy(dtype=float)
    occluded = np.zeros(len(out), dtype=bool)
    if sp.occlusion.enabled:
        occluded = occlusion_mask(out["raw_roi"], out["raw_ref"], sp.occlusion.window_frames,
                                  sp.occlusion.rel_thresh, sp.occlusion.min_median) & np.isfinite(ratio)
    valid = ~occluded & np.isfinite(ratio)
    in_ref = np.zeros(len(out), dtype=bool)
    for start, stop in reference or []:        # second half of the pulse: the spiracle has closed by then
        in_ref |= (out["time_s"] >= (start + stop) / 2).to_numpy() & (out["time_s"] <= stop).to_numpy()
    ref_level = float(np.median(ratio[valid & in_ref])) if (valid & in_ref).any() else None
    use_ref = sp.rescale.zero == "reference" and ref_level is not None
    scaled, low, high = rescale(ratio, valid, sp.rescale.low_pct, sp.rescale.high_pct, ref_level if use_ref else None)
    out["occluded"] = occluded.astype(int)
    out["rescaled_intensity"] = np.where(valid, scaled, np.nan)
    report = {"n_frames": len(out), "n_saved_frames": k, "n_occluded": int(occluded.sum()), "share_occluded": float(occluded.mean()),
              "zero_from": "reference pulse" if use_ref else f"percentile {sp.rescale.low_pct:g}",
              "zero_level": low, "one_level": high, "reference_pulse_median": ref_level,
              "reference_pulse_on_scale": None if ref_level is None else (ref_level - low) / (high - low),
              "warnings": warnings}
    return out, report


def read_wing_table(path, cfg) -> pd.DataFrame:
    """Benifly output, one row per video frame: frame number, left and right wing angle. Columns
    are found by name: 'frame' (or the first column), and those containing 'left'/'right' and 'wing'."""
    raw = pd.read_csv(path)
    names = {str(c).strip().lower(): c for c in raw.columns}
    frame = names.get("frame") or next((c for low, c in names.items() if "frame" in low), raw.columns[0])
    side = {s: next((c for low, c in names.items() if s in low and "wing" in low), None) for s in ("left", "right")}
    if None in side.values():
        raise ValueError(f"{Path(path).name}: no left/right wing columns among {list(raw.columns)}")
    return pd.DataFrame({"table_frame": pd.to_numeric(raw[frame], errors="coerce"),
                         "left": pd.to_numeric(raw[side["left"]], errors="coerce"),
                         "right": pd.to_numeric(raw[side["right"]], errors="coerce")}).dropna(subset=["table_frame"])


def wing_frames(table: pd.DataFrame, frames: pd.DataFrame, cfg) -> tuple[pd.DataFrame, dict]:
    """Join the Benifly table to the video frame times; amplitude = left + right + offset (rad)."""
    base = cfg.wings.frame_base
    if base == "auto":
        base = 0 if table["table_frame"].min() == 0 else 1
    t = table.assign(frame=(table["table_frame"] - base + 1).astype(int)).drop(columns="table_frame")
    out = frames.merge(t, on="frame", how="left")
    out["wingbeat_amplitude"] = out["left"] + out["right"] + cfg.wings.offset_rad
    report = {"n_table_rows": len(table), "frame_base": int(base), "n_frame_times": len(frames),
              "n_rows_without_time": int((~t["frame"].isin(frames["frame"])).sum()),
              "n_frames_without_row": int(out["left"].isna().sum())}
    return out, report

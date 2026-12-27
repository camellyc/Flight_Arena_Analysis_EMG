"""Settings: the defaults in defaults.yaml, overridden by a YAML file, a dict, or manifest columns."""
from __future__ import annotations

import copy
import difflib
from pathlib import Path

import yaml

DEFAULTS_FILE = Path(__file__).with_name("defaults.yaml")
# Sections whose keys are chosen by the user, so they are not checked against the defaults.
OPEN = {"epochs.windows", "plots.ylim", "plots.stim_colors", "visual.period_s", "summary.compare", "events.reference"}
PATH_KEYS = ("data_dir", "out_dir", "tables_dir")


class Config(dict):
    """A nested dict whose keys also read as attributes: cfg.signals.grid_hz."""

    def __getattr__(self, key):
        try:
            value = self[key]
        except KeyError:
            raise AttributeError(key) from None
        return Config(value) if isinstance(value, dict) else value


def _merge(base: dict, over: dict, path: str = "") -> dict:
    """Copy `over` onto `base`; a key that `base` does not have is an error unless the section is open."""
    out = dict(base)
    for key, value in over.items():
        here = f"{path}.{key}" if path else str(key)
        if path not in OPEN and key not in base:
            hint = difflib.get_close_matches(str(key), [str(k) for k in base], n=1)
            raise KeyError(f"Unknown setting '{here}'." + (f" Did you mean '{hint[0]}'?" if hint else "")
                           + f" Valid here: {', '.join(str(k) for k in base)}")
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            out[key] = _merge(base[key], value, here)
        else:
            out[key] = value
    return out


def load_config(source: str | Path | dict | None = None, **overrides) -> Config:
    """Defaults + `source` (a YAML path or a dict) + keyword overrides. Relative folders are taken
    from the folder of the YAML file."""
    cfg = yaml.safe_load(DEFAULTS_FILE.read_text(encoding="utf-8"))
    root = Path.cwd()
    if isinstance(source, (str, Path)):
        root = Path(source).resolve().parent
        source = yaml.safe_load(Path(source).read_text(encoding="utf-8")) or {}
    cfg = _merge(cfg, copy.deepcopy(source or {}))
    cfg = _merge(cfg, overrides)
    for key in PATH_KEYS:
        if cfg[key] is not None:
            cfg[key] = str((root / Path(str(cfg[key])).expanduser()).resolve())
    for key in ("data_dir", "out_dir"):
        if cfg[key] is None:
            raise ValueError(f"'{key}' must be set in the config.")
    if cfg["tables_dir"] is None:
        cfg["tables_dir"] = cfg["data_dir"]
    return Config(cfg)


def with_overrides(cfg: Config, row: dict) -> Config:
    """Per-session settings: a manifest column named like a setting ('spiracle.occlusion.rel_thresh')
    replaces that setting for the session when its cell is not empty."""
    out = copy.deepcopy(dict(cfg))
    for column, value in row.items():
        if "." not in str(column) or value is None or str(value).strip() in ("", "nan"):
            continue
        *parents, leaf = str(column).split(".")
        node = out
        for name in parents:
            if not isinstance(node.get(name), dict):
                raise KeyError(f"Manifest column '{column}' does not name a setting.")
            node = node[name]
        if leaf not in node and ".".join(parents) not in OPEN:
            raise KeyError(f"Manifest column '{column}' does not name a setting.")
        node[leaf] = yaml.safe_load(str(value))
    return Config(out)

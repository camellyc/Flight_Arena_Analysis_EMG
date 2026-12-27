"""Read one session file written by run_session_unified (MATLAB v7.3, i.e. HDF5)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HEAVY = {"Data", "script_text", "defaults_text", "source_settings"}   # skipped unless asked for


def _matlab_class(obj) -> str:
    cls = obj.attrs.get("MATLAB_class", b"")
    return cls.decode() if isinstance(cls, bytes) else str(cls)


def _convert(obj, f, skip):
    """HDF5 object -> Python: struct -> dict, cell -> list, char -> str, logical -> bool,
    scalar -> number, vector -> 1-D array, matrix -> 2-D array (MATLAB orientation)."""
    if isinstance(obj, h5py.Group):
        return {k: _convert(obj[k], f, skip) for k in obj if k not in skip}
    cls = _matlab_class(obj)
    if "MATLAB_empty" in obj.attrs:                     # the dataset holds the dimensions, not data
        return "" if cls == "char" else [] if cls == "cell" else np.zeros(tuple(int(d) for d in obj[()]))
    a = np.asarray(obj[()])
    if cls == "char":
        return "".join(map(chr, a.T.ravel()))
    if cls == "cell" or obj.dtype == h5py.ref_dtype:
        return [_convert(f[ref], f, skip) for ref in a.T.ravel()]
    a = a.T                                             # HDF5 stores MATLAB arrays transposed
    if cls == "logical":
        a = a.astype(bool)
    return a.item() if a.size == 1 else np.squeeze(a)


def read_mat(path, skip=HEAVY) -> dict:
    """All variables of a v7.3 .mat file as nested Python objects, leaving out the names in `skip`."""
    with h5py.File(path, "r") as f:
        return {k: _convert(f[k], f, skip) for k in f if not k.startswith("#") and k not in skip}


def per_block(value, block: int):
    """Entry of a per-block value for a 1-based block number (scalars are the same for every block)."""
    if isinstance(value, (list, np.ndarray)):
        return value[block - 1] if len(value) >= block else np.nan
    return value


@dataclass
class Session:
    """One session: the DAQ record with named channels, and everything the file says about it."""
    path: Path
    params: dict
    phantom: dict
    basler: dict
    stim_table: pd.DataFrame
    data: np.ndarray | None = field(default=None, repr=False)     # (rows, samples), as stored

    @classmethod
    def load(cls, path, data: bool = True) -> "Session":
        path = Path(path)
        m = read_mat(path)
        if "params" not in m or "data_rows" not in m["params"]:
            raise ValueError(f"{path.name}: no params.data_rows; not a run_session_unified session.")
        names = [c.split("_1randomized")[0] for c in m["params"]["stimTable_columns"]]
        stim = np.asarray(m.get("stimTable", np.zeros((0, len(names))))).reshape(-1, len(names))
        table = None
        if data:
            with h5py.File(path, "r") as f:
                table = np.asarray(f["Data"][()]).T
        return cls(path, m["params"], m.get("phantom", {}), m.get("baslerInfo", {}) or {},
                   pd.DataFrame(stim, columns=names), table)

    # ---- what was recorded ------------------------------------------------------------------
    @property
    def base(self) -> str:
        return self.path.stem

    @property
    def meta(self) -> dict:
        return self.params["meta"]

    @property
    def fs(self) -> float:
        return float(self.params["acq"]["SampleRate"])

    @property
    def trial_length(self) -> float:
        return float(self.params["acq"]["TrialLength"])

    @property
    def rows(self) -> list[str]:
        return list(self.params["data_rows"])

    @property
    def n_samples(self) -> int:
        return self.data.shape[1]

    @property
    def block_starts(self) -> np.ndarray:
        """First sample of every block (0-based)."""
        return np.atleast_1d(np.asarray(self.params["blockStartIdx"], dtype=int)) - 1

    @property
    def n_blocks(self) -> int:
        return len(self.block_starts)

    @property
    def phantom_blocks(self) -> list[int]:
        """The blocks in which the Phantom recorded."""
        attempted = (self.phantom or {}).get("attempted", False)
        return [b for b in range(1, self.n_blocks + 1) if bool(per_block(attempted, b))]

    def block_slice(self, block: int) -> slice:
        starts = np.append(self.block_starts, self.n_samples)
        return slice(int(starts[block - 1]), int(starts[block]))

    def block_offset(self, block: int) -> float:
        """Global time of the start of a block: blocks are laid end to end, TrialLength apart."""
        return (block - 1) * self.trial_length

    @property
    def time(self) -> np.ndarray:
        """Global time of every sample (s), rebuilt from sample counts. Row 1 of Data restarts at
        every block and is single precision, so it is not used."""
        t = np.empty(self.n_samples)
        for b in range(1, self.n_blocks + 1):
            s = self.block_slice(b)
            t[s] = self.block_offset(b) + np.arange(s.stop - s.start) / self.fs
        return t

    def has(self, name: str) -> bool:
        return name in self.rows

    def ch(self, name: str, block: int | None = None) -> np.ndarray:
        """One channel by name, as float64; of one block if `block` is given."""
        if name not in self.rows:
            raise KeyError(f"{self.base}: no channel '{name}'. Recorded: {', '.join(self.rows)}")
        x = self.data[self.rows.index(name)]
        return np.asarray(x if block is None else x[self.block_slice(block)], dtype=float)

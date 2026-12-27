"""Helpers shared by the tests: synthetic sessions with known answers, run through the pipeline."""
import json
from pathlib import Path

import pandas as pd
import pytest

from flightarena import demo, load_config, steps


class Run:
    """One or more synthetic sessions in a folder, and the pipeline output for them."""

    def __init__(self, folder, sessions, config=None, run_steps=(0, 1, 2, 3)):
        self.folder = Path(folder)
        self.truths = [demo.make_session(self.folder / "data", **kwargs) for kwargs in sessions]
        self.truth, self.base = self.truths[0], self.truths[0]["base"]
        self.config = {"data_dir": str(self.folder / "data"), "out_dir": str(self.folder / "out"), **(config or {})}
        self.status = self.run(run_steps) if run_steps else None

    @property
    def cfg(self):
        return load_config(self.config)

    def run(self, run_steps=(0, 1, 2, 3), **kwargs):
        return steps.run(self.cfg, steps=run_steps, strict=kwargs.pop("strict", True), **kwargs)

    def path(self, step, suffix, base=None) -> Path:
        return steps.out_path(self.cfg, step, base or self.base, suffix)

    def csv(self, step, suffix, base=None) -> pd.DataFrame:
        return pd.read_csv(self.path(step, suffix, base))

    def report(self, step, base=None) -> dict:
        return json.loads(self.path(step, f"_{steps.NAMES[step]}.json", base).read_text())


@pytest.fixture(scope="module")
def make_run(tmp_path_factory):
    def factory(*sessions, config=None, run_steps=(0, 1, 2, 3)):
        return Run(tmp_path_factory.mktemp("run"), sessions or [{}], config, run_steps)
    return factory

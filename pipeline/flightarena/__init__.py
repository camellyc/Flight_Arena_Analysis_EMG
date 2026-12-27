"""Analysis pipeline for flight-arena sessions recorded with run_session_unified.

    from flightarena import run, load_config, Session
    run("config.yaml")                       # all steps; see README.md
"""
from .config import load_config
from .session import Session

__version__ = "0.2.0"
__all__ = ["Session", "load_config", "run"]


def run(*args, **kwargs):
    """Run the pipeline: see flightarena.steps.run."""
    from .steps import run as _run
    return _run(*args, **kwargs)

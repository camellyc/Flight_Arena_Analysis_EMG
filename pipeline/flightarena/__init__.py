"""Analysis pipeline for flight-arena sessions recorded with run_session_unified."""
from .config import load_config
from .session import Session

__all__ = ["load_config", "Session", "run"]


def run(*args, **kwargs):
    """Run pipeline steps; see flightarena.steps.run."""
    from .steps import run as _run
    return _run(*args, **kwargs)

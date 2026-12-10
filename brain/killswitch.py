"""Kill switch (immutable core). A life checks for a KILL file in its run directory; when it
appears the life saves a checkpoint and exits. The dashboard's kill button sets the same flag in
process. The experiment loop cannot edit this file (see brain/immutable.py)."""

from __future__ import annotations

import time
from pathlib import Path

FLAG = "KILL"


def request(run_dir: Path) -> Path:
    p = Path(run_dir) / FLAG
    p.write_text(str(time.time()))
    return p


def requested(run_dir: Path) -> bool:
    return (Path(run_dir) / FLAG).exists()


def clear(run_dir: Path) -> None:
    (Path(run_dir) / FLAG).unlink(missing_ok=True)

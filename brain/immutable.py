"""Immutable core: files the experiment loop may never change, protected by checksums.

The core is the evaluators (benchmarks, thresholds, summary), the compute governor, the kill
switch, the approval system and this file itself. Their sha256 checksums are stored in
`configs/immutable.sha256`. The experiment loop verifies them before every action and refuses
to run on a mismatch; CI verifies them too. Only a human updating the files on purpose and then
running `make immutable` (which rewrites the checksum file) changes the core.

The loop never writes these paths anyway (it writes only under the lab directory); the checksums
make an accidental or deliberate change visible and stop the loop.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECKSUM_FILE = ROOT / "configs" / "immutable.sha256"

IMMUTABLE_CORE = (
    "evals/benchmarks.py",       # evaluators
    "evals/summary.py",
    "evals/body_benchmarks.py",  # body evaluators (reach-and-grasp, stage gate)
    "evals/indicator_benchmarks.py",  # Phase 5 indicator evaluators
    "evals/self_report.py",      # self-report checking harness
    "configs/benchmarks.yaml",   # pass thresholds
    "brain/governor.py",         # compute governor
    "brain/killswitch.py",       # kill switch
    "brain/approval.py",         # approval system
    "brain/immutable.py",        # this file
    "lab/policy.py",             # what the loop may change, and its rate limits
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute(root: Path = ROOT) -> dict[str, str]:
    return {rel: digest(root / rel) for rel in IMMUTABLE_CORE}


def write(root: Path = ROOT, out: Path | None = None) -> Path:
    out = out or root / "configs" / "immutable.sha256"
    lines = [f"{h}  {rel}" for rel, h in compute(root).items()]
    out.write_text("\n".join(lines) + "\n")
    return out


def read(path: Path = CHECKSUM_FILE) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            h, rel = line.split(None, 1)
            out[rel.strip()] = h
    return out


def verify(root: Path = ROOT, checksums: Path | None = None) -> list[str]:
    """Problems found (empty = the core is intact)."""
    path = checksums or root / "configs" / "immutable.sha256"
    if not path.exists():
        return [f"missing checksum file {path}"]
    want = read(path)
    problems = [f"not in checksum file: {rel}" for rel in IMMUTABLE_CORE if rel not in want]
    for rel, h in want.items():
        p = root / rel
        if rel not in IMMUTABLE_CORE:
            problems.append(f"checksum for a file outside the core: {rel}")
        elif not p.exists():
            problems.append(f"missing: {rel}")
        elif digest(p) != h:
            problems.append(f"modified: {rel}")
    return problems


class CoreModified(RuntimeError):
    pass


def require_intact(root: Path = ROOT) -> None:
    problems = verify(root)
    if problems:
        raise CoreModified("immutable core check failed: " + "; ".join(problems))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true", help="(human only) record the current core checksums")
    g.add_argument("--verify", action="store_true", help="check the core against the recorded checksums")
    a = ap.parse_args(argv)
    if a.write:
        print(f"wrote {write()}")
        return 0
    problems = verify()
    for p in problems:
        print("FAIL", p)
    if not problems:
        print(f"immutable core intact ({len(IMMUTABLE_CORE)} files)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

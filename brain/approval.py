"""Approval system (immutable core). Nothing the experiment loop finds is adopted without a human.

A proposal waits in `<lab>/<id>/proposal.json` with status `awaiting_approval` and a before/after
report. A person adopts it with

    python -m brain.approval approve <id>

which needs an interactive terminal and the typed phrase `adopt <id>`. Adoption appends the
change to `configs/adopted.yaml`, which `brain.cli` applies on top of the chosen config (and
says so in the life log). The record of who approved what, and when, goes to
`<lab>/approvals.jsonl`.

Rollback needs no approval because it only returns to an earlier approved state. The loop calls
`rollback` when later checks regress past the tolerance in lab/policy.py, and a person can
call it from this CLI too. The loop never calls `approve` or `reject`; a test enforces that.
"""

from __future__ import annotations

import argparse
import getpass
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from .immutable import ROOT, require_intact

ADOPTED = ROOT / "configs" / "adopted.yaml"
DEFAULT_LAB = ROOT / "runs" / "lab"


class ApprovalError(RuntimeError):
    pass


def load_proposal(lab: Path, pid: str) -> dict[str, Any]:
    p = Path(lab) / pid / "proposal.json"
    if not p.exists():
        raise ApprovalError(f"no proposal {pid} in {lab}")
    return json.loads(p.read_text())


def _save_proposal(lab: Path, prop: dict[str, Any]) -> None:
    (Path(lab) / prop["id"] / "proposal.json").write_text(json.dumps(prop, indent=1))


def _record(lab: Path, rec: dict[str, Any]) -> None:
    with open(Path(lab) / "approvals.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def read_adopted(path: Path = ADOPTED) -> dict[str, Any]:
    if not path.exists():
        return {"adoptions": [], "overrides": {}}
    d = yaml.safe_load(path.read_text()) or {}
    d.setdefault("adoptions", [])
    d.setdefault("overrides", {})
    return d


def _write_adopted(d: dict[str, Any], path: Path) -> None:
    ov: dict[str, Any] = {}
    for a in d["adoptions"]:
        ov.update(a["diff"])
    d["overrides"] = ov
    head = ("# Human-approved changes from the experiment loop (written by brain/approval.py).\n"
            "# brain.cli applies `overrides` on top of the chosen config. Edit only via the approval CLI.\n")
    path.write_text(head + yaml.safe_dump(d, sort_keys=False))


def adopted_overrides(path: Path = ADOPTED) -> list[str]:
    """`a.b=value` strings for load_config, in adoption order."""
    return [f"{k}={json.dumps(v)}" for k, v in read_adopted(path)["overrides"].items()]


def approve(lab: Path, pid: str, ask: Callable[[str], str], adopted: Path = ADOPTED,
            approver: str | None = None) -> dict[str, Any]:
    from lab.policy import check_diff

    require_intact()
    prop = load_proposal(lab, pid)
    if prop.get("status") != "awaiting_approval":
        raise ApprovalError(f"{pid} is {prop.get('status')}, not awaiting approval")
    problems = check_diff(prop["diff"])
    if problems:
        raise ApprovalError("proposal violates policy: " + "; ".join(problems))
    phrase = f"adopt {pid}"
    if ask(f"Type '{phrase}' to adopt {prop['diff']}: ").strip() != phrase:
        raise ApprovalError("not confirmed; nothing adopted")
    who = approver or getpass.getuser()
    d = read_adopted(adopted)
    d["adoptions"].append({"id": pid, "diff": prop["diff"], "approved_by": who, "time": time.time(),
                           "objective_at_approval": prop.get("objective", {}).get("candidate")})
    _write_adopted(d, adopted)
    prop["status"] = "adopted"
    prop["approved_by"] = who
    _save_proposal(lab, prop)
    _record(lab, {"time": time.time(), "action": "adopt", "id": pid, "by": who, "diff": prop["diff"]})
    return prop


def reject(lab: Path, pid: str, reason: str = "", approver: str | None = None) -> dict[str, Any]:
    prop = load_proposal(lab, pid)
    prop["status"] = "rejected"
    prop["reject_reason"] = reason
    _save_proposal(lab, prop)
    _record(lab, {"time": time.time(), "action": "reject", "id": pid, "by": approver or getpass.getuser(),
                  "reason": reason})
    return prop


def rollback(lab: Path, reason: str, adopted: Path = ADOPTED, by: str = "automatic") -> str | None:
    """Undo the most recent adoption. Returns its id, or None if nothing is adopted."""
    d = read_adopted(adopted)
    if not d["adoptions"]:
        return None
    last = d["adoptions"].pop()
    _write_adopted(d, adopted)
    try:
        prop = load_proposal(lab, last["id"])
        prop["status"] = "rolled_back"
        prop["rollback_reason"] = reason
        _save_proposal(lab, prop)
    except ApprovalError:
        pass
    _record(lab, {"time": time.time(), "action": "rollback", "id": last["id"], "by": by, "reason": reason})
    return str(last["id"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Human approval of experiment-loop proposals")
    ap.add_argument("--lab", default=str(DEFAULT_LAB))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    for n in ("show", "approve", "reject"):
        p = sub.add_parser(n)
        p.add_argument("id")
        if n == "reject":
            p.add_argument("--reason", default="")
    rb = sub.add_parser("rollback")
    rb.add_argument("--reason", default="manual rollback")
    a = ap.parse_args(argv)
    lab = Path(a.lab)
    if a.cmd == "list":
        for f in sorted(lab.glob("*/proposal.json")):
            d = json.loads(f.read_text())
            print(f"{d['id']}  {d['status']:<18} {d['diff']}  objective {d.get('objective')}")
        print("adopted overrides:", read_adopted()["overrides"])
        return 0
    if a.cmd == "show":
        rep = lab / a.id / "report.md"
        print(rep.read_text() if rep.exists() else json.dumps(load_proposal(lab, a.id), indent=1))
        return 0
    if a.cmd == "approve":
        if not sys.stdin.isatty():
            print("approval needs an interactive terminal (a person typing the confirmation)")
            return 2
        try:
            approve(lab, a.id, input)
        except ApprovalError as e:
            print(e)
            return 1
        print(f"adopted {a.id}; new lives will use {ADOPTED.relative_to(ROOT)}")
        return 0
    if a.cmd == "reject":
        reject(lab, a.id, a.reason)
        print(f"rejected {a.id}")
        return 0
    rid = rollback(lab, a.reason, by=getpass.getuser())
    print(f"rolled back {rid}" if rid else "nothing adopted")
    return 0


if __name__ == "__main__":
    sys.exit(main())

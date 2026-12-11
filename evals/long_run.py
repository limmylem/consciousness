"""Long-run report (Phase 6): docs/reports/long_run.md from a finished life, its benchmarks and its ablations.

    python -m evals.long_run --run <id> --ablations runs/<prefix>-report.json [--bench runs/<id>-bench.json]

The report has learning curves (PNG small multiples, drawn with Pillow), the life summary, the stage gate
history, every benchmark, the indicator checklist and the ablation comparison. The assessment section is
generated from the numbers, with fixed rules, so a weak result reads as weak. A "Notes from the run" section
is left for the person who ran it. Nothing in the report claims the agent is conscious; indicators are
mechanisms, not evidence of experience.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from brain.checkpoint import resolve_run
from brain.config import load_config

from .indicators import assess, to_markdown
from .summary import summarise

CURVES = [  # (metric, short description)
    ("wm/loss", "world-model loss"), ("wm/kl", "surprise (KL)"), ("ac/return", "imagined return"),
    ("reward/total", "reward per step"), ("brainstem/blend", "reflex weight (mean β)"),
    ("ws/slot_sim", "workspace slot similarity"), ("drives/hunger", "hunger"), ("drives/thirst", "thirst"),
    ("drives/stress", "stress"), ("ast/top1_acc", "attention schema top-1"),
    ("meta/ece", "calibration error (ECE)"),
    ("meta/auroc", "confidence AUROC"), ("reality/acc", "reality-monitor accuracy"),
    ("agency/err", "agency model error"),
    ("self/drive_pred_err", "self token: next-drive error"), ("ign/bimodality", "ignition bimodality"),
    ("meta/caregiver_calls", "uncertainty calls (total)"), ("compute/steps_per_s", "steps / s"),
]

# light report surface; one series per panel (no legend needed), recessive grid
SURFACE, INK, INK2, GRID, SERIES, MARK = "#ffffff", "#191919", "#666666", "#e6e6e6", "#257de0", "#9c9c9c"


def _db(run_dir: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{run_dir / 'life.sqlite'}?mode=ro", uri=True)


def series(con: sqlite3.Connection, name: str, points: int = 300) -> np.ndarray:
    """(n, 2) step, value; averaged into at most `points` bins of equal step width."""
    rows = np.array(con.execute("SELECT step, value FROM metrics WHERE name=? AND value IS NOT NULL ORDER BY step",
                                (name,)).fetchall(), np.float64)
    if len(rows) == 0:
        return np.zeros((0, 2))
    rows = rows[np.isfinite(rows[:, 1])]
    if len(rows) <= points:
        return rows
    edges = np.linspace(rows[0, 0], rows[-1, 0] + 1, points + 1)
    idx = np.clip(np.searchsorted(edges, rows[:, 0], side="right") - 1, 0, points - 1)
    out = [(rows[idx == k, 0].mean(), rows[idx == k, 1].mean()) for k in range(points) if (idx == k).any()]
    return np.array(out)


def _font(size: int) -> Any:
    for name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _num(x: float) -> str:
    return f"{x:.3g}" if abs(x) < 1e4 else f"{x:.2e}"


def small_multiples(data: list[tuple[str, str, np.ndarray]], marks: list[tuple[float, str]], path: Path,
                    cols: int = 3, scale: int = 2) -> None:
    """One line chart per metric, shared step axis; vertical marks for events (e.g. stage unlocks)."""
    W, H, pad = 360, 180, 10
    rows_n = (len(data) + cols - 1) // cols
    img = Image.new("RGB", (cols * W * scale, rows_n * H * scale), SURFACE)
    d = ImageDraw.Draw(img)
    f_title, f_small = _font(13 * scale), _font(10 * scale)
    xs = [s[:, 0] for _, _, s in data if len(s)]
    x0 = min((x.min() for x in xs), default=0.0)
    x1 = max((x.max() for x in xs), default=1.0)
    x1 = x1 if x1 > x0 else x0 + 1
    for i, (name, desc, s) in enumerate(data):
        ox, oy = (i % cols) * W, (i // cols) * H
        L, T, R, B = ox + 52, oy + 44, ox + W - pad, oy + H - 24
        S = lambda v: int(round(v * scale))  # noqa: E731
        d.text((S(ox + pad), S(oy + 4)), desc, fill=INK, font=f_title)
        d.text((S(ox + pad), S(oy + 21)), name, fill=INK2, font=f_small)
        d.line([S(L), S(B), S(R), S(B)], fill=GRID, width=scale)
        if len(s) < 2:
            d.text((S(L + 10), S((T + B) / 2)), "not logged in this run", fill=INK2, font=f_small)
            continue
        lo, hi = float(s[:, 1].min()), float(s[:, 1].max())
        if hi - lo < 1e-12:
            lo, hi = lo - 1, hi + 1
        X = lambda x, L=L, R=R: L + (x - x0) / (x1 - x0) * (R - L)  # noqa: E731
        Y = lambda y, B=B, T=T, lo=lo, hi=hi: B - (y - lo) / (hi - lo) * (B - T)  # noqa: E731
        d.line([S(L), S(T), S(R), S(T)], fill=GRID, width=scale)
        for st, _ in marks:
            if x0 <= st <= x1:
                d.line([S(X(st)), S(T), S(X(st)), S(B)], fill=MARK, width=scale)
        d.line([(S(X(x)), S(Y(y))) for x, y in s], fill=SERIES, width=2 * scale, joint="curve")
        for v, yy in ((hi, T), (lo, B)):  # y-axis extremes, right-aligned against the plot
            t = _num(v)
            d.text((S(L - 4) - d.textlength(t, font=f_small), S(yy - 6)), t, fill=INK2, font=f_small)
        d.text((S(L), S(B + 4)), f"step {int(x0)}", fill=INK2, font=f_small)
        end = f"{int(x1)}"
        d.text((S(R) - d.textlength(end, font=f_small), S(B + 4)), end, fill=INK2, font=f_small)
        last = f"last {_num(float(s[-1, 1]))}"
        d.text((S(R) - d.textlength(last, font=f_small), S(oy + 21)), last, fill=INK, font=f_small)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def _first_last(s: np.ndarray, frac: float = 0.1) -> tuple[float, float] | None:
    if len(s) < 4:
        return None
    k = max(1, int(len(s) * frac))
    return float(s[:k, 1].mean()), float(s[-k:, 1].mean())


def _bench_table(res: list[dict[str, Any]]) -> list[str]:
    lines = ["| benchmark | score | passed | details |", "|---|---|---|---|"]
    for r in res:
        s = "–" if r.get("score") is None else f"{r['score']:.3f}"
        p = {True: "yes", False: "no", None: "n/a"}[r.get("passed")]
        det = r.get("note", "")
        if r["name"] == "reach_and_grasp":
            det = " · ".join(f"{k} {r[k]['success']:.3f}" for k in ("agent", "reflexes_only", "policy_only", "random")
                             if isinstance(r.get(k), dict) and "success" in r[k])
        elif "std" in r:
            det = f"±{r['std']:.3f} over {r['n']} seeds"
        lines.append(f"| {r['name']} | {s} | {p} | {det} |")
    return lines


def assessment(curves: dict[str, np.ndarray], bench: list[dict[str, Any]], summ: dict[str, Any],
               abl: list[dict[str, Any]] | None, gates: list[dict[str, Any]]) -> list[str]:
    """Fixed rules -> plain statements. Learned = measurably better than its own start or a baseline."""
    learned: list[str] = []
    not_learned: list[str] = []
    notes: list[str] = []

    def change(name: str, desc: str, lower_better: bool = True) -> None:
        fl = _first_last(curves.get(name, np.zeros((0, 2))))
        if fl is None:
            notes.append(f"{desc} ({name}) was not logged.")
            return
        a, b = fl
        better = b < a if lower_better else b > a
        rel = (b - a) / abs(a) * 100 if abs(a) > 1e-9 else float("nan")
        (learned if better and abs(rel) >= 10 else not_learned).append(
            f"{desc}: {_num(a)} in the first 10 % of the run → {_num(b)} in the last 10 % ({rel:+.0f} %).")

    change("wm/loss", "World-model loss")
    change("brainstem/blend", "Reflex weight β (lower = the learned policy took over more)")
    change("meta/ece", "Calibration error of the confidence head")
    change("agency/err", "Agency (efference-copy) prediction error")
    for r in bench:
        if r.get("passed") is True:
            learned.append(f"Benchmark {r['name']} passed (score {r['score']:.3f}).")
        elif r.get("passed") is False:
            not_learned.append(f"Benchmark {r['name']} did not pass (score "
                               f"{'–' if r.get('score') is None else format(r['score'], '.3f')}).")
        rg = r if r["name"] == "reach_and_grasp" else None
        if rg and isinstance(rg.get("agent"), dict) and isinstance(rg.get("reflexes_only"), dict):
            a, f = rg["agent"]["success"], rg["reflexes_only"]["success"]
            (learned if a - f >= 0.1 else not_learned).append(
                f"Reach-and-grasp: trained agent {a:.3f} vs a reflex-only newborn {f:.3f} "
                f"({'learning adds to the reflexes' if a - f >= 0.1 else 'no clear gain over the innate reflexes'}).")
    m = {k: curves.get(k, np.zeros((0, 2))) for k in ("ast/kl", "ast/kl_constant", "agency/err",
                                                       "agency/err_shuffled_action", "self/drive_pred_err",
                                                       "self/drive_persist_err")}
    for a, b, good, bad in (("ast/kl", "ast/kl_constant", "The attention schema predicts attention better than a "
                             "constant guess", "The attention schema is no better than a constant guess"),
                            ("agency/err", "agency/err_shuffled_action", "The agency model uses the action (error "
                             "rises when actions are shuffled)", "The agency model does not use the action"),
                            ("self/drive_pred_err", "self/drive_persist_err", "The self token predicts drive changes "
                             "better than 'no change'", "The self token predicts drives no better than 'no change'")):
        fa, fb = _first_last(m[a]), _first_last(m[b])
        if fa is None or fb is None:
            continue
        ok = fa[1] < 0.95 * fb[1]
        (learned if ok else not_learned).append(f"{good if ok else bad}: {_num(fa[1])} vs {_num(fb[1])} at the end.")
    if summ.get("deaths"):
        notes.append(f"{summ['deaths']} deaths ({summ.get('death_causes')}); {summ.get('deaths_per_body_hour')} per "
                     "body-hour.")
    else:
        notes.append("No deaths.")
    if gates:
        g = gates[-1]
        notes.append(f"Last stage gate at step {g.get('step')}: agent {g.get('agent')} vs random {g.get('random')}"
                     f" vs reflexes only {g.get('reflexes_only', '–')} (p={g.get('p_value')}) → "
                     f"{'passed' if g.get('passed') else 'not passed'}.")
    if abl:
        full = next((r for r in abl if r["variant"] == "full"), None)
        if full:
            fscore = {b["name"]: b.get("score") for b in full["results"]}
            for r in abl:
                if r["variant"] == "full":
                    continue
                worse = [n for n, s in ((b["name"], b.get("score")) for b in r["results"])
                         if s is not None and fscore.get(n) is not None and s < fscore[n] - 0.05]
                better = [n for n, s in ((b["name"], b.get("score")) for b in r["results"])
                          if s is not None and fscore.get(n) is not None and s > fscore[n] + 0.05]
                notes.append(f"Ablation {r['variant']}: worse than full on {', '.join(worse) or 'nothing'}; better "
                             f"on {', '.join(better) or 'nothing'} (difference > 0.05; one run each, so treat small "
                             "differences as noise).")
    out = ["### What it learned (measured)", ""] + [f"- {x}" for x in learned or ["Nothing passed the rules above."]]
    out += ["", "### What it did not learn", ""] + [f"- {x}" for x in not_learned or ["–"]]
    out += ["", "### Other observations", ""] + [f"- {x}" for x in notes]
    return out


def build(run_dir: Path, out: Path, bench_path: Path | None = None, abl_path: Path | None = None,
          config: str = "configs/default.yaml") -> str:
    con = _db(run_dir)
    curves = {k: series(con, k) for k, _ in CURVES}
    for k in ("ast/kl", "ast/kl_constant", "agency/err_shuffled_action", "self/drive_persist_err"):
        curves[k] = series(con, k)
    gates = [json.loads(d) for (d,) in con.execute("SELECT data FROM events WHERE type='stage_gate' ORDER BY step")]
    marks = [(float(g.get("step", 0)), "gate") for g in gates if g.get("unlocked")]
    if bench_path is not None and bench_path.exists():
        bench = json.loads(bench_path.read_text())
    else:  # latest stored result per benchmark
        rows = con.execute("SELECT name, score, passed, data FROM benchmarks ORDER BY real_t").fetchall()
        bench = list({n: {**json.loads(dt or "{}"), "name": n, "score": s,
                          "passed": None if p is None else bool(p)} for n, s, p, dt in rows}.values())
    cfg_row = con.execute("SELECT config FROM runs LIMIT 1").fetchone()
    con.close()
    summ = summarise(run_dir)
    abl = json.loads(abl_path.read_text()) if abl_path is not None and abl_path.exists() else None
    img = out.parent / "long_run" / "curves.png"
    small_multiples([(k, d, curves[k]) for k, d in CURVES], marks, img)
    try:
        cfg = load_config(config)
        if cfg_row and cfg_row[0]:
            from brain.config import Config

            cfg = Config.model_validate(json.loads(cfg_row[0]))
    except Exception:  # noqa: BLE001 - an old or partial config still gets a checklist from the defaults
        cfg = load_config(config)
    ind = assess(cfg, run_dir)
    L = [f"# Long run: {run_dir.name}", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python -m evals.long_run`. Body "
         f"`{cfg.world.body.name}`, {cfg.run.n_worlds} parallel bodies, {summ['steps']} steps "
         f"({summ['body_world_hours']} body-hours of world time).", "",
         "MIND is a learning agent with simulated drives. This report measures what it learned. The indicator "
         "section scores mechanisms that theories of consciousness discuss; meeting them is not evidence that "
         "the agent is conscious.", "",
         "## Learning curves", "", f"![learning curves]({img.relative_to(out.parent).as_posix()})", "",
         "One panel per metric (mean over bins of equal step width). Grey vertical lines: stage unlocks.", "",
         "## Life summary", "", "| quantity | value |", "|---|---|"]
    for k in ("steps", "body_world_hours", "deaths", "deaths_per_body_hour", "ate_per_hour", "drank_per_hour",
              "hurt_per_hour", "vocal_per_hour"):
        L.append(f"| {k} | {summ.get(k, '–')} |")
    L += ["", "## Stage gates", ""]
    if gates:
        L += ["| step | agent | reflexes only | random | p | passed | unlocked |", "|---|---|---|---|---|---|---|"]
        L += [f"| {g.get('step')} | {g.get('agent')} | {g.get('reflexes_only', '–')} | {g.get('random')} | "
              f"{g.get('p_value')} | {g.get('passed')} | {g.get('unlocked') or '–'} |" for g in gates]
    else:
        L.append("No stage gate ran (Stage A body, or the run was shorter than the first gate).")
    L += ["", "## Benchmarks", ""] + (_bench_table(bench) if bench else ["No benchmark results found: run "
                                                                        "`python -m evals.run --run <id>`."])
    L += ["", "## Ablations", ""]
    if abl:
        names: list[str] = []
        for r in abl:
            names += [b["name"] for b in r["results"] if b["name"] not in names]
        L += ["| benchmark | " + " | ".join(r["variant"] for r in abl) + " |", "|---|" + "---|" * len(abl)]
        for n in names:
            cells = []
            for r in abl:
                b: dict[str, Any] = next((x for x in r["results"] if x["name"] == n), {})
                cells.append(("–" if b.get("score") is None else f"{b['score']:.3f}")
                             + {True: " ✓", False: " ✗", None: ""}[b.get("passed")])
            L.append(f"| {n} | " + " | ".join(cells) + " |")
        mk = sorted({k for r in abl for k in r.get("metrics", {})})
        if mk:
            L += ["", "| last metric value | " + " | ".join(r["variant"] for r in abl) + " |",
                  "|---|" + "---|" * len(abl)]
            for k in mk:
                L.append(f"| {k} | " + " | ".join("–" if r.get("metrics", {}).get(k) is None
                                                  else _num(r["metrics"][k]) for r in abl) + " |")
        L += ["", "Each variant is one run of the same length; differences of a few hundredths are within run-to-run "
                  "noise."]
    else:
        L.append("No ablation results given (`--ablations runs/<prefix>-report.json`).")
    L += ["", "## Assessment", ""] + assessment(curves, bench, summ, abl, gates)
    L += ["", "## Indicator checklist", ""] + to_markdown(ind, "Indicators").split("\n")[2:]
    L += ["", "## Notes from the run", "", "_Add what you saw in the observatory and anything the numbers miss._", ""]
    text = "\n".join(L)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--bench", default=None, help="JSON written by evals.run --out (default: the life's log)")
    ap.add_argument("--ablations", default=None, help="runs/<prefix>-report.json from evals.ablate")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="docs/reports/long_run.md")
    a = ap.parse_args()
    build(Path(a.runs_dir) / str(resolve_run(a.run, a.runs_dir)), Path(a.out), Path(a.bench) if a.bench else None,
          Path(a.ablations) if a.ablations else None, a.config)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

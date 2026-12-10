import { useMemo } from 'react';
import { HARD_ROWS, PAIR_ROWS, SOFT_ROWS, UPCARDS } from '@bja/engine';
import { useProgress, type SkillId } from '../../store/progress';
import { useSettings } from '../../store/settings';
import { accuracy } from '../../lib/srs';
import { dayKey, pct, seconds, upLabel } from '../../lib/format';
import { Page, ProgressBar, Stat } from '../../components/ui';
import { rowLabel } from '../../components/ChartGrid';
import { strategyKey } from '@bja/engine';
import { STAGES } from '../../config/stages';

const SKILLS: { id: SkillId; label: string }[] = [
  { id: 'strategy', label: 'Basic strategy' },
  { id: 'counting', label: 'Counting checks' },
  { id: 'truecount', label: 'True count' },
  { id: 'indices', label: 'Index plays' },
  { id: 'play', label: 'Practice table decisions' },
  { id: 'casino', label: 'Casino-realism decisions' },
];

export default function ProgressPage() {
  const p = useProgress();
  const rules = useSettings((s) => s.rules);
  const prefix = `bs:${strategyKey(rules)}:`;
  const weak = useMemo(() => {
    const cells: { label: string; acc: number; seen: number }[] = [];
    const add = (kind: 'hard' | 'soft' | 'pair', row: number) => {
      for (const up of UPCARDS) {
        const it = p.srs[`${prefix}${kind}:${row}:${up}`];
        if (it && it.seen > 0)
          cells.push({
            label: `${kind === 'pair' ? '' : kind + ' '}${rowLabel(kind, row)} vs ${upLabel(up)}`,
            acc: it.correct / it.seen,
            seen: it.seen,
          });
      }
    };
    HARD_ROWS.forEach((r) => add('hard', r));
    SOFT_ROWS.forEach((r) => add('soft', r));
    PAIR_ROWS.forEach((r) => add('pair', r));
    return cells
      .filter((c) => c.acc < 1)
      .sort((a, b) => a.acc - b.acc)
      .slice(0, 10);
  }, [p.srs, prefix]);
  const indexWeak = Object.entries(p.srs)
    .filter(([k]) => k.startsWith('ix:'))
    .map(([k, v]) => ({ k: k.split(':').slice(2).join(':'), acc: accuracy(v) }))
    .sort((a, b) => a.acc - b.acc)
    .slice(0, 5);
  const last14 = Array.from({ length: 14 }, (_, i) => {
    const t = Date.now() - (13 - i) * 86_400_000;
    return { k: dayKey(t), m: p.minutesByDay[dayKey(t)] ?? 0 };
  });
  const maxM = Math.max(10, ...last14.map((d) => d.m));
  return (
    <Page
      title="Progress"
      intro="Mastery comes from accuracy and speed in practice. Nothing here is based on winning hands."
    >
      <section className="grid gap-2 sm:grid-cols-3" aria-label="Skills">
        {SKILLS.map((s) => {
          const st = p.skills[s.id];
          const acc = st.answered ? st.correct / st.answered : 0;
          return (
            <div key={s.id} className="card space-y-1">
              <h2 className="font-semibold">{s.label}</h2>
              <ProgressBar value={acc} label={`${s.label} accuracy`} />
              <p className="muted text-sm">
                {st.answered
                  ? `${pct(acc, 1)} of ${st.answered} · avg ${seconds(st.totalMs / st.answered)} · best run ${st.bestRun}`
                  : 'Not practised yet'}
              </p>
            </div>
          );
        })}
      </section>
      <section className="card space-y-2" aria-labelledby="mins">
        <h2 id="mins" className="font-semibold">
          Minutes practised, last 14 days
        </h2>
        <svg
          viewBox="0 0 280 80"
          className="h-24 w-full"
          role="img"
          aria-label={last14.map((d) => `${d.k}: ${d.m} minutes`).join('; ')}
        >
          {last14.map((d, i) => (
            <rect
              key={d.k}
              x={i * 20 + 2}
              width="16"
              y={78 - (d.m / maxM) * 74}
              height={Math.max(1, (d.m / maxM) * 74)}
              fill="#0f766e"
            />
          ))}
        </svg>
      </section>
      <div className="grid gap-2 sm:grid-cols-2">
        <section className="card space-y-2" aria-labelledby="weak">
          <h2 id="weak" className="font-semibold">
            Weakest strategy cells
          </h2>
          {weak.length ? (
            <ul className="space-y-1 text-sm">
              {weak.map((w) => (
                <li key={w.label} className="flex justify-between">
                  <span>{w.label}</span>
                  <span className="tabular-nums">
                    {pct(w.acc, 0)} of {w.seen}
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="muted text-sm">No misses recorded for these rules.</p>
          )}
          <a className="btn-ghost !min-h-9 text-sm" href="#/trainer">
            Drill weak cells
          </a>
        </section>
        <section className="card space-y-2" aria-labelledby="ixw">
          <h2 id="ixw" className="font-semibold">
            Index plays to review
          </h2>
          {indexWeak.length ? (
            <ul className="space-y-1 text-sm">
              {indexWeak.map((w) => (
                <li key={w.k} className="flex justify-between">
                  <span>{w.k}</span>
                  <span>{pct(w.acc, 0)}</span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="muted text-sm">Not practised yet.</p>
          )}
        </section>
      </div>
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat
          label="Full-deck counts"
          value={p.deckRuns.length}
          hint={
            p.deckRuns.length
              ? `best correct ${seconds(Math.min(...p.deckRuns.filter((d) => d.correct).map((d) => d.ms), Infinity))}`
              : undefined
          }
        />
        <Stat
          label="Stages passed"
          value={`${STAGES.filter((s) => p.passed[s.id]).length}/${STAGES.length}`}
        />
        <Stat
          label="Exam sections passed"
          value={Object.values(p.exam).filter((e) => e.passed).length}
        />
        <Stat label="Practice days" value={p.practiceDays.length} />
      </div>
      <section className="card" aria-labelledby="hist">
        <h2 id="hist" className="mb-2 font-semibold">
          Recent history
        </h2>
        <ul className="max-h-72 space-y-1 overflow-y-auto text-sm">
          {[...p.history]
            .reverse()
            .slice(0, 60)
            .map((h, i) => (
              <li key={i}>
                <span className="muted">{new Date(h.t).toLocaleString()}</span> — {h.text}
              </li>
            ))}
          {!p.history.length && <li className="muted">Nothing yet.</li>}
        </ul>
      </section>
    </Page>
  );
}

/** Index play drills. Indices are generated for the chosen rules by the engine. */
import { useEffect, useMemo, useRef, useState } from 'react';
import {
  createRng,
  describeRules,
  formatIndex,
  strategyKey,
  type Card,
  type GeneratedIndex,
  type Rng,
  type Rules,
} from '@bja/engine';
import { useSettings } from '../../store/settings';
import { useProgress } from '../../store/progress';
import { useIndices } from '../../lib/useEngine';
import { cardFor } from '../../lib/cells';
import { weight, weightedPick } from '../../lib/srs';
import { CardRow, PlayingCard } from '../../components/PlayingCard';
import { Loading, Notice, Page, Stat } from '../../components/ui';
import { MASTERY } from '../../config/app';
import { ACTION_LABEL, pct } from '../../lib/format';

export const LABEL: Record<string, string> = {
  ...ACTION_LABEL,
  insure: 'Take insurance',
  'no-insurance': 'No insurance',
};

export function lowLabel(g: GeneratedIndex) {
  return g.play.high === 'surrender' ? 'Do not surrender' : LABEL[g.play.low];
}

export interface IndexPrompt {
  g: GeneratedIndex;
  tc: number;
  cards: Card[];
  up: Card;
}

/** Indices that apply to these rules and fall inside the generated range. */
export function usableIndices(indices: readonly GeneratedIndex[], rules: Rules): GeneratedIndex[] {
  return indices.filter(
    (g) => g.inRange && (g.play.high !== 'surrender' || rules.surrender === 'late'),
  );
}

/** A prompt for index `g` at a true count within ±2 of the index. */
export function indexPrompt(g: GeneratedIndex, r: Rng): IndexPrompt {
  const tc = g.index + r.int(5) - 2;
  let cards: Card[] = [];
  if (g.play.hand.kind === 'pair')
    cards = [cardFor(g.play.hand.value, r), cardFor(g.play.hand.value, r)];
  else if (g.play.hand.kind === 'hard') {
    const t = g.play.hand.total;
    const opts: [number, number][] = [];
    for (let a = 2; a <= 10; a++)
      if (t - a >= 2 && t - a <= 10 && a !== t - a) opts.push([a, t - a]);
    const [a, b] = r.pick(opts);
    cards = [cardFor(a, r), cardFor(b, r)];
  }
  return { g, tc, cards, up: cardFor(g.play.up, r) };
}

/** The felt showing an index prompt. */
export function IndexPromptView({ prompt }: { prompt: IndexPrompt }) {
  return (
    <div className="felt flex flex-wrap items-center gap-6 rounded-2xl p-4 text-white">
      <div className="flex items-center gap-2">
        <span className="text-sm opacity-80">Dealer</span>
        <PlayingCard card={prompt.up} size="md" />
      </div>
      {prompt.cards.length > 0 ? (
        <div className="flex items-center gap-2">
          <span className="text-sm opacity-80">You</span>
          <CardRow cards={prompt.cards} size="md" label="Your hand" />
        </div>
      ) : (
        <p className="text-lg">Dealer offers insurance</p>
      )}
      <p className="text-2xl">
        True count <strong>{prompt.tc > 0 ? `+${prompt.tc}` : prompt.tc}</strong>
      </p>
    </div>
  );
}

export default function IndexDrill() {
  const rules = useSettings((s) => s.rules);
  const indices = useIndices(rules);
  const p = useProgress();
  const rng = useRef(createRng(Date.now() & 0xffffff));
  const [prompt, setPrompt] = useState<IndexPrompt | null>(null);
  const [fb, setFb] = useState<{ ok: boolean; text: string } | null>(null);
  const [recent, setRecent] = useState<boolean[]>([]);
  const [shownAt, setShownAt] = useState(0);
  const usable = useMemo(() => usableIndices(indices ?? [], rules), [indices, rules]);
  const key = (g: GeneratedIndex) => `ix:${strategyKey(rules)}:${g.play.label}`;

  const next = () => {
    if (!usable.length) return;
    const now = Date.now();
    const g = weightedPick(usable, (x) => weight(p.srs[key(x)], now), rng.current);
    setPrompt(indexPrompt(g, rng.current));
    setFb(null);
    setShownAt(performance.now());
  };

  useEffect(() => {
    if (!prompt && usable.length) next();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [prompt, usable]);

  if (!indices) return <Loading what="Generating indices for your rules" />;

  const answer = (high: boolean) => {
    if (!prompt || fb) return;
    const want = prompt.tc >= prompt.g.index;
    const ok = high === want;
    p.answer('indices', ok, performance.now() - shownAt, key(prompt.g));
    const r = [...recent, ok].slice(-MASTERY.indexPrompts);
    setRecent(r);
    if (
      r.length >= MASTERY.indexPrompts &&
      r.filter(Boolean).length / r.length >= MASTERY.indexPass
    )
      p.pass(
        'indices',
        `Passed index plays: ${Math.round((r.filter(Boolean).length / r.length) * 100)}% over ${r.length}`,
      );
    const g = prompt.g;
    setFb({
      ok,
      text: `${ok ? '✓' : '✗'} ${g.play.label}: index ${formatIndex(g.index)} (break-even true count ${g.breakEven.toFixed(1)}). At ${prompt.tc >= 0 ? '+' : ''}${prompt.tc}: ${want ? LABEL[g.play.high] : lowLabel(g)}.`,
    });
  };

  const acc = recent.length ? recent.filter(Boolean).length / recent.length : 0;
  return (
    <Page
      title="Index plays"
      intro={
        <>
          Some plays change with the count. Rule: make the index play when the true count is{' '}
          <strong>at or above</strong> the index. Generated for {describeRules(rules)}.
        </>
      }
    >
      {prompt && (
        <div className="space-y-3">
          <IndexPromptView prompt={prompt} />
          <div className="grid grid-cols-2 gap-2">
            <button className="btn-ghost text-lg" onClick={() => answer(true)} disabled={!!fb}>
              {LABEL[prompt.g.play.high]}
            </button>
            <button className="btn-ghost text-lg" onClick={() => answer(false)} disabled={!!fb}>
              {lowLabel(prompt.g)}
            </button>
          </div>
          <div aria-live="polite" className="min-h-10">
            {fb && (
              <div className="flex flex-wrap items-center gap-3">
                <p
                  className={
                    fb.ok
                      ? 'text-emerald-600 dark:text-emerald-400'
                      : 'text-red-600 dark:text-red-400'
                  }
                >
                  {fb.text}
                </p>
                <button className="btn-primary" autoFocus onClick={next}>
                  Next
                </button>
              </div>
            )}
          </div>
        </div>
      )}
      <div className="grid grid-cols-3 gap-2">
        <Stat
          label={`Last ${MASTERY.indexPrompts}`}
          value={recent.length ? pct(acc, 0) : '—'}
          hint={`${recent.length} answered`}
        />
        <Stat label="Pass mark" value={pct(MASTERY.indexPass, 0)} />
        <Stat
          label="Stage"
          value={p.passed.indices ? 'Passed' : 'In progress'}
          tone={p.passed.indices ? 'good' : undefined}
        />
      </div>
      {p.passed.indices && <Notice tone="good">Stage 7 passed.</Notice>}
      <section className="card">
        <h2 className="mb-2 font-semibold">Your index table (generated)</h2>
        <table className="w-full text-sm tabular-nums">
          <thead>
            <tr>
              <th className="text-left">Play</th>
              <th className="text-left">At or above the index</th>
              <th className="text-right">Index</th>
              <th className="text-right">Break-even TC</th>
            </tr>
          </thead>
          <tbody>
            {indices.map((g) => (
              <tr
                key={g.play.id}
                className={
                  g.play.high === 'surrender' && rules.surrender !== 'late' ? 'opacity-50' : ''
                }
              >
                <td>{g.play.label}</td>
                <td>{LABEL[g.play.high]}</td>
                <td className="text-right font-semibold">{formatIndex(g.index)}</td>
                <td className="text-right">
                  {Number.isFinite(g.breakEven) ? g.breakEven.toFixed(1) : '—'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted mt-2 text-xs">
          Computed by comparing the expected value of the two plays as the true count changes (an
          infinite-deck model of each count). Published tables from full simulations can differ by
          one in a few plays. Surrender plays are greyed out when surrender is not offered.
        </p>
      </section>
    </Page>
  );
}

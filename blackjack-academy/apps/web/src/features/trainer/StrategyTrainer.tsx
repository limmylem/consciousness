import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  createRng,
  describeRules,
  mistakeCost,
  type Action,
  type Card,
  type CellKind,
} from '@bja/engine';
import { useSettings } from '../../store/settings';
import { useProgress } from '../../store/progress';
import { useChart } from '../../lib/useEngine';
import {
  bestLegal,
  cardFor,
  cellKey,
  cellOfRef,
  drillCells,
  legalInitial,
  reasonFor,
  valuesFor,
  type CellRef,
} from '../../lib/cells';
import { weight, weightedPick, accuracy } from '../../lib/srs';
import { ActionButtons } from '../../components/ActionButtons';
import { CardRow, PlayingCard } from '../../components/PlayingCard';
import { ChartGrid } from '../../components/ChartGrid';
import { Loading, Notice, Page, ProgressBar, Segmented, Stat } from '../../components/ui';
import { MASTERY, SPEED_TARGETS_MS } from '../../config/app';
import { ACTION_LABEL, seconds, upLabel } from '../../lib/format';

type Mode = 'adaptive' | 'mastery';
type Focus = 'all' | CellKind;

interface Prompt {
  ref: CellRef;
  cards: Card[];
  up: Card;
  legal: Action[];
  shownAt: number;
}

interface Feedback {
  ok: boolean;
  chosen: Action;
  best: Action;
  cost: number;
  reason: string;
  ms: number;
}

export default function StrategyTrainer() {
  const rules = useSettings((s) => s.rules);
  const { chart, error } = useChart(rules);
  const progress = useProgress();
  const [mode, setMode] = useState<Mode>('adaptive');
  const [focus, setFocus] = useState<Focus>('all');
  const [prompt, setPrompt] = useState<Prompt | null>(null);
  const [fb, setFb] = useState<Feedback | null>(null);
  const [masteryRun, setMasteryRun] = useState(0);
  const [recent, setRecent] = useState<{ ok: boolean; ms: number }[]>([]);
  const [showHeat, setShowHeat] = useState(false);
  const rng = useRef(createRng(Date.now() & 0x7fffffff));
  const cells = useMemo(
    () => drillCells(focus === 'all' ? ['hard', 'soft', 'pair'] : [focus]),
    [focus],
  );
  const srs = progress.srs;

  const next = useCallback(() => {
    const now = Date.now();
    const ref =
      mode === 'mastery'
        ? rng.current.pick(cells)
        : weightedPick(cells, (c) => weight(srs[cellKey(rules, c)], now), rng.current);
    const vals = valuesFor(ref, rng.current);
    const cards = vals.map((v) => cardFor(v, rng.current));
    setPrompt({
      ref,
      cards,
      up: cardFor(ref.up, rng.current),
      legal: legalInitial(rules, vals),
      shownAt: performance.now(),
    });
    setFb(null);
  }, [cells, mode, rules, srs]);

  useEffect(() => {
    if (chart && !prompt) next();
  }, [chart, prompt, next]);

  // Reset the drill when mode, focus or rules change.
  useEffect(() => {
    setPrompt(null);
    setMasteryRun(0);
  }, [mode, focus, rules]);

  const answer = useCallback(
    (a: Action) => {
      if (!chart || !prompt || fb) return;
      const ms = performance.now() - prompt.shownAt;
      const cell = cellOfRef(chart, prompt.ref);
      const best = bestLegal(cell, prompt.legal);
      const ok = a === best;
      progress.answer('strategy', ok, ms, cellKey(rules, prompt.ref));
      setRecent((r) => [...r, { ok, ms }].slice(-20));
      setFb({
        ok,
        chosen: a,
        best,
        cost: mistakeCost(cell, a, prompt.legal),
        reason: reasonFor(rules, prompt.ref, cell, prompt.legal),
        ms,
      });
      if (mode === 'mastery') {
        const run = ok ? masteryRun + 1 : 0;
        setMasteryRun(run);
        if (run >= MASTERY.strategyStreak)
          progress.pass(
            'strategy',
            `Passed basic strategy mastery (${MASTERY.strategyStreak} in a row, ${describeRules(rules)})`,
          );
      }
    },
    [chart, prompt, fb, progress, rules, mode, masteryRun],
  );

  // Correct answers advance automatically; misses wait for Enter / Space / the button.
  useEffect(() => {
    if (!fb) return;
    if (fb.ok) {
      const t = setTimeout(next, 450);
      return () => clearTimeout(t);
    }
    const on = (e: KeyboardEvent) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        next();
      }
    };
    window.addEventListener('keydown', on);
    return () => window.removeEventListener('keydown', on);
  }, [fb, next]);

  if (error)
    return (
      <Page title="Basic strategy trainer">
        <Notice tone="warn">{error}</Notice>
      </Page>
    );
  if (!chart || !prompt) return <Loading what="Generating the strategy chart for your rules" />;

  const acc = recent.length ? recent.filter((r) => r.ok).length / recent.length : 0;
  const avgMs = recent.length ? recent.reduce((a, r) => a + r.ms, 0) / recent.length : 0;
  const phase =
    acc < 0.95 || recent.length < 20
      ? 'Accuracy first'
      : avgMs > SPEED_TARGETS_MS.fast
        ? `Speed: under ${SPEED_TARGETS_MS.fast / 1000} s`
        : avgMs > SPEED_TARGETS_MS.table
          ? `Speed: under ${SPEED_TARGETS_MS.table / 1000} s`
          : 'Table speed reached';
  const passed = progress.passed.strategy !== undefined;

  return (
    <Page
      title="Basic strategy trainer"
      intro={
        <>
          Rules: {describeRules(rules)}. Keys: H hit, S stand, D double, P split, R surrender. Enter
          for the next hand after a miss.
        </>
      }
      actions={
        <a className="btn-ghost" href="#/chart">
          Open chart
        </a>
      }
    >
      <div className="flex flex-wrap gap-3">
        <Segmented
          label="Mode"
          value={mode}
          onChange={setMode}
          options={[
            { value: 'adaptive', label: 'Adaptive drill' },
            { value: 'mastery', label: `Mastery test (${MASTERY.strategyStreak} in a row)` },
          ]}
        />
        <Segmented
          label="Hands"
          value={focus}
          onChange={setFocus}
          options={[
            { value: 'all', label: 'All' },
            { value: 'hard', label: 'Hard' },
            { value: 'soft', label: 'Soft' },
            { value: 'pair', label: 'Pairs' },
          ]}
        />
      </div>
      {passed && (
        <Notice tone="good">
          Stage 2 passed. Keep drilling for speed; the next stage is open on the home screen.
        </Notice>
      )}

      <div className="felt space-y-4 rounded-2xl p-4 text-white sm:p-6">
        <div className="flex items-center gap-3">
          <span className="w-20 text-sm opacity-80">Dealer</span>
          <PlayingCard card={prompt.up} size="lg" />
          <PlayingCard faceDown size="lg" />
        </div>
        <div className="flex items-center gap-3">
          <span className="w-20 text-sm opacity-80">You</span>
          <CardRow cards={prompt.cards} size="lg" label="Your hand" />
        </div>
      </div>

      <ActionButtons legal={prompt.legal} onAction={answer} disabled={!!fb} />

      <div aria-live="polite" className="min-h-24">
        {fb && (
          <div className={`card space-y-1 ${fb.ok ? 'border-emerald-500' : 'border-red-500'}`}>
            <p className="font-semibold">
              {fb.ok
                ? '✓ Correct'
                : `✗ ${ACTION_LABEL[fb.chosen]} — the best play is ${ACTION_LABEL[fb.best]}`}{' '}
              <span className="muted text-sm font-normal">({seconds(fb.ms)})</span>
            </p>
            <p className="text-sm">{fb.reason}</p>
            {!fb.ok && (
              <>
                <p className="text-sm">
                  Cost of this mistake: <strong>{(fb.cost * 100).toFixed(1)}%</strong> of the bet on
                  average ({(fb.cost * 10).toFixed(2)} chips on a 10-chip bet).
                </p>
                <button className="btn-primary mt-1" onClick={next} autoFocus>
                  Next hand
                </button>
              </>
            )}
          </div>
        )}
      </div>

      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        {mode === 'mastery' ? (
          <Stat
            label="Mastery run"
            value={`${masteryRun} / ${MASTERY.strategyStreak}`}
            hint={<ProgressBar value={masteryRun / MASTERY.strategyStreak} label="Mastery run" />}
          />
        ) : (
          <Stat label="Current run" value={progress.skills.strategy.run} />
        )}
        <Stat label="Last 20 accuracy" value={`${Math.round(acc * 100)}%`} />
        <Stat label="Last 20 avg time" value={recent.length ? seconds(avgMs) : '—'} />
        <Stat label="Phase" value={<span className="text-base">{phase}</span>} />
      </div>

      <section className="card space-y-2">
        <div className="flex items-center justify-between">
          <h2 className="font-semibold">Weak-spot heat map</h2>
          <button
            className="btn-ghost !min-h-9 text-sm"
            onClick={() => setShowHeat(!showHeat)}
            aria-expanded={showHeat}
          >
            {showHeat ? 'Hide' : 'Show'}
          </button>
        </div>
        {showHeat && (
          <>
            <p className="muted text-sm">
              Red outlines mark cells you get wrong or have not seen. The adaptive drill shows these
              more often.
            </p>
            {(['hard', 'soft', 'pair'] as const).map((k) => (
              <ChartGrid
                key={k}
                chart={chart}
                kind={k}
                heat={(key) => {
                  const [kind, row, up] = key.split(':');
                  return accuracy(
                    srs[
                      cellKey(rules, { kind: kind as CellKind, row: Number(row), up: Number(up) })
                    ],
                  );
                }}
              />
            ))}
          </>
        )}
      </section>
      <p className="muted text-xs">
        Dealer upcard {upLabel(prompt.ref.up)}. Chart generated by this app's solver for your rules.
      </p>
    </Page>
  );
}

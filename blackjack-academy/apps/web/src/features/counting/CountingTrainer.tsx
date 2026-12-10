/**
 * Hi-Lo counting trainer: single cards → pairs (cancellation) → groups → full
 * deck → multi-deck shoe → table-speed rounds, with random count checks,
 * distraction mode and error analysis.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  cardValue,
  createRng,
  HI_LO,
  makeDecks,
  recommend,
  Round,
  Shoe,
  type Card,
  type Chart,
  type Rng,
} from '@bja/engine';
import { useProgress } from '../../store/progress';
import { useSettings } from '../../store/settings';
import { useChart } from '../../lib/useEngine';
import { CardRow, PlayingCard } from '../../components/PlayingCard';
import { CountInput } from '../../components/CountInput';
import { Distractions } from '../../components/Distractions';
import { TableView } from '../../components/TableView';
import { Loading, Notice, Page, Segmented, Stat } from '../../components/ui';
import { MASTERY } from '../../config/app';
import { pct, seconds, upLabel } from '../../lib/format';

type Mode = 'single' | 'pairs' | 'groups' | 'deck' | 'shoe' | 'table';

const MODES: { value: Mode; label: string }[] = [
  { value: 'single', label: '1. Single cards' },
  { value: 'pairs', label: '2. Pairs' },
  { value: 'groups', label: '3. Groups' },
  { value: 'deck', label: '4. Full deck' },
  { value: 'shoe', label: '5. Multi-deck' },
  { value: 'table', label: '6. Table speed' },
];

const tag = (c: Card) => HI_LO.tags[cardValue(c)];
const sum = (cs: readonly Card[]) => cs.reduce((a, c) => a + tag(c), 0);

export default function CountingTrainer() {
  const [mode, setMode] = useState<Mode>('single');
  const passed = useProgress((p) => p.passed.counting !== undefined);
  return (
    <Page
      title="Hi-Lo counting trainer"
      intro={
        <>
          Hi-Lo values: <strong>2–6 = +1</strong>, <strong>7–9 = 0</strong>,{' '}
          <strong>10, J, Q, K, A = −1</strong>. Keep a running total of every card you see. Mastery:
          count a full deck correctly {MASTERY.deckCountRuns} times in a row, each under{' '}
          {MASTERY.deckCountMs / 1000} seconds.
        </>
      }
    >
      <Segmented label="Drill" value={mode} onChange={setMode} options={MODES} />
      {passed && (
        <Notice tone="good">
          Stage 4 passed. Push the full deck under 30 seconds and practise the shoe with
          distractions.
        </Notice>
      )}
      {mode === 'single' && <FlashDrill key="1" size={1} />}
      {mode === 'pairs' && <FlashDrill key="2" size={2} />}
      {mode === 'groups' && <FlashDrill key="3" size={3} />}
      {mode === 'deck' && <DeckDrill />}
      {mode === 'shoe' && <ShoeDrill />}
      {mode === 'table' && <TableDrill />}
    </Page>
  );
}

/* ---------- flash drills ---------- */

function FlashDrill({ size }: { size: 1 | 2 | 3 }) {
  const answer = useProgress((p) => p.answer);
  const rng = useRef(createRng(Date.now() & 0xffffff));
  const deal = useCallback((): Card[] => {
    const n = size === 3 ? 3 + rng.current.int(2) : size;
    return rng.current.shuffle(makeDecks(1)).slice(0, n);
  }, [size]);
  const [cards, setCards] = useState<Card[]>(deal);
  const [shownAt, setShownAt] = useState(() => performance.now());
  const [fb, setFb] = useState<{ ok: boolean; want: number; got: number } | null>(null);
  const [stats, setStats] = useState({ n: 0, ok: 0, ms: 0 });
  const [byValue, setByValue] = useState<Record<number, { n: number; miss: number }>>({});
  const [missed, setMissed] = useState<Card[][]>([]);
  const range =
    size === 1 ? [-1, 0, 1] : size === 2 ? [-2, -1, 0, 1, 2] : [-4, -3, -2, -1, 0, 1, 2, 3, 4];

  const respond = useCallback(
    (v: number) => {
      if (fb) return;
      const ms = performance.now() - shownAt;
      const want = sum(cards);
      const ok = v === want;
      answer('counting', ok, ms);
      setStats((s) => ({ n: s.n + 1, ok: s.ok + (ok ? 1 : 0), ms: s.ms + ms }));
      setByValue((b) => {
        const out = { ...b };
        for (const c of cards) {
          const k = cardValue(c);
          const cur = out[k] ?? { n: 0, miss: 0 };
          out[k] = { n: cur.n + 1, miss: cur.miss + (ok ? 0 : 1) };
        }
        return out;
      });
      if (!ok) setMissed((m) => [cards, ...m].slice(0, 6));
      setFb({ ok, want, got: v });
      setTimeout(
        () => {
          setCards(deal());
          setFb(null);
          setShownAt(performance.now());
        },
        ok ? 350 : 1400,
      );
    },
    [fb, shownAt, cards, answer, deal],
  );

  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      if (size !== 1) {
        const n = Number(e.key);
        if (e.key >= '0' && e.key <= '4') respond(e.altKey || e.shiftKey ? -n : n);
        return;
      }
      if (e.key === 'ArrowLeft') respond(-1);
      else if (e.key === 'ArrowDown' || e.key === '0') respond(0);
      else if (e.key === 'ArrowRight') respond(1);
    };
    window.addEventListener('keydown', on);
    return () => window.removeEventListener('keydown', on);
  }, [respond, size]);

  const worst = Object.entries(byValue)
    .filter(([, v]) => v.miss > 0)
    .sort((a, b) => b[1].miss / b[1].n - a[1].miss / a[1].n)
    .slice(0, 4);

  return (
    <div className="space-y-4">
      <p className="muted text-sm">
        {size === 1 && 'What is this card worth? Keys: ← −1, ↓ 0, → +1.'}
        {size === 2 &&
          'What do these two cards add up to? A high and a low card cancel out — learn to see pairs as 0 at a glance. Keys: 0–2, with Shift for negative.'}
        {size === 3 &&
          'Net value of the group. Cancel pairs first, then count what is left. Keys: 0–4, with Shift for negative.'}
      </p>
      <div className="felt flex min-h-48 items-center justify-center rounded-2xl p-6">
        <CardRow cards={cards} size="lg" label="Cards to count" />
      </div>
      <div
        className="grid gap-2"
        style={{ gridTemplateColumns: `repeat(${range.length}, minmax(0, 1fr))` }}
      >
        {range.map((v) => (
          <button
            key={v}
            className="btn-ghost text-lg font-semibold tabular-nums"
            onClick={() => respond(v)}
            disabled={!!fb}
          >
            {v > 0 ? `+${v}` : v === 0 ? '0' : `−${-v}`}
          </button>
        ))}
      </div>
      <p
        aria-live="polite"
        className={`min-h-6 ${fb?.ok ? 'text-emerald-600 dark:text-emerald-400' : 'text-red-600 dark:text-red-400'}`}
      >
        {fb &&
          (fb.ok
            ? '✓'
            : `✗ The answer is ${fb.want > 0 ? '+' : ''}${fb.want}: ${cards.map((c) => `${c.rank === 'T' ? '10' : c.rank} (${tag(c) > 0 ? '+' : ''}${tag(c)})`).join(', ')}`)}
      </p>
      <div className="grid grid-cols-3 gap-2">
        <Stat label="Answered" value={stats.n} />
        <Stat label="Accuracy" value={stats.n ? pct(stats.ok / stats.n, 0) : '—'} />
        <Stat label="Avg time" value={stats.n ? seconds(stats.ms / stats.n) : '—'} />
      </div>
      {(worst.length > 0 || missed.length > 0) && (
        <div className="card space-y-2">
          <h2 className="font-semibold">Error analysis</h2>
          {worst.length > 0 && (
            <p className="text-sm">
              Cards involved in most misses:{' '}
              {worst.map(([v, s]) => `${upLabel(Number(v))} (${s.miss}/${s.n})`).join(', ')}
            </p>
          )}
          {missed.length > 0 && (
            <div className="flex flex-wrap gap-3">
              {missed.map((m, i) => (
                <div key={i} className="flex items-center gap-1">
                  <CardRow cards={m} size="sm" />
                  <span className="text-sm">= {sum(m)}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

/* ---------- count checks shared by deck / shoe / table ---------- */

interface Check {
  at: number;
  actual: number;
  answer: number;
}

function DriftReport({
  checks,
  finalActual,
  finalAnswer,
}: {
  checks: Check[];
  finalActual?: number;
  finalAnswer?: number;
}) {
  const all = [...checks];
  if (finalActual !== undefined && finalAnswer !== undefined)
    all.push({ at: -1, actual: finalActual, answer: finalAnswer });
  const firstBad = all.findIndex((c) => c.actual !== c.answer);
  const okChecks = checks.filter((c) => c.actual === c.answer).length;
  return (
    <div className="card space-y-2">
      <h2 className="font-semibold">Error analysis</h2>
      {checks.length > 0 && (
        <p className="text-sm">
          Count checks: {okChecks} of {checks.length} exact,{' '}
          {checks.filter((c) => Math.abs(c.actual - c.answer) <= 1).length} within ±1.
        </p>
      )}
      {firstBad === -1 ? (
        <p className="text-sm">No drift: every count you gave was exact.</p>
      ) : (
        <p className="text-sm">
          Your count first drifted{' '}
          {firstBad === 0 ? 'before the first check' : `after card ${all[firstBad - 1].at}`}
          {all[firstBad].at > 0 ? ` and by card ${all[firstBad].at}` : ' and by the end'} (you said{' '}
          {all[firstBad].answer}, actual {all[firstBad].actual}).
        </p>
      )}
      {checks.length > 0 && (
        <ol className="flex flex-wrap gap-2 text-xs">
          {checks.map((c, i) => (
            <li
              key={i}
              className={`rounded px-2 py-1 ${c.actual === c.answer ? 'bg-emerald-100 dark:bg-emerald-900/50' : 'bg-red-100 dark:bg-red-900/50'}`}
            >
              card {c.at}: {c.answer} / {c.actual}
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}

function nextCheckGap(r: Rng, min: number, max: number) {
  return min + r.int(max - min + 1);
}

/* ---------- full deck ---------- */

function DeckDrill() {
  const p = useProgress();
  const [hidden, setHidden] = useState(0);
  const [checksOn, setChecksOn] = useState(true);
  const rng = useRef(createRng(Date.now() & 0xffffff));
  const [deck, setDeck] = useState<Card[] | null>(null);
  const [i, setI] = useState(0);
  const [start, setStart] = useState(0);
  const [paused, setPaused] = useState(0);
  const [pauseAt, setPauseAt] = useState<number | null>(null);
  const [checkAt, setCheckAt] = useState<number[]>([]);
  const [checks, setChecks] = useState<Check[]>([]);
  const [result, setResult] = useState<{ ms: number; answer: number; actual: number } | null>(null);

  const begin = () => {
    const d = rng.current.shuffle(makeDecks(1)).slice(hidden);
    setDeck(d);
    setI(0);
    setStart(performance.now());
    setPaused(0);
    setChecks([]);
    setResult(null);
    const pts: number[] = [];
    if (checksOn)
      for (
        let k = nextCheckGap(rng.current, 8, 14);
        k < d.length - 4;
        k += nextCheckGap(rng.current, 9, 16)
      )
        pts.push(k);
    setCheckAt(pts);
  };

  const done = deck !== null && i >= deck.length;
  const inCheck = deck !== null && pauseAt !== null;
  const advance = useCallback(() => {
    if (!deck || done || pauseAt !== null) return;
    const ni = i + 1;
    setI(ni);
    if (checkAt.includes(ni)) setPauseAt(performance.now());
  }, [deck, done, pauseAt, i, checkAt]);

  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      if (e.key === ' ' || e.key === 'ArrowRight') {
        const t = e.target as HTMLElement;
        if (t.tagName === 'INPUT') return;
        e.preventDefault();
        advance();
      }
    };
    window.addEventListener('keydown', on);
    return () => window.removeEventListener('keydown', on);
  }, [advance]);

  const finish = (answer: number) => {
    if (!deck) return;
    const ms = performance.now() - start - paused;
    const actual = sum(deck);
    const ok = answer === actual;
    setResult({ ms, answer, actual });
    p.answer('counting', ok, ms / deck.length);
    if (hidden === 0) {
      p.deckRun(ms, ok);
      const runs = [...useProgress.getState().deckRuns].slice(-MASTERY.deckCountRuns);
      if (
        runs.length >= MASTERY.deckCountRuns &&
        runs.every((r) => r.correct && r.ms <= MASTERY.deckCountMs)
      )
        p.pass(
          'counting',
          `Passed Hi-Lo counting: ${MASTERY.deckCountRuns} full decks in a row, correct, under ${MASTERY.deckCountMs / 1000} s`,
        );
    }
  };

  if (!deck)
    return (
      <div className="card space-y-3">
        <p>
          Turn the cards one at a time (Space, → or tap) and keep the running count. A full deck
          always ends at zero; hide some cards to make the final answer a real test.
        </p>
        <div className="flex flex-wrap gap-3">
          <Segmented
            label="Hidden cards"
            value={hidden}
            onChange={setHidden}
            options={[0, 1, 2, 3].map((n) => ({
              value: n,
              label: n === 0 ? 'Full deck' : `Hide ${n}`,
            }))}
          />
          <label className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              className="size-4"
              checked={checksOn}
              onChange={(e) => setChecksOn(e.target.checked)}
            />{' '}
            Random count checks
          </label>
        </div>
        {hidden > 0 && (
          <p className="muted text-sm">
            With hidden cards, only full-deck runs count towards mastery.
          </p>
        )}
        <button className="btn-primary" onClick={begin}>
          Start
        </button>
        {p.deckRuns.length > 0 && (
          <p className="muted text-sm">
            Last runs:{' '}
            {p.deckRuns
              .slice(-5)
              .map((r) => `${seconds(r.ms)} ${r.correct ? '✓' : '✗'}`)
              .join(' · ')}
          </p>
        )}
      </div>
    );

  return (
    <div className="space-y-3">
      <div
        className="felt flex min-h-56 flex-col items-center justify-center gap-2 rounded-2xl p-6 text-white"
        onClick={advance}
        role="button"
        tabIndex={0}
        aria-label="Next card"
      >
        {!done && !inCheck && <PlayingCard card={deck[i]} size="lg" />}
        {inCheck && <p className="text-lg">Count check</p>}
        {done && !result && <p className="text-lg">Deck finished</p>}
        <p className="text-sm opacity-80">
          Card {Math.min(i + 1, deck.length)} of {deck.length}
        </p>
      </div>
      {inCheck && (
        <CountInput
          label="Running count so far"
          submitLabel="Continue"
          onSubmit={(v) => {
            const actual = sum(deck.slice(0, i));
            setChecks((c) => [...c, { at: i, actual, answer: v }]);
            p.answer('counting', v === actual, 0);
            setPaused((x) => x + (performance.now() - (pauseAt ?? performance.now())));
            setPauseAt(null);
          }}
        />
      )}
      {done && !result && (
        <CountInput
          label={
            hidden ? 'Final running count (tells you the hidden cards)' : 'Final running count'
          }
          onSubmit={finish}
        />
      )}
      {result && (
        <>
          <Notice tone={result.answer === result.actual ? 'good' : 'warn'}>
            {result.answer === result.actual
              ? '✓ Correct'
              : `✗ The final count was ${result.actual}, you said ${result.answer}`}{' '}
            · {seconds(result.ms)} (
            {hidden === 0
              ? `target under 30 s; mastery under ${MASTERY.deckCountMs / 1000} s`
              : `${hidden} hidden`}
            )
          </Notice>
          <DriftReport checks={checks} finalActual={result.actual} finalAnswer={result.answer} />
          <button className="btn-primary" onClick={begin}>
            Again
          </button>
          <button className="btn-ghost ml-2" onClick={() => setDeck(null)}>
            Settings
          </button>
        </>
      )}
    </div>
  );
}

/* ---------- multi-deck shoe at speed ---------- */

function ShoeDrill() {
  const p = useProgress();
  const [decks, setDecks] = useState(2);
  const [speed, setSpeed] = useState(1.5);
  const [distract, setDistract] = useState(false);
  const rng = useRef(createRng(Date.now() & 0xffffff));
  const [cards, setCards] = useState<Card[] | null>(null);
  const [i, setI] = useState(0);
  const [checkAt, setCheckAt] = useState<number[]>([]);
  const [phase, setPhase] = useState<'dealing' | 'check' | 'final' | 'done'>('dealing');
  const [checks, setChecks] = useState<Check[]>([]);
  const [qs, setQs] = useState({ n: 0, ok: 0 });

  const begin = () => {
    const all = rng.current.shuffle(makeDecks(decks));
    const n = Math.floor(all.length * 0.75);
    setCards(all.slice(0, n));
    setI(0);
    setChecks([]);
    setPhase('dealing');
    setQs({ n: 0, ok: 0 });
    const pts: number[] = [];
    for (
      let k = nextCheckGap(rng.current, 15, 30);
      k < n - 5;
      k += nextCheckGap(rng.current, 20, 45)
    )
      pts.push(k);
    setCheckAt(pts);
  };

  useEffect(() => {
    if (!cards || phase !== 'dealing') return;
    const t = setTimeout(() => {
      const ni = i + 1;
      if (ni >= cards.length) setPhase('final');
      else {
        setI(ni);
        if (checkAt.includes(ni)) setPhase('check');
      }
    }, 1000 / speed);
    return () => clearTimeout(t);
  }, [cards, i, phase, speed, checkAt]);

  if (!cards)
    return (
      <div className="card space-y-3">
        <p>
          Cards are dealt automatically. The deal stops at random moments and asks for the running
          count.
        </p>
        <div className="flex flex-wrap gap-3">
          <Segmented
            label="Decks"
            value={decks}
            onChange={setDecks}
            options={[1, 2, 6].map((d) => ({ value: d, label: `${d} deck${d > 1 ? 's' : ''}` }))}
          />
          <Segmented
            label="Speed"
            value={speed}
            onChange={setSpeed}
            options={[0.75, 1, 1.5, 2, 3, 4].map((s) => ({ value: s, label: `${s}/s` }))}
          />
          <label className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              className="size-4"
              checked={distract}
              onChange={(e) => setDistract(e.target.checked)}
            />{' '}
            Distraction mode
          </label>
        </div>
        <button className="btn-primary" onClick={begin}>
          Start
        </button>
      </div>
    );

  // Cards 0..i have been shown (at a check, card i is the last one seen).
  const actual = sum(cards.slice(0, i + 1));
  return (
    <div className="space-y-3">
      <div className="felt relative flex min-h-64 flex-col items-center justify-center gap-2 overflow-hidden rounded-2xl p-6 text-white">
        {phase === 'dealing' && <PlayingCard card={cards[i]} size="lg" />}
        {phase === 'check' && <p className="text-lg">Count check</p>}
        {(phase === 'final' || phase === 'done') && <p className="text-lg">Cut card reached</p>}
        <p className="text-sm opacity-80">
          Card {i + 1} of {cards.length}
        </p>
        <Distractions
          active={distract && phase === 'dealing'}
          onQuestion={(ok) => setQs((q) => ({ n: q.n + 1, ok: q.ok + (ok ? 1 : 0) }))}
        />
      </div>
      {(phase === 'check' || phase === 'final') && (
        <CountInput
          key={`${i}-${phase}`}
          label="Running count"
          submitLabel={phase === 'final' ? 'Finish' : 'Continue'}
          onSubmit={(v) => {
            setChecks((c) => [...c, { at: i + 1, actual, answer: v }]);
            p.answer('counting', v === actual, 0);
            setPhase(phase === 'final' ? 'done' : 'dealing');
          }}
        />
      )}
      {phase === 'done' && (
        <>
          <DriftReport checks={checks} />
          {qs.n > 0 && (
            <p className="text-sm">
              Distraction questions answered correctly: {qs.ok} of {qs.n}.
            </p>
          )}
          <button className="btn-primary" onClick={begin}>
            Again
          </button>
          <button className="btn-ghost ml-2" onClick={() => setCards(null)}>
            Settings
          </button>
        </>
      )}
      {phase === 'dealing' && (
        <button className="btn-ghost" onClick={() => setPhase('final')}>
          Stop and check now
        </button>
      )}
    </div>
  );
}

/* ---------- table-speed rounds ---------- */

/** Play a whole round with basic strategy for every seat (used by the table drill and the casino table). */
export function autoRound(chart: Chart, round: Round): Round {
  if (round.phase === 'insurance') round.insure(round.seats.map(() => false));
  while (round.phase === 'player')
    round.act(recommend(chart, round.currentHand!.cards, round.upcard, round.legalActions()));
  return round;
}

function TableDrill() {
  const rules = useSettings((s) => s.rules);
  const { chart } = useChart(rules);
  const p = useProgress();
  const [pace, setPace] = useState(700);
  const [distract, setDistract] = useState(false);
  const [running, setRunning] = useState(false);
  const rng = useRef(createRng(Date.now() & 0xffffff));
  const shoe = useMemo(() => new Shoe({ ...rules, shuffle: 'shoe' }, rng.current), [rules]);
  const [round, setRound] = useState<Round | null>(null);
  const [revealed, setRevealed] = useState(0);
  const [rc, setRc] = useState(0);
  const [roundsLeftToCheck, setRoundsLeftToCheck] = useState(2);
  const [checking, setChecking] = useState(false);
  const [checks, setChecks] = useState<Check[]>([]);
  const [cardsSeen, setCardsSeen] = useState(0);
  const [shuffles, setShuffles] = useState(0);

  const newRound = useCallback(() => {
    if (!chart) return;
    if (shoe.prepareRound()) {
      setRc(0);
      setShuffles((n) => n + 1);
    }
    const r = autoRound(chart, new Round(rules, shoe, [10, 10, 10]));
    setRound(r);
    setRevealed(0);
  }, [chart, rules, shoe]);

  useEffect(() => {
    if (!running || checking || !round) return;
    const t = setTimeout(
      () => {
        if (revealed < round.seen.length) {
          setRc((x) => x + tag(round.seen[revealed]));
          setCardsSeen((n) => n + 1);
          setRevealed(revealed + 1);
        } else {
          round.discard();
          const left = roundsLeftToCheck - 1;
          if (left <= 0) {
            setChecking(true);
            setRoundsLeftToCheck(1 + rng.current.int(3));
          } else setRoundsLeftToCheck(left);
          newRound();
        }
      },
      revealed < round.seen.length ? pace : pace * 2.5,
    );
    return () => clearTimeout(t);
  }, [running, checking, round, revealed, pace, roundsLeftToCheck, newRound]);

  if (!chart) return <Loading what="Preparing the table" />;
  const seenSet = new Set(round ? round.seen.slice(0, revealed) : []);
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-3">
        <Segmented
          label="Dealer pace"
          value={pace}
          onChange={setPace}
          options={[1200, 900, 700, 500, 350].map((ms) => ({
            value: ms,
            label: `${(1000 / ms).toFixed(1)} cards/s`,
          }))}
        />
        <label className="flex items-center gap-2 text-sm">
          <input
            type="checkbox"
            className="size-4"
            checked={distract}
            onChange={(e) => setDistract(e.target.checked)}
          />{' '}
          Distraction mode
        </label>
        <button
          className="btn-primary"
          onClick={() => {
            if (!round) newRound();
            setRunning(!running);
          }}
        >
          {running ? 'Pause' : round ? 'Resume' : 'Start dealing'}
        </button>
      </div>
      <p className="muted text-sm">
        Three players at a 6-deck shoe. Count every card, including other players’ cards and the
        dealer’s hole card when it is turned over. After a few rounds the dealer pauses for a count
        check.
      </p>
      <div className="felt relative min-h-72 overflow-hidden rounded-2xl p-4 text-white">
        {round && (
          <TableView
            dealer={round.dealer}
            seats={round.seats.map((s, i) => ({ label: `Player ${i + 1}`, hands: s.hands }))}
            isRevealed={(c) => seenSet.has(c)}
          />
        )}
        <Distractions active={distract && running && !checking} />
      </div>
      {checking && (
        <CountInput
          label="Running count"
          submitLabel="Continue"
          onSubmit={(v) => {
            setChecks((c) => [...c, { at: cardsSeen, actual: rc, answer: v }]);
            p.answer('counting', v === rc, 0);
            setChecking(false);
          }}
        />
      )}
      {checks.length > 0 && <DriftReport checks={checks} />}
      {shuffles > 0 && (
        <Notice>
          The shoe has been shuffled {shuffles} time{shuffles > 1 ? 's' : ''}: start your count
          again from 0 after each shuffle.
        </Notice>
      )}
      <p className="muted text-xs">
        The running count resets when the shoe is shuffled (
        {Math.round(shoe.decksRemaining * 10) / 10} decks left).
      </p>
    </div>
  );
}

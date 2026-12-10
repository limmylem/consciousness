/**
 * Certification exam (brief section 9). Five sections, thresholds in
 * `EXAM` (config/app.ts). Each section can be retaken; passing all five
 * passes the casino stage and unlocks the certificate.
 */
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import {
  cardValue,
  createRng,
  describeRules,
  estimateDecksRemaining,
  formatIndex,
  HI_LO,
  makeDecks,
  Round,
  Shoe,
  trueCount,
  type Action,
  type Card,
  type Rng,
  type Rules,
} from '@bja/engine';
import { useSettings } from '../../store/settings';
import { useProgress } from '../../store/progress';
import { useChart, useIndices } from '../../lib/useEngine';
import {
  bestLegal,
  cardFor,
  cellOfRef,
  drillCells,
  legalInitial,
  valuesFor,
  type CellRef,
} from '../../lib/cells';
import { ActionButtons } from '../../components/ActionButtons';
import { CardRow, PlayingCard } from '../../components/PlayingCard';
import { CountInput } from '../../components/CountInput';
import { Distractions } from '../../components/Distractions';
import { TableView } from '../../components/TableView';
import { Loading, Notice, Page, ProgressBar } from '../../components/ui';
import { EXAM } from '../../config/app';
import { ACTION_LABEL, pct, seconds, upLabel } from '../../lib/format';
import { autoRound } from '../counting/CountingTrainer';
import { DiscardTray } from '../truecount/TrueCountDrill';
import {
  indexPrompt,
  IndexPromptView,
  LABEL,
  lowLabel,
  usableIndices,
  type IndexPrompt,
} from '../indices/IndexDrill';

export type SectionId = 'strategy' | 'deck' | 'shoe' | 'truecount' | 'indices';

export const SECTIONS: { id: SectionId; title: string; test: string }[] = [
  {
    id: 'strategy',
    title: 'Basic strategy at table speed',
    test: `${EXAM.strategyHands} hands in a row, no mistakes, each within ${seconds(EXAM.strategyMaxMs)}.`,
  },
  {
    id: 'deck',
    title: 'Full-deck counts',
    test: `${EXAM.deckRuns} decks in a row, correct running count, each under ${seconds(EXAM.deckMaxMs)}.`,
  },
  {
    id: 'shoe',
    title: 'Shoe with distractions',
    test: `A ${EXAM.shoeDecks}-deck shoe at table pace with distractions; every count check within ±${EXAM.shoeCheckTolerance}.`,
  },
  {
    id: 'truecount',
    title: 'True count',
    test: `${EXAM.trueCountPrompts} prompts at ${pct(EXAM.trueCountAccuracy, 0)} or better.`,
  },
  {
    id: 'indices',
    title: 'Index plays',
    test: `${EXAM.indexPrompts} prompts at ${pct(EXAM.indexAccuracy, 0)} or better.`,
  },
];

type Done = (passed: boolean, detail: string) => void;

const tag = (c: Card) => HI_LO.tags[cardValue(c)];
const newRng = () => createRng((Date.now() ^ (performance.now() * 1000)) & 0x7fffffff);

export default function Exam() {
  const exam = useProgress((p) => p.exam);
  const progress = useProgress();
  const [active, setActive] = useState<SectionId | null>(null);
  const allPassed = SECTIONS.every((s) => exam[s.id]?.passed);

  const done =
    (id: SectionId): Done =>
    (passed, detail) => {
      progress.examResult(id, passed, detail);
      const st = useProgress.getState();
      if (SECTIONS.every((s) => st.exam[s.id]?.passed))
        st.pass('casino', 'Passed the certification exam');
    };

  if (active) {
    const s = SECTIONS.find((x) => x.id === active)!;
    return (
      <Page
        title={`Exam: ${s.title}`}
        intro={s.test}
        actions={
          <button className="btn-ghost" onClick={() => setActive(null)}>
            Back to exam overview
          </button>
        }
      >
        {active === 'strategy' && <StrategySection onDone={done('strategy')} />}
        {active === 'deck' && <DeckSection onDone={done('deck')} />}
        {active === 'shoe' && <ShoeSection onDone={done('shoe')} />}
        {active === 'truecount' && <TrueCountSection onDone={done('truecount')} />}
        {active === 'indices' && <IndexSection onDone={done('indices')} />}
      </Page>
    );
  }

  return (
    <Page
      title="Certification exam"
      intro="Five sections. Take them in any order and retake any section as often as you like. Practice chips only; the exam measures accuracy and speed, not winnings."
    >
      <ol className="space-y-2">
        {SECTIONS.map((s, i) => {
          const r = exam[s.id];
          return (
            <li key={s.id} className="card flex flex-wrap items-center justify-between gap-3">
              <div>
                <p className="font-semibold">
                  {i + 1}. {s.title}
                </p>
                <p className="muted text-sm">{s.test}</p>
                {r && (
                  <p
                    className={`text-sm ${r.passed ? 'text-emerald-600 dark:text-emerald-400' : 'text-red-600 dark:text-red-400'}`}
                  >
                    {r.passed ? 'Passed' : 'Not passed'} — {r.detail}
                  </p>
                )}
              </div>
              <button
                className={r?.passed ? 'btn-ghost' : 'btn-primary'}
                onClick={() => setActive(s.id)}
              >
                {r ? 'Retake' : 'Start'}
              </button>
            </li>
          );
        })}
      </ol>
      {allPassed ? (
        <Notice tone="good">
          All sections passed.{' '}
          <a className="underline" href="#/certificate">
            View your certificate
          </a>
          .
        </Notice>
      ) : (
        <p className="muted text-sm">Pass all five to receive a certificate.</p>
      )}
    </Page>
  );
}

function Result({
  passed,
  children,
  onRetry,
}: {
  passed: boolean;
  children: ReactNode;
  onRetry: () => void;
}) {
  return (
    <div className="space-y-3">
      <Notice tone={passed ? 'good' : 'warn'}>
        <strong>{passed ? 'Section passed.' : 'Section not passed.'}</strong> {children}
      </Notice>
      <button className="btn-ghost" onClick={onRetry}>
        Try again
      </button>
    </div>
  );
}

/* ---------- 1. basic strategy ---------- */

interface StratPrompt {
  ref: CellRef;
  cards: Card[];
  up: Card;
  legal: Action[];
}

function makeStrat(rules: Rules, cells: CellRef[], r: Rng): StratPrompt {
  const ref = r.pick(cells);
  const [a, b] = valuesFor(ref, r);
  return {
    ref,
    cards: [cardFor(a, r), cardFor(b, r)],
    up: cardFor(ref.up, r),
    legal: legalInitial(rules, [a, b]),
  };
}

export function StrategySection({ onDone }: { onDone: Done }) {
  const rules = useSettings((s) => s.rules);
  const { chart } = useChart(rules);
  const rng = useRef(newRng());
  const cells = useMemo(() => drillCells(), []);
  const [n, setN] = useState(0);
  const [prompt, setPrompt] = useState<StratPrompt | null>(null);
  const [fail, setFail] = useState<string | null>(null);
  const [finished, setFinished] = useState(false);
  const t0 = useRef(0);

  useEffect(() => {
    if (prompt) t0.current = performance.now();
  }, [prompt]);

  if (!chart) return <Loading what="Generating the chart for your rules" />;

  const start = () => {
    setN(0);
    setFail(null);
    setFinished(false);
    setPrompt(makeStrat(rules, cells, rng.current));
  };

  const answer = (a: Action) => {
    if (!prompt) return;
    const ms = performance.now() - t0.current;
    const want = bestLegal(cellOfRef(chart, prompt.ref), prompt.legal);
    const hand = `${prompt.cards.map((c) => c.rank).join(',')} vs ${upLabel(prompt.ref.up)}`;
    if (a !== want || ms > EXAM.strategyMaxMs) {
      const why =
        a !== want
          ? `${hand}: you chose ${ACTION_LABEL[a]}, correct is ${ACTION_LABEL[want]}.`
          : `${hand}: ${seconds(ms)} is slower than ${seconds(EXAM.strategyMaxMs)}.`;
      setFail(why);
      setPrompt(null);
      onDone(false, `stopped at hand ${n + 1} of ${EXAM.strategyHands}`);
      return;
    }
    if (n + 1 >= EXAM.strategyHands) {
      setFinished(true);
      setPrompt(null);
      onDone(true, `${EXAM.strategyHands}/${EXAM.strategyHands} correct at table speed`);
      return;
    }
    setN(n + 1);
    setPrompt(makeStrat(rules, cells, rng.current));
  };

  if (fail)
    return (
      <Result passed={false} onRetry={start}>
        {fail}
      </Result>
    );
  if (finished)
    return (
      <Result passed onRetry={start}>
        {EXAM.strategyHands} correct decisions in a row.
      </Result>
    );
  if (!prompt)
    return (
      <div className="card space-y-2">
        <p>Rules: {describeRules(rules)}. Keys: H, S, D, P, R.</p>
        <button className="btn-primary" onClick={start}>
          Start
        </button>
      </div>
    );
  return (
    <div className="space-y-3">
      <ProgressBar
        value={n / EXAM.strategyHands}
        label={`Hand ${n + 1} of ${EXAM.strategyHands}`}
      />
      <div className="felt flex flex-wrap items-center gap-6 rounded-2xl p-4 text-white">
        <div className="flex items-center gap-2">
          <span className="text-sm opacity-80">Dealer</span>
          <PlayingCard card={prompt.up} size="md" />
        </div>
        <div className="flex items-center gap-2">
          <span className="text-sm opacity-80">You</span>
          <CardRow cards={prompt.cards} size="md" label="Your hand" />
        </div>
      </div>
      <ActionButtons legal={prompt.legal} onAction={answer} />
    </div>
  );
}

/* ---------- 2. full-deck counts ---------- */

export function DeckSection({ onDone }: { onDone: Done }) {
  const rng = useRef(newRng());
  const [run, setRun] = useState(0);
  const [deck, setDeck] = useState<Card[] | null>(null);
  const [hidden, setHidden] = useState(0);
  const [i, setI] = useState(0);
  const [t0, setT0] = useState(0);
  const [results, setResults] = useState<string[]>([]);
  const [outcome, setOutcome] = useState<{ passed: boolean; text: string } | null>(null);

  const startRun = () => {
    const d = rng.current.shuffle(makeDecks(1));
    setHidden(1 + rng.current.int(4));
    setDeck(d);
    setI(0);
    setT0(performance.now());
  };
  const startAll = () => {
    setRun(0);
    setResults([]);
    setOutcome(null);
    startRun();
  };
  const shown = deck ? deck.length - hidden : 0;
  const advance = () => setI((x) => Math.min(shown, x + 1));

  useEffect(() => {
    if (!deck || i >= shown) return;
    const on = (e: KeyboardEvent) => {
      if (e.key === ' ' || e.key === 'ArrowRight' || e.key === 'Enter') {
        e.preventDefault();
        setI((x) => Math.min(shown, x + 1));
      }
    };
    window.addEventListener('keydown', on);
    return () => window.removeEventListener('keydown', on);
  }, [deck, i, shown]);

  if (outcome)
    return (
      <Result passed={outcome.passed} onRetry={startAll}>
        {outcome.text}
      </Result>
    );
  if (!deck)
    return (
      <div className="card space-y-2">
        <p>
          A shuffled deck with 1–4 cards held back. Turn cards with Space, → or the button, then
          enter the running count of the cards you saw. The clock runs from the first card to your
          answer.
        </p>
        <button className="btn-primary" onClick={startAll}>
          Start
        </button>
      </div>
    );

  const submit = (v: number) => {
    const ms = performance.now() - t0;
    const actual = deck.slice(0, shown).reduce((a, c) => a + tag(c), 0);
    const ok = v === actual && ms <= EXAM.deckMaxMs;
    const line = `Deck ${run + 1}: ${v === actual ? 'correct' : `answered ${v}, count was ${actual}`} in ${seconds(ms)}`;
    const all = [...results, line];
    setResults(all);
    setDeck(null);
    if (!ok) {
      setOutcome({
        passed: false,
        text: `${line}${v === actual ? ` (limit ${seconds(EXAM.deckMaxMs)})` : ''}.`,
      });
      onDone(false, line);
    } else if (run + 1 >= EXAM.deckRuns) {
      setOutcome({ passed: true, text: all.join('; ') + '.' });
      onDone(true, `${EXAM.deckRuns} correct decks`);
    } else {
      setRun(run + 1);
      startRun();
    }
  };

  return (
    <div className="space-y-3">
      <ProgressBar value={run / EXAM.deckRuns} label={`Deck ${run + 1} of ${EXAM.deckRuns}`} />
      {i < shown ? (
        <div className="space-y-2">
          <div className="felt flex min-h-40 items-center justify-center rounded-2xl p-4">
            {i > 0 ? (
              <PlayingCard card={deck[i - 1]} size="md" />
            ) : (
              <p className="text-white">Ready</p>
            )}
          </div>
          <button className="btn-primary" onClick={advance}>
            {i === 0 ? 'First card' : 'Next card'} ({i}/{shown})
          </button>
        </div>
      ) : (
        <CountInput label="Running count" onSubmit={submit} />
      )}
    </div>
  );
}

/* ---------- 3. shoe with distractions ---------- */

export function ShoeSection({ onDone }: { onDone: Done }) {
  const base = useSettings((s) => s.rules);
  const rules = useMemo(
    () => ({ ...base, decks: EXAM.shoeDecks, shuffle: 'shoe' as const }),
    [base],
  );
  const { chart } = useChart(rules);
  const rng = useRef(newRng());
  const [shoe, setShoe] = useState<Shoe | null>(null);
  const [round, setRound] = useState<Round | null>(null);
  const [revealed, setRevealed] = useState(0);
  const [rc, setRc] = useState(0);
  const [checkIn, setCheckIn] = useState(3);
  const [checking, setChecking] = useState<'mid' | 'final' | null>(null);
  const [errors, setErrors] = useState<number[]>([]);
  const [outcome, setOutcome] = useState<{ passed: boolean; text: string } | null>(null);
  const pace = 650;

  useEffect(() => {
    if (!shoe || !round || checking || outcome || !chart) return;
    const t = setTimeout(
      () => {
        if (revealed < round.seen.length) {
          setRc((x) => x + tag(round.seen[revealed]));
          setRevealed(revealed + 1);
          return;
        }
        round.discard();
        if (shoe.needsShuffle) {
          setChecking('final');
          return;
        }
        const left = checkIn - 1;
        if (left <= 0) {
          setChecking('mid');
          setCheckIn(2 + rng.current.int(3));
          return;
        }
        setCheckIn(left);
        setRound(autoRound(chart, new Round(rules, shoe, [10, 10, 10])));
        setRevealed(0);
      },
      revealed < round.seen.length ? pace : pace * 2.5,
    );
    return () => clearTimeout(t);
  }, [shoe, round, revealed, checking, outcome, chart, checkIn, rules]);

  if (!chart) return <Loading what="Preparing the shoe" />;

  const start = () => {
    const s = new Shoe(rules, rng.current, { burn: 1 });
    setShoe(s);
    setRc(0);
    setErrors([]);
    setOutcome(null);
    setChecking(null);
    setCheckIn(2 + rng.current.int(3));
    setRound(autoRound(chart, new Round(rules, s, [10, 10, 10])));
    setRevealed(0);
  };

  if (outcome)
    return (
      <Result passed={outcome.passed} onRetry={start}>
        {outcome.text}
      </Result>
    );
  if (!shoe || !round)
    return (
      <div className="card space-y-2">
        <p>
          A {EXAM.shoeDecks}-deck shoe dealt to three players until the cut card, with distractions
          on. The dealer stops for count checks at random times and at the end. Every answer must be
          within ±{EXAM.shoeCheckTolerance} of the true running count. Turn sound on in Settings for
          table noise.
        </p>
        <button className="btn-primary" onClick={start}>
          Start dealing
        </button>
      </div>
    );

  const seen = new Set(round.seen.slice(0, revealed));
  const played = EXAM.shoeDecks * 52 - shoe.remaining;
  return (
    <div className="space-y-3">
      <ProgressBar value={played / (EXAM.shoeDecks * 52 * rules.penetration)} label="Shoe dealt" />
      <div className="felt relative min-h-72 overflow-hidden rounded-2xl p-4 text-white">
        <TableView
          dealer={round.dealer}
          seats={round.seats.map((s, i) => ({ label: `Player ${i + 1}`, hands: s.hands }))}
          isRevealed={(c) => seen.has(c)}
        />
        <Distractions active={!checking} />
      </div>
      {checking && (
        <CountInput
          label={checking === 'final' ? 'Final running count' : 'Running count'}
          submitLabel="Continue"
          onSubmit={(v) => {
            const errs = [...errors, v - rc];
            setErrors(errs);
            const bad = errs.filter((d) => Math.abs(d) > EXAM.shoeCheckTolerance).length;
            if (checking === 'final' || bad > 0) {
              const passed = bad === 0;
              const text = `${errs.length} checks, errors ${errs.map((d) => (d > 0 ? `+${d}` : `${d}`)).join(', ')}${checking === 'final' ? '' : ' (stopped at the first check outside the tolerance)'}.`;
              setOutcome({ passed, text });
              onDone(
                passed,
                `${errs.length - bad}/${errs.length} checks within ±${EXAM.shoeCheckTolerance}`,
              );
              setChecking(null);
              return;
            }
            setChecking(null);
            setRound(autoRound(chart, new Round(rules, shoe, [10, 10, 10])));
            setRevealed(0);
          }}
        />
      )}
    </div>
  );
}

/* ---------- 4. true count ---------- */

interface TcPrompt {
  played: number;
  rc: number;
}

export function TrueCountSection({ onDone }: { onDone: Done }) {
  const rules = useSettings((s) => s.rules);
  const rounding = useSettings((s) => s.tcRounding);
  const step = useSettings((s) => s.deckStep);
  const total = Math.max(2, rules.decks);
  const rng = useRef(newRng());
  const make = (): TcPrompt => {
    const played = Math.round((0.1 + rng.current.next() * 0.7) * total * 52);
    const rem = (total * 52 - played) / 52;
    return { played, rc: Math.round((rng.current.next() * 2 - 1) * Math.max(4, rem * 4)) };
  };
  const [prompt, setPrompt] = useState<TcPrompt | null>(null);
  const [answers, setAnswers] = useState<boolean[]>([]);
  const [outcome, setOutcome] = useState<{ passed: boolean; text: string } | null>(null);

  const start = () => {
    setAnswers([]);
    setOutcome(null);
    setPrompt(make());
  };
  if (outcome)
    return (
      <Result passed={outcome.passed} onRetry={start}>
        {outcome.text}
      </Result>
    );
  if (!prompt)
    return (
      <div className="card space-y-2">
        <p>
          Each prompt shows the discard tray and the running count. Estimate decks remaining (any
          estimate within half a deck is accepted) and enter the true count using your rounding
          setting. No feedback until the end.
        </p>
        <button className="btn-primary" onClick={start}>
          Start
        </button>
      </div>
    );

  const remaining = total * 52 - prompt.played;
  const exact = remaining / 52;
  const accepted: number[] = [];
  for (let d = step; d <= total; d += step) if (Math.abs(d - exact) <= 0.5 + 1e-9) accepted.push(d);
  if (!accepted.length) accepted.push(estimateDecksRemaining(remaining, step));

  const submit = (v: number) => {
    const ok = accepted.some((d) => Math.abs(trueCount(prompt.rc, d, rounding) - v) < 0.051);
    const all = [...answers, ok];
    setAnswers(all);
    if (all.length >= EXAM.trueCountPrompts) {
      const acc = all.filter(Boolean).length / all.length;
      const passed = acc >= EXAM.trueCountAccuracy;
      const text = `${all.filter(Boolean).length}/${all.length} correct (${pct(acc, 0)}).`;
      setOutcome({ passed, text });
      setPrompt(null);
      onDone(passed, text);
    } else setPrompt(make());
  };

  return (
    <div className="space-y-3">
      <ProgressBar
        value={answers.length / EXAM.trueCountPrompts}
        label={`Prompt ${answers.length + 1} of ${EXAM.trueCountPrompts}`}
      />
      <div className="card flex flex-wrap items-center gap-6">
        <DiscardTray played={prompt.played} totalDecks={total} markers />
        <div className="space-y-3">
          <p className="text-2xl">
            Running count <strong>{prompt.rc > 0 ? `+${prompt.rc}` : prompt.rc}</strong>
          </p>
          <p className="muted text-sm">{total}-deck shoe</p>
          <CountInput
            key={answers.length}
            label="True count"
            onSubmit={submit}
            decimals={rounding === 'exact'}
            step={rounding === 'exact' ? 0.1 : 1}
          />
        </div>
      </div>
    </div>
  );
}

/* ---------- 5. index plays ---------- */

export function IndexSection({ onDone }: { onDone: Done }) {
  const rules = useSettings((s) => s.rules);
  const indices = useIndices(rules);
  const rng = useRef(newRng());
  const usable = useMemo(() => usableIndices(indices ?? [], rules), [indices, rules]);
  const [prompt, setPrompt] = useState<IndexPrompt | null>(null);
  const [answers, setAnswers] = useState<boolean[]>([]);
  const [misses, setMisses] = useState<string[]>([]);
  const [outcome, setOutcome] = useState<{ passed: boolean; text: string } | null>(null);

  if (!indices) return <Loading what="Generating indices for your rules" />;
  const start = () => {
    setAnswers([]);
    setMisses([]);
    setOutcome(null);
    setPrompt(indexPrompt(rng.current.pick(usable), rng.current));
  };
  if (outcome)
    return (
      <Result passed={outcome.passed} onRetry={start}>
        {outcome.text}
      </Result>
    );
  if (!prompt)
    return (
      <div className="card space-y-2">
        <p>
          Make the index play when the true count is at or above the index. No feedback until the
          end.
        </p>
        <button className="btn-primary" onClick={start} disabled={!usable.length}>
          Start
        </button>
      </div>
    );

  const answer = (high: boolean) => {
    const want = prompt.tc >= prompt.g.index;
    const ok = high === want;
    const all = [...answers, ok];
    const m = ok
      ? misses
      : [
          ...misses,
          `${prompt.g.play.label} at ${prompt.tc} (index ${formatIndex(prompt.g.index)})`,
        ];
    setAnswers(all);
    setMisses(m);
    if (all.length >= EXAM.indexPrompts) {
      const acc = all.filter(Boolean).length / all.length;
      const passed = acc >= EXAM.indexAccuracy;
      const text = `${all.filter(Boolean).length}/${all.length} correct (${pct(acc, 0)}).${m.length ? ` Missed: ${m.join('; ')}.` : ''}`;
      setOutcome({ passed, text });
      setPrompt(null);
      onDone(passed, `${all.filter(Boolean).length}/${all.length} correct`);
    } else setPrompt(indexPrompt(rng.current.pick(usable), rng.current));
  };

  return (
    <div className="space-y-3">
      <ProgressBar
        value={answers.length / EXAM.indexPrompts}
        label={`Prompt ${answers.length + 1} of ${EXAM.indexPrompts}`}
      />
      <IndexPromptView prompt={prompt} />
      <div className="grid grid-cols-2 gap-2">
        <button className="btn-ghost text-lg" onClick={() => answer(true)}>
          {LABEL[prompt.g.play.high]}
        </button>
        <button className="btn-ghost text-lg" onClick={() => answer(false)}>
          {lowLabel(prompt.g)}
        </button>
      </div>
    </div>
  );
}

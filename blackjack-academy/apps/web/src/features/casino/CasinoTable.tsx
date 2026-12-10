/**
 * Casino realism mode: a full table at dealing pace with a cut card, other
 * players, ambient distraction and random count checks. Scores decision
 * accuracy (basic strategy plus indices at the true count), counting drift and
 * bet-ramp adherence. Nothing here scores chips won.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  betFor,
  cardValue,
  createRng,
  decideValues,
  estimateDecksRemaining,
  HI_LO,
  recommend,
  Round,
  Shoe,
  trueCount,
  type Action,
  type Card,
} from '@bja/engine';
import { useSettings } from '../../store/settings';
import { useProgress } from '../../store/progress';
import { useChart, useIndices } from '../../lib/useEngine';
import { ActionButtons } from '../../components/ActionButtons';
import { CountInput } from '../../components/CountInput';
import { Distractions } from '../../components/Distractions';
import { TableView } from '../../components/TableView';
import { Chips, Loading, Notice, Page, Segmented, Stat } from '../../components/ui';
import { DRILL_RAMP } from '../truecount/TrueCountDrill';
import { ACTION_LABEL, pct } from '../../lib/format';

const UNIT = 10;
const ME = 1;
const tag = (c: Card) => HI_LO.tags[cardValue(c)];
const RAMP_UNITS = [1, 2, 4, 8, 12];

type Phase = 'bet' | 'deal' | 'check';

interface Score {
  decisions: number;
  correct: number;
  checks: number;
  exact: number;
  within1: number;
  bets: number;
  betsOk: number;
  rounds: number;
  drift: number[];
}

const EMPTY: Score = {
  decisions: 0,
  correct: 0,
  checks: 0,
  exact: 0,
  within1: 0,
  bets: 0,
  betsOk: 0,
  rounds: 0,
  drift: [],
};

export default function CasinoTable() {
  const rules = useSettings((s) => s.rules);
  const rounding = useSettings((s) => s.tcRounding);
  const step = useSettings((s) => s.deckStep);
  const { chart } = useChart(rules);
  const indices = useIndices(rules);
  const progress = useProgress();
  const rng = useRef(createRng(Date.now() & 0xffffff));
  const shoe = useMemo(
    () => new Shoe({ ...rules, shuffle: 'shoe' }, rng.current, { burn: 1 }),
    [rules],
  );
  const [pace, setPace] = useState(700);
  const [distract, setDistract] = useState(true);
  const [phase, setPhase] = useState<Phase>('bet');
  const [round, setRound] = useState<Round | null>(null);
  const [version, setVersion] = useState(0);
  const bump = () => setVersion((v) => v + 1);
  const [revealed, setRevealed] = useState(0);
  const [rc, setRc] = useState(0);
  const [bank, setBank] = useState(1000);
  const [score, setScore] = useState<Score>(EMPTY);
  const [fb, setFb] = useState<{ ok: boolean; text: string } | null>(null);
  const [shuffled, setShuffled] = useState(false);
  const [checkIn, setCheckIn] = useState(3);
  const [paused, setPaused] = useState(false);
  const shownAt = useRef(0);

  const tc = trueCount(rc, estimateDecksRemaining(shoe.remaining, step), rounding);
  const rampBet = betFor({ kind: 'ramp', ramp: DRILL_RAMP }, tc, 0, 1);

  const placeBet = (units: number) => {
    const ok = units === rampBet;
    setScore((s) => ({ ...s, bets: s.bets + 1, betsOk: s.betsOk + (ok ? 1 : 0) }));
    setFb({
      ok,
      text: ok
        ? `✓ Bet ${units} unit${units > 1 ? 's' : ''}.`
        : `✗ At true count ${tc} the ramp says ${rampBet} unit${rampBet > 1 ? 's' : ''}.`,
    });
    const r = new Round(rules, shoe, [UNIT, units * UNIT, UNIT * (1 + rng.current.int(3))]);
    setRound(r);
    setRevealed(0);
    setPhase('deal');
  };

  const waitingForMe =
    !!round &&
    revealed >= round.seen.length &&
    ((round.phase === 'player' && round.activeSeat === ME) || round.phase === 'insurance');

  const endRound = useCallback(() => {
    if (!round) return;
    setBank((b) => b + round.seatNet(ME));
    round.discard();
    setScore((s) => ({ ...s, rounds: s.rounds + 1 }));
    setRound(null);
    const reshuffle = shoe.prepareRound();
    if (reshuffle) {
      setRc(0);
      setShuffled(true);
    } else setShuffled(false);
    const left = checkIn - 1;
    if (left <= 0 && !reshuffle) {
      setCheckIn(2 + rng.current.int(3));
      setPhase('check');
    } else {
      setCheckIn(left <= 0 ? 2 + rng.current.int(3) : left);
      setPhase('bet');
    }
  }, [round, shoe, checkIn]);

  // Dealing loop: reveal cards one by one, play other seats, then the dealer.
  useEffect(() => {
    if (phase !== 'deal' || !round || paused || !chart) return;
    if (waitingForMe) {
      shownAt.current = performance.now();
      return;
    }
    const t = setTimeout(
      () => {
        if (revealed < round.seen.length) {
          setRc((x) => x + tag(round.seen[revealed]));
          setRevealed(revealed + 1);
        } else if (round.phase === 'player') {
          round.act(recommend(chart, round.currentHand!.cards, round.upcard, round.legalActions()));
          bump();
        } else if (round.phase === 'settled') endRound();
      },
      revealed < round.seen.length ? pace : round.phase === 'settled' ? pace * 3 : pace,
    );
    return () => clearTimeout(t);
    // `version` changes whenever the mutable round advances.
  }, [phase, round, revealed, paused, chart, pace, waitingForMe, endRound, version]);

  if (!chart || !indices) return <Loading what="Preparing the table" />;

  const act = (a: Action) => {
    if (!round || !waitingForMe || round.phase !== 'player') return;
    const h = round.currentHand!;
    const legal = round.legalActions();
    const want = decideValues(
      chart,
      h.cards.map(cardValue),
      cardValue(round.upcard),
      legal,
      tc,
      indices,
    );
    const ok = a === want;
    progress.answer('casino', ok, performance.now() - shownAt.current);
    setScore((s) => ({ ...s, decisions: s.decisions + 1, correct: s.correct + (ok ? 1 : 0) }));
    setFb({
      ok,
      text: ok ? `✓ ${ACTION_LABEL[a]}.` : `✗ At true count ${tc}: ${ACTION_LABEL[want]}.`,
    });
    round.act(a);
    bump();
  };

  const insure = (yes: boolean) => {
    if (!round || round.phase !== 'insurance') return;
    const ins = indices.find((g) => g.play.hand.kind === 'insurance');
    const want = !!ins && ins.inRange && tc >= ins.index;
    const ok = yes === want;
    setScore((s) => ({ ...s, decisions: s.decisions + 1, correct: s.correct + (ok ? 1 : 0) }));
    setFb({
      ok,
      text: `${ok ? '✓' : '✗'} ${want ? 'Take insurance' : 'No insurance'} at true count ${tc}.`,
    });
    round.insure(round.seats.map((_, i) => i === ME && yes));
    bump();
  };

  const seen = new Set(round ? round.seen.slice(0, revealed) : []);
  const acc = (a: number, b: number) => (b ? pct(a / b, 0) : '—');
  const meanDrift = score.drift.length
    ? score.drift.reduce((a, b) => a + b, 0) / score.drift.length
    : 0;

  return (
    <Page
      title="Casino table"
      intro="Three players at a shoe, dealt at casino pace. Keep the count through every card, bet from the ramp, and play with indices. You are scored on decisions, count accuracy and bet sizing — not on chips."
    >
      <div className="flex flex-wrap items-end gap-3">
        <Segmented
          label="Dealer pace"
          value={pace}
          onChange={setPace}
          options={[1000, 700, 500, 350].map((ms) => ({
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
          Distractions
        </label>
        <button className="btn-ghost" onClick={() => setPaused(!paused)}>
          {paused ? 'Resume' : 'Pause'}
        </button>
        <span className="ml-auto text-sm">
          Balance: <Chips amount={bank} />
        </span>
      </div>

      <div className="felt relative min-h-72 overflow-hidden rounded-2xl p-4 text-white">
        {round ? (
          <TableView
            dealer={round.dealer}
            seats={round.seats.map((s, i) => ({
              label: i === ME ? 'You' : `Player ${i + 1}`,
              hands: s.hands,
              highlight: i === ME,
            }))}
            isRevealed={(c) => seen.has(c)}
            showTotals
          />
        ) : (
          <p className="opacity-80">
            {phase === 'check' ? 'The dealer pauses.' : 'Place your bet.'}
          </p>
        )}
        <Distractions active={distract && phase === 'deal' && !paused && !waitingForMe} />
      </div>

      <div aria-live="polite" className="min-h-6 text-sm">
        {fb && (
          <span
            className={
              fb.ok ? 'text-emerald-600 dark:text-emerald-400' : 'text-red-600 dark:text-red-400'
            }
          >
            {fb.text}
          </span>
        )}
      </div>

      {shuffled && phase === 'bet' && (
        <Notice>
          Cut card reached: the shoe was shuffled. Your running count starts again at 0.
        </Notice>
      )}

      {phase === 'bet' && (
        <div className="card space-y-2">
          <p className="font-medium">
            Your bet (1 unit = {UNIT} practice chips). Use the drill ramp: 1 unit below +1, then 2,
            4, 8, 12 at +1, +2, +3, +4 and up.
          </p>
          <div className="flex flex-wrap gap-2">
            {RAMP_UNITS.map((u) => (
              <button key={u} className="btn-ghost" onClick={() => placeBet(u)}>
                {u} unit{u > 1 ? 's' : ''}
              </button>
            ))}
          </div>
        </div>
      )}

      {phase === 'deal' && round && waitingForMe && round.phase === 'insurance' && (
        <div className="grid grid-cols-2 gap-2">
          <button className="btn-ghost" onClick={() => insure(true)}>
            Take insurance
          </button>
          <button className="btn-ghost" onClick={() => insure(false)}>
            No insurance
          </button>
        </div>
      )}
      {phase === 'deal' && round && waitingForMe && round.phase === 'player' && (
        <ActionButtons legal={round.legalActions()} onAction={act} />
      )}

      {phase === 'check' && (
        <div className="card space-y-2">
          <p className="font-medium">Count check: what is the running count?</p>
          <CountInput
            label="Running count"
            submitLabel="Continue"
            onSubmit={(v) => {
              const d = v - rc;
              const exact = d === 0;
              progress.answer('counting', exact, 0);
              setScore((s) => ({
                ...s,
                checks: s.checks + 1,
                exact: s.exact + (exact ? 1 : 0),
                within1: s.within1 + (Math.abs(d) <= 1 ? 1 : 0),
                drift: [...s.drift, d],
              }));
              setFb({
                ok: exact,
                text: exact
                  ? `✓ Running count ${rc}.`
                  : `✗ Running count was ${rc}; you were ${d > 0 ? '+' : ''}${d} off.`,
              });
              setPhase('bet');
            }}
          />
        </div>
      )}

      <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
        <Stat label="Rounds" value={score.rounds} />
        <Stat
          label="Decisions"
          value={acc(score.correct, score.decisions)}
          hint={`${score.correct}/${score.decisions} with indices`}
        />
        <Stat
          label="Count checks exact"
          value={acc(score.exact, score.checks)}
          hint={`${score.within1}/${score.checks} within ±1`}
        />
        <Stat
          label="Average drift"
          value={score.drift.length ? meanDrift.toFixed(1) : '—'}
          hint="+ means you counted high"
        />
        <Stat
          label="Ramp adherence"
          value={acc(score.betsOk, score.bets)}
          hint={`${score.betsOk}/${score.bets} bets`}
        />
      </div>
      <p className="muted text-xs">
        Practice chips only. The balance moves with luck; your scores above are what matter. When
        you are ready, take the{' '}
        <a className="underline" href="#/exam">
          certification exam
        </a>
        .
      </p>
    </Page>
  );
}

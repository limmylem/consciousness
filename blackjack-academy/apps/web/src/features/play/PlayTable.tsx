/**
 * Practice table: full rounds against a simulated dealer with practice chips.
 * Every decision is checked against the generated chart; the session summary
 * compares the actual result with the theoretical expectation to teach variance.
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import {
  cardValue,
  cellFor,
  createRng,
  describeRules,
  handTotal,
  totalOfValues,
  InfiniteSolver,
  mistakeCost,
  recommend,
  Round,
  Shoe,
  type Action,
  type Chart,
  type RoundSnapshot,
  type Rules,
} from '@bja/engine';
import { useSettings } from '../../store/settings';
import { useProgress } from '../../store/progress';
import { useChart } from '../../lib/useEngine';
import { ActionButtons } from '../../components/ActionButtons';
import { CardRow } from '../../components/PlayingCard';
import { Chips, Loading, Notice, Page, RiskNote, Segmented, Stat } from '../../components/ui';
import { ACTION_LABEL, money, pct } from '../../lib/format';
import { CHIPS_LABEL } from '../../config/app';

const START_CHIPS = 1000;
const BETS = [5, 10, 25, 50, 100];

interface Decision {
  ok: boolean;
  chosen: Action | 'insure' | 'decline';
  best: Action | 'decline';
  /** Expected chips lost by the mistake. */
  cost: number;
}

interface Session {
  rounds: number;
  wagered: number;
  net: number;
  decisions: number;
  correct: number;
  evLost: number;
  /** Expected result of perfect basic strategy for the bets placed. */
  expected: number;
  history: number[];
}

const EMPTY: Session = {
  rounds: 0,
  wagered: 0,
  net: 0,
  decisions: 0,
  correct: 0,
  evLost: 0,
  expected: 0,
  history: [],
};

/** EV cost (per unit bet) of a decision; two-card hands use chart cell EVs, later decisions the infinite solver. */
export function decisionCost(
  chart: Chart,
  rules: Rules,
  values: number[],
  up: number,
  legal: Action[],
  chosen: Action,
): number {
  if (values.length === 2) return mistakeCost(cellFor(chart, values, up, legal), chosen, legal);
  const t = totalOfValues(values);
  const evs = new InfiniteSolver(rules).laterEVs(t.total, t.soft, up);
  const best = Math.max(evs.hit ?? -1, evs.stand ?? -1);
  const v = evs[chosen as 'hit' | 'stand'];
  return v === undefined ? 0 : Math.max(0, best - v);
}

export default function PlayTable() {
  const rules = useSettings((s) => s.rules);
  const { chart, playerEV } = useChart(rules);
  const answer = useProgress((p) => p.answer);
  const [others, setOthers] = useState(0);
  const [bet, setBet] = useState(10);
  const [chips, setChips] = useState(START_CHIPS);
  const [snap, setSnap] = useState<RoundSnapshot | null>(null);
  const [last, setLast] = useState<Decision | null>(null);
  const [hint, setHint] = useState(false);
  const [session, setSession] = useState<Session>(EMPTY);
  const [summary, setSummary] = useState(false);
  const shoe = useRef<Shoe | null>(null);
  const round = useRef<Round | null>(null);
  const rng = useRef(createRng(Date.now() & 0x7fffffff));
  const roundBet = useRef(0);

  useEffect(() => {
    shoe.current = new Shoe(rules, rng.current);
    round.current = null;
    setSnap(null);
  }, [rules]);

  const finishIfSettled = useCallback(() => {
    const r = round.current;
    if (!r) return;
    // Other players act automatically with basic strategy.
    while (r.phase === 'player' && r.activeSeat !== 0 && chart) {
      r.act(recommend(chart, r.currentHand!.cards, r.upcard, r.legalActions()));
    }
    if (r.phase === 'settled') {
      const net = r.seatNet(0);
      const seat = r.seats[0];
      const wagered = seat.hands.reduce((a, h) => a + h.bet, 0) + seat.insurance;
      setChips((c) => c + net);
      setSession((s) => ({
        ...s,
        rounds: s.rounds + 1,
        wagered: s.wagered + wagered,
        net: s.net + net,
        expected: s.expected + roundBet.current * (playerEV ?? 0),
        history: [...s.history, net],
      }));
      r.discard();
    }
    setSnap(r.snapshot());
  }, [chart, playerEV]);

  const deal = useCallback(() => {
    if (!shoe.current || !chart) return;
    shoe.current.prepareRound();
    const b = Math.min(bet, chips);
    if (b <= 0) return;
    roundBet.current = b;
    round.current = new Round(rules, shoe.current, [b, ...new Array<number>(others).fill(10)]);
    setLast(null);
    if (round.current.phase === 'insurance') {
      setSnap(round.current.snapshot());
      return;
    }
    finishIfSettled();
  }, [bet, chips, chart, rules, others, finishIfSettled]);

  const record = useCallback(
    (d: Decision) => {
      setLast(d);
      answer('play', d.ok, 0);
      setSession((s) => ({
        ...s,
        decisions: s.decisions + 1,
        correct: s.correct + (d.ok ? 1 : 0),
        evLost: s.evLost + d.cost,
      }));
    },
    [answer],
  );

  const insure = useCallback(
    (take: boolean) => {
      const r = round.current;
      if (!r || r.phase !== 'insurance') return;
      // Basic strategy never takes insurance: per unit of insurance, EV = 3·P(ten) − 1 (engine infinite-deck probability).
      const p10 = new InfiniteSolver(rules).probs[10];
      const insEV = 3 * p10 - 1;
      record({
        ok: !take,
        chosen: take ? 'insure' : 'decline',
        best: 'decline',
        cost: take ? -insEV * (roundBet.current / 2) : 0,
      });
      r.insure([take, ...new Array<boolean>(others).fill(false)]);
      finishIfSettled();
    },
    [rules, others, record, finishIfSettled],
  );

  const act = useCallback(
    (a: Action) => {
      const r = round.current;
      if (!r || !chart || r.phase !== 'player' || r.activeSeat !== 0) return;
      const h = r.currentHand!;
      const legal = r.legalActions();
      const best = recommend(chart, h.cards, r.upcard, legal);
      const values = h.cards.map(cardValue);
      const cost =
        a === best ? 0 : decisionCost(chart, rules, values, cardValue(r.upcard), legal, a) * h.bet;
      record({ ok: a === best, chosen: a, best, cost });
      r.act(a);
      finishIfSettled();
    },
    [chart, rules, record, finishIfSettled],
  );

  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      if ((e.key === 'Enter' || e.key === ' ') && (!snap || snap.phase === 'settled') && !summary) {
        e.preventDefault();
        deal();
      }
    };
    window.addEventListener('keydown', on);
    return () => window.removeEventListener('keydown', on);
  }, [snap, deal, summary]);

  if (!chart || playerEV === null) return <Loading what="Preparing the table" />;

  const r = round.current;
  const userTurn = snap?.phase === 'player' && snap.activeSeat === 0 && r !== null;
  const legal = userTurn && r ? r.legalActions() : [];
  const hintAction = userTurn && r ? recommend(chart, r.currentHand!.cards, r.upcard, legal) : null;

  if (summary)
    return (
      <SessionSummary
        s={session}
        onBack={() => setSummary(false)}
        onReset={() => {
          setSession(EMPTY);
          setSummary(false);
        }}
      />
    );

  return (
    <Page
      title="Practice table"
      intro={
        <>
          Rules: {describeRules(rules)}. You play with {CHIPS_LABEL}; every decision is checked
          against basic strategy. Enter deals the next round.
        </>
      }
      actions={
        <button
          className="btn-ghost"
          onClick={() => setSummary(true)}
          disabled={session.rounds === 0}
        >
          Session summary
        </button>
      }
    >
      <div className="flex flex-wrap items-center gap-3">
        <Segmented
          label="Bet"
          value={bet}
          onChange={setBet}
          options={BETS.map((b) => ({ value: b, label: String(b) }))}
        />
        <Segmented
          label="Other players"
          value={others}
          onChange={setOthers}
          options={[0, 1, 2].map((n) => ({ value: n, label: `${n} other${n === 1 ? '' : 's'}` }))}
        />
        <label className="flex items-center gap-2 text-sm">
          <input
            type="checkbox"
            className="size-4"
            checked={hint}
            onChange={(e) => setHint(e.target.checked)}
          />{' '}
          Show hints
        </label>
      </div>

      <div className="felt space-y-4 rounded-2xl p-4 text-white sm:p-6" aria-live="polite">
        <div className="flex flex-wrap items-center gap-3">
          <span className="w-16 text-sm opacity-80">Dealer</span>
          {snap ? (
            <CardRow
              cards={snap.dealer}
              hideSecond={snap.holeHidden && rules.dealerPeeks}
              label="Dealer's cards"
            />
          ) : (
            <span className="opacity-70">Place a bet and deal.</span>
          )}
          {snap && !snap.holeHidden && (
            <span className="text-sm">
              {handTotal(snap.dealer).total > 21 ? 'Bust' : handTotal(snap.dealer).total}
            </span>
          )}
        </div>
        {snap?.seats.slice(1).map((s, i) => (
          <div key={i} className="flex flex-wrap items-center gap-3 opacity-80">
            <span className="w-16 text-sm">Player {i + 2}</span>
            {s.hands.map((h, j) => (
              <CardRow key={j} cards={h.cards} size="sm" label={`Player ${i + 2} hand`} />
            ))}
          </div>
        ))}
        {snap && (
          <div className="flex flex-wrap gap-4">
            {snap.seats[0].hands.map((h, j) => {
              const active =
                snap.phase === 'player' && snap.activeSeat === 0 && snap.activeHand === j;
              const t = handTotal(h.cards);
              return (
                <div key={j} className={`rounded-xl p-2 ${active ? 'ring-2 ring-amber-300' : ''}`}>
                  <CardRow cards={h.cards} size="md" label={`Your hand ${j + 1}`} />
                  <p className="mt-1 text-sm">
                    {t.total > 21 ? 'Bust' : `${t.soft ? 'Soft ' : ''}${t.total}`} · bet {h.bet}
                    {h.outcome && (
                      <>
                        {' '}
                        · <strong>{h.outcome}</strong> {h.net! >= 0 ? '+' : ''}
                        {h.net}
                      </>
                    )}
                  </p>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {snap?.phase === 'insurance' ? (
        <div className="flex gap-2">
          <button className="btn-ghost flex-1" onClick={() => insure(true)}>
            Take insurance
          </button>
          <button className="btn-primary flex-1" onClick={() => insure(false)}>
            No insurance
          </button>
        </div>
      ) : userTurn ? (
        <ActionButtons legal={legal} onAction={act} />
      ) : (
        <button className="btn-primary w-full" onClick={deal} disabled={chips <= 0}>
          Deal ({Math.min(bet, chips)} {CHIPS_LABEL})
        </button>
      )}
      {hint && hintAction && (
        <p className="text-sm">
          Hint: basic strategy says <strong>{ACTION_LABEL[hintAction]}</strong>.
        </p>
      )}

      <div aria-live="polite" className="min-h-8">
        {last && (
          <p
            className={
              last.ok ? 'text-emerald-600 dark:text-emerald-400' : 'text-red-600 dark:text-red-400'
            }
          >
            {last.ok
              ? '✓ Correct decision'
              : `✗ Basic strategy: ${last.best === 'decline' ? 'decline insurance' : ACTION_LABEL[last.best]}. Expected cost of this mistake: ${last.cost.toFixed(2)} chips.`}
          </p>
        )}
      </div>

      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat label="Practice chips" value={<Chips amount={chips} />} />
        <Stat
          label="Decision accuracy"
          value={session.decisions ? pct(session.correct / session.decisions, 0) : '—'}
          hint={`${session.decisions} decisions`}
        />
        <Stat label="EV lost to mistakes" value={`${session.evLost.toFixed(2)} chips`} />
        <Stat label="Rounds" value={session.rounds} />
      </div>
      {chips <= 0 && (
        <Notice tone="warn">
          Out of practice chips — this happens even with perfect play.{' '}
          <button className="underline" onClick={() => setChips(START_CHIPS)}>
            Reset to {START_CHIPS}
          </button>
        </Notice>
      )}
    </Page>
  );
}

function SessionSummary({
  s,
  onBack,
  onReset,
}: {
  s: Session;
  onBack: () => void;
  onReset: () => void;
}) {
  let cum = 0;
  const path = s.history.map((n) => (cum += n));
  const lo = Math.min(0, ...path);
  const hi = Math.max(0, ...path);
  const span = hi - lo || 1;
  const W = 300;
  const pts = path
    .map((v, i) => `${(i / Math.max(1, path.length - 1)) * W},${100 - ((v - lo) / span) * 100}`)
    .join(' ');
  const theoretical = s.expected - s.evLost;
  return (
    <Page
      title="Session summary"
      intro="Your decisions are what you control. The result also depends on the cards."
    >
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
        <Stat label="Rounds" value={s.rounds} />
        <Stat
          label="Decision accuracy"
          value={s.decisions ? pct(s.correct / s.decisions, 1) : '—'}
          hint={`${s.correct} of ${s.decisions}`}
        />
        <Stat
          label="EV lost to mistakes"
          value={`${s.evLost.toFixed(2)} chips`}
          tone={s.evLost > 0 ? 'warn' : 'good'}
        />
        <Stat
          label="Expected result"
          value={`${money(theoretical)} chips`}
          hint="Basic strategy edge for your bets, minus mistakes"
        />
        <Stat
          label="Actual result"
          value={`${money(s.net)} chips`}
          tone={s.net >= 0 ? 'good' : 'bad'}
        />
        <Stat
          label="Difference (luck)"
          value={`${money(s.net - theoretical)} chips`}
          hint="Variance: the cards, not your play"
        />
      </div>
      <div className="card">
        <h2 className="mb-2 font-semibold">Running result</h2>
        <svg
          viewBox={`0 0 ${W} 100`}
          className="h-40 w-full"
          role="img"
          aria-label={`Running result over ${s.rounds} rounds, final ${money(s.net)} chips`}
          preserveAspectRatio="none"
        >
          <line
            x1="0"
            x2={W}
            y1={100 - ((0 - lo) / span) * 100}
            y2={100 - ((0 - lo) / span) * 100}
            stroke="currentColor"
            strokeOpacity="0.4"
            strokeDasharray="4 3"
          />
          <polyline
            points={pts}
            fill="none"
            stroke="#0f766e"
            strokeWidth="2"
            vectorEffect="non-scaling-stroke"
          />
        </svg>
      </div>
      <RiskNote>
        Over a few dozen rounds the actual result is mostly luck. Judge yourself by decision
        accuracy and EV lost, not by chips won.
      </RiskNote>
      <div className="flex gap-2">
        <button className="btn-primary" onClick={onBack}>
          Back to the table
        </button>
        <button className="btn-ghost" onClick={onReset}>
          New session
        </button>
      </div>
    </Page>
  );
}

/**
 * Original lesson text. Every number in a lesson is computed by the engine at
 * render time (hard rule 4); the prose never states a figure from memory.
 */
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import {
  DEFAULT_RULES,
  dealerDistInfinite,
  describeRules,
  infiniteHouseEdge,
  infiniteProbs,
  probLosing,
  type Rules,
  type SimResult,
} from '@bja/engine';
import type { QuizQuestion } from '../components/Quiz';
import type { StageId } from '../config/stages';
import { useSettings } from '../store/settings';
import { fetchChart } from '../lib/useEngine';
import { call } from '../workers/client';
import { pct, upLabel } from '../lib/format';
import { HANDS_PER_HOUR } from '../config/app';

export interface Lesson {
  id: string;
  stage: StageId;
  title: string;
  body: () => ReactNode;
  quiz: QuizQuestion[];
  next: { href: string; label: string };
}

function useEdge(rules: Rules): number | null {
  const [v, setV] = useState<number | null>(null);
  useEffect(() => {
    let live = true;
    fetchChart(rules).then((r) => live && setV(r.playerEV));
    return () => {
      live = false;
    };
  }, [rules]);
  return v;
}

function DealerBustTable() {
  const h17 = useSettings((s) => s.rules.hitSoft17);
  const rows = useMemo(
    () =>
      [2, 3, 4, 5, 6, 7, 8, 9, 10, 1].map((up) => ({
        up,
        bust: dealerDistInfinite(infiniteProbs(), up, h17, true).p[5],
      })),
    [h17],
  );
  return (
    <table className="w-full max-w-md text-sm tabular-nums">
      <caption className="muted text-left text-xs">
        Chance the dealer busts, by upcard ({h17 ? 'H17' : 'S17'}, after checking for blackjack;
        computed by the engine)
      </caption>
      <thead>
        <tr>
          {rows.map((r) => (
            <th key={r.up}>{upLabel(r.up)}</th>
          ))}
        </tr>
      </thead>
      <tbody>
        <tr>
          {rows.map((r) => (
            <td key={r.up} className="text-center">
              {Math.round(r.bust * 100)}%
            </td>
          ))}
        </tr>
      </tbody>
    </table>
  );
}

function RulesBody() {
  return (
    <>
      <h2>The goal</h2>
      <p>
        You play against the dealer only. Get a hand closer to 21 than the dealer without going
        over. Going over 21 is a <em>bust</em> and loses immediately, even if the dealer busts later
        — that is where the casino's edge comes from.
      </p>
      <h2>Card values</h2>
      <p>
        2–9 count their number. 10, J, Q and K count 10. An ace counts 11, or 1 if 11 would bust
        you. A hand with an ace counted as 11 is <em>soft</em> (A,6 is soft 17); otherwise it is{' '}
        <em>hard</em> (10,6,A is hard 17).
      </p>
      <h2>A round</h2>
      <ol>
        <li>
          You bet. Everyone gets two cards; the dealer shows one (the <em>upcard</em>).
        </li>
        <li>
          With an ace or ten up, the dealer usually checks (<em>peeks</em>) for blackjack first. In
          some places, including many Australian casinos, the dealer takes no hole card and a dealer
          blackjack also takes your doubles and splits.
        </li>
        <li>
          You act on your hand, then the dealer plays by fixed rules: draw to 17 or more. If the
          rules say <em>H17</em>, the dealer also hits soft 17.
        </li>
      </ol>
      <p>
        Because the dealer must draw to 17, weak upcards bust often. This is why basic strategy
        stands on stiff hands against small cards:
      </p>
      <DealerBustTable />
      <h2>Your options</h2>
      <ul>
        <li>
          <strong>Hit</strong>: take a card. <strong>Stand</strong>: take no more.
        </li>
        <li>
          <strong>Double</strong>: double your bet and take exactly one card.
        </li>
        <li>
          <strong>Split</strong>: two cards of the same value become two hands, each with your
          original bet.
        </li>
        <li>
          <strong>Surrender</strong> (if offered): give up half your bet and end the hand.
        </li>
        <li>
          <strong>Insurance</strong>: a side bet of half your bet that the dealer has blackjack when
          an ace is showing. It pays 2:1.
        </li>
      </ul>
      <h2>Payouts</h2>
      <p>
        Wins pay 1:1. A <em>blackjack</em> (ace and a ten-value card as your first two cards) pays
        3:2 at good tables — a 10-chip bet wins 15 — but only 6:5 at many tables, where the same bet
        wins 12. That difference matters more than almost any decision you make.
      </p>
    </>
  );
}

function VarianceBody() {
  const rules = useSettings((s) => s.rules);
  const ev = useEdge(rules);
  const [sim, setSim] = useState<SimResult | null>(null);
  useEffect(() => {
    let live = true;
    call({
      type: 'sim',
      job: { rules, rounds: 100_000, seed: 5, bet: { kind: 'flat', units: 1 } },
    }).then((r) => live && setSim(r));
    return () => {
      live = false;
    };
  }, [rules]);
  return (
    <>
      <h2>What “house edge” means</h2>
      <p>
        For your rules ({describeRules(rules)}), perfect basic strategy has an expected result of{' '}
        <strong>{ev === null ? '…' : pct(ev, 2)}</strong> of each bet. On average you lose a small
        fraction of what you bet. Basic strategy makes that fraction as small as it can be; it does
        not make it positive.
      </p>
      <h2>Why results swing</h2>
      <p>
        Each hand's result varies a lot compared with that tiny average: doubles and splits put more
        money out, blackjacks pay extra. In a simulation of{' '}
        {sim ? sim.rounds.toLocaleString() : '…'} hands, one hand's result had a standard deviation
        of <strong>{sim ? sim.sdPerRound.toFixed(2) : '…'}</strong> bets.
      </p>
      <p>
        So over an hour ({HANDS_PER_HOUR} hands) the expected loss is small but the typical swing is
        about {sim ? (sim.sdPerRound * Math.sqrt(HANDS_PER_HOUR)).toFixed(1) : '…'} bets either way.
        The chance of finishing an hour ahead with perfect play is about{' '}
        <strong>
          {sim && ev !== null ? pct(1 - probLosing(ev, sim.sdPerRound, HANDS_PER_HOUR), 0) : '…'}
        </strong>
        . You will have many winning nights while the edge works against you, and many losing nights
        when you play perfectly.
      </p>
      <h2>Judge decisions, not results</h2>
      <p>
        A good decision that loses is still a good decision. This app scores you on accuracy and
        expected value, never on chips won.
      </p>
      <h2>Patterns are not predictions</h2>
      <p>
        After five losses the next hand is no more likely to win. Cards do not remember. (Counting
        works for a different reason: the cards already dealt change what is left in the shoe.)
      </p>
      <h2>Real money</h2>
      <p>
        Even with an edge, results over weeks can be negative. Blackjack is not a reliable income.
        If you play for real, only use money you can afford to lose, and use the support services
        listed at the bottom of every page if gambling stops being fun.
      </p>
    </>
  );
}

function CountingBody() {
  return (
    <>
      <h2>Why counting works</h2>
      <p>
        Tens and aces help the player: more blackjacks (which pay extra), better doubles, more
        dealer busts. Low cards help the dealer. When the cards left in the shoe are rich in tens
        and aces, the player's expected result improves; when they are rich in small cards, it gets
        worse.
      </p>
      <h2>Hi-Lo</h2>
      <p>
        Give each card a tag: 2–6 are <strong>+1</strong>, 7–9 are <strong>0</strong>, tens and aces
        are <strong>−1</strong>. Add the tags of every card you see. That total is the{' '}
        <em>running count</em>. A full deck adds up to zero, so a positive running count means more
        small cards have gone, leaving the rest rich in tens and aces.
      </p>
      <h2>Cancellation</h2>
      <p>
        Most of the time, look at cards in pairs: a high card and a low card cancel to zero. Count
        only what is left over. This is the single biggest speed-up.
      </p>
      <h2>How fast?</h2>
      <p>
        Build up in order: single cards until the tags are automatic, pairs, small groups, then a
        whole deck. A full deck in under 30 seconds with the right answer is a good target before
        moving to shoe speed.
      </p>
    </>
  );
}

function BettingBody() {
  return (
    <>
      <h2>Units and spread</h2>
      <p>
        Bets are measured in <em>units</em> (usually the table minimum). A <em>ramp</em> says how
        many units to bet at each true count; the <em>spread</em> is the ratio of the largest bet to
        the smallest (1 to 12, say). At negative and neutral counts the game still favours the
        house, so you bet the minimum; the edge only turns your way at higher counts.
      </p>
      <h2>Kelly betting</h2>
      <p>
        The bet that grows a bankroll fastest in the long run is about <em>edge ÷ variance</em> of
        your bankroll. That is <em>full Kelly</em>. It produces huge swings, so most players bet a
        fraction (half or a quarter). The ramp builder computes this from simulated edges at each
        count.
      </p>
      <h2>Risk of ruin</h2>
      <p>
        The chance of losing your entire bankroll before the edge shows. It falls as the bankroll
        grows relative to your bets. With small edges and big swings, keeping it low needs a
        bankroll of many hundreds of minimum bets.
      </p>
      <h2>n0</h2>
      <p>
        The number of hands after which your expected result equals one standard deviation of luck.
        Before that, luck dominates. It is usually far more hands than most people ever play.
      </p>
      <h2>Progression systems</h2>
      <p>
        Raising bets after losses (Martingale) or wins does not change the edge of any hand; it only
        changes the shape of results.{' '}
        <a className="underline" href="#/martingale">
          See the simulation.
        </a>
      </p>
      <p>
        <a className="btn-primary mt-2" href="#/bankroll">
          Open the bet ramp builder
        </a>
      </p>
    </>
  );
}

function GamesBody() {
  const rows = useMemo(() => {
    const base: Rules = { ...DEFAULT_RULES, surrender: 'none' };
    const variants: [string, Rules][] = [
      ['Reference: 6 decks, S17, DAS, no surrender, 3:2', base],
      ['…with late surrender', { ...base, surrender: 'late' }],
      ['…dealer hits soft 17', { ...base, hitSoft17: true }],
      ['…no double after split', { ...base, doubleAfterSplit: false }],
      ['…blackjack pays 6:5', { ...base, blackjackPays: 1.2 }],
      [
        '…no hole card (dealer blackjack takes doubles and splits)',
        { ...base, dealerPeeks: false },
      ],
    ];
    const ref = infiniteHouseEdge(base).playerEV;
    return variants.map(([label, r]) => {
      const ev = infiniteHouseEdge(r).playerEV;
      return { label, ev, diff: ev - ref };
    });
  }, []);
  return (
    <>
      <h2>Rules first</h2>
      <p>
        Every rule changes the house edge. These are computed by the engine (infinite-deck model, so
        they differ slightly from exact shoe figures):
      </p>
      <table className="w-full text-sm tabular-nums">
        <thead>
          <tr>
            <th className="text-left">Rules</th>
            <th className="text-right">Expected result</th>
            <th className="text-right">Change</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.label}>
              <td>{r.label}</td>
              <td className="text-right">{pct(r.ev, 2)}</td>
              <td className="text-right">
                {r.diff === 0 ? '—' : `${r.diff > 0 ? '+' : ''}${pct(r.diff, 2)}`}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <h2>Penetration</h2>
      <p>
        How much of the shoe is dealt before the shuffle. High counts mostly appear deep in the
        shoe, so a cut card placed early removes most of the hands where a counter has an edge.
      </p>
      <h2>Shufflers and online games</h2>
      <p>
        Continuous shuffling machines put cards back after every round, and most online blackjack
        reshuffles every hand. The count never builds, so counting does not work there at all.
      </p>
      <h2>The casino's side</h2>
      <p>
        Counting cards in your head is legal in most places, but casinos are private businesses.
        They can limit your bets, refuse to deal to you or ask you to leave. This app teaches the
        skill; it does not teach ways to hide it.
      </p>
      <p>
        <a className="btn-primary mt-2" href="#/games">
          Open the game selection tool
        </a>
      </p>
    </>
  );
}

export const LESSONS: Lesson[] = [
  {
    id: 'rules',
    stage: 'rules',
    title: 'Rules and table basics',
    body: RulesBody,
    next: { href: '#/trainer', label: 'Next: basic strategy trainer' },
    quiz: [
      {
        id: 'r1',
        q: 'You have 10,6,A. What is your total?',
        options: ['Soft 17', 'Hard 17', 'Hard 27 (bust)', 'Soft 27'],
        answer: 1,
        why: 'Counting the ace as 11 would make 27, so it counts 1: hard 17.',
      },
      {
        id: 'r2',
        q: 'You and the dealer both bust. What happens?',
        options: ['Push', 'You lose', 'You win', 'Replay the hand'],
        answer: 1,
        why: 'You bust first and lose immediately. This is the source of the house edge.',
      },
      {
        id: 'r3',
        q: 'At a 6:5 table you bet 10 and get a blackjack. You win…',
        options: ['10', '12', '15', '20'],
        answer: 1,
        why: '6:5 pays 12 on 10. A 3:2 table would pay 15.',
      },
      {
        id: 'r4',
        q: 'What does doubling down do?',
        options: [
          'Double the bet, one more card only',
          'Double the bet, then hit as often as you like',
          'Split your hand',
          'Take insurance',
        ],
        answer: 0,
      },
      {
        id: 'r5',
        q: 'Under H17, the dealer with A,6…',
        options: ['Stands', 'Hits', 'Doubles', 'Surrenders'],
        answer: 1,
      },
      {
        id: 'r6',
        q: 'Late surrender lets you…',
        options: [
          'Give up half your bet before acting',
          'Get your whole bet back',
          'Swap a card',
          'Surrender after hitting',
        ],
        answer: 0,
      },
    ],
  },
  {
    id: 'variance',
    stage: 'variance',
    title: 'Risk and variance',
    body: VarianceBody,
    next: { href: '#/counting', label: 'Next: Hi-Lo counting' },
    quiz: [
      {
        id: 'v1',
        q: 'You played perfect basic strategy and lost 20 bets tonight. What does this tell you?',
        options: [
          'You made mistakes',
          'Nothing much: short-term results are mostly luck',
          'The dealer was cheating',
          'You should raise your bets to win it back',
        ],
        answer: 1,
      },
      {
        id: 'v2',
        q: 'With perfect basic strategy, the expected result over many hands is…',
        options: ['Positive', 'Zero', 'Slightly negative', 'It depends on luck'],
        answer: 2,
      },
      {
        id: 'v3',
        q: 'You have lost five hands in a row. The next hand is…',
        options: [
          'More likely to win',
          'More likely to lose',
          'Not affected by the last five results',
          'A good time to double your bet',
        ],
        answer: 2,
      },
      {
        id: 'v4',
        q: 'The best way to judge your play is…',
        options: [
          'Chips won tonight',
          'Decision accuracy and EV lost',
          'How lucky you felt',
          'Number of blackjacks',
        ],
        answer: 1,
      },
      {
        id: 'v5',
        q: 'Which statement is honest?',
        options: [
          'Basic strategy guarantees a profit',
          'Counting means you win every session',
          'Even with an edge, losing weeks are normal',
          'Casinos must let counters play',
        ],
        answer: 2,
      },
    ],
  },
  {
    id: 'counting',
    stage: 'counting',
    title: 'Hi-Lo counting',
    body: CountingBody,
    next: { href: '#/counting', label: 'Start the counting trainer' },
    quiz: [],
  },
  {
    id: 'betting',
    stage: 'betting',
    title: 'Bet ramps and bankroll',
    body: BettingBody,
    next: { href: '#/indices', label: 'Next: index plays' },
    quiz: [
      {
        id: 'b1',
        q: 'At a true count of 0 in a typical shoe game, a counter should bet…',
        options: ['The maximum', 'The minimum', 'Double the last bet', 'Nothing ever'],
        answer: 1,
        why: 'At neutral counts the house still has its edge.',
      },
      {
        id: 'b2',
        q: 'Kelly betting sizes each bet as roughly…',
        options: [
          'A fixed amount',
          'Edge ÷ variance of bankroll',
          'Half of the last win',
          'Whatever recovers past losses',
        ],
        answer: 1,
      },
      {
        id: 'b3',
        q: 'Why do many players bet half Kelly or less?',
        options: [
          'To win faster',
          'To reduce swings and risk of ruin',
          'Because casinos require it',
          'It has a higher edge',
        ],
        answer: 1,
      },
      {
        id: 'b4',
        q: 'A Martingale (double after each loss)…',
        options: [
          'Turns the edge in your favour',
          'Changes the shape of results but not the edge',
          'Works if the table maximum is high',
          'Guarantees small profits',
        ],
        answer: 1,
      },
      {
        id: 'b5',
        q: 'n0 is…',
        options: [
          'Your bankroll',
          'The hands needed before the edge outweighs one standard deviation of luck',
          'The number of decks',
          'The house edge',
        ],
        answer: 1,
      },
    ],
  },
  {
    id: 'games',
    stage: 'games',
    title: 'Game selection',
    body: GamesBody,
    next: { href: '#/casino', label: 'Next: casino realism and certification' },
    quiz: [
      {
        id: 'g1',
        q: 'Which rule hurts the player most?',
        options: [
          'Dealer hits soft 17',
          'No surrender',
          'Blackjack pays 6:5',
          'No resplitting aces',
        ],
        answer: 2,
      },
      {
        id: 'g2',
        q: 'Why can most online blackjack not be counted?',
        options: [
          'Counting is illegal online',
          'The cards are reshuffled every hand',
          'The dealer peeks',
          'There are too many decks',
        ],
        answer: 1,
      },
      {
        id: 'g3',
        q: 'Deeper penetration…',
        options: ['Helps counters', 'Hurts counters', 'Makes no difference', 'Is illegal'],
        answer: 0,
      },
      {
        id: 'g4',
        q: 'Mental card counting in a casino…',
        options: [
          'Is always illegal',
          'Is legal in most places, but casinos can refuse service',
          'Must be declared',
          'Is required by the rules',
        ],
        answer: 1,
      },
      {
        id: 'g5',
        q: 'A continuous shuffling machine…',
        options: [
          'Makes counting stronger',
          'Defeats counting',
          'Only affects the dealer',
          'Raises the payout',
        ],
        answer: 1,
      },
    ],
  },
];

export function lessonById(id: string): Lesson | undefined {
  return LESSONS.find((l) => l.id === id);
}

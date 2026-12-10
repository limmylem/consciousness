/**
 * Monte Carlo simulator. Plays real rounds through `Round` from a seeded shoe,
 * using the generated chart, optionally counting (any system) with a bet ramp,
 * insurance at its index and index plays. Every result carries the number of
 * rounds simulated and a 95% confidence interval.
 */
import { cardValue } from './cards';
import {
  HI_LO,
  trueCount,
  type CountingSystem,
  type TrueCountRounding,
  estimateDecksRemaining,
  COUNTING_SYSTEMS,
} from './counting';
import { type GeneratedIndex, matchesIndex } from './indices';
import { createRng } from './rng';
import { type Action, Round } from './round';
import type { Rules } from './rules';
import { Shoe } from './shoe';
import { type Chart, recommend, recommendValues } from './strategy/chart';

/** Bet ramp: units bet at each true count (highest entry with tc ≤ current TC). */
export interface RampEntry {
  tc: number;
  units: number;
}

export type BetSpec =
  | { kind: 'flat'; units: number }
  | { kind: 'ramp'; ramp: RampEntry[] }
  | { kind: 'martingale'; base: number; max: number };

export interface SimOptions {
  rules: Rules;
  chart: Chart;
  rounds: number;
  seed: number;
  bet: BetSpec;
  /** Counting system id ('hilo' default) when counting. */
  countSystem?: string;
  /** Count cards (needed for ramps, insurance index and index plays). */
  count?: boolean;
  /** Index plays to use (generated for these rules). */
  indices?: GeneratedIndex[];
  /** Decks-remaining estimation step for the true count (0 = exact). */
  deckStep?: number;
  rounding?: TrueCountRounding;
  /** Other players at the table (their cards are seen; they play basic strategy). */
  otherPlayers?: number;
  /** Rounds per session, for per-session statistics (default: none). */
  sessionRounds?: number;
  onProgress?: (done: number, total: number) => void;
  progressEvery?: number;
}

export interface TcBucket {
  rounds: number;
  /** Sum of net results in units. */
  net: number;
  /** Sum of squared net results (per unit bet for flat sims). */
  net2: number;
  wagered: number;
  /** Net result per initial unit bet, using the initial bet of the round. */
  perUnit: number;
  perUnit2: number;
}

export interface SimResult {
  rounds: number;
  hands: number;
  /** Total initial bets (units). */
  initialBets: number;
  /** Total money put at risk including doubles and splits (units). */
  totalWagered: number;
  net: number;
  meanPerRound: number;
  sdPerRound: number;
  /** 95% confidence interval for the mean result per round (units). */
  ci95: [number, number];
  /** Net per initial bet (the "edge" as usually quoted). */
  edgePerInitialBet: number;
  ci95Edge: [number, number];
  avgInitialBet: number;
  /** Per true-count bucket (integer, clamped to ±10). Only when counting. */
  byTc: Record<number, TcBucket>;
  /** Net per session when sessionRounds is set. */
  sessions: number[];
  shuffles: number;
}

export function betFor(spec: BetSpec, tc: number, lastNet: number, lastBet: number): number {
  switch (spec.kind) {
    case 'flat':
      return spec.units;
    case 'ramp': {
      let units = spec.ramp.length ? spec.ramp[0].units : 1;
      for (const e of spec.ramp) if (tc >= e.tc) units = e.units;
      return units;
    }
    case 'martingale':
      if (lastNet < 0) return Math.min(spec.max, lastBet * 2);
      if (lastNet === 0) return lastBet;
      return spec.base;
  }
}

/**
 * Basic-strategy decision with index deviations at the current true count.
 * Surrender indices (Fab 4) are checked first; a hit/stand/double/split index
 * only overrides basic strategy when basic strategy plays one of its two
 * actions (so it never replaces a basic-strategy surrender).
 */
export function decideValues(
  chart: Chart,
  values: readonly number[],
  up: number,
  legal: readonly Action[],
  tc: number | null,
  indices: readonly GeneratedIndex[] | undefined,
): Action {
  let basic = recommendValues(chart, values, up, legal);
  if (tc === null || !indices) return basic;
  const usable = indices.filter(
    (g) => g.play.hand.kind !== 'insurance' && matchesIndex(g.play, values, up),
  );
  for (const g of usable) {
    if (g.play.high !== 'surrender' || !legal.includes('surrender')) continue;
    if (tc >= g.index) return 'surrender';
    if (basic === 'surrender')
      basic = recommendValues(
        chart,
        values,
        up,
        legal.filter((a) => a !== 'surrender'),
      );
  }
  for (const g of usable) {
    const high = g.play.high as Action;
    const low = g.play.low as Action;
    if (high === 'surrender') continue;
    if (basic !== high && basic !== low) continue;
    if (tc >= g.index && legal.includes(high)) return high;
    if (tc < g.index && legal.includes(low)) return low;
  }
  return basic;
}

export function decide(
  chart: Chart,
  round: Round,
  legal: Action[],
  tc: number | null,
  indices: readonly GeneratedIndex[] | undefined,
): Action {
  const h = round.currentHand;
  if (!h) throw new Error('no current hand');
  return decideValues(chart, h.cards.map(cardValue), cardValue(round.upcard), legal, tc, indices);
}

export function simulate(opts: SimOptions): SimResult {
  const { rules, chart } = opts;
  const rng = createRng(opts.seed);
  const shoe = new Shoe(rules, rng);
  const system: CountingSystem =
    COUNTING_SYSTEMS.find((s) => s.id === (opts.countSystem ?? 'hilo')) ?? HI_LO;
  const counting = opts.count ?? opts.bet.kind === 'ramp';
  const insuranceIdx = opts.indices?.find((g) => g.play.hand.kind === 'insurance');
  const deckStep = opts.deckStep ?? 0.5;
  const rounding = opts.rounding ?? 'floor';
  const others = opts.otherPlayers ?? 0;
  const startRc = () => (system.balanced ? 0 : (system.initialRunningCount?.(rules.decks) ?? 0));
  let rc = startRc();
  let lastShuffles = shoe.shuffles;

  let net = 0;
  let net2 = 0;
  let initial = 0;
  let wagered = 0;
  let hands = 0;
  let edgeSum = 0;
  let edgeSum2 = 0;
  let lastNet = 0;
  let lastBet = opts.bet.kind === 'martingale' ? opts.bet.base : 1;
  const byTc: Record<number, TcBucket> = {};
  const sessions: number[] = [];
  let sessionNet = 0;
  const every = opts.progressEvery ?? 50_000;

  const tcNow = (extraSeen = 0): number => {
    const remaining = shoe.remaining - extraSeen;
    const decks =
      deckStep > 0
        ? estimateDecksRemaining(Math.max(remaining, 1), deckStep)
        : Math.max(remaining, 1) / 52;
    return system.balanced ? trueCount(rc, decks, rounding) : rc;
  };

  for (let r = 0; r < opts.rounds; r++) {
    shoe.prepareRound();
    if (shoe.shuffles !== lastShuffles) {
      rc = startRc();
      lastShuffles = shoe.shuffles;
    }
    const tc = counting ? tcNow() : 0;
    const units = betFor(opts.bet, tc, lastNet, lastBet);
    const bets = [units, ...new Array<number>(others).fill(1)];
    const round = new Round(rules, shoe, bets);
    let seenIdx = 0;
    const syncCount = () => {
      if (!counting) return;
      for (; seenIdx < round.seen.length; seenIdx++)
        rc += system.tags[cardValue(round.seen[seenIdx])];
    };
    syncCount();
    if (round.phase === 'insurance') {
      const insure = counting && insuranceIdx !== undefined && tcNow() >= insuranceIdx.index;
      round.insure(bets.map((_, i) => i === 0 && insure));
      syncCount();
    }
    while (round.phase === 'player') {
      const legal = round.legalActions();
      const isUser = round.activeSeat === 0;
      const a = isUser
        ? decide(
            chart,
            round,
            legal,
            counting ? tcNow() : null,
            counting ? opts.indices : undefined,
          )
        : recommend(chart, round.currentHand!.cards, round.upcard, legal);
      round.act(a);
      syncCount();
    }
    syncCount();
    const seatNet = round.seatNet(0);
    const seat = round.seats[0];
    let w = seat.insurance;
    for (const h of seat.hands) w += h.bet;
    hands += seat.hands.length;
    wagered += w;
    initial += units;
    net += seatNet;
    net2 += seatNet * seatNet;
    const pu = seatNet / units;
    edgeSum += pu;
    edgeSum2 += pu * pu;
    if (counting) {
      const k = Math.max(-10, Math.min(10, Math.floor(tc)));
      const b = (byTc[k] ??= { rounds: 0, net: 0, net2: 0, wagered: 0, perUnit: 0, perUnit2: 0 });
      b.rounds++;
      b.net += seatNet;
      b.net2 += seatNet * seatNet;
      b.wagered += w;
      b.perUnit += pu;
      b.perUnit2 += pu * pu;
    }
    if (opts.sessionRounds) {
      sessionNet += seatNet;
      if ((r + 1) % opts.sessionRounds === 0) {
        sessions.push(sessionNet);
        sessionNet = 0;
      }
    }
    lastNet = seatNet;
    lastBet = units;
    round.discard();
    if (opts.onProgress && (r + 1) % every === 0) opts.onProgress(r + 1, opts.rounds);
  }
  const n = opts.rounds;
  const mean = net / n;
  const sd = Math.sqrt(Math.max(0, net2 / n - mean * mean));
  const se = sd / Math.sqrt(n);
  const edge = net / initial;
  const eMean = edgeSum / n;
  const eSd = Math.sqrt(Math.max(0, edgeSum2 / n - eMean * eMean));
  // CI for the ratio net/initial via the per-round normalised result (flat bets: identical).
  const avgBet = initial / n;
  const seEdge = opts.bet.kind === 'flat' ? eSd / Math.sqrt(n) : se / avgBet;
  return {
    rounds: n,
    hands,
    initialBets: initial,
    totalWagered: wagered,
    net,
    meanPerRound: mean,
    sdPerRound: sd,
    ci95: [mean - 1.96 * se, mean + 1.96 * se],
    edgePerInitialBet: edge,
    ci95Edge: [edge - 1.96 * seEdge, edge + 1.96 * seEdge],
    avgInitialBet: avgBet,
    byTc,
    sessions,
    shuffles: shoe.shuffles,
  };
}

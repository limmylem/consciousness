/**
 * Infinite-deck solver. Draws are independent with probabilities
 * `probs[1..10]`, so EVs depend only on the hand total and softness (and on the
 * pair value for splits). With the default probabilities this gives the
 * total-dependent basic strategy; with shifted probabilities it models a true
 * count (see indices.ts).
 *
 * EV convention (D-008): in a peek game EVs are conditional on the dealer not
 * having blackjack (the decision is made after the peek). In a no-peek game
 * they are unconditional, and a dealer blackjack takes everything committed.
 */
import { infiniteProbs } from '../cards';
import { addValue } from '../hand';
import { canDoubleTotal, type Rules } from '../rules';
import { type DealerDist, dealerBJProb, dealerDistInfinite, standEV } from './dealer';
import type { ActionEVs } from './evs';

interface UpcardTables {
  dist: DealerDist;
  /** Dealer blackjack probability before any peek. */
  pBJ: number;
  stand: number[]; // index by total 0..31
  hit: Map<number, number>; // key total*2+soft
  split: Map<number, number>;
}

export class InfiniteSolver {
  readonly probs: number[];
  private tables = new Map<number, UpcardTables>();

  constructor(
    readonly rules: Rules,
    probs: readonly number[] = infiniteProbs(),
  ) {
    this.probs = probs.slice();
  }

  private up(up: number): UpcardTables {
    let t = this.tables.get(up);
    if (!t) {
      const peek = this.rules.dealerPeeks;
      const dist = dealerDistInfinite(this.probs, up, this.rules.hitSoft17, peek);
      const stand: number[] = [];
      for (let total = 0; total <= 31; total++)
        stand[total] = total > 21 ? -1 : standEV(total, dist) - dist.bj;
      t = { dist, pBJ: dealerBJProb(this.probs, up), stand, hit: new Map(), split: new Map() };
      this.tables.set(up, t);
    }
    return t;
  }

  dealerDist(up: number): DealerDist {
    return this.up(up).dist;
  }

  /** Probability of a dealer blackjack for this upcard, before the peek. */
  dealerBlackjack(up: number): number {
    return this.up(up).pBJ;
  }

  stand(total: number, up: number): number {
    return this.up(up).stand[Math.min(total, 31)];
  }

  /** EV of hitting once and then playing on optimally (hit or stand). */
  hit(total: number, soft: boolean, up: number): number {
    const t = this.up(up);
    const key = total * 2 + (soft ? 1 : 0);
    const m = t.hit.get(key);
    if (m !== undefined) return m;
    let ev = 0;
    for (let v = 1; v <= 10; v++) {
      const pv = this.probs[v];
      if (pv === 0) continue;
      const n = addValue(total, soft, v);
      ev += pv * this.bestHitStand(n.total, n.soft, up);
    }
    t.hit.set(key, ev);
    return ev;
  }

  /** max(stand, hit) for a hand that may only hit or stand; −1 if bust. */
  bestHitStand(total: number, soft: boolean, up: number): number {
    if (total > 21) return -1;
    const s = this.stand(total, up);
    if (total === 21) return s;
    return Math.max(s, this.hit(total, soft, up));
  }

  /** Double: one card, two units at stake. */
  double(total: number, soft: boolean, up: number): number {
    let ev = 0;
    for (let v = 1; v <= 10; v++) {
      const pv = this.probs[v];
      if (pv === 0) continue;
      const n = addValue(total, soft, v);
      ev += pv * this.stand(n.total, up);
    }
    return 2 * ev;
  }

  surrender(up: number): number {
    if (this.rules.dealerPeeks) return -0.5;
    const b = this.up(up).pBJ;
    return -0.5 * (1 - b) - b;
  }

  /**
   * Value of one split hand that started with `x` and received `c`, playing it
   * out without splitting again.
   */
  private splitHandValue(x: number, c: number, up: number): number {
    const st = addValue(x === 1 ? 11 : x, x === 1, c);
    if (x === 1 && !this.rules.hitSplitAces) return this.stand(st.total, up);
    let best = this.bestHitStand(st.total, st.soft, up);
    const hard = st.soft ? st.total - 10 : st.total;
    if (this.rules.doubleAfterSplit && canDoubleTotal(this.rules, hard, st.soft)) {
      best = Math.max(best, this.double(st.total, st.soft, up));
    }
    return best;
  }

  /**
   * Split EV of a pair of value `x` (total over all resulting hands, per unit
   * of the original bet). Exact for an infinite deck, with resplits up to
   * `maxSplitHands` (aces only if `resplitAces`).
   */
  split(x: number, up: number): number {
    const t = this.up(up);
    const cached = t.split.get(x);
    if (cached !== undefined) return cached;
    const r = this.rules;
    const px = this.probs[x];
    let nonPair = 0;
    for (let c = 1; c <= 10; c++)
      if (c !== x) nonPair += this.probs[c] * this.splitHandValue(x, c, up);
    const pairNoResplit = this.splitHandValue(x, x, up);
    const ev = splitRecursion(
      nonPair,
      px,
      pairNoResplit,
      r.maxSplitHands,
      x !== 1 || r.resplitAces,
    );
    t.split.set(x, ev);
    return ev;
  }

  /**
   * EVs of every action allowed as the first decision on a two-card hand.
   * `pairValue` is set for pairs (split considered).
   */
  initialEVs(
    total: number,
    soft: boolean,
    up: number,
    pairValue?: number,
    opts: { surrender?: boolean; double?: boolean } = {},
  ): ActionEVs {
    const evs: ActionEVs = {
      stand: this.stand(total, up),
      hit: total >= 21 ? -1 : this.hit(total, soft, up),
    };
    const hard = soft ? total - 10 : total;
    if ((opts.double ?? true) && canDoubleTotal(this.rules, hard, soft))
      evs.double = this.double(total, soft, up);
    if (pairValue !== undefined && this.rules.maxSplitHands >= 2)
      evs.split = this.split(pairValue, up);
    if ((opts.surrender ?? true) && this.rules.surrender === 'late')
      evs.surrender = this.surrender(up);
    return evs;
  }

  /** EVs for a later decision (only hit / stand). */
  laterEVs(total: number, soft: boolean, up: number): ActionEVs {
    return { stand: this.stand(total, up), hit: total >= 21 ? -1 : this.hit(total, soft, up) };
  }
}

/**
 * Expected total value of a split, given the value of a finished hand that drew
 * a non-pair card (`nonPair`, already weighted by those cards' probabilities),
 * the chance `px` of drawing another pair card, and the value of a hand that
 * drew a pair card but may not resplit. Hands are processed one at a time;
 * f(open, hands) is the value of `open` hands still waiting for a card.
 */
export function splitRecursion(
  nonPair: number,
  px: number,
  pairNoResplit: number,
  maxHands: number,
  resplitAllowed: boolean,
): number {
  if (maxHands < 2) return -Infinity;
  const memo = new Map<number, number>();
  const f = (open: number, hands: number): number => {
    if (open === 0) return 0;
    const key = open * 64 + hands;
    const m = memo.get(key);
    if (m !== undefined) return m;
    const rest = f(open - 1, hands);
    let v = nonPair + (1 - px) * rest;
    v +=
      resplitAllowed && hands < maxHands
        ? px * f(open + 1, hands + 1)
        : px * (pairNoResplit + rest);
    memo.set(key, v);
    return v;
  };
  return f(2, 2);
}

/**
 * Composition-dependent solver for a finite shoe. EVs depend on the exact
 * cards in the player's hand because those cards are removed from the shoe.
 * Same EV convention as the infinite solver (D-008).
 *
 * Split EV uses an approximation (D-006): after removing the pair and the
 * upcard, the remaining composition is treated as a fixed draw distribution and
 * solved with the infinite-deck split recursion.
 */
import { compositionProbs, type Composition } from '../cards';
import { addValue, totalOfValues } from '../hand';
import { canDoubleTotal, type Rules } from '../rules';
import { POW32, dealerDistFiniteFast, standEV } from './dealer';
import type { ActionEVs } from './evs';
import { splitRecursion } from './infinite';

/** Solver for one upcard against one starting shoe composition. */
export class FiniteUpcardSolver {
  private readonly c: number[];
  private n: number;
  private standMemo = new Map<number, number>();
  private hitMemo = new Map<number, number>();
  private splitMemo = new Map<number, number>();

  /**
   * @param shoe composition before the upcard and player cards are removed
   * @param up dealer upcard value
   */
  constructor(
    readonly rules: Rules,
    readonly shoe: Composition,
    readonly up: number,
  ) {
    this.c = shoe.slice();
    if (this.c[up] <= 0) throw new Error('upcard not in shoe');
    this.c[up]--;
    this.n = 0;
    for (let v = 1; v <= 10; v++) this.n += this.c[v];
  }

  /** Stand value for the current removal state (`key` identifies the player's cards). */
  private standAt(total: number, key: number): number {
    if (total > 21) return -1;
    const m = this.standMemo.get(key);
    if (m !== undefined) return m;
    const d = dealerDistFiniteFast(this.c, this.up, this.rules.hitSoft17, this.rules.dealerPeeks);
    const v = standEV(total, d) - d.bj;
    this.standMemo.set(key, v);
    return v;
  }

  private hitAt(total: number, soft: boolean, key: number): number {
    const m = this.hitMemo.get(key);
    if (m !== undefined) return m;
    let ev = 0;
    const n = this.n;
    for (let v = 1; v <= 10; v++) {
      const cv = this.c[v];
      if (cv === 0) continue;
      const pv = cv / n;
      this.c[v]--;
      this.n--;
      const nx = addValue(total, soft, v);
      const k2 = key + POW32[v];
      let val: number;
      if (nx.total > 21) val = -1;
      else if (nx.total === 21) val = this.standAt(21, k2);
      else val = Math.max(this.standAt(nx.total, k2), this.hitAt(nx.total, nx.soft, k2));
      this.c[v]++;
      this.n++;
      ev += pv * val;
    }
    this.hitMemo.set(key, ev);
    return ev;
  }

  private doubleAt(total: number, soft: boolean, key: number): number {
    let ev = 0;
    const n = this.n;
    for (let v = 1; v <= 10; v++) {
      const cv = this.c[v];
      if (cv === 0) continue;
      const pv = cv / n;
      this.c[v]--;
      this.n--;
      const nx = addValue(total, soft, v);
      ev += pv * this.standAt(nx.total, key + POW32[v]);
      this.c[v]++;
      this.n++;
    }
    return 2 * ev;
  }

  /** Run `fn` with the player's cards removed from the shoe. */
  private withRemoved<T>(values: readonly number[], fn: (key: number) => T): T {
    let key = 0;
    for (const v of values) {
      if (this.c[v] <= 0) throw new Error('card not available in shoe');
      this.c[v]--;
      this.n--;
      key += POW32[v];
    }
    try {
      return fn(key);
    } finally {
      for (const v of values) {
        this.c[v]++;
        this.n++;
      }
    }
  }

  stand(values: readonly number[]): number {
    const t = totalOfValues(values).total;
    return this.withRemoved(values, (k) => this.standAt(t, k));
  }

  hit(values: readonly number[]): number {
    const t = totalOfValues(values);
    if (t.total >= 21) return -1;
    return this.withRemoved(values, (k) => this.hitAt(t.total, t.soft, k));
  }

  double(values: readonly number[]): number {
    const t = totalOfValues(values);
    return this.withRemoved(values, (k) => this.doubleAt(t.total, t.soft, k));
  }

  surrender(values: readonly number[]): number {
    if (this.rules.dealerPeeks) return -0.5;
    return this.withRemoved(values, () => {
      const bjCard = this.up === 1 ? 10 : this.up === 10 ? 1 : 0;
      const b = bjCard ? this.c[bjCard] / this.n : 0;
      return -0.5 * (1 - b) - b;
    });
  }

  /**
   * Split EV (D-006). Each split hand is valued composition-dependently with
   * both pair cards and the upcard removed; the chance of drawing another pair
   * card (for resplits) uses the post-split composition, held fixed.
   */
  split(x: number): number {
    const m = this.splitMemo.get(x);
    if (m !== undefined) return m;
    const r = this.rules;
    const afterSplit = this.shoe.slice();
    afterSplit[x]--;
    const sub = new FiniteUpcardSolver(r, afterSplit, this.up);
    const handValue = (c: number): number => {
      const values = [x, c];
      if (x === 1 && !r.hitSplitAces) return sub.stand(values);
      let best = Math.max(sub.stand(values), sub.hit(values));
      const t = totalOfValues(values);
      if (r.doubleAfterSplit && canDoubleTotal(r, t.soft ? t.total - 10 : t.total, t.soft)) {
        best = Math.max(best, sub.double(values));
      }
      return best;
    };
    const ev = this.withRemoved([x, x], () => {
      const probs = compositionProbs(this.c);
      let nonPair = 0;
      for (let c = 1; c <= 10; c++) if (c !== x && probs[c] > 0) nonPair += probs[c] * handValue(c);
      const px = probs[x];
      const pairNoResplit = px > 0 ? handValue(x) : 0;
      return splitRecursion(nonPair, px, pairNoResplit, r.maxSplitHands, x !== 1 || r.resplitAces);
    });
    this.splitMemo.set(x, ev);
    return ev;
  }

  /** EVs of every action allowed as the first decision on two cards. */
  initialEVs(a: number, b: number): ActionEVs {
    const values = [a, b];
    const t = totalOfValues(values);
    const evs: ActionEVs = { stand: this.stand(values), hit: this.hit(values) };
    const hard = t.soft ? t.total - 10 : t.total;
    if (canDoubleTotal(this.rules, hard, t.soft)) evs.double = this.double(values);
    if (a === b && this.rules.maxSplitHands >= 2) evs.split = this.split(a);
    if (this.rules.surrender === 'late') evs.surrender = this.surrender(values);
    return evs;
  }

  /** EVs for a later decision on any hand (hit / stand only). */
  laterEVs(values: readonly number[]): ActionEVs {
    return { stand: this.stand(values), hit: this.hit(values) };
  }

  /** Probability of dealer blackjack before the peek, given removed cards. */
  dealerBlackjack(removed: readonly number[] = []): number {
    return this.withRemoved(removed, () => {
      const bjCard = this.up === 1 ? 10 : this.up === 10 ? 1 : 0;
      return bjCard ? this.c[bjCard] / this.n : 0;
    });
  }
}

/**
 * Dealer final-total distributions.
 *
 * Outcome index: 0..4 = dealer ends on 17..21 (not blackjack), 5 = bust.
 * `bj` is the probability of a dealer blackjack (0 when conditioned on no
 * blackjack, as in a peek game after the dealer has checked).
 */
import type { Composition } from '../cards';
import { addValue } from '../hand';

export const BUST = 5;

export interface DealerDist {
  /** P(17), P(18), P(19), P(20), P(21), P(bust) — sum to 1 - bj. */
  p: number[];
  /** Probability of dealer blackjack (0 if conditioned). */
  bj: number;
}

function startState(up: number): { total: number; soft: boolean } {
  return up === 1 ? { total: 11, soft: true } : { total: up, soft: false };
}

function dealerStands(total: number, soft: boolean, h17: boolean): boolean {
  if (total > 21) return true;
  if (total > 17) return true;
  if (total === 17) return !(soft && h17);
  return false;
}

/**
 * Infinite deck: draws are independent with probabilities `probs[1..10]`.
 * When `noBJ` is true the hole card is conditioned on not making blackjack.
 */
export function dealerDistInfinite(
  probs: readonly number[],
  up: number,
  h17: boolean,
  noBJ: boolean,
): DealerDist {
  const memo = new Map<number, number[]>();
  const rec = (total: number, soft: boolean): number[] => {
    if (total > 21) return [0, 0, 0, 0, 0, 1];
    if (dealerStands(total, soft, h17)) {
      const r = [0, 0, 0, 0, 0, 0];
      r[total - 17] = 1;
      return r;
    }
    const key = total * 2 + (soft ? 1 : 0);
    const m = memo.get(key);
    if (m) return m;
    const out = [0, 0, 0, 0, 0, 0];
    for (let v = 1; v <= 10; v++) {
      const pv = probs[v];
      if (pv === 0) continue;
      const n = addValue(total, soft, v);
      const sub = rec(n.total, n.soft);
      for (let i = 0; i < 6; i++) out[i] += pv * sub[i];
    }
    memo.set(key, out);
    return out;
  };
  const s = startState(up);
  const bjCard = up === 1 ? 10 : up === 10 ? 1 : 0;
  const out = [0, 0, 0, 0, 0, 0];
  let bj = 0;
  let norm = 1;
  if (bjCard && noBJ) norm = 1 - probs[bjCard];
  for (let v = 1; v <= 10; v++) {
    const pv = probs[v];
    if (pv === 0) continue;
    if (v === bjCard) {
      if (!noBJ) bj += pv;
      continue;
    }
    const n = addValue(s.total, s.soft, v);
    const sub = rec(n.total, n.soft);
    for (let i = 0; i < 6; i++) out[i] += (pv / norm) * sub[i];
  }
  return { p: out, bj };
}

/**
 * Finite shoe: exact enumeration of dealer draws without replacement from
 * `comp` (the shoe after the upcard and any known cards are removed).
 */
export function dealerDistFinite(
  comp: Composition,
  up: number,
  h17: boolean,
  noBJ: boolean,
): DealerDist {
  const c = comp.slice();
  let n = 0;
  for (let v = 1; v <= 10; v++) n += c[v];
  const memo = new Map<number, number[]>();
  // Key: multiset of dealer draws, base-32 digits (≤ 21 cards of a value).
  const rec = (total: number, soft: boolean, key: number): number[] => {
    if (total > 21) return [0, 0, 0, 0, 0, 1];
    if (dealerStands(total, soft, h17)) {
      const r = [0, 0, 0, 0, 0, 0];
      r[total - 17] = 1;
      return r;
    }
    const m = memo.get(key);
    if (m) return m;
    const out = [0, 0, 0, 0, 0, 0];
    for (let v = 1; v <= 10; v++) {
      const cv = c[v];
      if (cv === 0) continue;
      const pv = cv / n;
      c[v]--;
      n--;
      const nx = addValue(total, soft, v);
      const sub = rec(nx.total, nx.soft, key + POW32[v]);
      c[v]++;
      n++;
      for (let i = 0; i < 6; i++) out[i] += pv * sub[i];
    }
    memo.set(key, out);
    return out;
  };
  const s = startState(up);
  const bjCard = up === 1 ? 10 : up === 10 ? 1 : 0;
  const out = [0, 0, 0, 0, 0, 0];
  let bj = 0;
  const denom = bjCard && noBJ ? n - c[bjCard] : n;
  for (let v = 1; v <= 10; v++) {
    const cv = c[v];
    if (cv === 0) continue;
    if (v === bjCard) {
      if (!noBJ) bj += cv / n;
      continue;
    }
    const pv = cv / denom;
    c[v]--;
    n--;
    const nx = addValue(s.total, s.soft, v);
    const sub = rec(nx.total, nx.soft, POW32[v]);
    c[v]++;
    n++;
    for (let i = 0; i < 6; i++) out[i] += pv * sub[i];
  }
  return { p: out, bj };
}

/** POW32[v] = 32^(v-1), used to key multisets of card values. */
export const POW32: readonly number[] = [
  0, 1, 32, 1024, 32768, 1048576, 33554432, 1073741824, 34359738368, 1099511627776, 35184372088832,
];

/** EV of standing on `total` against a dealer distribution (bust = −1). */
export function standEV(total: number, d: DealerDist): number {
  if (total > 21) return -1;
  const p = d.p;
  let ev = p[BUST];
  for (let i = 0; i < 5; i++) {
    const dt = 17 + i;
    if (total > dt) ev += p[i];
    else if (total < dt) ev -= p[i];
  }
  return ev;
}

/** Probability the dealer has blackjack given the upcard (unconditioned). */
export function dealerBJProb(probs: readonly number[], up: number): number {
  if (up === 1) return probs[10];
  if (up === 10) return probs[1];
  return 0;
}

/**
 * Precomputed dealer drawing sequences for fast finite-shoe distributions.
 * Every terminal ordered sequence of dealer draws (hole card first) is grouped
 * by its multiset of values; the probability of an ordered sequence drawn
 * without replacement depends only on that multiset, so
 * P(outcome) = Σ multiplicity × Π_v fall(c_v, k_v) / fall(n, L)
 * with the first factor of the denominator adjusted when the hole card is
 * conditioned on not making blackjack.
 */
interface SeqTable {
  /** Flattened (value, count) pairs per multiset. */
  vk: Int8Array;
  start: Int32Array;
  end: Int32Array;
  len: Int8Array;
  mult: Float64Array;
  outcome: Int8Array;
  size: number;
}

const seqCache = new Map<string, SeqTable>();

function buildSeqTable(up: number, h17: boolean): SeqTable {
  const s = startState(up);
  const bjCard = up === 1 ? 10 : up === 10 ? 1 : 0;
  const groups = new Map<
    number,
    { counts: number[]; mult: number; outcome: number; len: number }
  >();
  const counts = new Array<number>(11).fill(0);
  const walk = (total: number, soft: boolean, key: number, len: number): void => {
    for (let v = 1; v <= 10; v++) {
      if (len === 0 && v === bjCard) continue; // blackjack handled separately
      const nx = addValue(total, soft, v);
      const k2 = key + POW32[v];
      counts[v]++;
      if (nx.total > 21 || dealerStands(nx.total, nx.soft, h17)) {
        const g = groups.get(k2);
        if (g) g.mult++;
        else
          groups.set(k2, {
            counts: counts.slice(),
            mult: 1,
            outcome: nx.total > 21 ? BUST : nx.total - 17,
            len: len + 1,
          });
      } else {
        walk(nx.total, nx.soft, k2, len + 1);
      }
      counts[v]--;
    }
  };
  walk(s.total, s.soft, 0, 0);
  const size = groups.size;
  const start = new Int32Array(size);
  const end = new Int32Array(size);
  const len = new Int8Array(size);
  const mult = new Float64Array(size);
  const outcome = new Int8Array(size);
  const vkList: number[] = [];
  let i = 0;
  for (const g of groups.values()) {
    start[i] = vkList.length;
    for (let v = 1; v <= 10; v++) if (g.counts[v] > 0) vkList.push(v, g.counts[v]);
    end[i] = vkList.length;
    len[i] = g.len;
    mult[i] = g.mult;
    outcome[i] = g.outcome;
    i++;
  }
  return { vk: Int8Array.from(vkList), start, end, len, mult, outcome, size };
}

function seqTable(up: number, h17: boolean): SeqTable {
  const key = `${up}|${h17}`;
  let t = seqCache.get(key);
  if (!t) {
    t = buildSeqTable(up, h17);
    seqCache.set(key, t);
  }
  return t;
}

/**
 * Same result as `dealerDistFinite`, computed from the precomputed sequence
 * table (much faster when called for many compositions).
 */
export function dealerDistFiniteFast(
  comp: Composition,
  up: number,
  h17: boolean,
  noBJ: boolean,
): DealerDist {
  const t = seqTable(up, h17);
  let n = 0;
  for (let v = 1; v <= 10; v++) n += comp[v];
  const bjCard = up === 1 ? 10 : up === 10 ? 1 : 0;
  const first = noBJ && bjCard ? n - comp[bjCard] : n;
  // denom[L] = first × (n−1) × … × (n−L+1)
  const denom = new Float64Array(24);
  denom[1] = first;
  for (let L = 2; L < 24; L++) denom[L] = denom[L - 1] * (n - L + 1);
  const p = [0, 0, 0, 0, 0, 0];
  const { vk, start, end, len, mult, outcome, size } = t;
  for (let i = 0; i < size; i++) {
    let num = mult[i];
    for (let j = start[i]; j < end[i]; j += 2) {
      const c = comp[vk[j]];
      const k = vk[j + 1];
      if (c < k) {
        num = 0;
        break;
      }
      for (let q = 0; q < k; q++) num *= c - q;
    }
    if (num !== 0) p[outcome[i]] += num / denom[len[i]];
  }
  const bj = !noBJ && bjCard ? comp[bjCard] / n : 0;
  return { p, bj };
}

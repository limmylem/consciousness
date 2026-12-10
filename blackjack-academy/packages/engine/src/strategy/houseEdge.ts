/**
 * Analytic basic strategy house edge: expected result per initial bet when the
 * player follows the generated chart, no insurance. Negative = player loses.
 */
import { fullComposition, infiniteProbs } from '../cards';
import type { Action } from '../round';
import type { Rules } from '../rules';
import {
  type Chart,
  finiteTwoCardEVs,
  generateFiniteChart,
  generateInfiniteChart,
  recommendValues,
  type TwoCardHand,
} from './chart';
import { InfiniteSolver } from './infinite';

export function initialLegal(
  rules: Rules,
  a: number,
  b: number,
  chartCanDouble: boolean,
): Action[] {
  const legal: Action[] = ['hit', 'stand'];
  if (chartCanDouble) legal.push('double');
  if (a === b && rules.maxSplitHands >= 2) legal.push('split');
  if (rules.surrender === 'late') legal.push('surrender');
  return legal;
}

export interface EdgeResult {
  /** Player expectation per initial bet (e.g. −0.004 = house edge 0.4%). */
  playerEV: number;
  model: 'infinite' | 'finite';
}

/** Infinite-deck expectation following the infinite chart. */
export function infiniteHouseEdge(rules: Rules, chart?: Chart): EdgeResult {
  const probs = infiniteProbs();
  const s = new InfiniteSolver(rules, probs);
  const ch = chart ?? generateInfiniteChart(rules);
  let ev = 0;
  for (let up = 1; up <= 10; up++) {
    const pBJ = s.dealerBlackjack(up);
    for (let a = 1; a <= 10; a++) {
      for (let b = 1; b <= 10; b++) {
        const w = probs[up] * probs[a] * probs[b];
        const isBJ = a + b === 11 && (a === 1 || b === 1);
        if (isBJ) {
          ev += w * (1 - pBJ) * rules.blackjackPays;
          continue;
        }
        const cellEvs = cellEVsFor(ch, a, b, up);
        const legal = initialLegal(rules, a, b, cellEvs.double !== undefined);
        const act = recommendValues(ch, [a, b], up, legal);
        const v = cellEvs[act] as number;
        ev += w * (rules.dealerPeeks ? -pBJ + (1 - pBJ) * v : v);
      }
    }
  }
  return { playerEV: ev, model: 'infinite' };
}

function cellEVsFor(ch: Chart, a: number, b: number, up: number) {
  if (a === b) return ch.pair[a][up].evs;
  const soft = a === 1 || b === 1;
  const total = soft ? a + b + 10 : a + b;
  return soft ? ch.soft[total][up].evs : ch.hard[total][up].evs;
}

/**
 * Finite-shoe expectation: composition-dependent EVs of each two-card hand,
 * playing the action the (total-dependent) chart gives for its cell.
 */
export function finiteHouseEdge(rules: Rules, hands?: TwoCardHand[], chart?: Chart): EdgeResult {
  const all = hands ?? finiteTwoCardEVs(rules);
  const ch = chart ?? generateFiniteChart(rules, all);
  const shoe = fullComposition(rules.decks);
  const N = rules.decks * 52;
  let ev = 0;
  for (const h of all) {
    const bjCard = h.up === 1 ? 10 : h.up === 10 ? 1 : 0;
    let pBJ = 0;
    if (bjCard) {
      const removed = (h.a === bjCard ? 1 : 0) + (h.b === bjCard ? 1 : 0);
      pBJ = (shoe[bjCard] - removed) / (N - 3);
    }
    if (Object.keys(h.evs).length === 0) {
      ev += h.w * (1 - pBJ) * rules.blackjackPays;
      continue;
    }
    const legal = initialLegal(rules, h.a, h.b, h.evs.double !== undefined);
    const act = recommendValues(ch, [h.a, h.b], h.up, legal);
    const v = h.evs[act] as number;
    ev += h.w * (rules.dealerPeeks ? -pBJ + (1 - pBJ) * v : v);
  }
  return { playerEV: ev, model: 'finite' };
}

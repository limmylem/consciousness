/**
 * Game selection: house edge for a table's rules, warnings about bad rules,
 * and a counting-suitability rating. The rating is a documented heuristic
 * (weights below); the house edge comes from the solver.
 */
import type { Rules } from './rules';

export type Severity = 'info' | 'warning' | 'severe';

export interface GameWarning {
  severity: Severity;
  text: string;
}

export interface CountingRating {
  /** 0..100; 0 means counting cannot work. */
  score: number;
  label: 'not countable' | 'poor' | 'fair' | 'good' | 'very good';
  reasons: string[];
}

export function gameWarnings(r: Rules): GameWarning[] {
  const w: GameWarning[] = [];
  if (r.shuffle === 'csm') {
    w.push({
      severity: 'severe',
      text: 'Continuous shuffling machine: cards go back in after every round, so counting gives no edge.',
    });
  }
  if (r.blackjackPays < 1.5) {
    w.push({
      severity: 'severe',
      text: `Blackjack pays ${r.blackjackPays === 1.2 ? '6:5' : 'less than 3:2'}. This raises the house edge sharply; avoid this table.`,
    });
  }
  if (r.hitSoft17)
    w.push({ severity: 'warning', text: 'Dealer hits soft 17, which raises the house edge.' });
  if (!r.doubleAfterSplit) w.push({ severity: 'warning', text: 'No double after split.' });
  if (r.doubleOn !== 'any2')
    w.push({ severity: 'warning', text: `Doubling restricted to ${r.doubleOn}.` });
  if (r.surrender === 'none') w.push({ severity: 'info', text: 'No surrender.' });
  if (!r.dealerPeeks)
    w.push({
      severity: 'warning',
      text: 'No hole card: a dealer blackjack also takes your doubles and splits.',
    });
  if (r.shuffle !== 'csm' && r.penetration < 0.7) {
    w.push({
      severity: 'warning',
      text: `Shallow penetration (${Math.round(r.penetration * 100)}%): fewer high-count rounds.`,
    });
  }
  return w;
}

/** Heuristic weights for the counting rating (documented, tunable). */
export const RATING_WEIGHTS = {
  /** Points from penetration: linear from 60% (0) to 85% (50). */
  penetrationMin: 0.6,
  penetrationMax: 0.85,
  penetrationPoints: 50,
  /** Points from deck count. */
  deckPoints: { 1: 30, 2: 25, 4: 15, 6: 10, 8: 5 } as Record<number, number>,
  /** Points from the basic strategy edge: linear from −1% (0) to 0% (20). */
  edgePoints: 20,
} as const;

export function countingRating(r: Rules, playerEV: number): CountingRating {
  const reasons: string[] = [];
  if (r.shuffle === 'csm') {
    return {
      score: 0,
      label: 'not countable',
      reasons: ['Continuous shuffler: there is no shoe to count.'],
    };
  }
  const W = RATING_WEIGHTS;
  const pen = Math.max(
    0,
    Math.min(1, (r.penetration - W.penetrationMin) / (W.penetrationMax - W.penetrationMin)),
  );
  const penPts = pen * W.penetrationPoints;
  reasons.push(
    `Penetration ${Math.round(r.penetration * 100)}%: ${Math.round(penPts)}/${W.penetrationPoints}`,
  );
  const deckPts = W.deckPoints[r.decks] ?? 10;
  reasons.push(`${r.decks} deck${r.decks > 1 ? 's' : ''}: ${deckPts}/30`);
  const edgePts = Math.max(0, Math.min(1, (playerEV + 0.01) / 0.01)) * W.edgePoints;
  reasons.push(
    `Basic strategy result ${(playerEV * 100).toFixed(2)}%: ${Math.round(edgePts)}/${W.edgePoints}`,
  );
  let score = Math.round(penPts + deckPts + edgePts);
  if (r.blackjackPays < 1.5) {
    score = Math.min(score, 15);
    reasons.push(
      '6:5 payout caps the rating: the extra house edge is too large to overcome with a sensible spread.',
    );
  }
  const label = score >= 75 ? 'very good' : score >= 55 ? 'good' : score >= 35 ? 'fair' : 'poor';
  return { score, label, reasons };
}

/** Table rules. Every rule the engine understands lives here. */
export type DoubleRule = 'any2' | '9-11' | '10-11';
export type SurrenderRule = 'none' | 'late';
export type ShuffleRule = 'shoe' | 'csm';

export interface Rules {
  /** Number of decks: 1, 2, 4, 6 or 8. */
  decks: number;
  /** Dealer hits soft 17 (H17) when true, stands (S17) when false. */
  hitSoft17: boolean;
  /** Double after split allowed. */
  doubleAfterSplit: boolean;
  /** Which two-card totals may be doubled. */
  doubleOn: DoubleRule;
  /** Maximum number of hands a player may split to (2 = no resplit). */
  maxSplitHands: number;
  /** Aces may be resplit (up to maxSplitHands). */
  resplitAces: boolean;
  /** Split aces may be hit (rare; normally one card each). */
  hitSplitAces: boolean;
  surrender: SurrenderRule;
  /** Blackjack payout: 1.5 for 3:2, 1.2 for 6:5, 1 for even money. */
  blackjackPays: number;
  /** Dealer checks for blackjack with an ace or ten up (US style). */
  dealerPeeks: boolean;
  /** Fraction of the shoe dealt before the cut card (0..1). */
  penetration: number;
  /** Hand-shuffled / machine-shuffled shoe, or continuous shuffling machine. */
  shuffle: ShuffleRule;
}

export const DEFAULT_RULES: Rules = {
  decks: 6,
  hitSoft17: false,
  doubleAfterSplit: true,
  doubleOn: 'any2',
  maxSplitHands: 4,
  resplitAces: false,
  hitSplitAces: false,
  surrender: 'late',
  blackjackPays: 1.5,
  dealerPeeks: true,
  penetration: 0.75,
  shuffle: 'shoe',
};

export interface RulePreset {
  id: string;
  name: string;
  description: string;
  rules: Rules;
}

export const RULE_PRESETS: readonly RulePreset[] = [
  {
    id: '6d-s17-das-ls',
    name: '6 decks, S17, DAS, late surrender',
    description: 'A common good shoe game.',
    rules: { ...DEFAULT_RULES },
  },
  {
    id: '6d-h17-das-ls',
    name: '6 decks, H17, DAS, late surrender',
    description: 'Very common. The dealer hits soft 17, which raises the house edge a little.',
    rules: { ...DEFAULT_RULES, hitSoft17: true },
  },
  {
    id: '8d-s17-das',
    name: '8 decks, S17, DAS, no surrender',
    description: 'Typical eight-deck shoe.',
    rules: { ...DEFAULT_RULES, decks: 8, surrender: 'none' },
  },
  {
    id: '2d-h17-das',
    name: '2 decks, H17, DAS, no surrender',
    description: 'Hand-dealt double deck.',
    rules: { ...DEFAULT_RULES, decks: 2, hitSoft17: true, surrender: 'none', penetration: 0.65 },
  },
  {
    id: '1d-h17-nodas',
    name: '1 deck, H17, no DAS, 3:2',
    description: 'Classic single deck (rare now with a 3:2 payout).',
    rules: {
      ...DEFAULT_RULES,
      decks: 1,
      hitSoft17: true,
      doubleAfterSplit: false,
      surrender: 'none',
      penetration: 0.6,
    },
  },
  {
    id: '6d-h17-6to5',
    name: '6 decks, H17, 6:5 blackjack',
    description: 'A poor game: the 6:5 blackjack payout raises the house edge a lot.',
    rules: { ...DEFAULT_RULES, hitSoft17: true, blackjackPays: 1.2, surrender: 'none' },
  },
  {
    id: 'au-enhc',
    name: '6 decks, S17, no hole card (no peek), DAS',
    description:
      'Common in Australian casinos: the dealer takes no hole card, so a dealer blackjack also takes doubles and splits.',
    rules: { ...DEFAULT_RULES, dealerPeeks: false, surrender: 'none' },
  },
  {
    id: 'csm',
    name: '6 decks, S17, continuous shuffler',
    description:
      'Same rules as the good shoe game, but a continuous shuffling machine. Cannot be counted.',
    rules: { ...DEFAULT_RULES, shuffle: 'csm' },
  },
];

export const ALLOWED_DECKS = [1, 2, 4, 6, 8] as const;

export function validateRules(r: Rules): string[] {
  const errors: string[] = [];
  if (!Number.isInteger(r.decks) || r.decks < 1 || r.decks > 8) errors.push('decks must be 1..8');
  if (r.maxSplitHands < 1 || r.maxSplitHands > 8) errors.push('maxSplitHands must be 1..8');
  if (!(r.blackjackPays >= 1 && r.blackjackPays <= 2)) errors.push('blackjackPays must be 1..2');
  if (!(r.penetration > 0.2 && r.penetration < 1)) errors.push('penetration must be in (0.2, 1)');
  return errors;
}

/** Stable key for caching per rule set (penetration/shuffle do not affect strategy). */
export function strategyKey(r: Rules): string {
  return [
    r.decks,
    r.hitSoft17 ? 'H17' : 'S17',
    r.doubleAfterSplit ? 'DAS' : 'NDAS',
    r.doubleOn,
    `SP${r.maxSplitHands}`,
    r.resplitAces ? 'RSA' : 'NRSA',
    r.hitSplitAces ? 'HSA' : 'NHSA',
    r.surrender,
    r.blackjackPays,
    r.dealerPeeks ? 'PEEK' : 'ENHC',
  ].join('|');
}

/** Short human description, e.g. "6D S17 DAS LS 3:2". */
export function describeRules(r: Rules): string {
  const parts = [`${r.decks}D`, r.hitSoft17 ? 'H17' : 'S17', r.doubleAfterSplit ? 'DAS' : 'no DAS'];
  if (r.doubleOn !== 'any2') parts.push(`D${r.doubleOn}`);
  if (r.surrender === 'late') parts.push('LS');
  if (r.resplitAces) parts.push('RSA');
  parts.push(
    r.blackjackPays === 1.5
      ? '3:2'
      : r.blackjackPays === 1.2
        ? '6:5'
        : `BJ pays ${r.blackjackPays}`,
  );
  if (!r.dealerPeeks) parts.push('no peek');
  if (r.shuffle === 'csm') parts.push('CSM');
  return parts.join(' ');
}

export function canDoubleTotal(r: Rules, hardTotal: number, soft: boolean): boolean {
  if (r.doubleOn === 'any2') return true;
  if (soft) return false;
  if (r.doubleOn === '9-11') return hardTotal >= 9 && hardTotal <= 11;
  return hardTotal === 10 || hardTotal === 11;
}

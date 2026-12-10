/** Cards, ranks and values. Ace has value 1 internally; ten-value cards have value 10. */
export const RANKS = ['A', '2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K'] as const;
export type Rank = (typeof RANKS)[number];

export const SUITS = ['S', 'H', 'D', 'C'] as const;
export type Suit = (typeof SUITS)[number];

export interface Card {
  readonly rank: Rank;
  readonly suit: Suit;
}

/** Card value 1..10 (Ace = 1). */
export type Value = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10;
export const VALUES: readonly Value[] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

export function rankValue(rank: Rank): Value {
  switch (rank) {
    case 'A':
      return 1;
    case 'T':
    case 'J':
    case 'Q':
    case 'K':
      return 10;
    default:
      return Number(rank) as Value;
  }
}

export function cardValue(card: Card): Value {
  return rankValue(card.rank);
}

/** One standard 52-card deck in a fixed order. */
export function makeDeck(): Card[] {
  const out: Card[] = [];
  for (const suit of SUITS) for (const rank of RANKS) out.push({ rank, suit });
  return out;
}

export function makeDecks(n: number): Card[] {
  const out: Card[] = [];
  for (let i = 0; i < n; i++) out.push(...makeDeck());
  return out;
}

/** Number of cards of each value in one deck, indexed by value (index 0 unused). */
export const PER_DECK: readonly number[] = [0, 4, 4, 4, 4, 4, 4, 4, 4, 4, 16];

/** Composition: counts indexed by value 1..10 (index 0 unused, always 0). */
export type Composition = number[];

export function fullComposition(decks: number): Composition {
  return PER_DECK.map((n) => n * decks);
}

export function compositionTotal(c: Composition): number {
  let t = 0;
  for (let v = 1; v <= 10; v++) t += c[v];
  return t;
}

/** Probability vector over values (index 0 unused) for an infinite deck. */
export function infiniteProbs(): number[] {
  return PER_DECK.map((n) => n / 52);
}

export function compositionProbs(c: Composition): number[] {
  const t = compositionTotal(c);
  return c.map((n, i) => (i === 0 ? 0 : n / t));
}

export function valueLabel(v: number): string {
  return v === 1 || v === 11 ? 'A' : v === 10 ? '10' : String(v);
}

const SUIT_NAMES: Record<Suit, string> = { S: 'spades', H: 'hearts', D: 'diamonds', C: 'clubs' };
const RANK_NAMES: Record<Rank, string> = {
  A: 'Ace',
  '2': 'Two',
  '3': 'Three',
  '4': 'Four',
  '5': 'Five',
  '6': 'Six',
  '7': 'Seven',
  '8': 'Eight',
  '9': 'Nine',
  T: 'Ten',
  J: 'Jack',
  Q: 'Queen',
  K: 'King',
};

/** Accessible name, e.g. "Queen of hearts". */
export function cardName(card: Card): string {
  return `${RANK_NAMES[card.rank]} of ${SUIT_NAMES[card.suit]}`;
}

/** A representative card of a value (for drills where the suit is irrelevant). */
export function cardOfValue(v: Value, suit: Suit = 'S', tenRank: Rank = 'K'): Card {
  if (v === 1) return { rank: 'A', suit };
  if (v === 10) return { rank: tenRank, suit };
  return { rank: String(v) as Rank, suit };
}

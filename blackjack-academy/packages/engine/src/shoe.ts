import { type Card, type Composition, cardValue, makeDecks } from './cards';
import type { Rng } from './rng';
import type { Rules } from './rules';

/**
 * A dealing shoe. Tracks cards remaining, the cut card, burned cards and the
 * discard tray. With a continuous shuffler (`csm`), discards go back into the
 * shoe after every round and the shoe is reshuffled.
 */
export class Shoe {
  readonly decks: number;
  readonly totalCards: number;
  readonly penetration: number;
  readonly csm: boolean;
  private cards: Card[] = [];
  private pos = 0;
  private cutIndex = 0;
  /** Number of cards dealt since the last shuffle (including burns). */
  dealtCount = 0;
  /** Cards in the discard tray (seen and burned), since last shuffle. */
  discards: Card[] = [];
  /** Cards burned face down since last shuffle (not seen by players). */
  burned = 0;
  shuffles = 0;

  constructor(
    rules: Pick<Rules, 'decks' | 'penetration' | 'shuffle'>,
    private readonly rng: Rng,
    private readonly options: { burn?: number } = {},
  ) {
    this.decks = rules.decks;
    this.totalCards = rules.decks * 52;
    this.penetration = rules.penetration;
    this.csm = rules.shuffle === 'csm';
    this.shuffle();
  }

  shuffle(): void {
    this.cards = this.rng.shuffle(makeDecks(this.decks));
    this.pos = 0;
    this.dealtCount = 0;
    this.discards = [];
    this.burned = 0;
    this.shuffles++;
    this.cutIndex = Math.floor(this.totalCards * this.penetration);
    const burn = this.options.burn ?? 1;
    for (let i = 0; i < burn; i++) {
      this.draw();
      this.burned++;
    }
  }

  /** Draw the next card. Reshuffles mid-round only if the shoe is exhausted. */
  draw(): Card {
    if (this.pos >= this.cards.length) {
      // Out of cards mid-round: shuffle the discards back in (rare edge case).
      this.shuffle();
    }
    const c = this.cards[this.pos++];
    this.dealtCount++;
    return c;
  }

  /** Put cards from a finished round into the discard tray. */
  discard(cards: readonly Card[]): void {
    this.discards.push(...cards);
  }

  /** True when the cut card has come out (shuffle before the next round). */
  get needsShuffle(): boolean {
    return this.csm || this.pos >= this.cutIndex;
  }

  /** Call between rounds: reshuffles if the cut card was reached or with a CSM. */
  prepareRound(): boolean {
    if (this.needsShuffle) {
      this.shuffle();
      return true;
    }
    return false;
  }

  get remaining(): number {
    return this.cards.length - this.pos;
  }

  get decksRemaining(): number {
    return this.remaining / 52;
  }

  /** Composition of the undealt cards (by value). Used by finite-deck maths. */
  remainingComposition(): Composition {
    const c = new Array<number>(11).fill(0);
    for (let i = this.pos; i < this.cards.length; i++) c[cardValue(this.cards[i])]++;
    return c;
  }

  /** Peek at the remaining cards (tests and the casino-realism replay only). */
  peekRemaining(): readonly Card[] {
    return this.cards.slice(this.pos);
  }

  get cutCardIndex(): number {
    return this.cutIndex;
  }
}

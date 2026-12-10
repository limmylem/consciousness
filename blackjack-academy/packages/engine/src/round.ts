import { type Card, cardValue } from './cards';
import { handTotal, isPair } from './hand';
import { canDoubleTotal, type Rules } from './rules';
import type { Shoe } from './shoe';

export type Action = 'hit' | 'stand' | 'double' | 'split' | 'surrender';
export const ACTIONS: readonly Action[] = ['hit', 'stand', 'double', 'split', 'surrender'];

export type Phase = 'insurance' | 'player' | 'dealer' | 'settled';

export interface PlayerHand {
  cards: Card[];
  bet: number;
  doubled: boolean;
  fromSplit: boolean;
  splitAces: boolean;
  surrendered: boolean;
  done: boolean;
  /** Natural blackjack (two cards, not after a split). */
  blackjack: boolean;
  /** Net result in chips, set at settlement. */
  net?: number;
  outcome?: 'win' | 'lose' | 'push' | 'blackjack' | 'surrender' | 'bust';
}

export interface Seat {
  bet: number;
  hands: PlayerHand[];
  insurance: number;
  insuranceNet?: number;
}

export interface RoundSnapshot {
  phase: Phase;
  seats: Seat[];
  dealer: Card[];
  /** True while the hole card is face down. */
  holeHidden: boolean;
  activeSeat: number;
  activeHand: number;
  dealerBlackjack: boolean;
  /** Every card revealed so far this round, in order (for counting). */
  seen: Card[];
}

/**
 * One round of blackjack at a table with several seats. Used by the UI (play
 * mode, casino realism) and by the simulator, so all rules live in one place.
 * Mutable internally for simulator speed; `snapshot()` returns a deep copy.
 */
export class Round {
  phase: Phase = 'player';
  readonly seats: Seat[];
  readonly dealer: Card[] = [];
  holeHidden = true;
  activeSeat = 0;
  activeHand = 0;
  dealerBlackjack = false;
  readonly seen: Card[] = [];
  private holeCard: Card | null = null;

  constructor(
    readonly rules: Rules,
    private readonly shoe: Shoe,
    bets: readonly number[],
  ) {
    if (bets.length === 0) throw new Error('at least one seat needed');
    this.seats = bets.map((bet) => ({ bet, hands: [], insurance: 0 }));
    this.deal();
  }

  private see(c: Card): Card {
    this.seen.push(c);
    return c;
  }

  private newHand(bet: number, cards: Card[], fromSplit = false, splitAces = false): PlayerHand {
    return {
      cards,
      bet,
      doubled: false,
      fromSplit,
      splitAces,
      surrendered: false,
      done: false,
      blackjack: false,
    };
  }

  private deal(): void {
    const active = this.seats.filter((s) => s.bet > 0);
    if (active.length === 0) throw new Error('no seat has a bet');
    for (const s of active) s.hands = [this.newHand(s.bet, [this.see(this.shoe.draw())])];
    this.dealer.push(this.see(this.shoe.draw()));
    for (const s of active) s.hands[0].cards.push(this.see(this.shoe.draw()));
    if (this.rules.dealerPeeks) {
      this.holeCard = this.shoe.draw();
      this.dealer.push(this.holeCard);
    }
    for (const s of active) {
      const h = s.hands[0];
      if (handTotal(h.cards).total === 21) {
        h.blackjack = true;
        h.done = true;
      }
    }
    const up = cardValue(this.dealer[0]);
    if (up === 1) {
      this.phase = 'insurance';
      return;
    }
    this.afterInsurance();
  }

  get upcard(): Card {
    return this.dealer[0];
  }

  /** Resolve the insurance decision for every seat (amount ≤ half the bet). */
  insure(decisions: readonly boolean[]): void {
    if (this.phase !== 'insurance') throw new Error('insurance is not on offer');
    this.seats.forEach((s, i) => {
      if (s.bet > 0 && decisions[i]) s.insurance = s.bet / 2;
    });
    this.afterInsurance();
  }

  private afterInsurance(): void {
    if (this.rules.dealerPeeks) {
      const up = cardValue(this.dealer[0]);
      if ((up === 1 || up === 10) && handTotal(this.dealer).total === 21) {
        this.dealerBlackjack = true;
        this.revealHole();
        this.settle();
        return;
      }
    }
    this.phase = 'player';
    this.activeSeat = -1;
    this.activeHand = 0;
    this.advance();
  }

  private revealHole(): void {
    if (this.holeHidden) {
      this.holeHidden = false;
      if (this.holeCard) this.see(this.holeCard);
    }
  }

  /** Move to the next hand that needs a decision; starts the dealer when none. */
  private advance(): void {
    for (;;) {
      const seat = this.seats[this.activeSeat];
      if (seat) {
        while (this.activeHand < seat.hands.length) {
          const h = seat.hands[this.activeHand];
          if (h.cards.length === 1) h.cards.push(this.see(this.shoe.draw()));
          this.autoFinish(h);
          if (!h.done) return;
          this.activeHand++;
        }
      }
      this.activeSeat++;
      this.activeHand = 0;
      if (this.activeSeat >= this.seats.length) break;
      if (this.seats[this.activeSeat].bet <= 0) continue;
    }
    this.playDealer();
  }

  private autoFinish(h: PlayerHand): void {
    if (h.done) return;
    const t = handTotal(h.cards).total;
    if (t >= 21) {
      h.done = true;
      return;
    }
    if (h.splitAces && !this.rules.hitSplitAces && h.cards.length >= 2) {
      // One card on each split ace, unless it can be resplit.
      if (!this.canSplit(this.activeSeat, h)) h.done = true;
    }
  }

  get currentHand(): PlayerHand | null {
    if (this.phase !== 'player') return null;
    return this.seats[this.activeSeat]?.hands[this.activeHand] ?? null;
  }

  private canSplit(seatIdx: number, h: PlayerHand): boolean {
    const seat = this.seats[seatIdx];
    if (!isPair(h.cards)) return false;
    if (seat.hands.length >= this.rules.maxSplitHands) return false;
    if (h.splitAces && !this.rules.resplitAces) return false;
    return true;
  }

  legalActions(): Action[] {
    const h = this.currentHand;
    if (!h) return [];
    const out: Action[] = [];
    const twoCards = h.cards.length === 2;
    if (h.splitAces && !this.rules.hitSplitAces) {
      out.push('stand');
      if (this.canSplit(this.activeSeat, h)) out.push('split');
      return out;
    }
    out.push('hit', 'stand');
    if (twoCards) {
      const t = handTotal(h.cards);
      if (
        canDoubleTotal(this.rules, t.hard, t.soft) &&
        (!h.fromSplit || this.rules.doubleAfterSplit)
      ) {
        out.push('double');
      }
      if (this.canSplit(this.activeSeat, h)) out.push('split');
      const seat = this.seats[this.activeSeat];
      if (this.rules.surrender === 'late' && !h.fromSplit && seat.hands.length === 1) {
        out.push('surrender');
      }
    }
    return out;
  }

  act(action: Action): void {
    const h = this.currentHand;
    if (!h) throw new Error('no hand awaiting a decision');
    if (!this.legalActions().includes(action)) {
      throw new Error(`illegal action ${action}`);
    }
    const seat = this.seats[this.activeSeat];
    switch (action) {
      case 'hit':
        h.cards.push(this.see(this.shoe.draw()));
        if (handTotal(h.cards).total >= 21) h.done = true;
        break;
      case 'stand':
        h.done = true;
        break;
      case 'double':
        h.bet *= 2;
        h.doubled = true;
        h.cards.push(this.see(this.shoe.draw()));
        h.done = true;
        break;
      case 'surrender':
        h.surrendered = true;
        h.done = true;
        break;
      case 'split': {
        const aces = cardValue(h.cards[0]) === 1;
        const second = h.cards.pop() as Card;
        h.fromSplit = true;
        h.splitAces = aces;
        const nh = this.newHand(seat.bet, [second], true, aces);
        seat.hands.splice(this.activeHand + 1, 0, nh);
        h.cards.push(this.see(this.shoe.draw()));
        break;
      }
    }
    if (!h.done) this.autoFinish(h);
    if (h.done) {
      this.activeHand++;
      this.advance();
    }
  }

  private playDealer(): void {
    this.phase = 'dealer';
    if (!this.rules.dealerPeeks) {
      this.holeCard = this.shoe.draw();
      this.dealer.push(this.holeCard);
    }
    this.revealHole();
    if (handTotal(this.dealer).total === 21 && this.dealer.length === 2) {
      this.dealerBlackjack = true;
      this.settle();
      return;
    }
    const live = this.seats.some((s) =>
      s.hands.some((h) => !h.surrendered && !h.blackjack && handTotal(h.cards).total <= 21),
    );
    if (live) {
      for (;;) {
        const t = handTotal(this.dealer);
        if (t.total < 17 || (t.total === 17 && t.soft && this.rules.hitSoft17)) {
          this.dealer.push(this.see(this.shoe.draw()));
        } else break;
      }
    }
    this.settle();
  }

  private settle(): void {
    this.phase = 'settled';
    const d = handTotal(this.dealer).total;
    const dealerBJ = this.dealerBlackjack;
    for (const s of this.seats) {
      if (s.bet <= 0) continue;
      if (s.insurance > 0) s.insuranceNet = dealerBJ ? s.insurance * 2 : -s.insurance;
      for (const h of s.hands) {
        const t = handTotal(h.cards).total;
        if (h.blackjack) {
          if (dealerBJ) {
            h.net = 0;
            h.outcome = 'push';
          } else {
            h.net = h.bet * this.rules.blackjackPays;
            h.outcome = 'blackjack';
          }
        } else if (dealerBJ) {
          // Peek game: only the original bet was at risk. No-peek: everything committed.
          h.net = -h.bet;
          h.outcome = 'lose';
        } else if (h.surrendered) {
          h.net = -h.bet / 2;
          h.outcome = 'surrender';
        } else if (t > 21) {
          h.net = -h.bet;
          h.outcome = 'bust';
        } else if (d > 21 || t > d) {
          h.net = h.bet;
          h.outcome = 'win';
        } else if (t === d) {
          h.net = 0;
          h.outcome = 'push';
        } else {
          h.net = -h.bet;
          h.outcome = 'lose';
        }
      }
    }
  }

  /** Net result for a seat including insurance. */
  seatNet(i: number): number {
    const s = this.seats[i];
    let n = s.insuranceNet ?? 0;
    for (const h of s.hands) n += h.net ?? 0;
    return n;
  }

  /** All cards used in this round (for the discard tray). */
  allCards(): Card[] {
    const out: Card[] = [...this.dealer];
    for (const s of this.seats) for (const h of s.hands) out.push(...h.cards);
    return out;
  }

  /** Finish: move the cards to the discard tray. */
  discard(): void {
    this.shoe.discard(this.allCards());
  }

  snapshot(): RoundSnapshot {
    return {
      phase: this.phase,
      seats: this.seats.map((s) => ({
        ...s,
        hands: s.hands.map((h) => ({ ...h, cards: [...h.cards] })),
      })),
      dealer: this.holeHidden && this.rules.dealerPeeks ? [this.dealer[0]] : [...this.dealer],
      holeHidden: this.holeHidden,
      activeSeat: this.activeSeat,
      activeHand: this.activeHand,
      dealerBlackjack: this.dealerBlackjack,
      seen: [...this.seen],
    };
  }
}

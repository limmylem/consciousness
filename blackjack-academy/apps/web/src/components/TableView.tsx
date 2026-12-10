import type { Card } from '@bja/engine';
import { handTotal } from '@bja/engine';
import { PlayingCard } from './PlayingCard';

export interface TableSeat {
  label: string;
  hands: { cards: Card[]; bet?: number; outcome?: string }[];
  highlight?: boolean;
}

/**
 * A blackjack table where cards appear in dealing order: a card is face up only
 * once `isRevealed(card)` is true (cards are matched by object identity).
 */
export function TableView({
  dealer,
  seats,
  isRevealed,
  size = 'sm',
  showTotals = false,
}: {
  dealer: Card[];
  seats: TableSeat[];
  isRevealed: (c: Card) => boolean;
  size?: 'sm' | 'md';
  showTotals?: boolean;
}) {
  const shownDealer = dealer.filter((c, i) => isRevealed(c) || i === 1);
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        <span className="w-16 text-sm opacity-80">Dealer</span>
        {shownDealer.map((c, i) =>
          isRevealed(c) ? (
            <PlayingCard key={i} card={c} size={size} />
          ) : (
            <PlayingCard key={i} faceDown size={size} />
          ),
        )}
        {showTotals && dealer.every(isRevealed) && dealer.length > 0 && (
          <span className="text-sm">
            {handTotal(dealer).total > 21 ? 'Bust' : handTotal(dealer).total}
          </span>
        )}
      </div>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        {seats.map((s, i) => (
          <div
            key={i}
            className={`rounded-xl bg-black/15 p-2 ${s.highlight ? 'ring-2 ring-amber-300' : ''}`}
          >
            <p className="mb-1 text-xs opacity-80">{s.label}</p>
            <div className="flex flex-wrap gap-3">
              {s.hands.map((h, j) => {
                const vis = h.cards.filter(isRevealed);
                return (
                  <div key={j}>
                    <div className="flex flex-wrap gap-1">
                      {vis.map((c, k) => (
                        <PlayingCard key={k} card={c} size={size} />
                      ))}
                    </div>
                    {showTotals && vis.length > 0 && (
                      <p className="text-xs">
                        {handTotal(vis).total > 21 ? 'Bust' : handTotal(vis).total}
                        {h.outcome && vis.length === h.cards.length ? ` · ${h.outcome}` : ''}
                      </p>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

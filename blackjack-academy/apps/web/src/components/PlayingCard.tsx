/** Original SVG card faces (no third-party artwork). */
import { cardName, type Card } from '@bja/engine';

const SUIT_GLYPH = { S: '♠', H: '♥', D: '♦', C: '♣' } as const;
const RED = new Set(['H', 'D']);

export function rankLabel(rank: Card['rank']): string {
  return rank === 'T' ? '10' : rank;
}

export function PlayingCard({
  card,
  size = 'md',
  faceDown = false,
  highlight = false,
}: {
  card?: Card;
  size?: 'sm' | 'md' | 'lg';
  faceDown?: boolean;
  highlight?: boolean;
}) {
  const w = size === 'sm' ? 46 : size === 'lg' ? 96 : 70;
  const h = Math.round(w * 1.4);
  if (faceDown || !card) {
    return (
      <svg
        width={w}
        height={h}
        viewBox="0 0 100 140"
        role="img"
        aria-label="Face-down card"
        className="shrink-0 drop-shadow"
      >
        <defs>
          <pattern
            id="back"
            width="10"
            height="10"
            patternUnits="userSpaceOnUse"
            patternTransform="rotate(45)"
          >
            <rect width="10" height="10" fill="#134e4a" />
            <rect width="5" height="10" fill="#115e59" />
          </pattern>
        </defs>
        <rect x="1" y="1" width="98" height="138" rx="10" fill="#f8fafc" stroke="#94a3b8" />
        <rect x="8" y="8" width="84" height="124" rx="6" fill="url(#back)" />
      </svg>
    );
  }
  const red = RED.has(card.suit);
  const color = red ? '#b91c1c' : '#0f172a';
  const glyph = SUIT_GLYPH[card.suit];
  const r = rankLabel(card.rank);
  return (
    <svg
      width={w}
      height={h}
      viewBox="0 0 100 140"
      role="img"
      aria-label={cardName(card)}
      className={`shrink-0 drop-shadow ${highlight ? 'outline-3 outline-teal-400 rounded-lg' : ''}`}
    >
      <rect x="1" y="1" width="98" height="138" rx="10" fill="#fdfdfb" stroke="#94a3b8" />
      <g fill={color} fontFamily="Georgia, 'Times New Roman', serif" fontWeight="700">
        <text x="10" y="30" fontSize="26">
          {r}
        </text>
        <text x="11" y="52" fontSize="20">
          {glyph}
        </text>
        <g transform="rotate(180 50 70)">
          <text x="10" y="30" fontSize="26">
            {r}
          </text>
          <text x="11" y="52" fontSize="20">
            {glyph}
          </text>
        </g>
        <text x="50" y="86" fontSize="44" textAnchor="middle">
          {glyph}
        </text>
      </g>
    </svg>
  );
}

export function CardRow({
  cards,
  size = 'md',
  hideSecond = false,
  label,
}: {
  cards: readonly Card[];
  size?: 'sm' | 'md' | 'lg';
  hideSecond?: boolean;
  label?: string;
}) {
  return (
    <div
      className="flex flex-wrap items-center gap-1.5"
      aria-label={label}
      role={label ? 'group' : undefined}
    >
      {cards.map((c, i) => (
        <PlayingCard key={i} card={c} size={size} />
      ))}
      {hideSecond && <PlayingCard faceDown size={size} />}
    </div>
  );
}

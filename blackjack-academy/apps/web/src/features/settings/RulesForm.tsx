import { ALLOWED_DECKS, type Rules } from '@bja/engine';

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className="flex items-center justify-between gap-3 py-1.5">
      <span className="text-sm">{label}</span>
      {children}
    </label>
  );
}

/** Editable table rules. `showTableConditions` adds penetration and shuffler (not strategy-relevant). */
export function RulesForm({
  rules,
  onChange,
  showTableConditions = true,
}: {
  rules: Rules;
  onChange: (r: Rules) => void;
  showTableConditions?: boolean;
}) {
  const set = (patch: Partial<Rules>) => onChange({ ...rules, ...patch });
  return (
    <div className="divide-y divide-slate-200 dark:divide-slate-800">
      <Row label="Decks">
        <select
          className="input !min-h-9"
          value={rules.decks}
          onChange={(e) => set({ decks: Number(e.target.value) })}
        >
          {ALLOWED_DECKS.map((d) => (
            <option key={d} value={d}>
              {d}
            </option>
          ))}
        </select>
      </Row>
      <Row label="Dealer on soft 17">
        <select
          className="input !min-h-9"
          value={rules.hitSoft17 ? 'H17' : 'S17'}
          onChange={(e) => set({ hitSoft17: e.target.value === 'H17' })}
        >
          <option value="S17">Stands (S17)</option>
          <option value="H17">Hits (H17)</option>
        </select>
      </Row>
      <Row label="Blackjack pays">
        <select
          className="input !min-h-9"
          value={rules.blackjackPays}
          onChange={(e) => set({ blackjackPays: Number(e.target.value) })}
        >
          <option value={1.5}>3:2</option>
          <option value={1.2}>6:5</option>
          <option value={1}>1:1</option>
        </select>
      </Row>
      <Row label="Double down on">
        <select
          className="input !min-h-9"
          value={rules.doubleOn}
          onChange={(e) => set({ doubleOn: e.target.value as Rules['doubleOn'] })}
        >
          <option value="any2">Any two cards</option>
          <option value="9-11">9, 10, 11 only</option>
          <option value="10-11">10, 11 only</option>
        </select>
      </Row>
      <Row label="Double after split">
        <input
          type="checkbox"
          className="size-5"
          checked={rules.doubleAfterSplit}
          onChange={(e) => set({ doubleAfterSplit: e.target.checked })}
        />
      </Row>
      <Row label="Late surrender">
        <input
          type="checkbox"
          className="size-5"
          checked={rules.surrender === 'late'}
          onChange={(e) => set({ surrender: e.target.checked ? 'late' : 'none' })}
        />
      </Row>
      <Row label="Split up to (hands)">
        <select
          className="input !min-h-9"
          value={rules.maxSplitHands}
          onChange={(e) => set({ maxSplitHands: Number(e.target.value) })}
        >
          {[2, 3, 4].map((n) => (
            <option key={n} value={n}>
              {n}
            </option>
          ))}
        </select>
      </Row>
      <Row label="Resplit aces">
        <input
          type="checkbox"
          className="size-5"
          checked={rules.resplitAces}
          onChange={(e) => set({ resplitAces: e.target.checked })}
        />
      </Row>
      <Row label="Dealer peeks for blackjack">
        <input
          type="checkbox"
          className="size-5"
          checked={rules.dealerPeeks}
          onChange={(e) => set({ dealerPeeks: e.target.checked })}
        />
      </Row>
      {showTableConditions && (
        <>
          <Row label={`Penetration: ${Math.round(rules.penetration * 100)}%`}>
            <input
              type="range"
              min={0.5}
              max={0.9}
              step={0.05}
              value={rules.penetration}
              onChange={(e) => set({ penetration: Number(e.target.value) })}
              aria-label="Penetration"
            />
          </Row>
          <Row label="Shuffle">
            <select
              className="input !min-h-9"
              value={rules.shuffle}
              onChange={(e) => set({ shuffle: e.target.value as Rules['shuffle'] })}
            >
              <option value="shoe">Shoe / hand shuffle</option>
              <option value="csm">Continuous shuffling machine</option>
            </select>
          </Row>
        </>
      )}
    </div>
  );
}
